"""RUN-SEARCH M1 budget ledger and runner supervisor: the only launch path for project containers (spec §8).

Task 1 provides the ledger and its admission invariants. Task 2 adds the supervisor (``Supervisor``), the host
job records (``state/jobs/<job_id>.json``, schema ``spire-learn-run-search-job-v1``), the argv renderer
(``render_argv``) and the CLI: ``init``, ``admit-lane``, ``close-lane``, ``set-stage-b-routed``, ``set-cap``,
``clear-halt``, ``status``, ``run``, ``lane`` and ``recover`` (``python3.12 cpu_budget.py <command> --help``).

- Every job is booked at ``job_bound(cpus, timeout) = cpus x (timeout + 300 s)`` (RS-C2) while it is
  running or orphaned, and charged once its absence is proven by ``measured_charge`` (RS-C3). A charge is
  never clamped; one above its job's bound sets ``cap_reached``.
- The state is ``budget.json`` (schema ``spire-learn-run-search-budget-v2``), replaced atomically while
  holding ``flock`` on the stable ``budget.lock`` beside it. A ``HALT`` file in the same directory blocks
  every start and admission until ``clear_halt`` is given a reason.
- The base cap is at most 700 core-h. It can be raised once, to at most 750, only after the controller
  has recorded that stage B was routed (user ruling, 2026-12-08; preflight C1).

Stdlib only; importing this module has no side effects.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Sequence

SCHEMA = "spire-learn-run-search-budget-v2"
CLEANUP_TAIL_S = 300.0
BASE_CAP_CEILING_CORE_H = 700.0
RAISED_CAP_CEILING_CORE_H = 750.0
CORE_H_CPU_S = 3600.0
LEDGER_NAME = "budget.json"
LOCK_NAME = "budget.lock"
HALT_NAME = "HALT"

RUNNING = "running"
ORPHANED = "orphaned"
RECONCILED = "reconciled"
LIVE_STATES = (RUNNING, ORPHANED)
MAX_LIVE_JOBS = 2

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
_JOB_ID = re.compile(r"(?P<lane>[A-Za-z0-9][A-Za-z0-9_-]*)\.(?P<label>[A-Za-z0-9][A-Za-z0-9_-]*)\.a(?P<attempt>[1-9][0-9]*)\Z")


class BudgetRefused(Exception):
    """A ledger refusal. ``codes`` names every failed check; ``wait`` is true only when every failure
    would clear once the live (running or orphaned) jobs are reconciled, i.e. the start was refused only
    because of live exposure or slots (preflight C26)."""

    def __init__(self, message: str, codes: Sequence[str], *, wait: bool = False):
        super().__init__(message)
        self.codes = list(codes)
        self.wait = bool(wait)


def _refuse(code: str, message: str) -> BudgetRefused:
    return BudgetRefused(f"{code}: {message}", [code])


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive_finite(name: str, value) -> float:
    if not _is_number(value) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _text(name: str, value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text, got {value!r}")
    return value


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def job_bound(cpus: float, timeout_s: float) -> float:
    """RS-C2's booked exposure in CPU-s: ``cpus x (timeout_s + 300)``."""
    cpus = _positive_finite("cpus", cpus)
    timeout_s = _positive_finite("timeout_s", timeout_s)
    return cpus * (timeout_s + CLEANUP_TAIL_S)


def measured_charge(
    cpus: float,
    started: float | None,
    end: float,
    polls: Sequence[tuple[float, float]],
    id_confirmed: bool,
    poll_failed: bool,
) -> float | None:
    """RS-C3's charge in CPU-s, made once the container's absence is proven.

    ``polls`` are the persisted ``(time, cumulative cgroup CPU-s)`` samples in order. ``end`` is the
    runner's ``ended_at`` only when it proved removal (``container_removed: true``), otherwise the
    supervisor's confirmed-absence time.

    - Reliable evidence (``id_confirmed``, at least one poll, no failed poll, and a cumulative counter
      that never goes backwards): the last poll's CPU plus ``(end - last poll) x cpus``.
    - Unresolved ownership (``id_confirmed`` false): ``(end - started) x cpus``, as specified; samples of
      an unconfirmed container prove nothing about this job.
    - Otherwise (never polled, a failed poll, or a regressing counter, which is downgraded to unreliable):
      ``(end - started) x cpus``, but never less than the largest CPU already verified on the confirmed
      container, so a counter reset or a later failed read cannot erase a measured overrun.
    - No start time: ``None``, and the caller charges the bound.

    The result is never clamped to the bound.
    """
    cpus = _positive_finite("cpus", cpus)
    if not isinstance(id_confirmed, bool) or not isinstance(poll_failed, bool):
        raise ValueError("id_confirmed and poll_failed must be bools")
    if not _is_number(end) or not math.isfinite(end):
        raise ValueError(f"end must be a finite time, got {end!r}")
    checked = []
    last_t = -math.inf
    for poll in polls:
        t, cpu = poll
        if not (_is_number(t) and _is_number(cpu) and math.isfinite(t) and math.isfinite(cpu)) or cpu < 0:
            raise ValueError(f"bad poll {poll!r}")
        if t < last_t:
            raise ValueError("polls must be in time order")
        last_t = t
        checked.append((float(t), float(cpu)))
    if started is None:
        return None
    if not _is_number(started) or not math.isfinite(started) or end < started:
        raise ValueError(f"started must be a finite time no later than end, got {started!r}")
    elapsed_charge = (end - started) * cpus
    if not id_confirmed:
        return elapsed_charge
    regressed = any(later[1] < earlier[1] for earlier, later in zip(checked, checked[1:]))
    if checked and not poll_failed and not regressed:
        t_last, cpu_last = checked[-1]
        return cpu_last + max(0.0, end - t_last) * cpus
    verified_floor = max((cpu for _, cpu in checked), default=0.0)
    return max(elapsed_charge, verified_floor)


def verified_peak(polls: Sequence[tuple[float, float]], id_confirmed: bool) -> float | None:
    """The largest CPU-s sample verified on a confirmed container, or ``None`` (unconfirmed ownership or
    no polls). ``Ledger.end_job`` uses it as the floor of a no-start-time charge (ruling T1-C5)."""
    if not isinstance(id_confirmed, bool):
        raise ValueError("id_confirmed must be a bool")
    samples = []
    for poll in polls:
        _, cpu = poll
        if not _is_number(cpu) or not math.isfinite(cpu) or cpu < 0:
            raise ValueError(f"bad poll {poll!r}")
        samples.append(float(cpu))
    if not id_confirmed or not samples:
        return None
    return max(samples)


def job_id(lane: str, label: str, attempt: int = 1) -> str:
    """The global job ID ``<lane>.<label>.a<attempt>`` (preflight C27: the one place IDs are made)."""
    for name, value in (("lane", lane), ("label", label)):
        if not isinstance(value, str) or not _NAME.match(value):
            raise ValueError(f"{name} must match {_NAME.pattern}, got {value!r}")
    if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 1:
        raise ValueError(f"attempt must be a positive int, got {attempt!r}")
    return f"{lane}.{label}.a{attempt}"


def validate_lane_limits(stop_censored_at, abandon_cpu_s_per_run) -> tuple[int | None, float | None]:
    """Validate the optional per-lane STOP and abandon thresholds (preflight C11).

    ``stop_censored_at`` is the censored-run count that trips STOP (for example 164 in a B round);
    ``abandon_cpu_s_per_run`` the cumulative CPU-s per completed run above which the lane is abandoned
    (90 in B). Task 2's supervisor evaluates them; the ledger only stores them.
    """
    if stop_censored_at is not None:
        if not isinstance(stop_censored_at, int) or isinstance(stop_censored_at, bool) or stop_censored_at < 1:
            raise ValueError(f"stop_censored_at must be a positive int, got {stop_censored_at!r}")
    if abandon_cpu_s_per_run is not None:
        abandon_cpu_s_per_run = _positive_finite("abandon_cpu_s_per_run", abandon_cpu_s_per_run)
    return stop_censored_at, abandon_cpu_s_per_run


class Ledger:
    """The budget ledger. Use as ``with Ledger.open(dir / "budget.json") as ledger: ...``.

    The lock is held from ``open`` until the context exits. Each mutating method validates, applies the
    change to a copy, commits it atomically and only then adopts it; a refusal changes nothing.

    A handle is single-owner: only the thread (and process) that opened it may use or close it, so a
    check and its commit can never interleave with another caller's. A handle inherited across ``fork``
    refuses every use; closing it there drops only the child's descriptor and never unlocks the owner.
    If a persistence step fails after ``os.replace`` has published a new state, the handle is invalidated
    and only ``close`` remains; reopen to continue from what is on disk.
    """

    def __init__(self, path: Path, lock_fd: int, cap_core_h: float, clock: Callable[[], float]):
        self._path = path
        self._dir = path.parent
        self._lock_fd: int | None = lock_fd
        self._base_cap = cap_core_h
        self._clock = clock
        self._state: dict | None = None
        self._owner_pid = os.getpid()
        self._owner_thread = threading.get_ident()
        self._invalidated: str | None = None

    # -- opening, locking, committing -------------------------------------------------------------

    @classmethod
    def open(cls, path: Path, *, cap_core_h: float = 700.0, clock: Callable[[], float] = time.time) -> "Ledger":
        """Lock ``<dir>/budget.lock`` and read ``budget.json``.

        ``cap_core_h`` is the base cap: it is recorded by ``init`` and must match the stored base cap on
        every later open (a cap raise is only ever made by ``set_cap``).
        """
        path = Path(path)
        if path.name != LEDGER_NAME:
            raise _refuse("invalid", f"the ledger file must be named {LEDGER_NAME}, got {path}")
        try:
            cap = _positive_finite("cap_core_h", cap_core_h)
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        if cap > BASE_CAP_CEILING_CORE_H:
            raise _refuse("invalid", f"the base cap is at most {BASE_CAP_CEILING_CORE_H} core-h; raise it with set_cap")
        if not path.parent.is_dir():
            raise _refuse("invalid", f"the ledger directory {path.parent} does not exist")
        fd = os.open(path.parent / LOCK_NAME, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            ledger = cls(path, fd, cap, clock)
            ledger._load()
        except BaseException:
            os.close(fd)
            raise
        return ledger

    def _load(self) -> None:
        if not self._path.exists():
            self._state = None
            return
        state = json.loads(self._path.read_text())
        if not isinstance(state, dict) or state.get("schema") != SCHEMA:
            raise _refuse("schema", f"{self._path} is not a {SCHEMA} ledger")
        for key in ("header", "lanes", "jobs", "log"):
            if key not in state:
                raise _refuse("schema", f"{self._path} lacks {key!r}")
        stored = state["header"].get("cap_core_h")
        if stored != self._base_cap:
            raise _refuse("cap_mismatch", f"the ledger's base cap is {stored} core-h, opened with {self._base_cap}")
        self._state = state

    def close(self) -> None:
        if self._lock_fd is None:
            return
        if os.getpid() != self._owner_pid:
            # Inherited across fork: the lock belongs to the shared open file description, so only drop
            # this process's descriptor; an explicit LOCK_UN here would release the owner's lock.
            fd, self._lock_fd, self._state = self._lock_fd, None, None
            os.close(fd)
            return
        if threading.get_ident() != self._owner_thread:
            raise _refuse("wrong_owner", "only the thread that opened the ledger may close it")
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(self._lock_fd)
            self._lock_fd = None
            self._state = None

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def commit(self) -> None:
        """Persist the current state again (atomically). It takes no state: every change goes through
        the validated methods below."""
        self._commit(copy.deepcopy(self._require_state()))

    def _commit(self, state: dict) -> None:
        """Write ``state`` to a temporary file, fsync it, ``os.replace`` it over ``budget.json`` and fsync
        the directory. ``state`` is adopted only once all of that succeeded; a failure after the replace
        published it invalidates the handle."""
        self._require_open()
        data = json.dumps(state, indent=1, sort_keys=True) + "\n"
        fd, tmp = tempfile.mkstemp(dir=self._dir, prefix=f".{LEDGER_NAME}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self._path)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
        try:
            self._fsync_dir()
        except BaseException as exc:
            self._invalidate(f"directory fsync failed after publishing a new state: {exc!r}")
            raise
        self._state = state

    def _invalidate(self, why: str) -> None:
        self._invalidated = why
        self._state = None

    def _fsync_dir(self) -> None:
        dir_fd = os.open(self._dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    def _require_open(self) -> None:
        if os.getpid() != self._owner_pid:
            raise _refuse("wrong_owner", "this ledger handle was inherited across fork; open a new one")
        if threading.get_ident() != self._owner_thread:
            raise _refuse("wrong_owner", "a ledger handle is used only by the thread that opened it")
        if self._lock_fd is None:
            raise _refuse("closed", "the ledger is closed; reopen it")
        if self._invalidated is not None:
            raise _refuse("invalidated", f"{self._invalidated}; close this handle and reopen the ledger")

    def _require_state(self) -> dict:
        self._require_open()
        if self._state is None:
            raise _refuse("uninitialised", f"{self._path} has no header; run init first")
        return self._state

    def _now(self) -> str:
        return _iso(self._clock())

    def _apply(self, mutate: Callable[[dict, str], dict]) -> None:
        """Run ``mutate`` on a copy of the state, append its log entry and commit."""
        state = copy.deepcopy(self._require_state())
        at = self._now()
        entry = mutate(state, at)
        state["log"].append({"at": at, **entry})
        self._commit(state)

    # -- header ------------------------------------------------------------------------------------

    def init(self, *, profile: str, root: str, authority: str) -> None:
        """Write the header once (preflight C10). It pins the profile path, root and authority text used
        to render every runner argv, and the base cap this ledger was opened with."""
        self._require_open()
        if self._state is not None or self._path.exists():
            raise _refuse("already_initialised", f"{self._path} already has a header; it is never overwritten")
        try:
            for name, value in (("profile", profile), ("root", root)):
                _text(name, value)
                if not os.path.isabs(value):
                    raise ValueError(f"{name} must be an absolute path, got {value!r}")
            _text("authority", authority)
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        at = self._now()
        state = {
            "schema": SCHEMA,
            "header": {
                "profile": profile,
                "root": root,
                "authority": authority,
                "cap_core_h": self._base_cap,
                "created_at": at,
            },
            "stage_b_routed": None,
            "cap_raise": None,
            "cap_reached": None,
            "lanes": {},
            "jobs": {},
            "log": [{"at": at, "event": "init", "cap_core_h": self._base_cap}],
        }
        self._commit(state)

    # -- read-only views ---------------------------------------------------------------------------

    @property
    def header(self) -> dict:
        return dict(self._require_state()["header"])

    @property
    def cap_core_h(self) -> float:
        state = self._require_state()
        raised = state["cap_raise"]
        return raised["to_core_h"] if raised else state["header"]["cap_core_h"]

    @property
    def cap_reached(self) -> bool:
        return self._require_state()["cap_reached"] is not None

    @property
    def halted(self) -> bool:
        self._require_open()
        return (self._dir / HALT_NAME).exists()

    def snapshot(self) -> dict:
        return copy.deepcopy(self._require_state())

    def _jobs(self, lane: str | None = None, states: Sequence[str] = ()) -> list[dict]:
        jobs = self._require_state()["jobs"].values()
        return [j for j in jobs if (lane is None or j["lane"] == lane) and (not states or j["status"] in states)]

    def reconciled_cpu_s(self, lane: str | None = None) -> float:
        return math.fsum(j["charge_cpu_s"] for j in self._jobs(lane, (RECONCILED,)))

    def lane_spend_cpu_s(self, lane: str) -> float:
        return self.reconciled_cpu_s(lane)

    def running_exposure_cpu_s(self, lane: str | None = None) -> float:
        return math.fsum(j["bound_cpu_s"] for j in self._jobs(lane, LIVE_STATES))

    def committed_cpu_s(self) -> float:
        """What the admitted lanes commit against the cap: an open lane its reservation (or more, after an
        overrun), a closed lane its reconciled spend."""
        total = []
        for name, lane in self._require_state()["lanes"].items():
            spent = self.reconciled_cpu_s(name) + self.running_exposure_cpu_s(name)
            if lane["status"] == "open":
                total.append(max(lane["reservation_core_h"] * CORE_H_CPU_S, spent))
            else:
                total.append(spent)
        return math.fsum(total)

    # -- invariants --------------------------------------------------------------------------------

    def _gate_failures(self) -> list[tuple[str, bool]]:
        failures = []
        if self.halted:
            failures.append(("halt", False))
        if self.cap_reached:
            failures.append(("cap_reached", False))
        return failures

    @staticmethod
    def _raise_failures(failures: list[tuple[str, bool]], message: str) -> None:
        if failures:
            codes = [code for code, _ in failures]
            raise BudgetRefused(f"{', '.join(codes)}: {message}", codes, wait=all(wait for _, wait in failures))

    # -- lanes -------------------------------------------------------------------------------------

    def admit_lane(
        self,
        name: str,
        reservation_core_h: float,
        *,
        stop_censored_at: int | None = None,
        abandon_cpu_s_per_run: float | None = None,
    ) -> None:
        """Admit a lane: invariant (iv) ``committed + reservation <= cap`` and (vi) no HALT, no cap_reached."""
        state = self._require_state()
        try:
            if not isinstance(name, str) or not _NAME.match(name):
                raise ValueError(f"lane name must match {_NAME.pattern}, got {name!r}")
            reservation = _positive_finite("reservation_core_h", reservation_core_h)
            stop_censored_at, abandon_cpu_s_per_run = validate_lane_limits(stop_censored_at, abandon_cpu_s_per_run)
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        if name in state["lanes"]:
            raise _refuse("duplicate_lane", f"lane {name} was already admitted; lane names are never reused")
        failures = self._gate_failures()
        committed = self.committed_cpu_s()
        cap = self.cap_core_h * CORE_H_CPU_S
        if committed + reservation * CORE_H_CPU_S > cap:
            failures.append(("global_cap", False))
        self._raise_failures(
            failures,
            f"lane {name} ({reservation} core-h) with {committed / CORE_H_CPU_S:.4f} core-h committed "
            f"against a {self.cap_core_h} core-h cap",
        )

        def mutate(new, at):
            new["lanes"][name] = {
                "reservation_core_h": reservation,
                "status": "open",
                "admitted_at": at,
                "closed_at": None,
                "stop_censored_at": stop_censored_at,
                "abandon_cpu_s_per_run": abandon_cpu_s_per_run,
            }
            return {"event": "admit_lane", "lane": name, "reservation_core_h": reservation}

        self._apply(mutate)

    def close_lane(self, name: str) -> None:
        """Close a lane (invariant v): only when none of its jobs is running, orphaned or unreconciled."""
        lane = self._lane(name)
        if lane["status"] != "open":
            raise _refuse("lane_closed", f"lane {name} is already closed")
        busy = sorted(jid for jid, j in self._require_state()["jobs"].items() if j["lane"] == name and j["status"] != RECONCILED)
        if busy:
            raise _refuse("lane_busy", f"lane {name} has unreconciled jobs: {', '.join(busy)}")
        spent = self.reconciled_cpu_s(name)

        def mutate(new, at):
            new["lanes"][name]["status"] = "closed"
            new["lanes"][name]["closed_at"] = at
            return {"event": "close_lane", "lane": name, "reconciled_cpu_s": spent}

        self._apply(mutate)

    def _lane(self, name: str) -> dict:
        lanes = self._require_state()["lanes"]
        if name not in lanes:
            raise _refuse("unknown_lane", f"lane {name!r} was never admitted")
        return lanes[name]

    # -- jobs --------------------------------------------------------------------------------------

    def check_start(self, lane: str, job_id: str, cpus: float, timeout_s: float) -> float:
        """Run ``start_job``'s checks without booking; return the bound or raise ``BudgetRefused``. The
        supervisor calls it before it creates the job record, under the same lock as the booking."""
        return self._start_checks(lane, job_id, cpus, timeout_s)

    def _start_checks(self, lane: str, job_id: str, cpus: float, timeout_s: float) -> float:
        state = self._require_state()
        try:
            bound = job_bound(cpus, timeout_s)
            match = _JOB_ID.match(job_id) if isinstance(job_id, str) else None
            if match is None or match["lane"] != lane:
                raise ValueError(f"job ID {job_id!r} is not <lane>.<label>.a<attempt> for lane {lane!r}")
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        lane_record = self._lane(lane)
        if lane_record["status"] != "open":
            raise _refuse("lane_closed", f"lane {lane} is closed")
        if job_id in state["jobs"]:
            raise _refuse("duplicate_job", f"job {job_id} already exists; job IDs are never reused")
        failures = self._gate_failures()
        cap = self.cap_core_h * CORE_H_CPU_S
        reconciled = self.reconciled_cpu_s()
        exposure = self.running_exposure_cpu_s()
        if reconciled + exposure + bound > cap:
            failures.append(("global_cap", reconciled + bound <= cap))
        if len(self._jobs(states=LIVE_STATES)) >= MAX_LIVE_JOBS:
            failures.append(("slots", True))
        reservation = lane_record["reservation_core_h"] * CORE_H_CPU_S
        lane_reconciled = self.reconciled_cpu_s(lane)
        if lane_reconciled + self.running_exposure_cpu_s(lane) + bound > reservation:
            failures.append(("lane_reservation", lane_reconciled + bound <= reservation))
        self._raise_failures(failures, f"job {job_id} (bound {bound:.1f} CPU-s) in lane {lane}")
        return bound

    def start_job(self, lane: str, job_id: str, cpus: float, timeout_s: float) -> None:
        """Book a job as ``running`` with exposure ``job_bound(cpus, timeout_s)`` under invariants
        (i) global cap, (ii) at most two live jobs, (iii) lane reservation and (vi) no HALT/cap_reached."""
        bound = self._start_checks(lane, job_id, cpus, timeout_s)

        def mutate(new, at):
            new["jobs"][job_id] = {
                "lane": lane,
                "cpus": float(cpus),
                "timeout_s": float(timeout_s),
                "bound_cpu_s": bound,
                "status": RUNNING,
                "booked_at": at,
                "orphaned_at": None,
                "orphan_reason": None,
                "charge_cpu_s": None,
                "end_status": None,
                "reconciled_at": None,
            }
            return {"event": "start_job", "lane": lane, "job_id": job_id, "bound_cpu_s": bound}

        self._apply(mutate)

    def _live_job(self, lane: str, job_id: str) -> dict:
        jobs = self._require_state()["jobs"]
        if job_id not in jobs:
            raise _refuse("unknown_job", f"job {job_id!r} was never booked")
        job = jobs[job_id]
        if job["lane"] != lane:
            raise _refuse("invalid", f"job {job_id} belongs to lane {job['lane']}, not {lane}")
        if job["status"] not in LIVE_STATES:
            raise _refuse("invalid", f"job {job_id} is already {job['status']}")
        return job

    def mark_orphaned(self, lane: str, job_id: str, reason: str) -> None:
        """Record that a live job's container outlived its deadline or cleanup; it keeps its slot and its
        full exposure until ``end_job`` (absence proven)."""
        try:
            _text("reason", reason)
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        self._live_job(lane, job_id)

        def mutate(new, at):
            job = new["jobs"][job_id]
            job["status"] = ORPHANED
            job["orphaned_at"] = at
            job["orphan_reason"] = reason
            return {"event": "mark_orphaned", "lane": lane, "job_id": job_id, "reason": reason}

        self._apply(mutate)

    def end_job(
        self,
        lane: str,
        job_id: str,
        charge_cpu_s: float | None,
        status: str,
        *,
        verified_peak_cpu_s: float | None = None,
    ) -> None:
        """Reconcile a live job at ``charge_cpu_s`` once its absence is proven. Allowed under HALT and
        cap_reached. A charge above the job's bound is kept as is and sets ``cap_reached``.

        ``charge_cpu_s=None`` is the no-start-time case (``measured_charge`` returned ``None``): the job
        is charged ``max(bound, verified_peak_cpu_s)`` (ruling T1-C5), where ``verified_peak_cpu_s`` is
        ``verified_peak(polls, id_confirmed)``. The bound alone is never charged over a larger measured
        sample, because RS-C2 never clamps a measured overrun.
        """
        try:
            if charge_cpu_s is not None and (
                not _is_number(charge_cpu_s) or not math.isfinite(charge_cpu_s) or charge_cpu_s < 0
            ):
                raise ValueError(f"charge_cpu_s must be None or a finite number >= 0, got {charge_cpu_s!r}")
            if verified_peak_cpu_s is not None:
                if charge_cpu_s is not None:
                    raise ValueError("verified_peak_cpu_s applies only to the no-start-time charge (charge_cpu_s=None)")
                if not _is_number(verified_peak_cpu_s) or not math.isfinite(verified_peak_cpu_s) or verified_peak_cpu_s < 0:
                    raise ValueError(f"verified_peak_cpu_s must be a finite number >= 0, got {verified_peak_cpu_s!r}")
            _text("status", status)
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        job = self._live_job(lane, job_id)
        if charge_cpu_s is None:
            charge = max(job["bound_cpu_s"], float(verified_peak_cpu_s or 0.0))
        else:
            charge = float(charge_cpu_s)
        overrun = charge > job["bound_cpu_s"]

        def mutate(new, at):
            record = new["jobs"][job_id]
            record["status"] = RECONCILED
            record["charge_cpu_s"] = charge
            record["end_status"] = status
            record["reconciled_at"] = at
            if overrun and new["cap_reached"] is None:
                new["cap_reached"] = {"at": at, "job_id": job_id, "charge_cpu_s": charge, "bound_cpu_s": job["bound_cpu_s"]}
            return {
                "event": "end_job",
                "lane": lane,
                "job_id": job_id,
                "charge_cpu_s": charge,
                "status": status,
                "overrun": overrun,
            }

        self._apply(mutate)

    # -- HALT --------------------------------------------------------------------------------------

    def halt(self, reason: str) -> None:
        """Write ``HALT`` (if absent) and log the reason. HALT blocks every start and admission."""
        try:
            _text("reason", reason)
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        self._require_state()
        halt_path = self._dir / HALT_NAME
        at = self._now()
        if not halt_path.exists():
            fd, tmp = tempfile.mkstemp(dir=self._dir, prefix=f".{HALT_NAME}.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as handle:
                    handle.write(json.dumps({"at": at, "reason": reason}) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, halt_path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except FileNotFoundError:
                    pass
                raise
            self._fsync_dir()
        self._apply(lambda new, _at: {"event": "halt", "reason": reason})

    def clear_halt(self, reason: str) -> None:
        """Remove ``HALT``; the reason and the HALT text are logged with a timestamp. The log is committed
        before the file is removed, so a crash in between leaves the ledger halted."""
        try:
            _text("reason", reason)
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        self._require_state()
        halt_path = self._dir / HALT_NAME
        if not halt_path.exists():
            raise _refuse("not_halted", "there is no HALT to clear")
        halt_text = halt_path.read_text()
        self._apply(lambda new, _at: {"event": "clear_halt", "reason": reason, "halt_text": halt_text})
        try:
            halt_path.unlink()
            self._fsync_dir()
        except BaseException as exc:
            self._invalidate(f"removing HALT failed after the clear was logged: {exc!r}")
            raise

    # -- the 750 rule (preflight C1) ---------------------------------------------------------------

    def set_stage_b_routed(self, reason: str) -> None:
        """Record, once, that the controller routed M1 to stage B. It is the precondition of ``set_cap``."""
        try:
            _text("reason", reason)
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        if self._require_state()["stage_b_routed"] is not None:
            raise _refuse("invalid", "stage B was already recorded as routed")

        def mutate(new, at):
            new["stage_b_routed"] = {"at": at, "reason": reason}
            return {"event": "set_stage_b_routed", "reason": reason}

        self._apply(mutate)

    def set_cap(self, core_h: float, reason: str) -> None:
        """Raise the cap once, to at most 750 core-h, only after stage B was routed; logged with a reason.
        ``cap_reached`` is not cleared by a raise."""
        try:
            new_cap = _positive_finite("core_h", core_h)
            _text("reason", reason)
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        state = self._require_state()
        if state["cap_raise"] is not None:
            raise _refuse("cap_already_raised", f"the cap was already raised to {state['cap_raise']['to_core_h']} core-h")
        if state["stage_b_routed"] is None:
            raise _refuse("stage_b_not_routed", "the cap can only be raised after stage B is routed")
        old_cap = state["header"]["cap_core_h"]
        if new_cap > RAISED_CAP_CEILING_CORE_H:
            raise _refuse("invalid", f"the cap may not exceed {RAISED_CAP_CEILING_CORE_H} core-h")
        if new_cap <= old_cap:
            raise _refuse("invalid", f"{new_cap} core-h is not a raise over {old_cap}")

        def mutate(new, at):
            new["cap_raise"] = {"at": at, "from_core_h": old_cap, "to_core_h": new_cap, "reason": reason}
            return {"event": "set_cap", "from_core_h": old_cap, "to_core_h": new_cap, "reason": reason}

        self._apply(mutate)


# =========================================================================================================
# Task 2: the runner supervisor, host job records and the CLI (spec §1 job records, §8 supervisor)
# =========================================================================================================

JOB_SCHEMA = "spire-learn-run-search-job-v1"
DEFAULT_STATE_DIR = "~/scratch/spire-learn/run-search"
JOBS_SUBDIR = Path("state/jobs")
LOGS_SUBDIR = Path("state/logs")
POLL_S = 5.0
MANIFEST_WINDOW_S = 60.0
RUNNER_EXIT_GRACE_S = 120.0
DEFAULT_MAX_WAIT_S = 6 * 3600.0
DOCKER_TIMEOUT_S = 60.0
NEURAL_COMBAT = "artifacts/development/neural-combat"
JOB_DIR_TOKEN = "{job_dir}"
RUNTIME_PREFIX = "spire-learn-runtime-"
INSPECT_FORMAT = "{{.Id}} {{.State.Running}}"
NATIVE_INTEGRATION_ENV = "SPIRE_LEARN_RUN_NATIVE_INTEGRATION"
SCOPES = ("production", "smoke", "qualification")
OUTPUT_FLAGS = ("--output", "--out")
SCOPE_FLAGS = ("--policy-scope", "--batch-scope")
# The runner options the supervisor renders from the ledger header and the job; a caller passes only
# --entry and --env (plan, "Every container").
RENDERED_FLAGS = frozenset({"--profile", "--root", "--authority", "--output", "--cpus", "--memory", "--timeout",
                            "--ledger-bind", "--gpu"})
# runtime_container.MANAGED_ENVIRONMENT plus the gated-selector switch, which only the renderer sets.
MANAGED_ENV = frozenset({"HOME", "XDG_CACHE_HOME", "TMPDIR", "CUDA_CACHE_PATH", "CUDA_VISIBLE_DEVICES",
                         "NVIDIA_VISIBLE_DEVICES", "SPIRE_LEARN_RUNNER_OUTPUT", "SPIRE_LEARN_RUNNER_TIMEOUT_SECONDS",
                         "SPIRE_LEARN_RUN_NEURAL_GPU_RUNTIME", "SPIRE_LEARN_NEURAL_GPU_UUID", NATIVE_INTEGRATION_ENV})

EXIT_OK = 0
EXIT_JOB_FAILED = 1  # a job failed (a lane failure: HALT written), or an expected failure did not match
EXIT_USAGE = 2  # refused before booking: bad arguments, rendering, scope, an existing record or directory
EXIT_LANE_EXHAUSTED = 3  # a start refused by the lane reservation with no room left (HALT written)
EXIT_REFUSED = 4  # a budget STOP before spawn: HALT present, cap_reached, the global cap, or a lane refusal
EXIT_HALTED = 5  # the supervisor wrote HALT while supervising (ownership, cgroup, kill/rm, held job)
EXIT_LIMIT_TRIP = 6  # a lane's stop_censored_at or abandon_cpu_s_per_run tripped (C11; HALT written)

_ENTRY = re.compile(r"[-A-Za-z0-9_][A-Za-z0-9_.-]*\.py\Z")
_ENV_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_CONTAINER_ID = re.compile(r"[0-9a-f]{64}\Z")
_CONTAINER_NAME = re.compile(re.escape(RUNTIME_PREFIX) + r"[0-9a-f]{20}\Z")
_NO_SUCH = re.compile(r"no such (?:object|container)", re.I)
_NOT_RUNNING = re.compile(r"is not running", re.I)
EXPECT_KEYS = ("parent_sha256", "batch_seq", "config_sha256", "round")


class KindSpec:
    """How a job kind is rendered (C21): its root under ``$A``, its designated entry output (relative to the
    job directory) and the entry flag that names it, the memory limit, the pinned entry (if any), the scopes
    it may carry, and whether its output is a gameplay chunk with a ``summary.json`` (C11)."""

    def __init__(self, root, output, output_flag, memory, entry, scopes, gameplay):
        self.root, self.output, self.output_flag = root, output, output_flag
        self.memory, self.entry, self.scopes, self.gameplay = memory, entry, tuple(scopes), gameplay


_FR = "full-run/gym-1.2.9/run-search"
_FR_QUAL = "full-run/gym-1.2.9/run-search-qual"
_POL = "run-decisions/gym-1.2.9/run-search"
_QUAL = "run-search-qual"
_CHECKS = "run-search-checks"
_PROD_SMOKE = ("production", "smoke")
_QUALIFICATION = ("qualification",)

KINDS = {
    "rollout-chunk": KindSpec(_FR, "run", "--output", "24g", "full_run_entry.py", _PROD_SMOKE, True),
    "selection-chunk": KindSpec(_FR, "run", "--output", "24g", "full_run_entry.py", _PROD_SMOKE, True),
    "final-chunk": KindSpec(_FR, "run", "--output", "24g", "full_run_entry.py", ("production",), True),
    "pg-update": KindSpec(_POL, "policy", "--output", "24g", "run_policy_pg_entry.py", _PROD_SMOKE, False),
    "boss-init": KindSpec(_POL, "policy", "--output", "24g", None, ("production",), False),
    "check": KindSpec(_CHECKS, "check.json", "--out", "24g", None, ("production",), False),
    "gated-selector": KindSpec(_CHECKS, None, None, "8g", "gated_tests_entry.py", ("production",), False),
    "qual-rollout": KindSpec(_FR_QUAL, "run", "--output", "24g", "full_run_entry.py", _QUALIFICATION, True),
    "qual-play": KindSpec(_FR_QUAL, "run", "--output", "24g", "full_run_entry.py", _QUALIFICATION, True),
    "qual-pg": KindSpec(_QUAL, "policy", "--output", "24g", "run_search_qual_entry.py", _QUALIFICATION, False),
}


def _kind(kind: str) -> KindSpec:
    if kind not in KINDS:
        raise ValueError(f"unknown job kind {kind!r}; use one of {', '.join(KINDS)}")
    return KINDS[kind]


def parse_time(text) -> float:
    """An ISO-8601 time with an offset (the runner's manifests) as epoch seconds."""
    if not isinstance(text, str):
        raise ValueError(f"not a time: {text!r}")
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"time without an offset: {text!r}")
    return parsed.timestamp()


def _fmt(value: float) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() else repr(value)


def native_suites():
    """``gated_tests_entry.NATIVE_SUITES``, imported lazily (it is not needed to import this module)."""
    try:
        from scripts.neural import gated_tests_entry as module
    except ImportError:  # run as a script from scripts/neural, without the repository root on sys.path
        import importlib.util

        path = Path(__file__).resolve().with_name("gated_tests_entry.py")
        spec = importlib.util.spec_from_file_location("gated_tests_entry", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.NATIVE_SUITES


def job_directory(header: dict, kind: str, lane: str, job_id: str) -> Path:
    """``$A/<kind root>/<lane>/<job_id>`` under the header's root (C21)."""
    spec = _kind(kind)
    match = _JOB_ID.match(job_id) if isinstance(job_id, str) else None
    if match is None or match["lane"] != lane:
        raise ValueError(f"job ID {job_id!r} is not <lane>.<label>.a<attempt> for lane {lane!r}")
    root = _text("root", header.get("root"))
    if not os.path.isabs(root):
        raise ValueError(f"the header root must be absolute, got {root!r}")
    return Path(root) / NEURAL_COMBAT / spec.root / lane / job_id


def entry_output_path(header: dict, kind: str, lane: str, job_id: str) -> Path | None:
    spec = _kind(kind)
    job_dir = job_directory(header, kind, lane, job_id)
    return None if spec.output is None else job_dir / spec.output


def _substitute(args, job_dir: Path) -> list[str]:
    """Replace the literal ``{job_dir}`` prefix of a whole argument with the job directory (C21). The token is
    refused anywhere else, and the path below it may not contain empty, ``.`` or ``..`` components."""
    out = []
    for arg in args:
        if not isinstance(arg, str):
            raise ValueError(f"entry arguments must be strings, got {arg!r}")
        if JOB_DIR_TOKEN not in arg:
            out.append(arg)
            continue
        if arg == JOB_DIR_TOKEN:
            out.append(str(job_dir))
            continue
        rest = arg[len(JOB_DIR_TOKEN) + 1:]
        if not arg.startswith(JOB_DIR_TOKEN + "/") or JOB_DIR_TOKEN in rest:
            raise ValueError(f"{JOB_DIR_TOKEN} may only begin a whole argument, got {arg!r}")
        if any(part in ("", ".", "..") for part in rest.split("/")):
            raise ValueError(f"the path below {JOB_DIR_TOKEN} must be plain, got {arg!r}")
        out.append(f"{job_dir}/{rest}")
    return out


def _flag_values(args, flags) -> list[tuple[str, str | None]]:
    """``(flag, value)`` for every occurrence of ``flags`` in ``args``, as ``--flag value`` or
    ``--flag=value``."""
    found = []
    for i, arg in enumerate(args):
        for flag in flags:
            if arg == flag:
                found.append((flag, args[i + 1] if i + 1 < len(args) else None))
            elif arg.startswith(flag + "="):
                found.append((flag + "=", arg[len(flag) + 1:]))
    return found


def check_scope(kind: str, scope: str, entry_args) -> None:
    """Refuse a scope the kind may not carry, and any ``--policy-scope``/``--batch-scope`` in the entry
    arguments that differs from the job's scope (``qual-*`` kinds are always ``qualification``)."""
    spec = _kind(kind)
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {', '.join(SCOPES)}, got {scope!r}")
    if scope not in spec.scopes:
        raise ValueError(f"a {kind} job may only have scope {' or '.join(spec.scopes)}, not {scope}")
    for flag, value in _flag_values(list(entry_args), SCOPE_FLAGS):
        if value != scope:
            raise ValueError(f"entry argument {flag.rstrip('=')} {value} in a job booked with scope {scope}")


def parse_runner_section(tokens) -> tuple[str, dict[str, str]]:
    """The caller's part of the runner argv (``--entry E [--env K=V ...]``). Every rendered flag is refused."""
    entry, env = None, {}
    tokens = list(tokens)
    i = 0
    while i < len(tokens):
        token = tokens[i]
        name, eq, inline = token.partition("=") if token.startswith("--") else (token, "", "")
        if name in ("--entry", "--env"):
            if eq:
                value, i = inline, i + 1
            elif i + 1 < len(tokens):
                value, i = tokens[i + 1], i + 2
            else:
                raise ValueError(f"{name} needs a value")
            if name == "--entry":
                if entry is not None:
                    raise ValueError("--entry given twice")
                entry = value
            else:
                key, sep, val = value.partition("=")
                if not sep or not key:
                    raise ValueError(f"--env must be KEY=VALUE, got {value!r}")
                if key in env:
                    raise ValueError(f"--env {key} given twice")
                env[key] = val
        elif name in RENDERED_FLAGS:
            raise ValueError(f"{name} is rendered by the supervisor from the ledger header; callers cannot pass it")
        else:
            raise ValueError(f"unknown runner option {token!r}; only --entry and --env are accepted")
    if entry is None:
        raise ValueError("--entry is required")
    return entry, env


def render_argv(header: dict, kind: str, lane: str, job_id: str, cpus: float, timeout: float, entry: str,
                env: dict, entry_args) -> list[str]:
    """The full runtime_container argv for a job (spec §8 "Registration"; C17, C21).

    ``python3.12 <root>/scripts/neural/runtime_container.py --profile --root --authority`` (from the header)
    ``--entry --output <job dir> --cpus --memory --timeout [--env K=V ...] -- <entry args>``, with the
    entry arguments' ``{job_dir}`` prefix substituted. Every kind with an entry output must name it exactly
    once, with its flag, as ``{job_dir}/<output>``. A gated selector is the selector alone (a key of
    ``gated_tests_entry.NATIVE_SUITES``) with ``--env SPIRE_LEARN_RUN_NATIVE_INTEGRATION=1``; the
    sampled-evidence flags are never rendered.
    """
    spec = _kind(kind)
    for key in ("profile", "root", "authority"):
        _text(key, header.get(key))
    cpus = _positive_finite("cpus", cpus)
    timeout = _positive_finite("timeout", timeout)
    job_dir = job_directory(header, kind, lane, job_id)
    if not isinstance(entry, str) or _ENTRY.fullmatch(entry) is None:
        raise ValueError(f"entry must be a simple <name>.py filename, got {entry!r}")
    if spec.entry is not None and entry != spec.entry:
        raise ValueError(f"a {kind} job runs {spec.entry}, not {entry}")
    if not isinstance(env, dict):
        raise ValueError("env must be a mapping")
    for key, value in env.items():
        if not isinstance(key, str) or _ENV_KEY.fullmatch(key) is None or not isinstance(value, str):
            raise ValueError(f"environment entries must be NAME=string, got {key!r}")
        if key in MANAGED_ENV:
            raise ValueError(f"{key} is set by the runner or the renderer, not the caller")
    entry_args = list(entry_args)
    if kind == "gated-selector":
        if env:
            raise ValueError("a gated selector takes no caller environment")
        if len(entry_args) != 1 or entry_args[0] not in native_suites():
            raise ValueError(f"a gated selector is exactly one NATIVE_SUITES selector, got {entry_args!r}")
        entry_argv = entry_args
        rendered_env = {NATIVE_INTEGRATION_ENV: "1"}
    else:
        entry_argv = _substitute(entry_args, job_dir)
        designated = str(job_dir / spec.output)
        found = _flag_values(entry_argv, OUTPUT_FLAGS)
        if found != [(spec.output_flag, designated)]:
            raise ValueError(f"a {kind} job names its output once, as {spec.output_flag} "
                             f"{JOB_DIR_TOKEN}/{spec.output}; got {found!r}")
        rendered_env = dict(env)
    root = header["root"]
    argv = ["python3.12", str(Path(root) / "scripts/neural/runtime_container.py"),
            "--profile", header["profile"], "--root", root, "--authority", header["authority"],
            "--entry", entry, "--output", str(job_dir), "--cpus", _fmt(cpus), "--memory", spec.memory,
            "--timeout", _fmt(timeout)]
    for key in sorted(rendered_env):
        argv += ["--env", f"{key}={rendered_env[key]}"]
    return argv + ["--", *entry_argv]


def normalize_expect(expect, scope: str) -> dict:
    """The record's ``expect`` block: parent SHA, batch seq, config SHA and round (each optional), plus the
    scope fixed at registration."""
    if not isinstance(expect, dict):
        raise ValueError("expect must be a mapping")
    unknown = set(expect) - set(EXPECT_KEYS)
    if unknown:
        raise ValueError(f"unknown expect keys {sorted(unknown)}; use {', '.join(EXPECT_KEYS)}")
    out = {key: None for key in EXPECT_KEYS}
    for key, value in expect.items():
        if value is None:
            continue
        if key in ("batch_seq", "round"):
            if isinstance(value, str) and value.isdigit():
                value = int(value)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"expect {key} must be a non-negative int, got {value!r}")
        elif not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            raise ValueError(f"expect {key} must be a lowercase SHA-256, got {value!r}")
        out[key] = value
    out["scope"] = scope
    return out


def _validate_expected_failure(value) -> dict | None:
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) != {"exit_code", "diagnostic"}
            or not isinstance(value["exit_code"], int) or isinstance(value["exit_code"], bool)
            or value["exit_code"] == 0 or not isinstance(value["diagnostic"], str) or not value["diagnostic"].strip()):
        raise ValueError(f"expected_failure must be {{exit_code: nonzero int, diagnostic: text}}, got {value!r}")
    return dict(value)


class JobSpec:
    """One job of a lane spec (plan Task 2 ``lane --spec``)."""

    FIELDS = ("lane", "label", "kind", "scope", "cpus", "timeout", "entry", "env", "args", "expect",
              "expected_failure", "attempt")

    def __init__(self, *, lane, label, kind, scope, cpus, timeout, entry, env=None, args=(), expect=None,
                 expected_failure=None, attempt=1):
        self.lane, self.label, self.kind, self.scope = lane, label, kind, scope
        self.cpus, self.timeout, self.entry = cpus, timeout, entry
        self.env = {} if env is None else env
        self.args = list(args) if isinstance(args, (list, tuple)) else args
        self.expect = {} if expect is None else expect
        self.expected_failure, self.attempt = expected_failure, attempt

    @classmethod
    def from_json(cls, obj, lane: str) -> "JobSpec":
        required = {"label", "kind", "scope", "cpus", "timeout", "entry", "args"}
        optional = {"env", "expect", "expected_failure", "attempt"}
        if not isinstance(obj, dict):
            raise ValueError(f"a lane job must be an object, got {obj!r}")
        missing, unknown = required - set(obj), set(obj) - required - optional
        if missing or unknown:
            raise ValueError(f"lane job {obj.get('label')!r}: missing {sorted(missing)}, unknown {sorted(unknown)}")
        return cls(lane=lane, **obj)

    def validate(self) -> None:
        for name in ("cpus", "timeout"):
            _positive_finite(name, getattr(self, name))
        if not isinstance(self.args, list) or not all(isinstance(a, str) for a in self.args):
            raise ValueError(f"job {self.label}: args must be a list of strings")
        if not isinstance(self.env, dict):
            raise ValueError(f"job {self.label}: env must be an object")


class Prepared:
    """A validated, rendered job, not yet booked."""

    def __init__(self, spec: JobSpec, header: dict):
        spec.validate()
        self.spec = spec
        self.header = header
        self.job_id = job_id(spec.lane, spec.label, spec.attempt)
        check_scope(spec.kind, spec.scope, spec.args)
        self.expect = normalize_expect(spec.expect, spec.scope)
        self.expected_failure = _validate_expected_failure(spec.expected_failure)
        self.runner_argv = render_argv(header, spec.kind, spec.lane, self.job_id, spec.cpus, spec.timeout,
                                       spec.entry, spec.env, spec.args)
        self.entry_argv = self.runner_argv[self.runner_argv.index("--") + 1:]
        self.job_dir = job_directory(header, spec.kind, spec.lane, self.job_id)
        self.entry_output = entry_output_path(header, spec.kind, spec.lane, self.job_id)
        self.bound = job_bound(spec.cpus, spec.timeout)


class HostIO:
    """The supervisor's I/O: Docker, the cgroup tree, the clock, sleep, process spawn, ``/proc`` start
    times, the runner exit files and the learner's git state. Every part is injectable for tests."""

    def __init__(self, *, docker=None, cgroup_root=Path("/sys/fs/cgroup"), clock=time.time, sleep=time.sleep):
        self._docker = docker
        self.cgroup_root = Path(cgroup_root)
        self.clock = clock
        self.sleep = sleep

    def docker(self, argv):
        if self._docker is not None:
            return self._docker(list(argv))
        try:
            return subprocess.run(list(argv), capture_output=True, text=True, timeout=DOCKER_TIMEOUT_S, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return subprocess.CompletedProcess(list(argv), -1, "", f"{type(exc).__name__}: {exc}")

    def read_cpu_s(self, container_id: str) -> float | None:
        """Cumulative CPU-s from the container's cgroup ``cpu.stat`` (systemd or cgroupfs layout)."""
        if not isinstance(container_id, str) or _CONTAINER_ID.fullmatch(container_id) is None:
            return None
        for relative in (f"system.slice/docker-{container_id}.scope/cpu.stat", f"docker/{container_id}/cpu.stat"):
            try:
                text = (self.cgroup_root / relative).read_text()
            except OSError:
                continue
            for line in text.splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] == "usage_usec" and parts[1].isdigit():
                    return int(parts[1]) / 1e6
            return None
        return None

    def spawn(self, argv, *, log_path: Path, exit_path: Path):
        return self._spawn_wrapped(argv, log_path=log_path, exit_path=exit_path)

    def _spawn_wrapped(self, argv, *, log_path: Path, exit_path: Path, env: dict | None = None):
        """Start ``argv`` in its own session under ``/bin/sh``, which records the exit status in
        ``exit_path`` (host-only), so a restarted supervisor can read the status of a runner it re-adopts."""
        script = ('"$@"; status=$?; printf "%s\\n" "$status" > "$SPIRE_LEARN_EXIT_PATH.tmp" '
                  '&& mv -f "$SPIRE_LEARN_EXIT_PATH.tmp" "$SPIRE_LEARN_EXIT_PATH"; exit "$status"')
        full_env = {**os.environ, **(env or {}), "SPIRE_LEARN_EXIT_PATH": str(exit_path)}
        with open(log_path, "ab") as log:
            return subprocess.Popen(["/bin/sh", "-c", script, "spire-learn-runner", *argv], stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, env=full_env, start_new_session=True,
                                    close_fds=True)

    def process_start(self, pid: int) -> str | None:
        """``<boot id>:<start ticks>`` of a live (non-zombie) process, or ``None``."""
        try:
            stat = Path(f"/proc/{int(pid)}/stat").read_text()
            boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        except (OSError, ValueError):
            return None
        fields = stat[stat.rindex(")") + 2:].split()
        if len(fields) < 20 or fields[0] in ("Z", "X", "x"):
            return None
        return f"{boot}:{fields[19]}"

    def read_exit(self, exit_path: Path) -> int | None:
        try:
            return int(Path(exit_path).read_text().strip())
        except (OSError, ValueError):
            return None

    def git_state(self, root: str) -> dict:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True, text=True,
                               check=True).stdout.splitlines()
        return {"head": head, "dirty": dirty}


def _write_exclusive(path: Path, data: str) -> None:
    """Create ``path`` with ``data`` atomically, refusing an existing file (link of a fsynced temporary)."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)
    _fsync_directory(path.parent)


def _replace_atomic(path: Path, data: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    _fsync_directory(path.parent)


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class _Job:
    """A job the monitor loop is watching."""

    def __init__(self, record: dict, handle=None):
        self.rec = record
        self.handle = handle
        self.done = False
        self.held = False

    @property
    def job_id(self) -> str:
        return self.rec["job_id"]


class Supervisor:
    """The only launch path for project containers (spec §8).

    Each job is validated and rendered (``prepare``), registered under the ledger lock (the exclusive host
    job record, then the booking), spawned after ``spawn_intent`` is persisted, and watched until its
    container's absence is proven: manifest ownership within ``manifest_window_s``, name → ID resolution,
    a persisted cgroup poll every ``poll_s``, kill and removal by ID past ``start + timeout + 300``. Then the
    end block is written and the job is charged under RS-C3. Ambiguity HALTs and holds the slot and bound.
    """

    def __init__(self, state_dir, *, cap_core_h: float = 700.0, io: HostIO | None = None, poll_s: float = POLL_S,
                 manifest_window_s: float = MANIFEST_WINDOW_S, max_wait_s: float | None = DEFAULT_MAX_WAIT_S):
        self.state_dir = Path(state_dir)
        self.cap = cap_core_h
        self.io = io if io is not None else HostIO()
        self.poll_s = poll_s
        self.manifest_window_s = manifest_window_s
        self.max_wait_s = max_wait_s
        self.ledger_path = self.state_dir / LEDGER_NAME
        self.jobs_dir = self.state_dir / JOBS_SUBDIR
        self.logs_dir = self.state_dir / LOGS_SUBDIR
        self._halt_reasons: set[str] = set()
        self._supervision_halts: set[str] = set()

    # -- ledger, records, HALT ---------------------------------------------------------------------

    def _ledger(self) -> Ledger:
        return Ledger.open(self.ledger_path, cap_core_h=self.cap, clock=self.io.clock)

    def _record_path(self, jid: str) -> Path:
        return self.jobs_dir / f"{jid}.json"

    def read_record(self, jid: str) -> dict:
        return json.loads(self._record_path(jid).read_text())

    def _records(self, lane: str | None = None) -> list[dict]:
        if not self.jobs_dir.is_dir():
            return []
        pattern = f"{lane}.*.json" if lane else "*.json"
        return [json.loads(p.read_text()) for p in sorted(self.jobs_dir.glob(pattern))]

    def _update_record(self, jid: str, mutate, ledger: Ledger | None = None) -> dict:
        """Apply ``mutate`` to the record and replace it atomically under the ledger lock. A record with an
        end block is final and never changes again."""
        if ledger is None:
            with self._ledger() as held:
                return self._update_record(jid, mutate, held)
        ledger._require_open()
        record = self.read_record(jid)
        if record.get("end") is not None:
            raise ValueError(f"job record {jid} is final (it has an end block)")
        mutate(record)
        _replace_atomic(self._record_path(jid), json.dumps(record, indent=1, sort_keys=True) + "\n")
        return record

    def _set(self, job: _Job, ledger: Ledger | None = None, **fields) -> None:
        job.rec = self._update_record(job.job_id, lambda rec: rec.update(fields), ledger)

    def _halt(self, reason: str) -> None:
        if reason in self._halt_reasons:
            return
        self._halt_reasons.add(reason)
        with self._ledger() as ledger:
            ledger.halt(reason)

    def _halt_supervision(self, reason: str) -> None:
        """A HALT for an ownership, cgroup, kill/rm or held-job problem (spec §8 "HALT"), as opposed to a lane
        rule (a failure, exhaustion or a C11 trip). It makes the command exit ``EXIT_HALTED``."""
        self._supervision_halts.add(reason)
        self._halt(reason)

    def _hold(self, job: _Job, kind: str, reason: str, *, orphan: bool = False) -> None:
        """HALT and hold: the job keeps its slot and its full bound until absence is proven (``recover``)."""
        self._halt_supervision(reason)
        with self._ledger() as ledger:
            if orphan and ledger.snapshot()["jobs"][job.job_id]["status"] != ORPHANED:
                ledger.mark_orphaned(job.rec["lane"], job.job_id, reason)
            self._set(job, ledger, phase="held", held_kind=kind, held_reason=reason)
        job.done = job.held = True

    # -- registration and spawn --------------------------------------------------------------------

    def header(self) -> dict:
        with self._ledger() as ledger:
            return ledger.header

    def prepare(self, spec: JobSpec, header: dict | None = None) -> Prepared:
        return Prepared(spec, header if header is not None else self.header())

    def register(self, prepared: Prepared) -> dict:
        """Under the ledger lock: refuse an existing record or job directory, run the start checks, create
        the record exclusively, then book the job. Raises ``ValueError`` or ``BudgetRefused``."""
        spec, jid = prepared.spec, prepared.job_id
        try:
            revision = self.io.git_state(prepared.header["root"])
        except Exception as exc:
            raise ValueError(f"cannot read the learner revision at {prepared.header['root']}: {exc}") from None
        with self._ledger() as ledger:
            if self._record_path(jid).exists():
                raise ValueError(f"job record {jid} exists; job IDs are never reused")
            if prepared.job_dir.exists() or prepared.job_dir.is_symlink():
                raise ValueError(f"job directory {prepared.job_dir} exists; every job gets a fresh one")
            ledger.check_start(spec.lane, jid, spec.cpus, spec.timeout)
            record = {
                "schema": JOB_SCHEMA, "job_id": jid, "lane": spec.lane, "label": spec.label, "attempt": spec.attempt,
                "kind": spec.kind, "scope": spec.scope, "entry": spec.entry, "env": dict(spec.env),
                "entry_args": list(spec.args), "entry_argv": prepared.entry_argv, "runner_argv": prepared.runner_argv,
                "job_dir": str(prepared.job_dir),
                "entry_output": None if prepared.entry_output is None else str(prepared.entry_output),
                "cpus": float(spec.cpus), "timeout_s": float(spec.timeout), "memory": _kind(spec.kind).memory,
                "bound_cpu_s": prepared.bound, "expect": prepared.expect, "revision": revision,
                "header": {k: prepared.header[k] for k in ("profile", "root", "authority")},
                "expected_failure": prepared.expected_failure, "registered_t": self.io.clock(),
                "phase": "registered", "spawn_intent": None, "runner": None, "manifest": None,
                "manifest_overdue": False, "deadline_t": None, "container": None, "polls": [],
                "poll_failed": False, "absence_t": None, "events": [], "held_kind": None, "held_reason": None,
                "end": None,
            }
            self.jobs_dir.mkdir(parents=True, exist_ok=True)
            _write_exclusive(self._record_path(jid), json.dumps(record, indent=1, sort_keys=True) + "\n")
            ledger.start_job(spec.lane, jid, spec.cpus, spec.timeout)
        return record

    def launch(self, jid: str) -> _Job:
        """Persist ``spawn_intent``, spawn the runner (outside the lock), then persist its PID and start time."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path, exit_path = self.logs_dir / f"{jid}.log", self.logs_dir / f"{jid}.exit"
        record = self._update_record(jid, lambda rec: rec.update(spawn_intent={"t": self.io.clock()},
                                                                  phase="spawning"))
        job = _Job(record)
        try:
            handle = self.io.spawn(record["runner_argv"], log_path=log_path, exit_path=exit_path)
        except Exception as exc:  # Popen itself failed: no process exists
            self._close_not_launched(job, None, f"spawn failed: {type(exc).__name__}: {exc}")
            return job
        start = self.io.process_start(handle.pid)
        job.handle = handle
        self._set(job, runner={"pid": handle.pid, "start_time": start, "spawned_t": self.io.clock(),
                               "log": str(log_path), "exit_file": str(exit_path)}, phase="spawned")
        return job

    # -- observation helpers -----------------------------------------------------------------------

    def _inspect(self, target: str) -> tuple[str, str | None, bool | None]:
        """``("present", id, running)``, ``("absent", None, None)`` or ``("error", None, None)``."""
        result = self.io.docker(["docker", "inspect", "--type", "container", "--format", INSPECT_FORMAT, target])
        if result.returncode == 0:
            parts = (result.stdout or "").split()
            if len(parts) == 2 and _CONTAINER_ID.fullmatch(parts[0]) and parts[1] in ("true", "false"):
                return "present", parts[0], parts[1] == "true"
            return "error", None, None
        if _NO_SUCH.search(result.stderr or ""):
            return "absent", None, None
        return "error", None, None

    def _runner_status(self, job: _Job) -> tuple[bool, int | None]:
        """``(alive, exit status)``; the status comes from the child handle or the spawn wrapper's exit file."""
        runner = job.rec["runner"]
        if job.handle is not None:
            code = job.handle.poll()
            return (True, None) if code is None else (False, code)
        exit_code = self.io.read_exit(runner["exit_file"])
        start = self.io.process_start(runner["pid"])
        if runner["start_time"] is None:
            alive = start is not None and exit_code is None
        else:
            alive = start is not None and start == runner["start_time"]
        return (True, None) if alive else (False, exit_code)

    def _read_json(self, path: Path):
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None, None
        try:
            return json.loads(data), hashlib.sha256(data).hexdigest()
        except ValueError:
            return "malformed", hashlib.sha256(data).hexdigest()

    def _read_manifest(self, job: _Job) -> tuple[str, object]:
        """``("absent", None)``, ``("ok", block)`` or ``("bad", reason)``: the manifest must name this job's
        directory (its ``SPIRE_LEARN_RUNNER_OUTPUT``), this job's CPUs, and an owned container name."""
        rec = job.rec
        data, sha = self._read_json(Path(rec["job_dir"]) / "manifest.json")
        if data is None:
            return "absent", None
        if not isinstance(data, dict):
            return "bad", "manifest.json is malformed"
        name = data.get("container_name")
        command = data.get("command")
        if not isinstance(command, list) or f"SPIRE_LEARN_RUNNER_OUTPUT={rec['job_dir']}" not in command:
            return "bad", "manifest.json names another job's directory"
        if not isinstance(name, str) or _CONTAINER_NAME.fullmatch(name) is None:
            return "bad", f"manifest.json names a container {name!r} outside {RUNTIME_PREFIX}<hex>"
        limits = data.get("limits") if isinstance(data.get("limits"), dict) else {}
        if limits.get("cpus") != rec["cpus"]:
            return "bad", f"manifest.json names {limits.get('cpus')!r} CPUs, not this job's {rec['cpus']}"
        try:
            started = parse_time(data.get("started_at"))
        except ValueError as exc:
            return "bad", f"manifest.json started_at: {exc}"
        return "ok", {"container_name": name, "started_t": started, "sha256": sha, "learner": data.get("learner"),
                      "read_t": self.io.clock()}

    # -- the per-job state machine -----------------------------------------------------------------

    def _tick(self, job: _Job) -> None:
        now = self.io.clock()
        for phase, step in (("spawned", self._tick_spawned), ("named", self._tick_named),
                            ("owned", self._tick_owned), ("absent", self._tick_absent)):
            if not job.done and job.rec["phase"] == phase:
                step(job, now)

    def _tick_spawned(self, job: _Job, now: float) -> None:
        jid = job.job_id
        state, value = self._read_manifest(job)
        if state == "absent":
            alive, code = self._runner_status(job)
            if alive:
                if now - job.rec["runner"]["spawned_t"] > self.manifest_window_s and not job.rec["manifest_overdue"]:
                    self._set(job, manifest_overdue=True)
                    self._halt_supervision(f"job {jid}: no manifest.json within {self.manifest_window_s:g} s of spawn; "
                               "its slot and bound stay booked")
                return
            state, value = self._read_manifest(job)  # the runner may have written it just before exiting
            if state == "absent":
                # Positive proof of no launch: the runner writes manifest.json before creating a container.
                self._close_not_launched(job, code, "the runner exited without writing manifest.json")
                return
        if state == "bad":
            self._hold(job, "ambiguous_manifest", f"job {jid}: {value}")
            return
        self._set(job, manifest=value, deadline_t=value["started_t"] + job.rec["timeout_s"] + CLEANUP_TAIL_S,
                  phase="named")

    def _tick_named(self, job: _Job, now: float) -> None:
        jid, name = job.job_id, job.rec["manifest"]["container_name"]
        state, cid, _ = self._inspect(name)
        if state == "present":
            self._set(job, container={"id": cid, "resolved_t": now}, phase="owned")
            return
        alive, code = self._runner_status(job)
        if state == "error" or alive:
            if now > job.rec["deadline_t"]:
                self._hold(job, "unresolved_name", f"job {jid}: container {name} never resolved to an ID by its "
                                                   "deadline")
            return
        final, _ = self._read_json(Path(job.rec["job_dir"]) / "manifest-final.json")
        if isinstance(final, dict) and final.get("container_removed") is True:
            self._finalize(job, absence_t=now, code=code)
        else:
            self._hold(job, "unresolved_name", f"job {jid}: container {name} never resolved and the final "
                                               "manifest does not prove its removal")

    def _tick_owned(self, job: _Job, now: float) -> None:
        jid, cid = job.job_id, job.rec["container"]["id"]
        state, _, running = self._inspect(cid)
        if state == "absent":
            self._set(job, absence_t=now, phase="absent")
            return
        if state == "present" and running:
            cpu = self.io.read_cpu_s(cid)
            if cpu is not None:
                self._set(job, polls=job.rec["polls"] + [[now, cpu]])
            else:
                again, _, still_running = self._inspect(cid)
                if again == "absent":
                    self._set(job, absence_t=now, phase="absent")
                    return
                if again == "present" and still_running:
                    self._set(job, poll_failed=True)
                    self._halt_supervision(f"job {jid}: the cgroup read of running owned container {cid} failed")
        if now > job.rec["deadline_t"]:
            self._enforce_deadline(job, now)

    def _enforce_deadline(self, job: _Job, now: float) -> None:
        jid, cid = job.job_id, job.rec["container"]["id"]
        events = list(job.rec["events"])
        failures = []
        state, _, running = self._inspect(cid)
        if state == "absent":
            self._set(job, absence_t=now, phase="absent")
            return
        if state != "present" or running:
            killed = self.io.docker(["docker", "kill", cid])
            events.append({"t": now, "event": "kill", "returncode": killed.returncode})
            if killed.returncode != 0 and not (_NO_SUCH.search(killed.stderr or "")
                                               or _NOT_RUNNING.search(killed.stderr or "")):
                failures.append(f"docker kill {cid} failed: {(killed.stderr or '').strip()}")
        removed = self.io.docker(["docker", "rm", "-f", cid])
        events.append({"t": now, "event": "rm", "returncode": removed.returncode})
        if removed.returncode != 0 and not _NO_SUCH.search(removed.stderr or ""):
            failures.append(f"docker rm -f {cid} failed: {(removed.stderr or '').strip()}")
        state, _, _ = self._inspect(cid)
        self._set(job, events=events)
        if failures:
            self._halt_supervision(f"job {jid}: past its deadline, " + "; ".join(failures))
        if state == "absent":
            self._set(job, absence_t=self.io.clock(), phase="absent")
            return
        self._hold(job, "orphan", f"job {jid}: container {cid} outlived its deadline and is still present"
                   + (" (" + "; ".join(failures) + ")" if failures else ""), orphan=True)

    def _tick_absent(self, job: _Job, now: float) -> None:
        alive, code = self._runner_status(job)
        limit = max(job.rec["deadline_t"] or now, job.rec["absence_t"]) + RUNNER_EXIT_GRACE_S
        if alive and now <= limit:
            return  # let the runner finish its final manifest
        self._finalize(job, absence_t=job.rec["absence_t"], code=None if alive else code)

    # -- ending a job ------------------------------------------------------------------------------

    def _digest_outputs(self, rec: dict) -> tuple[dict, list]:
        """SHA-256 of every regular file under the entry output path, read from the job directory and keyed by
        the path relative to it. Symlinks and other non-regular entries are listed as errors."""
        if rec["entry_output"] is None:
            return {}, []
        job_dir, output = Path(rec["job_dir"]), Path(rec["entry_output"])
        digests, errors = {}, []
        if output.is_symlink():
            return {}, [f"{output.relative_to(job_dir)} is a symlink"]
        if output.is_file():
            return {output.relative_to(job_dir).as_posix(): _sha256_file(output)}, []
        if not output.is_dir():
            return {}, [f"{output.relative_to(job_dir)} is missing"]
        for dirpath, dirnames, filenames in os.walk(output):
            for name in sorted(dirnames):
                if (Path(dirpath) / name).is_symlink():
                    errors.append(f"{(Path(dirpath) / name).relative_to(job_dir)} is a symlink")
            for name in sorted(filenames):
                path = Path(dirpath) / name
                rel = path.relative_to(job_dir).as_posix()
                if path.is_symlink() or not path.is_file():
                    errors.append(f"{rel} is not a regular file")
                else:
                    digests[rel] = _sha256_file(path)
        return dict(sorted(digests.items())), errors

    def _finalize(self, job: _Job, *, absence_t: float, code: int | None) -> None:
        """Absence is proven: write the end block, then reconcile the job at its RS-C3 charge."""
        rec = job.rec
        job_dir = Path(rec["job_dir"])
        final, final_sha = self._read_json(job_dir / "manifest-final.json")
        final = final if isinstance(final, dict) else None
        post = (job_dir / "manifest-post.json").exists()
        removal_proven = final is not None and final.get("container_removed") is True
        end_t = absence_t
        if removal_proven:
            try:
                end_t = parse_time(final.get("ended_at"))
            except ValueError:
                removal_proven = False
        started = rec["manifest"]["started_t"] if rec["manifest"] else None
        id_confirmed = rec["container"] is not None
        polls = [(float(t), float(cpu)) for t, cpu in rec["polls"]]
        charge = None
        if started is not None:
            for end in dict.fromkeys((end_t, absence_t)):
                try:
                    charge = measured_charge(rec["cpus"], started, end, polls, id_confirmed, rec["poll_failed"])
                    end_t = end
                    break
                except ValueError:
                    continue
        peak = verified_peak(polls, id_confirmed)
        charged = charge if charge is not None else max(rec["bound_cpu_s"], peak or 0.0)
        learner_start = rec["manifest"]["learner"] if rec["manifest"] else None
        learner_end = final.get("learner") if final else None
        learner_changed = final.get("learner_changed") if final else None
        learner_clean = (isinstance(learner_start, dict) and isinstance(learner_end, dict)
                         and learner_start.get("dirty") == [] and learner_end.get("dirty") == []
                         and bool(learner_start.get("head")) and learner_start.get("head") == learner_end.get("head")
                         and learner_changed is False)
        final_exit = final.get("exit_status") if final else None
        runner_success = (code == 0 and final_exit == 0 and type(final_exit) is int and not post and learner_clean)
        digests, digest_errors = self._digest_outputs(rec)
        status = "success" if runner_success else "failed"
        end = {
            "t": self.io.clock(), "status": status, "runner_success": runner_success, "process_exit": code,
            "manifest_final_sha256": final_sha, "final_exit_status": final_exit, "manifest_post_present": post,
            "learner_start": learner_start, "learner_end": learner_end, "learner_changed": learner_changed,
            "learner_clean": learner_clean,
            "container_removed": final.get("container_removed") if final else None,
            "removal_proven": removal_proven, "absence_t": absence_t, "charge_end_t": end_t,
            "id_confirmed": id_confirmed, "charge_cpu_s": charge, "verified_peak_cpu_s": peak,
            "charged_cpu_s": charged, "digests": digests, "digest_errors": digest_errors,
        }
        with self._ledger() as ledger:
            self._set(job, ledger, phase="ended", end=end)
            ledger.end_job(rec["lane"], job.job_id, charge, status,
                           verified_peak_cpu_s=peak if charge is None else None)
        job.done = True

    def _close_not_launched(self, job: _Job, code: int | None, why: str) -> None:
        end = {"t": self.io.clock(), "status": "not_launched", "runner_success": False, "process_exit": code,
               "why": why, "charge_cpu_s": 0.0, "charged_cpu_s": 0.0, "digests": {}, "digest_errors": []}
        with self._ledger() as ledger:
            self._set(job, ledger, phase="ended", end=end)
            ledger.end_job(job.rec["lane"], job.job_id, 0.0, "not_launched")
        job.done = True

    # -- unowned containers ------------------------------------------------------------------------

    def _check_unowned(self) -> None:
        """HALT on a ``spire-learn-runtime-*`` container that no live job owns. The containers are listed
        before the owners are read, so a container made by a job registered after the listing cannot appear;
        a candidate is re-inspected, so one that vanished meanwhile (its job reconciled) is ignored."""
        result = self.io.docker(["docker", "ps", "-a", "--no-trunc", "--filter", f"name={RUNTIME_PREFIX}",
                                 "--format", "{{.ID}} {{.Names}}"])
        if result.returncode != 0:
            detail = (result.stderr or "").strip()
            self._halt_supervision(f"docker ps failed, so container ownership cannot be checked: {detail}")
            return
        listed = []
        for line in (result.stdout or "").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("/").startswith(RUNTIME_PREFIX):
                listed.append((parts[0], parts[1].lstrip("/")))
        if not listed:
            return
        names, ids = set(), set()
        with self._ledger() as ledger:
            live = [jid for jid, j in ledger.snapshot()["jobs"].items() if j["status"] in LIVE_STATES]
        for jid in live:
            try:
                rec = self.read_record(jid)
            except (OSError, ValueError):
                continue
            if rec.get("container"):
                ids.add(rec["container"]["id"])
            if rec.get("manifest"):
                names.add(rec["manifest"]["container_name"])
            else:
                data, _ = self._read_json(Path(rec["job_dir"]) / "manifest.json")
                if isinstance(data, dict) and isinstance(data.get("container_name"), str):
                    names.add(data["container_name"])
        for cid, name in listed:
            if name in names or cid in ids:
                continue
            if self._inspect(cid)[0] == "absent":
                continue
            self._halt_supervision(f"unowned runtime container {name} ({cid}) is present")

    # -- lanes -------------------------------------------------------------------------------------

    def _lane_limits(self, lane: str, stop, abandon) -> tuple[int | None, float | None]:
        stop, abandon = validate_lane_limits(stop, abandon)
        with self._ledger() as ledger:
            record = ledger.snapshot()["lanes"].get(lane) or {}
        stored_stop, stored_abandon = record.get("stop_censored_at"), record.get("abandon_cpu_s_per_run")
        if stop is not None and stored_stop is not None and stop != stored_stop:
            raise ValueError(f"lane {lane}: stop_censored_at {stop} differs from the admitted {stored_stop}")
        if abandon is not None and stored_abandon is not None and abandon != stored_abandon:
            raise ValueError(f"lane {lane}: abandon_cpu_s_per_run {abandon} differs from the admitted {stored_abandon}")
        return (stop if stop is not None else stored_stop, abandon if abandon is not None else stored_abandon)

    def _limit_trip(self, lane: str, limits) -> str | None:
        """C11, after each reconciliation: the lane's censored runs (summed over its successful gameplay
        chunks' ``summary.json`` aggregates) reaching ``stop_censored_at``, or its reconciled CPU-s per
        completed run exceeding ``abandon_cpu_s_per_run``."""
        stop, abandon = limits
        if stop is None and abandon is None:
            return None
        censored = runs = 0
        for rec in self._records(lane):
            end = rec.get("end")
            if not end or end["status"] != "success" or not _kind(rec["kind"]).gameplay:
                continue
            try:
                aggregates = json.loads((Path(rec["entry_output"]) / "summary.json").read_text())["aggregates"]
                counts, count = aggregates["censored"], aggregates["runs"]
                if (not isinstance(counts, dict) or not isinstance(count, int) or count < 0
                        or not all(isinstance(v, int) and v >= 0 for v in counts.values())):
                    raise ValueError("bad aggregates")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                return f"lane {lane}: the summary of {rec['job_id']} cannot be read for the C11 rules ({exc})"
            censored += sum(counts.values())
            runs += count
        if stop is not None and censored >= stop:
            return f"lane {lane}: {censored} censored runs reach the STOP at {stop} (C11)"
        if abandon is not None and runs > 0:
            with self._ledger() as ledger:
                spent = ledger.reconciled_cpu_s(lane)
            if spent / runs > abandon:
                return (f"lane {lane}: abandon, {spent / runs:.1f} CPU-s per completed run exceeds "
                        f"{abandon:g} (C11)")
        return None

    def _expected_failure_matches(self, rec: dict) -> bool:
        declared, end = rec["expected_failure"], rec["end"]
        if end["status"] != "failed" or end.get("manifest_post_present"):
            return False
        observed = end["process_exit"] if end["process_exit"] is not None else end.get("final_exit_status")
        if observed != declared["exit_code"] or end.get("final_exit_status") != declared["exit_code"]:
            return False
        texts = []
        for path in (Path(rec["job_dir"]) / "stderr.txt", Path(rec["job_dir"]) / "stdout.txt",
                     Path((rec.get("runner") or {}).get("log") or "/nonexistent")):
            try:
                with open(path, "rb") as handle:
                    texts.append(handle.read(16 << 20).decode("utf-8", errors="replace"))
            except OSError:
                continue
        return any(declared["diagnostic"] in text for text in texts)

    def _outcome(self, job: _Job) -> str:
        if job.held:
            return "held"
        rec = job.rec
        status = rec["end"]["status"]
        if rec["expected_failure"] is not None:
            if status == "success":
                return "unexpected_success"
            return "expected_failure" if self._expected_failure_matches(rec) else "expected_failure_mismatch"
        return {"success": "success", "not_launched": "not_launched"}.get(status, "failed")

    def _blocked_by_held(self) -> bool:
        with self._ledger() as ledger:
            jobs = ledger.snapshot()["jobs"]
        for jid, job in jobs.items():
            if job["status"] == ORPHANED:
                return True
            if job["status"] == RUNNING:
                try:
                    if self.read_record(jid)["phase"] == "held":
                        return True
                except (OSError, ValueError, KeyError):
                    return True
        return False

    def _lane_exhausted(self, lane: str, bound: float) -> bool:
        with self._ledger() as ledger:
            record = ledger.snapshot()["lanes"].get(lane)
            if record is None:
                return False
            return ledger.reconciled_cpu_s(lane) + bound > record["reservation_core_h"] * CORE_H_CPU_S

    def run_job(self, spec: JobSpec) -> dict:
        return self.run_lane(spec.lane, [spec])

    def run_lane(self, lane: str, specs, *, spare: JobSpec | None = None, parallel: int = 1,
                 stop_censored_at=None, abandon_cpu_s_per_run=None) -> dict:
        """Run ``specs`` in order, one or two at a time, under the lane rules (plan Task 2 ``lane``; C11,
        C26, ruling T1-C3). Returns ``{"lane", "exit", "stop", "jobs": [{label, job_id, outcome, ...}]}``."""
        result = {"lane": lane, "exit": None, "stop": None, "jobs": []}
        supervision_before = set(self._supervision_halts)
        try:
            if parallel not in (1, 2):
                raise ValueError("parallel must be 1 or 2 (at most two live jobs)")
            specs = list(specs)
            everything = specs + ([spare] if spare is not None else [])
            if not specs:
                raise ValueError("a lane needs at least one job")
            if any(not isinstance(s, JobSpec) or s.lane != lane for s in everything):
                raise ValueError(f"every job must belong to lane {lane}")
            labels = [(s.label, s.attempt) for s in everything]
            if len(set(labels)) != len(labels):
                raise ValueError("labels repeat within the lane spec")
            header = self.header()
            prepared = [self.prepare(s, header) for s in specs]
            spare_prepared = self.prepare(spare, header) if spare is not None else None
            limits = self._lane_limits(lane, stop_censored_at, abandon_cpu_s_per_run)
        except (ValueError, BudgetRefused) as exc:
            result.update(exit=EXIT_USAGE, stop=str(exc))
            return result

        entries = {}

        def entry(p: Prepared) -> dict:
            if p.job_id not in entries:
                entries[p.job_id] = {"label": p.spec.label, "job_id": p.job_id, "kind": p.spec.kind,
                                     "outcome": "not_started", "charge_cpu_s": None}
            return entries[p.job_id]

        for p in prepared:
            entry(p)
        queue = list(prepared)
        active: dict[str, _Job] = {}
        spare_used = False
        stop_exit = None
        pending_halt = None
        wait_since = None

        def stop(code: int, reason: str) -> None:
            nonlocal stop_exit
            if stop_exit is None:
                stop_exit = code
                result["stop"] = reason

        self._check_unowned()
        while True:
            while stop_exit is None and pending_halt is None and queue and len(active) < parallel:
                p = queue[0]
                try:
                    self.register(p)
                except ValueError as exc:
                    queue.pop(0)
                    entry(p)["outcome"] = "refused"
                    stop(EXIT_USAGE, str(exc))
                    break
                except BudgetRefused as exc:
                    if "duplicate_job" in exc.codes or "invalid" in exc.codes:
                        queue.pop(0)
                        entry(p)["outcome"] = "refused"
                        stop(EXIT_USAGE, str(exc))
                    elif exc.wait and not ({"halt", "cap_reached"} & set(exc.codes)):
                        if not active and self._blocked_by_held():
                            queue.pop(0)
                            entry(p)["outcome"] = "refused"
                            stop(EXIT_REFUSED, f"{exc} (the room is held by orphaned or held jobs; recover first)")
                        else:
                            now = self.io.clock()
                            wait_since = now if wait_since is None else wait_since
                            if self.max_wait_s is not None and now - wait_since > self.max_wait_s:
                                queue.pop(0)
                                entry(p)["outcome"] = "refused"
                                stop(EXIT_REFUSED, f"{exc} (waited {now - wait_since:.0f} s)")
                    elif "lane_reservation" in exc.codes and self._lane_exhausted(lane, p.bound) and not (
                            {"halt", "cap_reached", "global_cap"} & set(exc.codes)):
                        queue.pop(0)
                        entry(p)["outcome"] = "refused_lane_exhausted"
                        reason = (f"lane {lane} is at its reservation: job {p.job_id} (bound {p.bound:.0f} CPU-s) "
                                  "no longer fits after the lane's reconciled spend")
                        pending_halt = reason  # T1-C3: HALT once the running siblings are reconciled
                        result["stop"] = result["stop"] or reason
                    else:
                        queue.pop(0)
                        entry(p)["outcome"] = "refused"
                        stop(EXIT_REFUSED, str(exc))
                    break
                queue.pop(0)
                wait_since = None
                job = self.launch(p.job_id)
                entry(p)["outcome"] = "running"
                if job.done:  # the spawn itself failed
                    active[p.job_id] = job
                    break
                active[p.job_id] = job
            finished = [jid for jid, job in active.items() if job.done]
            if not finished:
                if not active:
                    if pending_halt is not None:
                        self._halt(pending_halt)
                        stop(EXIT_LANE_EXHAUSTED, pending_halt)
                        pending_halt = None
                    if stop_exit is not None or not queue:
                        break
                self.io.sleep(self.poll_s)
                self._check_unowned()
                for job in list(active.values()):
                    self._tick(job)
                finished = [jid for jid, job in active.items() if job.done]
            for jid in finished:
                job = active.pop(jid)
                outcome = self._outcome(job)
                item = entries[jid]
                item["outcome"] = outcome
                item["charge_cpu_s"] = (job.rec.get("end") or {}).get("charged_cpu_s")
                if outcome == "held":
                    stop(EXIT_HALTED, job.rec["held_reason"])
                    continue
                trip = self._limit_trip(lane, limits)  # C11, after every reconciliation
                if trip:
                    self._halt(trip)
                    stop(EXIT_LIMIT_TRIP, trip)
                if outcome in ("success", "expected_failure"):
                    pass
                elif outcome in ("unexpected_success", "expected_failure_mismatch"):
                    reason = f"lane {lane}: job {jid} did not fail as declared ({outcome})"
                    self._halt(reason)
                    stop(EXIT_JOB_FAILED, reason)
                elif spare_prepared is not None and not spare_used and stop_exit is None:
                    spare_used = True
                    entry(spare_prepared)
                    queue.append(spare_prepared)
                else:
                    reason = (f"lane {lane}: second failure ({jid})" if spare_prepared is not None
                              else f"lane {lane}: job {jid} failed ({outcome})")
                    self._halt(reason)
                    stop(EXIT_JOB_FAILED, reason)
        if pending_halt is not None:
            self._halt(pending_halt)
            stop(EXIT_LANE_EXHAUSTED, pending_halt)
        supervision = sorted(self._supervision_halts - supervision_before)
        if supervision:  # an ownership or cleanup HALT outranks the lane's own stop
            stop_exit = EXIT_HALTED
            result["stop"] = "; ".join(supervision + ([result["stop"]] if result["stop"] else []))
        result["exit"] = EXIT_OK if stop_exit is None else stop_exit
        result["jobs"] = list(entries.values())
        result["halted"] = (self.state_dir / HALT_NAME).exists()
        return result

    # -- recovery ----------------------------------------------------------------------------------

    def recover(self) -> dict:
        """Re-adopt or reconcile every unfinished job after a supervisor restart (spec §8 "Recovery")."""
        result = {"exit": None, "jobs": [], "stop": None}
        halts_before = set(self._halt_reasons)
        with self._ledger() as ledger:
            booked = ledger.snapshot()["jobs"]
        records = {rec["job_id"]: rec for rec in self._records()}
        adopted: list[_Job] = []
        for jid, rec in records.items():
            lj = booked.get(jid)
            job = _Job(rec)
            if rec["end"] is not None:
                if lj is not None and lj["status"] in LIVE_STATES:  # died between the end block and end_job
                    end = rec["end"]
                    with self._ledger() as ledger:
                        ledger.end_job(rec["lane"], jid, end.get("charge_cpu_s"), end["status"],
                                       verified_peak_cpu_s=end.get("verified_peak_cpu_s")
                                       if end.get("charge_cpu_s") is None else None)
                    result["jobs"].append({"job_id": jid, "action": "reconciled from its end block"})
                continue
            if lj is None:
                if rec["spawn_intent"] is None:
                    end = {"t": self.io.clock(), "status": "never_booked", "runner_success": False,
                           "charge_cpu_s": 0.0, "charged_cpu_s": 0.0, "digests": {}, "digest_errors": []}
                    self._update_record(jid, lambda r: r.update(phase="ended", end=end))
                    result["jobs"].append({"job_id": jid, "action": "never booked"})
                else:
                    self._halt(f"job {jid}: a spawn_intent with no booking in the ledger")
                continue
            if lj["status"] == RECONCILED:
                self._halt(f"job {jid}: reconciled in the ledger but its record has no end block")
                continue
            if rec["spawn_intent"] is None:
                self._close_not_launched(job, None, "recover: no spawn_intent, so no runner was started")
                result["jobs"].append({"job_id": jid, "action": "closed at 0 (no spawn_intent)"})
                continue
            if rec["runner"] is None:
                reason = (f"job {jid}: spawn_intent without a recorded runner PID; its slot and bound stay booked "
                          "until the controller proves no process or container names its directory")
                if rec["phase"] != "held":
                    self._hold(job, "no_pid", reason)
                else:
                    self._halt(reason)
                result["jobs"].append({"job_id": jid, "action": "held (spawn_intent without PID)"})
                continue
            if rec["phase"] == "held":
                kind = rec["held_kind"]
                if kind == "orphan" and rec["container"]:
                    self._set(job, phase="owned")
                elif kind == "unresolved_name" and rec["manifest"]:
                    self._set(job, phase="named")
                else:
                    self._halt(rec["held_reason"])
                    result["jobs"].append({"job_id": jid, "action": "still held"})
                    continue
            elif rec["phase"] in ("registered", "spawning"):
                self._halt(f"job {jid}: phase {rec['phase']} with a recorded runner is ambiguous")
                continue
            adopted.append(job)
            result["jobs"].append({"job_id": jid, "action": f"re-adopted ({job.rec['phase']})"})
        for jid, lj in booked.items():
            if lj["status"] in LIVE_STATES and jid not in records:
                self._halt(f"job {jid}: booked in the ledger without a host job record")
        self._check_unowned()
        active = {job.job_id: job for job in adopted}
        outcomes = {}
        first = True
        while active:
            if not first:
                self.io.sleep(self.poll_s)
                self._check_unowned()
            first = False
            for job in list(active.values()):
                self._tick(job)
                if job.done:
                    outcomes[job.job_id] = "held" if job.held else job.rec["end"]["status"]
                    del active[job.job_id]
        result["outcomes"] = outcomes
        new_halts = self._halt_reasons - halts_before
        result["exit"] = EXIT_HALTED if new_halts else EXIT_OK
        result["stop"] = "; ".join(sorted(new_halts)) or None
        result["halted"] = (self.state_dir / HALT_NAME).exists()
        return result

    # -- status ------------------------------------------------------------------------------------

    def status(self) -> dict:
        with self._ledger() as ledger:
            snap = ledger.snapshot()
            lanes = {name: {**lane, "reconciled_cpu_s": ledger.reconciled_cpu_s(name),
                            "running_exposure_cpu_s": ledger.running_exposure_cpu_s(name)}
                     for name, lane in snap["lanes"].items()}
            out = {
                "base_cap_core_h": snap["header"]["cap_core_h"], "cap_core_h": ledger.cap_core_h,
                "cap_reached": snap["cap_reached"], "stage_b_routed": snap["stage_b_routed"],
                "cap_raise": snap["cap_raise"], "halted": ledger.halted,
                "reconciled_cpu_s": ledger.reconciled_cpu_s(),
                "running_exposure_cpu_s": ledger.running_exposure_cpu_s(),
                "committed_cpu_s": ledger.committed_cpu_s(), "lanes": lanes,
                "live_jobs": sorted(jid for jid, j in snap["jobs"].items() if j["status"] in LIVE_STATES),
            }
        halt_path = self.state_dir / HALT_NAME
        out["halt"] = halt_path.read_text().strip() if halt_path.exists() else None
        charges, mismatches = [], []
        for jid, job in snap["jobs"].items():
            if job["status"] != RECONCILED:
                continue
            try:
                charged = self.read_record(jid)["end"]["charged_cpu_s"]
            except (OSError, ValueError, KeyError, TypeError):
                mismatches.append(jid)
                continue
            charges.append(charged)
            if charged != job["charge_cpu_s"]:
                mismatches.append(jid)
        out["record_charges_cpu_s"] = math.fsum(charges)
        out["record_mismatches"] = sorted(mismatches)
        out["consistent"] = not mismatches and math.isclose(out["record_charges_cpu_s"], out["reconciled_cpu_s"],
                                                            rel_tol=0, abs_tol=1e-6)
        return out


# -- CLI -----------------------------------------------------------------------------------------------


def load_lane_spec(path: Path, lane_arg: str | None = None):
    """A lane spec file: a JSON list of jobs (with ``--lane``), or an object ``{lane, jobs, spare?,
    parallel?, stop_censored_at?, abandon_cpu_s_per_run?}`` where ``spare`` names one of the jobs."""
    data = json.loads(Path(path).read_text())
    options = {"spare": None, "parallel": 1, "stop_censored_at": None, "abandon_cpu_s_per_run": None}
    if isinstance(data, list):
        if not lane_arg:
            raise ValueError("a list lane spec needs --lane")
        lane, jobs = lane_arg, data
    elif isinstance(data, dict):
        unknown = set(data) - {"lane", "jobs", *options}
        if unknown or "lane" not in data or "jobs" not in data:
            raise ValueError(f"a lane spec object needs lane and jobs; unknown keys {sorted(unknown)}")
        lane, jobs = data["lane"], data["jobs"]
        if lane_arg and lane_arg != lane:
            raise ValueError(f"--lane {lane_arg} differs from the spec's lane {lane}")
        options.update({key: data[key] for key in options if key in data})
    else:
        raise ValueError("a lane spec is a list or an object")
    if not isinstance(jobs, list):
        raise ValueError("jobs must be a list")
    specs = [JobSpec.from_json(obj, lane) for obj in jobs]
    spare = None
    if options["spare"] is not None:
        matches = [s for s in specs if s.label == options["spare"]]
        if len(matches) != 1:
            raise ValueError(f"spare {options['spare']!r} must name exactly one job of the spec")
        spare = matches[0]
        specs = [s for s in specs if s is not spare]
    if not isinstance(options["parallel"], int) or isinstance(options["parallel"], bool):
        raise ValueError("parallel must be 1 or 2")
    return lane, specs, spare, options


def _parse_expect(items) -> dict:
    out = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or key in out:
            raise ValueError(f"--expect must be KEY=VALUE with distinct keys, got {item!r}")
        out[key] = value
    return out


def _build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--state-dir", help=f"host state directory (default {DEFAULT_STATE_DIR})")
    common.add_argument("--cap", type=float, default=700.0, help="the ledger's base cap in core-h (default 700)")
    parser = argparse.ArgumentParser(prog="cpu_budget.py", description="RUN-SEARCH budget ledger and supervisor")
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", parents=[common], help="write the ledger header once (C10)")
    init.add_argument("--profile", required=True)
    init.add_argument("--root", required=True)
    init.add_argument("--authority", required=True)
    admit = sub.add_parser("admit-lane", parents=[common])
    admit.add_argument("--name", required=True)
    admit.add_argument("--reservation", type=float, required=True, help="core-h")
    admit.add_argument("--stop-censored-at", type=int)
    admit.add_argument("--abandon-cpu-s-per-run", type=float)
    close = sub.add_parser("close-lane", parents=[common])
    close.add_argument("--name", required=True)
    routed = sub.add_parser("set-stage-b-routed", parents=[common])
    routed.add_argument("--reason", required=True)
    cap = sub.add_parser("set-cap", parents=[common], help="raise the cap once to at most 750 core-h (C1)")
    cap.add_argument("--core-h", type=float, required=True)
    cap.add_argument("--reason", required=True)
    clear = sub.add_parser("clear-halt", parents=[common])
    clear.add_argument("--reason", required=True)
    sub.add_parser("status", parents=[common])
    sub.add_parser("recover", parents=[common])
    run = sub.add_parser("run", parents=[common],
                         usage="cpu_budget.py run --lane L --label X --kind K --scope S --cpus C --timeout T "
                               "[--expect K=V ...] -- --entry E [--env K=V ...] -- <entry args>")
    run.add_argument("--lane", required=True)
    run.add_argument("--label", required=True)
    run.add_argument("--kind", required=True, choices=tuple(KINDS))
    run.add_argument("--scope", required=True, choices=SCOPES)
    run.add_argument("--cpus", type=float, required=True)
    run.add_argument("--timeout", type=float, required=True)
    run.add_argument("--attempt", type=int, default=1)
    run.add_argument("--expect", action="append", metavar="KEY=VALUE")
    run.add_argument("--expected-failure-exit", type=int)
    run.add_argument("--expected-failure-diagnostic")
    lane = sub.add_parser("lane", parents=[common])
    lane.add_argument("--spec", required=True, type=Path)
    lane.add_argument("--lane")
    return parser


def main(argv=None, *, io: HostIO | None = None, poll_s: float = POLL_S,
         manifest_window_s: float = MANIFEST_WINDOW_S) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    runner_section = entry_args = None
    try:
        if argv[:1] == ["run"]:
            if argv.count("--") < 2:
                parser.error("run needs: <options> -- --entry E [--env K=V ...] -- <entry args>")
            cut = argv.index("--")
            rest = argv[cut + 1:]
            cut2 = rest.index("--")
            runner_section, entry_args = rest[:cut2], rest[cut2 + 1:]
            argv = argv[:cut]
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    state_dir = Path(os.path.expanduser(args.state_dir or DEFAULT_STATE_DIR))
    ledger_path = state_dir / LEDGER_NAME

    def emit(value) -> None:
        print(json.dumps(value, indent=1, sort_keys=True))

    try:
        if args.command == "init":
            state_dir.mkdir(parents=True, exist_ok=True)
            with Ledger.open(ledger_path, cap_core_h=args.cap) as ledger:
                ledger.init(profile=args.profile, root=args.root, authority=args.authority)
                emit({"init": ledger.header})
            return EXIT_OK
        if args.command in ("admit-lane", "close-lane", "set-stage-b-routed", "set-cap", "clear-halt"):
            with Ledger.open(ledger_path, cap_core_h=args.cap) as ledger:
                if args.command == "admit-lane":
                    ledger.admit_lane(args.name, args.reservation, stop_censored_at=args.stop_censored_at,
                                      abandon_cpu_s_per_run=args.abandon_cpu_s_per_run)
                elif args.command == "close-lane":
                    ledger.close_lane(args.name)
                elif args.command == "set-stage-b-routed":
                    ledger.set_stage_b_routed(args.reason)
                elif args.command == "set-cap":
                    ledger.set_cap(args.core_h, args.reason)
                else:
                    ledger.clear_halt(args.reason)
                emit({args.command: "ok", "log": ledger.snapshot()["log"][-1]})
            return EXIT_OK
        supervisor = Supervisor(state_dir, cap_core_h=args.cap, io=io, poll_s=poll_s,
                                manifest_window_s=manifest_window_s)
        if args.command == "status":
            emit(supervisor.status())
            return EXIT_OK
        if args.command == "recover":
            result = supervisor.recover()
            emit(result)
            return result["exit"]
        if args.command == "run":
            entry, env = parse_runner_section(runner_section)
            expected = None
            if args.expected_failure_exit is not None or args.expected_failure_diagnostic is not None:
                expected = {"exit_code": args.expected_failure_exit, "diagnostic": args.expected_failure_diagnostic}
            spec = JobSpec(lane=args.lane, label=args.label, kind=args.kind, scope=args.scope, cpus=args.cpus,
                           timeout=args.timeout, entry=entry, env=env, args=entry_args,
                           expect=_parse_expect(args.expect), expected_failure=expected, attempt=args.attempt)
            result = supervisor.run_job(spec)
        else:
            lane, specs, spare, options = load_lane_spec(args.spec, args.lane)
            result = supervisor.run_lane(lane, specs, spare=spare, parallel=options["parallel"],
                                         stop_censored_at=options["stop_censored_at"],
                                         abandon_cpu_s_per_run=options["abandon_cpu_s_per_run"])
        emit(result)
        return result["exit"]
    except BudgetRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except (ValueError, TypeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
