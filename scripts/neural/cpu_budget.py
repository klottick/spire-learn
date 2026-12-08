"""RUN-SEARCH M1 budget ledger: the only launch authority for project containers (spec §8).

Task 1 provides the ledger and its admission invariants; Task 2 adds the supervisor and CLI.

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

import copy
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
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

    def start_job(self, lane: str, job_id: str, cpus: float, timeout_s: float) -> None:
        """Book a job as ``running`` with exposure ``job_bound(cpus, timeout_s)`` under invariants
        (i) global cap, (ii) at most two live jobs, (iii) lane reservation and (vi) no HALT/cap_reached."""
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
