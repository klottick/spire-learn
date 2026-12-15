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
  has recorded that stage B was routed (user ruling, 2026-12-08; preflight C1). A first raise of exactly
  700 -> 750 can be followed by one more, exactly 750 -> 800 (``SECOND_RAISE``, ``cap_raise_2``; DISTILL-10X,
  user approval 2026-12-14, Q1). There is no third.
- A live booking is released only from trustworthy host evidence: a readable job record that matches the
  booking and carries a complete terminal end block. A damaged or incomplete record keeps its slot and
  bound: starts are refused with ``pending_end``, and ``recover`` HALTs, reports the job and goes on to the
  valid jobs. The booking can be released only after its record is restored from trustworthy host evidence
  (then ``recover`` again); there is no command that releases it on the controller's word.
- Every reader of a host job record goes through one validator, ``validate_job_record`` (Task 2-H). Its
  schema is an allow-list of what the supervisor's writers write, by phase; the writers are held to it too
  (``_update_record`` refuses to persist anything else). A zero charge needs the no-launch evidence its
  producer persisted (``NO_LAUNCH_KINDS``); a defective record in a lane is a named C11 stop.
- Recovery runs each lane's C11 sweep, each job's scan, hold and tick, and each ownership scan under a guard:
  an exception there becomes a durable HALT naming the lane or job, nothing is released, and recovery goes on.
  An exception in the C11 calculation is a named C11 stop. The ledger's own failures (``_ledger_broken``:
  opening, locking, loading, persisting, handle checks) always propagate.

Stdlib only; importing this module has no side effects.
"""

from __future__ import annotations

import argparse
import contextlib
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
import uuid
from typing import Callable, Sequence

SCHEMA = "spire-learn-run-search-budget-v2"
CLEANUP_TAIL_S = 300.0
BASE_CAP_CEILING_CORE_H = 700.0
RAISED_CAP_CEILING_CORE_H = 750.0
SECOND_RAISE = (750.0, 800.0)  # the only second raise: from the first raise's 750 to 800 core-h (DISTILL-10X Q1)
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


def _cpu_total(values) -> float:
    """The exact sum of finite, nonnegative CPU-s amounts, or ``math.inf`` when it is beyond the float range
    (Task 2-H2). The ledger keeps each charge as it is; only the total is out of range. Reported as inf, it is
    never zero or finite, and it refuses every admission (``total_out_of_range``)."""
    try:
        return math.fsum(values)
    except OverflowError:
        return math.inf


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
        try:
            _check_cap_raise_2(state)
        except ValueError as exc:
            raise _refuse("schema", f"{self._path}: {exc}") from None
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
            "cap_raise_2": None,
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
        for key in ("cap_raise_2", "cap_raise"):  # a ledger written before DISTILL-10X has no cap_raise_2 key
            raised = state.get(key)
            if raised:
                return raised["to_core_h"]
        return state["header"]["cap_core_h"]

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
        return _cpu_total(j["charge_cpu_s"] for j in self._jobs(lane, (RECONCILED,)))

    def lane_spend_cpu_s(self, lane: str) -> float:
        return self.reconciled_cpu_s(lane)

    def running_exposure_cpu_s(self, lane: str | None = None) -> float:
        return _cpu_total(j["bound_cpu_s"] for j in self._jobs(lane, LIVE_STATES))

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
        return _cpu_total(total)

    # -- invariants --------------------------------------------------------------------------------

    def _gate_failures(self) -> list[tuple[str, bool]]:
        failures = []
        if self.halted:
            failures.append(("halt", False))
        if self.cap_reached:
            failures.append(("cap_reached", False))
        if not math.isfinite(self.reconciled_cpu_s()):  # an out-of-range total: closed, latch or not (Task 2-H2)
            failures.append(("total_out_of_range", False))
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

    def set_lane_limits(self, name: str, stop_censored_at=None, abandon_cpu_s_per_run=None) -> None:
        """Persist a lane's C11 thresholds before it launches (Task 2 fix round 1 I1). A threshold may be set
        once; an existing one is never changed."""
        try:
            stop_censored_at, abandon_cpu_s_per_run = validate_lane_limits(stop_censored_at, abandon_cpu_s_per_run)
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        lane = self._lane(name)
        if lane["status"] != "open":
            raise _refuse("lane_closed", f"lane {name} is closed")
        changes = {}
        for key, value in (("stop_censored_at", stop_censored_at), ("abandon_cpu_s_per_run", abandon_cpu_s_per_run)):
            if value is None or lane.get(key) == value:
                continue
            if lane.get(key) is not None:
                raise _refuse("invalid", f"lane {name} already has {key} {lane[key]}; it is never changed")
            changes[key] = value
        if not changes:
            return

        def mutate(new, at):
            new["lanes"][name].update(changes)
            return {"event": "set_lane_limits", "lane": name, **changes}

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
        halt_reason: str | None = None,
    ) -> None:
        """Reconcile a live job at ``charge_cpu_s`` once its absence is proven. Allowed under HALT and
        cap_reached. A charge above the job's bound is kept as is and sets ``cap_reached``.

        ``halt_reason`` (a C11 trip found for this reconciliation) is made durable before the slot is
        released: the ``HALT`` file is written and fsynced first, and the halt is logged in the same commit
        that reconciles the job. A crash in between leaves the job live under HALT, never the slot free
        without HALT.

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
            if halt_reason is not None:
                _text("halt_reason", halt_reason)
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        job = self._live_job(lane, job_id)
        if charge_cpu_s is None:
            charge = max(job["bound_cpu_s"], float(verified_peak_cpu_s or 0.0))
        else:
            charge = float(charge_cpu_s)
        overrun = charge > job["bound_cpu_s"]
        if halt_reason is not None:
            self._write_halt_file(halt_reason)

        def mutate(new, at):
            if halt_reason is not None:
                new["log"].append({"at": at, "event": "halt", "reason": halt_reason})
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
        self._write_halt_file(reason)
        self._apply(lambda new, _at: {"event": "halt", "reason": reason})

    def _write_halt_file(self, reason: str) -> None:
        """Write and fsync ``HALT`` if it is absent (the first reason stays in the file)."""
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
        After a first raise of exactly 700 -> 750 on a 700 base (``_second_raise_predecessor``) it may be raised
        once more, exactly 750 -> 800 (``SECOND_RAISE``, recorded as ``cap_raise_2``); any other change after the
        first raise, including one after a malformed first raise, is refused ``cap_already_raised``. ``cap_reached`` is not cleared by a raise."""
        try:
            new_cap = _positive_finite("core_h", core_h)
            _text("reason", reason)
        except ValueError as exc:
            raise _refuse("invalid", str(exc)) from None
        state = self._require_state()
        if state["cap_raise"] is not None:
            old_cap, to_cap = SECOND_RAISE
            if state.get("cap_raise_2") is not None:
                raise _refuse("cap_already_raised", f"the cap was already raised twice, to {_fmt(to_cap)} core-h")
            problem = _second_raise_predecessor(state)
            if problem is not None:
                raise _refuse("cap_already_raised", f"the cap was already raised, and no second raise may follow: "
                                                    f"{problem}")
            if new_cap != to_cap:
                raise _refuse("cap_already_raised", f"the cap was already raised to {_fmt(old_cap)} core-h; the only "
                                                    f"further raise is {_fmt(old_cap)} -> {_fmt(to_cap)}")

            def second(new, at):
                new["cap_raise_2"] = {"at": at, "from_core_h": old_cap, "to_core_h": to_cap, "reason": reason}
                return {"event": "set_cap", "from_core_h": old_cap, "to_core_h": to_cap, "reason": reason}

            self._apply(second)
            return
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
RECEIPT_SCHEMA = "spire-learn-exit-v1"
MONITORS_SUBDIR = Path("state/monitors")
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
EXPECT_KEYS = ("parent_sha256", "batch_seq", "config_sha256", "round", "search_identity")
# Records registered before ``search_identity`` joined the expectations (Task 7, preflight ruling C6) lack the key; they
# stay valid, and the key reads as null there.
_LEGACY_EXPECT_KEYS = frozenset(EXPECT_KEYS) - {"search_identity"}
_SEARCH_IDENTITY = re.compile(r"(?:none|[0-9a-f]{64})\Z")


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
_RECIPE_EVAL = "runs/gym-1.2.9/recipe-eval/distill-10x"
_DISTILL_10X = "distill/gym-1.2.9/distill-10x"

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
    # DISTILL-10X: recipe_eval_entry plays one rs-eval panel (a student or a search teacher) into --out.
    "recipe-eval": KindSpec(_RECIPE_EVAL, "eval", "--out", "24g", "recipe_eval_entry.py", ("production",), False),
    # DISTILL-10X M2: distill_label_entry labels one run-cases shard into --output; distill_train_entry fine-tunes S1.
    "label-chunk": KindSpec(f"{_DISTILL_10X}/label", "label", "--output", "24g", "distill_label_entry.py",
                            ("production",), False),
    "distill-train": KindSpec(f"{_DISTILL_10X}/train", "train", "--output", "24g", "distill_train_entry.py",
                              ("production",), False),
}


def _second_raise_predecessor(state: dict) -> str | None:
    """Why the ledger's first raise cannot precede the second (``None`` if it can): the header's base cap must be
    exactly 700 and ``cap_raise`` an object raising it exactly 700 -> 750. Shared by ``set_cap`` (granting the
    second raise) and ``_load`` (a stored one); nothing in the predecessor is used before this check passes."""
    base = state["header"].get("cap_core_h")
    if base != BASE_CAP_CEILING_CORE_H:
        return f"the header's base cap is {base!r}, not {_fmt(BASE_CAP_CEILING_CORE_H)}"
    first = state.get("cap_raise")
    if not isinstance(first, dict):
        return f"the first raise is not an object: {first!r}"
    endpoints = (first.get("from_core_h"), first.get("to_core_h"))
    if endpoints != (BASE_CAP_CEILING_CORE_H, SECOND_RAISE[0]):
        return (f"the first raise is {endpoints[0]!r} -> {endpoints[1]!r}, not "
                f"{_fmt(BASE_CAP_CEILING_CORE_H)} -> {_fmt(SECOND_RAISE[0])}")
    return None


def _check_cap_raise_2(state: dict) -> None:
    """A stored second raise (``cap_raise_2``) is absent, null, or exactly what ``set_cap`` writes: ``at``
    (a time ``parse_time`` reads), ``from_core_h`` 750, ``to_core_h`` 800 and a non-empty ``reason``, on a
    ledger whose first raise was 700 -> 750."""
    raise2 = state.get("cap_raise_2")
    if raise2 is None:
        return
    if not isinstance(raise2, dict) or set(raise2) != {"at", "from_core_h", "to_core_h", "reason"}:
        raise ValueError(f"cap_raise_2 must have exactly at, from_core_h, to_core_h and reason, got {raise2!r}")
    parse_time(raise2["at"])
    _text("cap_raise_2 reason", raise2["reason"])
    if (raise2["from_core_h"], raise2["to_core_h"]) != SECOND_RAISE:
        raise ValueError(f"cap_raise_2 must be {_fmt(SECOND_RAISE[0])} -> {_fmt(SECOND_RAISE[1])}, got "
                         f"{raise2['from_core_h']!r} -> {raise2['to_core_h']!r}")
    problem = _second_raise_predecessor(state)
    if problem is not None:
        raise ValueError(f"cap_raise_2 has no valid predecessor: {problem}")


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


PROTECTED_FLAGS = OUTPUT_FLAGS + SCOPE_FLAGS


# Entry flags that are themselves prefixes of a protected flag, per kind: the kind's entry defines them, so
# argparse matches them exactly (the boss check's ``--policy``, plan Task 3 Step 6).
KIND_PREFIX_FLAGS = {"check": frozenset({"--policy"})}


def _refuse_ambiguous_flags(args, kind: str) -> None:
    """Refuse what argparse could read as an output or scope option the renderer did not check (fix round 1
    I3): an abbreviation of a protected flag (``--outp``, ``--policy-sc``, or ``--policy`` for an entry that
    has no such flag) and any other ``--out*`` option."""
    allowed = KIND_PREFIX_FLAGS.get(kind, frozenset())
    for arg in args:
        if not isinstance(arg, str) or not arg.startswith("--") or arg == "--":
            continue
        name = arg.partition("=")[0]
        if name in PROTECTED_FLAGS or name in allowed:
            continue
        if any(flag.startswith(name) for flag in PROTECTED_FLAGS):
            raise ValueError(f"entry argument {name} abbreviates a protected option ({', '.join(PROTECTED_FLAGS)})")
        if name.startswith("--out"):
            raise ValueError(f"entry argument {name} is an extra output option; only the designated one is allowed")


def check_scope(kind: str, scope: str, entry_args) -> None:
    """Refuse a scope the kind may not carry, and any ``--policy-scope``/``--batch-scope`` in the entry
    arguments that differs from the job's scope (``qual-*`` kinds are always ``qualification``)."""
    spec = _kind(kind)
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {', '.join(SCOPES)}, got {scope!r}")
    if scope not in spec.scopes:
        raise ValueError(f"a {kind} job may only have scope {' or '.join(spec.scopes)}, not {scope}")
    _refuse_ambiguous_flags(list(entry_args), kind)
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
        _refuse_ambiguous_flags(entry_argv, kind)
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
    """The record's ``expect`` block: parent SHA, batch seq, config SHA, round and search identity (each optional),
    plus the scope fixed at registration. A search identity is ``none`` (a batch played without search) or the SHA-256
    of the identity's canonical JSON (``rollout_batch.search_identity_digest``)."""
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
        elif key == "search_identity":
            if not isinstance(value, str) or _SEARCH_IDENTITY.fullmatch(value) is None:
                raise ValueError(f"expect search_identity must be none or a lowercase SHA-256, got {value!r}")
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


class OwnershipLost(Exception):
    """Another monitor holds the job's claim; this supervisor must stop acting on it."""


class HostIO:
    """The supervisor's I/O: Docker, the cgroup tree, the clock, sleep, process spawn, ``/proc`` (process
    start times and sessions), the runner exit receipts and the learner's git state. Every part is
    injectable for tests."""

    def __init__(self, *, docker=None, cgroup_root=Path("/sys/fs/cgroup"), clock=time.time, sleep=time.sleep,
                 proc_root=Path("/proc")):
        self._docker = docker
        self.cgroup_root = Path(cgroup_root)
        self.proc_root = Path(proc_root)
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

    def spawn(self, argv, *, log_path: Path, exit_path: Path, nonce: str):
        return self._spawn_wrapped(argv, log_path=log_path, exit_path=exit_path, nonce=nonce)

    def _spawn_wrapped(self, argv, *, log_path: Path, exit_path: Path, nonce: str, env: dict | None = None):
        """Start ``argv`` under ``/bin/sh`` in a new session (its ID is the wrapper's PID). The wrapper runs the
        runner in the foreground, so it waits for it, and only then writes the receipt
        ``spire-learn-exit-v1 <nonce> <status>`` to ``exit_path`` (host-only). The nonce is a positional
        parameter of the wrapper, never exported to the runner (ruling T2-C1, fix round 1 C3)."""
        script = ('nonce=$1; receipt=$2; shift 2; "$@"; status=$?; '
                  'printf "%s %s %s\\n" "' + RECEIPT_SCHEMA + '" "$nonce" "$status" > "$receipt.tmp" '
                  '&& mv -f "$receipt.tmp" "$receipt"; exit "$status"')
        full_env = {**os.environ, **(env or {})}
        with open(log_path, "ab") as log:
            return subprocess.Popen(["/bin/sh", "-c", script, "spire-learn-runner", nonce, str(exit_path), *argv],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=full_env,
                                    start_new_session=True, close_fds=True)

    def _stat_fields(self, pid) -> list[str]:
        text = (self.proc_root / str(int(pid)) / "stat").read_text()
        return text[text.rindex(")") + 2:].split()

    def _boot_id(self) -> str:
        return (self.proc_root / "sys/kernel/random/boot_id").read_text().strip()

    def process_start(self, pid: int) -> str | None:
        """``<boot id>:<start ticks>`` of a live (non-zombie) process, or ``None``."""
        try:
            fields = self._stat_fields(pid)
            boot = self._boot_id()
        except (OSError, ValueError):
            return None
        if len(fields) < 20 or fields[0] in ("Z", "X", "x"):
            return None
        return f"{boot}:{fields[19]}"

    def process_state(self, pid: int, start: str) -> str:
        """``alive`` (the PID still has this start time), ``gone`` (proven), or ``unknown`` (``/proc`` could not
        be read): a failed read is never taken as "gone"."""
        try:
            boot = self._boot_id()
        except OSError:
            return "unknown"
        if not isinstance(start, str) or ":" not in start:
            return "unknown"
        if start.rpartition(":")[0] != boot:
            return "gone"  # recorded in another boot
        try:
            fields = self._stat_fields(pid)
        except (FileNotFoundError, ProcessLookupError):
            return "gone"
        except (OSError, ValueError):
            return "unknown"
        if len(fields) < 20:
            return "unknown"
        if fields[0] in ("Z", "X", "x"):
            return "gone"
        return "alive" if f"{boot}:{fields[19]}" == start else "gone"

    def session_alive(self, sid: int) -> bool | None:
        """Whether any live process is in session ``sid`` (the wrapper's own session), or ``None`` if
        ``/proc`` cannot be read. An empty session proves the runner and everything it started are gone."""
        try:
            entries = [entry for entry in os.listdir(self.proc_root) if entry.isdigit()]
        except OSError:
            return None
        for entry in entries:
            try:
                fields = self._stat_fields(entry)
            except (FileNotFoundError, ProcessLookupError):
                continue
            except (OSError, ValueError):
                return None
            if len(fields) > 3 and fields[3] == str(int(sid)) and fields[0] not in ("Z", "X", "x"):
                return True
        return False

    def read_exit(self, exit_path: Path, nonce: str) -> int | None:
        """The runner's exit status from an authenticated receipt (matching nonce), else ``None``."""
        try:
            parts = Path(exit_path).read_text().split()
        except OSError:
            return None
        if len(parts) != 3 or parts[0] != RECEIPT_SCHEMA or parts[1] != nonce:
            return None
        try:
            return int(parts[2])
        except ValueError:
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


def memory_bytes(text: str) -> int:
    """Docker's reading of a ``--memory`` value such as ``24g``."""
    match = re.fullmatch(r"(\d+)([bkmg]?)", str(text).lower())
    if match is None:
        raise ValueError(f"unknown memory size {text!r}")
    return int(match[1]) * {"": 1, "b": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30}[match[2]]


def _rw_binds(info: dict) -> list[str]:
    """The writable mounts Docker reports for a container; a bind counts only as ``Source == Destination``."""
    out = []
    for mount in info.get("Mounts") or []:
        if isinstance(mount, dict) and mount.get("RW"):
            same = mount.get("Type") == "bind" and mount.get("Source") == mount.get("Destination")
            out.append(mount.get("Source") if same else f"<{mount.get('Type')}:{mount.get('Destination')}>")
    return out


# -- the host job record schema (Task 2-H) ---------------------------------------------------------------
#
# One validator for every reader of ``state/jobs/<job_id>.json``. The schema is an allow-list derived from
# what the supervisor's own writers write (``register``, ``launch``, the ``_tick_*`` steps, ``_hold``,
# ``_claim``, ``_finalize``, ``_close_not_launched`` and recovery's ``never_booked`` close): the exact
# top-level fields, then per phase which evidence blocks are present, then the shape of each block and of the
# terminal end block. Anything else is a ``RecordDefect``; nothing is converted or defaulted.

# Every top-level field ``register`` writes; no later writer adds one.
RECORD_FIELDS = frozenset({
    "schema", "job_id", "lane", "label", "attempt", "kind", "scope", "entry", "env", "entry_args", "entry_argv",
    "runner_argv", "job_dir", "entry_output", "cpus", "timeout_s", "memory", "bound_cpu_s", "expect", "revision",
    "header", "expected_failure", "registered_t", "monitor", "claims", "phase", "spawn_intent", "runner",
    "manifest", "manifest_overdue", "deadline_t", "container", "polls", "poll_failed", "absence_t", "events",
    "held_kind", "held_reason", "held_phase", "end"})
# The evidence fields that are null until a writer sets them, and which of them each phase has set.
EVIDENCE_FIELDS = ("spawn_intent", "runner", "deadline_t", "manifest", "container", "absence_t")
PHASE_EVIDENCE = {
    "registered": frozenset(),
    "spawning": frozenset({"spawn_intent"}),
    "spawned": frozenset({"spawn_intent", "runner", "deadline_t"}),
    "named": frozenset({"spawn_intent", "runner", "deadline_t", "manifest"}),
    "owned": frozenset({"spawn_intent", "runner", "deadline_t", "manifest", "container"}),
    "absent": frozenset({"spawn_intent", "runner", "deadline_t", "manifest", "container", "absence_t"}),
}
RECORD_PHASES = (*PHASE_EVIDENCE, "held", "ended")
# ``held_kind`` -> the phases ``_hold`` is called from with that kind (``no_pid`` only by recovery).
HELD_KINDS = {
    "runner_unknown": ("spawned", "named"),
    "ambiguous_manifest": ("spawned",),
    "ownership": ("named",),
    "unresolved_name": ("named",),
    "orphan": ("owned",),
    "no_pid": ("spawning",),
}
# The persisted no-launch evidence of a zero charge: ``no_launch.kind`` -> (the phase the job was closed
# from, the exact keys of the ``no_launch`` block). A ``spawn_intent`` without a PID is in none of them
# unless the supervisor that called ``Popen`` recorded its failure.
NO_LAUNCH_KINDS = {
    "no_spawn_intent": ("registered", frozenset({"kind"})),  # closed under the lock before any spawn
    "spawn_failed": ("spawning", frozenset({"kind", "error"})),  # Popen itself raised: no process exists
    "runner_gone_no_manifest": ("spawned", frozenset({"kind"})),  # the runner is proven gone, no manifest
}
_END_COMMON = frozenset({"t", "status", "runner_success", "charge_cpu_s", "charged_cpu_s", "digests",
                         "digest_errors"})
_END_FINAL = _END_COMMON | {
    "c11", "output_ok", "process_exit", "manifest_final_sha256", "final_exit_status", "manifest_post_present",
    "revision", "learner_start", "learner_end", "learner_changed", "learner_clean", "container_removed",
    "removal_proven", "absence_t", "charge_start_t", "charge_end_t", "id_confirmed", "verified_peak_cpu_s"}
# End status -> the exact keys of its end block.
END_FIELDS = {
    "success": _END_FINAL,
    "failed": _END_FINAL,
    "not_launched": _END_COMMON | {"c11", "process_exit", "why", "no_launch"},
    "never_booked": _END_COMMON,
}
_SPAWN_INTENT_FIELDS = frozenset({"t", "nonce"})
_RUNNER_FIELDS = frozenset({"pid", "start_time", "spawned_t", "log", "exit_file", "nonce"})
_MANIFEST_FIELDS = frozenset({"container_name", "started_t", "sha256", "learner", "read_t"})
_CONTAINER_FIELDS = frozenset({"id", "resolved_t", "created_t"})
_C11_FIELDS = frozenset({"t", "trip"})
_HEX32 = re.compile(r"[0-9a-f]{32}\Z")


class RecordDefect:
    """Why a host job record cannot be used. ``part`` is ``"end"`` for a defect of the terminal end block (or
    of the phase that goes with it) and ``"record"`` for anything else."""

    def __init__(self, job_id: str, why: str, part: str = "record"):
        self.job_id, self.why, self.part = job_id, why, part

    def __str__(self) -> str:
        return f"job {self.job_id}: {self.why}"


class ValidRecord:
    """A host job record that ``validate_job_record`` accepted; ``rec`` is the record itself."""

    def __init__(self, record: dict):
        self.rec = record

    @property
    def job_id(self) -> str:
        return self.rec["job_id"]

    @property
    def end(self) -> dict | None:
        return self.rec["end"]


class RecordDamaged(ValueError):
    """A record the supervisor was about to act on or write is not a valid host job record."""


class _Bad(Exception):
    def __init__(self, why: str, part: str):
        super().__init__(why)
        self.why, self.part = why, part


def _need(ok, why: str, part: str = "record") -> None:
    if not ok:
        raise _Bad(why, part)


def _amount(value) -> bool:
    """A JSON number that is finite and not negative (a time, a CPU-s amount). Never a string or a bool; an
    integer too large for a float is not finite either."""
    try:
        return _is_number(value) and math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _words(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _exit_code(value) -> bool:
    return value is None or (isinstance(value, int) and not isinstance(value, bool))


def validate_job_record(record, job_id: str, booking: dict | None, *, logs_dir) -> ValidRecord | RecordDefect:
    """The one check of a host job record (Task 2-H). ``record`` is the parsed JSON of
    ``state/jobs/<job_id>.json``, ``booking`` the ledger's entry for ``job_id`` (``None`` if it has none) and
    ``logs_dir`` the supervisor's ``state/logs`` directory, under which the runner's log and exit receipt
    must have their canonical paths.

    Returns a ``ValidRecord`` only if the record is exactly what the supervisor's writers write for some
    phase: the identity fields (and the booking's lane, CPUs, timeout and bound), the evidence blocks of
    that phase, and for ``ended`` a complete end block with its charge fields, its stored C11 decision and
    its absence or no-launch proof. Every number must be a finite, nonnegative JSON number. Everything else
    is a ``RecordDefect``; this function never raises on record content."""
    try:
        _check_record(record, job_id, booking, logs_dir)
    except _Bad as bad:
        return RecordDefect(job_id, bad.why, bad.part)
    except (TypeError, KeyError, AttributeError, ValueError, IndexError, OverflowError) as exc:
        return RecordDefect(job_id, f"the record is malformed ({exc!r})")
    return ValidRecord(record)


def _check_record(rec, jid, booking, logs_dir) -> None:
    # Identity.
    _need(isinstance(rec, dict), "the record is not a JSON object")
    _need(rec.get("schema") == JOB_SCHEMA and rec.get("job_id") == jid,
          f"the record is not the {JOB_SCHEMA} record of {jid}")
    _need(RECORD_FIELDS <= set(rec), f"the record lacks {', '.join(sorted(RECORD_FIELDS - set(rec)))}")
    _need(set(rec) <= RECORD_FIELDS, f"the record has unknown fields {', '.join(sorted(set(rec) - RECORD_FIELDS))}")
    match = _JOB_ID.match(jid) if isinstance(jid, str) else None
    _need(match is not None, "its name is not a job ID")
    _need(rec["lane"] == match["lane"] and rec["label"] == match["label"] and type(rec["attempt"]) is int
          and rec["attempt"] == int(match["attempt"]), "its lane, label and attempt are not those of its job ID")
    _need(isinstance(rec["kind"], str) and rec["kind"] in KINDS, f"unknown job kind {rec['kind']!r}")
    _need(isinstance(rec["scope"], str) and rec["scope"] in SCOPES, f"unknown scope {rec['scope']!r}")
    _need(_amount(rec["cpus"]) and rec["cpus"] > 0, "cpus is not a positive finite number")
    _need(_amount(rec["timeout_s"]) and rec["timeout_s"] > 0, "timeout_s is not a positive finite number")
    _need(_amount(rec["bound_cpu_s"]) and rec["bound_cpu_s"] == job_bound(rec["cpus"], rec["timeout_s"]),
          "bound_cpu_s is not cpus x (timeout_s + 300)")
    if booking is not None:
        _need(all(rec[key] == booking.get(key) for key in ("lane", "cpus", "timeout_s", "bound_cpu_s")),
              "its record does not match its booking")
    _need(isinstance(rec["header"], dict), "header is not an object")
    _need(rec["job_dir"] == str(job_directory(rec["header"], rec["kind"], rec["lane"], jid)),
          "job_dir is not this job's directory under the header's root")
    output = entry_output_path(rec["header"], rec["kind"], rec["lane"], jid)
    _need(rec["entry_output"] == (None if output is None else str(output)),
          "entry_output is not this job kind's output path")
    _need(rec["memory"] == KINDS[rec["kind"]].memory, "memory is not this job kind's limit")
    _need(isinstance(rec["runner_argv"], list) and bool(rec["runner_argv"])
          and all(isinstance(arg, str) for arg in rec["runner_argv"]), "runner_argv is not a list of strings")
    declared = rec["expected_failure"]
    _need(declared is None or (isinstance(declared, dict) and set(declared) == {"exit_code", "diagnostic"}
                               and type(declared["exit_code"]) is int and _words(declared["diagnostic"])),
          "expected_failure is not null or {exit_code, diagnostic}")
    _need(isinstance(rec["revision"], dict), "revision is not an object")
    _need(_amount(rec["registered_t"]), "registered_t is not a finite nonnegative number")
    _need(isinstance(rec["monitor"], str) and _HEX32.match(rec["monitor"]) is not None,
          "monitor is not a monitor token")
    _need(isinstance(rec["claims"], list) and all(
        isinstance(claim, dict) and set(claim) == {"t", "from", "to"} and _amount(claim["t"])
        for claim in rec["claims"]), "claims is not a list of {t, from, to}")
    _need(type(rec["manifest_overdue"]) is bool and type(rec["poll_failed"]) is bool,
          "manifest_overdue and poll_failed must be booleans")
    _need(isinstance(rec["polls"], list) and all(
        isinstance(poll, list) and len(poll) == 2 and _amount(poll[0]) and _amount(poll[1]) for poll in rec["polls"]),
          "polls is not a list of [time, CPU-s] pairs of finite nonnegative numbers")
    # The deadline enforcement's kill/rm events: a time and a subprocess return code (signed: -9 is a signal).
    _need(isinstance(rec["events"], list) and all(
        isinstance(event, dict) and set(event) == {"t", "event", "returncode"} and _amount(event["t"])
        and event["event"] in ("kill", "rm") and type(event["returncode"]) is int for event in rec["events"]),
          "events is not a list of {t, event: kill|rm, returncode}")
    # ``normalize_expect``'s output: every key present, counts as nonnegative ints, digests as SHA-256 text.
    expect = rec["expect"]
    _need(isinstance(expect, dict) and set(expect) in ({*EXPECT_KEYS, "scope"}, {*_LEGACY_EXPECT_KEYS, "scope"})
          and expect["scope"] == rec["scope"], "expect is not the normalized expectation of this job's scope")
    _need(expect.get("search_identity") is None or (isinstance(expect["search_identity"], str)
                                                    and _SEARCH_IDENTITY.fullmatch(expect["search_identity"])),
          "expect.search_identity must be null, none or a SHA-256 value")
    _need(all(expect[key] is None or (type(expect[key]) is int and expect[key] >= 0) for key in ("batch_seq", "round")),
          "expect.batch_seq and expect.round must be null or nonnegative integers")
    _need(all(expect[key] is None or (isinstance(expect[key], str) and _SHA256.fullmatch(expect[key]) is not None)
              for key in ("parent_sha256", "config_sha256")),
          "expect.parent_sha256 and expect.config_sha256 must be null or SHA-256 values")

    # The phase, and the evidence blocks that go with it.
    phase, end = rec["phase"], rec["end"]
    _need(isinstance(phase, str) and phase in RECORD_PHASES, f"unknown phase {phase!r}")
    _need(phase != "ended" or end is not None, "phase 'ended' without an end block", "end")
    _need(end is None or phase == "ended", f"an end block with phase {phase!r} is not terminal", "end")
    if phase == "held":
        _need(isinstance(rec["held_kind"], str) and rec["held_kind"] in HELD_KINDS,
              f"a held record needs a known held_kind, not {rec['held_kind']!r}")
        _need(rec["held_phase"] in HELD_KINDS[rec["held_kind"]],
              f"held_kind {rec['held_kind']} does not go with held_phase {rec['held_phase']!r}")
        _need(_words(rec["held_reason"]), "a held record needs its held_reason")
        allowed = (rec["held_phase"],)
    else:
        # A job re-adopted from a hold keeps the fields of that hold.
        _need(rec["held_kind"] is None or (isinstance(rec["held_kind"], str) and rec["held_kind"] in HELD_KINDS
                                           and rec["held_phase"] in HELD_KINDS[rec["held_kind"]]
                                           and _words(rec["held_reason"])),
              "its held_kind, held_phase and held_reason are not those of an earlier hold")
        _need(rec["held_kind"] is not None or (rec["held_phase"] is None and rec["held_reason"] is None),
              "held_phase or held_reason without a held_kind")
        allowed = _check_end(rec, end, booking) if phase == "ended" else (phase,)
    present = frozenset(key for key in EVIDENCE_FIELDS if rec[key] is not None)
    _need(any(present == PHASE_EVIDENCE[base] for base in allowed),
          f"phase {phase} does not go with the evidence present ({', '.join(sorted(present)) or 'none'})",
          "end" if phase == "ended" else "record")

    # The shape of each evidence block.
    intent, runner, manifest, container = rec["spawn_intent"], rec["runner"], rec["manifest"], rec["container"]
    if intent is not None:
        _need(isinstance(intent, dict) and set(intent) == _SPAWN_INTENT_FIELDS, "spawn_intent is not {t, nonce}")
        _need(_amount(intent["t"]), "spawn_intent.t is not a finite nonnegative number")
        _need(isinstance(intent["nonce"], str) and _HEX32.match(intent["nonce"]) is not None,
              "spawn_intent.nonce is not a nonce")
    if runner is not None:
        _need(isinstance(runner, dict) and set(runner) == _RUNNER_FIELDS,
              "runner is not {pid, start_time, spawned_t, log, exit_file, nonce}")
        _need(type(runner["pid"]) is int and runner["pid"] > 0, "runner.pid is not a positive integer")
        _need(runner["start_time"] is None or isinstance(runner["start_time"], str),
              "runner.start_time is not null or text")
        _need(_amount(runner["spawned_t"]), "runner.spawned_t is not a finite nonnegative number")
        _need(runner["log"] == str(Path(logs_dir) / f"{jid}.log")
              and runner["exit_file"] == str(Path(logs_dir) / f"{jid}.exit"),
              "runner.log and runner.exit_file are not this job's paths under the supervisor's logs directory")
        _need(runner["nonce"] == intent["nonce"], "runner.nonce is not the spawn_intent's nonce")
    if rec["deadline_t"] is not None:
        _need(_amount(rec["deadline_t"]), "deadline_t is not a finite nonnegative number")
    if manifest is not None:
        _need(isinstance(manifest, dict) and set(manifest) == _MANIFEST_FIELDS,
              "manifest is not {container_name, started_t, sha256, learner, read_t}")
        name = manifest["container_name"]
        _need(isinstance(name, str) and _CONTAINER_NAME.match(name) is not None,
              f"manifest.container_name is not {RUNTIME_PREFIX}<hex>")
        _need(_amount(manifest["started_t"]) and _amount(manifest["read_t"]),
              "manifest.started_t and manifest.read_t must be finite nonnegative numbers")
        _need(isinstance(manifest["sha256"], str) and _SHA256.match(manifest["sha256"]) is not None,
              "manifest.sha256 is not a SHA-256")
    if container is not None:
        _need(isinstance(container, dict)
              and _CONTAINER_FIELDS <= set(container) <= _CONTAINER_FIELDS | {"adopted_by_bind"},
              "container is not {id, resolved_t, created_t[, adopted_by_bind]}")
        _need(isinstance(container["id"], str) and _CONTAINER_ID.match(container["id"]) is not None,
              "container.id is not a container ID")
        _need(_amount(container["resolved_t"]) and _amount(container["created_t"]),
              "container.resolved_t and container.created_t must be finite nonnegative numbers")
        _need(isinstance(container.get("adopted_by_bind", ""), str), "container.adopted_by_bind is not text")
    if rec["absence_t"] is not None:
        _need(_amount(rec["absence_t"]), "absence_t is not a finite nonnegative number")


def _check_end(rec, end, booking) -> tuple[str, ...]:
    """Check a terminal end block; return the phases the job can have been ended from (for the evidence
    blocks). Every defect here has ``part == "end"``."""

    def need(ok, why):
        _need(ok, why, "end")

    need(isinstance(end, dict), "its end block is not an object")
    status = end.get("status")
    need(isinstance(status, str) and status in END_FIELDS, f"end status {status!r} is not terminal")
    need(END_FIELDS[status] <= set(end), f"its end block omits {', '.join(sorted(END_FIELDS[status] - set(end)))}")
    need(set(end) <= END_FIELDS[status],
         f"its end block has unknown fields {', '.join(sorted(set(end) - END_FIELDS[status]))}")
    charge, charged = end["charge_cpu_s"], end["charged_cpu_s"]
    need(_amount(end["t"]), "its end block has no usable time")
    need(type(end["runner_success"]) is bool, "its end block's runner_success is not a boolean")
    need(_amount(charged), "its end block has no usable charged_cpu_s")
    need(charge is None or _amount(charge), "its end block has no usable charge_cpu_s")
    need(isinstance(end["digests"], dict) and all(
        isinstance(digest, str) and _SHA256.match(digest) is not None for digest in end["digests"].values()),
         "its end block's digests are not SHA-256 values")
    need(isinstance(end["digest_errors"], list) and all(isinstance(error, str) for error in end["digest_errors"]),
         "its end block's digest_errors is not a list of text")
    if status == "never_booked":
        need(booking is None, "a never_booked end block on a booked job")
        need(charge == 0 and charged == 0, "a never_booked end block with a charge")
        return ("registered",)
    c11 = end["c11"]
    need(isinstance(c11, dict) and set(c11) == _C11_FIELDS, "its end block has no usable C11 decision")
    need(_amount(c11["t"]), "its end block's C11 decision has no finite time")
    need(c11["trip"] is None or _words(c11["trip"]), "its end block's C11 trip is not null or a reason")
    need(_exit_code(end["process_exit"]), "its end block's process_exit is not null or an integer")
    if status == "not_launched":
        proof = end["no_launch"]
        need(isinstance(proof, dict) and isinstance(proof.get("kind"), str) and proof["kind"] in NO_LAUNCH_KINDS,
             "its end block lacks the no-launch proof")
        phase, fields = NO_LAUNCH_KINDS[proof["kind"]]
        need(set(proof) == fields, "its no-launch proof does not have exactly the fields of its kind")
        need(proof["kind"] != "spawn_failed" or _words(proof["error"]), "its no-launch proof lacks the spawn error")
        need(charge == 0 and charged == 0, "a not_launched end block with a charge")
        need(end["runner_success"] is False and _words(end["why"]), "its no-launch end block is incomplete")
        return (phase,)
    need(_amount(end["absence_t"]), "its end block lacks the absence proof")
    need(end["verified_peak_cpu_s"] is None or _amount(end["verified_peak_cpu_s"]),
         "its end block has no usable verified_peak_cpu_s")
    need(end["charge_start_t"] is None or _amount(end["charge_start_t"]), "its end block has no usable charge_start_t")
    need(_amount(end["charge_end_t"]), "its end block has no usable charge_end_t")
    need(all(type(end[key]) is bool for key in ("output_ok", "id_confirmed", "removal_proven",
                                                 "manifest_post_present", "learner_clean")),
         "its end block's flags are not booleans")
    need(end["id_confirmed"] == (rec["container"] is not None), "its end block's id_confirmed is not its container's")
    need((status == "success") == (end["runner_success"] and end["output_ok"]),
         "its end status does not follow from runner_success and output_ok")
    expected = charge if charge is not None else max(rec["bound_cpu_s"], end["verified_peak_cpu_s"] or 0.0)
    need(charged == expected, "its end block's charge fields disagree")
    return ("named", "absent")


# The ledger's own integrity: opening and locking it, loading and parsing ``budget.json``, persisting a state
# or HALT, and the handle checks (owner, closed, invalidated, uninitialised). An exception raised from inside one
# of these means the ledger itself cannot be trusted or written, so it always propagates; recovery's per-job
# guards and the lane-level C11 guard contain everything else.
_LEDGER_INTEGRITY = frozenset(f"Ledger.{name}" for name in (
    "open", "__init__", "_load", "close", "commit", "_commit", "_apply", "_invalidate", "_fsync_dir",
    "_require_open", "_require_state", "_write_halt_file"))


def _ledger_broken(exc: BaseException) -> bool:
    """Whether ``exc``, or an exception it was raised from or while handling, came out of the ledger's integrity
    code (``_LEDGER_INTEGRITY``). Decided by the frames of its traceback, so the type does not matter: an
    ``OSError`` from a failed fsync and a ``BudgetRefused`` for an invalidated handle both count."""
    filename = Ledger._load.__code__.co_filename
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        tb = exc.__traceback__
        while tb is not None:
            code = tb.tb_frame.f_code
            if code.co_filename == filename and code.co_qualname in _LEDGER_INTEGRITY:
                return True
            tb = tb.tb_next
        exc = exc.__cause__ or exc.__context__
    return False


def _describe(exc: BaseException) -> str:
    """An exception's type and (bounded) message for a HALT reason."""
    text = str(exc)
    return f"{type(exc).__name__}: {text[:300]}" if text.strip() else type(exc).__name__


class _Job:
    """A job the monitor loop is watching."""

    def __init__(self, record: dict, handle=None):
        self.rec = record
        self.handle = handle
        self.done = False
        self.held = False
        self.lost = False
        self.refused = None

    @property
    def job_id(self) -> str:
        return self.rec["job_id"]


class Supervisor:
    """The only launch path for project containers (spec §8).

    Each job is validated and rendered (``prepare``), registered under the ledger lock (the exclusive host
    job record, then the booking), and spawned through a single-use transition that rechecks the booking,
    HALT and ``cap_reached`` under the lock and persists ``spawn_intent``. The supervisor then watches the job
    until its container's absence is proven: manifest ownership within ``manifest_window_s``; host-observed
    Docker identity (the job directory as the container's only writable bind, its CPUs and memory, one owner
    under the lock); a persisted cgroup poll every ``poll_s``; kill and removal by ID past
    ``created + timeout + 300``. Then the end block is written and the job is charged under RS-C3.
    Ambiguity HALTs and holds the slot and bound.

    Each job record names the supervisor that monitors it (``monitor``). A supervisor holds a flock lease on
    ``state/monitors/<token>.lock`` while it runs a lane or a recovery; ``recover`` claims only jobs whose
    monitor's lease is free (abandoned), and every record write checks the claim under the ledger lock.
    """

    def __init__(self, state_dir, *, cap_core_h: float = 700.0, io: HostIO | None = None, poll_s: float = POLL_S,
                 manifest_window_s: float = MANIFEST_WINDOW_S, max_wait_s: float | None = DEFAULT_MAX_WAIT_S):
        self.state_dir = Path(state_dir).absolute()  # the runner paths in job records are checked against it
        self.cap = cap_core_h
        self.io = io if io is not None else HostIO()
        self.poll_s = poll_s
        self.manifest_window_s = manifest_window_s
        self.max_wait_s = max_wait_s
        self.ledger_path = self.state_dir / LEDGER_NAME
        self.jobs_dir = self.state_dir / JOBS_SUBDIR
        self.logs_dir = self.state_dir / LOGS_SUBDIR
        self.monitors_dir = self.state_dir / MONITORS_SUBDIR
        self.token = uuid.uuid4().hex
        self._lease_fd: int | None = None
        self._lease_depth = 0
        # Every HALT reason this supervisor published, and every supervision HALT it raised, in order. A reason
        # can recur after an explicit clear-halt; the commands report what was added during their own call.
        self._halt_reasons: list[str] = []
        self._supervision_halts: list[str] = []

    # -- the monitor lease and claims --------------------------------------------------------------

    @contextlib.contextmanager
    def lease(self):
        """Hold this supervisor's monitor lease (re-entrant). Released when the block exits, also on a crash;
        a dead process's lease is released by the kernel."""
        if self._lease_depth == 0:
            self.monitors_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.monitors_dir / f"{self.token}.lock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            self._lease_fd = fd
        self._lease_depth += 1
        try:
            yield
        finally:
            self._lease_depth -= 1
            if self._lease_depth == 0:
                fd, self._lease_fd = self._lease_fd, None
                try:
                    os.unlink(self.monitors_dir / f"{self.token}.lock")
                except FileNotFoundError:
                    pass
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    def _monitor_alive(self, token) -> bool:
        if token == self.token:
            return self._lease_fd is not None
        if not isinstance(token, str) or re.fullmatch(r"[0-9a-f]{32}", token) is None:
            return False
        try:
            fd = os.open(self.monitors_dir / f"{token}.lock", os.O_RDWR | os.O_CLOEXEC)
        except FileNotFoundError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        finally:
            os.close(fd)  # closing drops a lock we may have taken
        return False

    def _claim(self, jid: str, ledger: Ledger, record: dict | None = None) -> dict | None:
        """Under the ledger lock: take over a job whose monitor is abandoned. Returns the record as it now
        stands, or ``None`` if a live supervisor still monitors it. ``record`` is the job's validated record
        if the caller already holds it under this lock; otherwise it is read and validated here."""
        ledger._require_open()
        if record is None:
            record = self._valid(self._checked(jid, ledger)).rec
        owner = record["monitor"]
        if owner == self.token:
            return record
        if self._monitor_alive(owner):
            return None
        claims = record["claims"] + [{"t": self.io.clock(), "from": owner, "to": self.token}]
        return self._update_record(jid, lambda rec: rec.update(monitor=self.token, claims=claims), ledger, owned=False)

    # -- ledger, records, HALT ---------------------------------------------------------------------

    def _ledger(self) -> Ledger:
        return Ledger.open(self.ledger_path, cap_core_h=self.cap, clock=self.io.clock)

    def _record_path(self, jid: str) -> Path:
        return self.jobs_dir / f"{jid}.json"

    def read_record(self, jid: str) -> dict:
        return json.loads(self._record_path(jid).read_text())

    def _checked(self, jid: str, ledger_or_jobs) -> ValidRecord | RecordDefect:
        """Read ``jid``'s host job record and validate it against its booking (Task 2-H): the only way record
        content reaches the supervisor's decisions. ``ledger_or_jobs`` is the open ledger or its ``jobs``
        snapshot. An unreadable file is a defect like any other."""
        jobs = ledger_or_jobs.snapshot()["jobs"] if isinstance(ledger_or_jobs, Ledger) else ledger_or_jobs
        try:
            raw = self.read_record(jid)
        except (OSError, ValueError, RecursionError) as exc:
            return RecordDefect(jid, f"the record cannot be read ({exc})")
        return self._validate(raw, jid, jobs)

    def _validate(self, record, jid: str, jobs: dict) -> ValidRecord | RecordDefect:
        """``validate_job_record`` against ``jid``'s booking in ``jobs`` and this supervisor's logs directory."""
        return validate_job_record(record, jid, jobs.get(jid), logs_dir=self.logs_dir)

    @staticmethod
    def _valid(checked: ValidRecord | RecordDefect) -> ValidRecord:
        if isinstance(checked, RecordDefect):
            raise RecordDamaged(f"{checked}")
        return checked

    def _update_record(self, jid: str, mutate, ledger: Ledger | None = None, *, owned: bool = True) -> dict:
        """Reread and validate the record, apply ``mutate`` and replace it atomically, all under the ledger lock.
        A record with an end block is final; with ``owned``, the record must name this supervisor as its
        monitor. Raises ``RecordDamaged`` if the record on disk, or the record about to be written, is not a
        valid host job record."""
        if ledger is None:
            with self._ledger() as held:
                return self._update_record(jid, mutate, held, owned=owned)
        ledger._require_open()
        jobs = ledger.snapshot()["jobs"]
        record = self._valid(self._checked(jid, jobs)).rec
        if record["end"] is not None:
            raise ValueError(f"job record {jid} is final (it has an end block)")
        if owned and record["monitor"] != self.token:
            raise OwnershipLost(f"job {jid} is monitored by {record['monitor']}, not by this supervisor")
        mutate(record)
        # No writer may persist a record the readers would refuse: the schema is what the writers write.
        self._valid(self._validate(record, jid, jobs))
        _replace_atomic(self._record_path(jid), json.dumps(record, indent=1, sort_keys=True) + "\n")
        return record

    def _set(self, job: _Job, ledger: Ledger | None = None, **fields) -> None:
        job.rec = self._update_record(job.job_id, lambda rec: rec.update(fields), ledger)

    def _mutate(self, job: _Job, mutate, ledger: Ledger | None = None) -> None:
        job.rec = self._update_record(job.job_id, mutate, ledger)

    def _halt(self, reason: str) -> None:
        """Publish HALT for ``reason`` (the file first, then the log entry; ``Ledger.halt``). A reason this
        supervisor already published is skipped only while HALT still exists: after an explicit ``clear-halt``
        the same failure writes HALT again (Task 2-H2). The check and the write share one ledger lock."""
        with self._ledger() as ledger:
            if reason in self._halt_reasons and ledger.halted:
                return
            ledger.halt(reason)
        self._halt_reasons.append(reason)

    def _halt_supervision(self, reason: str) -> None:
        """A HALT for an ownership, cgroup, kill/rm or held-job problem (spec §8 "HALT"), as opposed to a lane
        rule (a failure, exhaustion or a C11 trip). It makes the command exit ``EXIT_HALTED``."""
        self._supervision_halts.append(reason)
        self._halt(reason)

    def _hold(self, job: _Job, kind: str, reason: str, *, orphan: bool = False) -> None:
        """HALT and hold: the job keeps its slot and its full bound until absence is proven (``recover``)."""
        self._halt_supervision(reason)
        with self._ledger() as ledger:
            if orphan and ledger.snapshot()["jobs"][job.job_id]["status"] != ORPHANED:
                ledger.mark_orphaned(job.rec["lane"], job.job_id, reason)
            phase = job.rec["phase"]
            self._set(job, ledger, phase="held", held_kind=kind, held_reason=reason,
                      held_phase=phase if phase != "held" else job.rec.get("held_phase"))
        job.done = job.held = True

    # -- registration and spawn --------------------------------------------------------------------

    def header(self) -> dict:
        with self._ledger() as ledger:
            return ledger.header

    def prepare(self, spec: JobSpec, header: dict | None = None) -> Prepared:
        return Prepared(spec, header if header is not None else self.header())

    def register(self, prepared: Prepared) -> dict:
        """Under the ledger lock: refuse an existing record or job directory, run the start checks, create
        the record exclusively (monitored by this supervisor), then book the job. Raises ``ValueError`` or
        ``BudgetRefused``."""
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
            self._settle_ended(ledger)  # a trip left pending by a crash closes the gate first (fix round 4 I1)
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
                "monitor": self.token, "claims": [],
                "phase": "registered", "spawn_intent": None, "runner": None, "manifest": None,
                "manifest_overdue": False, "deadline_t": None, "container": None, "polls": [],
                "poll_failed": False, "absence_t": None, "events": [], "held_kind": None, "held_reason": None,
                "held_phase": None, "end": None,
            }
            self.jobs_dir.mkdir(parents=True, exist_ok=True)
            _write_exclusive(self._record_path(jid), json.dumps(record, indent=1, sort_keys=True) + "\n")
            ledger.start_job(spec.lane, jid, spec.cpus, spec.timeout)
        return record

    def launch(self, jid: str) -> _Job:
        """The single-use spawn transition. Under the ledger lock: this supervisor still monitors the job, it is
        still ``registered`` with no ``spawn_intent``, its booking is still running, and neither HALT nor
        ``cap_reached`` appeared since registration (otherwise it is closed at 0, never spawned). Then
        ``spawn_intent`` is persisted, the runner is spawned outside the lock, and its PID and start time are
        persisted."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path, exit_path = self.logs_dir / f"{jid}.log", self.logs_dir / f"{jid}.exit"
        nonce = uuid.uuid4().hex
        with self._ledger() as ledger:
            checked = self._checked(jid, ledger)
            if isinstance(checked, RecordDefect):  # nothing is spawned from a record that cannot be trusted
                job = _Job({"job_id": jid})
                job.done, job.refused = True, f"pending_end: {checked}; nothing was spawned (see recover)"
                return job
            record = checked.rec
            job = _Job(record)
            if record["monitor"] != self.token:
                raise OwnershipLost(f"job {jid} is monitored by {record['monitor']}")
            try:  # before authorizing the spawn: publish any pending trip (fix round 4 I1)
                self._settle_ended(ledger)
            except BudgetRefused as exc:  # unusable evidence: no spawn, and the booking stays for recover
                job.done, job.refused = True, str(exc)
                return job
            booking = ledger.snapshot()["jobs"].get(jid)
            registered = (record["phase"] == "registered" and record["spawn_intent"] is None
                          and record["runner"] is None and record["end"] is None)
            if not registered or booking is None or booking["status"] != RUNNING:
                # A duplicate or invalid transition: nothing about the job is touched (fix round 2 C2).
                job.done, job.refused = True, f"job {jid} is not a registered, booked job ({record['phase']})"
                return job
            refusal = None
            if ledger.halted:
                refusal = "HALT was written after registration"
            elif ledger.cap_reached:
                refusal = "cap_reached was set after registration"
            if refusal is not None:
                # Positive proof of no launch: still registered, no spawn_intent, and this claim and lock
                # exclude any spawn.
                self._close_not_launched(job, None, f"not spawned: {refusal}", {"kind": "no_spawn_intent"}, ledger)
                job.done, job.refused = True, refusal
                return job
            self._set(job, ledger, spawn_intent={"t": self.io.clock(), "nonce": nonce}, phase="spawning")
        try:
            handle = self.io.spawn(job.rec["runner_argv"], log_path=log_path, exit_path=exit_path, nonce=nonce)
        except Exception as exc:  # Popen itself failed: no process exists
            error = f"{type(exc).__name__}: {exc}"
            self._close_not_launched(job, None, f"spawn failed: {error}", {"kind": "spawn_failed", "error": error})
            return job
        start = self.io.process_start(handle.pid)
        job.handle = handle
        self._set(job, runner={"pid": handle.pid, "start_time": start, "spawned_t": self.io.clock(),
                               "log": str(log_path), "exit_file": str(exit_path), "nonce": nonce},
                  phase="spawned", deadline_t=job.rec["spawn_intent"]["t"] + job.rec["timeout_s"] + CLEANUP_TAIL_S)
        return job

    # -- observation helpers -----------------------------------------------------------------------

    def _inspect(self, target: str) -> tuple[str, dict | None]:
        """``("present", info)`` with Docker's own container JSON, ``("absent", None)`` or ``("error", None)``."""
        result = self.io.docker(["docker", "inspect", "--type", "container", "--format", "{{json .}}", target])
        if result.returncode == 0:
            try:
                info = json.loads(result.stdout or "")
            except ValueError:
                return "error", None
            if (isinstance(info, dict) and isinstance(info.get("Id"), str) and _CONTAINER_ID.fullmatch(info["Id"])
                    and isinstance(info.get("State"), dict) and isinstance(info["State"].get("Running"), bool)):
                return "present", info
            return "error", None
        if _NO_SUCH.search(result.stderr or ""):
            return "absent", None
        return "error", None

    def _verify_container(self, rec: dict, info: dict, ledger: Ledger, *, check_name: bool = True) -> str | None:
        """Host-observed ownership (fix round 1 C1): Docker's name, the job directory as the container's only
        writable bind, the booked CPUs and memory, and no other live job owning the same container.
        ``check_name=False`` is for a container found by its bind (the manifest's name was false)."""
        name = rec["manifest"]["container_name"]
        if check_name and (info.get("Name") or "").lstrip("/") != name:
            return f"Docker names the container {info.get('Name')!r}, not {name}"
        binds = _rw_binds(info)
        if binds != [rec["job_dir"]]:
            return f"container {info['Id']} writes to {binds}, not only this job's directory {rec['job_dir']}"
        host = info.get("HostConfig") if isinstance(info.get("HostConfig"), dict) else {}
        if host.get("NanoCpus") != int(round(rec["cpus"] * 1e9)):
            return f"container {info['Id']} has NanoCpus {host.get('NanoCpus')!r}, not the booked {rec['cpus']} CPUs"
        if host.get("Memory") != memory_bytes(rec["memory"]):
            return f"container {info['Id']} has memory {host.get('Memory')!r}, not the booked {rec['memory']}"
        jobs = ledger.snapshot()["jobs"]
        for other, booking in jobs.items():
            if other == rec["job_id"] or booking["status"] not in LIVE_STATES:
                continue
            checked = self._checked(other, jobs)
            if isinstance(checked, RecordDefect):
                continue  # a damaged record claims nothing; recovery HALTs on it and keeps its booking
            if checked.rec["container"] is not None and checked.rec["container"]["id"] == info["Id"]:
                return f"container {info['Id']} is already owned by job {other}"
        try:
            if parse_time(info.get("Created")) < 0:
                raise ValueError("before the epoch")
        except ValueError:
            return f"container {info['Id']} has no readable creation time"
        return None

    def _containers_bound_to(self, job_dir: str) -> tuple[str, list[dict]]:
        """Independent absence evidence (fix round 2 C1): every container on the host, whatever its name, whose
        writable mounts include ``job_dir``. ``("error", [])`` if Docker cannot list or inspect them."""
        listing = self.io.docker(["docker", "ps", "-a", "--no-trunc", "--format", "{{.ID}}"])
        if listing.returncode != 0:
            return "error", []
        found = []
        for cid in (listing.stdout or "").split():
            state, info = self._inspect(cid)
            if state == "absent":
                continue
            if state != "present":
                return "error", []
            if job_dir in _rw_binds(info):
                found.append(info)
        return "ok", found

    def _runner_status(self, job: _Job) -> tuple[str, int | None]:
        """``("alive"|"gone"|"unknown", exit status)`` (fix round 1 C3).

        The status comes only from the wrapper's authenticated receipt, which it writes after waiting for the
        runner. Without a receipt, a dead wrapper is not proof: only an empty wrapper session proves the
        runner is gone, and an unreadable ``/proc`` is ``unknown``."""
        runner = job.rec["runner"]
        code = self.io.read_exit(runner["exit_file"], runner["nonce"])
        if code is not None:
            if job.handle is not None:
                job.handle.poll()  # reap the wrapper
            return "gone", code
        if job.handle is not None:
            if job.handle.poll() is None:
                return "alive", None
        elif runner["start_time"] is not None:
            state = self.io.process_state(runner["pid"], runner["start_time"])
            if state != "gone":
                return state, None
        session = self.io.session_alive(runner["pid"])
        if session is True:
            return "alive", None
        if session is False:
            return "gone", None
        return "unknown", None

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
        """``("absent", None)``, ``("ok", block)`` or ``("bad", reason)``. These self-reported fields are only
        a first filter; ownership is decided from Docker's view (``_verify_container``)."""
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
            if started < 0:
                raise ValueError("before the epoch")
        except ValueError as exc:
            return "bad", f"manifest.json started_at: {exc}"
        return "ok", {"container_name": name, "started_t": started, "sha256": sha, "learner": data.get("learner"),
                      "read_t": self.io.clock()}

    # -- the per-job state machine -----------------------------------------------------------------

    def _tick(self, job: _Job) -> None:
        now = self.io.clock()
        try:
            for phase, step in (("spawned", self._tick_spawned), ("named", self._tick_named),
                                ("owned", self._tick_owned), ("absent", self._tick_absent)):
                if not job.done and job.rec["phase"] == phase:
                    step(job, now)
        except OwnershipLost as exc:
            job.done = job.lost = True
            self._halt_supervision(f"job {job.job_id}: lost its monitor claim ({exc})")
        except RecordDamaged as exc:
            # Its record on disk (or the one about to be written) is not a valid host job record: stop acting
            # on it. Its slot and bound stay booked; recover reports it.
            job.done = job.lost = True
            self._halt_supervision(f"{exc}; its host job record is damaged, so it is no longer supervised and "
                                   "its slot and bound stay booked")

    def _tick_spawned(self, job: _Job, now: float) -> None:
        jid = job.job_id
        state, value = self._read_manifest(job)
        if state == "absent":
            runner, code = self._runner_status(job)
            if runner == "unknown":
                self._hold(job, "runner_unknown", f"job {jid}: whether its runner is alive cannot be read")
                return
            if runner == "alive":
                if now - job.rec["runner"]["spawned_t"] > self.manifest_window_s and not job.rec["manifest_overdue"]:
                    self._set(job, manifest_overdue=True)
                    self._halt_supervision(f"job {jid}: no manifest.json within {self.manifest_window_s:g} s of "
                                           "spawn; its slot and bound stay booked")
                return
            state, value = self._read_manifest(job)  # the runner may have written it just before exiting
            if state == "absent":
                # Positive proof of no launch: the runner (proven gone) writes manifest.json before it creates
                # any container.
                self._close_not_launched(job, code, "the runner is gone without having written manifest.json",
                                         {"kind": "runner_gone_no_manifest"})
                return
        if state == "bad":
            self._hold(job, "ambiguous_manifest", f"job {jid}: {value}")
            return
        self._set(job, manifest=value, phase="named")

    def _tick_named(self, job: _Job, now: float) -> None:
        jid, name = job.job_id, job.rec["manifest"]["container_name"]
        state, info = self._inspect(name)
        if state == "present":
            with self._ledger() as ledger:
                problem = self._verify_container(job.rec, info, ledger)
                if problem is None:
                    created = parse_time(info["Created"])
                    self._set(job, ledger, container={"id": info["Id"], "resolved_t": now, "created_t": created},
                              deadline_t=created + job.rec["timeout_s"] + CLEANUP_TAIL_S, phase="owned")
            if problem is not None:
                self._hold(job, "ownership", f"job {jid}: host-observed ownership refused: {problem}")
            return
        runner, code = self._runner_status(job)
        if runner == "unknown":
            self._hold(job, "runner_unknown", f"job {jid}: whether its runner is alive cannot be read")
            return
        if state == "error":
            if now > job.rec["deadline_t"]:
                self._hold(job, "unresolved_name", f"job {jid}: container {name} never resolved to an ID by its "
                                                   "deadline")
            return
        # The manifest's name is absent. The name is self-reported, so look for any container bound to this
        # job's directory before treating the container as never made or already gone (fix round 2 C1).
        scan, found = self._containers_bound_to(job.rec["job_dir"])
        if scan == "error":
            if runner == "gone" or now > job.rec["deadline_t"]:
                self._hold(job, "unresolved_name", f"job {jid}: Docker cannot list the containers, so the absence "
                                                   "of one bound to its directory cannot be proven")
            return
        if found:
            problem = None
            if len(found) > 1:
                problem = f"{len(found)} containers are bound to its directory"
            else:
                info = found[0]
                with self._ledger() as ledger:
                    problem = self._verify_container(job.rec, info, ledger, check_name=False)
                    if problem is None:
                        # HALT is durable before the owned transition (fix round 3): a crash in between leaves
                        # the job named under HALT, and recovery adopts it again.
                        reason = (f"job {jid}: manifest named {name}, but Docker shows container {info['Id']} "
                                  "bound to its directory; adopted and held to its deadline")
                        ledger.halt(reason)
                        self._supervision_halts.append(reason)
                        self._halt_reasons.append(reason)
                        created = parse_time(info["Created"])
                        self._set(job, ledger, container={"id": info["Id"], "resolved_t": now, "created_t": created,
                                                          "adopted_by_bind": (info.get("Name") or "").lstrip("/")},
                                  deadline_t=created + job.rec["timeout_s"] + CLEANUP_TAIL_S, phase="owned")
            if problem is not None:
                self._hold(job, "ownership", f"job {jid}: manifest name {name} is absent and a container bound to "
                                             f"its directory cannot be adopted: {problem}")
            return
        if runner == "alive":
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
        state, info = self._inspect(cid)
        if state == "absent":
            self._set(job, absence_t=now, phase="absent")
            return
        if state == "present" and info["State"]["Running"]:
            cpu = self.io.read_cpu_s(cid)
            if cpu is not None:
                self._mutate(job, lambda rec: rec["polls"].append([now, cpu]))
            else:
                again, info = self._inspect(cid)
                if again == "absent":
                    self._set(job, absence_t=now, phase="absent")
                    return
                if again == "present" and info["State"]["Running"]:
                    self._set(job, poll_failed=True)
                    self._halt_supervision(f"job {jid}: the cgroup read of running owned container {cid} failed")
        if now > job.rec["deadline_t"]:
            self._enforce_deadline(job, now)

    def _enforce_deadline(self, job: _Job, now: float) -> None:
        jid, cid = job.job_id, job.rec["container"]["id"]
        events = []
        failures = []
        state, info = self._inspect(cid)
        if state == "absent":
            self._set(job, absence_t=now, phase="absent")
            return
        if state != "present" or info["State"]["Running"]:
            killed = self.io.docker(["docker", "kill", cid])
            events.append({"t": now, "event": "kill", "returncode": killed.returncode})
            if killed.returncode != 0 and not (_NO_SUCH.search(killed.stderr or "")
                                               or _NOT_RUNNING.search(killed.stderr or "")):
                failures.append(f"docker kill {cid} failed: {(killed.stderr or '').strip()}")
        removed = self.io.docker(["docker", "rm", "-f", cid])
        events.append({"t": now, "event": "rm", "returncode": removed.returncode})
        if removed.returncode != 0 and not _NO_SUCH.search(removed.stderr or ""):
            failures.append(f"docker rm -f {cid} failed: {(removed.stderr or '').strip()}")
        state, _ = self._inspect(cid)
        self._mutate(job, lambda rec: rec["events"].extend(events))
        if failures:
            self._halt_supervision(f"job {jid}: past its deadline, " + "; ".join(failures))
        if state == "absent":
            self._set(job, absence_t=self.io.clock(), phase="absent")
            return
        self._hold(job, "orphan", f"job {jid}: container {cid} outlived its deadline and is still present"
                   + (" (" + "; ".join(failures) + ")" if failures else ""), orphan=True)

    def _tick_absent(self, job: _Job, now: float) -> None:
        runner, code = self._runner_status(job)
        limit = max(job.rec["deadline_t"] or now, job.rec["absence_t"]) + RUNNER_EXIT_GRACE_S
        if runner != "gone" and now <= limit:
            return  # let the runner finish its final manifest
        self._finalize(job, absence_t=job.rec["absence_t"], code=code if runner == "gone" else None)

    # -- ending a job ------------------------------------------------------------------------------

    def _digest_outputs(self, rec: dict) -> tuple[dict, list]:
        """SHA-256 of every regular file under the entry output path, read from the job directory and keyed by
        the path relative to it. Symlinks, other non-regular entries, unreadable files and a missing output
        are listed as errors."""
        if rec["entry_output"] is None:
            return {}, []
        job_dir, output = Path(rec["job_dir"]), Path(rec["entry_output"])
        digests, errors = {}, []
        rel_output = output.relative_to(job_dir).as_posix()
        if output.is_symlink():
            return {}, [f"{rel_output} is a symlink"]
        if output.is_file():
            try:
                return {rel_output: _sha256_file(output)}, []
            except OSError as exc:
                return {}, [f"{rel_output} cannot be read: {exc}"]
        if not output.is_dir():
            return {}, [f"{rel_output} is missing"]
        for dirpath, dirnames, filenames in os.walk(output, onerror=lambda exc: errors.append(f"walk: {exc}")):
            for name in sorted(dirnames):
                if (Path(dirpath) / name).is_symlink():
                    errors.append(f"{(Path(dirpath) / name).relative_to(job_dir)} is a symlink")
            for name in sorted(filenames):
                path = Path(dirpath) / name
                rel = path.relative_to(job_dir).as_posix()
                if path.is_symlink() or not path.is_file():
                    errors.append(f"{rel} is not a regular file")
                    continue
                try:
                    digests[rel] = _sha256_file(path)
                except OSError as exc:
                    errors.append(f"{rel} cannot be read: {exc}")
        if not digests and not errors:
            errors.append(f"{rel_output} holds no files")
        return dict(sorted(digests.items())), errors

    def _charge_start(self, rec: dict) -> float | None:
        """The charge's start (fix round 2): bounded by the durable pre-spawn intent and Docker's verified
        creation time, never moved forward to when the PID was recorded. With a verified container, the
        earlier of the manifest's start and Docker's creation, but not before the intent; otherwise the
        intent (the conservative fallback)."""
        intent = (rec.get("spawn_intent") or {}).get("t")
        if rec.get("container"):
            start = rec["container"]["created_t"]
            if rec.get("manifest"):
                start = min(start, rec["manifest"]["started_t"])
            return start if intent is None else max(intent, start)
        if intent is not None:
            return intent
        return rec["manifest"]["started_t"] if rec.get("manifest") else None

    def _finalize(self, job: _Job, *, absence_t: float, code: int | None) -> None:
        """Absence is proven: write the end block, then reconcile the job at its RS-C3 charge."""
        rec = job.rec
        job_dir = Path(rec["job_dir"])
        final, final_sha = self._read_json(job_dir / "manifest-final.json")
        final = final if isinstance(final, dict) else None
        post = (job_dir / "manifest-post.json").exists()
        removal_proven = final is not None and final.get("container_removed") is True
        if (rec.get("container") or {}).get("adopted_by_bind") is not None:
            # The runner named a container that was not its own (fix round 3): its removal claim and
            # ended_at are uncorroborated, so the charge runs to the supervisor's confirmed absence.
            removal_proven = False
        end_t = absence_t
        if removal_proven:
            try:
                end_t = parse_time(final.get("ended_at"))
            except ValueError:
                removal_proven = False
        started = self._charge_start(rec)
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
        revision = rec.get("revision") or {}
        learner_start = rec["manifest"]["learner"] if rec["manifest"] else None
        learner_end = final.get("learner") if final else None
        learner_changed = final.get("learner_changed") if final else None
        learner_clean = (isinstance(learner_start, dict) and isinstance(learner_end, dict)
                         and learner_start.get("dirty") == [] and learner_end.get("dirty") == []
                         and revision.get("dirty") == [] and bool(revision.get("head"))
                         and learner_start.get("head") == revision.get("head")
                         and learner_end.get("head") == revision.get("head")
                         and learner_changed is False)
        final_exit = final.get("exit_status") if final else None
        runner_success = (code == 0 and final_exit == 0 and type(final_exit) is int and not post and learner_clean)
        digests, digest_errors = self._digest_outputs(rec)
        output_ok = rec["entry_output"] is None or (bool(digests) and not digest_errors)
        status = "success" if runner_success and output_ok else "failed"
        end = {
            "t": self.io.clock(), "status": status, "runner_success": runner_success, "output_ok": output_ok,
            "process_exit": code, "manifest_final_sha256": final_sha, "final_exit_status": final_exit,
            "manifest_post_present": post, "revision": revision, "learner_start": learner_start,
            "learner_end": learner_end, "learner_changed": learner_changed, "learner_clean": learner_clean,
            "container_removed": final.get("container_removed") if final else None,
            "removal_proven": removal_proven, "absence_t": absence_t, "charge_start_t": started,
            "charge_end_t": end_t, "id_confirmed": id_confirmed, "charge_cpu_s": charge,
            "verified_peak_cpu_s": peak, "charged_cpu_s": charged, "digests": digests, "digest_errors": digest_errors,
        }
        with self._ledger() as ledger:
            end["c11"] = self._c11_decision(ledger, {**rec, "phase": "ended", "end": end})
            self._set(job, ledger, phase="ended", end=end)
            self._reconcile(ledger, self._valid(self._validate(job.rec, job.job_id, ledger.snapshot()["jobs"])))
        job.done = True

    def _close_not_launched(self, job: _Job, code: int | None, why: str, proof: dict,
                            ledger: Ledger | None = None) -> None:
        """Close at 0 under one lock: the record (reread, claim checked) and the booking. ``proof`` is the
        no-launch evidence persisted in the end block (``NO_LAUNCH_KINDS``); the validator accepts a zero
        charge only with it and with the record state it names. A ``spawn_intent`` without a PID is none."""
        if ledger is None:
            with self._ledger() as held:
                return self._close_not_launched(job, code, why, proof, held)
        end = {"t": self.io.clock(), "status": "not_launched", "runner_success": False, "process_exit": code,
               "why": why, "no_launch": dict(proof), "charge_cpu_s": 0.0, "charged_cpu_s": 0.0, "digests": {},
               "digest_errors": []}
        end["c11"] = self._c11_decision(ledger, {**job.rec, "phase": "ended", "end": end})
        self._set(job, ledger, phase="ended", end=end)
        self._reconcile(ledger, self._valid(self._validate(job.rec, job.job_id, ledger.snapshot()["jobs"])))
        job.done = True

    # -- unowned containers ------------------------------------------------------------------------

    def _check_unowned(self, known: dict | None = None) -> None:
        """HALT on a ``spire-learn-runtime-*`` container that no live job verifiably owns: either its ID is a
        live job's verified container, or Docker shows its only writable bind is the directory of a live job
        that has not bound a container yet. Containers are listed before the owners are read, and a candidate
        that is gone when re-inspected is ignored.

        ``known`` maps job IDs to what the caller already holds for them (a ``ValidRecord``, a ``_Job`` this
        supervisor monitors, or a ``RecordDefect``); those are reused, not read again. Every other live job's
        record goes through the validator. A job with a defective record owns nothing here."""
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
        bound, pending = set(), set()
        with self._ledger() as ledger:
            jobs = ledger.snapshot()["jobs"]
        for jid, booking in jobs.items():
            if booking["status"] not in LIVE_STATES:
                continue
            checked = (known or {}).get(jid)
            if checked is None:
                checked = self._checked(jid, jobs)
            if isinstance(checked, RecordDefect):
                if jid not in (known or {}):  # the caller has not reported it: name the job, not only a container
                    self._halt_supervision(f"job {jid}: its host job record is damaged ({checked.why}), so no "
                                           "runtime container can be attributed to it")
                continue
            rec = checked.rec
            if rec["container"] is not None:
                bound.add(rec["container"]["id"])
            else:
                pending.add(rec["job_dir"])
        for cid, name in listed:
            if cid in bound:
                continue
            state, info = self._inspect(cid)
            if state == "absent":
                continue
            if state == "present":
                if info["Id"] in bound:
                    continue
                binds = _rw_binds(info)
                if len(binds) == 1 and binds[0] in pending:
                    continue
                self._halt_supervision(f"unowned runtime container {name} ({cid}) is present")
            else:
                self._halt_supervision(f"runtime container {name} ({cid}) cannot be inspected to verify its owner")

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

    def _stored_limits(self, lane: str) -> tuple[int | None, float | None]:
        with self._ledger() as ledger:
            record = ledger.snapshot()["lanes"].get(lane) or {}
        return record.get("stop_censored_at"), record.get("abandon_cpu_s_per_run")

    def _c11_decision(self, ledger: Ledger, rec: dict) -> dict:
        """The lane's C11 decision for a job that is about to end, made once under the ledger lock and stored
        in its end block (fix round 5 I1). ``rec`` is the record with that end block, so its summary and its
        charge count. Release, settlement and recovery publish this decision and never re-derive it: a sibling
        that ends later must not average an already-made trip away."""
        lane, t = rec["lane"], self.io.clock()
        record = ledger.snapshot()["lanes"].get(lane) or {}
        # The record is validated like any other in the lane, with a provisional decision in place.
        pending = {**rec, "end": {**rec["end"], "c11": {"t": t, "trip": None}}}
        trip = self._limit_trip(lane, (record.get("stop_censored_at"), record.get("abandon_cpu_s_per_run")),
                                ledger=ledger, pending=pending)
        return {"t": t, "trip": trip}

    def _reconcile(self, ledger: Ledger, valid: ValidRecord) -> None:
        """Release a job's slot from its validated, durable end block, with the C11 trip stored there, if any,
        made HALT before the release and logged in the same ledger commit (fix rounds 3 and 5 I1)."""
        rec, end = valid.rec, valid.end
        charge, trip = end["charge_cpu_s"], end["c11"]["trip"]
        ledger.end_job(rec["lane"], rec["job_id"], charge, end["status"],
                       verified_peak_cpu_s=end.get("verified_peak_cpu_s") if charge is None else None,
                       halt_reason=trip)
        if trip:
            self._halt_reasons.append(trip)

    def _settle_ended(self, ledger: Ledger) -> list[str]:
        """Under the ledger lock, before a job is admitted or a spawn is authorized (fix round 4 I1): reconcile
        every live booking whose record already has a durable end block. Such a job was left by a supervisor
        that died between persisting the end block and committing the release (``_finalize`` and
        ``_close_not_launched`` hold this lock across both writes, so no live supervisor can be seen in
        between). Its C11 trip, if any, is published with the release by ``_reconcile``, so the start checks
        that follow see HALT. Every live booking's record must pass ``validate_job_record``; a missing,
        damaged or incomplete one refuses the start (``pending_end``) and keeps its booking."""
        ledger._require_open()
        settled = []
        jobs = ledger.snapshot()["jobs"]
        for jid, booking in sorted(jobs.items()):
            if booking["status"] not in LIVE_STATES:
                continue
            checked = self._checked(jid, jobs)
            if isinstance(checked, RecordDefect):
                raise _refuse("pending_end", f"{checked}; its host job record cannot be used, so its booking stays "
                                             "until trustworthy host evidence is restored (see recover)")
            if checked.end is None:
                continue
            self._reconcile(ledger, checked)
            settled.append(jid)
        return settled

    def _publish_trip(self, lane: str, ledger: Ledger) -> str | None:
        """A trip already standing on a reconciled lane (one left by older code or a lost write): HALT."""
        record = ledger.snapshot()["lanes"].get(lane) or {}
        trip = self._limit_trip(lane, (record.get("stop_censored_at"), record.get("abandon_cpu_s_per_run")),
                                ledger=ledger)
        if trip:
            ledger.halt(trip)
            self._halt_reasons.append(trip)
        return trip

    def _limit_trip(self, lane: str, limits, ledger: Ledger | None = None, pending: dict | None = None) -> str | None:
        """C11, when a job ends and before a lane launches: the lane's censored runs (summed over its
        successful gameplay chunks' ``summary.json`` aggregates, read from bytes that match the record's
        digest) reaching ``stop_censored_at``, or its CPU-s per completed run exceeding
        ``abandon_cpu_s_per_run``. The CPU-s are the lane's reconciled spend plus the charge of every ended
        job whose booking is still live. ``pending`` is the record of a job about to end, with its end block."""
        stop, abandon = limits
        if stop is None and abandon is None:
            return None
        if ledger is None:
            with self._ledger() as held:
                return self._limit_trip(lane, limits, held, pending)
        jobs = ledger.snapshot()["jobs"]
        try:  # the lane-level guard (Task 2-H fix round 2): C11 either decides or stops the lane, never escapes
            return self._lane_c11(lane, stop, abandon, ledger, jobs, pending)
        except Exception as exc:
            if _ledger_broken(exc):
                raise
            return f"lane {lane}: the C11 calculation failed ({_describe(exc)}), so the lane stops (C11)"

    def _lane_c11(self, lane: str, stop, abandon, ledger: Ledger, jobs: dict, pending: dict | None) -> str | None:
        records = {}
        # Every record file of the lane and every booking of the lane: a booked job whose record is missing is
        # a named stop like any other defective record (its runs and charge would otherwise go uncounted).
        paths = sorted(self.jobs_dir.glob(f"{lane}.*.json")) if self.jobs_dir.is_dir() else []
        jids = {path.name[:-len(".json")] for path in paths} | {jid for jid, job in jobs.items() if job["lane"] == lane}
        for jid in sorted(jids):  # one at a time: a defective record is a named stop, not a crash or a silent pass
            records[jid] = self._checked(jid, jobs)
        if pending is not None:
            records[pending["job_id"]] = self._validate(pending, pending["job_id"], jobs)
        censored = runs = 0
        ended = []
        for jid, checked in records.items():
            if isinstance(checked, RecordDefect):
                return f"lane {lane}: the job record of {jid} cannot be used for the C11 rules ({checked.why})"
            rec, end = checked.rec, checked.end
            if end is None:
                continue
            ended.append(rec)
            try:
                if end["status"] != "success" or not _kind(rec["kind"]).gameplay:
                    continue
                path = Path(rec["entry_output"]) / "summary.json"
                rel = path.relative_to(rec["job_dir"]).as_posix()
                data = path.read_bytes()
                if end["digests"].get(rel) != hashlib.sha256(data).hexdigest():
                    raise ValueError(f"{rel} does not match the digest in the job record")
                aggregates = json.loads(data)["aggregates"]
                counts, count = aggregates["censored"], aggregates["runs"]
                if (not isinstance(counts, dict) or type(count) is not int or count < 0
                        or not all(type(v) is int and v >= 0 for v in counts.values())
                        or sum(counts.values()) > count):
                    raise ValueError("bad aggregates (counts must be non-negative ints, censored <= runs)")
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                return f"lane {lane}: the summary of {rec['job_id']} cannot be used for the C11 rules ({exc})"
            censored += sum(counts.values())
            runs += count
        if stop is not None and censored >= stop:
            return f"lane {lane}: {censored} censored runs reach the STOP at {stop} (C11)"
        if abandon is not None and runs > 0:
            # Validated end blocks: each charge is a finite, nonnegative JSON number, used as it is. A sum out of
            # range (``fsum`` raises OverflowError) is a named stop through the lane-level guard.
            unreconciled = [rec["end"]["charged_cpu_s"] for rec in ended
                            if rec["job_id"] in jobs and jobs[rec["job_id"]]["status"] in LIVE_STATES]
            spent = math.fsum([ledger.reconciled_cpu_s(lane), *unreconciled])
            if spent / runs > abandon:
                return (f"lane {lane}: abandon, {spent / runs:.1f} CPU-s per completed run exceeds "
                        f"{abandon:g} (C11)")
        return None

    def _expected_failure_matches(self, rec: dict) -> bool:
        """A declared negative passes only with the full host evidence (fix round 1 I4): a known process exit
        and the final manifest's exit both equal to the declared code, no ``manifest-post.json``, and the
        declared diagnostic in the job's logs."""
        declared, end = rec["expected_failure"], rec["end"]
        if end["status"] != "failed" or end.get("manifest_post_present") or end.get("learner_clean") is not True:
            return False
        if end["process_exit"] is None or end["process_exit"] != declared["exit_code"]:
            return False
        if end.get("final_exit_status") != declared["exit_code"]:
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
        if job.refused is not None:
            return "refused"
        if job.lost:
            return "lost"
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
                checked = self._checked(jid, jobs)
                if isinstance(checked, RecordDefect) or checked.rec["phase"] == "held":
                    return True
        return False

    def _lane_exhausted(self, lane: str, bound: float) -> bool:
        with self._ledger() as ledger:
            record = ledger.snapshot()["lanes"].get(lane)
            if record is None:
                return False
            return ledger.reconciled_cpu_s(lane) + bound > record["reservation_core_h"] * CORE_H_CPU_S

    def _lane_siblings_settled(self, lane: str) -> bool:
        """T1-C3 across invocations (fix round 1 I2): from the locked ledger, the lane has no live job left
        that is still being monitored. A live sibling that is orphaned or held is an explicit stop (T2-C7):
        waiting for it would never end."""
        with self._ledger() as ledger:
            jobs = ledger.snapshot()["jobs"]
        live = [jid for jid, j in jobs.items() if j["lane"] == lane and j["status"] in LIVE_STATES]
        for jid in live:
            if jobs[jid]["status"] == ORPHANED:
                return True
            checked = self._checked(jid, jobs)
            if isinstance(checked, RecordDefect) or checked.rec["phase"] == "held":
                return True
        return not live

    def run_job(self, spec: JobSpec) -> dict:
        return self.run_lane(spec.lane, [spec])

    def run_lane(self, lane: str, specs, *, spare: JobSpec | None = None, parallel: int = 1,
                 stop_censored_at=None, abandon_cpu_s_per_run=None) -> dict:
        """Run ``specs`` in order, one or two at a time, under the lane rules (plan Task 2 ``lane``; C11,
        C26, ruling T1-C3). Returns ``{"lane", "exit", "stop", "jobs": [{label, job_id, outcome, ...}]}``."""
        with self.lease():
            return self._run_lane(lane, specs, spare=spare, parallel=parallel, stop_censored_at=stop_censored_at,
                                  abandon_cpu_s_per_run=abandon_cpu_s_per_run)

    def _run_lane(self, lane, specs, *, spare, parallel, stop_censored_at, abandon_cpu_s_per_run) -> dict:
        result = {"lane": lane, "exit": None, "stop": None, "jobs": []}
        supervision_before = len(self._supervision_halts)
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
            if limits != self._stored_limits(lane):
                with self._ledger() as ledger:  # durable before any launch (fix round 1 I1)
                    ledger.set_lane_limits(lane, *limits)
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

        def waited_too_long() -> bool:
            nonlocal wait_since
            now = self.io.clock()
            wait_since = now if wait_since is None else wait_since
            return self.max_wait_s is not None and now - wait_since > self.max_wait_s

        self._check_unowned()
        trip = self._limit_trip(lane, limits)  # a restarted lane checks what already reconciled first
        if trip:
            self._halt(trip)
            stop(EXIT_LIMIT_TRIP, trip)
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
                        elif waited_too_long():
                            queue.pop(0)
                            entry(p)["outcome"] = "refused"
                            stop(EXIT_REFUSED, f"{exc} (waited {self.io.clock() - wait_since:.0f} s)")
                    elif "lane_reservation" in exc.codes and self._lane_exhausted(lane, p.bound) and not (
                            {"halt", "cap_reached", "global_cap"} & set(exc.codes)):
                        queue.pop(0)
                        entry(p)["outcome"] = "refused_lane_exhausted"
                        reason = (f"lane {lane} is at its reservation: job {p.job_id} (bound {p.bound:.0f} CPU-s) "
                                  "no longer fits after the lane's reconciled spend")
                        pending_halt = reason  # T1-C3: HALT once the lane's live siblings are reconciled
                        result["stop"] = result["stop"] or reason
                        wait_since = None
                    else:
                        queue.pop(0)
                        entry(p)["outcome"] = "refused"
                        stop(EXIT_REFUSED, str(exc))
                    break
                queue.pop(0)
                wait_since = None
                job = self.launch(p.job_id)
                entry(p)["outcome"] = "running"
                active[p.job_id] = job
                if job.done:  # refused at the spawn transition, or the spawn itself failed
                    break
            finished = [jid for jid, job in active.items() if job.done]
            if not finished:
                if not active:
                    if pending_halt is not None and (self._lane_siblings_settled(lane) or waited_too_long()):
                        self._halt(pending_halt)
                        stop(EXIT_LANE_EXHAUSTED, pending_halt)
                        pending_halt = None
                    if pending_halt is None and (stop_exit is not None or not queue):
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
                if outcome == "refused":
                    stop(EXIT_REFUSED, f"job {jid}: {job.refused}")
                    continue
                if outcome in ("held", "lost"):
                    stop(EXIT_HALTED, job.rec.get("held_reason") or f"job {jid}: {outcome}")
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
        supervision = sorted(set(self._supervision_halts[supervision_before:]))
        if supervision:  # an ownership or cleanup HALT outranks the lane's own stop
            stop_exit = EXIT_HALTED
            result["stop"] = "; ".join(supervision + ([result["stop"]] if result["stop"] else []))
        result["exit"] = EXIT_OK if stop_exit is None else stop_exit
        result["jobs"] = list(entries.values())
        result["halted"] = (self.state_dir / HALT_NAME).exists()
        return result

    # -- recovery ----------------------------------------------------------------------------------

    def recover(self) -> dict:
        """Re-adopt or reconcile every unfinished job whose monitor is gone (spec §8 "Recovery"). A job still
        monitored by a live supervisor is left alone. Each decision rereads the record under the ledger lock
        after the claim, so a no-launch proof and the release of its exposure are one atomic step."""
        with self.lease():
            return self._recover()

    def _recover(self) -> dict:
        result = {"exit": None, "jobs": [], "stop": None}
        supervision_before = len(self._supervision_halts)
        halts_before = len(self._halt_reasons)
        reconciled_lanes: set[str] = set()
        adopted: list[_Job] = []
        holds: list[tuple[_Job, str, str]] = []
        halts: list[str] = []
        # Every unit of work below (each lane's C11 sweep, each job's scan, hold and tick, each ownership scan)
        # runs under a guard: an exception that is not the ledger's own (``_ledger_broken``) becomes a durable
        # HALT naming the lane or job, its booking is kept, and recovery goes on with the rest (fix round 2).
        with self._ledger() as ledger:
            limited = [lane for lane, record in sorted(ledger.snapshot()["lanes"].items())
                       if record.get("stop_censored_at") is not None or record.get("abandon_cpu_s_per_run") is not None]
        for lane in limited:  # a trip left unpublished by a crash after reconciliation (fix round 2 I1)
            try:
                with self._ledger() as ledger:
                    self._publish_trip(lane, ledger)
            except Exception as exc:
                self._contain(f"lane {lane}: the C11 sweep", exc, "the lane is not released")
        jids = sorted(p.name[:-len(".json")] for p in self.jobs_dir.glob("*.json")) if self.jobs_dir.is_dir() else []
        seen: dict = {}  # job ID -> what this scan validated (and now holds) for it; reused by _check_unowned
        for jid in jids:
            action = None
            try:
                with self._ledger() as ledger:
                    booking = ledger.snapshot()["jobs"].get(jid)
                    live = booking is not None and booking["status"] in LIVE_STATES
                    # Each record on its own, through the one validator: a defective one HALTs by name, keeps its
                    # booking and never stops the valid jobs (fix round 5, Task 2-H).
                    checked = seen[jid] = self._checked(jid, ledger)
                    if isinstance(checked, RecordDefect):
                        halts.append(f"job {jid}: its host job record is damaged ({checked.why}); "
                                     + ("its slot and bound stay booked until trustworthy host evidence is restored"
                                        if live else "it has no live booking"))
                        action = (("incomplete end block: " if checked.part == "end" else "damaged record: ")
                                  + ("booking kept" if live else "no live booking"))
                    elif checked.end is not None:
                        if live:  # died between the two writes
                            self._reconcile(ledger, checked)
                            reconciled_lanes.add(checked.rec["lane"])
                            action = "reconciled from its end block"
                    elif (rec := self._claim(jid, ledger, checked.rec)) is None:
                        action = "left alone: a live supervisor monitors it"
                    else:
                        job = seen[jid] = _Job(rec)
                        if booking is None:
                            if rec["spawn_intent"] is None:
                                end = {"t": self.io.clock(), "status": "never_booked", "runner_success": False,
                                       "charge_cpu_s": 0.0, "charged_cpu_s": 0.0, "digests": {}, "digest_errors": []}
                                self._set(job, ledger, phase="ended", end=end)
                                action = "never booked"
                            else:
                                halts.append(f"job {jid}: a spawn_intent with no booking in the ledger")
                        elif booking["status"] == RECONCILED:
                            halts.append(f"job {jid}: reconciled in the ledger but its record has no end block")
                        elif rec["spawn_intent"] is None:
                            self._close_not_launched(job, None, "recover: no spawn_intent, so no runner was started",
                                                     {"kind": "no_spawn_intent"}, ledger)
                            reconciled_lanes.add(rec["lane"])
                            action = "closed at 0 (no spawn_intent)"
                        elif rec["runner"] is None:
                            reason = (f"job {jid}: spawn_intent without a recorded runner PID; its slot and bound stay "
                                      "booked until the controller proves no process or container names its directory")
                            holds.append((job, "no_pid", reason))
                            action = "held (spawn_intent without PID)"
                        elif rec["phase"] == "held":
                            kind = rec["held_kind"]
                            if kind == "orphan" and rec["container"]:
                                self._set(job, ledger, phase="owned")
                            elif kind == "unresolved_name" and rec["manifest"]:
                                self._set(job, ledger, phase="named")
                            elif kind == "runner_unknown":
                                self._set(job, ledger, phase=rec["held_phase"])
                            else:
                                halts.append(rec["held_reason"])
                                action = "still held"
                            if action is None:
                                adopted.append(job)
                                action = f"re-adopted ({job.rec['phase']})"
                        elif rec["phase"] in ("registered", "spawning"):
                            halts.append(f"job {jid}: phase {rec['phase']} with a recorded runner is ambiguous")
                        else:
                            adopted.append(job)
                            action = f"re-adopted ({rec['phase']})"
            except RecordDamaged as exc:  # a write this scan attempted was refused: report it and go on
                halts.append(f"{exc}; its host job record is damaged and its booking is unchanged")
                action = "damaged record: left as it is"
            except Exception as exc:
                self._contain(f"job {jid}", exc, "its slot and bound stay booked")
                action = f"recovery failed ({type(exc).__name__}): booking kept"
                adopted = [job for job in adopted if job.job_id != jid]
            if action:
                result["jobs"].append({"job_id": jid, "action": action})
        for reason in halts:
            self._halt_supervision(reason)
        for job, kind, reason in holds:
            if job.rec["phase"] == "held":
                self._halt_supervision(reason)
            else:
                try:
                    self._hold(job, kind, reason)  # HALTs before it writes
                except RecordDamaged as exc:  # damaged since the scan: report it and go on to the valid jobs
                    self._halt_supervision(f"{exc}; its host job record is damaged and its booking is unchanged")
                except Exception as exc:
                    self._contain(f"job {job.job_id}", exc, "its slot and bound stay booked")
        with self._ledger() as ledger:
            booked = ledger.snapshot()["jobs"]
        records = set(jids)
        for jid, booking in booked.items():
            if booking["status"] in LIVE_STATES and jid not in records:
                self._halt_supervision(f"job {jid}: booked in the ledger without a host job record")
        self._guarded_unowned(seen)  # the records this scan validated, not a second read of them
        defects = {jid: checked for jid, checked in seen.items() if isinstance(checked, RecordDefect)}
        active = {job.job_id: job for job in adopted}
        outcomes = {}
        first = True
        while active:
            if not first:
                self.io.sleep(self.poll_s)
                self._guarded_unowned({**defects, **active})
            first = False
            for job in list(active.values()):
                try:
                    self._tick(job)
                except Exception as exc:
                    self._contain(f"job {job.job_id}", exc,
                                  "it is no longer supervised and its slot and bound stay booked")
                    job.done = job.lost = True
                if job.done:
                    outcomes[job.job_id] = ("lost" if job.lost else "held" if job.held
                                            else job.rec["end"]["status"])
                    if job.rec.get("end"):
                        reconciled_lanes.add(job.rec["lane"])
                    del active[job.job_id]
        for lane in sorted(reconciled_lanes):  # C11 on every reconciliation, recovery included (fix round 1 I1)
            trip = self._limit_trip(lane, self._stored_limits(lane))
            if trip:
                self._halt(trip)
        result["outcomes"] = outcomes
        new_halts = sorted(set(self._halt_reasons[halts_before:]))
        supervision = self._supervision_halts[supervision_before:]
        result["exit"] = EXIT_HALTED if supervision else EXIT_LIMIT_TRIP if new_halts else EXIT_OK
        result["stop"] = "; ".join(new_halts) or None
        result["halted"] = (self.state_dir / HALT_NAME).exists()
        return result

    def _contain(self, subject: str, exc: Exception, kept: str) -> None:
        """Recovery's guard: re-raise ``exc`` if it is the ledger's own (``_ledger_broken``); otherwise write a
        durable supervision HALT naming ``subject`` and the exception. It never releases or charges anything:
        what ``subject`` holds stays as it is."""
        if _ledger_broken(exc):
            raise exc
        self._halt_supervision(f"{subject}: recovery stopped on {_describe(exc)}; {kept}")

    def _guarded_unowned(self, known: dict) -> None:
        try:
            self._check_unowned(known)
        except Exception as exc:
            self._contain("the ownership scan of runtime containers", exc,
                          "their owners cannot be verified, so nothing is released")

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
                "cap_raise": snap["cap_raise"], "cap_raise_2": snap.get("cap_raise_2"), "halted": ledger.halted,
                "reconciled_cpu_s": ledger.reconciled_cpu_s(),
                "running_exposure_cpu_s": ledger.running_exposure_cpu_s(),
                "committed_cpu_s": ledger.committed_cpu_s(), "lanes": lanes,
                "live_jobs": sorted(jid for jid, j in snap["jobs"].items() if j["status"] in LIVE_STATES),
                "bookings": {jid: {key: j[key] for key in ("lane", "status", "bound_cpu_s", "charge_cpu_s")}
                             for jid, j in sorted(snap["jobs"].items())},
            }
        halt_path = self.state_dir / HALT_NAME
        out["halt"] = halt_path.read_text().strip() if halt_path.exists() else None
        charges, mismatches = [], []
        for jid, job in snap["jobs"].items():
            if job["status"] != RECONCILED:
                continue
            checked = self._checked(jid, snap["jobs"])
            if isinstance(checked, RecordDefect) or checked.end is None:
                mismatches.append(jid)
                continue
            charged = checked.end["charged_cpu_s"]
            charges.append(charged)
            if charged != job["charge_cpu_s"]:
                mismatches.append(jid)
        out["record_charges_cpu_s"] = _cpu_total(charges)
        out["record_mismatches"] = sorted(mismatches)
        out["consistent"] = not mismatches and math.isclose(out["record_charges_cpu_s"], out["reconciled_cpu_s"],
                                                            rel_tol=0, abs_tol=1e-6)
        # A total beyond the float range is reported as inf and named here (Task 2-H2); each charge is unclamped.
        totals = {key: out[key] for key in ("reconciled_cpu_s", "running_exposure_cpu_s", "committed_cpu_s",
                                             "record_charges_cpu_s")}
        for name, lane in lanes.items():
            totals.update({f"lanes.{name}.{key}": lane[key] for key in ("reconciled_cpu_s", "running_exposure_cpu_s")})
        out["out_of_range"] = sorted(key for key, value in totals.items() if not math.isfinite(value))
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
    cap = sub.add_parser("set-cap", parents=[common],
                         help="raise the cap once to at most 750 core-h (C1); after exactly 700 -> 750, once more "
                              "to exactly 800 core-h (DISTILL-10X Q1)")
    cap.add_argument("--core-h", type=float, required=True)
    cap.add_argument("--reason", required=True)
    clear = sub.add_parser("clear-halt", parents=[common])
    clear.add_argument("--reason", required=True)
    sub.add_parser("status", parents=[common])
    sub.add_parser("recover", parents=[common],
                   help="re-adopt or reconcile unfinished jobs; a damaged job record HALTs and keeps its booking "
                        "until trustworthy host evidence is restored")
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
                    # HALT blocks admission too: publish a trip left pending by a crash first (fix round 4).
                    Supervisor(state_dir, cap_core_h=args.cap, io=io)._settle_ended(ledger)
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
