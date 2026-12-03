"""Launch and resource evidence for the search-teacher entries (``search_teacher_entry``, ``recipe_eval_entry``).

- ``MemoryEvidence``: the entry's own cgroup (v2), resolved from ``/proc/self/cgroup`` as
  ``scripts/neural/sustained_profile.memory_snapshot`` does, with the ``oom_kill`` baseline taken at start-up.
  ``snapshot()`` reads that group's ``memory.peak`` and the ``oom_kill`` increase since start-up. A counter that cannot
  be read is null, never a guess; an unresolvable group (no ``0::`` line, or a path leaving the tree) gives nulls.
- ``write_resource_failure``: ``resource-failure.json``, the snapshot plus the exception, written when the worker
  pool breaks. Only a positive ``oom_kill_increase`` there counts as a memory failure.
- ``create_exclusive_output``: the opt-in ``--exclusive-output`` directory, made with an exclusive ``mkdir`` (its
  parent must exist), and its ``launch.json`` (the entry, its argv, the directory's inode and the start time in
  nanoseconds), written before any result.

Importing this module has no side effects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import time

LAUNCH = "launch.json"
RESOURCE_FAILURE = "resource-failure.json"
PROC_CGROUP = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _oom_kills(directory: Path | None) -> int | None:
    """The group's ``oom_kill`` count from ``memory.events``, or None."""
    if directory is None:
        return None
    try:
        events = dict(line.split() for line in (directory / "memory.events").read_text().splitlines() if line)
        return int(events["oom_kill"])
    except (OSError, ValueError, KeyError):
        return None


@dataclass(frozen=True)
class MemoryEvidence:
    """The entry's cgroup and its ``oom_kill`` count at start-up (``start``)."""

    cgroup: str | None
    directory: Path | None
    oom_kill_baseline: int | None

    @classmethod
    def start(cls) -> MemoryEvidence:
        """Resolve this process's cgroup v2 group and record its ``oom_kill`` baseline."""
        try:
            group = next(line.split(":", 2)[2] for line in PROC_CGROUP.read_text().splitlines()
                         if line.startswith("0::"))
        except (OSError, StopIteration):
            return cls(None, None, None)
        if ".." in Path(group).parts:
            return cls(None, None, None)
        directory = CGROUP_ROOT / group.lstrip("/")
        return cls(group, directory, _oom_kills(directory))

    def snapshot(self) -> dict:
        """``{"cgroup", "memory_peak_bytes", "oom_kill_increase"}``: the group's ``memory.peak`` and its ``oom_kill``
        count less the start-up baseline (None when either is unreadable)."""
        peak = None if self.directory is None else _read_int(self.directory / "memory.peak")
        kills = _oom_kills(self.directory)
        increase = None if kills is None or self.oom_kill_baseline is None else kills - self.oom_kill_baseline
        return {"cgroup": self.cgroup, "memory_peak_bytes": peak, "oom_kill_increase": increase}


def write_resource_failure(directory: Path, memory: MemoryEvidence, error: BaseException) -> Path:
    """Write ``resource-failure.json`` in ``directory`` (exclusively): the memory snapshot and the exception."""
    path = Path(directory) / RESOURCE_FAILURE
    failure = {**memory.snapshot(), "error_type": f"{type(error).__module__}.{type(error).__qualname__}",
               "error": str(error)}
    with path.open("x", encoding="utf-8") as stream:
        json.dump(failure, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return path


def create_exclusive_output(path: Path, *, entry: str, argv: Sequence[str]) -> dict:
    """Create ``path`` with an exclusive ``mkdir`` (``FileExistsError`` if it exists, ``FileNotFoundError`` without
    its parent) and write its ``launch.json`` before anything else; returns the launch record."""
    start = time.time_ns()
    path = Path(path)
    path.mkdir()
    launch = {"entry": entry, "argv": [str(item) for item in argv], "inode": path.stat().st_ino,
              "start_time_ns": start}
    with (path / LAUNCH).open("x", encoding="utf-8") as stream:
        json.dump(launch, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return launch


__all__ = ["CGROUP_ROOT", "LAUNCH", "PROC_CGROUP", "RESOURCE_FAILURE", "MemoryEvidence", "create_exclusive_output",
           "write_resource_failure"]
