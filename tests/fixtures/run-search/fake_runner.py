#!/usr/bin/env python3.12
"""A stand-in for ``runtime_container.py`` and Docker, for the run-search supervisor tests (Task 2).

Nothing here starts a container or touches the Gym. It provides:

- ``FakeDocker``: a container table (in memory, or a JSON file shared between processes) that answers the
  supervisor's ``docker inspect``, ``kill``, ``rm -f`` and ``ps`` calls, with injectable failures. Running
  containers get a fake cgroup ``cpu.stat`` under ``cgroup_root``, removed when they stop, as on the host.
- ``runner_steps``: the runner's life as a generator that yields the seconds it sleeps. It writes
  ``manifest.json``, creates the container, lets it run (respecting its own ``--timeout`` unless told not
  to), writes the entry outputs and logs, removes the container, then writes ``manifest-final.json`` and,
  on demand, ``manifest-post.json``. Every step is driven by a scenario dict (``SCENARIO_DEFAULTS``).
- Script mode: ``fake_runner.py <the rendered runtime_container argv without the interpreter and path>``,
  with ``FAKE_RUNNER_SCENARIO`` (JSON), ``FAKE_DOCKER_STATE`` (path) and ``FAKE_CGROUP_ROOT``. The argv is
  parsed by the real ``runtime_container.main`` (its ``run`` is replaced), so a rendering that the real
  runner would refuse fails here too.
"""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[3]

SCENARIO_DEFAULTS = {
    "verify_s": 0.0,  # profile verification before manifest.json
    "manifest": True,  # False: exit before writing manifest.json (no container is ever made)
    "exit_before_manifest": 1,
    "manifest_output": None,  # name another job's directory in the manifest
    "create_delay_s": 0.0,  # between manifest.json and docker create
    "create": True,
    "run_s": 10.0,  # container runtime
    "cpu_rate": 1.0,  # CPU-s per second while running
    "ignore_timeout": False,  # the runner does not enforce its own --timeout
    "entry_exit": 0,
    "outputs": {},  # path relative to the job directory -> JSON value or text
    "stdout": "",
    "stderr": "",
    "remove": True,  # the runner removes its container
    "final": True,
    "container_removed": None,  # override the final manifest's value
    "exit_status": None,  # override the final manifest's exit_status
    "process_exit": None,  # override the process exit
    "post": False,  # write manifest-post.json
    "learner": {"head": "a" * 40, "dirty": []},
    "learner_end": None,
    "hang_s": 0.0,  # stay alive after the final manifest
    "step_s": 5.0,
}


def scenario(**overrides) -> dict:
    unknown = set(overrides) - set(SCENARIO_DEFAULTS)
    if unknown:
        raise KeyError(f"unknown scenario keys {sorted(unknown)}")
    return {**SCENARIO_DEFAULTS, **overrides}


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def _write_json_exclusive(path: Path, value) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.link(tmp, path)
    tmp.unlink()


class Result:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class FakeDocker:
    """Containers keyed by ID: ``{id, name, running, started_t, stopped_t, cpu_rate, exit_code}``.

    ``fail`` holds the injected failures: ``inspect``, ``kill``, ``rm``, ``ps`` (bools). ``calls`` logs every
    supervisor command. With ``path`` the table is a JSON file locked per operation, so a script-mode runner
    and the test's supervisor share it.
    """

    def __init__(self, path: Path | None = None, *, cgroup_root: Path):
        self.path = Path(path) if path is not None else None
        self.cgroup_root = Path(cgroup_root)
        self._mem = {"containers": {}, "fail": {}, "calls": []}
        if self.path is not None and not self.path.exists():
            self.path.write_text(json.dumps(self._mem))

    # -- storage -------------------------------------------------------------------------------------

    def _txn(self, fn):
        if self.path is None:
            return fn(self._mem)
        with open(self.path.with_name(self.path.name + ".lock"), "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = json.loads(self.path.read_text())
            result = fn(state)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(state))
            os.replace(tmp, self.path)
            return result

    def state(self) -> dict:
        return self._txn(lambda s: json.loads(json.dumps(s)))

    def set_fail(self, **flags) -> None:
        self._txn(lambda s: s["fail"].update(flags))

    # -- the runner's side ---------------------------------------------------------------------------

    def _scope(self, cid: str) -> Path:
        return self.cgroup_root / "system.slice" / f"docker-{cid}.scope"

    def create(self, name: str, *, now: float, cpu_rate: float) -> str:
        cid = hashlib.sha256(name.encode()).hexdigest()

        def op(s):
            s["containers"][cid] = {"id": cid, "name": name, "running": True, "started_t": now, "stopped_t": None,
                                    "cpu_rate": cpu_rate, "exit_code": None}

        self._txn(op)
        self._write_usage(cid, 0.0)
        return cid

    def stop(self, cid: str, *, now: float, exit_code: int) -> None:
        def op(s):
            c = s["containers"].get(cid)
            if c and c["running"]:
                c["running"], c["stopped_t"], c["exit_code"] = False, now, exit_code

        self._txn(op)
        shutil.rmtree(self._scope(cid), ignore_errors=True)

    def remove(self, cid: str) -> None:
        self._txn(lambda s: s["containers"].pop(cid, None))
        shutil.rmtree(self._scope(cid), ignore_errors=True)

    def get(self, cid: str) -> dict | None:
        return self._txn(lambda s: json.loads(json.dumps(s["containers"].get(cid))))

    def runner_remove(self, cid: str) -> bool:
        """The runner's own ``docker rm --force``: it obeys an injected ``rm`` failure but is not logged as a
        supervisor call."""
        if self._txn(lambda s: bool(s["fail"].get("rm"))):
            return False
        self.remove(cid)
        return True

    def _write_usage(self, cid: str, cpu_s: float) -> None:
        scope = self._scope(cid)
        try:
            scope.mkdir(parents=True, exist_ok=True)
            (scope / "cpu.stat").write_text(f"usage_usec {int(round(cpu_s * 1e6))}\nuser_usec 0\nsystem_usec 0\n")
        except OSError:
            pass  # a test broke the cgroup tree on purpose

    def advance(self, now: float) -> None:
        """Refresh the cgroup counters of every running container to ``now``."""
        for c in self._txn(lambda s: [dict(c) for c in s["containers"].values() if c["running"]]):
            self._write_usage(c["id"], max(0.0, now - c["started_t"]) * c["cpu_rate"])

    # -- the supervisor's side -----------------------------------------------------------------------

    def _find(self, s, target):
        if target in s["containers"]:
            return s["containers"][target]
        for c in s["containers"].values():
            if c["name"] == target:
                return c
        return None

    def run(self, argv, now: float | None = None) -> Result:
        argv = list(argv)

        def op(s):
            s["calls"].append(argv)
            fail = s["fail"]
            if argv[:2] == ["docker", "inspect"] and "--format" in argv:
                if fail.get("inspect"):
                    return Result(1, "", "Cannot connect to the Docker daemon")
                c = self._find(s, argv[-1])
                if c is None:
                    return Result(1, "", f"Error: No such object: {argv[-1]}")
                return Result(0, f"{c['id']} {'true' if c['running'] else 'false'}\n")
            if argv[:2] == ["docker", "kill"] and len(argv) == 3:
                if fail.get("kill"):
                    return Result(1, "", "permission denied")
                c = self._find(s, argv[2])
                if c is None:
                    return Result(1, "", f"Error response from daemon: No such container: {argv[2]}")
                if not c["running"]:
                    return Result(1, "", f"Error response from daemon: container {c['id']} is not running")
                c["running"], c["stopped_t"], c["exit_code"] = False, now, 137
                return Result(0, c["id"] + "\n")
            if argv[:3] == ["docker", "rm", "-f"] and len(argv) == 4:
                if fail.get("rm"):
                    return Result(1, "", "removal of container failed: device busy")
                c = self._find(s, argv[3])
                if c is None:
                    return Result(1, "", f"Error response from daemon: No such container: {argv[3]}")
                del s["containers"][c["id"]]
                return Result(0, c["id"] + "\n")
            if argv[:2] == ["docker", "ps"]:
                if fail.get("ps"):
                    return Result(1, "", "Cannot connect to the Docker daemon")
                rows = [f"{c['id']} {c['name']}" for c in s["containers"].values()
                        if c["name"].startswith("spire-learn-runtime-")]
                return Result(0, "".join(row + "\n" for row in rows))
            return Result(2, "", f"fake docker: unsupported {argv}")

        result = self._txn(op)
        # A stopped or removed container loses its cgroup, as on the host.
        for c_id in self._txn(lambda s: [c["id"] for c in s["containers"].values() if not c["running"]]):
            shutil.rmtree(self._scope(c_id), ignore_errors=True)
        live = self._txn(lambda s: set(s["containers"]))
        slice_dir = self.cgroup_root / "system.slice"
        if slice_dir.is_dir():
            for scope in slice_dir.iterdir():
                if scope.name.startswith("docker-") and scope.name[7:-6] not in live:
                    shutil.rmtree(scope, ignore_errors=True)
        return result


def runner_steps(sc: dict, *, output: Path, cpus: float, timeout: float, docker: FakeDocker, clock):
    """The runner's life; yields sleep durations and returns the process exit status."""
    if sc["verify_s"]:
        yield sc["verify_s"]
    if not sc["manifest"]:
        return sc["exit_before_manifest"]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    name = "spire-learn-runtime-" + uuid.uuid4().hex[:20]
    started = clock()
    named_output = sc["manifest_output"] or str(output)
    learner = sc["learner"]
    _write_json_exclusive(output / "manifest.json", {
        "schema": "spire-learn-runtime-container-manifest-v1",
        "container_name": name,
        "command": ["docker", "create", "--name", name, "-e", f"SPIRE_LEARN_RUNNER_OUTPUT={named_output}"],
        "learner": learner,
        "limits": {"timeout_seconds": timeout, "cpus": cpus, "memory": "24g", "gpu_uuid": None},
        "started_at": _iso(started),
    })
    if sc["create_delay_s"]:
        yield sc["create_delay_s"]
    status = 1
    removed = True
    if sc["create"]:
        cid = docker.create(name, now=clock(), cpu_rate=sc["cpu_rate"])
        elapsed = 0.0
        killed = False
        while elapsed < sc["run_s"]:
            limit = sc["run_s"] if sc["ignore_timeout"] else min(sc["run_s"], timeout)
            if elapsed >= limit:
                break
            step = min(sc["step_s"], limit - elapsed)
            yield step
            elapsed += step
            current = docker.get(cid)
            if current is None or not current["running"]:
                killed = True
                break
        if killed:
            status = 137
        elif not sc["ignore_timeout"] and sc["run_s"] > timeout:
            docker.stop(cid, now=clock(), exit_code=137)
            status = 124
        else:
            docker.stop(cid, now=clock(), exit_code=sc["entry_exit"])
            status = sc["entry_exit"]
        for rel, value in sc["outputs"].items():
            path = output / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value if isinstance(value, str) else json.dumps(value, sort_keys=True))
        (output / "stdout.txt").write_text(sc["stdout"])
        (output / "stderr.txt").write_text(sc["stderr"])
        if sc["remove"]:
            docker.runner_remove(cid)
        removed = docker.get(cid) is None
        if not removed:
            status = 1
    if sc["final"]:
        learner_end = sc["learner_end"] or learner
        _write_json_exclusive(output / "manifest-final.json", {
            "schema": "spire-learn-runtime-container-final-v1",
            "started_at": _iso(started),
            "ended_at": _iso(clock()),
            "exit_status": sc["exit_status"] if sc["exit_status"] is not None else status,
            "container_removed": sc["container_removed"] if sc["container_removed"] is not None else removed,
            "learner": learner_end,
            "learner_changed": {k: learner_end.get(k) for k in ("head", "dirty")}
            != {k: learner.get(k) for k in ("head", "dirty")},
        })
    if sc["post"]:
        _write_json_exclusive(output / "manifest-post.json", {"schema": "spire-learn-runtime-container-post-v1",
                                                               "exit_status": 130})
    if sc["hang_s"]:
        yield sc["hang_s"]
    if sc["process_exit"] is not None:
        return sc["process_exit"]
    return sc["exit_status"] if sc["exit_status"] is not None else status


def parse_runner_argv(argv) -> dict:
    """Parse a rendered wrapper argv (without the interpreter and script) with the real
    ``runtime_container.main``; returns the keyword arguments it would pass to ``run``."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.neural import runtime_container as rc

    captured = {}

    def capture(profile_path, **kwargs):
        captured.update(kwargs, profile=profile_path)
        return 0

    original = rc.run
    rc.run = capture
    try:
        status = rc.main(list(argv))
    finally:
        rc.run = original
    if status != 0 or not captured:
        raise ValueError(f"runtime_container.main refused {argv}")
    return captured


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    kwargs = parse_runner_argv(argv)
    sc = scenario(**json.loads(os.environ.get("FAKE_RUNNER_SCENARIO", "{}")))
    docker = FakeDocker(Path(os.environ["FAKE_DOCKER_STATE"]), cgroup_root=Path(os.environ["FAKE_CGROUP_ROOT"]))
    steps = runner_steps(sc, output=Path(kwargs["output"]), cpus=float(kwargs["cpus"]),
                         timeout=float(kwargs["timeout_seconds"]), docker=docker, clock=time.time)
    try:
        delay = next(steps)
        while True:
            time.sleep(delay)
            docker.advance(time.time())
            delay = steps.send(None)
    except StopIteration as done:
        return int(done.value)


if __name__ == "__main__":
    raise SystemExit(main())
