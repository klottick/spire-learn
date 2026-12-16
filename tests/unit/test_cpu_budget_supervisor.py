"""Task 2 of RUN-SEARCH M1: the runner supervisor, host job records and the rehearsal (spec §1, §8).

Every test runs the supervisor against the fake runner and fake Docker in
``tests/fixtures/run-search/fake_runner.py``: in process on a fake clock for the timing rules, and as real
processes for the rehearsal. No container, Gym or training is started.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts.neural import cpu_budget
from scripts.neural.cpu_budget import BudgetRefused, HostIO, JobSpec, Ledger, Supervisor, job_bound

ROOT = Path(__file__).resolve().parents[2]
FAKE_RUNNER = ROOT / "tests/fixtures/run-search/fake_runner.py"
AUTHORITY = "RUN-SEARCH M1 supervisor test authority"
CORE_H = 3600.0
SHA = "c" * 64


def _load_fake_runner():
    spec = importlib.util.spec_from_file_location("run_search_fake_runner", FAKE_RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fake_runner = _load_fake_runner()


class Crash(BaseException):
    """A simulated supervisor death (not an Exception, so nothing in the supervisor swallows it)."""


class FakeClock:
    def __init__(self, now=1_800_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


class FakeProcess:
    """The spawn wrapper and its runner. The wrapper waits for the runner and then writes the authenticated
    receipt; ``kill_wrapper`` kills only the wrapper, so the runner (its session) lives on without a receipt."""

    def __init__(self, pid, steps, exit_path, nonce, clock):
        self.pid = pid
        self.token = f"boot-1:{pid}"
        self.steps = steps
        self.exit_path = Path(exit_path)
        self.nonce = nonce
        self.clock = clock
        self.returncode = None  # the runner's
        self.wrapper_alive = True
        self.wake_t = None
        self._advance(first=True)

    def _advance(self, first=False):
        try:
            delay = next(self.steps) if first else self.steps.send(None)
            self.wake_t = self.clock() + delay
        except StopIteration as done:
            self.returncode = int(done.value)
            self.wake_t = None
            if self.wrapper_alive:
                self.exit_path.write_text(f"spire-learn-exit-v1 {self.nonce} {self.returncode}\n")

    def step(self):
        self._advance()

    def kill_wrapper(self):
        self.wrapper_alive = False

    def poll(self):
        if not self.wrapper_alive:
            return -9
        return self.returncode


class FakeIO(HostIO):
    """The supervisor's I/O on a fake clock: runners are ``fake_runner.runner_steps`` generators."""

    def __init__(self, tmp: Path, scenarios=None):
        self.fake_clock = FakeClock()
        self.fake = fake_runner.FakeDocker(None, cgroup_root=tmp / "cgroup")
        super().__init__(docker=None, cgroup_root=tmp / "cgroup", clock=self.fake_clock, sleep=self._sleep)
        self.scenarios = dict(scenarios or {})
        self.procs: dict[int, FakeProcess] = {}
        self.hooks: list[tuple[float, object]] = []
        self.spawn_hook = None
        self.next_pid = 40_000
        self.spawned: list[dict] = []
        self.proc_unreadable = False
        self.head = "a" * 40

    def at(self, t, fn):
        self.hooks.append((t, fn))

    def after(self, seconds, fn):
        self.at(self.fake_clock.now + seconds, fn)

    def _sleep(self, seconds):
        target = self.fake_clock.now + seconds
        while True:
            candidates = [(p.wake_t, 0, p) for p in self.procs.values() if p.wake_t is not None]
            candidates += [(t, 1, fn) for t, fn in self.hooks]
            due = [c for c in candidates if c[0] <= target]
            if not due:
                break
            t, kind, item = min(due, key=lambda c: (c[0], c[1]))
            self.fake_clock.now = max(self.fake_clock.now, t)
            if kind == 0:
                item.step()
            else:
                self.hooks.remove((t, item))
                item()
            self.fake.advance(self.fake_clock.now)
        self.fake_clock.now = target
        self.fake.advance(target)

    def docker(self, argv):
        return self.fake.run(argv, now=self.fake_clock.now)

    def spawn(self, argv, *, log_path, exit_path, nonce):
        if self.spawn_hook is not None:
            self.spawn_hook(argv)
        kwargs = fake_runner.parse_runner_argv(argv[2:])
        output = Path(kwargs["output"])
        job = output.name
        label = job.split(".")[1]
        sc = fake_runner.scenario(**self.scenarios.get(job, self.scenarios.get(label, {})))
        steps = fake_runner.runner_steps(sc, output=output, cpus=float(kwargs["cpus"]),
                                         timeout=float(kwargs["timeout_seconds"]), docker=self.fake,
                                         clock=self.fake_clock, memory=kwargs["memory"], entry_args=kwargs["args"])
        self.next_pid += 1
        Path(log_path).write_text("")
        proc = FakeProcess(self.next_pid, steps, exit_path, nonce, self.fake_clock)
        self.procs[proc.pid] = proc
        self.spawned.append({"argv": list(argv), "pid": proc.pid, "job": job, "kwargs": kwargs})
        return proc

    def proc_of(self, job_id):
        return self.procs[next(s["pid"] for s in self.spawned if s["job"] == job_id)]

    def process_start(self, pid):
        proc = self.procs.get(pid)
        return proc.token if proc is not None and proc.wrapper_alive and proc.returncode is None else None

    def process_state(self, pid, start):
        if self.proc_unreadable:
            return "unknown"
        proc = self.procs.get(pid)
        alive = proc is not None and proc.wrapper_alive and proc.returncode is None and proc.token == start
        return "alive" if alive else "gone"

    def session_alive(self, sid):
        if self.proc_unreadable:
            return None
        proc = self.procs.get(sid)
        return proc is not None and proc.returncode is None

    def git_state(self, root):
        return {"head": self.head, "dirty": []}


def gameplay_args(runs="0:256"):
    return ["--combat-player", "checkpoint:/ck", "--runs", runs, "--seed", "2026120201", "--panel", "stage2-train",
            "--round", "9", "--output", "{job_dir}/run"]


def summary(runs=256, censored=0):
    return {"aggregates": {"runs": runs, "censored": {"turn_cap": censored} if censored else {}}}


class SupervisorCase(unittest.TestCase):
    cap = 700.0

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.state = self.tmp / "state"
        self.state.mkdir()
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        self.profile = str(self.repo / "configs/neural/gym-1.2.9/runtime.json")
        self.io = FakeIO(self.tmp)
        with self.ledger() as ledger:
            ledger.init(profile=self.profile, root=str(self.repo), authority=AUTHORITY)
        self.sup = self.supervisor()

    def tearDown(self):
        self._tmp.cleanup()

    def supervisor(self, **kwargs):
        return Supervisor(self.state, cap_core_h=self.cap, io=self.io, **kwargs)

    def ledger(self):
        return Ledger.open(self.state / "budget.json", cap_core_h=self.cap, clock=self.io.fake_clock)

    def admit(self, name, core_h, **limits):
        with self.ledger() as ledger:
            ledger.admit_lane(name, core_h, **limits)

    def snapshot(self):
        with self.ledger() as ledger:
            return ledger.snapshot()

    def halted(self):
        return (self.state / "HALT").exists()

    def halt_reasons(self):
        return [e["reason"] for e in self.snapshot()["log"] if e["event"] == "halt"]

    def clear_halt(self, reason="test clears"):
        with self.ledger() as ledger:
            ledger.clear_halt(reason)

    def record(self, job_id):
        return json.loads((self.state / "state/jobs" / f"{job_id}.json").read_text())

    def spec(self, label, *, lane="lane-a", kind="rollout-chunk", scope="production", cpus=8, timeout=600,
             args=None, entry=None, env=None, expect=None, expected_failure=None, attempt=1):
        default_entry = {"pg-update": "run_policy_pg_entry.py", "gated-selector": "gated_tests_entry.py",
                         "check": "boss_rows_check.py", "boss-init": "boss_row_init_entry.py",
                         "qual-pg": "run_search_qual_entry.py",
                         "recipe-eval": "recipe_eval_entry.py", "label-chunk": "distill_label_entry.py",
                         "distill-train": "distill_train_entry.py"}.get(kind, "full_run_entry.py")
        default_args = {"pg-update": ["--output", "{job_dir}/policy"], "qual-pg": ["--output", "{job_dir}/policy"],
                        "boss-init": ["--output", "{job_dir}/policy"], "check": ["--out", "{job_dir}/check.json"],
                        "gated-selector": ["--run-policy-pg"],
                        "recipe-eval": ["--out", "{job_dir}/eval"], "label-chunk": ["--output", "{job_dir}/label"],
                        "distill-train": ["--output", "{job_dir}/train"]}.get(kind, gameplay_args())
        return JobSpec(lane=lane, label=label, kind=kind, scope=scope, cpus=cpus, timeout=timeout,
                       entry=entry or default_entry, env=env or {}, args=args if args is not None else default_args,
                       expect=expect or {}, expected_failure=expected_failure, attempt=attempt)

    def job_dir(self, job_id, kind_root="full-run/gym-1.2.9/run-search"):
        lane = job_id.split(".")[0]
        return self.repo / "artifacts/development/neural-combat" / kind_root / lane / job_id


# --------------------------------------------------------------------------------------------------------
# Rendering (C17, C21) and registration
# --------------------------------------------------------------------------------------------------------


class RenderTests(SupervisorCase):
    def header(self, root=None):
        root = str(root or self.repo)
        return {"profile": f"{root}/configs/neural/gym-1.2.9/runtime.json", "root": root, "authority": AUTHORITY}

    def test_render_argv_full_wrapper(self):
        header = self.header()
        cases = {
            "rollout-chunk": ("full-run/gym-1.2.9/run-search", "24g", "run"),
            "selection-chunk": ("full-run/gym-1.2.9/run-search", "24g", "run"),
            "final-chunk": ("full-run/gym-1.2.9/run-search", "24g", "run"),
            "pg-update": ("run-decisions/gym-1.2.9/run-search", "24g", "policy"),
            "boss-init": ("run-decisions/gym-1.2.9/run-search", "24g", "policy"),
            "check": ("run-search-checks", "24g", "check.json"),
            "gated-selector": ("run-search-checks", "8g", None),
            "qual-rollout": ("full-run/gym-1.2.9/run-search-qual", "24g", "run"),
            "qual-play": ("full-run/gym-1.2.9/run-search-qual", "24g", "run"),
            "qual-pg": ("run-search-qual", "24g", "policy"),
            "recipe-eval": ("runs/gym-1.2.9/recipe-eval/distill-10x", "24g", "eval"),
            "label-chunk": ("distill/gym-1.2.9/distill-10x/label", "24g", "label"),
            "distill-train": ("distill/gym-1.2.9/distill-10x/train", "24g", "train"),
        }
        self.assertEqual(set(cases), set(cpu_budget.KINDS))
        for kind, (root, memory, output) in cases.items():
            with self.subTest(kind=kind):
                spec = self.spec("j-1", kind=kind, lane="ln")
                jid = cpu_budget.job_id("ln", "j-1")
                argv = cpu_budget.render_argv(header, kind, "ln", jid, 4, 900, spec.entry, {}, spec.args)
                job_dir = self.repo / "artifacts/development/neural-combat" / root / "ln" / jid
                self.assertEqual(argv[:2], ["python3.12", f"{self.repo}/scripts/neural/runtime_container.py"])
                head = argv[2:argv.index("--")]
                self.assertEqual(head[:12], ["--profile", header["profile"], "--root", str(self.repo),
                                             "--authority", AUTHORITY, "--entry", spec.entry,
                                             "--output", str(job_dir), "--cpus", "4"])
                self.assertEqual(head[12:16], ["--memory", memory, "--timeout", "900"])
                # The real runtime_container parser accepts the rendering.
                kwargs = fake_runner.parse_runner_argv(argv[2:])
                self.assertEqual((kwargs["output"], kwargs["cpus"], kwargs["memory"], kwargs["timeout_seconds"]),
                                 (str(job_dir), 4.0, memory, 900.0))
                self.assertEqual(kwargs["authority"], AUTHORITY)
                tail = argv[argv.index("--") + 1:]
                if kind == "gated-selector":
                    self.assertEqual(head[16:], ["--env", "SPIRE_LEARN_RUN_NATIVE_INTEGRATION=1"])
                    self.assertEqual(tail, ["--run-policy-pg"])
                    self.assertEqual(kwargs["env"], {"SPIRE_LEARN_RUN_NATIVE_INTEGRATION": "1"})
                    for flag in ("--run-id", "--ledger", "--evidence"):
                        self.assertNotIn(flag, argv)
                else:
                    self.assertEqual(head[16:], [])
                    self.assertIn(str(job_dir / output), tail)
                    self.assertNotIn("{job_dir}", " ".join(argv))

    def test_gated_selector_passes_sole_argument_dispatch(self):
        from scripts.neural import gated_tests_entry

        self.assertIs(cpu_budget.native_suites(), gated_tests_entry.NATIVE_SUITES)
        jid = cpu_budget.job_id("checks", "repin-129-gym")
        argv = cpu_budget.render_argv(self.header(), "gated-selector", "checks", jid, 4, 3600, "gated_tests_entry.py",
                                      {}, ["--repin-129-gym"])
        kwargs = fake_runner.parse_runner_argv(argv[2:])
        ran = []

        class Result:
            testsRun, skipped = 3, []

            def wasSuccessful(self):
                return True

        with patch.dict(os.environ, kwargs["env"]), \
                patch.object(gated_tests_entry.unittest.defaultTestLoader, "loadTestsFromNames",
                             side_effect=lambda names: ran.append(tuple(names)) or unittest.TestSuite()), \
                patch.object(gated_tests_entry.unittest.TextTestRunner, "run", return_value=Result()):
            self.assertEqual(gated_tests_entry.main(kwargs["args"]), 0)
        self.assertEqual(ran, [gated_tests_entry.NATIVE_SUITES["--repin-129-gym"]])
        with patch.dict(os.environ, {"SPIRE_LEARN_RUN_NATIVE_INTEGRATION": "0"}), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(gated_tests_entry.main(kwargs["args"]), 2)
        for bad in (["--not-a-selector"], ["--repin-129-gym", "--run-id", "x"], []):
            with self.subTest(args=bad), self.assertRaises(ValueError):
                cpu_budget.render_argv(self.header(), "gated-selector", "checks", jid, 4, 3600,
                                       "gated_tests_entry.py", {}, bad)
        with self.assertRaises(ValueError):
            cpu_budget.render_argv(self.header(), "gated-selector", "checks", jid, 4, 3600, "gated_tests_entry.py",
                                   {"EXTRA": "1"}, ["--repin-129-gym"])

    def test_gameplay_rendering_parses_with_full_run_entry(self):
        from scripts.neural import full_run_entry

        jid = cpu_budget.job_id("r0-sel", "c-003")
        args = ["--combat-player", "checkpoint:/ck", "--noncombat-player", f"stage2:/pol,sha={SHA}",
                "--panel", "selection-256", "--runs", "24:8", "--seed", "2026120101", "--parallel", "8",
                "--output", "{job_dir}/run"]
        argv = cpu_budget.render_argv(self.header(ROOT), "selection-chunk", "r0-sel", jid, 8, 120,
                                      "full_run_entry.py", {}, args)
        kwargs = fake_runner.parse_runner_argv(argv[2:])
        from scripts.neural import runtime_container
        job_dir = runtime_container._output_path(ROOT, Path(kwargs["output"]))  # the runner's own root rule
        seen = {}

        def fake_chunk(parsed, output):
            seen["output"] = output
            return {"aggregates": {}}

        with patch.object(full_run_entry, "run_chunk", side_effect=fake_chunk), \
                patch.dict(os.environ, {"SPIRE_LEARN_RUNNER_OUTPUT": str(job_dir)}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(full_run_entry.main(kwargs["args"]), 0)
        self.assertEqual(seen["output"], job_dir / "run")
        self.assertTrue(seen["output"].is_relative_to(ROOT / full_run_entry.OUTPUT_ROOT))

    def test_caller_cannot_pass_rendered_flags(self):
        for flag in ("--output", "--cpus", "--profile", "--root", "--authority", "--memory", "--timeout",
                     "--ledger-bind", "--gpu", "--unknown"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                cpu_budget.parse_runner_section(["--entry", "full_run_entry.py", flag, "x"])
        self.assertEqual(cpu_budget.parse_runner_section(["--entry", "a.py", "--env", "K=V", "--env", "J=W"]),
                         ("a.py", {"K": "V", "J": "W"}))
        for managed in ("SPIRE_LEARN_RUNNER_OUTPUT", "SPIRE_LEARN_RUN_NATIVE_INTEGRATION", "HOME"):
            with self.subTest(env=managed), self.assertRaises(ValueError):
                cpu_budget.render_argv(self.header(), "rollout-chunk", "ln", "ln.c-1.a1", 8, 600,
                                       "full_run_entry.py", {managed: "1"}, gameplay_args())
        # Through the CLI: refused before anything is booked.
        self.admit("lane-a", 24)
        argv = ["run", "--state-dir", str(self.state), "--lane", "lane-a", "--label", "c-000", "--kind",
                "rollout-chunk", "--scope", "production", "--cpus", "8", "--timeout", "600", "--",
                "--entry", "full_run_entry.py", "--cpus", "4", "--", *gameplay_args()]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cpu_budget.main(argv, io=self.io), cpu_budget.EXIT_USAGE)
        self.assertEqual(self.snapshot()["jobs"], {})

    def test_job_dir_token_and_output_rules(self):
        header = self.header()
        jid = "ln.c-1.a1"
        good = cpu_budget.render_argv(header, "rollout-chunk", "ln", jid, 8, 600, "full_run_entry.py", {},
                                      gameplay_args())
        self.assertIn(str(self.job_dir(jid) / "run"), good)
        refusals = {
            "another output": ["--output", "/elsewhere/run"],
            "two outputs": ["--output", "{job_dir}/run", "--output", "{job_dir}/run"],
            "no output": [],
            "wrong suffix": ["--output", "{job_dir}/policy"],
            "inline form": ["--output={job_dir}/run"],
            "token inside": ["--output", "x{job_dir}/run"],
            "traversal": ["--output", "{job_dir}/../run"],
            "foreign output flag": ["--output", "{job_dir}/run", "--out", "{job_dir}/run"],
        }
        for name, extra in refusals.items():
            args = [a for a in gameplay_args() if a not in ("--output", "{job_dir}/run")] + extra
            with self.subTest(name), self.assertRaises(ValueError):
                cpu_budget.render_argv(header, "rollout-chunk", "ln", jid, 8, 600, "full_run_entry.py", {}, args)
        # Inputs may name other jobs' directories; only the designated output is fixed.
        args = gameplay_args() + ["--noncombat-player", f"stage2:{self.job_dir('ln.c-0.a1')}/policy,sha={SHA}"]
        cpu_budget.render_argv(header, "rollout-chunk", "ln", jid, 8, 600, "full_run_entry.py", {}, args)
        with self.assertRaises(ValueError):  # the pinned entry for the kind
            cpu_budget.render_argv(header, "rollout-chunk", "ln", jid, 8, 600, "other_entry.py", {}, gameplay_args())
        with self.assertRaises(ValueError):  # a job ID of another lane
            cpu_budget.render_argv(header, "rollout-chunk", "ln", "other.c-1.a1", 8, 600, "full_run_entry.py", {},
                                   gameplay_args())

    def test_renderer_scope_refusals(self):
        self.admit("lane-a", 24)
        for extra in (["--policy-scope", "smoke"], ["--batch-scope", "qualification"], ["--policy-scope=smoke"]):
            with self.subTest(extra=extra):
                spec = self.spec(f"c-{len(extra)}{extra[0][2]}", args=gameplay_args() + extra)
                result = self.sup.run_job(spec)
                self.assertEqual(result["exit"], cpu_budget.EXIT_USAGE)
        spec = self.spec("u-1", kind="pg-update", scope="production",
                         args=["--output", "{job_dir}/policy", "--batch-scope", "qualification"])
        self.assertEqual(self.sup.run_job(spec)["exit"], cpu_budget.EXIT_USAGE)
        # qual-* kinds are always qualification, and other kinds never are.
        self.assertEqual(self.sup.run_job(self.spec("q-1", kind="qual-rollout"))["exit"], cpu_budget.EXIT_USAGE)
        self.assertEqual(self.sup.run_job(self.spec("q-2", scope="qualification"))["exit"], cpu_budget.EXIT_USAGE)
        self.assertEqual(self.snapshot()["jobs"], {})
        self.assertFalse((self.state / "state/jobs").exists() and any((self.state / "state/jobs").iterdir()))
        # A matching scope flag is accepted.
        self.io.scenarios["s-1"] = {"run_s": 10}
        ok = self.spec("s-1", scope="smoke", args=gameplay_args() + ["--policy-scope", "smoke"])
        self.assertEqual(self.sup.run_job(ok)["exit"], 0)
        self.assertEqual(self.record("lane-a.s-1.a1")["expect"]["scope"], "smoke")


class RegistrationTests(SupervisorCase):
    def test_job_record_written_and_booked_before_spawn(self):
        self.admit("lane-a", 24)
        seen = {}

        def at_spawn(argv):
            rec = self.record("lane-a.c-000.a1")
            seen["record"] = rec
            seen["booked"] = self.snapshot()["jobs"]["lane-a.c-000.a1"]["status"]
            seen["argv"] = argv

        self.io.spawn_hook = at_spawn
        spec = self.spec("c-000", expect={"parent_sha256": SHA, "batch_seq": 4, "config_sha256": SHA, "round": 10})
        result = self.sup.run_job(spec)
        self.assertEqual(result["exit"], 0, result)
        rec = seen["record"]
        self.assertEqual(seen["booked"], "running")
        self.assertIsNotNone(rec["spawn_intent"])
        self.assertIsNone(rec["runner"])
        self.assertEqual(seen["argv"], rec["runner_argv"])
        self.assertEqual(rec["schema"], "spire-learn-run-search-job-v1")
        self.assertEqual((rec["job_id"], rec["lane"], rec["label"], rec["kind"], rec["entry"]),
                         ("lane-a.c-000.a1", "lane-a", "c-000", "rollout-chunk", "full_run_entry.py"))
        self.assertEqual(rec["expect"], {"parent_sha256": SHA, "batch_seq": 4, "config_sha256": SHA, "round": 10,
                                         "search_identity": None, "scope": "production"})
        self.assertEqual(rec["job_dir"], str(self.job_dir("lane-a.c-000.a1")))
        self.assertEqual(rec["entry_output"], str(self.job_dir("lane-a.c-000.a1") / "run"))
        self.assertEqual(rec["entry_argv"], rec["runner_argv"][rec["runner_argv"].index("--") + 1:])
        self.assertEqual(rec["revision"], {"head": "a" * 40, "dirty": []})
        final = self.record("lane-a.c-000.a1")
        self.assertEqual(final["runner"]["pid"], self.io.spawned[0]["pid"])
        self.assertEqual(final["runner"]["start_time"], f"boot-1:{self.io.spawned[0]['pid']}")
        self.assertEqual(final["end"]["status"], "success")
        self.assertTrue(final["end"]["runner_success"])

    def test_job_ids_global_and_never_reused(self):
        self.admit("a1-r10", 24)
        self.admit("a2-r10", 24)
        for lane in ("a1-r10", "a2-r10"):
            self.assertEqual(self.sup.run_job(self.spec("c-012", lane=lane))["exit"], 0)
        a, b = self.record("a1-r10.c-012.a1"), self.record("a2-r10.c-012.a1")
        self.assertNotEqual(a["job_dir"], b["job_dir"])
        before = (self.state / "state/jobs/a1-r10.c-012.a1.json").read_bytes()
        again = self.sup.run_job(self.spec("c-012", lane="a1-r10"))
        self.assertEqual(again["exit"], cpu_budget.EXIT_USAGE)
        self.assertIn("exists", again["stop"])
        self.assertEqual((self.state / "state/jobs/a1-r10.c-012.a1.json").read_bytes(), before)
        self.assertEqual(len(self.io.spawned), 2)
        # A second attempt is a new global ID.
        self.assertEqual(self.sup.run_job(self.spec("c-012", lane="a1-r10", attempt=2))["exit"], 0)
        self.assertTrue((self.state / "state/jobs/a1-r10.c-012.a2.json").exists())

    def test_unbooked_record_is_never_reused(self):
        # The record is created, then the booking fails (an I/O error): the ID stays consumed.
        self.admit("lane-a", 24)
        with patch.object(Ledger, "start_job", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.sup.register(self.sup.prepare(self.spec("c-000")))
        path = self.state / "state/jobs/lane-a.c-000.a1.json"
        before = path.read_bytes()
        self.assertNotIn("lane-a.c-000.a1", self.snapshot()["jobs"])
        result = self.sup.run_job(self.spec("c-000"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_USAGE)
        self.assertIn("job record lane-a.c-000.a1 exists", result["stop"])
        self.assertEqual(path.read_bytes(), before)
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], 0)
        self.assertEqual(self.record("lane-a.c-000.a1")["end"]["status"], "never_booked")
        self.assertNotIn("lane-a.c-000.a1", self.snapshot()["jobs"])

    def test_existing_job_directory_refused(self):
        self.admit("lane-a", 24)
        self.job_dir("lane-a.c-000.a1").mkdir(parents=True)
        result = self.sup.run_job(self.spec("c-000"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_USAGE)
        self.assertEqual(self.snapshot()["jobs"], {})


# --------------------------------------------------------------------------------------------------------
# Ownership, deadline, charges
# --------------------------------------------------------------------------------------------------------


class OwnershipTests(SupervisorCase):
    def setUp(self):
        super().setUp()
        self.admit("lane-a", 24)

    def test_missing_manifest_halts_and_holds_exposure(self):
        self.io.scenarios["c-000"] = {"verify_s": 400.0}
        result = self.sup.run_job(self.spec("c-000", timeout=60))
        self.assertTrue(self.halted())
        self.assertIn("no manifest", (self.state / "HALT").read_text())
        # It kept watching: the late manifest was adopted, and the job ran out and was reconciled.
        rec = self.record("lane-a.c-000.a1")
        self.assertTrue(rec["manifest_overdue"])
        self.assertEqual(rec["end"]["status"], "success")
        self.assertEqual(result["jobs"][0]["outcome"], "success")
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED)

    def test_missing_manifest_runner_alive_holds_slot(self):
        self.io.scenarios["c-000"] = {"verify_s": 10_000.0}
        bound = job_bound(8, 60)
        seen = {}

        def check():
            seen["job"] = self.snapshot()["jobs"]["lane-a.c-000.a1"]
            seen["halt"] = self.halted()
            raise Crash()

        self.io.after(90, check)
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000", timeout=60))
        self.assertTrue(seen["halt"])
        self.assertEqual(seen["job"]["status"], "running")
        self.assertEqual(seen["job"]["bound_cpu_s"], bound)

    def test_delayed_start_within_window(self):
        self.io.scenarios["c-000"] = {"verify_s": 50.0}
        result = self.sup.run_job(self.spec("c-000"))
        self.assertEqual(result["exit"], 0, result)
        self.assertFalse(self.halted())
        self.assertFalse(self.record("lane-a.c-000.a1").get("manifest_overdue"))

    def test_wrong_container_name_halts(self):
        other = str(self.job_dir("lane-a.c-999.a1"))
        self.io.scenarios["c-000"] = {"manifest_output": other, "run_s": 30}
        result = self.sup.run_job(self.spec("c-000"))
        self.assertTrue(self.halted())
        self.assertIn("names another job", (self.state / "HALT").read_text())
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED)
        job = self.snapshot()["jobs"]["lane-a.c-000.a1"]
        self.assertEqual(job["status"], "running")  # the slot and bound stay booked
        self.assertEqual(self.record("lane-a.c-000.a1")["phase"], "held")

    def test_deadline_kill_by_id(self):
        self.io.scenarios["c-000"] = {"run_s": 10_000.0, "ignore_timeout": True, "cpu_rate": 1.0}
        seen = []
        orig = self.io.fake.run

        def spy(argv, now=None):  # the supervisor's calls only (the runner removes through runner_remove)
            if argv[1] in ("kill", "rm"):
                seen.append((argv, self.snapshot()["jobs"]["lane-a.c-000.a1"]["status"], now))
            return orig(argv, now=now)

        self.io.fake.run = spy
        result = self.sup.run_job(self.spec("c-000", timeout=60))
        rec = self.record("lane-a.c-000.a1")
        cid = rec["container"]["id"]
        self.assertEqual([s[0] for s in seen], [["docker", "kill", cid], ["docker", "rm", "-f", cid]])
        self.assertTrue(all(status == "running" for _, status, _ in seen))  # released only after absence
        self.assertGreater(seen[0][2], rec["deadline_t"])
        self.assertEqual(rec["deadline_t"], rec["manifest"]["started_t"] + 60 + 300)
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["status"], "reconciled")
        self.assertGreaterEqual(rec["end"]["absence_t"], seen[-1][2])
        self.assertEqual(result["jobs"][0]["outcome"], "failed")

    def test_orphan_keeps_slot_and_exposure(self):
        self.admit("lane-b", 24)
        self.io.scenarios["c-000"] = {"run_s": 10_000.0, "ignore_timeout": True}
        self.io.fake.set_fail(rm=True)
        result = self.sup.run_job(self.spec("c-000", timeout=60))
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED)
        self.assertTrue(self.halted())
        job = self.snapshot()["jobs"]["lane-a.c-000.a1"]
        self.assertEqual(job["status"], "orphaned")
        self.assertEqual(job["bound_cpu_s"], job_bound(8, 60))
        self.clear_halt("investigated")
        # A second job fits beside the orphan; a third is refused until absence is proven.
        self.io.fake.set_fail(rm=False)
        self.io.scenarios["d-000"] = {"run_s": 10_000.0, "ignore_timeout": True}
        self.io.fake.set_fail(rm=True)
        second = self.sup.run_job(self.spec("d-000", lane="lane-b", timeout=60))
        self.assertEqual(second["exit"], cpu_budget.EXIT_HALTED)
        self.clear_halt("second orphan investigated")
        third = self.sup.run_job(self.spec("e-000", lane="lane-b", timeout=60))
        self.assertNotEqual(third["exit"], 0)
        self.assertEqual(len(self.io.spawned), 2)
        self.assertEqual(sum(j["status"] == "orphaned" for j in self.snapshot()["jobs"].values()), 2)
        # Once absence is proven, recover reconciles both and the slots are free again.
        self.io.fake.set_fail(rm=False)
        for c in list(self.io.fake.state()["containers"]):
            self.io.fake.remove(c)
        self.supervisor().recover()
        snap = self.snapshot()
        self.assertTrue(all(j["status"] == "reconciled" for j in snap["jobs"].values()))
        self.assertEqual(sum(j["status"] in ("running", "orphaned") for j in snap["jobs"].values()), 0)
        # Each orphan was charged to its confirmed absence, past its bound: RS-C2 sets cap_reached.
        self.assertGreater(snap["jobs"]["lane-a.c-000.a1"]["charge_cpu_s"], job_bound(8, 60))
        self.assertIsNotNone(snap["cap_reached"])

    def test_failed_kill_or_removal_halts(self):
        # A failed kill HALTs even though rm -f then removes the container (absence proven, reconciled).
        self.io.scenarios["k-0"] = {"run_s": 10_000.0, "ignore_timeout": True}
        self.io.fake.set_fail(kill=True)
        result = self.sup.run_job(self.spec("k-0", timeout=60))
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED)
        self.assertIn("docker kill", (self.state / "HALT").read_text())
        self.assertEqual(self.snapshot()["jobs"]["lane-a.k-0.a1"]["status"], "reconciled")
        self.clear_halt()
        # A failed removal HALTs and leaves an orphan holding its slot and bound.
        self.io.scenarios["k-1"] = {"run_s": 10_000.0, "ignore_timeout": True}
        self.io.fake.set_fail(kill=False, rm=True)
        result = self.sup.run_job(self.spec("k-1", timeout=60))
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED)
        self.assertIn("docker rm", (self.state / "HALT").read_text())
        job = self.snapshot()["jobs"]["lane-a.k-1.a1"]
        self.assertEqual((job["status"], job["bound_cpu_s"]), ("orphaned", job_bound(8, 60)))
        self.assertEqual(self.record("lane-a.k-1.a1")["held_kind"], "orphan")

    def test_final_manifest_with_container_present_stays_unreconciled(self):
        self.io.scenarios["c-000"] = {"run_s": 20.0, "remove": False}
        seen = {}

        def check():
            seen["job"] = self.snapshot()["jobs"]["lane-a.c-000.a1"]
            seen["final"] = json.loads((self.job_dir("lane-a.c-000.a1") / "manifest-final.json").read_text())
            seen["proc"] = self.io.procs[self.io.spawned[0]["pid"]].returncode
            raise Crash()

        self.io.after(200, check)
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000", timeout=600))
        self.assertIs(seen["final"]["container_removed"], False)
        self.assertIsNotNone(seen["proc"])
        self.assertEqual(seen["job"]["status"], "running")
        self.assertIsNone(seen["job"]["charge_cpu_s"])
        self.assertIsNone(self.record("lane-a.c-000.a1")["end"])

    def test_manifest_post_present_is_failure(self):
        self.io.scenarios["c-000"] = {"post": True}
        result = self.sup.run_job(self.spec("c-000"))
        end = self.record("lane-a.c-000.a1")["end"]
        self.assertEqual((end["process_exit"], end["final_exit_status"]), (0, 0))
        self.assertTrue(end["manifest_post_present"])
        self.assertFalse(end["runner_success"])
        self.assertEqual(end["status"], "failed")
        self.assertEqual(result["jobs"][0]["outcome"], "failed")
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["end_status"], "failed")

    def test_learner_change_is_failure(self):
        self.io.scenarios["c-000"] = {"learner_end": {"head": "d" * 40, "dirty": []}}
        self.io.scenarios["c-001"] = {"learner": {"head": "a" * 40, "dirty": [" M x.py"]}}
        for label in ("c-000", "c-001"):
            if self.halted():
                self.clear_halt()
            self.sup.run_job(self.spec(label))
            self.assertFalse(self.record(f"lane-a.{label}.a1")["end"]["runner_success"])

    def test_overrun_charged_as_measured(self):
        self.io.scenarios["c-000"] = {"run_s": 10_000.0, "ignore_timeout": True, "cpu_rate": 8.0}
        self.sup.run_job(self.spec("c-000", timeout=60))
        rec = self.record("lane-a.c-000.a1")
        bound = job_bound(8, 60)
        self.assertGreater(len(rec["polls"]), 10)
        self.assertGreater(rec["polls"][-1][1], bound - 8 * 5)
        job = self.snapshot()["jobs"]["lane-a.c-000.a1"]
        self.assertGreater(job["charge_cpu_s"], bound)
        self.assertEqual(rec["end"]["charged_cpu_s"], job["charge_cpu_s"])
        self.assertIsNotNone(self.snapshot()["cap_reached"])

    def test_charge_is_measured_cpu_plus_tail(self):
        # The runner ends at +102 s; the supervisor sees the absence at its +105 s tick. With removal proven,
        # the tail runs to ended_at, not to the absence time.
        self.io.scenarios["c-000"] = {"run_s": 102.0, "cpu_rate": 2.0}
        self.sup.run_job(self.spec("c-000"))
        rec = self.record("lane-a.c-000.a1")
        t_last, cpu_last = rec["polls"][-1]
        end = rec["end"]
        self.assertTrue(end["removal_proven"])
        self.assertLess(end["charge_end_t"], end["absence_t"])
        self.assertEqual(end["charge_end_t"], cpu_budget.parse_time(
            json.loads((self.job_dir("lane-a.c-000.a1") / "manifest-final.json").read_text())["ended_at"]))
        expected = cpu_last + max(0.0, end["charge_end_t"] - t_last) * 8
        self.assertAlmostEqual(end["charged_cpu_s"], expected)
        self.assertLess(end["charged_cpu_s"], 100 * 8)  # not quota time

    def test_unpolled_orphan_charged_to_absence(self):
        # The runner ends at +30 without removing its (stopped) container; removal fails at the deadline;
        # absence is proven only 600 s after ended_at. The charge runs from start to absence x cpus.
        self.io.scenarios["c-000"] = {"run_s": 3.0, "step_s": 3.0, "remove": False}
        self.io.fake.set_fail(rm=True)
        result = self.sup.run_job(self.spec("c-000", timeout=60))
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED)
        rec = self.record("lane-a.c-000.a1")
        final = json.loads((self.job_dir("lane-a.c-000.a1") / "manifest-final.json").read_text())
        ended = cpu_budget.parse_time(final["ended_at"])
        self.assertEqual(rec["polls"], [])
        self.io.fake.set_fail(rm=False)
        self.io._sleep(ended + 600 - self.io.fake_clock.now)
        self.io.fake.remove(rec["container"]["id"])
        self.supervisor().recover()
        rec = self.record("lane-a.c-000.a1")
        started = rec["manifest"]["started_t"]
        self.assertEqual(rec["end"]["charge_end_t"], ended + 600)
        self.assertAlmostEqual(rec["end"]["charged_cpu_s"], (ended + 600 - started) * 8)
        self.assertGreater(rec["end"]["charged_cpu_s"], job_bound(8, 60))
        self.assertIsNotNone(self.snapshot()["cap_reached"])

    def test_fast_finish_name_never_resolves(self):
        # Proven removal: the container is created and removed between two ticks.
        self.io.scenarios["c-000"] = {"run_s": 1.0, "step_s": 1.0}
        result = self.sup.run_job(self.spec("c-000"))
        rec = self.record("lane-a.c-000.a1")
        self.assertIsNone(rec["container"])
        self.assertEqual(result["exit"], 0, result)
        self.assertFalse(self.halted())
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["status"], "reconciled")
        self.assertFalse(rec["end"]["id_confirmed"])
        # Without that proof: HALT, slot held.
        self.io.scenarios["c-001"] = {"run_s": 1.0, "step_s": 1.0, "container_removed": "uncertain"}
        result = self.sup.run_job(self.spec("c-001"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED)
        self.assertTrue(self.halted())
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-001.a1"]["status"], "running")

    def test_output_digests_from_job_dir(self):
        self.io.scenarios["c-000"] = {"outputs": {"run/summary.json": summary(), "run/runs.jsonl": "a\nb\n",
                                                  "run/sub/fights.jsonl": "f\n", "other.txt": "not output"}}
        self.sup.run_job(self.spec("c-000"))
        end = self.record("lane-a.c-000.a1")["end"]
        job_dir = self.job_dir("lane-a.c-000.a1")
        expected = {rel: hashlib.sha256((job_dir / rel).read_bytes()).hexdigest()
                    for rel in ("run/summary.json", "run/runs.jsonl", "run/sub/fights.jsonl")}
        self.assertEqual(end["digests"], expected)
        self.assertEqual(end["manifest_final_sha256"],
                         hashlib.sha256((job_dir / "manifest-final.json").read_bytes()).hexdigest())

    def test_cgroup_read_failure_of_running_job_halts(self):
        self.io.scenarios["c-000"] = {"run_s": 60.0}

        def break_cgroup():
            shutil.rmtree(self.tmp / "cgroup")
            (self.tmp / "cgroup").write_text("not a directory")

        self.io.after(22, break_cgroup)
        result = self.sup.run_job(self.spec("c-000"))
        self.assertTrue(self.halted())
        self.assertIn("cgroup", (self.state / "HALT").read_text())
        rec = self.record("lane-a.c-000.a1")
        self.assertTrue(rec["poll_failed"])
        self.assertEqual(rec["end"]["status"], "success")  # the job itself ran on and was reconciled
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED)

    def test_unowned_runtime_container_halts(self):
        self.io.fake.create("spire-learn-runtime-" + "9" * 20, now=self.io.fake_clock.now, cpu_rate=0.0)
        result = self.sup.run_job(self.spec("c-000"))
        self.assertTrue(self.halted())
        self.assertIn("unowned", (self.state / "HALT").read_text())
        self.assertEqual(self.io.spawned, [])
        self.assertNotEqual(result["exit"], 0)

    def test_halt_with_live_job(self):
        self.io.scenarios["c-000"] = {"run_s": 10_000.0, "ignore_timeout": True}

        def halt():
            with self.ledger() as ledger:
                ledger.halt("controller halts mid-job")

        self.io.after(100, halt)
        result = self.sup.run_lane("lane-a", [self.spec("c-000", timeout=120), self.spec("c-001")])
        rec = self.record("lane-a.c-000.a1")
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["status"], "reconciled")
        self.assertGreater(rec["end"]["absence_t"], rec["deadline_t"])
        self.assertLess(rec["spawn_intent"]["t"] + 100, rec["deadline_t"])
        self.assertEqual([j["outcome"] for j in result["jobs"]], ["failed", "not_started"])
        self.assertEqual(len(self.io.spawned), 1)
        refused = self.sup.run_job(self.spec("c-001"))
        self.assertEqual(refused["exit"], cpu_budget.EXIT_REFUSED)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cpu_budget.main(["clear-halt", "--state-dir", str(self.state)], io=self.io),
                             cpu_budget.EXIT_USAGE)
            self.assertEqual(cpu_budget.main(["clear-halt", "--state-dir", str(self.state), "--reason", "ok"],
                                             io=self.io), 0)
        self.assertEqual(self.sup.run_job(self.spec("c-001"))["exit"], 0)


# --------------------------------------------------------------------------------------------------------
# Recovery
# --------------------------------------------------------------------------------------------------------


class RecoverTests(SupervisorCase):
    def setUp(self):
        super().setUp()
        self.admit("lane-a", 24)

    def test_restart_between_registration_and_spawn(self):
        prepared = self.sup.prepare(self.spec("c-000"))
        self.sup.register(prepared)
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["status"], "running")
        out = self.supervisor().recover()
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["charge_cpu_s"], 0.0)
        self.assertEqual(self.record("lane-a.c-000.a1")["end"]["status"], "not_launched")
        self.assertFalse(self.halted())
        self.assertEqual(out["exit"], 0)
        # spawn_intent written, then the supervisor dies before the PID is recorded.

        def die(argv):
            raise Crash()

        self.io.spawn_hook = die
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-001"))
        rec = self.record("lane-a.c-001.a1")
        self.assertIsNotNone(rec["spawn_intent"])
        self.assertIsNone(rec["runner"])
        out = self.supervisor().recover()
        self.assertTrue(self.halted())
        self.assertIn("spawn_intent", (self.state / "HALT").read_text())
        job = self.snapshot()["jobs"]["lane-a.c-001.a1"]
        self.assertEqual((job["status"], job["bound_cpu_s"]), ("running", job_bound(8, 600)))
        self.assertNotEqual(out["exit"], 0)

    def test_recover_live_pre_manifest_runner(self):
        self.io.scenarios["c-000"] = {"verify_s": 40.0, "run_s": 30.0}

        def die():
            raise Crash()

        self.io.after(12, die)
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000"))
        rec = self.record("lane-a.c-000.a1")
        self.assertIsNotNone(rec["runner"])
        self.assertFalse((self.job_dir("lane-a.c-000.a1") / "manifest.json").exists())
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], 0, out)
        rec = self.record("lane-a.c-000.a1")
        self.assertEqual(rec["end"]["status"], "success")
        self.assertIsNotNone(rec["container"])
        self.assertGreater(self.snapshot()["jobs"]["lane-a.c-000.a1"]["charge_cpu_s"], 0.0)
        self.assertFalse(self.halted())

    def test_recover_dead_runner_without_manifest_closes_at_zero(self):
        self.io.scenarios["c-000"] = {"verify_s": 3.0, "manifest": False}

        def die():
            raise Crash()

        self.io.after(1, die)
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000"))
        self.io._sleep(10)  # the runner dies without a manifest while no supervisor watches
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], 0)
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["charge_cpu_s"], 0.0)
        end = self.record("lane-a.c-000.a1")["end"]
        self.assertEqual(end["status"], "not_launched")
        self.assertEqual(end["process_exit"], 1)  # read from the exit file the spawn wrapper keeps

    def test_monitor_restart_readopts_and_reconciles(self):
        self.io.scenarios["c-000"] = {"run_s": 200.0, "cpu_rate": 4.0}

        def die():
            raise Crash()

        self.io.after(60, die)
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000"))
        before = self.record("lane-a.c-000.a1")
        self.assertEqual(before["phase"], "owned")
        self.assertGreater(len(before["polls"]), 3)
        self.io._sleep(30)
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], 0, out)
        rec = self.record("lane-a.c-000.a1")
        self.assertEqual(rec["polls"][:len(before["polls"])], before["polls"])
        self.assertGreater(len(rec["polls"]), len(before["polls"]))
        self.assertEqual(rec["container"]["id"], before["container"]["id"])
        self.assertEqual(rec["end"]["status"], "success")
        self.assertEqual(rec["end"]["process_exit"], 0)
        self.assertLess(rec["end"]["charged_cpu_s"], 200 * 8)
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["status"], "reconciled")

    def test_recover_readopts_overdue_owned_container_and_kills_it(self):
        self.io.scenarios["c-000"] = {"run_s": 10_000.0, "ignore_timeout": True, "cpu_rate": 8.0}

        def die():
            raise Crash()

        self.io.after(30, die)
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000", timeout=60))
        self.io._sleep(1000)  # past the deadline with no supervisor
        self.supervisor().recover()
        rec = self.record("lane-a.c-000.a1")
        self.assertIsNotNone(rec["end"])
        self.assertEqual(self.io.fake.state()["containers"], {})
        self.assertGreater(rec["end"]["charged_cpu_s"], job_bound(8, 60))


# --------------------------------------------------------------------------------------------------------
# Lanes: spares, expected failures, exhaustion, C11 limits
# --------------------------------------------------------------------------------------------------------


class LaneTests(SupervisorCase):
    def test_expected_negative_job_does_not_halt(self):
        self.admit("native-qual", 4)
        declared = {"exit_code": 2, "diagnostic": "no admitted entry for"}
        self.io.scenarios["play-pre"] = {"entry_exit": 2, "stderr": "refused: no admitted entry for policy X\n"}
        jobs = [self.spec("play-pre", lane="native-qual", kind="qual-play", scope="qualification", cpus=8,
                          timeout=120, expected_failure=declared),
                self.spec("play-post", lane="native-qual", kind="qual-play", scope="qualification", cpus=8,
                          timeout=120)]
        result = self.sup.run_lane("native-qual", jobs)
        self.assertEqual(result["exit"], 0, result)
        self.assertEqual([j["outcome"] for j in result["jobs"]], ["expected_failure", "success"])
        self.assertFalse(self.halted())
        mismatches = {
            "another exit": {"entry_exit": 1, "stderr": "refused: no admitted entry for policy X\n"},
            "another text": {"entry_exit": 2, "stderr": "Traceback: KeyError\n"},
            "success": {},
        }
        for n, (name, sc) in enumerate(mismatches.items()):
            with self.subTest(name):
                if self.halted():
                    self.clear_halt()
                label = f"pre-{n}"
                self.io.scenarios[label] = sc
                result = self.sup.run_lane("native-qual", [
                    self.spec(label, lane="native-qual", kind="qual-play", scope="qualification", timeout=120,
                              expected_failure=declared),
                    self.spec(f"post-{n}", lane="native-qual", kind="qual-play", scope="qualification", timeout=120)])
                self.assertEqual(result["exit"], cpu_budget.EXIT_JOB_FAILED)
                self.assertTrue(self.halted())
                self.assertEqual(result["jobs"][1]["outcome"], "not_started")

    def test_spare_then_second_failure_halts(self):
        self.admit("a1-r10", 24)
        self.io.scenarios["c-001"] = {"entry_exit": 1}
        self.io.scenarios["c-002"] = {"entry_exit": 1}
        specs = [self.spec(f"c-00{i}", lane="a1-r10") for i in range(4)]
        spare = self.spec("c-064", lane="a1-r10", args=gameplay_args("16384:256"))
        result = self.sup.run_lane("a1-r10", specs, spare=spare)
        outcomes = {j["label"]: j["outcome"] for j in result["jobs"]}
        self.assertEqual(outcomes["c-001"], "failed")
        self.assertEqual(outcomes["c-002"], "failed")
        self.assertEqual(outcomes["c-003"], "not_started")
        self.assertTrue(self.halted())
        self.assertEqual(result["exit"], cpu_budget.EXIT_JOB_FAILED)
        self.assertIn("second failure", (self.state / "HALT").read_text())

    def test_failure_without_spare_halts(self):
        self.admit("checks", 6)
        self.io.scenarios["sel-1"] = {"entry_exit": 1}
        specs = [self.spec(f"sel-{i}", lane="checks", kind="gated-selector", cpus=4, timeout=3600,
                           args=[sel]) for i, sel in enumerate(["--repin-129-gym", "--run-policy-pg",
                                                                 "--repin-129-censor"])]
        result = self.sup.run_lane("checks", specs)
        self.assertEqual([j["outcome"] for j in result["jobs"]], ["success", "failed", "not_started"])
        self.assertEqual(result["exit"], cpu_budget.EXIT_JOB_FAILED)
        self.assertTrue(self.halted())

    def test_parity_and_replacement_jobs_owned_separately(self):
        self.admit("a1-r10", 24)
        self.io.scenarios["c-007"] = {"entry_exit": 1}
        specs = [self.spec(f"c-{i:03d}", lane="a1-r10", args=gameplay_args(f"{i * 256}:256")) for i in range(64)]
        spare = self.spec("c-064", lane="a1-r10", args=gameplay_args("16384:256"))
        result = self.sup.run_lane("a1-r10", specs, spare=spare, parallel=2)
        self.assertEqual(result["exit"], 0, result["stop"])
        labels = [f"c-{i:03d}" for i in range(65)]
        records = [self.record(f"a1-r10.{label}.a1") for label in labels]
        self.assertEqual(len({r["job_dir"] for r in records}), 65)
        self.assertEqual(len({r["runner"]["pid"] for r in records}), 65)
        self.assertEqual(records[7]["end"]["status"], "failed")
        self.assertEqual(records[64]["end"]["status"], "success")
        self.assertIn("16384:256", records[64]["entry_argv"])
        self.assertEqual(sum(j["status"] == "reconciled" for j in self.snapshot()["jobs"].values()), 65)
        self.assertFalse(self.halted())
        # Two ran at once.
        spans = sorted((r["spawn_intent"]["t"], r["end"]["t"]) for r in records)
        self.assertTrue(any(b[0] < a[1] for a, b in zip(spans, spans[1:])))

    def test_lane_waits_for_sibling_then_halts_when_exhausted(self):
        # Reservation 4.6 core-h: two bounds of 2.0 fit; a third needs the siblings' exposure, so it waits;
        # once both are reconciled, the lane's spend plus the next bound no longer fits, so it HALTs.
        self.admit("lane-x", 4.6)
        for label in ("c-0", "c-1", "c-2"):
            self.io.scenarios[label] = {"run_s": 500.0, "cpu_rate": 8.0}  # about 4,000 CPU-s each
        specs = [self.spec(label, lane="lane-x", timeout=600) for label in ("c-0", "c-1", "c-2", "c-3")]
        result = self.sup.run_lane("lane-x", specs, parallel=2)
        outcomes = [j["outcome"] for j in result["jobs"]]
        self.assertEqual(outcomes[:2], ["success", "success"])
        # c-2 waited for the siblings' exposure (C26), then ran.
        self.assertEqual(outcomes[2], "success")
        self.assertEqual(outcomes[3], "refused_lane_exhausted")
        self.assertEqual(result["exit"], cpu_budget.EXIT_LANE_EXHAUSTED)
        self.assertTrue(self.halted())
        self.assertIn("reservation", (self.state / "HALT").read_text())
        c1 = self.record("lane-x.c-1.a1")
        c2 = self.record("lane-x.c-2.a1")
        self.assertGreaterEqual(c2["spawn_intent"]["t"], max(c1["end"]["t"], self.record("lane-x.c-0.a1")["end"]["t"]))

    def test_exhaustion_with_running_sibling_waits_then_halts(self):
        # Ruling T1-C3: a wait=False lane refusal while a sibling runs waits for it to reconcile, then HALTs.
        self.admit("lane-y", 2.2)
        self.io.scenarios["c-0"] = {"run_s": 120.0, "cpu_rate": 8.0}  # about 960 CPU-s
        self.io.scenarios["c-1"] = {"run_s": 300.0, "cpu_rate": 1.0}
        specs = [self.spec("c-0", lane="lane-y", cpus=4, timeout=600), self.spec("c-1", lane="lane-y", cpus=2,
                                                                                    timeout=600),
                 self.spec("c-2", lane="lane-y", cpus=8, timeout=600)]
        halts = []
        orig = self.sup._halt

        def spy(reason):
            halts.append((reason, self.snapshot()["jobs"].get("lane-y.c-1.a1", {}).get("status")))
            return orig(reason)

        self.sup._halt = spy
        result = self.sup.run_lane("lane-y", specs, parallel=2)
        self.assertEqual([j["outcome"] for j in result["jobs"]], ["success", "success", "refused_lane_exhausted"])
        self.assertEqual(halts[0][1], "reconciled")
        self.assertEqual(result["exit"], cpu_budget.EXIT_LANE_EXHAUSTED)

    def test_fresh_gated_lane_after_exhaustion(self):
        # Each selector's bound is 4.33 core-h; the 6 core-h lane fits one, then a second only if the first's
        # reconciled charge leaves room.
        self.admit("checks", 6)
        selectors = ["--repin-129-gym", "--run-policy-pg", "--repin-129-censor", "--run-policy-v4"]
        self.io.scenarios["checks.s-0.a1"] = {"run_s": 1600.0, "cpu_rate": 4.0}  # about 1.8 core-h
        specs = [self.spec(f"s-{i}", lane="checks", kind="gated-selector", cpus=4, timeout=3600, args=[sel])
                 for i, sel in enumerate(selectors)]
        result = self.sup.run_lane("checks", specs)
        outcomes = [j["outcome"] for j in result["jobs"]]
        self.assertEqual(outcomes, ["success", "refused_lane_exhausted", "not_started", "not_started"])
        self.assertEqual(result["exit"], cpu_budget.EXIT_LANE_EXHAUSTED)
        self.assertFalse((self.state / "state/jobs/checks.s-1.a1.json").exists())  # refused before booking
        charge0 = self.snapshot()["jobs"]["checks.s-0.a1"]["charge_cpu_s"]
        # The controller closes the old lane, clears HALT and admits a fresh lane for the rest.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cpu_budget.main(["close-lane", "--state-dir", str(self.state), "--name", "checks"],
                                             io=self.io), 0)
            self.assertEqual(cpu_budget.main(["clear-halt", "--state-dir", str(self.state), "--reason",
                                              "checks exhausted; fresh lane checks-2"], io=self.io), 0)
            self.assertEqual(cpu_budget.main(["admit-lane", "--state-dir", str(self.state), "--name", "checks-2",
                                              "--reservation", "6"], io=self.io), 0)
        rest = [self.spec(f"s-{i}", lane="checks-2", kind="gated-selector", cpus=4, timeout=3600, args=[sel])
                for i, sel in enumerate(selectors) if i >= 1]
        self.io.scenarios["checks-2.s-2.a1"] = {"run_s": 10.0}
        fresh = self.sup.run_lane("checks-2", rest[:2])
        self.assertEqual([j["job_id"] for j in fresh["jobs"]], ["checks-2.s-1.a1", "checks-2.s-2.a1"])
        self.assertEqual(fresh["exit"], 0, fresh)
        snap = self.snapshot()
        self.assertEqual(snap["jobs"]["checks.s-0.a1"]["charge_cpu_s"], charge0)
        self.assertEqual(snap["jobs"]["checks.s-0.a1"]["end_status"], "success")
        self.assertEqual(snap["lanes"]["checks"]["status"], "closed")
        # A failed selector stays a STOP (exit 1), not exhaustion; a global cap refusal is in
        # test_global_cap_refusal_is_a_stop_not_exhaustion.
        self.io.scenarios["s-3"] = {"entry_exit": 1}
        failed = self.sup.run_lane("checks-2", rest[2:])
        self.assertEqual(failed["exit"], cpu_budget.EXIT_JOB_FAILED)
        self.assertEqual(failed["jobs"][0]["outcome"], "failed")

    def test_global_cap_refusal_is_a_stop_not_exhaustion(self):
        self.cap = 20.0
        self._reinit()
        self.admit("big", 20)
        # Over-commit by hand so the global check, not the lane check, refuses (defence in depth).
        with self.ledger() as ledger:
            state = ledger.snapshot()
            state["lanes"]["other"] = {"reservation_core_h": 1.0, "status": "closed", "admitted_at": "x",
                                       "closed_at": "x", "stop_censored_at": None, "abandon_cpu_s_per_run": None}
            state["jobs"]["other.j.a1"] = {"lane": "other", "cpus": 1.0, "timeout_s": 1.0, "bound_cpu_s": 1.0,
                                          "status": "reconciled", "booked_at": "x", "orphaned_at": None,
                                          "orphan_reason": None, "charge_cpu_s": 18.5 * CORE_H, "end_status": "x",
                                          "reconciled_at": "x"}
            ledger._commit(state)
        result = self.sup.run_job(self.spec("c-0", lane="big", cpus=8, timeout=600))
        self.assertEqual(result["exit"], cpu_budget.EXIT_REFUSED)
        self.assertEqual(result["jobs"][0]["outcome"], "refused")
        self.assertIn("global_cap", result["stop"])
        self.assertFalse(self.halted())

    def _reinit(self):
        self._tmp.cleanup()
        self.setUp()

    def test_earlier_record_stable_after_spare_or_fresh_lane(self):
        self.admit("a1-r10", 24)
        self.io.scenarios["c-001"] = {"entry_exit": 1}
        specs = [self.spec("c-000", lane="a1-r10"), self.spec("c-001", lane="a1-r10")]
        spare = self.spec("c-064", lane="a1-r10", args=gameplay_args("16384:256"))
        self.assertEqual(self.sup.run_lane("a1-r10", specs, spare=spare)["exit"], 0)
        path = self.state / "state/jobs/a1-r10.c-001.a1.json"
        before = path.read_bytes()
        self.assertEqual(json.loads(before)["end"]["status"], "failed")
        # A duplicate ID is refused and changes nothing.
        dup = self.sup.run_job(self.spec("c-001", lane="a1-r10"))
        self.assertEqual(dup["exit"], cpu_budget.EXIT_USAGE)
        self.admit("a1-r10b", 24)
        self.io.scenarios["a1-r10b.c-001.a1"] = {}
        self.assertEqual(self.sup.run_lane("a1-r10b", [self.spec("c-001", lane="a1-r10b")])["exit"], 0)
        self.assertEqual(path.read_bytes(), before)
        with self.assertRaises(ValueError):
            self.sup._update_record("a1-r10.c-001.a1", lambda rec: rec.update(phase="x"))
        self.assertEqual(path.read_bytes(), before)

    def _chunk_lane(self, lane, stop=None, abandon=None, censored=(), runs=256, cpu_rate=1.0, run_s=10.0):
        for i, n in enumerate(censored):
            self.io.scenarios[f"{lane}.c-{i:03d}.a1"] = {"outputs": {"run/summary.json": summary(runs, n)},
                                                         "cpu_rate": cpu_rate, "run_s": run_s}
        specs = [self.spec(f"c-{i:03d}", lane=lane, args=gameplay_args(f"{i * runs}:{runs}"))
                 for i in range(len(censored) + 1)]
        self.io.scenarios[f"{lane}.c-{len(censored):03d}.a1"] = {"outputs": {"run/summary.json": summary(runs, 0)},
                                                                 "cpu_rate": cpu_rate, "run_s": run_s}
        return self.sup.run_lane(lane, specs, stop_censored_at=stop, abandon_cpu_s_per_run=abandon)

    def test_stop_censored_trips(self):
        self.admit("a1-r9", 24)
        result = self._chunk_lane("a1-r9", stop=328, censored=(200, 128))
        self.assertEqual(result["exit"], cpu_budget.EXIT_LIMIT_TRIP)
        self.assertTrue(self.halted())
        self.assertIn("328", (self.state / "HALT").read_text())
        self.assertEqual([j["outcome"] for j in result["jobs"]], ["success", "success", "not_started"])

    def test_stop_censored_trip_lets_running_sibling_finish(self):
        self.admit("b-r9", 24)
        self.io.scenarios["b-r9.c-000.a1"] = {"outputs": {"run/summary.json": summary(256, 164)}, "run_s": 10.0}
        self.io.scenarios["b-r9.c-001.a1"] = {"outputs": {"run/summary.json": summary(256, 0)}, "run_s": 100.0}
        specs = [self.spec(f"c-00{i}", lane="b-r9", args=gameplay_args(f"{i * 256}:256")) for i in range(3)]
        result = self.sup.run_lane("b-r9", specs, parallel=2, stop_censored_at=164)
        self.assertEqual([j["outcome"] for j in result["jobs"]], ["success", "success", "not_started"])
        self.assertEqual(result["exit"], cpu_budget.EXIT_LIMIT_TRIP)
        self.assertEqual(self.snapshot()["jobs"]["b-r9.c-001.a1"]["status"], "reconciled")

    def test_abandon_trips(self):
        self.admit("b-r10", 24)
        result = self._chunk_lane("b-r10", abandon=90.0, censored=(0,), runs=8, cpu_rate=8.0, run_s=100.0)
        self.assertEqual(result["exit"], cpu_budget.EXIT_LIMIT_TRIP)
        self.assertIn("abandon", (self.state / "HALT").read_text())

    def test_abandon_counts_a_failed_chunks_charge(self):
        # One completed chunk of 8 runs at about 50 CPU-s per run, then a failed chunk whose charge pushes the
        # lane's reconciled CPU-s per completed run past 90: the trip fires at that reconciliation, and the
        # spare is not launched.
        self.admit("b-r12", 24)
        self.io.scenarios["b-r12.c-000.a1"] = {"outputs": {"run/summary.json": summary(8, 0)}, "cpu_rate": 4.0,
                                               "run_s": 100.0}
        self.io.scenarios["b-r12.c-001.a1"] = {"entry_exit": 1, "cpu_rate": 8.0, "run_s": 100.0}
        specs = [self.spec(f"c-00{i}", lane="b-r12", args=gameplay_args(f"{i * 8}:8")) for i in range(3)]
        spare = self.spec("c-032", lane="b-r12", args=gameplay_args("8192:8"))
        result = self.sup.run_lane("b-r12", specs, spare=spare, abandon_cpu_s_per_run=90.0)
        self.assertEqual(result["exit"], cpu_budget.EXIT_LIMIT_TRIP)
        self.assertEqual([j["outcome"] for j in result["jobs"]], ["success", "failed", "not_started"])
        self.assertIn("abandon", (self.state / "HALT").read_text())

    def test_no_trip_at_327_and_163(self):
        self.admit("a1-r11", 24)
        result = self._chunk_lane("a1-r11", stop=328, censored=(200, 127))
        self.assertEqual(result["exit"], 0, result)
        self.admit("b-r11", 24)
        result = self._chunk_lane("b-r11", stop=164, abandon=90.0, censored=(100, 63), runs=256, cpu_rate=8.0,
                                  run_s=100.0)
        self.assertEqual(result["exit"], 0, result)
        self.assertFalse(self.halted())

    def test_lane_limits_must_agree_with_ledger(self):
        self.admit("a1-r12", 24, stop_censored_at=328)
        result = self.sup.run_lane("a1-r12", [self.spec("c-000", lane="a1-r12")], stop_censored_at=164)
        self.assertEqual(result["exit"], cpu_budget.EXIT_USAGE)
        # The ledger's limit applies when the spec gives none.
        self.io.scenarios["a1-r12.c-000.a1"] = {"outputs": {"run/summary.json": summary(400, 328)}}
        result = self.sup.run_lane("a1-r12", [self.spec("c-000", lane="a1-r12")])
        self.assertEqual(result["exit"], cpu_budget.EXIT_LIMIT_TRIP)


# --------------------------------------------------------------------------------------------------------
# The CLI (C1, C10) and the lane spec
# --------------------------------------------------------------------------------------------------------


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.state = self.tmp / "state"
        self.state.mkdir()
        self.io = FakeIO(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cpu_budget.main([argv[0], "--state-dir", str(self.state), *argv[1:]], io=self.io)
        return code, out.getvalue(), err.getvalue()

    def init(self, cap="700"):
        return self.cli("init", "--profile", str(self.tmp / "repo/configs/neural/gym-1.2.9/runtime.json"),
                        "--root", str(self.tmp / "repo"), "--authority", AUTHORITY, "--cap", cap)

    def test_init_header_written_once(self):
        self.assertEqual(self.init()[0], 0)
        before = (self.state / "budget.json").read_bytes()
        code, _, err = self.init()
        self.assertEqual(code, cpu_budget.EXIT_REFUSED)
        self.assertIn("already_initialised", err)
        self.assertEqual((self.state / "budget.json").read_bytes(), before)
        header = json.loads(before)["header"]
        self.assertEqual((header["root"], header["authority"], header["cap_core_h"]),
                         (str(self.tmp / "repo"), AUTHORITY, 700.0))
        self.assertEqual(self.cli("init", "--profile", "relative", "--root", "/r", "--authority", "a")[0],
                         cpu_budget.EXIT_REFUSED)

    def test_admit_and_close_lane(self):
        self.init()
        self.assertEqual(self.cli("admit-lane", "--name", "boss-check", "--reservation", "2.5")[0], 0)
        self.assertEqual(self.cli("admit-lane", "--name", "b-r9", "--reservation", "173.4", "--stop-censored-at",
                                  "164", "--abandon-cpu-s-per-run", "90")[0], 0)
        lanes = json.loads((self.state / "budget.json").read_text())["lanes"]
        self.assertEqual(lanes["boss-check"]["reservation_core_h"], 2.5)
        self.assertEqual((lanes["b-r9"]["stop_censored_at"], lanes["b-r9"]["abandon_cpu_s_per_run"]), (164, 90.0))
        self.assertEqual(self.cli("admit-lane", "--name", "boss-check", "--reservation", "1")[0],
                         cpu_budget.EXIT_REFUSED)
        self.assertEqual(self.cli("admit-lane", "--name", "huge", "--reservation", "600")[0], cpu_budget.EXIT_REFUSED)
        self.assertEqual(self.cli("close-lane", "--name", "boss-check")[0], 0)
        self.assertEqual(self.cli("close-lane", "--name", "boss-check")[0], cpu_budget.EXIT_REFUSED)
        status = json.loads(self.cli("status")[1])
        self.assertEqual(status["lanes"]["boss-check"]["status"], "closed")

    def test_cap_must_match_the_header(self):
        self.init(cap="1")
        self.assertEqual(self.cli("status")[0], cpu_budget.EXIT_REFUSED)
        self.assertEqual(self.cli("status", "--cap", "1")[0], 0)

    def test_set_cap_and_stage_b_routed(self):
        self.init()
        code, _, err = self.cli("set-cap", "--core-h", "750", "--reason", "B round 2 needs it")
        self.assertEqual(code, cpu_budget.EXIT_REFUSED)
        self.assertIn("stage_b_not_routed", err)
        self.assertEqual(self.cli("set-stage-b-routed", "--reason", "two A FAILs")[0], 0)
        self.assertEqual(self.cli("set-cap", "--core-h", "751", "--reason", "x")[0], cpu_budget.EXIT_REFUSED)
        self.assertEqual(self.cli("set-cap", "--core-h", "750")[0], cpu_budget.EXIT_USAGE)  # no reason
        self.assertEqual(self.cli("set-cap", "--core-h", "750", "--reason", "B round 2 needs it")[0], 0)
        self.assertEqual(self.cli("set-cap", "--core-h", "750", "--reason", "again")[0], cpu_budget.EXIT_REFUSED)
        status = json.loads(self.cli("status")[1])
        self.assertEqual((status["cap_core_h"], status["base_cap_core_h"]), (750.0, 700.0))

    def test_clear_halt_needs_reason(self):
        self.init()
        self.assertEqual(self.cli("clear-halt", "--reason", "nothing")[0], cpu_budget.EXIT_REFUSED)
        with Ledger.open(self.state / "budget.json", clock=self.io.fake_clock) as ledger:
            ledger.halt("test")
        self.assertEqual(self.cli("clear-halt")[0], cpu_budget.EXIT_USAGE)
        self.assertEqual(self.cli("clear-halt", "--reason", "  ")[0], cpu_budget.EXIT_REFUSED)
        self.assertTrue((self.state / "HALT").exists())
        self.assertEqual(self.cli("clear-halt", "--reason", "checked")[0], 0)
        self.assertFalse((self.state / "HALT").exists())

    def test_run_and_lane_spec_through_cli(self):
        self.init()
        self.cli("admit-lane", "--name", "boss-check", "--reservation", "2.5")
        code, out, err = self.cli("run", "--lane", "boss-check", "--label", "check", "--kind", "check", "--scope",
                                  "production", "--cpus", "2", "--timeout", "3600", "--expect", "round=8",
                                  "--expect", f"parent_sha256={SHA}", "--", "--entry", "boss_rows_check.py", "--",
                                  "--policy", "/p", "--out", "{job_dir}/check.json")
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["jobs"][0]["job_id"], "boss-check.check.a1")
        rec = json.loads((self.state / "state/jobs/boss-check.check.a1.json").read_text())
        self.assertEqual(rec["expect"]["round"], 8)
        self.assertTrue(rec["entry_output"].endswith("run-search-checks/boss-check/boss-check.check.a1/check.json"))
        self.assertEqual(self.cli("run", "--lane", "boss-check", "--label", "x", "--kind", "check", "--scope",
                                  "production", "--cpus", "2", "--timeout", "60", "--expect", "colour=red", "--",
                                  "--entry", "boss_rows_check.py", "--", "--out", "{job_dir}/check.json")[0],
                         cpu_budget.EXIT_USAGE)
        self.cli("admit-lane", "--name", "a1-r9", "--reservation", "24")
        spec = {"lane": "a1-r9", "spare": "c-002", "parallel": 2,
                "jobs": [{"label": f"c-00{i}", "kind": "rollout-chunk", "scope": "production", "cpus": 8,
                          "timeout": 600, "entry": "full_run_entry.py", "args": gameplay_args(f"{i * 256}:256"),
                          "expect": {"round": 9}} for i in range(3)]}
        path = self.tmp / "lane.json"
        path.write_text(json.dumps(spec))
        code, out, err = self.cli("lane", "--spec", str(path))
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        self.assertEqual([j["label"] for j in result["jobs"]], ["c-000", "c-001"])  # the spare was not needed
        bad = dict(spec, jobs=[dict(spec["jobs"][0], label="c-009", cpus="8")])
        path.write_text(json.dumps(bad))
        self.assertEqual(self.cli("lane", "--spec", str(path))[0], cpu_budget.EXIT_USAGE)
        path.write_text(json.dumps(dict(spec, spare="c-404")))
        self.assertEqual(self.cli("lane", "--spec", str(path))[0], cpu_budget.EXIT_USAGE)
        status = json.loads(self.cli("status")[1])
        self.assertTrue(status["consistent"])


# --------------------------------------------------------------------------------------------------------
# The rehearsal: real processes, the real run path, a 1 core-h cap
# --------------------------------------------------------------------------------------------------------


class ProcessIO(HostIO):
    """The real HostIO (spawn wrapper, /proc start times, exit files, cgroup files), with the fake runner
    script in place of runtime_container.py and a file-backed fake Docker."""

    def __init__(self, tmp: Path):
        self.fake = fake_runner.FakeDocker(tmp / "docker.json", cgroup_root=tmp / "cgroup")
        super().__init__(docker=lambda argv: self.fake.run(argv, now=time.time()), cgroup_root=tmp / "cgroup")
        self.scenarios = {}
        self.spawned = []

    def spawn(self, argv, *, log_path, exit_path, nonce):
        job = Path(argv[argv.index("--output") + 1]).name
        env = {"FAKE_RUNNER_SCENARIO": json.dumps(self.scenarios.get(job, {"run_s": 0.3, "step_s": 0.05})),
               "FAKE_DOCKER_STATE": str(self.fake.path), "FAKE_CGROUP_ROOT": str(self.fake.cgroup_root)}
        self.spawned.append(job)
        return self._spawn_wrapped([sys.executable, "-B", str(FAKE_RUNNER), *argv[2:]], log_path=log_path,
                                   exit_path=exit_path, nonce=nonce, env=env)

    def git_state(self, root):
        return {"head": "a" * 40, "dirty": []}


class RehearsalTests(unittest.TestCase):
    def test_rehearsal_small_cap(self):
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            state = tmp / "state"
            state.mkdir()
            (tmp / "repo").mkdir()
            pio = ProcessIO(tmp)

            def cli(*argv):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = cpu_budget.main([argv[0], "--state-dir", str(state), "--cap", "1", *argv[1:]], io=pio,
                                           poll_s=0.05, manifest_window_s=10.0)
                return code, out.getvalue(), err.getvalue()

            self.assertEqual(cli("init", "--profile", str(tmp / "repo/configs/neural/gym-1.2.9/runtime.json"),
                                 "--root", str(tmp / "repo"), "--authority", AUTHORITY)[0], 0)
            for n in range(4):
                self.assertEqual(cli("admit-lane", "--name", f"lane-{n}", "--reservation", "0.25")[0], 0)
            code, _, err = cli("admit-lane", "--name", "lane-4", "--reservation", "0.01")
            self.assertEqual(code, cpu_budget.EXIT_REFUSED)
            self.assertIn("global_cap", err)
            # Bound per job: 1 CPU x (60 + 300) s = 0.1 core-h; two per lane fit in 0.25. Lanes 0-2 go through
            # `lane --spec` (two at a time), lane 3 through two `run` commands.
            for n in range(3):
                spec = {"lane": f"lane-{n}", "parallel": 2,
                        "jobs": [{"label": f"c-{i}", "kind": "rollout-chunk", "scope": "production", "cpus": 1,
                                  "timeout": 60, "entry": "full_run_entry.py",
                                  "args": gameplay_args(f"{i}:1"), "expect": {}} for i in range(2)]}
                path = tmp / f"lane-{n}.json"
                path.write_text(json.dumps(spec))
                code, out, err = cli("lane", "--spec", str(path))
                self.assertEqual(code, 0, err + out)
                with Ledger.open(state / "budget.json", cap_core_h=1.0) as ledger:
                    total = ledger.reconciled_cpu_s() + ledger.running_exposure_cpu_s()
                    self.assertLessEqual(total, CORE_H)
                    self.assertLessEqual(ledger.committed_cpu_s(), CORE_H)
            for i in range(2):
                code, out, err = cli("run", "--lane", "lane-3", "--label", f"c-{i}", "--kind", "rollout-chunk",
                                     "--scope", "production", "--cpus", "1", "--timeout", "60", "--expect", "round=9",
                                     "--", "--entry", "full_run_entry.py", "--", *gameplay_args(f"{i}:1"))
                self.assertEqual(code, 0, err + out)
                self.assertEqual(json.loads(out)["jobs"][0]["job_id"], f"lane-3.c-{i}.a1")
            # The ledger never exceeded the cap: every booking stayed within it (log replay).
            with Ledger.open(state / "budget.json", cap_core_h=1.0) as ledger:
                log = ledger.snapshot()["log"]
            exposure = reconciled = 0.0
            for event in log:
                if event["event"] == "start_job":
                    exposure += event["bound_cpu_s"]
                elif event["event"] == "end_job":
                    exposure -= 360.0
                    reconciled += event["charge_cpu_s"]
                self.assertLessEqual(exposure + reconciled, CORE_H + 1e-9)
            self.assertEqual(len(pio.spawned), 8)
            code, out, _ = cli("status")
            status = json.loads(out)
            records = [json.loads(p.read_text()) for p in (state / "state/jobs").glob("*.json")]
            self.assertEqual(len(records), 8)
            charges = [r["end"]["charged_cpu_s"] for r in records]
            self.assertTrue(all(r["end"]["status"] == "success" for r in records))
            self.assertTrue(all(r["end"]["process_exit"] == 0 for r in records))
            self.assertAlmostEqual(status["reconciled_cpu_s"], sum(charges))
            self.assertAlmostEqual(status["record_charges_cpu_s"], sum(charges))
            self.assertTrue(status["consistent"])
            self.assertLessEqual(status["reconciled_cpu_s"], CORE_H)
            self.assertEqual(pio.fake.state()["containers"], {})
            self.assertFalse((state / "HALT").exists())

    def test_real_process_start_time_and_exit_file(self):
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            host = HostIO()
            proc = host._spawn_wrapped([sys.executable, "-c", "import time; time.sleep(0.3); raise SystemExit(3)"],
                                       log_path=tmp / "log", exit_path=tmp / "exit", nonce="n" * 32)
            token = host.process_start(proc.pid)
            self.assertIsNotNone(token)
            self.assertEqual(host.process_state(proc.pid, token), "alive")
            self.assertIs(host.session_alive(proc.pid), True)
            deadline = time.time() + 10
            while proc.poll() is None and time.time() < deadline:
                time.sleep(0.02)
            self.assertEqual(proc.poll(), 3)
            self.assertEqual(host.process_state(proc.pid, token), "gone")
            self.assertIs(host.session_alive(proc.pid), False)
            # The receipt is authenticated by its nonce: the status is readable only with it.
            self.assertEqual(host.read_exit(tmp / "exit", "n" * 32), 3)
            self.assertIsNone(host.read_exit(tmp / "exit", "m" * 32))
            self.assertIsNone(host.read_exit(tmp / "missing", "n" * 32))
            # The nonce is a wrapper parameter, not exported to the runner.
            env_probe = host._spawn_wrapped([sys.executable, "-c", "import os,sys; sys.stdout.write(repr(sorted("
                                             "k for k,v in os.environ.items() if 'n'*32 in v)))"],
                                            log_path=tmp / "log2", exit_path=tmp / "exit2", nonce="n" * 32)
            env_probe.wait(timeout=10)
            self.assertEqual((tmp / "log2").read_text(), "[]")
            # A failed /proc read is "unknown", never "gone".
            broken = HostIO(proc_root=tmp / "no-proc")
            self.assertEqual(broken.process_state(proc.pid, token), "unknown")
            self.assertIsNone(broken.session_alive(proc.pid))
            # A cgroup counter in the systemd layout.
            scope = tmp / "cg/system.slice" / f"docker-{'f' * 64}.scope"
            scope.mkdir(parents=True)
            (scope / "cpu.stat").write_text("usage_usec 2500000\nuser_usec 1\n")
            self.assertEqual(HostIO(cgroup_root=tmp / "cg").read_cpu_s("f" * 64), 2.5)
            self.assertIsNone(HostIO(cgroup_root=tmp / "cg").read_cpu_s("e" * 64))

    def test_real_dead_wrapper_with_surviving_runner(self):
        # Fix round 1 C3: SIGKILL only the /bin/sh wrapper. Its runner lives on in the wrapper's session, and
        # no receipt is written: the supervisor must see "alive", not "never launched".
        import signal

        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            host = HostIO()
            proc = host._spawn_wrapped([sys.executable, "-c", "import time; time.sleep(1.0)"],
                                       log_path=tmp / "log", exit_path=tmp / "exit", nonce="n" * 32)
            token = host.process_start(proc.pid)
            time.sleep(0.2)
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
            self.assertEqual(host.process_state(proc.pid, token), "gone")
            self.assertIsNone(host.read_exit(tmp / "exit", "n" * 32))
            self.assertIs(host.session_alive(proc.pid), True)
            sup_job = cpu_budget._Job({"job_id": "l.x.a1", "runner": {
                "pid": proc.pid, "start_time": token, "exit_file": str(tmp / "exit"), "nonce": "n" * 32}})
            sup = Supervisor(tmp, io=host)
            self.assertEqual(sup._runner_status(sup_job), ("alive", None))
            deadline = time.time() + 10
            while host.session_alive(proc.pid) and time.time() < deadline:
                time.sleep(0.05)
            self.assertEqual(sup._runner_status(sup_job), ("gone", None))  # proven gone, status unknown


class ImportTests(unittest.TestCase):
    def test_import_has_no_side_effects(self):
        code = ("import sys, os; before = set(sys.modules); import scripts.neural.cpu_budget as c; "
                "assert 'scripts.neural.gated_tests_entry' not in sys.modules; print('ok')")
        out = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}"})
        self.assertEqual(out.stdout.strip(), "ok", out.stderr)


# --------------------------------------------------------------------------------------------------------
# Fix round 1 (Codex review of feeab0d): C1-C3, I1-I4
# --------------------------------------------------------------------------------------------------------


class OwnershipFixTests(SupervisorCase):
    """C1: ownership is bound from Docker's own view of the container, never from the manifest alone."""

    def setUp(self):
        super().setUp()
        self.admit("lane-a", 24)

    def test_manifest_naming_sibling_container_halts_without_touching_it(self):
        a_dir = self.job_dir("lane-a.c-000.a1")
        self.io.scenarios["c-000"] = {"run_s": 600.0}
        # B's manifest is plausible (its own directory, CPUs, a well-formed name) but names A's container.
        self.io.scenarios["c-001"] = {"verify_s": 2.0, "manifest_name_from": str(a_dir), "run_s": 30.0}
        seen = {}
        orig = self.sup._halt_supervision

        def spy(reason):
            if "c-001" in reason and "jobs" not in seen:
                seen["jobs"] = {jid: j["status"] for jid, j in self.snapshot()["jobs"].items()}
            return orig(reason)

        self.sup._halt_supervision = spy
        result = self.sup.run_lane("lane-a", [self.spec("c-000", timeout=900), self.spec("c-001")], parallel=2)
        self.assertTrue(self.halted())
        self.assertIn("host-observed ownership refused", (self.state / "HALT").read_text())
        self.assertEqual(seen["jobs"], {"lane-a.c-000.a1": "running", "lane-a.c-001.a1": "running"})
        a_rec = self.record("lane-a.c-000.a1")
        self.assertEqual(self.io.fake.calls_on(a_rec["container"]["id"]), [])  # never killed or removed
        self.assertEqual(a_rec["end"]["status"], "success")
        b_rec = self.record("lane-a.c-001.a1")
        self.assertEqual((b_rec["phase"], b_rec["held_kind"], b_rec["container"]), ("held", "ownership", None))
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-001.a1"]["status"], "running")  # B's bound stays
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED)

    def test_container_with_another_writable_bind_or_cpus_is_refused(self):
        for label, sc, text in (("c-000", lambda: {"mount": str(self.tmp / "elsewhere")}, "writes to"),
                                ("c-001", lambda: {"container_cpus": 16.0}, "NanoCpus")):
            with self.subTest(label):
                # Fresh state for each case: the refused container of the previous case stays present, so after
                # a clear the same supervisor would HALT on it again before launching (Task 2-H2).
                self.tearDown()
                self.setUp()
                self.io.scenarios[label] = {**sc(), "run_s": 30.0}
                result = self.sup.run_job(self.spec(label))
                self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED)
                self.assertTrue(any(text in r for r in self.halt_reasons()), self.halt_reasons())
                self.assertIsNone(self.record(f"lane-a.{label}.a1")["container"])

    def test_unowned_exemption_needs_verified_ownership(self):
        # A foreign container whose name a live job's manifest repeats is still unowned: its writable bind is
        # not that job's directory.
        foreign = "spire-learn-runtime-" + "7" * 20
        fake_dir = self.tmp / "forged"
        fake_dir.mkdir()
        (fake_dir / "manifest.json").write_text(json.dumps({"container_name": foreign}))
        self.io.scenarios["c-000"] = {"verify_s": 7.0, "manifest_name_from": str(fake_dir), "create": False}

        def plant():
            self.io.fake.create(foreign, now=self.io.fake_clock.now, cpu_rate=0.0, mounts=[str(self.tmp / "x")])

        self.io.after(6, plant)
        self.sup.run_job(self.spec("c-000"))
        self.assertIn(f"unowned runtime container {foreign}", (self.state / "HALT").read_text())

    def test_deadline_pinned_to_docker_creation_not_manifest(self):
        # A manifest claiming a start 10,000 s later does not move the deadline.
        self.io.scenarios["c-000"] = {"run_s": 10_000.0, "ignore_timeout": True, "started_offset_s": 10_000.0}
        self.sup.run_job(self.spec("c-000", timeout=60))
        rec = self.record("lane-a.c-000.a1")
        self.assertEqual(rec["deadline_t"], rec["container"]["created_t"] + 360)
        kill = next(e for e in rec["events"] if e["event"] == "kill")
        self.assertLess(kill["t"], rec["container"]["created_t"] + 360 + 10)
        self.assertEqual(rec["end"]["charge_start_t"], rec["container"]["created_t"])


class ClaimTests(SupervisorCase):
    """C2: one monitor per job; recover claims only abandoned jobs; spawn is a single-use, HALT-checked step."""

    def setUp(self):
        super().setUp()
        self.admit("lane-a", 24)

    def test_recover_leaves_a_live_supervisors_registration_alone(self):
        with self.sup.lease():
            self.sup.register(self.sup.prepare(self.spec("c-000")))
            out = self.supervisor().recover()  # the original is alive, just before spawn_intent
            self.assertEqual(out["jobs"], [{"job_id": "lane-a.c-000.a1",
                                            "action": "left alone: a live supervisor monitors it"}])
            rec = self.record("lane-a.c-000.a1")
            self.assertIsNone(rec["end"])
            self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["status"], "running")
            job = self.sup.launch("lane-a.c-000.a1")
            self.assertFalse(job.done)
        self.assertEqual(len(self.io.spawned), 1)
        self.io._sleep(30)
        out = self.supervisor().recover()  # now abandoned: adopted and reconciled normally
        self.assertEqual(out["exit"], 0, out)
        self.assertEqual(self.record("lane-a.c-000.a1")["end"]["status"], "success")

    def test_concurrent_recovery_claims_once(self):
        self.io.scenarios["c-000"] = {"run_s": 100.0}

        def die():
            raise Crash()

        self.io.after(20, die)
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000"))
        second = {}
        self.io.after(15, lambda: second.update(out=self.supervisor().recover()))
        first = self.supervisor().recover()
        self.assertEqual(first["exit"], 0, first)
        self.assertEqual(second["out"]["jobs"], [{"job_id": "lane-a.c-000.a1",
                                                  "action": "left alone: a live supervisor monitors it"}])
        rec = self.record("lane-a.c-000.a1")
        self.assertEqual(len(rec["claims"]), 1)
        self.assertEqual(rec["end"]["status"], "success")

    def test_stale_monitor_cannot_write(self):
        self.sup.register(self.sup.prepare(self.spec("c-000")))  # no lease held: abandoned
        other = self.supervisor()
        with other.lease(), other._ledger() as ledger:
            self.assertTrue(other._claim("lane-a.c-000.a1", ledger))
        with self.assertRaises(cpu_budget.OwnershipLost):
            self.sup._update_record("lane-a.c-000.a1", lambda rec: rec["polls"].append([0, 0]))
        with self.sup.lease(), self.assertRaises(cpu_budget.OwnershipLost):
            self.sup.launch("lane-a.c-000.a1")
        self.assertEqual(self.io.spawned, [])

    def test_halt_between_registration_and_spawn(self):
        with self.sup.lease():
            self.sup.register(self.sup.prepare(self.spec("c-000")))
            with self.ledger() as ledger:
                ledger.halt("controller halts before the spawn")
            job = self.sup.launch("lane-a.c-000.a1")
        self.assertEqual(job.refused, "HALT was written after registration")
        self.assertEqual(self.io.spawned, [])
        rec = self.record("lane-a.c-000.a1")
        self.assertEqual((rec["end"]["status"], rec["spawn_intent"]), ("not_launched", None))
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["charge_cpu_s"], 0.0)
        with self.sup.lease():
            again = self.sup.launch("lane-a.c-000.a1")  # single use: the record is final
        self.assertIn("is not a registered, booked job", again.refused)
        self.assertEqual(self.io.spawned, [])


class ReceiptTests(SupervisorCase):
    """C3: only an authenticated receipt or an empty wrapper session proves the runner is gone."""

    def setUp(self):
        super().setUp()
        self.admit("lane-a", 24)

    def test_dead_wrapper_with_surviving_pre_manifest_runner_is_not_closed(self):
        self.io.scenarios["c-000"] = {"verify_s": 40.0, "run_s": 30.0}
        self.io.after(12, lambda: self.io.proc_of("lane-a.c-000.a1").kill_wrapper())
        result = self.sup.run_job(self.spec("c-000"))
        rec = self.record("lane-a.c-000.a1")
        self.assertNotEqual(rec["end"]["status"], "not_launched")
        self.assertIsNotNone(rec["container"])
        self.assertIsNone(rec["end"]["process_exit"])  # no receipt: never a success (T2-C1)
        self.assertEqual(rec["end"]["status"], "failed")
        self.assertGreater(rec["end"]["charged_cpu_s"], 0.0)
        self.assertEqual(result["jobs"][0]["outcome"], "failed")

    def test_dead_wrapper_surviving_runner_after_restart(self):
        self.io.scenarios["c-000"] = {"verify_s": 40.0, "run_s": 30.0}

        def die():
            self.io.proc_of("lane-a.c-000.a1").kill_wrapper()
            raise Crash()

        self.io.after(12, die)
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000"))
        self.supervisor().recover()
        rec = self.record("lane-a.c-000.a1")
        self.assertNotEqual(rec["end"]["status"], "not_launched")
        self.assertIsNotNone(rec["container"])

    def test_dead_wrapper_and_empty_session_without_manifest_closes_at_zero(self):
        self.io.scenarios["c-000"] = {"verify_s": 20.0, "manifest": False}
        self.io.after(5, lambda: self.io.proc_of("lane-a.c-000.a1").kill_wrapper())
        self.sup.run_job(self.spec("c-000"))
        end = self.record("lane-a.c-000.a1")["end"]
        self.assertEqual((end["status"], end["process_exit"]), ("not_launched", None))

    def test_unreadable_proc_holds_the_slot(self):
        self.io.scenarios["c-000"] = {"verify_s": 30.0}

        def lose_proc():
            self.io.proc_of("lane-a.c-000.a1").kill_wrapper()
            self.io.proc_unreadable = True

        self.io.after(7, lose_proc)
        result = self.sup.run_job(self.spec("c-000"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED)
        self.assertIn("cannot be read", (self.state / "HALT").read_text())
        rec = self.record("lane-a.c-000.a1")
        self.assertEqual((rec["phase"], rec["held_kind"], rec["held_phase"]), ("held", "runner_unknown", "spawned"))
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["status"], "running")
        # Once /proc is readable again, recover resumes from the held phase.
        self.io.proc_unreadable = False
        self.clear_halt()
        self.assertEqual(self.supervisor().recover()["exit"], 0)
        self.assertIsNotNone(self.record("lane-a.c-000.a1")["end"])

    def test_unreadable_wrapper_state_is_unknown_even_with_an_empty_session_listing(self):
        # Recovery (no child handle): the wrapper's /proc entry cannot be read. Even if the session scan
        # sees nobody, that is not proof: the job is held, never closed at 0.
        self.io.scenarios["c-000"] = {"verify_s": 30.0}

        def die():
            raise Crash()

        self.io.after(7, die)
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000"))
        with patch.object(FakeIO, "process_state", return_value="unknown"), \
                patch.object(FakeIO, "session_alive", return_value=False):
            out = self.supervisor().recover()
        self.assertEqual(out["exit"], cpu_budget.EXIT_HALTED)
        rec = self.record("lane-a.c-000.a1")
        self.assertEqual((rec["phase"], rec["held_kind"]), ("held", "runner_unknown"))
        self.assertIsNone(rec["end"])

    def test_forged_receipt_is_ignored(self):
        self.io.scenarios["c-000"] = {"verify_s": 20.0, "manifest": False}

        def forge():
            proc = self.io.proc_of("lane-a.c-000.a1")
            proc.kill_wrapper()
            proc.exit_path.write_text("spire-learn-exit-v1 " + "0" * 32 + " 0\n")

        self.io.after(5, forge)
        self.sup.run_job(self.spec("c-000"))
        self.assertIsNone(self.record("lane-a.c-000.a1")["end"]["process_exit"])


class LimitFixTests(SupervisorCase):
    """I1: C11 thresholds are durable before launch and checked on every reconciliation, recovery included."""

    def _crash_lane(self, lane, **limits):
        self.admit(lane, 24)
        self.io.scenarios[f"{lane}.c-000.a1"] = {"outputs": {"run/summary.json": summary(400, 328)},
                                                 "run_s": 100.0, "cpu_rate": 8.0}

        def die():
            raise Crash()

        self.io.after(50, die)
        with self.assertRaises(Crash):
            self.sup.run_lane(lane, [self.spec("c-000", lane=lane), self.spec("c-001", lane=lane)], **limits)

    def test_recovered_censor_trip_keeps_queued_job_unlaunched(self):
        self._crash_lane("a1-r13", stop_censored_at=328)
        self.assertEqual(self.snapshot()["lanes"]["a1-r13"]["stop_censored_at"], 328)  # persisted before launch
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], cpu_budget.EXIT_LIMIT_TRIP, out)
        self.assertIn("328 censored runs", (self.state / "HALT").read_text())
        self.clear_halt("seen")
        result = self.supervisor().run_lane("a1-r13", [self.spec("c-001", lane="a1-r13")])
        self.assertEqual(result["exit"], cpu_budget.EXIT_LIMIT_TRIP)
        self.assertEqual(result["jobs"][0]["outcome"], "not_started")
        self.assertEqual([s["job"] for s in self.io.spawned], ["a1-r13.c-000.a1"])

    def test_recovered_cost_trip(self):
        self.admit("b-r13", 24)
        self.io.scenarios["b-r13.c-000.a1"] = {"outputs": {"run/summary.json": summary(8, 0)}, "run_s": 100.0,
                                               "cpu_rate": 8.0}

        def die():
            raise Crash()

        self.io.after(50, die)
        with self.assertRaises(Crash):
            self.sup.run_lane("b-r13", [self.spec("c-000", lane="b-r13", args=gameplay_args("0:8")),
                                        self.spec("c-001", lane="b-r13", args=gameplay_args("8:8"))],
                              abandon_cpu_s_per_run=90.0)
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], cpu_budget.EXIT_LIMIT_TRIP, out)
        self.assertIn("abandon", (self.state / "HALT").read_text())
        self.assertEqual(len(self.io.spawned), 1)

    def test_end_block_completion_trips(self):
        self.admit("a1-r14", 24, stop_censored_at=328)
        self.io.scenarios["a1-r14.c-000.a1"] = {"outputs": {"run/summary.json": summary(400, 328)}}
        with patch.object(Ledger, "end_job", side_effect=Crash()), self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000", lane="a1-r14"))
        self.assertIsNotNone(self.record("lane-a.c-000.a1".replace("lane-a", "a1-r14"))["end"])
        out = self.supervisor().recover()
        self.assertEqual(out["jobs"][0]["action"], "reconciled from its end block")
        self.assertEqual(out["exit"], cpu_budget.EXIT_LIMIT_TRIP, out)

    def test_summary_must_match_digest_and_counts(self):
        cases = {"tampered": None, "censored above runs": {"aggregates": {"runs": 8, "censored": {"x": 9}}},
                 "bool count": {"aggregates": {"runs": True, "censored": {}}},
                 "negative": {"aggregates": {"runs": 8, "censored": {"x": -1}}}}
        for n, (name, bad) in enumerate(cases.items()):
            with self.subTest(name):
                if self.halted():
                    self.clear_halt()
                lane = f"a1-x{n}"
                self.admit(lane, 24, stop_censored_at=328)
                self.io.scenarios[f"{lane}.c-000.a1"] = {"outputs": {"run/summary.json": bad or summary(256, 0)}}
                first = self.sup.run_lane(lane, [self.spec("c-000", lane=lane)])
                if bad is None:
                    self.assertEqual(first["exit"], 0)
                    path = self.job_dir(f"{lane}.c-000.a1") / "run/summary.json"
                    path.write_text(json.dumps(summary(256, 0)) + " ")
                    self.io.scenarios[f"{lane}.c-001.a1"] = {"outputs": {"run/summary.json": summary(256, 0)}}
                    first = self.sup.run_lane(lane, [self.spec("c-001", lane=lane)])
                    self.assertEqual(first["jobs"][0]["outcome"], "not_started")
                    self.assertIn("does not match the digest", (self.state / "HALT").read_text())
                self.assertEqual(first["exit"], cpu_budget.EXIT_LIMIT_TRIP)
                self.assertIn("cannot be used for the C11 rules", (self.state / "HALT").read_text())

    def test_set_lane_limits_never_changes_a_threshold(self):
        self.admit("a1-r15", 24)
        with self.ledger() as ledger:
            ledger.set_lane_limits("a1-r15", 328, None)
            ledger.set_lane_limits("a1-r15", 328, 90.0)
            with self.assertRaises(BudgetRefused):
                ledger.set_lane_limits("a1-r15", 164, None)
        lane = self.snapshot()["lanes"]["a1-r15"]
        self.assertEqual((lane["stop_censored_at"], lane["abandon_cpu_s_per_run"]), (328, 90.0))


class OutputAndEvidenceFixTests(SupervisorCase):
    """I3: no parser/renderer ambiguity; a bad output fails the job. I4: identity and expected negatives."""

    def setUp(self):
        super().setUp()
        self.admit("lane-a", 24)

    def header(self, root=None):
        root = str(root or self.repo)
        return {"profile": f"{root}/configs/neural/gym-1.2.9/runtime.json", "root": root, "authority": AUTHORITY}

    def test_abbreviated_or_extra_output_options_refused(self):
        from scripts.neural import full_run_entry

        jid = cpu_budget.job_id("r0-sel", "c-003")
        base = ["--combat-player", "checkpoint:/ck", "--noncombat-player", f"stage2:/pol,sha={SHA}",
                "--panel", "selection-256", "--runs", "24:8", "--seed", "2026120101", "--output", "{job_dir}/run"]
        # The hole: the real parser accepts an abbreviation and takes the last value.
        seen = {}
        with patch.object(full_run_entry, "run_chunk", side_effect=lambda a, o: seen.update(o=o) or {"aggregates": {}}), \
                contextlib.redirect_stdout(io.StringIO()):
            job_dir = ROOT / "artifacts/development/neural-combat/full-run/gym-1.2.9/run-search/r0-sel" / jid
            argv = [a.replace("{job_dir}", str(job_dir)) for a in base] + ["--outp", str(job_dir / "alternate")]
            with patch.dict(os.environ, {"SPIRE_LEARN_RUNNER_OUTPUT": str(job_dir)}):
                self.assertEqual(full_run_entry.main(argv), 0)
        self.assertEqual(seen["o"], job_dir / "alternate")
        for extra in (["--outp", "{job_dir}/alternate"], ["--outp={job_dir}/alternate"], ["--output-dir", "/x"],
                      ["--outdir", "/x"], ["--o", "/x"], ["--policy-sc", "smoke"], ["--batch-sco", "smoke"],
                      ["--policy", "/p"]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                cpu_budget.render_argv(self.header(ROOT), "selection-chunk", "r0-sel", jid, 8, 120,
                                       "full_run_entry.py", {}, base + extra)
        # The boss check's own --policy is an exact flag of its entry.
        cpu_budget.render_argv(self.header(), "check", "boss-check", "boss-check.check.a1", 2, 3600,
                               "boss_rows_check.py", {}, ["--policy", "/p", "--out", "{job_dir}/check.json"])

    def test_missing_symlinked_or_unreadable_output_fails_the_job(self):
        cases = {"c-000": ({"outputs": {}}, "is missing"),
                 "c-001": ({"symlink_output": True}, "is a symlink"),
                 "c-002": ({"outputs": {"run/summary.json": "{}"}}, "cannot be read")}
        for label, (sc, text) in cases.items():
            with self.subTest(label):
                if self.halted():
                    self.clear_halt()
                self.io.scenarios[label] = sc
                if label == "c-002":
                    orig = cpu_budget._sha256_file

                    def unreadable(path, orig=orig):
                        if path.name == "summary.json":
                            raise PermissionError(13, "Permission denied", str(path))
                        return orig(path)

                    with patch.object(cpu_budget, "_sha256_file", side_effect=unreadable):
                        result = self.sup.run_job(self.spec(label))
                else:
                    result = self.sup.run_job(self.spec(label))
                end = self.record(f"lane-a.{label}.a1")["end"]
                self.assertTrue(end["runner_success"])
                self.assertFalse(end["output_ok"])
                self.assertEqual(end["status"], "failed")
                self.assertTrue(any(text in e for e in end["digest_errors"]), end["digest_errors"])
                self.assertEqual(result["jobs"][0]["outcome"], "failed")

    def test_clean_revision_drift_fails(self):
        self.io.head = "d" * 40  # booked revision; the runner's clean checkout is "a" * 40
        self.sup.run_job(self.spec("c-000"))
        end = self.record("lane-a.c-000.a1")["end"]
        self.assertFalse(end["learner_clean"])
        self.assertEqual(end["status"], "failed")
        self.io.head = "a" * 40
        self.clear_halt()
        with patch.object(FakeIO, "git_state", return_value={"head": "a" * 40, "dirty": [" M x.py"]}):
            self.sup.run_job(self.spec("c-001"))
        self.assertFalse(self.record("lane-a.c-001.a1")["end"]["learner_clean"])

    def test_expected_negative_needs_a_host_exit_receipt(self):
        self.admit("native-qual", 4)
        declared = {"exit_code": 2, "diagnostic": "no admitted entry for"}
        self.io.scenarios["pre"] = {"entry_exit": 2, "stderr": "refused: no admitted entry for policy X\n",
                                    "run_s": 20.0}
        self.io.after(8, lambda: self.io.proc_of("native-qual.pre.a1").kill_wrapper())
        result = self.sup.run_lane("native-qual", [
            self.spec("pre", lane="native-qual", kind="qual-play", scope="qualification", timeout=120,
                      expected_failure=declared)])
        end = self.record("native-qual.pre.a1")["end"]
        self.assertEqual((end["final_exit_status"], end["process_exit"]), (2, None))
        self.assertEqual(result["jobs"][0]["outcome"], "expected_failure_mismatch")
        self.assertEqual(result["exit"], cpu_budget.EXIT_JOB_FAILED)


class CrossInvocationTests(unittest.TestCase):
    """I2: T1-C3 waits for the lane's live siblings in the ledger, whichever invocation started them."""

    def test_exhaustion_waits_for_another_invocations_sibling(self):
        import threading

        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            state = tmp / "state"
            state.mkdir()
            (tmp / "repo").mkdir()
            pio = ProcessIO(tmp)
            with Ledger.open(state / "budget.json") as ledger:
                ledger.init(profile=str(tmp / "repo/p.json"), root=str(tmp / "repo"), authority=AUTHORITY)
                ledger.admit_lane("lane-z", 0.5)
            pio.scenarios["lane-z.c-0.a1"] = {"run_s": 1.5, "step_s": 0.05}

            def spec(label, timeout):
                return JobSpec(lane="lane-z", label=label, kind="rollout-chunk", scope="production", cpus=1,
                               timeout=timeout, entry="full_run_entry.py", args=gameplay_args("0:1"))

            first = Supervisor(state, io=pio, poll_s=0.05, manifest_window_s=10.0)
            results = {}
            worker = threading.Thread(target=lambda: results.update(a=first.run_job(spec("c-0", 60))))
            worker.start()
            deadline = time.time() + 10
            while not (state / "state/jobs/lane-z.c-0.a1.json").exists() and time.time() < deadline:
                time.sleep(0.02)
            # A second invocation: its job (bound 3,900 CPU-s) can never fit the 1,800 CPU-s lane.
            second = Supervisor(state, io=pio, poll_s=0.05, manifest_window_s=10.0)
            results["b"] = second.run_job(spec("c-1", 3600))
            halted_at = time.time()
            worker.join(timeout=30)
            self.assertEqual(results["b"]["exit"], cpu_budget.EXIT_LANE_EXHAUSTED)
            self.assertEqual(results["a"]["exit"], 0, results["a"])
            sibling_end = json.loads((state / "state/jobs/lane-z.c-0.a1.json").read_text())["end"]["t"]
            self.assertGreaterEqual(halted_at, sibling_end)
            with Ledger.open(state / "budget.json") as ledger:
                log = ledger.snapshot()["log"]
            order = [e["event"] for e in log if e["event"] in ("end_job", "halt")]
            self.assertEqual(order, ["end_job", "halt"])



class FixRound2Tests(SupervisorCase):
    """Fix round 2: C1 (bind scan), C2 (duplicate launch), I1 (in-lock trip), I4 (negative revision), charge start."""

    def setUp(self):
        super().setUp()
        self.admit("lane-a", 24)

    def test_false_manifest_name_with_live_bound_container_is_adopted_and_halts(self):
        false_name = "spire-learn-runtime-" + "9" * 20
        # The runner names a container that does not exist, leaves its real one running and claims removal.
        self.io.scenarios["c-000"] = {"manifest_name": false_name, "leave_running": True, "container_removed": True,
                                      "cpu_rate": 4.0}
        result = self.sup.run_job(self.spec("c-000", timeout=60))
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED, result)
        self.assertIn("bound to its directory", (self.state / "HALT").read_text())
        log = self.snapshot()["log"]
        halt_at = next(i for i, e in enumerate(log) if e["event"] == "halt" and "bound to its" in e["reason"])
        end_at = next(i for i, e in enumerate(log) if e["event"] == "end_job" and e["job_id"] == "lane-a.c-000.a1")
        self.assertLess(halt_at, end_at)  # the slot was kept at the HALT
        rec = self.record("lane-a.c-000.a1")
        cid = rec["container"]["id"]
        self.assertEqual(rec["container"]["adopted_by_bind"], self.io.fake.get(cid)["name"]
                         if self.io.fake.get(cid) else rec["container"]["adopted_by_bind"])
        self.assertNotEqual(rec["container"]["adopted_by_bind"], false_name)
        self.assertEqual(rec["deadline_t"], rec["container"]["created_t"] + 360)
        self.assertIn(["docker", "kill", cid], self.io.fake.calls_on(cid))  # killed by its verified ID
        self.assertIsNone(self.io.fake.get(cid))
        self.assertNotEqual(rec["end"]["status"], "not_launched")
        self.assertGreater(rec["end"]["charge_cpu_s"], 0.0)
        self.assertGreater(self.snapshot()["jobs"]["lane-a.c-000.a1"]["charge_cpu_s"], 200.0)
        # The uncorroborated removal claim does not end the charge (fix round 3): confirmed absence does.
        final = json.loads((self.job_dir("lane-a.c-000.a1") / "manifest-final.json").read_text())
        self.assertTrue(final["container_removed"])
        self.assertLess(cpu_budget.parse_time(final["ended_at"]), rec["end"]["absence_t"])
        self.assertFalse(rec["end"]["removal_proven"])
        self.assertEqual(rec["end"]["charge_end_t"], rec["end"]["absence_t"])

    def test_absent_name_with_unlistable_docker_holds(self):
        self.io.scenarios["c-000"] = {"manifest_name": "spire-learn-runtime-" + "9" * 20, "create": False,
                                      "container_removed": True}
        self.io.after(0.5, lambda: self.io.fake.set_fail(ps=True))  # after the start's unowned check
        result = self.sup.run_job(self.spec("c-000", timeout=60))
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED, result)
        rec = self.record("lane-a.c-000.a1")
        self.assertEqual((rec["phase"], rec["end"]), ("held", None))
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["status"], "running")

    def test_absent_name_and_no_bound_container_still_finalizes(self):
        self.io.scenarios["c-000"] = {"manifest_name": "spire-learn-runtime-" + "9" * 20, "create": False,
                                      "container_removed": True}
        result = self.sup.run_job(self.spec("c-000", timeout=60))
        rec = self.record("lane-a.c-000.a1")
        self.assertEqual((rec["phase"], rec["end"]["status"]), ("ended", "failed"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_JOB_FAILED)  # no supervision HALT

    def test_repeated_launch_of_an_active_job_changes_nothing(self):
        self.io.scenarios["c-000"] = {"run_s": 600.0}
        path = self.state / "state/jobs/lane-a.c-000.a1.json"
        with self.sup.lease():
            self.sup.register(self.sup.prepare(self.spec("c-000")))
            job = self.sup.launch("lane-a.c-000.a1")
            self.assertFalse(job.done)
            self.io._sleep(20)
            self.sup._tick(job)
            self.assertEqual(self.record("lane-a.c-000.a1")["phase"], "owned")
            before, booking = path.read_bytes(), self.snapshot()["jobs"]["lane-a.c-000.a1"]
            again = self.sup.launch("lane-a.c-000.a1")
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"], booking)
            self.assertTrue(again.done)
            self.assertIn("is not a registered, booked job (owned)", again.refused)
            self.assertEqual(len(self.io.spawned), 1)
            self.sup.register(self.sup.prepare(self.spec("c-001")))  # the second slot
            with self.ledger() as ledger, self.assertRaises(BudgetRefused) as caught:
                ledger.check_start("lane-a", "lane-a.c-002.a1", 8, 600)
            self.assertIn("slots", str(caught.exception))

    def test_recovered_trip_is_published_before_a_slow_sibling_ends(self):
        lane = "a1-r20"
        self.admit(lane, 24)
        self.admit("lane-b", 24)
        self.io.scenarios[f"{lane}.c-000.a1"] = {"outputs": {"run/summary.json": summary(400, 328)},
                                                 "run_s": 100.0}
        self.io.scenarios[f"{lane}.c-001.a1"] = {"outputs": {"run/summary.json": summary(400, 0)},
                                                 "run_s": 1_000.0}

        def die():
            raise Crash()

        self.io.after(50, die)
        with self.assertRaises(Crash):
            self.sup.run_lane(lane, [self.spec("c-000", lane=lane, timeout=1_200),
                                     self.spec("c-001", lane=lane, timeout=1_200)],
                              parallel=2, stop_censored_at=328)
        other = {}

        def another_invocation():
            other["halted"] = self.halted()
            other["sibling"] = self.snapshot()["jobs"][f"{lane}.c-001.a1"]["status"]
            other["first"] = self.snapshot()["jobs"][f"{lane}.c-000.a1"]["status"]
            other["result"] = self.supervisor().run_job(self.spec("c-000", lane="lane-b"))

        self.io.after(250, another_invocation)  # t = 300: the first chunk ended at 100, the sibling runs to 1,000
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], cpu_budget.EXIT_LIMIT_TRIP, out)
        self.assertEqual((other["halted"], other["first"], other["sibling"]), (True, "reconciled", "running"))
        self.assertEqual(other["result"]["exit"], cpu_budget.EXIT_REFUSED, other["result"])
        self.assertNotIn("lane-b.c-000.a1", [s["job"] for s in self.io.spawned])
        self.assertIn("328 censored runs", (self.state / "HALT").read_text())

    def test_recovery_publishes_a_trip_left_unpublished(self):
        # A reconciled lane whose trip was never published (older code or a lost write): recovery HALTs first.
        lane = "a1-r21"
        self.admit(lane, 24, stop_censored_at=328)
        self.io.scenarios[f"{lane}.c-000.a1"] = {"outputs": {"run/summary.json": summary(400, 328)}}
        with patch.object(Supervisor, "_limit_trip", return_value=None):
            self.sup.run_job(self.spec("c-000", lane=lane))
        self.assertEqual(self.snapshot()["jobs"][f"{lane}.c-000.a1"]["status"], "reconciled")
        self.assertFalse(self.halted())
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], cpu_budget.EXIT_LIMIT_TRIP, out)
        self.assertIn("328 censored runs", (self.state / "HALT").read_text())

    def test_expected_negative_needs_the_booked_clean_revision(self):
        self.admit("native-qual", 4)
        declared = {"exit_code": 2, "diagnostic": "no admitted entry for"}
        self.io.scenarios["play-pre"] = {"entry_exit": 2, "stderr": "refused: no admitted entry for policy X\n"}
        self.io.head = "d" * 40  # booked revision; the runner's clean checkout is "a" * 40
        result = self.sup.run_lane("native-qual", [
            self.spec("play-pre", lane="native-qual", kind="qual-play", scope="qualification", timeout=120,
                      expected_failure=declared)])
        end = self.record("native-qual.play-pre.a1")["end"]
        self.assertEqual((end["process_exit"], end["final_exit_status"], end["learner_clean"]), (2, 2, False))
        self.assertEqual(result["jobs"][0]["outcome"], "expected_failure_mismatch")
        self.assertEqual(result["exit"], cpu_budget.EXIT_JOB_FAILED)

    def test_delayed_pid_record_does_not_drop_unpolled_time(self):
        # Intent at 0, Docker creation at 1, PID recorded at 100, absence proven at 500, 8 CPUs.
        self.io.scenarios["c-000"] = {"verify_s": 1.0, "run_s": 0.5, "step_s": 0.5, "remove": False,
                                      "cpu_rate": 0.0}
        self.io.fake.set_fail(rm=True)
        orig = FakeIO.process_start

        def slow_start(io_self, pid):
            token = orig(io_self, pid)
            io_self._sleep(100)
            return token

        with patch.object(FakeIO, "process_start", slow_start):
            self.sup.run_job(self.spec("c-000", timeout=120))
        rec = self.record("lane-a.c-000.a1")
        t0 = rec["spawn_intent"]["t"]
        self.assertEqual((rec["container"]["created_t"] - t0, rec["runner"]["spawned_t"] - t0), (1.0, 100.0))
        self.assertEqual(rec["deadline_t"] - t0, 421.0)
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["status"], "orphaned")
        self.io._sleep(t0 + 500 - self.io.fake_clock.now)
        self.io.fake.set_fail(rm=False)
        self.io.fake.remove(rec["container"]["id"])
        self.clear_halt()
        self.supervisor().recover()
        job = self.snapshot()["jobs"]["lane-a.c-000.a1"]
        self.assertEqual(job["charge_cpu_s"], (500 - 1) * 8)  # 3,992 CPU-s, not 3,200 from the PID time
        self.assertGreater(job["charge_cpu_s"], job_bound(8, 120))  # above the 3,360 bound
        self.assertTrue(self.snapshot()["cap_reached"])

    def test_provisional_deadline_counts_from_the_intent(self):
        self.io.scenarios["c-000"] = {"verify_s": 500.0}
        orig = FakeIO.process_start

        def slow_start(io_self, pid):
            token = orig(io_self, pid)
            io_self._sleep(100)
            return token

        with self.sup.lease(), patch.object(FakeIO, "process_start", slow_start):
            self.sup.register(self.sup.prepare(self.spec("c-000", timeout=120)))
            self.sup.launch("lane-a.c-000.a1")
        rec = self.record("lane-a.c-000.a1")
        self.assertEqual(rec["runner"]["spawned_t"] - rec["spawn_intent"]["t"], 100.0)
        self.assertEqual(rec["deadline_t"] - rec["spawn_intent"]["t"], 420.0)

    def test_charge_start_without_a_container_is_the_intent(self):
        rec = {"spawn_intent": {"t": 5.0}, "runner": {"spawned_t": 90.0}, "container": None,
               "manifest": {"started_t": 40.0}}
        self.assertEqual(self.sup._charge_start(rec), 5.0)
        rec["container"] = {"created_t": 2.0}
        self.assertEqual(self.sup._charge_start(rec), 5.0)  # never before the intent
        rec["container"] = {"created_t": 60.0}
        self.assertEqual(self.sup._charge_start(rec), 40.0)



class FixRound3Tests(SupervisorCase):
    """Fix round 3: the trip and HALT commit with the slot release (I1), the adoption HALT precedes ``owned``,
    and a bind-adopted job is charged to confirmed absence."""

    def setUp(self):
        super().setUp()
        self.admit("lane-a", 24)
        self.admit("lane-b", 24)

    def _crash_at_release(self, jid, *, after):
        orig = Ledger._commit
        fired = []

        def commit(ledger, state):
            releasing = (not fired and state["jobs"].get(jid, {}).get("status") == "reconciled"
                         and ledger.snapshot()["jobs"][jid]["status"] != "reconciled")
            if releasing and not after:
                fired.append(True)
                raise Crash()
            orig(ledger, state)
            if releasing:
                fired.append(True)
                raise Crash()

        return patch.object(Ledger, "_commit", commit)

    def _other_lane_is_refused(self):
        result = self.supervisor().run_job(self.spec("c-000", lane="lane-b"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_REFUSED, result)
        self.assertNotIn("lane-b.c-000.a1", [s["job"] for s in self.io.spawned])
        self.assertNotIn("lane-b.c-000.a1", self.snapshot()["jobs"])

    def test_crash_before_the_release_commit_leaves_halt_and_the_slot(self):
        # The cost rule needs the prospective charge: the lane has no reconciled spend before this job.
        lane, jid = "b-r30", "b-r30.c-000.a1"
        self.admit(lane, 24, abandon_cpu_s_per_run=90.0)
        self.io.scenarios[jid] = {"outputs": {"run/summary.json": summary(8, 0)}, "run_s": 100.0, "cpu_rate": 8.0}
        with self._crash_at_release(jid, after=False), self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000", lane=lane, args=gameplay_args("0:8")))
        self.assertIn("abandon", (self.state / "HALT").read_text())
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "running")  # the slot is still booked
        self._other_lane_is_refused()  # a different lane, before any recovery
        # Fix round 4: that start attempt settled the pending end block under the same HALT.
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "reconciled")
        out = self.supervisor().recover()
        self.assertEqual(out["jobs"], [])
        self.assertEqual(out["exit"], cpu_budget.EXIT_LIMIT_TRIP, out)

    def test_crash_after_the_release_commit_leaves_halt(self):
        lane, jid = "a1-r30", "a1-r30.c-000.a1"
        self.admit(lane, 24, stop_censored_at=328)
        self.io.scenarios[jid] = {"outputs": {"run/summary.json": summary(400, 328)}}
        with self._crash_at_release(jid, after=True), self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000", lane=lane))
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "reconciled")
        self.assertIn("328 censored runs", (self.state / "HALT").read_text())
        events = [e["event"] for e in self.snapshot()["log"][-2:]]
        self.assertEqual(events, ["halt", "end_job"])  # one commit
        self._other_lane_is_refused()

    def test_crash_between_adoption_halt_and_owned(self):
        false_name = "spire-learn-runtime-" + "9" * 20
        self.io.scenarios["c-000"] = {"manifest_name": false_name, "leave_running": True, "container_removed": True}
        orig = Supervisor._set

        def crashing_set(sup, job, ledger=None, **fields):
            if fields.get("phase") == "owned" and "adopted_by_bind" in (fields.get("container") or {}):
                raise Crash()
            return orig(sup, job, ledger, **fields)

        with patch.object(Supervisor, "_set", crashing_set), self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000", timeout=60))
        self.assertIn("bound to its directory", (self.state / "HALT").read_text())
        rec = self.record("lane-a.c-000.a1")
        self.assertIsNone(rec["container"])
        self.assertNotEqual(rec["phase"], "owned")
        result = self.supervisor().run_job(self.spec("c-001"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_REFUSED, result)
        self.assertEqual([s["job"] for s in self.io.spawned], ["lane-a.c-000.a1"])  # the lane does not launch
        out = self.supervisor().recover()  # adopted again by its bind, under the same HALT
        self.assertEqual(out["exit"], cpu_budget.EXIT_HALTED, out)
        self.assertIn("adopted_by_bind", self.record("lane-a.c-000.a1")["container"])

    def test_bind_adopted_no_poll_overrun_is_charged_to_absence(self):
        # 8 CPUs, created at 1, the false removal claim ends at 2, absence confirmed at 500.
        self.io.scenarios["c-000"] = {"manifest_name": "spire-learn-runtime-" + "9" * 20, "verify_s": 1.0,
                                      "run_s": 1.0, "step_s": 1.0, "remove": False, "cpu_rate": 0.0,
                                      "container_removed": True}
        self.io.fake.set_fail(rm=True)
        self.sup.run_job(self.spec("c-000", timeout=120))
        rec = self.record("lane-a.c-000.a1")
        t0 = rec["spawn_intent"]["t"]
        final = json.loads((self.job_dir("lane-a.c-000.a1") / "manifest-final.json").read_text())
        self.assertEqual((rec["container"]["created_t"] - t0, cpu_budget.parse_time(final["ended_at"]) - t0),
                         (1.0, 2.0))
        self.assertEqual(rec["polls"], [])
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-000.a1"]["status"], "orphaned")
        self.io._sleep(t0 + 500 - self.io.fake_clock.now)
        self.io.fake.set_fail(rm=False)
        self.io.fake.remove(rec["container"]["id"])
        self.clear_halt()
        self.supervisor().recover()
        end = self.record("lane-a.c-000.a1")["end"]
        self.assertEqual((end["charge_start_t"] - t0, end["charge_end_t"] - t0), (1.0, 500.0))
        job = self.snapshot()["jobs"]["lane-a.c-000.a1"]
        self.assertEqual(job["charge_cpu_s"], (500 - 1) * 8)  # 3,992 CPU-s, not 8 from the claimed end
        self.assertGreater(job["charge_cpu_s"], job_bound(8, 120))
        self.assertTrue(self.snapshot()["cap_reached"])


class FixRound4Tests(SupervisorCase):
    """Fix round 4 (I1): a crash after a job's end block is durable but before HALT is published. The
    booking is still live, HALT is absent and one slot is spare; no lane may start or spawn before the
    pending end block is reconciled and its trip published."""

    def setUp(self):
        super().setUp()
        self.admit("lane-b", 24)

    def _crash_once(self, owner, name):
        fired = []
        orig = getattr(owner, name)

        def crashing(*args, **kwargs):
            if not fired:
                fired.append(True)
                raise Crash()
            return orig(*args, **kwargs)

        return patch.object(owner, name, crashing)

    def _censored_lane_crashes(self, owner, name, lane="a1-r40"):
        """Lane ``lane`` reaches its censored STOP in its only job; the supervisor dies at ``owner.name``."""
        jid = f"{lane}.c-000.a1"
        self.admit(lane, 24, stop_censored_at=328)
        self.io.scenarios[jid] = {"outputs": {"run/summary.json": summary(400, 328)}}
        with self._crash_once(owner, name), self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000", lane=lane))
        self._assert_window(jid)
        return jid

    def _assert_window(self, jid):
        # The uncovered window: the end is durable, the booking live, HALT absent, one slot spare.
        self.assertIsNotNone(self.record(jid)["end"])
        snap = self.snapshot()
        self.assertEqual(snap["jobs"][jid]["status"], "running")
        self.assertEqual(sum(j["status"] in ("running", "orphaned") for j in snap["jobs"].values()), 1)
        self.assertFalse(self.halted())

    def _other_lane_is_refused(self, jid, text):
        result = self.supervisor().run_job(self.spec("c-000", lane="lane-b"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_REFUSED, result)
        self.assertNotIn("lane-b.c-000.a1", [s["job"] for s in self.io.spawned])
        snap = self.snapshot()
        self.assertNotIn("lane-b.c-000.a1", snap["jobs"])
        self.assertFalse((self.state / "state/jobs/lane-b.c-000.a1.json").exists())
        self.assertEqual(snap["jobs"][jid]["status"], "reconciled")  # the trip was reconciled first
        self.assertIn(text, (self.state / "HALT").read_text())
        self.assertEqual([e["event"] for e in snap["log"][-2:]], ["halt", "end_job"])  # one commit

    def test_crash_at_entry_to_the_halt_write_blocks_the_other_lane(self):
        jid = self._censored_lane_crashes(Ledger, "_write_halt_file")
        self._other_lane_is_refused(jid, "328 censored runs")
        out = self.supervisor().recover()
        self.assertEqual((out["jobs"], out["exit"]), ([], cpu_budget.EXIT_LIMIT_TRIP), out)

    def test_crash_between_the_end_block_and_reconcile_blocks_the_other_lane(self):
        # The cost rule: the trip needs the pending job's prospective charge, recomputed from its end block.
        lane, jid = "b-r40", "b-r40.c-000.a1"
        self.admit(lane, 24, abandon_cpu_s_per_run=90.0)
        self.io.scenarios[jid] = {"outputs": {"run/summary.json": summary(8, 0)}, "run_s": 100.0, "cpu_rate": 8.0}
        with self._crash_once(Supervisor, "_reconcile"), self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000", lane=lane, args=gameplay_args("0:8")))
        self._assert_window(jid)
        self._other_lane_is_refused(jid, "abandon")
        self.assertEqual(self.snapshot()["jobs"][jid]["charge_cpu_s"], self.record(jid)["end"]["charged_cpu_s"])

    def test_crash_before_halt_blocks_an_already_registered_spawn(self):
        # The other lane booked the second slot before the crash; its spawn transition must not be authorized.
        other = self.supervisor()
        with other.lease():
            other.register(other.prepare(self.spec("c-000", lane="lane-b")))
            lane, jid = "a1-r41", "a1-r41.c-000.a1"
            self.admit(lane, 24, stop_censored_at=328)
            self.io.scenarios[jid] = {"outputs": {"run/summary.json": summary(400, 328)}}
            with self._crash_once(Ledger, "_write_halt_file"), self.assertRaises(Crash):
                self.sup.run_job(self.spec("c-000", lane=lane))
            self.assertIsNotNone(self.record(jid)["end"])
            self.assertEqual(self.snapshot()["jobs"][jid]["status"], "running")
            self.assertFalse(self.halted())
            job = other.launch("lane-b.c-000.a1")
        self.assertEqual(job.refused, "HALT was written after registration")
        self.assertEqual([s["job"] for s in self.io.spawned], [jid])
        self.assertIsNone(self.record("lane-b.c-000.a1")["spawn_intent"])
        self.assertEqual(self.record("lane-b.c-000.a1")["end"]["status"], "not_launched")
        snap = self.snapshot()
        self.assertEqual((snap["jobs"][jid]["status"], snap["jobs"]["lane-b.c-000.a1"]["charge_cpu_s"]),
                         ("reconciled", 0.0))
        self.assertIn("328 censored runs", (self.state / "HALT").read_text())

    def test_crash_before_halt_blocks_lane_admission(self):
        jid = self._censored_lane_crashes(Supervisor, "_reconcile", lane="a1-r42")
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = cpu_budget.main(["admit-lane", "--state-dir", str(self.state), "--name", "lane-c",
                                    "--reservation", "1"], io=self.io)
        self.assertEqual(code, cpu_budget.EXIT_REFUSED, err.getvalue())
        self.assertIn("halt", err.getvalue())
        self.assertNotIn("lane-c", self.snapshot()["lanes"])
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "reconciled")
        self.assertIn("328 censored runs", (self.state / "HALT").read_text())

    def test_pending_end_without_a_trip_is_reconciled_before_the_next_start(self):
        # No C11 limits: the pending end block is still settled first, then the other lane runs normally.
        self.admit("lane-a", 24)
        jid = "lane-a.c-000.a1"
        with self._crash_once(Supervisor, "_reconcile"), self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000"))
        self._assert_window(jid)
        seen = {}
        self.io.spawn_hook = lambda argv: seen.setdefault("status", self.snapshot()["jobs"][jid]["status"])
        result = self.supervisor().run_job(self.spec("c-000", lane="lane-b"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_OK, result)
        self.assertEqual(seen["status"], "reconciled")  # before the other lane's spawn
        self.assertFalse(self.halted())
        job = self.snapshot()["jobs"][jid]
        self.assertEqual(job["charge_cpu_s"], self.record(jid)["end"]["charged_cpu_s"])
        self.assertTrue(self.supervisor().status()["consistent"])

    def test_unreadable_record_of_a_live_job_refuses_the_next_start(self):
        self.admit("lane-a", 24)
        with self.sup.lease():
            self.sup.register(self.sup.prepare(self.spec("c-000")))
        (self.state / "state/jobs/lane-a.c-000.a1.json").write_text("{")
        result = self.supervisor().run_job(self.spec("c-000", lane="lane-b"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_REFUSED, result)
        self.assertIn("pending_end", result["stop"])
        self.assertEqual(self.io.spawned, [])
        self.assertNotIn("lane-b.c-000.a1", self.snapshot()["jobs"])

    def test_unreadable_record_of_a_live_job_refuses_a_registered_spawn(self):
        self.admit("lane-a", 24)
        with self.sup.lease():
            self.sup.register(self.sup.prepare(self.spec("c-000", lane="lane-b")))
            self.sup.register(self.sup.prepare(self.spec("c-000")))
            (self.state / "state/jobs/lane-a.c-000.a1.json").write_text("{")
            before = (self.state / "state/jobs/lane-b.c-000.a1.json").read_bytes()
            job = self.sup.launch("lane-b.c-000.a1")
        self.assertTrue(job.done)
        self.assertIn("pending_end", job.refused)
        self.assertEqual(self.io.spawned, [])
        self.assertEqual((self.state / "state/jobs/lane-b.c-000.a1.json").read_bytes(), before)
        self.assertEqual(self.snapshot()["jobs"]["lane-b.c-000.a1"]["status"], "running")  # held for recover


class FixRound5Tests(SupervisorCase):
    """Fix round 5: the C11 decision is stored with the end block and published as made (I1); settlement needs
    a complete terminal end block; recovery survives a damaged record."""

    def setUp(self):
        super().setUp()
        self.admit("lane-a", 24)
        self.admit("lane-b", 24)

    def _trip_then_sibling_finishes(self):
        """Lane b-r50: chunk c-000 trips the cost rule (about 100 CPU-s/run) and its supervisor dies before HALT;
        the sibling c-001, taken over by another supervisor, then ends cheaply and dilutes the lane average."""
        lane = "b-r50"
        first, sibling = f"{lane}.c-000.a1", f"{lane}.c-001.a1"
        self.admit(lane, 24, abandon_cpu_s_per_run=90.0)
        self.io.scenarios[first] = {"outputs": {"run/summary.json": summary(8, 0)}, "run_s": 100.0, "cpu_rate": 8.0}
        self.io.scenarios[sibling] = {"outputs": {"run/summary.json": summary(8, 0)}, "run_s": 200.0,
                                      "cpu_rate": 0.2}
        orig = Ledger._write_halt_file

        def crashing(ledger, reason):
            raise Crash()

        with patch.object(Ledger, "_write_halt_file", crashing), self.assertRaises(Crash):
            self.sup.run_lane(lane, [self.spec("c-000", lane=lane, args=gameplay_args("0:8")),
                                     self.spec("c-001", lane=lane, args=gameplay_args("8:16"))], parallel=2)
        self.assertEqual(Ledger._write_halt_file, orig)
        self.assertIn("abandon", self.record(first)["end"]["c11"]["trip"])  # the decision is durable
        self.assertEqual(self.snapshot()["jobs"][first]["status"], "running")
        other = self.supervisor()  # an independent monitor finishes the sibling during the gap
        with other.lease():
            with other._ledger() as ledger:
                self.assertTrue(other._claim(sibling, ledger))
            job = cpu_budget._Job(other.read_record(sibling))
            for _ in range(200):
                if job.done:
                    break
                self.io._sleep(5.0)
                other._tick(job)
        snap = self.snapshot()
        self.assertEqual((snap["jobs"][first]["status"], snap["jobs"][sibling]["status"]), ("running", "reconciled"))
        self.assertIsNone(self.record(sibling)["end"]["c11"]["trip"])
        # The diluted average no longer trips: a recompute would lose the stop.
        total = self.record(first)["end"]["charged_cpu_s"] + snap["jobs"][sibling]["charge_cpu_s"]
        self.assertGreater(self.record(first)["end"]["charged_cpu_s"] / 8, 90.0)
        self.assertLess(total / 16, 90.0)
        self.assertFalse(self.halted())
        return first

    def test_sibling_ending_in_the_gap_cannot_average_the_trip_away(self):
        first = self._trip_then_sibling_finishes()
        result = self.supervisor().run_job(self.spec("c-000", lane="lane-b"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_REFUSED, result)
        self.assertNotIn("lane-b.c-000.a1", [s["job"] for s in self.io.spawned])
        self.assertNotIn("lane-b.c-000.a1", self.snapshot()["jobs"])
        self.assertEqual(self.snapshot()["jobs"][first]["status"], "reconciled")
        halt = json.loads((self.state / "HALT").read_text())
        self.assertEqual(halt["reason"], self.record(first)["end"]["c11"]["trip"])  # published as made

    def test_recovery_publishes_the_stored_trip_after_a_sibling_ended(self):
        first = self._trip_then_sibling_finishes()
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], cpu_budget.EXIT_LIMIT_TRIP, out)
        self.assertIn({"job_id": first, "action": "reconciled from its end block"}, out["jobs"])
        self.assertEqual(json.loads((self.state / "HALT").read_text())["reason"],
                         self.record(first)["end"]["c11"]["trip"])

    def _orphan(self):
        self.io.scenarios["c-000"] = {"remove": False}
        self.io.fake.set_fail(rm=True)
        self.sup.run_job(self.spec("c-000", timeout=60))
        jid = "lane-a.c-000.a1"
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "orphaned")
        self.assertEqual(self.record(jid)["phase"], "held")
        self.clear_halt()
        return jid

    def _write_record(self, jid, rec):
        (self.state / "state/jobs" / f"{jid}.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")

    def test_held_orphan_with_a_bare_end_block_is_not_released(self):
        jid = self._orphan()
        rec = self.record(jid)
        rec["end"] = {"status": "failed"}  # phase stays "held": no terminal evidence at all
        self._write_record(jid, rec)
        result = self.supervisor().run_job(self.spec("c-000", lane="lane-b"))
        # Task 2-H: the defective record no longer vouches for the orphan's container either, so the lane also
        # HALTs (naming the job) instead of only refusing the start.
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED, result)
        self.assertIn("pending_end", result["stop"])
        self.assertIn(f"job {jid}: its host job record is damaged", result["stop"])
        self.assertEqual(len(self.io.spawned), 1)
        self.clear_halt()
        booking = self.snapshot()["jobs"][jid]
        self.assertEqual((booking["status"], booking["charge_cpu_s"]), ("orphaned", None))
        out = self.supervisor().recover()  # recovery does not release it either: it HALTs and keeps it
        self.assertEqual(out["exit"], cpu_budget.EXIT_HALTED, out)
        self.assertIn({"job_id": jid, "action": "incomplete end block: booking kept"}, out["jobs"])
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "orphaned")
        self.assertTrue(self.halted())

    def test_incomplete_terminal_end_blocks_are_refused(self):
        # A real, complete end block left unreconciled by a crash; each defect below must keep the booking.
        jid = "lane-a.c-000.a1"
        with patch.object(Supervisor, "_reconcile", side_effect=Crash()), self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000"))
        good = self.record(jid)
        self.assertIsNotNone(good["end"]["charge_cpu_s"])

        def without(key):
            return lambda rec: rec["end"].pop(key)

        defects = {
            "phase": lambda rec: rec.update(phase="owned"),
            "lane": lambda rec: rec.update(lane="lane-b"),
            "bound": lambda rec: rec.update(bound_cpu_s=1.0),
            "job_id": lambda rec: rec.update(job_id="lane-a.c-009.a1"),
            "no charge_cpu_s": without("charge_cpu_s"),
            "no charged_cpu_s": without("charged_cpu_s"),
            "no verified_peak_cpu_s": without("verified_peak_cpu_s"),
            "no absence_t": without("absence_t"),
            "no c11": without("c11"),
            "status": lambda rec: rec["end"].update(status="running"),
            "charges disagree": lambda rec: rec["end"].update(charged_cpu_s=0.0),
            "null charge is not the bound": lambda rec: rec["end"].update(charge_cpu_s=None),
            "no-launch without proof": lambda rec: rec["end"].update(status="not_launched", charge_cpu_s=0.0,
                                                                     charged_cpu_s=0.0, why="x"),
            "not an object": lambda rec: rec.update(end=[1]),
        }
        for name, damage in defects.items():
            with self.subTest(name):
                rec = json.loads(json.dumps(good))
                damage(rec)
                self._write_record(jid, rec)
                with self.supervisor()._ledger() as ledger, self.assertRaises(BudgetRefused) as caught:
                    self.supervisor()._settle_ended(ledger)
                self.assertEqual(caught.exception.codes, ["pending_end"])
                self.assertEqual(self.snapshot()["jobs"][jid]["status"], "running")
        # An explicit null charge with the bound as the charge (the no-start-time case) is complete.
        rec = json.loads(json.dumps(good))
        rec["end"].update(charge_cpu_s=None, verified_peak_cpu_s=None, charged_cpu_s=good["bound_cpu_s"])
        self._write_record(jid, rec)
        with self.supervisor()._ledger() as ledger:
            self.assertEqual(self.supervisor()._settle_ended(ledger), [jid])
        self.assertEqual(self.snapshot()["jobs"][jid]["charge_cpu_s"], good["bound_cpu_s"])

    def test_recover_survives_a_damaged_record_and_handles_the_valid_sibling(self):
        damaged, valid = "lane-a.c-000.a1", "lane-a.c-001.a1"
        self.io.scenarios["c-000"] = {"run_s": 300.0}
        self.io.scenarios["c-001"] = {"run_s": 5_000.0, "ignore_timeout": True}  # outlives its deadline: recovery must enforce it

        def die():
            raise Crash()

        self.io.after(50, die)
        with self.assertRaises(Crash):
            self.sup.run_lane("lane-a", [self.spec("c-000", timeout=600), self.spec("c-001", timeout=120)],
                              parallel=2)
        container = self.record(valid)["container"]["id"]
        (self.state / "state/jobs" / f"{damaged}.json").write_text("{")
        result = self.supervisor().run_job(self.spec("c-000", lane="lane-b"))  # refused; its container is unowned
        self.assertIn("pending_end", result["stop"])
        self.assertEqual(len(self.io.spawned), 2)
        self.clear_halt()
        out = self.supervisor().recover()  # must not raise
        self.assertEqual(out["exit"], cpu_budget.EXIT_HALTED, out)
        self.assertIn({"job_id": damaged, "action": "damaged record: booking kept"}, out["jobs"])
        self.assertIn({"job_id": valid, "action": "re-adopted (owned)"}, out["jobs"])
        self.assertIn(valid, out["outcomes"])
        self.assertIn("kill", [c[1] for c in self.io.fake.calls_on(container)])  # its deadline was enforced
        snap = self.snapshot()
        self.assertEqual((snap["jobs"][damaged]["status"], snap["jobs"][valid]["status"]), ("running", "reconciled"))
        self.assertIsNotNone(self.record(valid)["end"])
        self.assertTrue(any(damaged in r and "damaged" in r and "trustworthy host evidence" in r
                            for r in self.halt_reasons()), self.halt_reasons())
        self.clear_halt()  # clearing HALT does not release the damaged booking
        again = self.supervisor().recover()
        self.assertEqual(again["exit"], cpu_budget.EXIT_HALTED, again)
        self.assertEqual(self.snapshot()["jobs"][damaged]["status"], "running")


# --------------------------------------------------------------------------------------------------------
# Task 2-H: one shared host-record validator
# --------------------------------------------------------------------------------------------------------

NAN = float("nan")


class RecordCase(SupervisorCase):
    def setUp(self):
        super().setUp()
        self.admit("lane-a", 24)
        self.admit("lane-b", 24)

    def _write_record(self, jid, rec):
        (self.state / "state/jobs" / f"{jid}.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")

    def _validate(self, rec, jid, booking):
        return cpu_budget.validate_job_record(rec, jid, booking, logs_dir=self.sup.logs_dir)

    def _write_raw(self, jid, text):
        (self.state / "state/jobs" / f"{jid}.json").write_text(text)

    def _settle(self):
        sup = self.supervisor()
        with sup._ledger() as ledger:
            return sup._settle_ended(ledger)

    def _assert_settlement_refused(self, jid, text):
        with self.assertRaises(BudgetRefused) as caught:
            self._settle()
        self.assertEqual(caught.exception.codes, ["pending_end"])
        self.assertIn(text, str(caught.exception))
        booking = self.snapshot()["jobs"][jid]
        self.assertEqual((booking["status"], booking["charge_cpu_s"]), ("running", None))

    def _c11(self):
        return {"t": self.io.fake_clock.now, "trip": None}

    def _crash_before_release(self, label="c-000", **spec):
        """Run a job whose supervisor dies between its durable end block and the release of its booking."""
        with patch.object(Supervisor, "_reconcile", side_effect=Crash()), self.assertRaises(Crash):
            self.sup.run_job(self.spec(label, **spec))
        jid = f"{spec.get('lane', 'lane-a')}.{label}.a1"
        self.assertEqual(self.record(jid)["phase"], "ended")
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "running")
        return jid


class SettlementProofTests(RecordCase):
    """Requirement 2: a zero charge needs the persisted no-launch evidence of a legitimate producer."""

    def _unresolved_spawn(self):
        """The supervisor died inside Popen: a durable spawn_intent, no PID, no manifest, no container."""
        jid = "lane-a.c-000.a1"

        def die(argv):
            raise Crash()

        self.io.spawn_hook = die
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000"))
        self.io.spawn_hook = None
        rec = self.record(jid)
        self.assertEqual((rec["phase"], rec["runner"], rec["manifest"], rec["container"]),
                         ("spawning", None, None, None))
        self.assertIsNotNone(rec["spawn_intent"])
        return jid, rec

    def _zero_end(self, **extra):
        return {"t": self.io.fake_clock.now, "status": "not_launched", "runner_success": False, "process_exit": None,
                "why": "free-form text", "charge_cpu_s": 0.0, "charged_cpu_s": 0.0, "digests": {},
                "digest_errors": [], "c11": self._c11(), **extra}

    def test_zero_charge_resting_on_an_unresolved_spawn_is_not_released(self):
        jid, rec = self._unresolved_spawn()
        # The round-5 reproduction: a terminal record, a complete c11, and nothing but the ambiguous spawn.
        self._write_record(jid, {**rec, "phase": "ended", "end": self._zero_end()})
        self._assert_settlement_refused(jid, "omits no_launch")
        # Naming a proof the record does not carry is no better: the spawn_intent is there.
        self._write_record(jid, {**rec, "phase": "ended", "end": self._zero_end(no_launch={"kind": "no_spawn_intent"})})
        self._assert_settlement_refused(jid, "does not go with the evidence present")
        self._write_record(jid, {**rec, "phase": "ended", "end": self._zero_end(no_launch={"kind": "spawn"})})
        self._assert_settlement_refused(jid, "lacks the no-launch proof")
        # Recovery holds the same state until it is positively resolved, and a start stays refused.
        self._write_record(jid, rec)
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], cpu_budget.EXIT_HALTED, out)
        self.assertIn({"job_id": jid, "action": "held (spawn_intent without PID)"}, out["jobs"])
        rec = self.record(jid)
        self.assertEqual((rec["phase"], rec["held_kind"], rec["held_phase"]), ("held", "no_pid", "spawning"))
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "running")
        self.assertEqual(self._settle(), [])  # a valid held record: nothing to settle, nothing released
        again = self.supervisor().recover()  # the held no_pid record is itself a valid record
        self.assertEqual(again["exit"], cpu_budget.EXIT_HALTED, again)
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "running")

    def test_ended_phase_with_a_null_end_block_is_refused(self):
        with self.sup.lease():
            self.sup.register(self.sup.prepare(self.spec("c-000")))
        jid = "lane-a.c-000.a1"
        self._write_record(jid, {**self.record(jid), "phase": "ended"})
        self.assertIsNone(self.record(jid)["end"])
        self._assert_settlement_refused(jid, "phase 'ended' without an end block")
        result = self.supervisor().run_job(self.spec("c-000", lane="lane-b"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_REFUSED, result)
        self.assertIn("pending_end", result["stop"])
        self.assertEqual(self.io.spawned, [])
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], cpu_budget.EXIT_HALTED, out)
        self.assertIn({"job_id": jid, "action": "incomplete end block: booking kept"}, out["jobs"])
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "running")

    def test_c11_decision_needs_a_finite_time(self):
        jid = self._crash_before_release()
        good = self.record(jid)
        for name, t in (("NaN", NAN), ("Infinity", float("inf")), ("a string", "nan"), ("null", None),
                        ("negative", -1.0), ("a boolean", True)):
            with self.subTest(name):
                rec = json.loads(json.dumps(good))
                rec["end"]["c11"]["t"] = t
                self._write_record(jid, rec)
                self._assert_settlement_refused(jid, "C11 decision has no finite time")
        rec = json.loads(json.dumps(good))
        del rec["end"]["c11"]["t"]
        self._write_record(jid, rec)
        self._assert_settlement_refused(jid, "no usable C11 decision")
        rec = json.loads(json.dumps(good))
        rec["end"]["c11"]["trip"] = True
        self._write_record(jid, rec)
        self._assert_settlement_refused(jid, "C11 trip is not null or a reason")
        self._write_record(jid, good)
        self.assertEqual(self._settle(), [jid])

    def test_popen_failure_settles_at_zero_with_its_evidence(self):
        def fail(argv):
            raise OSError("exec format error")

        self.io.spawn_hook = fail
        jid = self._crash_before_release()
        rec = self.record(jid)
        self.assertEqual(rec["end"]["no_launch"], {"kind": "spawn_failed", "error": "OSError: exec format error"})
        self.assertEqual((rec["end"]["status"], rec["runner"]), ("not_launched", None))
        self.assertIsNotNone(rec["spawn_intent"])
        self.assertEqual(self._settle(), [jid])
        booking = self.snapshot()["jobs"][jid]
        self.assertEqual((booking["status"], booking["charge_cpu_s"]), ("reconciled", 0.0))
        self.assertTrue(self.supervisor().status()["consistent"])

    def test_dead_runner_without_a_manifest_settles_at_zero_with_its_evidence(self):
        self.io.scenarios["c-000"] = {"verify_s": 3.0, "manifest": False}
        jid = self._crash_before_release()
        rec = self.record(jid)
        self.assertEqual(rec["end"]["no_launch"], {"kind": "runner_gone_no_manifest"})
        self.assertEqual((rec["end"]["status"], rec["end"]["process_exit"], rec["manifest"]), ("not_launched", 1, None))
        self.assertIsNotNone(rec["runner"])
        self.assertEqual(self._settle(), [jid])
        booking = self.snapshot()["jobs"][jid]
        self.assertEqual((booking["status"], booking["charge_cpu_s"]), ("reconciled", 0.0))

    def test_recovery_settles_both_zero_charge_producers(self):
        def fail(argv):
            raise OSError("exec format error")

        self.io.spawn_hook = fail
        first = self._crash_before_release()
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], cpu_budget.EXIT_OK, out)
        self.assertIn({"job_id": first, "action": "reconciled from its end block"}, out["jobs"])
        self.io.spawn_hook = None
        with self.sup.lease():
            self.sup.register(self.sup.prepare(self.spec("c-001")))  # registered, never spawned
        out = self.supervisor().recover()
        self.assertEqual(out["exit"], cpu_budget.EXIT_OK, out)
        self.assertEqual(self.record("lane-a.c-001.a1")["end"]["no_launch"], {"kind": "no_spawn_intent"})
        self.assertEqual(self.snapshot()["jobs"]["lane-a.c-001.a1"]["charge_cpu_s"], 0.0)
        self.assertFalse(self.halted())


class RecoveryDamageTests(RecordCase):
    """Requirement 3: recovery HALTs on a defective record, keeps its booking and still handles the valid jobs."""

    def _two_running(self, run_s=300.0):
        damaged, valid = "lane-a.c-000.a1", "lane-a.c-001.a1"
        self.io.scenarios["c-000"] = {"run_s": run_s}
        self.io.scenarios["c-001"] = {"run_s": 5_000.0, "ignore_timeout": True}  # outlives its deadline

        def die():
            raise Crash()

        self.io.after(50, die)
        with self.assertRaises(Crash):
            self.sup.run_lane("lane-a", [self.spec("c-000", timeout=600), self.spec("c-001", timeout=120)],
                              parallel=2)
        self.assertEqual((self.record(damaged)["phase"], self.record(valid)["phase"]), ("owned", "owned"))
        return damaged, valid

    def _nul_exit_file(self, jid):
        rec = self.record(jid)
        rec["runner"]["exit_file"] += "\x00"  # still valid JSON text; the filesystem refuses it (ValueError)
        return json.dumps(rec, indent=1, sort_keys=True) + "\n"

    def _assert_recovered_around(self, out, damaged, valid, container, outcome="failed"):
        """The valid sibling was re-adopted, killed at its deadline and reconciled; the damaged booking stays."""
        self.assertIn({"job_id": valid, "action": "re-adopted (owned)"}, out["jobs"])
        self.assertEqual(out["outcomes"].get(valid), outcome, out)
        self.assertIn("kill", [c[1] for c in self.io.fake.calls_on(container)])
        snap = self.snapshot()
        self.assertEqual((snap["jobs"][damaged]["status"], snap["jobs"][damaged]["charge_cpu_s"]), ("running", None))
        self.assertEqual(snap["jobs"][valid]["status"], "reconciled")

    def _held_without_kind(self, jid):
        rec = self.record(jid)
        rec.update(phase="held", held_phase="owned", held_reason="a hold whose kind was lost")
        del rec["held_kind"]
        return json.dumps(rec, indent=1, sort_keys=True) + "\n"

    def test_recover_handles_the_valid_sibling_of_each_damaged_record(self):
        damages = {
            "the JSON value []": (lambda jid: "[]", "not a JSON object"),
            "a held record without held_kind": (self._held_without_kind, "lacks held_kind"),
            "malformed JSON": (lambda jid: "{", "cannot be read"),
            "a runner.exit_file with an embedded NUL": (self._nul_exit_file, "are not this job's paths"),
        }
        for name, (damage, why) in damages.items():
            with self.subTest(name):
                self.tearDown()
                self.setUp()
                damaged, valid = self._two_running()
                container = self.record(valid)["container"]["id"]
                self.assertIn(container, self.io.fake.run(["docker", "ps", "-a", "--no-trunc", "--format", "{{.ID}}"],
                                                          now=self.io.fake_clock.now).stdout)  # it is listed
                self._write_raw(damaged, damage(damaged))
                out = self.supervisor().recover()  # must not raise
                self.assertEqual(out["exit"], cpu_budget.EXIT_HALTED, out)
                self.assertIn({"job_id": damaged, "action": "damaged record: booking kept"}, out["jobs"])
                self.assertIn({"job_id": valid, "action": "re-adopted (owned)"}, out["jobs"])
                self.assertEqual(out["outcomes"], {valid: "failed"})
                self.assertIn("kill", [c[1] for c in self.io.fake.calls_on(container)])  # its deadline was enforced
                snap = self.snapshot()
                self.assertEqual((snap["jobs"][damaged]["status"], snap["jobs"][damaged]["charge_cpu_s"]),
                                 ("running", None))
                self.assertEqual(snap["jobs"][valid]["status"], "reconciled")
                self.assertIsNotNone(self.record(valid)["end"])
                self.assertTrue(self.halted())
                self.assertTrue(any(r.startswith(f"job {damaged}: its host job record is damaged") and why in r
                                    and "trustworthy host evidence" in r for r in self.halt_reasons()),
                                self.halt_reasons())
                self.clear_halt()  # clearing HALT does not release the damaged booking
                again = self.supervisor().recover()
                self.assertEqual(again["exit"], cpu_budget.EXIT_HALTED, again)
                self.assertEqual(self.snapshot()["jobs"][damaged]["status"], "running")

    def test_recovery_reuses_its_validated_records_for_the_ownership_scan(self):
        damaged, valid = self._two_running()
        self._write_raw(damaged, "[]")
        sup = self.supervisor()
        reads = []
        orig = sup.read_record
        calls = []
        check = sup._check_unowned

        def counting(known=None):
            before = len(reads)
            check(known)
            calls.append((sorted(known or {}), reads[before:]))

        with patch.object(sup, "read_record", lambda jid: (reads.append(jid), orig(jid))[1]), \
                patch.object(sup, "_check_unowned", counting):
            sup.recover()
        first_known, first_reads = calls[0]
        self.assertEqual(first_known, [damaged, valid])
        self.assertEqual(first_reads, [])  # the first scan read nothing again
        self.assertTrue(all(damaged not in read and valid not in read for _, read in calls[1:]), calls)

    def test_a_record_damaged_under_supervision_stops_that_job_only(self):
        self.io.scenarios["c-000"] = {"run_s": 300.0}
        self.io.scenarios["c-001"] = {"run_s": 60.0}
        damaged, valid = "lane-a.c-000.a1", "lane-a.c-001.a1"
        self.io.after(1, lambda: self._write_raw(damaged, "[]"))  # before the sibling verifies its container
        result = self.sup.run_lane("lane-a", [self.spec("c-000"), self.spec("c-001")], parallel=2)  # must not raise
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED, result)
        outcomes = {job["job_id"]: job["outcome"] for job in result["jobs"]}
        self.assertEqual(outcomes, {damaged: "lost", valid: "success"})
        snap = self.snapshot()
        self.assertEqual((snap["jobs"][damaged]["status"], snap["jobs"][valid]["status"]), ("running", "reconciled"))
        self.assertTrue(any(damaged in r and "damaged" in r for r in self.halt_reasons()), self.halt_reasons())

    def test_a_record_damaged_before_recovery_holds_it_does_not_stop_recovery(self):
        jid = "lane-a.c-000.a1"

        def die(argv):
            raise Crash()

        self.io.spawn_hook = die  # a durable spawn_intent with no PID: recovery holds it (no_pid)
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000"))
        self.io.spawn_hook = None
        hold = Supervisor._hold

        def damage_then_hold(sup, job, kind, reason, **kw):
            self._write_raw(jid, "[]")  # damaged between recovery's scan and its hold write
            return hold(sup, job, kind, reason, **kw)

        with patch.object(Supervisor, "_hold", damage_then_hold):
            out = self.supervisor().recover()  # must not raise
        self.assertEqual(out["exit"], cpu_budget.EXIT_HALTED, out)
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "running")
        self.assertTrue(any(r.startswith(f"job {jid}: the record is not a JSON object") and "booking is unchanged" in r
                            for r in self.halt_reasons()), self.halt_reasons())

    def test_an_exception_from_one_jobs_host_evidence_does_not_stop_recovery(self):
        # The guard, without the validator's help: reading the damaged job's receipt raises what the filesystem
        # raises for a path with an embedded NUL, before the valid sibling's deadline.
        damaged, valid = self._two_running(run_s=70.0)
        container = self.record(valid)["container"]["id"]
        receipt = self.record(damaged)["runner"]["exit_file"]
        read_exit = self.io.read_exit

        def nul(path, nonce):
            if str(path) == receipt:
                raise ValueError("embedded null byte")
            return read_exit(path, nonce)

        with patch.object(self.io, "read_exit", nul):
            out = self.supervisor().recover()  # must not raise
        self.assertEqual(out["exit"], cpu_budget.EXIT_HALTED, out)
        self.assertEqual(out["outcomes"][damaged], "lost")
        self._assert_recovered_around(out, damaged, valid, container)
        self.assertIn(f"job {damaged}: recovery stopped on ValueError: embedded null byte; it is no longer supervised "
                      "and its slot and bound stay booked", self.halt_reasons())

    def test_each_recovery_unit_contains_its_exception(self):
        def failing(name, target, when=lambda *a, **k: True):
            original = getattr(Supervisor, target)

            def wrapper(sup, *args, **kwargs):
                if when(*args, **kwargs):
                    raise RuntimeError(f"injected into {name}")
                return original(sup, *args, **kwargs)
            return patch.object(Supervisor, target, wrapper)

        units = {  # unit -> (its patch, given the damaged job ID; the HALT it must write)
            "a job's scan": (lambda d: failing("the scan", "_claim", lambda jid, *a, **k: jid == d),
                             lambda d: f"job {d}: recovery stopped on RuntimeError: injected into the scan; its slot "
                                       "and bound stay booked"),
            "the ownership scan": (lambda d: failing("the ownership scan", "_check_unowned"),
                                   lambda d: "the ownership scan of runtime containers: recovery stopped on "
                                             "RuntimeError: injected into the ownership scan; their owners cannot be "
                                             "verified, so nothing is released"),
            "a job's tick": (lambda d: failing("a tick", "_tick", lambda job: job.job_id == d),
                             lambda d: f"job {d}: recovery stopped on RuntimeError: injected into a tick; it is no "
                                       "longer supervised and its slot and bound stay booked"),
        }
        for name, (patcher, reason) in units.items():
            with self.subTest(name):
                self.tearDown()
                self.setUp()
                damaged, valid = self._two_running()
                container = self.record(valid)["container"]["id"]
                with patcher(damaged):
                    out = self.supervisor().recover()  # must not raise
                self.assertEqual(out["exit"], cpu_budget.EXIT_HALTED, out)
                self.assertIn(reason(damaged), self.halt_reasons())
                self.assertEqual(out["outcomes"][valid], "failed", out)
                self.assertIn("kill", [c[1] for c in self.io.fake.calls_on(container)])
                self.assertEqual(self.snapshot()["jobs"][valid]["status"], "reconciled")
                if name != "the ownership scan":
                    self.assertEqual(self.snapshot()["jobs"][damaged]["status"], "running")

    def test_a_failing_hold_does_not_stop_recovery(self):
        jid = "lane-a.c-000.a1"

        def die(argv):
            raise Crash()

        self.io.spawn_hook = die  # a durable spawn_intent with no PID: recovery holds it (no_pid)
        with self.assertRaises(Crash):
            self.sup.run_job(self.spec("c-000"))
        self.io.spawn_hook = None
        with patch.object(Supervisor, "_hold", side_effect=RuntimeError("injected into the hold")):
            out = self.supervisor().recover()  # must not raise
        self.assertEqual(out["exit"], cpu_budget.EXIT_HALTED, out)
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "running")
        self.assertIn(f"job {jid}: recovery stopped on RuntimeError: injected into the hold; its slot and bound stay "
                      "booked", self.halt_reasons())

    def test_the_ledgers_own_failures_and_interrupts_still_propagate(self):
        # A failed ledger commit inside a guarded tick (the valid job's release) is the ledger's own failure.
        damaged, valid = self._two_running()
        commit = Ledger._commit

        def broken(ledger, state):
            if any(event["event"] == "end_job" for event in state["log"][-1:]):
                raise OSError(28, "No space left on device")
            return commit(ledger, state)

        with patch.object(Ledger, "_commit", broken), self.assertRaises(OSError):
            self.supervisor().recover()
        self.assertEqual(self.snapshot()["jobs"][valid]["status"], "running")
        self.assertFalse(any("recovery stopped on" in r for r in self.halt_reasons()), self.halt_reasons())
        # A handle check refusing (BudgetRefused, raised by _require_open) inside a guarded unit: also the
        # ledger's own, whatever its type.
        ticked = []
        tick, require = Supervisor._tick, Ledger._require_open

        def ticking(sup, job):
            ticked.append(job.job_id)
            return tick(sup, job)

        def invalidated(ledger):
            if ticked:
                raise cpu_budget._refuse("invalidated", "injected")
            return require(ledger)

        with patch.object(Supervisor, "_tick", ticking), patch.object(Ledger, "_require_open", invalidated), \
                self.assertRaises(BudgetRefused) as caught:
            self.supervisor().recover()
        self.assertEqual(caught.exception.codes, ["invalidated"])
        self.assertEqual(len(ticked), 1)
        # KeyboardInterrupt and SystemExit are not Exceptions: never contained.
        for interrupt in (KeyboardInterrupt, SystemExit):
            with self.subTest(interrupt.__name__):
                with patch.object(Supervisor, "_tick", side_effect=interrupt()), self.assertRaises(interrupt):
                    self.supervisor().recover()
        self.assertFalse(any("recovery stopped on" in r for r in self.halt_reasons()), self.halt_reasons())

    def test_launch_refuses_a_damaged_record_of_its_own_job(self):
        jid = "lane-a.c-000.a1"
        with self.sup.lease():
            self.sup.register(self.sup.prepare(self.spec("c-000")))
            self._write_raw(jid, "[]")
            job = self.sup.launch(jid)
        self.assertTrue(job.done)
        self.assertIn("pending_end", job.refused)
        self.assertEqual(self.io.spawned, [])
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "running")
        self.assertTrue(self.sup._blocked_by_held())
        self.assertTrue(self.sup._lane_siblings_settled("lane-a"))

    def test_no_writer_can_persist_a_record_the_readers_refuse(self):
        jid = "lane-a.c-000.a1"
        with patch.object(Supervisor, "_c11_decision", lambda self, ledger, rec: {"t": NAN, "trip": None}):
            result = self.sup.run_job(self.spec("c-000"))
        self.assertEqual(result["exit"], cpu_budget.EXIT_HALTED, result)
        self.assertEqual(result["jobs"][0]["outcome"], "lost")
        rec = self.record(jid)
        self.assertEqual((rec["phase"], rec["end"]), ("absent", None))  # the bad end block was never written
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "running")
        self.assertIn("C11 decision has no finite time", (self.state / "HALT").read_text())
        self.clear_halt()
        out = self.supervisor().recover()  # the record on disk is still valid: recovery finishes the job
        self.assertEqual(out["outcomes"], {jid: "success"}, out)
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "reconciled")


class LaneRecordDefectTests(RecordCase):
    """Requirement 3, the C11 lane calculation: a defective record in the lane is a named stop."""

    lane = "b-r60"

    def _ended_and_running(self):
        """Lane b-r60 (abandon above 90 CPU-s/run): c-000 has ended (8 runs) with its booking still live, and its
        sibling c-001 is still running."""
        first, sibling = f"{self.lane}.c-000.a1", f"{self.lane}.c-001.a1"
        self.admit(self.lane, 24, abandon_cpu_s_per_run=90.0)
        self.io.scenarios[first] = {"outputs": {"run/summary.json": summary(8, 0)}, "run_s": 20.0, "cpu_rate": 1.0}
        self.io.scenarios[sibling] = {"outputs": {"run/summary.json": summary(8, 0)}, "run_s": 200.0,
                                      "cpu_rate": 8.0}
        with patch.object(Supervisor, "_reconcile", side_effect=Crash()), self.assertRaises(Crash):
            self.sup.run_lane(self.lane, [self.spec("c-000", lane=self.lane, args=gameplay_args("0:8")),
                                          self.spec("c-001", lane=self.lane, args=gameplay_args("8:16"))], parallel=2)
        snap = self.snapshot()
        self.assertEqual((snap["jobs"][first]["status"], snap["jobs"][sibling]["status"]), ("running", "running"))
        self.assertEqual((self.record(first)["end"]["status"], self.record(sibling)["phase"]), ("success", "owned"))
        return first, sibling

    def _pending(self, first, sibling, charged=1600.0):
        """The sibling's record as ``_finalize`` would pass it to the C11 decision: a valid successful 8-run
        chunk charged ``charged`` CPU-s."""
        rec, now = self.record(sibling), self.io.fake_clock.now
        data = json.dumps(summary(8, 0)).encode()
        path = Path(rec["entry_output"]) / "summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        end = {**self.record(first)["end"], "t": now, "absence_t": now, "charge_end_t": now,
               "charge_cpu_s": charged, "charged_cpu_s": charged, "c11": {"t": now, "trip": None},
               "digests": {"run/summary.json": hashlib.sha256(data).hexdigest()}}
        return {**rec, "phase": "ended", "absence_t": now, "end": end}

    def _trip(self, pending):
        sup = self.supervisor()
        with sup._ledger() as ledger:
            return sup._limit_trip(self.lane, (None, 90.0), ledger=ledger, pending=pending)

    def test_nan_charge_on_an_ended_booking_is_a_named_stop(self):
        first, sibling = self._ended_and_running()
        pending = self._pending(first, sibling)
        good = self.record(first)
        self.assertLess(good["end"]["charged_cpu_s"], 100.0)
        # The valid lane: the pending chunk's 1,600 CPU-s alone exceed 90 over the combined 16 runs.
        self.assertIn("abandon", self._trip(pending))
        for name, value in (("the string nan", "nan"), ("NaN", NAN), ("negative", -1.0), ("a list", [1.0])):
            with self.subTest(name):
                rec = json.loads(json.dumps(good))
                rec["end"]["charged_cpu_s"] = value
                self._write_record(first, rec)
                trip = self._trip(pending)
                self.assertIsNotNone(trip)
                self.assertIn(f"the job record of {first} cannot be used for the C11 rules", trip)
                self.assertIn("charged_cpu_s", trip)

    def test_a_defective_pending_record_is_a_named_stop(self):
        first, sibling = self._ended_and_running()
        pending = self._pending(first, sibling)
        pending["end"]["charged_cpu_s"] = pending["end"]["charge_cpu_s"] = "nan"
        trip = self._trip(pending)
        self.assertIsNotNone(trip)
        self.assertIn(f"the job record of {sibling} cannot be used for the C11 rules", trip)

    def test_a_job_ending_beside_a_defective_record_stores_and_publishes_the_stop(self):
        first, sibling = self._ended_and_running()
        rec = self.record(first)
        rec["end"]["charged_cpu_s"] = "nan"
        self._write_record(first, rec)
        other = self.supervisor()
        with other.lease():
            with other._ledger() as ledger:
                self.assertTrue(other._claim(sibling, ledger))
            job = cpu_budget._Job(self.record(sibling))
            for _ in range(200):
                if job.done:
                    break
                self.io._sleep(5.0)
                other._tick(job)
        trip = self.record(sibling)["end"]["c11"]["trip"]
        self.assertIn(f"the job record of {first} cannot be used for the C11 rules", trip)
        self.assertEqual(json.loads((self.state / "HALT").read_text())["reason"], trip)
        snap = self.snapshot()
        self.assertEqual((snap["jobs"][first]["status"], snap["jobs"][sibling]["status"]), ("running", "reconciled"))

    def _both_ended(self, charge=1e308):
        """Both chunks of the lane end with their bookings still live (each supervisor dies before its release),
        then each record's charge is set to ``charge``: a finite JSON number the validator accepts."""
        first, sibling = self._ended_and_running()
        other = self.supervisor()
        with patch.object(Supervisor, "_reconcile", side_effect=Crash()), self.assertRaises(Crash):
            with other.lease():
                with other._ledger() as ledger:
                    self.assertTrue(other._claim(sibling, ledger))
                job = cpu_budget._Job(self.record(sibling))
                for _ in range(200):
                    self.io._sleep(5.0)
                    other._tick(job)
        for jid in (first, sibling):
            rec = self.record(jid)
            self.assertEqual(self.snapshot()["jobs"][jid]["status"], "running")
            rec["end"]["charge_cpu_s"] = rec["end"]["charged_cpu_s"] = charge
            self._write_record(jid, rec)
            self.assertIsInstance(self.supervisor()._checked(jid, self.snapshot()["jobs"]), cpu_budget.ValidRecord)
        return first, sibling

    def test_a_booked_job_without_a_record_is_a_named_stop(self):
        first, sibling = self._ended_and_running()
        self.assertIsNone(self._trip(None))  # the valid lane: about 2.5 CPU-s per run
        (self.state / "state/jobs" / f"{sibling}.json").unlink()
        trip = self._trip(None)
        self.assertIsNotNone(trip)
        self.assertIn(f"the job record of {sibling} cannot be used for the C11 rules (the record cannot be read", trip)

    def test_an_overflowing_lane_total_is_a_named_stop(self):
        self._both_ended()
        trip = self._trip(None)  # fsum([0.0, 1e308, 1e308]) raises OverflowError
        self.assertIsNotNone(trip)
        self.assertIn(f"lane {self.lane}: the C11 calculation failed (OverflowError", trip)

    def test_recovery_continues_past_an_overflowing_lane_total(self):
        first, sibling = self._both_ended()
        out = self.supervisor().recover()  # must not raise, at the first sweep or the last C11 check
        for jid in (first, sibling):  # the jobs after the sweep are still processed
            self.assertIn({"job_id": jid, "action": "reconciled from its end block"}, out["jobs"])
            self.assertEqual(self.snapshot()["jobs"][jid]["status"], "reconciled")
        self.assertEqual(out["exit"], cpu_budget.EXIT_LIMIT_TRIP, out)
        self.assertIn(f"lane {self.lane}: the C11 calculation failed (OverflowError", out["stop"])
        self.assertTrue(self.halted())
        # Task 2-H2: status reports the out-of-range total as inf, with the HALT, the latch and the bookings.
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = cpu_budget.main(["status", "--state-dir", str(self.state)], io=self.io)
        self.assertEqual(code, cpu_budget.EXIT_OK)
        for status in (self.supervisor().status(), json.loads(stdout.getvalue())):
            self.assertTrue(status["halted"])
            self.assertIn(f"lane {self.lane}: the C11 calculation failed (OverflowError", status["halt"])
            self.assertIn(status["cap_reached"]["job_id"], (first, sibling))
            self.assertEqual(status["cap_reached"]["charge_cpu_s"], 1e308)
            for key in ("reconciled_cpu_s", "committed_cpu_s", "record_charges_cpu_s"):
                self.assertEqual(status[key], math.inf, key)
            self.assertEqual(status["lanes"][self.lane]["reconciled_cpu_s"], math.inf)
            self.assertEqual(status["out_of_range"], ["committed_cpu_s", f"lanes.{self.lane}.reconciled_cpu_s",
                                                      "reconciled_cpu_s", "record_charges_cpu_s"])
            self.assertEqual(status["live_jobs"], [])
            self.assertEqual(status["record_mismatches"], [])
            for jid in (first, sibling):  # each charge is kept as it is, unclamped
                self.assertEqual((status["bookings"][jid]["status"], status["bookings"][jid]["charge_cpu_s"]),
                                 ("reconciled", 1e308))
        # Admission stays closed: the total out of range refuses even once HALT is cleared.
        self.clear_halt()
        with self.ledger() as ledger, self.assertRaises(BudgetRefused) as caught:
            ledger.admit_lane("next", 1.0)
        self.assertIn("total_out_of_range", caught.exception.codes)
        self.assertIn("cap_reached", caught.exception.codes)

    def test_an_unforeseen_c11_exception_is_a_named_stop(self):
        first, sibling = self._ended_and_running()
        with patch.object(cpu_budget, "_kind", side_effect=RuntimeError("injected")):
            trip = self._trip(None)
        self.assertEqual(trip, f"lane {self.lane}: the C11 calculation failed (RuntimeError: injected), so the lane "
                               "stops (C11)")
        # The ledger's own failure is not a C11 result: it propagates.
        def invalidated(ledger, lane=None):
            ledger._invalidate("injected")
            return ledger._require_state()

        with patch.object(Ledger, "reconciled_cpu_s", invalidated), self.assertRaises(BudgetRefused) as caught:
            self._trip(None)
        self.assertEqual(caught.exception.codes, ["invalidated"])

    def test_a_c11_sweep_failure_does_not_stop_recovery(self):
        first, sibling = self._ended_and_running()
        trip = Supervisor._limit_trip
        calls = []

        def first_fails(sup, *args, **kwargs):
            calls.append(args[0])
            if len(calls) == 1:
                raise RuntimeError("injected into the sweep")
            return trip(sup, *args, **kwargs)

        with patch.object(Supervisor, "_limit_trip", first_fails):
            out = self.supervisor().recover()  # must not raise
        self.assertIn(f"lane {self.lane}: the C11 sweep: recovery stopped on RuntimeError: injected into the sweep; "
                      "the lane is not released", self.halt_reasons())
        self.assertIn({"job_id": first, "action": "reconciled from its end block"}, out["jobs"])
        self.assertIn({"job_id": sibling, "action": "re-adopted (owned)"}, out["jobs"])
        self.assertEqual(out["outcomes"], {sibling: "success"})

    def test_a_defective_record_stops_the_lane_before_it_launches(self):
        self.admit(self.lane, 24, stop_censored_at=328)
        self.sup.run_job(self.spec("c-000", lane=self.lane, args=gameplay_args("0:8")))
        jid = f"{self.lane}.c-000.a1"
        self.assertEqual(self.snapshot()["jobs"][jid]["status"], "reconciled")
        for name, text in (("[]", "[]"), ("a string", '"x"'), ("malformed", "{")):
            with self.subTest(name):
                self._write_raw(jid, text)
                result = self.supervisor().run_job(self.spec(f"c-{name.strip('[]') or 'list'}".replace(" ", "-"),
                                                             lane=self.lane, args=gameplay_args("8:16")))
                self.assertEqual(result["exit"], cpu_budget.EXIT_LIMIT_TRIP, result)
                self.assertIn(f"the job record of {jid} cannot be used for the C11 rules", result["stop"])
                self.assertEqual(len(self.io.spawned), 1)
                self.assertTrue(self.halted())
                self.clear_halt()


class ValidatorSchemaTests(RecordCase):
    """The schema, rule by rule: every record the writers write is valid, and each rule has a defect that only
    it refuses (the mutation check removes the rules one at a time)."""

    def _collect(self):
        """Real records of every phase and every kind of end block, keyed by name, with their bookings."""
        seen: dict[str, dict] = {}
        originals = cpu_budget._replace_atomic, cpu_budget._write_exclusive

        def keep(text):
            rec = json.loads(text)
            key = rec["phase"]
            if key == "ended":
                key = rec["end"]["status"] if rec["end"]["status"] != "not_launched" else rec["end"]["no_launch"]["kind"]
                if rec["end"]["status"] in ("success", "failed"):
                    key += "/" + ("absent" if rec["container"] else "named")
            elif key == "held":
                key = "held/" + rec["held_kind"]
            elif rec["held_kind"] is not None:
                key += "/after-hold"
            seen.setdefault(key, rec)

        def replace(path, text):
            originals[0](path, text)
            keep(text)

        def exclusive(path, text):
            originals[1](path, text)
            keep(text)

        def fail(argv):
            raise OSError("exec format error")

        with patch.object(cpu_budget, "_replace_atomic", replace), patch.object(cpu_budget, "_write_exclusive", exclusive):
            self.sup.run_job(self.spec("ok"))  # registered ... absent, success
            self.io.scenarios["quick"] = {"run_s": 1.0, "step_s": 1.0}  # ends before its name resolves
            self.sup.run_job(self.spec("quick"))  # success from "named": no container was ever bound
            self.io.scenarios["bad"] = {"entry_exit": 3}
            self.sup.run_job(self.spec("bad"))  # failed
            self.clear_halt()
            self.io.spawn_hook = fail
            self.sup.run_job(self.spec("nospawn"))  # spawn_failed
            self.clear_halt()
            self.io.spawn_hook = None
            self.io.scenarios["nomanifest"] = {"verify_s": 3.0, "manifest": False}
            self.sup.run_job(self.spec("nomanifest"))  # runner_gone_no_manifest
            self.clear_halt()
            with self.sup.lease():
                self.sup.register(self.sup.prepare(self.spec("unspawned")))
            self.supervisor().recover()  # no_spawn_intent
            with patch.object(Ledger, "start_job", side_effect=OSError("disk full")), self.assertRaises(OSError):
                self.sup.register(self.sup.prepare(self.spec("unbooked")))
            self.supervisor().recover()  # never_booked
            self.io.scenarios["orphan"] = {"remove": False}
            self.io.fake.set_fail(rm=True)
            self.sup.run_job(self.spec("orphan", timeout=60))  # held/orphan
            self.clear_halt()
            self.supervisor().recover()  # owned/after-hold, then held again
            self.clear_halt()
            self.io.fake.set_fail(rm=False)
            self.supervisor().recover()  # ... absent/after-hold and its end
        jobs = self.snapshot()["jobs"]
        return seen, {key: jobs.get(rec["job_id"]) for key, rec in seen.items()}

    def test_every_record_the_writers_write_is_valid(self):
        seen, bookings = self._collect()
        expected = {"registered", "spawning", "spawned", "named", "owned", "absent", "held/orphan",
                    "owned/after-hold", "absent/after-hold", "success/absent", "failed/absent", "success/named",
                    "spawn_failed", "runner_gone_no_manifest", "no_spawn_intent", "never_booked"}
        self.assertEqual(expected - set(seen), set())
        for key, rec in seen.items():
            checked = self._validate(rec, rec["job_id"], bookings[key])
            self.assertIsInstance(checked, cpu_budget.ValidRecord, (key, getattr(checked, "why", None)))
            self.assertIs(checked.rec, rec)

    def test_each_rule_refuses_its_defect(self):
        seen, bookings = self._collect()
        def put(*path_and_value):
            *path, value = path_and_value

            def apply(rec):
                target = rec
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
            return apply

        def drop(*path):
            def apply(rec):
                target = rec
                for key in path[:-1]:
                    target = target[key]
                del target[path[-1]]
            return apply

        def both(*steps):
            def apply(rec):
                for step in steps:
                    step(rec)
            return apply

        r, e = "record", "end"
        cases = [  # (the valid record it starts from, the damage, the rule's message, the defect's part)
            ("owned", put("schema", "other"), "is not the spire-learn-run-search-job-v1 record", r),
            ("owned", put("job_id", "lane-a.other.a1"), "is not the spire-learn-run-search-job-v1 record", r),
            ("owned", drop("held_kind"), "the record lacks held_kind", r),
            ("owned", put("extra", 1), "unknown fields extra", r),
            ("owned", put("label", "other"), "its lane, label and attempt", r),
            ("owned", put("attempt", 1.0), "its lane, label and attempt", r),
            ("owned", put("kind", "bogus"), "unknown job kind", r),
            ("owned", put("kind", ["rollout-chunk"]), "unknown job kind", r),
            ("owned", put("scope", "bogus"), "unknown scope", r),
            ("owned", put("cpus", "8"), "cpus is not a positive finite number", r),
            ("owned", put("cpus", 0), "cpus is not a positive finite number", r),
            ("owned", put("cpus", 10 ** 400), "cpus is not a positive finite number", r),
            ("owned", put("timeout_s", NAN), "timeout_s is not a positive finite number", r),
            ("owned", put("bound_cpu_s", 1.0), "bound_cpu_s is not cpus x (timeout_s + 300)", r),
            ("owned", put("bound_cpu_s", "7200"), "bound_cpu_s is not cpus x (timeout_s + 300)", r),
            ("owned", put("header", []), "header is not an object", r),
            ("owned", put("job_dir", "/elsewhere"), "job_dir is not this job's directory", r),
            ("owned", put("entry_output", None), "entry_output is not this job kind's output path", r),
            ("owned", put("memory", "512g"), "memory is not this job kind's limit", r),
            ("owned", put("runner_argv", []), "runner_argv is not a list of strings", r),
            ("owned", put("runner_argv", ["python3.12", 1]), "runner_argv is not a list of strings", r),
            ("owned", put("expected_failure", "x"), "expected_failure is not null or", r),
            ("owned", put("revision", []), "revision is not an object", r),
            ("owned", put("registered_t", -1.0), "registered_t is not a finite nonnegative number", r),
            ("owned", put("monitor", "someone"), "monitor is not a monitor token", r),
            ("owned", put("monitor", None), "monitor is not a monitor token", r),
            ("owned", put("claims", [1]), "claims is not a list of {t, from, to}", r),
            ("owned", put("poll_failed", "no"), "manifest_overdue and poll_failed must be booleans", r),
            ("owned", put("polls", [["nan", 1.0]]), "polls is not a list of [time, CPU-s] pairs", r),
            ("owned", put("polls", [[1.0, NAN]]), "polls is not a list of [time, CPU-s] pairs", r),
            ("owned", put("polls", [[1.0]]), "polls is not a list of [time, CPU-s] pairs", r),
            ("owned", put("events", [1]), "events is not a list of {t, event: kill|rm, returncode}", r),
            ("owned", put("events", [{"t": "nan", "event": "kill", "returncode": 0}]), "events is not a list", r),
            ("owned", put("events", [{"t": NAN, "event": "kill", "returncode": 0}]), "events is not a list", r),
            ("owned", put("events", [{"t": 1.0, "event": "kill", "returncode": "0"}]), "events is not a list", r),
            ("owned", put("events", [{"t": 1.0, "event": "kill", "returncode": True}]), "events is not a list", r),
            ("owned", put("events", [{"t": 1.0, "event": "stop", "returncode": 0}]), "events is not a list", r),
            ("owned", put("events", [{"t": 1.0, "event": "rm", "returncode": 0, "x": 1}]), "events is not a list", r),
            ("owned", put("expect", "batch_seq", float("inf")), "expect.batch_seq and expect.round", r),
            ("owned", put("expect", "batch_seq", "3"), "expect.batch_seq and expect.round", r),
            ("owned", put("expect", "round", -1), "expect.batch_seq and expect.round", r),
            ("owned", put("expect", "round", 2.0), "expect.batch_seq and expect.round", r),
            ("owned", put("expect", "parent_sha256", "abc"), "expect.parent_sha256 and expect.config_sha256", r),
            ("owned", put("expect", "config_sha256", 5), "expect.parent_sha256 and expect.config_sha256", r),
            ("owned", drop("expect", "round"), "expect is not the normalized expectation", r),
            ("owned", put("expect", "extra", 1), "expect is not the normalized expectation", r),
            ("owned", put("expect", "scope", "bogus"), "expect is not the normalized expectation", r),
            ("owned", put("expect", []), "expect is not the normalized expectation", r),
            ("owned", put("phase", "bogus"), "unknown phase 'bogus'", r),
            ("owned", put("phase", ["owned"]), "unknown phase", r),
            ("owned", put("phase", "ended"), "phase 'ended' without an end block", e),
            ("owned", put("end", {"status": "failed"}), "an end block with phase 'owned' is not terminal", e),
            ("held/orphan", put("held_kind", None), "a held record needs a known held_kind", r),
            ("held/orphan", put("held_kind", "bogus"), "a held record needs a known held_kind", r),
            ("held/orphan", put("held_phase", "named"), "held_kind orphan does not go with held_phase 'named'", r),
            ("held/orphan", put("held_reason", " "), "a held record needs its held_reason", r),
            ("held/orphan", put("container", None), "phase held does not go with the evidence present", r),
            ("owned", put("held_kind", "bogus"), "are not those of an earlier hold", r),
            ("owned/after-hold", put("held_phase", "spawned"), "are not those of an earlier hold", r),
            ("owned", put("held_reason", "x"), "held_phase or held_reason without a held_kind", r),
            ("registered", put("spawn_intent", {"t": 1.0, "nonce": "0" * 32}), "phase registered does not go with", r),
            ("spawning", put("spawn_intent", None), "phase spawning does not go with", r),
            ("owned", put("container", None), "phase owned does not go with", r),
            ("owned", put("absence_t", 5.0), "phase owned does not go with", r),
            ("absent", put("deadline_t", None), "phase absent does not go with", r),
            ("spawning", put("spawn_intent", "t", "nan"), "spawn_intent.t is not a finite nonnegative number", r),
            ("spawning", put("spawn_intent", "pid", 1), "spawn_intent is not {t, nonce}", r),
            ("spawning", put("spawn_intent", [1.0, "x"]), "spawn_intent is not {t, nonce}", r),
            ("spawning", put("spawn_intent", "nonce", "x"), "spawn_intent.nonce is not a nonce", r),
            ("spawned", drop("runner", "exit_file"), "runner is not {pid, start_time", r),
            ("spawned", put("runner", "pid", "40001"), "runner.pid is not a positive integer", r),
            ("spawned", put("runner", "pid", True), "runner.pid is not a positive integer", r),
            ("spawned", put("runner", "start_time", 5), "runner.start_time is not null or text", r),
            ("spawned", put("runner", "spawned_t", float("inf")), "runner.spawned_t is not a finite", r),
            ("spawned", put("runner", "log", ""), "runner.log and runner.exit_file are not this job's paths", r),
            ("spawned", put("runner", "exit_file", "/tmp/elsewhere.exit"), "are not this job's paths", r),
            ("spawned", lambda rec: rec["runner"].update(exit_file=rec["runner"]["exit_file"] + "\x00"),
             "are not this job's paths", r),
            ("spawned", lambda rec: rec["runner"].update(log=rec["runner"]["log"].replace(".log", ".exit")),
             "are not this job's paths", r),
            ("spawned", put("runner", "nonce", "f" * 32), "runner.nonce is not the spawn_intent's nonce", r),
            ("spawned", put("deadline_t", "nan"), "deadline_t is not a finite nonnegative number", r),
            ("named", put("manifest", "extra", 1), "manifest is not {container_name", r),
            ("named", put("manifest", "container_name", "other"), "manifest.container_name is not", r),
            ("named", put("manifest", "started_t", "nan"), "manifest.started_t and manifest.read_t", r),
            ("named", put("manifest", "sha256", "abc"), "manifest.sha256 is not a SHA-256", r),
            ("owned", drop("container", "created_t"), "container is not {id, resolved_t", r),
            ("owned", put("container", "extra", 1), "container is not {id, resolved_t", r),
            ("owned", put("container", "id", "abc"), "container.id is not a container ID", r),
            ("owned", put("container", "created_t", NAN), "container.resolved_t and container.created_t", r),
            ("owned", put("container", "adopted_by_bind", 5), "container.adopted_by_bind is not text", r),
            ("absent", put("absence_t", "nan"), "absence_t is not a finite nonnegative number", r),
            ("success/absent", put("end", [1]), "its end block is not an object", e),
            ("success/absent", put("end", "status", "running"), "end status 'running' is not terminal", e),
            ("success/absent", put("end", "status", ["success"]), "is not terminal", e),
            ("success/absent", drop("end", "c11"), "its end block omits c11", e),
            ("success/absent", drop("end", "charge_cpu_s"), "its end block omits charge_cpu_s", e),
            ("success/absent", drop("end", "verified_peak_cpu_s"), "its end block omits verified_peak_cpu_s", e),
            ("success/absent", put("end", "extra", 1), "its end block has unknown fields extra", e),
            ("success/absent", put("end", "t", NAN), "its end block has no usable time", e),
            ("failed/absent", put("end", "runner_success", "no"), "runner_success is not a boolean", e),
            ("success/absent", put("end", "charged_cpu_s", "nan"), "no usable charged_cpu_s", e),
            ("success/absent", put("end", "charged_cpu_s", NAN), "no usable charged_cpu_s", e),
            ("success/absent", put("end", "charged_cpu_s", 10 ** 400), "no usable charged_cpu_s", e),
            ("success/absent", put("end", "charge_cpu_s", "nan"), "no usable charge_cpu_s", e),
            ("success/absent", put("end", "charge_cpu_s", -1.0), "no usable charge_cpu_s", e),
            ("success/absent", put("end", "digests", {"run/summary.json": "abc"}), "digests are not SHA-256", e),
            ("success/absent", put("end", "digest_errors", [1]), "digest_errors is not a list of text", e),
            ("no_spawn_intent", both(drop("end", "c11"), drop("end", "process_exit"), drop("end", "why"),
                                     drop("end", "no_launch"), put("end", "status", "never_booked")),
             "a never_booked end block on a booked job", e),
            ("never_booked", both(put("end", "charge_cpu_s", 1.0), put("end", "charged_cpu_s", 1.0)),
             "a never_booked end block with a charge", e),
            ("success/absent", put("end", "c11", "none"), "no usable C11 decision", e),
            ("success/absent", put("end", "c11", "extra", 1), "no usable C11 decision", e),
            ("success/absent", put("end", "c11", "t", NAN), "C11 decision has no finite time", e),
            ("success/absent", put("end", "c11", "t", "nan"), "C11 decision has no finite time", e),
            ("success/absent", put("end", "c11", "trip", ""), "C11 trip is not null or a reason", e),
            ("success/absent", put("end", "c11", "trip", False), "C11 trip is not null or a reason", e),
            ("success/absent", put("end", "process_exit", "0"), "process_exit is not null or an integer", e),
            ("no_spawn_intent", put("end", "no_launch", "none"), "its end block lacks the no-launch proof", e),
            ("no_spawn_intent", put("end", "no_launch", {"kind": "trust me"}), "lacks the no-launch proof", e),
            ("no_spawn_intent", put("end", "no_launch", "error", "x"), "exactly the fields of its kind", e),
            ("spawn_failed", put("end", "no_launch", "error", " "), "its no-launch proof lacks the spawn error", e),
            ("spawn_failed", put("end", "no_launch", {"kind": "no_spawn_intent"}), "phase ended does not go with", e),
            ("spawn_failed", put("end", "no_launch", {"kind": "runner_gone_no_manifest"}),
             "phase ended does not go with", e),
            ("no_spawn_intent", both(put("end", "charge_cpu_s", 1.0), put("end", "charged_cpu_s", 1.0)),
             "a not_launched end block with a charge", e),
            ("no_spawn_intent", put("end", "charge_cpu_s", None), "a not_launched end block with a charge", e),
            ("no_spawn_intent", put("end", "why", ""), "its no-launch end block is incomplete", e),
            ("no_spawn_intent", put("end", "runner_success", True), "its no-launch end block is incomplete", e),
            ("success/absent", put("end", "absence_t", "nan"), "its end block lacks the absence proof", e),
            ("success/absent", put("end", "absence_t", None), "its end block lacks the absence proof", e),
            ("success/absent", put("end", "verified_peak_cpu_s", "nan"), "no usable verified_peak_cpu_s", e),
            ("success/absent", put("end", "charge_start_t", "nan"), "no usable charge_start_t", e),
            ("success/absent", put("end", "charge_end_t", None), "no usable charge_end_t", e),
            ("success/absent", put("end", "output_ok", 1), "its end block's flags are not booleans", e),
            ("success/absent", put("end", "id_confirmed", False), "id_confirmed is not its container's", e),
            ("success/named", put("end", "id_confirmed", True), "id_confirmed is not its container's", e),
            ("success/absent", put("end", "status", "failed"), "does not follow from runner_success", e),
            ("failed/absent", put("end", "status", "success"), "does not follow from runner_success", e),
            ("success/absent", put("end", "charged_cpu_s", 0.0), "its end block's charge fields disagree", e),
            ("success/absent", put("end", "charge_cpu_s", None), "its end block's charge fields disagree", e),
            ("success/absent", put("spawn_intent", None), "phase ended does not go with", e),
            ("success/absent", put("manifest", None), "phase ended does not go with", e),
        ]
        for index, (base, damage, message, part) in enumerate(cases):
            with self.subTest(index=index, base=base, message=message):
                rec = json.loads(json.dumps(seen[base]))
                damage(rec)
                rec = json.loads(json.dumps(rec))  # as it would be read back from disk
                checked = self._validate(rec, seen[base]["job_id"], bookings[base])
                self.assertIsInstance(checked, cpu_budget.RecordDefect)
                self.assertIn(message, checked.why)
                self.assertEqual(checked.part, part)

    def test_rules_about_the_whole_record_and_its_booking(self):
        seen, bookings = self._collect()
        rec, booking = seen["owned"], bookings["owned"]
        jid = rec["job_id"]
        for value in ([], "text", 5, None, True):
            checked = self._validate(value, jid, booking)
            self.assertIn("the record is not a JSON object", checked.why)
        checked = self._validate({**rec, "job_id": "garbage"}, "garbage", None)
        self.assertIn("its name is not a job ID", checked.why)
        for key, value in (("cpus", 4.0), ("timeout_s", 1.0), ("bound_cpu_s", 1.0), ("lane", "lane-b")):
            checked = self._validate(rec, jid, {**booking, key: value})
            self.assertIn("its record does not match its booking", checked.why, key)
        # Without a booking the record's own identity is still checked, and an in-progress record is valid.
        self.assertIsInstance(self._validate(rec, jid, None), cpu_budget.ValidRecord)
        # What the writers can emit in the nested fields is valid: a signal's negative return code, and a full
        # normalized expectation.
        sha = "a" * 64
        full = {**rec, "events": [{"t": 1.0, "event": "kill", "returncode": -9},
                                  {"t": 1.0, "event": "rm", "returncode": 1}],
                "expect": {**rec["expect"], "parent_sha256": sha, "config_sha256": sha, "batch_seq": 3, "round": 0}}
        self.assertIsInstance(self._validate(full, jid, booking),
                              cpu_budget.ValidRecord)
        # The runner paths are checked against the logs directory of the supervisor that reads the record.
        elsewhere = self.state / "elsewhere/state/logs"
        self.assertIn("are not this job's paths",
                      cpu_budget.validate_job_record(seen["spawned"], seen["spawned"]["job_id"], bookings["spawned"],
                                                     logs_dir=elsewhere).why)
        # A header without a root makes the job directory underivable: a defect, never an exception.
        checked = self._validate({**rec, "header": {}}, jid, booking)
        self.assertIsInstance(checked, cpu_budget.RecordDefect)
        # The explicit null charge (no start time) is complete only with the bound, or a larger verified peak.
        done, bound = json.loads(json.dumps(seen["success/absent"])), seen["success/absent"]["bound_cpu_s"]
        done["end"].update(charge_cpu_s=None, verified_peak_cpu_s=None, charged_cpu_s=bound)
        self.assertIsInstance(self._validate(done, done["job_id"], bookings["success/absent"]),
                              cpu_budget.ValidRecord)
        done["end"].update(verified_peak_cpu_s=bound + 5.0)
        self.assertIn("charge fields disagree",
                      self._validate(done, done["job_id"], bookings["success/absent"]).why)
        done["end"].update(charged_cpu_s=bound + 5.0)
        self.assertIsInstance(self._validate(done, done["job_id"], bookings["success/absent"]),
                              cpu_budget.ValidRecord)


class HaltAfterClearTests(SupervisorCase):
    """Task 2-H2: a failure that recurs in the same supervisor after an explicit ``clear-halt`` writes HALT again.
    The supervisor skips a reason it already published only while HALT still exists."""

    def test_a_repeated_guarded_failure_after_a_clear_writes_halt_again(self):
        self.admit("lane-a", 24)
        sup = self.supervisor()
        with patch.object(Supervisor, "_check_unowned", side_effect=RuntimeError("injected scan failure")):
            first = sup.recover()
            self.assertEqual(first["exit"], cpu_budget.EXIT_HALTED, first)
            self.assertTrue(self.halted())
            self.clear_halt("the controller cleared it")
            self.assertFalse(self.halted())
            again = sup.recover()  # the same supervisor, the same guarded failure
        self.assertEqual(again["exit"], cpu_budget.EXIT_HALTED, again)
        self.assertIn("injected scan failure", again["stop"])
        self.assertTrue(self.halted())
        self.assertIn("the ownership scan of runtime containers: recovery stopped on RuntimeError: injected scan "
                      "failure", json.loads((self.state / "HALT").read_text())["reason"])
        self.assertEqual(sum("injected scan failure" in r for r in self.halt_reasons()), 2)
        result = sup.run_job(self.spec("c-000"))  # a later launch is refused
        self.assertEqual(result["exit"], cpu_budget.EXIT_REFUSED, result)
        self.assertEqual(self.io.spawned, [])

    def test_a_repeated_lane_trip_after_a_clear_writes_halt_again(self):
        lane = "a1-r70"
        self.admit(lane, 24)
        self.admit("lane-b", 24)
        self.io.scenarios[f"{lane}.c-000.a1"] = {"outputs": {"run/summary.json": summary(400, 328)},
                                                 "run_s": 100.0, "cpu_rate": 8.0}

        def die():
            raise Crash()

        self.io.after(50, die)
        with self.assertRaises(Crash):
            self.sup.run_lane(lane, [self.spec("c-000", lane=lane), self.spec("c-001", lane=lane)],
                              stop_censored_at=328)
        sup = self.supervisor()
        out = sup.recover()
        self.assertEqual(out["exit"], cpu_budget.EXIT_LIMIT_TRIP, out)
        trip = json.loads((self.state / "HALT").read_text())["reason"]
        self.assertIn("328 censored runs", trip)
        self.clear_halt("the controller cleared it")
        result = sup.run_lane(lane, [self.spec("c-001", lane=lane)])  # the same supervisor, the same C11 trip
        self.assertEqual((result["exit"], result["stop"]), (cpu_budget.EXIT_LIMIT_TRIP, trip), result)
        self.assertTrue(self.halted())
        self.assertEqual(json.loads((self.state / "HALT").read_text())["reason"], trip)
        self.assertEqual(self.halt_reasons().count(trip), 2)
        other = sup.run_job(self.spec("c-000", lane="lane-b"))  # a later launch in another lane is refused
        self.assertEqual(other["exit"], cpu_budget.EXIT_REFUSED, other)
        self.assertEqual([s["job"] for s in self.io.spawned], [f"{lane}.c-000.a1"])


if __name__ == "__main__":
    unittest.main()
