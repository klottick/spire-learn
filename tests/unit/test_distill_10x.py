"""DISTILL-10X M1: the host controller (``scripts/neural/distill_10x.py``) and its evidence contracts.

Every test works in temporary roots under ``~/scratch/spire-learn/tmp``: a gated root (the ledger header's root, clean
at ``G_1`` through ``run_search_steps._TEST_IO``, or a real temporary git checkout for the clean-shell runbook test), a
separate controller root (``epoch_import._ROOT``) and the supervisor state (``native_registry._TEST_STATE_DIR``) with
a real ledger raised to 800 core-h. Host job records and their outputs are written as the supervisor writes them, and
the printed ledger commands run through ``cpu_budget.main``. No container runs. Stdlib only.
"""

from __future__ import annotations

import contextlib
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.neural import cpu_budget as cb
from scripts.neural import distill_10x as dx
from scripts.neural import full_run_entry as full
from scripts.neural import gated_tests_entry
from scripts.neural import native_registry as nr
from scripts.neural import pg_long as pl
from scripts.neural import recipe_eval_entry
from scripts.neural import run_search_steps as rss
from scripts.neural import runtime_container as rc
from scripts.neural import standard_results
from spire_learn.neural import censor
from spire_learn.neural import epoch_import as ei
from spire_learn.neural import rollout_batch as rb
from spire_learn.neural import run_cases
from tests.unit import test_run_cases as cases_tests

REPO = Path(__file__).resolve().parents[2]
TMP = Path.home() / "scratch" / "spire-learn" / "tmp"
G_1 = "a1" * 20
POLICY28 = "605f53668a6e66aef9911d0fc7bc834e5984882d0c7255e93a9c900a2971e4bf"
S1CK = "b67d1cd76baf96cb2a1c5c448e4c9a8295c336f4e3b53d4dca96ec632bdb45da"
S1_SUMMARY = "d83917db5633260fa7cbfbc1301c0e9e5964334664ccbbc77f24cc7561aafa0e"
CHARGE = 36.0  # CPU-s per synthetic job (0.01 core-h)
# Scaled RS-129 quotas (spec "What is left to the builder": scaled quotas through patching): 12 cases, every stratum.
SMALL_QUOTAS = (("boss", 2, "bronze_automaton", 1), ("boss", 2, "champ", 1), ("boss", 2, "collector", 1),
                ("elite", 2, None, 2), ("elite", 1, None, 3), ("boss", 1, None, 4))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def smoke_fights(index: int) -> list[dict]:
    return [{"kind": "elite", "act": 1}, {"kind": "boss", "act": 1}, {"kind": "elite", "act": 2}]


def flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def runs_of(job: dict) -> tuple[int, int]:
    first, count = flag(job["args"], "--runs").split(":")
    return int(first), int(count)


class GitStub:
    """``run_search_steps.gated_state`` of the gated root: clean at ``G_1`` unless a test says otherwise."""

    def __init__(self):
        self.head, self.dirty = G_1, []

    def git_state(self, root: str) -> dict:
        if not Path(root).is_dir():
            raise rss.StepsError(f"cannot read the gated checkout {root}'s revision (no such directory)")
        return {"head": self.head, "dirty": list(self.dirty)}


class Env:
    """A gated root, a controller root and the supervisor state with a real ledger (cap raised 700 -> 750 -> 800)."""

    def __init__(self):
        TMP.mkdir(parents=True, exist_ok=True)
        self.stack = contextlib.ExitStack()
        directory = tempfile.TemporaryDirectory(dir=TMP, prefix="distill-10x-")
        self.stack.callback(directory.cleanup)
        base = Path(directory.name).resolve()
        self.base = base
        self.root, self.controller, self.state = base / "gated", base / "controller", base / "state"
        for path in (self.root, self.controller, self.state):
            path.mkdir()
        self.git = GitStub()
        self.stack.enter_context(patch.object(rss, "_TEST_IO", self.git))
        self.stack.enter_context(patch.object(nr, "_TEST_STATE_DIR", self.state))
        self.stack.enter_context(patch.object(ei, "_ROOT", self.controller))
        self.stack.enter_context(patch.object(ei, "_TEST_ROOT", None))
        self.stack.enter_context(patch.object(ei, "_HOST_ROOT", None))
        self.stack.enter_context(patch.dict(os.environ))
        os.environ.pop(ei.RUNNER_OUTPUT_ENV, None)
        self.header = {"root": str(self.root), "profile": str(self.root / "configs/neural/gym-1.2.9/runtime.json"),
                       "authority": "distill-10x unit test"}
        with self.ledger() as ledger:
            ledger.init(**self.header)
            ledger.set_stage_b_routed("test")
            ledger.set_cap(750.0, "test: the first raise")
            ledger.set_cap(800.0, "test: DISTILL-10X Q1")
        teachers = self.root / rss.TEACHERS
        teachers.parent.mkdir(parents=True)
        shutil.copyfile(REPO / rss.TEACHERS, teachers)
        self.plan = rss.Plan(root=self.root, state_dir=self.state, g_run=G_1)

    def close(self):
        self.stack.close()

    def ledger(self):
        return cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=700.0)

    # -- the controller and the printed commands ---------------------------------------------------------------

    def call(self, *argv) -> tuple[int, dict | None, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = dx.main(["--state-dir", str(self.state), "--g-run", G_1, *argv])
        text = out.getvalue()
        return code, (json.loads(text) if text.strip() else None), err.getvalue()

    def budget(self, command: list[str]) -> None:
        """A printed ``cpu_budget.py`` command, run against the real ledger."""
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            code = cb.main(command[2:])
        if code != 0:
            raise AssertionError(f"{shlex.join(command)} exited {code}: {err.getvalue()}")

    @contextlib.contextmanager
    def facts(self):
        with rss.bind_root(self.root):
            yield pl.Facts(self.plan)

    def build(self, lane: str):
        with self.facts() as facts:
            return dx.build_lane(self.plan, facts, lane, facts.lanes())

    # -- host job records, as the supervisor writes them ---------------------------------------------------------

    def output_for(self, job: dict, *, fights=smoke_fights, edit=None):
        """The job's output: a recording chunk (rollout-chunk), an ``eval`` directory, or none (a gated selector)."""
        if job["kind"] == "recipe-eval":
            return lambda output: (output.mkdir(), (output / "summary.json").write_text("{}"))
        if job["kind"] != "rollout-chunk":
            return None
        first, count = runs_of(job)
        round_index = int(flag(job["args"], "--round"))

        def build(output: Path) -> None:
            cases_tests.write_chunk(output.parent, output.name, first=first, count=count, round_index=round_index,
                                    fights=fights, sample=True, policy=POLICY28, student=S1_SUMMARY, checkpoint=S1CK)
            path = output / "summary.json"
            summary = json.loads(path.read_text())
            summary["provenance"].update(
                rules_epoch="gym-1.2.9", combat_player="student",
                learner={"revision": G_1, "dirty": False, "dirty_paths": [], "source": "runner"},
                stage2={"policy_summary_sha256": POLICY28, "round": round_index, "sample": True},
                run_seeds=[full.stage2_train_seed("ironclad", round_index, i) for i in range(first, first + count)])
            if edit is not None:
                edit(summary)
            path.write_text(json.dumps(summary))
        return build

    def trivial_output(self, job: dict):
        if job["kind"] == "gated-selector":
            return None
        return lambda output: (output.mkdir(), (output / "summary.json").write_text("{}"))

    def record(self, lane: str, job: dict, *, build="real", status: str = "success", timed_out: bool = False,
               revision: str = G_1, charge: float = CHARGE, wall: float = 90.0, attempt: int = 1,
               args: list[str] | None = None, write: bool = True, label: str | None = None,
               trip: str | None = None) -> dict:
        """Book, "run" and reconcile one job of ``lane`` as the supervisor would: its record renders ``args`` (default
        the job's), its output is written by ``build`` before the supervisor digests it."""
        label = job["label"] if label is None else label
        jid = cb.job_id(lane, label, attempt)
        kind, cpus, timeout = job["kind"], float(job["cpus"]), float(job["timeout"])
        entry_args = list(job["args"] if args is None else args)
        if build == "real":
            build = self.output_for(job)
        runner_argv = cb.render_argv(self.header, kind, lane, jid, cpus, timeout, job["entry"], {}, entry_args)
        job_dir = cb.job_directory(self.header, kind, lane, jid)
        output = cb.entry_output_path(self.header, kind, lane, jid)
        job_dir.mkdir(parents=True)
        if build is not None:
            build(output)
        final = json.dumps({"exit_status": 124 if timed_out else (0 if status == "success" else 1),
                            "container_removed": True, **({"timed_out": True} if timed_out else {})}).encode()
        (job_dir / "manifest-final.json").write_bytes(final)
        digests, errors = cb.Supervisor._digest_outputs(None, {"entry_output": None if output is None else str(output),
                                                              "job_dir": str(job_dir)})
        assert errors == [], errors
        learner = {"head": revision, "dirty": []}
        logs = self.state / cb.LOGS_SUBDIR
        nonce = "1" * 32
        ok = status == "success"
        record = {
            "schema": cb.JOB_SCHEMA, "job_id": jid, "lane": lane, "label": label, "attempt": attempt,
            "kind": kind, "scope": job["scope"], "entry": job["entry"], "env": {}, "entry_args": entry_args,
            "entry_argv": runner_argv[runner_argv.index("--") + 1:], "runner_argv": runner_argv,
            "job_dir": str(job_dir), "entry_output": None if output is None else str(output), "cpus": cpus,
            "timeout_s": timeout, "memory": cb.KINDS[kind].memory, "bound_cpu_s": cb.job_bound(cpus, timeout),
            "expect": cb.normalize_expect(job.get("expect") or {}, job["scope"]), "revision": dict(learner),
            "header": dict(self.header), "expected_failure": None, "registered_t": 100.0, "monitor": "2" * 32,
            "claims": [], "phase": "ended", "spawn_intent": {"t": 101.0, "nonce": nonce},
            "runner": {"pid": 4242, "start_time": "boot:1", "spawned_t": 101.5, "log": str(logs / f"{jid}.log"),
                       "exit_file": str(logs / f"{jid}.exit"), "nonce": nonce},
            "manifest": {"container_name": cb.RUNTIME_PREFIX + "3" * 20, "started_t": 102.0, "sha256": "4" * 64,
                         "learner": dict(learner), "read_t": 103.0},
            "manifest_overdue": False, "deadline_t": 102.0 + timeout + 1000.0,
            "container": {"id": "5" * 64, "resolved_t": 103.5, "created_t": 102.0},
            "polls": [[110.0, 4.0]], "poll_failed": False, "absence_t": 200.0 + wall, "events": [],
            "held_kind": None, "held_reason": None, "held_phase": None,
            "end": {"t": 201.0 + wall, "status": status, "runner_success": ok, "output_ok": ok,
                    "process_exit": 0 if ok else 1, "manifest_final_sha256": sha(final),
                    "final_exit_status": 124 if timed_out else (0 if ok else 1), "manifest_post_present": False,
                    "revision": dict(learner), "learner_start": dict(learner), "learner_end": dict(learner),
                    "learner_changed": False, "learner_clean": True, "container_removed": True,
                    "removal_proven": True, "absence_t": 200.0 + wall, "charge_start_t": 102.0,
                    "charge_end_t": 102.0 + wall, "id_confirmed": True, "charge_cpu_s": charge,
                    "verified_peak_cpu_s": 4.0, "charged_cpu_s": charge, "digests": digests, "digest_errors": [],
                    "c11": {"t": 201.0 + wall, "trip": trip}}}
        checked = cb.validate_job_record(record, jid, None, logs_dir=logs)
        assert isinstance(checked, cb.ValidRecord), checked
        if write:
            self.write_record(record)
        with self.ledger() as ledger:
            ledger.start_job(lane, jid, cpus, timeout)
            ledger.end_job(lane, jid, charge, status)
        return record

    def write_record(self, record: dict) -> None:
        path = self.state / cb.JOBS_SUBDIR / f"{record['job_id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")

    # -- lanes ---------------------------------------------------------------------------------------------------

    def play(self, lane: str, *, close: bool = True, real: bool = True, record=None, limits=None) -> dict:
        """A lane as its three commands leave it: the stored spec (as ``spec`` writes it), the admitted lane (with
        the spec's C11 limits, or ``limits``), every scheduled job recorded (``record(job)``, when given, records it
        instead) and the lane closed."""
        spec, reservation, _ = self.build(lane)
        path = dx.spec_path(self.plan, lane)
        if not path.exists():
            dx.write_spec(path, spec)
        stop, abandon = limits or (spec.get("stop_censored_at"), spec.get("abandon_cpu_s_per_run"))
        with self.ledger() as ledger:
            ledger.admit_lane(lane, reservation, stop_censored_at=stop, abandon_cpu_s_per_run=abandon)
        for job in spec["jobs"]:
            if record is not None:
                record(job)
            else:
                self.record(lane, job, build="real" if real else self.trivial_output(job))
        if close:
            with self.ledger() as ledger:
                ledger.close_lane(lane)
        return spec

    def play_predecessor(self, *, close: bool = True) -> None:
        """pl-r29 as played: 64 rollout chunks, 44,503.33 CPU-s reconciled, slowest charged wall 103.01 s."""
        jobs = [rss.job(rss.chunk_label(i), "rollout-chunk", 8, 600, "full_run_entry.py",
                        ["--runs", f"{i * 256}:256", "--output", f"{cb.JOB_DIR_TOKEN}/run"]) for i in range(64)]
        with self.ledger() as ledger:
            ledger.admit_lane("pl-r29", 18.404955, stop_censored_at=328)
        for i, job in enumerate(jobs):
            self.record("pl-r29", job, build=self.trivial_output(job), charge=44503.32579156567 / 64,
                        wall=103.01 if i == 12 else 80.0)
        if close:
            with self.ledger() as ledger:
                ledger.close_lane("pl-r29")

    def run_printed(self, out: dict, *, real: bool = False, admit: bool = True, close: bool = True) -> None:
        """A ``spec`` step's three commands: admit and close-lane through ``cpu_budget.main``; the ``lane`` command
        is the supervisor, whose records ``record`` writes."""
        admit_lane, lane, close_lane = out["commands"]
        if admit:
            self.budget(admit_lane)
        spec = json.loads(Path(flag(lane, "--spec")).read_text())
        for job in spec["jobs"]:
            self.record(spec["lane"], job, build="real" if real else self.trivial_output(job))
        if close:
            self.budget(close_lane)


@contextlib.contextmanager
def prerequisites_met():
    """The lane prerequisites stand met (the panel contract and the H handoff are tested on their own)."""
    with patch.object(dx, "panel_contract", lambda facts, manifest, smoke: {"panel": "checked"}), \
            patch.object(dx, "collection_handoff", lambda plan, facts: None):
        yield


def walk(case: unittest.TestCase, env: Env, until: str | None = None) -> dict:
    """R1 onwards: every lane's ``spec`` and its printed commands, in lane order, up to ``until`` (not included)."""
    env.play_predecessor()
    outs = {}
    with prerequisites_met():
        for lane in dx.LANE_ORDER:
            if lane == until:
                break
            code, out, err = env.call("spec", lane)
            case.assertEqual(code, dx.EXIT_OK, err)
            outs[lane] = out
            env.run_printed(out)
    return outs


class _Case(unittest.TestCase):
    @contextlib.contextmanager
    def env(self):
        env = Env()
        try:
            yield env
        finally:
            env.close()


# -- generated commands ----------------------------------------------------------------------------------------------

class GeneratedCommandTests(_Case):
    def test_generated_commands_parse(self):
        with self.env() as env:
            outs = walk(self, env)
            self.assertEqual(list(outs), list(dx.LANE_ORDER))
            selectors, kinds = [], set()
            for lane, out in outs.items():
                spec = out["lane_spec"]
                self.assertNotIn("spare", spec)
                self.assertEqual(json.loads(Path(out["spec_file"]).read_text()), spec)
                commands = out["commands"]
                self.assertEqual([command[2] for command in commands], ["admit-lane", "lane", "close-lane"])
                for command, shell in zip(commands, out["shell"]):
                    self.assertEqual(command[:2], ["python3.12", str(env.root / "scripts/neural/cpu_budget.py")])
                    self.assertEqual(shlex.split(shell), command)
                    self.assertNotIn("--gpu", command)
                    args = cb._build_parser().parse_args(command[2:])
                    self.assertEqual((args.command, args.state_dir, args.cap), (command[2], str(env.state), 700.0))
                admit = cb._build_parser().parse_args(commands[0][2:])
                self.assertEqual((admit.name, admit.reservation), (lane, out["reservation_core_h"]))
                self.assertEqual((admit.stop_censored_at, admit.abandon_cpu_s_per_run), dx.C11.get(lane, (None, None)))
                self.assertEqual(cb._build_parser().parse_args(commands[1][2:]).spec, Path(out["spec_file"]))
                spans = []
                for job in spec["jobs"]:
                    with self.subTest(lane=lane, label=job["label"]):
                        self.assertNotIn("--gpu", job["args"])
                        prepared = cb.Prepared(cb.JobSpec.from_json(job, lane), env.header)
                        runner = rc.build_parser().parse_args(prepared.runner_argv[2:])
                        self.assertEqual(Path(runner.output), prepared.job_dir)
                        entry_args = runner.entry_args[1:] if runner.entry_args[:1] == ["--"] else runner.entry_args
                        kinds.add(job["kind"])
                        if job["kind"] == "gated-selector":
                            self.assertEqual(len(entry_args), 1)
                            self.assertIn(entry_args[0], gated_tests_entry.NATIVE_SUITES)
                            self.assertIn(f"{cb.NATIVE_INTEGRATION_ENV}=1", prepared.runner_argv)
                            selectors.append(entry_args[0])
                        elif job["kind"] == "rollout-chunk":
                            args = full.build_parser().parse_args(entry_args)
                            self.assertTrue(args.record_replay)
                            self.assertEqual((args.panel, args.round, args.seed),
                                             ("stage2-train", 34 if lane == "dx-col" else 36, rss.ROLLOUT_SEED))
                            self.assertEqual(args.combat_player, ("student", str(env.plan.s1)))
                            self.assertTrue(args.noncombat_player.sample)
                            self.assertIn(",sample=on", flag(entry_args, "--noncombat-player"))
                            self.assertIsNone(args.search_player)
                            self.assertEqual(args.output, prepared.job_dir / "run")
                            spans.append(args.runs)
                        else:
                            self.assertEqual(job["kind"], "recipe-eval")
                            self.assertNotIn("--panel", entry_args)
                            args = recipe_eval_entry.build_parser().parse_args(entry_args)
                            self.assertEqual(args.manifest, dx.manifest_path(env.plan, smoke=lane == "dx-smoke-eval"))
                            self.assertIn(args.kinds, (("boss",), ("elite",)))
                            self.assertEqual(args.out, prepared.job_dir / "eval")
                            if args.student is not None:
                                # --student parses as the raw text (DISTILL-10X M2 Task 3): the rendered spelling.
                                self.assertEqual((args.student, args.teacher, args.seed),
                                                 (str(env.plan.s1), None, None))
                            else:
                                self.assertEqual((args.teacher, args.teachers, args.allow_uncalibrated, args.seed,
                                                  args.parallel),
                                                 (dx.TEACHER, env.root / rss.TEACHERS, True, 2026121402, 8))
                if lane in dx.RECORDING:
                    _, first, size, chunks = dx.RECORDING[lane]
                    cursor = first
                    for start, count in sorted(spans):
                        self.assertEqual(start, cursor)
                        cursor += count
                    self.assertEqual(cursor, first + size * chunks)
            self.assertEqual(selectors, ["--repin-129-gym", "--repin-129-censor"])
            self.assertEqual(kinds, {"gated-selector", "rollout-chunk", "recipe-eval"})

    def test_runbook_r1_from_a_clean_shell(self):
        text = (REPO / "docs/neural-distill-10x.md").read_text()
        section = text.split("## Shell setup", 1)[1]
        block = re.search(r"```bash\n(.*?)```", section, re.S).group(1)
        self.assertEqual(block, 'dx() {\n'
                                '  python3.12 "$HOME/repos/spire-learn-steps/scripts/neural/distill_10x.py" \\\n'
                                '    --state-dir "$HOME/scratch/spire-learn/run-search" \\\n'
                                '    --g-run "${G_1:?set G_1 to the merge SHA recorded at R0}" "$@"\n}\n')
        TMP.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TMP, prefix="distill-10x-r1-") as directory:
            base = Path(directory).resolve()
            home, gated = base / "home", base / "gated"
            (home / "repos").mkdir(parents=True)
            (home / "repos/spire-learn-steps").symlink_to(REPO)
            gated.mkdir()
            git = ["git", "-C", str(gated), "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "G_1"], check=True)
            head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True,
                                  text=True).stdout.strip()
            state = home / "scratch/spire-learn/run-search"
            state.mkdir(parents=True)
            with cb.Ledger.open(state / cb.LEDGER_NAME, cap_core_h=700.0) as ledger:
                ledger.init(profile=str(gated / "configs/neural/gym-1.2.9/runtime.json"), root=str(gated),
                            authority="R1 test")
                ledger.set_stage_b_routed("test")
                ledger.set_cap(750.0, "test")
                ledger.set_cap(800.0, "test")
            ledger_bytes = (state / cb.LEDGER_NAME).read_bytes()
            spec_file = state / "state/specs/dx-gated.json"

            def run(env: dict) -> subprocess.CompletedProcess:
                return subprocess.run(["bash", "--noprofile", "--norc", "-c", block + "\ndx spec dx-gated"], env=env,
                                      cwd=base, capture_output=True, text=True, timeout=120)

            unset = run({"HOME": str(home), "PATH": os.environ["PATH"]})
            self.assertNotEqual(unset.returncode, 0)
            self.assertIn("set G_1 to the merge SHA recorded at R0", unset.stderr)
            self.assertFalse(spec_file.exists())
            self.assertEqual((state / cb.LEDGER_NAME).read_bytes(), ledger_bytes)

            done = run({"HOME": str(home), "PATH": os.environ["PATH"], "G_1": head})
            self.assertEqual(done.returncode, 0, done.stderr)
            out = json.loads(done.stdout)
            self.assertTrue(spec_file.is_file())
            self.assertEqual(json.loads(spec_file.read_text()), out["lane_spec"])
            self.assertEqual(out["ledger"]["cap_core_h"], 800.0)
            self.assertGreaterEqual(out["room_core_h"], dx.M2_REPLAY_RESERVE)
            self.assertEqual(len(out["commands"]), 3)
            for command in out["commands"]:
                self.assertEqual(command[1], str(gated / "scripts/neural/cpu_budget.py"))
                args = cb._build_parser().parse_args(command[2:])
                self.assertEqual(args.state_dir, str(state))
            self.assertEqual((state / cb.LEDGER_NAME).read_bytes(), ledger_bytes)  # spec never admits

    def test_cli_option_order(self):
        with self.env() as env:
            state = str(env.state)
            refused = {
                "global options after the verb": ["spec", "dx-gated", "--state-dir", state, "--g-run", G_1],
                "a relative --state-dir": ["--state-dir", "scratch/spire-learn/run-search", "--g-run", G_1, "spec",
                                           "dx-gated"],
                "a tilde --state-dir": ["--state-dir", "~/scratch/spire-learn/run-search", "--g-run", G_1, "spec",
                                        "dx-gated"],
                "a --state-dir without budget.json": ["--state-dir", str(env.base), "--g-run", G_1, "spec",
                                                      "dx-gated"],
                "a short --g-run": ["--state-dir", state, "--g-run", G_1[:12], "spec", "dx-gated"],
                "no --g-run": ["--state-dir", state, "spec", "dx-gated"],
            }
            with patch.object(rss, "ledger_root", side_effect=AssertionError("read")) as root, \
                    patch.object(pl, "make_plan", side_effect=AssertionError("read")) as plan:
                for name, argv in refused.items():
                    with self.subTest(name), contextlib.redirect_stdout(io.StringIO()), \
                            contextlib.redirect_stderr(io.StringIO()):
                        self.assertEqual(dx.main(argv), dx.EXIT_VOID)
                self.assertFalse(root.called or plan.called)
            self.assertFalse(dx.spec_path(env.plan, "dx-gated").exists())
            code, _, err = env.call("spec", "dx-gated")
            self.assertEqual(code, dx.EXIT_OK, err)
            # The state dir must be the supervisor's own (the records' trust root).
            with patch.object(nr, "_TEST_STATE_DIR", env.base / "elsewhere"):
                self.assertEqual(env.call("sources", "dx-smoke-rec")[0], dx.EXIT_VOID)


# -- the root binding -------------------------------------------------------------------------------------------------

class RootBindingTests(_Case):
    def test_sources_binds_the_ledger_root(self):
        with self.env() as env:
            self.assertEqual(ei.repository_root(), env.controller)  # unbound: the controller checkout
            env.play("dx-smoke-rec")
            code, out, err = env.call("sources", "dx-smoke-rec")
            self.assertEqual(code, dx.EXIT_OK, err)
            (jid,) = [job["job"] for job in out["jobs"]]
            digests = nr.load_job(jid)[0]["end"]["digests"]
            self.assertEqual(out["jobs"][0]["summary_sha256"], digests["run/summary.json"])
            self.assertEqual(out["jobs"][0]["fight_starts_sha256"], digests["run/fight_starts.jsonl"])
            self.assertEqual(out["runs"], [[65280, 32]])
            self.assertIsNone(ei._HOST_ROOT)  # bound for the one command only
            # Left at the controller root, the same call reads nothing of the gated root's.
            with patch.object(rss, "bind_root", lambda root: contextlib.nullcontext()):
                code, _, err = env.call("sources", "dx-smoke-rec")
            self.assertNotEqual(code, dx.EXIT_OK)
            self.assertIn(str(env.controller), err)
            env.git.dirty = [" M scripts/neural/distill_10x.py"]
            self.assertEqual(env.call("sources", "dx-smoke-rec")[0], dx.EXIT_VOID)
            env.git.dirty, env.git.head = [], "b" * 40
            self.assertEqual(env.call("sources", "dx-smoke-rec")[0], dx.EXIT_VOID)
            env.git.head = G_1
            moved = env.root.with_name("moved")
            env.root.rename(moved)
            try:
                self.assertEqual(env.call("sources", "dx-smoke-rec")[0], dx.EXIT_VOID)
            finally:
                moved.rename(env.root)
            self.assertEqual(env.call("sources", "dx-smoke-rec")[0], dx.EXIT_OK)


# -- lane order, the lifecycle and the settled predicate -----------------------------------------------------------

class LifecycleTests(_Case):
    def test_spec_order_and_lifecycle(self):
        with self.env() as env:
            env.play_predecessor()
            charges = 0.0
            with prerequisites_met():
                for i, lane in enumerate(dx.LANE_ORDER):
                    later = dx.LANE_ORDER[i + 1:]
                    for name in later:
                        self.assertEqual(env.call("spec", name)[0], dx.EXIT_STOP, (lane, name))
                    code, out, err = env.call("spec", lane)
                    self.assertEqual(code, dx.EXIT_OK, err)
                    # The settled charges of the lanes before (not their reservations) are the commitment.
                    self.assertAlmostEqual(out["commitment_core_h"], charges, places=9)
                    self.assertAlmostEqual(out["room_core_h"], 205.0 - charges - out["reservation_core_h"], places=9)
                    self.assertEqual(env.call("spec", lane)[0], dx.EXIT_VOID)  # never written twice
                    admit, _, close = out["commands"]
                    env.budget(admit)
                    self.assertEqual(env.call("spec", lane)[0], dx.EXIT_STOP)  # admitted: lane names are never reused
                    if later:
                        self.assertEqual(env.call("spec", later[0])[0], dx.EXIT_STOP)  # admitted, open
                    env.run_printed(out, admit=False, close=False)
                    if later:
                        self.assertEqual(env.call("spec", later[0])[0], dx.EXIT_STOP)  # run, still open
                    env.budget(close)
                    charges += len(out["lane_spec"]["jobs"]) * CHARGE / 3600
            self.assertEqual(sorted(p.name for p in (env.state / "state/specs").iterdir()),
                             sorted(f"{lane}.json" for lane in dx.LANE_ORDER))

    def test_collection_waits_for_h(self):
        """``spec dx-col`` needs H's re-derived PASS document (the headroom reader): without it, a STOP."""
        with self.env() as env:
            walk(self, env, until="dx-col")
            with patch.object(dx, "panel_contract", lambda facts, manifest, smoke: {"panel": "checked"}):
                code, _, err = env.call("spec", "dx-col")
            self.assertEqual(code, dx.EXIT_STOP, err)
            self.assertIn("headroom", err)
            self.assertFalse(dx.spec_path(env.plan, "dx-col").exists())

    def test_a_failed_lane_stops_every_later_spec(self):
        with self.env() as env:
            code, out, err = env.call("spec", "dx-gated")
            self.assertEqual(code, dx.EXIT_OK, err)
            admit, _, close = out["commands"]
            env.budget(admit)
            gym, censor = out["lane_spec"]["jobs"]
            env.record("dx-gated", gym, build=None)
            env.record("dx-gated", censor, build=None, status="failed")
            with env.ledger() as ledger:
                ledger.halt("lane dx-gated: job dx-gated.repin-129-censor.a1 failed (test)")
            for name in dx.LANE_ORDER[1:]:  # HALTed, a failed job, the lane open
                self.assertEqual(env.call("spec", name)[0], dx.EXIT_STOP, name)
            env.budget(close)
            with env.ledger() as ledger:
                ledger.clear_halt("test")
            for name in dx.LANE_ORDER[1:]:  # closed, but a job failed
                self.assertEqual(env.call("spec", name)[0], dx.EXIT_STOP, name)

    def test_settled_refuses(self):
        def gated(env: Env, **records) -> None:
            """dx-gated through its printed commands, its jobs recorded as ``records[label]`` says."""
            code, out, err = env.call("spec", "dx-gated")
            self.assertEqual(code, dx.EXIT_OK, err)
            admit, _, close = out["commands"]
            env.budget(admit)
            for job in out["lane_spec"]["jobs"]:
                option = records.get(job["label"], {})
                if option is not None:
                    env.record("dx-gated", job, build=None, **option)
            for extra in records.get("extra", ()):
                env.record("dx-gated", out["lane_spec"]["jobs"][0], build=None, **extra)
            env.budget(close)

        cases = {
            "only --repin-129-gym booked and recorded": lambda env: gated(env, **{"repin-129-censor": None}),
            "a closed lane with no jobs": lambda env: gated(env, **{"repin-129-gym": None, "repin-129-censor": None}),
            "a second attempt of a label": lambda env: gated(env, extra=[{"label": "repin-129-censor",
                                                                          "attempt": 2}]),
            "an extra unscheduled job": lambda env: gated(env, extra=[{"label": "extra"}]),
            "a successful record at another revision": lambda env: gated(
                env, **{"repin-129-censor": {"revision": "e" * 40}}),
            "the censor ID ran --repin-129-gym": lambda env: gated(
                env, **{"repin-129-censor": {"args": ["--repin-129-gym"]}}),
        }
        for name, setup in cases.items():
            with self.subTest(name), self.env() as env:
                setup(env)
                code, _, err = env.call("spec", "dx-smoke-rec")
                self.assertEqual(code, dx.EXIT_STOP, err)
                self.assertFalse(dx.spec_path(env.plan, "dx-smoke-rec").exists())
        # The censor ID's record ran the other selector, yet every other check passes on it.
        with self.env() as env:
            gated(env, **{"repin-129-censor": {"args": ["--repin-129-gym"]}})
            rec = nr.load_job("dx-gated.repin-129-censor.a1")[0]
            with rss.bind_root(env.root):
                nr.require_rendering(rec)
                nr.require_success(rec, g_run=G_1)
            scheduled = cb.render_argv(env.header, "gated-selector", "dx-gated", rec["job_id"], 4, 3600,
                                       "gated_tests_entry.py", {}, ["--repin-129-censor"])
            self.assertNotEqual(rec["runner_argv"], scheduled)
            self.assertEqual(rec["entry_args"], ["--repin-129-gym"])
        # A stored spec that is not the regenerated one.
        with self.env() as env:
            gated(env)
            path = dx.spec_path(env.plan, "dx-gated")
            self.assertEqual(env.call("spec", "dx-smoke-rec")[0], dx.EXIT_OK)
            dx.spec_path(env.plan, "dx-smoke-rec").unlink()
            path.write_text(json.dumps(json.loads(path.read_text()), indent=2, sort_keys=True) + "\n")
            self.assertEqual(env.call("spec", "dx-smoke-rec")[0], dx.EXIT_STOP)
        # A closed rollout lane with one attested timed-out job, which PG-LONG's check_failures accepts.
        with self.env() as env:
            gated(env)
            code, out, err = env.call("spec", "dx-smoke-rec")
            self.assertEqual(code, dx.EXIT_OK, err)
            admit, _, close = out["commands"]
            env.budget(admit)
            job = out["lane_spec"]["jobs"][0]
            env.record("dx-smoke-rec", job, build=env.trivial_output(job), status="failed", timed_out=True)
            env.budget(close)
            with env.facts() as facts:
                pl.check_failures(facts, "dx-smoke-rec")  # PG-LONG would admit it: an attested timeout
                with self.assertRaises(pl.Stop):
                    dx.settled(facts, "dx-smoke-rec")
            self.assertEqual(env.call("spec", "dx-smoke-eval")[0], dx.EXIT_STOP)


# -- lane specs ------------------------------------------------------------------------------------------------------

class LaneSpecTests(_Case):
    def test_recording_spec_argv(self):
        with self.env() as env:
            env.play_predecessor()
            spec, reservation, limits = env.build("dx-rss")
        a = env.root / "artifacts/development/neural-combat"
        self.assertEqual(set(spec), {"lane", "parallel", "jobs", "stop_censored_at", "abandon_cpu_s_per_run"})
        self.assertEqual(len(spec["jobs"]), 16)
        for i, job in enumerate(spec["jobs"]):
            self.assertEqual(job, {
                "label": f"c-{i:03d}", "kind": "rollout-chunk", "scope": "production", "cpus": 8, "timeout": 600,
                "entry": "full_run_entry.py",
                "args": ["--panel", "stage2-train", "--round", "36", "--runs", f"{i * 256}:256", "--seed",
                         "2026120201", "--combat-player", f"student:{a}/epoch-import/gym-1.2.9/s1",
                         "--noncombat-player",
                         f"stage2:{a}/run-decisions/gym-1.2.9/run-search/pl-u28/pl-u28.update.a1/policy,"
                         f"sha={POLICY28},sample=on", "--record-replay", "--parallel", "8", "--output",
                         "{job_dir}/run"],
                "expect": {"parent_sha256": POLICY28, "round": 36, "search_identity": "none"}})
        self.assertEqual((reservation, limits["timeout_s"]), (7.071194, 600))

    def test_recording_c11(self):
        with self.env() as env:
            env.play_predecessor()
            rss_spec, rss_reservation, _ = env.build("dx-rss")
            env.play("dx-rss", real=False)
            col, col_reservation, _ = env.build("dx-col")
            smoke, smoke_reservation, _ = env.build("dx-smoke-rec")
        for spec, reservation, limits in ((rss_spec, rss_reservation, ["--stop-censored-at", "82",
                                                                       "--abandon-cpu-s-per-run", "5"]),
                                          (col, col_reservation, ["--stop-censored-at", "328",
                                                                  "--abandon-cpu-s-per-run", "5"]),
                                          (smoke, smoke_reservation, [])):
            admit = pl.lane_commands(env.plan, spec, reservation, spec_path=Path("/s.json"))[0]
            self.assertEqual(admit[admit.index("--reservation") + 2:], limits)
        self.assertEqual((rss_spec["stop_censored_at"], rss_spec["abandon_cpu_s_per_run"]), (82, 5.0))
        self.assertEqual((col["stop_censored_at"], col["abandon_cpu_s_per_run"]), (328, 5.0))
        self.assertFalse({"stop_censored_at", "abandon_cpu_s_per_run"} & set(smoke))
        self.assertEqual(len(col["jobs"]), 64)
        self.assertEqual([runs_of(job) for job in col["jobs"]], [(i * 256, 256) for i in range(64)])
        self.assertTrue(all(flag(job["args"], "--round") == "34" for job in col["jobs"]))

    def test_smoke_rec_spec(self):
        with self.env() as env:
            spec, reservation, limits = env.build("dx-smoke-rec")
        (job,) = spec["jobs"]
        self.assertEqual((job["label"], runs_of(job), job["timeout"], job["cpus"]), ("c-000", (65280, 32), 600, 8))
        self.assertEqual((flag(job["args"], "--round"), reservation, limits), ("36", 2.0, None))
        self.assertEqual(reservation, rss.bound_core_h(8, 600))
        self.assertIn("--record-replay", job["args"])

    def test_arm_specs(self):
        with self.env() as env:
            specs = {lane: env.build(lane) for lane in ("dx-smoke-eval", "dx-rs-s1", "dx-rs-10x")}
        expected = {"dx-smoke-eval": ([("s1-boss", 2, 3600), ("s1-elite", 2, 3600), ("10x-boss", 8, 3600),
                                       ("10x-elite", 8, 3600)], 21.7),
                    "dx-rs-s1": ([("boss", 2, 3600), ("elite", 2, 3600)], 4.4),
                    "dx-rs-10x": ([("boss", 8, 14400), ("elite", 8, 7200)], 49.4)}
        for lane, (jobs, reservation) in expected.items():
            spec, booked, limits = specs[lane]
            self.assertEqual([(job["label"], job["cpus"], job["timeout"]) for job in spec["jobs"]], jobs)
            self.assertEqual((booked, limits), (reservation, None))
            bounds = sum(rss.bound_core_h(cpus, timeout) for _, cpus, timeout in jobs)
            self.assertEqual(booked, math.ceil(bounds * 10) / 10)  # the sum of bounds, up to 0.1 core-h
            manifest = dx.manifest_path(env.plan, smoke=lane == "dx-smoke-eval")
            for job in spec["jobs"]:
                self.assertEqual((job["kind"], job["entry"], job["expect"]),
                                 ("recipe-eval", "recipe_eval_entry.py", {}))
                kinds = "boss" if job["label"].endswith("boss") else "elite"
                if job["cpus"] == 2:
                    player = ["--student", str(env.plan.s1)]
                else:
                    player = ["--teacher", "onemove-10x-v2", "--teachers", str(env.root / rss.TEACHERS),
                              "--allow-uncalibrated", "--seed", "2026121402", "--parallel", "8"]
                self.assertEqual(job["args"], ["--manifest", str(manifest), *player, "--kinds", kinds, "--out",
                                               "{job_dir}/eval"])
        self.assertEqual(dx.manifest_path(env.plan, smoke=False),
                         env.root / "artifacts/development/neural-combat/distill/gym-1.2.9/distill-10x/panels/rs129/"
                                    "manifest.json")

    def test_rss_limits_from_pl_r29(self):
        with self.env() as env:
            env.play_predecessor()
            spec, reservation, limits = env.build("dx-rss")
            with env.facts() as facts:
                lanes = facts.lanes()
                walls = [rec["end"]["charge_end_t"] - rec["end"]["charge_start_t"] for rec in facts.records("pl-r29")]
            self.assertAlmostEqual(lanes["pl-r29"]["reconciled_cpu_s"], 44503.32579156567, places=6)
            expected = pl.rollout_limits(walls, lanes["pl-r29"]["reconciled_cpu_s"], 16384, target_runs=4096,
                                         cost_factor=1.06)
            self.assertEqual(limits, {"lane": "pl-r29", **expected})
            self.assertEqual((limits["timeout_s"], reservation), (600, 7.071194))
            self.assertEqual({job["timeout"] for job in spec["jobs"]}, {600})
        with self.env() as env:
            env.play_predecessor(close=False)
            with self.assertRaises(rss.StepsError):
                env.build("dx-rss")

    def test_col_limits_from_dx_rss(self):
        with self.env() as env:
            env.play_predecessor()
            spec, reservation, _ = env.build("dx-rss")
            dx.write_spec(dx.spec_path(env.plan, "dx-rss"), spec)
            with env.ledger() as ledger:
                ledger.admit_lane("dx-rss", reservation, stop_censored_at=82, abandon_cpu_s_per_run=5.0)
            for i, job in enumerate(spec["jobs"]):
                env.record("dx-rss", job, build=env.trivial_output(job), charge=700.0, wall=250.0 if i == 9 else 95.0)
            with env.ledger() as ledger:
                ledger.close_lane("dx-rss")
            col, col_reservation, limits = env.build("dx-col")
        c = 16 * 700.0 / 4096
        bound = rss.bound_core_h(8, 780)
        self.assertEqual((limits["lane"], limits["timeout_s"], limits["cpu_s_per_run"]), ("dx-rss", 780, c))
        self.assertEqual(col_reservation, rss.ceil_core_h(max(1.5 * 16384 * c / 3600, (16384 - 256) * c / 3600
                                                              + 2 * bound)))
        self.assertEqual({job["timeout"] for job in col["jobs"]}, {780})


# -- the budget ------------------------------------------------------------------------------------------------------

class BudgetTests(_Case):
    def test_spec_refuses_past_the_m2_reserve(self):
        for other, code in ((120.0, dx.EXIT_STOP), (100.0, dx.EXIT_OK)):
            with self.subTest(other=other), self.env() as env:
                with env.ledger() as ledger:
                    ledger.admit_lane("dx-other", other)  # an open dx-* lane commits its reservation
                walk(self, env, until="dx-rs-10x")
                with prerequisites_met():
                    result, out, err = env.call("spec", "dx-rs-10x")
                self.assertEqual(result, code, err)
                if code == dx.EXIT_STOP:
                    for number in ("120.25", "49.4", "53.8", "205"):
                        self.assertIn(number, err)
                    self.assertFalse(dx.spec_path(env.plan, "dx-rs-10x").exists())
                else:
                    self.assertAlmostEqual(out["commitment_core_h"], 100.25, places=9)
                    self.assertAlmostEqual(out["room_core_h"], 205 - 100.25 - 49.4, places=9)
                    self.assertGreaterEqual(out["room_core_h"], dx.M2_REPLAY_RESERVE)

    def test_spec_refuses_past_the_ledger_cap(self):
        for other, code in ((795.0, dx.EXIT_STOP), (794.0, dx.EXIT_OK)):
            with self.subTest(other=other), self.env() as env:
                with env.ledger() as ledger:
                    ledger.admit_lane("pl-other", other)  # not the project's: only the ledger counts it
                result, out, err = env.call("spec", "dx-gated")
                self.assertEqual(result, code, err)
                if code == dx.EXIT_STOP:
                    self.assertIn("ledger cap", err)
                else:
                    self.assertEqual((out["commitment_core_h"], out["ledger"]["committed_core_h"]), (0.0, 794.0))


# -- the recording-lane contract --------------------------------------------------------------------------------------

def _summary_edit(path: str, value):
    def edit(summary):
        target = summary
        *parents, leaf = path.split(".")
        for key in parents:
            target = target[key]
        target[leaf] = value
    return edit


class SourcesContractTests(_Case):
    def smoke(self, env: Env, *, close: bool = True, **record) -> dict:
        """dx-smoke-rec played, its one job recorded with ``record``'s options (``edit`` edits its chunk summary)."""
        edit = record.pop("edit", None)

        def one(job):
            build = env.output_for(job, edit=edit) if record.get("build", "real") == "real" else record["build"]
            env.record("dx-smoke-rec", job, **{**record, "build": build})
        return env.play("dx-smoke-rec", close=close, record=one)

    def test_sources_contract(self):
        def changed_output(env):
            self.smoke(env)
            with (cb.job_directory(env.header, "rollout-chunk", "dx-smoke-rec", "dx-smoke-rec.c-000.a1")
                  / "run/fight_starts.jsonl").open("a") as handle:
                handle.write("\n")

        def unrendered(env):
            self.smoke(env)
            path = env.state / cb.JOBS_SUBDIR / "dx-smoke-rec.c-000.a1.json"
            rec = json.loads(path.read_text())
            rec["runner_argv"][rec["runner_argv"].index("--memory") + 1] = "8g"
            path.write_text(json.dumps(rec))

        def other_argv(env):
            spec, _, _ = env.build("dx-smoke-rec")
            args = list(spec["jobs"][0]["args"])
            args[args.index("--parallel") + 1] = "4"
            self.smoke(env, args=args)

        cases = {
            "an open lane": (dx.EXIT_STOP, lambda env: self.smoke(env, close=False)),
            "a booked job without a record": (dx.EXIT_STOP, lambda env: self.smoke(env, write=False)),
            "a failed job that timed out": (dx.EXIT_STOP, lambda env: self.smoke(env, status="failed",
                                                                                 timed_out=True)),
            "a failed job": (dx.EXIT_STOP, lambda env: self.smoke(env, status="failed")),
            "a record not rendered by the supervisor": (dx.EXIT_STOP, unrendered),
            "a job at another revision": (dx.EXIT_STOP, lambda env: self.smoke(env, revision="e" * 40)),
            "argv differing from the generated one": (dx.EXIT_STOP, other_argv),
            "a dirty learner in the chunk summary": (dx.EXIT_VOID, lambda env: self.smoke(
                env, edit=_summary_edit("provenance.learner.dirty", True))),
            "a learner at another revision": (dx.EXIT_VOID, lambda env: self.smoke(
                env, edit=_summary_edit("provenance.learner.revision", "e" * 40))),
            "a changed output": (dx.EXIT_VOID, changed_output),
            "another round": (dx.EXIT_VOID, lambda env: self.smoke(
                env, edit=_summary_edit("provenance.stage2.round", 35))),
            "another seed": (dx.EXIT_VOID, lambda env: self.smoke(env, edit=_summary_edit("provenance.seed", 7))),
            "another policy": (dx.EXIT_VOID, lambda env: self.smoke(
                env, edit=_summary_edit("provenance.stage2.policy_summary_sha256", "d" * 64))),
            "another S1 checkpoint": (dx.EXIT_VOID, lambda env: self.smoke(
                env, edit=_summary_edit("provenance.checkpoint.sha256", "c" * 64))),
            "another S1 summary": (dx.EXIT_VOID, lambda env: self.smoke(
                env, edit=_summary_edit("provenance.student.training_summary_sha256", "e" * 64))),
            "argmax play": (dx.EXIT_VOID, lambda env: self.smoke(
                env, edit=_summary_edit("provenance.stage2.sample", False))),
            "record_replay off": (dx.EXIT_VOID, lambda env: self.smoke(
                env, edit=_summary_edit("provenance.record_replay", False))),
            # Fix round 1 (I2, I3): A20, the aggregates' shape and exact booleans.
            "another ascension": (dx.EXIT_VOID, lambda env: self.smoke(
                env, edit=_summary_edit("provenance.ascension", 0))),
            "aggregates a list": (dx.EXIT_VOID, lambda env: self.smoke(env, edit=_summary_edit("aggregates", [1]))),
            "learner dirty 0": (dx.EXIT_VOID, lambda env: self.smoke(
                env, edit=_summary_edit("provenance.learner.dirty", 0))),
            "record_replay 1": (dx.EXIT_VOID, lambda env: self.smoke(
                env, edit=_summary_edit("provenance.record_replay", 1))),
            "smoke 0": (dx.EXIT_VOID, lambda env: self.smoke(env, edit=_summary_edit("provenance.smoke", 0))),
            "run-policy sample 1": (dx.EXIT_VOID, lambda env: self.smoke(
                env, edit=_summary_edit("provenance.noncombat_player.sample", 1))),
        }
        with self.env() as env:
            self.smoke(env)
            self.assertEqual(env.call("sources", "dx-smoke-rec")[0], dx.EXIT_OK)
        for name, (code, setup) in cases.items():
            with self.subTest(name), self.env() as env:
                setup(env)
                result, _, err = env.call("sources", "dx-smoke-rec")
                self.assertEqual(result, code, err)

    def test_c11_settlement(self):
        """A closed recording lane is settled only if it was admitted with its spec's C11 limits and nothing tripped:
        no job's end records a C11 trip and the ledger never HALTed for the lane (fix round 1, I1)."""
        def final_trip(env):
            spec = env.build("dx-rss")[0]
            last = spec["jobs"][-1]["label"]
            env.play("dx-rss", record=lambda job: env.record("dx-rss", job, trip=(
                "lane dx-rss: 82 censored runs reach the STOP at 82 (C11)" if job["label"] == last else None)))

        def halted(env):
            env.play("dx-rss")
            with env.ledger() as ledger:
                ledger.halt("lane dx-rss: abandon, 6.1 CPU-s per completed run exceeds 5 (C11)")
                ledger.clear_halt("test: cleared, the lane still stopped")

        cases = {"an all-success lane whose final job tripped": final_trip,
                 "a lane admitted without the C11 limits": lambda env: env.play("dx-rss", limits=(None, None)),
                 "a lane admitted with another abandon limit": lambda env: env.play("dx-rss", limits=(82, 6.0)),
                 "a lane admitted with another stop": lambda env: env.play("dx-rss", limits=(83, 5.0)),
                 "a lane that HALTed the ledger": halted}
        for name, setup in cases.items():
            with self.subTest(name), self.env() as env, patch.dict(dx.RECORDING, {"dx-rss": (36, 0, 16, 2)}):
                env.play_predecessor()
                setup(env)
                with env.facts() as facts:
                    self.assertTrue(all((rec["end"] or {}).get("status") == "success"
                                        for rec in facts.records("dx-rss")))
                    with self.assertRaises(pl.Stop):
                        dx.settled(facts, "dx-rss")
                result, _, err = env.call("sources", "dx-rss")
                self.assertEqual(result, dx.EXIT_STOP, err)
        with self.env() as env, patch.dict(dx.RECORDING, {"dx-rss": (36, 0, 16, 2)}):
            env.play_predecessor()
            env.play("dx-rss")
            self.assertEqual(env.call("sources", "dx-rss")[0], dx.EXIT_OK)

    def test_c11_limits_set_late(self):
        """Limits added by ``set_lane_limits`` after the jobs ran never satisfy settlement (fix round 2, I1): the
        first chunk alone crosses 5 CPU-s per run, which the admitted limit would have stopped, and the final average
        is below 5, so the lane's final limits and charge look clean."""
        with self.env() as env, patch.dict(dx.RECORDING, {"dx-rss": (36, 0, 16, 2)}):
            env.play_predecessor()
            first, second = 16 * 5.859375, 16 * 1.953125  # 5.86 CPU-s per run, then an average of 3.91

            def record(job):
                env.record("dx-rss", job, charge=first if job["label"] == "c-000" else second)
            env.play("dx-rss", limits=(None, None), close=False, record=record)
            with env.ledger() as ledger:
                ledger.set_lane_limits("dx-rss", 82, 5.0)
                ledger.close_lane("dx-rss")
                lane = ledger.snapshot()["lanes"]["dx-rss"]
                self.assertEqual((lane["stop_censored_at"], lane["abandon_cpu_s_per_run"]), (82, 5.0))
                self.assertLess(ledger.reconciled_cpu_s("dx-rss") / 32, 5.0)
                self.assertFalse(ledger.halted)
            with env.facts() as facts:
                with self.assertRaises(pl.Stop) as stop:
                    dx.settled(facts, "dx-rss")
            self.assertIn("set_lane_limits", str(stop.exception))
            result, _, err = env.call("sources", "dx-rss")
            self.assertEqual(result, dx.EXIT_STOP, err)

    def test_out_of_range_reconciled_charge(self):
        """A predecessor whose reconciled total is not a finite CPU-s figure is an input error (exit 2) before the
        recording rule, never an escaped decimal error (fix round 1, I3)."""
        real = pl.Facts.lanes
        for value in (math.inf, math.nan, 1e308, -1.0):
            with self.subTest(value=value), self.env() as env:
                walk(self, env, until="dx-rss")

                def lanes(facts, value=value):
                    out = real(facts)
                    out["pl-r29"]["reconciled_cpu_s"] = value
                    return out

                with patch.object(pl.Facts, "lanes", lanes), prerequisites_met():
                    result, _, err = env.call("spec", "dx-rss")
                self.assertEqual(result, dx.EXIT_VOID, err)
                self.assertIn("reconciled charge", err)
                self.assertFalse(dx.spec_path(env.plan, "dx-rss").exists())

    def test_tiling(self):
        real = dx.recording_jobs

        def gap(plan, lane, timeout):  # the smoke's one chunk plays 31 of its 32 runs
            jobs = real(plan, lane, timeout)
            jobs[0]["args"][jobs[0]["args"].index("--runs") + 1] = "65280:31"
            return jobs

        def overlap(plan, lane, timeout):  # the second chunk starts inside the first
            jobs = real(plan, lane, timeout)
            jobs[1]["args"][jobs[1]["args"].index("--runs") + 1] = "8:16"
            return jobs

        with self.subTest("gap"), self.env() as env, patch.object(dx, "recording_jobs", gap):
            env.play("dx-smoke-rec")
            result, _, err = env.call("sources", "dx-smoke-rec")
            self.assertEqual(result, dx.EXIT_VOID, err)
            self.assertIn("its runs end at 65311", err)
        with self.subTest("overlap"), self.env() as env, patch.object(dx, "recording_jobs", overlap), \
                patch.dict(dx.RECORDING, {"dx-rss": (36, 0, 16, 2)}):
            env.play_predecessor()
            env.play("dx-rss")
            result, _, err = env.call("sources", "dx-rss")
            self.assertEqual(result, dx.EXIT_VOID, err)
            self.assertIn("tile", err)
        with self.subTest("tiled"), self.env() as env, patch.dict(dx.RECORDING, {"dx-rss": (36, 0, 16, 2)}):
            env.play_predecessor()
            env.play("dx-rss")
            result, out, err = env.call("sources", "dx-rss")
            self.assertEqual(result, dx.EXIT_OK, err)
            self.assertEqual(out["runs"], [[0, 16], [16, 16]])
            self.assertEqual(out["dx_col_limits"]["lane"], "dx-rss")


# -- the panel contract ----------------------------------------------------------------------------------------------

def _rewrite_annotations(manifest: Path, edit) -> None:
    """Edit shard rs-000's annotations and re-pin their SHA-256 in the manifest (only the content checks remain)."""
    data = json.loads(manifest.read_text())
    block = data["shards"][0]
    path = manifest.parent / "shards" / block["name"] / "annotations.json"
    notes = json.loads(path.read_text())
    edit(notes)
    text = (json.dumps(notes, sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode()
    path.write_bytes(text)
    block["annotations_sha256"] = sha(text)
    manifest.write_text(json.dumps(data, sort_keys=True, indent=1, ensure_ascii=False) + "\n")


class PanelContractTests(_Case):
    @contextlib.contextmanager
    def rss_env(self):
        """dx-rss as two 16-run chunks (scaled quotas), closed, and its job outputs."""
        with self.env() as env, patch.dict(dx.RECORDING, {"dx-rss": (36, 0, 16, 2)}), \
                cases_tests._patched_quotas(SMALL_QUOTAS):
            env.play_predecessor()
            spec = env.play("dx-rss", record=lambda job: env.record("dx-rss", job, build=env.output_for(
                job, fights=cases_tests.production_fights)))
            env.outputs = [cb.entry_output_path(env.header, "rollout-chunk", "dx-rss",
                                                cb.job_id("dx-rss", job["label"])) for job in spec["jobs"]]
            yield env

    def panel(self, env: Env, chunks, *, name: str = "rs129") -> Path:
        out = dx.manifest_path(env.plan, smoke=False).parent.with_name(name)
        out.parent.mkdir(parents=True, exist_ok=True)
        run_cases.build_rs129_panel(chunks, out=out)
        return out / "manifest.json"

    def test_panel_contract(self):
        with self.rss_env() as env:
            manifest = self.panel(env, env.outputs)
            reads = []
            original = Path.read_bytes

            def counting(path):
                reads.append(Path(path))
                return original(path)

            with patch.object(Path, "read_bytes", counting):
                code, out, err = env.call("panel", "--manifest", str(manifest))
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual(reads.count(manifest), 1)  # read once
            self.assertEqual(out["panel_sha256"], sha(manifest.read_bytes()))
            self.assertEqual((out["panel"], out["cases"], out["lane"]), ("RS-129", 12, "dx-rss"))
            sources = json.loads(manifest.read_text())["sources"]
            for source, output in zip(sources, env.outputs):
                digests = nr.load_job(output.parent.name)[0]["end"]["digests"]
                self.assertEqual((source["summary_sha256"], source["fight_starts_sha256"]),
                                 (digests["run/summary.json"], digests["run/fight_starts.jsonl"]))
            # The smoke manifest is not RS-129.
            self.assertEqual(env.call("panel", "--manifest", str(manifest), "--smoke")[0], dx.EXIT_VOID)

            # An edited fight_starts.jsonl: same summary, same class totals, a different start.
            copy = env.base / "edited" / "run"
            shutil.copytree(env.outputs[0], copy)
            rows = [json.loads(line) for line in (copy / "fight_starts.jsonl").read_text().splitlines()]
            rows[1]["floor"] += 1
            (copy / "fight_starts.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
            edited = self.panel(env, [copy, env.outputs[1]], name="edited")
            self.assertEqual(json.loads(edited.read_text())["sources"][0]["summary_sha256"],
                             sources[0]["summary_sha256"])
            # A missing source (one dx-rss job only) and an extra one (a chunk no dx-rss job wrote).
            missing = self.panel(env, env.outputs[:1], name="missing")
            other = env.base / "other"
            env.output_for({"kind": "rollout-chunk", "args": ["--runs", "32:16", "--round", "36"]},
                           fights=cases_tests.production_fights)(other)
            extra = self.panel(env, [*env.outputs, other], name="extra")
            for name, path in (("edited fight starts", edited), ("a missing source", missing),
                               ("an extra source", extra)):
                with self.subTest(name):
                    self.assertEqual(env.call("panel", "--manifest", str(path))[0], dx.EXIT_VOID)

    def test_panel_ascension(self):
        """A digest-consistent panel declaring A0 in its manifest identity and every case (its sources' digests
        intact) is VOID: the recording is A20, and the panel identity must be too (fix round 1, I2)."""
        with self.rss_env() as env:
            manifest = self.panel(env, env.outputs)
            self.assertEqual(env.call("panel", "--manifest", str(manifest))[0], dx.EXIT_OK)
            data = json.loads(manifest.read_text())
            data["identity"]["ascension"] = 0
            for block in data["shards"]:
                path = manifest.parent / "shards" / block["name"] / "cases.json"
                cases = json.loads(path.read_text())
                for row in cases["cases"]:
                    row["ascension"] = 0
                text = (json.dumps(cases, sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode()
                path.write_bytes(text)
                block["cases_sha256"] = sha(text)
            sources = [(source["summary_sha256"], source["fight_starts_sha256"]) for source in data["sources"]]
            manifest.write_text(json.dumps(data, sort_keys=True, indent=1, ensure_ascii=False) + "\n")
            with env.facts():  # the shards themselves still load: only the pinned A20 refuses them
                for block in data["shards"]:
                    loaded = run_cases.load_shard(manifest, block["name"], role="rs-eval", expected_epoch="gym-1.2.9")
                    self.assertEqual({case.ascension for case in loaded}, {0})
            self.assertEqual(sources, [(source["summary_sha256"], source["fight_starts_sha256"])
                                       for source in json.loads(manifest.read_text())["sources"]])
            result, _, err = env.call("panel", "--manifest", str(manifest))
            self.assertEqual(result, dx.EXIT_VOID, err)
            self.assertIn("ascension", err)

    def test_panel_annotations(self):
        def swap_stratum(notes):
            elite = next(n for n in notes.values() if (n["act"], n["kind"]) == (1, "elite"))
            boss = next(n for n in notes.values() if (n["act"], n["kind"]) == (1, "boss"))
            elite["kind"], boss["kind"] = "boss", "elite"
            elite["boss"], boss["boss"] = True, False

        def repeat_run(notes):
            first, second = list(notes.values())[:2]
            second["run_id"] = first["run_id"]

        def missing_index(notes):
            last = max(notes.values(), key=lambda n: n["panel_index"])
            last["panel_index"] = 12

        def off_the_shards(manifest):
            path = manifest.parent / "shards/rs-000/annotations.json"
            path.write_text(path.read_text().replace('"floor": ', '"floor": 1'))

        cases = {"annotation bytes off the pinned shards": off_the_shards,
                 "a swapped stratum": lambda m: _rewrite_annotations(m, swap_stratum),
                 "a repeated run": lambda m: _rewrite_annotations(m, repeat_run),
                 "a missing panel index": lambda m: _rewrite_annotations(m, missing_index)}
        for name, damage in cases.items():
            with self.subTest(name), self.rss_env() as env:
                manifest = self.panel(env, env.outputs)
                self.assertEqual(env.call("panel", "--manifest", str(manifest))[0], dx.EXIT_OK)
                damage(manifest)
                result, _, err = env.call("panel", "--manifest", str(manifest))
                self.assertEqual(result, dx.EXIT_VOID, err)

    def test_smoke_panel_and_lane(self):
        with self.env() as env:
            env.play("dx-smoke-rec")
            output = cb.entry_output_path(env.header, "rollout-chunk", "dx-smoke-rec", "dx-smoke-rec.c-000.a1")
            out = dx.manifest_path(env.plan, smoke=True).parent
            out.parent.mkdir(parents=True)
            run_cases.build_rs129_panel([output], out=out, smoke=True)
            code, result, err = env.call("panel", "--smoke", "--manifest", str(out / "manifest.json"))
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual((result["panel"], result["cases"], result["lane"]), ("RS-129-smoke", 7, "dx-smoke-rec"))
            # Without --smoke the manifest is checked against dx-rss, which is not closed: VOID, never STOP.
            self.assertEqual(env.call("panel", "--manifest", str(out / "manifest.json"))[0], dx.EXIT_VOID)

    def test_arm_spec_needs_the_panel(self):
        """``spec dx-smoke-eval`` runs the smoke panel contract (the real one) before it writes anything."""
        with self.env() as env:
            with prerequisites_met():
                for lane in ("dx-gated",):
                    code, out, err = env.call("spec", lane)
                    self.assertEqual(code, dx.EXIT_OK, err)
                    env.run_printed(out)
            code, out, err = env.call("spec", "dx-smoke-rec")
            self.assertEqual(code, dx.EXIT_OK, err)
            env.run_printed(out, real=True)
            self.assertEqual(env.call("spec", "dx-smoke-eval")[0], dx.EXIT_VOID)  # no smoke panel yet
            self.assertFalse(dx.spec_path(env.plan, "dx-smoke-eval").exists())
            output = cb.entry_output_path(env.header, "rollout-chunk", "dx-smoke-rec", "dx-smoke-rec.c-000.a1")
            panel = dx.manifest_path(env.plan, smoke=True).parent
            panel.parent.mkdir(parents=True)
            run_cases.build_rs129_panel([output], out=panel, smoke=True)
            code, out, err = env.call("spec", "dx-smoke-eval")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual(out["panel"]["panel_sha256"], sha((panel / "manifest.json").read_bytes()))
            # The 10x lanes' teachers file must be the pinned one.
            dx.spec_path(env.plan, "dx-smoke-eval").unlink()
            (env.root / rss.TEACHERS).write_text("{}")
            self.assertEqual(env.call("spec", "dx-smoke-eval")[0], dx.EXIT_VOID)


# -- headroom rule H --------------------------------------------------------------------------------------------------

CAPACITY_DETAIL = {"group": "hand", "required": 11, "capacity": 10}
ISSUED_DETAIL = {"counter": "issued_combat_cards", "limit": 4096, "attempted": 4097}
TERMINALS = {"win": "victory", "loss": "death", "escaped": "escaped"}


def pass_outcomes(player: str, job: dict) -> tuple:
    """On the 12-case panel (SMALL_QUOTAS): 10x wins indices 0..9, S1 wins 0..1 (a = 8, b = 0, p = 2/256), and S1's
    last two cases are censored (a Ruling-2 Capacity fault and the turn cap)."""
    i = job["panel_index"]
    if player == "10x":
        return ("win",) if i < 10 else ("loss",)
    if i == 10:
        return "incomplete", "capacity", CAPACITY_DETAIL
    if i == 11:
        return "incomplete", "turn_cap"
    return ("win",) if i < 2 else ("loss",)


def fail_outcomes(player: str, job: dict) -> tuple:
    return ("win",) if job["panel_index"] < 6 else ("loss",)


def smoke_outcomes(player: str, job: dict) -> tuple:
    return ("win",) if job["panel_index"] < (5 if player == "10x" else 2) else ("escaped",)


def _row(job: dict, outcome: tuple) -> dict:
    word, *censor = outcome
    row = {"panel_index": job["panel_index"], "shard": job["shard"], "local": job["local"], "outcome": word,
           "terminal_reason": None if censor else TERMINALS[word], "censor_reason": censor[0] if censor else None,
           "steps": 17, "kind": job["kind"], "act": job["act"]}
    if len(censor) > 1:
        row["censor_detail"] = dict(censor[1])
    return row


def arm_summary(env: Env, manifest: Path, player: str, kinds: str, outcome_of) -> dict:
    """``recipe_eval_entry``'s v2 summary of one arm job (the fields H reads), on the panel ``load_panel`` gives."""
    with env.facts():
        panel = recipe_eval_entry.load_panel(manifest, (kinds,), expected_epoch="gym-1.2.9")
    cases = {job["case_id"]: _row(job, outcome_of(player, job)) for job in panel["jobs"]}
    counts = {word: sum(row["outcome"] == word for row in cases.values()) for word in recipe_eval_entry.OUTCOME_WORDS}
    summary = {"schema": recipe_eval_entry.SCHEMA_V2, "result": "complete", "panel": panel["panel"],
               "player": "student" if player == "s1" else "teacher", "manifest_sha256": panel["sha256"],
               "learner_revision": G_1, "dirty": False, "gym_revision": run_cases.RS129_GYM_REVISION,
               "counts": {"cases": len(cases), **counts}, **censor.tallies(cases.values()), "kinds": [kinds],
               "counts_by_kind": {kinds: {"cases": len(cases), **counts}},
               "panel_cases": panel["panel_cases"], "cases": cases,
               "provenance": {"panel_size": panel["panel_cases"], "rules_epoch": "gym-1.2.9",
                              "learner": {"revision": G_1, "dirty": False}}}
    if player == "s1":
        summary["checkpoint_sha256"] = S1CK
        summary["provenance"]["student"] = {"training_summary_sha256": S1_SUMMARY}
    else:
        summary.update(teacher="onemove-10x-v2", teacher_config_sha256=rb.SCFG, seed=2026121402,
                       teachers_sha256=sha((REPO / rss.TEACHERS).read_bytes()))
    return summary


def duplicate_case_text(summary: dict) -> str:
    """The summary with its first case repeated as a win (a lax parser keeps the last: the win)."""
    (case_id, row), *_ = summary["cases"].items()
    win = {**row, "outcome": "win", "terminal_reason": "victory", "censor_reason": None}
    win.pop("censor_detail", None)
    pairs = [*summary["cases"].items(), (case_id, win)]
    text = ", ".join(f"{json.dumps(key)}: {json.dumps(value)}" for key, value in pairs)
    return json.dumps({**summary, "cases": "@CASES@"}).replace('"@CASES@"', "{" + text + "}")


def leaves(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from leaves(item)
    else:
        yield value


class HeadroomTests(_Case):
    @contextlib.contextmanager
    def h_env(self, *, earlier: bool = False):
        """dx-rss closed (two 16-run chunks, scaled quotas) and RS-129 built from it at the scheduled path;
        ``earlier``: the lanes before dx-rss closed too (for ``spec dx-col``)."""
        with self.env() as env, patch.dict(dx.RECORDING, {"dx-rss": (36, 0, 16, 2)}), \
                cases_tests._patched_quotas(SMALL_QUOTAS):
            env.play_predecessor()
            if earlier:
                for lane in ("dx-gated", "dx-smoke-rec", "dx-smoke-eval"):
                    env.play(lane, real=False)
            spec = env.play("dx-rss", record=lambda job: env.record("dx-rss", job, build=env.output_for(
                job, fights=cases_tests.production_fights)))
            env.outputs = [cb.entry_output_path(env.header, "rollout-chunk", "dx-rss",
                                                cb.job_id("dx-rss", job["label"])) for job in spec["jobs"]]
            self.build_panel(env, env.outputs)
            yield env

    def build_panel(self, env: Env, chunks, *, smoke: bool = False) -> None:
        out = dx.manifest_path(env.plan, smoke=smoke).parent
        if out.exists():
            shutil.rmtree(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        run_cases.build_rs129_panel(chunks, out=out, smoke=smoke)
        env.manifest = out / "manifest.json"

    def arms(self, env: Env, outcome_of=pass_outcomes, *, smoke: bool = False, edit=None, text=None, record=None,
             open_lane: str | None = None) -> None:
        """The H arm lanes played on the panel: each job's ``eval/summary.json`` is ``arm_summary``'s, after
        ``edit(lane, label, summary)`` and ``text(lane, label, data)``; ``record(lane, label)`` gives the record's
        options; ``open_lane`` is left open."""
        for lane in dx.HEADROOM_LANES[smoke]:
            def one(job, lane=lane):
                label, player, kinds = next(row for row in dx.ARMS[lane] if row[0] == job["label"])[:3]
                summary = arm_summary(env, env.manifest, player, kinds, outcome_of)
                if edit is not None:
                    edit(lane, label, summary)
                data = json.dumps(summary, indent=1, sort_keys=True) + "\n"
                if text is not None:
                    data = text(lane, label, summary, data)

                def build(output: Path) -> None:
                    output.mkdir()
                    (output / "summary.json").write_text(data)
                env.record(lane, job, build=build, **(record(lane, label) if record is not None else {}))
            env.play(lane, record=one, close=lane != open_lane)

    def headroom(self, env: Env, *, smoke: bool = False) -> tuple[int, dict | None, str]:
        return env.call("headroom", "--manifest", str(dx.manifest_path(env.plan, smoke=smoke)),
                        *(["--smoke"] if smoke else []))

    def test_headroom_thresholds(self):
        self.assertEqual(run_cases.RS129_SIZE, 1024)
        self.assertEqual(dx.headroom_verdict(w10=562, w1=500, a=70, b=8), "PASS")  # 62, p ~ 1.7e-13
        self.assertEqual(dx.headroom_verdict(w10=561, w1=500, a=69, b=8), "FAIL")  # 61
        self.assertEqual(dx.headroom_verdict(w10=562, w1=500, a=62, b=0), "PASS")
        self.assertGreaterEqual(standard_results.mcnemar_exact(400, 338), 0.01)
        self.assertEqual(dx.headroom_verdict(w10=562, w1=500, a=400, b=338), "FAIL")  # 62 but p ~ 0.0247
        self.assertEqual(dx.headroom_verdict(w10=500, w1=562, a=8, b=70), "FAIL")  # S1 ahead
        for p, verdict in ((Fraction(1, 100), "FAIL"), (Fraction(99, 10000), "PASS")):
            with patch.object(dx, "mcnemar_exact_p", return_value=p) as exact:
                self.assertEqual(dx.headroom_verdict(w10=562, w1=500, a=62, b=0), verdict)
            exact.assert_called_once_with(62, 0)
        # Every case discordant (fix round 1, I1): the shared float helper overflows at 2**1024; H's p is exact.
        for a, b, verdict, p in ((562, 462, "PASS", 0.0019621), (543, 481, "FAIL", 0.056565)):
            with self.subTest(a=a, b=b):
                with self.assertRaises(OverflowError):
                    standard_results.mcnemar_exact(a, b)
                self.assertEqual(dx.headroom_verdict(w10=a, w1=b, a=a, b=b), verdict)
                self.assertAlmostEqual(float(dx.mcnemar_exact_p(a, b)), p, delta=5e-7)
        # Where the shared helper does not overflow, H's p is its float exactly.
        for a in range(0, 41):
            for b in range(0, 41):
                self.assertEqual(float(dx.mcnemar_exact_p(a, b)), standard_results.mcnemar_exact(a, b), (a, b))
        for a, b in ((400, 338), (70, 8), (300, 200), (511, 500)):
            self.assertEqual(float(dx.mcnemar_exact_p(a, b)), standard_results.mcnemar_exact(a, b), (a, b))
        for bad in ((562, 500, 70, 9), (562, 500, True, 8), (562.0, 500, 70, 8), (-1, 0, 0, 1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                dx.headroom_verdict(*bad)

    def test_headroom_censors_are_non_wins_and_reported(self):
        """1,024 cases: 10x wins 562, S1 500 (a 70, b 8). 21 Ruling-2 censors per arm, all on non-wins: counted as
        non-wins, the verdict unchanged, reported by reason and detail key; no ceiling."""
        cases = {f"rs129/run-{i:04d}/fight-001": {"act": 1 + (i % 3 == 0), "kind": ("boss", "elite")[i % 2],
                                                  "panel_index": i} for i in range(1024)}
        ids = sorted(cases, key=lambda cid: cases[cid]["panel_index"])
        wins = {"10x": set(ids[:562]), "s1": set(ids[:492]) | set(ids[562:570])}
        censored = {"10x": ids[600:621], "s1": ids[700:721]}

        def rows(player: str, *, censors: bool) -> dict:
            out = {}
            for k, cid in enumerate(ids):
                job = {"panel_index": k, "shard": "rs-000", "local": k, **cases[cid]}
                if cid in wins[player]:
                    outcome = ("win",)
                elif censors and cid in censored[player]:
                    index = censored[player].index(cid)
                    outcome = ("incomplete", "capacity", CAPACITY_DETAIL) if index < 11 else (
                        "incomplete", "issued_combat_cards", ISSUED_DETAIL)
                else:
                    outcome = ("loss",)
                out[cid] = _row(job, outcome)
                keys = {"capacity": "capacity:hand", "issued_combat_cards": "issued_combat_cards"}
                key = dx.check_outcome(out[cid], cid)  # every row passes the outcome contract
                self.assertEqual(key, None if outcome[0] != "incomplete" else keys[outcome[1]])
            return out

        discordant = {"10x": {cid: _row({"panel_index": 0, "shard": "rs-000", "local": 0, **cases[cid]},
                                        ("win",) if k < 562 else ("loss",)) for k, cid in enumerate(ids)},
                      "s1": {cid: _row({"panel_index": 0, "shard": "rs-000", "local": 0, **cases[cid]},
                                       ("loss",) if k < 562 else ("win",)) for k, cid in enumerate(ids)}}
        score = dx.headroom_score(discordant, cases)  # 1,024 discordant pairs: no overflow (fix round 1, I1)
        self.assertEqual((score["w10"], score["w1"], score["a"], score["b"]), (562, 462, 562, 462))
        self.assertAlmostEqual(score["p_value"], 0.0019621, delta=5e-7)
        with_censors = dx.headroom_score({player: rows(player, censors=True) for player in ("s1", "10x")}, cases)
        as_losses = dx.headroom_score({player: rows(player, censors=False) for player in ("s1", "10x")}, cases)
        for score in (with_censors, as_losses):
            self.assertEqual((score["w10"], score["w1"], score["a"], score["b"]), (562, 500, 70, 8))
            self.assertEqual(dx.headroom_verdict(score["w10"], score["w1"], score["a"], score["b"]), "PASS")
        for player in ("s1", "10x"):
            arm = with_censors["arms"][player]
            self.assertEqual(arm["censored_by_reason"], {"capacity": 11, "issued_combat_cards": 10})
            self.assertEqual(arm["censored_by_detail"], {"capacity:hand": 11, "issued_combat_cards": 10})
            self.assertEqual(arm["outcomes"]["incomplete"], 21)
            self.assertEqual(as_losses["arms"][player]["censored_by_reason"], {})
        self.assertEqual(with_censors["arms"]["10x"]["wins"], 562)
        self.assertEqual(sum(cell["cases"] for cell in with_censors["arms"]["s1"]["wins_by_act_kind"].values()), 1024)
        self.assertEqual(sum(cell["wins"] for cell in with_censors["arms"]["s1"]["wins_by_act_kind"].values()), 500)

    def test_headroom_void_inputs(self):
        def summary_edit(target_label: str, edit, lanes=("dx-rs-s1",)):
            def apply(lane, label, summary):
                if lane in lanes and label == target_label:
                    edit(summary)
            return {"edit": apply}

        def first_row(summary) -> dict:
            return next(iter(summary["cases"].values()))

        def row_edit(change, label="boss", lane="dx-rs-s1"):
            return summary_edit(label, lambda summary: change(first_row(summary)), lanes=(lane,))

        def set_fields(**fields):
            return lambda row: row.update(fields)

        def edited_fight_starts(env):
            copy = env.base / "edited" / "run"
            shutil.copytree(env.outputs[0], copy)
            rows = [json.loads(line) for line in (copy / "fight_starts.jsonl").read_text().splitlines()]
            rows[1]["floor"] += 1
            (copy / "fight_starts.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
            self.build_panel(env, [copy, env.outputs[1]])

        def swap_stratum(notes):
            elite = next(n for n in notes.values() if (n["act"], n["kind"]) == (1, "elite"))
            boss = next(n for n in notes.values() if (n["act"], n["kind"]) == (1, "boss"))
            elite["kind"], boss["kind"] = "boss", "elite"
            elite["boss"], boss["boss"] = True, False

        def repeat_run(notes):
            first, second = list(notes.values())[:2]
            second["run_id"] = first["run_id"]

        def missing_index(notes):
            max(notes.values(), key=lambda n: n["panel_index"])["panel_index"] = 12

        def changed_summary(env):
            jid = cb.job_id("dx-rs-s1", "boss")
            path = cb.entry_output_path(env.header, "recipe-eval", "dx-rs-s1", jid) / "summary.json"
            path.write_text(path.read_text().replace('"outcome": "loss"', '"outcome": "win"', 1))

        def boss_row_in_elite(lane, label, summary):
            if (lane, label) == ("dx-rs-s1", "elite"):
                boss = arm_summary(self.current, self.current.manifest, "s1", "boss", pass_outcomes)
                case_id, row = next(iter(boss["cases"].items()))
                summary["cases"][case_id] = row

        def drop_a_case(summary):
            del summary["cases"][next(iter(summary["cases"]))]

        def unknown_case(summary):
            summary["cases"]["rs129/run-999/fight-000"] = dict(first_row(summary))

        def non_finite(lane, label, summary, data):
            if (lane, label) != ("dx-rs-s1", "boss"):
                return data
            return json.dumps({**summary, "timing": "@NAN@"}).replace('"@NAN@"', "NaN")

        def overflow(exponent):
            def text(lane, label, summary, data):
                if (lane, label) != ("dx-rs-10x", "elite"):
                    return data
                return json.dumps({**summary, "timing": "@BIG@"}).replace('"@BIG@"', exponent)
            return text

        def aggregate(name, value, label="boss"):
            return summary_edit(label, _summary_edit(name, value), lanes=("dx-rs-10x",))

        def duplicate(lane, label, summary, data):
            return duplicate_case_text(summary) if (lane, label) == ("dx-rs-s1", "boss") else data

        def damaged(fn):
            return {"damage": fn}

        def annotations(edit):
            return damaged(lambda env: _rewrite_annotations(env.manifest, edit))

        cases = {
            # the panel (Task 4's contract, run first)
            "an edited fight_starts.jsonl": damaged(edited_fight_starts),
            "a swapped stratum": annotations(swap_stratum),
            "a repeated run": annotations(repeat_run),
            "a missing panel index": annotations(missing_index),
            # the arms
            "an open lane": {"open_lane": "dx-rs-10x"},
            "a job at another revision": {"record": lambda lane, label: {"revision": "e" * 40}
                                          if (lane, label) == ("dx-rs-10x", "elite") else {}},
            "a dirty learner": summary_edit("boss", _summary_edit("dirty", True)),
            "a learner at another revision": summary_edit("boss", _summary_edit("learner_revision", "e" * 40)),
            "another gym revision": summary_edit("elite", _summary_edit("gym_revision", "f" * 40)),
            "another rules epoch": summary_edit("elite", _summary_edit("provenance.rules_epoch", "gym-1.2.4")),
            "a summary not matching its recorded digest": damaged(changed_summary),
            "a duplicate case key": {"text": duplicate},
            "a non-finite constant": {"text": non_finite},
            "an overflowing decimal exponent": {"text": overflow("1e309")},
            "a negative overflowing decimal exponent": {"text": overflow("-1e309")},
            # the producer's aggregates must be its rows' (fix round 1, I2)
            "counts not the rows'": aggregate("counts", {"cases": 5, "win": 5, "loss": 0, "escaped": 0,
                                                         "incomplete": 0}),
            "censored_by_reason not the rows'": aggregate("censored_by_reason", {"turn_cap": 1}),
            "censored_by_detail not the rows'": summary_edit("boss", _summary_edit("censored_by_detail",
                                                                                         {"capacity:hand": 1})),
            "counts_by_kind not the rows'": aggregate("counts_by_kind", {}, label="elite"),
            "another manifest_sha256": summary_edit("boss", _summary_edit("manifest_sha256", "0" * 64)),
            "another panel": summary_edit("boss", _summary_edit("panel", "RS-129-smoke")),
            "another panel size": summary_edit("boss", _summary_edit("provenance.panel_size", 1024)),
            "a teacher at another seed": summary_edit("boss", _summary_edit("seed", 7), lanes=("dx-rs-10x",)),
            "a teacher at another config SHA": summary_edit("elite", _summary_edit("teacher_config_sha256", "c" * 64),
                                                            lanes=("dx-rs-10x",)),
            "a teacher at another teachers-file SHA": summary_edit(
                "boss", _summary_edit("teachers_sha256", "d" * 64), lanes=("dx-rs-10x",)),
            "another teacher": summary_edit("boss", _summary_edit("teacher", "onemove-v1"), lanes=("dx-rs-10x",)),
            "S1 at another checkpoint": summary_edit("boss", _summary_edit("checkpoint_sha256", "c" * 64)),
            "S1 at another summary": summary_edit(
                "elite", _summary_edit("provenance.student.training_summary_sha256", "e" * 64)),
            "a student summary in the teacher lane": summary_edit("boss", _summary_edit("player", "student"),
                                                                  lanes=("dx-rs-10x",)),
            "another --kinds": summary_edit("boss", _summary_edit("kinds", ["boss", "elite"])),
            "boss and elite rows overlapping": {"edit": boss_row_in_elite},
            "a missing case": summary_edit("boss", drop_a_case),
            "a case outside the panel": summary_edit("elite", unknown_case),
            "a row disagreeing with its annotation's kind": row_edit(set_fields(kind="elite")),
            "a row disagreeing with its annotation's act": row_edit(set_fields(act=3)),
            "a row at another panel index": row_edit(lambda row: row.update(panel_index=row["panel_index"] + 1)),
            # outcomes
            "an outcome outside OUTCOME_WORDS": row_edit(set_fields(outcome="victory")),
            "a win with a censor_reason": row_edit(set_fields(outcome="win", censor_reason="turn_cap"),
                                                   lane="dx-rs-10x"),
            "a loss with a censor_detail": row_edit(set_fields(outcome="loss", censor_detail=dict(CAPACITY_DETAIL))),
            "an escaped with a censor_reason": row_edit(set_fields(outcome="escaped", censor_reason="capacity")),
            "a row without censor_reason": row_edit(lambda row: row.pop("censor_reason")),
            "a row without terminal_reason": row_edit(lambda row: row.pop("terminal_reason")),
            "a win with a null terminal": row_edit(set_fields(outcome="win", terminal_reason=None)),
            "a win whose terminal is a death": row_edit(set_fields(outcome="win", terminal_reason="death")),
            "a loss whose terminal is a victory": row_edit(set_fields(outcome="loss", terminal_reason="victory"),
                                                           lane="dx-rs-10x"),
            "an incomplete with a terminal": row_edit(set_fields(outcome="incomplete", censor_reason="turn_cap",
                                                                 terminal_reason="death")),
            "an incomplete with no reason": row_edit(set_fields(outcome="incomplete", censor_reason=None,
                                                                terminal_reason=None)),
            "an incomplete with another reason": row_edit(set_fields(outcome="incomplete", censor_reason="run_cap",
                                                                     terminal_reason=None)),
            "a cap censor with a detail": row_edit(set_fields(outcome="incomplete", censor_reason="turn_cap",
                                                              terminal_reason=None,
                                                              censor_detail=dict(CAPACITY_DETAIL))),
            "a Ruling-2 censor without a detail": row_edit(set_fields(outcome="incomplete", censor_reason="capacity",
                                                                      terminal_reason=None)),
            "a Ruling-2 detail detail_key rejects": row_edit(set_fields(
                outcome="incomplete", censor_reason="capacity", terminal_reason=None,
                censor_detail={"group": "hand", "required": 10, "capacity": 10})),
            "a Ruling-2 detail of the other reason": row_edit(set_fields(
                outcome="incomplete", censor_reason="issued_combat_cards", terminal_reason=None,
                censor_detail=dict(CAPACITY_DETAIL))),
            "a Ruling-2 detail with an extra key": row_edit(set_fields(
                outcome="incomplete", censor_reason="capacity", terminal_reason=None,
                censor_detail={**CAPACITY_DETAIL, "seed": 1})),
            # the arm output is its one summary (fix round 1, minor: one read)
            "an extra file in an arm output": damaged(lambda env: (cb.entry_output_path(
                env.header, "recipe-eval", "dx-rs-10x", cb.job_id("dx-rs-10x", "boss")) / "extra.json").write_text(
                "{}")),
            # faults
            "a job that failed": {"record": lambda lane, label: {"status": "failed"}
                                  if (lane, label) == ("dx-rs-s1", "boss") else {}},
            "a job that timed out": {"record": lambda lane, label: {"status": "failed", "timed_out": True}
                                     if (lane, label) == ("dx-rs-10x", "boss") else {}},
        }
        with self.h_env() as env:  # the undamaged evidence passes
            self.current = env
            self.arms(env)
            code, out, err = self.headroom(env)
            self.assertEqual((code, out["verdict"]), (dx.EXIT_OK, "PASS"), err)
        for name, options in cases.items():
            with self.subTest(name), self.h_env() as env:
                self.current = env
                options = dict(options)
                damage = options.pop("damage", None)
                self.arms(env, **options)
                if damage is not None:
                    damage(env)
                code, out, err = self.headroom(env)
                self.assertEqual(code, dx.EXIT_VOID, err)
                self.assertIsNone(out)
                self.assertFalse(dx.headroom_path(env.plan, smoke=False).exists())

    def test_headroom_flip_61_to_62(self):
        """Fix round 1 (I2): at 1,024 cases a 10x boss row censored by Ruling 2 (W10 - W1 = 61, FAIL) rewritten as a
        win with its censor fields dropped would make 62 and PASS. The row's null terminal, or the producer's counts
        and tallies still showing the censor, make it VOID."""
        cases = {f"rs129/run-{i:04d}/fight-001": {"act": 1, "kind": "boss", "panel_index": i} for i in range(1024)}
        ids = sorted(cases, key=lambda cid: cases[cid]["panel_index"])
        panel = {"panel": "RS-129", "panel_sha256": "5" * 64, "cases": 1024}

        def summary(player: str, outcome_of) -> dict:
            rows = {cid: _row({"panel_index": k, "shard": "rs-000", "local": k, **cases[cid]}, outcome_of(k))
                    for k, cid in enumerate(ids)}
            counts = {word: sum(row["outcome"] == word for row in rows.values())
                      for word in recipe_eval_entry.OUTCOME_WORDS}
            out = {"schema": recipe_eval_entry.SCHEMA_V2, "result": "complete", "panel": "RS-129",
                   "player": "student" if player == "s1" else "teacher", "manifest_sha256": "5" * 64,
                   "kinds": ["boss"], "panel_cases": 1024, "learner_revision": G_1, "dirty": False,
                   "gym_revision": run_cases.RS129_GYM_REVISION, "counts": {"cases": 1024, **counts},
                   **censor.tallies(rows.values()), "counts_by_kind": {"boss": {"cases": 1024, **counts}},
                   "cases": rows, "provenance": {"panel_size": 1024, "rules_epoch": "gym-1.2.9"}}
            if player == "s1":
                out.update(checkpoint_sha256=S1CK)
                out["provenance"]["student"] = {"training_summary_sha256": S1_SUMMARY}
            else:
                out.update(teacher="onemove-10x-v2", teacher_config_sha256=rb.SCFG, seed=2026121402,
                           teachers_sha256=dx.TEACHERS_SHA256)
            return out

        s1 = summary("s1", lambda k: ("win",) if k < 400 else ("loss",))
        teacher = summary("10x", lambda k: ("win",) if k < 461 else (
            ("incomplete", "capacity", CAPACITY_DETAIL) if k == 461 else ("loss",)))

        def score(teacher_summary) -> dict:
            rows = {"s1": dx._arm_summary(s1, "s1", "s1", "boss", panel, cases, G_1),
                    "10x": dx._arm_summary(teacher_summary, "10x", "10x", "boss", panel, cases, G_1)}
            return dx.headroom_score(rows, cases)

        honest = score(teacher)
        self.assertEqual((honest["w10"] - honest["w1"], honest["a"], honest["b"]), (61, 61, 0))
        self.assertEqual(dx.headroom_verdict(honest["w10"], honest["w1"], honest["a"], honest["b"]), "FAIL")
        self.assertEqual(honest["arms"]["10x"]["censored_by_detail"], {"capacity:hand": 1})
        self.assertEqual(dx.headroom_verdict(462, 400, 62, 0), "PASS")  # what the flip would buy
        flipped = ids[461]

        def forged(**fields) -> dict:
            out = json.loads(json.dumps(teacher))
            row = out["cases"][flipped]
            row.update(outcome="win", censor_reason=None, **fields)
            row.pop("censor_detail")
            return out

        refit = forged(terminal_reason="victory")
        counts = {word: sum(row["outcome"] == word for row in refit["cases"].values())
                  for word in recipe_eval_entry.OUTCOME_WORDS}
        null_terminal = forged()
        null_terminal.update(counts={"cases": 1024, **counts}, counts_by_kind={"boss": {"cases": 1024, **counts}},
                             **censor.tallies(refit["cases"].values()))
        for name, document in (("a null terminal, the aggregates still showing the censor", forged()),
                               ("a victory terminal, the aggregates still showing the censor", refit),
                               ("a null terminal, the aggregates refitted", null_terminal)):
            with self.subTest(name), self.assertRaises(rss.StepsError):
                score(document)

    def test_headroom_reads_each_summary_once(self):
        """Fix round 1 (minor): each arm summary is read once, through the trusted root, and that read is parsed;
        the supervisor's digest walk never re-reads it."""
        with self.h_env() as env:
            self.arms(env)
            leaf, walk = [], []
            real_leaf, real_sha = ei._read_leaf, cb._sha256_file

            def counting_leaf(fd, name, what):
                leaf.append((what, name))
                return real_leaf(fd, name, what)

            def counting_sha(path):
                walk.append(Path(path))
                return real_sha(path)

            with patch.object(ei, "_read_leaf", counting_leaf), patch.object(cb, "_sha256_file", counting_sha):
                code, _, err = self.headroom(env)
            self.assertEqual(code, dx.EXIT_OK, err)
            summaries = sorted(what for what, name in leaf if name == "summary.json" and what.startswith("job dx-rs-"))
            self.assertEqual(summaries, sorted(f"job {cb.job_id(lane, label)} output"
                                               for lane in ("dx-rs-s1", "dx-rs-10x") for label in ("boss", "elite")))
            self.assertFalse([path for path in walk if path.parent.name == "eval"])

    def test_headroom_document(self):
        with self.h_env() as env:
            self.arms(env)
            code, out, err = self.headroom(env)
            self.assertEqual(code, dx.EXIT_OK, err)
            path = dx.headroom_path(env.plan, smoke=False)
            self.assertEqual(path, env.root / "artifacts/development/neural-combat/distill/gym-1.2.9/distill-10x/"
                                              "gates/headroom.json")
            stored = path.read_bytes()
            self.assertEqual(json.loads(stored), out)
            self.assertEqual(out["panel_sha256"], sha(env.manifest.read_bytes()))
            self.assertEqual((out["panel"], out["cases"], out["g_run"]), ("RS-129", 12, G_1))
            for player, lane in (("s1", "dx-rs-s1"), ("10x", "dx-rs-10x")):
                arm = out["arms"][player]
                self.assertEqual(arm["lane"], lane)
                self.assertEqual(arm["jobs"], {jid: nr.load_job(jid)[1] for jid in
                                               (cb.job_id(lane, "boss"), cb.job_id(lane, "elite"))})
            self.assertEqual((out["w10"], out["w1"], out["a"], out["b"]), (10, 2, 8, 0))
            self.assertEqual(out["p_value"], standard_results.mcnemar_exact(8, 0))
            self.assertEqual(out["verdict"], "PASS")
            s1 = out["arms"]["s1"]
            self.assertEqual((s1["wins"], out["arms"]["10x"]["wins"]), (2, 10))
            self.assertEqual(s1["outcomes"], {"win": 2, "loss": 8, "escaped": 0, "incomplete": 2})
            self.assertEqual(s1["censored_by_reason"], {"capacity": 1, "turn_cap": 1})
            self.assertEqual(s1["censored_by_detail"], {"capacity:hand": 1})
            self.assertEqual(out["arms"]["10x"]["censored_by_reason"], {})
            cells = out["arms"]["10x"]["wins_by_act_kind"]
            self.assertEqual(set(cells), {"act 1 boss", "act 1 elite", "act 2 boss", "act 2 elite"})
            self.assertEqual({name: cell["cases"] for name, cell in cells.items()},
                             {"act 1 boss": 4, "act 1 elite": 3, "act 2 boss": 3, "act 2 elite": 2})
            self.assertEqual(sum(cell["wins"] for cell in cells.values()), 10)
            # Never overwritten.
            code, again, err = self.headroom(env)
            self.assertEqual((code, again), (dx.EXIT_VOID, None), err)
            self.assertEqual(path.read_bytes(), stored)
            # Only the scheduled manifest path.
            other = env.base / "copy"
            shutil.copytree(env.manifest.parent, other)
            path.unlink()
            self.assertEqual(env.call("headroom", "--manifest", str(other / "manifest.json"))[0], dx.EXIT_VOID)
            self.assertFalse(path.exists())
        with self.h_env() as env:  # valid evidence below the rule: FAIL, exit 5, still documented
            self.arms(env, fail_outcomes)
            code, out, err = self.headroom(env)
            self.assertEqual(code, dx.EXIT_FAIL, err)
            self.assertEqual((out["w10"], out["w1"], out["a"], out["b"], out["verdict"]), (6, 6, 0, 0, "FAIL"))
            self.assertEqual(json.loads(dx.headroom_path(env.plan, smoke=False).read_text()), out)

    def test_headroom_document_has_no_seeds_or_records(self):
        with self.h_env() as env:
            self.arms(env)
            code, out, err = self.headroom(env)
            self.assertEqual(code, dx.EXIT_OK, err)
            with env.facts():
                panel = recipe_eval_entry.load_panel(env.manifest, expected_epoch="gym-1.2.9")
            numbers = {job["environment_seed"] for job in panel["jobs"]} | {rss.ROLLOUT_SEED, 2026121402}
            texts = {job["entry"]["recipe"]["record_sha256"] for job in panel["jobs"]}
            records = []
            for output in env.outputs:
                provenance = json.loads((output / "summary.json").read_text())["provenance"]
                numbers |= set(provenance["run_seeds"])
                texts |= set(provenance["records"].values())
                records += [path.read_bytes() for path in (output / "records").iterdir()]
            self.assertTrue(numbers and texts and records)
            document = dx.headroom_path(env.plan, smoke=False).read_bytes()
            for leaf in leaves(json.loads(document)):
                self.assertNotIn(leaf, numbers)
                if isinstance(leaf, str):
                    self.assertFalse(any(text in leaf for text in texts), leaf)
                    self.assertFalse(any(str(number) in leaf for number in numbers), leaf)
            for record in records:
                self.assertNotIn(record, document)
            self.assertNotIn(b"seed", document)

    def test_collection_handoff(self):
        def spec_col(env):
            code, out, err = env.call("spec", "dx-col")
            dx.spec_path(env.plan, "dx-col").unlink(missing_ok=True)
            return code, out, err

        with self.h_env(earlier=True) as env:
            self.arms(env)
            path = dx.headroom_path(env.plan, smoke=False)
            code, _, err = spec_col(env)  # no document
            self.assertEqual(code, dx.EXIT_STOP, err)
            self.assertIn("headroom", err)
            self.assertEqual(self.headroom(env)[0], dx.EXIT_OK)
            stored = path.read_bytes()
            reads = []
            real = dx.derive_headroom

            def derive(facts, manifest, **options):
                reads.append(Path(manifest))
                return real(facts, manifest, **options)

            with patch.object(dx, "derive_headroom", derive):
                code, out, err = env.call("spec", "dx-col")
            self.assertEqual(code, dx.EXIT_OK, err)  # proceeds: the PASS document is H re-derived
            self.assertEqual(reads, [dx.manifest_path(env.plan, smoke=False)])
            self.assertEqual(out["headroom"]["verdict"], "PASS")
            self.assertEqual(out["headroom"]["sha256"], sha(stored))
            self.assertTrue(dx.spec_path(env.plan, "dx-col").exists())
            dx.spec_path(env.plan, "dx-col").unlink()
            document = json.loads(stored)
            jid = cb.job_id("dx-rs-s1", "boss")

            def other_job(doc):
                jobs = doc["arms"]["s1"]["jobs"]
                jobs["dx-rs-s1.boss.a2"] = jobs.pop(jid)

            edits = {
                "an edited W10": lambda doc: doc.update(w10=11),
                "an edited job record SHA": lambda doc: doc["arms"]["s1"]["jobs"].update({jid: "0" * 64}),
                "another panel": lambda doc: doc.update(panel_sha256="1" * 64),
                "other jobs": other_job,
                "a dropped field": lambda doc: doc.pop("p_value"),
            }
            for name, edit in edits.items():
                with self.subTest(name):
                    doc = json.loads(stored)
                    edit(doc)
                    path.write_text(dx.spec_text(doc))
                    code, _, err = spec_col(env)
                    self.assertEqual(code, dx.EXIT_VOID, err)
            with self.subTest("the same content, reformatted"):
                path.write_text(json.dumps(document))
                self.assertEqual(spec_col(env)[0], dx.EXIT_VOID)
            with self.subTest("a duplicate key"):
                path.write_text(dx.spec_text(document)[:-2] + ', "verdict": "PASS"}\n')
                self.assertEqual(spec_col(env)[0], dx.EXIT_VOID)
            with self.subTest("a FIFO at the document's path: VOID, never a blocked read"):
                path.unlink()
                os.mkfifo(path)
                previous = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("blocked")))
                signal.alarm(20)
                try:
                    code, _, err = spec_col(env)
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, previous)
                self.assertEqual(code, dx.EXIT_VOID, err)
                self.assertIn("not a regular file", err)
                path.unlink()
            with self.subTest("a symlink to the document: VOID"):
                real = path.with_name("real.json")
                real.write_bytes(stored)
                path.symlink_to(real)
                self.assertEqual(spec_col(env)[0], dx.EXIT_VOID)
                path.unlink()
                real.unlink()
            with self.subTest("a directory at the document's path: VOID"):
                path.mkdir()
                self.assertEqual(spec_col(env)[0], dx.EXIT_VOID)
                path.rmdir()
            with self.subTest("absent again: STOP"):
                self.assertEqual(spec_col(env)[0], dx.EXIT_STOP)
            with self.subTest("the document intact, an arm's evidence changed since"):
                path.write_bytes(stored)
                self.assertEqual(spec_col(env)[0], dx.EXIT_OK)
                summary = cb.entry_output_path(env.header, "recipe-eval", "dx-rs-10x",
                                               cb.job_id("dx-rs-10x", "elite")) / "summary.json"
                summary.write_text(summary.read_text() + " ")
                self.assertEqual(spec_col(env)[0], dx.EXIT_VOID)
            self.assertFalse(dx.spec_path(env.plan, "dx-col").exists())
        with self.h_env(earlier=True) as env:  # a FAIL: exit 6; the same FAIL edited to PASS: exit 2
            self.arms(env, fail_outcomes)
            self.assertEqual(self.headroom(env)[0], dx.EXIT_FAIL)
            path = dx.headroom_path(env.plan, smoke=False)
            stored = path.read_bytes()
            code, _, err = spec_col(env)
            self.assertEqual(code, dx.EXIT_STOP, err)
            self.assertIn("FAIL", err)
            path.write_text(dx.spec_text({**json.loads(stored), "verdict": "PASS"}))
            self.assertEqual(spec_col(env)[0], dx.EXIT_VOID)
            self.assertFalse(dx.spec_path(env.plan, "dx-col").exists())
        with self.h_env(earlier=True) as env:  # the smoke's document is no PASS document for dx-col
            self.arms(env)
            self.assertEqual(self.headroom(env)[0], dx.EXIT_OK)
            path = dx.headroom_path(env.plan, smoke=False)
            document = json.loads(path.read_text())
            path.write_text(dx.spec_text({**document, "verdict": "SMOKE"}))
            self.assertEqual(spec_col(env)[0], dx.EXIT_VOID)

    def test_headroom_smoke(self):
        def smoke_env(env):
            env.play("dx-smoke-rec")
            output = cb.entry_output_path(env.header, "rollout-chunk", "dx-smoke-rec", "dx-smoke-rec.c-000.a1")
            self.build_panel(env, [output], smoke=True)

        with self.env() as env:
            smoke_env(env)
            self.arms(env, smoke_outcomes, smoke=True)
            # Without --smoke: RS-129's lanes are not closed and the manifest is not RS-129.
            self.assertEqual(env.call("headroom", "--manifest", str(env.manifest))[0], dx.EXIT_VOID)
            code, out, err = self.headroom(env, smoke=True)
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual((out["panel"], out["cases"], out["verdict"]), ("RS-129-smoke", 7, "SMOKE"))
            self.assertEqual((out["w10"], out["w1"], out["a"], out["b"]), (5, 2, 3, 0))
            self.assertEqual({player: arm["lane"] for player, arm in out["arms"].items()},
                             {"s1": "dx-smoke-eval", "10x": "dx-smoke-eval"})
            self.assertEqual(sorted(out["arms"]["10x"]["jobs"]), ["dx-smoke-eval.10x-boss.a1",
                                                                  "dx-smoke-eval.10x-elite.a1"])
            path = dx.headroom_path(env.plan, smoke=True)
            self.assertEqual(path.name, "headroom-smoke.json")
            self.assertEqual(json.loads(path.read_text()), out)
            self.assertFalse(dx.headroom_path(env.plan, smoke=False).exists())
            self.assertEqual(self.headroom(env, smoke=True)[0], dx.EXIT_VOID)  # never twice
        for name, options in {
                "a teacher at another seed": {"edit": lambda lane, label, summary: summary.update(seed=7)
                                              if label == "10x-boss" else None},
                "a win with a censor": {"edit": lambda lane, label, summary: next(iter(
                    summary["cases"].values())).update(outcome="win", censor_reason="fight_cap")
                    if label == "s1-elite" else None}}.items():
            with self.subTest(name), self.env() as env:
                smoke_env(env)
                self.arms(env, smoke_outcomes, smoke=True, **options)
                self.assertEqual(self.headroom(env, smoke=True)[0], dx.EXIT_VOID)
                self.assertFalse(dx.headroom_path(env.plan, smoke=True).exists())


class ConstantsTests(unittest.TestCase):
    def test_pinned_values(self):
        self.assertEqual((dx.PROJECT_CAP, dx.M2_REPLAY_RESERVE, dx.RECORD_FACTOR), (205.0, 53.8, 1.06))
        self.assertEqual(dx.LANE_ORDER, ("dx-gated", "dx-smoke-rec", "dx-smoke-eval", "dx-rss", "dx-rs-s1",
                                         "dx-rs-10x", "dx-col"))
        self.assertEqual(dx.C11, {"dx-rss": (82, 5.0), "dx-col": (328, 5.0)})
        self.assertEqual(dx.M2_REPLAY_RESERVE, dx.RESERVATIONS["dx-rs-s1"] + dx.RESERVATIONS["dx-rs-10x"])
        self.assertEqual((dx.POLICY28, dx.S1CK, dx.S1_SUMMARY), (POLICY28, S1CK, S1_SUMMARY))
        self.assertEqual(dx.S1CK, rss.S1CK)
        self.assertEqual(dx.TEACHERS_SHA256, sha((REPO / rss.TEACHERS).read_bytes()))
        self.assertEqual(dx.ASCENSION, full.ASCENSION)
        self.assertEqual((dx.EXIT_OK, dx.EXIT_VOID, dx.EXIT_STOP), (pl.EXIT_OK, pl.EXIT_ERROR, pl.EXIT_STOP))


if __name__ == "__main__":
    unittest.main()
