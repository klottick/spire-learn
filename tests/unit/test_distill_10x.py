"""DISTILL-10X M1 and M2: the host controller (``scripts/neural/distill_10x.py``) and its evidence contracts.

Every test works in temporary roots under ``~/scratch/spire-learn/tmp``: a gated root (the ledger header's root, clean
at ``G_1`` through ``run_search_steps._TEST_IO``, or a real temporary git checkout for the clean-shell runbook test), a
separate controller root (``epoch_import._ROOT``) and the supervisor state (``native_registry._TEST_STATE_DIR``) with
a real ledger raised to 800 core-h. Host job records and their outputs are written as the supervisor writes them, and
the printed ledger commands run through ``cpu_budget.main``. No container runs. Stdlib only.
"""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import copy
from fractions import Fraction
import hashlib
import inspect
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
import textwrap
import unittest
from unittest.mock import patch

from scripts.neural import cpu_budget as cb
from scripts.neural import distill_10x as dx
from scripts.neural import distill_label_entry as label
from scripts.neural import distill_train_entry
from scripts.neural import full_run_entry as full
from scripts.neural import gated_tests_entry
from scripts.neural import native_registry as nr
from scripts.neural import pg_long as pl
from scripts.neural import recipe_eval_entry
from scripts.neural import run_search_steps as rss
from scripts.neural import runtime_container as rc
from scripts.neural import search_teacher_entry as teacher_entry
from scripts.neural import standard_results
from scripts.neural import student_eval_entry
from spire_learn.neural import censor
from spire_learn.neural import distill_train
from spire_learn.neural import epoch_import as ei
from spire_learn.neural import rollout_batch as rb
from spire_learn.neural import run_cases
from spire_learn.neural import run_recipes
from spire_learn.neural.config import load_distill_config
from spire_learn.neural.gym_contracts import PINNED_CONTRACT
from tests.unit import test_distill_label_runcases as label_tests
from tests.unit import test_epoch_import as epoch_tests
from tests.unit import test_full_run_entry as run_tests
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
        self.stack.enter_context(patch.object(dx, "M1_REVISION", G_1))  # M1's evidence revision is the fixture's G_1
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

            # M2 (Task 8; fix 1's G_RUN): the M2 part's dx is M1's with G_1 replaced by G_RUN (M2's latest pin, G_3
            # after a replay's pin move, else G_2), and runs `dx spec dx2-gated` from the same clean shell. This
            # ledger holds no M1 lane, so the controller, reached at G_RUN, STOPs on M1's evidence (dx-rss unsettled
            # at G_1) and writes nothing.
            setup = text.split("## M2 shell setup", 1)[1]
            m2, pick = re.findall(r"```bash\n(.*?)```", setup, re.S)[:2]
            self.assertEqual(m2, block.replace("G_1", "G_RUN").replace(
                "the merge SHA recorded at R0", "the latest M2 pin recorded at M2-R0: G_3 if recorded, else G_2"))
            spec2 = state / "state/specs/dx2-gated.json"
            after_m1 = (state / cb.LEDGER_NAME).read_bytes()

            def run2(env: dict) -> subprocess.CompletedProcess:
                return subprocess.run(["bash", "--noprofile", "--norc", "-c", m2 + "\ndx spec dx2-gated"], env=env,
                                      cwd=base, capture_output=True, text=True, timeout=120)

            unset = run2({"HOME": str(home), "PATH": os.environ["PATH"], "G_1": head, "G_2": head})
            self.assertNotEqual(unset.returncode, 0)
            self.assertIn("set G_RUN to the latest M2 pin recorded at M2-R0: G_3 if recorded, else G_2", unset.stderr)
            other = run2({"HOME": str(home), "PATH": os.environ["PATH"], "G_RUN": "0" * 40})
            self.assertEqual(other.returncode, dx.EXIT_VOID, other.stderr)  # $G is not clean at that G_RUN
            # The later-shell pick: G_3 when it is recorded, else G_2.
            self.assertEqual(pick, 'G_RUN="$(cat ~/scratch/spire-learn/distill-10x/G_3 2>/dev/null '
                                   '|| cat ~/scratch/spire-learn/distill-10x/G_2)"\n')
            pins = home / "scratch/spire-learn/distill-10x"
            pins.mkdir(parents=True)
            for name, wanted in (("G_2", "2" * 40), ("G_3", "3" * 40)):
                (pins / name).write_text(wanted + "\n")
                picked = subprocess.run(["bash", "--noprofile", "--norc", "-c", pick + 'printf %s "$G_RUN"'],
                                        env={"HOME": str(home), "PATH": os.environ["PATH"]}, capture_output=True,
                                        text=True, timeout=60, check=True)
                self.assertEqual(picked.stdout, wanted, name)
            reached = run2({"HOME": str(home), "PATH": os.environ["PATH"], "G_RUN": head})
            self.assertEqual(reached.returncode, dx.EXIT_STOP, reached.stderr)
            self.assertIn("lane dx-rss is not admitted, not closed", reached.stderr)
            self.assertEqual(reached.stdout, "")
            self.assertFalse(spec2.exists())
            self.assertEqual((state / cb.LEDGER_NAME).read_bytes(), after_m1)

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


# == DISTILL-10X M2 Task 6: the M2 lanes, the booking forecast, the collection, labels, dataset and admission ==========

G_2 = "b2" * 20
# M2's lanes after a dx2-lab that settled normally: the resume lanes (fix 2) are skipped.
M2_NORMAL = tuple(lane for lane in dx.M2_ORDER if lane not in dx.RESUME_LANES)
# M1's seven stored lane specs as the fixture walk writes them, with the temporary base path replaced by ``$BASE``:
# SHA-256 computed at cada1af (``git archive cada1af`` into ~/scratch, the same walk) before Task 6's first edit.
M1_GOLDENS = {
    "dx-gated": "282ce4e2839951e49f5c8bd4c353898ae4f2170a3d177d2ca7c0919204930a0b",
    "dx-smoke-rec": "7b5a7c7591bece6461771ad376651b40d6da2891d8e1824158968782ec3d3967",
    "dx-smoke-eval": "4df8ee5b9668cf030f368969aaec99c4c78cdb29a1aeaca40561e04c30cba58f",
    "dx-rss": "12566adbd5446df0671a8755e4a7dafbe777d3788aebd0ae841eee6c94de9a4b",
    "dx-rs-s1": "f1bdd74a2ad17887868221d36278ce86e05c9b785845e611a36e3b6c843ed29c",
    "dx-rs-10x": "026ceca9cc72a096ac97f4ce3f8de8fbfadf911517d2a7b7039b75879b0e82bf",
    "dx-col": "358868bf55d9e31060db9b0792a3f50f80aaf0246f87d1b136c20733e60d32b1",
}
# M2's fourteen stored lane specs as the fixture walk (``walk2`` inside ``m2_fakes``) writes them, with the temporary
# base path replaced by ``$BASE``: SHA-256 computed at 2e6384f (fix 2's base) before fix 2's first edit.
M2_GOLDENS = {
    "dx2-gated": "62ac94780e2ced8d0c1e5edfee76b17ec238bf6cfcbf48859cadb26597f81932",
    "dx2-smoke-rec": "759a16ba62682c5535aeec88119c25d27d4d76e3f50fadf35ca7add6450895f1",
    "dx2-smoke-lab": "be1f302772cafde41e43566a48fc53092fe44024d8cd3347ac9ed0f4ea201229",
    "dx2-smoke-train": "615162149e53ef8600cb6456f0a8ea3630472f6566dafe644d833a5c2dbe161f",
    "dx2-smoke-rep": "d6d411b4e011ec6f8a6a1c4175aaede6e8add5d2950e87c19ac2c3c88b1f296e",
    "dx2-rs-s1": "93da8a221f08a1738a23b4895587f417c6fa7681ee2e39abb97b7c26f3876fa9",
    "dx2-rs-10x": "de824f18cb401f1e424a5ce4449a3681f042e0e97f4ead21e77182b69bf2f0fb",
    "dx2-lab1": "cfca3bba93c74a31a006f033b7fb9a9f152c7e40e7f24510c2dbd80ba048992a",
    "dx2-lab": "4df96243b60fe502c657dd78234054788044e513b1f301bbb027fa31174a01c2",
    "dx2-train": "875bab3cb2ab0dad62f3cdc9fdec66473c0185b91c8f3f9efb524f72a4b31ca0",
    "dx2-rs-s1b": "7c6961c6b1a6d5240e844202625f3cdfa9792d41db1df4706bc624a64a8d0811",
    "dx2-rep-s1": "cac4457fa9d7b42fbd1b44c3934f44103d036fe53c102675265e2be49a7283fc",
    "dx2-rep-s1b": "f56ea4f2f28b4ff8fc3895c01d29a50f1d6bde39023c2d13cd45e4e1fc2538b2",
    "dx2-rep-10x": "053a995f2adfe042e77d9b5e648334cc6a3ae2016ae8ef0857e1f8f64dbf2dce",
}
# The lanes whose own prerequisite is Task 7's (the smoke and the gate documents): they stand met here.
TASK7_LANES = ("dx2-rs-s1", "dx2-rep-s1", "dx2-rep-s1b", "dx2-rep-10x")


def dx_split(index: int) -> str:
    return "validation" if index % 4 == 1 else "train"


class _Parsed(Exception):
    pass


def parse_main(main, argv: list[str]):
    """The namespace an entry's ``main`` parses ``argv`` into, without running it (its own parser)."""
    real = argparse.ArgumentParser.parse_args

    def capture(self, args=None, namespace=None):
        raise _Parsed(real(self, args, namespace))

    with patch.object(argparse.ArgumentParser, "parse_args", capture):
        try:
            main(argv)
        except _Parsed as parsed:
            return parsed.args[0]
    raise AssertionError("the entry never parsed its argv")


def fake_s1(text, *args, **kwargs) -> dict:
    """``full_run_entry.resolve_student`` standing in for the pinned S1 (the labeller's mixed player's receipt)."""
    return {"checkpoint": f"{text}/checkpoint-best", "checkpoint_digest": {"sha256": S1CK, "files": {}},
            "checkpoint_sha256": S1CK, "training_summary_sha256": S1_SUMMARY, "chosen_step": 1,
            "chosen_name": "checkpoint-best"}


class M2Env(Env):
    """``Env`` with M2's revision ``G_2``: M2 lanes' records run at ``G_2``, M1's at ``G_1``; the gated root holds
    the S1b configs; recording chunks of rounds 34 and 35 carry elite and boss starts over both splits."""

    def __init__(self):
        super().__init__()
        self.plan2 = rss.Plan(root=self.root, state_dir=self.state, g_run=G_2)
        for config in (dx.S1B_CONFIG, dx.S1B_SMOKE_CONFIG):
            (self.root / config).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / config, self.root / config)

    def call2(self, *argv) -> tuple[int, dict | None, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = dx.main(["--state-dir", str(self.state), "--g-run", G_2, *argv])
        text = out.getvalue()
        return code, (json.loads(text) if text.strip() else None), err.getvalue()

    @contextlib.contextmanager
    def facts2(self):
        with rss.bind_root(self.root):
            yield pl.Facts(self.plan2)

    def build2(self, lane: str):
        with self.facts2() as facts:
            return dx.build_lane(self.plan2, facts, lane, facts.lanes())

    def record(self, lane: str, job: dict, **options) -> dict:
        options.setdefault("revision", G_2 if lane.startswith("dx2-") else G_1)
        return super().record(lane, job, **options)

    def output_for(self, job: dict, *, fights=smoke_fights, edit=None):
        if job["kind"] == "rollout-chunk" and int(flag(job["args"], "--round")) in (34, 35):
            return self.recording_output(job, revision=G_1 if int(flag(job["args"], "--round")) == 34 else G_2)
        if job["kind"] in ("label-chunk", "distill-train") or (
                job["kind"] == "rollout-chunk" and int(flag(job["args"], "--round")) == dx.REPORT_ROUND):
            return self.trivial_output(job)
        return super().output_for(job, fights=fights, edit=edit)

    def recording_output(self, job: dict, *, revision: str):
        first, count = runs_of(job)
        round_index = int(flag(job["args"], "--round"))

        def build(output: Path) -> None:
            cases_tests.write_chunk(output.parent, output.name, first=first, count=count, round_index=round_index,
                                    fights=label_tests.dx_fights, splits=dx_split, sample=True, policy=POLICY28,
                                    student=S1_SUMMARY, checkpoint=S1CK)
            path = output / "summary.json"
            summary = json.loads(path.read_text())
            summary["provenance"].update(
                rules_epoch="gym-1.2.9", combat_player="student",
                learner={"revision": revision, "dirty": False, "dirty_paths": [], "source": "runner"},
                stage2={"policy_summary_sha256": POLICY28, "round": round_index, "sample": True},
                run_seeds=[full.stage2_train_seed("ironclad", round_index, i) for i in range(first, first + count)])
            path.write_text(json.dumps(summary))
        return build

    def label_output(self, index: int, *, smoke: bool, manifest: Path | None = None, seed: int | None = None):
        """A label chunk of shard ``index`` as ``distill_label_entry.run_chunk`` writes it (its Gym, numpy and torch
        faked), of the scheduled collection (or ``manifest``), the pinned teacher and S1 as the mixed player."""
        manifest = dx.collection_manifest(self.plan2, smoke=smoke) if manifest is None else manifest

        def build(output: Path) -> None:
            args = label_tests.chunk_args(
                manifest, str(self.plan2.s1), (index, 1), teacher=dx.TEACHER,
                seed=(dx.SMOKE_LABEL_SEED if smoke else dx.LABEL_SEED) if seed is None else seed,
                mixed_every=label.MIXED_EVERY, roundtrip_every=label.ROUNDTRIP_EVERY,
                case_limit=dx.SMOKE_CASE_LIMIT if smoke else None, run_cases_sha256=sha(manifest.read_bytes()),
                drop_fault_censored=not smoke)
            with label_tests.labelling(), \
                    patch.object(teacher_entry, "_teacher",
                                 return_value=(label_tests.TEACHER, dx.TEACHER_CONFIG_SHA256, False)), \
                    patch.object(full, "resolve_student", fake_s1):
                label.run_chunk(args, output)
        return build

    def train_output(self, dataset_sha: str, **summary_changes):
        """A trainer-shaped warm-started S1b output attesting ``dataset_sha``, the pinned config file and its
        canonical config and S1, with the trainer's own ``dataset`` receipt (``distill_train.open_dataset`` of the
        dataset manifest); ``summary_changes`` override the attested fields."""
        canonical = load_distill_config(REPO / dx.S1B_CONFIG).config_sha256

        def build(output: Path) -> None:
            opened = distill_train.open_dataset(dx.dataset_path(self.plan2, smoke=False)).identity()
            student = epoch_tests.write_native_student(self.root, output.relative_to(self.root).as_posix())
            summary = json.loads((student / "summary.json").read_text())
            summary["run_metadata"] = {"operation": "distill-train", "config_sha256": canonical,
                                       "config_file_sha256": dx.S1B_CONFIG_SHA256,
                                       "dataset_manifest_sha256": dataset_sha}
            summary["provenance"] = {"dataset_manifest_sha256": dataset_sha}
            summary["dataset"] = opened
            for key, value in summary_changes.items():
                summary[key] = {**summary[key], **value}
            (student / "summary.json").write_text(json.dumps(summary, indent=1))
        return build

    def rerecord(self, lane: str, job: dict, **options) -> dict:
        """Replace a job's record and output (the ledger booking stays): a test's forged evidence."""
        jid = cb.job_id(lane, job["label"])
        shutil.rmtree(cb.job_directory(self.header, job["kind"], lane, jid))
        (self.state / cb.JOBS_SUBDIR / f"{jid}.json").unlink()

        class Booked:
            def start_job(self, *args):
                pass

            def end_job(self, *args):
                pass

        with patch.object(self, "ledger", lambda: contextlib.nullcontext(Booked())):
            return self.record(lane, job, **options)

    def lane(self, case: unittest.TestCase, lane: str, *, build_for=None, charge_for=None, close: bool = True):
        """``spec <lane>`` at ``G_2`` and its three printed commands, each job's output ``build_for(job)`` (default
        the trivial one) and charge ``charge_for(job)`` (default ``CHARGE``)."""
        code, out, err = self.call2("spec", lane)
        case.assertEqual(code, dx.EXIT_OK, f"spec {lane}: {err}")
        admit, run, closing = out["commands"]
        self.budget(admit)
        spec = json.loads(Path(flag(run, "--spec")).read_text())
        for job in spec["jobs"]:
            build = build_for(job) if build_for is not None else self.trivial_output(job)
            self.record(lane, job, build=build, charge=charge_for(job) if charge_for is not None else CHARGE)
        if close:
            self.budget(closing)
        return out

    def fail(self, case: unittest.TestCase, lane: str) -> dict:
        """``spec <lane>`` at ``G_2`` and its admission; its first job fails and the supervisor HALTs the ledger on it
        (the lane stays open, its other jobs never booked). Returns the spec's output."""
        code, out, err = self.call2("spec", lane)
        case.assertEqual(code, dx.EXIT_OK, f"spec {lane}: {err}")
        self.budget(out["commands"][0])
        job = out["lane_spec"]["jobs"][0]
        self.record(lane, job, build=self.trivial_output(job), status="failed")
        with self.ledger() as ledger:
            ledger.halt(f"lane {lane}: job {cb.job_id(lane, job['label'])} failed (failed)")
        return out

    def rule(self, out: dict, ruling: str = "test: the user's replay ruling") -> None:
        """The runbook's replay ruling on a failed lane: its printed close-lane, then ``cpu_budget.py clear-halt``."""
        self.budget(out["commands"][2])
        self.budget(["python3.12", "cpu_budget.py", "clear-halt", "--state-dir", str(self.state), "--cap", "700",
                     "--reason", ruling])

    def replay(self, case: unittest.TestCase, lane: str, **options) -> dict:
        """``lane`` fails (``fail``), the user rules (``rule``), then lane ``<lane>-2`` runs as ``lane`` would."""
        self.rule(self.fail(case, lane))
        return self.lane(case, f"{lane}-2", **options)

    def jobs_of(self, lane: str) -> list[dict]:
        return [json.loads(path.read_text()) for path in sorted((self.state / cb.JOBS_SUBDIR).glob(f"{lane}.*.json"))]

    def build_collection(self, *, smoke: bool = False, out: Path | None = None) -> Path:
        """``run_cases_entry.py train --selection elite-boss-v1`` over the collection lane's chunks (a replayed lane's
        replay's)."""
        with self.facts2() as facts:
            lane = dx.effective_lane(facts, dx.COLLECTION_LANES[smoke])
        chunks = [Path(rec["entry_output"]) for rec in self.jobs_of(lane)]
        out = dx.collection_manifest(self.plan2, smoke=smoke).parent if out is None else out
        out.parent.mkdir(parents=True, exist_ok=True)
        run_cases.build_train_shards(chunks, cycle=dx.COLLECTION[smoke][0], out=out,
                                     selection=run_cases.ELITE_BOSS_SELECTION)
        return out / "manifest.json"


def planned_of(manifest: Path) -> dict:
    shards = json.loads(manifest.read_text())["shards"]
    return {split: tuple(block["entries"] for block in shards if block["split"] == split)
            for split in ("train", "validation")}


@contextlib.contextmanager
def m2_fakes(env: M2Env):
    """Every M2 prerequisite stands met (each is tested on its own; the label lanes' returns the fake collection pin)
    and H's PASS at G_1; the collection pins, c1 and the admitted student are fakes, and the dataset manifest
    exists."""
    def pin(plan, *, smoke):
        if smoke:
            shards = [(30000, "train", 3), (30001, "train", 3), (30002, "validation", 2)]
        else:
            entries = [(split, n) for split in ("train", "validation") for n in dx.PLANNED[split]]
            shards = [(20000 + j, split, n) for j, (split, n) in enumerate(entries)]
        return {"manifest": dx.collection_manifest(plan, smoke=smoke), "sha256": ("f" if smoke else "e") * 64,
                "shards": shards}

    student = str(cb.entry_output_path(env.header, "distill-train", "dx2-train", dx.TRAIN_JOB))
    dataset = dx.dataset_path(env.plan2, smoke=False)
    dataset.parent.mkdir(parents=True, exist_ok=True)
    dataset.write_text('{"schema": "fake"}\n')
    with patch.object(dx, "collection_handoff", lambda plan, facts: None), \
            patch.dict(dx.M2_PREREQUISITES, {  # the label lanes' collection check returns the collection it checked
                "dx2-smoke-lab": lambda plan, facts: pin(plan, smoke=True),
                "dx2-lab1": lambda plan, facts: pin(plan, smoke=False),
                "dx2-lab": lambda plan, facts: {"collection_sha256": "e" * 64,
                                                "checked_collection_sha256": "e" * 64}}, clear=True), \
            patch.object(dx, "collection_pin", pin), \
            patch.object(dx, "c1_of", lambda facts: {"job": "dx2-lab1.s-20000.a1", "c1": 39.72,
                                                     "collection_sha256": "e" * 64,
                                                     "charge_cpu_s": 10168.32, "fights": 256, "wall_s": 1462.0}), \
            patch.object(dx, "student_pin", lambda facts: student):
        yield


def walk2(case: unittest.TestCase, env: M2Env, until: str | None = None, *, before=None) -> dict:
    """M1 at G_1 (``walk``), then every M2 lane's ``spec`` at G_2 and its printed commands, up to ``until``;
    ``before(lane)`` runs before each spec. Call inside ``m2_fakes``."""
    walk(case, env)
    env.git.head = G_2
    outs = {}
    for lane in M2_NORMAL:
        if lane == until:
            break
        if before is not None:
            before(lane)
        code, out, err = env.call2("spec", lane)
        case.assertEqual(code, dx.EXIT_OK, f"spec {lane}: {err}")
        outs[lane] = out
        env.run_printed(out)
    return outs


class _M2Case(unittest.TestCase):
    @contextlib.contextmanager
    def env(self):
        env = M2Env()
        try:
            yield env
        finally:
            env.close()


class M1EvidenceTests(_M2Case):
    def test_m1_specs_regenerate_byte_identically(self):
        with self.env() as env:
            walk(self, env)
            for lane in dx.LANE_ORDER:
                with self.subTest(lane=lane):
                    stored = dx.spec_path(env.plan, lane).read_text()
                    self.assertEqual(sha(stored.replace(str(env.base), "$BASE").encode()), M1_GOLDENS[lane])
                    self.assertEqual(dx.spec_text(env.build(lane)[0]), stored)
            env.git.head = G_2  # M2's revision: M1's lanes still regenerate and settle through m1_facts at G_1
            with env.facts2() as facts:
                m1 = dx.m1_facts(facts.plan)
                self.assertEqual((m1.plan.g_run, m1.plan.root, m1.plan.state_dir), (G_1, env.root, env.state))
                for lane in dx.LANE_ORDER:
                    spec, _ = dx._settled(m1, lane)
                    self.assertEqual(sha(dx.spec_text(spec).replace(str(env.base), "$BASE").encode()),
                                     M1_GOLDENS[lane])

    def test_m2_specs_regenerate_byte_identically(self):
        """Fix 2 changes no existing M2 lane's spec: every stored spec of the walk is its 2e6384f golden and
        regenerates byte for byte, and the walk never specs a resume lane."""
        with self.env() as env, m2_fakes(env):
            outs = walk2(self, env)
            self.assertEqual(sorted(outs), sorted(M2_GOLDENS))
            for lane in M2_NORMAL:
                with self.subTest(lane=lane):
                    stored = dx.spec_path(env.plan2, lane).read_text()
                    self.assertEqual(sha(stored.replace(str(env.base), "$BASE").encode()), M2_GOLDENS[lane])
                    self.assertEqual(dx.spec_text(env.build2(lane)[0]), stored)
            for lane in dx.RESUME_LANES:
                self.assertFalse(os.path.lexists(dx.spec_path(env.plan2, lane)))

    def test_m1_evidence_read_at_g1(self):
        with self.env() as env, m2_fakes(env):
            walk(self, env)
            env.git.head = G_2
            with env.facts2() as facts:
                dx.settled(dx.m1_facts(facts.plan), "dx-col")
                with self.assertRaisesRegex(dx.Stop, "dx-col"):  # read at G_2, M1's records are not settled
                    dx.settled(facts, "dx-col")
                with patch.object(dx, "M1_REVISION", "c3" * 20), self.assertRaisesRegex(dx.Stop, "dx-col|dx-rss"):
                    dx.m1_evidence(facts.plan)
            with patch.object(dx, "M1_REVISION", G_2):  # M1's evidence at another revision STOPs every M2 lane
                code, _, err = env.call2("spec", "dx2-gated")
            self.assertEqual(code, dx.EXIT_STOP, err)
            self.assertFalse(dx.spec_path(env.plan2, "dx2-gated").exists())
            def h_fails(plan, facts):
                raise dx.Stop("H is FAIL")

            with patch.object(dx, "collection_handoff", h_fails):  # H's PASS is re-derived for every M2 lane
                self.assertEqual(env.call2("spec", "dx2-gated")[0], dx.EXIT_STOP)
            code, out, err = env.call2("spec", "dx2-gated")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual(out["m1"]["g_1"], G_1)


class M2LaneTests(_M2Case):
    def test_kinds_render(self):
        self.assertEqual({kind: (spec.root, spec.output, spec.output_flag, spec.entry, spec.scopes, spec.gameplay)
                          for kind, spec in cb.KINDS.items() if kind in ("label-chunk", "distill-train")},
                         {"label-chunk": ("distill/gym-1.2.9/distill-10x/label", "label", "--output",
                                          "distill_label_entry.py", ("production",), False),
                          "distill-train": ("distill/gym-1.2.9/distill-10x/train", "train", "--output",
                                            "distill_train_entry.py", ("production",), False)})
        with self.env() as env, m2_fakes(env):
            outs = walk2(self, env, until="dx2-rs-s1b")
            label_job = outs["dx2-lab1"]["lane_spec"]["jobs"][0]
            train = outs["dx2-train"]["lane_spec"]["jobs"][0]
            for lane, job, output in (("dx2-lab1", label_job, "label"), ("dx2-train", train, "train")):
                prepared = cb.Prepared(cb.JobSpec.from_json(job, lane), env.header)
                self.assertEqual(prepared.job_dir, env.root / cb.NEURAL_COMBAT / cb.KINDS[job["kind"]].root / lane
                                 / prepared.job_id)
                self.assertEqual(prepared.entry_output, prepared.job_dir / output)
                self.assertEqual(prepared.runner_argv[prepared.runner_argv.index("--memory") + 1], "24g")
                self.assertNotIn("--gpu", prepared.runner_argv)
            self.assertEqual(cb.job_id("dx2-train", train["label"]), dx.TRAIN_JOB)
            # The student entry's job kind is the registry's.
            self.assertEqual(train["kind"], nr.STUDENT_JOB_KIND)

    def test_generated_commands_parse(self):
        with self.env() as env, m2_fakes(env):
            outs = walk2(self, env)
            self.assertEqual(list(outs), list(M2_NORMAL))
            selectors, kinds = [], set()
            for lane, out in outs.items():
                spec = out["lane_spec"]
                self.assertEqual(json.loads(Path(out["spec_file"]).read_text()), spec)
                self.assertNotIn("spare", spec)
                for command, shell in zip(out["commands"], out["shell"]):
                    self.assertEqual(command[:2], ["python3.12", str(env.root / "scripts/neural/cpu_budget.py")])
                    self.assertEqual(shlex.split(shell), command)
                    args = cb._build_parser().parse_args(command[2:])
                    self.assertEqual((args.command, args.state_dir, args.cap), (command[2], str(env.state), 700.0))
                admit = cb._build_parser().parse_args(out["commands"][0][2:])
                self.assertEqual((admit.name, admit.reservation, admit.stop_censored_at, admit.abandon_cpu_s_per_run),
                                 (lane, out["reservation_core_h"], None, None))
                self.assertEqual(out["forecast"]["lane"], lane)
                for job in spec["jobs"]:
                    with self.subTest(lane=lane, label=job["label"]):
                        prepared = cb.Prepared(cb.JobSpec.from_json(job, lane), env.header)
                        runner = rc.build_parser().parse_args(prepared.runner_argv[2:])
                        entry_args = runner.entry_args[1:] if runner.entry_args[:1] == ["--"] else runner.entry_args
                        kinds.add(job["kind"])
                        self.assertNotIn("--gpu", entry_args)
                        self.check_job(env, lane, job, entry_args, prepared, selectors)
            # dx2-gated runs, serially, the chain test, the trainer and the two re-pin selectors; never the historical
            # gym-1.2.4 label selectors (coordinator ruling, revised).
            self.assertEqual(selectors, ["--distill-10x", "--distill-train", "--repin-129-gym", "--repin-129-censor"])
            self.assertEqual(selectors, list(dx.M2_SELECTORS))
            self.assertEqual(kinds, {"gated-selector", "rollout-chunk", "label-chunk", "distill-train",
                                     "recipe-eval"})

    def check_job(self, env, lane, job, entry_args, prepared, selectors):
        plan = env.plan2
        if job["kind"] == "gated-selector":
            self.assertEqual(len(entry_args), 1)
            self.assertIn(entry_args[0], gated_tests_entry.NATIVE_SUITES)
            selectors.append(entry_args[0])
        elif job["kind"] == "label-chunk":
            smoke = lane == "dx2-smoke-lab"
            args = parse_main(label.main, entry_args)
            self.assertEqual((args.run_cases, args.run_cases_sha256, args.drop_fault_censored),
                             (dx.collection_manifest(plan, smoke=smoke), ("f" if smoke else "e") * 64, not smoke))
            self.assertEqual((args.teacher, args.teachers, args.allow_uncalibrated, args.seed),
                             (dx.TEACHER, env.root / rss.TEACHERS, True, 2026121403 if smoke else 2026121401))
            self.assertEqual((args.mixed_student, args.mixed_checkpoint, args.mixed_every, args.roundtrip_every),
                             (str(plan.s1), None, 5, 50))
            self.assertEqual((args.shards[1], args.case_limit, args.parallel), (1, 4 if smoke else None, 8))
            self.assertEqual(args.output, prepared.job_dir / "label")
        elif job["kind"] == "distill-train":
            smoke = lane == "dx2-smoke-train"
            args = parse_main(distill_train_entry.main, entry_args)
            self.assertEqual((args.config, args.dataset, args.init_student, args.output),
                             (env.root / (dx.S1B_SMOKE_CONFIG if smoke else dx.S1B_CONFIG),
                              dx.dataset_path(plan, smoke=smoke), str(plan.s1), prepared.job_dir / "train"))
            self.assertEqual(job["timeout"], 1800 if smoke else 14400)
        elif job["kind"] == "recipe-eval":
            args = recipe_eval_entry.build_parser().parse_args(entry_args)
            self.assertEqual((args.manifest, args.out),
                             (dx.manifest_path(plan, smoke=False), prepared.job_dir / "eval"))
            if lane == "dx2-rs-10x":
                self.assertEqual((args.teacher, args.seed), (dx.TEACHER, 2026121402))
            else:
                student = str(plan.s1) if lane == "dx2-rs-s1" else str(cb.entry_output_path(
                    env.header, "distill-train", "dx2-train", dx.TRAIN_JOB))
                self.assertEqual((args.student, args.teacher), (student, None))
        else:
            args = full.build_parser().parse_args(entry_args)
            self.assertEqual(args.combat_player, ("student", str(plan.s1)))
            self.assertEqual(args.output, prepared.job_dir / "run")
            if lane == "dx2-smoke-rec":
                self.assertTrue(args.record_replay and args.noncombat_player.sample)
                self.assertEqual((args.round, args.runs, args.seed), (35, (65280, 256), rss.ROLLOUT_SEED))
                return
            self.assertFalse(args.record_replay or args.noncombat_player.sample)
            self.assertNotIn("sample=on", flag(entry_args, "--noncombat-player"))
            self.assertEqual((args.panel, args.round, args.seed, args.parallel), ("stage2-train", 37, 2026120201, 8))
            arm = (dict((label_, arm) for label_, arm, _, _ in dx.SMOKE_REPORT)[job["label"]]
                   if lane == "dx2-smoke-rep" else dx.REPORT_LANES[lane][0])
            search = {"s1": None, "s1-student": ("student", str(plan.s1)), "10x": ("teacher", dx.TEACHER),
                      "s1b": ("student", str(cb.entry_output_path(env.header, "distill-train", "dx2-train",
                                                                  dx.TRAIN_JOB)))}[arm]
            self.assertEqual(args.search_player, search)
            if search is not None:
                self.assertEqual(flag(entry_args, "--search-kinds"), "elite,boss")
            if arm == "10x":
                self.assertEqual(args.teachers, env.root / rss.TEACHERS)

    def test_m2_order(self):
        with self.env() as env, m2_fakes(env):
            def next_refuses(lane):  # before ``lane`` is even specced, the lane after it refuses
                later = M2_NORMAL[M2_NORMAL.index(lane) + 1:]
                if later:
                    code, _, err = env.call2("spec", later[0])
                    self.assertEqual(code, dx.EXIT_STOP, f"{later[0]} before {lane}: {err}")
                    self.assertFalse(dx.spec_path(env.plan2, later[0]).exists())
            walk2(self, env, until="dx2-train", before=next_refuses)
            # A lane admitted (and its job recorded) but not closed still refuses its successor.
            code, out, err = env.call2("spec", "dx2-train")
            self.assertEqual(code, dx.EXIT_OK, err)
            env.run_printed(out, close=False)
            self.assertEqual(env.call2("spec", "dx2-rs-s1b")[0], dx.EXIT_STOP)
            env.budget(out["commands"][2])
            for lane in M2_NORMAL[M2_NORMAL.index("dx2-rs-s1b"):]:
                next_refuses(lane)
                code, out, err = env.call2("spec", lane)
                self.assertEqual(code, dx.EXIT_OK, err)
                env.run_printed(out)
            with env.ledger() as ledger:
                self.assertEqual({name for name in ledger.snapshot()["lanes"] if name.startswith("dx2-")},
                                 set(M2_NORMAL))
            self.assertEqual(env.call2("spec", "dx2-gated")[0], dx.EXIT_STOP)  # lane names are never reused
            self.assertEqual(env.call2("spec", "dx2-nope")[0], dx.EXIT_VOID)  # no such lane

    def test_smoke_disjoint(self):
        def runs(round_index, first, count):
            return {(round_index, index) for index in range(first, first + count)}

        smoke_round, smoke_first, smoke_size, smoke_chunks = dx.RECORDING["dx2-smoke-rec"]
        smoke = runs(smoke_round, smoke_first, smoke_size * smoke_chunks)
        self.assertEqual(smoke, runs(35, 65280, 256))
        smoke_rep = set().union(*(runs(dx.REPORT_ROUND, first, dx.REPORT_CHUNK) for _, _, first, _ in dx.SMOKE_REPORT))
        self.assertEqual(smoke_rep, runs(37, 65280, 24))
        production = {"report": runs(37, 0, dx.REPORT_RUNS),
                      "rs129": runs(run_cases.RS129_ROUND, 0, len(run_cases.RS129_SOURCE_INDICES)),
                      "rs129-smoke": runs(run_cases.RS129_ROUND, run_cases.RS129_SMOKE_INDICES.start,
                                          len(run_cases.RS129_SMOKE_INDICES)),
                      **{lane: runs(r, f, s * c) for lane, (r, f, s, c) in dx.RECORDING.items()
                         if lane != "dx2-smoke-rec"}}
        for name, played in production.items():
            with self.subTest(name=name):
                self.assertFalse(played & smoke)
                self.assertFalse(played & smoke_rep)
        # The smoke's cycle-3 shards and reset ordinals never meet cycle 2's 20000-20038.
        production_ordinals = {2 * 2**20 + j * 256 + local for j in range(39) for local in range(256)}
        smoke_ordinals = {3 * 2**20 + j * 256 + local for j in range(4096) for local in range(256)}
        self.assertFalse(production_ordinals & smoke_ordinals)
        self.assertEqual(run_cases.shard_index(3, 0), 30000)
        self.assertGreater(run_cases.shard_index(3, 0), run_cases.shard_index(2, 38))
        self.assertEqual(run_cases.train_reset_seed(3, 0, 0), run_cases.environment_seed_for(
            "train", replica=201, ordinal=3 * 2**20))
        self.assertEqual((dx.COLLECTION, dx.SMOKE_LABEL_SEED, dx.LABEL_SEED), ({False: (2, 34), True: (3, 35)},
                                                                                2026121403, 2026121401))

    def test_replay_argv_equals_m1(self):
        with self.env() as env, m2_fakes(env):
            walk(self, env)
            env.git.head = G_2
            for m1_lane, m2_lane in (("dx-rs-s1", "dx2-rs-s1"), ("dx-rs-10x", "dx2-rs-10x")):
                m1_jobs = env.build(m1_lane)[0]["jobs"]
                m2_jobs = env.build2(m2_lane)[0]["jobs"]
                self.assertEqual([(job["label"], job["kind"], job["cpus"], job["args"], job["expect"])
                                  for job in m1_jobs],
                                 [(job["label"], job["kind"], job["cpus"], job["args"], job["expect"])
                                  for job in m2_jobs])
                m1_dirs = [cb.job_directory(env.header, job["kind"], m1_lane, cb.job_id(m1_lane, job["label"]))
                           for job in m1_jobs]
                m2_dirs = [cb.job_directory(env.header, job["kind"], m2_lane, cb.job_id(m2_lane, job["label"]))
                           for job in m2_jobs]
                self.assertTrue(all(a != b for a, b in zip(m1_dirs, m2_dirs)))  # only the job directory differs
            self.assertEqual([job["timeout"] for job in env.build2("dx2-rs-10x")[0]["jobs"]], [11820, 4860])
            self.assertEqual([job["timeout"] for job in env.build2("dx2-rs-s1")[0]["jobs"]], [3600, 3600])


# -- a failed M2 lane's one replay (fix 1) ---------------------------------------------------------------------------

class LaneReplayTests(_M2Case):
    def refused(self, env: M2Env, lane: str, text: str) -> None:
        """``spec <lane>`` STOPs, naming ``text``, and writes no spec."""
        path = dx.spec_path(env.plan2, lane)
        before = path.read_bytes() if path.exists() else None
        code, out, err = env.call2("spec", lane)
        self.assertEqual((code, out), (dx.EXIT_STOP, None), err)
        self.assertIn(text, err)
        self.assertEqual(path.read_bytes() if path.exists() else None, before)

    def test_replay_spec(self):
        with self.env() as env, m2_fakes(env):
            walk(self, env)
            env.git.head = G_2
            self.refused(env, "dx2-gated-2", "dx2-gated, which is not admitted, not closed")
            failed = env.fail(self, "dx2-gated")
            self.refused(env, "dx2-gated-2", "dx2-gated, which is open, not closed")  # HALTed, the lane open
            env.budget(failed["commands"][2])
            self.refused(env, "dx2-gated-2", "the ledger is HALTed")  # closed, the ruling not yet recorded
            env.budget(["python3.12", "cpu_budget.py", "clear-halt", "--state-dir", str(env.state), "--reason",
                        "test: the user's replay ruling"])
            self.refused(env, "dx2-gated-3", "replayed at most once")
            code, out, err = env.call2("spec", "dx2-gated-2")
            self.assertEqual(code, dx.EXIT_OK, err)
            # Exactly dx2-gated's spec under the replay's name, at --g-run, with the same reservation and forecast.
            original = failed["lane_spec"]
            self.assertEqual(out["lane_spec"], {**original, "lane": "dx2-gated-2"})
            self.assertEqual(json.loads(dx.spec_path(env.plan2, "dx2-gated-2").read_text()), out["lane_spec"])
            self.assertEqual(out["replay_of"], "dx2-gated")
            self.assertEqual([cb.job_id("dx2-gated-2", job["label"]) for job in out["lane_spec"]["jobs"]],
                             ["dx2-gated-2.distill-10x.a1", "dx2-gated-2.distill-train.a1",
                              "dx2-gated-2.repin-129-gym.a1", "dx2-gated-2.repin-129-censor.a1"])
            admit, run, close = (cb._build_parser().parse_args(command[2:]) for command in out["commands"])
            self.assertEqual((admit.name, admit.reservation, close.name),
                             ("dx2-gated-2", failed["reservation_core_h"], "dx2-gated-2"))
            self.assertEqual(Path(run.spec), dx.spec_path(env.plan2, "dx2-gated-2"))
            self.assertEqual(out["reservation_core_h"], failed["reservation_core_h"])
            self.assertEqual(out["forecast"]["lane"], "dx2-gated")
            # The failed lane's reconciled charge stays in the project commitment C (every dx2-* lane counts).
            with env.facts2() as facts:
                lanes = facts.lanes()
            self.assertEqual(lanes["dx2-gated"]["reconciled_cpu_s"], CHARGE)
            self.assertAlmostEqual(dx.project_commitment(lanes) - dx.project_commitment(
                {name: lane for name, lane in lanes.items() if name != "dx2-gated"}), CHARGE / cb.CORE_H_CPU_S)
            self.assertEqual(out["forecast"]["commitment_core_h"], dx.project_commitment(lanes))
            # A second replay spec, before and after its admission, and a third replay are refused.
            self.refused(env, "dx2-gated-2", "replayed as dx2-gated-2 already")
            env.budget(out["commands"][0])
            self.refused(env, "dx2-gated-2", "replayed as dx2-gated-2 already")
            self.refused(env, "dx2-gated-3", "replayed at most once")
            self.assertEqual(env.call2("spec", "dx2-gated-4")[0], dx.EXIT_VOID)  # no such lane
            self.assertEqual(env.call2("spec", "dx-gated-2")[0], dx.EXIT_VOID)  # M1 lanes have no replay

    def test_runbook_smoke_collection_reads_the_sources_recording(self):
        """M2-R1's build block takes its ``--chunks`` from ``dx sources dx2-smoke-rec``'s ``lane`` and
        ``jobs[0].job``: the replay's recording when ``dx2-smoke-rec`` was replayed, its own otherwise."""
        text = (REPO / "docs/neural-distill-10x.md").read_text().split("# DISTILL-10X M2 runbook (S1b)", 1)[1]
        roots = re.search(r"```bash\n(G=.*?)```", text, re.S).group(1)
        section = text.split("- **M2-R1. The smoke.**", 1)[1].split("- **M2-R2.", 1)[0]
        block = textwrap.dedent(re.search(r"```bash\n(.*?)```", section, re.S).group(1))
        for replayed in (False, True):
            with self.subTest(replayed=replayed), self.env() as env, m2_fakes(env):
                walk(self, env)
                env.git.head = G_2
                env.lane(self, "dx2-gated")
                if replayed:
                    env.replay(self, "dx2-smoke-rec", build_for=env.output_for)
                else:
                    env.lane(self, "dx2-smoke-rec", build_for=env.output_for)
                code, sources, err = env.call2("sources", "dx2-smoke-rec")
                self.assertEqual(code, dx.EXIT_OK, err)
                lane = "dx2-smoke-rec-2" if replayed else "dx2-smoke-rec"
                (rec,) = env.jobs_of(lane)
                calls = env.base / "calls"
                entry = env.base / "fake-gated/scripts/neural/run_cases_entry.py"
                entry.parent.mkdir(parents=True)
                entry.write_text(f"import sys\nopen({str(calls)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n")
                stub = (f"dx() {{ if [ \"$1\" = sources ]; then printf '%s' {shlex.quote(json.dumps(sources))}; "
                        f"else echo \"dx $*\" >> {shlex.quote(str(calls))}; fi; }}\n")
                gated = roots.replace("G=/home/klottick/repos/spire-learn-gated", f"G={shlex.quote(str(env.root))}")
                script = stub + gated + f"G={shlex.quote(str(entry.parents[2]))}\n" + block  # FR stays the root's
                done = subprocess.run(["bash", "--noprofile", "--norc", "-c", script], capture_output=True, text=True,
                                      env={"PATH": os.environ["PATH"], "HOME": str(env.base)}, timeout=60)
                self.assertEqual(done.returncode, 0, done.stderr)
                build, collection = calls.read_text().splitlines()
                chunks = build.split("--chunks ", 1)[1].split(" ", 1)[0]
                self.assertEqual(chunks, rec["entry_output"])
                self.assertTrue(collection.startswith("dx collection --smoke --manifest "))

    def test_replay_refused_without_a_halt(self):
        with self.env() as env, m2_fakes(env):
            walk(self, env)
            env.git.head = G_2
            code, out, err = env.call2("spec", "dx2-gated")  # a failed job, but the ledger never HALTed on it
            self.assertEqual(code, dx.EXIT_OK, err)
            env.budget(out["commands"][0])
            job = out["lane_spec"]["jobs"][0]
            env.record("dx2-gated", job, build=None, status="failed")
            env.budget(out["commands"][2])
            self.refused(env, "dx2-gated-2", "dx2-gated never HALTed the ledger")
        with self.env() as env, m2_fakes(env):  # a settled lane is never replayed
            outs = walk2(self, env, until="dx2-smoke-rec")
            self.assertEqual(outs["dx2-gated"]["lane"], "dx2-gated")
            self.refused(env, "dx2-gated-2", "dx2-gated never HALTed the ledger")

    def test_later_lanes_settle_through_the_replay(self):
        with self.env() as env, m2_fakes(env):
            walk(self, env)
            env.git.head = G_2
            env.rule(env.fail(self, "dx2-gated"))
            self.refused(env, "dx2-smoke-rec", "lane dx2-gated: ")  # the failed lane never settles
            code, out, err = env.call2("spec", "dx2-gated-2")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.refused(env, "dx2-smoke-rec", "lane dx2-gated-2 is not admitted")  # specced: the replay stands in
            env.run_printed(out)
            with env.facts2() as facts:
                self.assertEqual(dx.effective_lane(facts, "dx2-gated"), "dx2-gated-2")
                self.assertEqual(dx.effective_lane(facts, "dx2-smoke-rec"), "dx2-smoke-rec")
                self.assertEqual(dx.effective_lane(facts, "dx-gated"), "dx-gated")
                with self.assertRaisesRegex(dx.Stop, "lane dx2-gated[: ]"):  # never settled, even after its replay
                    dx.settled(facts, "dx2-gated")
                dx.settled(facts, "dx2-gated-2")
            outs = {}
            for lane in M2_NORMAL[1:]:  # every later lane specs, settles and is read through dx2-gated-2
                code, outs[lane], err = env.call2("spec", lane)
                self.assertEqual(code, dx.EXIT_OK, f"spec {lane}: {err}")
                env.run_printed(outs[lane])
            with env.ledger() as ledger:
                self.assertEqual({name for name in ledger.snapshot()["lanes"] if name.startswith("dx2-")},
                                 {*M2_NORMAL, "dx2-gated-2"})
            # M1's lanes still regenerate their byte-identical specs and settle at G_1.
            with env.facts2() as facts:
                m1 = dx.m1_facts(facts.plan)
                for lane in dx.LANE_ORDER:
                    spec, _ = dx._settled(m1, lane)
                    self.assertEqual(sha(dx.spec_text(spec).replace(str(env.base), "$BASE").encode()),
                                     M1_GOLDENS[lane], lane)

    def test_admit_reads_the_effective_lanes(self):
        """``admit`` settles the effective ``dx2-gated`` and ``dx2-train``, and cites the replay's train job."""
        with self.env() as env:
            with env.facts2() as facts:
                self.assertEqual(dx.train_job_id(facts), dx.TRAIN_JOB)
            for lane in ("dx2-gated-2", "dx2-train-2"):  # specced: each replay stands in for its lane
                dx.write_spec(dx.spec_path(env.plan2, lane), {"lane": lane})
            settled = []

            def recording(facts, lane, lanes=None):
                settled.append(lane)
                if len(settled) == 2:
                    raise dx.Stop("recorded")
                return {}, {"dx2-train-2.fit.a1": {}}

            with env.facts2() as facts, patch.object(dx, "_settled", recording), \
                    self.assertRaisesRegex(dx.Stop, "recorded"):
                self.assertEqual(dx.train_job_id(facts), "dx2-train-2.fit.a1")
                dx.admission_evidence(facts)
            self.assertEqual(settled, ["dx2-train-2", "dx2-gated-2"])


# -- the forecast, the label rule and the projection -----------------------------------------------------------------

C_LAB = 45.187  # the worksheet's commitment at dx2-lab
LAB1_SPEND = 256 * 39.72 / 3600
C_PRE = C_LAB - LAB1_SPEND  # before dx2-lab1's spend
L_LAB = 768.403 - 156.5299  # the ledger committed at dx2-lab (its forecast peak is 768.403)
L_PRE = L_LAB - LAB1_SPEND


class ForecastTests(unittest.TestCase):
    def values(self, lane, **options):
        options = {"commitment": 0.0, "ledger_committed": 0.0, "ledger_cap": 800.0, "c": dx.LABEL_CPU_S_ESTIMATE,
                   **options}
        if "reservation" not in options:
            options["reservation"] = dx.lane_estimates(options["c"])[lane][1]
        return dx.forecast_values(lane, **options)

    def test_booking_need(self):
        self.assertEqual(dx.booking_need(10.0, (1.0, 5.0), []), 15.0)
        # need = C + max(R_k, E_k + max_j(E between + R_j)): the third term peaks.
        self.assertEqual(dx.booking_need(10.0, (1.0, 5.0), [(2.0, 3.0), (1.0, 8.0)]), 10.0 + 1.0 + 2.0 + 8.0)
        self.assertEqual(dx.booking_need(10.0, (1.0, 12.0), [(2.0, 3.0), (1.0, 8.0)]), 22.0)  # R_k peaks
        self.assertEqual(dx.booking_need(0.0, (0.0, 1.0), [(5.0, 1.0), (5.0, 1.0)]), 6.0)  # E_0 + R_1
        # Equality fits; 1e-6 over refuses: the project cap and the ledger cap are separate checks.
        reservation = dx.M2_RESERVATIONS["dx2-rep-10x"]
        at_cap = self.values("dx2-rep-10x", commitment=240.0 - reservation)
        self.assertEqual(at_cap["peak_lane"], "dx2-rep-10x")
        self.assertAlmostEqual(at_cap["need_core_h"], 240.0, places=9)
        self.assertTrue(at_cap["project_fits"] and at_cap["ledger_fits"])
        over = self.values("dx2-rep-10x", commitment=240.0 - reservation + 1e-6)
        self.assertFalse(over["project_fits"])
        self.assertTrue(over["ledger_fits"])
        ledger_at = self.values("dx2-rep-10x", commitment=100.0, ledger_committed=800.0 - reservation)
        self.assertTrue(ledger_at["project_fits"] and ledger_at["ledger_fits"])
        ledger_over = self.values("dx2-rep-10x", commitment=100.0, ledger_committed=800.0 - reservation + 1e-6)
        self.assertTrue(ledger_over["project_fits"])
        self.assertFalse(ledger_over["ledger_fits"])
        self.assertAlmostEqual(ledger_over["ledger_need_core_h"], 800.0 + 1e-6, places=9)

    def test_label_reservation(self):
        rule = dx.label_rule(39.72, 1462.0)
        self.assertEqual((rule["timeout_s"], rule["f_rest"], rule["f_last2"]), (4440, 9458, 281))
        self.assertEqual(rule["bound_core_h"], 37920 / 3600)
        self.assertEqual(rule["reservation_core_h"], 156.5299)  # exactly the approved term
        self.assertEqual(dx.label_reservation(39.72), 156.5299)
        self.assertAlmostEqual(rule["last_launch_floor_core_h"], 122.319567, places=6)
        self.assertTrue(rule["floor_fits"])
        self.assertEqual(dx.label_rule(39.72, 1000.0)["timeout_s"], 3600)  # at least an hour
        self.assertEqual(dx.label_rule(39.72, 1200.0)["timeout_s"], 3600)
        self.assertEqual(dx.label_rule(39.72, 1201.0)["timeout_s"], 3660)
        self.assertEqual(dx.planned_fights(), {"total": 9714, "first": 256, "rest": 9458, "last2": 281, "shards": 39})
        for bad in (0, -1.0, math.inf, math.nan):
            with self.assertRaises(rss.StepsError):
                dx.label_rule(bad, 1462.0)

    def test_c1_from_dx2_lab1_alone(self):
        """c1 reads only dx2-lab1 (its charge over its chunk's attempted fights), so dx2-lab's spec regenerates
        byte-identically after dx2-lab settles, whatever it spent."""
        env = M2Env()
        try:
            with m2_fakes(env):
                walk2(self, env, until="dx2-train")
                stored = dx.spec_path(env.plan2, "dx2-lab").read_text()
                self.assertEqual(dx.spec_text(env.build2("dx2-lab")[0]), stored)
            read = []

            def labels(facts, lane):
                read.append(lane)
                if lane != "dx2-lab1":
                    raise AssertionError(f"c1 read lane {lane}")
                return [{"job": "dx2-lab1.s-20000.a1", "counts": {"fights": 4}, "run_cases_sha256": "e" * 64}]

            with env.facts2() as facts, patch.object(dx, "labels_contract", labels):
                measured = dx.c1_of(facts)
            self.assertEqual(read, ["dx2-lab1"])
            self.assertEqual((measured["c1"], measured["fights"], measured["wall_s"], measured["collection_sha256"]),
                             (CHARGE / 4, 4, 90.0, "e" * 64))
        finally:
            env.close()

    def test_last_launch_floor_stops(self):
        rule = dx.label_rule(10.0, 1462.0)
        self.assertEqual((rule["timeout_s"], rule["reservation_core_h"]), (4440, 39.408334))
        self.assertAlmostEqual(rule["last_launch_floor_core_h"], 46.558333, places=6)
        self.assertFalse(rule["floor_fits"])
        self.assertTrue(dx.floor_fits(39.408334, 39.408334))  # a floor equal to the approved term passes
        self.assertFalse(dx.floor_fits(39.408334 + 1e-6, 39.408334))
        env = M2Env()
        try:
            with m2_fakes(env):
                walk2(self, env, until="dx2-lab")
                with patch.object(dx, "c1_of", lambda facts: {"job": "dx2-lab1.s-20000.a1", "c1": 10.0,
                                                              "charge_cpu_s": 2560.0, "fights": 256,
                                                              "wall_s": 1462.0, "collection_sha256": "e" * 64}):
                    code, out, err = env.call2("spec", "dx2-lab")
            self.assertEqual(code, dx.EXIT_STOP)
            self.assertIn("last-launch floor above the approved reservation", err)
            self.assertIsNone(out)
            self.assertFalse(dx.spec_path(env.plan2, "dx2-lab").exists())
            with env.ledger() as ledger:
                self.assertNotIn("dx2-lab", ledger.snapshot()["lanes"])  # nothing booked
        finally:
            env.close()

    def test_worksheet(self):
        estimates = dx.lane_estimates(dx.LABEL_CPU_S_ESTIMATE)
        self.assertAlmostEqual(estimates["dx2-lab"][0], 104.353, places=3)
        at_lab = self.values("dx2-lab", commitment=C_LAB, ledger_committed=L_LAB)
        self.assertEqual(at_lab["peak_lane"], "dx2-lab")
        self.assertAlmostEqual(at_lab["need_core_h"], 201.717, places=3)
        self.assertAlmostEqual(at_lab["ledger_need_core_h"], 768.403, places=3)
        # From the first M2 booking the same peak, at dx2-lab (the training reservation sits under it).
        before = sum(estimates[lane][0] for lane in dx.M2_ORDER[:dx.M2_ORDER.index("dx2-lab")])
        at_gated = self.values("dx2-gated", commitment=C_LAB - before)
        self.assertEqual(at_gated["peak_lane"], "dx2-lab")
        self.assertAlmostEqual(at_gated["need_core_h"], 201.717, places=3)
        at_train = self.values("dx2-train", commitment=C_LAB + estimates["dx2-lab"][0])
        self.assertEqual((at_train["peak_lane"], at_train["reservation_core_h"]), ("dx2-train", 32.666667))
        self.assertAlmostEqual(at_train["need_core_h"], 182.207, places=3)

    def test_projection_below_170_but_infeasible(self):
        def verdict(c1):
            spent = 256 * c1 / 3600  # dx2-lab1's own spend is already in both commitments
            return dx.projection_verdict(c1, wall_s=1462.0, commitment=C_PRE + spent, ledger_committed=L_PRE + spent,
                                         ledger_cap=800.0)

        stop = verdict(55.0)
        self.assertAlmostEqual(stop["projected_core_h"], 148.4, places=1)
        self.assertAlmostEqual(stop["forecast"]["need_core_h"], 263.0, places=1)
        self.assertEqual(stop["verdict"], "STOP")
        self.assertIn("project cap", stop["reason"])
        abandon = verdict(63.1)
        self.assertAlmostEqual(abandon["projected_core_h"], 170.3, places=1)
        self.assertEqual(abandon["verdict"], "ABANDON")
        go = verdict(39.72)
        self.assertEqual((go["verdict"], go["reason"]), ("GO", None))
        self.assertAlmostEqual(go["projected_core_h"], 107.2, places=1)
        ledger = verdict(47.7)
        self.assertTrue(ledger["forecast"]["project_fits"])
        self.assertEqual(ledger["verdict"], "STOP")
        self.assertIn("ledger", ledger["reason"])
        floor = dx.projection_verdict(10.0, wall_s=1462.0, commitment=C_PRE, ledger_committed=L_PRE, ledger_cap=800.0)
        self.assertEqual(floor["verdict"], "STOP")
        self.assertIn("last-launch floor above the approved reservation", floor["reason"])

    def test_train_lane_builder_is_timing_free(self):
        self.assertEqual(list(inspect.signature(dx.train_lane).parameters), ["dataset_sha", "plan"])
        env = M2Env()
        try:
            built = dx.train_lane("d" * 64, plan=env.plan2)
            (job,) = built["lane_spec"]["jobs"]
            self.assertEqual((job["timeout"], job["cpus"], built["timeout_s"], built["reservation_core_h"]),
                             (14400, 8, 14400, 32.666667))
            self.assertEqual(built["reservation_core_h"], dx.M2_RESERVATIONS["dx2-train"])
            with self.assertRaises(rss.StepsError):
                dx.train_lane("not a sha", plan=env.plan2)
            with m2_fakes(env):
                walk2(self, env, until="dx2-train")
                with env.facts2() as facts:
                    spec, _, used = dx.build_lane(env.plan2, facts, "dx2-train", facts.lanes())
                self.assertEqual(spec, built["lane_spec"])
                self.assertEqual(used["dataset_sha256"], sha(dx.dataset_path(env.plan2, smoke=False).read_bytes()))
                # Every predecessor must be settled, the smoke fine-tune included.
                smoke_spec = dx.spec_path(env.plan2, "dx2-smoke-train")
                smoke_spec.write_text(smoke_spec.read_text().replace("1800", "1801"))
                code, _, err = env.call2("spec", "dx2-train")
            self.assertEqual(code, dx.EXIT_STOP)
            self.assertIn("dx2-smoke-train", err)
            self.assertFalse(dx.spec_path(env.plan2, "dx2-train").exists())
        finally:
            env.close()


# -- the chain: collection, labels, dataset, admission ---------------------------------------------------------------

class ChainEnv(M2Env):
    """M1 at G_1 with a real (small) dx-col; M2's lanes at G_2 with real smoke and production collections (three
    entries a shard, so the labels span several shards), real label chunks and a trainer-shaped S1b. Only Task 7's
    prerequisites (the smoke and gate documents) stand met."""

    def __init__(self):
        super().__init__()
        self.stack.enter_context(patch.dict(dx.RECORDING, {"dx-col": (34, 0, 8, 2),
                                                           "dx2-smoke-rec": (35, 65280, 16, 1)}))
        self.stack.enter_context(patch.object(run_cases, "MAX_SHARD_ENTRIES", 3))
        self.stack.enter_context(patch.object(dx, "collection_handoff", lambda plan, facts: None))  # H's PASS
        self.stack.enter_context(patch.dict(dx.M2_PREREQUISITES, {lane: (lambda plan, facts: None)
                                                                 for lane in TASK7_LANES}))

    def m1(self, case) -> None:
        self.play_predecessor()
        with prerequisites_met():
            for lane in dx.LANE_ORDER:
                code, out, err = self.call("spec", lane)
                case.assertEqual(code, dx.EXIT_OK, err)
                self.run_printed(out, real=lane == "dx-col")
        self.git.head = G_2

    def collection(self, case, *, smoke: bool = False) -> Path:
        manifest = self.build_collection(smoke=smoke)
        if not smoke:
            self.stack.enter_context(patch.dict(dx.PLANNED, planned_of(manifest), clear=True))
        code, out, err = self.call2("collection", "--smoke", "--manifest", str(manifest)) if smoke else \
            self.call2("collection", "--manifest", str(manifest))
        case.assertEqual(code, dx.EXIT_OK, err)
        case.assertEqual(out["sha256"], sha(manifest.read_bytes()))
        return manifest

    def label_lane(self, case, lane: str, *, charge_for=None, close: bool = True):
        smoke = dx.M2_REPLAYS.get(lane, lane) == "dx2-smoke-lab"
        return self.lane(case, lane, close=close, charge_for=charge_for,
                         build_for=lambda job: self.label_output(int(flag(job["args"], "--shards").split(":")[0]),
                                                                 smoke=smoke))

    def lab1_charge(self) -> float:
        """dx2-lab1's charge: a c1 at which the two-job floor fits (2 x bound against 1.5 x c1 x F_rest)."""
        figures = dx.planned_fights()
        c1 = 2.2 * 2 * rss.bound_core_h(8, 3600) * 3600 / (0.5 * figures["rest"] + figures["last2"])
        return c1 * figures["first"]

    def partial_lab(self, case, *, fail_at: int = 2, after: int = 2, timed_out: bool = True) -> dict:
        """``spec dx2-lab`` and its admission, then the lane stops as M2's did (fix 2): its first ``fail_at`` jobs
        succeed, the next times out (exit 124; the supervisor HALTs the ledger naming it), the ``after`` jobs running
        beside it succeed, and the rest never start (no booking). The lane stays open and the HALT stands."""
        code, out, err = self.call2("spec", "dx2-lab")
        case.assertEqual(code, dx.EXIT_OK, f"spec dx2-lab: {err}")
        self.budget(out["commands"][0])
        jobs = out["lane_spec"]["jobs"]
        for job in jobs[:fail_at] + jobs[fail_at + 1:fail_at + 1 + after]:
            self.record("dx2-lab", job, build=self.label_output(int(flag(job["args"], "--shards").split(":")[0]),
                                                                smoke=False))
        failed = jobs[fail_at]
        self.record("dx2-lab", failed, build=self.trivial_output(failed), status="failed", timed_out=timed_out)
        with self.ledger() as ledger:
            ledger.halt(f"lane dx2-lab: job {cb.job_id('dx2-lab', failed['label'])} failed (failed)")
        return out

    def resume(self, case, *, fail_at: int = 2, after: int = 2) -> dict:
        """The runbook's resume after ``partial_lab``: close-lane dx2-lab and clear-halt with the user's ruling, then
        lane ``dx2-lab-s`` and lane ``dx2-lab-r``, each with real label chunks."""
        got = {"lab": self.partial_lab(case, fail_at=fail_at, after=after)}
        self.rule(got["lab"], "test: fix PR, then resume (user ruling 2026-12-16)")
        got["straggler"] = self.label_lane(case, "dx2-lab-s")
        got["rest"] = self.label_lane(case, "dx2-lab-r")
        return got

    def straggler_fails(self, case, *, timed_out: bool = True, real_output: bool = False) -> dict:
        """After ``partial_lab`` and the ruling (fix 3): ``spec dx2-lab-s`` and its admission, then its one job fails
        (by a runner timeout, exit 124, unless ``timed_out`` is false; its output a real label chunk of its shard with
        ``real_output``) and the supervisor HALTs naming it. The lane stays open and the HALT stands."""
        code, out, err = self.call2("spec", "dx2-lab-s")
        case.assertEqual(code, dx.EXIT_OK, f"spec dx2-lab-s: {err}")
        self.budget(out["commands"][0])
        (job,) = out["lane_spec"]["jobs"]
        build = (self.label_output(int(flag(job["args"], "--shards").split(":")[0]), smoke=False) if real_output
                 else self.trivial_output(job))
        self.record("dx2-lab-s", job, build=build, status="failed", timed_out=timed_out)
        with self.ledger() as ledger:
            ledger.halt(f"lane dx2-lab-s: job {cb.job_id('dx2-lab-s', job['label'])} failed (failed)")
        return out

    def dropped(self, case, *, rest: bool = True, real_output: bool = True) -> dict:
        """Fix 3's runbook: ``partial_lab``, the resume ruling, the straggler times out, then close-lane dx2-lab-s and
        clear-halt with the drop ruling, then (with ``rest``) lane ``dx2-lab-r``."""
        got = {"lab": self.partial_lab(case)}
        self.rule(got["lab"], "test: fix PR, then resume (user ruling 2026-12-16)")
        got["straggler"] = self.straggler_fails(case, real_output=real_output)
        self.rule(got["straggler"], "test: drop the shard, finish M2 (user ruling 2026-12-17)")
        if rest:
            got["rest"] = self.label_lane(case, "dx2-lab-r")
        return got

    def through(self, case, stage: str, *, replays=(), resume: dict | None = None, drop: dict | None = None) -> dict:
        """The chain up to ``stage``: ``m1``, ``collection``, ``lab1``, ``lab``, ``dataset``, ``train``, ``admit``.
        Each lane in ``replays`` fails first (``M2Env.fail``), the user rules (``rule``) and its replay runs. With
        ``resume`` (``resume``'s options), ``dx2-lab`` stops on one failed chunk and the resume lanes label the
        rest."""
        stages = ("m1", "collection", "lab1", "lab", "dataset", "train", "admit")
        got = {}

        def run(lane: str, step=None, **options):
            if lane in replays:
                self.rule(self.fail(case, lane))
                lane = f"{lane}-2"
            return (step or self.lane)(case, lane, **options)

        self.m1(case)
        if stage == "m1":
            return got
        run("dx2-gated")
        run("dx2-smoke-rec", build_for=self.output_for)
        got["smoke_manifest"] = self.collection(case, smoke=True)
        run("dx2-smoke-lab", self.label_lane)
        code, got["smoke_dataset"], err = self.call2("dataset", "--smoke")
        case.assertEqual(code, dx.EXIT_OK, err)
        for lane in ("dx2-smoke-train", "dx2-smoke-rep", "dx2-rs-s1", "dx2-rs-10x"):
            run(lane)
        got["manifest"] = self.collection(case)
        if stage == "collection":
            return got
        run("dx2-lab1", self.label_lane, charge_for=lambda job: self.lab1_charge())
        code, got["projection"], err = self.call2("projection")
        case.assertEqual(code, dx.EXIT_OK, err)
        if stage == "lab1":
            return got
        if drop is not None:
            got.update(self.dropped(case, **drop))
        elif resume is not None:
            got.update(self.resume(case, **resume))
        else:
            got["lab"] = run("dx2-lab", self.label_lane)
        if stage == "lab":
            return got
        code, got["dataset"], err = self.call2("dataset")
        case.assertEqual(code, dx.EXIT_OK, err)
        if stage == "dataset":
            return got
        got["train"] = run("dx2-train", build_for=lambda job: self.train_output(got["dataset"]["dataset_sha256"]))
        if stage == "train":
            return got
        code, got["admit"], err = self.call2("admit")
        case.assertEqual(code, dx.EXIT_OK, err)
        assert stage in stages
        return got


class _ChainCase(unittest.TestCase):
    @contextlib.contextmanager
    def chain(self):
        env = ChainEnv()
        try:
            yield env
        finally:
            env.close()


def forge_shard(manifest: Path, name: str, edit) -> None:
    """Rewrite shard ``name`` with every internal digest recomputed: ``edit(rows, notes, records)`` edits its cases
    rows, annotations and records (SHA-256 -> bytes) in place."""
    data = json.loads(manifest.read_text())
    block = next(block for block in data["shards"] if block["name"] == name)
    directory = manifest.parent / "shards" / name
    cases = json.loads((directory / "cases.json").read_text())
    notes = json.loads((directory / "annotations.json").read_text())
    records = {path.stem: path.read_bytes() for path in (directory / "records").iterdir()}
    edit(cases["cases"], notes, records)
    rows = cases["cases"]
    used = {row["entry"]["recipe"]["record_sha256"] for row in rows}
    records = {digest: data_ for digest, data_ in records.items() if digest in used}
    shutil.rmtree(directory / "records")
    (directory / "records").mkdir()
    for digest, data_ in records.items():
        (directory / "records" / f"{digest}.record").write_bytes(data_)
    catalog = run_recipes.recipe_catalog([{"id": row["entry"]["id"], "recipe": row["entry"]["recipe"]} for row in rows])
    digests = {}
    for file, value in (("catalog.json", catalog), ("cases.json", cases), ("annotations.json", notes)):
        text = json.dumps(value, sort_keys=True, indent=1) + "\n"
        (directory / file).write_text(text)
        digests[file.split(".")[0] + "_sha256"] = sha(text.encode())
    block.update(entries=len(rows), records=sorted(records), record_bytes=sum(map(len, records.values())), **digests)
    manifest.write_text(json.dumps(data, sort_keys=True, indent=1) + "\n")


def reindented(data: bytes) -> bytes:
    """The same JSON document in other bytes (another indent): a same-shape manifest with another SHA-256."""
    return (json.dumps(json.loads(data), sort_keys=True, indent=2) + "\n").encode()


def reposition(rows: list[dict], name: str, cycle: int = 2) -> None:
    """Each row's lineage and reset seed for its (possibly new) position, as the builder writes them."""
    index = int(name.split("-")[1])
    for local, row in enumerate(rows):
        source = row["case_id"].split("/", 1)[1]
        row["lineage_id"] = f"s3-c{cycle}:{source}:{index}.{local}"
        row["environment_seed"] = run_cases.train_reset_seed(cycle, index - 10000 * cycle, local)


class CollectionTests(_ChainCase):
    def test_collection_join_refuses(self):
        with self.chain() as env:
            env.through(self, "collection")
            manifest = dx.collection_manifest(env.plan2, smoke=False)
            honest = manifest.parent.with_name("honest")
            shutil.copytree(manifest.parent, honest)
            data = json.loads(manifest.read_text())
            train = [block["name"] for block in data["shards"] if block["split"] == "train"]
            starts = [json.loads(line) for rec in env.jobs_of("dx-col")
                      for line in (Path(rec["entry_output"]) / "fight_starts.jsonl").read_text().splitlines()]
            train_runs = {start["run_id"] for start in starts if dx_split(int(start["run_id"][4:])) == "train"}
            eligible = [start for start in starts if start["kind"] in ("elite", "boss")
                        and start["run_id"] in train_runs]
            chosen = next(start["case_id"] for start in eligible if run_cases.dx_selected(start["case_id"]))
            unchosen = next(start["case_id"] for start in eligible if not run_cases.dx_selected(start["case_id"]))
            real_selected, real_split = run_cases.dx_selected, run_cases.validation_split
            moved = next(start["record_sha256"] for start in starts if start["case_id"] == chosen)
            rs_chunk = cases_tests.write_chunk(env.base, "rs-source", first=0, count=8, round_index=36,
                                               fights=label_tests.dx_fights, splits=dx_split, sample=True,
                                               policy=POLICY28, student=S1_SUMMARY, checkpoint=S1CK)
            rs_starts = {row["case_id"]: row for row in map(json.loads, (rs_chunk / "fight_starts.jsonl")
                                                            .read_text().splitlines())}

            def rebuild(*patches):
                shutil.rmtree(manifest.parent)
                with contextlib.ExitStack() as stack:
                    for item in patches:
                        stack.enter_context(item)
                    env.build_collection()

            def restore():
                shutil.rmtree(manifest.parent)
                shutil.copytree(honest, manifest.parent)

            def rs129_case(rows, notes, records):
                row = rows[0]
                start = rs_starts[row["case_id"].split("/", 1)[1]]
                records[start["record_sha256"]] = (rs_chunk / "records" / f"{start['run_id']}.record").read_bytes()
                row["entry"]["recipe"] = {"record_sha256": start["record_sha256"], "steps": start["steps"]}

            def swapped(rows, notes, records):
                rows[0], rows[1] = rows[1], rows[0]
                reposition(rows, train[0])

            def wrong_seed(rows, notes, records):
                rows[0]["environment_seed"] += 1

            def other_source():
                document = json.loads(manifest.read_text())
                rss_job = env.jobs_of("dx-rss")[0]
                document["sources"][0].update(summary_sha256=rss_job["end"]["digests"]["run/summary.json"],
                                              chunk=rss_job["entry_output"])
                manifest.write_text(json.dumps(document, sort_keys=True, indent=1) + "\n")

            forgeries = {
                "an unselected start": lambda: rebuild(patch.object(  # one selected start out, one unselected in
                    run_cases, "dx_selected",
                    lambda case_id: real_selected(case_id) != (case_id in (chosen, unchosen)))),
                "a case in the other split": lambda: rebuild(patch.object(
                    run_cases, "validation_split",
                    lambda digest: "validation" if digest == moved else real_split(digest))),
                "an RS-129 case": lambda: forge_shard(manifest, train[0], rs129_case),
                "two cases swapped in order": lambda: forge_shard(manifest, train[0], swapped),
                "a wrong reset seed": lambda: forge_shard(manifest, train[0], wrong_seed),
                "a source not a dx-col job": other_source,
            }
            for case, forge in forgeries.items():
                with self.subTest(case=case):
                    restore()
                    forge()
                    self.assertNotEqual(sha(manifest.read_bytes()), sha((honest / "manifest.json").read_bytes()))
                    code, out, err = env.call2("collection", "--manifest", str(manifest))
                    self.assertEqual(code, dx.EXIT_VOID, f"{case}: {err}")
                    self.assertIsNone(out)
            restore()
            self.assertEqual(env.call2("collection", "--manifest", str(manifest))[0], dx.EXIT_OK)
            planned = planned_of(manifest)
            with patch.dict(dx.PLANNED, {**planned, "train": (*planned["train"], 1)}):  # valid, but not PLANNED
                code, _, err = env.call2("collection", "--manifest", str(manifest))
            self.assertEqual(code, dx.EXIT_STOP, err)
            self.assertIn("not PLANNED", err)
            # Only the scheduled manifest; the smoke one is not production's.
            self.assertEqual(env.call2("collection", "--manifest", str(honest / "manifest.json"))[0], dx.EXIT_VOID)
            self.assertEqual(env.call2("collection", "--smoke", "--manifest", str(manifest))[0], dx.EXIT_VOID)

    def test_label_spec_pins_the_collection_its_prerequisite_checked(self):
        with self.chain() as env:
            env.through(self, "collection")
            manifest = dx.collection_manifest(env.plan2, smoke=False)
            original = manifest.read_bytes()
            variant = reindented(original)  # the same collection, other bytes: it passes the join
            manifest.write_bytes(variant)
            self.assertEqual(env.call2("collection", "--manifest", str(manifest))[0], dx.EXIT_OK)
            manifest.write_bytes(original)
            real = dx.M2_PREREQUISITES["dx2-lab1"]

            def swapped_after(plan, facts):
                checked = real(plan, facts)
                manifest.write_bytes(variant)  # replaced between the check and the lane builder's read
                return checked

            with patch.dict(dx.M2_PREREQUISITES, {"dx2-lab1": swapped_after}):
                code, out, err = env.call2("spec", "dx2-lab1")
            self.assertEqual(code, dx.EXIT_VOID, err)
            self.assertIn("its prerequisite checked", err)
            self.assertIsNone(out)
            self.assertFalse(os.path.lexists(dx.spec_path(env.plan2, "dx2-lab1")))
            with env.facts2() as facts:
                self.assertNotIn("dx2-lab1", facts.lanes())
            manifest.write_bytes(original)
            code, out, err = env.call2("spec", "dx2-lab1")
            self.assertEqual(code, dx.EXIT_OK, err)
            spec = json.loads(dx.spec_path(env.plan2, "dx2-lab1").read_text())
            self.assertIn(sha(original), json.dumps(spec))

    def test_bulk_label_spec_pins_the_collection_behind_lab1_and_its_check(self):
        with self.chain() as env:
            env.through(self, "lab1")  # the GO projection written
            manifest = dx.collection_manifest(env.plan2, smoke=False)
            original = manifest.read_bytes()
            variant = reindented(original)  # the same collection, other bytes: it passes the join
            real_pin, real_contract = dx.collection_pin, dx.collection_contract

            def seen_by(real):
                def read(*args, **kwargs):  # the variant visible to this read alone, the original to every other
                    manifest.write_bytes(variant)
                    try:
                        return real(*args, **kwargs)
                    finally:
                        manifest.write_bytes(original)
                return read

            real_build = dx.build_m2_lane

            def build_seeing_variant(plan, facts, lane, lanes):
                # Only the bulk builder's own pin read (its first) sees the variant; dx2-lab1's settlement and
                # evidence reads after it see the original.
                calls = []

                def pin(*args, **kwargs):
                    calls.append(1)
                    return (seen_by(real_pin) if len(calls) == 1 else real_pin)(*args, **kwargs)

                if lane != "dx2-lab":
                    return real_build(plan, facts, lane, lanes)
                with patch.object(dx, "collection_pin", pin):
                    return real_build(plan, facts, lane, lanes)

            builder = lambda: patch.object(dx, "build_m2_lane", build_seeing_variant)  # noqa: E731
            check = lambda: patch.object(dx, "collection_contract", seen_by(real_contract))  # noqa: E731
            cases = {"the lane builder's pin": ([builder], "its prerequisite checked"),
                     "the prerequisite's collection check": ([check], "its prerequisite checked"),
                     "both, the dx2-lab1 chunk of the original": ([builder, check],
                                                                  "dx2-lab1's chunk was labelled from")}
            for case, (swaps, message) in cases.items():
                with self.subTest(case=case):
                    with contextlib.ExitStack() as stack:
                        for swap in swaps:
                            stack.enter_context(swap())
                        code, out, err = env.call2("spec", "dx2-lab")
                    self.assertEqual(code, dx.EXIT_VOID, err)
                    self.assertIn(message, err)
                    self.assertIsNone(out)
                    self.assertFalse(os.path.lexists(dx.spec_path(env.plan2, "dx2-lab")))
                    with env.facts2() as facts:
                        self.assertNotIn("dx2-lab", facts.lanes())
                    self.assertEqual(manifest.read_bytes(), original)
            code, out, err = env.call2("spec", "dx2-lab")
            self.assertEqual(code, dx.EXIT_OK, err)
            spec = json.loads(dx.spec_path(env.plan2, "dx2-lab").read_text())
            self.assertIn(sha(original), json.dumps(spec))
            self.assertNotIn(sha(variant), json.dumps(spec))
            projection = json.loads(dx.gate_document(env.plan2, "projection.json").read_text())
            self.assertEqual(projection["lab1"]["collection_sha256"], sha(original))

    def test_production_numbers(self):
        self.assertEqual(dx.PLANNED, {"train": (256,) * 35 + (217,), "validation": (256, 256, 25)})
        self.assertEqual((sum(dx.PLANNED["train"]), len(dx.PLANNED["train"]), sum(dx.PLANNED["validation"])),
                         (9177, 36, 537))
        self.assertEqual((dx.M1_REVISION, dx.PROJECT_CAP_M2, dx.TRAIN_TIMEOUT_S, dx.TRAIN_EXPECTED_CORE_H),
                         ("cada1af05b54a4eeca0e3527c47164f4f2988e24", 240.0, 14400, 5.834))
        self.assertEqual((dx.LABEL_CPU_S_ESTIMATE, dx.ABANDON_CORE_H, dx.TRAIN_JOB), (39.72, 170.0, "dx2-train.fit.a1"))
        self.assertEqual(dx.S1B_CONFIG_SHA256, ei.S1B_CONFIG_SHA256)
        self.assertEqual(dx.S1B_CONFIG_SHA256, sha((REPO / dx.S1B_CONFIG).read_bytes()))
        self.assertEqual(dx.S1B_SMOKE_CONFIG_SHA256, sha((REPO / dx.S1B_SMOKE_CONFIG).read_bytes()))
        self.assertNotIn(dx.S1B_SMOKE_CONFIG_SHA256, ei.NATIVE_STUDENT_CONFIGS)
        for lane, cpus_timeouts in (("dx2-lab1", [(8, 7200)]), ("dx2-train", [(8, 14400)]),
                                    ("dx2-smoke-rep", [(8, 600), (8, 600), (8, 2460)]),
                                    ("dx2-rs-10x", [(8, 11820), (8, 4860)])):
            self.assertAlmostEqual(dx.M2_RESERVATIONS[lane], sum(rss.bound_core_h(c, t) for c, t in cpus_timeouts),
                                   places=5)


class LabelsAndDatasetTests(_ChainCase):
    def test_labels_and_dataset(self):
        with self.chain() as env:
            env.through(self, "lab1")
            code, out, err = env.call2("labels", "dx2-lab1")
            self.assertEqual(code, dx.EXIT_OK, err)
            (job,) = out["jobs"]
            self.assertEqual(job["shard"], 20000)
            self.assertEqual(out["totals"]["fights"], dx.PLANNED["train"][0])
            # A partial lane (admitted, its jobs recorded, not closed) and a lane that is not a label lane.
            env.label_lane(self, "dx2-lab", close=False)
            self.assertEqual(env.call2("labels", "dx2-lab")[0], dx.EXIT_STOP)
            self.assertEqual(env.call2("labels", "dx2-rs-s1")[0], dx.EXIT_VOID)
            with env.facts2() as facts, self.assertRaises(rss.StepsError):
                dx.labels_contract(facts, "dx2-rs-s1")
            self.assertEqual(env.call2("dataset")[0], dx.EXIT_STOP)
            with env.ledger() as ledger:
                ledger.close_lane("dx2-lab")
            self.assertEqual(env.call2("labels", "dx2-lab")[0], dx.EXIT_OK)
            lab = env.jobs_of("dx2-lab")
            chunk = Path(lab[0]["entry_output"])
            # A changed output.
            path = chunk / label.REPORT
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            self.assertEqual(env.call2("labels", "dx2-lab")[0], dx.EXIT_VOID)
            self.assertEqual(env.call2("dataset")[0], dx.EXIT_VOID)
            path.write_bytes(original)
            # A chunk of another manifest (re-recorded, so its record digests it).
            other = env.build_collection(out=env.base / "other")
            other_data = json.loads(other.read_text())
            other_data["builder"] = {"note": "another manifest"}
            other.write_text(json.dumps(other_data, sort_keys=True, indent=1) + "\n")
            spec = json.loads(dx.spec_path(env.plan2, "dx2-lab").read_text())
            job_spec = spec["jobs"][0]
            index = int(flag(job_spec["args"], "--shards").split(":")[0])
            saved = (cb.job_directory(env.header, "label-chunk", "dx2-lab", lab[0]["job_id"]), lab[0])
            backup = env.base / "saved-job"
            shutil.copytree(saved[0], backup)
            env.rerecord("dx2-lab", job_spec, build=env.label_output(index, smoke=False, manifest=other))
            code, _, err = env.call2("labels", "dx2-lab")
            self.assertEqual(code, dx.EXIT_VOID)
            self.assertIn("run_cases", err)
            shutil.rmtree(saved[0])
            shutil.copytree(backup, saved[0])
            env.write_record(saved[1])
            self.assertEqual(env.call2("labels", "dx2-lab")[0], dx.EXIT_OK)
            # A shard twice or missing, and a chunk-manifest digest not the record's (through derive_dataset).
            real = dx.labels_contract

            def twice(facts, lane):
                jobs = real(facts, lane)
                return jobs + jobs[:1] if lane == "dx2-lab" else jobs

            def missing(facts, lane):
                jobs = real(facts, lane)
                return jobs[1:] if lane == "dx2-lab" else jobs

            def other_digest(facts, lane):
                jobs = real(facts, lane)
                return [{**jobs[0], "chunk_manifest_sha256": "0" * 64}, *jobs[1:]]

            for case, labels in (("a shard twice", twice), ("a shard missing", missing),
                                 ("a chunk-manifest digest not the record's", other_digest)):
                with self.subTest(case=case), patch.object(dx, "labels_contract", labels):
                    code, _, err = env.call2("dataset")
                    self.assertEqual(code, dx.EXIT_VOID, err)
                    self.assertFalse(dx.dataset_path(env.plan2, smoke=False).exists())
                    self.assertFalse(dx.gate_document(env.plan2, "dataset.json").exists())
            code, document, err = env.call2("dataset")
            self.assertEqual(code, dx.EXIT_OK, err)
            data = dx.dataset_path(env.plan2, smoke=False).read_bytes()
            self.assertEqual(document["dataset_sha256"], sha(data))
            manifest = json.loads(data)
            self.assertEqual(len(manifest["chunks"]), dx.planned_fights()["shards"])
            for item in manifest["chunks"]:  # relative to the manifest's directory
                chunk_dir = (dx.dataset_path(env.plan2, smoke=False).parent / item["path"]).resolve()
                self.assertFalse(Path(item["path"]).is_absolute())
                self.assertEqual(item["chunk_manifest_sha256"], sha((chunk_dir / label.CHUNK_MANIFEST).read_bytes()))
            self.assertEqual(distill_train.load_dataset_manifest(dx.dataset_path(env.plan2, smoke=False))[1],
                             document["dataset_sha256"])
            self.assertEqual(document["fights"], dx.planned_fights()["total"])
            self.assertEqual(document["fights"], document["emitting"] + sum(document["zero_row"].values())
                             + sum(document["fault_dropped"].values()))
            self.assertEqual((document["decision_rows"], document["steps"], document["batch_rows"]),
                             (224000, 2625, 512))
            self.assertIn("total-row figure", document["decision_rows_note"])
            self.assertEqual(document["projected_passes"], 2625 * 512 / document["rows"]["train"])
            self.assertEqual(set(document), {"schema", "smoke", "g_run", "dataset", "dataset_sha256",
                                             "collection_sha256", "jobs", "fights", "emitting", "rows",
                                             "fault_dropped", "zero_row", "escaped", "decision_rows",
                                             "decision_rows_note", "steps", "batch_rows", "projected_passes"})
            with env.facts2() as facts:
                self.assertEqual(dx.derive_dataset(facts), (document, data))
            self.assertEqual(env.call2("dataset")[0], dx.EXIT_VOID)  # never written twice

    def test_dataset_joins_each_chunk_to_the_collection_checked_now(self):
        with self.chain() as env:
            env.through(self, "lab")
            manifest = dx.collection_manifest(env.plan2, smoke=False)
            original = manifest.read_bytes()
            variant = reindented(original)  # same shape, passes the join; the labels pin the original
            manifest.write_bytes(variant)
            self.assertEqual(env.call2("collection", "--manifest", str(manifest))[0], dx.EXIT_OK)
            # Left in place, the label lanes' settlement refuses it (their specs regenerate with another SHA).
            self.assertEqual(env.call2("dataset")[0], dx.EXIT_STOP)
            manifest.write_bytes(original)
            real = dx.collection_contract

            def swapped_during(facts, path, *, smoke=False):  # the variant checked, the original read by the labels
                manifest.write_bytes(variant)
                try:
                    return real(facts, path, smoke=smoke)
                finally:
                    manifest.write_bytes(original)

            with patch.object(dx, "collection_contract", swapped_during):
                code, out, err = env.call2("dataset")
            self.assertEqual(code, dx.EXIT_VOID, err)
            self.assertIn("labelled from collection", err)
            self.assertIsNone(out)
            self.assertFalse(os.path.lexists(dx.dataset_path(env.plan2, smoke=False)))
            self.assertFalse(os.path.lexists(dx.gate_document(env.plan2, "dataset.json")))
            self.assertEqual(env.call2("dataset")[0], dx.EXIT_OK)

    def test_interrupted_dataset_publication_resumes(self):
        with self.chain() as env:
            env.through(self, "lab")
            path, doc = dx.dataset_path(env.plan2, smoke=False), dx.gate_document(env.plan2, "dataset.json")
            code, document, err = env.call2("dataset")
            self.assertEqual(code, dx.EXIT_OK, err)
            data, written = path.read_bytes(), doc.read_bytes()
            # Interrupted after the manifest's link: exactly the derived bytes, no document.
            doc.unlink()
            code, resumed, err = env.call2("dataset")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual((resumed, doc.read_bytes(), path.read_bytes()), (document, written, data))
            # A manifest that is not the derived one, or a document already written, is refused.
            doc.unlink()
            path.write_bytes(data + b" ")
            code, out, err = env.call2("dataset")
            self.assertEqual(code, dx.EXIT_VOID, err)
            self.assertIsNone(out)
            self.assertFalse(os.path.lexists(doc))
            self.assertEqual(path.read_bytes(), data + b" ")
            path.write_bytes(data)
            self.assertEqual(env.call2("dataset")[0], dx.EXIT_OK)
            self.assertEqual(env.call2("dataset")[0], dx.EXIT_VOID)
            self.assertEqual((path.read_bytes(), doc.read_bytes()), (data, written))
            with env.facts2() as facts:
                self.assertEqual(dx.dataset_handoff(facts), document)

    def test_smoke_and_production_destinations(self):
        with self.chain() as env:
            got = env.through(self, "lab")
            gates = dx.gate_document(env.plan2, "dataset.json").parent
            smoke = got["smoke_dataset"]
            self.assertTrue(smoke["smoke"])
            self.assertEqual(sorted(path.name for path in gates.iterdir()), ["projection.json", "smoke-dataset.json"])
            self.assertFalse(dx.dataset_path(env.plan2, smoke=False).parent.exists())
            self.assertEqual(smoke["dataset_sha256"], sha(dx.dataset_path(env.plan2, smoke=True).read_bytes()))
            self.assertEqual(len(smoke["jobs"]), 2)  # the smoke's first train and first validation shard
            # A prior smoke run leaves the production verb's paths free, and the smoke never writes them twice.
            self.assertEqual(env.call2("dataset", "--smoke")[0], dx.EXIT_VOID)
            code, document, err = env.call2("dataset")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertFalse(document["smoke"])
            self.assertEqual(sorted(path.name for path in gates.iterdir()),
                             ["dataset.json", "projection.json", "smoke-dataset.json"])
            self.assertNotEqual(document["dataset_sha256"], smoke["dataset_sha256"])
            with env.facts2() as facts:  # each verb re-derives its own document only
                self.assertEqual(dx.dataset_handoff(facts, smoke=True), smoke)
                self.assertEqual(dx.dataset_handoff(facts), document)


class AdmissionTests(_ChainCase):
    def assert_unadmitted(self, env, path: Path) -> None:
        """Every consumer refuses the student: load_student, recipe evaluation (its resolve_student) and
        full_run_entry's student players."""
        identity = student_eval_entry.check_template(full.STUDENT_TEMPLATE, {"gym_revision": full.GYM_REVISION,
                                                                            "gpu_wait": {}})
        with rss.bind_root(env.root):
            for name, load in (("load_student", lambda: student_eval_entry.load_student(str(path), identity)),
                               ("recipe evaluation", lambda: recipe_eval_entry._default_dependencies()
                                ["resolve_student"](str(path))),
                               ("full_run_entry", lambda: full.resolve_student(str(path)))):
                with self.subTest(consumer=name), self.assertRaisesRegex(
                        ei.NativeTrustError, "not a pinned Ruling-1 import and not admitted"):
                    load()

    def registry_bytes(self, env):
        with rss.bind_root(env.root):
            path = ei.registry_path(dx.EPOCH)
        return path.read_bytes() if path.exists() else None

    def test_admit_refuses_foreign_inputs(self):
        with self.chain() as env:
            got = env.through(self, "train")
            dataset_sha = got["dataset"]["dataset_sha256"]
            (job,) = got["train"]["lane_spec"]["jobs"]
            output = cb.entry_output_path(env.header, "distill-train", "dx2-train", dx.TRAIN_JOB)
            other_config = env.root / "configs/neural/distill-gym-1.2.9/other.toml"
            other_config.write_text((env.root / dx.S1B_CONFIG).read_text().replace("seed = 1", "seed = 2"))
            other_args = [str(other_config) if arg == str(env.root / dx.S1B_CONFIG) else arg for arg in job["args"]]
            # A valid dataset manifest of other chunks: the smoke's chunks.
            foreign_dataset = sha(dx.dataset_path(env.plan2, smoke=True).read_bytes())
            opened = distill_train.open_dataset(dx.dataset_path(env.plan2, smoke=False)).identity()
            smoke_chunks = distill_train.open_dataset(dx.dataset_path(env.plan2, smoke=True)).chunk_manifest_sha256
            first = next(iter(opened["chunk_manifest_sha256"]))
            foreign_chunks = {**opened["chunk_manifest_sha256"], first: next(iter(smoke_chunks.values()))}
            cases = {
                "another config file, its own config_file_sha256": (
                    dict(args=other_args, build=env.train_output(dataset_sha, run_metadata={
                        "config_file_sha256": sha(other_config.read_bytes())})), dx.EXIT_STOP),
                "the pinned argv, another config file attested": (
                    dict(build=env.train_output(dataset_sha, run_metadata={
                        "config_file_sha256": sha(other_config.read_bytes())})), dx.EXIT_VOID),
                "the pinned argv, another canonical config": (
                    dict(build=env.train_output(dataset_sha, run_metadata={"config_sha256": "c" * 64})),
                    dx.EXIT_VOID),
                "a foreign dataset (a valid manifest of other chunks)": (
                    dict(build=env.train_output(foreign_dataset)), dx.EXIT_VOID),
                "the right dataset manifest, a foreign chunk manifest opened": (
                    dict(build=env.train_output(dataset_sha, dataset={"chunk_manifest_sha256": foreign_chunks})),
                    dx.EXIT_VOID),
                "the right dataset manifest, another chunk path opened": (
                    dict(build=env.train_output(dataset_sha, dataset={"chunk_manifest_sha256": {
                        **{key: value for key, value in opened["chunk_manifest_sha256"].items() if key != first},
                        first + "-elsewhere": opened["chunk_manifest_sha256"][first]}})), dx.EXIT_VOID),
                "a receipt naming another dataset manifest": (
                    dict(build=env.train_output(dataset_sha, dataset={"dataset_manifest_sha256": foreign_dataset})),
                    dx.EXIT_VOID),
                "a warm start other than S1": (
                    dict(build=env.train_output(dataset_sha, init_student={"checkpoint_sha256": "a" * 64})),
                    dx.EXIT_VOID),
            }
            before = self.registry_bytes(env)
            for case, (options, expected) in cases.items():
                with self.subTest(case=case):
                    env.rerecord("dx2-train", job, **options)
                    code, out, err = env.call2("admit")
                    self.assertEqual(code, expected, err)
                    self.assertIsNone(out)
                    self.assertEqual(self.registry_bytes(env), before)
                    self.assertEqual(env.call2("student")[0], dx.EXIT_STOP)
                    self.assert_unadmitted(env, output)

    def test_admit_student_spec_chain(self):
        with self.chain() as env:
            got = env.through(self, "admit")
            admitted = got["admit"]
            output = cb.entry_output_path(env.header, "distill-train", "dx2-train", dx.TRAIN_JOB)
            self.assertEqual((admitted["seq"], admitted["job"], admitted["path"]), (1, dx.TRAIN_JOB, str(output)))
            self.assertEqual(admitted["dataset_sha256"], got["dataset"]["dataset_sha256"])
            with rss.bind_root(env.root):
                (entry,) = ei.registry_entries(dx.EPOCH)
            self.assertEqual((entry["kind"], entry["scope"], entry["job"], entry["inputs"]),
                             ("student", "production", dx.TRAIN_JOB,
                              {"config_sha256": dx.S1B_CONFIG_SHA256, "dataset_sha256": admitted["dataset_sha256"],
                               "g_run": G_2}))
            code, student, err = env.call2("student")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual((student["seq"], student["path"]), (1, str(output)))
            out = env.lane(self, "dx2-rs-s1b")
            for job in out["lane_spec"]["jobs"]:
                self.assertEqual(flag(job["args"], "--student"), str(output))
            self.assertEqual(out["prerequisite"]["seq"], 1)
            before = self.registry_bytes(env)
            code, _, err = env.call2("admit")
            self.assertEqual(code, dx.EXIT_VOID)
            self.assertIn("already admitted", err)
            self.assertEqual(self.registry_bytes(env), before)
            self.assertEqual(env.call2("student")[0], dx.EXIT_OK)
            # c1 comes from dx2-lab1 alone: dx2-lab's spec regenerates byte-identically now that it has settled.
            self.assertEqual(dx.spec_text(env.build2("dx2-lab")[0]),
                             dx.spec_path(env.plan2, "dx2-lab").read_text())
            # The rest of the M2 order renders (the report lanes' gate prerequisite stands met here), and their
            # writer-shaped chunks pass the report chunk contract (S1b's against the admitted entry).
            receipt = dx.admitted_student(student)
            for lane in ("dx2-rep-s1", "dx2-rep-s1b", "dx2-rep-10x"):
                arm = dx.REPORT_LANES[lane][0]
                env.lane(self, lane, build_for=report_build(arm, student=receipt if arm == "s1b" else None))
            code, out, err = env.call2("sources", "dx2-rep-s1b")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual([job["runs"] for job in out["jobs"]], [[8 * i, 8] for i in range(64)])
            code, out, err = env.call2("sources", "dx-col")  # M1's evidence, at G_1
            self.assertEqual(code, dx.EXIT_OK, err)

    def test_bulk_label_replay_stops_on_its_projection(self):
        """dx2-lab's replay runs dx2-lab's prerequisite, which re-derives the projection: the failed lane's booking
        changed the ledger the projection recorded, so it STOPs for a user ruling (the runbook says so)."""
        with self.chain() as env:
            env.through(self, "lab1")
            env.rule(env.fail(self, "dx2-lab"))
            code, out, err = env.call2("spec", "dx2-lab-2")
            self.assertEqual((code, out), (dx.EXIT_STOP, None), err)
            self.assertIn("is not the projection re-derived now", err)
            self.assertFalse(dx.spec_path(env.plan2, "dx2-lab-2").exists())

    def test_admit_through_replays(self):
        """The chain with failed lanes replayed (the recording, the smoke labels, c1's dx2-lab1, the gate lane and
        the fine-tune): every read goes through the replays, and S1b is admitted from dx2-train-2's job."""
        with self.chain() as env:
            replays = ("dx2-gated", "dx2-smoke-rec", "dx2-smoke-lab", "dx2-lab1", "dx2-train")
            got = env.through(self, "admit", replays=replays)
            job = cb.job_id("dx2-train-2", dx.TRAIN_LABEL)
            output = cb.entry_output_path(env.header, "distill-train", "dx2-train-2", job)
            self.assertEqual((got["admit"]["seq"], got["admit"]["job"], got["admit"]["path"]), (1, job, str(output)))
            with rss.bind_root(env.root):
                (entry,) = ei.registry_entries(dx.EPOCH)
            self.assertEqual(entry["job"], "dx2-train-2.fit.a1")
            self.assertEqual(got["projection"]["lab1"]["job"], "dx2-lab1-2.s-20000.a1")
            self.assertEqual(got["projection"]["lab1"]["charge_cpu_s"], env.lab1_charge())
            self.assertTrue(got["smoke_dataset"]["jobs"])
            self.assertTrue(all(jid.startswith("dx2-smoke-lab-2.") for jid in got["smoke_dataset"]["jobs"]))
            code, student, err = env.call2("student")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual((student["job"], student["path"]), (job, str(output)))
            out = env.lane(self, "dx2-rs-s1b")
            for arm_job in out["lane_spec"]["jobs"]:
                self.assertEqual(flag(arm_job["args"], "--student"), str(output))
            code, labels, err = env.call2("labels", "dx2-lab1")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual([item["job"] for item in labels["jobs"]], ["dx2-lab1-2.s-20000.a1"])
            code, sources, err = env.call2("sources", "dx2-smoke-rec")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual(sources["lane"], "dx2-smoke-rec-2")
            with env.ledger() as ledger:
                lanes = ledger.snapshot()["lanes"]
            for lane in replays:  # each failed lane stays closed with its charge, and its replay settled
                self.assertEqual((lanes[lane]["status"], lanes[f"{lane}-2"]["status"]), ("closed", "closed"))


# -- fix 2: resuming dx2-lab after one failed chunk ------------------------------------------------------------------

def shard_of(job: dict) -> int:
    return int(flag(job["args"], "--shards").split(":")[0])


def resume_evidence(c1: float, timeout: int, failed: int, started: int) -> dict:
    """``lab_partial``'s shape at M2's real schedule (shards 20001-20038 at dx2-lab's ``timeout``): the job of shard
    ``failed`` failed, every shard up to ``started`` was booked, the rest never started."""
    jobs = [rss.job(f"s-{index}", "label-chunk", 8, timeout, "distill_label_entry.py",
                    ["--shards", f"{index}:1", "--output", f"{cb.JOB_DIR_TOKEN}/label"])
            for index in range(20001, 20039)]
    by_id = {cb.job_id("dx2-lab", job["label"]): job for job in jobs}
    return {"spec": rss.lane_spec("dx2-lab", jobs, parallel=2),
            "built": {"lab1": {"c1": c1}, "label_rule": {"timeout_s": timeout}},
            "failed": {"job": f"dx2-lab.s-{failed}.a1", "scheduled": by_id[f"dx2-lab.s-{failed}.a1"]},
            "unstarted": [f"dx2-lab.s-{index}.a1" for index in range(started + 1, 20039)]}


class ResumeFigureTests(unittest.TestCase):
    C1 = 40.79917  # the GO projection's c1 (dx2-lab1's 10,444.59 CPU-s over 256 fights)

    def test_resume_figures_at_the_real_state(self):
        """M2's stop: 20012 timed out, 20001-20015 were booked, 20016-20038 never started (F_U 5,618 fights)."""
        figures = dx.resume_figures(resume_evidence(self.C1, 4380, 20012, 20015))
        (straggler,) = figures["jobs"]["dx2-lab-s"]
        self.assertEqual((straggler["label"], straggler["timeout"], straggler["cpus"]), ("s-20012", 14400, 8))
        self.assertEqual([shard_of(job) for job in figures["jobs"]["dx2-lab-r"]], list(range(20016, 20039)))
        self.assertTrue(all(job["timeout"] == 4380 for job in figures["jobs"]["dx2-lab-r"]))
        self.assertEqual(figures["fights"], {"dx2-lab-s": 256, "dx2-lab-r": 19 * 256 + 217 + 256 + 256 + 25})
        self.assertEqual(figures["fights"]["dx2-lab-r"], 5618)
        (e_s, r_s), (e_r, r_r) = figures["estimates"]["dx2-lab-s"], figures["estimates"]["dx2-lab-r"]
        self.assertEqual(r_s, 32.666667)
        self.assertEqual(r_s, rss.ceil_core_h(8 * (14400 + 300) / 3600))
        self.assertEqual(r_r, rss.ceil_core_h(1.5 * self.C1 * 5618 / 3600))
        self.assertEqual(r_r, 95.504058)
        self.assertAlmostEqual(e_s, self.C1 * 256 / 3600, places=12)
        self.assertAlmostEqual(e_r, self.C1 * 5618 / 3600, places=12)
        rule = figures["rest_rule"]
        self.assertEqual((rule["f_u"], rule["f_last"], rule["last_jobs"], rule["timeout_s"]), (5618, 281, 2, 4380))
        self.assertEqual(rule["bound_core_h"], 8 * 4680 / 3600)
        self.assertAlmostEqual(rule["last_launch_floor_core_h"], (5618 - 281) * self.C1 / 3600 + 2 * 10.4, places=9)
        self.assertAlmostEqual(rule["last_launch_floor_core_h"], 81.284770, places=6)
        self.assertTrue(rule["floor_fits"])
        # A floor above the approved term does not fit (it is a check, never a booking).
        low = dx.resume_figures(resume_evidence(5.0, 4380, 20012, 20015))["rest_rule"]
        self.assertGreater(low["last_launch_floor_core_h"], low["reservation_core_h"])
        self.assertFalse(low["floor_fits"])

    def test_forecast_with_the_resume_lanes(self):
        resume = dx.resume_figures(resume_evidence(self.C1, 4380, 20012, 20015))["estimates"]
        estimates = dx.lane_estimates(self.C1)
        common = {"commitment": 91.2, "ledger_committed": 700.0, "ledger_cap": 800.0, "c": self.C1}
        at_s = dx.forecast_values("dx2-lab-s", reservation=resume["dx2-lab-s"][1], resume=resume, **common)
        self.assertEqual([item["lane"] for item in at_s["later"]],
                         ["dx2-lab-r", "dx2-train", "dx2-rs-s1b", "dx2-rep-s1", "dx2-rep-s1b", "dx2-rep-10x"])
        self.assertEqual((at_s["later"][0]["expected_core_h"], at_s["later"][0]["reservation_core_h"]),
                         resume["dx2-lab-r"])
        self.assertEqual(at_s["expected_core_h"], resume["dx2-lab-s"][0])
        # need = C + E_s + max(R_r, E_r + R_train, ...): the training booking after the rest peaks.
        e_s, e_r = resume["dx2-lab-s"][0], resume["dx2-lab-r"][0]
        self.assertEqual(at_s["peak_lane"], "dx2-train")
        self.assertAlmostEqual(at_s["need_core_h"], 91.2 + e_s + e_r + 32.666667, places=9)
        self.assertAlmostEqual(at_s["need_core_h"], 190.437312, places=5)
        self.assertTrue(at_s["project_fits"] and at_s["ledger_fits"])
        self.assertAlmostEqual(at_s["ledger_need_core_h"], 700.0 + at_s["need_core_h"] - 91.2, places=9)
        at_r = dx.forecast_values("dx2-lab-r", reservation=resume["dx2-lab-r"][1], resume=resume,
                                  **{**common, "commitment": 91.2 + e_s})
        self.assertEqual(at_r["later"][0]["lane"], "dx2-train")
        self.assertAlmostEqual(at_r["need_core_h"], at_s["need_core_h"], places=9)
        # Separate checks: the project cap and the ledger cap.
        over = dx.forecast_values("dx2-lab-s", reservation=resume["dx2-lab-s"][1], resume=resume,
                                  **{**common, "commitment": 240.0 - (at_s["need_core_h"] - 91.2) + 1e-6})
        self.assertEqual((over["project_fits"], over["ledger_fits"]), (False, True))
        ledger_over = dx.forecast_values("dx2-lab-s", reservation=resume["dx2-lab-s"][1], resume=resume,
                                         **{**common, "ledger_committed": 800.0 - (at_s["need_core_h"] - 91.2) + 1e-6})
        self.assertEqual((ledger_over["project_fits"], ledger_over["ledger_fits"]), (True, False))
        # Without a resumed dx2-lab the resume lanes are never later lanes: dx2-lab's (the projection's) and every
        # earlier lane's forecast is unchanged.
        normal = dx.forecast_values("dx2-lab", reservation=dx.label_reservation(self.C1), **common)
        self.assertEqual(normal["later"][0]["lane"], "dx2-train")
        self.assertNotIn("dx2-lab-s", [item["lane"] for item in dx.forecast_values(
            "dx2-gated", reservation=8.0, **common)["later"]])
        self.assertEqual(set(estimates) & set(dx.RESUME_LANES), set())

    def test_names(self):
        self.assertEqual(dx.M2_ORDER[dx.M2_ORDER.index("dx2-lab"):dx.M2_ORDER.index("dx2-train")],
                         ("dx2-lab", "dx2-lab-s", "dx2-lab-r"))
        self.assertEqual((dx.RESUME_LANES, dx.STRAGGLER_TIMEOUT_S), (("dx2-lab-s", "dx2-lab-r"), 14400))
        for lane in dx.RESUME_LANES:
            self.assertNotIn(f"{lane}-2", dx.M2_REPLAYS)
            self.assertNotIn(f"{lane}-3", dx.M2_SECOND_REPLAYS)
            self.assertEqual((dx.M2_NO_REPLAYS[f"{lane}-2"], dx.M2_NO_REPLAYS[f"{lane}-3"]), (lane, lane))
        self.assertEqual(set(dx.M2_REPLAYS), {f"{lane}-2" for lane in M2_NORMAL})
        self.assertEqual(dx.planned_entries()[20012], 256)
        self.assertEqual((dx.planned_entries()[20035], dx.planned_entries()[20038], len(dx.planned_entries())),
                         (217, 25, 39))


class ResumeSkippedTests(_M2Case):
    def test_resume_lanes_only_after_a_failed_lab(self):
        """Before dx2-lab, or after it settled normally, the resume lanes STOP and are no predecessors."""
        with self.env() as env, m2_fakes(env):
            walk2(self, env, until="dx2-lab")
            for lane in dx.RESUME_LANES:
                code, out, err = env.call2("spec", lane)
                self.assertEqual((code, out), (dx.EXIT_STOP, None), err)
            code, out, err = env.call2("spec", "dx2-lab")
            self.assertEqual(code, dx.EXIT_OK, err)
            env.run_printed(out)
            for lane in (*dx.RESUME_LANES, *dx.M2_NO_REPLAYS):
                code, out, err = env.call2("spec", lane)
                self.assertEqual((code, out), (dx.EXIT_STOP, None), err)
                self.assertFalse(os.path.lexists(dx.spec_path(env.plan2, lane)))
            self.assertIn("exists only after a failed dx2-lab chunk", env.call2("spec", "dx2-lab-s")[2])
            self.assertIn("never replayed", env.call2("spec", "dx2-lab-r-2")[2])
            with env.facts2() as facts:
                self.assertFalse(dx.lab_resumed(facts))
            code, out, err = env.call2("spec", "dx2-train")  # dx2-lab settled: the resume lanes are skipped
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual([item["lane"] for item in out["forecast"]["later"]][:1], ["dx2-rs-s1b"])
            with env.ledger() as ledger:
                self.assertFalse(set(ledger.snapshot()["lanes"]) & set(dx.RESUME_LANES))


class ResumeRunbookTests(unittest.TestCase):
    def test_runbook_resume_section(self):
        """The resume runs close-lane, clear-halt, the controller-only pin move (G_C recorded with set -C, $G and
        G_RUN left at G_3), lane dx2-lab-s, lane dx2-lab-r and dx dataset, in that order; M1's text is untouched."""
        text = (REPO / "docs/neural-distill-10x.md").read_text()
        m2 = text.split("# DISTILL-10X M2 runbook (S1b)", 1)[1]
        section = m2.split("## Resuming bulk labelling after a failed chunk", 1)[1].split("\n## ", 1)[0]
        steps = ["close-lane", "clear-halt", "switch --detach", "distill-10x/G_C", "`dx spec dx2-lab-s`",
                 "`dx spec dx2-lab-r`", "`dx dataset`"]
        positions = [section.index(step) for step in steps]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("(set -C; printf '%s\\n' \"$G_C\" > ~/scratch/spire-learn/distill-10x/G_C)", section)
        self.assertNotIn('git -C "$G" switch', section)
        self.assertNotIn('G_RUN="$G_C"', section)
        self.assertNotIn("Resuming bulk labelling", text.split("# DISTILL-10X M2 runbook (S1b)", 1)[0])


class DropRunbookTests(unittest.TestCase):
    def test_runbook_drop_section(self):
        """Fix 3's section: close-lane dx2-lab-s, clear-halt, the controller-only pin move recorded as G_C2 with set
        -C, lane dx2-lab-r, dx labels dx2-lab, dx dataset and M2-R5, in that order; the results doc reports the drop
        and the unknown stuck fight; M1's text is untouched."""
        text = (REPO / "docs/neural-distill-10x.md").read_text()
        m1, m2 = text.split("# DISTILL-10X M2 runbook (S1b)", 1)
        section = m2.split("## Dropping shard 20012 (user ruling 2026-12-17)", 1)[1].split("\n## ", 1)[0]
        steps = ["--name dx2-lab-s", "clear-halt", "distill-10x/G_C2", "`dx spec dx2-lab-r`", "`dx labels dx2-lab`",
                 "`dx dataset`", "M2-R5"]
        positions = [section.index(step) for step in steps]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("(set -C; printf '%s\\n' \"$G_C2\" > ~/scratch/spire-learn/distill-10x/G_C2)", section)
        self.assertNotIn('git -C "$G" switch', section)
        self.assertNotIn('G_RUN="$G_C2"', section)
        self.assertIn("results doc must report the drop", section)
        self.assertIn("unknown", section)
        self.assertNotIn("Dropping shard 20012", m1)


@contextlib.contextmanager
def ledger_seen(**edits):
    """``ledger_view`` with ``edits[key](value)`` applied to its view: a test's other ledger history."""
    real = dx.ledger_view

    def view(plan):
        seen = copy.deepcopy(real(plan))
        for key, edit in edits.items():
            seen[key] = edit(seen[key])
        return seen

    with patch.object(dx, "ledger_view", view):
        yield


class _RefusalCase(_ChainCase):
    def refused(self, env, lane: str, text: str) -> None:
        """``spec <lane>`` STOPs naming ``text``, writing no spec and booking nothing."""
        path = dx.spec_path(env.plan2, lane)
        with env.ledger() as ledger:
            before = (path.read_bytes() if path.exists() else None, copy.deepcopy(ledger.snapshot()["lanes"]))
        got, out, err = env.call2("spec", lane)
        self.assertEqual((got, out), (dx.EXIT_STOP, None), err)
        self.assertIn(text, err)
        with env.ledger() as ledger:
            self.assertEqual((path.read_bytes() if path.exists() else None, ledger.snapshot()["lanes"]), before)


class ResumeTests(_RefusalCase):
    def test_resume_lanes_and_admission_through_the_union(self):
        with self.chain() as env:
            got = env.through(self, "admit", resume={})
            lab = got["lab"]["lane_spec"]
            by_label = {job["label"]: job for job in lab["jobs"]}
            self.assertEqual([job["label"] for job in lab["jobs"]], [f"s-{20001 + i}" for i in range(7)])
            # dx2-lab-s: the failed job's shard alone, parallel 1, at 14,400 s, booked at its bound.
            straggler = got["straggler"]
            (job,) = straggler["lane_spec"]["jobs"]
            self.assertEqual(cb.job_id("dx2-lab-s", job["label"]), "dx2-lab-s.s-20003.a1")
            self.assertEqual({**job, "timeout": by_label["s-20003"]["timeout"]}, by_label["s-20003"])
            self.assertEqual((job["timeout"], job["cpus"], straggler["lane_spec"]["parallel"]), (14400, 8, 1))
            self.assertEqual(straggler["reservation_core_h"], 32.666667)
            self.assertEqual(straggler["built_from"]["failed_job"], "dx2-lab.s-20003.a1")
            self.assertTrue(straggler["built_from"]["failed_timed_out"])
            # dx2-lab-r: the jobs never started, in shard order, exactly dx2-lab's (its timeout too), parallel 2.
            rest = got["rest"]
            self.assertEqual([cb.job_id("dx2-lab-r", job["label"]) for job in rest["lane_spec"]["jobs"]],
                             ["dx2-lab-r.s-20006.a1", "dx2-lab-r.s-20007.a1"])
            self.assertEqual(rest["lane_spec"]["jobs"], [by_label["s-20006"], by_label["s-20007"]])
            self.assertEqual(rest["lane_spec"]["parallel"], 2)
            c1 = got["projection"]["lab1"]["c1"]
            f_u = sum(dx.planned_entries()[shard] for shard in (20006, 20007))
            self.assertEqual(rest["reservation_core_h"], rss.ceil_core_h(1.5 * c1 * f_u / 3600))
            self.assertTrue(rest["built_from"]["rest_rule"]["floor_fits"])
            for lane, out in (("dx2-lab-s", straggler), ("dx2-lab-r", rest)):  # what $G's supervisor runs
                loaded, specs, spare, options = cb.load_lane_spec(Path(out["spec_file"]))
                self.assertEqual((loaded, spare, options["parallel"]), (lane, None, out["lane_spec"]["parallel"]))
                for spec in specs:
                    prepared = cb.Prepared(spec, env.header)
                    self.assertEqual(prepared.job_dir, env.root / cb.NEURAL_COMBAT / cb.KINDS["label-chunk"].root
                                     / lane / prepared.job_id)
                    runner = rc.build_parser().parse_args(prepared.runner_argv[2:])
                    entry_args = runner.entry_args[1:] if runner.entry_args[:1] == ["--"] else runner.entry_args
                    args = parse_main(label.main, entry_args)
                    original = parse_main(label.main, by_label[spec.label]["args"])
                    self.assertEqual({**vars(args), "output": None}, {**vars(original), "output": None})
                    self.assertEqual(args.output, prepared.job_dir / "label")
            for out in (straggler, rest):  # the GO projection's lab1, and the collection the jobs pin
                self.assertEqual(out["prerequisite"]["verdict"], "GO")
                self.assertEqual(out["prerequisite"]["c1_cpu_s_per_fight"], c1)
                self.assertEqual(out["prerequisite"]["checked_collection_sha256"], sha(got["manifest"].read_bytes()))
                for job in out["lane_spec"]["jobs"]:
                    self.assertEqual(flag(job["args"], "--run-cases-sha256"), sha(got["manifest"].read_bytes()))
            # The forecast at dx2-lab-s: C holds dx2-lab's reconciled charge; dx2-lab-r is a later lane.
            fc = straggler["forecast"]
            self.assertEqual(fc["later"][0], {"lane": "dx2-lab-r", "expected_core_h": c1 * f_u / 3600,
                                              "reservation_core_h": rest["reservation_core_h"]})
            self.assertEqual(fc["expected_core_h"], c1 * dx.planned_entries()[20003] / 3600)
            self.assertEqual(rest["forecast"]["later"][0]["lane"], "dx2-train")
            # The dataset: dx2-lab1, dx2-lab's successful jobs, dx2-lab-s and dx2-lab-r, each shard once; never the
            # failed job.
            jobs = got["dataset"]["jobs"]
            self.assertEqual(sorted(jobs), sorted(["dx2-lab1.s-20000.a1", "dx2-lab.s-20001.a1", "dx2-lab.s-20002.a1",
                                                   "dx2-lab.s-20004.a1", "dx2-lab.s-20005.a1", "dx2-lab-s.s-20003.a1",
                                                   "dx2-lab-r.s-20006.a1", "dx2-lab-r.s-20007.a1"]))
            self.assertEqual(sorted(item["shard"] for item in jobs.values()), list(range(20000, 20008)))
            self.assertEqual(got["dataset"]["fights"], dx.planned_fights()["total"])
            # ``labels dx2-lab`` reports the bulk union (every dx2-lab shard once); the internal read of dx2-lab is
            # its successful jobs alone.
            code, labels, err = env.call2("labels", "dx2-lab")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual((labels["resumed"], labels["lanes"]), (True, ["dx2-lab", "dx2-lab-s", "dx2-lab-r"]))
            self.assertEqual([item["job"] for item in labels["jobs"]],
                             ["dx2-lab.s-20001.a1", "dx2-lab.s-20002.a1", "dx2-lab.s-20004.a1", "dx2-lab.s-20005.a1",
                              "dx2-lab-s.s-20003.a1", "dx2-lab-r.s-20006.a1", "dx2-lab-r.s-20007.a1"])
            self.assertEqual(sorted(item["shard"] for item in labels["jobs"]),
                             sorted(shard_of(job) for job in lab["jobs"]))
            self.assertEqual(labels["totals"]["fights"], sum(dx.PLANNED["train"]) + sum(dx.PLANNED["validation"])
                             - dx.planned_fights()["first"])
            with env.facts2() as facts:
                self.assertEqual([item["job"] for item in dx.labels_contract(facts, "dx2-lab")],
                                 ["dx2-lab.s-20001.a1", "dx2-lab.s-20002.a1", "dx2-lab.s-20004.a1",
                                  "dx2-lab.s-20005.a1"])
            for lane in dx.RESUME_LANES:
                self.assertEqual(env.call2("labels", lane)[0], dx.EXIT_OK)
            # Admitted from the union's dataset; the student and the later lanes read through it.
            self.assertEqual(got["admit"]["dataset_sha256"], got["dataset"]["dataset_sha256"])
            self.assertEqual(env.call2("student")[0], dx.EXIT_OK)
            env.lane(self, "dx2-rs-s1b")
            # The resume lanes are never replayed, and dx2-lab is not also replayed.
            for lane in dx.M2_NO_REPLAYS:
                self.refused(env, lane, "never replayed")
            self.refused(env, "dx2-lab-2", "resumed through dx2-lab-s, dx2-lab-r")
            self.refused(env, "dx2-lab-s", "already admitted")
            with env.facts2() as facts, patch.object(dx, "DROPPED_SHARDS", (20003,)):
                self.assertIsNone(dx.straggler_dropped(facts))  # a straggler that settled is never dropped (fix 3)
                with self.assertRaisesRegex(dx.Stop, "0 HALTs naming it"):
                    dx.straggler_drop(facts)
            with env.facts2() as facts:
                self.assertTrue(dx.lab_resumed(facts))
                with self.assertRaisesRegex(dx.Stop, "lane dx2-lab: "):
                    dx.settled(facts, "dx2-lab")  # dx2-lab itself is never settled
                for lane in dx.RESUME_LANES:
                    dx.settled(facts, lane)
            with env.ledger() as ledger:  # the failed job's charge stays in the commitment
                lanes = ledger.snapshot()["lanes"]
            self.assertEqual({lanes[lane]["status"] for lane in ("dx2-lab", *dx.RESUME_LANES)}, {"closed"})

    def test_resume_order_and_mode_refusals(self):
        with self.chain() as env:
            env.through(self, "lab1")
            out = env.partial_lab(self)
            self.refused(env, "dx2-lab-s", "the ledger is HALTed")  # the lane open, the HALT standing
            self.refused(env, "dx2-train", "lane dx2-lab is open, not closed")
            env.budget(out["commands"][2])
            self.refused(env, "dx2-lab-s", "the ledger is HALTed")  # closed, the ruling not yet recorded
            env.budget(["python3.12", "cpu_budget.py", "clear-halt", "--state-dir", str(env.state), "--reason",
                        "test: fix PR, then resume"])
            self.refused(env, "dx2-lab-r", "lane dx2-lab-s is not admitted")  # the rest needs the straggler
            code, out, err = env.call2("labels", "dx2-lab")  # the bulk union waits for both resume lanes
            self.assertEqual((code, out), (dx.EXIT_STOP, None), err)
            self.assertIn("lane dx2-lab-s is not admitted", err)
            self.refused(env, "dx2-train", "lane dx2-lab-s is not admitted")
            failed = "dx2-lab.s-20003.a1"
            reason = f"lane dx2-lab: job {failed} failed (failed)"
            halts = {
                "two HALTs naming dx2-lab": (lambda halts: halts + [reason], "2 HALTs naming it"),
                "a HALT naming no failed job": (
                    lambda halts: [h.replace(reason, "lane dx2-lab is at its reservation: job x") for h in halts],
                    "names no failed job"),
                "a job outside the schedule": (
                    lambda halts: [h.replace("s-20003", "s-29999") for h in halts], "not one of its scheduled jobs"),
                "a job never booked": (
                    lambda halts: [h.replace("s-20003", "s-20007") for h in halts], "holding dx2-lab.s-20007.a1"),
            }
            for case, (edit, text) in halts.items():
                with self.subTest(case=case), ledger_seen(halts=edit):
                    self.refused(env, "dx2-lab-s", text)

            def booking(jid, status):
                def edit(jobs):
                    jobs[jid]["end_status"] = status
                    return jobs
                return edit

            bookings = {"another job failed": (booking("dx2-lab.s-20002.a1", "failed"), "reconciled 'failed'"),
                        "the failed job's booking succeeded": (booking(failed, "success"),
                                                               "do not both show the failure")}
            for case, (edit, text) in bookings.items():
                with self.subTest(case=case), ledger_seen(jobs=edit):
                    self.refused(env, "dx2-lab-s", text)
            # Host records: a successful job's not at --g-run, the failed job's showing success, one missing.
            jobs_dir = env.state / cb.JOBS_SUBDIR

            @contextlib.contextmanager
            def edited(jid, edit):
                path = jobs_dir / f"{jid}.json"
                original = path.read_text()
                record = json.loads(original)
                edit(record)
                path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
                try:
                    yield
                finally:
                    path.write_text(original)

            def at_g1(record):
                for state in (record["revision"], record["end"]["revision"], record["end"]["learner_start"],
                              record["end"]["learner_end"], record["manifest"]["learner"]):
                    state["head"] = G_1

            with edited("dx2-lab.s-20001.a1", at_g1):
                self.refused(env, "dx2-lab-s", f"not clean at --g-run {G_2}")
            with edited(failed, lambda record: record["end"].update(status="success", runner_success=True,
                                                                    output_ok=True)):
                self.refused(env, "dx2-lab-s", "do not both show the failure")

            def never_booked(record):  # what recovery writes for a job it never booked, on this booked job
                record.update(phase="ended", spawn_intent=None, runner=None, deadline_t=None, manifest=None,
                              container=None, absence_t=None, polls=[], manifest_overdue=False)
                record["end"] = {"t": record["end"]["t"], "status": "never_booked", "runner_success": False,
                                 "charge_cpu_s": 0.0, "charged_cpu_s": 0.0, "digests": {}, "digest_errors": []}

            with edited(failed, never_booked):  # the host reader accepts it alone; its booking contradicts it
                with rss.bind_root(env.root):
                    record, _ = nr.load_job(failed)
                self.assertEqual(record["end"]["status"], "never_booked")
                self.refused(env, "dx2-lab-s", "contradicts its booking")
                self.refused(env, "dx2-lab-s", "a never_booked end block on a booked job")
            missing = jobs_dir / "dx2-lab.s-20004.a1.json"
            saved = missing.read_bytes()
            missing.unlink()
            self.refused(env, "dx2-lab-s", "are not exactly its booked jobs")
            missing.write_bytes(saved)
            # A replay of dx2-lab, once specced, stands for it: dx2-lab is no longer resumed.
            replay = dx.spec_path(env.plan2, "dx2-lab-2")
            dx.write_spec(replay, {"lane": "dx2-lab-2"})
            self.refused(env, "dx2-lab-s", "exists only after a failed dx2-lab chunk")
            replay.unlink()
            # Every refusal left nothing behind: the straggler specs now, then the rest.
            out = env.label_lane(self, "dx2-lab-s")
            self.assertEqual(out["reservation_core_h"], 32.666667)
            self.refused(env, "dx2-lab-s-2", "never replayed")
            code, out, err = env.call2("labels", "dx2-lab")
            self.assertEqual((code, out), (dx.EXIT_STOP, None), err)
            self.assertIn("lane dx2-lab-r is not admitted", err)
            env.label_lane(self, "dx2-lab-r")
            code, out, err = env.call2("labels", "dx2-lab")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual(sorted(item["shard"] for item in out["jobs"]), list(range(20001, 20008)))

    def test_rest_floor_above_its_reservation_stops(self):
        with self.chain() as env:
            env.through(self, "lab1")
            env.rule(env.partial_lab(self))
            env.label_lane(self, "dx2-lab-s")
            with patch.object(dx, "LABEL_FACTOR", 0.5):  # the rest's approved term below its two-job floor
                self.refused(env, "dx2-lab-r", "last-launch floor above the approved reservation")
            env.label_lane(self, "dx2-lab-r")

    def test_partial_settlement_voids(self):
        with self.chain() as env:
            env.through(self, "lab", resume={})
            real = dx.labels_contract

            def rest_edited(edit):
                def labels(facts, lane):
                    jobs = real(facts, lane)
                    return edit(jobs) if lane == "dx2-lab-r" else jobs
                return labels

            def failed_job(facts, lane):  # the straggler's chunk passed off as the failed dx2-lab job's
                jobs = real(facts, lane)
                if lane == "dx2-lab-s":
                    return [{**jobs[0], "job": "dx2-lab.s-20003.a1"}]
                return jobs

            union = "dx2-lab's bulk labels (dx2-lab, dx2-lab-s, dx2-lab-r) label shards"
            for case, labels, text in (("a shard twice", rest_edited(lambda jobs: jobs + jobs[:1]), union),
                                       ("a shard missing", rest_edited(lambda jobs: jobs[1:]), union),
                                       ("the failed job", failed_job, "hold a failed job")):
                with self.subTest(case=case), patch.object(dx, "labels_contract", labels):
                    code, out, err = env.call2("dataset")
                    self.assertEqual((code, out), (dx.EXIT_VOID, None), err)
                    self.assertIn(text, err)
                    self.assertFalse(os.path.lexists(dx.dataset_path(env.plan2, smoke=False)))
                    self.assertFalse(os.path.lexists(dx.gate_document(env.plan2, "dataset.json")))
            # A successful dx2-lab job's output changed after it ended.
            chunk = Path(env.jobs_of("dx2-lab")[0]["entry_output"])
            path = chunk / label.REPORT
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            self.assertEqual(env.call2("labels", "dx2-lab")[0], dx.EXIT_VOID)
            self.assertEqual(env.call2("dataset")[0], dx.EXIT_VOID)
            self.assertFalse(os.path.lexists(dx.dataset_path(env.plan2, smoke=False)))
            path.write_bytes(original)
            code, document, err = env.call2("dataset")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertNotIn("dx2-lab.s-20003.a1", document["jobs"])
            with env.facts2() as facts:
                lanes, jobs, dropped = dx.label_union(facts)
                self.assertIsNone(dropped)  # dx2-lab-s settled: no drop mode
                self.assertEqual(lanes, ("dx2-lab1", "dx2-lab", "dx2-lab-s", "dx2-lab-r"))
                self.assertEqual(dx.derive_dataset(facts)[0], document)



# -- fix 3: dropping the straggler's shard ---------------------------------------------------------------------------

class DropTests(_RefusalCase):
    """The chain's straggler is shard 20003 (the real one is 20012): the ruling's constant stands patched to it."""

    @contextlib.contextmanager
    def chain(self):
        with super().chain() as env, patch.object(dx, "DROPPED_SHARDS", (20003,)):
            yield env

    def test_drop_union_dataset_and_admission(self):
        with self.chain() as env:
            env.through(self, "lab1")
            lab = env.partial_lab(self)
            env.rule(lab, "test: fix PR, then resume")
            fix2_rest = dx.spec_text(env.build2("dx2-lab-r")[0])  # the rest as fix 2 renders it
            straggler = env.straggler_fails(self, real_output=True)  # a chunk of 20003 exists in its output
            env.rule(straggler, "test: drop 20003, finish M2")
            with env.facts2() as facts:
                dropped = dx.straggler_dropped(facts)
            self.assertEqual({key: dropped[key] for key in ("job", "lab_job", "shards", "outcome", "timed_out")},
                             {"job": "dx2-lab-s.s-20003.a1", "lab_job": "dx2-lab.s-20003.a1", "shards": [20003],
                              "outcome": "failed", "timed_out": True})
            self.assertEqual(dropped["ruling"], dx.DROP_RULING)
            code, out, err = env.call2("labels", "dx2-lab")  # waits for dx2-lab-r
            self.assertEqual((code, out), (dx.EXIT_STOP, None), err)
            self.assertIn("lane dx2-lab-r is not admitted", err)
            self.refused(env, "dx2-train", "lane dx2-lab-r is not admitted")
            rest = env.label_lane(self, "dx2-lab-r")
            # dx2-lab-r: fix 2's bytes; dx2-lab-s is no predecessor, and its charge stays in C.
            self.assertEqual(dx.spec_path(env.plan2, "dx2-lab-r").read_text(), fix2_rest)
            self.assertEqual(rest["dropped_straggler"]["job"], "dx2-lab-s.s-20003.a1")
            self.assertEqual([item["lane"] for item in rest["forecast"]["later"]][:1], ["dx2-train"])
            with env.facts2() as facts:
                lanes = facts.lanes()
            self.assertEqual((lanes["dx2-lab-s"]["status"], lanes["dx2-lab-s"]["reconciled_cpu_s"]), ("closed", CHARGE))
            f_u = sum(dx.planned_entries()[shard] for shard in (20006, 20007))
            self.assertEqual(rest["reservation_core_h"],
                             rss.ceil_core_h(1.5 * rest["prerequisite"]["c1_cpu_s_per_fight"] * f_u / 3600))
            # labels dx2-lab: dx2-lab's successes and dx2-lab-r, every shard but 20003 once.
            code, labels, err = env.call2("labels", "dx2-lab")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual((labels["lanes"], labels["dropped_shards"]), (["dx2-lab", "dx2-lab-r"], [20003]))
            self.assertEqual(sorted(item["shard"] for item in labels["jobs"]), [20001, 20002, 20004, 20005, 20006,
                                                                              20007])
            # The union is VOID on a shard twice or missing, or a dropped shard's chunk, even a real one.
            real = dx.labels_contract

            def rest_edited(edit):
                def labels_of(facts, lane):
                    jobs = real(facts, lane)
                    return edit(jobs) if lane == "dx2-lab-r" else jobs
                return labels_of

            straggler_chunk = {"job": "dx2-lab-s.s-20003.a1", "shard": 20003}
            for case, labels_of in (("a shard twice", rest_edited(lambda jobs: jobs + jobs[:1])),
                                    ("a shard missing", rest_edited(lambda jobs: jobs[1:])),
                                    ("the dropped shard", rest_edited(lambda jobs: jobs + [{**jobs[0],
                                                                                           **straggler_chunk}]))):
                with self.subTest(case=case), patch.object(dx, "labels_contract", labels_of):
                    code, out, err = env.call2("dataset")
                    self.assertEqual((code, out), (dx.EXIT_VOID, None), err)
                    self.assertIn("(its dropped shards excluded)", err)
                    self.assertFalse(os.path.lexists(dx.dataset_path(env.plan2, smoke=False)))
                    self.assertEqual(env.call2("labels", "dx2-lab")[0], dx.EXIT_VOID)
            with patch.object(dx, "labels_contract", rest_edited(lambda jobs: [{**jobs[0], "job": dropped["job"]},
                                                                               *jobs[1:]])):
                code, _, err = env.call2("dataset")
                self.assertEqual(code, dx.EXIT_VOID, err)
                self.assertIn("hold a failed job", err)
            # A HALT now (a later one) blocks every command that depends on the drop, until a ruling clears it.
            def halted(case_name):
                with env.ledger() as ledger:
                    ledger.halt(f"test: a later HALT ({case_name})")

            def cleared():
                env.budget(["python3.12", "cpu_budget.py", "clear-halt", "--state-dir", str(env.state), "--reason",
                            "test: the user's ruling on the later HALT"])

            halted("before the dataset")
            for argv in (("labels", "dx2-lab"), ("dataset",)):
                code, out, err = env.call2(*argv)
                self.assertEqual((code, out), (dx.EXIT_STOP, None), err)
                self.assertIn("the ledger is HALTed: the drop of shards [20003]", err)
            self.assertFalse(os.path.lexists(dx.dataset_path(env.plan2, smoke=False)))
            self.assertFalse(os.path.lexists(dx.gate_document(env.plan2, "dataset.json")))
            with env.facts2() as facts, self.assertRaises(dx.DropHalted):
                dx.straggler_dropped(facts)
            cleared()
            # The dataset document records the drop; the collection itself is still PLANNED (unchanged).
            code, document, err = env.call2("dataset")
            self.assertEqual(code, dx.EXIT_OK, err)
            manifest = json.loads(dx.collection_manifest(env.plan2, smoke=False).read_text())
            entries = {block["index"]: (block["split"], block["entries"]) for block in manifest["shards"]}
            kept = {index: value for index, value in entries.items() if index != 20003}
            self.assertEqual(document["dropped_shards"], [20003])
            self.assertEqual(document["dropped_fights"], entries[20003][1])
            self.assertEqual(document["dropped_jobs"], ["dx2-lab-s.s-20003.a1", "dx2-lab.s-20003.a1"])
            self.assertEqual(document["planned_fights"], sum(n for _, n in kept.values()))
            self.assertEqual(document["planned_fights"], dx.planned_fights()["total"] - entries[20003][1])
            self.assertEqual(document["planned_fights_by_split"],
                             {split: sum(n for s, n in kept.values() if s == split) for split in ("train",
                                                                                                  "validation")})
            self.assertEqual(document["drop_ruling"], dx.DROP_RULING)
            self.assertEqual(document["fights"], document["planned_fights"])
            self.assertEqual(document["projected_passes"], dx.STEPS * dx.BATCH_ROWS / document["rows"]["train"])
            self.assertEqual(sorted(item["shard"] for item in document["jobs"].values()),
                             sorted(set(entries) - {20003}))
            self.assertFalse({"dx2-lab-s.s-20003.a1", "dx2-lab.s-20003.a1"} & set(document["jobs"]))
            with env.facts2() as facts:
                self.assertEqual(dx.collection_contract(facts, dx.collection_manifest(env.plan2, smoke=False))
                                 ["counts"]["fights"], dx.planned_fights()["total"])
                self.assertEqual(dx.derive_dataset(facts)[0], document)
                with self.assertRaisesRegex(dx.Stop, "lane dx2-lab-s HALTed the ledger"):
                    dx.settled(facts, "dx2-lab-s")  # the straggler is never settled
            # Train, admit and the student through the union; the later lanes need no dx2-lab-s.
            env.lane(self, "dx2-train", build_for=lambda job: env.train_output(document["dataset_sha256"]))
            halted("before admit")
            with rss.bind_root(env.root):
                registry = ei.registry_path(dx.EPOCH)
            before = registry.read_bytes() if registry.exists() else None
            for argv in (("admit",), ("spec", "dx2-rs-s1b")):
                code, out, err = env.call2(*argv)
                self.assertEqual((code, out), (dx.EXIT_STOP, None), err)
                self.assertIn("the ledger is HALTed", err)
            self.assertEqual(registry.read_bytes() if registry.exists() else None, before)
            cleared()
            code, admitted, err = env.call2("admit")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual(admitted["dataset_sha256"], document["dataset_sha256"])
            self.assertEqual(env.call2("student")[0], dx.EXIT_OK)
            halted("before the gate")
            self.assertEqual(env.call2("student")[0], dx.EXIT_STOP)
            panel = ({"panel": "rs129", "manifest": "m", "panel_sha256": dx.RS129_PANEL_SHA256, "cases": 0}, {})
            with patch.object(dx, "_panel_contract", lambda *args, **kwargs: panel):  # the gate reaches student
                code, out, err = env.call2("gate")
            self.assertEqual((code, out), (dx.EXIT_STOP, None), err)  # a STOP for the user, never VOID
            self.assertIn("the ledger is HALTed", err)
            self.assertFalse(os.path.lexists(dx.gate_document(env.plan2, "gate.json")))
            stand_in = dx.gate_document(env.plan2, "gate.json")  # report re-derives the gate before reading it
            stand_in.write_text("{}")
            with patch.object(dx, "_panel_contract", lambda *args, **kwargs: panel):
                code, out, err = env.call2("report")
            self.assertEqual((code, out), (dx.EXIT_STOP, None), err)
            self.assertIn("the ledger is HALTed", err)
            self.assertFalse(os.path.lexists(dx.gate_document(env.plan2, "report.json")))
            stand_in.unlink()
            cleared()
            env.lane(self, "dx2-rs-s1b")

    def test_drop_mode_refusals(self):
        with self.chain() as env:
            env.through(self, "lab1")
            env.rule(env.partial_lab(self), "test: fix PR, then resume")
            straggler = env.straggler_fails(self)
            self.refused(env, "dx2-lab-r", "the ledger is HALTed")  # dx2-lab-s open, the HALT standing
            with env.facts2() as facts, self.assertRaisesRegex(dx.Stop, "dx2-lab-s is open, not closed"):
                dx.straggler_drop(facts)
            env.budget(straggler["commands"][2])
            self.refused(env, "dx2-lab-r", "the ledger is HALTed")  # closed, the ruling not yet recorded
            env.budget(["python3.12", "cpu_budget.py", "clear-halt", "--state-dir", str(env.state), "--reason",
                        "test: drop the shard"])
            failed = "dx2-lab-s.s-20003.a1"
            jobs_dir = env.state / cb.JOBS_SUBDIR

            @contextlib.contextmanager
            def edited(edit):
                path = jobs_dir / f"{failed}.json"
                original = path.read_text()
                record = json.loads(original)
                edit(record)
                path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
                try:
                    yield
                finally:
                    path.write_text(original)

            def never_booked(record):
                record.update(phase="ended", spawn_intent=None, runner=None, deadline_t=None, manifest=None,
                              container=None, absence_t=None, polls=[], manifest_overdue=False)
                record["end"] = {"t": record["end"]["t"], "status": "never_booked", "runner_success": False,
                                 "charge_cpu_s": 0.0, "charged_cpu_s": 0.0, "digests": {}, "digest_errors": []}

            def at_revision(revision):
                def edit(record):
                    for state in (record["revision"], record["end"]["revision"], record["end"]["learner_start"],
                                  record["end"]["learner_end"], record["manifest"]["learner"]):
                        state["head"] = revision
                return edit

            def booking(status):
                def edit(jobs):
                    jobs[failed]["end_status"] = status
                    return jobs
                return edit

            cases = {
                "another shard than the ruling's": (patch.object(dx, "DROPPED_SHARDS", (20012,)),
                                                    "not the ruling's [20012]"),
                "a contradictory record (never_booked on the booked job)": (edited(never_booked),
                                                                            "contradicts its booking"),
                "the booking not failed": (ledger_seen(jobs=booking("success")), "do not both show the failure"),
                "a non-timeout exit": (edited(lambda record: record["end"].update(final_exit_status=1)),
                                       "without a runner timeout"),
                "no timeout in manifest-final.json": (patch.object(pl, "timed_out", lambda rec: False),
                                                      "without a runner timeout"),
                "two HALTs naming it": (ledger_seen(halts=lambda halts: halts + [halts[-1]]), "2 HALTs naming it"),
                "a straggler run from a foreign revision": (edited(at_revision(G_1)),
                                                            f"not clean at --g-run {G_2}"),
                "a straggler whose learner changed": (edited(lambda record: record["end"].update(
                    learner_changed=True)), "not clean and unchanged"),
                "a HALT naming no failed job": (
                    ledger_seen(halts=lambda halts: [h.replace(f"job {failed} failed (failed)", "x") for h in halts]),
                    "names no failed job"),
            }
            for case, (context, text) in cases.items():
                with self.subTest(case=case), context:
                    with env.facts2() as facts:
                        self.assertIsNone(dx.straggler_dropped(facts))
                        with self.assertRaisesRegex(dx.Stop, re.escape(text)):
                            dx.straggler_drop(facts)
                    self.refused(env, "dx2-lab-r", "lane dx2-lab-s")  # fix 2's reading: dx2-lab-s must settle
                    code, _, err = env.call2("labels", "dx2-lab")
                    self.assertEqual(code, dx.EXIT_STOP, err)
            # Every refusal left nothing behind: the drop mode holds and the rest specs. Its spec reads nothing after
            # the exclusive create (every read after it fails here), so it is never stranded without its commands.
            with env.facts2() as facts:
                self.assertIsNotNone(dx.straggler_dropped(facts))
            written = []
            real_write = dx.write_spec

            def write(path, spec):
                real_write(path, spec)
                written.append(path)

            def after_write(name):
                real = getattr(dx, name)

                def read(*args, **kwargs):
                    if written:
                        raise OSError(f"test: {name} read after the spec was written")
                    return real(*args, **kwargs)
                return patch.object(dx, name, read)

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(dx, "write_spec", write))
                for name in ("straggler_drop", "lab_partial", "lab_resumed", "ledger_view", "collection_contract",
                             "c1_of", "build_lane", "_settled", "resume_handoff"):
                    stack.enter_context(after_write(name))
                code, out, err = env.call2("spec", "dx2-lab-r")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual(written, [dx.spec_path(env.plan2, "dx2-lab-r")])
            self.assertEqual(out["dropped_straggler"]["job"], failed)
            self.assertEqual(len(out["commands"]), 3)
            env.budget(out["commands"][0])
            for job in out["lane_spec"]["jobs"]:
                env.record("dx2-lab-r", job, build=env.label_output(shard_of(job), smoke=False))
            env.budget(out["commands"][2])
            self.assertEqual(env.call2("labels", "dx2-lab")[0], dx.EXIT_OK)
            self.refused(env, "dx2-lab-s-2", "never replayed")

    def test_a_straggler_failed_without_a_timeout_is_not_dropped(self):
        with self.chain() as env:
            env.through(self, "lab1")
            env.rule(env.partial_lab(self), "test: fix PR, then resume")
            env.rule(env.straggler_fails(self, timed_out=False), "test: drop the shard")
            with env.facts2() as facts, self.assertRaisesRegex(dx.Stop, "without a runner timeout"):
                dx.straggler_drop(facts)
            self.refused(env, "dx2-lab-r", "lane dx2-lab-s HALTed the ledger")
            self.assertEqual(env.call2("dataset")[0], dx.EXIT_STOP)

    def test_an_original_that_failed_without_a_timeout_is_not_dropped(self):
        """The ruling's shard timed out twice: an original dx2-lab job that exited 1 is no drop, even when its
        straggler then timed out."""
        with self.chain() as env:
            env.through(self, "lab1")
            env.rule(env.partial_lab(self, timed_out=False), "test: fix PR, then resume")
            env.rule(env.straggler_fails(self), "test: drop the shard")
            with env.facts2() as facts, self.assertRaisesRegex(
                    dx.Stop, "dx2-lab.s-20003.a1 failed without a runner timeout \\(exit 1\\)"):
                dx.straggler_drop(facts)
            self.refused(env, "dx2-lab-r", "lane dx2-lab-s HALTed the ledger")

    def test_drop_forecast_at_the_real_state(self):
        """The rest's forecast in the drop mode: dx2-lab-r first, then dx2-train, no straggler lane."""
        resume = dx.resume_figures(resume_evidence(ResumeFigureTests.C1, 4380, 20012, 20015))["estimates"]
        c = 91.202422 + 23736.946722 / 3600  # C after close-lane dx2-lab-s (its charge stays in C)
        fc = dx.forecast_values("dx2-lab-r", commitment=c, ledger_committed=664.5, ledger_cap=800.0,
                                c=ResumeFigureTests.C1, reservation=resume["dx2-lab-r"][1], resume=resume)
        self.assertEqual([item["lane"] for item in fc["later"]],
                         ["dx2-train", "dx2-rs-s1b", "dx2-rep-s1", "dx2-rep-s1b", "dx2-rep-10x"])
        self.assertEqual(fc["peak_lane"], "dx2-train")
        self.assertAlmostEqual(fc["need_core_h"], c + resume["dx2-lab-r"][0] + 32.666667, places=9)
        self.assertTrue(fc["project_fits"] and fc["ledger_fits"])
        self.assertEqual(dx.DROPPED_SHARDS, (20012,))
        self.assertEqual(dx.planned_entries()[20012], 256)


# == DISTILL-10X M2 Task 7: report chunks, the smoke, gate DISTILL-10X and the report =================================

_WRITER: dict = {}
S1B_PATH = "/abs/s1b-under-test"  # a fake admitted S1b's raw path (only its receipt is read by these checks)
S1B_DIGESTS = {"summary.json": sha(b"s1b summary"), "checkpoint-best/metadata.json": sha(b"s1b metadata"),
               "checkpoint-best/model.pt": sha(b"s1b weights")}


def s1b_entry(path: str = S1B_PATH) -> dict:
    """``student_contract``'s result for a fake admitted S1b (seq 1)."""
    return {"seq": 1, "path": path, "job": dx.TRAIN_JOB, "digests": dict(S1B_DIGESTS), "dataset_sha256": "d" * 64}


def admit_once(env, lane: str, reservation: float = 20.0) -> None:
    """Admit ``lane`` in the ledger unless it is already (records of a test's synthetic jobs book against it)."""
    with env.ledger() as ledger:
        if lane not in ledger.snapshot()["lanes"]:
            ledger.admit_lane(lane, reservation)


def jsonl_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def jsonl_bytes(rows) -> bytes:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()


def writer_run(search) -> tuple[dict, list[dict], dict]:
    """One run as ``full_run_entry``'s own row builders write it (``test_full_run_entry.SearchHarness`` through
    ``run_chunk``: a hallway, an event, an elite and a boss, all won, then a death on floor 9): its run row, its fight
    rows and its summary's search provenance. ``search`` is None, ``("teacher", name)`` or ``("student", dir)``."""
    key = None if search is None else search[0]
    if key not in _WRITER:
        TMP.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TMP, prefix="writer-") as directory:
            output = Path(directory) / "chunk"
            summary = run_tests.SearchHarness().run(output, run_tests.SearchHarness.args(search=search))
            (run,) = jsonl_rows(output / "runs.jsonl")
            fights = jsonl_rows(output / "fights.jsonl")
        keys = {key_: value for key_, value in summary["provenance"].items()
                if key_.startswith("search_") or key_ == "branch_refusal_fallback"}
        _WRITER[key] = (run, fights, keys)
    return copy.deepcopy(_WRITER[key])


def report_chunk_files(first: int, count: int, *, arm: str, student: dict | None = None, learner: str = G_2,
                       story=None) -> dict[str, bytes]:
    """A report-shaped argmax chunk (``stage2-train`` round 37 indices ``first:count``, the round-28 policy without
    sampling, S1 combat) whose rows are the writer's (``writer_run``): no ``player`` field for ``s1``, ``player`` on
    every row for the teacher (``10x``) and student (``s1-student``, ``s1b``) search arms. The summary's identity is the
    report's; ``story(index, run, fights)`` edits a run before its counts (fights, outcomes, search fights) are
    recomputed."""
    search = None if arm == "s1" else ("teacher", dx.TEACHER) if arm == "10x" else ("student", student["path"])
    provenance = {
        "schema": nr.CHUNK_SUMMARY_SCHEMA, "gym_revision": PINNED_CONTRACT.source_revision, "rules_epoch": "gym-1.2.9",
        "learner": {"revision": learner, "dirty": False, "dirty_paths": [], "source": "runner"},
        "combat_player": "student", "checkpoint": {"sha256": S1CK, "files": {}},
        "student": {"training_summary_sha256": S1_SUMMARY}, "noncombat_player": {"kind": "stage2", "sample": False},
        "stage2": {"policy_summary_sha256": POLICY28, "round": 37, "sample": False, "policy_round": 28,
                   "research_seed": rss.ROLLOUT_SEED},
        "panel": {"name": "stage2-train", "partition": "train", "round": 37, "replica": 200, "size": 65536},
        "partition": "train", "runs": [first, count], "run_seeds": nr._seeds(37, first, count),
        "seed": rss.ROLLOUT_SEED, "character": "ironclad", "ascension": 20, "smoke": False, "record_replay": False,
        "records": None}
    if arm == "10x":
        provenance.update(writer_run(search)[2])
    elif search is not None:
        provenance.update(search_player=f"student:{student['path']}", search_kinds=["elite", "boss"],
                          search_student={"training_summary_sha256": student["training_summary_sha256"],
                                          "checkpoint_sha256": student["checkpoint_sha256"], "chosen_step": 2625,
                                          "chosen_name": "checkpoint-best", "admission": dict(student["admission"])})
    runs, fights = [], []
    for index, seed in zip(range(first, first + count), nr._seeds(37, first, count)):
        run, rows, _ = writer_run(search)
        run_id = full.run_id(index, panel="stage2-train")
        rules = run.pop("heuristic_rules")  # the heuristic's choices as a stage-2 run's mechanical ones (no rows)
        run.update(index=index, run_id=run_id, seed=seed, mechanical=sum(rules.values()),
                   heuristic_rules={f"mechanical:{rule.partition(':')[2]}": n for rule, n in rules.items()})
        for bonus in run["bonus_fights"]:
            bonus["case_id"] = bonus["case_id"].replace("run-000", run_id)
        for number, row in enumerate(rows):
            row.update(run=index, run_id=run_id, case_id=f"{run_id}/fight-{number:03d}")
        if story is not None:
            story(index, run, rows)
        run.update(fights=len(rows), fight_outcomes=dict(Counter(row["outcome"] for row in rows)))
        if "search_fights" in run:
            run["search_fights"] = sum(row.get("player") == "search" for row in rows)
        runs.append(run)
        fights.extend(rows)
    summary = {"schema": nr.CHUNK_SUMMARY_SCHEMA, "aggregates": {"runs": count}, "provenance": provenance}
    return {"summary.json": json.dumps(summary).encode(), "runs.jsonl": jsonl_bytes(runs),
            "fights.jsonl": jsonl_bytes(fights), "policy_decisions.jsonl": b"", "report.json": b"{}\n"}


def edit_json(files: dict, name: str, edit) -> None:
    value = json.loads(files[name])
    edit(value)
    files[name] = json.dumps(value).encode()


def edit_rows(files: dict, name: str, edit) -> None:
    rows = [json.loads(line) for line in files[name].splitlines()]
    edit(rows)
    files[name] = jsonl_bytes(rows)


def files_build(files: dict):
    def build(output: Path) -> None:
        output.mkdir(parents=True)
        for name, data in files.items():
            (output / name).write_bytes(data)
    return build


def report_build(arm: str, *, student=None, story=None, edit=None):
    """A report job's output builder: ``report_chunk_files`` of the job's ``--runs``, then ``edit(files)``."""
    def build_for(job: dict):
        first, count = runs_of(job)
        files = report_chunk_files(first, count, arm=arm, student=student, story=story)
        if edit is not None:
            edit(files)
        return files_build(files)
    return build_for


# The smoke dataset's re-derived, job-attested chunk map (``_dataset_evidence``'s second value) in these fixtures.
SMOKE_CHUNKS = {"/dx/smoke/label-30000/chunk-manifest.json": sha(b"chunk 30000"),
                "/dx/smoke/label-30002/chunk-manifest.json": sha(b"chunk 30002")}


def smoke_train_build(dataset_sha: str, *, chosen_step: int = 100, parent=dx.WARM_START, leftover: bool = False,
                      published=None, chunks=None, steps=None, training_steps=None, **summary_changes):
    """The smoke fine-tune's output as ``distill_train`` publishes it: ``checkpoint-final``, plus ``checkpoint-best``
    when the chosen step is not the last, each a real checkpoint directory whose metadata carries ``parent`` and its
    role's step (``run_metadata.step`` and ``training_state.optimizer_step``: 100 for the final, the chosen step for
    the best; ``steps`` and ``training_steps`` override them by directory); the summary choosing ``chosen_step`` of
    100, with the trainer's ``dataset`` receipt of ``dataset_sha`` and ``chunks`` (default ``SMOKE_CHUNKS``).
    ``published`` overrides the directories written, ``leftover`` leaves an empty ``candidates/`` and
    ``summary_changes`` override summary fields."""
    best = "checkpoint-final" if chosen_step == 100 else "checkpoint-best"
    published = sorted({"checkpoint-final", best}) if published is None else published
    identity = ei.template_identity(epoch_tests.TARGET_TEMPLATE)
    role = {"checkpoint-final": 100, "checkpoint-best": chosen_step, "candidates": 50}

    def build(output: Path) -> None:
        output.mkdir(parents=True)
        for name in published:
            directory = epoch_tests.write_checkpoint(output / name, identity, weights=name.encode())
            metadata = json.loads((directory / "metadata.json").read_text())
            metadata["parent_checkpoint"] = parent
            step = (steps or {}).get(name, role[name])
            metadata["run_metadata"] = {**metadata["run_metadata"], "step": step}
            metadata["training_state"] = epoch_tests.distill_state((training_steps or {}).get(name, step))
            (directory / "metadata.json").write_text(json.dumps(metadata, indent=1))
        (output / "train_log.jsonl").write_text("{}\n")
        if leftover:
            (output / "candidates").mkdir()
        summary = {"schema": nr.TRAIN_SUMMARY_SCHEMA, "status": "complete",
                   "counters": {"optimizer_steps": 100, "rows_seen": 51200},
                   "chosen": {"step": chosen_step, "checkpoint": f"/job/train/{best}"},
                   "final": {"step": 100, "checkpoint": "/job/train/checkpoint-final"},
                   "run_metadata": {"config_file_sha256": dx.S1B_SMOKE_CONFIG_SHA256},
                   "provenance": {"dataset_manifest_sha256": dataset_sha},
                   "dataset": {"dataset_manifest_sha256": dataset_sha,
                               "chunk_manifest_sha256": dict(SMOKE_CHUNKS if chunks is None else chunks)},
                   "init_student": {"checkpoint_sha256": S1CK, "path": "/s1", "training_summary_sha256": S1_SUMMARY}}
        for key, value in summary_changes.items():
            summary[key] = {**summary[key], **value} if isinstance(value, dict) else value
        (output / "summary.json").write_text(json.dumps(summary, indent=1))
    return build


def eval_summary(env, manifest: Path, player: str, kinds: str, outcome_of, *, student: dict | None = None) -> dict:
    """``arm_summary`` (``recipe_eval_entry``'s v2 summary) of an M2 arm job at ``G_2``; S1b's records ``student``'s
    checkpoint, summary and admission."""
    summary = arm_summary(env, manifest, "10x" if player == "10x" else "s1", kinds,
                          lambda _, job: outcome_of(player, job))
    summary["learner_revision"] = G_2
    summary["provenance"]["learner"] = {"revision": G_2, "dirty": False}
    if player == "s1b":
        summary["checkpoint_sha256"] = student["checkpoint_sha256"]
        summary["provenance"]["student"] = {"training_summary_sha256": student["training_summary_sha256"],
                                            "admission": dict(student["admission"])}
    return summary


def gate_pass(player: str, job: dict) -> tuple:
    """On the 12-case panel: S1 wins 0..1, S1b 0..7 and 10x 0..9 (W_1 2, W_b 8, W_10 10: 12 >= 8; c 6, d 0, p 1/32),
    with no censor; S1's case 11 escapes (a non-win, never censored)."""
    i = job["panel_index"]
    if player == "s1" and i == 11:
        return ("escaped",)
    return ("win",) if i < {"s1": 2, "s1b": 8, "10x": 10}[player] else ("loss",)


def gate_fail(player: str, job: dict) -> tuple:
    """S1b wins only 0..4 (12 >= 8 fails as 6 < 8; c 3, d 0, p 1/4): valid evidence below the gate."""
    return ("win",) if job["panel_index"] < {"s1": 2, "s1b": 5, "10x": 10}[player] else ("loss",)


def fault_censor(index, run, rows):
    """A Ruling-2 Capacity fault in the run's boss fight (its last): the fight and the run carry the same detail."""
    boss = rows[-1]
    boss.update(outcome="censored", censor_reason="capacity", censor_detail=dict(CAPACITY_DETAIL), encounter=None,
                hp_after_cleanup=None)
    run.update(censored=True, censor_reason="capacity", censor_detail=dict(CAPACITY_DETAIL),
               censor_fight=boss["case_id"], censor_at={"act": 1, "floor": boss["floor"]}, terminal_reason=None,
               death=None)


def fault_outside(index, run, rows):
    """A Ruling-2 Capacity fault outside combat after the boss: no censored fight (``censor_fight`` None)."""
    run.update(censored=True, censor_reason="capacity", censor_detail=dict(CAPACITY_DETAIL), censor_fight=None,
               censor_at={"act": 1, "floor": 9}, terminal_reason=None, death=None)


def cap_censor(index, run, rows):
    """The turn cap in the boss fight: a cap censor carries no detail and no censor fight."""
    rows[-1].update(outcome="censored", censor_reason="turn_cap", encounter=None, hp_after_cleanup=None)
    run.update(censored=True, censor_reason="turn_cap", censor_at={"act": 1, "floor": rows[-1]["floor"]},
               terminal_reason=None, death=None)


def clear_then_censor(index, run, rows):
    """The Act 1 boss won, then the turn cap in an Act 2 hallway fight: the Act 1 clear stays known."""
    floor = run["floors_reached"]  # the floor observed at the censor
    hallway = {**copy.deepcopy(rows[0]), "case_id": f"{run['run_id']}/fight-{len(rows):03d}", "act": 2,
               "floor": floor, "outcome": "censored", "censor_reason": "turn_cap", "encounter": None,
               "hp_after_cleanup": None}
    rows.append(hallway)
    run.update(censored=True, censor_reason="turn_cap", censor_at={"act": 2, "floor": floor}, terminal_reason=None,
               death=None, act_reached=2)


def report_story(arm: str):
    """The report arms' runs: S1 the writer's run, but a Capacity fault in its Act 1 boss fight on indices 2 mod 8;
    10x one floor higher on every third index, and on indices 4 mod 8 the turn cap in an Act 2 fight after its Act 1
    boss win; S1b loses the Act 1 boss (its last fight, the run's death) on every odd index."""
    def story(index, run, rows):
        if arm == "s1" and index % 8 == 2:
            fault_censor(index, run, rows)
        if arm == "10x" and index % 3 == 0:
            run["floors_reached"] += 1
        if arm == "10x" and index % 8 == 4:
            clear_then_censor(index, run, rows)
        if arm == "s1b" and index % 2:
            rows[-1]["outcome"] = "death"
    return story


class ReportChunkTests(_M2Case):
    """``report_chunk_contract`` on writer-shaped chunks recorded with real end digests (I6)."""

    LANES = {"s1": "dx2-rep-s1", "s1-student": "dx2-smoke-rep", "10x": "dx2-rep-10x", "s1b": "dx2-rep-s1b"}

    def setUp(self):
        self.count = 0

    def student(self, env, arm: str):
        if arm == "s1-student":
            return dx.pinned_s1_student(env.plan2)
        return dx.admitted_student(s1b_entry()) if arm == "s1b" else None

    def chunk(self, env, arm: str, *, first: int = 0, edit=None, args=None, story=None, learner: str = G_2):
        """Record one report job of ``arm`` (its lane admitted) and return its record and span."""
        lane = self.LANES[arm]
        admit_once(env, lane)
        self.count += 1
        student = self.student(env, arm)
        job = dx.report_job(env.plan2, f"c-{self.count:03d}", arm, first, 600,
                            student=student["path"] if arm == "s1b" else None)
        files = report_chunk_files(first, 8, arm=arm, student=student, story=story, learner=learner)
        if edit is not None:
            edit(files)
        rec = env.record(lane, job, build=files_build(files), args=None if args is None else args(list(job["args"])))
        return rec, (first, 8)

    def check(self, env, rec, span, arm: str, *, student="default"):
        student = self.student(env, arm) if student == "default" else student
        with rss.bind_root(env.root):
            return dx.report_chunk_contract(rec, span, arm=arm, student=student, g_run=G_2)

    def assert_void(self, env, rec, span, arm: str, text: str, **options):
        with self.assertRaises(rss.StepsError) as raised:
            self.check(env, rec, span, arm, **options)
        self.assertIn(text, str(raised.exception))

    def test_report_chunk_contract(self):
        with self.env() as env:
            for arm in ("s1", "s1-student", "10x", "s1b"):
                with self.subTest(arm=arm):
                    rec, span = self.chunk(env, arm, first=8)
                    chunk = self.check(env, rec, span, arm)
                    self.assertEqual([run["index"] for run in chunk["runs"]], list(range(8, 16)))
                    rows = [row for rows in chunk["fights"].values() for row in rows]
                    self.assertEqual(len(rows), 32)
                    if arm == "s1":
                        self.assertTrue(all("player" not in row for row in rows))
                    else:
                        self.assertEqual({(row["kind"], row["player"]) for row in rows},
                                         {("hallway", "combat"), ("event", "combat"), ("elite", "search"),
                                          ("boss", "search")})

            def provenance(change):
                return {"edit": lambda files: edit_json(files, "summary.json", lambda s: change(s["provenance"]))}

            def fights(change):
                return {"edit": lambda files: edit_rows(files, "fights.jsonl", change)}

            def swap(flag_, value):
                def args(argv):
                    argv[argv.index(flag_) + 1] = value
                    return argv
                return {"args": args}

            def first_row(change):
                return fights(lambda rows: change(rows[0]))

            def elite_combat(rows):
                next(row for row in rows if row["kind"] == "elite")["player"] = "combat"

            def censor(index, run, rows):
                run.update(censored=True, censor_reason="turn_cap", terminal_reason=None)  # no censored fight

            cases = {
                "sampled": ("s1", provenance(lambda p: p["stage2"].update(sample=True)), "sample"),
                "swapped combat player": ("s1", swap("--combat-player", "student:/abs/other-s1"), "combat player"),
                "swapped search player (argv)": ("s1b", swap("--search-player", "student:/abs/other-s1b"),
                                                 "search player"),
                "swapped search player (provenance)": (
                    "s1b", provenance(lambda p: p.update(search_player="student:/abs/other-s1b")), "search_player"),
                "search kinds without boss": ("10x", provenance(lambda p: p.update(search_kinds=["elite"])),
                                              "search identity"),
                "search kinds without boss (argv)": ("s1b", swap("--search-kinds", "elite"), "search kinds"),
                "run index shifted": ("s1", provenance(lambda p: p.update(runs=[1, 8])), "runs"),
                "seed shifted": ("s1", provenance(lambda p: p.update(run_seeds=p["run_seeds"][1:] + [1])),
                                 "run seeds"),
                "run row seed shifted": ("s1", {"edit": lambda files: edit_rows(
                    files, "runs.jsonl", lambda rows: rows[0].update(seed=rows[0]["seed"] + 1))}, "run rows"),
                "missing fight row": ("s1", fights(lambda rows: rows.pop()), "fight rows"),
                "elite played combat": ("10x", fights(elite_combat), "not 'search'"),
                "search-arm row without player": ("s1-student", first_row(lambda row: row.pop("player")),
                                                  "no recorded player"),
                "baseline chunk with a search identity": (
                    "s1", provenance(lambda p: p.update(search_player="teacher:onemove-10x-v2")), "search provenance"),
                "baseline rows with a player": ("s1", first_row(lambda row: row.update(player="combat")),
                                                "records a search player"),
                "s1b search_student not the entry": (
                    "s1b", provenance(lambda p: p["search_student"].update(checkpoint_sha256="0" * 64)),
                    "checkpoint_sha256"),
                "s1b admission not the entry's": (
                    "s1b", provenance(lambda p: p["search_student"]["admission"].update(seq=2)), "admission"),
                "learner at G_1": ("s1", {"learner": G_1}, "learner"),
                "censored run whose fight rows disagree": ("s1", {"story": censor}, "no fight of the run is censored"),
            }
            for name, (arm, options, text) in cases.items():
                with self.subTest(case=name):
                    rec, span = self.chunk(env, arm, **options)
                    self.assert_void(env, rec, span, arm, text)
            # The pinned S1 as the smoke's student is not S1b, and a 10x chunk is not S1b's.
            rec, span = self.chunk(env, "s1-student")
            self.assert_void(env, rec, span, "s1b", "search player", student=dx.admitted_student(s1b_entry()))
            rec, span = self.chunk(env, "10x")
            self.assert_void(env, rec, span, "s1b", "student search player",
                             student=dx.admitted_student(s1b_entry()))
            # runs.jsonl or fights.jsonl changed after the record: the reader refuses the bytes.
            for name in ("runs.jsonl", "fights.jsonl"):
                with self.subTest(changed=name):
                    rec, span = self.chunk(env, "s1")
                    path = Path(rec["entry_output"]) / name
                    path.write_bytes(path.read_bytes().replace(b'"victory"', b'"escaped"', 1))
                    self.assert_void(env, rec, span, "s1", "is not the file the supervisor digested")
            with self.assertRaises(ValueError):  # a student arm without its student, or S1 with one
                self.check(env, *self.chunk(env, "s1b"), "s1b", student=None)

    def test_report_rows_contract(self):
        """The run and fight rows' public fields, on digest-matching chunks (each written before the supervisor
        digests it): only the producer's terminal and censor contract, exact indices and floors pass."""
        with self.env() as env:
            for name, story in (("a fault censor in the boss fight", fault_censor), ("a turn cap", cap_censor),
                                ("a fault censor outside combat", fault_outside), ("a clear, then a censor",
                                                                                   clear_then_censor)):
                with self.subTest(passes=name):
                    rec, span = self.chunk(env, "10x", story=story)
                    self.check(env, rec, span, "10x")

            def runs(change):
                return {"edit": lambda files: edit_rows(files, "runs.jsonl", lambda rows: change(rows[0]))}

            def both(change_run=None, change_fight=None, story=None):
                def edit(files):
                    if change_run is not None:
                        edit_rows(files, "runs.jsonl", lambda rows: change_run(rows[0]))
                    if change_fight is not None:
                        edit_rows(files, "fights.jsonl", lambda rows: change_fight(rows))
                return {"edit": edit, **({"story": story} if story else {})}

            def last_of_first_run(change):
                def apply(rows):
                    change([row for row in rows if row["run"] == rows[0]["run"]][-1])
                return apply

            def float_index(files):  # load_arm joins by value: 8.0 owns run 8's int-keyed fight rows
                edit_rows(files, "runs.jsonl", lambda rows: rows[0].update(index=float(rows[0]["index"])))

            cases = {
                "a float run index (8.0 for 8)": ({"edit": float_index}, "index is not an integer"),
                "a float fight run (the loader's own refusal)": (
                    both(change_fight=lambda rows: rows[0].update(run=float(rows[0]["run"]))), "another chunk's run"),
                "a non-finite floor": (runs(lambda run: run.update(floors_reached=float("nan"))), "floors_reached"),
                "a float floor": (runs(lambda run: run.update(floors_reached=9.0)), "floors_reached"),
                "a negative floor": (runs(lambda run: run.update(floors_reached=-1)), "floors_reached"),
                "an unknown terminal reason": (runs(lambda run: run.update(terminal_reason="quit", death=None)),
                                               "terminal_reason 'quit'"),
                "no terminal on an uncensored run": (runs(lambda run: run.update(terminal_reason=None, death=None)),
                                                     "terminal_reason None"),
                "a censored run with a terminal": (both(change_run=lambda run: run.update(terminal_reason="death"),
                                                        story=fault_censor), "records terminal 'death'"),
                "a censored run with no censor point": (both(change_run=lambda run: run.update(censor_at=None),
                                                             story=cap_censor), "no censor_at"),
                "a death record without a death": (runs(lambda run: run.update(terminal_reason="empty_deck")),
                                                   "its death"),
                "a heart victory not recorded": (runs(lambda run: run.update(terminal_reason="heart_victory",
                                                                             death=None)), "heart_victory"),
                "a death fight before the last": (both(change_fight=lambda rows: rows[0].update(outcome="death"),
                                                       change_run=lambda run: run.update(fight_outcomes={
                                                           "death": 1, "victory": 3})), "a death fight"),
                "a capacity fight with malformed detail": (
                    both(change_fight=last_of_first_run(lambda row: row.update(censor_detail={"group": "hand"})),
                         story=fault_censor), "detail"),
                "a capacity fight with another detail": (
                    both(change_fight=last_of_first_run(lambda row: row["censor_detail"].update(required=12)),
                         story=fault_censor), "is not the run's"),
                "a capacity fight with no detail": (
                    both(change_fight=last_of_first_run(lambda row: row.pop("censor_detail")), story=fault_censor),
                    "is not the run's"),
                "a fault censor naming another fight": (
                    both(change_run=lambda run: run.update(censor_fight=run["run_id"] + "/fight-000"),
                         story=fault_censor), "censor_fight"),
                "a fault censor without its fight field": (both(change_run=lambda run: run.pop("censor_fight"),
                                                                story=fault_censor), "censor_fight"),
                "a cap censor with a fault detail": (
                    both(change_run=lambda run: run.update(censor_detail=dict(CAPACITY_DETAIL)), story=cap_censor),
                    "fault censor's detail"),
                "a cap-censored fight with a detail": (
                    both(change_fight=last_of_first_run(lambda row: row.update(censor_detail=dict(CAPACITY_DETAIL))),
                         story=cap_censor), "without a fault censor"),
                "an uncensored fight with a detail": (
                    both(change_fight=lambda rows: rows[0].update(censor_detail=dict(CAPACITY_DETAIL))),
                    "without a fault censor"),
                "a censored fight that settles an encounter": (
                    both(change_fight=last_of_first_run(lambda row: row.update(encounter="hexaghost")),
                         story=cap_censor), "records encounter"),
            }
            for name, (options, text) in cases.items():
                with self.subTest(case=name):
                    rec, span = self.chunk(env, "10x", first=8, **options)
                    self.assert_void(env, rec, span, "10x", text)


class SmokeTrainReceiptTests(_M2Case):
    def receipt(self, env, build) -> dict:
        lane = "dx2-smoke-train"
        admit_once(env, lane)
        job = dx.train_job(env.plan2, smoke=True)
        jid = cb.job_id(lane, job["label"])
        if (env.state / cb.JOBS_SUBDIR / f"{jid}.json").exists():
            rec = env.rerecord(lane, job, build=build)
        else:
            rec = env.record(lane, job, build=build)
        with rss.bind_root(env.root):
            return dx.smoke_train_receipt(rec, dataset_sha256="d" * 64, chunks=dict(SMOKE_CHUNKS))

    def test_smoke_train_receipt(self):
        with self.env() as env:
            got = self.receipt(env, smoke_train_build("d" * 64))  # the chosen step is the last: final only
            self.assertEqual((got["chosen"], got["chosen_step"], got["published"]),
                             ("checkpoint-final", 100, ["checkpoint-final"]))
            got = self.receipt(env, smoke_train_build("d" * 64, chosen_step=50))
            self.assertEqual((got["chosen"], got["chosen_step"], got["published"]),
                             ("checkpoint-best", 50, ["checkpoint-best", "checkpoint-final"]))
            voids = {
                "chosen checkpoint missing": ({"chosen_step": 50, "published": ["checkpoint-final"]},
                                              "not exactly the published"),
                "a best checkpoint beside a final choice": ({"published": ["checkpoint-best", "checkpoint-final"]},
                                                            "not exactly the published"),
                "leftover candidates": ({"leftover": True}, "no candidates"),
                "leftover candidate files": ({"published": ["candidates", "checkpoint-final"]},
                                             "not exactly the published"),
                "no warm start in the checkpoint": ({"parent": None}, "parent_checkpoint"),
                "another warm start": ({"parent": {"sha256": "0" * 64, "purpose": "warm_start"}},
                                       "parent_checkpoint"),
                "no warm start in the summary": ({"init_student": {"checkpoint_sha256": None}}, "warm start"),
                "99 steps": ({"counters": {"optimizer_steps": 99}}, "completed steps"),
                "the production config": ({"run_metadata": {"config_file_sha256": dx.S1B_CONFIG_SHA256}},
                                          "config file"),
                "another dataset": ({"provenance": {"dataset_manifest_sha256": "e" * 64}}, "dataset"),
                "an incomplete run": ({"status": "failed"}, "status"),
                "an opened dataset not the smoke's": ({"dataset": {"dataset_manifest_sha256": "e" * 64}},
                                                      "opened dataset"),
                "a foreign chunk in the opened map": (
                    {"chunks": {**SMOKE_CHUNKS, "/dx/smoke/label-30000/chunk-manifest.json": sha(b"foreign")}},
                    "opened chunks"),
                "the opened map under another path": (
                    {"chunks": {f"/elsewhere{path}": digest for path, digest in SMOKE_CHUNKS.items()}},
                    "opened chunks"),
                "an opened map missing a chunk": ({"chunks": dict(list(SMOKE_CHUNKS.items())[:1])}, "opened chunks"),
                "a chosen step not evaluated": ({"chosen_step": 75}, "evaluation steps"),
                "checkpoint-final at step 50": ({"steps": {"checkpoint-final": 50}}, "role's step 100"),
                "checkpoint-final's training state at step 50": ({"training_steps": {"checkpoint-final": 50}},
                                                                 "role's step 100"),
                "checkpoint-best at step 100 for a chosen 50": (
                    {"chosen_step": 50, "steps": {"checkpoint-best": 100}}, "role's step 50"),
                "the final checkpoint at the chosen step 50": (
                    {"chosen_step": 50, "steps": {"checkpoint-final": 50}}, "role's step 100"),
            }
            for name, (options, text) in voids.items():
                with self.subTest(case=name):
                    with self.assertRaises(rss.StepsError) as raised:
                        self.receipt(env, smoke_train_build("d" * 64, **options))
                    self.assertIn(text, str(raised.exception))


def smoke_dataset(facts, *, smoke: bool = False) -> tuple[dict, dict]:
    """``_dataset_evidence(smoke=True)`` standing met (``collection --smoke``, ``labels`` and ``dataset --smoke`` are
    tested on their own): the smoke dataset document's fields and its chunk map."""
    assert smoke
    return ({"dataset": "/dx/smoke/dataset.json", "dataset_sha256": "d" * 64, "collection_sha256": "f" * 64,
             "fights": 8, "emitting": 7, "rows": {"train": 120, "validation": 40}, "fault_dropped": {},
             "zero_row": {}, "escaped": 1}, dict(SMOKE_CHUNKS))


def smoke_rep_build(env, *, story=None, edit=None, arm_story=None):
    arms = {label: arm for label, arm, _, _ in dx.SMOKE_REPORT}

    def build_for(job: dict):
        arm = arms[job["label"]]
        student = dx.pinned_s1_student(env.plan2) if arm == "s1-student" else None
        return report_build(arm, student=student, story=story if arm == arm_story else None,
                            edit=edit if arm == arm_story else None)(job)
    return build_for


class SmokeTests(_M2Case):
    def test_smoke_through_replays(self):
        """``SMOKE_LANES`` and the smoke's report chunks are read through the replays of the failed lanes."""
        with self.env() as env, m2_fakes(env), patch.object(dx, "_dataset_evidence", smoke_dataset):
            walk(self, env)
            env.git.head = G_2
            env.replay(self, "dx2-gated")
            for lane in ("dx2-smoke-rec", "dx2-smoke-lab"):
                env.lane(self, lane)
            env.lane(self, "dx2-smoke-train", build_for=lambda job: smoke_train_build("d" * 64, chosen_step=50))
            env.replay(self, "dx2-smoke-rep", build_for=smoke_rep_build(env))
            code, out, err = env.call2("smoke")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual(set(out["lanes"]), {"dx2-gated-2", "dx2-smoke-rec", "dx2-smoke-lab", "dx2-smoke-train",
                                                 "dx2-smoke-rep-2"})
            self.assertEqual(set(out["lanes"]["dx2-smoke-rep-2"]), {cb.job_id("dx2-smoke-rep-2", label)
                                                                    for label, _, _, _ in dx.SMOKE_REPORT})
            self.assertEqual(set(out["report_chunks"]), set(out["lanes"]["dx2-smoke-rep-2"]))
            code, sources, err = env.call2("sources", "dx2-smoke-rep")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual((sources["lane"], {job["job"] for job in sources["jobs"]}),
                             ("dx2-smoke-rep-2", set(out["report_chunks"])))
            with patch.dict(dx.M2_PREREQUISITES, {"dx2-rs-s1": lambda plan, facts: dx.smoke_handoff(facts)}):
                code, spec, err = env.call2("spec", "dx2-rs-s1")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual(spec["prerequisite"]["verdict"], "SMOKE")

    def test_smoke(self):
        with self.env() as env, m2_fakes(env), patch.object(dx, "_dataset_evidence", smoke_dataset):
            walk2(self, env, until="dx2-smoke-train")
            env.lane(self, "dx2-smoke-train", build_for=lambda job: smoke_train_build("d" * 64, chosen_step=50))
            env.lane(self, "dx2-smoke-rep", build_for=smoke_rep_build(env))
            path = dx.gate_document(env.plan2, "m2-smoke.json")
            stored_rep = json.loads(dx.spec_path(env.plan2, "dx2-smoke-rep").read_text())
            rep = {job["label"]: job for job in stored_rep["jobs"]}
            train = json.loads(dx.spec_path(env.plan2, "dx2-smoke-train").read_text())["jobs"][0]

            def void(case, text):
                code, out, err = env.call2("smoke")
                self.assertEqual((code, out), (dx.EXIT_VOID, None), case)
                self.assertIn(text, err)
                self.assertFalse(path.exists())

            hallways = lambda index, run, rows: [row.update(kind="hallway", player="combat") for row in rows]  # noqa
            elites = lambda index, run, rows: [row.update(kind="elite", player="search") for row in rows]  # noqa
            for case, story, text in (("no searched elite or boss fight", hallways, "no elite or boss fight"),
                                      ("no combat hallway or event fight", elites, "no hallway or event fight")):
                with self.subTest(case=case):
                    env.rerecord("dx2-smoke-rep", rep["s1-student"],
                                 build=smoke_rep_build(env, story=story, arm_story="s1-student")(rep["s1-student"]))
                    void(case, text)
            with self.subTest(case="a chunk failing the contract"):
                sampled = lambda files: edit_json(files, "summary.json",  # noqa: E731
                                                  lambda s: s["provenance"]["stage2"].update(sample=True))
                env.rerecord("dx2-smoke-rep", rep["10x"],
                             build=smoke_rep_build(env, edit=sampled, arm_story="10x")(rep["10x"]))
                void("sampled", "sample")
                env.rerecord("dx2-smoke-rep", rep["10x"], build=smoke_rep_build(env)(rep["10x"]))
            with self.subTest(case="train summary without warm start"):
                env.rerecord("dx2-smoke-train", train,
                             build=smoke_train_build("d" * 64, init_student={"checkpoint_sha256": None}))
                void("warm start", "warm start")
                env.rerecord("dx2-smoke-train", train, build=smoke_train_build("d" * 64, chosen_step=50))
            env.rerecord("dx2-smoke-rep", rep["s1-student"], build=smoke_rep_build(env)(rep["s1-student"]))
            with self.subTest(case="a registry entry citing a smoke job"):
                cited = ({"kind": "student", "scope": "production", "job": cb.job_id("dx2-smoke-train", train["label"]),
                          "job_record_sha256": "0" * 64},)
                with patch.object(ei, "registry_entries", lambda epoch: cited):
                    void("admitted", "nothing of the smoke is admitted")
            # spec dx2-rs-s1 needs the SMOKE document re-derived: none is a STOP.
            with patch.dict(dx.M2_PREREQUISITES, {"dx2-rs-s1": lambda plan, facts: dx.smoke_handoff(facts)}):
                self.assertEqual(env.call2("spec", "dx2-rs-s1")[0], dx.EXIT_STOP)
                code, out, err = env.call2("smoke")
                self.assertEqual(code, dx.EXIT_OK, err)
                self.assertEqual(out["verdict"], "SMOKE")
                self.assertEqual(json.loads(path.read_text()), out)
                self.assertEqual(out["train"]["chosen"], "checkpoint-best")
                self.assertEqual(set(out["lanes"]), set(dx.SMOKE_LANES))
                self.assertEqual(out["report_chunks"][cb.job_id("dx2-smoke-rep", "s1-student")]["fights"],
                                 {"boss search": 8, "elite search": 8, "event combat": 8, "hallway combat": 8})
                self.assertEqual(out["report_chunks"][cb.job_id("dx2-smoke-rep", "s1")]["fights"],
                                 {"boss combat": 8, "elite combat": 8, "event combat": 8, "hallway combat": 8})
                self.assertNotIn(b"seed", path.read_bytes())
                self.assertEqual(env.call2("smoke")[0], dx.EXIT_VOID)  # never written twice
                # An edited document is VOID; the re-derived one lets spec dx2-rs-s1 proceed.
                stored = path.read_bytes()
                path.write_bytes(stored.replace(b'"SMOKE"', b'"PASS"'))
                self.assertEqual(env.call2("spec", "dx2-rs-s1")[0], dx.EXIT_VOID)
                self.assertFalse(dx.spec_path(env.plan2, "dx2-rs-s1").exists())
                path.write_bytes(stored)
                code, out, err = env.call2("spec", "dx2-rs-s1")
                self.assertEqual(code, dx.EXIT_OK, err)
                self.assertEqual(out["prerequisite"]["verdict"], "SMOKE")
                self.assertEqual(out["prerequisite"]["sha256"], sha(stored))


class GateVerdictTests(unittest.TestCase):
    def test_gate_verdict(self):
        verdict = dx.gate_verdict
        base = dict(w1=573, w10=647, wb_a2=200, w1_a2=200, censored={"s1": 0, "10x": 0, "s1b": 0})
        self.assertEqual(verdict(wb=610, c=60, d=23, **base), "PASS")  # 2*37 >= 74
        self.assertEqual(verdict(wb=609, c=59, d=23, **base), "FAIL")  # 72 < 74
        self.assertEqual(verdict(w1=573, w10=573, wb=573, c=40, d=40, wb_a2=200, w1_a2=200,
                                 censored=base["censored"]), "FAIL")  # c <= d, even with no margin needed
        for p, expected in ((Fraction(1, 20), "FAIL"), (Fraction(1, 20) - Fraction(1, 10**9), "PASS")):
            with patch.object(dx, "mcnemar_exact_p", return_value=p) as exact:
                self.assertEqual(verdict(wb=610, c=60, d=23, **base), expected)
            exact.assert_called_once_with(60, 23)
        self.assertLess(dx.mcnemar_exact_p(60, 23), Fraction(1, 20))
        self.assertGreaterEqual(dx.mcnemar_exact_p(30, 20), Fraction(1, 20))  # p ~ 0.2: c > d is not enough
        self.assertEqual(verdict(w1=573, w10=583, wb=583, c=30, d=20, wb_a2=200, w1_a2=200,
                                 censored=base["censored"]), "FAIL")
        for drop, expected in ((6, "PASS"), (7, "FAIL")):  # at most 6 fewer Act 2 wins of 324
            self.assertEqual(verdict(wb=610, c=60, d=23, **{**base, "wb_a2": 200 - drop}), expected, drop)
        for arm in ("s1", "10x", "s1b"):  # at most 20 censored of 1,024 in each arm
            for n, expected in ((20, "PASS"), (21, "FAIL")):
                censored = {**base["censored"], arm: n}
                self.assertEqual(verdict(wb=610, c=60, d=23, **{**base, "censored": censored}), expected, (arm, n))
        self.assertEqual(run_cases.RS129_SIZE, dx.GATE_CASES)
        for bad in (dict(wb=610, c=61, d=23), dict(wb=610.0, c=60, d=23), dict(wb=610, c=True, d=23),
                    dict(wb=610, c=60, d=23, censored={"s1": 0, "10x": 0}),
                    dict(wb=610, c=60, d=23, censored={"s1": -1, "10x": 0, "s1b": 0})):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verdict(**{**base, **bad})
        criteria = dx.gate_criteria(wb=610, c=60, d=23, **base)
        self.assertEqual(set(criteria), {"margin", "mcnemar", "act2", "censors"})
        self.assertTrue(all(item["pass"] for item in criteria.values()))


class GateEnv(M2Env):
    """M1's dx-rss at G_1 (two 16-run chunks, scaled quotas) with RS-129 built from it, its SHA patched as H's; the
    three dx2-rs arms at G_2 on it, S1b's ``student_contract`` a fake admitted entry."""

    def __init__(self):
        super().__init__()
        self.stack.enter_context(patch.dict(dx.RECORDING, {"dx-rss": (36, 0, 16, 2)}))
        self.stack.enter_context(cases_tests._patched_quotas(SMALL_QUOTAS))
        self.entry = s1b_entry(str(cb.entry_output_path(self.header, "distill-train", "dx2-train", dx.TRAIN_JOB)))
        self.receipt = dx.admitted_student(self.entry)
        self.stack.enter_context(patch.object(dx, "student_contract", lambda facts: dict(self.entry)))
        self.stack.enter_context(patch.object(dx, "student_pin", lambda facts: self.entry["path"]))
        self.manifest = dx.manifest_path(self.plan, smoke=False)

    def build_panel(self) -> None:
        self.outputs = [Path(rec["entry_output"]) for rec in self.jobs_of("dx-rss")]
        out = self.manifest.parent
        out.parent.mkdir(parents=True, exist_ok=True)
        run_cases.build_rs129_panel(self.outputs, out=out)
        self.stack.enter_context(patch.object(dx, "RS129_PANEL_SHA256", sha(self.manifest.read_bytes())))

    def rss_job(self, job: dict):
        return self.output_for(job, fights=cases_tests.production_fights)

    def arm_build(self, lane: str, outcome_of, *, edit=None, text=None):
        """A dx2-rs job's ``eval/summary.json`` builder: ``eval_summary``, then ``edit(label, summary)`` and
        ``text(label, data)``."""
        def build_for(job: dict):
            label, player, kinds = next(row for row in dx.M2_ARMS[lane] if row[0] == job["label"])[:3]
            summary = eval_summary(self, self.manifest, player, kinds, outcome_of, student=self.receipt)
            if edit is not None:
                edit(label, summary)
            data = json.dumps(summary, indent=1, sort_keys=True) + "\n"
            if text is not None:
                data = text(label, summary, data)

            def build(output: Path) -> None:
                output.mkdir()
                (output / "summary.json").write_text(data)
            return build
        return build_for

    def play_arms(self, outcome_of=gate_pass) -> None:
        self.git.head = G_2
        for lane in ("dx2-rs-s1", "dx2-rs-10x", "dx2-rs-s1b"):
            builder = self.arm_build(lane, outcome_of)
            self.play(lane, record=lambda job, lane=lane, builder=builder: self.record(lane, job, build=builder(job)))


class GateTests(unittest.TestCase):
    @contextlib.contextmanager
    def gate_env(self, outcome_of=gate_pass):
        env = GateEnv()
        try:
            env.play_predecessor()
            env.play("dx-rss", record=lambda job: env.record("dx-rss", job, build=env.rss_job(job)))
            env.build_panel()
            env.play_arms(outcome_of)
            yield env
        finally:
            env.close()

    def gate(self, env):
        return env.call2("gate")

    def test_gate_document(self):
        with self.gate_env() as env:
            code, out, err = self.gate(env)
            self.assertEqual(code, dx.EXIT_OK, err)
            path = dx.gate_document(env.plan2, "gate.json")
            self.assertEqual(json.loads(path.read_text()), out)
            self.assertEqual((out["verdict"], out["w1"], out["wb"], out["w10"], out["c"], out["d"]),
                             ("PASS", 2, 8, 10, 6, 0))
            self.assertEqual(out["p_value"], float(Fraction(2, 64)))
            self.assertEqual(out["panel_sha256"], sha(env.manifest.read_bytes()))
            self.assertEqual(out["student"], {key: env.receipt[key] for key in out["student"]})
            self.assertEqual(out["student"]["seq"], 1)
            for player, lane in dx.GATE_LANES:
                self.assertEqual(out["arms"][player]["jobs"], {jid: nr.load_job(jid)[1] for jid in
                                                               (cb.job_id(lane, "boss"), cb.job_id(lane, "elite"))})
            s1 = out["arms"]["s1"]
            self.assertEqual(s1["outcomes"], {"win": 2, "loss": 9, "escaped": 1, "incomplete": 0})
            self.assertEqual(s1["censored"], 0)  # escaped is a non-win, not censored
            self.assertEqual(out["criteria"]["censors"]["censored"], {"s1": 0, "10x": 0, "s1b": 0})
            self.assertEqual(code, dx.EXIT_OK)
            self.assertEqual(self.gate(env)[0], dx.EXIT_VOID)  # never written twice
        with self.gate_env(gate_fail) as env:  # valid evidence below the gate: FAIL, exit 5, still documented
            code, out, err = self.gate(env)
            self.assertEqual(code, dx.EXIT_FAIL, err)
            self.assertEqual((out["verdict"], out["wb"], out["c"], out["d"]), ("FAIL", 5, 3, 0))
            self.assertFalse(out["criteria"]["margin"]["pass"])
            self.assertEqual(json.loads(dx.gate_document(env.plan2, "gate.json").read_text()), out)

    def test_gate_censors(self):
        """Censored is outcome incomplete (a cap or Ruling 2), counted by reason and detail key per arm."""
        def censored(player, job):
            i = job["panel_index"]
            if player == "s1b" and i == 10:
                return "incomplete", "capacity", CAPACITY_DETAIL
            if player == "s1b" and i == 11:
                return "incomplete", "turn_cap"
            return gate_pass(player, job)

        with self.gate_env(censored) as env:
            code, out, err = self.gate(env)
            self.assertEqual(code, dx.EXIT_OK, err)
            arm = out["arms"]["s1b"]
            self.assertEqual((arm["censored"], arm["censored_by_reason"], arm["censored_by_detail"]),
                             (2, {"capacity": 1, "turn_cap": 1}, {"capacity:hand": 1}))
            self.assertEqual(out["criteria"]["censors"]["censored"]["s1b"], 2)

    def test_gate_void_inputs(self):
        with self.gate_env() as env:
            path = dx.gate_document(env.plan2, "gate.json")
            jobs = {lane: {job["label"]: job for job in json.loads(dx.spec_path(env.plan, lane).read_text())["jobs"]}
                    for lane in ("dx2-rs-s1", "dx2-rs-10x", "dx2-rs-s1b")}

            def first_row(change):
                def edit(label, summary):
                    change(next(iter(summary["cases"].values())))
                return {"edit": edit}

            def drop_case(label, summary):
                summary["cases"].pop(next(iter(summary["cases"])))

            cases = {
                "an arm at G_1": ("dx2-rs-s1", "boss", {"edit": lambda label, s: s.update(learner_revision=G_1)},
                                  "learner_revision"),
                "S1b's checkpoint not the entry's": ("dx2-rs-s1b", "elite", {"edit": lambda label, s: s.update(
                    checkpoint_sha256=S1CK)}, "checkpoint"),
                "S1b's admission not the entry's": ("dx2-rs-s1b", "boss", {"edit": lambda label, s: s["provenance"][
                    "student"]["admission"].update(seq=2)}, "admission"),
                "S1b's summary not the entry's": ("dx2-rs-s1b", "boss", {"edit": lambda label, s: s["provenance"][
                    "student"].update(training_summary_sha256=S1_SUMMARY)}, "s1b_summary"),
                "teacher at another seed": ("dx2-rs-10x", "elite", {"edit": lambda label, s: s.update(seed=7)}, "seed"),
                "a missing case": ("dx2-rs-s1", "elite", {"edit": drop_case}, "misses"),
                "a repeated case": ("dx2-rs-s1", "boss", {"text": lambda label, s, data: duplicate_case_text(s)},
                                    "not strict JSON"),
                "an unknown outcome": ("dx2-rs-10x", "boss", first_row(lambda row: row.update(outcome="draw")),
                                       "outcome 'draw'"),
                "a bad Ruling-2 detail": ("dx2-rs-s1b", "elite", first_row(lambda row: row.update(
                    outcome="incomplete", terminal_reason=None, censor_reason="capacity",
                    censor_detail={"group": "hand"})), "capacity"),
            }
            for name, (lane, label, options, text) in cases.items():
                with self.subTest(case=name):
                    env.rerecord(lane, jobs[lane][label], build=env.arm_build(lane, gate_pass, **options)(
                        jobs[lane][label]))
                    code, out, err = self.gate(env)
                    self.assertEqual((code, out), (dx.EXIT_VOID, None), err)
                    self.assertIn(text, err)
                    self.assertFalse(path.exists())
                    env.rerecord(lane, jobs[lane][label], build=env.arm_build(lane, gate_pass)(jobs[lane][label]))
            with self.subTest(case="a failed job"):
                env.rerecord("dx2-rs-s1", jobs["dx2-rs-s1"]["boss"], status="failed",
                             build=env.arm_build("dx2-rs-s1", gate_pass)(jobs["dx2-rs-s1"]["boss"]))
                code, _, err = self.gate(env)
                self.assertEqual(code, dx.EXIT_VOID, err)
                self.assertIn("dx2-rs-s1", err)
                env.rerecord("dx2-rs-s1", jobs["dx2-rs-s1"]["boss"],
                             build=env.arm_build("dx2-rs-s1", gate_pass)(jobs["dx2-rs-s1"]["boss"]))
            with self.subTest(case="the panel is not H's"), patch.object(dx, "RS129_PANEL_SHA256", "0" * 64):
                code, _, err = self.gate(env)
                self.assertEqual(code, dx.EXIT_VOID)
                self.assertIn("not H's", err)
            with self.subTest(case="no admitted student"), \
                    patch.object(dx, "student_contract", side_effect=pl.Stop("no production student entry")):
                self.assertEqual(self.gate(env)[0], dx.EXIT_VOID)
            code, out, err = self.gate(env)  # restored: PASS
            self.assertEqual((code, out["verdict"]), (dx.EXIT_OK, "PASS"), err)

    def test_gate_document_has_no_seeds_or_records(self):
        with self.gate_env() as env:
            code, out, err = self.gate(env)
            self.assertEqual(code, dx.EXIT_OK, err)
            with env.facts():
                panel = recipe_eval_entry.load_panel(env.manifest, expected_epoch="gym-1.2.9")
            numbers = {job["environment_seed"] for job in panel["jobs"]} | {rss.ROLLOUT_SEED, dx.TEACHER_SEED}
            texts = {job["entry"]["recipe"]["record_sha256"] for job in panel["jobs"]}
            records = []
            for output in env.outputs:
                provenance = json.loads((output / "summary.json").read_text())["provenance"]
                numbers |= set(provenance["run_seeds"])
                texts |= set(provenance["records"].values())
                records += [path.read_bytes() for path in (output / "records").iterdir()]
            self.assertTrue(numbers and texts and records)
            document = dx.gate_document(env.plan2, "gate.json").read_bytes()
            for leaf in leaves(json.loads(document)):
                self.assertNotIn(leaf, numbers)
                if isinstance(leaf, str):
                    self.assertFalse(any(text in leaf for text in texts), leaf)
                    self.assertFalse(any(str(number) in leaf for number in numbers), leaf)
            for record in records:
                self.assertNotIn(record, document)
            self.assertNotIn(b"seed", document)


class ReportWorld(GateEnv):
    """Every lane of M1 (dx-rss real, the rest trivial) and of M2 in order through ``spec`` and its printed commands:
    the dx2-rs arms' evaluations on RS-129, writer-shaped report chunks, trivial outputs elsewhere; the report lanes'
    prerequisite is the real gate handoff. Use inside ``m2_fakes``."""

    REAL = {"dx2-rep-s1": dx._prerequisite_gate, "dx2-rep-s1b": dx._prerequisite_s1b_report,
            "dx2-rep-10x": dx._prerequisite_gate_10x}

    def walk_m1(self, case) -> None:
        self.play_predecessor()
        with prerequisites_met():
            for lane in dx.LANE_ORDER:
                code, out, err = self.call("spec", lane)
                case.assertEqual(code, dx.EXIT_OK, err)
                self.printed(out, (lambda job: self.rss_job(job)) if lane == "dx-rss" else self.trivial_output)
        self.build_panel()
        self.git.head = G_2

    def printed(self, out: dict, build_for) -> None:
        admit, run, closing = out["commands"]
        self.budget(admit)
        spec = json.loads(Path(flag(run, "--spec")).read_text())
        for job in spec["jobs"]:
            self.record(spec["lane"], job, build=build_for(job))
        self.budget(closing)

    def builder(self, lane: str, outcome_of, stories: bool):
        if lane in ("dx2-rs-s1", "dx2-rs-10x", "dx2-rs-s1b"):
            return self.arm_build(lane, outcome_of)
        if lane in ("dx2-rep-s1", "dx2-rep-s1b", "dx2-rep-10x"):
            arm = dx.REPORT_LANES[lane][0]
            return report_build(arm, student=self.receipt if arm == "s1b" else None,
                                story=report_story(arm) if stories else None)
        return self.trivial_output

    def walk_m2(self, case, *, until: str, outcome_of=gate_fail, stories: bool = True) -> None:
        for lane in M2_NORMAL:
            if lane == until:
                return
            code, out, err = self.call2("spec", lane)
            case.assertEqual(code, dx.EXIT_OK, f"spec {lane}: {err}")
            self.printed(out, self.builder(lane, outcome_of, stories))


class ReportTests(unittest.TestCase):
    @contextlib.contextmanager
    def world(self, outcome_of=gate_fail, *, until: str = "dx2-rep-s1", gate: bool = True, stories: bool = True):
        env = ReportWorld()
        try:
            with m2_fakes(env), patch.dict(dx.M2_PREREQUISITES, ReportWorld.REAL):
                env.walk_m1(self)
                env.walk_m2(self, until="dx2-rep-s1", outcome_of=outcome_of, stories=stories)
                if gate:
                    code, out, err = env.call2("gate")
                    self.assertIn(code, (dx.EXIT_OK, dx.EXIT_FAIL), err)
                    env.gate = out
                if until != "dx2-rep-s1":
                    for lane in ("dx2-rep-s1", "dx2-rep-s1b", "dx2-rep-10x"):
                        if lane == until:
                            break
                        code, out, err = env.call2("spec", lane)
                        self.assertEqual(code, dx.EXIT_OK, f"spec {lane}: {err}")
                        self.assertEqual(out["prerequisite"]["gate"]["verdict"], env.gate["verdict"])
                        env.printed(out, env.builder(lane, outcome_of, stories))
                yield env
        finally:
            env.close()

    def test_report_after_fail(self):
        with self.world(until="the end") as env:
            self.assertEqual(env.gate["verdict"], "FAIL")
            code, out, err = env.call2("report")
            self.assertEqual(code, dx.EXIT_OK, err)
            self.assertEqual(json.loads(dx.gate_document(env.plan2, "report.json").read_text()), out)
            self.assertEqual(out["gate"]["result"], "FAIL")
            self.assertEqual(out["gate"]["sha256"], sha(dx.gate_document(env.plan2, "gate.json").read_bytes()))
            self.assertEqual({arm: out["arms"][arm]["runs"] for arm in ("s1", "s1b", "10x")},
                             {"s1": 512, "s1b": 512, "10x": 512})
            for lane in ("dx2-rep-s1", "dx2-rep-s1b", "dx2-rep-10x"):  # each lane's chunks, checked
                code, sources, err = env.call2("sources", lane)
                self.assertEqual(code, dx.EXIT_OK, err)
                self.assertEqual([job["runs"] for job in sources["jobs"]], [[8 * i, 8] for i in range(64)])
            self.assertEqual(env.call2("report")[0], dx.EXIT_VOID)  # never written twice

    def test_report_lane_specs_need_the_gate(self):
        with self.world(gate=False) as env:
            code, _, err = env.call2("spec", "dx2-rep-s1")
            self.assertEqual(code, dx.EXIT_STOP, err)
            self.assertIn("gate DISTILL-10X's document", err)
            self.assertEqual(env.call2("report")[0], dx.EXIT_STOP)

    def test_report_void_inputs(self):
        with self.world(until="the end") as env:
            gate, report = dx.gate_document(env.plan2, "gate.json"), dx.gate_document(env.plan2, "report.json")
            jobs = json.loads(dx.spec_path(env.plan2, "dx2-rep-s1").read_text())["jobs"]
            builder = env.builder("dx2-rep-s1", gate_fail, True)

            def drop_run(files):
                edit_rows(files, "runs.jsonl", lambda rows: rows.pop())

            def repeat_run(files):
                edit_rows(files, "runs.jsonl", lambda rows: rows.__setitem__(-1, dict(rows[-2])))

            for name, edit, text in (("a missing run", drop_run, "run rows"),
                                     ("a repeated run", repeat_run, "run rows")):
                with self.subTest(case=name):
                    rebuilt = report_build("s1", story=report_story("s1"), edit=edit)
                    env.rerecord("dx2-rep-s1", jobs[5], build=rebuilt(jobs[5]))
                    code, out, err = env.call2("report")
                    self.assertEqual((code, out), (dx.EXIT_VOID, None), err)
                    self.assertIn(text, err)
                    self.assertFalse(report.exists())
                    env.rerecord("dx2-rep-s1", jobs[5], build=builder(jobs[5]))
            stored = gate.read_bytes()
            with self.subTest(case="an edited gate document"):
                gate.write_bytes(stored.replace(b'"FAIL"', b'"PASS"'))
                code, _, err = env.call2("report")
                self.assertEqual(code, dx.EXIT_VOID, err)
                self.assertIn("re-derived now", err)
                self.assertFalse(report.exists())
            with self.subTest(case="no gate document"):
                gate.unlink()
                self.assertEqual(env.call2("report")[0], dx.EXIT_STOP)
                self.assertFalse(report.exists())
            with self.subTest(case="a gate VOID now"):
                gate.write_bytes(stored)
                rs = json.loads(dx.spec_path(env.plan2, "dx2-rs-s1").read_text())["jobs"][0]
                at_g1 = env.arm_build("dx2-rs-s1", gate_fail, edit=lambda label, s: s.update(learner_revision=G_1))
                env.rerecord("dx2-rs-s1", rs, build=at_g1(rs))
                self.assertEqual(env.call2("report")[0], dx.EXIT_STOP)
                env.rerecord("dx2-rs-s1", rs, build=env.arm_build("dx2-rs-s1", gate_fail)(rs))
            for name, error in (("a malformed RS-129 manifest", run_cases.RunCasesError("malformed manifest")),
                                ("an unreadable panel file", FileNotFoundError("shards/rs-000/cases.json"))):
                with self.subTest(case=f"the gate's evidence breaks with {name}"), \
                        patch.object(dx, "_panel_contract", side_effect=error):  # a reader's own error, not VOID
                    code, _, err = env.call2("report")
                    self.assertEqual(code, dx.EXIT_STOP, err)
                    self.assertIn("gate DISTILL-10X is VOID now", err)
                    self.assertFalse(report.exists())
            code, out, err = env.call2("report")
            self.assertEqual(code, dx.EXIT_OK, err)

    def test_report_is_descriptive(self):
        with self.world(until="the end") as env:
            code, out, err = env.call2("report")
            self.assertEqual(code, dx.EXIT_OK, err)
            keys = set()

            def walk_keys(value):
                if isinstance(value, dict):
                    keys.update(value)
                    for item in value.values():
                        walk_keys(item)
                elif isinstance(value, list):
                    for item in value:
                        walk_keys(item)

            walk_keys(out)
            self.assertNotIn("verdict", keys)
            s1, s1b, ten = (out["arms"][arm] for arm in ("s1", "s1b", "10x"))
            self.assertEqual((s1["mean_floors"], ten["mean_floors"]), (9.0, 9 + 171 / 512))
            # A clear observed before a later censor counts (10x's 64 turn caps came after their Act 1 boss wins).
            self.assertEqual((s1["act1_boss_clears"], s1b["act1_boss_clears"], ten["act1_boss_clears"]),
                             (448, 256, 512))
            self.assertEqual((s1["boss_clear_unresolved"], ten["boss_clear_unresolved"],
                              s1b["boss_clear_unresolved"]),
                             ({"act1": 64, "act2": 64}, {"act1": 0, "act2": 64}, {"act1": 0, "act2": 0}))
            self.assertEqual((s1["act2_boss_clears"], s1["act3_reached"]), (0, 0))
            self.assertEqual(s1["deaths"], {"runs": 448, "by_act_kind": {"act 1 outside a fight": 448}})
            self.assertEqual(s1b["deaths"], {"runs": 512, "by_act_kind": {"act 1 boss": 256,
                                                                          "act 1 outside a fight": 256}})
            self.assertEqual(s1["censored"], {"runs": 64, "censored_by_reason": {"capacity": 64},
                                              "censored_by_detail": {"capacity:hand": 64}})
            self.assertEqual(ten["censored"], {"runs": 64, "censored_by_reason": {"turn_cap": 64},
                                               "censored_by_detail": {}})
            self.assertEqual(s1["floors_at_censor"], {"runs": 64, "by_floor": {"9": 64}})
            self.assertEqual(ten["floors_at_censor"], {"runs": 64, "by_floor": {"9": 43, "10": 21}})
            self.assertEqual(s1b["floors_at_censor"], {"runs": 0, "by_floor": {}})
            self.assertEqual(s1["cpu_s_per_run"], 64 * CHARGE / 512)
            self.assertEqual(s1["search_fights"], {"total": 0, "by_kind": {}})
            self.assertEqual(ten["search_fights"], {"total": 1024, "by_kind": {"boss": 512, "elite": 512}})
            self.assertEqual(s1["jobs"], {jid: nr.load_job(jid)[1] for jid in s1["jobs"]})
            self.assertEqual(len(s1["jobs"]), 64)
            versus = out["against_s1"]
            self.assertEqual({key: versus["10x"][key] for key in ("runs", "higher", "lower", "ties", "censored_pairs")},
                             {"runs": 512, "higher": 171, "lower": 0, "ties": 341, "censored_pairs": 128})
            # S1's 64 Capacity faults in the Act 1 boss fight leave its clear unresolved: those pairs are excluded,
            # never counted as 10x-only clears (a would be 64).
            self.assertEqual(versus["10x"]["act1_boss_clear"], {"pairs": 448, "excluded": 64, "a": 0, "b": 0,
                                                                "p_value": 1.0})
            self.assertEqual(versus["10x"]["act2_boss_clear"], {"pairs": 384, "excluded": 128, "a": 0, "b": 0,
                                                                "p_value": 1.0})
            self.assertEqual({key: versus["s1b"]["act1_boss_clear"][key] for key in ("pairs", "excluded", "a", "b")},
                             {"pairs": 448, "excluded": 64, "a": 0, "b": 256})
            self.assertEqual(versus["s1b"]["censored_pairs"], 64)
            self.assertEqual(versus["s1b"]["act1_boss_clear"]["p_value"], float(dx.mcnemar_exact_p(0, 256)))
            self.assertEqual(out["student"]["seq"], 1)
            document = dx.gate_document(env.plan2, "report.json").read_bytes()
            self.assertNotIn(b"seed", document)
            numbers = set(nr._seeds(37, 0, 512))
            for leaf in leaves(json.loads(document)):
                self.assertNotIn(leaf, numbers)


if __name__ == "__main__":
    unittest.main()
