"""The native qualification (RUN-SEARCH M1 spec §1, "Lifting the hold"): the qualification-only PG entry, the four
rendered commands, and the host orchestration through the real supervisor with the fake runner.

Every test works in temporary roots: the supervisor state is a temporary directory reached through
``native_registry._TEST_STATE_DIR`` (the trust root's test override) and the registry lives under a temporary
``epoch_import._TEST_ROOT``. Nothing reads or writes the real host state, registry or gated checkout.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts.neural import cpu_budget as cb
from scripts.neural import full_run_entry as full
from scripts.neural import native_registry as nr
from scripts.neural import run_policy_pg_entry as pg_entry
from scripts.neural import run_search_qual as qual
from scripts.neural import run_search_qual_entry as qual_entry
from scripts.neural import runtime_container as rc
from spire_learn.neural import epoch_import as ei
from spire_learn.neural.run_policy_pg import load_pg_config
from tests.unit import test_cpu_budget_supervisor as supervisor_tests
from tests.unit import test_native_registry as registry_tests

REPO = Path(__file__).resolve().parents[2]
A = REPO / "artifacts/development/neural-combat"
G_Q = "a" * 40  # the fake runner's learner head
PSHA = ei.PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class QualEntryTests(unittest.TestCase):
    def argv(self, *, scope="qualification", output=None, config=None, extra=()):
        argv = ["--parent", str(A / "epoch-import/gym-1.2.9/stage2-policy"),
                "--reference", str(A / "epoch-import/gym-1.2.9/stage2-policy"), "--batch-seq", "1",
                "--search-identity", "none", "--config", str(config or REPO / qual.QUAL_CONFIG), "--round", "62",
                "--combat-checkpoint", registry_tests.S1CK,
                "--output", str(output or A / "run-search-qual/native-qual/native-qual.pg.a1/policy"), *extra]
        if scope is not None:
            argv += ["--batch-scope", scope]
        return argv

    def run_entry(self, argv) -> tuple[int, str, list]:
        calls = []
        err = io.StringIO()
        with patch.object(pg_entry, "main", side_effect=lambda argv, **kwargs: calls.append((argv, kwargs)) or 0), \
                contextlib.redirect_stderr(err):
            try:
                code = qual_entry.main(argv)
            except SystemExit as exit:
                code = exit.code
        return code, err.getvalue(), calls

    def test_qual_entry_scope(self):
        argv = self.argv()
        code, errors, calls = self.run_entry(argv)
        self.assertEqual(code, 0, errors)
        self.assertEqual(calls, [(argv, {"hold_override": "qualification"})])
        refusals = {
            "production batch": (self.argv(scope="production"), "qualification batch"),
            "default scope": (self.argv(scope=None), "qualification batch"),
            "smoke batch": (self.argv(scope="smoke"), "qualification batch"),
            "output outside": (self.argv(output=A / "run-decisions/gym-1.2.9/run-search/x/policy"), "run-search-qual"),
            "output escaping": (self.argv(output=A / "run-search-qual/../run-decisions/policy"), "run-search-qual"),
            "relative output": (self.argv(output=Path("artifacts/development/neural-combat/run-search-qual/p")),
                                "run-search-qual"),
            "another config": (self.argv(config=REPO / "configs/neural/run-decisions/run-policy-ironclad-s2-pg.toml"),
                               "run-search-qual.toml"),
            "rollouts": (self.argv(extra=("--rollouts", "/chunk")), "--rollouts"),
        }
        for name, (argv, pattern) in refusals.items():
            with self.subTest(name):
                code, errors, calls = self.run_entry(argv)
                self.assertEqual(code, 2, errors)
                self.assertIn(pattern, errors)
                self.assertEqual(calls, [])


class RenderedCommandTests(unittest.TestCase):
    def test_qual_rendered_commands_parse(self):
        """The four real rendered commands parse with the real runner, gameplay and PG (through the qualification
        entry) parsers; each output satisfies its entry's root rule; the qualification config pins 8 runs."""
        header = {"root": str(REPO), "profile": str(REPO / "configs/neural/gym-1.2.9/runtime.json"),
                  "authority": "rendered command test"}
        config_sha = sha((REPO / qual.QUAL_CONFIG).read_bytes())
        pg_job = cb.job_id(qual.LANE, "pg")
        policy_dir = cb.entry_output_path(header, "qual-pg", qual.LANE, pg_job)
        specs = qual.job_specs(REPO, batch_seq=1, config_sha=config_sha, policy_dir=policy_dir,
                               policy_sha="b" * 64)
        self.assertEqual([(spec.label, spec.kind, spec.scope) for spec in specs],
                         [("rollout", "qual-rollout", "qualification"), ("pg", "qual-pg", "qualification"),
                          ("play-pre", "qual-play", "qualification"), ("play-post", "qual-play", "qualification")])
        self.assertEqual(specs[2].expected_failure, {"exit_code": 1, "diagnostic": qual.NO_ADMISSION})
        self.assertIsNone(specs[3].expected_failure)
        self.assertEqual(specs[1].expect, {"parent_sha256": PSHA, "batch_seq": 1, "config_sha256": config_sha,
                                           "round": qual.QUAL_ROUND, "search_identity": "none"})
        for spec in specs:
            with self.subTest(spec.label):
                prepared = cb.Prepared(spec, header)
                runner = rc.build_parser().parse_args(prepared.runner_argv[2:])
                self.assertEqual((runner.entry, runner.output, runner.cpus, runner.timeout),
                                 (spec.entry, str(prepared.job_dir), float(spec.cpus), float(spec.timeout)))
                job_dir = rc._output_path(REPO, Path(runner.output))
                entry_args = runner.entry_args[1:] if runner.entry_args[:1] == ["--"] else runner.entry_args
                self.assertEqual(entry_args, prepared.entry_argv)
                if spec.kind == "qual-pg":
                    args = pg_entry.build_parser().parse_args(entry_args)
                    qual_entry.check_arguments(args)
                    self.assertTrue(args.output.is_relative_to(A / "run-search-qual"))
                    self.assertEqual(args.output, policy_dir)
                    self.assertEqual((args.batch_seq, args.batch_scope, args.round, args.search_identity),
                                     (1, "qualification", qual.QUAL_ROUND, "none"))
                    self.assertEqual(args.config, REPO / qual.QUAL_CONFIG)
                    self.assertIsNone(args.rollouts)
                    # What admit-policy will require of this job's argv and expectations.
                    for flag in nr.PG_INPUT_FLAGS:
                        self.assertEqual(len(cb._flag_values(entry_args, (flag,))), 1, flag)
                else:
                    args = full.build_parser().parse_args(entry_args)
                    output = (REPO / args.output).resolve()
                    self.assertTrue(output.is_relative_to(REPO / full.OUTPUT_ROOT))
                    self.assertTrue(output.is_relative_to(job_dir))
                    self.assertEqual(output, job_dir / "run")
                    if spec.kind == "qual-rollout":
                        self.assertEqual((args.panel, args.round, args.runs, args.seed),
                                         ("stage2-train", qual.QUAL_ROUND, (0, qual.QUAL_RUNS), 2026120201))
                        self.assertEqual((args.noncombat_player.summary_sha256, args.noncombat_player.sample),
                                         (PSHA, True))
                    else:
                        self.assertEqual((args.panel, args.policy_scope, args.noncombat_player.policy,
                                          args.noncombat_player.summary_sha256),
                                         ("smoke", "qualification", str(policy_dir), "b" * 64))
        config = load_pg_config(REPO / qual.QUAL_CONFIG)
        self.assertEqual(config.rollout_runs, 8)
        self.assertEqual(qual.QUAL_RUNS, config.rollout_runs)


class OrchestrationTests(unittest.TestCase):
    """``run_search_qual.py`` through the real supervisor (fake runner and Docker) and the real admissions."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="run-search-qual-")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.state = base / "root", base / "state"
        self.root.mkdir()
        self.state.mkdir()
        self.enterContext(patch.object(ei, "_TEST_ROOT", self.root))
        self.enterContext(patch.object(nr, "_TEST_STATE_DIR", self.state))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop(ei.RUNNER_OUTPUT_ENV, None)
        (self.root / qual.QUAL_CONFIG).parent.mkdir(parents=True)
        shutil.copyfile(REPO / qual.QUAL_CONFIG, self.root / qual.QUAL_CONFIG)
        self.io = supervisor_tests.FakeIO(base)
        self.enterContext(patch.object(qual, "_TEST_IO", self.io))
        with self.ledger() as ledger:
            ledger.init(profile=str(self.root / "configs/neural/gym-1.2.9/runtime.json"), root=str(self.root),
                        authority="qualification test")
            ledger.admit_lane(qual.LANE, 4)
        self.calls = []
        for name in ("admit_batch", "admit_policy"):
            real = getattr(nr, name)
            self.enterContext(patch.object(nr, name, side_effect=self.recorder(name, real)))
        self.io.scenarios.update(self.scenarios())

    def recorder(self, name, real):
        def call(**kwargs):
            self.calls.append(name)
            return real(**kwargs)
        return call

    def ledger(self):
        return cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=700.0, clock=self.io.fake_clock)

    def scenarios(self) -> dict:
        """What each fake job writes: a realistic 8-run chunk, a PG output on batch 1, a refused play, a play of
        the admitted policy."""
        chunk = registry_tests.chunk_files(0, qual.QUAL_RUNS, round_index=qual.QUAL_ROUND)
        policy = self.root.parent / "policy-template"
        config_sha = sha((self.root / qual.QUAL_CONFIG).read_bytes())
        self.policy_sha = registry_tests.write_policy(policy, batch_seq=1, config_sha=config_sha,
                                                      round_index=qual.QUAL_ROUND)
        play = {"schema": nr.CHUNK_SUMMARY_SCHEMA,
                "provenance": {"stage2": {"policy_summary_sha256": self.policy_sha, "round": 0}}}
        return {
            "rollout": {"outputs": {f"run/{name}": data.decode() for name, data in chunk.items()}},
            "pg": {"outputs": {f"policy/{path.name}": path.read_bytes().decode() for path in policy.iterdir()}},
            "play-pre": {"entry_exit": 1, "stderr": f"Traceback ...\nNativeTrustError: run policy ... is "
                                                    f"{qual.NO_ADMISSION} to the gym-1.2.9 native registry\n"},
            "play-post": {"outputs": {"run/summary.json": play}},
        }

    def run_qual(self, *extra) -> tuple[int, dict | None, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = qual.main(["--g-q", G_Q, *extra])
        attempt = int(extra[extra.index("--attempt") + 1]) if "--attempt" in extra else 1
        report = self.root / qual.report_path(attempt)
        return code, (json.loads(report.read_text()) if report.exists() else None), err.getvalue()

    def test_qual_orchestration_with_fake_runner(self):
        code, report, errors = self.run_qual()
        self.assertEqual(code, 0, (report, errors))
        self.assertEqual(report["status"], "PASS")
        self.assertEqual([(step["step"], step.get("outcome")) for step in report["steps"]],
                         [("rollout", "success"), ("admit-batch", None), ("pg", "success"),
                          ("play-pre", "expected_failure"), ("admit-policy", None), ("play-post", "success")])
        self.assertEqual(self.calls, ["admit_batch", "admit_policy"])
        entries = ei.registry_entries("gym-1.2.9")
        self.assertEqual([(entry["kind"], entry["scope"]) for entry in entries],
                         [("batch", "qualification"), ("run-policy", "qualification")])
        self.assertEqual(report["policy"]["summary_sha256"], self.policy_sha)
        self.assertEqual(entries[1]["digests"]["summary.json"], self.policy_sha)
        self.assertEqual(report["batch_seq"], 1)
        self.assertFalse((self.state / cb.HALT_NAME).exists())
        # The jobs ran in lane native-qual with their declared kinds, the pre-admission play as a declared failure.
        records = {rec["label"]: rec for rec in (nr.load_job(cb.job_id(qual.LANE, label))[0]
                                                  for label in ("rollout", "pg", "play-pre", "play-post"))}
        self.assertEqual({label: rec["kind"] for label, rec in records.items()},
                         {"rollout": "qual-rollout", "pg": "qual-pg", "play-pre": "qual-play",
                          "play-post": "qual-play"})
        self.assertEqual(records["play-pre"]["expected_failure"]["diagnostic"], qual.NO_ADMISSION)
        self.assertEqual(records["pg"]["expect"]["batch_seq"], 1)
        # A report is never overwritten: the same attempt again is refused before any job.
        code, _, errors = self.run_qual()
        self.assertEqual(code, 2)
        self.assertIn("exists", errors)

    def test_qual_failure_is_a_stop(self):
        """A failure at any step other than the declared refusal is reported as a STOP, and nothing after it runs."""
        # The rollout fails: the lane halts, no admission is attempted.
        self.io.scenarios[cb.job_id(qual.LANE, "rollout", 1)] = {"entry_exit": 1}
        code, report, _ = self.run_qual()
        self.assertEqual(code, 1)
        self.assertEqual((report["status"], report["stop"]["step"]), ("STOP", "rollout"))
        self.assertEqual(self.calls, [])
        self.assertEqual([step["step"] for step in report["steps"]], ["rollout"])
        self.assertTrue((self.state / cb.HALT_NAME).exists())
        with self.ledger() as ledger:
            ledger.clear_halt("test: next attempt")
        # The pre-admission play is not refused (an unexpected success): a STOP before admit-policy.
        self.io.scenarios[cb.job_id(qual.LANE, "play-pre", 2)] = {}
        code, report, _ = self.run_qual("--attempt", "2")
        self.assertEqual(code, 1)
        self.assertEqual((report["status"], report["stop"]["step"]), ("STOP", "play-pre"))
        self.assertEqual(self.calls, ["admit_batch"])
        self.assertNotIn("admit-policy", [step["step"] for step in report["steps"]])
        with self.ledger() as ledger:
            ledger.clear_halt("test: next attempt")
        # A refused admission is a STOP too (the PG output names batch 1, but attempt 3's batch is entry 2).
        code, report, _ = self.run_qual("--attempt", "3")
        self.assertEqual(code, 1)
        self.assertEqual((report["status"], report["stop"]["step"]), ("STOP", "admit-policy"))
        self.assertIn("batch_seq", report["stop"]["reason"])

    def change_head_before(self, label: str, head: str = "e" * 40) -> None:
        """A clean checkout change to ``head`` just before play ``label`` is booked: the job registers, starts and
        finishes clean at ``head``, so the supervisor (whose check is relative to the registration) accepts it."""
        real = qual.play_spec
        self.io.scenarios[label] = {**self.io.scenarios[label], "learner": {"head": head, "dirty": []}}

        def spec(root, name, **kwargs):
            if name == label:
                self.io.head = head
            return real(root, name, **kwargs)

        self.enterContext(patch.object(qual, "play_spec", side_effect=spec))

    def assert_stop(self, step: str, pattern: str) -> dict:
        code, report, errors = self.run_qual()
        self.assertEqual(code, 1, errors)
        self.assertIsNotNone(report, "a STOP after a step has started always writes the report")
        self.assertEqual((report["status"], report["stop"]["step"]), ("STOP", step), report)
        self.assertRegex(report["stop"]["reason"], pattern)
        return report

    def test_qual_play_pre_at_another_revision_is_a_stop(self):
        """Fix round 1 (I4): the declared refusal must also run at G_Q; a clean checkout change before it is a STOP."""
        self.change_head_before("play-pre")
        report = self.assert_stop("play-pre", f"not clean at G_Q {G_Q}")
        self.assertEqual(self.calls, ["admit_batch"])
        self.assertNotIn("admit-policy", [step["step"] for step in report["steps"]])

    def test_qual_play_post_at_another_revision_is_a_stop(self):
        """Fix round 1 (I4): the positive play must run at G_Q too, or the evidence mixes two revisions."""
        self.change_head_before("play-post")
        self.assert_stop("play-post", f"not clean at G_Q {G_Q}")
        self.assertEqual(self.calls, ["admit_batch", "admit_policy"])

    def test_qual_job_evidence_error_is_a_stop(self):
        """Fix round 1 (I5): a refusal reading a completed job's record is the step's STOP, with the report."""
        pg = cb.job_id(qual.LANE, "pg", 1)
        real = nr.load_job

        def load_job(jid):
            if jid == pg:
                raise nr.AdmissionRefused(f"job {pg}: its host record is damaged")
            return real(jid)

        self.enterContext(patch.object(nr, "load_job", side_effect=load_job))
        self.assert_stop("pg", "AdmissionRefused: .*host record is damaged")
        self.assertEqual(self.calls, ["admit_batch"])

    def test_qual_config_read_error_is_a_stop(self):
        """Fix round 1 (I5): the qualification config unreadable after the batch is admitted: a STOP at pg."""
        real = nr.admit_batch

        def admit_batch(**kwargs):
            entry = real(**kwargs)  # the recording admission
            (self.root / qual.QUAL_CONFIG).unlink()
            return entry

        self.enterContext(patch.object(nr, "admit_batch", side_effect=admit_batch))
        report = self.assert_stop("pg", "FileNotFoundError")
        self.assertEqual(report["batch_seq"], 1)
        self.assertEqual(self.calls, ["admit_batch"])

    def test_qual_unreadable_post_play_summary_is_a_stop(self):
        """Fix round 1 (I5): a post-admission play summary that is not JSON is a STOP at play-post."""
        self.io.scenarios["play-post"] = {"outputs": {"run/summary.json": "not json {"}}
        self.assert_stop("play-post", "not JSON")

    def test_qual_non_object_post_play_summary_is_a_stop(self):
        """Fix round 1 (I5): a post-admission play summary that is not an object is a STOP at play-post."""
        self.io.scenarios["play-post"] = {"outputs": {"run/summary.json": "[1, 2]"}}
        self.assert_stop("play-post", "not an object")

    def test_preflight_refusals(self):
        code, report, errors = self.run_qual_with(["--g-q", "b" * 40])
        self.assertEqual(code, 2)
        self.assertIn("not the checkout", errors)
        code, _, errors = self.run_qual_with(["--g-q", "short"])
        self.assertEqual(code, 2)
        self.assertEqual(self.calls, [])
        self.assertFalse((self.root / qual.report_path(1)).exists())

    def run_qual_with(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = qual.main(argv)
            except SystemExit as exit:
                code = exit.code
        return code, None, err.getvalue()


if __name__ == "__main__":
    unittest.main()
