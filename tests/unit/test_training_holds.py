"""Run-policy training in gym-1.2.9: holds, fault-censor refusals and recorded epochs (final-review fixes, FR-1).

The emerald repair, round-0 clone and v3 imitation trainers are held in gym-1.2.9, as PG is; the rollout readers
refuse fault-censored runs (user Ruling 2: a training truncation no trainer implements yet), so the refusal holds once
the hold is lifted; every run-policy writer records its ``rules_epoch``; the critic-scale record carries its dataset's
epoch and the export refuses another epoch's record. Stdlib only: nothing here imports torch, numpy or the Gym.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.neural import distill_export
from scripts.neural import run_policy_clone_entry as clone_entry
from scripts.neural import run_policy_pg_entry as pg_entry
from scripts.neural import run_policy_repair_entry as repair_entry
from scripts.neural import run_policy_train_entry as train_entry
from spire_learn.neural import run_policy, run_policy_repair
from spire_learn.neural.gym_contracts import (
    GYM_V1_2_5_CONTRACT, GYM_V1_2_8_CONTRACT, GYM_V1_2_9_CONTRACT, PINNED_CONTRACT, EpochMismatchError,
)
from spire_learn.neural.run_policy import RunPolicyError, TrainingHoldError
from spire_learn.neural.run_policy_features import EXTRA_FEATURES
from tests.unit.test_epoch_guards import ArchivedArtifactTests, _fail, write_policy
from tests.unit.test_run_policy_clone import clone_row, write_chunk as write_clone_chunk, write_rows


ROOT = Path(__file__).resolve().parents[2]
OLD, NEW = "gym-1.2.4", "gym-1.2.9"
BOTH, REVERSED = f"{OLD}.*{NEW}", f"{NEW}.*{OLD}"
V129, V125 = GYM_V1_2_9_CONTRACT.source_revision, GYM_V1_2_5_CONTRACT.source_revision
FAULTS = ("capacity", "issued_combat_cards")
PPO_TEMPLATE = ROOT / "configs/neural/baseline-standard-1.2.5-distill/template.toml"  # a gym-1.2.4 PPO template


def emerald_chunk(root: Path, name: str, *, epoch: str = NEW, censors: dict | None = None,
                  runs: bool = True) -> Path:
    """A completed sampled stage2-train chunk of emerald decisions; ``censors`` maps a run to its censor reason."""
    chunk = root / "train" / name / "runs"
    chunk.mkdir(parents=True)
    (chunk / "summary.json").write_text(json.dumps({"provenance": {
        "partition": "train", "panel": {"name": "stage2-train"}, "stage2": {"sample": True}, "rules_epoch": epoch}}))
    ids = [f"run{index}" for index in range(40)]
    write_rows(chunk / "policy_decisions.jsonl", [clone_row(run) for run in ids])
    if runs:
        censors = censors or {}
        write_rows(chunk / "runs.jsonl", [{"run_id": run, "episode_return": 1, "censored": run in censors,
                                           **({"censor_reason": censors[run]} if run in censors else {})}
                                          for run in ids])
    return chunk


def run_main(main, argv) -> tuple[int, str]:
    errors = io.StringIO()
    with redirect_stderr(errors), redirect_stdout(io.StringIO()):
        status = main(argv)
    return status, errors.getvalue()


class HoldTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / "config.toml"
        self.config.write_text("")

    def assert_held(self, errors: str, what: str) -> None:
        self.assertIn("TrainingHoldError", errors)
        self.assertIn(f"{what} is held in rules epoch {NEW} until the training plan lifts the hold", errors)
        self.assertIn(run_policy.TRAINING_PLAN, errors)
        self.assertNotIn("was called", errors)

    def test_hold_epochs(self):
        self.assertEqual(run_policy.TRAINING_HOLD_EPOCHS, frozenset({NEW}))
        self.assertIn(PINNED_CONTRACT.rules_epoch, run_policy.TRAINING_HOLD_EPOCHS)
        # PG reuses the shared hold (its own message stays), and its error is a training hold.
        self.assertIs(pg_entry.PG_HOLD_EPOCHS, run_policy.TRAINING_HOLD_EPOCHS)
        self.assertTrue(issubclass(pg_entry.PgHoldError, TrainingHoldError))
        run_policy.check_training_hold(OLD, what="anything")  # a historical epoch is not held
        with self.assertRaisesRegex(TrainingHoldError, f"x is held in rules epoch {NEW}.*training plan"):
            run_policy.check_training_hold(NEW, what="x")

    def test_repair_is_held(self):
        """Emerald repair is refused in gym-1.2.9 before its config, parent or rollouts are read."""
        parent, sha = write_policy(self.root / "parent", epoch=NEW)
        chunk = emerald_chunk(self.root, "chunk")
        output = self.root / "out"
        with patch.object(repair_entry, "load_repair_config", side_effect=_fail("load_repair_config")), \
                patch.object(repair_entry, "read_repair_parent", side_effect=_fail("read_repair_parent")), \
                patch.object(repair_entry, "load_emerald_rows", side_effect=_fail("load_emerald_rows")), \
                patch.object(repair_entry, "repair_emerald", side_effect=_fail("repair_emerald")):
            status, errors = run_main(repair_entry.main, [
                "--parent", str(parent), "--parent-sha", sha, "--rollouts", str(chunk), "--config", str(self.config),
                "--output", str(output)])
        self.assertEqual(status, 1)
        self.assert_held(errors, "emerald repair")
        self.assertFalse(output.exists())

    def test_clone_is_held(self):
        chunk = write_clone_chunk(self.root / "chunk", [clone_row(policy_summary_sha256=run_policy.ADOPTED_V3_SHA)],
                                  epoch=NEW)
        output = self.root / "out"
        with patch.object(clone_entry, "load_round0_config", side_effect=_fail("load_round0_config")), \
                patch.object(clone_entry, "build_clone_rows", side_effect=_fail("build_clone_rows")), \
                patch.object(clone_entry, "train_round0", side_effect=_fail("train_round0")):
            status, errors = run_main(clone_entry.main, [
                "--config", str(self.config), "--clone-runs", str(chunk), "--expert", "expert", "--adopted", "adopted",
                "--adopted-sha", run_policy.ADOPTED_V3_SHA, "--output", str(output)])
        self.assertEqual(status, 1)
        self.assert_held(errors, "round-0 clone training")
        self.assertFalse(output.exists())

    def test_imitation_training_is_held(self):
        with patch("spire_learn.neural.run_policy.load_run_policy_config", side_effect=_fail("load_run_policy_config")), \
                patch("spire_learn.neural.run_policy.train_run_policy", side_effect=_fail("train_run_policy")):
            status, errors = run_main(train_entry.main, [
                "--config", str(self.config), "--dataset", "d.jsonl", "--output", str(self.root / "out")])
        self.assertEqual(status, 1)
        self.assertTrue(errors.startswith("TrainingHoldError: "), errors)
        self.assert_held(errors, "run-policy imitation training")


class FaultCensorRefusalTests(unittest.TestCase):
    """The rollout readers refuse fault-censored runs, so the refusal outlives the hold."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_emerald_rows_refuse_fault_censored_runs(self):
        cap = emerald_chunk(self.root, "cap", censors={"run3": "fight_cap"})
        self.assertTrue(run_policy_repair.load_emerald_rows([cap], expected_epoch=NEW).train)  # caps stay readable
        for reason in FAULTS:
            chunk = emerald_chunk(self.root, reason, censors={"run7": reason})
            with self.subTest(reason=reason), \
                    self.assertRaisesRegex(RunPolicyError, "'run7'.*fault-censored runs need the training plan"):
                run_policy_repair.load_emerald_rows([cap, chunk], expected_epoch=NEW)
        with self.assertRaisesRegex(RunPolicyError, "missing runs.jsonl"):
            run_policy_repair.load_emerald_rows([emerald_chunk(self.root, "no-runs", runs=False)], expected_epoch=NEW)

    def test_repair_refuses_fault_censored_runs_with_the_hold_lifted(self):
        parent, sha = write_policy(self.root / "parent", epoch=NEW)
        chunk = emerald_chunk(self.root, "fault", censors={"run1": "capacity"})
        config = self.root / "repair.toml"
        config.write_text("")
        with patch.object(run_policy, "TRAINING_HOLD_EPOCHS", frozenset()), \
                patch.object(repair_entry, "repair_emerald", side_effect=_fail("repair_emerald")):
            status, errors = run_main(repair_entry.main, [
                "--parent", str(parent), "--parent-sha", sha, "--rollouts", str(chunk), "--config", str(config),
                "--output", str(self.root / "out")])
        self.assertEqual(status, 1)
        self.assertIn("fault-censored runs need the training plan's truncation rule", errors)
        self.assertNotIn("repair_emerald was called", errors)

    def test_clone_rows_refuse_fault_censored_runs(self):
        for reason in FAULTS:
            chunk = write_clone_chunk(self.root / reason, [clone_row("a"), clone_row("b")], epoch=NEW,
                                      censored={"b"}, reasons={"b": reason})
            with self.subTest(reason=reason), \
                    self.assertRaisesRegex(RunPolicyError, "clone run 'b': fault-censored runs need the training"):
                run_policy.build_clone_rows([chunk], expected_epoch=NEW)
        # A cap censor keeps its clone labels and drops its return rows, as before.
        cap = write_clone_chunk(self.root / "cap", [clone_row("a"), clone_row("b")], epoch=NEW, censored={"b"})
        rows = run_policy.build_clone_rows([cap], expected_epoch=NEW)
        self.assertEqual((len(rows), rows.return_censored_runs), (2, 1))

    def test_clone_rows_check_each_chunk_epoch(self):
        current = write_clone_chunk(self.root / "current", [clone_row("a")], epoch=NEW)
        old = write_clone_chunk(self.root / "old", [clone_row("b")], epoch=OLD)
        legacy = write_clone_chunk(self.root / "legacy", [clone_row("c")], epoch=None)
        self.assertEqual(len(run_policy.build_clone_rows([current], expected_epoch=NEW)), 1)
        self.assertEqual(len(run_policy.build_clone_rows([old], expected_epoch=OLD)), 1)
        for chunks, expected, pattern in (([current, old], NEW, f"clone chunk {old} is from rules epoch {BOTH}"),
                                          ([old], NEW, BOTH), ([current], OLD, REVERSED),
                                          ([legacy], NEW, "unrecorded")):
            with self.subTest(expected=expected, pattern=pattern), self.assertRaisesRegex(EpochMismatchError, pattern):
                run_policy.build_clone_rows(chunks, expected_epoch=expected)

    def test_clone_entry_refuses_fault_censored_runs_with_the_hold_lifted(self):
        chunk = write_clone_chunk(self.root / "chunk", [clone_row("a", policy_summary_sha256=run_policy.ADOPTED_V3_SHA)],
                                  epoch=NEW, censored={"a"}, reasons={"a": "issued_combat_cards"})
        config = self.root / "round0.toml"
        config.write_text("")
        with patch.object(run_policy, "TRAINING_HOLD_EPOCHS", frozenset()), \
                patch.object(clone_entry, "train_round0", side_effect=_fail("train_round0")):
            status, errors = run_main(clone_entry.main, [
                "--config", str(config), "--clone-runs", str(chunk), "--expert", "expert", "--adopted", "adopted",
                "--adopted-sha", run_policy.ADOPTED_V3_SHA, "--output", str(self.root / "out")])
        self.assertEqual(status, 1)
        self.assertIn("fault-censored runs need the training plan's truncation rule", errors)
        self.assertNotIn("train_round0 was called", errors)


class _FakeTorch:
    __version__ = "fake"

    @staticmethod
    def save(payload, path):
        Path(path).write_bytes(json.dumps(sorted(payload)).encode())


class WriterEpochTests(unittest.TestCase):
    """``rules_epoch`` is a required keyword of every run-policy writer, recorded in the summary."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        sizes = {"cards": 3}
        self.model = SimpleNamespace(value_outputs=3, vocab_sizes=sizes, state_dict=dict,
                                     settings={"embed": 64, "hidden": 256, "layers": 2})
        self.vocab = SimpleNamespace(extra_features=EXTRA_FEATURES, sizes=sizes, to_json=lambda: {"sizes": sizes})

    def save(self, name: str, **kwargs) -> dict:
        with patch.dict(sys.modules, {"torch": _FakeTorch}):
            return run_policy.save_run_policy_v4(self.model, self.vocab, {}, self.root / name, provenance={"round": 1},
                                                 parents={}, **kwargs)

    def test_writers_require_rules_epoch(self):
        for writer in (run_policy.save_run_policy_v4, run_policy.train_run_policy):
            parameter = inspect.signature(writer).parameters["rules_epoch"]
            with self.subTest(writer=writer.__name__):
                self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
                self.assertIs(parameter.default, inspect.Parameter.empty)
        with self.assertRaisesRegex(TypeError, "rules_epoch"):
            self.save("missing")
        self.assertFalse((self.root / "missing").exists())
        with self.assertRaisesRegex(TypeError, "rules_epoch"):
            run_policy.train_run_policy(self.root / "c.toml", self.root / "d.jsonl", self.root / "out")

    def test_written_epoch_round_trips(self):
        for epoch in (NEW, OLD):  # a historical gym-1.2.4 write stays valid
            with self.subTest(epoch=epoch):
                summary = self.save(epoch, rules_epoch=epoch)
                written = json.loads((self.root / epoch / run_policy.SUMMARY).read_bytes())
                self.assertEqual((summary["rules_epoch"], written["rules_epoch"]), (epoch, epoch))
                self.assertEqual(run_policy.run_policy_epoch(written), epoch)
                run_policy.require_run_policy_epoch(written, epoch, what="written policy")
        # A policy trained in gym-1.2.9 no longer reads as a legacy gym-1.2.4 one.
        written = json.loads((self.root / NEW / run_policy.SUMMARY).read_bytes())
        with self.assertRaisesRegex(EpochMismatchError, REVERSED):
            run_policy.require_run_policy_epoch(written, OLD, what="written policy")
        # The training summary's fields never override the recorded epoch.
        training = {"chosen": {}, "hashes": {}, "rules_epoch": OLD}
        self.assertEqual(self.save("merged", rules_epoch=NEW, training=training)["rules_epoch"], NEW)

    def test_unregistered_epoch_is_refused_before_writing(self):
        for epoch in (None, "", "gym-9.9.9", 4):
            with self.subTest(epoch=epoch):
                with self.assertRaisesRegex(RunPolicyError, "registered rules epoch"):
                    self.save("bad", rules_epoch=epoch)
                self.assertFalse((self.root / "bad").exists())
                with self.assertRaisesRegex(RunPolicyError, "registered rules epoch"):
                    run_policy.train_run_policy(self.root / "c.toml", self.root / "d.jsonl", self.root / "out",
                                                rules_epoch=epoch)

    def test_entries_pass_their_epoch(self):
        """With the pin at an unheld epoch, the repair entry writes its policy in that epoch."""
        parent, sha = write_policy(self.root / "parent", epoch=OLD, round_index=3)
        rows = SimpleNamespace(train=(), holdout=(), dataset_sha256="0" * 64, chunks=())
        report = run_policy_repair.RepairReport(0.5, 0.96, 1, ())
        config = self.root / "repair.toml"
        config.write_text("")
        with patch.object(repair_entry, "PINNED_CONTRACT", GYM_V1_2_8_CONTRACT), \
                patch.object(repair_entry, "load_emerald_rows", return_value=rows), \
                patch.object(repair_entry, "repair_emerald", return_value=(None, None, report)), \
                patch.object(repair_entry, "_learner_state", return_value={}), \
                patch.object(repair_entry, "save_run_policy_v4", return_value={"status": "complete"}) as save:
            status, errors = run_main(repair_entry.main, [
                "--parent", str(parent), "--parent-sha", sha, "--rollouts", "/unused", "--config", str(config),
                "--output", str(self.root / "out")])
        self.assertEqual(status, 0, errors)
        self.assertEqual(save.call_args.kwargs["rules_epoch"], OLD)


class CriticScaleEpochTests(unittest.TestCase):
    """The critic-scale record carries its dataset's (the template's) epoch; export refuses another epoch's record."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.helper = ArchivedArtifactTests()

    def test_record_refuses_another_epochs_dataset(self):
        current = self.helper.label_chunk(self.root, 10000, V129, NEW)
        with patch.object(distill_export, "critic_scale_details", side_effect=_fail("critic_scale_details")), \
                self.assertRaisesRegex(EpochMismatchError, f"label chunk .* is from rules epoch {REVERSED}"):
            distill_export.critic_scale_record(self.helper.dataset(self.root, "current", [current]), PPO_TEMPLATE)

    def test_record_carries_its_epoch(self):
        archived = self.helper.label_chunk(self.root, 1000, V125, OLD)
        details = {"critic_scale": 0.5, "gamma": 0.99, "value_rows": 1, "fights": 1, "value_fights": 1, "rule": "r"}
        with patch.object(distill_export, "critic_scale_details", return_value=details):
            record = distill_export.critic_scale_record(self.helper.dataset(self.root, "archived", [archived]),
                                                        PPO_TEMPLATE)
        self.assertEqual(record["rules_epoch"], OLD)

    def test_export_refuses_another_epochs_record(self):
        def config(revision):
            return SimpleNamespace(environment_revision=revision, ppo=SimpleNamespace(gamma=0.99))

        metadata = {"run_metadata": {"train_shards": [1], "dataset_sha256": "e" * 64}}
        record = {"critic_scale": 0.5, "gamma": 0.99, "train_shards": [1], "dataset_sha256": "e" * 64}
        # Matching epochs pass; a record without the field predates the re-pin and reads as gym-1.2.4.
        distill_export._check_critic(0.5, {**record, "rules_epoch": NEW}, config(V129), metadata)
        distill_export._check_critic(0.5, {**record, "rules_epoch": OLD}, config(V125), metadata)
        distill_export._check_critic(0.5, record, config(V125), metadata)
        for given, revision, pattern in (({"rules_epoch": OLD}, V129, BOTH), ({}, V129, BOTH),
                                         ({"rules_epoch": NEW}, V125, REVERSED)):
            with self.subTest(given=given, revision=revision), \
                    self.assertRaisesRegex(EpochMismatchError, f"critic-scale record is from rules epoch {pattern}"):
                distill_export._check_critic(0.5, {**record, **given}, config(revision), metadata)


if __name__ == "__main__":
    unittest.main()
