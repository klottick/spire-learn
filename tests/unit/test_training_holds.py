"""Run-policy training in gym-1.2.9: holds, fault-censor refusals and recorded epochs (final-review fixes, FR-1).

Each run-policy trainer (PG, emerald repair, round-0 clone and v3 imitation) has its own hold in
``TRAINING_HOLDS``, checked first by its CLI and again first by each public reader and trainer, so a direct call is
held too, and lifting one trainer's hold leaves the others held (RUN-SEARCH spec section 1). The rollout readers
refuse fault-censored runs (user Ruling 2: a training truncation no trainer implements yet), so the refusal holds once
the hold is lifted; the emerald reader refuses incomplete run evidence; round 0 refuses clone rows read for another
epoch; every run-policy writer records its ``rules_epoch``; the critic-scale record carries its dataset's epoch and the
export refuses another epoch's record. Stdlib only: nothing here imports torch, numpy or the Gym.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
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
from spire_learn.neural import run_policy, run_policy_pg, run_policy_repair
from spire_learn.neural.gym_contracts import (
    GYM_V1_2_5_CONTRACT, GYM_V1_2_8_CONTRACT, GYM_V1_2_9_CONTRACT, PINNED_CONTRACT, EpochMismatchError,
)
from spire_learn.neural.run_policy import RunPolicyError, TrainingHoldError
from spire_learn.neural.run_policy_features import EXTRA_FEATURES
from tests.support import impose_training_holds, lift_training_holds
from tests.unit.test_epoch_guards import ArchivedArtifactTests, _PastEpochCheck, _fail, _refuse_torch, write_policy
from tests.unit.test_run_policy_clone import clone_row, write_chunk as write_clone_chunk, write_rows
from tests.unit.test_run_policy_pg_rows import COMBAT


ROOT = Path(__file__).resolve().parents[2]
OLD, NEW = "gym-1.2.4", "gym-1.2.9"
BOTH, REVERSED = f"{OLD}.*{NEW}", f"{NEW}.*{OLD}"
V129, V125 = GYM_V1_2_9_CONTRACT.source_revision, GYM_V1_2_5_CONTRACT.source_revision
FAULTS = ("capacity", "issued_combat_cards")
PPO_TEMPLATE = ROOT / "configs/neural/baseline-standard-1.2.5-distill/template.toml"  # a gym-1.2.4 PPO template


_UNSET = object()


def emerald_chunk(root: Path, name: str, *, epoch: str = NEW, censors: dict | None = None,
                  runs: bool = True, run_ids: list[str] | None = None, count: object = None,
                  decisions: list[str] | None = None, others: list[dict] = (), panel: dict | None = None,
                  stage2_round: object = _UNSET) -> Path:
    """A completed sampled stage2-train chunk of emerald decisions; ``censors`` maps a run to its censor reason.

    ``run_ids`` (default run0..run39) are the ``runs.jsonl`` rows, ``count`` the summary's completed run count (default
    their number), ``decisions`` the runs of the emerald decision rows (default run0..run39) and ``others`` further
    (non-emerald) decision rows. The recorded panel is round 1 of a panel whose identity is derived from ``name``;
    ``panel`` overrides its fields (None deletes one), and ``stage2.round`` follows the panel round unless given."""
    chunk = root / "train" / name / "runs"
    chunk.mkdir(parents=True)
    ids = [f"run{index}" for index in range(40)]
    run_ids = ids if run_ids is None else run_ids
    recorded = {"name": "stage2-train", "identity": hashlib.sha256(name.encode()).hexdigest(), "round": 1}
    for key, value in (panel or {}).items():
        if value is None:
            recorded.pop(key, None)
        else:
            recorded[key] = value
    stage2 = {"sample": True}
    stage2_round = recorded.get("round") if stage2_round is _UNSET else stage2_round
    if stage2_round is not None:
        stage2["round"] = stage2_round
    (chunk / "summary.json").write_text(json.dumps({"aggregates": {"runs": len(run_ids) if count is None else count},
                                                    "provenance": {
        "partition": "train", "panel": recorded, "stage2": stage2, "rules_epoch": epoch}}))
    write_rows(chunk / "policy_decisions.jsonl",
               [clone_row(run) for run in (ids if decisions is None else decisions)] + list(others))
    if runs:
        censors = censors or {}
        write_rows(chunk / "runs.jsonl", [{"run_id": run, "episode_return": 1, "censored": run in censors,
                                           **({"censor_reason": censors[run]} if run in censors else {})}
                                          for run in run_ids])
    return chunk


class _Untouchable:
    """A model, row set or config the hold must refuse before reading: any attribute access fails the test."""

    def __getattribute__(self, name):
        raise AssertionError(f"attribute {name!r} was read before the hold")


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

    def test_hold_aliases(self):
        holds = run_policy.TRAINING_HOLDS
        self.assertEqual(set(run_policy.TRAINERS), {"pg", "emerald_repair", "round0_clone", "v3_imitation"})
        with self.assertRaises(TypeError):
            holds["pg"] = frozenset({NEW})  # read-only: a hold is set or lifted by a training plan, not by a caller
        self.assertEqual(run_policy.TRAINING_HOLD_EPOCHS, frozenset().union(*holds.values()))
        self.assertIn(PINNED_CONTRACT.rules_epoch, run_policy.TRAINING_HOLD_EPOCHS)  # the other three stay held
        # The PG entry's preflight keeps its alias of PG's own hold (and its message); its error is a training hold.
        self.assertIs(pg_entry.PG_HOLD_EPOCHS, holds["pg"])
        self.assertTrue(issubclass(pg_entry.PgHoldError, TrainingHoldError))
        # The hold mechanism, for every trainer (PG's imposed again: RUN-SEARCH lifted it in production).
        with impose_training_holds("pg"):
            for trainer, label in (("pg", "PG updates"), ("emerald_repair", "emerald repair"),
                                   ("round0_clone", "round-0 clone training"),
                                   ("v3_imitation", "run-policy imitation training")):
                message = rf"^{label} is held in rules epoch {NEW} until the training plan lifts the hold "
                with self.subTest(trainer=trainer):
                    run_policy.check_training_hold(OLD, trainer=trainer)  # a historical epoch is not held
                    with self.assertRaisesRegex(TrainingHoldError, message + rf"\(TRAINING_HOLDS\['{trainer}'\]"):
                        run_policy.check_training_hold(NEW, trainer=trainer)

    def test_only_pg_is_lifted(self):
        """RUN-SEARCH M1 Task 10: PG's gym-1.2.9 hold is lifted in production; emerald repair, round-0 clone and v3
        imitation training stay held in gym-1.2.9 (spec section 1, "Then the lift")."""
        self.assertEqual(dict(run_policy.TRAINING_HOLDS),
                         {"pg": frozenset(), "emerald_repair": frozenset({NEW}), "round0_clone": frozenset({NEW}),
                          "v3_imitation": frozenset({NEW})})
        self.assertEqual(run_policy.TRAINING_HOLD_EPOCHS, frozenset({NEW}))
        self.assertEqual(pg_entry.PG_HOLD_EPOCHS, frozenset())
        for epoch in (NEW, OLD):
            run_policy.check_training_hold(epoch, trainer="pg")  # lifted: no refusal in any epoch
            pg_entry.check_hold(epoch)  # the PG CLI preflight reads the same lifted hold at call time
        for trainer in ("emerald_repair", "round0_clone", "v3_imitation"):
            with self.subTest(trainer=trainer), self.assertRaisesRegex(TrainingHoldError, f"held in rules epoch {NEW}"):
                run_policy.check_training_hold(NEW, trainer=trainer)
        # The PG entry reads the hold at call time, so a held epoch is still refused when a hold is in force.
        with impose_training_holds("pg"), self.assertRaises(pg_entry.PgHoldError):
            pg_entry.check_hold(NEW)

    def test_unknown_trainer_refused(self):
        for trainer in ("PG", "ppo", "", None, "emerald repair"):
            for epoch in (NEW, OLD):
                with self.subTest(trainer=trainer, epoch=epoch), \
                        self.assertRaisesRegex(ValueError, "unknown run-policy trainer") as caught:
                    run_policy.check_training_hold(epoch, trainer=trainer)
                self.assertNotIsInstance(caught.exception, TrainingHoldError)
        with self.assertRaises(TypeError):
            run_policy.check_training_hold(NEW, what="emerald repair")  # the old keyword is gone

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
        self.enterContext(lift_training_holds("emerald_repair"))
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
        with lift_training_holds("emerald_repair"), \
                patch.object(repair_entry, "repair_emerald", side_effect=_fail("repair_emerald")):
            status, errors = run_main(repair_entry.main, [
                "--parent", str(parent), "--parent-sha", sha, "--rollouts", str(chunk), "--config", str(config),
                "--output", str(self.root / "out")])
        self.assertEqual(status, 1)
        self.assertIn("fault-censored runs need the training plan's truncation rule", errors)
        self.assertNotIn("repair_emerald was called", errors)

    def test_clone_rows_refuse_fault_censored_runs(self):
        self.enterContext(lift_training_holds("round0_clone"))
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
        self.enterContext(lift_training_holds("round0_clone"))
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
        with lift_training_holds("round0_clone"), \
                patch.object(clone_entry, "train_round0", side_effect=_fail("train_round0")):
            status, errors = run_main(clone_entry.main, [
                "--config", str(config), "--clone-runs", str(chunk), "--expert", "expert", "--adopted", "adopted",
                "--adopted-sha", run_policy.ADOPTED_V3_SHA, "--output", str(self.root / "out")])
        self.assertEqual(status, 1)
        self.assertIn("fault-censored runs need the training plan's truncation rule", errors)
        self.assertNotIn("train_round0 was called", errors)


class PublicTrainerHoldTests(unittest.TestCase):
    """The hold is the first statement of every public reader and trainer (spec section 1), not only of the CLIs."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.missing = self.root / "missing"  # never created: a read would raise before any hold check

    def calls(self) -> dict:
        """Every public run-policy reader and trainer, called in gym-1.2.9 with nonexistent paths and sentinels."""
        missing = self.missing
        rows = run_policy_pg.RolloutRows((), 1, 0, 0, 0, "0" * 64, (), COMBAT, rules_epoch=NEW, truncations=(),
                                         censor_rates={})
        return {
            "pg": {
                "load_rollout_rows": lambda: run_policy_pg.load_rollout_rows(
                    [missing], round=1, parent_sha256="a" * 64, combat_checkpoint_sha256=COMBAT, expected_epoch=NEW),
                "pg_update": lambda: run_policy_pg.pg_update(_Untouchable(), _Untouchable(), rows, _Untouchable()),
            },
            "emerald_repair": {
                "load_emerald_rows": lambda: run_policy_repair.load_emerald_rows([missing], expected_epoch=NEW),
                "repair_emerald": lambda: run_policy_repair.repair_emerald(
                    missing, "0" * 64, _Untouchable(), _Untouchable(), expected_epoch=NEW),
            },
            "round0_clone": {
                "build_clone_rows": lambda: run_policy.build_clone_rows([missing], expected_epoch=NEW),
                "train_round0": lambda: run_policy.train_round0(
                    missing / "round0.toml", _Untouchable(), missing, missing, missing / "out", expected_epoch=NEW),
            },
            "v3_imitation": {
                "train_run_policy": lambda: run_policy.train_run_policy(
                    missing / "config.toml", missing / "d.jsonl", missing / "out", rules_epoch=NEW),
            },
        }

    def test_public_trainers_hold_before_reading(self):
        labels = {"pg": "PG updates", "emerald_repair": "emerald repair", "round0_clone": "round-0 clone training",
                  "v3_imitation": "run-policy imitation training"}
        calls = self.calls()
        self.assertEqual(sum(map(len, calls.values())), 7)
        # PG's hold is imposed again (RUN-SEARCH lifted it in production) to show it is still the first statement.
        with impose_training_holds("pg"), \
                patch("builtins.__import__", side_effect=_refuse_torch):  # no torch import before the hold
            for trainer, functions in calls.items():
                for name, call in functions.items():
                    message = f"^{labels[trainer]} is held in rules epoch {NEW}"
                    with self.subTest(function=name), self.assertRaisesRegex(TrainingHoldError, message):
                        call()
        self.assertFalse(self.missing.exists())

    def test_direct_callers_still_held_after_pg_release(self):
        calls = self.calls()
        with lift_training_holds("pg"):
            for name, call in calls.pop("pg").items():
                with self.subTest(function=name):
                    try:
                        with patch("builtins.__import__", side_effect=_refuse_torch):
                            call()
                    except TrainingHoldError as error:
                        self.fail(f"{name} is still held after the pg release: {error}")
                    except (RunPolicyError, _PastEpochCheck, AssertionError):
                        pass  # past the hold: the missing chunk, the torch import or a sentinel read
            for trainer, functions in calls.items():
                for name, call in functions.items():
                    with self.subTest(function=name), \
                            self.assertRaisesRegex(TrainingHoldError, f"held in rules epoch {NEW}"):
                        call()
        self.assertFalse(self.missing.exists())

    def test_pg_update_refuses_unregistered_rows_epoch(self):
        """Rollout rows with no registered epoch cannot slip past the hold."""
        for epoch in (None, "", "gym-9.9.9"):
            rows = run_policy_pg.RolloutRows((), 1, 0, 0, 0, "0" * 64, (), COMBAT, rules_epoch=epoch,
                                             truncations=(), censor_rates={})
            with self.subTest(epoch=epoch), patch("builtins.__import__", side_effect=_refuse_torch), \
                    self.assertRaisesRegex(RunPolicyError, "registered rules epoch"):
                run_policy_pg.pg_update(_Untouchable(), _Untouchable(), rows, _Untouchable())


class RepairCompletenessTests(unittest.TestCase):
    """The emerald reader admits decisions only from complete, matching run evidence, as the PG reader does."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.enterContext(lift_training_holds("emerald_repair"))

    def test_emerald_rows_refuse_missing_duplicate_and_orphan(self):
        ids = [f"run{index}" for index in range(40)]
        complete = emerald_chunk(self.root, "complete")
        self.assertEqual(len(run_policy_repair.load_emerald_rows([complete], expected_epoch=NEW).train)
                         + len(run_policy_repair.load_emerald_rows([complete], expected_epoch=NEW).holdout), 40)
        # A decision whose run row was removed (the review's case): the summary's count no longer matches.
        cases = {
            "removed run row": (dict(run_ids=ids[:7] + ids[8:], count=40), "run count disagrees with runs.jsonl"),
            "summary count too high": (dict(count=41), "run count disagrees with runs.jsonl"),
            "no summary count": (dict(count=False), "run count"),
            "zero runs": (dict(run_ids=[], count=0, decisions=[]), "run count"),
            "duplicate run ID": (dict(run_ids=ids + ["run7"]), "duplicate rollout run ID 'run7'"),
            "invalid run ID": (dict(run_ids=ids + [""]), "invalid rollout run ID"),
            "orphan decision": (dict(decisions=ids + ["ghost"]), "'ghost'.*no matching run"),
            "orphan with matching count": (dict(run_ids=ids[1:] + ["other"], decisions=ids), "'run0'.*no matching run"),
            # Every decision row joins to its chunk's runs, whatever its type (fix round 1, I1).
            "non-emerald orphan": (dict(others=[{"type": "card_reward", "run": "ghost"}]), "'ghost'.*no matching run"),
            "non-emerald row without a run": (dict(others=[{"type": "card_reward"}]), "None.*no matching run"),
            # The recorded panel identity and round scope run IDs across chunks; missing or ambiguous is refused.
            "no panel identity": (dict(panel={"identity": None}), "recorded panel identity and round"),
            "malformed panel identity": (dict(panel={"identity": "panel-a"}), "recorded panel identity and round"),
            "no panel round": (dict(panel={"round": None}), "recorded panel identity and round"),
            "boolean panel round": (dict(panel={"round": True}, stage2_round=1), "recorded panel identity and round"),
            "no stage2 round": (dict(stage2_round=None), "recorded panel identity and round"),
            "stage2 round disagrees": (dict(stage2_round=2), "recorded panel identity and round"),
        }
        for case, (changes, pattern) in cases.items():
            chunk = emerald_chunk(self.root, case.replace(" ", "-"), **changes)
            with self.subTest(case), self.assertRaisesRegex(RunPolicyError, pattern):
                run_policy_repair.load_emerald_rows([complete, chunk], expected_epoch=NEW)
        # A non-emerald row naming a real run is admitted and ignored.
        joined = emerald_chunk(self.root, "joined", others=[{"type": "card_reward", "run": "run3"}])
        rows = run_policy_repair.load_emerald_rows([joined], expected_epoch=NEW)
        self.assertEqual(len(rows.train) + len(rows.holdout), 40)

    def test_emerald_rows_refuse_same_panel_overlap(self):
        """Two chunks of one recorded panel and round may not share a run (it could land in train and holdout)."""
        ids = [f"run{index}" for index in range(40)]
        shared = {"identity": "a" * 64, "round": 1}
        first = emerald_chunk(self.root, "first", panel=shared)
        for name, overlap, first_shared in (("copy", ids, "run0"),
                                            ("partial", [f"run{index}" for index in range(39, 79)], "run39")):
            chunk = emerald_chunk(self.root, name, panel=shared, run_ids=overlap, decisions=overlap)
            pattern = f"'{first_shared}' is already in another chunk of panel {'a' * 64} round 1"
            with self.subTest(name), self.assertRaisesRegex(RunPolicyError, pattern):
                run_policy_repair.load_emerald_rows([first, chunk], expected_epoch=NEW)
        # Disjoint chunks of one panel are admitted; so is the same ordinal in another round or another panel.
        later = [f"run{index}" for index in range(40, 80)]
        disjoint = emerald_chunk(self.root, "disjoint", panel=shared, run_ids=later, decisions=later)
        other_round = emerald_chunk(self.root, "round2", panel={"identity": "b" * 64, "round": 2})
        other_panel = emerald_chunk(self.root, "panel-c", panel={"identity": "c" * 64, "round": 1})
        rows = run_policy_repair.load_emerald_rows([first, disjoint, other_round, other_panel], expected_epoch=NEW)
        self.assertEqual(len(rows.train) + len(rows.holdout), 160)


class Round0EpochTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.enterContext(lift_training_holds("round0_clone"))

    def test_round0_refuses_clone_rows_from_another_epoch(self):
        old = write_clone_chunk(self.root / "old", [clone_row(policy_summary_sha256=run_policy.ADOPTED_V3_SHA)],
                                epoch=OLD)
        current = write_clone_chunk(self.root / "current",
                                    [clone_row(policy_summary_sha256=run_policy.ADOPTED_V3_SHA)], epoch=NEW)
        self.assertEqual(run_policy.build_clone_rows([old], expected_epoch=OLD).rules_epoch, OLD)
        self.assertEqual(run_policy.build_clone_rows([current], expected_epoch=NEW).rules_epoch, NEW)
        fabricated = run_policy.CloneRows(rules_epoch=None)
        fabricated.parent_shas.add(run_policy.ADOPTED_V3_SHA)
        for rows, expected, pattern in ((run_policy.build_clone_rows([old], expected_epoch=OLD), NEW, BOTH),
                                        (run_policy.build_clone_rows([current], expected_epoch=NEW), OLD, REVERSED),
                                        (fabricated, NEW, "unrecorded")):
            output = self.root / "out"
            with self.subTest(expected=expected, pattern=pattern), \
                    patch.object(run_policy, "load_round0_config", side_effect=_fail("load_round0_config")), \
                    patch.object(run_policy, "read_rows", side_effect=_fail("read_rows")), \
                    self.assertRaisesRegex(EpochMismatchError,
                                           f"the round-0 clone dataset is from rules epoch {pattern}"):
                run_policy.train_round0(self.root / "round0.toml", rows, self.root, self.root, output,
                                        expected_epoch=expected)
            self.assertFalse(output.exists())
        with self.assertRaises(TypeError):
            run_policy.CloneRows()  # the epoch is required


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
                # gym-1.2.9 is a registry epoch: its writer passes a (descriptive) native block.
                summary = self.save(epoch, rules_epoch=epoch, **({"native": {"writer": "test"}} if epoch == NEW else {}))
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
        self.assertEqual(self.save("merged", rules_epoch=NEW, training=training, native={"writer": "test"})[
            "rules_epoch"], NEW)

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
