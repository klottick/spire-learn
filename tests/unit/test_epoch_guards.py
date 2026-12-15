"""Rules-epoch guards at every consumer (Gym v1.2.9 re-pin, Task 2).

Every gym-1.2.4 artifact (run policy or PG reference, run-cases manifest or record, rollout or label chunk,
checkpoint, comparison arm) is refused under gym-1.2.9, and the reverse, with an error naming both epochs. Historical
artifacts stay loadable under their own epoch. Nothing here imports torch, numpy or the Gym.
"""

from __future__ import annotations

import builtins
from contextlib import redirect_stderr, redirect_stdout
import dataclasses
import hashlib
import inspect
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from scripts.neural import distill_label_entry as label
from scripts.neural import distill_train_entry as distill_train
from scripts.neural import full_run_entry as full
from scripts.neural import recipe_eval_entry as recipe_eval
from scripts.neural import run_policy_diagnostics_entry as diagnostics_entry
from scripts.neural import run_policy_pg_entry as pg_entry
from scripts.neural import run_policy_repair_entry as repair_entry
from scripts.neural import search_teacher_entry as search_entry
from spire_learn.neural import run_cases, run_policy, run_policy_pg, run_policy_repair, stage2_player
from spire_learn.neural import epoch_import
from spire_learn.neural.checkpoint import (
    CheckpointCompatibilityError, preflight_checkpoint, validate_checkpoint_metadata,
)
from spire_learn.neural.config import load_neural_config
from spire_learn.neural.distill_train import build_dataset_manifest, open_dataset
from spire_learn.neural.gym_contracts import (
    GYM_V1_2_5_CONTRACT, GYM_V1_2_8_CONTRACT, GYM_V1_2_9_CONTRACT, LEGACY_RUN_POLICY_EPOCH,
    PINNED_CONTRACT, EpochMismatchError, epoch_of_revision, require_epoch,
)
from tests.support import impose_training_holds, lift_training_holds
from tests.unit import test_distill_label_runcases as labelling_tests
from tests.unit import test_distill_revisions as revisions_tests
from tests.unit import test_epoch_import as import_tests
from tests.unit import test_neural_gym_1_2_9 as pins
from tests.unit import test_run_cases as run_cases_tests
from tests.unit import test_run_gates as gate_tests
from tests.unit import test_search_teacher_entry as teacher_tests
from tests.unit.test_neural_checkpoint import _metadata
from tests.unit.test_run_cases import scratch, write_chunk
from tests.unit.test_run_policy_clone import clone_row, write_rows
from tests.unit.test_run_policy_diagnostics import campfire
from tests.unit.test_run_policy_pg_rows import decision, write_chunk as write_rollout


ROOT = Path(__file__).resolve().parents[2]
OLD, NEW = "gym-1.2.4", "gym-1.2.9"
V129 = GYM_V1_2_9_CONTRACT.source_revision
V128 = GYM_V1_2_8_CONTRACT.source_revision
V125 = GYM_V1_2_5_CONTRACT.source_revision
RULES_V9, RULES_V10 = GYM_V1_2_8_CONTRACT.standard_rules_id, GYM_V1_2_9_CONTRACT.standard_rules_id
BOTH = f"{OLD}.*{NEW}"
REVERSED = f"{NEW}.*{OLD}"
COMPACT = pins.COMPACT
COMBAT = "c0" * 32
PRIVATE = "424242"  # test_run_cases.make_record's privileged-content marker
_real_import = builtins.__import__


def _refuse_torch(name, *args, **kwargs):
    if name == "torch" or name.startswith("torch."):
        raise _PastEpochCheck(name)
    return _real_import(name, *args, **kwargs)


class _PastEpochCheck(Exception):
    """The loader reached its torch import: the epoch check let the artifact through."""


def _fail_with(error):
    def called(*args, **kwargs):
        raise error()
    return called


def _fail(what):
    def called(*args, **kwargs):
        raise AssertionError(f"{what} was called")
    return called


def write_policy(directory: Path, *, epoch: str | None = None, round_index: int = 0,
                 reference: str | None = None) -> tuple[Path, str]:
    """A v4 run-policy directory's summary.json (``epoch`` None: a legacy summary with no ``rules_epoch``)."""
    directory.mkdir(parents=True)
    summary = {"schema": run_policy.SUMMARY_SCHEMA_V4, "architecture": run_policy.ARCHITECTURE_V4,
               "status": "complete", "chosen": {"checkpoint": "checkpoint-best.pt"},
               "hashes": {key: "1" * 64 for key in ("config_sha256", "vocab_sha256", "checkpoint_sha256")},
               "provenance": {"round": round_index}}
    if reference is not None:
        summary["parents"] = {"reference_summary_sha256": reference}
    if epoch is not None:
        summary["rules_epoch"] = epoch
    data = json.dumps(summary).encode()
    (directory / "summary.json").write_bytes(data)
    return directory, hashlib.sha256(data).hexdigest()


def write_rollout_chunk(directory: Path, epoch: str | None, *, parent: str, prefix: str) -> Path:
    write_rollout(directory, [decision(f"{prefix}0", policy_summary_sha256=parent)], parent=parent, checkpoint=COMBAT,
                  run_prefix=prefix)
    path = directory / "summary.json"
    summary = json.loads(path.read_text())
    if epoch is None:
        del summary["provenance"]["rules_epoch"]
    else:
        summary["provenance"]["rules_epoch"] = epoch
    path.write_text(json.dumps(summary))
    return directory


class EpochHelperTests(unittest.TestCase):
    def test_require_epoch_message(self):
        require_epoch(NEW, NEW, what="x")
        with self.assertRaises(EpochMismatchError) as caught:
            require_epoch(OLD, NEW, what="run policy /p")
        self.assertIsInstance(caught.exception, ValueError)
        self.assertEqual(str(caught.exception), "run policy /p is from rules epoch gym-1.2.4, not gym-1.2.9; "
                                                "cross-epoch use needs a receipted Ruling-1 import")
        with self.assertRaisesRegex(EpochMismatchError, "unrecorded"):
            require_epoch(None, NEW, what="x")

    def test_epoch_of_revision(self):
        self.assertEqual(epoch_of_revision(V129), NEW)
        self.assertEqual(epoch_of_revision(V128), OLD)
        self.assertEqual(epoch_of_revision(V125), OLD)
        for revision in ("0" * 40, None, 7):
            with self.subTest(revision=revision), self.assertRaises(ValueError):
                epoch_of_revision(revision)
        self.assertEqual(LEGACY_RUN_POLICY_EPOCH, OLD)


class RunPolicyEpochTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        # A gym-1.2.9 run policy is read only under the repository root (refused before any open otherwise): the
        # fixtures' directory stands in for it, so these refusals are the epoch's.
        patcher = patch.object(epoch_import, "_TEST_ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(stage2_player.load_stage2_policy.cache_clear)
        self.addCleanup(full._CACHE.clear)

    def test_run_policy_epoch_required(self):
        directory, _ = write_policy(self.root / "p")
        summary = json.loads((directory / "summary.json").read_text())
        with self.assertRaises(TypeError):
            run_policy._load_run_policy(directory, summary)
        with self.assertRaises(TypeError):
            run_policy.load_run_policy(directory)
        # Every run-policy and manifest loader takes the epoch as a required keyword, with no default.
        for function in (run_policy._load_run_policy, run_policy.load_run_policy, run_policy.transfer_from_v3,
                         run_policy.train_round0, stage2_player.stage2_summary,
                         stage2_player.load_stage2_policy.__wrapped__, stage2_player.Stage2Player,
                         run_policy_repair.read_repair_parent, run_policy_repair.repair_emerald,
                         run_policy_pg.load_rollout_rows, run_cases.parse_manifest, run_cases.read_manifest,
                         run_cases.load_shard, label.load_run_cases, label.run_cases_expectation,
                         full._stage1_provenance, full._stage2_provenance):
            with self.subTest(function=function.__qualname__):
                parameter = inspect.signature(function).parameters["expected_epoch"]
                self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
                self.assertIs(parameter.default, inspect.Parameter.empty)

    def test_legacy_policy_refused_under_gym_1_2_9(self):
        directory, sha = write_policy(self.root / "legacy")
        summary = json.loads((directory / "summary.json").read_text())
        with patch("builtins.__import__", side_effect=_refuse_torch):
            # The loader itself, before torch.
            with self.assertRaisesRegex(EpochMismatchError, BOTH):
                run_policy._load_run_policy(directory, summary, expected_epoch=NEW)
            with self.assertRaisesRegex(EpochMismatchError, BOTH):
                run_policy.load_run_policy(directory, expected_epoch=NEW)
            # Stage 2: the summary check, the cached loader and the player.
            with self.assertRaisesRegex(EpochMismatchError, BOTH):
                stage2_player.stage2_summary(directory, sha, expected_epoch=NEW)
            with self.assertRaisesRegex(EpochMismatchError, BOTH):
                stage2_player.Stage2Player(directory, expected_summary_sha256=sha, sample=False, research_seed=1,
                                           round=0, run_index=0, expected_epoch=NEW)
            spec = full.parse_noncombat_player(f"stage2:{directory},sha={sha}")
            with self.assertRaisesRegex(EpochMismatchError, BOTH):
                full._stage2_provenance(spec, None, 2026120101, expected_epoch=NEW)
            # Stage 1: the chunk's provenance check and the worker's loader (the policy loads before the env is read).
            spec = full.parse_noncombat_player(f"stage1:{directory}")
            with self.assertRaisesRegex(EpochMismatchError, BOTH):
                full._stage1_provenance(spec, "selection-256", expected_epoch=NEW)
            context = SimpleNamespace(noncombat=spec, panel="selection-256", rules_epoch=NEW)
            with self.assertRaisesRegex(EpochMismatchError, BOTH):
                full._stage1_resources(context, None)
            # Repair: the parent check and the repair itself.
            with self.assertRaisesRegex(EpochMismatchError, BOTH):
                run_policy_repair.read_repair_parent(directory, sha, expected_epoch=NEW)
            rows = SimpleNamespace(train=(object(),), holdout=(object(),))
            with lift_training_holds("emerald_repair"), self.assertRaisesRegex(EpochMismatchError, BOTH):
                run_policy_repair.repair_emerald(directory, sha, rows, run_policy_repair.RepairConfig(),
                                                 expected_epoch=NEW)
            # The same legacy policy is past the epoch check under its own epoch.
            with self.assertRaises(_PastEpochCheck):
                run_policy._load_run_policy(directory, summary, expected_epoch=OLD)
            # And a gym-1.2.9 summary is refused under gym-1.2.4.
            current, current_sha = write_policy(self.root / "current", epoch=NEW)
            with self.assertRaisesRegex(EpochMismatchError, REVERSED):
                stage2_player.stage2_summary(current, current_sha, expected_epoch=OLD)

    def test_full_run_entry_checks_the_live_epoch(self):
        """run_chunk passes the live contract's epoch (after _check_gym) to the stage-2 and stage-1 checks."""
        directory, sha = write_policy(self.root / "legacy")
        for text in (f"stage2:{directory},sha={sha}", f"stage1:{directory}"):
            args = SimpleNamespace(panel="selection-256", round=None, character="ironclad", smoke=False,
                                   runs=(0, 1), seed=2026120101, parallel=1, combat_player=("checkpoint", "/fake"),
                                   noncombat_player=full.parse_noncombat_player(text),
                                   priority=ROOT / full.PRIORITY_PATH, teachers=None)
            live = SimpleNamespace(rules_epoch=NEW, standard_combat_fingerprint="fake")
            with self.subTest(player=text.split(":")[0]), \
                    patch.object(full, "_check_gym", return_value=({}, V129, live, None)), \
                    patch.object(full.label, "checkpoint_sha256", return_value="fake"), \
                    patch.object(full, "_results", side_effect=_fail("a run")), \
                    self.assertRaisesRegex(EpochMismatchError, BOTH):
                full.run_chunk(args, self.root / "never")
            self.assertFalse((self.root / "never").exists())

    def test_repair_and_diagnostics_entries_use_the_pinned_epoch(self):
        directory, sha = write_policy(self.root / "legacy")
        config = self.root / "repair.toml"
        config.write_text("")
        errors = io.StringIO()
        # The hold refuses every gym-1.2.9 repair; lift it so the legacy parent reaches the epoch check.
        with patch.object(repair_entry, "load_emerald_rows", side_effect=_fail("load_emerald_rows")), \
                patch.object(repair_entry, "repair_emerald", side_effect=_fail("repair_emerald")), \
                lift_training_holds("emerald_repair"), redirect_stderr(errors):
            status = repair_entry.main(["--parent", str(directory), "--parent-sha", sha, "--rollouts",
                                        str(self.root), "--config", str(config), "--output",
                                        str(self.root / "repair-out")])
        self.assertEqual(status, 1)
        self.assertIn("EpochMismatchError", errors.getvalue())
        self.assertRegex(errors.getvalue(), BOTH)

        dataset = self.root / "ironclad.jsonl"
        dataset.write_text(json.dumps(campfire().to_json()) + "\n")
        errors = io.StringIO()
        with patch("builtins.__import__", side_effect=_refuse_torch), redirect_stderr(errors):
            status = diagnostics_entry.main(["--policy", str(directory), "--dataset", str(dataset),
                                             "--output", str(self.root / "diagnostics-out")])
        self.assertEqual(status, 1)
        self.assertRegex(errors.getvalue(), f"^EpochMismatchError: .*{BOTH}")
        self.assertFalse((self.root / "diagnostics-out").exists())


    def emerald_chunk(self, name: str, epoch: str | None) -> Path:
        """A completed sampled stage2-train rollout chunk of emerald decisions recorded in ``epoch``."""
        chunk = self.root / "train" / name / "runs"
        chunk.mkdir(parents=True)
        provenance = {"partition": "train", "panel": {"name": "stage2-train", "identity": hashlib.sha256(
            name.encode()).hexdigest(), "round": 1}, "stage2": {"sample": True, "round": 1}}
        if epoch is not None:
            provenance["rules_epoch"] = epoch
        (chunk / "summary.json").write_text(json.dumps({"aggregates": {"runs": 40}, "provenance": provenance}))
        write_rows(chunk / "policy_decisions.jsonl", [clone_row(f"run{index}", decision=1) for index in range(40)])
        write_rows(chunk / "runs.jsonl", [{"run_id": f"run{index}", "censored": False} for index in range(40)])
        return chunk

    def test_repair_rollouts_checked_per_chunk(self):
        """Every emerald rollout chunk must be from the parent's (the pinned) epoch, checked from the summary bytes
        that admit it: an archived chunk with a current parent is refused, and the reverse. Emerald repair is held in
        gym-1.2.9; its hold is lifted here to reach the epoch checks."""
        self.enterContext(lift_training_holds("emerald_repair"))
        current, old, legacy = (self.emerald_chunk(name, epoch)
                                for name, epoch in (("current", NEW), ("old", OLD), ("legacy", None)))
        self.assertTrue(run_policy_repair.load_emerald_rows([current], expected_epoch=NEW).train)
        self.assertTrue(run_policy_repair.load_emerald_rows([old], expected_epoch=OLD).train)  # its own epoch
        for chunks, expected, pattern in (([current, old], NEW, BOTH), ([old, current], OLD, REVERSED),
                                          ([legacy], NEW, "unrecorded")):
            with self.subTest(expected=expected, pattern=pattern), self.assertRaisesRegex(EpochMismatchError, pattern):
                run_policy_repair.load_emerald_rows(chunks, expected_epoch=expected)

        config = self.root / "repair.toml"
        config.write_text("")
        # A current parent with an archived chunk; then, pinned to gym-1.2.4, an archived parent with a current one.
        for pinned, parent_epoch, chunk, pattern in ((PINNED_CONTRACT, NEW, old, BOTH),
                                                     (GYM_V1_2_8_CONTRACT, OLD, current, REVERSED)):
            directory, sha = write_policy(self.root / f"parent-{parent_epoch}", epoch=parent_epoch)
            output = self.root / f"repair-{parent_epoch}"
            errors = io.StringIO()
            with self.subTest(parent=parent_epoch), patch.object(repair_entry, "PINNED_CONTRACT", pinned), \
                    patch.object(repair_entry, "repair_emerald", side_effect=_fail("repair_emerald")), \
                    redirect_stderr(errors):
                status = repair_entry.main(["--parent", str(directory), "--parent-sha", sha, "--rollouts",
                                            str(chunk), "--config", str(config), "--output", str(output)])
            self.assertEqual(status, 1)
            self.assertIn("EpochMismatchError", errors.getvalue())
            self.assertRegex(errors.getvalue(), f"emerald rollout chunk {chunk} is from rules epoch {pattern}")
            self.assertNotIn("repair_emerald was called", errors.getvalue())
            self.assertFalse(output.exists())


class PolicyGradientEpochTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / "pg.toml"
        self.config.write_text("")

    def inputs(self, *, parent_epoch, reference_epoch, chunk_epochs):
        reference, ref_sha = write_policy(self.root / "reference", epoch=reference_epoch)
        parent, parent_sha = write_policy(self.root / "parent", epoch=parent_epoch, round_index=1,
                                          reference=ref_sha)
        chunks = [write_rollout_chunk(self.root / f"chunk-{i}", epoch, parent=parent_sha, prefix=f"c{i}r")
                  for i, epoch in enumerate(chunk_epochs)]
        return ["--parent", str(parent), "--reference", str(reference), "--rollouts", *map(str, chunks),
                "--config", str(self.config), "--round", "2", "--combat-checkpoint", COMBAT,
                "--output", str(self.root / "out")]

    def run_pg(self, argv) -> tuple[int, str]:
        errors = io.StringIO()
        with patch.object(pg_entry, "_load_run_policy", side_effect=_fail("_load_run_policy")), \
                patch.object(pg_entry, "load_rollout_rows", side_effect=_fail("load_rollout_rows")), \
                patch.object(pg_entry, "pg_update", side_effect=_fail("pg_update")), \
                redirect_stderr(errors), redirect_stdout(io.StringIO()):
            status = pg_entry.main(argv)
        self.assertFalse((self.root / "out").exists())
        return status, errors.getvalue()

    def test_pg_refuses_legacy_reference_and_mixed_chunks(self):
        # The chunk-list route (--rollouts) is the legacy one (N1): pinned to gym-1.2.4, its epoch checks refuse a
        # gym-1.2.9 parent beside a legacy reference and mixed chunks. (In gym-1.2.9 an update names an admitted batch;
        # its parent and reference go through the verified reader and check_lineage, test_run_policy_pg_entry.)
        cases = {
            "imported parent, legacy s2-round0 reference": dict(parent_epoch=NEW, reference_epoch=None,
                                                                chunk_epochs=(NEW,)),
            "mixed chunks": dict(parent_epoch=NEW, reference_epoch=NEW, chunk_epochs=(OLD, NEW)),
            "gym-1.2.4 parent, gym-1.2.9 chunks": dict(parent_epoch=OLD, reference_epoch=OLD, chunk_epochs=(NEW,)),
        }
        for case, inputs in cases.items():
            with self.subTest(case), patch.object(pg_entry, "PINNED_CONTRACT", GYM_V1_2_8_CONTRACT):
                for child in self.root.iterdir():
                    if child.is_dir():
                        shutil.rmtree(child)
                status, errors = self.run_pg(self.inputs(**inputs))
                self.assertEqual(status, 1)
                self.assertIn("EpochMismatchError", errors)
                self.assertTrue(f"{OLD}, not {NEW}" in errors or f"{NEW}, not {OLD}" in errors, errors)
                self.assertNotIn("held", errors)

    def test_pg_consistent_epoch_passes_the_epoch_checks(self):
        """On the legacy route, inputs all from the pinned epoch get past every epoch check (to the rollout load)."""
        argv = self.inputs(parent_epoch=OLD, reference_epoch=OLD, chunk_epochs=(OLD, OLD))
        with patch.object(pg_entry, "PINNED_CONTRACT", GYM_V1_2_8_CONTRACT):
            status, errors = self.run_pg(argv)
        self.assertEqual(status, 1)
        self.assertIn("load_rollout_rows was called", errors)
        self.assertNotIn("EpochMismatchError", errors)

    def test_pg_hold(self):
        """RUN-SEARCH M1 Task 10 lifted PG's gym-1.2.9 hold (C15): the pinned epoch is no longer held, so the registry
        route gets past the hold to its config. The epoch refusal itself is kept: with a hold in force for the epoch,
        the same command is refused before the config or anything else is read."""
        self.assertEqual(pg_entry.PG_HOLD_EPOCHS, frozenset())
        self.assertNotIn(PINNED_CONTRACT.rules_epoch, run_policy.TRAINING_HOLDS["pg"])
        argv = self.inputs(parent_epoch=NEW, reference_epoch=NEW, chunk_epochs=(NEW,))
        # The registry route (an admitted batch).
        argv = [*argv[:argv.index("--rollouts")], *argv[argv.index("--config"):], "--batch-seq", "1",
                "--search-identity", "none"]
        with patch.object(pg_entry, "parse_pg_config", side_effect=_fail("parse_pg_config")):
            status, errors = self.run_pg(argv)
        self.assertEqual(status, 1)
        self.assertIn("parse_pg_config was called", errors)  # lifted: past the hold, to the config
        self.assertNotIn("held", errors)
        with impose_training_holds("pg", epoch=PINNED_CONTRACT.rules_epoch), \
                patch.object(pg_entry, "parse_pg_config", side_effect=_fail("parse_pg_config")):
            status, errors = self.run_pg(argv)
        self.assertEqual(status, 1)
        self.assertIn("PG updates are held in gym-1.2.9 until the training plan defines a reference", errors)
        self.assertNotIn("parse_pg_config was called", errors)
        self.assertNotIn("EpochMismatchError", errors)

    def test_rollout_rows_check_each_chunk(self):
        # The chunk-list loader is the legacy route (gym-1.2.4); a registry epoch's rollouts load only as an admitted
        # batch, so it refuses gym-1.2.9 outright.
        parent = "a" * 64
        old = write_rollout_chunk(self.root / "old", OLD, parent=parent, prefix="o")
        new = write_rollout_chunk(self.root / "new", NEW, parent=parent, prefix="n")
        unrecorded = write_rollout_chunk(self.root / "unrecorded", None, parent=parent, prefix="u")
        rows = run_policy_pg.load_rollout_rows([old], round=1, parent_sha256=parent, combat_checkpoint_sha256=COMBAT,
                                               expected_epoch=OLD)
        self.assertEqual(len(rows.rows), 1)
        with self.assertRaisesRegex(EpochMismatchError, REVERSED):
            run_policy_pg.load_rollout_rows([old, new], round=1, parent_sha256=parent,
                                            combat_checkpoint_sha256=COMBAT, expected_epoch=OLD)
        with self.assertRaisesRegex(EpochMismatchError, "unrecorded"):
            run_policy_pg.load_rollout_rows([unrecorded], round=1, parent_sha256=parent,
                                            combat_checkpoint_sha256=COMBAT, expected_epoch=OLD)
        with lift_training_holds("pg"), self.assertRaisesRegex(run_policy.RunPolicyError, "registry epoch"):
            run_policy_pg.load_rollout_rows([new], round=1, parent_sha256=parent, combat_checkpoint_sha256=COMBAT,
                                            expected_epoch=NEW)


class RunCasesEpochTests(unittest.TestCase):
    def setUp(self):
        directory = scratch()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def build(self, name="out", *, rules_id=RULES_V10):
        chunk = write_chunk(self.root, f"chunk-{name}", first=0, count=4, rules_id=rules_id)
        run_cases.build_train_shards([chunk], cycle=1, out=self.root / name)
        return self.root / name / "manifest.json"

    @staticmethod
    def edit(path: Path, change) -> None:
        data = json.loads(path.read_text())
        change(data)
        path.write_text(json.dumps(data))

    def shard(self, manifest: Path) -> str:
        return json.loads(manifest.read_text())["shards"][0]["name"]

    def test_manifest_records_its_epoch_and_revision(self):
        manifest = json.loads(self.build().read_text())
        self.assertEqual((manifest["rules_epoch"], manifest["gym_revision"]), (NEW, V129))
        self.assertEqual({source["gym_revision"] for source in manifest["sources"]}, {V129})

    def test_load_shard_accepts_current(self):
        """The positive pin-site check moved from Task 1: a v1.2.9 manifest with v10 records loads under gym-1.2.9."""
        manifest = self.build()
        cases = run_cases.load_shard(manifest, self.shard(manifest), role="train", expected_epoch=NEW)
        self.assertTrue(cases)
        for case in cases:
            self.assertEqual(run_cases.record_rules_id(case.record), RULES_V10)
        self.assertEqual(run_cases.parse_manifest(manifest.read_bytes(), manifest, role="train",
                                                  expected_epoch=NEW)["rules_epoch"], NEW)

    def test_rs_manifest_epoch(self):
        # A legacy manifest (no rules_epoch, a v1.2.8 identity) is refused under gym-1.2.9 ...
        manifest = self.build("legacy")

        def legacy(data):
            del data["rules_epoch"], data["gym_revision"]
            data["identity"]["gym_revision"] = V128
            for source in data["sources"]:
                del source["gym_revision"]

        self.edit(manifest, legacy)
        with self.assertRaisesRegex(EpochMismatchError, BOTH):
            run_cases.load_shard(manifest, self.shard(manifest), role="train", expected_epoch=NEW)
        with self.assertRaisesRegex(EpochMismatchError, BOTH):
            run_cases.read_manifest(manifest, role="train", expected_epoch=NEW)
        # ... and a v1.2.9 manifest is refused under gym-1.2.4.
        current = self.build("current")
        with self.assertRaisesRegex(EpochMismatchError, REVERSED):
            run_cases.load_shard(current, self.shard(current), role="train", expected_epoch=OLD)
        # The RS-256 (rs-eval) manifest is checked alike.
        chunks = run_cases_tests.RsPanelTests.rs_chunks(None, self.root / "rs-chunks",
                                                        lambda index: [{"kind": "elite", "act": 1}])
        run_cases.build_rs_panel(chunks, out=self.root / "rs")
        rs = self.root / "rs" / "manifest.json"
        self.assertEqual(json.loads(rs.read_text())["rules_epoch"], NEW)
        self.assertTrue(run_cases.load_shard(rs, self.shard(rs), role="rs-eval", expected_epoch=NEW))
        with self.assertRaisesRegex(EpochMismatchError, REVERSED):
            run_cases.load_shard(rs, self.shard(rs), role="rs-eval", expected_epoch=OLD)

    def test_legacy_manifest_loads_under_its_own_epoch(self):
        """Historical artifacts stay loadable under their own epoch: a gym-1.2.4 manifest with v9 records."""
        manifest = self.build("legacy", rules_id=RULES_V9)

        def legacy(data):
            del data["rules_epoch"], data["gym_revision"]
            data["identity"]["gym_revision"] = V128
            for source in data["sources"]:
                del source["gym_revision"]

        self.edit(manifest, legacy)
        cases = run_cases.load_shard(manifest, self.shard(manifest), role="train", expected_epoch=OLD)
        self.assertTrue(cases)
        self.assertEqual({run_cases.record_rules_id(case.record) for case in cases}, {RULES_V9})

    def test_mixed_revisions_refused_at_build(self):
        """Source admission checks each chunk's rules epoch before its exact revision, through the normal builder."""
        new = write_chunk(self.root, "new", first=0, count=4)
        old = write_chunk(self.root, "old", first=4, count=4, gym=V128, rules_id=RULES_V9)
        for chunks in ([new, old], [old]):
            with self.subTest(chunks=len(chunks)), self.assertRaises(run_cases.RunCasesEpochError) as caught:
                run_cases.build_train_shards(chunks, cycle=1, out=self.root / "out")
            self.assertIsInstance(caught.exception, EpochMismatchError)
            self.assertRegex(str(caught.exception), f"recorded on Gym {V128}.*{BOTH}")
        # A chunk whose provenance records another epoch than its revision's is refused too.
        relabelled = write_chunk(self.root, "relabelled", first=8, count=4)
        path = relabelled / "summary.json"
        summary = json.loads(path.read_text())
        summary["provenance"]["rules_epoch"] = OLD
        path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(run_cases.RunCasesEpochError, f"provenance.rules_epoch.*{BOTH}"):
            run_cases.build_train_shards([relabelled], cycle=1, out=self.root / "out")
        # Within one epoch, two admitted revisions still never share a manifest (the same-revision check).
        a = write_chunk(self.root, "v128", first=12, count=4, gym=V128, rules_id=RULES_V9)
        b = write_chunk(self.root, "v125", first=16, count=4, gym=V125, rules_id=RULES_V9)
        with patch.object(run_cases, "PINNED_CONTRACT", GYM_V1_2_8_CONTRACT), \
                patch.object(run_cases, "RECIPE_GYM_REVISIONS", (V128, V125)), \
                self.assertRaisesRegex(run_cases.RunCasesError, "differs .* in gym_revision"):
            run_cases.build_train_shards([a, b], cycle=1, out=self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_source_on_another_revision_refused_at_load(self):
        """A manifest that claims gym-1.2.9 but lists a source chunk summary recorded on v1.2.8."""
        manifest = self.build()
        self.edit(manifest, lambda data: data["sources"][0].update(gym_revision=V128))
        with self.assertRaisesRegex(EpochMismatchError, BOTH):
            run_cases.load_shard(manifest, self.shard(manifest), role="train", expected_epoch=NEW)
        for field, value in (("gym_revision", V128), ("gym_revision", "0" * 40)):
            current = self.build(f"top-{value[:4]}")
            self.edit(current, lambda data: data.update({field: value}))
            with self.subTest(field=field, value=value[:7]), self.assertRaises(ValueError):
                run_cases.load_shard(current, self.shard(current), role="train", expected_epoch=NEW)
        identity = self.build("identity")
        self.edit(identity, lambda data: data["identity"].update(gym_revision=V128))
        with self.assertRaises(ValueError):
            run_cases.load_shard(identity, self.shard(identity), role="train", expected_epoch=NEW)

    def test_old_record_under_new_manifest(self):
        """A v1.2.9 manifest whose metadata and hashes are valid but whose records carry the v9 rules_id."""
        manifest = self.build(rules_id=RULES_V9)
        data = json.loads(manifest.read_text())
        self.assertEqual((data["rules_epoch"], data["gym_revision"]), (NEW, V129))
        block = data["shards"][0]
        with self.assertRaises(EpochMismatchError) as caught:
            run_cases.load_shard(manifest, block["name"], role="train", expected_epoch=NEW)
        message = str(caught.exception)
        self.assertRegex(message, BOTH)
        self.assertIn("s3-c1/run-", message)  # the case
        self.assertTrue(any(digest in message for digest in block["records"]), message)  # the record SHA
        self.assertNotIn(PRIVATE, message)
        self.assertNotIn("seed", message)
        # record_rules_id reads only the top-level rules_id; malformed records are refused without content.
        record = next((self.root / "out" / "shards" / block["name"] / "records").iterdir()).read_bytes()
        self.assertEqual(run_cases.record_rules_id(record), RULES_V9)
        for bad in (b"not json " + PRIVATE.encode(), json.dumps({"seed": int(PRIVATE)}).encode(),
                    json.dumps({"rules_id": 4, "seed": int(PRIVATE)}).encode(), b"[1]"):
            with self.subTest(bad=bad[:12]), self.assertRaises(run_cases.RunCasesError) as refused:
                run_cases.record_rules_id(bad)
            self.assertNotIn(PRIVATE, str(refused.exception))


class ArchivedArtifactTests(unittest.TestCase):
    """Each archived gym-1.2.4 artifact kind is refused under the gym-1.2.9 config, naming both epochs."""

    def label_chunk(self, root: Path, first: int, revision: str, epoch: str | None) -> Path:
        """A dataset-v1 label chunk recorded on ``revision``, its provenance in rules epoch ``epoch``."""
        chunk = revisions_tests.write_chunk(root / f"label-{first}", first, 1, revisions_tests.observation(revision))
        path = chunk / "chunk-manifest.json"
        manifest = json.loads(path.read_text())
        manifest["provenance"] = {"gym_revision": revision, **({} if epoch is None else {"rules_epoch": epoch})}
        path.write_text(json.dumps(manifest))
        return chunk

    @staticmethod
    def dataset(root: Path, name: str, chunks) -> Path:
        path = root / f"{name}.json"
        path.write_text(json.dumps(build_dataset_manifest(chunks, relative_to=root)))
        return path

    def test_label_chunks_checked_at_dataset_admission(self):
        """The trainer admits each label chunk only from its config's rules epoch, from the chunk-manifest snapshot
        that discovers its shards, before the observation and revision-policy checks."""
        with scratch() as directory:
            root = Path(directory)
            archived = self.label_chunk(root, 1000, V125, OLD)  # recorded on v1.2.5 in gym-1.2.4
            current = self.label_chunk(root, 10000, V129, NEW)
            relabelled = self.label_chunk(root, 20000, V125, NEW)  # an epoch its revision contradicts
            unrecorded = self.label_chunk(root, 30000, V129, None)
            refusals = (
                ("archived", [archived], (V129,), BOTH),  # not "not an accepted Gym revision"
                ("mixed", [current, archived], None, BOTH),  # not "different observation schemas"
                ("relabelled", [relabelled], (V129,), f"observation's Gym revision.*{BOTH}"),
                ("unrecorded", [unrecorded], (V129,), "unrecorded"),
            )
            for name, chunks, accepted, pattern in refusals:
                with self.subTest(dataset=name), self.assertRaisesRegex(EpochMismatchError, pattern):
                    open_dataset(self.dataset(root, name, chunks), accepted_gym_revisions=accepted,
                                 expected_epoch=NEW)
            self.assertEqual([ref.index for ref in open_dataset(self.dataset(root, "current", [current]),
                                                                accepted_gym_revisions=(V129,),
                                                                expected_epoch=NEW).train], [10000])
            # Historical chunks stay loadable under their own epoch.
            self.assertEqual([ref.index for ref in open_dataset(self.dataset(root, "historical", [archived]),
                                                                accepted_gym_revisions=(V125,),
                                                                expected_epoch=OLD).train], [1000])

            # Through the trainer entry: the epoch is checked before the schema loads.
            config = SimpleNamespace(device="cpu", environment_revision=V129, accepted_gym_revisions=(V129,))

            class Admitted(Exception):
                pass

            for name, pattern in (("archived", BOTH), ("current", None)):
                argv = ["--config", str(root / "s.toml"), "--dataset", str(root / f"{name}.json"),
                        "--output", str(root / "out")]
                with self.subTest(entry=name), \
                        patch("spire_learn.neural.config.load_distill_config", return_value=config), \
                        patch("spire_learn.neural.device.plan_runtime_device"), \
                        patch("spire_learn.neural.device.require_runtime_execution_gate"), \
                        patch.object(distill_train, "_check_output"), \
                        patch.object(distill_train, "raise_open_file_limit"), \
                        patch.object(distill_train, "load_schema", side_effect=Admitted):
                    if pattern is None:
                        with self.assertRaises(Admitted):
                            distill_train.main(argv)
                    else:
                        with self.assertRaisesRegex(EpochMismatchError, pattern):
                            distill_train.main(argv)

    def test_archived_artifacts_refused(self):
        with scratch() as directory:
            root = Path(directory)
            # A train-role run-cases manifest from gym-1.2.4.
            source = write_chunk(root, "s3-source", first=0, count=4)
            run_cases.build_train_shards([source], cycle=1, out=root / "s3")
            manifest = root / "s3" / "manifest.json"
            data = json.loads(manifest.read_text())
            del data["rules_epoch"], data["gym_revision"]
            data["identity"]["gym_revision"] = V128
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(EpochMismatchError, BOTH):
                label.load_run_cases(manifest, data["shards"][0]["index"], 1, expected_epoch=NEW)
            with self.assertRaisesRegex(EpochMismatchError, BOTH):
                label.run_cases_expectation(manifest, data["shards"][0]["index"], 1, expected_epoch=NEW)

        # A PPO checkpoint of the gym-1.2.4 series.
        for mode in pins.MODES:
            old = load_neural_config(ROOT / "configs/neural/gym-1.2.4" / f"{mode}.toml").accepted_identities[0]
            new = load_neural_config(ROOT / "configs/neural/gym-1.2.9" / f"{mode}.toml").accepted_identities[0]
            with self.subTest(mode=mode), self.assertRaisesRegex(CheckpointCompatibilityError, BOTH):
                validate_checkpoint_metadata(_metadata(identity=old), new, purpose="evaluate")

        # A teachers-value.json value-blend teacher: its student is S1, the gym-1.2.4 source checkpoint.
        teachers = json.loads((ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-value.json").read_text())
        blends = [spec for spec in teachers["teachers"].values() if spec.get("kind") == "value-blend"]
        self.assertTrue(blends)
        self.assertEqual({spec["checkpoint_sha256"] for spec in blends}, {run_cases.S1_CHECKPOINT_SHA256})

    def value_student(self, root: Path, mapping: str) -> tuple[Path, str, str]:
        """A finished distillation output (S1's shape) whose checkpoint records the ``mapping`` raw-mode mapping
        and is otherwise a valid preflight: the template identity, a real archive and its payload hashes."""
        identity, _ = full.student_model()
        student = root / f"student-{mapping.rsplit('+', 1)[-1]}"
        checkpoint = student / "checkpoint-best"
        checkpoint.mkdir(parents=True)
        with zipfile.ZipFile(checkpoint / "model.pt", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("model/data.bin", b"named state")
        payload = (checkpoint / "model.pt").read_bytes()
        metadata = _metadata(identity=dataclasses.replace(
            identity, accepted_raw_mode_mappings={"standard-standalone": mapping}))
        metadata["run_metadata"]["mode"] = "standard-standalone"
        metadata["payload_inventory"]["model.pt"] = {"size_bytes": len(payload),
                                                     "sha256": hashlib.sha256(payload).hexdigest()}
        (checkpoint / "metadata.json").write_text(json.dumps(metadata))
        summary = json.dumps({
            "schema": "spire-learn-distill-train-summary-v1", "status": "complete",
            "identity": {**{key: getattr(identity, key) for key in ("model_id", "features_id", "action_id",
                                                                    "objective_id")},
                         "config_hashes": dict(identity.config_hashes)},
            "chosen": {"step": 300, "checkpoint": "/elsewhere/checkpoint-best", "tied_steps": []},
            "final": {"step": 400, "checkpoint": "/elsewhere/checkpoint-final"},
            "run_metadata": {"standard_view_fingerprint": teacher_tests.S1_FINGERPRINT}}).encode()
        (student / "summary.json").write_bytes(summary)
        return student, label.checkpoint_sha256(checkpoint)["sha256"], hashlib.sha256(summary).hexdigest()

    def test_archived_value_teacher_refused_by_its_loader(self):
        """The real value-teacher load (``_teacher`` -> ``value_fn_for`` -> ``load_value_fn`` -> student resolution
        -> ``CheckpointPlayer`` -> ``load_checkpoint``'s preflight) refuses a gym-1.2.4 student under gym-1.2.9,
        naming both epochs: student resolution refuses it first (Task 3: gym-1.2.9 loads only the pinned Ruling-1
        import), and the preflight's verified reader refuses its checkpoint on its own. A gym-1.2.9 relabel is refused
        the same way; the receipted import of the same student, once pinned, passes and reaches ``torch.load``.
        Only the Gym (contract, descriptor) and torch are stubbed."""
        source = ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-value.json"
        teachers = json.loads(source.read_text())
        identity, _ = full.student_model()
        mappings = {epoch: contract.raw_mode_mappings_for_view(COMPACT)["standard-standalone"]
                    for epoch, contract in ((OLD, GYM_V1_2_8_CONTRACT), (NEW, PINNED_CONTRACT))}
        self.assertEqual(dict(identity.accepted_raw_mode_mappings)["standard-standalone"], mappings[NEW])

        class TorchLoaded(Exception):
            pass

        fake_torch = SimpleNamespace(get_num_threads=lambda: 1, get_num_interop_threads=lambda: 1,
                                     load=_fail_with(TorchLoaded))
        with tempfile.TemporaryDirectory() as directory:
            # DISTILL-10X M2: a gym-1.2.9 student or checkpoint is read only under the repository root, through the
            # verified reader, before any identity check: the directory stands in for the root.
            root = Path(directory).resolve()
            self.enterContext(patch.object(epoch_import, "_TEST_ROOT", root))
            old, _, _ = self.value_student(root, mappings[OLD])
            with self.assertRaisesRegex(EpochMismatchError, f"not a pinned Ruling-1 import.*{NEW}.*from {OLD}"):
                preflight_checkpoint(old / "checkpoint-best", identity, purpose="evaluate")
            ruled = import_tests.ruled_for("s1", old)
            with patch.object(epoch_import, "RULED_IMPORTS", ruled):
                receipt = epoch_import.import_student("s1", old, root / "imported", PINNED_CONTRACT)
            pin = import_tests.pin_of(receipt)
            imported = (root / "imported", receipt.document["target_checkpoint_sha256"],
                        receipt.document["target_summary_sha256"])
            for case, (student, checkpoint_sha, summary_sha), expected in (
                    (OLD, self.value_student(root / "again", mappings[OLD]), EpochMismatchError),
                    (f"{NEW} relabel", self.value_student(root, mappings[NEW]), EpochMismatchError),
                    (f"{NEW} import", imported, TorchLoaded)):
                spec = {**teachers["teachers"]["value-s1-l100"], "student": str(student),
                        "checkpoint_sha256": checkpoint_sha, "training_summary_sha256": summary_sha}
                path = root / f"teachers-{case.replace(' ', '-')}.json"
                path.write_text(json.dumps({"teachers": {"value-s1-l100": spec}}))
                teacher, _, _ = search_entry._teacher(path, "value-s1-l100", None, allow_uncalibrated=True)
                with self.subTest(case=case), \
                        patch.dict(search_entry._VALUE_FNS, clear=True), \
                        patch.object(epoch_import, "RULED_IMPORTS", ruled), \
                        patch.object(epoch_import, "PINNED_IMPORTS", {"s1": pin}), \
                        patch.object(search_entry.search_view, "_native_contract", return_value=PINNED_CONTRACT), \
                        patch.object(search_entry, "_live_compact_descriptor",
                                     return_value=json.loads(teacher_tests.COMPACT_FIXTURE.read_text())), \
                        patch.dict(sys.modules, {"torch": fake_torch}):
                    if expected is TorchLoaded:
                        with self.assertRaises(TorchLoaded):
                            search_entry.value_fn_for(teacher)
                    else:
                        with self.assertRaisesRegex(EpochMismatchError,
                                                    f"not a pinned Ruling-1 import.*{NEW}.*from {OLD}"):
                            search_entry.value_fn_for(teacher)

    def test_checkpoint_message_names_epochs(self):
        for mode in pins.MODES:
            old = load_neural_config(ROOT / "configs/neural/gym-1.2.8" / f"{mode}.toml").accepted_identities[0]
            new = load_neural_config(ROOT / "configs/neural/gym-1.2.9" / f"{mode}.toml").accepted_identities[0]
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(CheckpointCompatibilityError,
                                            f"raw-mode mapping.*saved rules epoch {OLD}.*expected {NEW}"):
                    validate_checkpoint_metadata(_metadata(identity=old), new, purpose="evaluate")
                with self.assertRaisesRegex(CheckpointCompatibilityError,
                                            f"saved rules epoch {NEW}.*expected {OLD}"):
                    validate_checkpoint_metadata(_metadata(identity=new), old, purpose="evaluate")
                # Same epoch: loads as before.
                validate_checkpoint_metadata(_metadata(identity=new), new, purpose="evaluate")


class LiveManifestEpochTests(unittest.TestCase):
    """The live consumers (the labeller and both RS-256 evaluators) check the run-cases manifest header against the
    live contract's rules epoch first; the exact-build replay check (``check_gym``) follows on the same bytes, and
    only then do shards load."""

    def setUp(self):
        directory = scratch()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    @staticmethod
    def legacy(manifest: Path) -> Path:
        """Rewrite ``manifest`` as a gym-1.2.4 one: no recorded epoch, a v1.2.8 identity."""
        data = json.loads(manifest.read_text())
        del data["rules_epoch"], data["gym_revision"]
        data["identity"]["gym_revision"] = V128
        for source in data["sources"]:
            source.pop("gym_revision", None)
        manifest.write_text(json.dumps(data))
        return manifest

    def train_manifest(self, name: str) -> Path:
        chunk = write_chunk(self.root, f"chunk-{name}", first=0, count=4)
        run_cases.build_train_shards([chunk], cycle=1, out=self.root / name)
        return self.root / name / "manifest.json"

    def rs_manifest(self, name: str) -> Path:
        chunks = run_cases_tests.RsPanelTests.rs_chunks(None, self.root / f"rs-chunks-{name}",
                                                        lambda index: [{"kind": "elite", "act": 1}])
        run_cases.build_rs_panel(chunks, out=self.root / name)
        return self.root / name / "manifest.json"

    def evaluators(self, manifest: Path, deps: dict):
        """Each live consumer of ``manifest``, as a thunk, with ``deps`` (``live_contract``, ``check_gym``)."""
        def student_eval():
            recipe_eval.run_eval(manifest, self.root / "student", self.root / "never-student", dependencies=deps)

        def teacher_eval():
            recipe_eval.run_teacher_eval(manifest, self.root / "never-teacher", teacher="current-v2",
                                         teachers=labelling_tests.TEACHERS, seed=1, allow_uncalibrated=True,
                                         dependencies=deps)
        return {"run_eval": student_eval, "run_teacher_eval": teacher_eval}

    def label(self, manifest: Path, contract, check_gym):
        index = json.loads(manifest.read_text())["shards"][0]["index"]
        with labelling_tests.labelling(), patch.object(label, "_live_contract", return_value=contract), \
                patch.object(label, "_check_gym", side_effect=check_gym):
            label.run_chunk(labelling_tests.chunk_args(manifest, None, (index, 1)), self.root / "never-label")

    def test_header_checked_against_the_live_epoch_first(self):
        current_rs, legacy_rs = self.rs_manifest("rs"), self.legacy(self.rs_manifest("rs-legacy"))
        current_train, legacy_train = self.train_manifest("train"), self.legacy(self.train_manifest("train-legacy"))
        # A v1.2.9 manifest on a v1.2.8 runtime, and a gym-1.2.4 manifest on the pinned one: the epoch refusal
        # names both epochs, before the exact-build check or any shard load.
        cases = ((current_rs, current_train, GYM_V1_2_8_CONTRACT, REVERSED),
                 (legacy_rs, legacy_train, PINNED_CONTRACT, BOTH))
        with patch.object(run_cases, "load_shard", side_effect=_fail("load_shard")):
            for rs, train, contract, pattern in cases:
                deps = {"live_contract": lambda contract=contract: contract, "check_gym": _fail("check_gym")}
                for name, thunk in self.evaluators(rs, deps).items():
                    with self.subTest(consumer=name, live=contract.rules_epoch), \
                            self.assertRaisesRegex(EpochMismatchError, f"manifest.*{pattern}"):
                        thunk()
                with self.subTest(consumer="label", live=contract.rules_epoch), \
                        self.assertRaisesRegex(EpochMismatchError, f"manifest.*{pattern}"):
                    self.label(train, contract, _fail("check_gym"))

            # Same epoch: the exact-build check runs next (here it refuses), still before any shard loads.
            class ExactBuild(Exception):
                pass

            deps = {"live_contract": lambda: PINNED_CONTRACT, "check_gym": _fail_with(ExactBuild)}
            for name, thunk in self.evaluators(current_rs, deps).items():
                with self.subTest(consumer=name, live=NEW), self.assertRaises(ExactBuild):
                    thunk()
            with self.subTest(consumer="label", live=NEW), self.assertRaises(ExactBuild):
                self.label(current_train, PINNED_CONTRACT, _fail_with(ExactBuild))
        for name in ("never-student", "never-teacher", "never-label"):
            self.assertFalse((self.root / name).exists())


class ComparisonArmTests(gate_tests.GateTestCase):
    """``run_gates pair`` reads each arm's Gym revision, rules epoch and learner revision before joining seeds."""

    _modes = pins.PinnedPairGateTests._modes
    pair_arm = gate_tests.PairGateTest.pair_arm
    stage2_arm = gate_tests.PairGateTest.stage2_arm
    s3_arm = gate_tests.S3GateTest.s3_arm

    def run_gate(self, gate, a, b, pins_, name):
        out = self.root / f"{name}.json"
        code, err = self.run_cli("pair", "--gate", gate, "--a", *a, "--b", *b, *pins_, "--out", str(out))
        if code:
            self.assertFalse(out.exists())
        return code, err

    def test_comparison_arms_checked(self):
        old = {"gym_revision": V128, "rules_epoch": OLD,
               "gym_build": {"revision": V128, "dirty": False, "profile": "release", "file_digest": "fd"}}
        for gate, (make, pins_) in self._modes().items():
            with self.subTest(gate=gate, case="pinned"):
                a, b = make("-ok", {})
                self.assertEqual(self.run_gate(gate, a, b, pins_, f"{gate}-ok")[0], 0)
            with self.subTest(gate=gate, case="v1.2.8 arm with a v1.2.9 arm"):
                a, _ = make("-old", old)
                _, b = make("-new", {})
                code, err = self.run_gate(gate, a, b, pins_, f"{gate}-old")
                self.assertEqual(code, 2, err)
                self.assertRegex(err, BOTH)
            with self.subTest(gate=gate, case="a gym-1.2.4 epoch on the pinned revision"):
                a, _ = make("-epoch", {"rules_epoch": OLD})
                _, b = make("-epoch-b", {})
                code, err = self.run_gate(gate, a, b, pins_, f"{gate}-epoch")
                self.assertEqual(code, 2, err)
                self.assertRegex(err, BOTH)
            with self.subTest(gate=gate, case="two learner revisions"):
                a, _ = make("-learner", {"learner": {"revision": "b" * 40, "dirty": False}})
                _, b = make("-learner-b", {})
                code, err = self.run_gate(gate, a, b, pins_, f"{gate}-learner")
                self.assertEqual(code, 2, err)
                self.assertIn("learner_revision", err)


if __name__ == "__main__":
    unittest.main()
