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
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.neural import distill_label_entry as label
from scripts.neural import distill_train_entry as distill_train
from scripts.neural import full_run_entry as full
from scripts.neural import run_policy_diagnostics_entry as diagnostics_entry
from scripts.neural import run_policy_pg_entry as pg_entry
from scripts.neural import run_policy_repair_entry as repair_entry
from spire_learn.neural import run_cases, run_policy, run_policy_pg, run_policy_repair, stage2_player
from spire_learn.neural.checkpoint import (
    CheckpointCompatibilityError, preflight_checkpoint, validate_checkpoint_metadata,
)
from spire_learn.neural.config import load_neural_config
from spire_learn.neural.gym_contracts import (
    GYM_V1_2_4_CONTRACT, GYM_V1_2_5_CONTRACT, GYM_V1_2_8_CONTRACT, GYM_V1_2_9_CONTRACT, LEGACY_RUN_POLICY_EPOCH,
    PINNED_CONTRACT, EpochMismatchError, epoch_of_revision, require_epoch,
)
from tests.unit import test_neural_gym_1_2_9 as pins
from tests.unit import test_run_gates as gate_tests
from tests.unit.test_neural_checkpoint import _metadata
from tests.unit import test_run_cases as run_cases_tests
from tests.unit.test_run_cases import scratch, write_chunk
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
        self.root = Path(directory.name)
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
            with self.assertRaisesRegex(EpochMismatchError, BOTH):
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
        with patch.object(repair_entry, "load_emerald_rows", side_effect=_fail("load_emerald_rows")), \
                patch.object(repair_entry, "repair_emerald", side_effect=_fail("repair_emerald")), \
                redirect_stderr(errors):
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
        # The hold refuses every gym-1.2.9 update; clear it so these inputs reach the mixed-epoch check.
        cases = {
            "imported parent, legacy s2-round0 reference": dict(parent_epoch=NEW, reference_epoch=None,
                                                                chunk_epochs=(NEW,)),
            "mixed chunks": dict(parent_epoch=NEW, reference_epoch=NEW, chunk_epochs=(OLD, NEW)),
            "gym-1.2.4 parent, gym-1.2.9 chunks": dict(parent_epoch=OLD, reference_epoch=OLD, chunk_epochs=(NEW,)),
        }
        for case, inputs in cases.items():
            with self.subTest(case), patch.object(pg_entry, "PG_HOLD_EPOCHS", frozenset()):
                for child in self.root.iterdir():
                    if child.is_dir():
                        shutil.rmtree(child)
                status, errors = self.run_pg(self.inputs(**inputs))
                self.assertEqual(status, 1)
                self.assertIn("EpochMismatchError", errors)
                self.assertTrue(f"{OLD}, not {NEW}" in errors or f"{NEW}, not {OLD}" in errors, errors)
                self.assertNotIn("held", errors)

    def test_pg_consistent_epoch_passes_the_epoch_checks(self):
        """With the hold cleared, inputs all from the pinned epoch get past every epoch check (to the rollout load)."""
        argv = self.inputs(parent_epoch=NEW, reference_epoch=NEW, chunk_epochs=(NEW, NEW))
        with patch.object(pg_entry, "PG_HOLD_EPOCHS", frozenset()):
            status, errors = self.run_pg(argv)
        self.assertEqual(status, 1)
        self.assertIn("load_rollout_rows was called", errors)
        self.assertNotIn("EpochMismatchError", errors)

    def test_pg_hold(self):
        self.assertEqual(pg_entry.PG_HOLD_EPOCHS, frozenset({NEW}))
        self.assertIn(PINNED_CONTRACT.rules_epoch, pg_entry.PG_HOLD_EPOCHS)
        argv = self.inputs(parent_epoch=NEW, reference_epoch=NEW, chunk_epochs=(NEW, NEW))
        with patch.object(pg_entry, "load_pg_config", side_effect=_fail("load_pg_config")):
            status, errors = self.run_pg(argv)
        self.assertEqual(status, 1)
        self.assertIn("PG updates are held in gym-1.2.9 until the training plan defines a reference", errors)
        self.assertNotIn("EpochMismatchError", errors)

    def test_rollout_rows_check_each_chunk(self):
        parent = "a" * 64
        old = write_rollout_chunk(self.root / "old", OLD, parent=parent, prefix="o")
        new = write_rollout_chunk(self.root / "new", NEW, parent=parent, prefix="n")
        unrecorded = write_rollout_chunk(self.root / "unrecorded", None, parent=parent, prefix="u")
        rows = run_policy_pg.load_rollout_rows([new], round=1, parent_sha256=parent, combat_checkpoint_sha256=COMBAT,
                                               expected_epoch=NEW)
        self.assertEqual(len(rows.rows), 1)
        with self.assertRaisesRegex(EpochMismatchError, BOTH):
            run_policy_pg.load_rollout_rows([new, old], round=1, parent_sha256=parent,
                                            combat_checkpoint_sha256=COMBAT, expected_epoch=NEW)
        with self.assertRaisesRegex(EpochMismatchError, "unrecorded"):
            run_policy_pg.load_rollout_rows([unrecorded], round=1, parent_sha256=parent,
                                            combat_checkpoint_sha256=COMBAT, expected_epoch=NEW)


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
        new = write_chunk(self.root, "new", first=0, count=4)
        old = write_chunk(self.root, "old", first=4, count=4, gym=V128, rules_id=RULES_V9)
        with self.assertRaisesRegex(run_cases.RunCasesError, "not recorded on the pinned Gym"):
            run_cases.build_train_shards([new, old], cycle=1, out=self.root / "out")
        # Even with both revisions admitted, sources at two revisions never share a manifest.
        with patch.object(run_cases, "RECIPE_GYM_REVISIONS", (V129, V128)), \
                self.assertRaisesRegex(run_cases.RunCasesError, "gym_revision"):
            run_cases.build_train_shards([new, old], cycle=1, out=self.root / "out")
        # And a source outside the pinned epoch is refused by its epoch, even if admitted by revision.
        with patch.object(run_cases, "RECIPE_GYM_REVISIONS", (V128,)), \
                self.assertRaisesRegex(EpochMismatchError, BOTH):
            run_cases.build_train_shards([old], cycle=1, out=self.root / "out")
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

    def test_archived_artifacts_refused(self):
        with scratch() as directory:
            root = Path(directory)
            # A dataset-v1 label chunk: recorded on v1.2.5 in gym-1.2.4.
            chunk = root / "label" / "chunk"
            chunk.mkdir(parents=True)
            (chunk / "chunk-manifest.json").write_text(json.dumps({
                "schema": "spire-learn-distill-label-chunk-v1",
                "observation": {"gym_revision": V125, "schema_fingerprint": COMPACT},
                "provenance": {"gym_revision": V125, "rules_epoch": OLD}}))
            config_epoch = distill_train.config_epoch(SimpleNamespace(environment_revision=V129))
            self.assertEqual(config_epoch, NEW)
            with self.assertRaisesRegex(EpochMismatchError, BOTH):
                distill_train.check_chunk_epochs([chunk], config_epoch)
            distill_train.check_chunk_epochs([chunk], OLD)  # loadable under its own epoch
            # A chunk whose recorded epoch disagrees with its own revision is refused under either.
            (chunk / "chunk-manifest.json").write_text(json.dumps({
                "observation": {"gym_revision": V125}, "provenance": {"gym_revision": V125, "rules_epoch": NEW}}))
            with self.assertRaises(EpochMismatchError):
                distill_train.check_chunk_epochs([chunk], NEW)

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
        identity, _ = full.student_model()
        s1 = dataclasses.replace(identity, accepted_raw_mode_mappings={
            "standard-standalone": GYM_V1_2_8_CONTRACT.raw_mode_mappings_for_view(COMPACT)["standard-standalone"]})
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint-best"
            checkpoint.mkdir()
            (checkpoint / "metadata.json").write_text(json.dumps(_metadata(identity=s1)))
            with patch("builtins.__import__", side_effect=_refuse_torch), \
                    self.assertRaisesRegex(CheckpointCompatibilityError, BOTH):
                preflight_checkpoint(checkpoint, identity, purpose="evaluate")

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
