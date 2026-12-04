"""Offline contract and profile checks for Spire Gym 1.2.8, a fourth drop-in in the gym-1.2.4 rules epoch."""

from contextlib import redirect_stdout
import dataclasses
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.neural import boss_winnability as bw
from scripts.neural import teacher_audit as audit
from spire_learn.neural import recipes, search_view
from spire_learn.neural import standard_stream as ss
from spire_learn.neural.scenario_support import canonical_bytes
from spire_learn.neural.checkpoint import validate_checkpoint_metadata
from spire_learn.neural.config import ACCEPTED_RUNTIME_GYM_REVISIONS, load_neural_config
from spire_learn.neural.gym_contracts import (
    GYM_V1_2_0_CONTRACT, GYM_V1_2_4_CONTRACT, GYM_V1_2_5_CONTRACT, GYM_V1_2_6_CONTRACT, GYM_V1_2_7_CONTRACT,
    GYM_V1_2_8_CONTRACT,
    accepts_recorded_revision, contract_for_revision, contract_for_run_states, same_rules_epoch,
)
from spire_learn.neural.worker_faults import fault_class_text, fault_from
from tests.unit.test_neural_checkpoint import _metadata
from tests.unit.test_neural_gym_1_1_1 import _refuse_torch
from tests.unit.test_neural_gym_1_2_5 import GYM_1_2_6 as REVISION_1_2_6, REVISION as REVISION_1_2_5, _table_recipe, run_entry
from tests.unit.test_neural_standard_stream import GYM_1_2_0, GYM_1_2_4, recipe_document, write_table
from tests.unit.test_teacher_audit import Fixture, run_main


ROOT = Path(__file__).resolve().parents[2]
REVISION_1_2_7 = GYM_V1_2_7_CONTRACT.source_revision
REVISION = "6062571f6023f14ba64276776e4a65f5967a0189"
SOURCE_DIGEST = "41ff234f1d0ead8bdf14a110acd0aa175b5d8ae7a0622d6e0d5dacb91c6a840a"
FILE_DIGEST = "932fb8cb9076243bb4ba8f9b76cd50a4d82b0d3deb9a85b0734aca86c344e879"
WHEEL_SHA256 = "fbe778e572c30b14884c1d1fb67d4a1ef8232339eecdf36c7ccd3ec3eaabdb0f"
NATIVE_SHA256 = "02772ef9c12a128621953bdec023fa290908778be29f8658223d8d24fd580501"
# SHA-256 of the packet's DELIVERY.md, as for every runtime profile since 8726d467.
DELIVERY_SHA256 = "6871a7a0ea8269147b45a33f0f2ee610a19ce66acc3fe1b841bc0c469c423b5b"
COMPACT = "49cd162afb9710bc6a27ed78eb6ef6dd84af83ae20317e0fffb106b5963ec3e8"
MODES = ("standalone", "run", "standard-standalone", "standard-run")
PROFILE_DIR = ROOT / "configs/neural/gym-1.2.8"
BUILD = {"dirty": False, "extension": "spire-python", "features": ["spire-python/extension"],
         "file_digest": FILE_DIGEST, "profile": "release", "revision": REVISION, "rust_version": "1.99.0",
         "source_digest": SOURCE_DIGEST}
HIDDEN_WORLD_INVALID = "a redrawn hidden-move world is not a valid combat state"


def _drop_in_recipe(folder: Path, revision: str):
    """A synthetic gym-1.2.4 table re-recorded under a drop-in ``revision`` (the entry-resource pin is shared)."""
    folder.mkdir()
    table, _ = write_table(folder, revision=GYM_1_2_4)
    document = json.loads(table.read_bytes())
    document["gym_revision"] = revision
    data = canonical_bytes(document)
    table.write_bytes(data)
    (folder / "recipe.json").write_text(json.dumps(recipe_document(hashlib.sha256(data).hexdigest())))
    return ss.load_standard_recipe(folder / "recipe.json")


class GymV128Tests(unittest.TestCase):
    def test_v1_2_8_contract_identities(self):
        contract = GYM_V1_2_8_CONTRACT
        self.assertIs(contract_for_revision(REVISION), contract)
        self.assertIn(REVISION, ACCEPTED_RUNTIME_GYM_REVISIONS)
        for older in (GYM_1_2_4, REVISION_1_2_5, REVISION_1_2_6, REVISION_1_2_7):
            self.assertIn(older, ACCEPTED_RUNTIME_GYM_REVISIONS)
        self.assertEqual((contract.source_revision, contract.runtime_revisions), (REVISION, (REVISION,)))
        self.assertEqual(contract.build.revision, REVISION)
        self.assertEqual(contract.build.source_digest, SOURCE_DIGEST)
        self.assertEqual(contract.build.file_digest, FILE_DIGEST)
        self.assertEqual((contract.build.profile, contract.build.features), ("release", ("spire-python/extension",)))
        self.assertEqual(contract_for_run_states(REVISION, "spire-learn-run-states-v1"), contract)
        self.assertEqual(len(contract.standard_stream_smoke_tests), 3)
        self.assertIn("test_standard_stream_smoke_gym_1_2_8", contract.standard_stream_smoke_tests[0])
        profile = json.loads((PROFILE_DIR / "runtime.json").read_text())
        old = json.loads((ROOT / "configs/neural/gym-1.2.7/runtime.json").read_text())
        self.assertEqual(set(profile), set(old))
        self.assertEqual(profile["gym_revision"], REVISION)
        self.assertEqual(profile["native_sha256"], NATIVE_SHA256)
        self.assertEqual(profile["wheel_sha256"], WHEEL_SHA256)
        self.assertEqual(profile["wheel_path"], "artifacts/development/neural-combat/gym-1.2.8/inputs/"
                                                "spire_lab-1.2.8-cp312-cp312-manylinux_2_34_x86_64.whl")
        self.assertEqual(profile["package_overlay"], "artifacts/development/neural-combat/gym-1.2.8/site")
        self.assertEqual(profile["delivery_manifest_sha256"], DELIVERY_SHA256)
        self.assertEqual(profile["build_identity"], BUILD)
        changed = {"gym_revision", "native_sha256", "wheel_sha256", "wheel_path", "package_overlay",
                   "delivery_manifest_sha256", "build_identity"}
        for key in set(old) - changed:
            self.assertEqual(profile[key], old[key], key)

    def test_v1_2_8_shares_epoch_and_fingerprints_with_v1_2_7(self):
        new = GYM_V1_2_8_CONTRACT
        for old in (GYM_V1_2_7_CONTRACT, GYM_V1_2_6_CONTRACT, GYM_V1_2_5_CONTRACT, GYM_V1_2_4_CONTRACT):
            self.assertEqual(new.rules_epoch, "gym-1.2.4")
            for field in dataclasses.fields(new):
                if field.name not in ("source_revision", "runtime_revisions", "build", "standard_stream_smoke_tests",
                                      "tiered_playouts"):
                    self.assertEqual(getattr(new, field.name), getattr(old, field.name), field.name)
            self.assertEqual(dict(new.raw_mode_mappings), dict(old.raw_mode_mappings))
            self.assertEqual(dict(new.raw_mode_mappings_for_view(COMPACT)),
                             dict(old.raw_mode_mappings_for_view(COMPACT)))
            self.assertNotEqual(new.build, old.build)
        self.assertEqual((new.standard_rules_id, new.m10_rules_id),
                         ("spire-gym-native-standard-rules-v9", "spire-gym-native-m10-rules-v6"))
        self.assertTrue(new.tiered_playouts)

    def test_same_rules_epoch_across_all_five_releases(self):
        v120, v124 = GYM_V1_2_0_CONTRACT.source_revision, GYM_V1_2_4_CONTRACT.source_revision
        family = (v124, REVISION_1_2_5, REVISION_1_2_6, REVISION_1_2_7, REVISION)
        for a in family:
            for b in family:
                self.assertTrue(same_rules_epoch(a, b), (a, b))
                self.assertTrue(accepts_recorded_revision(a, b), (a, b))
        for other in (v120, "d" * 40, None):
            for member in family:
                self.assertFalse(same_rules_epoch(member, other), (member, other))
                self.assertFalse(same_rules_epoch(other, member), (other, member))
                self.assertFalse(accepts_recorded_revision(member, other), (member, other))

    def test_older_tables_and_recipes_accepted_on_v1_2_8(self):
        with tempfile.TemporaryDirectory() as tmp:
            tables = {rev: _drop_in_recipe(Path(tmp) / rev[:7], rev) for rev in (GYM_1_2_4, REVISION_1_2_5, REVISION_1_2_6, REVISION_1_2_7, REVISION)}
            table_120 = _table_recipe(Path(tmp) / "120", GYM_1_2_0)
        for recipe in tables.values():
            for config in (GYM_1_2_4, REVISION_1_2_5, REVISION_1_2_6, REVISION_1_2_7, REVISION):
                recipes.require_recipe_revision(recipe, config)
                with patch.object(recipes, "_VALIDATOR", type("V", (), {"live_gym_revision": config})()):
                    self.assertIsNotNone(recipes.gym_validator("test", recipe))
        with self.assertRaisesRegex(ValueError, "run-states table is for Gym"):
            recipes.require_recipe_revision(table_120, REVISION)

    def test_gym_1_2_8_profiles_load(self):
        for name in (*MODES, "standard-stream"):
            config = load_neural_config(PROFILE_DIR / f"{name}.toml")
            old = load_neural_config(ROOT / "configs/neural/gym-1.2.7" / f"{name}.toml")
            self.assertEqual(config.environment_revision, REVISION)
            self.assertEqual(config.accepted_identities, old.accepted_identities, name)
            self.assertIn("gym-1.2.8", str(config.output_root))
            text = (PROFILE_DIR / f"{name}.toml").read_text()
            self.assertEqual(text, (ROOT / "configs/neural/gym-1.2.7" / f"{name}.toml").read_text().replace(
                REVISION_1_2_7, REVISION).replace("runs/gym-1.2.7/", "runs/gym-1.2.8/"), name)

    def test_older_profiles_are_still_valid(self):
        for name, revision, contract in (("gym-1.2.5", REVISION_1_2_5, GYM_V1_2_5_CONTRACT),
                                         ("gym-1.2.6", REVISION_1_2_6, GYM_V1_2_6_CONTRACT),
                                         ("gym-1.2.7", REVISION_1_2_7, GYM_V1_2_7_CONTRACT)):
            profile = json.loads((ROOT / "configs/neural" / name / "runtime.json").read_text())
            self.assertEqual(profile["gym_revision"], revision)
            self.assertIs(contract_for_revision(revision), contract)
            self.assertEqual(load_neural_config(ROOT / "configs/neural" / name / "run.toml").environment_revision,
                             revision)

    def test_checkpoints_cross_v1_2_4_to_v1_2_8(self):
        names = ("gym-1.2.4", "gym-1.2.5", "gym-1.2.6", "gym-1.2.7", "gym-1.2.8")
        for mode in MODES:
            identities = {name: load_neural_config(ROOT / "configs/neural" / name / f"{mode}.toml")
                          .accepted_identities[0] for name in (*names, "gym-1.2.0")}
            with patch("builtins.__import__", side_effect=_refuse_torch):
                for saved in names:
                    for expected in names:
                        with self.subTest(mode=mode, saved=saved, expected=expected):
                            validate_checkpoint_metadata(
                                _metadata(identity=identities[saved]), identities[expected], purpose="evaluate")
                for saved, expected in (("gym-1.2.0", "gym-1.2.8"), ("gym-1.2.8", "gym-1.2.0")):
                    with self.subTest(mode=mode, saved=saved), self.assertRaisesRegex(ValueError, "raw-mode mapping"):
                        validate_checkpoint_metadata(
                            _metadata(identity=identities[saved]), identities[expected], purpose="evaluate")

    def test_other_epochs_still_refused(self):
        v120 = GYM_V1_2_0_CONTRACT.source_revision
        for recipe_revision, live in ((v120, REVISION), (GYM_1_2_4, v120)):
            with self.subTest(recipe=recipe_revision, live=live), tempfile.TemporaryDirectory() as tmp, \
                    self.assertRaisesRegex(ValueError, "Gym revision"):
                run_entry(tmp, recipe_revision=recipe_revision, build={**BUILD, "revision": live})
        bw._check_live_revision(GYM_1_2_4, build_info=lambda: {"revision": REVISION})
        bw._check_live_revision(REVISION_1_2_5, build_info=lambda: {"revision": REVISION})
        bw._check_live_revision(REVISION_1_2_6, build_info=lambda: {"revision": REVISION})
        bw._check_live_revision(REVISION_1_2_7, build_info=lambda: {"revision": REVISION})
        bw._check_live_revision(REVISION, build_info=lambda: {"revision": GYM_1_2_4})
        for table, live in ((v120, REVISION), (REVISION, v120)):
            with self.assertRaisesRegex(ValueError, "run-states table"):
                bw._check_live_revision(table, build_info=lambda: {"revision": live})

    def test_entry_records_live_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            provenance = run_entry(tmp, recipe_revision=GYM_1_2_4, build=BUILD)["provenance"]
        self.assertEqual((provenance["gym_revision"], provenance["gym_build"]), (REVISION, BUILD))
        self.assertEqual(provenance["rules_epoch"], "gym-1.2.4")

    def test_audit_accepts_runs_from_all_five_releases(self):
        build = {**BUILD}
        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture(directory)
            revisions = {"current": GYM_1_2_4, "tree-1x": REVISION_1_2_5, "tree-3x": REVISION, "tree-10x": REVISION_1_2_6}
            for teacher in audit.TEACHERS:
                for (name, panel), path in fixture.runs.items():
                    if name == teacher:
                        revision = REVISION_1_2_7 if teacher == "current" and panel == "boss" else revisions[teacher]
                        summary = json.loads((path / "summary.json").read_text())
                        summary["provenance"]["gym_revision"] = revision
                        summary["provenance"]["gym_build"] = build if revision == REVISION else {
                            "revision": revision, "dirty": False}
                        (path / "summary.json").write_text(json.dumps(summary))
            printed = io.StringIO()
            with redirect_stdout(printed):
                run_main(fixture.root, fixture.argv())
            self.assertIn("Strength against budget, selection panel:", printed.getvalue())
            provenance = json.loads((fixture.root / "artifacts/report.json").read_text())["provenance"]
            self.assertEqual(provenance["rules_epoch"], "gym-1.2.4")
            self.assertEqual(provenance["runs"]["tree-3x:boss"]["gym_build"], build)

    def test_root_refusal_classes_are_unchanged_from_v1_2_7(self):
        classes = search_view.ROOT_REFUSAL_CLASSES
        self.assertIn(HIDDEN_WORLD_INVALID, classes)
        self.assertEqual(len(classes), 25)  # v1.2.8 adds none (belief.rs is unchanged from v1.2.7)
        self.assertTrue(all(len(text) < 80 and not text.startswith("state: ") for text in classes))

    def test_fault_class_text_is_additive(self):
        class Fault(RuntimeError):
            pass

        plain = Fault("search core fault (redacted)")
        self.assertEqual(fault_class_text(plain), "")  # Gym v1.2.5: no fault_class
        self.assertEqual(fault_from(plain, "search", {"fight": 1}).error_message, "search core fault (redacted)")
        classed = Fault("search core fault (redacted)")
        classed.fault_class = {"kind": "run_invariant", "checkpoint": "m34s.supplied-fault"}
        self.assertEqual(fault_from(classed, "search", {"fight": 1}).error_message,
                         "search core fault (redacted) [fault_class kind=run_invariant checkpoint=m34s.supplied-fault]")
        classed.fault_class = {"kind": "panic", "checkpoint": None}
        self.assertIn("kind=panic checkpoint=None", fault_class_text(classed))
        # A step_many / playout_many fault record is a dict with the same key.
        self.assertIn("kind=bound", fault_class_text({"stage": "step", "fault_class": {"kind": "bound"}}))
        self.assertEqual(fault_class_text({"stage": "step"}), "")
        for junk in (None, "x", {"fault_class": "x"}, {"fault_class": {"kind": 3}}):
            self.assertEqual(fault_class_text(junk), "")


if __name__ == "__main__":
    unittest.main()
