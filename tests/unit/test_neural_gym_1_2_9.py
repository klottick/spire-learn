"""Offline contract, profile and pin checks for Spire Gym 1.2.9, its own rules epoch (gym-1.2.9).

v1.2.9 keeps every descriptor fingerprint of v1.2.8 but changes the rules (Act 2 draws all three bosses; Standard
rules v10, M10 rules v7), so its mappings carry the new epoch suffix and nothing crosses from gym-1.2.4.
"""

import dataclasses
import json
from pathlib import Path
import sys
import tempfile
import tomllib
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from scripts.neural import distill_gates as dg
from scripts.neural import full_run_entry as full
from scripts.neural import runtime_container
from spire_learn.neural import recipes, run_cases, search_view
from spire_learn.neural.checkpoint import CheckpointCompatibilityError, validate_checkpoint_metadata
from spire_learn.neural.config import ACCEPTED_RUNTIME_GYM_REVISIONS, load_neural_config
from spire_learn.neural.gym_contracts import (
    GYM_V1_2_4_CONTRACT, GYM_V1_2_5_CONTRACT, GYM_V1_2_6_CONTRACT, GYM_V1_2_7_CONTRACT, GYM_V1_2_8_CONTRACT,
    PINNED_CONTRACT, PINNED_STUDENT_TEMPLATE, accepts_recorded_revision, contract_for_revision,
    contract_for_run_states, pinned_revisions, same_rules_epoch, supported_contracts,
)
from tests.unit import test_distill_gates_g5 as g5_tests
from tests.unit import test_run_gates as gate_tests
from tests.unit.test_neural_checkpoint import _metadata
from tests.unit.test_neural_gym_1_1_1 import _refuse_torch
from tests.unit.test_neural_gym_1_2_5 import _table_recipe
from tests.unit.test_run_cases import scratch, write_chunk


ROOT = Path(__file__).resolve().parents[2]
V129 = "7130cd19d52d5af6d19c87ed84bf268258029173"
V128 = GYM_V1_2_8_CONTRACT.source_revision
V125 = GYM_V1_2_5_CONTRACT.source_revision
EPOCH_1_2_4 = (GYM_V1_2_4_CONTRACT, GYM_V1_2_5_CONTRACT, GYM_V1_2_6_CONTRACT, GYM_V1_2_7_CONTRACT,
               GYM_V1_2_8_CONTRACT)
SOURCE_DIGEST = "4a76cd42f6fd7012830cd839b4254c0bf46cbe56632d20bd9657bed3af6813d1"
FILE_DIGEST = "fa4e752296898880e17c159965c2e87f5d95967c10297949ce76b15e0e1807cb"
WHEEL = "spire_lab-1.2.9-cp312-cp312-manylinux_2_34_x86_64.whl"
WHEEL_SHA256 = "5e2f9d76626e3ad0b37c32231397baba03d38fdc96c6dfe0aa72b285a6f8ada2"
NATIVE_SHA256 = "0fb0e359e556fdc3927b91a21a7032adb8c3830619277f531c38c7cc69a5964b"
# SHA-256 of the packet's DELIVERY.md, as for every runtime profile since 8726d467.
DELIVERY_SHA256 = "747c25a602ed4c7d953fae9d387e4b894fc297344ea240939d19a51f1f01875a"
COMPACT = "49cd162afb9710bc6a27ed78eb6ef6dd84af83ae20317e0fffb106b5963ec3e8"
FINGERPRINTS = {
    "common_fingerprint": "4c73f7de04d7b2875f473f8034c1cbacf984ea2d52d0a9428289c30cf1dff463",
    "run_fingerprint": "28d92d89c437eea7fdc260240585bca466dee1fd74b9b3eb38513d2b34b0be64",
    "card_metadata_fingerprint": "effbb810d345e906f6e20b47bd972e35d72ef48141378d54bd28b54afac5f406",
    "standard_combat_fingerprint": "5d8147e13ded030c7faa501a8202eb2588915c2e1330b30cac5b06afc9f9916e",
    "standard_run_fingerprint": "bf8e1d111bbf2171594231b99d8d6b701244249abfbb90a11e86c4b4a405f7ae",
    "standard_compact_combat_fingerprint": COMPACT,
    "standard_compact_combat_play_fingerprint": "fbfade07003bd64ad6071243ec3a52e23413c88c5758ca702a515945935439ae",
    "entry_resources_fingerprint": "4eafca3b0089e15735fb6aef24d594a084030438daa9738a1ac8cf6eab75dc5a",
}
SMOKES = (
    "tests.unit.test_neural_standard_stream_runtime.StandardStreamSmokeTest.test_standard_stream_smoke_gym_1_2_9",
    "tests.unit.test_neural_standard_compact.GatedCompactTests.test_compact_and_dense_give_identical_policy_outputs",
    "tests.unit.test_neural_standard_compact.GatedCompactTests.test_capacity_overflow_is_a_driver_fault",
)
MODES = ("standalone", "run", "standard-standalone", "standard-run")
PROFILE_DIR = ROOT / "configs/neural/gym-1.2.9"
OLD_PROFILE_DIR = ROOT / "configs/neural/gym-1.2.8"
BUILD = {"dirty": False, "extension": "spire-python", "features": ["spire-python/extension"],
         "file_digest": FILE_DIGEST, "profile": "release", "revision": V129, "rust_version": "1.99.0",
         "source_digest": SOURCE_DIGEST}
CHECKPOINT_POLICY = (
    "fresh weights required, except the two receipted epoch imports of user Ruling 1 (2026-12-03), "
    "S1 dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6 and stage-2 policy "
    "a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc; "
    "no other cross-epoch evaluation, warm start or resume")
CHANGED_PROFILE_FIELDS = {"gym_revision", "native_sha256", "wheel_sha256", "wheel_path", "package_overlay",
                          "delivery_manifest_sha256", "build_identity", "checkpoint_policy"}
# The 25 root refusal classes of the gym-1.2.4 epoch's last release, v1.2.8 (spire-core combat::belief::Unsupported).
ROOT_REFUSAL_CLASSES_V1_2_8 = frozenset({
    "the combat does not maintain public knowledge", "the combat has ended", "the combat is faulted",
    "the combat is not at a published decision", "hidden intents are not modelled", "a card read a hidden intent",
    "an executed enemy move was not identifiable", "a hidden pre-rolled value was shown by damage",
    "draw knowledge exceeds the exact model", "a pre-rolled value has no consistent set",
    "a redrawn hidden-move world is not a valid combat state",
    "a nested card play holds an enemy target", "enemy spawn or replacement in progress",
    "a rolled enemy branch awaits its move", "a queued repeat holds a randomly chosen target",
    "a queued Distilled Chaos play holds a random target", "a queued Havoc play holds a random target",
    "a queued Mayhem play holds a random target", "a Flask of Poison bounce holds a randomly chosen target",
    "an Alchemize proposal is held", "Defect Chaos holds sampled orb rolls", "generated cards are held unoffered",
    "stream identity outside the gameplay derivation", "actor stream without a slot", "entry stream owner missing",
})


def _fake_native(revision: str):
    """``sys.modules`` entries for a ``spire_lab._native`` that reports only ``revision``."""
    package = ModuleType("spire_lab")
    package._native = SimpleNamespace(build_info=lambda: {"revision": revision, "dirty": False})
    return {"spire_lab": package, "spire_lab._native": package._native}


class GymV129Tests(unittest.TestCase):
    def test_v1_2_9_contract_identities(self):
        from spire_learn.neural.gym_contracts import GYM_V1_2_9_CONTRACT

        contract = GYM_V1_2_9_CONTRACT
        self.assertIs(contract_for_revision(V129), contract)
        self.assertEqual((contract.source_revision, contract.runtime_revisions), (V129, (V129,)))
        self.assertEqual(contract.build.revision, V129)
        self.assertEqual(contract.build.source_digest, SOURCE_DIGEST)
        self.assertEqual(contract.build.file_digest, FILE_DIGEST)
        self.assertEqual((contract.build.profile, contract.build.features), ("release", ("spire-python/extension",)))
        self.assertEqual(contract.rules_epoch, "gym-1.2.9")
        self.assertEqual(contract.standard_rules_id, "spire-gym-native-standard-rules-v10")
        self.assertEqual(contract.m10_rules_id, "spire-gym-native-m10-rules-v7")
        self.assertEqual(contract.standard_stream_smoke_tests, SMOKES)
        self.assertEqual(contract.run_states_table_schemas, ("spire-learn-run-states-v1",))
        self.assertTrue(contract.tiered_playouts)
        self.assertIs(contract_for_run_states(V129, "spire-learn-run-states-v1"), contract)
        self.assertIn(V129, ACCEPTED_RUNTIME_GYM_REVISIONS)
        for older in EPOCH_1_2_4:
            self.assertIn(older.source_revision, ACCEPTED_RUNTIME_GYM_REVISIONS)
        # No other registered revision shares the new epoch.
        self.assertEqual([c for c in supported_contracts() if c.rules_epoch == "gym-1.2.9"], [contract])

    def test_v1_2_9_is_a_new_epoch(self):
        from spire_learn.neural.gym_contracts import GYM_V1_2_9_CONTRACT

        new, old = GYM_V1_2_9_CONTRACT, GYM_V1_2_8_CONTRACT
        for field, value in FINGERPRINTS.items():
            self.assertEqual(getattr(new, field), value, field)
            self.assertEqual(getattr(new, field), getattr(old, field), field)
        self.assertEqual(set(FINGERPRINTS), {f.name for f in dataclasses.fields(new) if "fingerprint" in f.name})
        self.assertNotEqual(new.rules_epoch, old.rules_epoch)
        self.assertEqual(old.rules_epoch, "gym-1.2.4")
        self.assertEqual(set(new.raw_mode_mappings), set(MODES))
        mappings = {**new.raw_mode_mappings, "compact": new.raw_mode_mappings_for_view(COMPACT)["standard-standalone"]}
        old_mappings = {**old.raw_mode_mappings,
                        "compact": old.raw_mode_mappings_for_view(COMPACT)["standard-standalone"]}
        for mode, mapping in mappings.items():
            self.assertTrue(mapping.endswith("+gym-1.2.9"), mode)
            self.assertNotEqual(mapping, old_mappings[mode], mode)
            self.assertEqual(mapping.removesuffix("+gym-1.2.9"), old_mappings[mode].removesuffix("+gym-1.2.4"), mode)
        self.assertEqual(mappings["compact"], f"spire-learn-standard-combat-compact-v1@{COMPACT}+gym-1.2.9")

    def test_epochs_do_not_cross(self):
        for older in EPOCH_1_2_4:
            revision = older.source_revision
            for a, b in ((V129, revision), (revision, V129)):
                with self.subTest(a=a[:7], b=b[:7]):
                    self.assertFalse(same_rules_epoch(a, b))
                    self.assertFalse(accepts_recorded_revision(a, b))
        self.assertTrue(same_rules_epoch(V129, V129))
        self.assertTrue(accepts_recorded_revision(V129, V129))
        with tempfile.TemporaryDirectory() as tmp:
            old_recipe = _table_recipe(Path(tmp) / "124", GYM_V1_2_4_CONTRACT.source_revision)
            new_recipe = _table_recipe(Path(tmp) / "129", V129)
        with self.assertRaisesRegex(ValueError, "run-states table is for Gym"):
            recipes.require_recipe_revision(old_recipe, V129)
        with self.assertRaisesRegex(ValueError, "run-states table is for Gym"):
            recipes.require_recipe_revision(new_recipe, V128)
        recipes.require_recipe_revision(new_recipe, V129)

    def test_checkpoints_do_not_cross_gym_1_2_4_and_gym_1_2_9(self):
        for mode in MODES:
            new = load_neural_config(PROFILE_DIR / f"{mode}.toml").accepted_identities[0]
            with patch("builtins.__import__", side_effect=_refuse_torch):
                validate_checkpoint_metadata(_metadata(identity=new), new, purpose="evaluate")
                for series in ("gym-1.2.4", "gym-1.2.8"):
                    old = load_neural_config(ROOT / "configs/neural" / series / f"{mode}.toml").accepted_identities[0]
                    for saved, expected in ((old, new), (new, old)):
                        with self.subTest(mode=mode, series=series, saved=saved is old), \
                                self.assertRaisesRegex(CheckpointCompatibilityError, "raw-mode mapping"):
                            validate_checkpoint_metadata(_metadata(identity=saved), expected, purpose="evaluate")

    def test_gym_1_2_9_profiles_load(self):
        profile = json.loads((PROFILE_DIR / "runtime.json").read_text())
        old = json.loads((OLD_PROFILE_DIR / "runtime.json").read_text())
        self.assertEqual(set(profile), set(old))
        self.assertEqual(profile["gym_revision"], V129)
        self.assertEqual(profile["native_sha256"], NATIVE_SHA256)
        self.assertEqual(profile["wheel_sha256"], WHEEL_SHA256)
        self.assertEqual(profile["wheel_path"], f"artifacts/development/neural-combat/gym-1.2.9/inputs/{WHEEL}")
        self.assertEqual(profile["package_overlay"], "artifacts/development/neural-combat/gym-1.2.9/site")
        self.assertEqual(profile["delivery_manifest_sha256"], DELIVERY_SHA256)
        self.assertEqual(profile["build_identity"], BUILD)
        self.assertEqual(profile["checkpoint_policy"], CHECKPOINT_POLICY)
        for key in set(old) - CHANGED_PROFILE_FIELDS:
            self.assertEqual(profile[key], old[key], key)
        for key in CHANGED_PROFILE_FIELDS:
            self.assertNotEqual(profile[key], old[key], key)
        loaded = runtime_container.load_profile(PROFILE_DIR / "runtime.json")
        self.assertEqual((loaded.gym_revision, loaded.native_sha256), (V129, NATIVE_SHA256))
        for name in (*MODES, "standard-stream"):
            with self.subTest(name=name):
                config = load_neural_config(PROFILE_DIR / f"{name}.toml")
                self.assertEqual(config.environment_revision, V129)
                self.assertIn("runs/gym-1.2.9/", str(config.output_root))
                for identity in config.accepted_identities:
                    for mapping in identity.accepted_raw_mode_mappings.values():
                        self.assertTrue(mapping.endswith("+gym-1.2.9"), mapping)
                text = (PROFILE_DIR / f"{name}.toml").read_text()
                self.assertEqual(text, (OLD_PROFILE_DIR / f"{name}.toml").read_text().replace(V128, V129).replace(
                    "runs/gym-1.2.8/", "runs/gym-1.2.9/").replace("+gym-1.2.4", "+gym-1.2.9"), name)

    def test_runtime_pin_sites(self):
        from spire_learn.neural.gym_contracts import GYM_V1_2_9_CONTRACT

        self.assertIs(PINNED_CONTRACT, GYM_V1_2_9_CONTRACT)
        self.assertEqual(pinned_revisions(), (V129,))
        # full_run_entry: the live Gym check and the student template both come from the pin registry.
        self.assertEqual(full.GYM_REVISION, V129)
        self.assertEqual(full.STUDENT_TEMPLATE, ROOT / PINNED_STUDENT_TEMPLATE)
        with patch.dict(sys.modules, _fake_native(V129)), \
                patch.object(full, "compact_descriptor", return_value={"fingerprint": COMPACT}):
            build, live, contract, mapping = full._check_gym(None)
        self.assertEqual((build["revision"], live), (V129, V129))
        self.assertIs(contract, GYM_V1_2_9_CONTRACT)
        self.assertEqual(mapping, f"spire-learn-standard-combat-compact-v1@{COMPACT}+gym-1.2.9")
        for revision in (V128, V125):
            with self.subTest(check_gym=revision[:7]), patch.dict(sys.modules, _fake_native(revision)), \
                    patch.object(full, "compact_descriptor", side_effect=AssertionError("descriptor read")), \
                    self.assertRaisesRegex(ValueError, "requires Gym revision"):
                full._check_gym(None)
        # resolve_student refuses a template of another Gym (its positive v1.2.9 path is Task 3's, with a receipt).
        for series, revision in (("distill-gym-1.2.8", V128), ("distill-gym-1.2.5", V125)):
            template = ROOT / "configs/neural" / series / "student-eval-template.toml"
            self.assertEqual(tomllib.loads(template.read_text())["environment"]["gym_revision"], revision)
            with self.subTest(template=series), self.assertRaisesRegex(ValueError, "gym_revision differs"):
                full.resolve_student("/nonexistent/student", template)
        # run_cases: recipe sources must be recorded on the pinned Gym (load_shard's epoch check is Task 2's).
        self.assertEqual(run_cases.RECIPE_GYM_REVISIONS, (V129,))
        with scratch() as directory:
            root = Path(directory)
            for revision in (V128, V125):
                chunk = write_chunk(root, f"gym-{revision[:7]}", first=0, count=4, gym=revision)
                # Refused at source admission by its rules epoch (Task 2), naming both epochs.
                with self.subTest(chunk=revision[:7]), \
                        self.assertRaisesRegex(run_cases.RunCasesEpochError, "gym-1.2.4, not gym-1.2.9"):
                    run_cases.build_train_shards([chunk], cycle=1, out=root / f"out-{revision[:7]}")
                self.assertFalse((root / f"out-{revision[:7]}").exists())

    def test_historical_gate_keeps_its_pins(self):
        """distill_gates is historical: its gates keep the v1.2.8 pin set and refuse gym-1.2.9 inputs."""
        self.assertEqual(dg._gym_v1_2_8(), (V128,))
        self.assertEqual(dg._check_build("summary.json", V128, False), V128)
        with self.assertRaisesRegex(dg.GateInputError, "not v1.2.8"):
            dg._check_build("summary.json", V129, False)

    def test_template_revision_is_the_pin(self):
        self.assertEqual(PINNED_STUDENT_TEMPLATE, Path("configs/neural/gym-1.2.9/student-eval-template.toml"))
        path = ROOT / PINNED_STUDENT_TEMPLATE
        document = tomllib.loads(path.read_text())
        self.assertEqual(document["environment"]["gym_revision"], PINNED_CONTRACT.source_revision)
        self.assertEqual(document["accepted_identities"][0]["accepted_raw_mode_mappings"],
                         {"standard-standalone": PINNED_CONTRACT.raw_mode_mappings_for_view(COMPACT)[
                             "standard-standalone"]})
        old = ROOT / "configs/neural/distill-gym-1.2.8/student-eval-template.toml"
        self.assertEqual(path.read_text(), old.read_text().replace("Gym v1.2.8", "Gym v1.2.9").replace(
            V128, V129).replace("runs/gym-1.2.8/", "runs/gym-1.2.9/").replace("+gym-1.2.4", "+gym-1.2.9"))
        identity, model_config = full.student_model()
        self.assertEqual((identity.objective_id, model_config.value_heads), ("spire-learn-combat-distill-v1", 3))
        self.assertEqual(dict(identity.accepted_raw_mode_mappings)["standard-standalone"],
                         f"spire-learn-standard-combat-compact-v1@{COMPACT}+gym-1.2.9")

    def test_root_refusal_classes_unchanged_in_v1_2_9(self):
        """Regression guard only: the constant still holds the 25 v1.2.8 classes.

        It cannot show that v1.2.9 refuses with the same texts. That is the Step 7 source comparison (each class
        in v1.2.9's belief.rs or public_search.rs, and an empty belief.rs diff from v1.2.8).
        """
        self.assertEqual(len(ROOT_REFUSAL_CLASSES_V1_2_8), 25)
        self.assertEqual(search_view.ROOT_REFUSAL_CLASSES, ROOT_REFUSAL_CLASSES_V1_2_8)


class HistoricalG5Tests(g5_tests.G5TestCase):
    def test_g5_refuses_gym_1_2_9_summaries(self):
        code, err = self.run_g5(self.inputs(), out="v128.json")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.result("v128.json")["provenance"]["gym_revision"], V128)
        for label, over in (("student-eval", {"cand": {"gym": V129}, "s1": {"gym": V129}}),
                            ("rs", {"cand_rs": {"gym": V129}, "s1_rs": {"gym": V129}})):
            with self.subTest(label):
                code, err = self.run_g5(self.inputs(**over), out=f"{label}.json")
                self.assertEqual(code, 2, err)
                self.assertIn("not v1.2.8", err)
                self.assertFalse((self.root / f"{label}.json").exists())


class PinnedPairGateTests(gate_tests.GateTestCase):
    """Every ``run_gates pair`` mode accepts arms on the pinned Gym and refuses v1.2.8 and v1.2.5 arms."""

    pair_arm = gate_tests.PairGateTest.pair_arm
    stage2_arm = gate_tests.PairGateTest.stage2_arm
    s3_arm = gate_tests.S3GateTest.s3_arm

    def _modes(self):
        """gate -> (make arms(tag, over) -> (a, b), the gate's pin arguments): a pair that passes on the pinned Gym."""
        stage1 = {"policy_summary_sha256": "baseline"}
        final = gate_tests.FINAL_S2
        modes = {
            "R3": (lambda t, o: (self.pair_arm(f"r3-a{t}", **o), self.pair_arm(f"r3-b{t}", stage1=stage1, **o)), ()),
            "R4": (lambda t, o: (self.stage2_arm(f"r4-a{t}", **o), self.pair_arm(f"r4-b{t}", stage1=stage1, **o)),
                   ()),
            "S2-ROUND": (lambda t, o: (self.stage2_arm(f"s2r-a{t}", round_index=1, **o),
                                       self.stage2_arm(f"s2r-b{t}", **o)), ()),
            "S2-FINAL": (lambda t, o: (self.stage2_arm(f"s2f-a{t}", **o, **final),
                                       self.pair_arm(f"s2f-b{t}", stage1=stage1, **o, **final)),
                         ("--b-sha", "baseline")),
            "BOSS-SEARCH": (lambda t, o: (self.s3_arm(f"bs-a{t}", lambda i: 21, search=gate_tests.SEARCH, **o),
                                          self.s3_arm(f"bs-b{t}", **o)),
                            tuple(item for pair in gate_tests.BOSS_PINS.items() for item in pair)),
        }
        for gate, (pins, a_default, b_default) in gate_tests.S3_CASES.items():
            modes[gate] = ((lambda t, o, gate=gate, a_default=a_default, b_default=b_default: (
                self.s3_arm(f"{gate}-a{t}", **{**a_default, **o}), self.s3_arm(f"{gate}-b{t}", **{**b_default, **o}))),
                tuple(item for pair in pins.items() for item in pair))
        return modes

    def test_every_pair_mode_accepts_only_the_pinned_gym(self):
        modes = self._modes()
        self.assertEqual(set(modes), set(gate_tests.rg.PAIR_GATES))
        for gate, (make, pins) in modes.items():
            for revision, accepted in ((V129, True), (V128, False), (V125, False)):
                over = {"gym_revision": revision, "gym_build": {"revision": revision, "dirty": False,
                                                                "profile": "release", "file_digest": "fd"}}
                tag = f"-{revision[:7]}"
                with self.subTest(gate=gate, revision=revision[:7]):
                    a, b = make(tag, over)
                    out = self.root / f"{gate}{tag}.json"
                    code, err = self.run_cli("pair", "--gate", gate, "--a", *a, "--b", *b, *pins, "--out", str(out))
                    if accepted:
                        self.assertEqual(code, 0, err)
                        self.assertEqual(json.loads(out.read_text())["gate"], gate)
                    else:
                        self.assertEqual(code, 2, err)
                        self.assertFalse(out.exists())
                        self.assertIn("not the pinned Gym", err)
            # One old-epoch arm is enough: the pin applies to each arm, not only to the shared identity.
            with self.subTest(gate=gate, case="one old arm"):
                old = {"gym_revision": V128, "gym_build": {"revision": V128, "dirty": False, "profile": "release",
                                                           "file_digest": "fd"}}
                a, _ = make("-mixed-old", old)
                _, b = make("-mixed-new", {})
                code, err = self.run_cli("pair", "--gate", gate, "--a", *a, "--b", *b, *pins,
                                         "--out", str(self.root / f"{gate}-mixed.json"))
                self.assertEqual(code, 2, err)
                self.assertIn("arm a was played on Gym", err)


if __name__ == "__main__":
    unittest.main()
