"""The S2 Medium (bucket) distillation configs, evaluation template and plan (stdlib only)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import tomllib
import unittest

from spire_learn.neural import cases, transformer
from spire_learn.neural.config import (
    TRANSFORMER_FEATURES_ID, TRANSFORMER_MODEL_ID, TRANSFORMER_PARAMETER_CAP, DistillHyperparameters,
    distill_config_hash, distill_hash_payload, load_distill_config, load_neural_config, model_config_hash, transformer_size,
)
from spire_learn.neural.schema import parse_combat_descriptor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.neural.student_eval_entry import check_template, load_plan  # noqa: E402

FOLDER = ROOT / "configs/neural/distill-gym-1.2.5"
MIDDLE_TAU = 0.021474358974358898
MEDIUM = transformer_size("medium", "bucket")
HYPER = DistillHyperparameters(tau=MIDDLE_TAU, learning_rate=0.0003, batch_rows=512, gradient_steps=17120,
                               data_fraction=1.0)
MEDIUM_BUCKET_PARAMETERS = 5_448_612  # the compact descriptor; tests/unit/test_transformer_config.py COUNTS
GYM_1_2_0 = "4d198064b3b568b6f0d08d6e3937d236fbc48e9b"


class S2ConfigTests(unittest.TestCase):
    def test_both_seeds_load_with_the_chosen_s1_settings(self):
        s1 = load_distill_config(FOLDER / "s1-pilot.toml")
        for seed in (1, 2):
            name = f"s2-medium-seed{seed}"
            with self.subTest(name=name):
                config = load_distill_config(FOLDER / f"{name}.toml")
                self.assertEqual(config.model, MEDIUM)
                self.assertEqual(config.model_table, "transformer")
                self.assertEqual(distill_hash_payload(config.distill), distill_hash_payload(HYPER))  # the hashed settings
                self.assertEqual(distill_config_hash(config.distill), distill_config_hash(HYPER))
                self.assertEqual(config.distill.microbatch_rows, 256)
                self.assertEqual((config.seed, config.eval_every, config.device), (seed, 1000, "cuda:0"))
                self.assertEqual(config.runtime_gpu_uuid, s1.runtime_gpu_uuid)
                self.assertEqual(config.environment_revision, s1.environment_revision)
                self.assertEqual(config.standard_view_fingerprint, s1.standard_view_fingerprint)
                self.assertEqual((config.identity.model_id, config.identity.features_id),
                                 (TRANSFORMER_MODEL_ID, TRANSFORMER_FEATURES_ID))
                self.assertEqual(config.identity.config_hashes,
                                 {"model": model_config_hash(MEDIUM), "distill": distill_config_hash(HYPER)})
                self.assertEqual(config.identity.config_hashes["distill"], s1.identity.config_hashes["distill"])
                self.assertEqual(config.output_root.name, name)
                self.assertEqual(config.output_root.parent.name, "train")

    def test_seeds_differ_only_in_seed_and_output_root(self):
        one = tomllib.loads((FOLDER / "s2-medium-seed1.toml").read_text())
        two = tomllib.loads((FOLDER / "s2-medium-seed2.toml").read_text())
        self.assertEqual((one.pop("seed"), two.pop("seed")), (1, 2))
        self.assertTrue(one.pop("output_root").endswith("/distill/train/s2-medium-seed1"))
        self.assertTrue(two.pop("output_root").endswith("/distill/train/s2-medium-seed2"))
        self.assertEqual(one, two)
        self.assertEqual(one["transformer"], {"layers": 4, "width": 256, "heads": 8,
                                              "number_encoding": "bucket", "value_heads": 3})

    def test_microbatch_is_256_in_both_seeds(self):
        for seed in (1, 2):
            config = load_distill_config(FOLDER / f"s2-medium-seed{seed}.toml")
            self.assertEqual(config.distill.microbatch_rows, 256)
            self.assertEqual(config.distill.effective_microbatch_rows, 256)

    def test_parameter_count_is_under_the_cap(self):
        descriptor = json.loads((ROOT / "tests/fixtures/neural/standard-combat-compact-4d19806.json").read_text())
        schema = parse_combat_descriptor(descriptor, revision=GYM_1_2_0)
        count = transformer.transformer_parameter_count(schema, MEDIUM)
        self.assertEqual(count, MEDIUM_BUCKET_PARAMETERS)
        self.assertLess(count, TRANSFORMER_PARAMETER_CAP)

    def test_plan_and_template_match_the_training_identity(self):
        plan = load_plan(FOLDER / "student-eval-plan-s2-medium.json")
        self.assertEqual(ROOT / plan["template"], FOLDER / "student-eval-template-s2-medium.toml")
        self.assertEqual(plan["student_id"], TRANSFORMER_MODEL_ID)
        s1_plan = load_plan(FOLDER / "student-eval-plan.json")
        for key in ("evaluation", "gpu_wait", "gym_revision", "max_new_output_bytes", "max_turn_actions",
                    "recipe", "runner_timeout_seconds", "wall_seconds", "qualifications"):
            self.assertEqual(plan[key], s1_plan[key])
        identity = check_template(FOLDER / "student-eval-template-s2-medium.toml", plan)
        trained = load_distill_config(FOLDER / "s2-medium-seed1.toml").identity
        for key in ("model_id", "features_id", "action_id", "objective_id"):
            self.assertEqual(identity[key], getattr(trained, key))
        self.assertEqual(identity["accepted_raw_mode_mappings"], dict(trained.accepted_raw_mode_mappings))
        self.assertEqual(identity["config_hashes"], {"model": trained.config_hashes["model"]})
        document = tomllib.loads((FOLDER / "student-eval-template-s2-medium.toml").read_text())
        self.assertNotIn("model", document)
        self.assertEqual(document["transformer"], tomllib.loads(
            (FOLDER / "s2-medium-seed1.toml").read_text())["transformer"])

    def test_template_loads_as_a_transformer_case_config(self):
        manifest = json.loads((ROOT / "configs/cases/neural/standard-standalone-train.json").read_text())
        manifest.update(split="selection", partition="selection")
        manifest["cases"][0].update(environment_seed=cases._SELECTION_START, case_id="s2-selection-case",
                                    lineage_id="lineage:standard:selection:standalone:ironclad:a0")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "case.json").write_text(json.dumps(manifest))
            text = (FOLDER / "student-eval-template-s2-medium.toml").read_text()
            text = text.replace('manifest_path = "../../cases/neural/standard-standalone-train.json"',
                                f'manifest_path = "{root / "case.json"}"')
            text = text.replace('output_root = "../../../', f'output_root = "{ROOT}/')
            path = root / "config.toml"
            path.write_text(text)
            config = load_neural_config(path)
        self.assertEqual(config.model_table, "transformer")
        self.assertEqual(config.model, MEDIUM)
        self.assertEqual(config.operation, "evaluate")
        self.assertEqual(config.device, "cuda:0")


if __name__ == "__main__":
    unittest.main()
