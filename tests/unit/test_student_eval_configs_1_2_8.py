"""Stage 3 student evaluation configs for Gym v1.2.8."""

from pathlib import Path
import tomllib
import unittest

from scripts.neural.student_eval_entry import check_template, load_plan


ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/neural"
OLD = CONFIGS / "distill-gym-1.2.5"
NEW = CONFIGS / "distill-gym-1.2.8"
PLAN = "student-eval-plan.json"
TEMPLATE = "student-eval-template.toml"
REVISION = "6062571f6023f14ba64276776e4a65f5967a0189"


class StudentEvalConfigTests(unittest.TestCase):
    def test_plan_passes_entry_check_and_only_updates_revision_template_and_recipe_note(self):
        plan = load_plan(NEW / PLAN)
        previous = load_plan(OLD / PLAN)

        self.assertEqual(plan.pop("gym_revision"), REVISION)
        self.assertEqual(ROOT / plan.pop("template"), NEW / TEMPLATE)
        notes = plan.pop("notes")
        previous_notes = previous.pop("notes")
        self.assertEqual(notes, [
            *previous_notes[:-1],
            "the recipe is the v1.2.4 Baalorlord Standard recipe, accepted on Gym v1.2.8 "
            "as a drop-in revision in rules epoch gym-1.2.4 (stage 3)",
        ])
        del previous["gym_revision"], previous["template"]
        self.assertEqual(plan, previous)

    def test_template_passes_entry_check_and_only_updates_revision_and_output_root(self):
        plan = load_plan(NEW / PLAN)
        path = ROOT / plan["template"]
        identity = check_template(path, plan)
        self.assertEqual(
            identity["config_hashes"]["model"],
            "70e30870de99753f202861dee764bfd1a27d9c9e1fc216e5ac4db055ebfe33d8",
        )

        template = tomllib.loads(path.read_text())
        previous = tomllib.loads((OLD / TEMPLATE).read_text())
        standalone = tomllib.loads((CONFIGS / "gym-1.2.8/standard-standalone.toml").read_text())
        self.assertEqual(template["environment"].pop("gym_revision"), REVISION)
        self.assertEqual(
            template.pop("output_root"),
            "../../../artifacts/development/neural-combat/runs/gym-1.2.8/student-eval",
        )
        for key in ("common_view_fingerprint", "standard_view_fingerprint"):
            self.assertEqual(template["environment"][key], standalone["environment"][key])
        del previous["environment"]["gym_revision"], previous["output_root"]
        self.assertEqual(template, previous)
