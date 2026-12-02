"""The RS-256 recipe evaluator (stage 3, Task 5; host, stdlib only).

The panel is a real ``run_cases.build_rs_panel`` build over fake ``selection-256`` chunks with Task 2's layout, at a
panel size patched down to 4 runs; the Gym env, the schema, the snapshot and the student are faked through
``recipe_eval_entry.run_eval``'s dependencies, so the panel loading, play loop and summary are the real code.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.neural import distill_label_entry as label
from scripts.neural import recipe_eval_entry as recipe_eval
from spire_learn.neural import run_cases
from spire_learn.neural.contracts import ModelConfig
from tests.unit import _search_fakes as fakes
from tests.unit.test_distill_label_runcases import RECORD_MARK, RUN_SEEDS, build_manifest, json_ints
from tests.unit.test_run_cases import scratch, sha, write_chunk
from tests.unit.test_search_teacher_entry import public

GYM = run_cases.RECIPE_GYM_REVISIONS[0]
PANEL = 4
MAPPING = "spire-learn-standard-combat-compact-v1@fp+gym-1.2.4"
SCHEMA = SimpleNamespace(schema_id="spire-gym-standard-combat-compact-v1", schema_fingerprint="f" * 64,
                         descriptor_digest="d" * 64, gym_revision=GYM)
LIVE = SimpleNamespace(rules_epoch="gym-1.2.4", standard_compact_fingerprints={"standard-combat-compact-v1": "fp"})
LEARNER = {"revision": "b" * 40, "dirty": False, "dirty_paths": [], "source": "git"}


def spec():
    descriptor = fakes.descriptor()
    descriptor["tensors"][0]["columns"].append({"field": "turn"})
    return {**descriptor, "fingerprint": "fp", "profile_id": "standard-combat-v1"}


class Env:
    """One case's scripted fight, by panel index: 0 a victory, 1 a death, 2 an escape, 3 a public turn that never
    ends (censored by the turn cap). Records what it was loaded and reset with."""

    opened: list = []

    def __init__(self, job):
        self.job, self.actions, self.closed = job, [], False
        self.index = job["panel_index"]
        Env.opened.append(self)

    def observation_spec(self):
        return spec()

    def reset(self, *, seed, options):
        self.reset_with = (seed, options)
        return public(0, verbs=("play_card", "end_turn"), hp=60, potions=("fire_potion",)), {"phase": "combat"}

    def step(self, action):
        self.actions.append(action)
        live = public(0 if self.index == 3 else len(self.actions), verbs=("play_card", "end_turn"), hp=60,
                      potions=("fire_potion",))
        if self.index == 3 or len(self.actions) < 3:
            return live, 0.0, False, False, {"phase": "combat"}
        reason = ("victory", "death", "escaped")[self.index]
        info = {"phase": "terminal", "terminal_reason": reason}
        if reason != "death":
            info["hp_after_cleanup"] = 41
        end = public(len(self.actions), hp=0 if reason == "death" else 41, cleanup=41)
        return end, {"victory": 1.0, "death": -1.0, "escaped": 0.0}[reason], True, False, info

    def close(self):
        self.closed = True


class Player:
    def __init__(self):
        self.frames = 0

    def act(self, frame, legal):
        self.frames += 1
        return max(legal)


def write_student(root: Path) -> dict:
    checkpoint = root / "student" / "checkpoint-best"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.pt").write_bytes(b"weights")
    return {"training_output": str(root / "student"), "training_summary_sha256": "e" * 64, "chosen_step": 7,
            "chosen_name": "checkpoint-best", "checkpoint": str(checkpoint), "tied_steps": None, "final_step": 7,
            "identity": {"model_id": "m"}}


def dependencies(root: Path, record: dict, **overrides) -> dict:
    template = root / "template.toml"
    template.write_text("# template\n")
    identity = SimpleNamespace(accepted_raw_mode_mappings={"standard-standalone": MAPPING})
    return {"check_gym": lambda data: ({"revision": GYM}, GYM, LIVE, MAPPING),
            "resolve_student": lambda directory: record,
            "student_model": lambda: (identity, ModelConfig(16, 64, 10_000_000, 3)), "template": template,
            "open_env": Env, "parse_schema": lambda descriptor, revision: SCHEMA,
            "make_player": lambda checkpoint, schema, identity, config: Player(),
            "snapshot": lambda observation, schema: observation, "learner": lambda: dict(LEARNER), **overrides}


def build_panel(root: Path) -> Path:
    chunk = write_chunk(root, "selection", first=0, count=PANEL, panel="selection-256", round_index=None,
                        policy=run_cases.REPAIRED_POLICY_SHA256, student=run_cases.S1_TRAINING_SUMMARY_SHA256,
                        checkpoint=run_cases.S1_CHECKPOINT_SHA256)
    run_cases.build_rs_panel([chunk], out=root / "rs")
    return root / "rs" / "manifest.json"


class RecipeEvalTests(unittest.TestCase):
    def setUp(self):
        Env.opened = []
        self.enterContext(patch.object(run_cases, "RS_PANEL_SIZE", PANEL))
        self.root = Path(self.enterContext(scratch()))
        self.manifest = build_panel(self.root)
        self.record = write_student(self.root)

    def run_eval(self, out="out", **overrides):
        return recipe_eval.run_eval(self.manifest, Path("/students/s"), self.root / out,
                                    dependencies=dependencies(self.root, self.record, **overrides))

    def test_recipe_eval_summary(self):
        summary = self.run_eval()
        self.assertEqual(json.loads((self.root / "out" / "summary.json").read_text()), summary)
        self.assertEqual(summary["schema"], "spire-learn-recipe-eval-v1")
        self.assertEqual(summary["result"], "complete")
        self.assertEqual(summary["manifest_sha256"], sha(self.manifest.read_bytes()))
        self.assertEqual(summary["checkpoint_sha256"],
                         label.checkpoint_sha256(Path(self.record["checkpoint"]))["sha256"])
        self.assertEqual((summary["learner_revision"], summary["dirty"], summary["gym_revision"]),
                         (LEARNER["revision"], False, GYM))
        self.assertEqual(summary["counts"], {"cases": 4, "win": 1, "loss": 1, "escaped": 1, "incomplete": 1})

        # Every case once, in panel order, at its pinned reset seed with its own record.
        loaded = [case for shard in json.loads(self.manifest.read_text())["shards"]
                  for case in run_cases.load_shard(self.manifest, shard["name"], role="rs-eval")]
        by_id = {case.case_id: case for case in loaded}
        self.assertEqual([env.index for env in Env.opened], list(range(PANEL)))
        for env in Env.opened:
            case = by_id[env.job["case_id"]]
            self.assertEqual(env.reset_with, (run_cases.rs_reset_seed(env.index), {"entry_id": case.entry_id}))
            self.assertEqual(env.job["record"], case.record)
            self.assertTrue(env.closed)
        rows = summary["cases"]
        self.assertEqual(set(rows), set(by_id))
        by_index = {row["panel_index"]: row for row in rows.values()}
        self.assertEqual([by_index[i]["outcome"] for i in range(PANEL)], ["win", "loss", "escaped", "incomplete"])
        self.assertEqual([by_index[i]["steps"] for i in range(PANEL)], [3, 3, 3, recipe_eval.TURN_CAP])
        self.assertEqual(by_index[3]["censor_reason"], "turn_cap")
        self.assertIsNone(by_index[3]["terminal_reason"])
        self.assertEqual((by_index[0]["hp_start"], by_index[0]["max_hp_start"], by_index[0]["hp_after_cleanup"],
                          by_index[0]["hp_end"]), (60, 80, 41, 41))
        self.assertEqual((by_index[1]["hp_end"], by_index[1]["hp_after_cleanup"]), (0, None))
        self.assertEqual(by_index[0]["potions_start"], 1)
        # Per-case CPU and wall timings for the load, the reset and the fight, as plain numbers (Ruling AC).
        self.assertEqual(set(summary["timings"]), set(rows))
        for timing in summary["timings"].values():
            self.assertEqual(set(timing), set(recipe_eval.TIMING_FIELDS))
            self.assertTrue(all(type(value) is float and value >= 0 for value in timing.values()))
            self.assertLessEqual(timing["reset_wall_seconds"], timing["fight_wall_seconds"])
        provenance = summary["provenance"]
        self.assertEqual((provenance["role"], provenance["action_selection"], provenance["partition"]),
                         ("rs-eval", "argmax", "selection"))
        self.assertEqual(provenance["student"]["training_summary_sha256"], "e" * 64)
        self.assertEqual(provenance["panel_identity"]["policy_summary_sha256"], run_cases.REPAIRED_POLICY_SHA256)
        self.assertEqual(provenance["observation"]["gym_revision"], GYM)

        # No reset seed, record bytes, record seed or run seed reaches the summary.
        data = (self.root / "out" / "summary.json").read_bytes()
        self.assertNotIn(RECORD_MARK, data)
        self.assertNotIn(b"424242", data)
        for case in loaded:
            self.assertNotIn(case.record, data)
        numbers = set(json_ints(summary))
        self.assertFalse(numbers & {case.environment_seed for case in loaded})
        self.assertFalse(numbers & set(RUN_SEEDS))

    def test_refusals(self):
        with scratch() as directory:  # a train manifest is never an RS-256 panel
            train = build_manifest(Path(directory))
            with self.assertRaises(run_cases.RunCasesError):
                recipe_eval.load_panel(train)
        with patch.object(run_cases, "RS_PANEL_SIZE", PANEL + 1), \
                self.assertRaisesRegex(recipe_eval.RecipeEvalError, "exactly once"):
            recipe_eval.load_panel(self.manifest)
        identity = SimpleNamespace(accepted_raw_mode_mappings={"standard-standalone": "another"})
        with self.assertRaisesRegex(recipe_eval.RecipeEvalError, "mapping"):
            self.run_eval("mapping", student_model=lambda: (identity, ModelConfig(16, 64, 10_000_000, 3)))
        self.assertFalse((self.root / "mapping").exists())

        class OtherView(Env):
            def observation_spec(self):
                return {**spec(), "fingerprint": "other"}

        with self.assertRaisesRegex(recipe_eval.RecipeEvalError, "compact preset"):
            self.run_eval("view", open_env=OtherView)

        # A fault is an error, never a loss: the call stops and writes no summary.
        class Faulty(Env):
            def step(self, action):
                raise RuntimeError("native fault")

        with self.assertRaisesRegex(RuntimeError, "native fault"):
            self.run_eval("fault", open_env=Faulty)
        self.assertFalse((self.root / "fault" / "summary.json").exists())

        class Illegal(Player):
            def act(self, frame, legal):
                return 99

        with self.assertRaisesRegex(RuntimeError, "outside the legal set"):
            self.run_eval("illegal", make_player=lambda *args: Illegal())

        def leaky(job):
            raise RuntimeError('replay failed near {"seed": 424242}')

        with self.assertRaises(label.RecordFault) as caught:
            self.run_eval("leak", open_env=leaky)
        self.assertNotIn("424242", str(caught.exception))
        self.assertIn("load failed", str(caught.exception))
        self.assertIn("rs256/run-000/", str(caught.exception))

    def test_cli_refuses_unsafe_arguments(self):
        good = str(self.root / "student")
        for argv, message in (
                (["--manifest", "m.json", "--student", "relative/dir", "--out",
                  "artifacts/development/neural-combat/recipe-eval/x"], "absolute"),
                (["--manifest", "m.json", "--student", good, "--out", "artifacts/elsewhere/x"],
                 "under artifacts/development/neural-combat/"),
                (["--manifest", "m.json", "--student", good, "--out",
                  "artifacts/development/neural-combat/recipe-eval/x"], "inside SPIRE_LEARN_RUNNER_OUTPUT")):
            with self.subTest(argv=argv), self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()) as err, \
                    patch.dict("os.environ", {"SPIRE_LEARN_RUNNER_OUTPUT": str(self.root)}):
                recipe_eval.main(argv)
            self.assertIn(message, err.getvalue())


if __name__ == "__main__":
    unittest.main()
