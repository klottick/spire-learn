"""The RS-256 recipe evaluator on the pinned Gym (``--recipe-eval`` route; runtime container only).

Records ``RUNS`` ``selection-256`` runs as RS-256 is recorded (the repaired stage-2 policy, S1, ``R3_SEED``, recording
on) through ``full_run_entry --record-replay``, builds an RS panel over them with Task 4's own
``run_cases.build_rs_panel`` (the panel size patched down to ``RUNS``: one fight per run, chosen by the pinned rule),
and evaluates S1 on it through ``recipe_eval_entry``'s CLI, twice. The summary names the panel manifest, S1's pinned
checkpoint SHA, v1.2.8, the learner revision and dirty flag; every case is played once with an outcome, HP and steps
and plain per-case timings; both evaluations agree case for case (argmax at the pinned reset seeds); and the summary
holds no record bytes, reset seed or run seed.

The boss-wall probe's teacher mode: on its own ``TEACHER_RUNS``-run panel, ``current-v2`` (teachers-v2.json,
``--allow-uncalibrated``) plays every case through the same CLI, once with ``--parallel 2`` (spawned workers) and once
serially; the v2 summary names the teacher, its config and file SHAs and the seed, every case has its decision counts,
the two plays agree case for case, and the summary holds no record bytes, reset, run or research seed.

numpy, torch and the Gym are imported lazily, never at discovery. Outputs go under ``SPIRE_LEARN_RUNNER_OUTPUT``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.integration.test_full_run_native import ROOT, S1_STUDENT, _output_parent
from tests.neural.test_distill_label_runcases import (
    _modules, _native_ready, assert_no_privileged, record_chunk, require_inputs,
)

RUNS = 4
TEACHER_RUNS = 2
TEACHER_SEED = 2026120203


@unittest.skipUnless(_native_ready(), "requires the pinned Gym native runtime")
class RecipeEvalNativeTests(unittest.TestCase):
    def test_s1_on_a_recorded_rs_panel(self):
        np, _, full = _modules()
        from scripts.neural import recipe_eval_entry as recipe_eval
        from spire_learn.neural import run_cases

        require_inputs(self)
        runner = _output_parent().resolve()
        parent = Path(tempfile.mkdtemp(prefix="recipe-eval-", dir=runner))
        chunk = record_chunk(full, parent / "selection-256", panel="selection-256", runs=RUNS, seed=run_cases.R3_SEED,
                             sample=False)
        with patch.object(run_cases, "RS_PANEL_SIZE", RUNS), patch.object(recipe_eval, "OUTPUT_ROOT", runner):
            panel = run_cases.build_rs_panel([chunk], out=parent / "rs")
            manifest = parent / "rs" / "manifest.json"
            summaries = []
            for name in ("eval-a", "eval-b"):
                argv = ["--manifest", str(manifest), "--student", str(ROOT / S1_STUDENT), "--out", str(parent / name)]
                self.assertEqual(recipe_eval.main(argv), 0)
                summaries.append(json.loads((parent / name / "summary.json").read_text()))
            cases = [case for shard in panel["shards"]
                     for case in run_cases.load_shard(manifest, shard["name"], role="rs-eval")]

        summary = summaries[0]
        self.assertEqual(summary["schema"], "spire-learn-recipe-eval-v1")
        self.assertEqual(summary["result"], "complete")
        self.assertEqual(summary["manifest_sha256"], hashlib.sha256(manifest.read_bytes()).hexdigest())
        self.assertEqual(summary["checkpoint_sha256"], run_cases.S1_CHECKPOINT_SHA256)
        self.assertEqual(summary["gym_revision"], run_cases.RECIPE_GYM_REVISIONS[0])
        self.assertRegex(summary["learner_revision"], r"^[0-9a-f]{40}$")
        self.assertIs(type(summary["dirty"]), bool)
        self.assertEqual(summary["provenance"]["student"]["training_summary_sha256"],
                         run_cases.S1_TRAINING_SUMMARY_SHA256)
        self.assertEqual(summary["counts"]["cases"], RUNS)
        self.assertEqual(sum(summary["counts"][word] for word in recipe_eval.OUTCOME_WORDS), RUNS)
        self.assertEqual(set(summary["cases"]), {case.case_id for case in cases})
        self.assertEqual(sorted(row["panel_index"] for row in summary["cases"].values()), list(range(RUNS)))
        for case_id, row in summary["cases"].items():
            with self.subTest(case=case_id):
                self.assertIn(row["outcome"], recipe_eval.OUTCOME_WORDS)
                self.assertGreater(row["steps"], 0)
                self.assertGreater(row["max_hp_start"], 0)
                self.assertLessEqual(row["hp_end"], row["max_hp_end"])
                if row["outcome"] == "loss":
                    self.assertEqual(row["hp_end"], 0)
                timing = summary["timings"][case_id]
                self.assertEqual(set(timing), set(recipe_eval.TIMING_FIELDS))
                self.assertTrue(all(type(value) is float and value >= 0 for value in timing.values()))
        # Argmax at the pinned reset seeds: a second evaluation agrees case for case.
        self.assertEqual(summaries[1]["cases"], summary["cases"])
        runs = [json.loads(line) for line in (chunk / "runs.jsonl").read_text().splitlines()]
        seeds = ({case.environment_seed for case in cases} | {row["seed"] for row in runs}
                 | set(json.loads((chunk / "summary.json").read_text())["provenance"]["run_seeds"]))
        assert_no_privileged(self, np, parent / "eval-a", records={case.record for case in cases}, seeds=seeds)
        print(json.dumps({"rs_eval": {"counts": summary["counts"], "timing": summary["timing"]}}, sort_keys=True))

    def test_current_v2_teacher_on_a_recorded_rs_panel(self):
        np, label, full = _modules()
        from scripts.neural import recipe_eval_entry as recipe_eval
        from scripts.neural import search_teacher_entry as entry
        from spire_learn.neural import run_cases

        require_inputs(self)
        teachers = ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-v2.json"
        runner = _output_parent().resolve()
        parent = Path(tempfile.mkdtemp(prefix="recipe-eval-teacher-", dir=runner))
        chunk = record_chunk(full, parent / "selection-256", panel="selection-256", runs=TEACHER_RUNS,
                             seed=run_cases.R3_SEED, sample=False)
        with patch.object(run_cases, "RS_PANEL_SIZE", TEACHER_RUNS), patch.object(recipe_eval, "OUTPUT_ROOT", runner):
            panel = run_cases.build_rs_panel([chunk], out=parent / "rs")
            manifest = parent / "rs" / "manifest.json"
            summaries = []
            for name, parallel in (("teacher-a", "2"), ("teacher-b", "1")):
                argv = ["--manifest", str(manifest), "--teacher", "current-v2", "--teachers", str(teachers),
                        "--allow-uncalibrated", "--seed", str(TEACHER_SEED), "--parallel", parallel,
                        "--out", str(parent / name)]
                self.assertEqual(recipe_eval.main(argv), 0)
                summaries.append(json.loads((parent / name / "summary.json").read_text()))
            cases = [case for shard in panel["shards"]
                     for case in run_cases.load_shard(manifest, shard["name"], role="rs-eval")]
            jobs = {job["case_id"]: job for job in recipe_eval.load_panel(manifest)["jobs"]}

        summary = summaries[0]
        _, config_sha, _ = entry._teacher(teachers, "current-v2", None)
        self.assertEqual((summary["schema"], summary["result"], summary["player"]),
                         ("spire-learn-recipe-eval-v2", "complete", "teacher"))
        self.assertEqual((summary["teacher"], summary["teacher_config_sha256"], summary["teachers_sha256"],
                          summary["seed"]),
                         ("current-v2", config_sha, hashlib.sha256(teachers.read_bytes()).hexdigest(), TEACHER_SEED))
        self.assertNotIn("checkpoint_sha256", summary)
        self.assertEqual(summary["manifest_sha256"], hashlib.sha256(manifest.read_bytes()).hexdigest())
        self.assertEqual(summary["gym_revision"], run_cases.RECIPE_GYM_REVISIONS[0])
        self.assertRegex(summary["learner_revision"], r"^[0-9a-f]{40}$")
        self.assertIs(type(summary["dirty"]), bool)
        self.assertEqual(summary["provenance"]["parallel"], 2)
        self.assertEqual(summary["counts"]["cases"], TEACHER_RUNS)
        self.assertEqual(set(summary["cases"]), {case.case_id for case in cases})
        for case_id, row in summary["cases"].items():
            with self.subTest(case=case_id):
                self.assertIn(row["outcome"], recipe_eval.OUTCOME_WORDS)
                self.assertIn(row["kind"], run_cases.FIGHT_KINDS)
                self.assertGreater(row["steps"], 0)
                self.assertEqual(row["searched_decisions"] + row["single_legal_decisions"] + row["refused_decisions"],
                                 row["steps"])
                self.assertGreater(row["searched_decisions"], 0)
                self.assertLessEqual(row["hp_end"], row["max_hp_end"])
                if row["outcome"] == "loss":
                    self.assertEqual(row["hp_end"], 0)
                timing = summary["timings"][case_id]
                self.assertEqual(set(timing), set(recipe_eval.TEACHER_TIMING_FIELDS))
                self.assertTrue(all(type(value) is float and value >= 0 for value in timing.values()))
                self.assertLessEqual(timing["search_cpu_seconds"], timing["fight_cpu_seconds"])
        # Research seeds per case and decision: the play is the same with spawned workers and serially.
        self.assertEqual(summaries[1]["cases"], summary["cases"])
        runs = [json.loads(line) for line in (chunk / "runs.jsonl").read_text().splitlines()]
        research = set()
        for case_id, row in summary["cases"].items():
            fight = label.research_seed(TEACHER_SEED, jobs[case_id]["shard_index"], jobs[case_id]["local"])
            research |= {fight} | {(fight * recipe_eval.FIGHT_CAP + step) % (1 << 64) for step in range(row["steps"])}
        seeds = ({case.environment_seed for case in cases} | {row["seed"] for row in runs} | research
                 | set(json.loads((chunk / "summary.json").read_text())["provenance"]["run_seeds"]))
        for name in ("teacher-a", "teacher-b"):
            assert_no_privileged(self, np, parent / name, records={case.record for case in cases}, seeds=seeds)
        print(json.dumps({"rs_eval_teacher": {"counts": summary["counts"], "timing": summary["timing"]}},
                         sort_keys=True))


if __name__ == "__main__":
    unittest.main()
