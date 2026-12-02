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

The probe's scaled teachers on native decisions (teachers-probe.json): on Standard training fights (the Baalorlord
recipe, no records) a cheap heuristic steps until a decision with more than 12 legal actions (more than one 320-sample
action batch). There ``onemove-10x-v2`` decides twice with the same research seed (identical root, choice and values; every
action's 320 samples; ``320 * legal`` branches created over the arena's batches, none left live) and ``tree-10x-v2``
decides once (``220 * legal`` simulations). Wall and CPU seconds per decision and the peak RSS are printed.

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
SCAN_CASES, SCAN_STEPS, SCAN_SEED = 16, 200, 2026120204  # where to look for a wide decision


class CountingArena:
    """A public-search arena that records its counters when it is closed (branches created, live, total steps)."""

    def __init__(self, arena, log):
        self.arena, self.log = arena, log

    def close(self):
        self.log.append(dict(self.arena.counters()))
        return self.arena.close()

    def __getattr__(self, name):
        return getattr(self.arena, name)


class CountingEnv:
    """A fight env whose arenas are ``CountingArena``s; everything else is the env's."""

    def __init__(self, env):
        self.env, self.arenas = env, []

    def public_search(self, research_seed, **options):
        return CountingArena(self.env.public_search(research_seed, **options), self.arenas)

    def __getattr__(self, name):
        return getattr(self.env, name)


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
                deck = row["deck_cards"]  # the public permanent deck at the pinned reset, as counts
                self.assertTrue(deck and list(deck) == sorted(deck))
                self.assertTrue(all(type(count) is int and count > 0 for count in deck.values()))
                self.assertLessEqual(row["hp_end"], row["max_hp_end"])
                if row["outcome"] == "loss":
                    self.assertEqual(row["hp_end"], 0)
                timing = summary["timings"][case_id]
                self.assertEqual(set(timing), set(recipe_eval.TEACHER_TIMING_FIELDS))
                self.assertTrue(all(type(value) is float and value >= 0 for value in timing.values()))
                self.assertLessEqual(timing["search_cpu_seconds"], timing["fight_cpu_seconds"])
        timing = summary["timing"]
        self.assertNotIn("cpu_seconds", timing)
        self.assertAlmostEqual(timing["total_cpu_seconds"], timing["driver_cpu_seconds"] + timing["worker_cpu_seconds"])
        self.assertAlmostEqual(timing["worker_cpu_seconds"], sum(
            row["load_cpu_seconds"] + row["fight_cpu_seconds"] for row in summary["timings"].values()))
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

    def test_scaled_probe_teachers_on_native_decisions(self):
        import random
        import resource
        from time import perf_counter, process_time

        from scripts.neural import search_teacher_entry as entry
        from spire_learn.neural.recipes import load_recipe
        from spire_learn.neural.search_view import View

        teachers = ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-probe.json"
        onemove = entry._teacher(teachers, "onemove-10x-v2", None)[0]
        tree = entry._teacher(teachers, "tree-10x-v2", None)[0]
        self.assertEqual((onemove["samples"], tree.simulations_per_action), (320, 220))
        batch = entry._action_batch(onemove["samples"])
        recipe = load_recipe(ROOT / "configs/neural/baalorlord-standard-gym-1.2.4/recipe.json")
        cases = entry.sample_train_cases(recipe.states_for("train"), SCAN_CASES, SCAN_SEED)

        def timed(env, observation, legal, view, teacher):
            wall, cpu = perf_counter(), process_time()
            result = entry._decision(env, observation, legal, view, teacher, random.Random(7), TEACHER_SEED)
            return result, {"wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu}

        measured = None
        for case in cases:
            with entry._fight_env(case, "train") as (fight, descriptor):
                view, rng = View(descriptor), random.Random(0)
                observation, info = fight.reset(case)
                for _ in range(SCAN_STEPS):
                    if info.get("phase") == "terminal":
                        break
                    legal = view.legal(observation)
                    if len(legal) > batch:
                        env = CountingEnv(fight)
                        first, first_time = timed(env, observation, legal, view, onemove)
                        if first[0] == "searched":
                            second, second_time = timed(env, observation, legal, view, onemove)
                            scaled, tree_time = timed(env, observation, legal, view, tree)
                            measured = (legal, first, second, scaled, env.arenas,
                                        {"onemove": [first_time, second_time], "tree": tree_time})
                            break
                    observation, _, done, _, info = fight.step(view.heuristic_choice(observation, rng))
                    if done:
                        break
            if measured:
                break
        self.assertIsNotNone(measured, f"no searchable decision with more than {batch} legal actions in "
                                       f"{SCAN_CASES} training fights")
        legal, first, second, scaled, arenas, timing = measured
        width = len(legal)
        # The scaled one-move decision: deterministic, every action at 320 samples over ceil(width / 12) batches.
        self.assertEqual(first[:3], second[:3])
        self.assertEqual(first[5], 320 * width)
        self.assertEqual(sorted(int(action) for action in first[2]), legal)
        self.assertTrue(all(visits == 320 for _, visits in first[2].values()))
        for counters in arenas[:2]:
            self.assertEqual(counters["branches_created"], 320 * width)
            self.assertEqual(counters["live_branches"], 0)
        # The tree teacher at 220 simulations per legal action.
        self.assertEqual(scaled[0], "searched")
        self.assertEqual(scaled[5], tree.decision_simulations(width))
        self.assertEqual(scaled[5], 220 * width)
        self.assertIn(scaled[1], legal)
        print(json.dumps({"scaled_probe_decisions": {
            "legal": width, "batches": -(-width // batch), "onemove_10x": timing["onemove"],
            "tree_10x": timing["tree"], "arena_counters": arenas,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
