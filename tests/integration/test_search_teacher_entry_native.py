"""Opt-in fight-entry smoke on the pinned Standard runtime.

The value-scored search probe adds: one boss-panel case (``--panel boss --limit 1``) played by the existing
``current-v2`` teacher (never a candidate arm, which plays no confirmation case before the freeze) through
``--exclusive-output``, whose rows carry the case id; and the ``value-s1-l100`` arm on training fights
(``--train-sample``, no confirmation case) with spawned workers that load S1 in their initializer.
"""

import json
import math
import os
from pathlib import Path
import tempfile
import unittest

from scripts.neural import search_teacher_entry as entry


def assert_memory_resolved(case, evidence):
    """The entry's cgroup resolved in the runtime container: a group, a peak and an oom_kill increase, all read."""
    case.assertEqual(set(evidence), {"cgroup", "memory_peak_bytes", "oom_kill_increase"})
    case.assertIsInstance(evidence["cgroup"], str)
    for key in ("memory_peak_bytes", "oom_kill_increase"):
        case.assertIs(type(evidence[key]), int, key)
        case.assertGreaterEqual(evidence[key], 0, key)


@unittest.skipUnless(os.environ.get("SPIRE_LEARN_RUN_NATIVE_INTEGRATION") == "1",
                     "requires the pinned Gym native runtime")
class TeacherEntryNativeTests(unittest.TestCase):
    def test_current_and_uncalibrated_tree_on_identical_training_fights(self):
        root = entry._ROOT
        recipe = root / "configs/neural/baalorlord-standard-gym-1.2.4/recipe.json"
        defaults = root / "configs/neural/search-teacher-gym-1.2.4/teachers.json"
        parent = Path(os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT", root / "artifacts"))
        with tempfile.TemporaryDirectory(prefix="teacher-entry-", dir=parent) as temp:
            output = Path(temp)
            configs = json.loads(defaults.read_text())
            # A cheaper, no-longer-calibrated variant of the calibrated v1.2.4 tree-1x: marked uncalibrated,
            # so the entry needs --allow-uncalibrated for it (the path this test covers).
            configs["teachers"]["tree-1x"]["config"].update(worlds=4)
            configs["teachers"]["tree-1x"]["calibrated"] = False
            teachers = output / "teachers.json"
            teachers.write_text(json.dumps(configs))
            results = {}
            for name in ("current", "tree-1x"):
                for parallel in (1, 2):
                    with self.subTest(teacher=name, parallel=parallel):
                        destination = output / f"{name}-{parallel}"
                        self.assertEqual(entry.main([
                            "--recipe", str(recipe), "--teachers", str(teachers), "--teacher", name,
                            "--train-sample", "4", "--seed", "2026112500", "--output", str(destination),
                            "--workers", "1", "--parallel", str(parallel),
                            *(["--allow-uncalibrated"] if name == "tree-1x" else []),
                        ]), 0)
                        summary = json.loads((destination / "summary.json").read_text())
                        fights = self.read_rows(destination / "fights.jsonl")
                        decisions = self.read_rows(destination / "decisions.jsonl")
                        self.assertEqual(len(fights), 4)
                        self.assertEqual(sum(fight["steps"] for fight in fights), len(decisions))
                        self.assertEqual(sum(summary["roots"].values()), len(decisions))
                        self.assertGreater(summary["searched_decisions"], 0)
                        self.assertGreater(summary["cpu_seconds_per_searched_decision"], 0)
                        for decision in decisions:
                            searched = decision["root"] == "searched"
                            self.assertEqual(searched, decision["values"] is not None)
                            self.assertEqual(searched, decision["cpu_seconds"] is not None)
                            if searched:
                                self.assertIn(str(decision["choice"]), decision["values"])
                        for row in fights + decisions:
                            row.pop("cpu_seconds")
                            row.pop("wall_seconds", None)
                        if parallel == 1:
                            results[name] = (fights, decisions, summary["provenance"])
                        else:
                            self.assertEqual((fights, decisions), results[name][:2])

            current, tree = (results[name][2] for name in ("current", "tree-1x"))
            self.assertEqual(current["case_manifest_sha256"], tree["case_manifest_sha256"])
            self.assertEqual(current["environment_seeds"], tree["environment_seeds"])
            self.assertFalse(tree["calibrated"])
            self.assertNotEqual(current["config_sha256"], tree["config_sha256"])

    def test_boss_panel_case_carries_its_case_id(self):
        root = entry._ROOT
        recipe = root / "configs/neural/baalorlord-standard-gym-1.2.4/recipe.json"
        teachers = root / "configs/neural/search-teacher-gym-1.2.4/teachers-v2.json"
        parent = Path(os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT", root / "artifacts"))
        with tempfile.TemporaryDirectory(prefix="teacher-entry-boss-", dir=parent) as temp:
            output = Path(temp) / "inner"
            argv = ["--recipe", str(recipe), "--teachers", str(teachers), "--teacher", "current-v2",
                    "--panel", "boss", "--limit", "1", "--allow-uncalibrated", "--seed", "2026120203",
                    "--output", str(output), "--exclusive-output"]
            self.assertEqual(entry.main(argv), 0)
            summary = json.loads((output / "summary.json").read_text())
            fights = self.read_rows(output / "fights.jsonl")
            decisions = self.read_rows(output / "decisions.jsonl")
            launch = json.loads((output / "launch.json").read_text())
            self.assertEqual((launch["argv"], launch["inode"]), (argv, output.stat().st_ino))
            self.assertLess(launch["start_time_ns"], (output / "summary.json").stat().st_mtime_ns)
        self.assertEqual((summary["provenance"]["panel"], summary["cases"], len(fights)), ("boss", 1, 1))
        case_id = fights[0]["case_id"]
        self.assertIsInstance(case_id, str)
        self.assertTrue(case_id)
        self.assertEqual({row["case_id"] for row in decisions}, {case_id})
        self.assertEqual(sorted(row["step"] for row in decisions), list(range(fights[0]["steps"])))
        self.assertRegex(summary["search_payload_sha256"], r"^[0-9a-f]{64}$")
        assert_memory_resolved(self, summary["memory_evidence"])
        print(json.dumps({"boss_panel_case": {"case_id": case_id, "outcome": fights[0]["outcome"],
                                              "memory_evidence": summary["memory_evidence"]}}, sort_keys=True))

    def test_value_arm_on_training_fights(self):
        root = entry._ROOT
        student = root / "artifacts/development/neural-combat/distill/train/s1-pilot/run-1/train"
        self.assertTrue((student / "summary.json").is_file(), f"missing native input {student}")
        recipe = root / "configs/neural/baalorlord-standard-gym-1.2.4/recipe.json"
        teachers = root / "configs/neural/search-teacher-gym-1.2.4/teachers-value.json"
        parent = Path(os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT", root / "artifacts"))
        with tempfile.TemporaryDirectory(prefix="teacher-entry-value-", dir=parent) as temp:
            output = Path(temp) / "value-s1-l100"
            self.assertEqual(entry.main([
                "--recipe", str(recipe), "--teachers", str(teachers), "--teacher", "value-s1-l100",
                "--train-sample", "2", "--seed", "2026112500", "--output", str(output), "--parallel", "2",
            ]), 0)
            summary = json.loads((output / "summary.json").read_text())
            decisions = self.read_rows(output / "decisions.jsonl")
        blend = summary["value_blend"]
        searched = [row for row in decisions if row["root"] == "searched"]
        self.assertGreater(len(searched), 0)
        self.assertEqual((blend["lambda"], blend["samples"], blend["value_samples"], blend["workers"]),
                         (1.0, 0, 32, 2))
        self.assertEqual(blend["searched_decisions"], len(searched))
        self.assertTrue(1 <= len(blend["model_loads"]) <= 2)
        telemetry = blend["telemetry"]
        self.assertEqual(telemetry["value_rows"], 32 * sum(len(row["values"]) for row in searched))
        self.assertEqual(telemetry["playout_simulations"], 0)
        self.assertTrue(all(row["simulations"] == 0 for row in searched))
        self.assertTrue(all(math.isfinite(mean) and -1 <= mean <= 1
                            for row in searched for mean, _ in row["values"].values()))
        self.assertRegex(summary["search_payload_sha256"], r"^[0-9a-f]{64}$")
        assert_memory_resolved(self, summary["memory_evidence"])
        print(json.dumps({"value_arm_training_fights": {
            "cpu_seconds_per_searched_decision": blend["search_cpu_seconds_per_searched_decision"],
            "model_loads": blend["model_loads"], "telemetry": telemetry,
            "memory_evidence": summary["memory_evidence"]}}, sort_keys=True))

    @staticmethod
    def read_rows(path):
        return [json.loads(line) for line in path.read_text().splitlines()]
