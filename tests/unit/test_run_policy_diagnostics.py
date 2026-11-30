"""Selection diagnostics with a dependency-free scorer."""
from contextlib import redirect_stderr
from dataclasses import replace
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.neural import run_policy_diagnostics_entry as entry
from spire_learn.neural.expert_decisions import DecisionRow
from spire_learn.neural.run_record import Option, RunStateRecord


def campfire(hp=19, floor=15, act=1, boss="hexaghost", split="selection"):
    state = RunStateRecord(character="ironclad", ascension=20, act=act, floor=floor, hp=hp,
                           max_hp=100, gold=0, deck=(), relics=(), potions=(), keys=(False,) * 3,
                           relic_counters=(), boss=boss)
    return DecisionRow("private-id", "ironclad", split, "campfire", floor, state,
                       (Option("rest_action", "smith"), Option("rest_action", "rest")), 0, 50, False, ())


class DiagnosticsTests(unittest.TestCase):
    def test_hp_band_edges(self):
        self.assertEqual([entry.hp_band(hp, 100) for hp in (19, 20, 39, 40, 59, 60, 79, 80)],
                         ["<20%", "20–40%", "20–40%", "40–60%", "40–60%", "60–80%", "60–80%", "≥80%"])

    def test_pre_boss_requires_matching_act_floor_and_type(self):
        for act, floor in ((1, 15), (2, 32), (3, 49)):
            row = campfire(act=act, floor=floor)
            self.assertTrue(entry.is_pre_boss(row))
            self.assertFalse(entry.is_pre_boss(replace(row, floor=floor - 1)))
            self.assertFalse(entry.is_pre_boss(replace(row, floor=floor + 1)))
            self.assertFalse(entry.is_pre_boss(replace(row, type="event")))
            self.assertFalse(entry.is_pre_boss(replace(row, state=replace(row.state, act=4))))

    def test_aggregates_include_other_legal_options_and_skip_other_splits(self):
        class Scorer:
            def scores(self, state, options, decision_type):
                if state.hp == 0:
                    raise AssertionError("scored an excluded row")
                return [1000, 1002, 1003][:len(options)]

        row = campfire()
        lift = replace(row, options=(*row.options, Option("rest_action", "lift")), chosen=1)
        guardian = campfire(hp=80, boss="the_guardian")
        rest_only = replace(guardian, options=guardian.options[1:])
        result = entry.diagnose(Scorer(), [row, lift, guardian, rest_only, replace(row, type="event"),
                                           campfire(hp=0, split="train"), campfire(hp=0, split="final")])
        self.assertEqual(result["campfire_rest_smith_gap"]["<20%"], {"rows": 2, "mean_gap": 2})
        self.assertEqual(result["campfire_rest_smith_gap"]["≥80%"], {"rows": 1, "mean_gap": 2})
        self.assertEqual(result["campfire_rest_smith_gap"]["20–40%"], {"rows": 0, "mean_gap": None})
        self.assertEqual(result["pre_boss_campfire_rest"]["hexaghost"]["<20%"],
                         {"rows": 2, "predicted_rest_count": 1, "logged_rest_count": 1,
                          "predicted_rest_rate": 0.5, "logged_rest_rate": 0.5})
        self.assertEqual(result["pre_boss_campfire_rest"]["the_guardian"]["≥80%"]["rows"], 2)
        self.assertEqual(result["decision_types"]["campfire"]["top1"], 0.25)
        self.assertEqual(result["decision_types"]["event"]["rows"], 1)
        self.assertAlmostEqual(result["decision_types"]["event"]["nll"], math.log1p(math.exp(2)))
        self.assertNotIn("private-id", json.dumps(result))

    def test_dataset_hash_uses_only_selection_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ironclad.jsonl"
            selected = json.dumps(campfire().to_json()) + "\n"
            path.write_text(selected)
            first = entry.read_selection(path)
            path.write_text(selected + '{"split":"final","type":"campfire"}\n'
                            + '{"split":"train","type":"campfire"}\n')
            self.assertEqual(entry.read_selection(path), first)
            self.assertEqual(first[0], [campfire()])

    def test_main_refuses_even_empty_existing_output_before_loading(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(io.StringIO()) as errors:
            with patch("spire_learn.neural.run_policy.load_run_policy") as load:
                self.assertEqual(entry.main(["--policy", "missing", "--dataset", "missing",
                                             "--output", directory]), 1)
            load.assert_not_called()
            self.assertIn("must be a new directory", errors.getvalue())
            self.assertEqual(list(Path(directory).iterdir()), [])
