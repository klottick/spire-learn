"""Compare synthetic logged histories with the public Gym counter conventions."""

import json
import unittest

from spire_learn.neural import run_policy_features, run_states
from tests.unit.test_expert_decisions import NAMES, ROOT

TABLE = ROOT / "configs/neural/run-decisions/counter-conventions.json"

# Each tuple describes the log lookup floor, reconstructed value and published value.
CASES = {
    "neows_lament": ("NeowsBlessing", ((1, 3, 3), (2, 2, 2), (4, 1, 1), (7, -2, -2))),
    "omamori": ("Omamori", ((1, 2, 2), (3, 1, 1), (5, 0, 0))),
    "girya": ("Girya", ((5, 0, 0), (6, 1, 1), (9, 2, 2), (12, 3, 3))),
    "ancient_tea_set": ("Ancient Tea Set", ((5, None, 0), (6, 1, 1), (7, None, 0))),
    "maw_bank": ("MawBank", ((5, None, 0), (10, 1, 1))),
    "nloths_hungry_face": ("NlothsMask", ((5, None, 0), (13, None, 1), (15, 1, 1))),
    "lizard_tail": ("Lizard Tail", ((1, None, 0), (7, None, 1))),
}


def _values(ident):
    run = {
        "damage_taken": [{"floor": floor} for floor in (1, 2, 6)],
        "campfire_choices": [{"floor": floor, "key": "LIFT"} for floor in (5, 8, 11)],
        "path_per_floor": list("MM??RM?R$?RTT?"),
        "floor_reached": 14,
        "relics_obtained": [{"floor": 13, "key": "Anchor"}],
        "item_purchase_floors": [9],
        "relic_stats": {"MawBank": 108, "Lizard Tail": 40},
    }
    relic, cases = CASES[ident]
    for floor, logged, published in cases:
        counters = run_states._relic_counters(run, floor, [relic], {relic: 0}, NAMES, (2, 4), [])
        if ident == "maw_bank":
            _, spent = run_states._maw_bank(run, floor, {relic: 0})
            if spent:
                counters[ident] = 1
        yield floor, logged, published, counters.get(ident)


class CounterConventionTests(unittest.TestCase):
    def test_each_candidate_convention_matches_log_rule(self):
        table = json.loads(TABLE.read_text())
        self.assertEqual(set(table), set(CASES))
        for ident, convention in table.items():
            matches = []
            for floor, logged, published, reconstructed in _values(ident):
                with self.subTest(relic=ident, floor=floor):
                    self.assertEqual(reconstructed, logged)
                    self.assertIn(published, convention["gym_values"])
                    matches.append(reconstructed == published)
            self.assertEqual(convention["shared"], all(matches), ident)

    def test_shared_counters_are_exactly_the_matching_candidates(self):
        matching = tuple(ident for ident in CASES
                         if all(reconstructed == published for _, _, published, reconstructed in _values(ident)))
        self.assertEqual(run_policy_features.SHARED_COUNTERS, matching)
