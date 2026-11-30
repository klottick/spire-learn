import unittest
from collections import Counter

from scripts.neural.run_policy_fixture_entry import build_rows
from spire_learn.neural.run_policy_features import V3FeatureVocab
from spire_learn.neural.run_record import V3_TYPES, Option, RunStateRecord


class RunPolicyFixtureTests(unittest.TestCase):
    def test_rows_are_deterministic_and_cover_v3_decisions(self):
        vocab = V3FeatureVocab((
            "bash", "strike", "defend", "anger", "cleave", "burning_blood",
            "anchor", "omamori", "coffee_dripper", "sozu", "fire_potion",
            "rest", "smith", "skip", "sapphire", "big_fish",
        ), ("boss_unknown", "guardian"))
        rows = build_rows(vocab)

        self.assertEqual(rows, build_rows(vocab))
        self.assertEqual(Counter(row.type for row in rows), dict.fromkeys(V3_TYPES, 5))
        for row in rows:
            with self.subTest(decision_type=row.type, floor=row.record.floor):
                self.assertEqual(row.record, RunStateRecord.from_json(row.record.to_json()))
                self.assertGreaterEqual(len(row.options), 2)
                self.assertTrue(any(vocab.name_id(option.ident) for option in row.options))
                for option in row.options:
                    self.assertEqual(option, Option.from_json(option.to_json()))
                    if row.type == "event":
                        self.assertTrue(option.extra)
                        self.assertTrue(all(type(value) is int for value in option.extra))
        unknown = {option.ident for row in rows for option in row.options
                   if not vocab.name_id(option.ident)}
        self.assertEqual(len(unknown), 3)
