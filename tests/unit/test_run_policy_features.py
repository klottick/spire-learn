"""Run-policy feature vocabulary, encoding and batching (stdlib)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from spire_learn.neural.expert_decisions import DecisionRow
from spire_learn.neural.run_policy_features import (
    PAD_ID, UNKNOWN_ID, FeatureVocab, SCALAR_WIDTH, collate, encode, encode_row, read_rows,
)
from spire_learn.neural.run_record import Option, RunStateRecord


def state(deck=(("strike", 0, 0),), relics=("burning_blood",), potions=(None, None, None), counters=(), **kw):
    fields = dict(character="ironclad", ascension=20, act=1, floor=3, hp=60, max_hp=80, gold=120,
                  deck=tuple(deck), relics=tuple(relics), potions=tuple(potions), keys=(False, True, False),
                  relic_counters=tuple(counters))
    fields.update(kw)
    return RunStateRecord(**fields)


def row(split="train", type="card_reward", idents=("anger", "cleave"), chosen=0, run_id="r1", **kw):
    options = tuple(Option("card", ident) for ident in idents)
    return DecisionRow(run_id=run_id, character="ironclad", split=split, type=type, floor=3,
                       state=kw.pop("state", state()), options=options, chosen=chosen,
                       run_floor_reached=kw.pop("floor_reached", 33), run_victory=kw.pop("victory", False), tags=())


class VocabTests(unittest.TestCase):
    def test_vocab_from_train_split_only(self):
        rows = [row("train", idents=("anger", "cleave")),
                row("selection", idents=("whirlwind", "anger")),
                row("final", idents=("barricade", "anger"))]
        vocab = FeatureVocab.build(rows)
        self.assertIn("anger", vocab.names)
        self.assertIn("cleave", vocab.names)
        self.assertNotIn("whirlwind", vocab.names)
        self.assertNotIn("barricade", vocab.names)
        self.assertEqual(vocab.name_id("anger") >= 2, True)
        self.assertEqual(vocab.name_id("whirlwind"), UNKNOWN_ID)
        self.assertEqual(PAD_ID, 1)
        # Deck, relic and potion names are in the vocabulary too; order does not change ids.
        again = FeatureVocab.build(list(reversed(rows)))
        self.assertEqual(vocab.to_json(), again.to_json())
        self.assertEqual(FeatureVocab.from_json(vocab.to_json()).to_json(), vocab.to_json())

    def test_unknown_ids_map_to_zero(self):
        vocab = FeatureVocab.build([row()])
        record = state(deck=(("mystery_card", 1, 0),), relics=("mystery_relic",), potions=("mystery_potion", None))
        encoded = encode(vocab, record, [Option("relic", "mystery_option")], "not_a_type")
        self.assertEqual(encoded["deck_ids"], [UNKNOWN_ID])
        self.assertEqual(encoded["relic_ids"], [UNKNOWN_ID])
        self.assertEqual(encoded["potion_ids"], [UNKNOWN_ID])
        self.assertEqual(encoded["option_ids"], [UNKNOWN_ID])
        self.assertEqual(encoded["type_id"], UNKNOWN_ID)
        # A kind the vocabulary does not know is unknown too, not an error.
        self.assertEqual(encode(vocab, record, [Option("brand_new", "x")], "card_reward")["option_kinds"], [UNKNOWN_ID])

    def test_boss_feature_encoded_and_unknown_distinct(self):
        rows = [row(state=state(boss="the_guardian")),
                row("selection", state=state(boss="hexaghost")),
                row("final", state=state(boss="slime_boss"))]
        vocab = FeatureVocab.build(rows)
        restored = FeatureVocab.from_json(vocab.to_json())

        def boss_id(boss):
            return encode(restored, state(boss=boss), [], "campfire")["boss_id"]

        known = boss_id("the_guardian")
        unknown = boss_id("boss_unknown")
        self.assertNotIn(known, (UNKNOWN_ID, PAD_ID, unknown))
        self.assertNotIn(unknown, (UNKNOWN_ID, PAD_ID))
        self.assertEqual(boss_id("boss_hidden"), unknown)
        self.assertEqual(boss_id("hexaghost"), UNKNOWN_ID)
        self.assertEqual(boss_id("slime_boss"), UNKNOWN_ID)
        self.assertEqual(collate([encode_row(restored, rows[0]), encode_row(restored, rows[1])])["boss_ids"],
                         [known, UNKNOWN_ID])
        self.assertEqual(vocab.to_json(), FeatureVocab.build(reversed(rows)).to_json())

    def test_known_type_and_kind_ids(self):
        vocab = FeatureVocab.build([row()])
        encoded = encode(vocab, state(), [Option("card", "anger")], "campfire")
        self.assertGreaterEqual(encoded["type_id"], 2)
        self.assertGreaterEqual(encoded["option_kinds"][0], 2)


class EncodeTests(unittest.TestCase):
    def test_shared_counter_and_count_scalar_layout(self):
        vocab = FeatureVocab.build([row()])
        plain = encode(vocab, state(), [Option("card", "anger")], "card_reward")["scalars"]
        self.assertEqual(len(plain), SCALAR_WIDTH)
        self.assertEqual(plain[0:4], [1.0, 0.0, 0.0, 0.0])  # act one-hot
        self.assertAlmostEqual(plain[4], 3 / 57)
        self.assertAlmostEqual(plain[5], 60 / 80)
        self.assertAlmostEqual(plain[6], 80 / 100)
        self.assertAlmostEqual(plain[7], 120 / 500)
        self.assertEqual(plain[8:11], [0.0, 1.0, 0.0])
        self.assertEqual(SCALAR_WIDTH, 20)
        self.assertEqual(plain[11:], [0.0] * 6 + [1 / 40, 1 / 30, 0.0])
        counted = state(relics=("burning_blood", "girya", "neows_lament", "omamori"),
                        potions=(None, "fire_potion", "block_potion", None),
                        counters=(("girya", 1), ("neows_lament", -2), ("omamori", 0), ("other_relic", 9)))
        self.assertEqual(encode(vocab, counted, [], "event")["scalars"][11:],
                         [-2 / 3, 1.0, 0.0, 1.0, 1 / 3, 1.0, 1 / 40, 4 / 30, 2 / 5])
        active = state(counters=(("neows_lament", 2), ("omamori", 1)))
        self.assertEqual(encode(vocab, active, [], "event")["scalars"][11:17],
                         [2 / 3, 1.0, 1 / 2, 1.0, 0.0, 0.0])
        other = encode(vocab, state(counters=(("other_relic", 9),)), [], "event")["scalars"]
        self.assertEqual(other, plain)

    def test_extras_and_upgrades(self):
        vocab = FeatureVocab.build([row()])
        options = [Option("event_option", "x", 0, (1, 2)), Option("event_option", "y", 0, (-1,)),
                   Option("card", "anger", 1)]
        encoded = encode(vocab, state(), options, "event")
        self.assertEqual(encoded["option_up"], [0, 0, 1])
        self.assertEqual(len(encoded["option_extra"][0]), len(encoded["option_extra"][1]))
        self.assertNotEqual(encoded["option_extra"][0], encoded["option_extra"][1])
        self.assertEqual(encoded["option_extra"][2], [0.0] * len(encoded["option_extra"][2]))

    def test_deck_upgrades_and_none_potions_dropped(self):
        vocab = FeatureVocab.build([row()])
        record = state(deck=(("strike", 0, 0), ("strike", 1, 0)), potions=(None, None))
        encoded = encode(vocab, record, [], "campfire")
        self.assertEqual(encoded["deck_up"], [0, 1])
        self.assertEqual(encoded["potion_ids"], [])

    def test_encode_pads_and_masks_options(self):
        vocab = FeatureVocab.build([row()])
        a = encode_row(vocab, row(idents=("anger", "cleave", "clash"), chosen=2))
        b = encode_row(vocab, row(idents=("anger",), chosen=0, state=state(deck=(), relics=(), potions=()),
                                  victory=True, floor_reached=57))
        batch = collate([a, b])
        self.assertEqual(batch["option_mask"], [[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
        self.assertEqual(batch["option_ids"][1][1:], [PAD_ID, PAD_ID])
        self.assertEqual(batch["option_kinds"][1][1:], [PAD_ID, PAD_ID])
        self.assertEqual(len(batch["option_extra"][1]), 3)
        self.assertEqual(batch["chosen"], [2, 0])
        self.assertEqual(batch["win"], [0.0, 1.0])
        self.assertAlmostEqual(batch["floors"][0], 33 / 57)
        self.assertEqual(batch["floors"][1], 1.0)
        # Empty deck, relics and potions still give one fully masked slot.
        self.assertEqual(batch["deck_mask"][1], [0.0] * len(batch["deck_mask"][1]))
        self.assertEqual(batch["relic_mask"][1], [0.0] * len(batch["relic_mask"][1]))
        self.assertGreaterEqual(len(batch["potion_ids"][1]), 1)
        self.assertEqual(len(batch["deck_ids"][0]), len(batch["deck_ids"][1]))

    def test_collate_empty_batch_is_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "empty batch"):
            collate([])

    def test_collate_without_targets(self):
        vocab = FeatureVocab.build([row()])
        batch = collate([encode(vocab, state(), [Option("card", "anger")], "card_reward")])
        self.assertNotIn("chosen", batch)


class ReadRowsTests(unittest.TestCase):
    def test_drops_final_and_non_strong_rows_while_reading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            good = row("train")
            selection = row("selection", run_id="r2")
            final = row("final", run_id="r3").to_json()
            final["state"] = "corrupt: a final row must never be parsed"
            shop = row("train", type="shop", run_id="r4").to_json()
            path.write_text("\n".join(json.dumps(x) for x in
                                      [good.to_json(), final, selection.to_json(), shop]) + "\n")
            rows = read_rows(path)
        self.assertEqual([r.run_id for r in rows], ["r1", "r2"])
        self.assertEqual({r.split for r in rows}, {"train", "selection"})

    def test_unknown_split_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            bad = row("train").to_json()
            bad["split"] = "holdout"
            path.write_text(json.dumps(bad) + "\n")
            with self.assertRaises(ValueError):
                read_rows(path)


if __name__ == "__main__":
    unittest.main()
