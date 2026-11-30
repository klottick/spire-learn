"""Run-state record and option reader on a small synthetic Run descriptor (stdlib only)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from spire_learn.neural.run_record import OPTION_KINDS, Option, RunObservationReader, RunStateRecord

VOCAB = {
    "card": ["padding", "bash", "defend", "strike", "pommel_strike", "anger"],
    "relic": ["padding", "burning_blood", "vajra", "pen_nib"],
    "potion": ["padding", "fire_potion", "block_potion"],
    "character": ["padding", "ironclad", "silent", "defect", "watcher"],
    "event": ["padding", "big_fish", "upgrade_shrine", "joust"],
    "room": ["padding", "map", "card_reward", "campfire", "event", "shop", "rewards", "treasure", "neow"],
    "map_kind": ["padding", "monster", "elite", "shop", "rest", "question", "treasure", "boss", "event"],
    "verb": ["padding", "move", "choose", "select", "confirm", "cancel"],
    "row_group": ["none", "player", "map_nodes", "permanent_cards", "offers", "selection"],
    "choice": ["padding", "card", "emerald", "event_option", "joust_continue", "leave", "proceed", "recall",
               "rest", "sapphire", "shrine_upgrade", "singing_bowl", "skip", "smith", "relic", "purge"],
    "selection_operation": ["padding", "smith", "shop_purge"],
}
CAP = {"map_nodes": 4, "map_edges": 4, "permanent_cards": 6, "relics": 4, "potions": 4, "offers": 6,
       "selection": 4, "actions": 8}
FIELDS = {
    "context": ["character", "ascension", "act", "floor", "room_kind", "event_kind", "ruby", "sapphire", "emerald"],
    "player": ["hp", "max_hp", "gold"],
    "map_nodes": ["floor", "x", "y", "kind", "resolved_room", "burning", "visited", "revealed"],
    "map_edges": ["source_row", "target_row"],
    "current_node": ["row"],
    "permanent_cards": ["card_kind", "upgrades", "misc"],
    "relics": ["relic_kind", "visible_counter"],
    "potions": ["potion_kind"],
    "offers": ["choice_kind", "card_kind", "upgrades", "relic_kind", "event_stage", "event_option"],
    "selection": ["source_group", "source_row", "eligible", "selected"],
    "selection_counts": ["operation"],
    "actions": ["verb", "source_group", "source_row"],
}
ARRAYS = {"map_nodes", "map_edges", "permanent_cards", "relics", "potions", "offers", "selection", "actions"}
DESCRIPTOR = {
    "tensors": [{"key": key, "fields": fields} for key, fields in FIELDS.items()],
    "vocabularies": VOCAB,
}


def v(vocabulary, name):
    return VOCAB[vocabulary].index(name)


class Boundary:
    """A blank public observation (all unknown) with setters."""

    def __init__(self):
        self.obs = {}
        for key, fields in FIELDS.items():
            if key in ARRAYS:
                rows, width = CAP[key], len(fields)
                self.obs[key] = [[0] * width for _ in range(rows)]
                self.obs[f"{key}_known"] = [[0] * width for _ in range(rows)]
                self.obs[f"{key}_occupied"] = [0] * rows
            else:
                width = 1 if key == "current_node" else len(fields)
                self.obs[key] = [0] * width
                self.obs[f"{key}_known"] = [0] * width
        self.n_actions = 0

    def scalar(self, key, **values):
        for name, value in values.items():
            column = FIELDS[key].index(name)
            self.obs[key][column] = value
            self.obs[f"{key}_known"][column] = 1
        return self

    def row(self, key, row, **values):
        self.obs[f"{key}_occupied"][row] = 1
        for name, value in values.items():
            column = FIELDS[key].index(name)
            self.obs[key][row][column] = value
            self.obs[f"{key}_known"][row][column] = 1
        return self

    def action(self, verb, group="none", source_row=0):
        index = self.n_actions
        self.n_actions += 1
        self.row("actions", index, verb=v("verb", verb), source_group=v("row_group", group), source_row=source_row)
        return index

    def offer(self, row, choice, **values):
        values.update(choice_kind=v("choice", choice))
        self.row("offers", row, **values)
        return self.action("choose", "offers", row)


def base(room="map", event="padding"):
    b = Boundary()
    b.scalar("context", character=v("character", "ironclad"), ascension=20, act=1, floor=5,
             room_kind=v("room", room), event_kind=v("event", event), ruby=0, sapphire=0, emerald=0)
    b.scalar("player", hp=60, max_hp=80, gold=123)
    for row, (card, up) in enumerate((("strike", 0), ("bash", 0), ("defend", 0))):
        b.row("permanent_cards", row, card_kind=v("card", card), upgrades=up, misc=0)
    b.row("relics", 0, relic_kind=v("relic", "burning_blood"), visible_counter=0)
    b.row("relics", 1, relic_kind=v("relic", "pen_nib"), visible_counter=7)
    b.row("potions", 0, potion_kind=v("potion", "fire_potion"))
    b.row("potions", 1)
    b.obs["potions_occupied"][1] = 0
    b.obs["potions_known"][2][0] = 0
    return b


class RunRecordTests(unittest.TestCase):
    reader = RunObservationReader(DESCRIPTOR)

    def test_record_reads_public_fields(self):
        b = base()
        b.scalar("context", sapphire=1)
        record = self.reader.record(b.obs)
        self.assertEqual(record.deck, (("bash", 0, 0), ("defend", 0, 0), ("strike", 0, 0)))
        self.assertEqual(record.keys, (False, True, False))
        self.assertEqual((record.character, record.ascension, record.act, record.floor), ("ironclad", 20, 1, 5))
        self.assertEqual((record.hp, record.max_hp, record.gold), (60, 80, 123))
        self.assertEqual(record.relics, ("burning_blood", "pen_nib"))

    def test_potions_padded_to_slots(self):
        b = base()
        b.obs["potions_known"][0][0] = b.obs["potions_known"][1][0] = 1
        self.assertEqual(self.reader.record(b.obs).potions, ("fire_potion", None))
        b.obs["potions_known"][2][0] = 1
        self.assertEqual(self.reader.record(b.obs).potions, ("fire_potion", None, None))

    def _map(self, unvisited_room):
        b = base()
        b.row("map_nodes", 0, floor=5, x=1, y=4, kind=v("map_kind", "monster"), resolved_room=v("map_kind", "monster"),
              burning=0, visited=1, revealed=1)
        b.row("map_nodes", 1, floor=6, x=1, y=5, kind=v("map_kind", "question"), resolved_room=unvisited_room,
              burning=0, visited=0, revealed=1)
        b.row("map_edges", 0, source_row=0, target_row=1)
        b.scalar("current_node", row=0)
        return b

    def test_map_allow_list_hides_unvisited_resolved_room(self):
        a, b = self._map(v("map_kind", "shop")), self._map(v("map_kind", "elite"))
        nodes = self.reader.map_nodes(a.obs)
        self.assertIn("resolved_room", nodes[0])
        self.assertEqual(nodes[0]["resolved_room"], "monster")
        self.assertNotIn("resolved_room", nodes[1])
        self.assertEqual(nodes[1]["kind"], "question")
        self.assertEqual(nodes, self.reader.map_nodes(b.obs))
        self.assertEqual(self.reader.record(a.obs), self.reader.record(b.obs))

    def test_map_edges_and_current_node(self):
        b = self._map(0)
        self.assertEqual(self.reader.map_edges(b.obs), [(0, 1)])
        self.assertEqual(self.reader.current_node(b.obs), 0)
        self.assertIsNone(self.reader.current_node(base().obs))

    def test_relic_counters_only_where_known(self):
        b = base()
        b.obs["relics_known"][1][1] = 1
        b.obs["relics_known"][0][1] = 0
        self.assertEqual(self.reader.relic_counters(b.obs), {"pen_nib": 7})

    def test_options_card_reward(self):
        b = base("card_reward")
        i = b.offer(0, "card", card_kind=v("card", "pommel_strike"), upgrades=1)
        j = b.offer(1, "skip")
        legal = [i, j]
        self.assertEqual(self.reader.options(b.obs, legal),
                         [(i, Option("card", "pommel_strike", 1)), (j, Option("skip", "skip"))])

    def test_options_campfire_and_keys(self):
        b = base("campfire")
        rest, smith, recall = b.offer(0, "rest"), b.offer(1, "smith"), b.offer(2, "recall")
        self.assertEqual(self.reader.options(b.obs, [rest, smith, recall]), [
            (rest, Option("rest_action", "rest")), (smith, Option("rest_action", "smith")),
            (recall, Option("key", "ruby"))])
        t = base("treasure")
        relic, key = t.offer(0, "relic", relic_kind=v("relic", "vajra")), t.offer(1, "sapphire")
        self.assertEqual(self.reader.decision_type(t.obs, [relic, key]), "sapphire")
        self.assertEqual(self.reader.options(t.obs, [relic, key]),
                         [(relic, Option("relic", "vajra")), (key, Option("key", "sapphire"))])

    def test_special_event_choice_kinds_map(self):
        b = base("event", "upgrade_shrine")
        up, leave = b.offer(0, "shrine_upgrade"), b.offer(1, "leave")
        self.assertEqual(self.reader.options(b.obs, [up, leave]), [
            (up, Option("event_option", "upgrade_shrine:shrine_upgrade", extra=(-1,))),
            (leave, Option("event_option", "upgrade_shrine:leave", extra=(-1,)))])

    def test_event_options_carry_stage_and_option(self):
        b = base("event", "big_fish")
        a = b.offer(0, "event_option", event_stage=0, event_option=2)
        self.assertEqual(self.reader.options(b.obs, [a]), [(a, Option("event_option", "big_fish", extra=(0, 2)))])

    def test_decision_type_routes(self):
        m = base("map")
        move = m.action("move", "map_nodes", 0)
        m.row("map_nodes", 0, floor=6, x=1, y=5, kind=v("map_kind", "elite"), burning=1, visited=0, revealed=1)
        self.assertEqual(self.reader.decision_type(m.obs, [move]), "map")
        self.assertEqual(self.reader.options(m.obs, [move]), [(move, Option("map_node", "elite", extra=(1, 5, 1)))])

        c = base("card_reward")
        card = c.offer(0, "card", card_kind=v("card", "anger"))
        self.assertEqual(self.reader.decision_type(c.obs, [card]), "card_reward")

        s = base("campfire")
        s.scalar("selection_counts", operation=v("selection_operation", "smith"))
        s.row("selection", 0, source_group=v("row_group", "permanent_cards"), source_row=1, eligible=1, selected=0)
        pick = s.action("select", "selection", 0)
        self.assertEqual(self.reader.decision_type(s.obs, [pick]), "smith_target")
        self.assertEqual(self.reader.options(s.obs, [pick]), [(pick, Option("deck_card", "bash", 0))])

        p = base("shop")
        purge = p.offer(0, "purge")
        self.assertIsNone(self.reader.decision_type(p.obs, [purge]))
        self.assertEqual(self.reader.options(p.obs, [purge]), [])

        e = base("rewards")
        em, proceed = e.offer(0, "emerald"), e.offer(1, "proceed")
        self.assertEqual(self.reader.decision_type(e.obs, [em, proceed]), "emerald_reward")
        self.assertEqual(self.reader.options(e.obs, [em, proceed]), [(em, Option("key", "emerald"))])

        first = base("event", "big_fish")
        f0 = first.offer(0, "event_option", event_stage=0, event_option=0)
        self.assertEqual(self.reader.decision_type(first.obs, [f0]), "event")
        later = base("event", "big_fish")
        l1 = later.offer(0, "event_option", event_stage=1, event_option=0)
        self.assertIsNone(self.reader.decision_type(later.obs, [l1]))
        joust = base("event", "joust")
        cont = joust.offer(0, "joust_continue")
        self.assertIsNone(self.reader.decision_type(joust.obs, [cont]))

    def test_json_round_trip(self):
        record = self.reader.record(base().obs)
        self.assertEqual(RunStateRecord.from_json(json.loads(json.dumps(record.to_json()))), record)
        option = Option("event_option", "x:y", 1, (-1, 2))
        self.assertEqual(Option.from_json(json.loads(json.dumps(option.to_json()))), option)

    def test_option_kinds_cover_emitted_kinds(self):
        self.assertIn("map_node", OPTION_KINDS)
        self.assertIn("deck_card", OPTION_KINDS)


if __name__ == "__main__":
    unittest.main()
