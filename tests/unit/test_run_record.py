"""Run-state record and option reader on a small synthetic Run descriptor (stdlib only)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from spire_learn.neural.run_record import OPTION_KINDS, Option, RunObservationReader, RunRecordError, RunStateRecord

VOCAB = {
    "card": ["padding", "bash", "defend", "strike", "pommel_strike", "anger"],
    "relic": ["padding", "burning_blood", "vajra", "pen_nib", "strawberry", "neows_lament", "omamori", "girya"],
    "potion": ["padding", "fire_potion", "block_potion"],
    "character": ["padding", "ironclad", "silent", "defect", "watcher"],
    "neow_reward": ["padding", "gold", "lament"],
    "event": ["padding", "big_fish", "upgrade_shrine", "joust", "falling", "we_meet_again", "nloth"],
    "room": ["padding", "map", "card_reward", "campfire", "event", "shop", "rewards", "treasure", "neow", "boss_relic_choice"],
    "map_kind": ["padding", "monster", "elite", "shop", "rest", "question", "treasure", "boss", "event"],
    "verb": ["padding", "move", "choose", "select", "confirm", "cancel"],
    "row_group": ["none", "player", "map_nodes", "permanent_cards", "offers", "selection"],
    "choice": ["padding", "card", "emerald", "event_option", "joust_continue", "leave", "proceed", "recall",
               "rest", "sapphire", "shrine_upgrade", "singing_bowl", "skip", "smith", "relic", "purge", "joust_murderer", "falling_lose", "confirm_skip", "cancel_skip",
               "event_potion", "event_card", "event_relic", "gold", "card_reward", "potion", "open_chest",
               "neow_blessing", "neow_lament"],
    "selection_operation": ["padding", "smith", "shop_purge"],
    "encounter": ["padding", "slime_boss", "hexaghost", "corrupt_heart"],
}
CAP = {"map_nodes": 4, "map_edges": 4, "permanent_cards": 6, "relics": 4, "potions": 4, "offers": 6,
       "selection": 4, "actions": 8}
FIELDS = {
    "context": ["character", "ascension", "act", "floor", "room_kind", "event_kind", "ruby", "sapphire", "emerald", "map_boss"],
    "player": ["hp", "max_hp", "gold"],
    "map_nodes": ["floor", "x", "y", "kind", "resolved_room", "burning", "visited", "revealed"],
    "map_edges": ["source_row", "target_row"],
    "current_node": ["row"],
    "permanent_cards": ["card_kind", "upgrades", "misc"],
    "relics": ["relic_kind", "visible_counter"],
    "potions": ["potion_kind"],
    "offers": ["choice_kind", "card_kind", "upgrades", "relic_kind", "event_stage", "event_option", "neow_reward"],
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
             room_kind=v("room", room), event_kind=v("event", event), ruby=0, sapphire=0, emerald=0,
             map_boss=v("encounter", "slime_boss"))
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

    def test_map_moves_are_action_and_target_row(self):
        b = base()
        for row, kind in enumerate(("monster", "elite", "shop", "rest")):
            b.row("map_nodes", row, floor=row, x=row, y=row, kind=v("map_kind", kind), burning=0, visited=0, revealed=1)
        other = b.action("choose", "offers", 0)  # not a move
        to_shop, to_elite = b.action("move", "map_nodes", 2), b.action("move", "map_nodes", 1)
        b.action("move", "player", 3)  # a move that is not a map node is not a map move
        self.assertEqual(self.reader.map_moves(b.obs, [to_elite, to_shop, other, 4]),
                         [(to_shop, 2), (to_elite, 1)])
        self.assertEqual(self.reader.map_moves(b.obs, [other]), [])

    def test_relic_counters_only_where_known(self):
        b = base()
        b.obs["relics_known"][1][1] = 1
        b.obs["relics_known"][0][1] = 0
        self.assertEqual(self.reader.relic_counters(b.obs), {"pen_nib": 7})
        self.assertEqual(self.reader.record(b.obs).relic_counters, (("pen_nib", 7),))
        b.obs["relics_known"][0][1] = 1
        self.assertEqual(self.reader.record(b.obs).relic_counters, (("burning_blood", 0), ("pen_nib", 7)))

    def test_record_json_without_relic_counters_loads(self):
        data = self.reader.record(base().obs).to_json()
        self.assertIn("relic_counters", data)
        del data["relic_counters"]
        self.assertEqual(RunStateRecord.from_json(data).relic_counters, ())

    def test_record_boss_roundtrip_and_legacy_json(self):
        record = self.reader.record(base().obs)
        data = record.to_json()
        self.assertEqual(data["boss"], "slime_boss")
        self.assertEqual(RunStateRecord.from_json(json.loads(json.dumps(data))), record)
        del data["boss"]
        self.assertEqual(RunStateRecord.from_json(data).boss, "boss_unknown")

    def test_reader_boss_from_map_boss(self):
        b = base()
        b.scalar("context", map_boss=v("encounter", "hexaghost"))
        self.assertEqual(self.reader.record(b.obs).boss, "hexaghost")

    def test_reader_boss_hidden_when_map_boss_unknown(self):
        b = base()
        b.obs["context_known"][FIELDS["context"].index("map_boss")] = 0
        self.assertEqual(self.reader.record(b.obs).boss, "boss_hidden")

    def test_reader_raises_on_known_but_unnamed_boss(self):
        b = base()
        b.scalar("context", map_boss=v("encounter", "padding"))
        with self.assertRaises(RunRecordError):
            self.reader.record(b.obs)

    def test_option_equality_ignores_action(self):
        # The live dispatch index is not part of an option's identity.
        live = Option("card", "anger", 1, action=3)
        self.assertEqual(live, Option("card", "anger", 1))
        self.assertEqual(hash(live), hash(Option("card", "anger", 1, action=7)))
        self.assertEqual([Option("skip", "skip"), live].index(Option("card", "anger", 1)), 1)
        self.assertNotEqual(live, Option("card", "anger", 0, action=3))
        self.assertEqual(live.action, 3)

    def test_options_card_reward(self):
        b = base("card_reward")
        i = b.offer(0, "card", card_kind=v("card", "pommel_strike"), upgrades=1)
        j = b.offer(1, "skip")
        legal = [i, j]
        self.assertEqual(self.reader.options(b.obs, legal),
                         [(i, Option("card", "pommel_strike", 1)), (j, Option("skip", "skip"))])

    def test_neow_card_choice_leave_is_the_skip_option(self):
        """Ruling Y: Neow's card choice offers ``leave`` (no ``skip``); the log path always emits skip."""
        b = base("card_reward")
        b.scalar("context", floor=0)
        cards = [b.offer(row, "card", card_kind=v("card", card))
                 for row, card in enumerate(("anger", "bash", "strike"))]
        leave = b.offer(3, "leave")
        options = self.reader.options(b.obs, cards + [leave])
        self.assertEqual(options[-1], (leave, Option("skip", "skip")))
        self.assertEqual([o.kind for _, o in options], ["card", "card", "card", "skip"])
        self.assertEqual(self.reader.decision_type(b.obs, cards + [leave]), "card_reward")

    def test_card_reward_singing_bowl_option(self):
        b = base("card_reward")
        card, bowl, skip = (b.offer(0, "card", card_kind=v("card", "anger")), b.offer(1, "singing_bowl"),
                            b.offer(2, "skip"))
        self.assertEqual([o for _, o in self.reader.options(b.obs, [card, bowl, skip])], [
            Option("card", "anger"), Option("singing_bowl", "singing_bowl"), Option("skip", "skip")])

    def test_unknown_strong_option_cells_raise(self):
        """Minor 9: an unpublished or padding ident or extra on a strong-boundary option is a fault."""
        def card_reward(**values):
            b = base("card_reward")
            return b, [b.offer(0, "card", **values), b.offer(1, "skip")]

        for values in ({}, {"card_kind": 0}):
            b, legal = card_reward(**values)
            with self.assertRaisesRegex(RunRecordError, "card"):
                self.reader.options(b.obs, legal)
        for room in ("boss_relic_choice", "treasure"):
            b = base(room)
            legal = [b.offer(0, "relic"), b.offer(1, "skip" if room == "boss_relic_choice" else "sapphire")]
            with self.assertRaisesRegex(RunRecordError, "relic"):
                self.reader.options(b.obs, legal)
        e = base("event", "big_fish")
        e.offer(0, "event_option", event_stage=0, event_option=1)
        e.offer(1, "event_option", event_stage=0)
        with self.assertRaisesRegex(RunRecordError, "event_option"):
            self.reader.options(e.obs, [0, 1])
        n = base("event")  # an event room whose event kind is unpublished
        n.offer(0, "event_option", event_stage=0, event_option=0)
        with self.assertRaisesRegex(RunRecordError, "event"):
            self.reader.options(n.obs, [0])
        s = base("campfire")
        s.scalar("selection_counts", operation=v("selection_operation", "smith"))
        s.row("selection", 0, source_group=v("row_group", "permanent_cards"), source_row=1, eligible=1, selected=0)
        pick = s.action("select", "selection", 0)
        s.obs["permanent_cards_known"][1][0] = 0
        with self.assertRaises(RunRecordError):
            self.reader.options(s.obs, [pick])

    def test_unknown_held_relic_raises(self):
        b = base()
        b.obs["relics_known"][1][0] = 0
        with self.assertRaisesRegex(RunRecordError, "relic"):
            self.reader.record(b.obs)
        b = base()
        b.obs["relics"][1][0] = 0  # padding
        with self.assertRaisesRegex(RunRecordError, "relic"):
            self.reader.record(b.obs)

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
        self.assertTrue(record.relic_counters)
        self.assertEqual(RunStateRecord.from_json(json.loads(json.dumps(record.to_json()))), record)
        option = Option("event_option", "x:y", 1, (-1, 2))
        self.assertEqual(Option.from_json(json.loads(json.dumps(option.to_json()))), option)

    def test_post_choice_screens_are_not_decisions(self):
        for event, choices in (("upgrade_shrine", ("leave",)), ("upgrade_shrine", ("proceed",)),
                               ("falling", ("leave",)), ("joust", ("leave",))):
            b = base("event", event)
            legal = [b.offer(row, choice) for row, choice in enumerate(choices)]
            self.assertIsNone(self.reader.decision_type(b.obs, legal), (event, choices))
            self.assertEqual(self.reader.options(b.obs, legal), [])
        for room, choice in (("campfire", "proceed"), ("card_reward", "confirm_skip"),
                             ("card_reward", "cancel_skip"), ("boss_relic_choice", "proceed")):
            b = base(room)
            legal = [b.offer(0, choice)]
            self.assertIsNone(self.reader.decision_type(b.obs, legal), (room, choice))

    def test_accepted_handler_first_stage_with_leave(self):
        b = base("event", "joust")
        bet, leave = b.offer(0, "joust_murderer"), b.offer(1, "leave")
        self.assertEqual(self.reader.decision_type(b.obs, [bet, leave]), "event")
        self.assertEqual([option for _, option in self.reader.options(b.obs, [bet, leave])], [
            Option("event_option", "joust:joust_murderer", extra=(-1,)), Option("event_option", "joust:leave", extra=(-1,))])
        f = base("event", "falling")
        lose = f.offer(0, "falling_lose")
        self.assertEqual(self.reader.decision_type(f.obs, [lose]), "event")

    def test_item_row_events_first_stage(self):
        b = base("event", "we_meet_again")
        potion, gold, card, attack = (b.offer(0, "event_potion"), b.offer(1, "event_option", event_stage=0, event_option=1),
                                      b.offer(2, "event_card"), b.offer(3, "event_option", event_stage=0, event_option=3))
        legal = [potion, gold, card, attack]
        self.assertEqual(self.reader.decision_type(b.obs, legal), "event")
        self.assertEqual([o for _, o in self.reader.options(b.obs, legal)], [
            Option("event_option", "we_meet_again:event_potion", extra=(-1,)),
            Option("event_option", "we_meet_again", extra=(0, 1)),
            Option("event_option", "we_meet_again:event_card", extra=(-1,)),
            Option("event_option", "we_meet_again", extra=(0, 3))])
        n = base("event", "nloth")
        first, second, leave = (n.offer(0, "event_relic"), n.offer(1, "event_relic"),
                                n.offer(2, "event_option", event_stage=0, event_option=2))
        self.assertEqual([o for _, o in self.reader.options(n.obs, [first, second, leave])], [
            Option("event_option", "nloth:event_relic", extra=(-1,)), Option("event_option", "nloth:event_relic", extra=(-1,)),
            Option("event_option", "nloth", extra=(0, 2))])
        done = base("event", "nloth")
        proceed = done.offer(0, "leave")
        self.assertIsNone(self.reader.decision_type(done.obs, [proceed]))

    def test_boss_relic_boundary(self):
        b = base("boss_relic_choice")
        relic, skip = b.offer(0, "relic", relic_kind=v("relic", "vajra")), b.offer(1, "skip")
        self.assertEqual(self.reader.decision_type(b.obs, [relic, skip]), "boss_relic")
        self.assertEqual(self.reader.options(b.obs, [relic, skip]),
                         [(relic, Option("relic", "vajra")), (skip, Option("skip", "skip"))])

    def test_smith_confirm_step_and_guards(self):
        def smith(eligible=1, selected=0, source_row=1):
            s = base("campfire")
            s.scalar("selection_counts", operation=v("selection_operation", "smith"))
            s.row("selection", 0, source_group=v("row_group", "permanent_cards"), source_row=source_row,
                  eligible=eligible, selected=selected)
            return s, s.action("select", "selection", 0)

        s, pick = smith()
        confirm = s.action("confirm")
        self.assertEqual(self.reader.decision_type(s.obs, [confirm]), None)
        self.assertEqual(self.reader.options(s.obs, [confirm]), [])
        self.assertEqual(self.reader.decision_type(s.obs, [pick, confirm]), "smith_target")
        for kwargs in ({"eligible": 0}, {"selected": 1}):
            s, pick = smith(**kwargs)
            self.assertIsNone(self.reader.decision_type(s.obs, [pick]), kwargs)
            self.assertEqual(self.reader.options(s.obs, [pick]), [])
        s, pick = smith(source_row=-1)
        s.obs["selection_known"][0][1] = 1
        self.assertIsNone(self.reader.decision_type(s.obs, [pick]))
        s, pick = smith()
        s.obs["selection_known"][0][1] = 0  # source_row unpublished
        self.assertIsNone(self.reader.decision_type(s.obs, [pick]))

    def test_unknown_deck_card_raises(self):
        b = base()
        b.obs["permanent_cards_known"][0][0] = 0
        with self.assertRaises(RunRecordError):
            self.reader.record(b.obs)

    def test_every_returned_option_kind_is_declared(self):
        seen = []
        named = {"card": {"card_kind": v("card", "anger")}, "relic": {"relic_kind": v("relic", "vajra")}}
        for room, choices in (("card_reward", ("card", "skip", "singing_bowl", "leave")),
                              ("campfire", ("rest", "smith", "recall")), ("treasure", ("relic", "sapphire")),
                              ("boss_relic_choice", ("relic", "skip")), ("rewards", ("emerald",))):
            b = base(room)
            legal = [b.offer(row, choice, **named.get(choice, {})) for row, choice in enumerate(choices)]
            seen += self.reader.options(b.obs, legal)
        m = base("map")
        m.row("map_nodes", 0, kind=v("map_kind", "shop"), x=0, y=0, burning=0, visited=0, revealed=1)
        seen += self.reader.options(m.obs, [m.action("move", "map_nodes", 0)])
        self.assertGreaterEqual(len(seen), 12)
        for _, option in seen:
            self.assertIn(option.kind, OPTION_KINDS)


if __name__ == "__main__":
    unittest.main()
