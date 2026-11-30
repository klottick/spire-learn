"""Expert decision rows rebuilt from run logs, on hand-written synthetic run files."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from pathlib import Path
import unittest

from spire_learn.neural import expert_decisions as ed
from spire_learn.neural import run_states as rs
from spire_learn.neural import standard_stream as ss
from spire_learn.neural.event_map import EventMap
from spire_learn.neural.run_record import Option, RunRecordError, RunStateRecord
from spire_learn.neural.standard_names import load_aliases

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "tests/fixtures/neural/runs"
NAMES = load_aliases(ROOT / "configs/neural/standard/name-aliases.json")
EVENTS = EventMap.load(ROOT / "configs/neural/run-decisions/event-map.json")

STARTER = ((("ascenders_bane", 0, 0), ("bash", 0, 0)) + (("defend", 0, 0),) * 4 + (("strike", 0, 0),) * 5)
SKIP = Option("skip", "skip")
BOWL = Option("singing_bowl", "singing_bowl")
RUBY = Option("key", "ruby")
SAPPHIRE = Option("key", "sapphire")


def _base():
    return json.loads((RUNS / "ironclad-base.json").read_text())


def _card(card, upgrades=0):
    return Option("card", card, upgrades)


def _rest(action):
    return Option("rest_action", action)


def _deck(*cards):
    return tuple(sorted(cards))


def _add_relic(run, name, floor):
    run["relics"].append(name)
    run["relics_obtained"].append({"floor": floor, "key": name})


def _decide(run):
    return ed.decisions(run, NAMES, EVENTS)


def _rows(run, kind, floor=None):
    strong, weak, _drops = _decide(run)
    return [r for r in strong + weak if r.type == kind and (floor is None or r.floor == floor)]


def _row(run, kind, floor):
    rows = _rows(run, kind, floor)
    if len(rows) != 1:
        raise AssertionError(f"{len(rows)} {kind} rows on floor {floor}: {_decide(run)[2]}")
    return rows[0]


def _drops(run, kind=None, floor=None):
    return [d for d in _decide(run)[2] if (kind is None or d.type == kind) and (floor is None or d.floor == floor)]


ENCOUNTER_MAP = json.loads((ROOT / "configs/neural/standard/encounter-map.json").read_text())["encounters"]


def _boss_fight(run, floor, enemies):
    run["damage_taken"].append({"floor": floor, "enemies": enemies, "damage": 0, "turns": 5})


class ActBossTest(unittest.TestCase):
    def test_act_boss_from_logged_boss_floor(self):
        run = {"damage_taken": []}
        for floor, enemies in ((16, "Hexaghost"), (33, "Collector"), (50, "Time Eater"), (51, "Donu and Deca")):
            _boss_fight(run, floor, enemies)
        self.assertEqual([ed.act_boss(run, act, ENCOUNTER_MAP) for act in (1, 2, 3, 4)],
                         ["hexaghost", "collector", "time_eater", "corrupt_heart"])
        self.assertEqual(ed.BOSS_FLOORS, {1: 16, 2: 33, 3: 50})
        self.assertEqual(ed.ACT4_BOSS, "corrupt_heart")
        # Floor 51 (the A20 second boss) is never read: with only it logged, act 3 is unknown.
        only51 = {"damage_taken": [{"floor": 51, "enemies": "Donu and Deca"}]}
        self.assertIsNone(ed.act_boss(only51, 3, ENCOUNTER_MAP))
        self.assertIsNone(ed.act_boss({"damage_taken": []}, 1, ENCOUNTER_MAP))

    def test_unmapped_log_boss_raises(self):
        run = {"damage_taken": [{"floor": 16, "enemies": "Not A Boss"}]}
        with self.assertRaises(RunRecordError):
            ed.act_boss(run, 1, ENCOUNTER_MAP)

    def test_card_reward_row_carries_act_boss(self):
        run = _base()
        self.assertEqual(_row(run, "card_reward", 1).state.boss, "boss_unknown")
        _boss_fight(run, 16, "Slime Boss")
        self.assertEqual(_row(run, "card_reward", 1).state.boss, "slime_boss")

    def test_floor0_rows_use_act_1_boss(self):
        run = _base()
        self.assertEqual(_row(run, "neow", 0).state.boss, "boss_unknown")
        calls = []

        def source(run, act):
            calls.append(act)
            return "hexaghost"

        self.assertEqual(ed.record_at(run, 0, NAMES, None, after_fight=False, boss_source=source).boss,
                         "hexaghost")
        self.assertEqual(calls, [1])
        _boss_fight(run, 16, "Slime Boss")
        self.assertEqual(_row(run, "neow", 0).state.boss, "slime_boss")
        calls.clear()
        self.assertEqual(ed.record_at(run, 0, NAMES, None, after_fight=False, boss_source=source).boss,
                         "slime_boss")
        self.assertEqual(calls, [])

    def test_boss_source_validated_and_act_range(self):
        for bad in ("", "not_an_encounter"):
            with self.assertRaises(RunRecordError):
                ed.record_at(_base(), 5, NAMES, None, after_fight=False, boss_source=lambda run, act: bad)
        with self.assertRaises(RunRecordError):
            ed.act_boss({"damage_taken": []}, 5, ENCOUNTER_MAP)

    def test_boss_source_used_only_when_unlogged(self):
        calls = []

        def source(run, act):
            calls.append(act)
            return "hexaghost"

        run = _base()
        record = ed.record_at(run, 5, NAMES, None, after_fight=False, boss_source=source)
        self.assertEqual((record.boss, calls), ("hexaghost", [1]))
        _boss_fight(run, 16, "Slime Boss")
        calls.clear()
        record = ed.record_at(run, 5, NAMES, None, after_fight=False, boss_source=source)
        self.assertEqual((record.boss, calls), ("slime_boss", []))
        record = ed.record_at(_base(), 5, NAMES, None, after_fight=False, boss_source=lambda run, act: None)
        self.assertEqual(record.boss, "boss_unknown")
        rows = ed.decisions(_base(), NAMES, EVENTS, boss_source=source)[0]
        self.assertTrue(rows and all(row.state.boss == "hexaghost" for row in rows))


class CardRewardTest(unittest.TestCase):
    def test_card_reward_row_state_and_options(self):
        run = _base()
        row = _row(run, "card_reward", 1)
        self.assertEqual(row.options, (_card("flex"), _card("havoc"), _card("anger"), SKIP))
        self.assertEqual(row.chosen, 2)
        # Deck and relics entering floor 1; HP and gold at the end of floor 1 (entry 0).
        self.assertEqual(row.state, RunStateRecord(
            character="ironclad", ascension=20, act=1, floor=1, hp=69, max_hp=75, gold=214, deck=STARTER,
            relics=("burning_blood",), potions=(None, None), keys=(False, False, False)))
        self.assertEqual((row.run_id, row.character, row.split), ("1000000001", "ironclad",
                                                                   ss.run_split("1000000001")))
        self.assertEqual((row.run_floor_reached, row.run_victory, row.tags), (12, False, ()))
        skipped = _row(run, "card_reward", 2)
        self.assertEqual(skipped.options, (_card("clash"), _card("rage"), _card("warcry"), SKIP))
        self.assertEqual(skipped.chosen, 3)
        # Floor 4: the Block Potion used in the fight is gone and the Strength Potion reward is not in yet.
        f4 = _row(run, "card_reward", 4)
        self.assertEqual((f4.state.hp, f4.state.gold, f4.state.potions), (50, 260, (None, None)))
        self.assertEqual(f4.state.deck, _deck(("anger", 0, 0), ("ascenders_bane", 0, 0), ("bash", 0, 0),
                                              *[("defend", 0, 0)] * 3, ("defend", 1, 0), *[("strike", 0, 0)] * 5))
        self.assertEqual(f4.chosen, 2)
        # Floor 7: the potions held after the fight; relics gained on the floor are not in.
        f7 = _row(run, "card_reward", 7)
        self.assertEqual(f7.state.potions, ("strength_potion", "fire_potion"))
        self.assertEqual(_row(run, "card_reward", 9).state.relics, ("burning_blood", "anchor"))

    def test_two_card_choices_same_floor_give_two_rows(self):
        run = _base()
        run["card_choices"].insert(5, {"floor": 9, "picked": "SKIP", "not_picked": ["Rage", "Flex"]})
        rows = _rows(run, "card_reward", 9)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].state, rows[1].state)
        self.assertEqual(rows[0].options, (_card("sword_boomerang"), _card("havoc"), _card("clothesline"), SKIP))
        self.assertEqual(rows[1].options, (_card("rage"), _card("flex"), SKIP))
        self.assertEqual((rows[0].chosen, rows[1].chosen), (2, 2))

    def test_out_of_pool_option_is_kept_and_counted(self):
        run = _base()
        run["card_choices"][3]["not_picked"] = ["Flex", "Blade Dance"]  # floor 7: a Silent card
        run["card_choices"][4]["not_picked"] = ["Swift Strike", "Havoc"]  # floor 9: colorless is in pool
        f7 = _row(run, "card_reward", 7)
        self.assertEqual(f7.options, (_card("flex"), _card("blade_dance"), _card("inflame"), SKIP))
        self.assertEqual(f7.tags, ("fit:out_of_pool",))
        self.assertEqual(_row(run, "card_reward", 9).tags, ())
        self.assertEqual(_row(run, "card_reward", 1).tags, ())

    def test_singing_bowl_option_when_held(self):
        run = _base()
        _add_relic(run, "Singing Bowl", 2)
        run["card_choices"][3]["picked"] = "Singing Bowl"  # floor 7: the offer was all three cards
        run["card_choices"][3]["not_picked"] = ["Inflame", "Flex", "Clash"]
        run["master_deck"].remove("Inflame")
        self.assertNotIn(BOWL, _row(run, "card_reward", 1).options)
        self.assertIn(BOWL, _row(run, "card_reward", 2).options)  # obtained on floor 2: available at its card reward
        f4 = _row(run, "card_reward", 4)
        self.assertEqual(f4.options, (_card("cleave"), _card("thunderclap"), _card("shrug_it_off"), SKIP, BOWL))
        self.assertEqual(f4.chosen, 2)
        f7 = _row(run, "card_reward", 7)
        self.assertEqual(f7.options, (_card("inflame"), _card("flex"), _card("clash"), SKIP, BOWL))
        self.assertEqual(f7.chosen, 4)

    def test_neow_card_choice_uses_starter_state(self):
        run = _base()
        run["neow_bonus"] = "THREE_CARDS"
        run["neow_bonus_log"]["goldGained"] = 0
        run["card_choices"].insert(0, {"floor": 0, "picked": "Flex", "not_picked": ["Havoc", "Clash"]})
        run["master_deck"].append("Flex")
        _boss_fight(run, 16, "Slime Boss")
        starter = RunStateRecord(character="ironclad", ascension=20, act=1, floor=0, hp=68, max_hp=75, gold=99,
                                 deck=STARTER, relics=("burning_blood",), potions=(None, None),
                                 keys=(False, False, False), boss="slime_boss")
        row = _row(run, "card_reward", 0)
        self.assertEqual(row.state, starter)
        self.assertEqual((row.options, row.chosen), ((_card("havoc"), _card("clash"), _card("flex"), SKIP), 2))
        self.assertEqual(ed.record_at(run, 0, NAMES, rs.run_history(run, NAMES), after_fight=False), starter)
        neow = _row(run, "neow", 0)
        self.assertEqual((neow.state, neow.options, neow.chosen), (starter, (Option("neow", "THREE_CARDS:NONE"),), 0))
        self.assertIn(("flex", 0, 0), _row(run, "card_reward", 1).state.deck)


def _with_boss_chest(run):
    """Floor 11 becomes act 1's boss chest (synthetic: path_per_floor is all run_states reads)."""
    run["path_per_floor"][10] = None
    run["campfire_choices"] = run["campfire_choices"][:1]
    run["master_deck"][run["master_deck"].index("Shrug It Off+1")] = "Shrug It Off"
    run["boss_relics"] = [{"picked": "Black Star", "not_picked": ["Sozu", "Runic Dome"]}]
    run["relics"].append("Black Star")
    return run


class OtherStrongTypesTest(unittest.TestCase):
    def test_boss_relic_row(self):
        run = _with_boss_chest(_base())
        row = _row(run, "boss_relic", 11)
        self.assertEqual(row.options, (Option("relic", "sozu"), Option("relic", "runic_dome"),
                                       Option("relic", "black_star"), SKIP))
        self.assertEqual(row.chosen, 2)
        self.assertEqual((row.state.act, row.state.floor, row.state.hp, row.state.gold), (1, 11, 45, 160))
        self.assertEqual(row.state.relics, ("burning_blood", "anchor"))
        self.assertEqual(_row(run, "card_reward", 1).state.act, 1)
        run["boss_relics"][0]["not_picked"] = ["Mystery Relic", "Sozu"]
        self.assertEqual([d.reason for d in _drops(run, "boss_relic")], ["unmapped_relic:Mystery Relic"])

    def test_campfire_options_derived(self):
        run = _base()
        row = _row(run, "campfire", 5)
        self.assertEqual((row.options, row.chosen), ((_rest("rest"), _rest("smith"), RUBY), 1))
        self.assertEqual((row.state.floor, row.state.hp, row.state.gold), (5, 50, 260))  # entering floor 5
        for relic in ("Girya", "Peace Pipe", "Shovel"):
            _add_relic(run, relic, 2)
        run["campfire_choices"][1] = {"floor": 11, "key": "PURGE", "data": "Strike_R"}
        run["master_deck"][run["master_deck"].index("Shrug It Off+1")] = "Shrug It Off"
        run["master_deck"].remove("Strike_R")
        everything = (_rest("rest"), _rest("smith"), _rest("lift"), _rest("toke"), _rest("dig"), RUBY)
        self.assertEqual(_row(run, "campfire", 5).options, everything)
        f11 = _row(run, "campfire", 11)
        self.assertEqual((f11.options, f11.chosen), (everything, 3))  # PURGE is Peace Pipe's toke
        # Girya with three lifts already taken offers no lift.
        record = _row(run, "campfire", 5).state
        self.assertNotIn(_rest("lift"), ed.campfire_options(record, NAMES, girya_lifts=3))
        self.assertIn(_rest("lift"), ed.campfire_options(record, NAMES, girya_lifts=2))
        # A logged choice the relics do not allow is dropped.
        run = _base()
        run["campfire_choices"][0] = {"floor": 5, "key": "DIG"}
        run["master_deck"][run["master_deck"].index("Bash+1")] = "Bash"
        self.assertEqual([d.reason for d in _drops(run, "campfire", 5)], ["campfire_option_unavailable"])

    def test_hammer_and_dripper_campfire_options(self):
        run = _base()
        _add_relic(run, "Fusion Hammer", 2)
        _add_relic(run, "Coffee Dripper", 2)
        run["campfire_choices"][0] = {"floor": 5, "key": "RECALL"}
        run["master_deck"][run["master_deck"].index("Bash+1")] = "Bash"
        row = _row(run, "campfire", 5)
        self.assertEqual((row.options, row.chosen), ((RUBY,), 0))
        self.assertFalse({_rest("rest"), _rest("smith")} & set(row.options))
        # The floor-11 SMITH contradicts Fusion Hammer: the campfire and its smith target drop.
        self.assertEqual([d.reason for d in _drops(run, floor=11)], ["campfire_option_unavailable"] * 2)
        self.assertEqual({d.type for d in _drops(run, floor=11)}, {"campfire", "smith_target"})

    def test_recall_sets_ruby_for_later_floors(self):
        run = _base()
        run["campfire_choices"][0] = {"floor": 5, "key": "RECALL"}
        run["master_deck"][run["master_deck"].index("Bash+1")] = "Bash"
        f5 = _row(run, "campfire", 5)
        self.assertEqual((f5.options[f5.chosen], f5.state.keys), (RUBY, (False, False, False)))
        self.assertEqual(_row(run, "card_reward", 4).state.keys, (False, False, False))
        self.assertEqual(_row(run, "card_reward", 7).state.keys, (True, False, False))
        f11 = _row(run, "campfire", 11)
        # The emerald key was taken on floor 10, before this rest site.
        self.assertEqual((f11.options, f11.chosen, f11.state.keys), ((_rest("rest"), _rest("smith")), 1,
                                                                     (True, False, True)))

    def test_sapphire_positive_and_negative_rows(self):
        run = _base()
        negative = _row(run, "sapphire", 8)  # a chest relic taken while the Sapphire Key was not held
        self.assertEqual((negative.options, negative.chosen), ((SAPPHIRE, Option("relic", "anchor")), 1))
        self.assertEqual((negative.state.floor, negative.state.relics), (8, ("burning_blood",)))
        self.assertEqual(_row(run, "card_reward", 10).state.keys, (False, False, False))  # emerald taken on 10
        self.assertEqual(ed.record_at(run, 12, NAMES, rs.run_history(run, NAMES), after_fight=False).keys,
                         (False, False, True))
        run["relics"].remove("Anchor")
        run["relics_obtained"] = []
        run["blue_key_relic_skipped_log"] = {"floor": 8, "relicID": "Anchor"}
        run["path_per_floor"][10] = "T"  # a second chest, after the key: no sapphire decision there
        run["campfire_choices"] = run["campfire_choices"][:1]
        run["master_deck"][run["master_deck"].index("Shrug It Off+1")] = "Shrug It Off"
        _add_relic(run, "Lantern", 11)
        positive = _row(run, "sapphire", 8)
        self.assertEqual((positive.options, positive.chosen), ((SAPPHIRE, Option("relic", "anchor")), 0))
        self.assertEqual(positive.state.keys, (False, False, False))
        self.assertEqual(_rows(run, "sapphire", 11), [])
        self.assertEqual(_row(run, "card_reward", 9).state.keys, (False, True, False))

    def test_smith_target_options_are_upgradable_cards(self):
        run = _base()
        row = _row(run, "smith_target", 5)
        self.assertEqual(row.options, (Option("deck_card", "anger"), Option("deck_card", "bash"),
                                       Option("deck_card", "defend"), Option("deck_card", "shrug_it_off"),
                                       Option("deck_card", "strike")))
        self.assertEqual(row.chosen, 1)
        self.assertEqual(row.state, _row(run, "campfire", 5).state)
        run["campfire_choices"][0]["data"] = "Inflame"  # not in the deck yet
        run["master_deck"][run["master_deck"].index("Bash+1")] = "Bash"
        run["master_deck"][run["master_deck"].index("Inflame")] = "Inflame+1"
        self.assertEqual([d.reason for d in _drops(run, "smith_target", 5)], ["deck_unrecoverable"])

    def test_smith_target_dedup(self):
        run = _base()
        run["card_choices"][0]["picked"] = "Searing Blow"
        run["card_choices"][1]["picked"] = "Searing Blow+1"
        run["master_deck"].remove("Anger")
        run["master_deck"] += ["Searing Blow", "Searing Blow+1"]
        f11 = _row(run, "smith_target", 11)
        cards = [(o.ident, o.upgrades) for o in f11.options]
        self.assertEqual(cards, sorted(set(cards)))  # one option per (card, upgrades)
        self.assertEqual(cards.count(("strike", 0)), 1)
        self.assertIn(("searing_blow", 0), cards)
        self.assertIn(("searing_blow", 1), cards)  # Searing Blow upgrades without limit
        self.assertNotIn(("bash", 1), cards)
        self.assertEqual(f11.options[f11.chosen], Option("deck_card", "shrug_it_off"))

    def test_event_row_uses_event_map(self):
        run = _base()
        row = _row(run, "event", 3)
        self.assertEqual(row.options, (Option("event_option", "upgrade_shrine:shrine_upgrade", extra=(-1,)),
                                       Option("event_option", "upgrade_shrine:leave", extra=(-1,))))
        self.assertEqual((row.chosen, row.tags), (0, ("event_options_unconditioned",)))  # shrine_upgrade needs an upgradable card
        self.assertEqual((row.state.floor, row.state.hp, row.state.gold), (3, 66, 230))  # entering floor 3
        run["event_choices"][0]["player_choice"] = "Danced"
        self.assertEqual([(d.reason, d.type, d.floor) for d in _drops(run, "event")],
                         [("event_unmapped:Upgrade Shrine", "event", 3)])
        run["event_choices"][0]["event_name"] = "Unknown Shrine"
        self.assertEqual([d.reason for d in _drops(run, "event")], ["event_unmapped:Unknown Shrine"])

    def test_event_options_from_table_and_requires(self):
        run = _base()
        run["event_choices"][0] = {"floor": 3, "event_name": "The Cleric", "player_choice": "Healed"}
        run["master_deck"][run["master_deck"].index("Defend_R+1")] = "Defend_R"
        heal, purify, leave = (Option("event_option", "cleric", extra=(0, i)) for i in range(3))
        self.assertEqual(_row(run, "event", 3).options, (heal, purify, leave))  # 230 gold
        run["gold_per_floor"][1] = 50  # entering floor 3 with 50 gold: purify (75) is not offered
        row = _row(run, "event", 3)
        self.assertEqual((row.options, row.chosen, row.tags), ((heal, leave), 0, ()))
        run["event_choices"][0]["player_choice"] = "Card Removal"
        self.assertEqual([d.reason for d in _drops(run, "event")], ["event_option_unavailable:The Cleric"])
        # A condition the map cannot state is not modelled; the row is tagged.
        run["event_choices"][0] = {"floor": 3, "event_name": "Accursed Blacksmith", "player_choice": "Rummage"}
        row = _row(run, "event", 3)
        self.assertEqual(len(row.options), 3)
        self.assertEqual((row.chosen, row.tags), (1, ("event_options_unconditioned",)))


class DropsAndHistoryTest(unittest.TestCase):
    def test_unrebuildable_floor_is_dropped_with_run_states_reason(self):
        run = _base()
        run["master_deck"].append("Carnage")  # in the final deck, never recorded as obtained
        strong, _weak, drops = _decide(run)
        self.assertEqual(strong, [])
        self.assertEqual({d.reason for d in drops}, {"deck_unrecoverable"})
        self.assertEqual({d.type for d in drops}, {"card_reward", "campfire", "smith_target", "event", "sapphire",
                                                   "shop_buy", "shop_purge"})
        run = _base()
        run["card_choices"][4]["picked"] = "Mystery Card"  # floor 9
        run["master_deck"][run["master_deck"].index("Clothesline")] = "Mystery Card"
        self.assertEqual([(d.reason, d.floor) for d in _drops(run, "card_reward")],
                         [("unmapped_card:Mystery Card", 9), ("unmapped_card:Mystery Card", 10)])
        self.assertEqual(len(_rows(run, "card_reward")), 4)

    def test_upgrade_ambiguity_checked_on_campfire_floor(self):
        # As in run_states' two-upgrade-histories case: entering floor 8, a campfire, the two
        # Searing Blows are +1/+1 or +0/+2. Floor 8 is not a fight floor.
        run = _base()
        run["card_choices"][0]["picked"] = "Searing Blow"
        run["card_choices"][1]["picked"] = "Searing Blow"
        run["master_deck"].remove("Anger")
        run["master_deck"].append("Searing Blow+1")
        for card in ("Bash", "Shrug It Off", "Defend_R"):
            run["master_deck"][run["master_deck"].index(card + "+1")] = card
        run["event_choices"] = [{"floor": 3, "event_name": "Upgrade Shrine", "player_choice": "Upgraded",
                                 "cards_upgraded": ["Searing Blow"]}]
        run["campfire_choices"] = [{"floor": 5, "key": "SMITH", "data": "Searing Blow"},
                                   {"floor": 8, "key": "SMITH", "data": "Searing Blow"},
                                   {"floor": 11, "key": "PURGE", "data": "Searing Blow"}]
        run["path_per_floor"][7] = "R"
        run["relics"].remove("Anchor")
        run["relics_obtained"] = []
        self.assertNotIn(8, rs.run_history(run, NAMES).deck.ambiguous_floors)  # fight floors only
        self.assertIn(8, rs.run_history(run, NAMES, floors=[8]).deck.ambiguous_floors)
        self.assertEqual([d.reason for d in _drops(run, "campfire", 8)], ["deck_unrecoverable"])
        self.assertIsInstance(_row(run, "campfire", 5), ed.DecisionRow)

    def test_state_at_unchanged(self):
        # Captured from state_at before the _state_entering refactor (main 7197ac3).
        base = _base()
        f4 = next(f for f in rs.fight_floors(base) if f.floor == 4)
        self.assertEqual(rs.state_at(base, f4, NAMES), rs.FightState(
            run_id="1000000001", character="ironclad", floor=4, act=1, room_kind="elite", enemies="Gremlin Nob",
            deck=[{"card": c, "upgrades": u, "misc": 0} for c, u in
                  [("anger", 0), ("ascenders_bane", 0), ("bash", 0), ("defend", 0), ("defend", 0), ("defend", 0),
                   ("defend", 1)] + [("strike", 0)] * 5],
            relics=["burning_blood"], relic_counters={}, bottled_cards={}, potions=["block_potion"], hp=66,
            max_hp=75, gold=230, burning=False, won=True, tags=[]))
        states = []
        for run in _state_at_variants():
            for fight in rs.fight_floors(run):
                states.append(dataclasses.asdict(rs.state_at(run, fight, NAMES)))
        digest = hashlib.sha256(json.dumps(states, sort_keys=True).encode()).hexdigest()
        self.assertEqual((digest, len(states)),
                         ("6e193535cb8c77b74c4ce65402a06af2b9da5e0b6c18f3c49b85b4217cc4b269", 42))


def _state_at_variants():
    base = _base()
    yield base
    run = copy.deepcopy(base)
    del run["potion_use_per_floor"], run["potion_discard_per_floor"]
    yield run
    run = copy.deepcopy(base)
    _add_relic(run, "Potion Belt", 8)
    run["potions_obtained"] += [{"floor": 9, "key": "Weak Potion"}, {"floor": 9, "key": "FearPotion"}]
    yield run
    run = copy.deepcopy(base)
    _add_relic(run, "Empty Cage", 8)
    run["master_deck"].remove("Anger")
    run["master_deck"].remove("Strike_R")
    yield run
    run = copy.deepcopy(base)
    _add_relic(run, "Bottled Flame", 8)
    run["relic_stats"] = {"Bottled Flame": "Pommel Strike"}
    yield run
    run = copy.deepcopy(base)
    run["master_deck"].append("Carnage")
    yield run


class WeakRowsAndJsonTest(unittest.TestCase):
    def test_shop_rows_are_positive_only(self):
        run = _base()
        buys = _rows(run, "shop_buy", 6)
        self.assertEqual([(r.options, r.chosen) for r in buys],
                         [((Option("shop_card", "pommel_strike"),), 0), ((Option("shop_potion", "fire_potion"),), 0)])
        self.assertEqual(buys[0].state.floor, 6)
        self.assertEqual(buys[0].state.gold, 260)  # entering the shop
        purge = _row(run, "shop_purge", 6)
        self.assertEqual((purge.options, purge.chosen), ((Option("purge", "strike"),), 0))
        strong, weak, _drops = _decide(run)
        self.assertEqual({r.type for r in strong}, {"card_reward", "campfire", "smith_target", "event", "sapphire"})
        self.assertEqual({r.type for r in weak}, {"neow", "shop_buy", "shop_purge"})
        self.assertEqual([r.floor for r in strong], sorted(r.floor for r in strong))

    def test_decision_row_json_round_trip(self):
        run = _base()
        _add_relic(run, "Potion Belt", 2)
        strong, weak, _drops = _decide(run)
        for row in strong + weak:
            data = json.loads(json.dumps(row.to_json()))
            self.assertEqual(ed.DecisionRow.from_json(data), row)
        self.assertEqual(_row(run, "card_reward", 7).state.potions, ("strength_potion", "fire_potion", None, None))


class FixRoundOneTest(unittest.TestCase):
    """Relic counters in the record, tags instead of drops for unlogged counters and bottles, and review fixes."""

    def test_record_carries_reconstructed_relic_counters(self):
        run = _base()
        _add_relic(run, "Girya", 2)
        _add_relic(run, "Ancient Tea Set", 2)
        run["relics"].insert(1, "NeowsBlessing")
        run["neow_bonus_log"]["relicsObtained"] = ["NeowsBlessing"]
        run["campfire_choices"][1] = {"floor": 11, "key": "LIFT", "data": "1"}
        run["master_deck"][run["master_deck"].index("Shrug It Off+1")] = "Shrug It Off"
        f5 = _row(run, "campfire", 5)  # entering 5: four fights done, so Neow's Lament is spent
        self.assertEqual(f5.state.relic_counters, (("girya", 0), ("neows_lament", -2)))
        # Entering floor 11 the tea set is not armed: the floor-5 rest armed it for the floor-7 fight.
        self.assertEqual(_row(run, "campfire", 11).state.relic_counters, (("girya", 0), ("neows_lament", -2)))
        # After the floor-1 fight its first charge is used; entering floor 1 all three remain.
        self.assertEqual(_row(run, "card_reward", 1).state.relic_counters, (("neows_lament", 2),))
        self.assertEqual(ed.record_at(run, 1, NAMES, None, after_fight=False).relic_counters,
                         (("neows_lament", 3),))
        # A card reward after a fight that followed a rest: the tea set fired in that fight.
        self.assertEqual(_row(run, "card_reward", 7).state.relic_counters, (("girya", 0), ("neows_lament", -2)))
        self.assertEqual(ed.record_at(run, 7, NAMES, None, after_fight=False).relic_counters,
                         (("ancient_tea_set", 1), ("girya", 0), ("neows_lament", -2)))
        self.assertEqual(_row(run, "card_reward", 1).tags, ())

    def test_unlogged_counter_is_tagged_not_dropped(self):
        run = _base()
        _add_relic(run, "Lizard Tail", 2)
        run["relic_stats"] = {"Lizard Tail": 37}  # fired on an unrecorded floor
        f7 = _row(run, "card_reward", 7)
        self.assertIn("relic_counter_unknown:lizard_tail", f7.tags)
        self.assertIn("lizard_tail", f7.state.relics)
        self.assertNotIn("lizard_tail", dict(f7.state.relic_counters))
        self.assertEqual([d.reason for d in _drops(run)], [])
        self.assertNotIn("relic_counter_unknown:lizard_tail", _row(run, "card_reward", 2).tags)  # not yet held
        fight = next(f for f in rs.fight_floors(run) if f.floor == 7)
        self.assertEqual(rs.state_at(run, fight, NAMES).reason, "relic_counter_unrecorded")  # fight path unchanged

    def test_counters_the_log_never_records_are_tagged_unknown(self):
        run = _base()
        _add_relic(run, "Pen Nib", 2)
        f4 = _row(run, "card_reward", 4)
        self.assertEqual((f4.state.relic_counters, f4.tags), ((), ("relic_counter_unknown:pen_nib",)))

    def test_missing_bottle_card_is_tagged_not_dropped(self):
        run = _base()
        _add_relic(run, "Bottled Flame", 8)  # relic_stats does not name the card
        f9 = _row(run, "card_reward", 9)
        self.assertEqual(f9.tags, ("bottle_card_unknown:bottled_flame",))
        self.assertIn("bottled_flame", f9.state.relics)
        fight = next(f for f in rs.fight_floors(run) if f.floor == 9)
        self.assertEqual(rs.state_at(run, fight, NAMES).reason, "bottle_card_missing")

    def test_singing_bowl_gained_on_the_floor_is_offered_whatever_the_pick(self):
        run = _base()
        _add_relic(run, "Singing Bowl", 4)  # a floor-4 reward: available at that card reward
        f4 = _row(run, "card_reward", 4)
        self.assertEqual(f4.options[-1], BOWL)
        self.assertEqual(f4.options[f4.chosen], _card("shrug_it_off"))
        self.assertNotIn("singing_bowl", f4.state.relics)
        # A Singing Bowl pick with no bowl held or gained there is a drop.
        run = _base()
        run["card_choices"][3]["picked"] = "Singing Bowl"
        run["card_choices"][3]["not_picked"] = ["Inflame", "Flex", "Clash"]
        run["master_deck"].remove("Inflame")
        self.assertEqual([(d.reason, d.floor) for d in _drops(run, "card_reward")],
                         [("card_reward_option_unavailable", 7)])

    def test_zero_hp_at_the_end_of_a_floor_is_hp_unrecorded(self):
        run = _base()
        run["card_choices"].append({"floor": 12, "picked": "SKIP", "not_picked": ["Flex"]})
        self.assertEqual([d.reason for d in _drops(run, "card_reward", 12)], ["hp_unrecorded"])
        run["current_hp_per_floor"][11] = -1
        with self.assertRaises(ValueError):
            _decide(run)

    def test_used_gained_potion_keeps_the_held_duplicate(self):
        run = _base()  # floor 3 (an event): a Block Potion held on entry, another gained there and used there
        run["event_choices"][0]["potions_obtained"] = ["Block Potion"]
        run["potion_use_per_floor"][2] = ["Block Potion"]
        run["card_choices"].insert(2, {"floor": 3, "picked": "SKIP", "not_picked": ["Flex"]})
        self.assertEqual(_row(run, "card_reward", 3).state.potions, ("block_potion", None))


class PickupDeltaTest(unittest.TestCase):
    def test_pickup_deltas_applied_only_for_same_floor_relics_at_card_reward(self):
        run = _base()
        _add_relic(run, "Strawberry", 4)
        _add_relic(run, "Old Coin", 4)
        _add_relic(run, "Ceramic Fish", 4)
        _add_relic(run, "Mango", 2)
        _add_relic(run, "Pear", 4)
        run["event_choices"].append({"floor": 4, "event_name": "Big Fish", "relics_obtained": ["Pear"]})
        run["gold_per_floor"][3] = 560

        row = _row(run, "card_reward", 4)
        self.assertEqual((row.state.hp, row.state.max_hp, row.state.gold), (43, 68, 260))
        self.assertIn("mango", row.state.relics)
        entering = ed.record_at(run, 5, NAMES, None, after_fight=False)
        self.assertEqual((entering.hp, entering.max_hp, entering.gold), (50, 75, 560))
        self.assertEqual(ed.pickup_delta("ceramic_fish"), {"max_hp": 0, "hp": 0, "gold": 0})


    def test_pickup_effects_with_blockers_and_variable_healing(self):
        # (held relics, pickup, end-of-floor (hp, max_hp, gold), reconstructed resources, HP bounded)
        cases = (
            (("Mark of the Bloom",), "Strawberry", (50, 82, 260), (50, 75, 260), False),
            (("Ectoplasm", "Bloody Idol"), "Old Coin", (50, 75, 260), (50, 75, 260), False),
            ((), "Lee's Waffle", (82, 82, 260), (75, 75, 260), True),
            (("Mark of the Bloom",), "Lee's Waffle", (50, 82, 260), (50, 75, 260), False),
            (("Bloody Idol",), "Old Coin", (55, 75, 560), (55, 75, 260), True),
            (("Bloody Idol", "Mark of the Bloom"), "Old Coin", (50, 75, 560), (50, 75, 260), False),
            ((), "Tiny House", (55, 80, 310), (55, 80, 310), False),
            ((), "Strawberry", (7, 82, 260), None, False),
        )
        for held, pickup, end, expected, bounded in cases:
            with self.subTest(held=held, pickup=pickup):
                run = _base()
                for name in held:
                    _add_relic(run, name, 2)
                _add_relic(run, pickup, 4)
                run["current_hp_per_floor"][3], run["max_hp_per_floor"][3], run["gold_per_floor"][3] = end
                if expected is None:
                    self.assertEqual([drop.reason for drop in _drops(run, "card_reward", 4)],
                                     ["reward_pickup_resources_invalid"])
                    continue
                row = _row(run, "card_reward", 4)
                self.assertEqual((row.state.hp, row.state.max_hp, row.state.gold), expected)
                self.assertEqual("reward_pickup_hp_bounded" in row.tags, bounded)


if __name__ == "__main__":
    unittest.main()
