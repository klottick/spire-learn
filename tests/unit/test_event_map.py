"""Event map: log (event_name, player_choice) to Gym (event, stage, option), and stage option tables (stdlib only)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from spire_learn.neural.event_map import EventMap, EventMapError
from spire_learn.neural.run_record import ACCEPTED_HANDLER_EVENTS, FIRST_STAGE_CHOICES, ITEM_ROW_EVENTS, Option, RunStateRecord

ROOT = Path(__file__).resolve().parents[2]
MAP_PATH = ROOT / "configs/neural/run-decisions/event-map.json"
DESCRIPTOR = ROOT / "artifacts/development/neural-combat/gym-1.2.5/descriptors/standard-run-731fca0.json"


def record(**overrides) -> RunStateRecord:
    fields = dict(character="ironclad", ascension=20, act=2, floor=20, hp=60, max_hp=80, gold=100,
                  deck=(("bash", 0, 0), ("strike", 0, 0)), relics=("burning_blood",), potions=(None,),
                  keys=(False, False, False))
    fields.update(overrides)
    return RunStateRecord(**fields)


def rows_of(stage):
    return stage["options"] if isinstance(stage, dict) else stage


def write(directory: str, payload: dict) -> Path:
    path = Path(directory) / "map.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class EventMapTests(unittest.TestCase):
    def opts(self, *args, **kwargs):
        return self.event_map.options(*args, **kwargs)[0]

    @classmethod
    def setUpClass(cls):
        cls.event_map = EventMap.load(MAP_PATH)
        cls.raw = json.loads(MAP_PATH.read_text(encoding="utf-8"))

    @unittest.skipUnless(DESCRIPTOR.exists(), "Gym 1.2.5 run descriptor not present")
    def test_every_gym_event_is_in_descriptor_vocabulary(self):
        vocabulary = set(json.loads(DESCRIPTOR.read_text(encoding="utf-8"))["vocabularies"]["event"])
        gym_events = {entry["gym_event"] for entry in self.raw["events"].values()}
        self.assertTrue(gym_events)
        self.assertEqual(gym_events - vocabulary, set())

    def test_lookup_roundtrip(self):
        self.assertEqual(self.event_map.lookup("Big Fish", "Donut"), ("big_fish", 0, 1))
        self.assertEqual(self.event_map.lookup("Big Fish", "Box"), ("big_fish", 0, 2))
        self.assertEqual(self.event_map.lookup("Golden Idol", "Take Wound"), ("golden_idol", 0, 0))
        self.assertEqual(self.event_map.lookup("The Joust", "Bet on Owner"), ("joust", 0, "joust_owner"))
        self.assertIsNone(self.event_map.lookup("Big Fish", "No Such Choice"))
        self.assertIsNone(self.event_map.lookup("No Such Event", "Donut"))
        for event_name, entry in self.raw["events"].items():
            for player_choice, target in entry["choices"].items():
                expected = target["option"] if "option" in target else target["choice_kind"]
                self.assertEqual(self.event_map.lookup(event_name, player_choice),
                                 (entry["gym_event"], target["stage"], expected))

    def test_unknown_schema_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write(directory, {"schema": "spire-learn-event-map-v0", "events": {}})
            with self.assertRaises(EventMapError):
                EventMap.load(path)
            path = write(directory, {"events": {}})
            with self.assertRaises(EventMapError):
                EventMap.load(path)

    def test_options_apply_requires(self):
        fish = self.opts("big_fish", 0, record())
        self.assertEqual([option.extra for option in fish], [(0, 0), (0, 1), (0, 2)])
        self.assertEqual(fish[0], Option("event_option", "big_fish", extra=(0, 0)))
        # Beggar's Gave Gold row needs 75 gold, Leave is free.
        self.assertEqual([o.extra for o in self.opts("beggar", 0, record(gold=75))], [(0, 0), (0, 1)])
        self.assertEqual([o.extra for o in self.opts("beggar", 0, record(gold=74))], [(0, 1)])
        # Vampires: the Blood Vial row needs the relic.
        plain = [o.extra for o in self.opts("vampires", 0, record())]
        vial = [o.extra for o in self.opts("vampires", 0, record(relics=("blood_vial",)))]
        self.assertEqual(plain, [(0, 0), (0, 2)])
        self.assertEqual(vial, [(0, 0), (0, 1), (0, 2)])
        self.assertEqual(self.opts("big_fish", 9, record()), [])
        self.assertEqual(self.opts("no_such_event", 0, record()), [])

    def test_requires_keys_and_relic_absence(self):
        payload = {"schema": "spire-learn-event-map-v1", "events": {"E": {
            "gym_event": "e", "source": "x:1", "stages": {"0": [
                {"option": 0, "label": "gold", "requires": {"gold": 10}},
                {"option": 1, "label": "hp", "requires": {"hp": 50, "max_hp": 70}},
                {"option": 2, "label": "relic", "requires": {"relic": "vajra"}},
                {"option": 3, "label": "no relic", "requires": {"relic": "!vajra"}},
                {"option": 4, "label": "card", "requires": {"card": "bash"}}]},
            "choices": {}}}}
        with tempfile.TemporaryDirectory() as directory:
            event_map = EventMap.load(write(directory, payload))
            def extras(**kw):
                return [o.extra[1] for o in event_map.options("e", 0, record(**kw))[0]]
            self.assertEqual(extras(gold=10, hp=50, max_hp=70), [0, 1, 3, 4])
            self.assertEqual(extras(gold=9, hp=49, relics=("vajra",), deck=()), [2])
            payload["events"]["E"]["stages"]["0"][0]["requires"] = {"strength": 1}
            with self.assertRaises(EventMapError):
                EventMap.load(write(directory, payload))

    def test_choice_kind_events(self):
        self.assertEqual({entry["gym_event"] for entry in self.raw["events"].values()
                          if any("choice_kind" in row for row in rows_of(entry["stages"]["0"]))},
                         set(ACCEPTED_HANDLER_EVENTS) | set(ITEM_ROW_EVENTS))
        for event in sorted(ACCEPTED_HANDLER_EVENTS):
            options = self.opts(event, 0, record(gold=100, relics=("red_mask",)))
            self.assertTrue(options, event)
            for option in options:
                self.assertEqual(option.kind, "event_option")
                self.assertEqual(option.extra, (-1,))
                kind = option.ident.split(":", 1)
                self.assertEqual(kind[0], event)
                self.assertTrue(kind[1] in FIRST_STAGE_CHOICES or kind[1] == "leave", option.ident)
        joust = [o.ident for o in self.opts("joust", 0, record())]
        self.assertEqual(joust, ["joust:joust_murderer", "joust:joust_owner"])
        self.assertEqual([o.ident for o in self.opts("upgrade_shrine", 0, record())],
                         ["upgrade_shrine:shrine_upgrade", "upgrade_shrine:leave"])
        masked = [o.ident for o in self.opts("tomb_of_lord_red_mask", 0, record(relics=("red_mask",)))]
        self.assertEqual(masked, ["tomb_of_lord_red_mask:tomb_gold", "tomb_of_lord_red_mask:leave"])
        unmasked = [o.ident for o in self.opts("tomb_of_lord_red_mask", 0, record())]
        self.assertEqual(unmasked, ["tomb_of_lord_red_mask:tomb_offer_gold", "tomb_of_lord_red_mask:leave"])

    def test_item_row_events(self):
        options, approximate = self.event_map.options("we_meet_again", 0, record(gold=100))
        self.assertEqual(options, [
            Option("event_option", "we_meet_again:event_potion", extra=(-1,)),
            Option("event_option", "we_meet_again", extra=(0, 1)),
            Option("event_option", "we_meet_again:event_card", extra=(-1,)),
            Option("event_option", "we_meet_again", extra=(0, 3))])
        self.assertTrue(approximate)
        self.assertEqual([o.extra for o in self.opts("we_meet_again", 0, record(gold=49))], [(-1,), (-1,), (0, 3)])
        self.assertEqual([o.ident for o in self.opts("nloth", 0, record())], ["nloth:event_relic", "nloth:event_relic", "nloth"])
        self.assertEqual(self.event_map.lookup("WeMeetAgain", "Gave Potion"), ("we_meet_again", 0, "event_potion"))
        self.assertEqual(self.event_map.lookup("WeMeetAgain", "Gave Card"), ("we_meet_again", 0, "event_card"))
        self.assertEqual(self.event_map.lookup("WeMeetAgain", "Paid Gold"), ("we_meet_again", 0, 1))
        self.assertEqual(self.event_map.lookup("N'loth", "Traded Relic"), ("nloth", 0, "event_relic"))

    def test_designer_exclusive_groups(self):
        # Chosen in a group: that member stays, the other group collapses to its first member and is approximate.
        options, approximate = self.event_map.options("designer", 0, record(gold=200), chosen=3)
        self.assertEqual([o.extra[1] for o in options], [0, 3, 4, 5])
        self.assertTrue(approximate)
        # Without knowledge both groups collapse to their first member.
        options, approximate = self.event_map.options("designer", 0, record(gold=200))
        self.assertEqual([o.extra[1] for o in options], [0, 2, 4, 5])
        self.assertTrue(approximate)
        # Nothing hidden and nothing unstated: an exact table.
        options, approximate = self.event_map.options("big_fish", 0, record())
        self.assertEqual(len(options), 3)
        self.assertFalse(approximate)

    def test_audit_fixes(self):
        # Colosseum: stage 0 is one forced Slavers row, the logged choice is the stage-1 decision.
        self.assertEqual(self.event_map.lookup("Colosseum", "Fight"), ("colosseum", 1, 0))
        self.assertEqual(self.event_map.lookup("Colosseum", "Fought Nobs"), ("colosseum", 1, 1))
        self.assertEqual([o.extra for o in self.opts("colosseum", 1, record())], [(1, 0), (1, 1)])
        # Deck-dependent rows are approximate.
        for event, stage in (("designer", 0), ("upgrade_shrine", 0)):
            self.assertTrue(self.event_map.options(event, stage, record(gold=200))[1], event)
        options, approximate = self.event_map.options("designer", 0, record(gold=200), chosen=4)
        self.assertEqual([o.extra[1] for o in options], [0, 2, 4, 5])
        self.assertTrue(approximate)
        self.assertFalse(self.event_map.options("beggar", 0, record())[1])

    def test_sources_point_at_their_own_event_rows(self):
        expected = {"Back to Basics": "events.rs:9", "The Joust": "events.rs:10", "Upgrade Shrine": "events.rs:11",
                    "Purifier": "events.rs:12", "Golden Shrine": "events/shrines.rs:8",
                    "Match and Keep!": "events/shrines.rs:31", "Transmorgrifier": "events/shrines.rs:107",
                    "Wheel of Change": "events/shrines.rs:124"}
        for name, suffix in expected.items():
            self.assertTrue(self.raw["events"][name]["source"].endswith(suffix), name)

    def test_exclusive_groups_validated(self):
        def payload(groups):
            return {"schema": "spire-learn-event-map-v1", "events": {"E": {
                "gym_event": "e", "source": "x:1", "choices": {}, "stages": {"0": {
                    "options": [{"option": 0, "label": "a"}, {"option": 1, "label": "b"}], "exclusive": groups}}}}}
        with tempfile.TemporaryDirectory() as directory:
            EventMap.load(write(directory, payload([[0, 1]])))
            for bad in ([[0, 2]], [[0, 1], [1]]):
                with self.assertRaises(EventMapError):
                    EventMap.load(write(directory, payload(bad)))

    def test_every_choice_points_into_its_stage_table(self):
        for event_name, entry in self.raw["events"].items():
            self.assertTrue(entry["source"].count(":") >= 1, event_name)
            for player_choice, target in entry["choices"].items():
                rows = rows_of(entry["stages"][str(target["stage"])])
                if "option" in target:
                    self.assertIn(target["option"], [row["option"] for row in rows if "option" in row],
                                  (event_name, player_choice))
                else:
                    self.assertIn(target["choice_kind"], [row["choice_kind"] for row in rows if "choice_kind" in row],
                                  (event_name, player_choice))

    def test_dangling_choice_refused(self):
        payload = {"schema": "spire-learn-event-map-v1", "events": {"E": {
            "gym_event": "e", "source": "x:1", "stages": {"0": [{"option": 0, "label": "a"}]},
            "choices": {"c": {"stage": 0, "option": 5}}}}}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(EventMapError):
                EventMap.load(write(directory, payload))


if __name__ == "__main__":
    unittest.main()
