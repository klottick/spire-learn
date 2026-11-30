"""The live checks' log-convention logic on synthetic boundaries (stdlib only; the native routes use the same code).

``ParityTrace`` and ``log_emittable`` live in ``tests.integration.test_live_reader_native`` (``--live-reader-check``)
and are reused by the stage-1 parity run in ``tests.integration.test_full_run_native`` (``--full-run-native``).
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import contextlib
import io
import unittest

from spire_learn.neural.run_record import Option, RunObservationReader
from tests.integration import test_full_run_native as full_native
from tests.integration.test_full_run_native import _lament_action, _parity_runs
from tests.integration.test_live_reader_native import Checker
from tests.integration.test_live_reader_native import (
    ParityTrace,
    _expected_floor0,
    _floor0_diff,
    log_emittable,
    log_emittable_sets,
)
from tests.unit.test_run_record import DESCRIPTOR, base, v

READER = RunObservationReader(DESCRIPTOR)


class NativeInputTests(unittest.TestCase):
    def test_explicit_sweep_warns_for_each_uncovered_family(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            full_native._warn_uncovered_parity(None, {"relic_pickup": 0, "shared_counter": 0})
            self.assertEqual(stderr.getvalue(), "")
            full_native._warn_uncovered_parity("8:4", {"relic_pickup": 0, "shared_counter": 0})
        self.assertIn("relic_pickup", stderr.getvalue())
        self.assertIn("shared_counter", stderr.getvalue())

    def test_boss_parity_checks_the_fought_encounter_by_act(self):
        checker = Checker(None, "ironclad", None)
        checker.traces.append(ParityTrace("synthetic", relics_at_card_reward=False))
        checker.reader = SimpleNamespace(
            _scalar=lambda obs, group, field: obs.get(field), _known_name=READER._known_name,
        )
        before = {"act": 1, "floor": 16, "combats_settled": 8}
        after = {**before, "combats_settled": 9, "last_encounter": v("encounter", "hexaghost")}
        checker.observe_step(before)
        checker.observe_step(after)
        checker.observe_step({**after, "combats_settled": 10, "last_encounter": v("encounter", "slime_boss")})
        record = replace(READER.record(base().obs), boss="hexaghost")
        checker._check_boss(replace(record, boss="boss_hidden"))
        checker._check_boss(replace(record, act=2))
        checker._check_boss(record)
        checker._check_boss(replace(record, boss="slime_boss"))
        self.assertEqual(checker.traces[-1].checked["boss"], 2)
        self.assertEqual(len(checker.traces[-1].failures), 1)
        self.assertIn("hexaghost", checker.traces[-1].failures[0])



def boundary(room, floor, *, hp=60, max_hp=80, gold=100, vajra=False, relic="vajra", offers=(), move=False):
    """A boundary on ``floor`` offering ``offers`` (choice kinds); returns (observation, legal)."""
    b = base(room)
    b.scalar("context", floor=floor)
    b.scalar("player", hp=hp, max_hp=max_hp, gold=gold)
    if vajra:
        b.row("relics", 2, relic_kind=v("relic", relic))
    legal = []
    for row, choice in enumerate(offers):
        values = {"card_kind": v("card", "anger")} if choice == "card" else {}
        if choice == "relic":
            values = {"relic_kind": v("relic", relic)}
        legal.append(b.offer(row, choice, **values))
    if move:
        b.row("map_nodes", 0, floor=floor + 1, x=0, y=floor + 1, kind=v("map_kind", "monster"), burning=0,
              visited=0, revealed=1)
        legal.append(b.action("move", "map_nodes", 0))
    return b.obs, legal


def play(trace, steps):
    """``steps``: (observation, legal, position of the move played in ``legal``)."""
    for observation, legal, position in steps:
        trace.add(READER, observation, legal, legal[position])
    trace.check()
    return trace


def elite_floor(order, *, relic_hp=7, relic="vajra"):
    """Floor 0 map, then an elite floor 1 whose rewards are taken in ``order`` (gold, card, relic), then a map."""
    gold, hp, max_hp, vajra = 100, 60, 80, False
    steps = [(*boundary("map", 0, move=True), 0)]
    left = ["gold", "relic", "card_reward"]
    for item in order:
        offers = left + ["proceed"]
        steps.append((*boundary("rewards", 1, hp=hp, max_hp=max_hp, gold=gold, vajra=vajra, relic=relic, offers=offers),
                      offers.index("card_reward" if item == "card" else item)))
        if item == "card":
            steps.append((*boundary("card_reward", 1, hp=hp, max_hp=max_hp, gold=gold, vajra=vajra,
                                    offers=("card", "skip")), 0))
            left.remove("card_reward")
        elif item == "gold":
            gold += 25
            left.remove("gold")
        else:
            vajra, max_hp, hp = True, max_hp + relic_hp, hp + relic_hp
            left.remove("relic")
    steps.append((*boundary("rewards", 1, hp=hp, max_hp=max_hp, gold=gold, vajra=vajra, relic=relic, offers=("proceed",)), 0))
    steps.append((*boundary("map", 1, hp=hp, max_hp=max_hp, gold=gold, vajra=vajra, relic=relic, move=True), 0))
    return steps


class ParityTraceTests(unittest.TestCase):
    def test_floor0_parity_compares_logged_boss(self):
        expected = _expected_floor0("ironclad", "hexaghost")
        live = _expected_floor0("ironclad", "slime_boss")
        self.assertEqual(expected.boss, "hexaghost")
        self.assertEqual(_floor0_diff(live, expected), {"boss": {"live": "slime_boss", "log": "hexaghost"}})

    def test_stage1_order_passes_with_counted_residuals(self):
        trace = play(ParityTrace("r", relics_at_card_reward=True), elite_floor(["gold", "card", "relic"]))
        self.assertEqual(trace.failures, [])
        self.assertEqual(trace.checked["card_reward"], 1)
        self.assertEqual(trace.residuals["after_card_reward:relic_other:hp+max_hp"], 1)

    def test_relic_pickup_and_other_residuals_are_split(self):
        for delta, expected in ((7, 0), (6, 1), (0, 1)):
            with self.subTest(delta=delta):
                steps = elite_floor(["gold", "card", "relic"], relic_hp=delta, relic="strawberry")
                trace = play(ParityTrace("r", relics_at_card_reward=True), steps)
                self.assertEqual(trace.checked["relic_pickup"], 1)
                self.assertEqual(trace.residuals["after_card_reward:relic_pickup:hp+max_hp"], expected)
                self.assertEqual(trace.residuals["after_card_reward:relic_other:hp+max_hp"], 0)

    def test_multiple_card_rewards_count_one_check_per_pickup(self):
        steps = elite_floor(["gold", "card", "relic"], relic="strawberry")
        second_reward = (*boundary("card_reward", 1, gold=125, offers=("card", "skip")), 1)
        steps.insert(4, second_reward)
        trace = play(ParityTrace("r", relics_at_card_reward=True), steps)
        self.assertEqual((trace.checked["card_reward"], trace.checked["relic_pickup"]), (2, 1))
        self.assertEqual(trace.residuals["after_card_reward:relic_other:additional_reward"], 1)

    def test_variable_hp_and_already_applied_equip_are_other_residuals(self):
        obs, _ = boundary("rewards", 1)
        record = READER.record(obs)
        cases = (
            ("lees_waffle", (), {"hp": 87, "max_hp": 87}, 1, "hp"),
            ("old_coin", ("bloody_idol",), {"hp": 65, "gold": 400}, 1, "hp"),
            ("tiny_house", (), {"hp": 65, "max_hp": 85}, 0, "hp+max_hp"),
        )
        for relic, held, resources, checked, other in cases:
            with self.subTest(relic=relic):
                trace = ParityTrace("r", relics_at_card_reward=True)
                before = replace(record, relics=held)
                trace._reward_resources({"record": before, "choice": "relic", "relic": relic},
                                        replace(before, **resources))
                self.assertEqual(trace.checked["relic_pickup"], checked)
                self.assertEqual(dict(trace.residuals), {f"after_card_reward:relic_other:{other}": 1})

    def test_gold_after_the_card_reward_fails(self):
        trace = play(ParityTrace("r", relics_at_card_reward=True), elite_floor(["card", "gold", "relic"]))
        self.assertEqual(len(trace.failures), 1)
        self.assertIn("'gold' after the card reward", trace.failures[0])

    def test_relic_before_the_card_reward(self):
        steps = elite_floor(["gold", "relic", "card"])
        trace = play(ParityTrace("r", relics_at_card_reward=True), steps)
        self.assertEqual(len(trace.failures), 1)
        self.assertIn("relic was taken from the reward screen", trace.failures[0])
        heuristic = play(ParityTrace("r", relics_at_card_reward=False), steps)  # heuristic mode: by design
        self.assertEqual(heuristic.failures, [])

    def test_relic_held_before_the_reward_screen_is_a_residual(self):
        steps = [(*boundary("map", 0, move=True), 0),
                 (*boundary("event", 1, offers=("leave",)), 0),  # an event on floor 1 gave the relic
                 (*boundary("rewards", 1, vajra=True, offers=("card_reward", "proceed")), 0),
                 (*boundary("card_reward", 1, vajra=True, offers=("card", "skip")), 1),
                 (*boundary("rewards", 1, vajra=True, offers=("proceed",)), 0),
                 (*boundary("map", 1, vajra=True, move=True), 0)]
        steps[1][0]["relics_occupied"][2] = 0
        trace = play(ParityTrace("r", relics_at_card_reward=True), steps)
        self.assertEqual(trace.failures, [])
        self.assertEqual(trace.residuals["after_card_reward:relic_other:gained_before_rewards"], 1)

    def test_neow_card_choice_is_recorded_not_asserted(self):
        steps = [(*boundary("card_reward", 0, offers=("card", "leave")), 1), (*boundary("map", 0, move=True), 0)]
        trace = play(ParityTrace("r", relics_at_card_reward=True), steps)
        self.assertEqual(trace.failures, [])
        self.assertEqual(trace.residuals["floor0_neow_cost"], 1)
        self.assertEqual(len(trace.floor0), 1)

    def test_boss_relic_equals_the_end_of_the_boss_floor(self):
        def run(gold_at_choice):
            return [(*boundary("rewards", 16, gold=150, offers=("proceed",)), 0),
                    (*boundary("treasure", 17, gold=150, offers=("open_chest",)), 0),
                    (*boundary("boss_relic_choice", 17, gold=gold_at_choice, offers=("relic", "skip")), 0)]

        trace = play(ParityTrace("r", relics_at_card_reward=True), run(150))
        self.assertEqual((trace.failures, trace.checked["boss_relic"]), ([], 1))
        trace = play(ParityTrace("r", relics_at_card_reward=True), run(170))
        self.assertEqual(len(trace.failures), 1)
        self.assertIn("gold", trace.failures[0])

    def test_live_lament_counter_checks_completed_combats(self):
        trace = ParityTrace("r", relics_at_card_reward=True)
        for fights, counter in enumerate((3, 2, 1, -2, -2, 0)):
            obs, legal = boundary("map", fights, move=True)
            obs["relics_occupied"][2] = 1
            obs["relics"][2] = [v("relic", "neows_lament"), counter]
            obs["relics_known"][2] = [1, 1]
            trace.add(READER, obs, legal, legal[0], completed_fights=fights)
        self.assertEqual(trace.shared_counter_checks["neows_lament"], 6)
        self.assertEqual(len(trace.failures), 1)
        self.assertIn("neows_lament counter 0, expected one of [-2]", trace.failures[0])

    def test_first_shared_counter_must_match_initial_or_post_fight_value(self):
        cases = (
            ("omamori", 2, None, True), ("omamori", 1, None, False),
            ("girya", 0, None, True), ("girya", 1, None, False),
            ("neows_lament", 3, None, True), ("neows_lament", 2, None, False),
            ("neows_lament", 2, 1, True), ("neows_lament", 3, 1, False),
        )
        for relic, value, completed, valid in cases:
            with self.subTest(relic=relic, value=value, completed=completed):
                trace = ParityTrace("r", relics_at_card_reward=True)
                obs, legal = boundary("map", completed or 0, move=True)
                obs["relics_occupied"][2] = 1
                obs["relics"][2] = [v("relic", relic), value]
                obs["relics_known"][2] = [1, 1]
                trace.add(READER, obs, legal, legal[0], completed_fights=completed)
                self.assertEqual(trace.checked["shared_counter"], 1)
                self.assertEqual(trace.shared_counter_checks[relic], 1)
                self.assertEqual(not trace.failures, valid)

    def test_lament_action_reads_legal_neow_rewards(self):
        offers = base("neow")
        gold = offers.offer(0, "neow_blessing", neow_reward=v("neow_reward", "gold"))
        unknown = offers.offer(1, "neow_blessing")
        lament = offers.offer(2, "neow_blessing", neow_reward=v("neow_reward", "lament"))
        legacy = offers.offer(3, "neow_lament")
        self.assertEqual(_lament_action(READER, offers.obs, [gold, unknown, lament]), lament)
        self.assertIsNone(_lament_action(READER, offers.obs, [gold, unknown]))
        self.assertEqual(_lament_action(READER, offers.obs, [legacy]), legacy)
        offers.scalar("context", room_kind=v("room", "map"))
        self.assertIsNone(_lament_action(READER, offers.obs, [lament]))

    def test_parity_smoke_range_override(self):
        self.assertEqual(_parity_runs(None, 64), (8, 4))
        self.assertEqual(_parity_runs("0:64", 64), (0, 64))
        self.assertEqual(_parity_runs("63:1", 64), (63, 1))
        for invalid in ("", "8", "-1:4", "8:0", "63:2", "1:2:3"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "SPIRE_LEARN_PARITY_RUNS"):
                _parity_runs(invalid, 64)

    def test_counter_parity_on_strong_boundaries(self):
        trace = play(ParityTrace("r", relics_at_card_reward=True), elite_floor(["gold", "card", "relic"]))
        self.assertGreater(trace.counter_relics["pen_nib"], 0)  # published, never encoded: no failure
        self.assertEqual(trace.failures, [])


class LogEmittableTests(unittest.TestCase):
    sets = log_emittable_sets("ironclad")

    def test_emittable_and_not(self):
        ok = [("card_reward", Option("card", "anger")), ("card_reward", Option("skip", "skip")),
              ("card_reward", Option("singing_bowl", "singing_bowl")), ("boss_relic", Option("relic", "vajra")),
              ("campfire", Option("rest_action", "smith")), ("campfire", Option("key", "ruby")),
              ("sapphire", Option("key", "sapphire")), ("smith_target", Option("deck_card", "bash", 1)),
              ("event", Option("event_option", "big_fish", extra=(0, 1)))]
        for decision, option in ok:
            self.assertIsNone(log_emittable(decision, option, self.sets), (decision, option))
        bad = [("card_reward", Option("leave", "leave")), ("card_reward", Option("card", "no_such_card")),
               ("boss_relic", Option("relic", "no_such_relic")), ("campfire", Option("key", "sapphire")),
               ("campfire", Option("rest_action", "recall")), ("sapphire", Option("relic", "vajra", extra=(1,))),
               ("event", Option("relic", "vajra"))]
        for decision, option in bad:
            self.assertIsNotNone(log_emittable(decision, option, self.sets), (decision, option))


if __name__ == "__main__":
    unittest.main()
