"""The live checks' log-convention logic on synthetic boundaries (stdlib only; the native routes use the same code).

``ParityTrace`` and ``log_emittable`` live in ``tests.integration.test_live_reader_native`` (``--live-reader-check``)
and are reused by the stage-1 parity run in ``tests.integration.test_full_run_native`` (``--full-run-native``).
"""

from __future__ import annotations

import unittest

from spire_learn.neural.run_record import Option, RunObservationReader
from tests.integration.test_live_reader_native import ParityTrace, log_emittable, log_emittable_sets
from tests.unit.test_run_record import DESCRIPTOR, base, v

READER = RunObservationReader(DESCRIPTOR)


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
                self.assertEqual(trace.residuals["after_card_reward:relic_pickup:hp+max_hp"], expected)
                self.assertEqual(trace.residuals["after_card_reward:relic_other:hp+max_hp"], 0)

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
