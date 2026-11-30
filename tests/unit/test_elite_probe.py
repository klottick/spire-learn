"""Elite-readiness probe: entries, thresholds, cache and caps (stdlib only; no Gym)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from spire_learn.neural.elite_probe import (
    BOTTLE_DROPPED, ENTRY_KEYS, EliteProbe, FightResult, catalog_entry, load_act_elites, play_probe_fight)
from spire_learn.neural.run_record import RunStateRecord

ROOT = Path(__file__).resolve().parents[2]
ELITES = ROOT / "configs/neural/run-decisions/act-elites.json"
STARTER = tuple(sorted([("bash", 0, 0)] + [("defend", 0, 0)] * 4 + [("strike", 0, 0)] * 5))


def record(**changes) -> RunStateRecord:
    fields = dict(character="ironclad", ascension=20, act=1, floor=6, hp=60, max_hp=75, gold=99, deck=STARTER,
                  relics=("burning_blood",), potions=(None, None), keys=(False, False, False))
    fields.update(changes)
    return RunStateRecord(**fields)


class FakeRunner:
    """Every fight loses ``loss`` HP unless ``outcomes`` says otherwise."""

    def __init__(self, loss=10, outcome="victory"):
        self.loss, self.outcome, self.calls = loss, outcome, []

    def __call__(self, plans, player):
        self.calls.append(list(plans))
        return [FightResult(self.outcome, 60, 60 - self.loss) for _ in plans]


def probe(runner, **kwargs):
    acts, _ = load_act_elites(ELITES)
    return EliteProbe(lambda: object(), acts, fights_per_elite=2, research_seed=7, fight_runner=runner, **kwargs)


class CatalogEntryTests(unittest.TestCase):
    def test_catalog_entry_has_no_hidden_fields(self):
        entry, tags = catalog_entry(record(), "lagavulin", "strength", {}, {})
        self.assertLessEqual(set(entry), ENTRY_KEYS)
        self.assertEqual(set(entry), ENTRY_KEYS - {"bottled_cards"})
        for hidden in ("seed", "rng", "draw_order", "hand"):
            self.assertNotIn(hidden, entry)
        self.assertEqual(entry["burning"], "strength")
        self.assertEqual(tags, ())
        plain, _ = catalog_entry(record(), "lagavulin", None, {}, {})
        self.assertNotIn("burning", plain)

    def test_bottle_without_card_dropped_and_tagged(self):
        held = record(relics=("burning_blood", "bottled_flame"))
        entry, tags = catalog_entry(held, "gremlin_nob", None, {}, {})
        self.assertEqual(entry["relics"], ["burning_blood"])
        self.assertNotIn("bottled_cards", entry)
        self.assertEqual(tags, (BOTTLE_DROPPED,))
        # A recorded card that is no longer in the deck is dropped too.
        _, tags = catalog_entry(held, "gremlin_nob", None, {}, {"bottled_flame": ("anger", 0, 0)})
        self.assertEqual(tags, (BOTTLE_DROPPED,))
        entry, tags = catalog_entry(held, "gremlin_nob", None, {}, {"bottled_flame": ("bash", 0, 0)})
        self.assertEqual(entry["relics"], ["burning_blood", "bottled_flame"])
        self.assertEqual(entry["bottled_cards"], {"bottled_flame": {"card": "bash", "upgrades": 0, "misc": 0}})
        self.assertEqual(tags, ())

    def test_counters_filtered_to_admitted_relics(self):
        held = record(relics=("burning_blood", "pen_nib", "neows_lament"))
        entry, _ = catalog_entry(held, "lagavulin", None, {"pen_nib": 3, "burning_blood": 4, "neows_lament": 2,
                                                          "orrery": 1}, {})
        self.assertEqual(entry["relic_counters"], {"neows_lament": 2, "pen_nib": 3})
        # An optional counter that is absent stays absent (the Gym default); a required one raises.
        entry, _ = catalog_entry(record(relics=("burning_blood", "pen_nib")), "lagavulin", None, {}, {})
        self.assertEqual(entry["relic_counters"], {})
        with self.assertRaises(ValueError):
            catalog_entry(record(relics=("burning_blood", "neows_lament")), "lagavulin", None, {}, {})

    def test_counters_default_to_the_record(self):
        held = record(relics=("burning_blood", "pen_nib"), relic_counters=(("pen_nib", 4),))
        entry, _ = catalog_entry(held, "lagavulin", None)
        self.assertEqual(entry["relic_counters"], {"pen_nib": 4})


class ReadyTests(unittest.TestCase):
    def test_ready_thresholds(self):
        for loss, burning, expected in ((24, False, True), (25, False, False), (18, True, True), (19, True, False)):
            result = probe(FakeRunner(loss=loss)).ready(record(), burning=burning, decision_seed=1)
            self.assertEqual(result[0], expected, (loss, burning))
        ok, result = probe(FakeRunner(loss=0)).ready(record(), burning=False, decision_seed=1)
        self.assertEqual((ok, result.fights, result.deaths), (True, 6, 0))
        ok, result = probe(FakeRunner(loss=-5)).ready(record(), burning=False, decision_seed=1)
        self.assertEqual((ok, result.mean_hp_loss), (True, -5.0))
        ok, result = probe(FakeRunner(outcome="death")).ready(record(), burning=False, decision_seed=1)
        self.assertEqual((ok, result.deaths, result.mean_hp_loss), (False, 6, 60.0))
        ok, result = probe(FakeRunner(loss=0)).ready(record(), burning=True, decision_seed=1)
        self.assertEqual(result.fights, 12)

    def test_seeds_and_plans(self):
        runner = FakeRunner()
        probe(runner).ready(record(act=2), burning=False, decision_seed=5)
        plans = runner.calls[0]
        self.assertEqual([entry["encounter"] for entry, _ in plans],
                         ["gremlin_leader"] * 2 + ["slavers"] * 2 + ["book_of_stabbing"] * 2)
        self.assertEqual(len({seed for _, seed in plans}), 6)
        with self.assertRaises(ValueError):
            probe(runner).ready(record(act=4), burning=False, decision_seed=5)

    def test_cache_hits_same_bucket(self):
        runner, elite = FakeRunner(), None
        elite = probe(runner)
        first = elite.ready(record(hp=50), burning=False, decision_seed=1)
        second = elite.ready(record(hp=52), burning=False, decision_seed=2)
        self.assertEqual(len(runner.calls), 1)
        self.assertIs(first[1], second[1])
        elite.ready(record(hp=55), burning=False, decision_seed=3)
        self.assertEqual(len(runner.calls), 2)
        elite.ready(record(hp=55), burning=True, decision_seed=3)
        self.assertEqual(len(runner.calls), 3)

    def test_counters_in_cache_key(self):
        runner = FakeRunner()
        elite = probe(runner)
        held = record(relics=("burning_blood", "pen_nib"))
        elite.ready(held, burning=False, relic_counters={"pen_nib": 1}, decision_seed=1)
        elite.ready(held, burning=False, relic_counters={"pen_nib": 1}, decision_seed=2)
        self.assertEqual(len(runner.calls), 1)
        elite.ready(held, burning=False, relic_counters={"pen_nib": 2}, decision_seed=3)
        self.assertEqual(len(runner.calls), 2)

    def test_bottle_tag_reaches_the_result(self):
        held = record(relics=("burning_blood", "bottled_flame"))
        _, result = probe(FakeRunner()).ready(held, burning=False, bottled_cards={}, decision_seed=1)
        self.assertEqual(result.tags, (BOTTLE_DROPPED,))


class FakeView:
    def legal(self, observation):
        return [0, 1]

    def player_hp_now(self, observation):
        return 60

    def cleanup_hp(self, observation):
        return 50


class EndlessEnv:
    """Never terminates; ``turn_changes`` ends each public turn after that many actions."""

    def __init__(self, turn_changes=None, finish_after=None, reason="victory"):
        self.steps, self.turn_changes, self.finish_after, self.reason = 0, turn_changes, finish_after, reason
        self.turn = 0

    def reset(self, seed, options):
        return {"turn": 0}, {"phase": "live"}

    def step(self, action):
        self.steps += 1
        if self.turn_changes and self.steps % self.turn_changes == 0:
            self.turn += 1
        done = self.finish_after == self.steps
        info = {"phase": "terminal", "terminal_reason": self.reason, "hp_after_cleanup": 50} if done else {"phase": "live"}
        return {"turn": self.turn}, 0, done, False, info


class Idle:
    def act(self, frame, legal):
        return legal[0]


class CapTests(unittest.TestCase):
    def play(self, env, **caps):
        return play_probe_fight(env, "e", 1, Idle(), view=FakeView(), to_frame=lambda obs: obs,
                                turn_of=lambda obs: obs["turn"], **caps)

    def test_capped_probe_fight_counts_as_death(self):
        turn = self.play(EndlessEnv(), turn_cap=5, fight_cap=100)
        fight = self.play(EndlessEnv(turn_changes=2), turn_cap=5, fight_cap=20)
        for capped in (turn, fight):
            self.assertEqual(capped.outcome, "capped")
            self.assertTrue(capped.dead)
            self.assertEqual(capped.hp_loss, 60)
        _, result = probe(lambda plans, player: [turn] * len(plans)).ready(record(), burning=False, decision_seed=1)
        self.assertEqual((result.deaths, result.capped), (6, 6))

    def test_finished_fight_reports_hp_loss_and_faults_raise(self):
        done = self.play(EndlessEnv(finish_after=3))
        self.assertEqual((done.outcome, done.hp_loss), ("victory", 10))
        with self.assertRaises(RuntimeError):
            self.play(EndlessEnv(finish_after=1, reason="mystery"))


class ConfigTests(unittest.TestCase):
    def test_act_elites_config(self):
        acts, burning = load_act_elites(ELITES)
        self.assertEqual(sorted(acts), [1, 2, 3])
        self.assertTrue(all(len(elites) == 3 for elites in acts.values()))
        self.assertEqual(burning, ("strength", "max_hp", "metallicize", "regeneration"))
        document = json.loads(ELITES.read_text())
        self.assertEqual(document["schema"], "spire-learn-act-elites-v1")
        self.assertTrue(all(document["source"][act] for act in "123"))


if __name__ == "__main__":
    unittest.main()
