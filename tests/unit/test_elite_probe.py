"""Elite-readiness probe: entries, thresholds, cache and caps (stdlib only; no Gym)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from spire_learn.neural.elite_probe import (
    EliteProbe, FightResult, catalog_entry, load_act_elites, play_probe_fight)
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
        self.assertEqual(set(entry), {"id", "character", "ascension", "encounter", "burning", "hp", "max_hp", "gold",
                                      "deck", "relics", "relic_counters", "potions"})
        for hidden in ("seed", "rng", "draw_order", "hand"):
            self.assertNotIn(hidden, entry)
        self.assertEqual(entry["burning"], "strength")
        self.assertEqual(tags, ())
        plain, _ = catalog_entry(record(), "lagavulin", None, {}, {})
        self.assertNotIn("burning", plain)

    def test_bottle_without_card_kept_as_null_and_tagged(self):
        held = record(relics=("burning_blood", "bottled_flame"))
        entry, tags = catalog_entry(held, "gremlin_nob", None, {}, {})
        # The Gym admits a bottle linked to no card (explicit null; omission is an Input error).
        self.assertEqual(entry["relics"], ["burning_blood", "bottled_flame"])
        self.assertEqual(entry["bottled_cards"], {"bottled_flame": None})
        self.assertEqual(tags, ("bottle_card_unknown:bottled_flame",))
        # A recorded card that is no longer in the deck is treated the same way.
        entry, tags = catalog_entry(held, "gremlin_nob", None, {}, {"bottled_flame": ("anger", 0, 0)})
        self.assertEqual(entry["bottled_cards"], {"bottled_flame": None})
        self.assertEqual(tags, ("bottle_card_unknown:bottled_flame",))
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

    def test_non_admitted_counter_value_defaulted_and_tagged(self):
        held = record(relics=("burning_blood", "pen_nib", "neows_lament"))
        entry, tags = catalog_entry(held, "lagavulin", None, {"pen_nib": 99, "neows_lament": 2}, {})
        self.assertEqual(entry["relic_counters"], {"neows_lament": 2})
        self.assertEqual(tags, ("counter_defaulted:pen_nib",))
        with self.assertRaises(ValueError):
            catalog_entry(held, "lagavulin", None, {"neows_lament": 0}, {})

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
        runner = FakeRunner()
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

    def test_potions_bottles_and_act_in_cache_key(self):
        runner = FakeRunner()
        elite = probe(runner)
        elite.ready(record(), burning=False, decision_seed=1)
        elite.ready(record(potions=("fire_potion", None)), burning=False, decision_seed=1)
        self.assertEqual(len(runner.calls), 2)
        held = record(relics=("burning_blood", "bottled_flame"))
        elite.ready(held, burning=False, bottled_cards={"bottled_flame": ("bash", 0, 0)}, decision_seed=1)
        elite.ready(held, burning=False, bottled_cards={"bottled_flame": ("strike", 0, 0)}, decision_seed=1)
        self.assertEqual(len(runner.calls), 4)
        elite.ready(record(act=2), burning=False, decision_seed=1)
        self.assertEqual(len(runner.calls), 5)

    def test_only_admitted_counters_key_the_cache(self):
        """Minor 3: a counter the catalog entry would not use (unheld, no counter rule, or a value it does not
        admit) does not change the cache key; an admitted one does."""
        runner = FakeRunner()
        elite = probe(runner)
        held = record(relics=("burning_blood", "pen_nib"))
        elite.ready(held, burning=False, relic_counters={"pen_nib": 1}, decision_seed=1)
        for counters in ({"pen_nib": 1, "orrery": 3}, {"pen_nib": 1, "burning_blood": 4},
                         {"pen_nib": 1, "nunchaku": 5}):
            elite.ready(held, burning=False, relic_counters=counters, decision_seed=2)
        self.assertEqual(len(runner.calls), 1)
        elite.ready(held, burning=False, relic_counters={"pen_nib": 99}, decision_seed=3)  # not admitted
        elite.ready(held, burning=False, relic_counters={"pen_nib": 98}, decision_seed=4)  # nor this
        elite.ready(held, burning=False, relic_counters={}, decision_seed=5)  # both are the Gym default
        self.assertEqual(len(runner.calls), 2)
        self.assertEqual(runner.calls[1][0][0]["relic_counters"], {})
        elite.ready(held, burning=False, relic_counters={"pen_nib": 2}, decision_seed=6)
        self.assertEqual(len(runner.calls), 3)

    def test_cache_key_is_what_the_entry_uses(self):
        """Every cache hit plays the entry a fresh probe would have built (same plans but the seeds)."""
        held = record(relics=("burning_blood", "pen_nib"))
        cached = FakeRunner()
        elite = probe(cached)
        elite.ready(held, burning=False, relic_counters={"pen_nib": 3, "orrery": 1}, decision_seed=1)
        fresh = FakeRunner()
        probe(fresh).ready(held, burning=False, relic_counters={"pen_nib": 3}, decision_seed=1)
        self.assertEqual([entry for entry, _ in cached.calls[0]], [entry for entry, _ in fresh.calls[0]])

    def test_missing_required_counter_raises_before_the_cache(self):
        elite = probe(FakeRunner())
        with self.assertRaises(ValueError):
            elite.ready(record(relics=("burning_blood", "neows_lament")), burning=False, relic_counters={},
                        decision_seed=1)

    def test_plain_seeds_follow_decision_and_research_seeds(self):
        acts, _ = load_act_elites(ELITES)
        seeds = {}
        for label, research, decision in (("base", 7, 1), ("decision", 7, 2), ("research", 8, 1)):
            runner = FakeRunner()
            EliteProbe(lambda: object(), acts, fights_per_elite=2, research_seed=research,
                       fight_runner=runner).ready(record(), burning=False, decision_seed=decision)
            seeds[label] = [seed for _, seed in runner.calls[0]]
            self.assertEqual(len(set(seeds[label])), 6, label)
        self.assertTrue(set(seeds["base"]).isdisjoint(seeds["decision"]))
        self.assertTrue(set(seeds["base"]).isdisjoint(seeds["research"]))
        again = FakeRunner()
        probe(again).ready(record(), burning=False, decision_seed=1)
        self.assertEqual([seed for _, seed in again.calls[0]], seeds["base"])

    def test_burning_seeds_distinct_and_follow_seeds(self):
        runner = FakeRunner()
        probe(runner).ready(record(), burning=True, decision_seed=1)
        seeds = [seed for _, seed in runner.calls[0]]
        self.assertEqual(len(set(seeds)), 12)
        other = FakeRunner()
        probe(other).ready(record(), burning=True, decision_seed=2)
        self.assertTrue(set(seeds).isdisjoint(seed for _, seed in other.calls[0]))
        third = FakeRunner()
        acts, _ = load_act_elites(ELITES)
        EliteProbe(lambda: object(), acts, fights_per_elite=2, research_seed=8, fight_runner=third).ready(
            record(), burning=True, decision_seed=1)
        self.assertTrue(set(seeds).isdisjoint(seed for _, seed in third.calls[0]))

    def test_bottle_tag_reaches_the_result(self):
        held = record(relics=("burning_blood", "bottled_flame"))
        _, result = probe(FakeRunner()).ready(held, burning=False, bottled_cards={}, decision_seed=1)
        self.assertEqual(result.tags, ("bottle_card_unknown:bottled_flame",))


class FakeView:
    def legal(self, observation):
        return [0, 1]

    def player_hp_now(self, observation):
        return 60 if self.hp is None else self.hp

    hp = None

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
        return play_probe_fight(env, "e", 1, Idle(), hp_start=60, view=FakeView(), to_frame=lambda obs: obs,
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

    def test_hp_start_is_the_entry_hp_not_the_post_reset_hp(self):
        view = FakeView()
        view.hp = 66  # a start-of-combat hook (Blood Vial) already healed
        done = play_probe_fight(EndlessEnv(finish_after=1), "e", 1, Idle(), hp_start=60, view=view,
                                to_frame=lambda obs: obs, turn_of=lambda obs: obs["turn"])
        self.assertEqual((done.hp_start, done.hp_loss), (60, 10))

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
