"""Stage-1 player routing with a fake scorer, probe and heuristic (stdlib only; no torch, no Gym)."""

from __future__ import annotations

import math
from pathlib import Path
import unittest

from spire_learn.neural.elite_probe import ProbeResult, derive_seed
from spire_learn.neural.noncombat_heuristic import Choice, RoomFlags
from spire_learn.neural.path_rules import PathRules
from spire_learn.neural.run_policy_features import FeatureVocab
from spire_learn.neural.run_record import Option, RunObservationReader
from spire_learn.neural.stage1_player import Stage1Error, Stage1Player
from tests.unit.test_run_record import DESCRIPTOR, FIELDS, base, v

CONFIG = Path(__file__).resolve().parents[2] / "configs/neural/run-decisions/path-rules-v1.json"
READER = RunObservationReader(DESCRIPTOR)


class FakeScorer:
    """Scores an option by ``table[ident]`` (default 0.0) and records every call."""

    vocab = FeatureVocab((), ("boss_unknown", "slime_boss"))

    def __init__(self, table=None):
        self.table, self.calls = table or {}, []

    def scores(self, record, options, decision_type):
        self.calls.append((decision_type, list(options)))
        return [float(self.table.get(option.ident, 0.0)) for option in options]


class FakeHeuristic:
    def __init__(self, choice=None):
        self.choice, self.calls = choice, []

    def choose(self, observation, legal, flags):
        self.calls.append(list(legal))
        return self.choice or Choice(legal[0], "rewards:gold")


class FakeProbe:
    def __init__(self):
        self.calls = []
        self.result = ProbeResult(fights=6, deaths=0, mean_hp_loss=5.0, cpu_seconds=0.25)

    def ready(self, record, *, burning, relic_counters=None, bottled_cards=None, decision_seed):
        self.calls.append({"burning": burning, "relic_counters": relic_counters, "decision_seed": decision_seed})
        return True, self.result


class StubRules:
    """Path rules that record ``choose_map`` and answer the real ``key_override``."""

    def __init__(self, move_index=0):
        self.real, self.move_index, self.maps, self.keys = PathRules.load(CONFIG), move_index, [], []

    def key_override(self, record, decision_type, options):
        return self.real.key_override(record, decision_type, options)

    def choose_map(self, record, nodes, edges, moves, readiness, *, keys):
        self.maps.append((nodes, edges, moves, readiness(False)))
        self.keys.append(keys)
        return Choice(moves[self.move_index][0], "map:path-rules-v1")


def player(*, scorer=None, heuristic=None, rules=None, probe=None, arm="full", keys=True, ordinal=7):
    return Stage1Player(READER, heuristic or FakeHeuristic(), scorer or FakeScorer(),
                        rules if rules is not None else (StubRules() if arm == "full" else None),
                        probe if probe is not None else (FakeProbe() if arm == "full" else None),
                        arm=arm, keys=keys, run_ordinal=ordinal)


def legal(b):
    return list(range(b.n_actions))


def card_reward(*cards):
    b = base("card_reward")
    for row, card in enumerate(cards):
        b.offer(row, "card", card_kind=v("card", card))
    b.offer(len(cards), "skip")
    return b


def campfire(act=3, keys=(0, 0, 0)):
    b = base("campfire")
    b.scalar("context", act=act, ruby=keys[0], sapphire=keys[1], emerald=keys[2])
    b.offer(0, "rest"), b.offer(1, "smith"), b.offer(2, "recall")
    return b


def treasure(act=3):
    b = base("treasure")
    b.scalar("context", act=act)
    b.offer(0, "relic", relic_kind=v("relic", "vajra")), b.offer(1, "sapphire")
    return b


class StrongTypeTests(unittest.TestCase):
    def test_strong_types_use_scorer(self):
        b = card_reward("bash", "anger", "pommel_strike")
        scorer = FakeScorer({"anger": 0.9, "pommel_strike": 0.5, "bash": 0.1})
        choice = player(scorer=scorer).choose(b.obs, legal(b), RoomFlags())
        self.assertEqual((choice.action, choice.rule, choice.fallback), (1, "policy:card_reward", False))
        self.assertEqual(choice.scores, (0.1, 0.9, 0.5, 0.0))
        self.assertEqual(scorer.calls[0][0], "card_reward")
        self.assertEqual(len(scorer.calls[0][1]), 4)

    def test_hidden_boss_is_refused_before_scoring(self):
        b = card_reward("bash")
        b.obs["context_known"][FIELDS["context"].index("map_boss")] = 0
        scorer = FakeScorer()
        with self.assertRaisesRegex(Stage1Error, "boss_hidden.*card_reward"):
            player(scorer=scorer).choose(b.obs, legal(b), RoomFlags())
        self.assertEqual(scorer.calls, [])

    def test_oov_boss_is_refused_before_scoring(self):
        b = card_reward("bash")
        b.scalar("context", map_boss=v("encounter", "hexaghost"))
        scorer = FakeScorer()
        with self.assertRaisesRegex(Stage1Error, "hexaghost.*card_reward"):
            player(scorer=scorer).choose(b.obs, legal(b), RoomFlags())
        self.assertEqual(scorer.calls, [])

    def test_ties_go_to_the_lowest_action_index(self):
        b = card_reward("bash", "anger")
        self.assertEqual(player().choose(b.obs, legal(b), RoomFlags()).action, 0)

    def test_option_position_maps_to_action_index(self):
        # A non-option action first and a skipped legal index: option position != action index.
        b = base("card_reward")
        b.offer(0, "proceed")  # action 0: not an option
        b.offer(1, "card", card_kind=v("card", "bash"))  # action 1
        b.offer(2, "card", card_kind=v("card", "anger"))  # action 2
        skipped = b.offer(3, "card", card_kind=v("card", "strike"))  # action 3, not legal
        pl = player(scorer=FakeScorer({"anger": 1.0}))
        choice = pl.choose(b.obs, [0, 1, 2], RoomFlags())
        self.assertEqual(choice.action, 2)  # position 1 of [bash, anger], action index 2
        self.assertEqual(pl.last["chosen"], 1)
        self.assertEqual(pl.last["record"], pl.reader.record(b.obs).to_json())
        self.assertNotEqual(skipped, 2)

    def test_scorer_length_mismatch_is_an_error(self):
        class Short(FakeScorer):
            def scores(self, record, options, decision_type):
                return [0.0]

        b = card_reward("bash", "anger")
        with self.assertRaises(Stage1Error):
            player(scorer=Short()).choose(b.obs, legal(b), RoomFlags())

    def test_non_finite_score_is_an_error(self):
        for bad in (math.nan, math.inf, -math.inf):
            class Bad(FakeScorer):
                def scores(self, record, options, decision_type):
                    return [0.0] * (len(options) - 1) + [bad]

            b = card_reward("bash", "anger")
            with self.assertRaisesRegex(Stage1Error, "finite"):
                player(scorer=Bad()).choose(b.obs, legal(b), RoomFlags())

    def test_full_arm_needs_rules_and_probe(self):
        with self.assertRaises(Stage1Error):
            Stage1Player(READER, FakeHeuristic(), FakeScorer(), None, None, arm="full", keys=True)
        with self.assertRaises(Stage1Error):
            Stage1Player(READER, FakeHeuristic(), FakeScorer(), None, None, arm="wide", keys=True)


class KeyTests(unittest.TestCase):
    def test_key_override_beats_scorer_and_counts_disagreement(self):
        b = campfire()
        pl = player(scorer=FakeScorer({"smith": 2.0, "recall": 0.0}))
        choice = pl.choose(b.obs, legal(b), RoomFlags())
        self.assertEqual((choice.action, choice.rule), (2, "key-override:campfire"))
        self.assertEqual(choice.scores, (0.0, 2.0, 0.0))
        summary = pl.summary()
        self.assertEqual((summary["key_decisions"], summary["key_disagreements"]), (1, 1))
        self.assertEqual(summary["key_overrides"], {"ruby": 1})
        # Agreement: the scorer already prefers the key.
        agree = player(scorer=FakeScorer({"ruby": 3.0}))
        agree.choose(b.obs, legal(b), RoomFlags())
        self.assertEqual((agree.summary()["key_decisions"], agree.summary()["key_disagreements"]), (1, 0))

    def test_sapphire_override_in_act_three(self):
        b = treasure()
        pl = player(scorer=FakeScorer({"vajra": 1.0}))
        choice = pl.choose(b.obs, legal(b), RoomFlags())
        self.assertEqual((choice.action, choice.rule), (1, "key-override:sapphire"))
        self.assertEqual(pl.summary()["key_overrides"], {"sapphire": 1})
        early = treasure(act=2)  # before Act 3 there is no override: the scorer decides
        self.assertEqual(player(scorer=FakeScorer({"vajra": 1.0})).choose(early.obs, legal(early), RoomFlags()).action, 0)

    def test_key_override_with_shifted_indices(self):
        t = base("treasure")
        t.scalar("context", act=3)
        t.offer(0, "proceed"), t.offer(1, "relic", relic_kind=v("relic", "vajra")), t.offer(2, "sapphire")
        pl = player(scorer=FakeScorer({"vajra": 1.0}))
        choice = pl.choose(t.obs, legal(t), RoomFlags())
        self.assertEqual((choice.action, pl.last["chosen"], choice.rule), (2, 2, "key-override:sapphire"))
        self.assertEqual([option["ident"] for option in pl.last["options"]], ["skip", "vajra", "sapphire"])
        self.assertIsNone(pl.last["scores"])
        c = base("campfire")
        c.scalar("context", act=3)
        c.offer(0, "proceed"), c.offer(1, "rest"), c.offer(2, "smith"), c.offer(3, "recall")
        pl = player(scorer=FakeScorer({"smith": 1.0}))
        choice = pl.choose(c.obs, legal(c), RoomFlags())
        self.assertEqual((choice.action, choice.rule), (3, "key-override:campfire"))
        self.assertIsNone(pl.last)
        self.assertEqual(pl.clone_unrouted, 1)

    def test_no_override_once_the_key_is_held(self):
        b = campfire(keys=(1, 0, 0))  # recall is not even offered in a real run; the scorer decides here
        pl = player(scorer=FakeScorer({"smith": 1.0}))
        self.assertEqual(pl.choose(b.obs, legal(b), RoomFlags()).rule, "policy:campfire")
        self.assertEqual(pl.summary()["key_decisions"], 0)

    def test_keys_off_never_takes_keys(self):
        b = campfire()
        scorer = FakeScorer({"ruby": 9.0})
        pl = player(scorer=scorer, keys=False)
        choice = pl.choose(b.obs, legal(b), RoomFlags())
        self.assertNotEqual(choice.action, 2)
        self.assertTrue(all(option.kind != "key" for option in scorer.calls[0][1]))
        self.assertEqual(len(choice.scores), len(scorer.calls[0][1]))
        self.assertEqual(choice.rule, "policy:campfire")
        self.assertEqual(pl.summary()["key_decisions"], 0)
        t = treasure()
        scorer = FakeScorer({"sapphire": 9.0})
        pl = player(scorer=scorer, keys=False)
        choice = pl.choose(t.obs, legal(t), RoomFlags())
        self.assertEqual(choice.action, 0)  # the relic
        self.assertEqual(pl.summary()["key_decisions"], 0)

    def test_keys_off_single_remaining_option_is_not_a_policy_decision(self):
        """Minor 8: a chest with keys off leaves only the relic; it is taken by rule, never scored."""
        t = treasure()
        scorer = FakeScorer({"vajra": 1.0})
        pl = player(scorer=scorer, keys=False)
        choice = pl.choose(t.obs, legal(t), RoomFlags())
        self.assertEqual((choice.action, choice.rule, choice.scores, choice.fallback),
                         (0, "keys-off-only-option", None, False))
        self.assertEqual(scorer.calls, [])
        self.assertEqual(pl.last["rule"], "keys-off-only-option")
        self.assertIsNone(pl.last["scores"])
        self.assertEqual(pl.summary()["keys_off_only_option"], 1)
        self.assertEqual(pl.summary()["keys_off_forced"], 0)
        # Keys on, the same chest is still scored (Act 2: no override).
        early = treasure(act=2)
        on = player(scorer=FakeScorer({"vajra": 1.0}))
        self.assertEqual(on.choose(early.obs, legal(early), RoomFlags()).rule, "policy:sapphire")
        self.assertEqual(on.summary()["keys_off_only_option"], 0)

    def test_keys_off_forced_when_only_key_legal(self):
        b = base("campfire")
        b.scalar("context", act=3)
        b.offer(0, "recall")
        scorer = FakeScorer()
        pl = player(scorer=scorer, keys=False)
        choice = pl.choose(b.obs, [0], RoomFlags())
        self.assertEqual((choice.action, choice.rule, choice.fallback), (0, "keys-off-forced", False))
        self.assertEqual(scorer.calls, [])
        self.assertEqual(pl.summary()["keys_off_forced"], 1)

    def test_emerald_reward_taken_with_keys_on(self):
        b = base("rewards")
        b.offer(0, "proceed"), b.offer(1, "emerald")
        heuristic = FakeHeuristic()
        pl = player(heuristic=heuristic)
        choice = pl.choose(b.obs, legal(b), RoomFlags())
        self.assertEqual((choice.action, choice.rule), (1, "key:emerald-reward"))
        self.assertEqual(heuristic.calls, [])
        self.assertEqual(pl.summary()["key_overrides"], {"emerald": 1})
        off_heuristic = FakeHeuristic()
        off = player(heuristic=off_heuristic, keys=False).choose(b.obs, legal(b), RoomFlags())
        self.assertEqual((off.action, off.rule), (0, "heuristic:rewards:gold"))
        self.assertEqual(len(off_heuristic.calls), 1)


def rewards(*choices):
    b = base("rewards")
    for row, choice in enumerate(choices):
        values = {"relic_kind": v("relic", "vajra")} if choice == "relic" else {}
        b.offer(row, choice, **values)
    return b


class RewardOrderTests(unittest.TestCase):
    """Ruling X: the card reward is opened before a relic or key on the same screen, after the gold."""

    def test_gold_first_through_the_heuristic(self):
        b = rewards("gold", "relic", "card_reward")
        heuristic = FakeHeuristic(Choice(0, "rewards:gold"))
        choice = player(heuristic=heuristic).choose(b.obs, legal(b), RoomFlags())
        self.assertEqual((choice.action, choice.rule), (0, "heuristic:rewards:gold"))
        self.assertEqual(len(heuristic.calls), 1)

    def test_card_reward_opened_before_the_relic(self):
        b = rewards("relic", "card_reward", "potion", "proceed")
        heuristic = FakeHeuristic(Choice(0, "rewards:relic"))
        pl = player(heuristic=heuristic)
        choice = pl.choose(b.obs, legal(b), RoomFlags())
        self.assertEqual((choice.action, choice.rule, choice.fallback), (1, "reward:card-before-relic", False))
        self.assertEqual(heuristic.calls, [])
        self.assertIsNone(pl.last)
        self.assertEqual(pl.summary()["card_reward_first"], 1)
        # With the card reward resolved the relic goes back to the heuristic.
        after = rewards("relic", "potion", "proceed")
        self.assertEqual(pl.choose(after.obs, legal(after), RoomFlags()).rule, "heuristic:rewards:relic")

    def test_card_reward_before_the_emerald_key(self):
        b = rewards("card_reward", "emerald", "proceed")
        pl = player()
        choice = pl.choose(b.obs, legal(b), RoomFlags())
        self.assertEqual((choice.action, choice.rule), (0, "reward:card-before-relic"))
        self.assertEqual(pl.summary()["key_overrides"], {})
        with_gold = rewards("gold", "card_reward", "emerald")
        heuristic = FakeHeuristic(Choice(0, "rewards:gold"))
        self.assertEqual(player(heuristic=heuristic).choose(with_gold.obs, legal(with_gold), RoomFlags()).rule,
                         "heuristic:rewards:gold")
        after = rewards("emerald", "proceed")
        self.assertEqual(player().choose(after.obs, legal(after), RoomFlags()).rule, "key:emerald-reward")

    def test_card_reward_without_relic_or_key_is_the_heuristics(self):
        for b in (rewards("card_reward", "potion", "proceed"), rewards("card_reward", "proceed")):
            heuristic = FakeHeuristic(Choice(0, "rewards:card_reward"))
            pl = player(heuristic=heuristic)
            self.assertEqual(pl.choose(b.obs, legal(b), RoomFlags()).rule, "heuristic:rewards:card_reward")
            self.assertEqual(pl.summary()["card_reward_first"], 0)

    def test_card_only_arm_and_keys_off_also_open_the_card_first(self):
        b = rewards("relic", "card_reward")
        for kwargs in ({"arm": "card-only"}, {"keys": False}):
            heuristic = FakeHeuristic(Choice(0, "rewards:relic"))
            choice = player(heuristic=heuristic, **kwargs).choose(b.obs, legal(b), RoomFlags())
            self.assertEqual((choice.action, choice.rule), (1, "reward:card-before-relic"), kwargs)
            self.assertEqual(heuristic.calls, [])

    def test_only_reward_screens_are_reordered(self):
        t = base("treasure")
        t.offer(0, "relic", relic_kind=v("relic", "vajra")), t.offer(1, "card_reward")
        heuristic = FakeHeuristic(Choice(0, "rewards:relic"))
        self.assertEqual(player(heuristic=heuristic).choose(t.obs, [0, 1], RoomFlags()).rule, "heuristic:rewards:relic")


class RoutingTests(unittest.TestCase):
    def test_card_only_arm_routes(self):
        scorer, heuristic = FakeScorer({"anger": 1.0}), FakeHeuristic(Choice(0, "map"))
        pl = player(scorer=scorer, heuristic=heuristic, arm="card-only")
        cards = card_reward("bash", "anger")
        self.assertEqual(pl.choose(cards.obs, legal(cards), RoomFlags()).rule, "policy:card_reward")
        for b in (campfire(), treasure()):
            choice = pl.choose(b.obs, legal(b), RoomFlags())
            self.assertEqual(choice.rule, "heuristic:map")
        boss = base("boss_relic_choice")
        boss.offer(0, "relic", relic_kind=v("relic", "vajra")), boss.offer(1, "skip")
        self.assertEqual(pl.choose(boss.obs, legal(boss), RoomFlags()).rule, "heuristic:map")
        emerald = base("rewards")
        emerald.offer(0, "emerald")
        self.assertEqual(pl.choose(emerald.obs, [0], RoomFlags()).rule, "heuristic:map")
        self.assertEqual(len(scorer.calls), 1)
        self.assertEqual(len(heuristic.calls), 4)

    def test_other_boundaries_use_heuristic_not_fallback(self):
        b = base("rewards")
        b.offer(0, "proceed")
        heuristic = FakeHeuristic(Choice(0, "rewards:proceed"))
        pl = player(heuristic=heuristic)
        choice = pl.choose(b.obs, [0], RoomFlags())
        self.assertEqual((choice.rule, choice.fallback), ("heuristic:rewards:proceed", False))
        own = FakeHeuristic(Choice(0, "fallback:rewards", fallback=True))
        choice = player(heuristic=own).choose(b.obs, [0], RoomFlags())
        self.assertEqual((choice.rule, choice.fallback), ("heuristic:fallback:rewards", True))

    def test_delegations_counted_not_fallback(self):
        b = base("rewards")
        b.offer(0, "proceed")
        heuristic = FakeHeuristic(Choice(0, "rewards:proceed"))
        pl = player(heuristic=heuristic)
        pl.choose(b.obs, [0], RoomFlags())
        pl.choose(b.obs, [0], RoomFlags())
        heuristic.choice = Choice(0, "fallback:rewards", fallback=True)
        pl.choose(b.obs, [0], RoomFlags())
        self.assertEqual(pl.summary()["delegated"], {"delegated:rewards:proceed": 2})
        self.assertIsNone(pl.last)

    def test_later_event_stage_delegated(self):
        b = base("event", "big_fish")
        b.offer(0, "event_option", event_stage=1, event_option=0)
        heuristic = FakeHeuristic(Choice(0, "event:first"))
        scorer = FakeScorer()
        pl = player(heuristic=heuristic, scorer=scorer)
        self.assertEqual(pl.choose(b.obs, [0], RoomFlags()).rule, "heuristic:event:first")
        self.assertEqual(scorer.calls, [])
        self.assertEqual(pl.summary()["delegated"], {"delegated:event:first": 1})
        first = base("event", "big_fish")
        first.offer(0, "event_option", event_stage=0, event_option=0)
        first.offer(1, "event_option", event_stage=0, event_option=1)
        self.assertEqual(pl.choose(first.obs, [0, 1], RoomFlags()).rule, "policy:event")

    def test_delegated_shop_rule_still_sets_room_flags(self):
        flags, key = RoomFlags(), (2, 14)
        flags.record(key, Choice(0, "heuristic:shop:purge"))
        flags.record(key, Choice(0, "heuristic:shop:buy"))
        self.assertEqual(flags.get(key), {"purged": True, "bought": True})


def map_boundary():
    b = base("map")
    b.scalar("context", act=1, floor=5)
    b.scalar("current_node", row=0)
    b.row("map_nodes", 0, floor=4, x=1, y=4, kind=v("map_kind", "monster"), resolved_room=v("map_kind", "monster"),
          burning=0, visited=1, revealed=1)
    b.row("map_nodes", 1, floor=5, x=0, y=5, kind=v("map_kind", "elite"), burning=0, visited=0, revealed=1)
    b.row("map_nodes", 2, floor=5, x=2, y=5, kind=v("map_kind", "monster"), burning=0, visited=0, revealed=1)
    b.row("map_nodes", 3, floor=6, x=1, y=6, kind=v("map_kind", "boss"), burning=0, visited=0, revealed=1)
    for row, (source, target) in enumerate(((0, 1), (0, 2), (1, 3), (2, 3))):
        b.row("map_edges", row, source_row=source, target_row=target)
    b.action("move", "map_nodes", 1), b.action("move", "map_nodes", 2)
    return b


class MapTests(unittest.TestCase):
    def test_full_arm_uses_path_rules_with_moves(self):
        b = map_boundary()
        rules, probe = StubRules(move_index=1), FakeProbe()
        pl = player(rules=rules, probe=probe)
        choice = pl.choose(b.obs, legal(b), RoomFlags())
        self.assertEqual((choice.action, choice.rule), (1, "map:path-rules-v1"))
        nodes, edges, moves, _ = rules.maps[0]
        self.assertEqual((moves, edges), ([(0, 1), (1, 2)], [(0, 1), (0, 2), (1, 3), (2, 3)]))
        self.assertEqual([node["row"] for node in nodes], [0, 1, 2, 3])
        self.assertEqual(pl.last["type"], "map")
        self.assertEqual(pl.last["chosen"], 1)
        self.assertIsNone(pl.last["scores"])

    def test_readiness_closure_probes_with_public_inputs(self):
        b = map_boundary()
        probe = FakeProbe()
        pl = player(rules=PathRules.load(CONFIG), probe=probe, ordinal=11)
        pl.choose(b.obs, legal(b), RoomFlags())
        self.assertEqual(len(probe.calls), 1)
        call = probe.calls[0]
        self.assertEqual(call["burning"], False)
        self.assertEqual(call["relic_counters"], {"burning_blood": 0, "pen_nib": 7})
        self.assertEqual(call["decision_seed"], derive_seed("stage1-probe", 11, 1, 5))
        self.assertEqual((pl.summary()["probe_calls"], pl.summary()["probe_cpu_seconds"]), (1, 0.25))

    def test_cached_probe_result_counts_cpu_once(self):
        probe = FakeProbe()
        pl = player(rules=StubRules(), probe=probe)
        b = map_boundary()
        pl.choose(b.obs, legal(b), RoomFlags())
        pl.choose(b.obs, legal(b), RoomFlags())
        self.assertEqual((pl.summary()["probe_calls"], pl.summary()["probe_cpu_seconds"]), (2, 0.25))

    def test_illegal_map_action_is_a_stage1_error(self):
        class Illegal(StubRules):
            def choose_map(self, record, nodes, edges, moves, readiness, *, keys):
                return Choice(99, "map:path-rules-v1")

        b = map_boundary()
        with self.assertRaisesRegex(Stage1Error, "illegal map move 99"):
            player(rules=Illegal()).choose(b.obs, legal(b), RoomFlags())

    def test_map_passes_the_keys_flag_to_path_rules(self):
        for keys in (True, False):
            rules = StubRules()
            player(rules=rules, keys=keys).choose(map_boundary().obs, legal(map_boundary()), RoomFlags())
            self.assertEqual(rules.keys, [keys])

    def test_card_only_map_goes_to_the_heuristic(self):
        b = map_boundary()
        heuristic = FakeHeuristic(Choice(1, "map"))
        choice = player(heuristic=heuristic, arm="card-only").choose(b.obs, legal(b), RoomFlags())
        self.assertEqual((choice.action, choice.rule), (1, "heuristic:map"))


if __name__ == "__main__":
    unittest.main()
