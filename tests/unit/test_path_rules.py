import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from spire_learn.neural.elite_probe import ProbeResult
from spire_learn.neural.noncombat_heuristic import Choice
from spire_learn.neural.path_rules import (
    PATH_RULES_SHA256, PathRules, PathRulesError, enumerate_paths)
from spire_learn.neural.run_record import Option, RunStateRecord

CONFIG = Path(__file__).resolve().parents[2] / "configs/neural/run-decisions/path-rules-v1.json"


def node(row, kind, *, burning=0, visited=0, resolved=None):
    n = {"row": row, "floor": row, "x": 0, "y": row, "kind": kind, "burning": burning,
         "visited": visited, "revealed": 1}
    if visited:
        n["resolved_room"] = resolved or kind
    return n


def build(kinds, edges, extra=None):
    """kinds: {row: kind}; the boss is the node of kind boss."""
    extra = extra or {}
    nodes = [node(row, kind, **extra.get(row, {})) for row, kind in sorted(kinds.items())]
    return nodes, edges


def chain(start, kinds, boss):
    """A chain of rooms starting at row ``start`` ending in ``boss``; returns kinds, edges."""
    rows = {start + i: kind for i, kind in enumerate(kinds)}
    edges = [(start + i, start + i + 1) for i in range(len(kinds) - 1)]
    edges.append((start + len(kinds) - 1, boss))
    return rows, edges


def two_chains(a, b):
    """Two chains from rows 0 and 10 to a boss at row 99."""
    ka, ea = chain(0, a, 99)
    kb, eb = chain(10, b, 99)
    return {**ka, **kb, 99: "boss"}, ea + eb


def record(**kw):
    base = dict(character="ironclad", ascension=20, act=1, floor=3, hp=80, max_hp=100, gold=0, deck=(),
                relics=(), potions=(None, None, None), keys=(False, False, False))
    base.update(kw)
    return RunStateRecord(**base)


class Probe:
    def __init__(self, ready=True, loss=10.0, burning_ready=None, burning_loss=None):
        self.answers = {False: (ready, loss),
                        True: (ready if burning_ready is None else burning_ready,
                               loss if burning_loss is None else burning_loss)}
        self.calls = []

    def __call__(self, burning):
        self.calls.append(burning)
        ready, loss = self.answers[burning]
        return ready, ProbeResult(fights=3, deaths=0 if ready else 1, mean_hp_loss=loss, cpu_seconds=0.0)


def rules():
    return PathRules.load(CONFIG)


def choose(kinds, edges, *, rec=None, moves=None, probe=None, extra=None, keys=True):
    nodes, edges = build(kinds, edges, extra)
    moves = [(0, 0), (1, 10)] if moves is None else moves
    probe = probe or Probe()
    return rules().choose_map(rec or record(), nodes, edges, moves, probe, keys=keys), probe


class EnumerateTests(unittest.TestCase):
    def test_enumerate_paths_simple_dag(self):
        nodes, edges = build({0: "monster", 1: "elite", 2: "rest", 3: "shop", 4: "boss"},
                             [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)])
        self.assertEqual(enumerate_paths(nodes, edges, [0], 4, max_paths=10), [[0, 1, 3], [0, 2, 3]])

    def test_enumerate_paths_cap_raises(self):
        kinds = {0: "monster", 1: "monster", 2: "monster", 3: "monster", 4: "boss"}
        nodes, edges = build(kinds, [(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 4)])
        self.assertEqual(len(enumerate_paths(nodes, edges, [0], 4, max_paths=3)), 3)
        with self.assertRaises(PathRulesError):
            enumerate_paths(nodes, edges, [0], 4, max_paths=2)

    def test_top_row_without_edges_ends_path(self):
        nodes, edges = build({0: "monster", 1: "rest"}, [(0, 1)])
        self.assertEqual(enumerate_paths(nodes, edges, [0], 99, max_paths=5), [[0, 1]])


class ScoreTests(unittest.TestCase):
    def test_elite_fire_combo_preferred_when_ready(self):
        kinds, edges = two_chains(["elite", "rest"], ["monster", "rest"])
        choice, probe = choose(kinds, edges, moves=[(5, 0), (6, 10)], probe=Probe(ready=True))
        self.assertEqual(choice, Choice(5, "map:path-rules-v1"))

    def test_fires_only_when_unready(self):
        kinds, edges = two_chains(["elite", "rest"], ["monster", "rest"])
        choice, _ = choose(kinds, edges, moves=[(5, 0), (6, 10)], probe=Probe(ready=False))
        self.assertEqual(choice.action, 6)

    def test_ready_elite_without_fire_scores_zero(self):
        kinds, edges = two_chains(["elite", "shop"], ["monster", "shop"])
        choice, _ = choose(kinds, edges, moves=[(0, 0), (1, 10)], probe=Probe(ready=True))
        self.assertEqual(choice.action, 1)  # elite 0 + shop .5 < monster 1 + shop .5

    def test_fire_value_with_both_relics(self):
        kinds, edges = two_chains(["rest"], ["monster"])
        moves = [(0, 0), (1, 10)]
        self.assertEqual(choose(kinds, edges, moves=moves)[0].action, 0)
        both = record(relics=("coffee_dripper", "fusion_hammer"))
        self.assertEqual(choose(kinds, edges, rec=both, moves=moves)[0].action, 1)
        kinds2, edges2 = two_chains(["rest"], ["monster", "event"])  # 1.6 against a fire
        self.assertEqual(choose(kinds2, edges2, moves=moves)[0].action, 0)  # fire 2.0
        hammer = record(relics=("fusion_hammer",))
        self.assertEqual(choose(kinds2, edges2, rec=hammer, moves=moves)[0].action, 1)  # fire 1.0

    def test_no_usable_fire_earns_no_combo(self):
        kinds, edges = two_chains(["elite", "rest"], ["monster", "shop"])
        both = record(relics=("coffee_dripper", "fusion_hammer"), keys=(True, False, False))
        choice, _ = choose(kinds, edges, rec=both, probe=Probe(ready=True))
        self.assertEqual(choice.action, 1)
        # Keys off: Recall is never taken, so a fire worth nothing is no use either.
        both = record(relics=("coffee_dripper", "fusion_hammer"))
        choice, _ = choose(kinds, edges, rec=both, probe=Probe(ready=True), keys=False)
        self.assertEqual(choice.action, 1)

    def test_any_fire_counts_for_the_missing_ruby_key(self):
        """Ruling P1: with keys on and the Ruby key missing, any fire is usable (Recall), even worth 0."""
        kinds, edges = two_chains(["elite", "rest"], ["monster", "shop"])
        both = record(relics=("coffee_dripper", "fusion_hammer"))
        choice, _ = choose(kinds, edges, rec=both, probe=Probe(ready=True))
        self.assertEqual(choice.action, 0)  # elite combo 3 + fire 0 > monster 1 + shop 0.5

    def test_event_equals_monster_with_full_potions(self):
        kinds, edges = two_chains(["event"], ["monster"])
        self.assertEqual(choose(kinds, edges, moves=[(0, 0), (1, 10)])[0].action, 1)
        full = record(potions=("a", "b", "c"))
        self.assertEqual(choose(kinds, edges, rec=full, moves=[(0, 0), (1, 10)])[0].action, 0)  # tie, lowest

    def test_question_scores_as_event(self):
        kinds, edges = two_chains(["question"], ["shop"])
        self.assertEqual(choose(kinds, edges)[0].action, 0)  # .6 > .5

    def test_unknown_kind_raises(self):
        kinds, edges = two_chains(["padding"], ["monster"])
        with self.assertRaises(PathRulesError):
            choose(kinds, edges)

    def test_act1_hard_pool_penalty_before_first_fire(self):
        four = ["monster"] * 4
        kinds, edges = two_chains(four, ["monster", "monster", "monster", "event"])
        self.assertEqual(choose(kinds, edges)[0].action, 1)  # 4-1 < 3.6
        kinds, edges = two_chains(["monster"] * 3 + ["rest", "monster"], ["monster", "monster", "monster", "event"])
        self.assertEqual(choose(kinds, edges)[0].action, 0)  # fire first: no penalty

    def test_penalty_only_in_act1(self):
        kinds, edges = two_chains(["monster"] * 4, ["monster", "monster", "monster", "event"])
        self.assertEqual(choose(kinds, edges, rec=record(act=2))[0].action, 0)

    def test_visited_history_counts_toward_easy_pool(self):
        extra = {100: dict(visited=1, resolved="monster"), 101: dict(visited=1, resolved="monster")}
        kinds, edges = two_chains(["monster", "monster"], ["monster", "event"])
        kinds = {**kinds, 100: "monster", 101: "question"}
        # one easy fight left: the second monster of chain 0 is a hard fight (2 - 1 = 1) vs chain 1 (1.6)
        self.assertEqual(choose(kinds, edges, extra=extra)[0].action, 1)
        # without that history both monsters are easy and chain 0 wins
        self.assertEqual(choose(*two_chains(["monster", "monster"], ["monster", "event"]))[0].action, 0)
        # a visited fire means the first fire has passed
        extra[102] = dict(visited=1, resolved="rest")
        kinds[102] = "rest"
        self.assertEqual(choose(kinds, edges, extra=extra)[0].action, 0)

    def test_unvisited_resolved_room_is_ignored(self):
        kinds, edges = two_chains(["monster"] * 4, ["monster", "monster", "monster", "event"])
        kinds[100] = "question"
        kinds[101] = "question"
        nodes, edges = build(kinds, edges)
        base = rules().choose_map(record(), nodes, edges, [(0, 0), (1, 10)], Probe(), keys=True)
        self.assertEqual(base.action, 1)  # hard-pool penalty before any fire
        for n in nodes:
            if n["row"] in (100, 101):
                n["resolved_room"] = "rest"  # unvisited: reading it would mark the first fire as passed
        again = rules().choose_map(record(), nodes, edges, [(0, 0), (1, 10)], Probe(), keys=True)
        self.assertEqual(again, base)

    def test_hp_floor_drops_path(self):
        kinds, edges = two_chains(["monster"], ["shop"])
        low = record(hp=15)  # a hallway fight costs 12 -> 3 < 10
        self.assertEqual(choose(kinds, edges, rec=low)[0].action, 1)

    def test_hp_floor_all_fail_keeps_all(self):
        kinds, edges = two_chains(["monster"], ["monster", "monster"])
        low = record(hp=5)
        self.assertEqual(choose(kinds, edges, rec=low)[0].action, 1)  # plain scores

    def test_hp_walk_uses_probe_loss_and_fire_rest(self):
        kinds, edges = two_chains(["elite", "rest", "monster"], ["shop"])
        # elite costs 70 of 80 hp -> 10 (>= floor 10), rest heals back, monster ok
        ok, _ = choose(kinds, edges, probe=Probe(ready=True, loss=70.0))
        self.assertEqual(ok.action, 0)
        # 72 loss -> 8 < 10 dropped
        bad, _ = choose(kinds, edges, probe=Probe(ready=True, loss=72.0))
        self.assertEqual(bad.action, 1)

    def test_coffee_dripper_fire_does_not_heal(self):
        kinds, edges = two_chains(["elite", "rest", "monster", "monster"], ["shop"])
        rec = record(relics=("coffee_dripper",))
        # elite -> 20 hp, no rest heal, two monsters at 12 each -> 20-12=8 < 10
        choice, _ = choose(kinds, edges, rec=rec, probe=Probe(ready=True, loss=60.0))
        self.assertEqual(choice.action, 1)
        choice, _ = choose(kinds, edges, rec=record(), probe=Probe(ready=True, loss=60.0))
        self.assertEqual(choice.action, 0)  # rests (20 < 50 -> +30 = 50), then 38, 26

    def test_probe_called_lazily_and_once(self):
        kinds, edges = two_chains(["monster"], ["monster"])
        choice, probe = choose(kinds, edges)
        self.assertEqual(probe.calls, [])
        kinds, edges = two_chains(["elite", "rest"], ["elite", "rest"])
        _, probe = choose(kinds, edges)
        self.assertEqual(probe.calls, [False])

    def test_winged_move_is_scored(self):
        kinds, edges = two_chains(["monster"], ["monster"])
        kinds[50] = "rest"
        edges = edges + [(50, 99)]
        choice, _ = choose(kinds, edges, moves=[(0, 0), (1, 10), (2, 50)])
        self.assertEqual(choice.action, 2)


class KeyTests(unittest.TestCase):
    def test_act3_requires_fire_and_chest_for_missing_keys(self):
        kinds, edges = two_chains(["monster", "monster", "monster"], ["rest", "treasure"])
        rec = record(act=3)
        choice, _ = choose(kinds, edges, rec=rec)
        self.assertEqual(choice, Choice(1, "map:path-rules-v1"))
        kinds, edges = two_chains(["monster", "monster", "monster"], ["rest", "shop"])
        # fire but no chest: sapphire missing -> neither is eligible
        choice, _ = choose(kinds, edges, rec=rec)
        self.assertEqual(choice.rule, "map:key-constraint-dropped")
        # ruby held: only the chest is needed
        kinds, edges = two_chains(["monster", "monster", "monster"], ["shop", "treasure"])
        choice, _ = choose(kinds, edges, rec=record(act=3, keys=(True, False, False)))
        self.assertEqual((choice.action, choice.rule), (1, "map:path-rules-v1"))
        # both held: unconstrained
        choice, _ = choose(kinds, edges, rec=record(act=3, keys=(True, True, False)))
        self.assertEqual(choice.action, 0)

    def test_act2_has_no_key_constraint(self):
        kinds, edges = two_chains(["monster", "monster", "monster"], ["rest", "treasure"])
        self.assertEqual(choose(kinds, edges, rec=record(act=2))[0].action, 0)

    def test_unsatisfiable_key_constraint_dropped(self):
        kinds, edges = two_chains(["monster", "monster"], ["shop"])
        choice, _ = choose(kinds, edges, rec=record(act=3))
        self.assertEqual(choice, Choice(0, "map:key-constraint-dropped"))

    def test_emerald_burning_elite_counts_as_combo(self):
        kinds, edges = two_chains(["elite", "shop"], ["monster", "shop"])
        extra = {0: dict(burning=1)}
        probe = Probe(ready=False, burning_ready=True)
        choice, probe = choose(kinds, edges, extra=extra, probe=probe)
        self.assertEqual(choice.action, 0)
        self.assertEqual(probe.calls, [True])
        held = record(keys=(False, False, True))
        choice, _ = choose(kinds, edges, rec=held, extra=extra, probe=Probe(ready=False, burning_ready=True))
        self.assertEqual(choice.action, 1)  # no emerald bonus once held

    def test_emerald_combo_doubles_in_act3(self):
        kinds, edges = two_chains(["elite", "shop", "rest"], ["monster", "monster", "monster", "rest", "treasure"])
        extra = {0: dict(burning=1)}
        rec = record(act=3, keys=(True, True, False))
        choice, _ = choose(kinds, edges, rec=rec, extra=extra, probe=Probe(ready=True, loss=1.0))
        self.assertEqual(choice.action, 0)  # 6 + 0.5 + 2 vs 3+2+1

    def test_keys_off_burning_elite_scores_plain(self):
        """Keys off: a ready burning elite earns no Emerald combo; only a following usable fire counts."""
        kinds, edges = two_chains(["elite", "shop"], ["monster", "shop"])
        extra = {0: dict(burning=1)}
        on, _ = choose(kinds, edges, extra=extra, probe=Probe(ready=False, burning_ready=True))
        self.assertEqual(on.action, 0)
        off, probe = choose(kinds, edges, extra=extra, probe=Probe(ready=False, burning_ready=True), keys=False)
        self.assertEqual(off.action, 1)  # elite 0 + shop .5 < monster 1 + shop .5
        self.assertEqual(probe.calls, [True])
        # A ready burning elite followed by a fire still earns the plain elite/fire combo with keys off.
        kinds, edges = two_chains(["elite", "rest"], ["monster", "rest"])
        off, _ = choose(kinds, edges, extra=extra, probe=Probe(ready=False, burning_ready=True), keys=False)
        self.assertEqual(off.action, 0)
        # Act 3, keys off: no doubling either.
        kinds, edges = two_chains(["elite", "shop", "rest"], ["monster", "monster", "monster", "rest", "treasure"])
        rec = record(act=3, keys=(True, True, False))
        off, _ = choose(kinds, edges, rec=rec, extra=extra, probe=Probe(ready=True, loss=1.0), keys=False)
        self.assertEqual(off.action, 1)  # 3 + 0.5 + 2 = 5.5 < 3 + 2 + 1 = 6

    def test_keys_off_has_no_act3_key_constraint(self):
        kinds, edges = two_chains(["monster", "monster", "monster"], ["rest", "treasure"])
        off, _ = choose(kinds, edges, rec=record(act=3), keys=False)
        self.assertEqual(off, Choice(0, "map:path-rules-v1"))  # 3 = 2 + 1: a tie goes to the lowest action
        on, _ = choose(kinds, edges, rec=record(act=3))
        self.assertEqual(on, Choice(1, "map:path-rules-v1"))
        kinds, edges = two_chains(["monster", "monster"], ["shop"])
        off, _ = choose(kinds, edges, rec=record(act=3), keys=False)
        self.assertEqual(off, Choice(0, "map:path-rules-v1"))  # never "key-constraint-dropped"

    def test_keys_flag_is_required(self):
        nodes, edges = build(*two_chains(["monster"], ["shop"]))
        with self.assertRaises(TypeError):
            rules().choose_map(record(), nodes, edges, [(0, 0), (1, 10)], Probe())

    def test_key_override_recall_and_sapphire_only_in_act3(self):
        r = rules()
        ruby = [Option("rest", "rest"), Option("key", "ruby")]
        sapphire = [Option("chest", "open"), Option("key", "sapphire")]
        self.assertEqual(r.key_override(record(act=3), "campfire", ruby), 1)
        self.assertIsNone(r.key_override(record(act=2), "campfire", ruby))
        self.assertIsNone(r.key_override(record(act=3, keys=(True, False, False)), "campfire", ruby))
        self.assertEqual(r.key_override(record(act=3), "sapphire", sapphire), 1)
        self.assertIsNone(r.key_override(record(act=1), "sapphire", sapphire))
        self.assertIsNone(r.key_override(record(act=3, keys=(False, True, False)), "sapphire", sapphire))
        self.assertIsNone(r.key_override(record(act=3), "campfire", sapphire))
        self.assertIsNone(r.key_override(record(act=3), "event", ruby))


class LoadAndShortcutTests(unittest.TestCase):
    def test_config_hash_pinned(self):
        self.assertEqual(hashlib.sha256(CONFIG.read_bytes()).hexdigest(), PATH_RULES_SHA256)
        PathRules.load(CONFIG)
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory) / "path-rules-v1.json"
            data = json.loads(CONFIG.read_text())
            data["rest_heal"] = 0.5
            copy.write_text(json.dumps(data))
            with self.assertRaises(PathRulesError):
                PathRules.load(copy)
            self.assertIsInstance(PathRules.load(copy, smoke=True), PathRules)

    def test_easy_pool_values_are_integers_with_source(self):
        data = json.loads(CONFIG.read_text())
        self.assertEqual(data["easy_pool"], {"1": 3, "2": 2, "3": 2})
        self.assertTrue(all(type(v) is int for v in data["easy_pool"].values()))
        self.assertIn("world.rs", data["easy_pool_source"])

    def test_single_move_and_act4_skip_probe(self):
        kinds, edges = two_chains(["elite", "rest"], ["monster", "rest"])
        choice, probe = choose(kinds, edges, moves=[(7, 0)])
        self.assertEqual((choice.action, probe.calls), (7, []))
        choice, probe = choose(kinds, edges, rec=record(act=4), moves=[(9, 0), (4, 10), (6, 5)])
        self.assertEqual((choice.action, probe.calls), (4, []))

    def test_no_moves_raises(self):
        kinds, edges = two_chains(["monster"], ["monster"])
        with self.assertRaises(PathRulesError):
            choose(kinds, edges, moves=[])


if __name__ == "__main__":
    unittest.main()
