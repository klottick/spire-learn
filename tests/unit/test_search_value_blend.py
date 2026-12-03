"""The value-blend teacher's value pass over scripted arenas (no Gym runtime, no torch).

Values use the real ``ValueRule``, ``RootContext`` and ``terminal_value``; arenas, branches and the value function are
fakes. A play-out arena follows the native one-move route (``step_many`` then ``playout_many``).
"""

import hashlib
import math
import random
import struct
import unittest
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock, patch

from spire_learn.neural import search_value, search_view
from spire_learn.neural import search_value_blend as svb
from spire_learn.neural.contracts import BufferArray, buffer_values
from spire_learn.neural.gym_contracts import GYM_V1_2_8_CONTRACT
from spire_learn.neural.search_one_move import ActionStat, one_move_values, playout_seed
from spire_learn.neural.search_value import RootContext, _charge_bonus, terminal_value
from spire_learn.neural.search_value_blend import (
    GAP_CATEGORIES, S1_LABEL_RULE, VALUE_GROUP_ROWS, RootRefused, SearchRecord, ValueBlendConfig, ValueTelemetry,
    canonical_payload, search_payload_sha256, value_arena_options, value_blend_values, value_seed,
)
from spire_learn.neural.search_view import View
from tests.unit import _search_fakes as fakes
from tests.unit.test_search_native_playouts import playout_result, summary

RULE = S1_LABEL_RULE
POLICY = "no-potions-v2"
VIEW = View(fakes.descriptor())
ROOT_FIELDS = {"hp": 50, "max_hp": 80, "potions": ("fire_potion",)}
ROOT = RootContext.from_observation(VIEW, fakes.observation(**ROOT_FIELDS, verbs=("play_card",)), RULE)
SEED = 7


class Unsupported(Exception):
    pass


class StateError(Exception):
    pass


class Fault(Exception):
    pass


def config(lam=1.0, samples=0, value_samples=4):
    return ValueBlendConfig("artifacts/s1", "a" * 64, "b" * 64, lam, samples, value_samples, 80, "native", RULE,
                            POLICY, "realised_v2", False)


def live(hp=50, max_hp=80, potions=("fire_potion",), verbs=("play_card",)):
    return {"kind": "live", "obs": fakes.observation(hp=hp, max_hp=max_hp, potions=potions, verbs=verbs)}


def terminal(reason, *, cleanup=40, max_hp=80, potions=("fire_potion",)):
    hp = 0 if reason == "death" else cleanup
    obs = fakes.observation(hp=hp, max_hp=max_hp, cleanup=None if reason == "death" else cleanup, potions=potions)
    return {"kind": "terminal", "obs": obs, "reason": reason,
            "reward": {"victory": 1.0, "death": -1.0, "escaped": 0.0}[reason]}


REFUSED = {"kind": "refused"}


class Branch:
    def __init__(self, arena, sample):
        self.arena, self.sample, self.closed, self.action = arena, sample, False, None
        arena.live += 1
        arena.max_live = max(arena.max_live, arena.live)
        arena.created += 1

    def step(self, action, view="full"):
        """The scalar route ``step_branches`` takes after a whole-call refusal."""
        self.arena.scalar_steps += 1
        row = self.arena.script(action, self.sample)
        if row["kind"] == "refused":
            raise Unsupported("a legal hidden-order pick")
        observations, rewards, terminated, truncated, info = self.arena.stack([row])
        return ({key: values[0] for key, values in observations.items()}, rewards[0], terminated[0], truncated[0],
                {"terminal_reason": row["reason"]} if row.get("reason") else {})

    def close(self):
        if not self.closed:
            self.closed = True
            self.arena.live -= 1


class Arena:
    """A value arena: ``script(action, sample)`` gives each branch's one-step row."""

    def __init__(self, script, name="value", log=None, limit=None):
        self.script, self.name, self.log = script, name, log if log is not None else []
        self.limit = limit
        self.live = self.max_live = self.created = self.scalar_steps = 0
        self.branches, self.steps, self.closed = [], [], False

    def observation_spec(self):
        return fakes.descriptor()

    def branch(self, sample):
        if self.limit is not None and self.live >= self.limit:
            raise AssertionError("live branch limit reached")
        branch = Branch(self, sample)
        self.branches.append(branch)
        return branch

    def stack(self, rows):
        observations = [row.get("obs") or fakes.observation(verbs=("play_card",)) for row in rows]
        reasons = [row.get("reason") for row in rows]
        faults = [{"stage": "step", "committed": row["committed"]} if row["kind"] == "fault" else None for row in rows]
        info = {"terminal_reason": reasons, "_terminal_reason": [reason is not None for reason in reasons],
                "fault": faults}
        return ({key: [obs[key] for obs in observations] for key in observations[0]},
                [row.get("reward", 0.0) for row in rows], [row["kind"] == "terminal" for row in rows],
                [row["kind"] == "truncated" for row in rows], info)

    def step_many(self, branches, actions, *, view):
        self.steps.append({"rows": len(branches), "live": self.live, "view": view})
        rows = [self.script(action, branch.sample) for branch, action in zip(branches, actions)]
        if any(row["kind"] == "refused" for row in rows):
            raise Unsupported("preflight")
        self.last = self.stack(rows)
        return self.last

    def close(self):
        self.closed = True
        self.log.append(("close", self.name))


class PlayoutArena(Arena):
    """The one-move native route: every root step is live; ``playout_many`` scores by (action, sample)."""

    def __init__(self, log=None, fault=False):
        super().__init__(lambda action, sample: live(verbs=("play_card",)), "playout", log)
        self.fault, self.playouts = fault, 0

    def step_many(self, branches, actions, *, view):
        for branch, action in zip(branches, actions):
            branch.action = action
        return super().step_many(branches, actions, view=view)

    def playout_many(self, branches, **options):
        self.playouts += len(branches)
        rows = [summary(player=(30 + 5 * branch.action + branch.sample, 80), potions=("fire_potion",))
                for branch in branches]
        faults = [{"stage": "step", "committed": True}] + [None] * (len(rows) - 1) if self.fault else None
        return playout_result(rows, faults, rule_id="spire-gym-public-playout-tiered-v1")


class Factory:
    def __init__(self, arenas, log):
        self.arenas, self.log, self.calls = list(arenas), log, []
        self.refuse = None

    def __call__(self, seed, **options):
        self.calls.append((seed, options))
        if self.refuse is not None and len(self.calls) in self.refuse:
            raise Unsupported("a pre-rolled value has no consistent set")
        arena = self.arenas.pop(0)
        self.log.append(("open", arena.name))
        return arena


class ValueFn:
    """``unique(frames)`` is what the call reports as its distinct network rows (default: no duplicates)."""

    def __init__(self, predict=lambda obs: 0.25, unique=len):
        self.predict, self.unique, self.calls, self.checked = predict, unique, [], []
        self.last_unique_scored = 0

    def check_arena(self, descriptor):
        self.checked.append(descriptor)

    def __call__(self, frames):
        self.calls.append(list(frames))
        self.last_unique_scored = self.unique(frames)
        return [self.predict(frame) for frame in frames]


def choose(stats, rng):
    """``search_teacher_entry._decision``'s tie rule."""
    best = max(stat.mean for stat in stats.values())
    return rng.choice([action for action, stat in stats.items() if stat.mean == best])


def mean(values):
    total = 0.0
    for value in values:
        total += value
    return total / len(values)


class ValueBlendTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(search_view, "_native_errors", return_value=(Unsupported, StateError, Fault)))
        self.enterContext(patch.object(search_view, "_native_contract", return_value=GYM_V1_2_8_CONTRACT))
        self.log = []

    def run_pass(self, cfg, legal, script=None, *, value_fn=None, root=ROOT, value_arena=None, playout_arena=None,
                 factory=None):
        arenas = []
        if cfg.lam < 1:
            arenas.append(playout_arena or PlayoutArena(self.log))
        if cfg.lam > 0:
            arenas.append(value_arena or Arena(script, log=self.log))
        self.arenas = arenas
        self.factory = factory or Factory(arenas, self.log)
        self.value_fn = value_fn or ValueFn()
        return value_blend_values(self.factory, legal, cfg=cfg, value_fn=self.value_fn, research_seed=SEED,
                                  root=root)

    def one_move_reference(self, samples, legal):
        arena = PlayoutArena()
        stats = one_move_values(arena, legal, View(arena.observation_spec()), samples=samples, playout_steps=80,
                                playout_backend="native", value_rule=RULE, playout_policy=POLICY,
                                research_seed=SEED, root=ROOT)
        return stats, arena

    def test_lambda_zero_is_one_move(self):
        legal = [0, 1, 2]
        stats, telemetry = self.run_pass(config(lam=0.0, samples=4), legal)
        reference, _ = self.one_move_reference(4, legal)
        self.assertEqual(stats, reference)
        self.assertEqual(list(stats), legal)
        choice, expected = choose(stats, random.Random(3)), choose(reference, random.Random(3))
        self.assertEqual(canonical_payload(choice, stats, legal, telemetry.playout_simulations),
                         canonical_payload(expected, reference, legal, 4 * len(legal)))
        self.assertEqual(telemetry, ValueTelemetry(playout_simulations=12))
        # One arena, the one-move teacher's, opened with the research seed; no value arena, no network.
        (seed, options), = self.factory.calls
        self.assertEqual(seed, SEED)
        self.assertEqual(options["limits"], {"max_live_branches": 12 + 8, "max_branches": 12 + 8,
                                             "max_steps_per_branch": 82, "max_total_steps": 12 * 82})
        self.assertEqual((self.value_fn.calls, self.value_fn.checked), ([], []))
        self.assertTrue(self.arenas[0].closed)

    def test_lambda_one_runs_no_playouts(self):
        stats, telemetry = self.run_pass(config(lam=1.0, samples=0, value_samples=3), [0, 1], lambda a, s: live())
        (seed, options), = self.factory.calls
        self.assertEqual((seed, options["limits"]["max_steps_per_branch"]), (value_seed(SEED), 2))
        self.assertEqual(stats, {0: ActionStat(0.25, 3, 0), 1: ActionStat(0.25, 3, 0)})
        self.assertEqual((telemetry.playout_simulations, telemetry.value_rows, telemetry.created), (0, 6, 6))

    def test_blend_is_weighted(self):
        legal = [0, 1, 2]
        predictions = {50: 0.1, 51: -0.35, 52: 0.7}
        cfg = config(lam=0.3, samples=3, value_samples=4)
        stats, telemetry = self.run_pass(cfg, legal, lambda action, sample: live(hp=50 + action),
                                         value_fn=ValueFn(lambda obs: predictions[obs["player"][0]]))
        reference, _ = self.one_move_reference(3, legal)
        for action in legal:
            value = mean([predictions[50 + action]] * 4)
            self.assertEqual(stats[action], ActionStat(0.3 * value + (1 - 0.3) * reference[action].mean, 3,
                                                       reference[action].refused))
        self.assertNotEqual(len({stat.mean for stat in stats.values()}), 1)
        self.assertEqual((telemetry.playout_simulations, telemetry.value_rows), (9, 12))

    def test_terminal_successor_uses_exact_value(self):
        rows = {0: terminal("victory", cleanup=30), 1: terminal("death"), 2: terminal("escaped", cleanup=40)}
        stats, telemetry = self.run_pass(config(value_samples=2), [0, 1, 2], lambda action, sample: rows[action])
        for action, row in rows.items():
            exact = terminal_value(RULE, ROOT, VIEW, row["obs"], row["reward"], row["reason"])
            self.assertEqual(stats[action], ActionStat(mean([exact, exact]), 2, 0))
        self.assertEqual(stats[1].mean, -1.0)
        self.assertEqual(self.value_fn.calls, [])
        self.assertEqual((telemetry.terminal, telemetry.scored_by_net, telemetry.created), (6, 0, 6))
        self.assertEqual(telemetry.unique_scored, 0)

    def test_live_value_and_bonus(self):
        # (successor fields, prediction, expected value, approximated)
        fire = ("fire_potion",)
        spent = _charge_bonus(RULE, ROOT, 80, ())
        gained_max = _charge_bonus(RULE, ROOT, 85, ROOT.potions)
        self.assertLess(spent, 0)
        self.assertGreater(gained_max, 0)
        cases = [
            ({"hp": 41}, 0.3, 0.3, False),
            ({"hp": 42}, -1.0, -1.0, False),
            ({"hp": 43}, 1.7, 1.0, False),
            ({"hp": 44, "potions": ()}, 0.3, 0.3 + spent, True),
            ({"hp": 45, "max_hp": 85}, 0.3, 0.3 + gained_max, True),
            ({"hp": 46, "max_hp": 85}, 0.99, 1.0, True),
            ({"hp": 47, "potions": ()}, -0.99, -1.0, True),
        ]
        predictions = {fields["hp"]: predicted for fields, predicted, _, _ in cases}
        stats, telemetry = self.run_pass(config(value_samples=1), list(range(len(cases))),
                                         lambda action, sample: live(**{"potions": fire, **cases[action][0]}),
                                         value_fn=ValueFn(lambda obs: predictions[obs["player"][0]]))
        for action, (_, _, expected, _) in enumerate(cases):
            self.assertEqual(stats[action].mean, expected, action)
        self.assertEqual(stats[0].mean, 0.3)  # unchanged resources: exactly the clamped prediction
        self.assertEqual(stats[1].mean, -1.0)
        approximated = sum(flag for *_, flag in cases)
        self.assertEqual((telemetry.scored_by_net, telemetry.approximated, telemetry.terminal),
                         (7, approximated, 0))
        self.assertEqual(approximated, 4)

    def test_refused_value_branch(self):
        views = []

        def arena_view(descriptor):
            views.append(Mock(wraps=View(descriptor)))
            return views[-1]

        script = lambda action, sample: REFUSED if (action, sample) == (0, 2) else live()  # noqa: E731
        with patch.object(svb, "View", side_effect=arena_view):
            stats, telemetry = self.run_pass(config(value_samples=4), [0, 1], script,
                                             value_fn=ValueFn(lambda obs: 0.5))
        self.assertEqual(stats[0], ActionStat(mean([0.5, 0.5, -1.0, 0.5]), 4, 1))
        self.assertEqual(stats[1], ActionStat(0.5, 4, 0))
        self.assertEqual((telemetry.value_refused, telemetry.scored_by_net, telemetry.created), (1, 7, 8))
        frames, = self.value_fn.calls
        self.assertEqual(len(frames), 7)
        view, = views  # the value arena's own view reads its rows
        self.assertEqual(view.legal.call_count, 7)  # the refused row never reaches the observation checks
        # A refused branch scores search_value.REFUSED_VALUE, the one-move teacher's constant.
        self.assertIs(svb.REFUSED_VALUE, search_value.REFUSED_VALUE)
        with patch.object(svb, "REFUSED_VALUE", -0.5):
            stats, _ = self.run_pass(config(value_samples=4), [0, 1], script, value_fn=ValueFn(lambda obs: 0.5))
        self.assertEqual(stats[0], ActionStat(mean([0.5, 0.5, -0.5, 0.5]), 4, 1))

    def test_value_rows_read_with_the_arena_view(self):
        """Value rows are read with ``View(arena.observation_spec())``, never the decision's view: an arena whose
        player columns are laid out differently is still read correctly."""
        order = list(reversed(fakes.PLAYER))  # hp_after_cleanup, hp_before_healing, max_hp, hp

        def permuted(observation):
            def columns(values):
                return fakes.Arr([values[fakes.PLAYER.index(name)] for name in order])

            return {**observation, "player": columns(observation["player"]),
                    "player_known": columns(observation["player_known"])}

        descriptor = fakes.descriptor()
        descriptor["tensors"][0]["columns"] = [{"field": name} for name in order]
        win = terminal("victory", cleanup=30)
        rows = {0: live(hp=50), 1: win}

        class PermutedArena(Arena):
            def observation_spec(self):
                return descriptor

        arena = PermutedArena(lambda action, sample: {**rows[action], "obs": permuted(rows[action]["obs"])},
                              log=self.log)
        stats, telemetry = self.run_pass(config(value_samples=1), [0, 1], value_arena=arena,
                                         value_fn=ValueFn(lambda obs: 0.3))
        exact = terminal_value(RULE, ROOT, VIEW, win["obs"], 1.0, "victory")
        self.assertEqual(stats, {0: ActionStat(0.3, 1, 0), 1: ActionStat(exact, 1, 0)})
        self.assertEqual((telemetry.approximated, telemetry.scored_by_net, telemetry.terminal), (0, 1, 1))
        self.assertEqual(self.value_fn.checked, [descriptor])

    def test_rereference_diagnostic(self):
        root_fields = {"hp": 50, "max_hp": 80, "potions": ("fairy_potion", "fire_potion")}
        root = RootContext.from_observation(VIEW, fakes.observation(**root_fields), RULE)
        both = ("fairy_potion", "fire_potion")
        rows = [
            terminal("death", potions=()),  # potions spent: clamped to -1, gap 0
            terminal("death", potions=both + ("fire_potion",)),  # a potion gained: gap +0.06
            terminal("escaped", cleanup=40, potions=both),  # nothing changed: gap 0
            terminal("escaped", cleanup=45, max_hp=90, potions=both),  # max HP +10: gap -0.025
            terminal("victory", cleanup=40, max_hp=90, potions=both),  # gap 0.4 * 40 / 90 - 0.2
            terminal("victory", cleanup=0, potions=()),  # 0.55 - 0.21 = 0.34, saturated at 0.41: gap -0.07
            terminal("victory", cleanup=40, potions=()),  # 0.54 inside the band: gap exactly 0, not tallied
        ]
        stats, telemetry = self.run_pass(config(value_samples=1), list(range(len(rows))),
                                         lambda action, sample: rows[action], root=root)
        self.assertEqual(stats[5].mean, 0.41)
        diagnostic = telemetry.as_dict()["rereference"]
        self.assertEqual({name: diagnostic[name]["count"] for name in GAP_CATEGORIES},
                         {"death": 2, "escape": 2, "victory_max_hp": 1, "saturation": 1})
        self.assertAlmostEqual(diagnostic["death"]["gap_sum"], 0.06, places=12)
        self.assertAlmostEqual(diagnostic["escape"]["gap_sum"], -0.025, places=12)
        self.assertAlmostEqual(diagnostic["victory_max_hp"]["gap_sum"], 0.4 * 40 / 90 - 0.2, places=12)
        self.assertAlmostEqual(diagnostic["saturation"]["gap_sum"], -0.07, places=12)
        self.assertEqual(telemetry.terminal, 7)

    def test_invalid_rows_raise(self):
        bad = {"truncated": ({"kind": "truncated", "obs": fakes.observation(verbs=("play_card",))}, RuntimeError),
               "no-legal": (live(verbs=()), RuntimeError),
               "committed-fault": ({"kind": "fault", "committed": True}, Fault),
               "uncommitted-fault": ({"kind": "fault", "committed": False}, Fault)}
        for name, (row, error) in bad.items():
            with self.subTest(row=name):
                arena = Arena(lambda action, sample: row if (action, sample) == (1, 1) else live(), log=self.log)
                with self.assertRaises(error):
                    self.run_pass(config(value_samples=2), [0, 1, 2], value_arena=arena)
                self.assertEqual(self.value_fn.calls, [])
                self.assertTrue(arena.closed)
                self.assertTrue(all(branch.closed for branch in arena.branches))

    def test_mixed_batch(self):
        win = terminal("victory", cleanup=30)

        def script(action, sample):
            return {0: live(), 1: win, 2: REFUSED if sample == 0 else live(), 3: REFUSED}[action]

        stats, telemetry = self.run_pass(config(value_samples=2), [0, 1, 2, 3], script,
                                         value_fn=ValueFn(lambda obs: 0.2))
        exact = terminal_value(RULE, ROOT, VIEW, win["obs"], 1.0, "victory")
        self.assertEqual(stats, {0: ActionStat(mean([0.2, 0.2]), 2, 0), 1: ActionStat(mean([exact, exact]), 2, 0),
                                 2: ActionStat(mean([-1.0, 0.2]), 2, 1), 3: ActionStat(-1.0, 2, 2)})
        self.assertEqual((telemetry.created, telemetry.scored_by_net, telemetry.terminal, telemetry.value_refused),
                         (8, 3, 2, 3))
        self.assertEqual(len(self.arenas[0].steps), 1)  # one group, one batch call (then the scalar route)
        self.assertEqual(self.arenas[0].scalar_steps, 8)

    def test_value_arena_budget(self):
        cfg = config(lam=0.5, samples=2, value_samples=3)
        self.run_pass(cfg, list(range(5)), lambda action, sample: live())
        (playout_seed_used, _), (seed, options) = self.factory.calls
        self.assertEqual(playout_seed_used, SEED)
        self.assertEqual(seed, value_seed(SEED))
        self.assertEqual(options, {"observation": "compact", "capacity_preset": "standard-combat-compact-v1",
                                   "workers": 1, "limits": {"max_live_branches": 256, "max_branches": 3 * 5 + 8,
                                                            "max_steps_per_branch": 2,
                                                            "max_total_steps": 2 * (3 * 5 + 8)}})
        self.assertEqual(self.log, [("open", "playout"), ("close", "playout"), ("open", "value"), ("close", "value")])
        # Beyond the Gym's caps the value arena is refused before any arena opens.
        for key, cap in (("max_branches", 22), ("max_total_steps", 45), ("max_live_branches", 255)):
            with self.subTest(cap=key), patch.dict(svb.GYM_HARD_CAPS, {key: cap}):
                self.log = []
                with self.assertRaisesRegex(ValueError, key):
                    self.run_pass(cfg, list(range(5)), lambda action, sample: live())
                self.assertEqual(self.factory.calls, [])
        self.assertEqual(svb.GYM_HARD_CAPS, {"max_live_branches": 4096, "max_branches": 1 << 20,
                                             "max_steps_per_branch": 100_000, "max_total_steps": 100_000_000})
        with self.assertRaisesRegex(ValueError, "max_branches"):
            value_arena_options(64, (1 << 20) // 64)

    def test_group_bound_and_release(self):
        arena = Arena(lambda action, sample: live(), log=self.log, limit=VALUE_GROUP_ROWS)
        stats, telemetry = self.run_pass(config(value_samples=32), list(range(30)), value_arena=arena)
        self.assertEqual([step["rows"] for step in arena.steps], [256, 256, 256, 192])
        # Every live branch is in the group being stepped: the previous group was closed first.
        self.assertTrue(all(step["live"] == step["rows"] for step in arena.steps))
        self.assertEqual(arena.max_live, 256)
        self.assertEqual((arena.live, arena.created), (0, 960))
        self.assertEqual([len(frames) for frames in self.value_fn.calls], [256, 256, 256, 192])
        self.assertEqual(telemetry.value_rows, 960)
        self.assertEqual(list(stats), list(range(30)))

    def test_unique_scored_counts_the_value_fns_distinct_rows(self):
        """Each group adds what its value call reports; a group with no live row adds nothing (no stale count)."""
        value_fn = ValueFn(unique=lambda frames: len(frames) - 1)
        arena = Arena(lambda action, sample: live(), log=self.log)
        _, telemetry = self.run_pass(config(value_samples=32), list(range(30)), value_arena=arena, value_fn=value_fn)
        self.assertEqual(len(value_fn.calls), 4)
        self.assertEqual((telemetry.scored_by_net, telemetry.unique_scored), (960, 956))
        stale = ValueFn()
        stale.last_unique_scored = 99
        _, telemetry = self.run_pass(config(value_samples=2), [0, 1], lambda action, sample: terminal("death"),
                                     value_fn=stale)
        self.assertEqual((stale.calls, telemetry.unique_scored), ([], 0))

    def test_value_seed_domain_separated(self):
        self.assertEqual(value_seed(SEED), value_seed(SEED))
        self.assertNotEqual(value_seed(SEED), SEED)
        self.assertNotEqual(value_seed(SEED), value_seed(SEED + 1))
        self.assertNotIn(value_seed(SEED), {playout_seed(SEED, 0, n) for n in range(4)})
        self.assertTrue(0 <= value_seed(2**64 - 1) < 2**64)
        self.run_pass(config(lam=0.5, samples=1, value_samples=1), [0, 1], lambda action, sample: live())
        self.assertEqual([seed for seed, _ in self.factory.calls], [SEED, value_seed(SEED)])

    def test_value_input_is_public_compact(self):
        arena = Arena(lambda action, sample: live(hp=40 + action), log=self.log)
        self.run_pass(config(value_samples=2), [0, 1], value_arena=arena)
        frames, = self.value_fn.calls
        stacked = arena.last[0]
        self.assertEqual(arena.steps[0]["view"], "full")
        self.assertEqual(len(frames), 4)
        for index, frame in enumerate(frames):
            self.assertEqual(set(frame), set(stacked))  # the observation tensors only: no info, reward or token
            self.assertTrue(all(frame[key] is stacked[key][index] for key in stacked))
        self.assertEqual(self.value_fn.checked, [fakes.descriptor()])

    def test_value_pass_faults_propagate(self):
        for name in ("step", "value_fn", "non-finite", "playout"):
            with self.subTest(fault=name):
                self.log = []
                predict = {"value_fn": Mock(side_effect=RuntimeError("model fault")),
                           "non-finite": lambda obs: math.nan}.get(name, lambda obs: 0.0)
                script = (lambda action, sample: {"kind": "fault", "committed": True}) if name == "step" else \
                    (lambda action, sample: live())
                playout = PlayoutArena(self.log, fault=name == "playout")
                with self.assertRaises(Fault if name in ("step", "playout") else RuntimeError):
                    self.run_pass(config(lam=0.5, samples=1, value_samples=2), [0, 1], script,
                                  value_fn=ValueFn(predict), playout_arena=playout)
                self.assertTrue(all(arena.closed for arena in self.arenas if ("open", arena.name) in self.log))
                if name == "playout":
                    self.assertEqual(len(self.factory.calls), 1)  # the value arena never opened

    def test_root_refusal_only_at_the_first_arena(self):
        for lam, samples, refused, expected in ((1.0, 0, {1}, RootRefused), (0.5, 1, {1}, RootRefused),
                                                (0.5, 1, {2}, Unsupported)):
            with self.subTest(lam=lam, refused=refused):
                self.log = []
                cfg = config(lam=lam, samples=samples, value_samples=1)
                arenas = ([PlayoutArena(self.log)] if lam < 1 else []) + [Arena(lambda a, s: live(), log=self.log)]
                factory = Factory(arenas, self.log)
                factory.refuse = refused
                with self.assertRaises(expected) as caught:
                    self.run_pass(cfg, [0, 1], factory=factory)
                if expected is RootRefused:
                    self.assertIsInstance(caught.exception.error, Unsupported)


class ValueBlendConfigTests(unittest.TestCase):
    def test_config_round_trips_its_json_form(self):
        cfg = config(lam=0.5, samples=32, value_samples=32)
        row = cfg.as_json()
        self.assertEqual(row["lambda"], 0.5)
        self.assertNotIn("lam", row)
        self.assertEqual(ValueBlendConfig.from_json(row), cfg)
        self.assertEqual(cfg.one_move_fields(), {"samples": 32, "playout_steps": 80, "playout_backend": "native",
                                                 "value_rule": RULE, "playout_policy": POLICY})

    def test_telemetry_adds_fieldwise(self):
        one = ValueTelemetry(1, 2, 3, 4, 5, 6, 7, (0.5, 0.0, -0.25, 1.0), (1, 0, 2, 3))
        two = ValueTelemetry(10, 20, 30, 40, 50, 60, 70, (0.25, 1.0, 0.0, 0.0), (0, 4, 0, 1))
        self.assertEqual(one + two, ValueTelemetry(11, 22, 33, 44, 55, 66, 77, (0.75, 1.0, -0.25, 1.0), (1, 4, 2, 4)))
        self.assertEqual(one + ValueTelemetry(), one)

    def test_telemetry_unique_scored_sums(self):
        one = ValueTelemetry(created=6, scored_by_net=5, unique_scored=3)
        two = ValueTelemetry(created=4, scored_by_net=4, unique_scored=4)
        total = one + two
        self.assertEqual((total.scored_by_net, total.unique_scored), (9, 7))
        records = [SearchRecord(b"[0,[],[6]]", one), SearchRecord(b"[1,[],[6]]", None), SearchRecord(b"[0,[],[6]]", two)]
        self.assertEqual(svb.sum_telemetry(records), total)
        row = total.as_dict()
        self.assertEqual(row["unique_scored"], 7)
        self.assertEqual(list(row), ["created", "scored_by_net", "terminal", "approximated", "value_refused",
                                     "playout_simulations", "value_rows", "unique_scored", "rereference"])
        # The new count is appended: positional construction keeps its meaning, and it defaults to zero.
        self.assertEqual(ValueTelemetry(1, 2, 3, 4, 5, 6, 7).value_rows, 7)
        self.assertEqual(ValueTelemetry().unique_scored, 0)

    def test_canonical_payload_is_ordered_and_exact(self):
        stats = {2: ActionStat(0.1, 3, 1), 0: ActionStat(1 / 3, 3, 0)}
        payload = canonical_payload(0, stats, [0, 2], (6, 8))
        self.assertEqual(payload, b"[0,[[0,0.3333333333333333,3,0],[2,0.1,3,1]],[6,8]]")
        self.assertEqual(canonical_payload(0, stats, [0, 2], 6), b"[0,[[0,0.3333333333333333,3,0],[2,0.1,3,1]],[6]]")
        with self.assertRaises(ValueError):
            canonical_payload(0, stats, [0, 1], 6)

    def test_search_payload_sha256(self):
        """The digest of the searched decisions' payloads, newline-terminated, in the order given."""
        records = [SearchRecord(b"[1,[],[6]]", None), SearchRecord(b"[0,[],[6,8]]", ValueTelemetry())]
        self.assertEqual(search_payload_sha256(records),
                         hashlib.sha256(b"[1,[],[6]]\n[0,[],[6,8]]\n").hexdigest())
        self.assertNotEqual(search_payload_sha256(records), search_payload_sha256(reversed(records)))
        self.assertEqual(search_payload_sha256([]), hashlib.sha256(b"").hexdigest())
        with self.assertRaises(ValueError):
            search_payload_sha256([SearchRecord("text", None)])


def buffers(player=(50, 80), hand=(1, 2, 3, 4)):
    """A public compact frame's tensors as owned buffers (what ``snapshot_common`` produces)."""
    return {"player": BufferArray("int32", (2,), struct.pack("=2i", *player)),
            "hand": BufferArray("int16", (2, 2), struct.pack("=4h", *hand))}


class ValueFnDedupeTests(unittest.TestCase):
    """The real ``ValueFn`` over a fake player; ``snapshot_common`` is replaced by a pass-through owner."""

    def setUp(self):
        self.snapshot = Mock(side_effect=lambda raw, schema: SimpleNamespace(tensors=MappingProxyType(dict(raw))))
        self.enterContext(patch("spire_learn.neural.snapshot.snapshot_common", self.snapshot))
        self.sent = []
        self.returned = None

    def realised_v2_values(self, frames):
        self.sent.append([dict(frame.tensors) for frame in frames])
        if self.returned is not None:
            return self.returned
        return tuple(buffer_values(frame.tensors["player"])[0] / 100 + buffer_values(frame.tensors["hand"])[3] / 1000
                     for frame in frames)

    def value_fn(self):
        player = SimpleNamespace(realised_v2_values=self.realised_v2_values)
        return svb.ValueFn(player, schema="schema", fingerprint="f" * 64, mapping="standard", contract=None)

    def test_value_fn_dedupes_identical_frames(self):
        a, b, c = buffers((50, 80)), buffers((51, 80)), buffers((50, 80), (1, 2, 3, 5))
        # Duplicates are equal content in fresh objects (one with the other key order), not the same objects.
        frames = [a, b, dict(reversed(list(buffers((50, 80)).items()))), buffers((50, 80)), c, buffers((51, 80))]
        value_fn = self.value_fn()
        values = value_fn(frames)
        self.assertEqual(self.sent, [[a, b, c]])  # one player call, first occurrences in order
        va, vb, vc = 50 / 100 + 4 / 1000, 51 / 100 + 4 / 1000, 50 / 100 + 5 / 1000
        self.assertEqual(values, [va, vb, va, va, vc, vb])
        self.assertTrue(all(type(value) is float for value in values))
        self.assertEqual(value_fn.last_unique_scored, 3)
        # Every frame is still snapshotted (and so validated) against the student's schema.
        self.assertEqual([call.args for call in self.snapshot.call_args_list], [(frame, "schema") for frame in frames])
        self.assertEqual(value_fn([]), [])
        self.assertEqual(value_fn.last_unique_scored, 0)
        self.assertEqual(len(self.sent), 1)  # an empty call never reaches the player

    def test_digest_collision_scores_distinct_frames_separately(self):
        """The digest only buckets frames: a hit reuses a value only when the snapshot tensors are equal."""
        a, b, c = buffers((50, 80)), buffers((51, 80)), buffers((50, 80), (1, 2, 3, 5))
        frames = [a, b, buffers((50, 80)), c, buffers((51, 80))]
        value_fn = self.value_fn()
        with patch.object(svb, "frame_key", Mock(return_value=b"collision")) as key:
            values = value_fn(frames)
        self.assertEqual(key.call_count, len(frames))
        self.assertEqual(self.sent, [[a, b, c]])
        va, vb, vc = 50 / 100 + 4 / 1000, 51 / 100 + 4 / 1000, 50 / 100 + 5 / 1000
        self.assertEqual(values, [va, vb, va, vc, vb])
        self.assertEqual(value_fn.last_unique_scored, 3)

    def test_value_fn_checks_the_unique_values(self):
        value_fn = self.value_fn()
        frames = [buffers((50, 80)), buffers((50, 80)), buffers((51, 80))]
        for returned in ((0.1,), (0.1, 0.2, 0.3), (0.1, math.nan), (math.inf, 0.2)):
            with self.subTest(returned=returned):
                self.returned = returned
                with self.assertRaisesRegex(RuntimeError, "no finite realised_v2"):
                    value_fn(frames)

    def test_dedupe_key_distinguishes_dtype_shape_and_field(self):
        key = svb.frame_key
        base = buffers()
        hand = base["hand"]
        self.assertEqual(key(base), key(buffers()))
        self.assertEqual(key(base), key(dict(reversed(list(buffers().items())))))  # sorted field order
        self.assertIsInstance(key(base), bytes)
        variants = {
            "bytes": {**base, "player": BufferArray("int32", (2,), struct.pack("=2i", 50, 81))},
            "shape": {**base, "hand": BufferArray("int16", (4,), hand.data)},
            "dtype": {**base, "hand": BufferArray("int8", (2, 4), hand.data)},
            # dtype alone, with shape and bytes held fixed (not a valid buffer, so a plain record).
            "dtype only": {**base, "hand": SimpleNamespace(dtype="int32", shape=(2, 2), data=hand.data)},
            "field name": {"player": base["player"], "cards": hand},
            "missing field": {"player": base["player"]},
            "extra field": {**base, "zone": BufferArray("int8", (0,), b"")},
            "swapped fields": {"player": hand, "hand": base["player"]},
        }
        keys = {name: key(frame) for name, frame in variants.items()}
        self.assertNotIn(key(base), keys.values())
        self.assertEqual(len(set(keys.values())), len(keys))
        # Framing is unambiguous: field names and data cannot run into each other.
        one = BufferArray("int8", (1,), b"\x01")
        self.assertNotEqual(key({"a": one, "bc": one}), key({"ab": one, "c": one}))
        self.assertNotEqual(key({"a": BufferArray("int8", (2,), b"\x01\x02"), "b": BufferArray("int8", (0,), b"")}),
                            key({"a": BufferArray("int8", (1,), b"\x01"), "b": BufferArray("int8", (1,), b"\x02")}))


if __name__ == "__main__":
    unittest.main()
