"""Task 5 of the Gym v1.2.9 re-pin: a search branch's Capacity or ``issued_combat_cards`` fault refuses the root.

The whole fault batch is scanned first: an unrelated fault always wins (``fault_error``); only an all-eligible batch
raises ``BranchCensorRefusal``. ``_decision`` turns it into a ``DecisionResult`` root ``branch_capacity`` or
``branch_issued_combat_cards`` with no values and the policy-specific public fallback; the mixed full-run arm plays
the loaded combat player instead; the live fight is never censored by it. Also: ``act_bosses`` and the public boss
reader. All over fakes (no Gym, no numpy).
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.neural import distill_label_entry as label
from scripts.neural import full_run_entry as full
from scripts.neural import search_teacher_entry as entry
from scripts.neural import teacher_audit as audit
from scripts.neural import value_probe_confirm as vpc
from spire_learn.neural import censor, search_view
from spire_learn.neural.noncombat_heuristic import CardPriority, NoncombatHeuristic
from spire_learn.neural.run_record import BOSS_HIDDEN, RunObservationReader, RunRecordError
from spire_learn.neural.search_one_move import (
    BranchCensorRefusal, playout_branches, raise_branch_faults, step_branches,
)
from spire_learn.neural.search_teacher import TeacherConfig
from spire_learn.neural.search_view import View
from tests.unit import _search_fakes as fakes
from tests.unit.test_full_run_entry import (
    FakeBridge, FakePlayer, FakeUnsupported, FakeView, SearchHarness, SearchRun, ScriptedRun, _combat_frame,
    _fights_scenario, _jsonl, _lifecycle,
)
from tests.unit.test_noncombat_heuristic import DESCRIPTOR, VOCAB, Boundary
from tests.unit.test_search_teacher_entry import Fault, Fight, StateError, TURN, Unsupported, public

ROOT = Path(__file__).resolve().parents[2]
CAPACITY = {"group": "combat_cards", "required": 1025, "capacity": 1024}
ISSUED = {"counter": "issued_combat_cards", "limit": 32_767, "attempted": 32_768}
# Gym v1.2.9 branch fault rows (crates/spire-python/src/batch.rs branch_fault): stage, class-only message, committed,
# then the cause. ``capacity`` only on a compact search.
CAPACITY_ROW = {"stage": "encode", "message": "post-step combat encoding failed", "committed": True,
                "capacity": dict(CAPACITY)}
BOUND_ROW = {"stage": "step", "message": "engine bound", "committed": True, "bound": dict(ISSUED)}
CORE_ROW = {"stage": "step", "message": "native Run fault", "committed": True,
            "fault_class": {"kind": "invariant", "checkpoint": None}}
OTHER_BOUND_ROW = {"stage": "step", "message": "engine bound", "committed": True,
                   "bound": {"counter": "power_stacks", "limit": 999, "attempted": 1000}}
# Valid causes in a malformed envelope (review fix 1): each must stay a fatal fault, even beside an eligible row.
MALFORMED_ROWS = {
    "stage a list": {**CAPACITY_ROW, "stage": []}, "message an int": {**CAPACITY_ROW, "message": 42},
    "committed a string": {**CAPACITY_ROW, "committed": "true"}, "committed an int": {**BOUND_ROW, "committed": 1},
    "stage not an identifier": {**BOUND_ROW, "stage": "en code"},
    "no stage": {key: value for key, value in CAPACITY_ROW.items() if key != "stage"},
    "no message": {key: value for key, value in BOUND_ROW.items() if key != "message"},
    "no committed": {key: value for key, value in CAPACITY_ROW.items() if key != "committed"},
    "cause only (capacity)": {"capacity": dict(CAPACITY)}, "cause only (bound)": {"bound": dict(ISSUED)},
}
CAPACITY_CENSOR = censor.FaultCensor("capacity", tuple(CAPACITY.items()))
ISSUED_CENSOR = censor.FaultCensor("issued_combat_cards", tuple(ISSUED.items()))
ONE_MOVE = {"samples": 2, "playout_steps": 3}
NATIVE = {**ONE_MOVE, "playout_backend": "native"}
POLICY = "no-potions-v2"


# --- fakes -----------------------------------------------------------------------------------------------------------

class Branch:
    def __init__(self, arena, sample):
        self.arena, self.sample, self.closed = arena, sample, False

    def decision(self):
        return public(0, verbs=("play_card", "end_turn")), {}

    def fork(self):
        return self.arena.branch(self.sample)

    def step(self, action, view="full"):
        self.arena.scalar_steps.append(action)
        return public(1, verbs=("play_card", "end_turn")), 0.0, False, False, {}

    def close(self):
        self.closed = True


class Arena:
    """A public search arena: ``step_many`` and ``playout_many`` return the scripted fault rows, call by call
    (no faults once the script runs out); unfaulted rows end the fight (``step_many``: terminated unless ``live``)."""

    def __init__(self, step_faults=(), playout_faults=(), *, live=False):
        self.step_faults, self.playout_faults, self.live = list(step_faults), list(playout_faults), live
        self.branches, self.step_calls, self.playout_calls, self.scalar_steps = [], [], [], []
        self.closed = False

    def observation_spec(self):
        return fakes.descriptor()

    def limits(self):
        return {"max_live_branches": 64}

    def counters(self):
        return {"live_branches": 0}

    def branch(self, sample=None):
        branch = Branch(self, sample)
        self.branches.append(branch)
        return branch

    @staticmethod
    def _rows(script, calls, n):
        faults = script[len(calls)] if len(calls) < len(script) else None
        faults = [None] * n if faults is None else [faults[i] if i < len(faults) else None for i in range(n)]
        calls.append(n)
        return faults

    def step_many(self, branches, actions, *, view):
        n = len(branches)
        faults = self._rows(self.step_faults, self.step_calls, n)
        observations = {key: [value] * n for key, value in public(1, verbs=("play_card", "end_turn")).items()}
        return observations, [0.0] * n, [not self.live] * n, [False] * n, {"fault": faults}

    def playout_many(self, branches, **options):
        n = len(branches)
        faults = self._rows(self.playout_faults, self.playout_calls, n)
        return {"fault": faults, "rule_id": "spire-gym-public-playout-v1", "end_reason": ["terminal"] * n,
                "terminated": [True] * n, "rewards": [0] * n}

    def close(self):
        self.closed = True


class Env:
    """``public_search`` hands out the scripted arenas, one per decision."""

    def __init__(self, *arenas):
        self.arenas, self.opened = list(arenas), []

    def public_search(self, research_seed, **options):
        arena = self.arenas[len(self.opened)]
        self.opened.append(arena)
        if isinstance(arena, Exception):
            raise arena
        return arena


def faults(row, *, at=2, width=3):
    """One batch's fault rows: ``row`` at ``at`` (the third branch by default), None elsewhere."""
    return [row if index == at else None for index in range(width)]


def native_errors(test):
    test.enterContext(patch.object(search_view, "_native_errors", return_value=(Unsupported, StateError, Fault)))


def all_closed(arena):
    return bool(arena.branches) and all(branch.closed for branch in arena.branches) and arena.closed


# --- the classifier and the batch scan -------------------------------------------------------------------------------

class BranchFaultCensorTests(unittest.TestCase):
    def test_eligible_rows(self):
        self.assertEqual(censor.branch_fault_censor(CAPACITY_ROW), CAPACITY_CENSOR)
        self.assertEqual(censor.branch_fault_censor({**CAPACITY_ROW, "kind": "capacity"}), CAPACITY_CENSOR)
        self.assertEqual(censor.branch_fault_censor(BOUND_ROW), ISSUED_CENSOR)
        # Either commit flag: the discarded branch's flag is no evidence either way.
        self.assertEqual(censor.branch_fault_censor({**CAPACITY_ROW, "committed": False}), CAPACITY_CENSOR)
        self.assertEqual(censor.branch_fault_censor({**BOUND_ROW, "committed": False}), ISSUED_CENSOR)
        self.assertEqual(CAPACITY_CENSOR.key, "capacity:combat_cards")
        self.assertEqual(search_view.branch_refusal_root("capacity"), "branch_capacity")
        self.assertEqual(search_view.branch_refusal_root("issued_combat_cards"), "branch_issued_combat_cards")

    def test_ineligible_rows(self):
        for name, row in {
            "core fault": CORE_ROW, "other bound": OTHER_BOUND_ROW, "no cause": {"stage": "engine"},
            "both causes": {**CAPACITY_ROW, "bound": dict(ISSUED)},
            "core with capacity": {**CAPACITY_ROW, "fault_class": CORE_ROW["fault_class"]},
            "uppercase kind": {**CAPACITY_ROW, "kind": "Capacity"},
            "kind on a bound": {**BOUND_ROW, "kind": "capacity"},
            "unknown key": {**CAPACITY_ROW, "detail": "x"},
            "capacity not exceeded": {**CAPACITY_ROW, "capacity": {**CAPACITY, "required": 1024}},
            "capacity extra key": {**CAPACITY_ROW, "capacity": {**CAPACITY, "note": 1}},
            "capacity bool count": {**CAPACITY_ROW, "capacity": {**CAPACITY, "required": True}},
            "capacity bad group": {**CAPACITY_ROW, "capacity": {**CAPACITY, "group": "combat cards"}},
            "bound not exceeded": {**BOUND_ROW, "bound": {**ISSUED, "attempted": 32_767}},
            "bound with power": {**BOUND_ROW, "bound": {**ISSUED, "power_id": "x"}},
            "not a dict": "capacity", "none": None, **MALFORMED_ROWS,
        }.items():
            with self.subTest(name):
                self.assertIsNone(censor.branch_fault_censor(row))

    def test_branch_roots_are_their_own_category(self):
        self.assertEqual(search_view.BRANCH_REFUSAL_ROOTS, {"branch_capacity", "branch_issued_combat_cards"})
        self.assertFalse(search_view.BRANCH_REFUSAL_ROOTS & search_view.ROOT_REFUSAL_CLASSES)
        self.assertEqual(len(search_view.ROOT_REFUSAL_CLASSES), 25)
        with self.assertRaises(ValueError):
            search_view.branch_refusal_root("turn_cap")


class BatchScanTests(unittest.TestCase):
    def setUp(self):
        native_errors(self)

    def test_branch_other_fault_raises(self):
        for row in (CORE_ROW, OTHER_BOUND_ROW, {"stage": "engine"}):
            with self.subTest(row=row), self.assertRaises(Fault) as raised:
                raise_branch_faults(faults(row), "public search branch")
            self.assertIs(raised.exception.detail, row)

    def test_mixed_fault_batch_raises(self):
        for eligible in (CAPACITY_ROW, BOUND_ROW):
            for unrelated in (CORE_ROW, OTHER_BOUND_ROW):
                for rows in ([eligible, None, unrelated], [unrelated, None, eligible]):
                    with self.subTest(rows=rows), self.assertRaises(Fault) as raised:
                        raise_branch_faults(rows, "public search branch")
                    self.assertIs(raised.exception.detail, unrelated)

    def test_malformed_envelope_beside_a_valid_row_raises(self):
        """Both batch entry points, the malformed row before and after a valid eligible row."""
        for name, malformed in MALFORMED_ROWS.items():
            for valid in (CAPACITY_ROW, BOUND_ROW):
                for rows in ([valid, None, malformed], [malformed, None, valid]):
                    for entry_point in ("step_many", "playout_many"):
                        with self.subTest(name, valid=valid is BOUND_ROW, first=rows[0] is malformed,
                                          entry_point=entry_point):
                            if entry_point == "step_many":
                                arena = Arena([rows])
                                call = lambda: step_branches(arena, [arena.branch(i) for i in range(3)], [0, 1, 0],
                                                             view="full")
                            else:
                                arena = Arena([], [rows])
                                call = lambda: playout_branches(arena, [arena.branch(i) for i in range(3)],
                                                                max_steps=3)
                            with self.assertRaises(Fault) as raised:
                                call()
                            self.assertIs(raised.exception.detail, malformed)

    def test_all_eligible_batch_refuses_with_the_first(self):
        with self.assertRaises(BranchCensorRefusal) as raised:
            raise_branch_faults([None, BOUND_ROW, CAPACITY_ROW], "public search branch")
        self.assertEqual((raised.exception.censor, raised.exception.index), (ISSUED_CENSOR, 1))
        self.assertNotIn("encoding", str(raised.exception))  # never native text
        self.assertIsNone(raise_branch_faults([None, None], "public search branch"))

    def test_mixed_batch_through_the_search_closes_handles(self):
        for backend, arena in (("python", lambda rows: Arena([rows])),
                               ("native", lambda rows: Arena([], [rows], live=True))):
            for rows in ([CAPACITY_ROW, CORE_ROW, None, None], [CORE_ROW, CAPACITY_ROW, None, None]):
                with self.subTest(backend=backend, rows=rows):
                    search = arena(rows)
                    env = Env(search)
                    teacher = NATIVE if backend == "native" else ONE_MOVE
                    with self.assertRaises(Fault):
                        entry._decision(env, public(0, verbs=("play_card", "end_turn")), [0, 1],
                                        View(fakes.descriptor()), teacher, random.Random(1), 7)
                    self.assertTrue(all_closed(search))


# --- _decision -------------------------------------------------------------------------------------------------------

class DecisionTests(unittest.TestCase):
    def setUp(self):
        native_errors(self)
        # The tree teacher keys public nodes by tensor bytes; the fakes are plain lists.
        self.enterContext(patch("spire_learn.neural.search_teacher._public_key", lambda observation: repr(
            {name: list(tensor) for name, tensor in sorted(observation.items())}).encode()))
        # Real heuristic_choice prefers the potion (index 1); no-potions-v2 ends the turn (index 0).
        self.observation = public(0, verbs=("end_turn", "use_potion"), potions=("fire_potion",))

    def decide(self, arena, teacher, *, log=None):
        view = Mock(wraps=View(fakes.descriptor()))
        rng = random.Random(5)
        result = entry._decision(Env(arena), self.observation, [0, 1], view, teacher, rng, 7,
                                 **({} if log is None else {"search_log": log}))
        return result, view, rng

    def assert_refused(self, result, root, censor_):
        self.assertIsInstance(result, entry.DecisionResult)
        self.assertEqual((result.root, result.values, result.cpu_seconds, result.refusals, result.simulations,
                          result.refusal_detail), (root, None, None, 0, None, censor_))
        self.assertNotIn(result.root, search_view.ROOT_REFUSAL_CLASSES)

    def test_branch_capacity_refuses_root(self):
        tree = TeacherConfig(simulations_per_action=8, worlds=2, ucb_c=1.0, max_depth=2, widening=None,
                             playout_backend="native")
        cases = {
            # The third branch of the root step_many carries capacity (python backend).
            "one-move python": (ONE_MOVE, lambda: Arena([faults(CAPACITY_ROW, width=4)]), ([4], [])),
            # The root step is live; the third branch of playout_many carries capacity (native backend).
            "one-move native": (NATIVE, lambda: Arena([], [faults(CAPACITY_ROW, width=4)], live=True), ([4], [4])),
            # The tree teacher's native playout (one branch per call): the third playout faults.
            "tree native": (tree, lambda: Arena([], [[None], [None], [CAPACITY_ROW]]), ([], [1, 1, 1])),
        }
        for name, (teacher, make, calls) in cases.items():
            with self.subTest(teacher=name):
                arena, log = make(), []
                result, view, rng = self.decide(arena, teacher, log=log)
                self.assert_refused(result, "branch_capacity", CAPACITY_CENSOR)
                self.assertEqual((arena.step_calls, arena.playout_calls), calls)  # stopped at the faulting call
                self.assertTrue(all_closed(arena))
                self.assertEqual(log, [])  # no search record, no other branches' scores
                # Teacher-only paths play the policy-specific public fallback: heuristic_choice for uniform-v1.
                reference = random.Random(5)
                expected = View(fakes.descriptor()).heuristic_choice(self.observation, reference)
                self.assertEqual((result.choice, expected), (1, 1))
                view.heuristic_choice.assert_called_once_with(self.observation, rng)
                view.playout_choice.assert_not_called()
        # A no-potions-v2 teacher's fallback is playout_choice.
        arena = Arena([faults(CAPACITY_ROW, width=4)])
        result, view, rng = self.decide(arena, {**ONE_MOVE, "playout_policy": POLICY})
        self.assert_refused(result, "branch_capacity", CAPACITY_CENSOR)
        self.assertEqual(result.choice, 0)
        view.playout_choice.assert_called_once_with(self.observation, rng, POLICY)

    def test_branch_bound_refuses_root(self):
        for teacher, arena in ((ONE_MOVE, Arena([faults(BOUND_ROW, width=4)])),
                               (NATIVE, Arena([], [faults(BOUND_ROW, width=4)], live=True))):
            with self.subTest(teacher=teacher):
                result, _, _ = self.decide(arena, teacher)
                self.assert_refused(result, "branch_issued_combat_cards", ISSUED_CENSOR)
                self.assertTrue(all_closed(arena))

    def test_an_earlier_group_is_discarded(self):
        # 130 legal actions at 32 samples: two action batches (127 + 3). The second batch's fault refuses the root
        # although the first was scored.
        arena = Arena([None, faults(CAPACITY_ROW, width=6)])
        observation = public(0, verbs=("play_card",) * 16)
        result = entry._decision(Env(arena), observation, list(range(130)), View(fakes.descriptor()),
                                 {"samples": 32, "playout_steps": 3}, random.Random(1), 7)
        self.assertEqual((result.root, result.values), ("branch_capacity", None))
        self.assertEqual(arena.step_calls, [127 * 32, 3 * 32])
        self.assertTrue(all_closed(arena))

    def test_value_blend_decision_refuses_too(self):
        from tests.unit.test_search_value_blend import config

        # lambda 1: the value arena's step_many faults on its third branch.
        arena, log = Arena([faults(CAPACITY_ROW, width=4)]), []
        with patch.object(entry, "value_fn_for", return_value=Mock()):
            result, view, rng = self.decide(arena, config(lam=1.0, value_samples=2), log=log)
        self.assert_refused(result, "branch_capacity", CAPACITY_CENSOR)
        self.assertTrue(all_closed(arena))
        self.assertEqual(log, [])
        view.playout_choice.assert_called_once_with(self.observation, rng, POLICY)


# --- play_fight: one live step, no live censor ------------------------------------------------------------------------

class PlayFightTests(unittest.TestCase):
    def setUp(self):
        native_errors(self)

    def play(self, fight, teacher=ONE_MOVE):
        return entry.play_fight(fight, {"case_id": "c0", "entry": {"id": "c0"}, "environment_seed": 1},
                                View(fakes.descriptor()), TURN, teacher, research_seed=3)

    def test_refused_root_steps_the_fallback_once(self):
        fight = Fight(legal=(0, 1), finish=1)
        arena = Arena([faults(CAPACITY_ROW, width=4)])
        fight.public_search = Mock(return_value=arena)
        row, decisions = self.play(fight)
        self.assertEqual(len(fight.actions), 1)  # exactly one live step follows
        self.assertEqual((row["outcome"], row["censor_reason"], row["steps"]), ("victory", None, 1))
        self.assertNotIn("censor_detail", row)
        decision, = decisions
        self.assertEqual((decision["root"], decision["values"], decision["cpu_seconds"]),
                         ("branch_capacity", None, None))
        self.assertEqual(decision["refusal_detail"], CAPACITY_CENSOR.to_json())
        self.assertEqual(decision["choice"], fight.actions[0])
        self.assertEqual(entry.branch_censor_key(decision), "capacity:combat_cards")
        self.assertTrue(all_closed(arena))

    def test_live_capacity_after_branch_refusal_censors(self):
        class RunFaultError(RuntimeError):
            pass

        class FaultingFight(Fight):
            def step(self, action):
                self.actions.append(action)
                raise RunFaultError("post-step combat encoding failed")

            def fault_cause(self):
                return {"kind": "capacity", "capacity": dict(CAPACITY)}

        fight = FaultingFight(legal=(0, 1), finish=3)
        fight.public_search = Mock(return_value=Arena([faults(CAPACITY_ROW, width=4)]))
        row, decisions = self.play(fight)
        self.assertEqual((row["outcome"], row["censor_reason"], row["censor_detail"]),
                         ("censored", "capacity", CAPACITY))
        self.assertEqual([decision["root"] for decision in decisions], ["branch_capacity"])
        self.assertEqual(len(fight.actions), 1)


# --- the full run: the mixed arm, teacher-only arm, telemetry ---------------------------------------------------------

class ScriptedSearchRun(SearchRun):
    """``SearchRun`` whose public search root hands out ``roots`` in order (an ``Arena`` or an exception); the
    ``fault_at``-th accepted action raises a live Capacity ``RunFaultError``."""

    roots: list = []
    fault_at: int | None = None

    def __init__(self, boundaries, terminal):
        super().__init__(boundaries, terminal)
        self.opened, self.frozen = [], False

    def public_search(self, research_seed, **options):
        root = self.roots[len(self.opened)]
        self.opened.append(root)
        if isinstance(root, Exception):
            raise root
        return root() if callable(root) else root

    def step(self, action):
        if self.fault_at is not None and len(self.actions) == self.fault_at:
            self.frozen = True
            raise RunFaultError("post-step Run encoding failed")
        return super().step(action)

    def fault_cause(self):
        return {"kind": "capacity", "capacity": dict(CAPACITY)} if self.frozen else None


class RunFaultError(RuntimeError):
    """The Gym's ``RunFaultError``, matched by class name (``censor.is_native_run_fault``)."""


class ScriptedHarness(SearchHarness):
    def __init__(self, roots, *, fault_at=None):
        super().__init__(decision=None)
        self.roots, self.fault_at = roots, fault_at

    def open_env(self, context):
        boundaries, self.owner = _fights_scenario(self.fights, adjacent=self.adjacent)
        env = ScriptedSearchRun(boundaries, (Boundary("map", floor=9).obs, "death"))
        env.roots, env.fault_at = self.roots, self.fault_at
        self.envs.append(env)
        return env


DRAW = "draw knowledge exceeds the exact model"


def capacity_arena():
    # onemove-10x-v2 (native backend, 320 samples): the third root branch carries capacity.
    return Arena([faults(CAPACITY_ROW)])


class FullRunTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def searched_decisions(self, harness, fights):
        return sorted(decision for decision, fight in harness.owner.items() if fight in fights)

    def test_mixed_arm_fallbacks(self):
        # Elite (fight 2): two branch Capacity refusals; boss (fight 3): two Gym root refusals.
        harness = ScriptedHarness([capacity_arena, capacity_arena, FakeUnsupported(DRAW), FakeUnsupported(DRAW)])
        summary = harness.run(self.root / "chunk", SearchHarness.args())
        env = harness.envs[0]
        elite, boss = self.searched_decisions(harness, {2}), self.searched_decisions(harness, {3})
        # The branch refusals play the loaded combat player (action 0); the Gym refusals keep _decision's public
        # fallback (playout_choice, action 1), as on v1.2.8.
        self.assertEqual([env.actions[d] for d in elite], [0, 0])
        self.assertEqual([env.actions[d] for d in boss], [1, 1])
        self.assertEqual(harness.player.calls, 3 + 2)  # hallway 2, event 1, and the two branch refusals
        run = _jsonl(self.root / "chunk/runs.jsonl")[0]
        self.assertEqual(run["fallbacks_by_kind"], {"s1_branch_refusal": 2, "public_root_refusal": 2})
        self.assertEqual(run["branch_censor_refusals"], {"capacity:combat_cards": 2})
        self.assertEqual((run["refusal_classes"], run["refused_roots"]), ({DRAW: 2}, 2))
        self.assertEqual(run["roots"], {"policy": 3, "branch_capacity": 2, "refused": 2})
        self.assertFalse(run["censored"])
        fights = _jsonl(self.root / "chunk/fights.jsonl")
        self.assertEqual([row["roots"] for row in fights[2:]], [{"branch_capacity": 2}, {"refused": 2}])
        self.assertEqual([row["outcome"] for row in fights], ["victory"] * 4)
        aggregates = summary["aggregates"]
        self.assertEqual(aggregates["fallbacks_by_kind"], {"s1_branch_refusal": 2, "public_root_refusal": 2})
        self.assertEqual(aggregates["branch_censor_refusals"], {"capacity:combat_cards": 2})
        self.assertEqual(aggregates["refusal_classes"], {DRAW: 2})
        self.assertEqual(summary["provenance"]["branch_refusal_fallback"], "combat_player")
        self.assertTrue(all(all_closed(arena) for arena in env.opened if isinstance(arena, Arena)))

    def test_teacher_only_arm_plays_the_public_fallback(self):
        harness = ScriptedHarness([capacity_arena] * 7)
        args = SearchHarness.args(search=None, combat_player=("teacher", "onemove-10x-v2"),
                                  teachers=SearchHarness.args().teachers)
        summary = harness.run(self.root / "teacher", args)
        run = _jsonl(self.root / "teacher/runs.jsonl")[0]
        self.assertEqual(run["fallbacks_by_kind"], {"s1_branch_refusal": 0, "public_root_refusal": 7})
        self.assertEqual(run["branch_censor_refusals"], {"capacity:combat_cards": 7})
        self.assertEqual((run["refusal_classes"], run["roots"]), ({}, {"branch_capacity": 7}))
        self.assertEqual(harness.player.calls, 0)
        self.assertNotIn("branch_refusal_fallback", summary["provenance"])

    def test_live_capacity_after_branch_refusal_censors(self):
        probe = ScriptedHarness([])
        _, owner = _fights_scenario(probe.fights)
        first_elite = min(decision for decision, fight in owner.items() if fight == 2)
        # The elite's first decision is a branch refusal; its live step (S1's move) raises a Capacity fault.
        harness = ScriptedHarness([capacity_arena], fault_at=first_elite)
        summary = harness.run(self.root / "censor", SearchHarness.args())
        run = _jsonl(self.root / "censor/runs.jsonl")[0]
        self.assertEqual((run["censored"], run["censor_reason"], run["censor_detail"]), (True, "capacity", CAPACITY))
        self.assertEqual(run["censor_fight"], "run-000/fight-002")
        self.assertEqual(run["branch_censor_refusals"], {"capacity:combat_cards": 1})
        self.assertEqual(run["fallbacks_by_kind"], {"s1_branch_refusal": 1, "public_root_refusal": 0})
        self.assertEqual(summary["aggregates"]["censored_by_detail"], {"capacity:combat_cards": 1})
        self.assertTrue(harness.envs[0].closed)

    def test_mixed_fault_batch_is_a_worker_fault(self):
        harness = ScriptedHarness([lambda: Arena([[CAPACITY_ROW, None, CORE_ROW]])])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(full.WorkerFault):
            harness.run(self.root / "fault", SearchHarness.args())
        self.assertFalse((self.root / "fault/summary.json").exists())


# --- every root checker and aggregator --------------------------------------------------------------------------------

class BranchRootsEndToEndTests(unittest.TestCase):
    """``test_branch_roots_end_to_end``: a branch-refused root through full runs (``FullRunTests``), ``play_fight``,
    the recipe evaluator's teacher rows, the labeller, ``teacher_audit``'s and ``value_probe_confirm``'s checks."""

    def setUp(self):
        native_errors(self)

    def test_teacher_audit_accepts_branch_rows(self):
        from tests.unit.test_teacher_audit import CASE, FakeFight, FakeView as AuditView, searched

        rows = [searched(0, {0: 0.2, 1: 0.6}, 1),
                {**searched(1, {}, 1), "root": "branch_capacity", "values": None, "cpu_seconds": None,
                 "refusal_detail": CAPACITY_CENSOR.to_json()},
                searched(2, {0: 0.1, 1: 0.4}, 1)]
        fight = FakeFight({0: [0, 1], 1: [0, 1], 2: [0, 1], 3: []}, finish=3)
        decide = Mock(return_value=entry.DecisionResult("searched", 1, {"0": [0.1, 8], "1": [0.4, 8]}, 0.2, 0, 16))
        with patch.object(audit.entry, "_decision", decide):
            results = audit.audit_case(fight, CASE, AuditView(fight), "teacher", rows, (2,))
        self.assertEqual(len(results), 1)
        summary = {"cases": 1, "roots": {"searched": 2, "branch_capacity": 1}}
        audit.check_decisions("run", summary, {"c1": 3}, rows, {"c1": rows})
        # An undocumented label (a typo or an unknown fault) is refused by both checks.
        unknown = [*rows[:1], {**rows[1], "root": "branch_unrelated"}, *rows[2:]]
        with self.assertRaisesRegex(audit.AuditInputError, "branch_unrelated"):
            audit.check_decisions("run", {"cases": 1, "roots": {"searched": 2, "branch_unrelated": 1}}, {"c1": 3},
                                  unknown, {"c1": unknown})
        with self.assertRaisesRegex(audit.AuditInputError, "branch_unrelated"):
            audit.audit_case(FakeFight({0: [0, 1], 1: [0, 1], 2: [0, 1], 3: []}, finish=3), CASE,
                             AuditView(fight), "teacher", unknown, (2,))
        # A replayed search refused by a branch is no search root: a mismatch, never a silent skip.
        refused = Mock(return_value=entry.DecisionResult("branch_capacity", 0, None, None, 0, None,
                                                         CAPACITY_CENSOR))
        with patch.object(audit.entry, "_decision", refused), self.assertRaises(audit.ReplayMismatch):
            audit.audit_case(FakeFight({0: [0, 1], 1: [0, 1], 2: [0, 1], 3: []}, finish=3), CASE,
                             AuditView(fight), "teacher", rows, (2,))

    def test_value_probe_and_labeller_root_kinds(self):
        self.assertLessEqual(search_view.BRANCH_REFUSAL_ROOTS, vpc.DECISION_ROOTS)
        self.assertEqual({label._root_kind(root) for root in search_view.BRANCH_REFUSAL_ROOTS}, {"refused"})
        with self.assertRaises(RuntimeError):
            label._root_kind("branch_turn_cap")

    def test_labeller_counts_branch_refusals_apart(self):
        from tests.unit.test_distill_label_runcases import (
            SCHEMA, TEACHER, TURN as LABEL_TURN, VIEW, Fight as LabelFight, fake_distill_data, frame_of,
        )

        script = iter([entry.DecisionResult("searched", 1, {"0": [0.1, 32], "1": [0.2, 32]}, 0.1, 0, 64),
                       entry.DecisionResult("branch_capacity", 0, None, None, 0, None, CAPACITY_CENSOR),
                       entry.DecisionResult(DRAW, 0, None, None, 0, None)])
        job = label.FightJob(case={"case_id": "c0", "entry": {"id": "c0"}, "environment_seed": 1}, run_id="run-a",
                             shard=1000, local=0, series="train", mixed=False, research_seed=11, mixed_seed=12)
        with patch.dict(sys.modules, {"spire_learn.neural.distill_data": fake_distill_data()}), \
                patch("spire_learn.neural.snapshot.snapshot_common", side_effect=frame_of), \
                patch.object(entry, "_decision", side_effect=lambda *args, **kwargs: next(script)):
            result = label.label_fight(LabelFight(3, "victory"), job, VIEW, SCHEMA, LABEL_TURN, TEACHER)
        # The branch-refused decision is played and sequenced, but emits no label row at all (review fix 4).
        self.assertEqual((result["decisions"], result["dropped"], len(result["rows"])), (3, 0, 2))
        self.assertEqual(result["roots"], {"searched": 1, "refused": 1})
        self.assertEqual(result["refusals"], {DRAW: 1})
        self.assertEqual(result["branch_censor_refusals"], {"capacity:combat_cards": 1})
        labels = [labels for _, labels, _ in result["rows"]]
        self.assertEqual([(row.choice, row.root) for row in labels], [(1, "searched"), (-1, "refused")])
        # The emitted rows are decisions 0 and 2; decision 1 (the branch refusal) is skipped.
        self.assertEqual([row.research_seed for row in labels],
                         [entry.decision_research_seed(11, step, label.FIGHT_CAP) for step in (0, 2)])
        self.assertTrue(all(row.value_ok for row in labels))  # a settled teacher fight: values on emitted rows only
        counts = label._empty_counts([1000])  # the job's scheduled shard
        label._count(counts, result)
        self.assertEqual((counts["refusal_classes"], counts["branch_censor_refusals"]),
                         ({DRAW: 1}, {"capacity:combat_cards": 1}))
        # The chunk invariants still hold: roots and fight types sum to the emitted rows.
        self.assertEqual(sum(counts["roots"].values()), sum(counts["rows"].values()))
        self.assertEqual(sum(counts["rows_by_fight_type"].values()), 2)

    def test_labeller_refuses_a_branch_root_without_its_detail(self):
        from tests.unit.test_distill_label_runcases import (
            SCHEMA, TEACHER, TURN as LABEL_TURN, VIEW, Fight as LabelFight, fake_distill_data, frame_of,
        )

        job = label.FightJob(case={"case_id": "c0", "entry": {"id": "c0"}, "environment_seed": 1}, run_id="run-a",
                             shard=1000, local=0, series="train", mixed=False, research_seed=11, mixed_seed=12)
        with patch.dict(sys.modules, {"spire_learn.neural.distill_data": fake_distill_data()}), \
                patch("spire_learn.neural.snapshot.snapshot_common", side_effect=frame_of), \
                patch.object(entry, "_decision",
                             return_value=entry.DecisionResult("branch_capacity", 0, None, None, 0, None)), \
                self.assertRaisesRegex(RuntimeError, "without its matching refusal detail"):
            label.label_fight(LabelFight(1, "victory"), job, VIEW, SCHEMA, LABEL_TURN, TEACHER)


class RecipeEvalBranchTests(unittest.TestCase):
    """The recipe evaluator's teacher rows and summary count a branch-refused root apart from its Gym refusals."""

    def test_recipe_eval_teacher_rows(self):
        from tests.unit import test_recipe_eval as base

        class Decisions(base.Decisions):
            def __call__(self, env, observation, legal, view, teacher, rng, seed, *, search_log=None):
                result = super().__call__(env, observation, legal, view, teacher, rng, seed, search_log=search_log)
                if result.root == base.REFUSAL and len(self.seeds[env.case["case_id"]]) == 2:
                    return entry.DecisionResult("branch_capacity", result.choice, None, None, 0, None,
                                                CAPACITY_CENSOR)
                return result

        case = base.PanelTestCase("run_teacher")
        case.setUp()
        self.addCleanup(case.doCleanups)
        summary = case.run_teacher(decisions=Decisions())
        win = next(row for row in summary["cases"].values() if row["panel_index"] == 0)
        self.assertEqual((win["refused_decisions"], win["refusals"], win["branch_censor_refusals"]),
                         (1, {}, {"capacity:combat_cards": 1}))
        capped = next(row for row in summary["cases"].values() if row["panel_index"] == 3)
        self.assertEqual(capped["branch_censor_refusals"], {"capacity:combat_cards": 1})
        self.assertEqual(capped["refusals"], {base.REFUSAL: capped["refused_decisions"] - 1})
        self.assertEqual(summary["branch_censor_refusals"], {"capacity:combat_cards": len(summary["cases"])})


# --- act bosses --------------------------------------------------------------------------------------------------------

def _boss_view(boundary, boss):
    if boss is not None:
        boundary.set("context", None, map_boss=VOCAB["encounter"].index(boss))
    return boundary


class ActBossTests(unittest.TestCase):
    def test_public_boss_reader(self):
        reader = RunObservationReader(DESCRIPTOR)
        self.assertEqual(reader.public_boss(Boundary("map").obs), BOSS_HIDDEN)
        for boss in ("hexaghost", "champ", "bronze_automaton", "collector"):
            self.assertEqual(reader.public_boss(_boss_view(Boundary("map"), boss).obs), boss)
        with self.assertRaises(RunRecordError):
            reader.public_boss(_boss_view(Boundary("map"), "padding").obs)

    def test_act_bosses_recorded_once_per_act(self):
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))

        def room(act, boss, floor):
            boundary = Boundary("rewards", act=act, floor=floor)
            boundary.choose("proceed")
            return (_boss_view(boundary, boss).obs, {"obs": _combat_frame(40, 80), "info": _lifecycle(
                active=False, entered=0, settled=0)})

        # Act 1: hidden at Neow, then Hexaghost (a later change is ignored); Act 2: hidden, then Champ; Act 3 never
        # shows its map.
        boundaries = [room(1, None, 0), room(1, "hexaghost", 1), room(1, "slime_boss", 2), room(2, None, 17),
                      room(2, "champ", 18), room(2, "collector", 19), room(3, None, 34)]
        run = ScriptedRun(boundaries, (Boundary("map", act=3, floor=34).obs, "death"))
        context = full.PlayContext(player_kind="checkpoint", teacher=None, checkpoint="fake", mapping=None,
                                   priority_path=str(ROOT / full.PRIORITY_PATH), gym_revision="fake",
                                   panel="selection-256")
        with patch.object(full, "_resources", return_value=(FakeBridge(), FakeView(), heuristic, FakePlayer(), 6)):
            row = full.play_run(run, full.RunJob(index=0, seed=1, run_id="run-000", research_seed=1), context)["run"]
        self.assertEqual(row["act_bosses"], {"1": "hexaghost", "2": "champ"})
        self.assertEqual(row["act_reached"], 3)
        self.assertEqual(row["fallbacks_by_kind"], {"s1_branch_refusal": 0, "public_root_refusal": 0})
        self.assertEqual(row["branch_censor_refusals"], {})


if __name__ == "__main__":
    unittest.main()
