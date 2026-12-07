from contextlib import contextmanager
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
import random
from unittest.mock import Mock, patch

from scripts.neural import search_teacher_entry as entry
from scripts.neural.boss_winnability import _is_train
from spire_learn.neural.contracts import BufferArray
from spire_learn.neural.gym_contracts import GYM_V1_2_0_CONTRACT, GYM_V1_2_4_CONTRACT
from spire_learn.neural.gym_contracts import GYM_V1_2_8_CONTRACT as GYM_V1_2_8
from spire_learn.neural.gym_contracts import PINNED_CONTRACT
from spire_learn.neural.search_one_move import ActionStat
from spire_learn.neural.search_teacher import TeacherConfig, TeacherResult
from spire_learn.neural.search_value import RootContext, ValueRule
from spire_learn.neural.search_view import View
from spire_learn.neural.standard_stream import run_split
from tests.unit import _search_fakes as fakes


class Unsupported(Exception):
    pass


class StateError(Exception):
    pass


class Fault(Exception):
    pass


CASE = {"case_id": "fixture", "entry": {"id": "fixture"}, "environment_seed": 42}
CURRENT = {"samples": 32, "playout_steps": 80}
V2 = ValueRule("resource-v2")
POLICY = "no-potions-v2"
CURRENT_V2 = {**CURRENT, "value_rule": V2, "playout_policy": POLICY}
TEACHERS = entry._ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers.json"
# The fakes' player columns, then the public turn.
TURN = len(fakes.PLAYER)


def public(turn, **fields):
    """A Standard-shaped public observation (``_search_fakes``) with the public turn appended."""
    row = fakes.observation(**fields)
    row["player"] = fakes.Arr([*row["player"], turn])
    row["player_known"] = fakes.Arr([*row["player_known"], 1])
    return row


def resource_view(legal=(0,), choice=None):
    """A real ``View`` on the fake descriptor whose legal actions and heuristic move are fixed."""
    view = Mock(wraps=View(fakes.descriptor()))
    view.legal.return_value = list(legal)
    view.heuristic_choice.return_value = choice
    return view


class Fight:
    def __init__(self, *, legal=(0,), turn_stride=1, terminal=False, finish=None, start=None, after=None,
                 verbs=None):
        self.legal = list(legal)
        self.turn_stride = turn_stride
        self.finish = finish
        self.terminal = terminal
        self.start = start or {}
        self.after = self.start if after is None else after
        self.verbs = tuple("play_card" for _ in self.legal) if verbs is None else verbs
        self.actions = []
        self.public_search = Mock(side_effect=Unsupported("runic_dome"))

    def observation(self):
        fields = self.after if self.actions else self.start
        row = public(len(self.actions) // self.turn_stride, verbs=self.verbs, **fields)
        row["hidden_rng"] = "private"
        return row

    def reset(self, case):
        return self.observation(), {
            "phase": "terminal" if self.terminal else "combat",
            "terminal_reason": "victory" if self.terminal else None,
            "hp_after_cleanup": 3, "hidden_seed": "private",
        }

    def step(self, action):
        self.actions.append(action)
        done = len(self.actions) == self.finish
        return self.observation(), float(done), done, False, {"hp_after_cleanup": 3, "terminal_reason": "victory" if done else None}


def process_job(job):
    case = {**CASE, "case_id": f"fixture-{job}"}
    fight, decisions = entry.play_fight(
        Fight(finish=job + 1, after={"hp": 40 - job, "potions": ("fire_potion",)}), case, resource_view(),
        TURN, CURRENT, research_seed=job,
    )
    return os.getpid(), fight, decisions


class TeacherEntryTests(unittest.TestCase):
    def play(self, fight, teacher=CURRENT, view=None, **kwargs):
        if view is None:
            view = resource_view(fight.legal, fight.legal[-1] if fight.legal else None)
        with patch.object(entry.search_view, "_native_errors", return_value=(Unsupported, StateError, Fault)):
            return entry.play_fight(fight, CASE, view, TURN, teacher, research_seed=11, **kwargs)

    def test_terminal_at_reset_fight_has_zero_decisions(self):
        fight = Fight(terminal=True, legal=())
        result, records = self.play(fight)
        self.assertEqual((result["outcome"], result["steps"], records), ("victory", 0, []))
        fight.public_search.assert_not_called()

    def test_single_legal_decision_has_no_search_and_no_label(self):
        fight = Fight(finish=1)
        _, records = self.play(fight)
        self.assertEqual(fight.actions, [0])
        self.assertEqual(records[0]["root"], "single_legal")
        self.assertIsNone(records[0]["values"])
        fight.public_search.assert_not_called()

    def test_refused_root_records_class_plays_heuristic_and_has_no_label(self):
        fight = Fight(legal=(0, 1), finish=1)
        _, records = self.play(fight)
        self.assertEqual(fight.actions, [1])
        self.assertEqual(records[0]["root"], "runic_dome")
        self.assertIsNone(records[0]["values"])

    def test_turn_cap_censors_at_500_and_step_cap_at_1024(self):
        for stride, cap, reason in ((2000, 500, "turn_cap"), (2, 1024, "step_cap")):
            with self.subTest(stride=stride):
                result, records = self.play(Fight(turn_stride=stride))
                self.assertEqual((result["outcome"], result["censor_reason"]), ("censored", reason))
                self.assertEqual((result["steps"], len(records)), (cap, cap))

    def test_fault_is_an_error_not_a_loss(self):
        fight = Fight(legal=(0, 1))
        fight.public_search.side_effect = Fault("branch fault")
        with self.assertRaises(Fault):
            self.play(fight)
        self.assertEqual(fight.actions, [])

    def test_train_sample_uses_train_split_only(self):
        states = [{"run_id": f"run-{i}", "floor": 1, "character": "ironclad",
                   "entry": {"id": f"entry-{i}", "ascension": 20}} for i in range(100)]
        self.assertEqual({run_split(s["run_id"]) for s in states}, {"train", "selection", "final"})
        cases = entry.sample_train_cases(states, 20, 103)
        self.assertEqual(cases, entry.sample_train_cases(list(reversed(states)), 20, 103))
        self.assertNotEqual(cases, entry.sample_train_cases(states, 20, 104))
        by_id = {s["entry"]["id"]: s["run_id"] for s in states}
        self.assertEqual(len({c["case_id"] for c in cases}), 20)
        self.assertTrue(all(_is_train(by_id[c["entry"]["id"]]) for c in cases))

    def test_outputs_have_no_hidden_state(self):
        result, records = self.play(Fight(finish=1))
        self.assertEqual(set(result), {"case_id", "outcome", "censor_reason", "steps",
                                       "hp_after_cleanup", "cpu_seconds", "wall_seconds",
                                       "hp_start", "max_hp_start", "max_hp_end", "potions_start",
                                       "potions_end", "potion_hp_spent"})
        self.assertEqual(set(records[0]), {"case_id", "step", "action_prefix_length", "root",
                                           "values", "choice", "cpu_seconds", "research_seed",
                                           "branch_refusals", "simulations"})

    def test_compact_preflight_fails_before_fights_on_capacity_fault(self):
        vector = Mock()
        vector.reset.side_effect = Fault("Run capacity actions: 1025 > 1024")
        factory = Mock(return_value=vector)
        numpy = Mock()
        mask = numpy.ones.return_value
        with (patch.dict("sys.modules", {"numpy": numpy}),
              patch.object(entry, "_vector_env", factory), self.assertRaises(Fault)):
            entry.preflight([CASE], "selection")
        vector.reset.assert_called_once_with(seed=[42], options={
            "reset_mask": mask, "entry_ids": ["fixture"],
        })
        factory.assert_called_once_with(CASE, "selection")
        vector.close.assert_called_once()

    def test_searched_root_records_values_time_and_refusals(self):
        fight = Fight(legal=(0, 1), finish=1)
        arena = Mock()
        fight.public_search = Mock(return_value=arena)
        with (patch.object(entry, "View"),
              patch.object(entry, "one_move_values", return_value={
                  0: ActionStat(0.5, 32, 2), 1: ActionStat(1.0, 32, 1),
              }) as search):
            _, records = self.play(fight)
        self.assertEqual(fight.actions, [1])
        row, = records
        self.assertEqual(row["root"], "searched")
        self.assertEqual(row["values"], {"0": [0.5, 32], "1": [1.0, 32]})
        self.assertGreater(row["cpu_seconds"], 0)
        self.assertEqual(row["branch_refusals"], 3)
        self.assertEqual(row["simulations"], 64)
        self.assertEqual(search.call_args.kwargs["research_seed"], row["research_seed"])
        self.assertEqual(fight.public_search.call_args.kwargs["workers"], 1)
        self.assertEqual(fight.public_search.call_args.kwargs["capacity_preset"],
                         "standard-combat-compact-v1")
        arena.close.assert_called_once()

    def test_uncalibrated_tree_is_allowed_only_for_training_sample(self):
        real = entry._ROOT / "configs/neural/search-teacher-gym-1.2.0/teachers.json"
        data = json.loads(real.read_text())
        data["teachers"]["tree-1x"]["calibrated"] = False
        with tempfile.TemporaryDirectory() as directory:
            configs = Path(directory) / "teachers.json"
            configs.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "uncalibrated"):
                entry._teacher(configs, "tree-1x", "selection")
            teacher, digest, calibrated = entry._teacher(configs, "tree-1x", None)
        self.assertFalse(calibrated)
        self.assertEqual(digest, entry.config_sha256(teacher))

    def test_committed_tree_teachers_are_calibrated_with_spec_root_visits(self):
        configs = entry._ROOT / "configs/neural/search-teacher-gym-1.2.0/teachers.json"
        for name in ("tree-1x", "tree-3x", "tree-10x"):
            teacher, _, calibrated = entry._teacher(configs, name, "selection")
            self.assertTrue(calibrated)
            self.assertEqual(teacher.min_root_visits, 8)

    def test_parallel_workers_emit_identical_rows_in_case_order(self):
        jobs = list(range(8))
        with patch.object(entry, "_run_case", process_job):
            serial = list(entry._results(jobs, 1))
            parallel = list(entry._results(jobs, 2))
        self.assertTrue(all(pid == os.getpid() for pid, _, _ in serial))
        self.assertTrue(all(pid != os.getpid() for pid, _, _ in parallel))
        self.assertEqual([fight["case_id"] for _, fight, _ in parallel],
                         [f"fixture-{job}" for job in jobs])

        def without_timings(row):
            return {key: value for key, value in row.items()
                    if key not in {"cpu_seconds", "wall_seconds"}}

        def payload(results):
            return [(without_timings(fight), [without_timings(row) for row in decisions])
                    for _, fight, decisions in results]

        self.assertEqual(payload(serial), payload(parallel))


class SearchFightParityTests(unittest.TestCase):
    def setUp(self):
        self.vector = Mock()
        self.standalone = Mock()
        self.standalone_factory = Mock(return_value=self.standalone)
        gymnasium = SimpleNamespace(StandardCombatEnv=self.standalone_factory)
        numpy = SimpleNamespace(bool_=bool, ones=lambda size, **_: [True] * size,
                                asarray=lambda values, **_: values,
                                array_equal=lambda left, right: left == right)
        self.enterContext(patch.dict("sys.modules", {
            "numpy": numpy, "spire_lab.gymnasium": gymnasium,
        }))
        self.enterContext(patch.object(entry, "_vector_env", return_value=self.vector))

        reset = public(1, verbs=("play_card",))
        successor = public(2, verbs=("play_card", "end_turn"))
        info = {"phase": "combat", "terminal_reason": None, "hp_after_cleanup": None}
        self.vector.reset.return_value = self.batch(reset), self.info_batch(info)
        self.vector.step.return_value = (
            self.batch(successor), [0.0], [False], [False], self.info_batch(info),
        )
        self.standalone.reset.return_value = reset, info
        self.standalone.step.return_value = successor, 0.0, False, False, info

    @staticmethod
    def batch(observation):
        return {key: [value] for key, value in observation.items()}

    @staticmethod
    def info_batch(info):
        return {key: [value] for field, item in info.items()
                for key, value in ((field, item), ("_" + field, True))}

    def assert_fight_rejects(self, message, *, after_step):
        view = View(fakes.descriptor())
        with (patch.object(entry.search_view, "_native_errors", return_value=(Unsupported, StateError, Fault)),
              self.assertRaisesRegex(RuntimeError, message)):
            with entry._fight_env(CASE, "train") as (fight, _):
                entry.play_fight(fight, CASE, view, TURN, CURRENT, research_seed=11)
        self.standalone.public_search.assert_not_called()
        self.vector.close.assert_called_once_with()
        self.standalone.close.assert_called_once_with()
        if after_step:
            self.vector.step.assert_called_once_with([0])
            self.standalone.step.assert_called_once_with(0)
        else:
            self.vector.step.assert_not_called()
            self.standalone.step.assert_not_called()

    def test_rejects_observation_divergence_at_reset(self):
        observation, info = self.standalone.reset.return_value
        self.standalone.reset.return_value = {**observation, "player": [3]}, info
        self.assert_fight_rejects("public observations diverged", after_step=False)

    def test_rejects_observation_divergence_after_step(self):
        observation, *rest = self.standalone.step.return_value
        self.standalone.step.return_value = ({**observation, "player": [3]}, *rest)
        self.assert_fight_rejects("public observations diverged", after_step=True)

    def test_rejects_legal_mask_divergence(self):
        observation, *rest = self.standalone.step.return_value
        self.standalone.step.return_value = ({**observation, "action_mask": [0, 1]}, *rest)
        self.assert_fight_rejects("public observations diverged", after_step=True)

    def test_rejects_transition_outcome_divergence(self):
        original = self.standalone.step.return_value
        for index, value in ((1, 1.0), (2, True), (3, True)):
            with self.subTest(field=("reward", "terminated", "truncated")[index - 1]):
                modified = list(original)
                modified[index] = value
                self.standalone.step.return_value = tuple(modified)
                self.assert_fight_rejects("transition outcomes diverged", after_step=True)
                self.vector.reset_mock()
                self.standalone.reset_mock()

    def test_rejects_boundary_info_divergence(self):
        *transition, info = self.standalone.step.return_value
        for field, value in (("phase", "terminal"), ("terminal_reason", "victory"), ("hp_after_cleanup", 4)):
            with self.subTest(field=field):
                self.standalone.step.return_value = (*transition, {**info, field: value})
                self.assert_fight_rejects("public boundary info diverged", after_step=True)
                self.vector.reset_mock()
                self.standalone.reset_mock()

    def test_closes_vector_when_standalone_construction_fails(self):
        self.standalone_factory.side_effect = Fault("standalone construction failed")
        with self.assertRaisesRegex(Fault, "standalone construction failed"):
            with entry._fight_env(CASE, "train"):
                self.fail("Fight yielded despite a standalone construction fault")
        self.standalone_factory.assert_called_once()
        self.vector.close.assert_called_once_with()
        self.vector.reset.assert_not_called()
        self.standalone.public_search.assert_not_called()


class BossPanelEntryTest(unittest.TestCase):
    def test_boss_cli_uses_selection_split_boss_panel(self):
        revision = GYM_V1_2_0_CONTRACT.source_revision
        recipe = Mock(spec=entry.StandardRecipe, gym_revision=revision)
        gym = SimpleNamespace(_native=SimpleNamespace(build_info=lambda: {"revision": revision}))
        stop = RuntimeError("dispatched panel")
        output = entry._ROOT / "artifacts" / "unused-boss-test-output"
        with patch.dict(sys.modules, {"spire_lab": gym}), patch.dict(os.environ, {"SPIRE_LEARN_RUNNER_OUTPUT": ""}), \
             patch.object(entry, "_teacher", return_value=(None, None, True)), \
             patch.object(entry, "load_recipe", return_value=recipe), \
             patch.object(entry, "build_panel", side_effect=stop) as build:
            with self.assertRaisesRegex(RuntimeError, "dispatched panel"):
                entry.main(["--recipe", "recipe.json", "--panel", "boss", "--teacher", "current",
                            "--teachers", "teachers.json", "--seed", "1", "--output", str(output)])
        build.assert_called_once_with(recipe, "selection", kind="boss")


class PerActionTeacherEntryTests(unittest.TestCase):
    def test_gym_1_2_4_tree_teachers_use_per_action_budgets(self):
        configs = entry._ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers.json"
        for name, k in (("tree-1x", 22), ("tree-3x", 66), ("tree-10x", 220)):
            teacher, _, calibrated = entry._teacher(configs, name, None)
            self.assertTrue(calibrated)
            self.assertEqual(teacher.min_root_visits, 8)
            self.assertEqual((teacher.simulations, teacher.simulations_per_action), (None, k))
            self.assertEqual(teacher.decision_simulations(5), 5 * k)


CURRENT_SHA = "2f29eef07620a022843bff0b634aad167d70902f06331ee6a5ef4c3284f1cdb4"
SQRT_15 = {"name": "resource-v2", "potion_hp": 15, "hp_curve": "sqrt"}


def v2_teachers(directory, **rows):
    """The committed gym-1.2.4 teachers plus uncalibrated v2 rows; ``rows`` override or add teachers."""
    data = json.loads(TEACHERS.read_text())
    tree = data["teachers"]["tree-3x"]
    data["teachers"].update({
        "current-v2": {"kind": "one-move", "calibrated": False, "samples": 32, "playout_steps": 80,
                       "playout_backend": "python", "value_rule": {"name": "resource-v2"},
                       "playout_policy": POLICY},
        "tree-3x-v2": {"calibrated": False, "target_cost_multiple": 3,
                       "config": {**tree["config"], "playout_backend": "python",
                                  "value_rule": {"name": "resource-v2"}, "playout_policy": POLICY}},
        **rows,
    })
    path = Path(directory) / "teachers.json"
    path.write_text(json.dumps(data))
    return path


def run_entry(directory, teachers, name, *, allow_uncalibrated=False,
              revision=GYM_V1_2_4_CONTRACT.source_revision, results=None, memory=None, cases=None, parallel=1,
              calls=None, exclusive=None):
    """``_run`` on one selection fight, with the Gym, recipe and panel replaced by fakes.

    The recipe is for Gym v1.2.4; ``revision`` is the live Gym's (v1.2.4 or a drop-in in its rules epoch).
    ``results`` replaces the workers' per-case results (``_run_case``'s shape) for ``cases`` (default: one);
    ``calls``, a list, receives the ``_results`` call.
    """
    recipe = Mock(spec=entry.StandardRecipe, gym_revision=GYM_V1_2_4_CONTRACT.source_revision,
                  table_sha256="table", character="ironclad", ascension=20)
    gym = SimpleNamespace(_native=SimpleNamespace(build_info=lambda: {"revision": revision}))
    panel = {"manifest": {"cases": cases or [CASE]}, "panel_identity": "panel", "panel_sha256": "p",
             "manifest_sha256": "m"}
    descriptor = {"profile_id": "profile", "schema_id": "schema", "fingerprint": "fingerprint"}
    fight = {"case_id": CASE["case_id"], "outcome": "victory", "cpu_seconds": 0.0}
    recipe_path = Path(directory) / "recipe.json"
    recipe_path.write_text("{}")
    args = SimpleNamespace(teachers=teachers, teacher=name, panel="selection", recipe=recipe_path,
                           train_sample=None, seed=1, limit=None, max_steps=1024, max_turn_actions=500,
                           parallel=parallel, allow_uncalibrated=allow_uncalibrated)
    if exclusive is not None:
        args.exclusive_output = exclusive
    with (patch.dict(sys.modules, {"spire_lab": gym}),
          patch.object(entry, "load_recipe", return_value=recipe),
          patch.object(entry, "build_panel", return_value=panel),
          patch.object(entry, "preflight", return_value=descriptor),
          patch.object(entry, "_results", return_value=results or [(fight, [], [], None)]) as patched):
        summary = entry._run(args, Path(directory) / f"output-{name}", memory=memory)
    if calls is not None:
        calls.append(patched.call_args)
    return summary, patched.call_args.args[0]


class NamedTeacherTests(unittest.TestCase):
    def test_v2_teacher_names_load_from_json(self):
        with tempfile.TemporaryDirectory() as directory:
            configs = v2_teachers(directory)
            one_move, one_sha, one_calibrated = entry._teacher(configs, "current-v2", None)
            tree, tree_sha, tree_calibrated = entry._teacher(configs, "tree-3x-v2", None)
            with self.assertRaisesRegex(ValueError, "unknown teacher 'tree-99x'.*current, current-v2, tree-10x"):
                entry._teacher(configs, "tree-99x", None)
            with (patch.object(entry, "_run", return_value={}) as run,
                  patch.dict(os.environ, {"SPIRE_LEARN_RUNNER_OUTPUT": ""})):
                entry.main(["--recipe", "recipe.json", "--train-sample", "1", "--teacher", "tree-3x-v2",
                            "--teachers", str(configs), "--seed", "1",
                            "--output", str(entry._ROOT / "artifacts" / "unused-v2-name-test")])
        self.assertEqual(run.call_args.args[0].teacher, "tree-3x-v2")
        self.assertFalse(run.call_args.args[0].allow_uncalibrated)
        self.assertEqual(one_move, CURRENT_V2)
        self.assertIsInstance(tree, TeacherConfig)
        self.assertEqual((tree.value_rule, tree.playout_policy, tree.playout_backend), (V2, POLICY, "python"))
        self.assertEqual(tree.simulations_per_action, 66)
        self.assertEqual(tree_sha, entry.config_sha256(tree))
        self.assertFalse(one_calibrated or tree_calibrated)
        v1_tree = entry._teacher(TEACHERS, "tree-3x", None)[1]
        self.assertEqual(len({one_sha, tree_sha, CURRENT_SHA, v1_tree}), 4)

    def test_v2_rows_reject_invalid_value_options(self):
        tree = json.loads(TEACHERS.read_text())["teachers"]["tree-3x"]
        # Native v2 rows are valid offline (the live Gym's tiered rule is checked in ``_run``), but
        # resource-v2 still needs no-potions-v2 on either backend.
        bad = {
            "native-uniform-v2": {"kind": "one-move", "samples": 32, "playout_steps": 80,
                                  "playout_backend": "native", "value_rule": {"name": "resource-v2"}},
            "uniform-v2": {"kind": "one-move", "samples": 32, "playout_steps": 80,
                           "value_rule": {"name": "resource-v2"}},
            "extra-field": {"kind": "one-move", "samples": 32, "playout_steps": 80,
                            "value_rule": {"name": "resource-v2", "scale": 2}, "playout_policy": POLICY},
            "tree-native-uniform-v2": {"calibrated": False, "config": {**tree["config"],
                                                                       "value_rule": {"name": "resource-v2"}}},
        }
        with tempfile.TemporaryDirectory() as directory:
            configs = v2_teachers(directory, **bad)
            for name in bad:
                with self.subTest(teacher=name), self.assertRaises(ValueError):
                    entry._teacher(configs, name, None)

    def test_current_hash_unchanged_after_dispatch_change(self):
        teacher, digest, calibrated = entry._teacher(TEACHERS, "current", "selection")
        self.assertEqual(digest, CURRENT_SHA)
        self.assertEqual(teacher, {"samples": 32, "playout_steps": 80, "playout_backend": "native"})
        self.assertTrue(calibrated)
        # Dispatch follows the row's kind, not its name: the same row under another name hashes the same.
        row = json.loads(TEACHERS.read_text())["teachers"]["current"]
        with tempfile.TemporaryDirectory() as directory:
            configs = v2_teachers(directory, renamed=row, **{"current-explicit": {
                **row, "value_rule": {"name": "flat-v1"}, "playout_policy": "uniform-v1"}})
            self.assertEqual(entry._teacher(configs, "renamed", "selection")[:2], (teacher, CURRENT_SHA))
            self.assertEqual(entry._teacher(configs, "current-explicit", "selection")[1], CURRENT_SHA)
            summary, _ = run_entry(directory, TEACHERS, "current")
        provenance = summary["provenance"]
        self.assertEqual(provenance["config_sha256"], CURRENT_SHA)
        self.assertEqual(provenance["teacher_config"], teacher)
        self.assertNotIn("uncalibrated_allowed", provenance)

    def test_uncalibrated_panel_run_needs_flag_and_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            configs = v2_teachers(directory)
            for name in ("current-v2", "tree-3x-v2"):
                with self.subTest(teacher=name):
                    with self.assertRaisesRegex(ValueError, "uncalibrated"):
                        entry._teacher(configs, name, "selection")
                    with self.assertRaisesRegex(ValueError, "uncalibrated"):
                        run_entry(directory, configs, name)
                    _, _, calibrated = entry._teacher(configs, name, "selection", allow_uncalibrated=True)
                    self.assertFalse(calibrated)
                    summary, _ = run_entry(directory, configs, name, allow_uncalibrated=True)
                    provenance = summary["provenance"]
                    self.assertIs(provenance["uncalibrated_allowed"], True)
                    self.assertIs(provenance["calibrated"], False)
                    self.assertEqual(provenance["panel"], "selection")
            with patch.object(entry, "_run", return_value={}) as run, \
                 patch.dict(os.environ, {"SPIRE_LEARN_RUNNER_OUTPUT": ""}):
                entry.main(["--recipe", "recipe.json", "--panel", "selection", "--teacher", "current-v2",
                            "--teachers", str(configs), "--seed", "1", "--allow-uncalibrated",
                            "--output", str(entry._ROOT / "artifacts" / "unused-v2-flag-test")])
        self.assertTrue(run.call_args.args[0].allow_uncalibrated)

    def test_value_rule_round_trips_into_provenance(self):
        one_move = {"kind": "one-move", "calibrated": True, "samples": 32, "playout_steps": 80,
                    "value_rule": SQRT_15, "playout_policy": POLICY}
        tree = json.loads(TEACHERS.read_text())["teachers"]["tree-1x"]
        tree = {**tree, "config": {**tree["config"], "playout_backend": "python", "value_rule": SQRT_15,
                                   "playout_policy": POLICY}}
        rule = ValueRule.from_identity(SQRT_15)
        with tempfile.TemporaryDirectory() as directory:
            configs = v2_teachers(directory, **{"one-move-sqrt": one_move, "tree-sqrt": tree})
            for name in ("one-move-sqrt", "tree-sqrt"):
                with self.subTest(teacher=name):
                    teacher, digest, _ = entry._teacher(configs, name, "selection")
                    summary, jobs = run_entry(directory, configs, name)
                    provenance = summary["provenance"]
                    config = provenance["teacher_config"]
                    self.assertEqual(config["value_rule"], rule.as_identity())
                    self.assertEqual(config["value_rule"]["potion_overrides"],
                                     {"fairy_potion": 30.0, "fruit_juice": 7.5})
                    self.assertEqual(ValueRule.from_identity(config["value_rule"]), rule)
                    self.assertEqual(config["playout_policy"], POLICY)
                    self.assertEqual(provenance["config_sha256"], digest)
                    written = json.loads((Path(directory) / f"output-{name}" / "summary.json").read_text())
                    self.assertEqual(written["provenance"]["teacher_config"], json.loads(json.dumps(config)))
                    self.assertEqual(jobs[0][2], teacher)
                    self.assertNotIn("playout_backend", provenance)
            self.assertEqual(entry._teacher(configs, "tree-sqrt", None)[0].value_rule, rule)
            one, _, _ = entry._teacher(configs, "one-move-sqrt", None)
        self.assertEqual(one, {**CURRENT, "value_rule": rule, "playout_policy": POLICY})


class V2DecisionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(entry.search_view, "_native_errors",
                                       return_value=(Unsupported, StateError, Fault)))

    def tree(self, **overrides):
        return TeacherConfig(simulations_per_action=8, worlds=2, ucb_c=1.0, max_depth=2, widening=None,
                             **overrides)

    def refused(self, teacher):
        # Real heuristic_choice prefers the potion (index 1); no-potions-v2 ends the turn (index 0).
        observation = public(0, verbs=("end_turn", "use_potion"), potions=("fire_potion",))
        view = Mock(wraps=View(fakes.descriptor()))
        env = Mock(public_search=Mock(side_effect=Unsupported("runic_dome")))
        rng = random.Random(5)
        result = entry._decision(env, observation, [0, 1], view, teacher, rng, 7)
        return result, view, rng, observation

    def test_refused_root_uses_policy_for_v2(self):
        flat_control = {**CURRENT, "playout_policy": POLICY}
        for name, teacher in (("one-move-v2", CURRENT_V2), ("one-move-control", flat_control),
                              ("tree-v2", self.tree(value_rule=V2, playout_policy=POLICY)),
                              ("tree-control", self.tree(playout_policy=POLICY))):
            with self.subTest(teacher=name):
                (root, choice, values, *_), view, rng, observation = self.refused(teacher)
                self.assertEqual((root, choice, values), ("runic_dome", 0, None))
                view.playout_choice.assert_called_once_with(observation, rng, POLICY)
                view.heuristic_choice.assert_not_called()
        for name, teacher in (("one-move-v1", CURRENT), ("tree-v1", self.tree())):
            with self.subTest(teacher=name):
                (root, choice, values, *_), view, rng, observation = self.refused(teacher)
                reference = random.Random(5)
                expected = View(fakes.descriptor()).heuristic_choice(observation, reference)
                self.assertEqual((root, choice, values), ("runic_dome", expected, None))
                self.assertEqual(expected, 1)
                self.assertEqual(rng.getstate(), reference.getstate())
                view.heuristic_choice.assert_called_once_with(observation, rng)
                view.playout_choice.assert_not_called()

    def test_searched_v2_root_passes_the_decision_root_context(self):
        observation = public(0, hp=40, max_hp=70, potions=("fairy_potion",), verbs=("play_card", "end_turn"))
        view = View(fakes.descriptor())
        expected = RootContext.from_observation(view, observation, V2)
        stats = {0: ActionStat(0.5, 8, 0), 1: ActionStat(0.25, 8, 0)}
        cases = (("one-move-v2", CURRENT_V2, expected), ("one-move-v1", CURRENT, None),
                 ("tree-v2", self.tree(value_rule=V2, playout_policy=POLICY), expected),
                 ("tree-v1", self.tree(), None))
        for name, teacher, root in cases:
            with self.subTest(teacher=name):
                env = Mock()
                with (patch.object(entry, "View"),
                      patch.object(entry, "one_move_values", return_value=stats) as one_move,
                      patch.object(entry, "teach", return_value=TeacherResult(0, stats, 16, 0, 0.0)) as tree):
                    result = entry._decision(env, observation, [0, 1], view, teacher, random.Random(3), 9)
                self.assertEqual(result[:2], ("searched", 0))
                call = (tree if isinstance(teacher, TeacherConfig) else one_move).call_args
                if root is None:
                    self.assertNotIn("root", call.kwargs)
                else:
                    self.assertEqual(call.kwargs["root"], root)
                env.public_search.return_value.close.assert_called_once()


class ScaledOneMoveTests(unittest.TestCase):
    """The boss-wall probe's teachers (teachers-probe.json): an uncalibrated one-move row may scale its samples, and
    its action batches shrink so every arena stays within the Gym's 4,096 live branches; 32 samples is unchanged."""

    PROBE = entry._ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-probe.json"
    V2_FILE = entry._ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-v2.json"

    def test_probe_teachers_are_their_v2_bases_at_ten_times_the_budget(self):
        from dataclasses import replace

        base, base_sha, _ = entry._teacher(self.V2_FILE, "current-v2", None)
        scaled, scaled_sha, calibrated = entry._teacher(self.PROBE, "onemove-10x-v2", None)
        self.assertEqual(scaled, {**base, "samples": 320})
        self.assertFalse(calibrated)
        self.assertNotEqual(scaled_sha, base_sha)
        tree, tree_sha, tree_calibrated = entry._teacher(self.PROBE, "tree-10x-v2", None)
        tree_base = entry._teacher(self.V2_FILE, "tree-1x-v2", None)[0]
        self.assertEqual(tree, replace(tree_base, simulations_per_action=220))
        self.assertFalse(tree_calibrated)
        self.assertEqual(tree_sha, entry.config_sha256(tree))
        rows = json.loads(self.PROBE.read_text())["teachers"]
        bases = json.loads(self.V2_FILE.read_text())["teachers"]
        self.assertEqual(rows["onemove-10x-v2"], {**bases["current-v2"], "samples": 320})
        self.assertEqual(rows["tree-10x-v2"], {**bases["tree-1x-v2"], "target_cost_multiple": 10,
                                               "config": {**bases["tree-1x-v2"]["config"],
                                                          "simulations_per_action": 220}})
        with self.assertRaisesRegex(ValueError, "uncalibrated"):
            entry._teacher(self.PROBE, "onemove-10x-v2", "selection")

    def test_probe_teacher_32x_loads(self):
        """The scaling point: onemove-10x-v2 at the 1,024-sample cap, every other field unchanged."""
        rows = json.loads(self.PROBE.read_text())["teachers"]
        self.assertEqual(rows["onemove-32x-v2"], {**rows["onemove-10x-v2"], "samples": 1024})
        teacher, sha, calibrated = entry._teacher(self.PROBE, "onemove-32x-v2", None, allow_uncalibrated=True)
        ten, ten_sha, _ = entry._teacher(self.PROBE, "onemove-10x-v2", None, allow_uncalibrated=True)
        self.assertEqual(teacher, {**ten, "samples": 1024})
        self.assertFalse(calibrated)
        self.assertNotEqual(sha, ten_sha)
        self.assertEqual(teacher["samples"], entry._MAX_SCALED_SAMPLES)
        self.assertEqual(entry._VALIDATED_LEGAL_WIDTH, 257)
        self.assertTrue(entry._scaled_one_move_fits(teacher["samples"], teacher["playout_steps"]))
        with self.assertRaisesRegex(ValueError, "uncalibrated"):
            entry._teacher(self.PROBE, "onemove-32x-v2", "selection")

    def test_only_an_uncalibrated_row_scales_its_samples(self):
        row = json.loads(self.PROBE.read_text())["teachers"]["onemove-10x-v2"]
        bad = {"calibrated-320": {**row, "calibrated": True},
               "implicit-calibrated": {key: value for key, value in row.items() if key != "calibrated"},
               "over-cap": {**row, "samples": 1025}, "zero": {**row, "samples": 0}, "bool": {**row, "samples": True},
               "text": {**row, "samples": "320"}}
        with tempfile.TemporaryDirectory() as directory:
            configs = v2_teachers(directory, **bad, **{"at-cap": {**row, "samples": 1024}})
            for name in bad:
                with self.subTest(teacher=name), self.assertRaisesRegex(ValueError, "32 samples"):
                    entry._teacher(configs, name, None)
            self.assertEqual(entry._teacher(configs, "at-cap", None)[0]["samples"], 1024)
            # The cap holds because one arena at the validated width fits the Gym's lifetime caps; were it not to,
            # the row would be refused even inside the sample cap.
            with patch.object(entry, "_MAX_BRANCHES", 1024 * 257 + 7), \
                    self.assertRaisesRegex(ValueError, "32 samples"):
                entry._teacher(configs, "at-cap", None)
            with patch.object(entry, "_MAX_TOTAL_STEPS", 1024 * 257 * 82 - 1), \
                    self.assertRaisesRegex(ValueError, "32 samples"):
                entry._teacher(configs, "at-cap", None)

    def test_scaled_samples_fit_the_lifetime_caps_at_the_bound(self):
        # The Gym's hard caps (spire_lab/gymnasium/public_search.py _HARD_CAPS).
        self.assertEqual((entry._MAX_LIVE_BRANCHES, entry._MAX_BRANCHES, entry._MAX_TOTAL_STEPS),
                         (4096, 1 << 20, 100_000_000))
        self.assertEqual((entry._MAX_SCALED_SAMPLES, entry._VALIDATED_LEGAL_WIDTH), (1024, 257))
        self.assertTrue(entry._scaled_one_move_fits(1024, 80))
        self.assertLessEqual(1024 * 257 + 8, 1 << 20)
        self.assertLessEqual(1024 * 257 * (80 + 2), 100_000_000)
        # The pre-fix bound (4,088) breaks the lifetime branch cap at 257 actions (the review's 1,050,624 > 1,048,576).
        self.assertFalse(entry._scaled_one_move_fits(4088, 80))
        # 32 samples is never "scaled": the calibrated row loads exactly as before.
        self.assertEqual(entry._teacher(TEACHERS, "current", None)[0]["samples"], 32)

    def test_action_batches_fit_the_live_branch_cap(self):
        self.enterContext(patch.object(entry.search_view, "_native_errors",
                                       return_value=(Unsupported, StateError, Fault)))
        self.assertEqual(entry._action_batch(32), 127)  # the calibrated teacher's batch, unchanged
        self.assertEqual(entry._action_batch(320), 12)
        self.assertEqual(entry._action_batch(4088), 1)
        observation = public(0)  # a v1 teacher reads no root context; the legal list is given
        for samples, legal, groups, live in ((32, 130, [127, 3], 32 * 127 + 8), (320, 40, [12, 12, 12, 4], 3848),
                                             (320, 5, [5], 320 * 5 + 8)):
            with self.subTest(samples=samples, legal=legal):
                env = Mock()
                seen = []

                def values(arena, group, view, **kwargs):
                    seen.append(len(group))
                    return {action: ActionStat(0.5, kwargs["samples"], 0) for action in group}

                with patch.object(entry, "View"), patch.object(entry, "one_move_values", side_effect=values):
                    result = entry._decision(env, observation, list(range(legal)), Mock(),
                                             {**CURRENT, "samples": samples}, random.Random(1), 3)
                    root, simulations = result.root, result.simulations
                limits = env.public_search.call_args.kwargs["limits"]
                self.assertEqual((root, seen, simulations), ("searched", groups, samples * legal))
                self.assertEqual(limits["max_live_branches"], live)
                self.assertLessEqual(limits["max_live_branches"], 4096)
                self.assertEqual(limits["max_branches"], samples * legal + 8)


class FightResourceTests(unittest.TestCase):
    START ={"hp": 50, "max_hp": 80, "potions": ("fire_potion", "fairy_potion", "block_potion")}
    END = {"hp": 30, "max_hp": 85, "potions": ("block_potion", "fruit_juice")}

    def play(self, fight, teacher=CURRENT):
        view = resource_view(fight.legal, fight.legal[-1] if fight.legal else None)
        with patch.object(entry.search_view, "_native_errors", return_value=(Unsupported, StateError, Fault)):
            return entry.play_fight(fight, CASE, view, TURN, teacher, research_seed=11)[0]

    def resources(self, row):
        keys = ("hp_start", "max_hp_start", "max_hp_end", "potions_start", "potions_end", "potion_hp_spent")
        for key in keys[:-1]:
            self.assertIs(type(row[key]), int, key)
        self.assertIs(type(row["potion_hp_spent"]), float)
        return tuple(row[key] for key in keys)

    def test_fight_row_records_resources(self):
        # Spent fire (12) and fairy (30), gained fruit juice (7.5): 34.5 HP on the fixed reference prices.
        expected = (50, 80, 85, 3, 2, 34.5)
        dear = {**CURRENT_V2, "value_rule": ValueRule("resource-v2", potion_hp=15.0,
                                                      potion_overrides=(("fairy_potion", 50.0),))}
        for name, teacher in (("v1", CURRENT), ("v2-own-prices", dear)):
            with self.subTest(teacher=name):
                row = self.play(Fight(legal=(0, 1), finish=1, start=self.START, after=self.END), teacher)
                self.assertEqual((row["outcome"], row["hp_after_cleanup"]), ("victory", 3))
                self.assertEqual(self.resources(row), expected)

        censored = self.play(Fight(turn_stride=2000, start=self.START, after=self.END))
        self.assertEqual((censored["outcome"], censored["hp_after_cleanup"]), ("censored", None))
        self.assertEqual(self.resources(censored), expected)

        at_reset = self.play(Fight(terminal=True, legal=(), start=self.START, after=self.END))
        self.assertEqual((at_reset["outcome"], at_reset["steps"], at_reset["hp_after_cleanup"]), ("victory", 0, 3))
        self.assertEqual(self.resources(at_reset), (50, 80, 80, 3, 3, 0.0))


class PlayFightHookTests(unittest.TestCase):
    """The chooser, observer and finisher hooks; the defaults leave play_fight unchanged."""

    STATS = {0: ActionStat(0.5, 32, 0), 1: ActionStat(1.0, 32, 1)}
    TIED = {0: ActionStat(0.5, 32, 0), 1: ActionStat(0.5, 32, 0)}

    def play(self, fight, stats, **hooks):
        view = resource_view(fight.legal, fight.legal[-1])
        fight.public_search = Mock(return_value=Mock())
        with (patch.object(entry.search_view, "_native_errors", return_value=(Unsupported, StateError, Fault)),
              patch.object(entry, "View"), patch.object(entry, "one_move_values", return_value=stats)):
            result, rows = entry.play_fight(fight, CASE, view, TURN, CURRENT, research_seed=11, **hooks)
        for row in [result, *rows]:
            row.pop("cpu_seconds")
            row.pop("wall_seconds", None)
        return result, rows

    def test_default_hooks_unchanged(self):
        def row(step, choice, values, refusals=0):
            return {"case_id": "fixture", "step": step, "action_prefix_length": step, "root": "searched",
                    "values": values, "choice": choice, "research_seed": 11 * 1024 + step,
                    "branch_refusals": refusals, "simulations": 64}

        fight_row = {"case_id": "fixture", "outcome": "victory", "censor_reason": None, "steps": 2,
                     "hp_after_cleanup": 3, "hp_start": 50, "max_hp_start": 80, "max_hp_end": 80,
                     "potions_start": 0, "potions_end": 0, "potion_hp_spent": 0.0}
        best = {"0": [0.5, 32], "1": [1.0, 32]}
        # Pinned: today's rows and fight row for a fixed searched fight.
        self.assertEqual(self.play(Fight(legal=(0, 1), finish=2), self.STATS),
                         (fight_row, [row(0, 1, best, 1), row(1, 1, best, 1)]))
        # A tie is broken by the fight's own Random(research_seed); the hooks must not perturb it.
        reference = random.Random(11)
        ties = [reference.choice([0, 1]) for _ in range(3)]
        tied = {"0": [0.5, 32], "1": [0.5, 32]}
        baseline = self.play(Fight(legal=(0, 1), finish=3), self.TIED)
        self.assertEqual(baseline, ({**fight_row, "steps": 3}, [row(i, ties[i], tied) for i in range(3)]))

        seen = []
        hooked = self.play(
            Fight(legal=(0, 1), finish=3), self.TIED,
            chooser=lambda observation, legal, teacher, rng: teacher[1],
            observer=lambda observation, decision, turn: seen.append((decision["step"], turn)),
            finisher=lambda *args: seen.append("end"))
        self.assertEqual(hooked, baseline)
        self.assertEqual(seen, [(0, 0), (1, 1), (2, 2), "end"])

    def test_chooser_plays_its_move_and_must_stay_legal(self):
        fight = Fight(legal=(0, 1), finish=2)
        seen = []

        def chooser(observation, legal, teacher, rng):
            seen.append((legal, teacher[:3], isinstance(rng, random.Random)))
            return 0

        _, rows = self.play(fight, self.STATS, chooser=chooser)
        self.assertEqual(fight.actions, [0, 0])
        self.assertEqual([row["choice"] for row in rows], [0, 0])  # rows record the move played
        best = {"0": [0.5, 32], "1": [1.0, 32]}
        self.assertEqual(seen, [([0, 1], ("searched", 1, best), True)] * 2)
        with self.assertRaisesRegex(RuntimeError, "legal"):
            self.play(Fight(legal=(0, 1), finish=2), self.STATS, chooser=lambda *args: 5)

    def test_observer_sees_the_decision_observation_before_the_step(self):
        fight = Fight(legal=(0, 1), finish=2, start={"hp": 50}, after={"hp": 40})
        seen = []
        self.play(fight, self.STATS, observer=lambda observation, decision, turn: seen.append(
            (observation["player"][0], decision["step"], len(fight.actions), turn)))
        self.assertEqual(seen, [(50, 0, 0, 0), (40, 1, 1, 1)])

    def test_finisher_receives_end_state(self):
        start = {"hp": 50, "max_hp": 80, "potions": ("fire_potion", "fairy_potion")}
        end = {"hp": 30, "max_hp": 85, "cleanup": 31, "potions": ("fruit_juice",)}
        view = View(fakes.descriptor())
        calls = []

        def finisher(final_observation, info, outcome, censor_reason):
            calls.append((view.potion_kinds(final_observation), view.player_max_hp(final_observation),
                          view.cleanup_hp(final_observation), info.get("terminal_reason"),
                          info.get("hp_after_cleanup"), outcome, censor_reason))

        juice = fakes.POTIONS.index("fruit_juice")
        result, _ = self.play(Fight(legal=(0, 1), finish=2, start=start, after=end), self.STATS, finisher=finisher)
        self.assertEqual(calls, [((juice,), 85, 31, "victory", 3, "victory", None)])
        self.assertEqual(result["max_hp_end"], 85)

        calls.clear()
        self.play(Fight(legal=(0, 1), turn_stride=2000, start=start, after=end), self.STATS, finisher=finisher)
        self.assertEqual(calls, [((juice,), 85, 31, None, 3, "censored", "turn_cap")])

        calls.clear()
        at_reset = {**start, "cleanup": 44}
        fight = Fight(legal=(0, 1), terminal=True, start=at_reset, after=at_reset)
        self.play(fight, self.STATS, finisher=finisher)
        fire, fairy = (fakes.POTIONS.index(name) for name in ("fire_potion", "fairy_potion"))
        self.assertEqual(calls, [(tuple(sorted((fire, fairy))), 80, 44, "victory", 3, "victory", None)])


# --- the value-blend teacher (teachers-value.json) ---------------------------------------------------------------

VALUE_FILE = entry._ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-value.json"
V2_FILE = entry._ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-v2.json"
PROBE_FILE = entry._ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-probe.json"
COMPACT_FIXTURE = entry._ROOT / "tests/fixtures/neural/standard-combat-compact-4d19806.json"
S1_DIR = "artifacts/development/neural-combat/distill/train/s1-pilot/run-1/train"
S1_SUMMARY_SHA = "2140e04d32967c831b066d964835d52186faf300b78100f8864f876ecfe10c1c"
S1_FINGERPRINT = "49cd162afb9710bc6a27ed78eb6ef6dd84af83ae20317e0fffb106b5963ec3e8"
S1_TRAINING_REVISION = "731fca0e0341d80e7cf08a8be7a03be1fa32c3f1"
ONEMOVE_10X_SHA = "afd465f4c5b70b0e40eb0d334b5f12d0a320ff5eed46d07315303843058f6039"


def value_job(job):
    """A fake worker result carrying per-decision telemetry (``_run_case``'s shape)."""
    from spire_learn.neural.search_value_blend import SearchRecord, ValueTelemetry

    records = [SearchRecord(f"payload-{job}-{step}".encode(),
                            ValueTelemetry(created=4 * (job + 1), scored_by_net=3, terminal=1, approximated=job,
                                           value_refused=0, playout_simulations=8, value_rows=4 * (job + 1),
                                           gap_sums=(0.5 * job, 0.0, 0.25, 0.0), gap_counts=(job, 0, 1, 0)))
               for step in range(2)]
    return {"case_id": f"fixture-{job}", "pid": os.getpid()}, [], records, None


class ValueBlendTeacherTests(unittest.TestCase):
    def row(self, **overrides):
        return {**json.loads(VALUE_FILE.read_text())["teachers"]["value-s1-l050"], **overrides}

    def test_value_blend_config_loads_and_hashes(self):
        from spire_learn.neural.run_cases import S1_CHECKPOINT_SHA256
        from spire_learn.neural.search_value_blend import MAX_PLAYOUT_SAMPLES, ValueBlendConfig

        data = VALUE_FILE.read_bytes()
        base = entry._teacher(V2_FILE, "current-v2", None)[0]
        expected = {"value-s1-l100": (1.0, 0, 32), "value-s1-l050": (0.5, 32, 32)}
        self.assertEqual(set(json.loads(data)["teachers"]), set(expected))
        with tempfile.TemporaryDirectory() as directory:
            stale = Path(directory) / "teachers.json"
            stale.write_text('{"teachers": {}}')
            for name, (lam, samples, value_samples) in expected.items():
                with self.subTest(teacher=name):
                    # The loader parses the byte snapshot it is given, never the path's current contents.
                    teacher, digest, calibrated = entry._teacher(stale, name, None, data=data)
                    self.assertEqual((teacher, digest, calibrated), entry._teacher(VALUE_FILE, name, None))
                    self.assertIsInstance(teacher, ValueBlendConfig)
                    self.assertEqual((teacher.lam, teacher.samples, teacher.value_samples),
                                     (lam, samples, value_samples))
                    self.assertEqual((teacher.student, teacher.checkpoint_sha256, teacher.training_summary_sha256),
                                     (S1_DIR, S1_CHECKPOINT_SHA256, S1_SUMMARY_SHA))
                    self.assertEqual({key: getattr(teacher, key) for key in ("value_rule", "playout_policy")},
                                     {key: base[key] for key in ("value_rule", "playout_policy")})
                    self.assertEqual((teacher.playout_steps, teacher.playout_backend), (80, "native"))
                    self.assertFalse(calibrated)
                    self.assertEqual(digest, entry.content_sha256(teacher.as_json()))
                    self.assertEqual(entry._teacher_config(teacher), teacher.as_json())
                    self.assertEqual(entry._value_options(teacher), (base["value_rule"], base["playout_policy"]))
                    self.assertTrue(entry._native_backend(teacher))
                    with self.assertRaisesRegex(ValueError, "uncalibrated"):
                        entry._teacher(VALUE_FILE, name, "boss")
                    self.assertEqual(entry._teacher(VALUE_FILE, name, "boss", allow_uncalibrated=True)[1], digest)
        # The identity covers every field: changing any one changes the sha.
        digest = entry._teacher(VALUE_FILE, "value-s1-l050", None)[1]
        for change in ({"lambda": 0.25}, {"samples": 31}, {"value_samples": 31}, {"student": "elsewhere"},
                       {"checkpoint_sha256": "0" * 64}, {"training_summary_sha256": "1" * 64},
                       {"playout_backend": "python"}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                configs = v2_teachers(directory, changed=self.row(**change))
                self.assertNotEqual(entry._teacher(configs, "changed", None)[1], digest)
        self.assertEqual(MAX_PLAYOUT_SAMPLES, entry._MAX_SCALED_SAMPLES)
        # Existing teachers keep their hashes and dispatch.
        self.assertEqual(entry._teacher(TEACHERS, "current", None)[:2],
                         ({"samples": 32, "playout_steps": 80, "playout_backend": "native"}, CURRENT_SHA))
        self.assertEqual(entry._teacher(PROBE_FILE, "onemove-10x-v2", None)[1], ONEMOVE_10X_SHA)
        self.assertIsInstance(entry._teacher(PROBE_FILE, "tree-10x-v2", None)[0], TeacherConfig)

    def test_value_blend_config_refusals(self):
        rule = self.row()["value_rule"]
        bad = {
            "lambda-nan": {"lambda": math.nan}, "lambda-inf": {"lambda": math.inf}, "lambda-low": {"lambda": -0.1},
            "lambda-high": {"lambda": 1.5}, "lambda-bool": {"lambda": True}, "lambda-text": {"lambda": "0.5"},
            "samples-zero": {"samples": 0}, "samples-high": {"samples": 1025}, "samples-bool": {"samples": True},
            "samples-at-one": {"lambda": 1.0, "samples": 1}, "value-samples-zero": {"value_samples": 0},
            "value-samples-high": {"value_samples": 65}, "head": {"value_head": "outcome"},
            "fairy-price": {"value_rule": {**rule, "potion_overrides": {**rule["potion_overrides"],
                                                                        "fairy_potion": 31}}},
            "potion-hp": {"value_rule": {**rule, "potion_hp": 10}},
            "curve": {"value_rule": {**rule, "hp_curve": "sqrt"}},
            "no-override": {"value_rule": {**rule, "potion_overrides": {"fairy_potion": 30}}},
            "calibrated": {"calibrated": True}, "steps": {"playout_steps": 40},
            "policy": {"playout_policy": "uniform-v1"},
            "sha": {"checkpoint_sha256": "ABC"}, "extra": {"extra": 1},
        }
        rows = {name: self.row(**change) for name, change in bad.items()}
        rows["missing"] = {key: value for key, value in self.row().items() if key != "value_head"}
        with tempfile.TemporaryDirectory() as directory:
            configs = v2_teachers(directory, **rows, good=self.row())
            for name in rows:
                with self.subTest(teacher=name), self.assertRaises(ValueError):
                    entry._teacher(configs, name, None)
            self.assertEqual(entry._teacher(configs, "good", None)[1],
                             entry._teacher(VALUE_FILE, "value-s1-l050", None)[1])

    def test_realised_v2_head_index(self):
        from spire_learn.neural import distill_train, model

        self.assertEqual(distill_train.VALUE_HEADS[0], "outcome")  # PolicyOutput.values
        self.assertEqual(distill_train.VALUE_HEADS[1:], model.AUX_VALUE_HEADS)  # PolicyOutput.aux_values columns
        self.assertEqual(model.REALISED_V2_AUX_INDEX, 1)
        self.assertEqual(model.AUX_VALUE_HEADS[model.REALISED_V2_AUX_INDEX], "realised_v2")

    def test_per_case_telemetry_aggregates_across_workers(self):
        from spire_learn.neural.search_value_blend import ValueTelemetry, sum_telemetry

        jobs = [0, 1, 2]
        with patch.object(entry, "_run_case", value_job):
            results = list(entry._results(jobs, 2))
        self.assertTrue(all(fight["pid"] != os.getpid() for fight, _, _, _ in results))
        self.assertEqual([fight["case_id"] for fight, _, _, _ in results], ["fixture-0", "fixture-1", "fixture-2"])
        total = sum_telemetry(record for _, _, records, _ in results for record in records)
        self.assertEqual(total, ValueTelemetry(created=48, scored_by_net=18, terminal=6, approximated=6,
                                               value_refused=0, playout_simulations=48, value_rows=48,
                                               gap_sums=(3.0, 0.0, 1.5, 0.0), gap_counts=(6, 0, 6, 0)))
        self.assertEqual([record.payload for _, _, records, _ in results for record in records][:2],
                         [b"payload-0-0", b"payload-0-1"])
        self.assertIsNone(sum_telemetry([]))


class ValueBlendDecisionTests(unittest.TestCase):
    """``_decision`` and ``play_fight`` for a value-blend teacher, over scripted arenas."""

    def setUp(self):
        from tests.unit import test_search_value_blend as vb

        self.vb = vb
        self.enterContext(patch.object(entry.search_view, "_native_errors",
                                       return_value=(vb.Unsupported, vb.StateError, vb.Fault)))
        self.enterContext(patch.object(entry.search_view, "_native_contract", return_value=GYM_V1_2_8))
        self.value_fn = vb.ValueFn(lambda obs: 0.5 if obs["player"][0] == 51 else 0.1)
        self.loads = self.enterContext(patch.object(entry, "value_fn_for", return_value=self.value_fn))
        self.observation = public(0, hp=50, max_hp=80, potions=("fire_potion",), verbs=("play_card", "end_turn"))
        self.view = View(fakes.descriptor())

    def teacher(self, lam=1.0, samples=0):
        return self.vb.config(lam=lam, samples=samples, value_samples=2)

    def env(self, *arenas):
        log = []
        return Mock(public_search=Mock(side_effect=self.vb.Factory(list(arenas), log))), log

    def test_lambda_one_decision_and_record(self):
        from spire_learn.neural.search_value_blend import ValueTelemetry, canonical_payload

        arena = self.vb.Arena(lambda action, sample: self.vb.live(hp=50 + action))
        env, _ = self.env(arena)
        log = []
        result = entry._decision(env, self.observation, [0, 1], self.view, self.teacher(), random.Random(3), 9,
                                 search_log=log)
        root, choice, values, cpu, refusals, simulations, detail = result
        self.assertIsNone(detail)
        self.assertEqual((root, choice, values, refusals, simulations),
                         ("searched", 1, {"0": [0.1, 2], "1": [0.5, 2]}, 0, 0))
        self.assertGreaterEqual(cpu, 0)
        record, = log
        stats = {0: ActionStat(0.1, 2, 0), 1: ActionStat(0.5, 2, 0)}
        self.assertEqual(record.payload, canonical_payload(1, stats, [0, 1], (0, 4)))
        self.assertEqual(record.telemetry, ValueTelemetry(created=4, scored_by_net=4, value_rows=4,
                                                    unique_scored=4))
        self.assertTrue(arena.closed)
        self.loads.assert_called_once()
        # Without a log the return is unchanged and nothing is recorded.
        env, _ = self.env(self.vb.Arena(lambda action, sample: self.vb.live(hp=50 + action)))
        self.assertEqual(entry._decision(env, self.observation, [0, 1], self.view, self.teacher(), random.Random(3),
                                         9)[:3], result[:3])
        self.assertEqual(len(self.value_fn.checked), 2)  # every newly opened arena is checked, model cached

    def test_lambda_zero_is_the_one_move_decision(self):
        from spire_learn.neural.search_value_blend import SearchRecord, canonical_payload

        teacher = self.teacher(lam=0.0, samples=3)
        runs = []
        for current in (teacher, teacher.one_move_fields()):
            env, _ = self.env(self.vb.PlayoutArena())
            log = []
            result = entry._decision(env, self.observation, [0, 1], self.view, current, random.Random(3), 9,
                                     search_log=log)
            runs.append((result[:3] + result[4:], log, env.public_search.call_args))
        self.assertEqual(runs[0], runs[1])
        (root, choice, values, refusals, simulations, detail), (record,), _ = runs[0]
        self.assertIsNone(detail)
        self.assertEqual((root, simulations), ("searched", 6))
        stats = {int(action): ActionStat(mean, visits, 0) for action, (mean, visits) in values.items()}
        self.assertEqual(record, SearchRecord(canonical_payload(choice, stats, [0, 1], 6), None))
        self.loads.assert_not_called()
        self.assertEqual(self.value_fn.checked, [])

    def test_root_refusal_plays_the_policy_move(self):
        factory = self.vb.Factory([], [])
        factory.refuse = {1}
        env = Mock(public_search=Mock(side_effect=factory))
        observation = public(0, verbs=("end_turn", "use_potion"), potions=("fire_potion",))
        log = []
        result = entry._decision(env, observation, [0, 1], self.view, self.teacher(), random.Random(5), 9,
                                 search_log=log)
        self.assertEqual(result, ("a pre-rolled value has no consistent set", 0, None, None, 0, None, None))
        self.assertEqual(log, [])

    def test_play_fight_and_run_case_return_the_search_records(self):
        fight = Fight(legal=(0, 1), finish=2, start={"potions": ("fire_potion",)})
        fight.public_search = Mock(side_effect=lambda seed, **options: self.vb.Arena(
            lambda action, sample: self.vb.live(hp=50 + action)))
        log = []
        result, rows = entry.play_fight(fight, CASE, resource_view(fight.legal), TURN, self.teacher(),
                                        research_seed=11, search_log=log)
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(log), 2)
        self.assertEqual(set(rows[0]), {"case_id", "step", "action_prefix_length", "root", "values", "choice",
                                        "cpu_seconds", "research_seed", "branch_refusals", "simulations"})

        @contextmanager
        def fight_env(case, split):
            yield Fight(legal=(0, 1), finish=1), fakes.descriptor() | {"tensors": [
                {"key": "player", "columns": [{"field": field} for field in (*fakes.PLAYER, "turn")]},
                *fakes.descriptor()["tensors"][1:]]}

        played = []

        def play(*args, search_log=None, **kwargs):
            search_log.append("record")
            played.append(kwargs)
            return {"case_id": "fixture"}, []

        self.value_fn.load_timing = {"cpu_seconds": 1.5, "wall_seconds": 2.5}
        with patch.object(entry, "_fight_env", fight_env), patch.object(entry, "play_fight", play), \
                patch.dict(entry._WORKER_LOADS, clear=True):
            with self.assertRaisesRegex(RuntimeError, "initiali"):  # a case never loads the model lazily
                entry._run_case((CASE, "train", self.teacher(), 11, 1024, 500))
            entry.init_search_worker(self.teacher())
            self.assertEqual(entry._run_case((CASE, "train", self.teacher(), 11, 1024, 500)),
                             ({"case_id": "fixture"}, [], ["record"],
                              {"pid": os.getpid(), "cpu_seconds": 1.5, "wall_seconds": 2.5, "reused": False}))


class ValueFnLoadingTests(unittest.TestCase):
    """``load_value_fn``'s pins and ``ValueFn.check_arena`` (torch-free: the checkpoint player is a fake).

    The live contract is the pinned Gym's, whose compact mapping the student-eval template declares.
    """

    def setUp(self):
        from scripts.neural import full_run_entry as full

        self.identity, self.model_config = full.student_model()
        self.mapping = self.identity.accepted_raw_mode_mappings["standard-standalone"]
        self.descriptor = json.loads(COMPACT_FIXTURE.read_text())
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.contract = self.enterContext(patch.object(entry.search_view, "_native_contract",
                                                       return_value=PINNED_CONTRACT))
        self.enterContext(patch.object(entry, "_live_compact_descriptor", return_value=self.descriptor))
        self.player = SimpleNamespace(identity={"accepted_raw_mode_mappings": {"standard-standalone": self.mapping}},
                                      realised_v2_values=Mock(return_value=(0.25,)))
        self.make_player = self.enterContext(patch.object(entry, "_value_player", return_value=self.player))

    def student(self, *, fingerprint=S1_FINGERPRINT):
        """A finished distillation output shaped like S1's: no recorded descriptor, an older training Gym."""
        checkpoint = self.directory / "checkpoint-best"
        checkpoint.mkdir(exist_ok=True)
        (checkpoint / "model.pt").write_bytes(b"weights")
        (checkpoint / "metadata.json").write_bytes(b"{}")
        identity = {key: getattr(self.identity, key) for key in ("model_id", "features_id", "action_id",
                                                                    "objective_id")}
        summary = {
            "schema": "spire-learn-distill-train-summary-v1", "status": "complete",
            "identity": {**identity, "config_hashes": dict(self.identity.config_hashes)},
            "chosen": {"step": 300, "checkpoint": "/elsewhere/checkpoint-best", "tied_steps": []},
            "final": {"step": 400, "checkpoint": "/elsewhere/checkpoint-final"},
            "run_metadata": {"environment_revision": S1_TRAINING_REVISION, "standard_view_fingerprint": fingerprint},
            "provenance": {"descriptor": None},
        }
        data = json.dumps(summary).encode()
        (self.directory / "summary.json").write_bytes(data)
        from scripts.neural import distill_label_entry as label
        from tests.unit.test_epoch_import import pin_fixture_import

        pin_fixture_import(self, self.directory)  # in gym-1.2.9 only the pinned Ruling-1 import resolves
        data = (self.directory / "summary.json").read_bytes()
        return str(self.directory), label.checkpoint_sha256(checkpoint)["sha256"], entry.sha256(data).hexdigest()

    def test_s1_without_recorded_descriptor_accepted(self):
        student, checkpoint_sha, summary_sha = self.student()
        value_fn = entry.load_value_fn(student, checkpoint_sha, summary_sha)
        (checkpoint, schema, identity, model_config), _ = self.make_player.call_args
        self.assertEqual(checkpoint, str(self.directory / "checkpoint-best"))
        self.assertEqual(schema.schema_fingerprint, S1_FINGERPRINT)
        self.assertEqual((identity, model_config), (self.identity, self.model_config))
        self.assertEqual((value_fn.fingerprint, value_fn.mapping), (S1_FINGERPRINT, self.mapping))
        self.assertEqual(set(value_fn.load_timing), {"cpu_seconds", "wall_seconds"})
        self.assertEqual(value_fn.check_arena(self.descriptor).schema_fingerprint, S1_FINGERPRINT)

    def test_summary_sha_checked(self):
        student, checkpoint_sha, _ = self.student()
        with self.assertRaisesRegex(ValueError, "summary"):
            entry.load_value_fn(student, checkpoint_sha, "0" * 64)
        self.make_player.assert_not_called()
        with self.assertRaisesRegex(ValueError, "absolute"):
            entry.load_value_fn("relative/student", checkpoint_sha, "0" * 64)

    def test_checkpoint_digest_checked(self):
        student, checkpoint_sha, summary_sha = self.student()
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            entry.load_value_fn(student, "0" * 64, summary_sha)
        (self.directory / "checkpoint-best" / "model.pt").write_bytes(b"other weights")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            entry.load_value_fn(student, checkpoint_sha, summary_sha)
        self.make_player.assert_not_called()

    def test_descriptor_mismatch_refused(self):
        from spire_learn.neural.gym_contracts import GYM_V1_1_1_CONTRACT, GYM_V1_2_0_CONTRACT

        student, checkpoint_sha, summary_sha = self.student()
        value_fn = entry.load_value_fn(student, checkpoint_sha, summary_sha)
        schema = value_fn.schema
        tampered = {**self.descriptor, "capacities": {**self.descriptor["capacities"], "actions": 1}}
        cases = {
            "fingerprint": (dict(fingerprint="0" * 64), self.descriptor),
            "mapping": (dict(mapping=self.mapping.replace(f"+{PINNED_CONTRACT.rules_epoch}", "+gym-1.2.0")),
                        self.descriptor),
            "contract-epoch": (dict(contract=GYM_V1_2_0_CONTRACT), self.descriptor),
            "contract-gym-1.2.4": (dict(contract=GYM_V1_2_8), self.descriptor),
            "contract-no-compact": (dict(contract=GYM_V1_1_1_CONTRACT), self.descriptor),
            "unauthenticated": ({}, tampered),
        }
        for name, (change, descriptor) in cases.items():
            with self.subTest(mismatch=name):
                fields = {"schema": schema, "fingerprint": S1_FINGERPRINT, "mapping": self.mapping,
                          "contract": PINNED_CONTRACT, **change}
                with self.assertRaises(ValueError):
                    entry.ValueFn(self.player, **fields).check_arena(descriptor)
        # Loading refuses the same mismatches before any score: the student's view, mapping and the live contract.
        for name, setup in (("fingerprint", lambda: self.student(fingerprint="0" * 64)),
                            ("contract", lambda: self.contract.configure_mock(return_value=GYM_V1_2_0_CONTRACT))):
            with self.subTest(load=name):
                setup()
                student, checkpoint_sha, summary_sha = self.student(
                    fingerprint="0" * 64 if name == "fingerprint" else S1_FINGERPRINT)
                with self.assertRaises(ValueError):
                    entry.load_value_fn(student, checkpoint_sha, summary_sha)
        self.contract.configure_mock(return_value=PINNED_CONTRACT)
        self.player.identity["accepted_raw_mode_mappings"]["standard-standalone"] = "other"
        student, checkpoint_sha, summary_sha = self.student()
        with self.assertRaisesRegex(ValueError, "mapping"):
            entry.load_value_fn(student, checkpoint_sha, summary_sha)

    def test_raw_mode_mapping_must_be_a_non_empty_string(self):
        # A missing mapping (None) must not pass the arena check vacuously against a contract that has none either.
        student, checkpoint_sha, summary_sha = self.student()
        schema = entry.load_value_fn(student, checkpoint_sha, summary_sha).schema
        for mapping in (None, "", 7):
            with self.subTest(construct=mapping):
                with self.assertRaisesRegex(ValueError, "raw-mode mapping"):
                    entry.ValueFn(self.player, schema=schema, fingerprint=S1_FINGERPRINT, mapping=mapping,
                                  contract=PINNED_CONTRACT)
        for mapping in (None, ""):
            with self.subTest(load=mapping):
                mappings = self.player.identity["accepted_raw_mode_mappings"]
                mappings.pop("standard-standalone", None)
                if mapping is not None:
                    mappings["standard-standalone"] = mapping
                with self.assertRaisesRegex(ValueError, "raw-mode mapping"):
                    entry.load_value_fn(student, checkpoint_sha, summary_sha)

    def test_value_fn_encodes_public_frames_and_is_cached(self):
        student, checkpoint_sha, summary_sha = self.student()
        value_fn = entry.load_value_fn(student, checkpoint_sha, summary_sha)
        frame = SimpleNamespace(tensors={"id": BufferArray("int8", (1,), b"\x01")})
        snapshot = Mock(side_effect=lambda raw, schema: frame if raw["id"] == 1 else None)
        with patch("spire_learn.neural.snapshot.snapshot_common", snapshot):
            self.assertEqual(value_fn([{"id": 1}]), [0.25])
        self.player.realised_v2_values.assert_called_once_with([frame])
        self.assertEqual(snapshot.call_args.args[1], value_fn.schema)
        self.assertEqual(value_fn([]), [])
        with patch.dict(entry._VALUE_FNS, clear=True), \
                patch.object(entry, "load_value_fn", return_value=value_fn) as load:
            from tests.unit import test_search_value_blend as vb

            teacher = vb.config()
            self.assertIs(entry.value_fn_for(teacher), value_fn)
            self.assertIs(entry.value_fn_for(teacher), value_fn)
        load.assert_called_once_with(str((entry._ROOT / teacher.student).resolve()), teacher.checkpoint_sha256,
                                     teacher.training_summary_sha256)


# --- worker loading, the value-blend summary, the payload digest, exclusive output and memory evidence -------------

# The summary fields of the search teacher entry before the value-blend probe (Task 2 adds fields, never changes these).
ENTRY_SUMMARY_KEYS = {"schema", "cases", "wins", "outcomes", "roots", "branch_refusals", "searched_decisions",
                      "cpu_seconds_per_searched_decision", "fight_cpu_seconds", "fight_run_wall_seconds",
                      "provenance",
                      # Gym v1.2.9 re-pin, Task 4 (Ruling 2): every summary tallies its censors.
                      "censored_by_reason", "censored_by_detail",
                      # Task 5: branch-refused roots, apart from the Gym's refusal classes.
                      "branch_censor_refusals"}
# The decision descriptor with the public turn column (``_run_case`` reads it).
TURN_DESCRIPTOR = {**fakes.descriptor(), "tensors": [
    {"key": "player", "columns": [{"field": field} for field in (*fakes.PLAYER, "turn")]},
    *fakes.descriptor()["tensors"][1:]]}
_WORKER_STATE: dict = {}
LIVE_V1_2_8 = GYM_V1_2_8.source_revision  # native v2 play-outs need its tiered rule


def fake_init(teacher):
    """Stands in for ``init_search_worker`` (spawned workers import this module to run it)."""
    _WORKER_STATE["initialised"] = [os.getpid(), teacher.lam]


def initialised_job(job):
    """``_run_case``'s shape: whether this process's initializer ran before the case."""
    return {"case_id": f"fixture-{job}", "pid": os.getpid(), "initialised": _WORKER_STATE.get("initialised")}, [], [], \
        None


def fake_cgroup(root, *, oom_kill=2, peak=123456):
    """A ``/proc/self/cgroup`` and cgroup v2 tree under ``root``; returns the patches that point the collector there."""
    from spire_learn.neural import run_evidence

    (root / "proc").mkdir(parents=True, exist_ok=True)
    (root / "proc" / "cgroup").write_text("0::/runner.scope\n")
    group = root / "cgroup" / "runner.scope"
    group.mkdir(parents=True, exist_ok=True)
    (group / "memory.events").write_text(f"low 0\nhigh 0\nmax 4\noom 3\noom_kill {oom_kill}\noom_group_kill 0\n")
    (group / "memory.peak").write_text(f"{peak}\n")
    return (patch.object(run_evidence, "PROC_CGROUP", root / "proc" / "cgroup"),
            patch.object(run_evidence, "CGROUP_ROOT", root / "cgroup"))


class EntryEvidenceTests(unittest.TestCase):
    def setUp(self):
        from tests.unit import test_search_value_blend as vb

        self.vb = vb
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def telemetry(self, step):
        from spire_learn.neural.search_value_blend import ValueTelemetry

        return ValueTelemetry(created=64, scored_by_net=60 - step, terminal=3 + step, approximated=5, value_refused=1,
                              playout_simulations=0, value_rows=64, gap_sums=(0.25, 0.0, 0.0, 0.0),
                              gap_counts=(1, 0, 0, 0))

    def test_worker_initializer_runs_before_any_case(self):
        teacher = self.vb.config()
        with patch.object(entry, "init_search_worker", fake_init), patch.object(entry, "_run_case", initialised_job):
            spawned = list(entry._results(range(4), 2, teacher=teacher))
            _WORKER_STATE.clear()
            serial = list(entry._results(range(2), 1, teacher=teacher))
            _WORKER_STATE.clear()
            plain = list(entry._results(range(1), 1))
        for fight, *_ in spawned:
            self.assertNotEqual(fight["pid"], os.getpid())
            self.assertEqual(fight["initialised"], [fight["pid"], 1.0])
        self.assertEqual([fight["initialised"] for fight, *_ in serial], [[os.getpid(), 1.0]] * 2)
        self.assertIsNone(plain[0][0]["initialised"])  # callers without a teacher keep today's path

    def test_init_search_worker_loads_eagerly_once(self):
        import dataclasses

        loaded = SimpleNamespace(load_timing={"cpu_seconds": 1.5, "wall_seconds": 2.5})
        loads = Mock(return_value=loaded)
        teacher = self.vb.config()
        with patch.object(entry, "value_fn_for", loads), patch.dict(entry._WORKER_LOADS, clear=True):
            entry.init_search_worker(teacher)
            loads.assert_called_once_with(teacher)
            expected = {"pid": os.getpid(), "cpu_seconds": 1.5, "wall_seconds": 2.5, "reused": False}
            self.assertEqual(entry.worker_model_load(teacher), expected)
            self.assertEqual(entry.worker_model_load(dataclasses.replace(teacher, lam=0.5, samples=3)), expected)
            # λ = 0, one-move and tree teachers load nothing and report no load.
            tree = entry._teacher(PROBE_FILE, "tree-10x-v2", None)[0]
            for other in (self.vb.config(lam=0.0, samples=4), CURRENT_V2, tree):
                entry.init_search_worker(other)
                self.assertIsNone(entry.worker_model_load(other))
            loads.assert_called_once()
            # A failed load is raised by the worker's case with its own message (not a broken pool).
            other = dataclasses.replace(teacher, student="artifacts/other")
            loads.side_effect = ValueError("the student checkpoint differs from its pinned sha256")
            entry.init_search_worker(other)
            with self.assertRaisesRegex(ValueError, "pinned sha256"):
                entry.worker_model_load(other)
            # An already loaded model is reported as reused.
            loads.side_effect = None
            with patch.dict(entry._VALUE_FNS, {entry._value_fn_key(teacher): loaded}):
                entry.init_search_worker(teacher)
            self.assertTrue(entry.worker_model_load(teacher)["reused"])

    def test_value_blend_summary_fields(self):
        from spire_learn.neural.run_cases import S1_CHECKPOINT_SHA256
        from spire_learn.neural.search_value_blend import SearchRecord, ValueTelemetry, search_payload_sha256

        cases = [{**CASE, "case_id": f"fixture-{index}"} for index in range(3)]
        searched = {"root": "searched", "cpu_seconds": 0.5, "branch_refusals": 1}
        single = {"root": "single_legal", "cpu_seconds": None, "branch_refusals": 0}
        records = [[SearchRecord(f"payload-{case}-{step}".encode(), self.telemetry(step)) for step in range(2)]
                   for case in range(3)]
        loads = [{"pid": 11, "cpu_seconds": 4.0, "wall_seconds": 5.0, "reused": False},
                 {"pid": 12, "cpu_seconds": 6.0, "wall_seconds": 7.0, "reused": False}]
        results = [({"case_id": case["case_id"], "outcome": "victory", "cpu_seconds": 3.0},
                    [searched, single, searched], records[index], dict(loads[index % 2]))
                   for index, case in enumerate(cases)]
        calls = []
        summary, jobs = run_entry(self.directory, VALUE_FILE, "value-s1-l100", allow_uncalibrated=True,
                                  results=results, cases=cases, parallel=2, calls=calls, revision=LIVE_V1_2_8)
        teacher = entry._teacher(VALUE_FILE, "value-s1-l100", None)[0]
        self.assertEqual(calls[0].kwargs, {"teacher": teacher})  # the workers load this teacher's model eagerly
        self.assertEqual([job[2] for job in jobs], [teacher] * 3)
        total = sum((record.telemetry for case in records for record in case), ValueTelemetry())
        self.assertEqual(summary["value_blend"], {
            "student": S1_DIR, "checkpoint_sha256": S1_CHECKPOINT_SHA256, "training_summary_sha256": S1_SUMMARY_SHA,
            "lambda": 1.0, "samples": 0, "value_samples": 32, "telemetry": total.as_dict(),
            "searched_decisions": 6, "search_cpu_seconds_per_searched_decision": 0.5,
            "model_loads": [{"cpu_seconds": 4.0, "wall_seconds": 5.0, "reused": False},
                            {"cpu_seconds": 6.0, "wall_seconds": 7.0, "reused": False}],
            "workers": 2})
        self.assertEqual(summary["cpu_seconds_per_searched_decision"], 0.5)
        self.assertEqual(summary["search_payload_sha256"],
                         search_payload_sha256(record for case in records for record in case))
        self.assertEqual(set(summary), ENTRY_SUMMARY_KEYS | {"search_payload_sha256", "memory_evidence",
                                                             "value_blend"})
        # A λ = 0 twin loads nothing: no telemetry and no model loads.
        twin = {**json.loads(VALUE_FILE.read_text())["teachers"]["value-s1-l050"], "lambda": 0.0}
        configs = v2_teachers(self.directory, twin=twin)
        summary, _ = run_entry(self.directory, configs, "twin", allow_uncalibrated=True, revision=LIVE_V1_2_8,
                               results=[({"case_id": CASE["case_id"], "outcome": "victory", "cpu_seconds": 3.0},
                                         [searched], [SearchRecord(b"one-move", None)], None)])
        self.assertEqual((summary["value_blend"]["telemetry"], summary["value_blend"]["model_loads"]), (None, []))

    def test_payload_digest_present_and_additive(self):
        from spire_learn.neural.search_value_blend import SearchRecord

        summary, _ = run_entry(self.directory, TEACHERS, "current")
        self.assertEqual(set(summary), ENTRY_SUMMARY_KEYS | {"search_payload_sha256", "memory_evidence"})
        self.assertEqual(summary["search_payload_sha256"], entry.sha256(b"").hexdigest())
        cases = [{**CASE, "case_id": f"fixture-{index}"} for index in range(2)]
        row = {"root": "searched", "cpu_seconds": 0.5, "branch_refusals": 0}
        results = [({"case_id": case["case_id"], "outcome": "victory", "cpu_seconds": 1.0}, [row] * len(payloads),
                    [SearchRecord(payload, None) for payload in payloads], None)
                   for case, payloads in zip(cases, ([b"a", b"b"], [b"c"]))]
        summary, _ = run_entry(self.directory, PROBE_FILE, "onemove-10x-v2", allow_uncalibrated=True,
                               results=results, cases=cases, revision=LIVE_V1_2_8)
        # Every searched decision's payload, in case then decision order, newline-terminated.
        self.assertEqual(summary["search_payload_sha256"], entry.sha256(b"a\nb\nc\n").hexdigest())
        self.assertNotIn("value_blend", summary)
        self.assertEqual(summary["provenance"]["config_sha256"], ONEMOVE_10X_SHA)

    def test_panel_rows_carry_case_id(self):
        """``play_fight`` writes each boss-panel case's id on its fight row and every decision row."""
        from spire_learn.neural.search_value_blend import SearchRecord

        cases = [{"case_id": f"boss-case-{index}", "entry": {"id": f"entry-{index}"}, "environment_seed": 40 + index}
                 for index in range(2)]
        panel = {"manifest": {"cases": cases}, "panel_identity": "boss", "panel_sha256": "p", "manifest_sha256": "m"}

        @contextmanager
        def fight_env(case, split):
            self.assertEqual(split, "selection")
            yield Fight(legal=(0, 1), finish=2), TURN_DESCRIPTOR

        def decision(env, observation, legal, view, teacher, rng, seed, *, search_log=None):
            search_log.append(SearchRecord(str(seed).encode(), None))
            return entry.DecisionResult("searched", 1, {"0": [0.0, 32], "1": [0.5, 32]}, 0.25, 0, 64)

        recipe = Mock(spec=entry.StandardRecipe, gym_revision=GYM_V1_2_4_CONTRACT.source_revision,
                      table_sha256="table", character="ironclad", ascension=20)
        gym = SimpleNamespace(_native=SimpleNamespace(
            build_info=lambda: {"revision": GYM_V1_2_4_CONTRACT.source_revision}))
        recipe_path = self.directory / "recipe.json"
        recipe_path.write_text("{}")
        args = SimpleNamespace(teachers=V2_FILE, teacher="current-v2", panel="boss", recipe=recipe_path,
                               train_sample=None, seed=7, limit=None, max_steps=1024, max_turn_actions=500,
                               parallel=1, allow_uncalibrated=True)
        output = self.directory / "boss"
        with (patch.dict(sys.modules, {"spire_lab": gym}),
              patch.object(entry, "load_recipe", return_value=recipe),
              patch.object(entry, "build_panel", return_value=panel) as build,
              patch.object(entry, "preflight", return_value={"profile_id": "p", "schema_id": "s", "fingerprint": "f"}),
              patch.object(entry, "require_tiered_playouts"),
              patch.object(entry, "_fight_env", fight_env), patch.object(entry, "_decision", decision)):
            summary = entry._run(args, output)
        self.assertEqual(build.call_args.kwargs, {"kind": "boss"})
        fights = read_rows(output / "fights.jsonl")
        decisions = read_rows(output / "decisions.jsonl")
        self.assertEqual([fight["case_id"] for fight in fights], ["boss-case-0", "boss-case-1"])
        self.assertEqual([row["case_id"] for row in decisions], ["boss-case-0"] * 2 + ["boss-case-1"] * 2)
        self.assertEqual((summary["provenance"]["panel"], summary["cases"]), ("boss", 2))
        self.assertEqual(summary["search_payload_sha256"], entry.sha256(
            b"".join(str(row["research_seed"]).encode() + b"\n" for row in decisions)).hexdigest())

    def test_memory_evidence_and_resource_failure(self):
        from concurrent.futures.process import BrokenProcessPool

        from spire_learn.neural import run_evidence

        for item in fake_cgroup(self.directory):
            self.enterContext(item)
        snapshot = {"cgroup": "/runner.scope", "memory_peak_bytes": 123456, "oom_kill_increase": 0}
        self.assertEqual(run_evidence.MemoryEvidence.start().snapshot(), snapshot)
        # Summaries carry the entry's snapshot.
        summary, _ = run_entry(self.directory, TEACHERS, "current")
        self.assertEqual(summary["memory_evidence"], snapshot)

        # A broken worker pool propagates out of _run with no summary written.
        def broken():
            raise BrokenProcessPool("A process in the process pool was terminated abruptly")
            yield  # pragma: no cover

        with self.assertRaises(BrokenProcessPool):
            run_entry(self.directory, PROBE_FILE, "onemove-10x-v2", allow_uncalibrated=True, results=broken(),
                      revision=LIVE_V1_2_8)
        self.assertFalse((self.directory / "output-onemove-10x-v2" / "summary.json").exists())

        # main writes resource-failure.json (the evidence and the exception) and exits non-zero.
        root = self.directory / "learner"
        (root / "artifacts").mkdir(parents=True)
        output = root / "artifacts" / "run"
        seen = []

        def run(args, out, *, memory):
            seen.append(memory)
            out.mkdir()
            raise BrokenProcessPool("A process in the process pool was terminated abruptly")

        argv = ["--recipe", "recipe.json", "--train-sample", "1", "--teacher", "current", "--teachers",
                str(TEACHERS), "--seed", "1", "--output", str(output)]
        with (patch.object(entry, "_ROOT", root), patch.object(entry, "_run", run),
              patch.dict(os.environ, {"SPIRE_LEARN_RUNNER_OUTPUT": ""}), patch("sys.stderr", io.StringIO()) as err):
            self.assertNotEqual(entry.main(argv), 0)
        self.assertIsInstance(seen[0], run_evidence.MemoryEvidence)
        self.assertEqual(json.loads((output / "resource-failure.json").read_text()), {
            **snapshot, "error_type": "concurrent.futures.process.BrokenProcessPool",
            "error": "A process in the process pool was terminated abruptly"})
        self.assertIn("resource-failure.json", err.getvalue())
        self.assertFalse((output / "summary.json").exists())

    def test_research_seed_functions(self):
        """The per-case and per-decision research seeds, pinned (``RESEARCH_SEED_RULE``)."""
        self.assertEqual(entry.RESEARCH_SEED_RULE, "((seed + case_index) * max_steps + step) modulo 2**64")
        self.assertEqual([entry.case_research_seed(7, index) for index in range(3)], [7, 8, 9])
        self.assertEqual(entry.case_research_seed(2**64 - 1, 2), 1)
        self.assertEqual(entry.decision_research_seed(5, 3, 1024), 5123)
        self.assertEqual(entry.decision_research_seed(2**63, 1, 1024), 1)
        self.assertEqual(entry.decision_research_seed(2026120203, 0, 500), 2026120203 * 500)
        # The entry uses them: jobs carry case seeds, play_fight's rows decision seeds.
        cases = [{**CASE, "case_id": f"fixture-{index}"} for index in range(2)]
        results = [({"case_id": case["case_id"], "outcome": "victory", "cpu_seconds": 0.0}, [], [], None)
                   for case in cases]
        summary, jobs = run_entry(self.directory, TEACHERS, "current", results=results, cases=cases)
        self.assertEqual([job[3] for job in jobs], [entry.case_research_seed(1, index) for index in range(2)])
        self.assertEqual(summary["provenance"]["research_seed_rule"], entry.RESEARCH_SEED_RULE)
        fight = Fight(legal=(0,), finish=3)
        with patch.object(entry.search_view, "_native_errors", return_value=(Unsupported, StateError, Fault)):
            _, rows = entry.play_fight(fight, CASE, resource_view(), TURN, CURRENT, research_seed=11, max_steps=64)
        self.assertEqual([row["research_seed"] for row in rows],
                         [entry.decision_research_seed(11, step, 64) for step in range(3)])

    def test_exclusive_run_requires_its_launch_record(self):
        """With ``--exclusive-output`` set, ``_run`` writes only into the directory the flag made, launch.json and
        all; it never creates or reuses another."""
        output = self.directory / "output-current"
        with self.assertRaisesRegex(FileNotFoundError, "launch.json"):
            run_entry(self.directory, TEACHERS, "current", exclusive=True)
        self.assertFalse(output.exists())
        output.mkdir()
        with self.assertRaisesRegex(FileNotFoundError, "launch.json"):
            run_entry(self.directory, TEACHERS, "current", exclusive=True)
        (output / "launch.json").write_text("{}")
        summary, _ = run_entry(self.directory, TEACHERS, "current", exclusive=True)
        self.assertEqual(json.loads((output / "summary.json").read_text()), summary)

    def test_exclusive_output(self):
        root = self.directory / "learner"
        (root / "artifacts").mkdir(parents=True)
        output = root / "artifacts" / "run"
        seen = []

        def run(args, out, *, memory):
            seen.append(sorted(path.name for path in out.iterdir()) if out.exists() else None)
            return {"result": "complete"}

        argv = ["--recipe", "recipe.json", "--train-sample", "1", "--teacher", "current", "--teachers",
                str(TEACHERS), "--seed", "1", "--output", str(output)]
        with (patch.object(entry, "_ROOT", root), patch.object(entry, "_run", run),
              patch.dict(os.environ, {"SPIRE_LEARN_RUNNER_OUTPUT": ""}), patch("sys.stdout", io.StringIO())):
            # Without the flag nothing changes: the entry itself creates no directory and no launch record.
            self.assertEqual(entry.main(argv), 0)
            self.assertEqual(seen, [None])
            before = time.time_ns()
            self.assertEqual(entry.main([*argv, "--exclusive-output"]), 0)
            self.assertEqual(seen[1], ["launch.json"])  # written before any result
            launch = json.loads((output / "launch.json").read_text())
            self.assertEqual(launch, {"entry": "scripts/neural/search_teacher_entry.py",
                                      "argv": [*argv, "--exclusive-output"], "inode": output.stat().st_ino,
                                      "start_time_ns": launch["start_time_ns"]})
            self.assertIs(type(launch["start_time_ns"]), int)
            self.assertGreaterEqual(launch["start_time_ns"], before)
            # An existing directory is refused, and so is a missing parent.
            for target in (output, root / "artifacts" / "missing" / "run"):
                with self.subTest(target=target), self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()):
                    entry.main([*argv[:-1], str(target), "--exclusive-output"])
            self.assertEqual(json.loads((output / "launch.json").read_text()), launch)
            self.assertFalse((root / "artifacts" / "missing").exists())
            self.assertEqual(len(seen), 2)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
