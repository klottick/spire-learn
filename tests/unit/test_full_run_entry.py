"""The full-run harness's stdlib parts: the run panel, the priority list pin, Ruling J and counted fallbacks."""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from scripts.neural import full_run_entry as full
from spire_learn.neural import checkpoint_digest
from spire_learn.neural import epoch_import as ei
from spire_learn.neural import search_view
from spire_learn.neural.checkpoint_digest import checkpoint_sha256
from spire_learn.neural.config import model_config_hash
from spire_learn.neural.cases import environment_seed_for
from spire_learn.neural.gym_contracts import EpochMismatchError
from spire_learn.neural.noncombat_heuristic import CardPriority, Choice, NoncombatHeuristic, RoomFlags
from spire_learn.neural.standard_stream import PANEL_SEED_OFFSET
from tests.unit.test_epoch_import import pin_fixture_import
from tests.unit.test_noncombat_heuristic import DESCRIPTOR, VOCAB, Boundary
from tests.unit.test_student_eval import NativeWorld, open_spy, reader_spy

ROOT = Path(__file__).resolve().parents[2]


class RunPanelTests(unittest.TestCase):
    def test_run_panel_seeds_stable(self):
        seeds = full.panel_seeds()
        self.assertEqual(len(seeds), full.RUN_PANEL_SIZE)
        self.assertEqual((full.RUN_PANEL_SIZE, full.RUN_PANEL_SEED_OFFSET), (64, 2 ** 34))
        self.assertEqual((full.TURN_CAP, full.FIGHT_CAP, full.RUN_CAP), (500, 1024, 10_000))
        self.assertEqual(seeds[0], 2 ** 40 + 2 ** 34)
        self.assertEqual(seeds, [environment_seed_for("selection", replica=0, ordinal=2 ** 34 + index)
                                 for index in range(64)])
        self.assertEqual(full.panel_identity(), "098eb73c9968a36db773b76e88027ba2400c446b94c32bf0ea9e92fda35a2b58")
        self.assertEqual(full.run_id(3), "run-03")

    def test_run_panel_seeds_disjoint_from_panel_ordinals(self):
        ordinals = [full.run_ordinal(index) for index in range(full.RUN_PANEL_SIZE)]
        smoke = [full.run_ordinal(index, smoke=True) for index in range(full.CHUNK_RUNS)]
        # Shard ordinals (index * 256 + local) stay below 2**32, the M10 panel sits at 2**32 + n and the
        # combat panels at 2**33 + n, each with far fewer than 2**32 cases.
        self.assertGreaterEqual(min(ordinals), 2 ** 33 + 2 ** 32)
        self.assertEqual(PANEL_SEED_OFFSET, 2 ** 33)
        self.assertGreater(min(ordinals), PANEL_SEED_OFFSET + 2 ** 32)
        self.assertFalse(set(ordinals) & set(smoke))
        seeds = full.panel_seeds() + [full.run_seed(index, smoke=True) for index in range(full.CHUNK_RUNS)]
        self.assertEqual(len(set(seeds)), len(seeds))
        selection_start, final_start = 2 ** 40, 2 ** 48
        self.assertTrue(all(selection_start <= seed < final_start for seed in seeds))
        combat_panel = {environment_seed_for("selection", replica=0, ordinal=PANEL_SEED_OFFSET + n) for n in range(4096)}
        m10_panel = {environment_seed_for("selection", replica=0, ordinal=2 ** 32 + n) for n in range(4096)}
        self.assertFalse(set(seeds) & (combat_panel | m10_panel))


class PriorityTests(unittest.TestCase):
    def test_priority_list_sha256_pinned(self):
        path = ROOT / full.PRIORITY_PATH
        # The pre-registered list for gate R1: the file never changes once committed, and the entry pins it.
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), full.PRIORITY_SHA256)
        self.assertEqual(CardPriority.load(path).sha256, full.PRIORITY_SHA256)


class FakeUnsupported(Exception):
    pass


class FakeState(Exception):
    pass


class FakeFault(Exception):
    pass


class FakeRun:
    def __init__(self, error):
        self.error = error

    def public_search(self, research_seed, **options):
        raise self.error


class RulingJTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(search_view, "_native_errors", return_value=(FakeUnsupported, FakeState, FakeFault))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_documented_root_refusal_stays_a_refusal(self):
        refusal = "hidden intents are not modelled"
        self.assertIn(refusal, search_view.ROOT_REFUSAL_CLASSES)
        with self.assertRaises(FakeUnsupported):
            full.RunSearchRoot(FakeRun(FakeUnsupported(refusal))).public_search(1)

    def test_state_error_and_unknown_refusal_are_faults(self):
        for error in (FakeState("the Run session is terminal"), FakeUnsupported("a brand new refusal class")):
            with self.subTest(error=type(error).__name__), self.assertRaises(full.RunFault):
                full.RunSearchRoot(FakeRun(error)).public_search(1)

    def test_decision_plays_the_fallback_only_on_a_documented_refusal(self):
        """``_decision`` through the Run root: a documented refusal plays ``playout_choice``; a state error raises."""
        from scripts.neural import search_teacher_entry as entry

        class View:
            def playout_choice(self, observation, rng, policy):
                return 7

        teacher = {"samples": 32, "playout_steps": 80, "playout_policy": "no-potions-v2"}
        refused = entry._decision(full.RunSearchRoot(FakeRun(FakeUnsupported("the combat has ended"))),
                                  None, [3, 7], View(), teacher, None, 1)
        self.assertEqual(refused[:2], ("the combat has ended", 7))
        with self.assertRaises(full.RunFault):
            entry._decision(full.RunSearchRoot(FakeRun(FakeState("stale token"))), None, [3, 7], View(), teacher,
                            None, 1)


class FallbackCountTests(unittest.TestCase):
    def test_fallback_counted_not_silent(self):
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
        rules, fallbacks, flags = Counter(), Counter(), RoomFlags()
        boundary = Boundary("act2_ready")
        boundary.choose("joust_owner")
        boundary.choose("joust_murderer")
        action = full.noncombat_move(heuristic, boundary.obs, boundary.legal, flags, rules, fallbacks)
        self.assertEqual(action, 0)
        self.assertEqual(fallbacks, Counter({"fallback:act2_ready": 1}))
        self.assertEqual(rules, Counter({"fallback:act2_ready": 1}))
        boundary = Boundary("rewards")
        gold = boundary.choose("gold", amount=10)
        self.assertEqual(full.noncombat_move(heuristic, boundary.obs, boundary.legal, flags, rules, fallbacks), gold)
        self.assertEqual(sum(fallbacks.values()), 1)
        self.assertEqual(rules["rewards:gold"], 1)
        # The run rows' fallback counts reach the summary's aggregates.
        run = {"floors_reached": 7, "victory": False, "terminal_reason": "death", "death": {"act": 1, "floor": 7},
               "censored": False, "censor_reason": None, "decisions": 9, "combat_decisions": 5, "fights": 1,
               "refused_roots": 0, "branch_refusals": 0, "fallback_total": 1, "potions_used": 0,
               "refusal_classes": {}, "fallbacks": dict(fallbacks)}
        aggregate = full._aggregate([run])
        self.assertEqual(aggregate["totals"]["fallbacks"], 1)
        self.assertEqual(aggregate["fallback_rules"], {"fallback:act2_ready": 1})


def _lifecycle(*, active, visit=None, entered, settled, last_exit=None):
    return {"combat_view_id": "spire-gym-standard-combat-view-v1", "active": active,
            "routing": "combat" if active else "noncombat", "selection_owner": None,
            "active_visit": visit, "combats_entered": entered, "combats_settled": settled,
            "last_exit": last_exit, "phase": "decision" if active else None, "selection_resume_phase": None}


def _exit(visit, hp):
    return {"visit": visit, "encounter": "cultist", "outcome": "victory", "hp_after_cleanup": hp,
            "hp_before_healing": hp}


def _combat_frame(hp, max_hp, potions=(), turn=1):
    """A minimal fake compact combat frame: legal actions 0 and 1, player HP, max HP and turn, potion kinds."""
    player, known = [0] * 13, [0] * 13
    for column, value in ((0, hp), (1, max_hp), (6, turn)):
        player[column], known[column] = value, 1
    return {"action_mask": [1, 1, 0], "player": player, "player_known": known, "potions": list(potions),
            "actions": [[8], [10], [0]]}


class FakeView:
    verb, use_potion, discard = 0, 6, 7

    def legal(self, observation):
        return [i for i, flag in enumerate(observation["action_mask"]) if flag]

    def player_hp_now(self, observation):
        return observation["player"][0]

    def player_max_hp(self, observation):
        return observation["player"][1]

    def potion_kinds(self, observation):
        return tuple(sorted(observation["potions"]))

    def potion_price_table(self, rule):
        return {1: 12.0, 2: 12.0}


class FakeBridge:
    def arrays(self, dense):
        return dense

    def __call__(self, dense):
        return dense, None


class FakePlayer:
    def act(self, frame, legal):
        return legal[0]


class ScriptedRun:
    """A fake Run: (Run observation, combat view, step outcome) per boundary, played in order."""

    def __init__(self, boundaries, terminal):
        self.boundaries, self.terminal, self.at = boundaries, terminal, 0
        self.actions = []

    def observation_spec(self):
        return DESCRIPTOR

    def reset(self, seed):
        self.at = 0
        return self.boundaries[0][0], {"creation": {"neow": "full", "seen_bosses": [[1, 2, 3]] * 3}}

    def combat_view(self):
        return self.boundaries[self.at][1]

    def step(self, action):
        self.actions.append(action)
        self.at += 1
        if self.at == len(self.boundaries):
            self.at -= 1
            return self.terminal[0], 0.0, True, False, {"terminal_reason": self.terminal[1], "reward_events": []}
        return self.boundaries[self.at][0], 0.0, False, False, {"reward_events": []}


class FightEndStateTests(unittest.TestCase):
    def test_combat_followed_directly_by_combat_keeps_its_own_end_state(self):
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))

        def combat_obs(floor):
            boundary = Boundary("combat", floor=floor)
            for index in (0, 1):
                boundary.obs["action_mask"][index] = 1
            return boundary.obs

        rewards = Boundary("rewards", floor=2)
        rewards.choose("proceed")
        boundaries = [
            (combat_obs(1), {"obs": _combat_frame(50, 80, [1]), "info": _lifecycle(active=True, visit=0, entered=1,
                                                                                 settled=0)}),
            # The next combat's first boundary, straight after the first fight settled (no room between).
            (combat_obs(1), {"obs": _combat_frame(48, 80, []),
                             "info": _lifecycle(active=True, visit=1, entered=2, settled=1, last_exit=_exit(0, 47))}),
            (rewards.obs, {"obs": _combat_frame(40, 82, []),
                           "info": _lifecycle(active=False, entered=2, settled=2, last_exit=_exit(1, 40))}),
        ]
        run = ScriptedRun(boundaries, (Boundary("map", floor=2).obs, "death"))
        context = full.PlayContext(player_kind="checkpoint", teacher=None, checkpoint="fake", mapping=None,
                                   priority_path=str(ROOT / full.PRIORITY_PATH), gym_revision="fake")
        job = full.RunJob(index=0, seed=1, run_id="run-00", research_seed=1)
        with patch.object(full, "_resources", return_value=(FakeBridge(), FakeView(), heuristic, FakePlayer(), 6)):
            result = full.play_run(run, job, context)
        first, second = result["fights"]
        self.assertEqual((first["outcome"], first["hp_after_cleanup"], first["end_state"]), ("victory", 47, "unavailable"))
        self.assertEqual((first["max_hp_end"], first["potions_end"], first["potion_hp_spent"]), (None, None, None))
        self.assertEqual((first["hp_start"], first["max_hp_start"], first["potions_start"]), (50, 80, 1))
        self.assertEqual((second["hp_after_cleanup"], second["end_state"]), (40, "settled"))
        self.assertEqual((second["max_hp_end"], second["potions_end"], second["potion_hp_spent"]), (82, 0, 0.0))
        self.assertEqual(result["run"]["fights"], 2)
        self.assertEqual(result["run"]["roots"], {"policy": 2})
        self.assertEqual(result["run"]["terminal_reason"], "death")
        self.assertEqual(run.actions[:2], [0, 0])


class DecisionCapTests(unittest.TestCase):
    """The private test-only cap (Ruling T3): a capped run is censored as run_cap, never a death or victory."""

    def _play(self, cap):
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
        rewards = Boundary("rewards", floor=2)
        rewards.choose("proceed")
        boundary = (rewards.obs, {"obs": _combat_frame(40, 82, []),
                                  "info": _lifecycle(active=False, entered=0, settled=0)})
        run = ScriptedRun([boundary, boundary, boundary], (Boundary("map", floor=2).obs, "death"))
        context = full.PlayContext(player_kind="checkpoint", teacher=None, checkpoint="fake", mapping=None,
                                   priority_path=str(ROOT / full.PRIORITY_PATH), gym_revision="fake")
        job = full.RunJob(index=0, seed=1, run_id="run-00", research_seed=1)
        with patch.object(full, "_resources", return_value=(FakeBridge(), FakeView(), heuristic, FakePlayer(), 6)), \
                patch.object(full, "_TEST_DECISION_CAP", cap):
            return full.play_run(run, job, context)["run"]

    def test_default_is_unchanged(self):
        self.assertIsNone(full._TEST_DECISION_CAP)
        row = self._play(None)
        self.assertEqual((row["terminal_reason"], row["censored"], row["decisions"]), ("death", False, 3))

    def test_cap_with_parallel_workers_is_an_error(self):
        args = argparse.Namespace(parallel=2)
        with patch.object(full, "_TEST_DECISION_CAP", 5):
            with self.assertRaisesRegex(ValueError, "--parallel 1"):
                full.run_chunk(args, Path("unused"))

    def test_cap_censors_as_run_cap(self):
        row = self._play(2)
        self.assertEqual((row["terminal_reason"], row["censored"], row["censor_reason"], row["decisions"]),
                         (None, True, "run_cap", 2))
        self.assertIsNone(row["death"])
        self.assertFalse(row["heart_victory"])
        self.assertEqual(set(row), set(self._play(None)))


class CommandLineTests(unittest.TestCase):
    TEACHER = ("--combat-player", "teacher:current-v2", "--teachers",
               "configs/neural/search-teacher-gym-1.2.4/teachers-v2.json", "--seed", "1")

    def setUp(self):
        # A temporary output root, never the repository's artifacts tree.
        temp = tempfile.TemporaryDirectory(prefix="full-run-root-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for target, value in ((full, "OUTPUT_ROOT"), ):
            patcher = patch.object(target, value, self.root)
            patcher.start()
            self.addCleanup(patcher.stop)
        # Anything past argument checks would load the teacher or the Gym: fail loudly if reached.
        for name in ("run_chunk", "_check_gym"):
            patcher = patch.object(full, name, side_effect=AssertionError(f"{name} reached"))
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(full.entry, "_teacher", side_effect=AssertionError("teacher loaded"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _main(self, *argv):
        with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            full.main(list(argv))
        return stderr.getvalue()

    def test_output_root_and_fresh_directory(self):
        self.assertIn("must resolve under", self._main(*self.TEACHER, "--runs", "0:2", "--output",
                                                       str(self.root.parent / "elsewhere")))
        existing = self.root / "existing"
        existing.mkdir()
        self.assertIn("already exists", self._main(*self.TEACHER, "--runs", "0:2", "--output", str(existing)))
        (self.root / "link").symlink_to(existing)
        self.assertIn("already exists", self._main(*self.TEACHER, "--runs", "0:2", "--output", str(self.root / "link")))
        self.assertIn("COUNT", self._main(*self.TEACHER, "--runs", "0:9", "--output", str(self.root / "x")))
        self.assertIn("teacher:<name> or checkpoint:<path>",
                      self._main("--combat-player", "random", "--runs", "0:1", "--seed", "1", "--output", "x"))

    def test_policy_scope_parses_into_the_stage2_spec(self):
        """``--policy-scope`` (default production) is the native-registry scope the stage2: policy must carry; it rides
        on the non-combat spec into the chunk check and every worker (RUN-SEARCH M1, preflight C13)."""
        seen = []

        def capture(args, output):
            seen.append(args.noncombat_player)
            raise AssertionError("run_chunk reached")

        stage2 = f"stage2:/abs/policy,sha={'a' * 64},sample=on"
        common = ("--combat-player", "student:/abs/train", "--runs", "0:1", "--seed", "1", "--panel", "smoke",
                  "--noncombat-player", stage2)
        with patch.object(full, "run_chunk", side_effect=capture):
            for scope in (None, "smoke", "qualification", "production"):
                argv = [*common, "--output", str(self.root / f"out-{scope}"),
                        *(("--policy-scope", scope) if scope else ())]
                with self.subTest(scope=scope), self.assertRaisesRegex(AssertionError, "run_chunk reached"):
                    full.main(argv)
        self.assertEqual([spec.scope for spec in seen], ["production", "smoke", "qualification", "production"])
        self.assertEqual({(spec.kind, spec.sample) for spec in seen}, {("stage2", True)})
        self.assertIn("invalid choice", self._main(*common, "--policy-scope", "staging", "--output",
                                                   str(self.root / "bad")))
        self.assertIn("--policy-scope applies only to a stage2", self._main(
            *self.TEACHER, "--runs", "0:1", "--policy-scope", "smoke", "--output", str(self.root / "heuristic")))

    def test_runs_outside_the_panel_need_smoke(self):
        for runs in ("60:5", "64:1", "100:2"):
            with self.subTest(runs=runs):
                self.assertIn("inside the 64-run panel",
                              self._main(*self.TEACHER, "--runs", runs, "--output", str(self.root / "out")))

    def test_priority_must_be_the_preregistered_list(self):
        other = self.root / "other-priority.json"
        other.write_bytes((ROOT / full.PRIORITY_PATH).read_bytes() + b"\n")
        self.assertIn("not the pre-registered", self._main(*self.TEACHER, "--runs", "0:1", "--priority", str(other),
                                                           "--output", str(self.root / "out")))
        # --smoke may play another list; it then reaches the chunk (patched here to stop).
        with self.assertRaisesRegex(AssertionError, "run_chunk reached"):
            full.main([*self.TEACHER, "--runs", "0:1", "--smoke", "--priority", str(other),
                       "--output", str(self.root / "smoke")])
        with self.assertRaisesRegex(AssertionError, "run_chunk reached"):
            full.main([*self.TEACHER, "--runs", "0:1", "--output", str(self.root / "panel")])

    def test_student_player_arguments(self):
        out = str(self.root / "out")
        common = ("--runs", "0:1", "--seed", "1", "--output", out)
        self.assertIn("absolute path", self._main("--combat-player", "student:relative/train", *common))
        self.assertIn("--teachers is only for teacher",
                      self._main("--combat-player", "student:/abs/train", "--teachers", "t.json", *common))
        self.assertEqual(full.parse_player("student:/abs/train"), ("student", "/abs/train"))

    def test_search_player_flags_parse_and_validate(self):
        out = str(self.root / "out")
        search = ("--search-player", "teacher:onemove-10x-v2", "--search-kinds", "elite,boss")
        student = ("--combat-player", "student:/abs/train", "--teachers", str(PROBE_TEACHERS))
        common = ("--runs", "0:1", "--seed", "1", "--output", out)
        seen = []
        def chunk(args, output):
            seen.append(args)
            return {"aggregates": {}}

        with patch.object(full, "run_chunk", side_effect=chunk), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(full.main([*student, *search, *common]), 0)
            self.assertEqual(full.main(["--combat-player", "checkpoint:/abs/c", "--teachers", str(PROBE_TEACHERS),
                                        "--search-player", "teacher:onemove-10x-v2", "--search-kinds", "boss,elite",
                                        "--runs", "0:1", "--seed", "1", "--output", str(self.root / "two")]), 0)
        self.assertEqual([(args.search_player, args.search_kinds) for args in seen],
                         [(("teacher", "onemove-10x-v2"), ("elite", "boss"))] * 2)
        self.assertEqual(full.SEARCH_KINDS, ("hallway", "elite", "boss", "event"))
        refused = {
            "--search-kinds needs --search-player": (*student[:2], "--search-kinds", "elite", *common),
            "--search-player needs --search-kinds": (*student, "--search-player", "teacher:onemove-10x-v2", *common),
            "--search-player must be teacher:<name> or student:<absolute directory>": (
                *student, "--search-player", "checkpoint:/abs/other", "--search-kinds", "boss", *common),
            "--search-player needs --teachers": ("--combat-player", "student:/abs/train", *search, *common),
            "unknown fight kind 'miniboss'": (*student, "--search-player", "teacher:t", "--search-kinds",
                                              "elite,miniboss", *common),
            "repeated fight kind 'elite'": (*student, "--search-player", "teacher:t", "--search-kinds", "elite,elite",
                                            *common),
            "at least one fight kind": (*student, "--search-player", "teacher:t", "--search-kinds", "", *common),
            "--search-player is for a checkpoint: or student: combat player": (
                "--combat-player", "teacher:current-v2", "--teachers", str(PROBE_TEACHERS), *search, *common),
            "--search-player is not for a stage1 non-combat player": (
                *student, *search, "--panel", "smoke", "--noncombat-player", "stage1:/abs/policy", *common),
            "--search-player is not for --record-replay": (*student, *search, "--panel", "selection-256",
                                                           "--record-replay", *common),
            "--teachers is only for teacher": (*student, *common),
        }
        for message, argv in refused.items():
            with self.subTest(message=message):
                self.assertIn(message, self._main(*argv))


    def test_student_search_player(self):
        """``--search-player student:<absolute dir>`` is accepted with a ``checkpoint:`` or ``student:`` combat player
        and no ``--teachers``; refused with ``--teachers``, a ``teacher:`` combat player, ``--record-replay`` or a
        relative directory."""
        out = str(self.root / "out")
        search = ("--search-player", "student:/abs/s1b", "--search-kinds", "elite,boss")
        common = ("--runs", "0:1", "--seed", "1", "--output", out)
        seen = []

        def chunk(args, output):
            seen.append(args)
            return {"aggregates": {}}

        with patch.object(full, "run_chunk", side_effect=chunk), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(full.main(["--combat-player", "student:/abs/s1", *search, *common]), 0)
            self.assertEqual(full.main(["--combat-player", "checkpoint:/abs/c", *search, "--runs", "0:1", "--seed",
                                        "1", "--output", str(self.root / "two")]), 0)
        self.assertEqual([(args.search_player, args.search_kinds, args.teachers) for args in seen],
                         [(("student", "/abs/s1b"), ("elite", "boss"), None)] * 2)
        refused = {
            "--search-player student: takes no --teachers": (
                "--combat-player", "student:/abs/s1", "--teachers", str(PROBE_TEACHERS), *search, *common),
            "--search-player is for a checkpoint: or student: combat player": (
                "--combat-player", "teacher:current-v2", "--teachers", str(PROBE_TEACHERS), *search, *common),
            "--search-player is not for --record-replay": (
                "--combat-player", "student:/abs/s1", *search, "--panel", "selection-256", "--record-replay", *common),
            "student:<path> must be an absolute path": (
                "--combat-player", "student:/abs/s1", "--search-player", "student:relative/s1b", "--search-kinds",
                "boss", *common),
        }
        for message, argv in refused.items():
            with self.subTest(message=message):
                self.assertIn(message, self._main(*argv))


class HarnessPanelTests(unittest.TestCase):
    CHARACTERS = ("ironclad", "silent", "defect", "watcher")

    def test_legacy_panel_identity_unchanged(self):
        legacy = "098eb73c9968a36db773b76e88027ba2400c446b94c32bf0ea9e92fda35a2b58"
        self.assertEqual(full.panel_identity(), legacy)
        self.assertEqual(full.panel_identity("r1-64", "ironclad"), legacy)
        self.assertEqual(full.run_id(3), "run-03")
        self.assertEqual(full.run_id(3, smoke=True), "smoke-03")
        self.assertEqual(full.run_ordinal(5, smoke=True), 2 ** 34 + 64 + 5)

    def test_panels_disjoint(self):
        # The legacy --smoke (2**34 + 64 + i) is excluded on purpose: it overlaps Ironclad selection-256 indices
        # 64-127, and legacy smoke runs are never results.
        seen = {}
        def add(partition, ordinal, label):
            self.assertNotIn((partition, ordinal), seen, f"{label} collides with {seen.get((partition, ordinal))}")
            seen[(partition, ordinal)] = label
        # The pinned PANELS make r1-64 the first 64 runs of Ironclad selection-256 (same ordinals 2**34 + i):
        # an overlap by construction, asserted here rather than hidden. Everything else must be disjoint.
        for index in range(64):
            self.assertEqual(full.run_seed(index), full.run_seed(index, panel="selection-256"))
            add("selection", full.run_ordinal(index), f"r1-64/{index}")
        for panel in ("selection-256", "final-512", "smoke"):
            for character in self.CHARACTERS:
                for index in range(full.panel_size(panel)):
                    if panel == "selection-256" and character == "ironclad" and index < 64:
                        continue
                    add(full.panel_partition(panel), full.run_ordinal(index, panel=panel, character=character),
                        f"{panel}/{character}/{index}")
        # The shard, M10 and combat-panel ordinals live below 2**34.
        self.assertGreater(min(ordinal for _, ordinal in seen), PANEL_SEED_OFFSET + 2 ** 32 - 1)
        seeds = [environment_seed_for(part, replica=0, ordinal=ordinal) for part, ordinal in seen]
        self.assertEqual(len(set(seeds)), len(seeds))

    def test_final_panel_uses_final_partition(self):
        self.assertEqual(full.panel_partition("final-512"), "final")
        self.assertEqual(full.panel_partition("selection-256"), "selection")
        seed = full.run_seed(0, panel="final-512", character="silent")
        self.assertEqual(seed, environment_seed_for("final", replica=0, ordinal=2 ** 34 + 2 ** 22))
        self.assertGreaterEqual(seed, 2 ** 48)
        self.assertEqual(full.run_seed(0, panel="selection-256"), environment_seed_for("selection", replica=0,
                                                                                       ordinal=2 ** 34))
        self.assertEqual(full.run_ordinal(2, panel="smoke", character="watcher"), 2 ** 35 + 3 * 2 ** 22 + 2)

    def test_new_panel_sizes_and_run_ids(self):
        self.assertEqual([full.panel_size(p) for p in ("r1-64", "selection-256", "final-512", "smoke")],
                         [64, 256, 512, 64])
        self.assertEqual(full.run_id(7, panel="selection-256"), "run-007")
        self.assertEqual(full.run_id(300, panel="final-512"), "run-300")
        self.assertEqual(len(full.panel_seeds("final-512", "defect")), 512)
        with self.assertRaises(ValueError):
            full.run_ordinal(256, panel="selection-256")
        identities = {full.panel_identity(p, c) for p in ("selection-256", "final-512") for c in self.CHARACTERS}
        self.assertEqual(len(identities), 8)

    def test_parse_noncombat_player(self):
        self.assertEqual(full.parse_noncombat_player("heuristic"), full.NoncombatSpec())
        spec = full.parse_noncombat_player("stage1:/abs/policy")
        self.assertEqual((spec.kind, spec.policy, spec.arm, spec.keys), ("stage1", "/abs/policy", "full", True))
        spec = full.parse_noncombat_player("stage1:/abs/policy,arm=card-only,keys=off")
        self.assertEqual((spec.arm, spec.keys), ("card-only", False))
        for bad in ("stage1:relative/policy", "stage1:", "stage1:/abs,arm=wide", "stage1:/abs,keys=maybe",
                    "stage1:/abs,speed=1", "policy:/abs", "random"):
            with self.subTest(bad=bad), self.assertRaises(argparse.ArgumentTypeError):
                full.parse_noncombat_player(bad)

    def test_stage1_with_teacher_fails_fast_before_any_run(self):
        args = argparse.Namespace(combat_player=("teacher", "t"), panel="smoke", character="silent",
                                  noncombat_player=full.parse_noncombat_player("stage1:/abs/policy"),
                                  smoke=False, runs=(0, 1))
        with patch.object(full, "_check_gym", side_effect=AssertionError("gym reached")), \
                patch.object(full, "_results", side_effect=AssertionError("run played")), \
                self.assertRaisesRegex(ValueError, "fast combat player"):
            full.run_chunk(args, Path("/nonexistent/never-created"))

    def test_stage1_refused_on_the_legacy_panel(self):
        """Minor 6: r1-64 records keys "skipped" and counts act3_no_keys as victory, so stage1 is refused there."""
        for smoke in (False, True):
            args = argparse.Namespace(combat_player=("checkpoint", "/x"), panel="r1-64", character="ironclad",
                                      noncombat_player=full.parse_noncombat_player("stage1:/abs/policy"),
                                      smoke=smoke, runs=(0, 1))
            with patch.object(full.label, "checkpoint_sha256", side_effect=AssertionError("checkpoint read")), \
                    patch.object(full, "_check_gym", side_effect=AssertionError("gym reached")), \
                    self.assertRaisesRegex(ValueError, "r1-64"):
                full.run_chunk(args, Path("/nonexistent/never-created"))
        for extra in ((), ("--smoke",), ("--panel", "r1-64")):
            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                full.main(["--combat-player", "student:/abs/train", "--runs", "0:1", "--seed", "1",
                           "--noncombat-player", "stage1:/abs/policy", *extra,
                           "--output", "artifacts/development/neural-combat/full-run/zz"])
            self.assertIn("not on the legacy r1-64 panel", stderr.getvalue())

    def test_stage1_provenance_records_the_probe_partition(self):
        from spire_learn.neural.elite_probe import PROBE_PARTITION

        self.assertEqual(PROBE_PARTITION, "selection")
        with tempfile.TemporaryDirectory() as directory:
            # A summary without rules_epoch is a gym-1.2.4 policy: its provenance is read under that epoch.
            summary = Path(directory) / "summary.json"
            summary.write_text("{}")
            with patch.object(full.label, "_file_sha256", return_value="sha"):
                full_arm = full._stage1_provenance(full.parse_noncombat_player(f"stage1:{directory}"), "selection-256",
                                                   expected_epoch="gym-1.2.4")
                card = full._stage1_provenance(full.parse_noncombat_player(f"stage1:{directory},arm=card-only"),
                                               "final-512", expected_epoch="gym-1.2.4")
        self.assertEqual(full_arm["policy_summary_sha256"], hashlib.sha256(b"{}").hexdigest())
        self.assertEqual(full_arm["probe"], {"fights_per_elite": full.PROBE_FIGHTS,
                                             "research_seed": full.PROBE_RESEARCH_SEED, "partition": "selection"})
        self.assertIsNone(card["probe"])

    def test_stage1_is_no_longer_refused_at_chunk_start(self):
        args = argparse.Namespace(combat_player=("checkpoint", "/x"), panel="smoke", character="silent",
                                  noncombat_player=full.parse_noncombat_player("stage1:/abs/policy"),
                                  smoke=False, runs=(0, 1))
        with patch.object(full.label, "checkpoint_sha256", return_value="sha"), \
                patch.object(full, "_check_gym", side_effect=AssertionError("gym reached")), \
                self.assertRaisesRegex(AssertionError, "gym reached"):
            full.run_chunk(args, Path("/nonexistent/never-created"))

    def test_resources_key_includes_character_and_noncombat(self):
        base = full.PlayContext(player_kind="teacher", teacher={}, checkpoint=None, mapping=None,
                                priority_path="p", gym_revision="r")
        silent = full.PlayContext(**{**base.__dict__, "character": "silent"})
        stage1 = full.PlayContext(**{**base.__dict__, "noncombat": full.parse_noncombat_player("stage1:/a")})
        built = []

        class Env:
            def combat_observation_spec(self):
                return {}

            def observation_spec(self):
                return {}

        def constructor(name):
            def build(*args, **kwargs):
                built.append(name)
                return object()
            return build

        modules = {
            "spire_learn.neural.compact_bridge": types.SimpleNamespace(CompactBridge=constructor("bridge")),
            "spire_learn.neural.schema": types.SimpleNamespace(parse_combat_descriptor=constructor("schema")),
            "spire_learn.neural.search_view": types.SimpleNamespace(View=constructor("view")),
        }
        with patch.dict(full._CACHE, {}, clear=True), patch.dict(sys.modules, modules), \
                patch.object(full, "compact_descriptor", return_value={"fingerprint": "f"}), \
                patch.object(full.label, "_turn_column", return_value=6), \
                patch.object(full, "NoncombatHeuristic", constructor("heuristic")), \
                patch.object(full.CardPriority, "load", return_value=None):
            first = full._resources(base, Env())
            self.assertEqual(built.count("bridge"), 1)
            self.assertIs(full._resources(base, Env()), first)  # same context: a cache hit
            self.assertEqual(built.count("bridge"), 1)
            self.assertIsNot(full._resources(silent, Env()), first)  # only the character differs: a miss
            self.assertEqual(built.count("bridge"), 2)
            self.assertIsNot(full._resources(stage1, Env()), first)  # only the non-combat spec differs: a miss
            self.assertEqual(built.count("bridge"), 3)
            self.assertEqual(len(full._CACHE), 3)

    def test_victory_terminals_by_panel(self):
        self.assertEqual(full.victory_terminals("r1-64"), list(full.VICTORY_TERMINALS))
        for panel in ("selection-256", "final-512", "smoke"):
            self.assertEqual(full.victory_terminals(panel), ["heart_victory"])

    def test_repeated_noncombat_option_refused(self):
        for bad in ("stage1:/abs,arm=full,arm=card-only", "stage1:/abs,keys=on,keys=on"):
            with self.subTest(bad=bad), self.assertRaises(argparse.ArgumentTypeError):
                full.parse_noncombat_player(bad)

    def test_noncombat_player_is_a_protocol(self):
        from typing import Protocol
        self.assertTrue(issubclass(full.NoncombatPlayer, Protocol))
        self.assertTrue(callable(full.NoncombatPlayer.choose))

    def test_heart_fields_in_run_row(self):
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
        def terminal(**keys):
            boundary = Boundary("heart_victory", act=4, floor=57)
            boundary.set("context", None, **keys)
            return boundary.obs
        rewards = Boundary("rewards", floor=2)
        rewards.choose("proceed")
        boundaries = [(rewards.obs, {"obs": _combat_frame(40, 82, []), "info": _lifecycle(
            active=False, entered=0, settled=0)})]
        job = full.RunJob(index=0, seed=1, run_id="run-000", research_seed=1)

        def play(reason, panel, **keys):
            run = ScriptedRun(boundaries, (terminal(**keys), reason))
            context = full.PlayContext(player_kind="checkpoint", teacher=None, checkpoint="fake", mapping=None,
                                       priority_path=str(ROOT / full.PRIORITY_PATH), gym_revision="fake", panel=panel)
            with patch.object(full, "_resources", return_value=(FakeBridge(), FakeView(), heuristic, FakePlayer(), 6)):
                return full.play_run(run, job, context)["run"]
        row = play("heart_victory", "selection-256", ruby=1, sapphire=1, emerald=1)
        self.assertEqual((row["heart_victory"], row["act3_cleared"], row["keys"], row["victory"]),
                         (True, True, [True, True, True], True))
        row = play("act3_no_keys", "selection-256", ruby=1)
        self.assertEqual((row["heart_victory"], row["act3_cleared"], row["keys"], row["victory"]),
                         (False, True, [True, False, False], False))
        legacy = play("act3_no_keys", "r1-64")
        self.assertEqual((legacy["victory"], legacy["heart_victory"]), (True, False))
        row = play("death", "final-512")
        self.assertEqual((row["act3_cleared"], row["victory"]), (True, False))  # act_reached 4 from the observation

    def test_heuristic_still_skips_keys(self):
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
        boundary = Boundary("rewards")
        boundary.choose("emerald")
        proceed = boundary.choose("proceed")
        rules, fallbacks = Counter(), Counter()
        self.assertEqual(full.noncombat_move(heuristic, boundary.obs, boundary.legal, RoomFlags(), rules, fallbacks),
                         proceed)
        self.assertEqual(full.NoncombatSpec().kind, "heuristic")
        self.assertIs(full.noncombat_player(full.PlayContext(
            player_kind="checkpoint", teacher=None, checkpoint=None, mapping=None, priority_path="p",
            gym_revision="r"), heuristic), heuristic)

    def test_characters_only_on_smoke_panel(self):
        # CommandLineTests patches run_chunk; here the parser alone is exercised through main.
        for panel in ("r1-64", "selection-256", "final-512"):
            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                full.main(["--combat-player", "student:/abs/train", "--runs", "0:1", "--seed", "1", "--character",
                           "silent", "--panel", panel, "--output", "artifacts/development/neural-combat/full-run/zz"])
            self.assertIn("only on --panel smoke", stderr.getvalue())


class FakeStage1:
    """A stage-1 player stand-in: plays the first legal action and records one policy decision per call."""

    def __init__(self):
        self.last = None

    def choose(self, observation, legal, flags):
        self.last = {"type": "card_reward", "options": [{"kind": "skip", "ident": "skip", "upgrades": 0, "extra": []}],
                     "scores": [0.5], "chosen": 0, "rule": "policy:card_reward"}
        return Choice(legal[0], "policy:card_reward", scores=(0.5,))

    def summary(self):
        return {"delegated": {"delegated:rewards:gold": 2}, "key_overrides": {"ruby": 1}, "key_decisions": 1,
                "key_disagreements": 1, "keys_off_forced": 0, "keys_off_only_option": 2, "card_reward_first": 1,
                "probe_calls": 3, "probe_cpu_seconds": 1.5}


class Stage1HarnessTests(unittest.TestCase):
    def _play(self, noncombat):
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
        rewards = Boundary("rewards", floor=2)
        rewards.choose("proceed")
        boundaries = [(rewards.obs, {"obs": _combat_frame(40, 82, []), "info": _lifecycle(
            active=False, entered=0, settled=0)})]
        job = full.RunJob(index=3, seed=987654321, run_id="run-003", research_seed=1)
        run = ScriptedRun(boundaries, (rewards.obs, "death"))
        context = full.PlayContext(player_kind="checkpoint", teacher=None, checkpoint="fake", mapping=None,
                                   priority_path=str(ROOT / full.PRIORITY_PATH), gym_revision="fake",
                                   panel="selection-256", noncombat=noncombat, policy_summary_sha256="test-sha")
        patches = [patch.object(full, "_resources", return_value=(FakeBridge(), FakeView(), heuristic, FakePlayer(), 6))]
        if noncombat.kind == "stage1":
            patches.append(patch.object(full, "noncombat_player", return_value=FakeStage1()))
        with contextlib.ExitStack() as stack:
            for item in patches:
                stack.enter_context(item)
            return full.play_run(run, job, context)

    def test_stage1_run_carries_counts_and_policy_decisions(self):
        result = self._play(full.parse_noncombat_player("stage1:/abs/policy"))
        row = result["run"]
        self.assertEqual(row["stage1"]["key_overrides"], {"ruby": 1})
        self.assertEqual((row["stage1"]["key_disagreements"], row["stage1"]["probe_calls"],
                          row["stage1"]["probe_cpu_seconds"]), (1, 3, 1.5))
        self.assertEqual(row["stage1"]["rule_counts"], {"policy:card_reward": 1})
        self.assertEqual(row["stage1"]["policy_summary_sha256"], "test-sha")
        self.assertEqual(row["heuristic_rules"], {"policy:card_reward": 1})
        self.assertEqual(result["policy_decisions"], [{
            "run": "run-003", "decision": 0, "type": "card_reward",
            "options": [{"kind": "skip", "ident": "skip", "upgrades": 0, "extra": []}],
            "scores": [0.5], "chosen": 0, "rule": "policy:card_reward",
            "return_before": 0.0, "partition": "selection", "round": None,
            "policy_summary_sha256": "test-sha", "logp": None, "sampled": False,
            # RUN-SEARCH M1 Task 8: the public win counters settled before the decision.
            "elites_won_before": 0, "bosses_won_before": 0}])
        self.assertNotIn("987654321", json.dumps(result["policy_decisions"]))

    def test_heuristic_run_is_unchanged(self):
        result = self._play(full.NoncombatSpec())
        self.assertNotIn("stage1", result["run"])
        self.assertNotIn("policy_decisions", result)

    def test_stage1_player_built_from_resources_and_combat_player(self):
        combat = FakePlayer()
        sentinel = object()
        spec = full.parse_noncombat_player("stage1:/abs/policy,keys=off")
        context = full.PlayContext(player_kind="checkpoint", teacher=None, checkpoint="c", mapping=None,
                                   priority_path="p", gym_revision="r", noncombat=spec)

        class Rules:
            pass

        reader = sentinel
        resources = (reader, "scorer", Rules(), {1: ("gremlin_nob",)}, ("strength",))
        with patch.object(full, "_stage1_resources", return_value=resources):
            built = full.noncombat_player(context, "heuristic", env=None, combat_player=combat, ordinal=5)
            self.assertEqual((built.arm, built.keys, built.run_ordinal, built.scorer), ("full", False, 5, "scorer"))
            self.assertIs(built.probe._player_factory(), combat)
            self.assertEqual((built.probe._fights_per_elite, built.probe._research_seed),
                             (full.PROBE_FIGHTS, full.PROBE_RESEARCH_SEED))
            card_only = full.PlayContext(**{**context.__dict__,
                                            "noncombat": full.parse_noncombat_player("stage1:/abs/p,arm=card-only")})
            built = full.noncombat_player(card_only, "heuristic", env=None, combat_player=combat)
            self.assertEqual((built.path_rules, built.probe), (None, None))
            with self.assertRaisesRegex(ValueError, "combat player"):
                full.noncombat_player(context, "heuristic", env=None, combat_player=None)

    def test_aggregates_sum_stage1_counts(self):
        run = {"floors_reached": 7, "victory": False, "terminal_reason": "death", "death": {"act": 1, "floor": 7},
               "censored": False, "censor_reason": None, "decisions": 9, "combat_decisions": 5, "fights": 1,
               "refused_roots": 0, "branch_refusals": 0, "fallback_total": 0, "potions_used": 0,
               "refusal_classes": {}, "fallbacks": {}, "stage1": FakeStage1().summary()}
        plain = {key: value for key, value in run.items() if key != "stage1"}
        total = full._aggregate([run, run, plain])["stage1"]
        self.assertEqual((total["key_decisions"], total["probe_calls"], total["probe_cpu_seconds"]), (2, 6, 3.0))
        self.assertEqual((total["keys_off_only_option"], total["card_reward_first"]), (4, 2))
        self.assertEqual(total["delegated"], {"delegated:rewards:gold": 4})
        self.assertNotIn("stage1", full._aggregate([plain]))


class StudentResolveTests(unittest.TestCase):
    """``student:`` resolves the chosen checkpoint like ``student_eval_entry.load_student`` (no torch)."""

    def _directory(self, **changes):
        temp = tempfile.TemporaryDirectory(prefix="student-run-")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        identity, _ = full.student_model()
        trained = {"model_id": identity.model_id, "features_id": identity.features_id, "action_id": identity.action_id,
                   "objective_id": identity.objective_id, "config_hashes": dict(identity.config_hashes)}
        summary = {"schema": "spire-learn-distill-train-summary-v1", "status": "complete", "identity": trained,
                   "chosen": {"checkpoint": "elsewhere/checkpoint-best", "step": 7}, "final": {"step": 9}}
        summary.update(changes)
        (root / "summary.json").write_text(json.dumps(summary))
        (root / "checkpoint-best").mkdir()
        return root

    def test_template_is_a_three_head_distill_student(self):
        identity, model_config = full.student_model()
        self.assertEqual(model_config.value_heads, 3)
        self.assertEqual(identity.objective_id, "spire-learn-combat-distill-v1")
        self.assertEqual(identity.config_hashes["model"], model_config_hash(model_config))

    def test_chosen_checkpoint_resolved_with_summary_sha(self):
        root = self._directory()
        # In gym-1.2.9 only the pinned Ruling-1 import resolves (tests.unit.test_epoch_import).
        with self.assertRaisesRegex(EpochMismatchError, "not a pinned Ruling-1 import"):
            full.resolve_student(str(root))
        pin_fixture_import(self, root)
        record = full.resolve_student(str(root))
        self.assertEqual(record["checkpoint"], str(root / "checkpoint-best"))
        self.assertEqual(record["training_summary_sha256"],
                         hashlib.sha256((root / "summary.json").read_bytes()).hexdigest())

    def test_faults_raise(self):
        # In gym-1.2.9 the verified reader comes first: a directory without a summary (here outside the root) is
        # refused before any summary check.
        with self.assertRaises(EpochMismatchError):
            full.resolve_student(str(self.enterContext(tempfile.TemporaryDirectory())))  # no summary.json
        root = self._directory()
        wrong = json.loads((root / "summary.json").read_text())["identity"]
        # Summary checks run on the verified bytes of a student the reader accepts (each pinned in turn).
        for key, value, message in (("objective_id", "spire-learn-combat-winloss-v1", "objective_id"),
                                    ("model_id", "other-family", "model_id"),
                                    ("config_hashes", {"model": "0" * 64}, "model config hash")):
            with self.subTest(key=key):
                bad = self._directory(identity={**wrong, key: value})
                pin_fixture_import(self, bad)
                with self.assertRaisesRegex(ValueError, message):
                    full.resolve_student(str(bad))
        running = self._directory(status="running")
        pin_fixture_import(self, running)
        with self.assertRaisesRegex(ValueError, "not complete"):
            full.resolve_student(str(running))
        with self.assertRaisesRegex(EpochMismatchError, "absolute path"):
            full.resolve_student("relative/train")


class RootRefusalTextTests(unittest.TestCase):
    def test_root_refusal_is_the_exact_gym_text(self):
        """Gym v1.2.5 raises ``RunUnsupportedBoundaryError(u.reason())`` with a bare static class string."""
        for text in sorted(search_view.ROOT_REFUSAL_CLASSES):
            self.assertEqual(full.root_refusal(FakeUnsupported(text)), text)
            self.assertLess(len(text), 80)
        with patch.object(search_view, "_native_errors", return_value=(FakeUnsupported, FakeState, FakeFault)):
            with self.assertRaises(FakeUnsupported):
                full.RunSearchRoot(FakeRun(FakeUnsupported("a hidden pre-rolled value was shown by damage"))).public_search(1)
            for text in ("hidden intents are not modelled: enemy 2", "Hidden intents are not modelled",
                         "public roots exist only on the Standard surface"):
                with self.subTest(text=text), self.assertRaises(full.RunFault):
                    full.RunSearchRoot(FakeRun(FakeUnsupported(text))).public_search(1)


PROBE_TEACHERS = ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-probe.json"
TIMING = ("cpu_seconds", "wall_seconds")


def _fight_room(node_kind, *, floor):
    """A combat Run observation (legal 0 and 1) whose current map node has kind ``node_kind``."""
    boundary = Boundary("combat", floor=floor)
    for index in (0, 1):
        boundary.obs["action_mask"][index] = 1
    boundary.obs["current_node"][0], boundary.obs["current_node_known"][0] = 0, 1  # the current node's row
    boundary.set("map_nodes", 0, kind=VOCAB["map_kind"].index(node_kind))
    return boundary.obs


def _room_after(floor):
    boundary = Boundary("rewards", floor=floor)
    boundary.choose("proceed")
    return boundary.obs


def _fights_scenario(fights, *, adjacent=False):
    """Boundaries for ``fights`` ((map node kind, combat decisions) each): a room, then each fight followed by a
    room (none between fights when ``adjacent``; always one after the last). Returns the boundaries and, for each
    combat decision index, the index of its fight (one boundary is one decision)."""
    boundaries = [(_room_after(1), {"obs": _combat_frame(50, 80), "info": _lifecycle(active=False, entered=0,
                                                                                  settled=0)})]
    owner, last_exit = {}, None
    for visit, (node, steps) in enumerate(fights):
        floor = 2 + visit
        for _ in range(steps):
            owner[len(boundaries)] = visit
            boundaries.append((_fight_room(node, floor=floor), {
                "obs": _combat_frame(50, 80), "info": _lifecycle(active=True, visit=visit, entered=visit + 1,
                                                                 settled=visit, last_exit=last_exit)}))
        last_exit = _exit(visit, 45)
        if not adjacent or visit == len(fights) - 1:
            boundaries.append((_room_after(floor), {"obs": _combat_frame(45, 80), "info": _lifecycle(
                active=False, entered=visit + 1, settled=visit + 1, last_exit=last_exit)}))
    return boundaries, owner


FOUR_KINDS = (("monster", 2), ("event", 1), ("elite", 2), ("boss", 2))


class SearchRun(ScriptedRun):
    """A ``ScriptedRun`` a worker can close, whose public search root raises ``refusal`` when one is given."""

    def __init__(self, boundaries, terminal, refusal=None):
        super().__init__(boundaries, terminal)
        self.refusal, self.closed = refusal, False

    def public_search(self, research_seed, **options):
        raise self.refusal

    def close(self):
        self.closed = True


class RecordingPlayer(FakePlayer):
    """The fast combat player: plays action 0 and counts its calls."""

    def __init__(self):
        self.calls = 0

    def act(self, frame, legal):
        self.calls += 1
        return super().act(frame, legal)


class SearchActor:
    """The student search player: plays the last legal action (1) and records every ``act`` call's arguments."""

    def __init__(self):
        self.calls = []

    def act(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return args[1][-1]


# ``resolve_student``'s record for a fake student search player (``SearchHarness``).
SEARCH_STUDENT = {"training_summary_sha256": "a" * 64, "chosen_step": 2625, "chosen_name": "checkpoint-best",
                  "checkpoint_sha256": "c" * 64, "checkpoint_digest": {"sha256": "c" * 64, "files": {}},
                  "admission": {"route": "admitted", "seq": 3, "scope": "production"}, "tied_steps": [2625],
                  "final_step": 2625, "identity": {}}


class SearchHarness:
    """Plays fake chunks through ``run_chunk`` (``--parallel 1``, so the patches reach the worker).

    ``decision`` replaces ``entry._decision`` unless None (then the real one runs against ``SearchRun``); the default
    fake records each call's teacher and research seed and plays action 1, so a searched decision is visible in the
    Run's accepted actions next to the fast player's action 0.
    """

    def __init__(self, fights=FOUR_KINDS, *, adjacent=False, refusal=None, decision="fake", bridge=None):
        self.fights, self.adjacent, self.refusal = fights, adjacent, refusal
        self.decision = self._fake_decision if decision == "fake" else decision
        self.envs, self.calls, self.player = [], [], RecordingPlayer()
        self.check_gym = None
        self.bridge = FakeBridge() if bridge is None else bridge
        # A student search player (``student:``): its resolved record, and the actor the worker cache returns for it.
        self.search_actor, self.search_contexts, self.resolved = SearchActor(), [], []

    def _fake_decision(self, search, compact, legal, view, teacher, rng, seed):
        self.calls.append((teacher, seed))
        return full.entry.DecisionResult("searched", 1, None, None, 0, None)

    def open_env(self, context):
        boundaries, self.owner = _fights_scenario(self.fights, adjacent=self.adjacent)
        env = SearchRun(boundaries, (Boundary("map", floor=9).obs, "death"), self.refusal)
        self.envs.append(env)
        return env

    @staticmethod
    def args(*, search=("teacher", "onemove-10x-v2"), kinds=("elite", "boss"), **overrides):
        values = {"panel": "selection-256", "character": "ironclad", "smoke": False, "runs": (0, 1), "seed": 7,
                  "parallel": 1, "combat_player": ("checkpoint", "/fake"), "noncombat_player": full.NoncombatSpec(),
                  "priority": ROOT / full.PRIORITY_PATH,
                  "teachers": PROBE_TEACHERS if search and search[0] == "teacher" else None,
                  "record_replay": False}
        if search is not None:
            values.update(search_player=search, search_kinds=kinds)
        values.update(overrides)
        return argparse.Namespace(**values)

    def run(self, output, args):
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
        live = types.SimpleNamespace(rules_epoch="fake", standard_combat_fingerprint="fake")
        compact = {"fingerprint": "fake", "semantics": {"capacity_preset": "fake"}}
        view = FakeView()
        view.playout_choice = lambda observation, rng, policy: 1
        self.check_gym = Mock(return_value=({}, "fake", live, None))
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(full, "_check_gym", self.check_gym))
            stack.enter_context(patch.object(full, "compact_descriptor", return_value=compact))
            stack.enter_context(patch.object(full.label, "checkpoint_sha256", return_value="fake"))
            stack.enter_context(patch.object(full.label, "_learner_state", return_value={"revision": "fake"}))
            player = None if args.combat_player[0] == "teacher" else self.player
            stack.enter_context(patch.object(full, "_resources", return_value=(self.bridge, view, heuristic,
                                                                                 player, 6)))

            def search_actor(context):
                self.search_contexts.append(context)
                return self.search_actor

            def resolve(directory, *args, **kwargs):
                self.resolved.append((directory, kwargs))
                return dict(SEARCH_STUDENT, training_output=directory, checkpoint=f"{directory}/checkpoint-best")

            stack.enter_context(patch.object(full, "_search_actor", side_effect=search_actor))
            stack.enter_context(patch.object(full, "resolve_student", side_effect=resolve))
            stack.enter_context(patch.object(full, "_open_run_env", side_effect=self.open_env))
            stack.enter_context(patch.object(search_view, "_native_errors",
                                             return_value=(FakeUnsupported, FakeState, FakeFault)))
            if self.decision is not None:
                stack.enter_context(patch.object(full.entry, "_decision", side_effect=self.decision))
            return full.run_chunk(args, output)


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _untimed(rows):
    return [{key: value for key, value in row.items() if key not in TIMING} for row in rows]


class NoSearchPlayerTests(unittest.TestCase):
    """Without ``--search-player`` a chunk's outputs are the base revision's, plus each fight row's ``kind``."""

    # The base revision's (3cbdc9c) outputs for this chunk: the run row, the fight rows (timing aside), the
    # aggregates and the provenance (learner, thread pins, Gym build, panel and run seeds aside).
    BASE_RUN = {
        "act3_cleared": False, "act_reached": 1, "boss_entries": [{"act": 1, "floor": 5, "hp": 50, "max_hp": 80}],
        "branch_refusals": 0, "censor_at": None, "censor_reason": None, "censored": False, "combat_decisions": 7,
        "death": {"act": 1, "floor": 9}, "decisions": 12, "episode_return": 0.0, "fallback_total": 0,
        "fallbacks": {}, "fight_outcomes": {"victory": 4}, "fights": 4, "floors_reached": 9, "heart_victory": False,
        "heuristic_rules": {"rewards:proceed": 5}, "index": 0, "keys": [False, False, False],
        "noncombat_decisions": 5, "potions_discarded": 0, "potions_used": 0, "refusal_classes": {},
        "refused_roots": 0, "reward_events": {}, "roots": {"policy": 7}, "run_id": "run-000", "seed": 1116691496960,
        "terminal_reason": "death", "victory": False}
    BASE_FIGHTS = [
        {"act": 1, "boss": boss, "case_id": f"run-000/fight-{index:03d}", "censor_reason": None, "encounter": "cultist",
         "end_state": "settled", "floor": 2 + index, "hp_after_cleanup": 45, "hp_start": 50, "max_hp_end": 80,
         "max_hp_start": 80, "outcome": "victory", "potion_hp_spent": 0.0, "potions_end": 0, "potions_start": 0,
         "roots": {"policy": steps}, "run": 0, "run_id": "run-000", "steps": steps}
        for index, (boss, steps) in enumerate(((False, 2), (False, 1), (False, 2), (True, 2)))]
    BASE_AGGREGATES = {
        "censored": {}, "censored_by_detail": {}, "censored_by_reason": {},  # Task 4 (Ruling 2) tallies
        "death_acts": {"1": 1}, "deaths": 1, "fallback_rules": {}, "floors_max": 9,
        "floors_mean": 9.0, "floors_median": 9, "floors_min": 9, "refusal_classes": {}, "runs": 1,
        "terminal_reasons": {"death": 1}, "victories": 0,
        "totals": {"branch_refusals": 0, "combat_decisions": 7, "decisions": 12, "fallbacks": 0, "fights": 4,
                   "potions_used": 0, "refused_roots": 0}}
    BASE_PROVENANCE = {
        "ascension": 20, "calibrated": None, "capacity_preset": "fake", "character": "ironclad", "checkpoint": "fake",
        "checkpoint_deterministic": True,
        "checkpoint_model_config": {"embedding_width": 16, "hidden_width": 64, "max_parameters": 10000000},
        "combat_player": "checkpoint", "combat_view_fingerprint": "fake", "compact_fingerprint": "fake",
        "config_sha256": None, "creation": "experienced", "fight_cap": 1024, "gpu_seconds": 0, "gym_revision": "fake",
        "neow": "full", "noncombat_player": "noncombat-heuristic-v1", "parallel": 1, "partition": "selection",
        "priority": {"id": "ironclad-priority-v1", "path": "configs/neural/full-run/ironclad-priority-v1.json",
                     "sha256": "9dd28b208c16e6fb05daced54ca264d287c9437c95d8aad4500e861448f36548"},
        "priority_preregistered": True, "record_replay": False, "records": None,
        "research_seed_rule": "decision d of run i: H(seed, i, d); teacher Random: H(seed, 'run', i)",
        "rules_epoch": "fake", "run_cap": 10000, "runs": [0, 1], "schema": "spire-learn-full-run-v1", "seed": 7,
        "seed_hash": "first 16 hex digits of content_sha256", "smoke": False, "student": None, "teacher": None,
        "teacher_config": None, "teachers_sha256": None, "turn_cap": 500, "uncalibrated_allowed": None,
        "victory_terminals": ["heart_victory"]}
    UNPINNED = ("learner", "thread_pin", "gym_build", "panel", "run_seeds")
    # Task 5 of the Gym v1.2.9 re-pin adds these run-row and aggregate fields to every chunk (the map here never shows
    # its boss, so act_bosses is empty); nothing else changes.
    TASK5_RUN = {"act_bosses": {}, "branch_censor_refusals": {},
                 "fallbacks_by_kind": {"public_root_refusal": 0, "s1_branch_refusal": 0}}
    TASK5_AGGREGATES = {"branch_censor_refusals": {},
                        "fallbacks_by_kind": {"public_root_refusal": 0, "s1_branch_refusal": 0}}
    # RUN-SEARCH M1 Task 8 adds the public win counters to every run row: the elite (fight 2, finished at the room
    # boundary of decision 8) and the boss (fight 3, decision 11) are won; nothing else changes.
    TASK8_RUN = {"elites_won": 1, "bosses_won": 1, "bonus_fights": [
        {"case_id": "run-000/fight-002", "kind": "elite", "settled_before": 8},
        {"case_id": "run-000/fight-003", "kind": "boss", "settled_before": 11}]}

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "chunk"

    def test_no_search_player_outputs_unchanged(self):
        harness = SearchHarness()
        summary = harness.run(self.output, SearchHarness.args(search=None))
        runs, fights = _jsonl(self.output / "runs.jsonl"), _untimed(_jsonl(self.output / "fights.jsonl"))
        self.assertEqual(runs, [{**self.BASE_RUN, **self.TASK5_RUN, **self.TASK8_RUN}])
        self.assertEqual([{key: value for key, value in row.items() if key != "kind"} for row in fights],
                         self.BASE_FIGHTS)
        self.assertEqual([row["kind"] for row in fights], ["hallway", "event", "elite", "boss"])
        self.assertEqual(summary["aggregates"], {**self.BASE_AGGREGATES, **self.TASK5_AGGREGATES})
        provenance = summary["provenance"]
        self.assertEqual({key: value for key, value in provenance.items() if key not in self.UNPINNED},
                         self.BASE_PROVENANCE)
        self.assertEqual(provenance["panel"]["identity"], full.panel_identity("selection-256"))
        self.assertEqual(set(provenance), set(self.BASE_PROVENANCE) | set(self.UNPINNED))
        self.assertTrue(all(not key.startswith("search_") for key in [*provenance, *summary["aggregates"]]))
        self.assertTrue(all("player" not in row for row in fights))
        self.assertNotIn("search_fights", runs[0])
        self.assertEqual((harness.calls, harness.player.calls), ([], 7))
        harness.check_gym.assert_called_once_with(None)


class SearchPlayerTests(unittest.TestCase):
    """``--search-player teacher:<name> --search-kinds K,...``: the search teacher plays the listed fight kinds."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _searched(self, harness, env, searched_fights):
        """Every combat decision of a searched fight was the teacher's (action 1), every other the player's (0)."""
        for decision, fight in harness.owner.items():
            self.assertEqual(env.actions[decision], 1 if fight in searched_fights else 0, (decision, fight))

    def test_search_kinds_route_by_fight_kind(self):
        harness = SearchHarness()
        summary = harness.run(self.root / "chunk", SearchHarness.args())
        env = harness.envs[0]
        self._searched(harness, env, {2, 3})
        teacher = full.entry._teacher(PROBE_TEACHERS, "onemove-10x-v2", None, allow_uncalibrated=True)[0]
        self.assertEqual(len(harness.calls), 4)  # the elite's two decisions and the boss's two
        self.assertTrue(all(called == teacher for called, _ in harness.calls))
        self.assertEqual(harness.player.calls, 3)  # the hallway's two and the event's one
        fights, runs = _jsonl(self.root / "chunk/fights.jsonl"), _jsonl(self.root / "chunk/runs.jsonl")
        self.assertEqual([(row["kind"], row["player"]) for row in fights],
                         [("hallway", "combat"), ("event", "combat"), ("elite", "search"), ("boss", "search")])
        self.assertEqual([row["roots"] for row in fights],
                         [{"policy": 2}, {"policy": 1}, {"searched": 2}, {"searched": 2}])
        self.assertEqual(runs[0]["search_fights"], 2)
        self.assertEqual(runs[0]["roots"], {"policy": 3, "searched": 4})
        provenance = summary["provenance"]
        _, sha, calibrated = full.entry._teacher(PROBE_TEACHERS, "onemove-10x-v2", None, allow_uncalibrated=True)
        self.assertEqual({key: provenance[key] for key in provenance if key.startswith("search_")}, {
            "search_player": "teacher:onemove-10x-v2", "search_kinds": ["elite", "boss"],
            "search_config_sha256": sha, "search_teacher_config": full.entry._teacher_config(teacher),
            "search_teachers_sha256": hashlib.sha256(PROBE_TEACHERS.read_bytes()).hexdigest(),
            "search_calibrated": calibrated})
        self.assertIs(calibrated, False)
        # The combat player's own provenance is unchanged: the fast player, no combat teacher.
        self.assertEqual((provenance["combat_player"], provenance["teacher"], provenance["teachers_sha256"],
                          provenance["config_sha256"]), ("checkpoint", None, None, None))
        # The Gym check sees the search teacher (its native tiered playouts need the contract's support).
        harness.check_gym.assert_called_once_with(teacher)
        # Kinds are recorded in SEARCH_KINDS order whatever the order given on the command line.
        reordered = SearchHarness().run(self.root / "reordered",
                                        SearchHarness.args(kinds=full.parse_search_kinds("boss,elite")))
        self.assertEqual(reordered["provenance"]["search_kinds"], ["elite", "boss"])

    def test_back_to_back_fights_route_by_their_own_kind(self):
        harness = SearchHarness((("elite", 2), ("monster", 2)), adjacent=True)
        harness.run(self.root / "chunk", SearchHarness.args())
        env = harness.envs[0]
        # The hallway fight starts straight after the elite (no non-combat boundary between them).
        self.assertEqual(sorted(harness.owner), [1, 2, 3, 4])
        self._searched(harness, env, {0})
        fights = _jsonl(self.root / "chunk/fights.jsonl")
        self.assertEqual([(row["kind"], row["player"], row["end_state"]) for row in fights],
                         [("elite", "search", "unavailable"), ("hallway", "combat", "settled")])
        self.assertEqual(_jsonl(self.root / "chunk/runs.jsonl")[0]["search_fights"], 1)

    def test_search_fight_refusal_and_fault_match_teacher_mode(self):
        documented = "hidden intents are not modelled"
        self.assertIn(documented, search_view.ROOT_REFUSAL_CLASSES)
        # The real _decision against the Run root: a documented refusal plays the fallback (action 1) and is counted.
        harness = SearchHarness(refusal=FakeUnsupported(documented), decision=None)
        summary = harness.run(self.root / "documented", SearchHarness.args())
        self._searched(harness, harness.envs[0], {2, 3})
        run = _jsonl(self.root / "documented/runs.jsonl")[0]
        self.assertEqual((run["refused_roots"], run["refusal_classes"]), (4, {documented: 4}))
        self.assertEqual(run["roots"], {"policy": 3, "refused": 4})
        self.assertEqual(summary["aggregates"]["refusal_classes"], {documented: 4})
        # An undocumented refusal is a fault, exactly as in teacher mode: the worker raises and no summary is written.
        for name, args in (("search", SearchHarness.args()),
                           ("teacher", SearchHarness.args(search=None, combat_player=("teacher", "onemove-10x-v2"),
                                                          teachers=PROBE_TEACHERS))):
            with self.subTest(mode=name):
                harness = SearchHarness(refusal=FakeUnsupported("a brand new refusal class"), decision=None)
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(full.WorkerFault) as raised:
                    harness.run(self.root / f"undocumented-{name}", args)
                self.assertEqual(raised.exception.error_type, "scripts.neural.full_run_entry.RunFault")
                self.assertFalse((self.root / f"undocumented-{name}/summary.json").exists())

    def test_run_chunk_refuses_invalid_search_requests(self):
        """run_chunk refuses what main refuses, before it loads a teacher or a student or reaches the Gym."""
        base = dict(panel="selection-256", character="ironclad", smoke=False, runs=(0, 1), seed=1, parallel=1,
                    combat_player=("student", "/abs/train"), noncombat_player=full.NoncombatSpec(),
                    teachers=PROBE_TEACHERS, record_replay=False, search_player=("teacher", "t"),
                    search_kinds=("boss",))
        for message, change in (("checkpoint: or student:", {"combat_player": ("teacher", "t")}),
                                ("stage1", {"panel": "smoke",
                                            "noncombat_player": full.parse_noncombat_player("stage1:/abs/p")}),
                                ("--record-replay", {"record_replay": True}),
                                ("--search-kinds", {"search_kinds": None}),
                                ("--search-player needs --teachers", {"teachers": None})):
            with self.subTest(chunk=message), \
                    patch.object(full, "_check_gym", side_effect=AssertionError("gym reached")), \
                    patch.object(full.entry, "_teacher", side_effect=AssertionError("teacher loaded")), \
                    patch.object(full, "resolve_student", side_effect=AssertionError("student loaded")), \
                    self.assertRaisesRegex(ValueError, re.escape(message)):
                full.run_chunk(argparse.Namespace(**{**base, **change}), Path("/nonexistent/never-created"))

    def test_run_chunk_checks_the_gym_before_the_student(self):
        """The plan's order: _check_gym, then the student (which loads in the epoch _check_gym has required)."""
        class GymChecked(Exception):
            pass

        args = argparse.Namespace(panel="selection-256", character="ironclad", smoke=False, runs=(0, 1), seed=1,
                                  parallel=1, combat_player=("student", "/abs/train"),
                                  noncombat_player=full.NoncombatSpec(), teachers=None, record_replay=False)
        with patch.object(full, "_check_gym", side_effect=GymChecked), \
                patch.object(full, "resolve_student", side_effect=AssertionError("student loaded first")), \
                self.assertRaises(GymChecked):
            full.run_chunk(args, Path("/nonexistent/never-created"))

    def test_value_blend_teachers_are_refused(self):
        """Value-blend support in full runs is deferred to the round machinery: as the combat player
        (``teacher:<name>``) and as the search player it is refused right after loading, before the Gym."""
        value_teachers = ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-value.json"
        base = dict(panel="selection-256", character="ironclad", smoke=False, runs=(0, 1), seed=1, parallel=1,
                    noncombat_player=full.NoncombatSpec(), teachers=value_teachers, record_replay=False)
        for role, change in (("combat", {"combat_player": ("teacher", "value-s1-l100")}),
                             ("search", {"combat_player": ("checkpoint", "/fake"),
                                         "search_player": ("teacher", "value-s1-l050"),
                                         "search_kinds": ("boss",)})):
            with self.subTest(role=role), \
                    patch.object(full, "_check_gym", side_effect=AssertionError("gym reached")), \
                    patch.object(full.label, "checkpoint_sha256", return_value="fake"), \
                    self.assertRaisesRegex(ValueError, "value-blend"):
                full.run_chunk(argparse.Namespace(**{**base, **change}), Path("/nonexistent/never-created"))

    def test_search_decisions_use_the_teacher_seed_rule(self):
        harness = SearchHarness()
        harness.run(self.root / "pair", SearchHarness.args(runs=(0, 2), seed=11))
        searched = [decision for decision, fight in harness.owner.items() if fight in (2, 3)]
        expected = [full.label.derive_seed(11, index, decision) for index in (0, 1) for decision in searched]
        self.assertEqual([seed for _, seed in harness.calls], expected)
        alone = SearchHarness()
        alone.run(self.root / "alone", SearchHarness.args(runs=(1, 1), seed=11))
        self.assertEqual([seed for _, seed in alone.calls], expected[len(searched):])
        self.assertEqual(_jsonl(self.root / "alone/runs.jsonl"), _jsonl(self.root / "pair/runs.jsonl")[1:])
        self.assertEqual(_untimed(_jsonl(self.root / "alone/fights.jsonl")),
                         _untimed(_jsonl(self.root / "pair/fights.jsonl"))[4:])


class StudentSearchPlayerTests(unittest.TestCase):
    """``--search-player student:<dir>``: S1b plays the listed fight kinds by reflex (root ``policy``), the combat
    player every other fight; the teacher search player's outputs are unchanged."""

    # content_sha256 of the teacher search chunk's outputs below at the base revision (54d8e0d).
    TEACHER_GOLDEN = "a48f17c0bf3825540a12afacde802ebe95c185841548af1f3ea38fdd297f2d9d"

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_student_search_routing(self):
        harness = SearchHarness()
        summary = harness.run(self.root / "chunk", SearchHarness.args(search=("student", "/abs/s1b")))
        env = harness.envs[0]
        # The elite's and the boss's decisions are player 2's (action 1); the hallway's and the event's the combat
        # player's (action 0). No teacher decides anything.
        for decision, fight in harness.owner.items():
            self.assertEqual(env.actions[decision], 1 if fight in (2, 3) else 0, (decision, fight))
        self.assertEqual((harness.calls, harness.player.calls, len(harness.search_actor.calls)), ([], 3, 4))
        fights, runs = _jsonl(self.root / "chunk/fights.jsonl"), _jsonl(self.root / "chunk/runs.jsonl")
        self.assertEqual([(row["kind"], row["player"], row["roots"]) for row in fights],
                         [("hallway", "combat", {"policy": 2}), ("event", "combat", {"policy": 1}),
                          ("elite", "search", {"policy": 2}), ("boss", "search", {"policy": 2})])
        self.assertEqual((runs[0]["search_fights"], runs[0]["roots"]), (2, {"policy": 7}))
        provenance = summary["provenance"]
        self.assertEqual({key: provenance[key] for key in provenance if key.startswith("search_")}, {
            "search_player": "student:/abs/s1b", "search_kinds": ["elite", "boss"],
            "search_student": {"training_summary_sha256": "a" * 64, "checkpoint_sha256": "c" * 64,
                               "chosen_step": 2625, "chosen_name": "checkpoint-best",
                               "admission": {"route": "admitted", "seq": 3, "scope": "production"}}})
        self.assertNotIn("branch_refusal_fallback", provenance)  # the teacher's branch-refusal fallback only
        self.assertEqual((provenance["combat_player"], provenance["teacher"]), ("checkpoint", None))
        # The raw text reaches resolve_student; its verified receipt reaches the worker's actor cache.
        self.assertEqual(harness.resolved, [("/abs/s1b", {})])
        (context,) = {id(context): context for context in harness.search_contexts}.values()
        self.assertEqual((context.search_player, context.search_checkpoint, context.search_checkpoint_sha256,
                          context.student_template),
                         ("student:/abs/s1b", "/abs/s1b/checkpoint-best", "c" * 64, str(full.STUDENT_TEMPLATE)))
        harness.check_gym.assert_called_once_with(None)

    def test_run_chunk_refuses_student_search_requests(self):
        """run_chunk refuses what main refuses, before it loads a student or reaches the Gym."""
        base = dict(panel="selection-256", character="ironclad", smoke=False, runs=(0, 1), seed=1, parallel=1,
                    combat_player=("student", "/abs/s1"), noncombat_player=full.NoncombatSpec(), teachers=None,
                    record_replay=False, search_player=("student", "/abs/s1b"), search_kinds=("boss",))
        for message, change in (("takes no --teachers", {"teachers": PROBE_TEACHERS}),
                                ("checkpoint: or student:", {"combat_player": ("teacher", "t")}),
                                ("--record-replay", {"record_replay": True}),
                                ("stage1", {"panel": "smoke",
                                            "noncombat_player": full.parse_noncombat_player("stage1:/abs/p")})):
            with self.subTest(chunk=message), \
                    patch.object(full, "_check_gym", side_effect=AssertionError("gym reached")), \
                    patch.object(full, "resolve_student", side_effect=AssertionError("student loaded")), \
                    self.assertRaisesRegex(ValueError, re.escape(message)):
                full.run_chunk(argparse.Namespace(**{**base, **change}), Path("/nonexistent/never-created"))

    def test_student_search_actor_boundary(self):
        """Player 2 receives the bridged public ``CombatFrame`` and the legal list only (no observation, seed or
        record)."""
        from spire_learn.neural.contracts import _COMMON_VIEW_FINGERPRINT, BufferArray, CombatFrame

        frames = []

        class FrameBridge(FakeBridge):
            def __call__(self, dense):
                frame = CombatFrame({"action_mask": BufferArray("int8", (3,), bytes(dense["action_mask"]))},
                                    _COMMON_VIEW_FINGERPRINT)
                frames.append(frame)
                return dense, frame

        harness = SearchHarness(bridge=FrameBridge())
        harness.run(self.root / "chunk", SearchHarness.args(search=("student", "/abs/s1b"), seed=987654321))
        self.assertEqual(len(harness.search_actor.calls), 4)
        for args, kwargs in harness.search_actor.calls:
            self.assertEqual(kwargs, {})
            frame, legal = args
            self.assertIs(type(frame), CombatFrame)
            self.assertTrue(any(frame is seen for seen in frames))
            self.assertIs(type(legal), list)
            self.assertEqual(legal, [0, 1])
            self.assertTrue(all(type(action) is int for action in legal))
            self.assertNotIn("987654321", repr((frame, legal)))

    def test_teacher_search_unchanged(self):
        """The teacher search chunk's runs, fight rows, aggregates and provenance are the base revision's."""
        from spire_learn.neural.scenario_support import content_sha256

        harness = SearchHarness()
        summary = harness.run(self.root / "chunk", SearchHarness.args())
        provenance = {key: value for key, value in summary["provenance"].items()
                      if key not in NoSearchPlayerTests.UNPINNED}
        document = {"runs": _jsonl(self.root / "chunk/runs.jsonl"),
                    "fights": _untimed(_jsonl(self.root / "chunk/fights.jsonl")),
                    "aggregates": summary["aggregates"], "provenance": provenance,
                    "actions": harness.envs[0].actions, "calls": [seed for _, seed in harness.calls],
                    "player_calls": harness.player.calls}
        self.assertEqual(content_sha256(document), self.TEACHER_GOLDEN)
        self.assertEqual((harness.search_contexts, harness.resolved), ([], []))


class ActorRun(SearchRun):
    """A ``SearchRun`` the real ``_resources`` can build its bridge from."""

    def combat_observation_spec(self):
        return {}


def _template_mapping() -> str:
    return dict(full.student_model()[0].accepted_raw_mode_mappings)["standard-standalone"]


class VerifiedConsumerTests(unittest.TestCase):
    """DISTILL-10X M2 Task 3: in gym-1.2.9 the checkpoint a full run plays is the one its parent verified.

    The chunks run through ``main`` and the real ``_resources`` and ``CheckpointPlayer`` (``NativeWorld``: torch faked,
    every checkpoint check real); only the Gym, the compact view and the policy's moves are fakes."""

    def setUp(self):
        self.world = NativeWorld(self)
        self.out_root = self.world.root / "full-run"
        self.enterContext(patch.object(full, "OUTPUT_ROOT", self.out_root))
        self.enterContext(patch.dict(full._CACHE, clear=True))
        os.environ.pop("SPIRE_LEARN_RUNNER_OUTPUT", None)
        self.mapping = _template_mapping()
        self.envs = []
        self.outputs = 0

    def ff_identity(self):
        """The ``checkpoint:`` player's identity (``standard_ff_identity`` of the live mapping), with a ppo hash so the
        saved training metadata validates."""
        from spire_learn.neural.policy_player import standard_ff_identity
        from tests.unit.test_checkpoint import DISTILL_HASH

        identity = standard_ff_identity(full.label.MIXED_MODEL_CONFIG, self.mapping)
        return full.dataclasses.replace(identity, config_hashes={**identity.config_hashes, "ppo": DISTILL_HASH})

    def open_env(self, context):
        boundaries, _ = _fights_scenario(FOUR_KINDS)
        env = ActorRun(boundaries, (Boundary("map", floor=9).obs, "death"))
        self.envs.append(env)
        return env

    @contextlib.contextmanager
    def chunk_seams(self, mapping=None):
        """The Gym and view seams of ``main``/``run_chunk``/``_resources``; the actors and checkpoints stay real."""
        from spire_learn.neural.policy_player import CheckpointPlayer

        live = types.SimpleNamespace(rules_epoch="gym-1.2.9", standard_combat_fingerprint="fake")
        compact = {"fingerprint": "fake", "semantics": {"capacity_preset": "fake"}}
        self.check_gym = Mock(return_value=({}, "fake", live, self.mapping if mapping is None else mapping))
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(full, "_check_gym", self.check_gym))
            stack.enter_context(patch.object(full, "compact_descriptor", return_value=compact))
            stack.enter_context(patch.object(full.label, "_learner_state", return_value={"revision": "fake"}))
            stack.enter_context(patch.object(full, "_open_run_env", side_effect=self.open_env))
            stack.enter_context(patch.object(search_view, "_native_errors",
                                             return_value=(FakeUnsupported, FakeState, FakeFault)))
            stack.enter_context(patch("spire_learn.neural.schema.parse_combat_descriptor",
                                      return_value=types.SimpleNamespace(schema_fingerprint="s" * 64)))
            stack.enter_context(patch("spire_learn.neural.compact_bridge.CompactBridge",
                                      side_effect=lambda *args: FakeBridge()))
            stack.enter_context(patch.object(search_view, "View", side_effect=lambda compact: FakeView()))
            stack.enter_context(patch.object(full.label, "_turn_column", return_value=6))
            stack.enter_context(patch.object(CheckpointPlayer, "act", lambda player, frame, legal: legal[0]))
            yield

    def main(self, *players):
        self.outputs += 1
        output = self.out_root / f"chunk-{self.outputs}"
        argv = [*players, "--runs", "0:1", "--seed", "7", "--panel", "selection-256", "--output", str(output)]
        with self.chunk_seams(), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(full.main(argv), 0)
        return json.loads((output / "summary.json").read_text()), output

    def test_direct_checkpoint_no_open(self):
        student = self.world.student(identity=self.ff_identity())
        checkpoint = student / "checkpoint-best"
        hashed = []

        def hashing(path):
            hashed.append(os.fspath(path))
            raise AssertionError("a checkpoint directory was hashed by path")

        # An alias is refused by read_verified_checkpoint on its raw text; nothing under it is opened or hashed first.
        for name, alias in self.world.aliases(checkpoint).items():
            opened = []
            with self.subTest(alias=name), reader_spy("read_verified_checkpoint") as seen, \
                    open_spy(self.world.root, opened), \
                    patch.object(full.label, "checkpoint_sha256", hashing), \
                    patch.object(checkpoint_digest, "checkpoint_sha256", hashing), \
                    self.chunk_seams(), self.assertRaises(ei.NativeTrustError):
                full.main(["--combat-player", f"checkpoint:{alias}", "--runs", "0:1", "--seed", "7", "--panel",
                           "selection-256", "--output", str(self.out_root / f"alias-{name.replace(' ', '-')}")])
            self.assertEqual((seen, opened, hashed), ([alias], [], []))
            self.assertEqual(self.check_gym.call_count, 1)  # the dispatch point: after _check_gym
        self.assertFalse(self.out_root.exists())
        # A valid path: the raw text reaches the reader and the actor; the receipt is the verified digest.
        with patch.object(full.label, "checkpoint_sha256", hashing):
            summary, _ = self.main("--combat-player", f"checkpoint:{checkpoint}")
        receipt = summary["provenance"]["checkpoint"]
        self.assertEqual(set(receipt), {"sha256", "files"})
        self.assertEqual(receipt, checkpoint_sha256(checkpoint))
        ((path, kwargs),) = self.world.built
        self.assertEqual(path, str(checkpoint))
        self.assertIs(type(kwargs["expected_checkpoint_sha256"]), str)
        (loaded,) = self.world.loaded
        self.assertEqual({kwargs["expected_checkpoint_sha256"], receipt["sha256"], loaded.checkpoint_sha256},
                         {receipt["sha256"]})
        self.assertEqual(hashed, [])

    def test_historical_paths_unchanged(self):
        """A gym-1.2.8 ``checkpoint:`` keeps today's resolution, hash and actor path (no expected digest)."""
        old_mapping = self.mapping.replace("+gym-1.2.9", "+gym-1.2.8")
        hashed = []

        def hashing(path):
            hashed.append(path)
            return {"sha256": "h" * 64, "files": {}}

        harness = SearchHarness()
        relative = "artifacts/old/../old/checkpoint"
        contexts = []

        def resources(context, env):
            contexts.append(context)
            return (FakeBridge(), FakeView(), NoncombatHeuristic(DESCRIPTOR, CardPriority.load(
                ROOT / full.PRIORITY_PATH)), FakePlayer(), 6)

        live = types.SimpleNamespace(rules_epoch="gym-1.2.8", standard_combat_fingerprint="fake")
        with patch.object(full, "_check_gym", return_value=({}, "fake", live, old_mapping)), \
                patch.object(full, "compact_descriptor",
                             return_value={"fingerprint": "fake", "semantics": {"capacity_preset": "fake"}}), \
                patch.object(full.label, "checkpoint_sha256", side_effect=hashing), \
                patch.object(full.label, "_learner_state", return_value={"revision": "fake"}), \
                patch.object(full, "_resources", side_effect=resources), \
                patch.object(full, "_open_run_env", side_effect=harness.open_env), \
                patch.object(full.ei, "read_verified_checkpoint", side_effect=AssertionError("verified reader")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(full.main(["--combat-player", f"checkpoint:{relative}", "--runs", "0:1", "--seed", "7",
                                        "--panel", "selection-256", "--output", str(self.out_root / "old")]), 0)
        resolved = str((full._ROOT / relative).resolve())
        self.assertEqual(hashed, [Path(resolved)])
        (context,) = {id(context): context for context in contexts}.values()
        self.assertEqual((context.checkpoint, context.checkpoint_sha256, context.mapping),
                         (resolved, None, old_mapping))

    def test_receipts_are_the_loaded_bytes(self):
        """The full-run summary's checkpoint receipts (combat and search players) are the digests of the bytes the
        actors loaded, never a second read."""
        combat = self.world.student()
        search = self.world.student("artifacts/development/neural-combat/distill/other/train")
        with patch.object(full.label, "checkpoint_sha256", side_effect=AssertionError("hashed by path")):
            summary, output = self.main("--combat-player", f"student:{combat}", "--search-player", f"student:{search}",
                                        "--search-kinds", "elite,boss")
        provenance = summary["provenance"]
        self.assertEqual(provenance["checkpoint"], checkpoint_sha256(combat / "checkpoint-best"))
        built = {path: kwargs["expected_checkpoint_sha256"] for path, kwargs in self.world.built}
        loaded = [item.checkpoint_sha256 for item in self.world.loaded]
        self.assertEqual(built, {f"{combat}/checkpoint-best": provenance["checkpoint"]["sha256"],
                                 f"{search}/checkpoint-best": provenance["search_student"]["checkpoint_sha256"]})
        self.assertEqual(loaded, list(built.values()))
        self.assertEqual(provenance["search_student"]["checkpoint_sha256"],
                         checkpoint_sha256(search / "checkpoint-best")["sha256"])
        self.assertEqual(provenance["search_student"]["admission"], {"route": "admitted", "seq": 2,
                                                                      "scope": "production"})
        self.assertEqual([row["player"] for row in _jsonl(output / "fights.jsonl")],
                         ["combat", "combat", "search", "search"])

    def test_s3_projection_admits_different_students(self):
        """The writer's ``provenance.student`` keeps its pre-M2 projection (the verified digests travel in the top-level
        ``provenance.checkpoint`` and the actor handoff only), so the S3 gates' play comparison still admits two
        correctly pinned arms with different combat students (S3-COMBAT, S3-CYCLE, S3-FINAL)."""
        from scripts.neural import run_gates

        first = self.world.student()
        second = self.world.student("artifacts/development/neural-combat/distill/other/train")
        provenances = [self.main("--combat-player", f"student:{student}")[0]["provenance"]
                       for student in (first, second)]
        for provenance, student in zip(provenances, (first, second)):
            self.assertEqual(set(provenance["student"]),
                             {"training_output", "training_summary_sha256", "chosen_step", "chosen_name", "checkpoint",
                              "tied_steps", "final_step", "identity", "template", "template_sha256"})
            self.assertEqual(provenance["checkpoint"], checkpoint_sha256(student / "checkpoint-best"))
        self.assertNotEqual(provenances[0]["student"]["training_summary_sha256"],
                            provenances[1]["student"]["training_summary_sha256"])
        play = [run_gates._play_identity(provenance, combat_may_differ=True) for provenance in provenances]
        self.assertEqual(play[0], play[1])
        self.assertNotEqual(*(run_gates._play_identity(provenance, combat_may_differ=False)
                              for provenance in provenances))

    def test_actor_refuses_snapshot_change(self):
        """``model.pt`` swapped between the parent's resolution and the worker actor's construction is refused, and
        no summary is written with the parent's receipt; so is a receipt other than the bytes the actor reads."""
        real = full.resolve_student
        for name, change in (("swapped model.pt", "swap"), ("another receipt", "receipt")):
            student = self.world.student(f"artifacts/development/neural-combat/distill/{change}/train")

            def resolve(directory, *args, change=change, student=student, **kwargs):
                record = real(directory, *args, **kwargs)
                if change == "swap":
                    model = student / "checkpoint-best" / "model.pt"
                    model.write_bytes(model.read_bytes() + b" ")
                    return record
                return {**record, "checkpoint_sha256": "0" * 64}

            self.outputs += 1
            output = self.out_root / f"chunk-{self.outputs}"
            with self.subTest(change=name), patch.object(full, "resolve_student", side_effect=resolve), \
                    self.chunk_seams(), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(full.WorkerFault) as raised:
                full.main(["--combat-player", f"student:{student}", "--runs", "0:1", "--seed", "7", "--panel",
                           "selection-256", "--output", str(output)])
            self.assertEqual(raised.exception.error_type, "spire_learn.neural.epoch_import.NativeTrustError")
            self.assertFalse((output / "summary.json").exists())
            self.assertEqual(self.world.loaded, [])  # no tensors loaded from either snapshot

    def test_cli_paths_refuse_aliases(self):
        """``--combat-player student:``, ``checkpoint:`` and ``--search-player student:`` reach the readers verbatim."""
        student = self.world.student()
        cases = []
        for name, alias in self.world.aliases(student).items():
            cases.append((name, "read_verified_student", alias, ["--combat-player", f"student:{alias}"]))
            cases.append((name, "read_verified_student", alias,
                          ["--combat-player", f"student:{student}", "--search-player", f"student:{alias}",
                           "--search-kinds", "boss"]))
        for name, alias in self.world.aliases(student / "checkpoint-best").items():
            cases.append((name, "read_verified_checkpoint", alias, ["--combat-player", f"checkpoint:{alias}"]))
        for index, (name, reader, alias, players) in enumerate(cases):
            with self.subTest(alias=name, players=players[:2]), reader_spy(reader) as seen, self.chunk_seams(), \
                    self.assertRaises(ei.NativeTrustError):
                full.main([*players, "--runs", "0:1", "--seed", "7", "--panel", "selection-256", "--output",
                           str(self.out_root / f"alias-{index}")])
            self.assertEqual(seen[-1], alias)
        self.assertEqual(self.world.built, [])


class PolicyScopeThreadingTests(unittest.TestCase):
    """``--policy-scope`` reaches the chunk-start check and every worker's Stage-2 load (preflight C13)."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="full-run-scope-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_policy_scope_threads_to_the_chunk_check_and_the_worker(self):
        spec = full.dataclasses.replace(full.parse_noncombat_player(f"stage2:/abs/policy,sha={'a' * 64}"),
                                        scope="smoke")
        # The chunk-start check: run_chunk passes the spec's scope to _stage2_provenance.
        args = types.SimpleNamespace(panel="selection-256", round=None, character="ironclad", smoke=False,
                                     runs=(0, 1), seed=2026120101, parallel=1, combat_player=("checkpoint", "/fake"),
                                     noncombat_player=spec, priority=ROOT / full.PRIORITY_PATH, teachers=None)
        live = types.SimpleNamespace(rules_epoch="gym-1.2.9", standard_combat_fingerprint="fake")
        with patch.object(full, "_check_gym", return_value=({}, "0" * 40, live, None)), \
                patch.object(full.label, "checkpoint_sha256", return_value="fake"), \
                patch.object(full, "_stage2_provenance", side_effect=AssertionError("stage2 checked")) as check, \
                self.assertRaisesRegex(AssertionError, "stage2 checked"):
            full.run_chunk(args, self.root / "never")
        self.assertEqual(check.call_args.kwargs, {"expected_epoch": "gym-1.2.9", "scope": "smoke"})
        self.assertFalse((self.root / "never").exists())
        # The worker's player: Stage2Player (and so its cached loader) gets the same scope.
        context = types.SimpleNamespace(noncombat=spec, round_index=9, rules_epoch="gym-1.2.9")
        env = types.SimpleNamespace(observation_spec=lambda: {})
        with patch("spire_learn.neural.stage2_player.Stage2Player") as player, \
                patch("spire_learn.neural.run_record.RunObservationReader"):
            full.noncombat_player(context, None, env=env, research_seed=1, run_index=2)
        self.assertEqual(player.call_args.kwargs["scope"], "smoke")
        self.assertEqual(player.call_args.kwargs["expected_epoch"], "gym-1.2.9")
        # The default spec is production; the cached loader keys on the scope.
        self.assertEqual(full.parse_noncombat_player("heuristic").scope, "production")
        import inspect

        from spire_learn.neural import stage2_player
        for function in (stage2_player.stage2_summary, stage2_player.load_stage2_policy.__wrapped__,
                         stage2_player.Stage2Player, full._stage2_provenance):
            with self.subTest(function=function.__qualname__):
                self.assertEqual(inspect.signature(function).parameters["scope"].default, "production")


if __name__ == "__main__":
    unittest.main()
