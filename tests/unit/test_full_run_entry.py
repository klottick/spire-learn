"""The full-run harness's stdlib parts: the run panel, the priority list pin, Ruling J and counted fallbacks."""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from scripts.neural import full_run_entry as full
from spire_learn.neural import search_view
from spire_learn.neural.config import model_config_hash
from spire_learn.neural.cases import environment_seed_for
from spire_learn.neural.noncombat_heuristic import CardPriority, Choice, NoncombatHeuristic, RoomFlags
from spire_learn.neural.standard_stream import PANEL_SEED_OFFSET
from tests.unit.test_noncombat_heuristic import DESCRIPTOR, Boundary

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
        with patch.object(full.label, "_file_sha256", return_value="sha"):
            full_arm = full._stage1_provenance(full.parse_noncombat_player("stage1:/abs/p"), "selection-256")
            card = full._stage1_provenance(full.parse_noncombat_player("stage1:/abs/p,arm=card-only"), "final-512")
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
            "policy_summary_sha256": "test-sha", "logp": None, "sampled": False}])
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
        record = full.resolve_student(str(root))
        self.assertEqual(record["checkpoint"], str(root / "checkpoint-best"))
        self.assertEqual(record["training_summary_sha256"],
                         hashlib.sha256((root / "summary.json").read_bytes()).hexdigest())

    def test_faults_raise(self):
        with self.assertRaises(OSError):
            full.resolve_student(str(self.enterContext(tempfile.TemporaryDirectory())))  # no summary.json
        root = self._directory()
        wrong = json.loads((root / "summary.json").read_text())["identity"]
        for key, value in (("objective_id", "spire-learn-combat-winloss-v1"), ("model_id", "other-family"),
                           ("config_hashes", {"model": "0" * 64})):
            with self.subTest(key=key):
                bad = self._directory(identity={**wrong, key: value})
                with self.assertRaises(ValueError):
                    full.resolve_student(str(bad))
        with self.assertRaises(ValueError):
            full.resolve_student(str(self._directory(status="running")))
        with self.assertRaises(ValueError):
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


if __name__ == "__main__":
    unittest.main()
