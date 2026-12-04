"""Stage 2 dispatch, sampling and row capture without torch or Gym."""

import argparse
import ast
import inspect
import hashlib
import json
import math
import tempfile
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.neural import full_run_entry as full
from spire_learn.neural.noncombat_heuristic import CardPriority, Choice, NoncombatHeuristic
from spire_learn.neural.run_policy_features import ALL_TYPES
from spire_learn.neural.run_record import MECHANICAL, Decision, Mechanical, Option, RunObservationReader, RunRecordError, RunStateRecord, Stage2Error
from spire_learn.neural import stage2_player
from spire_learn.neural.gym_contracts import LEGACY_RUN_POLICY_EPOCH, PINNED_CONTRACT
from spire_learn.neural.stage1_player import Stage1Player
from tests.unit.test_run_record_stage2 import Boundary as PublicBoundary
from tests.unit.test_stage1_player import FakeScorer, campfire, legal, player as stage1_player, treasure
from tests.unit.test_full_run_entry import (
    Boundary, DESCRIPTOR, ROOT, FakeBridge, FakePlayer, FakeView, ScriptedRun, _lifecycle,
)


# The live epoch the fake player loads under; summaries without ``rules_epoch`` are gym-1.2.4 (LEGACY).
EPOCH = PINNED_CONTRACT.rules_epoch
LEGACY = LEGACY_RUN_POLICY_EPOCH
RECORD = RunStateRecord("ironclad", 20, 1, 1, 50, 80, 99, (), (), (), (False,) * 3, boss="slime_boss")
OPTIONS = (Option("card", "bash", action=1), Option("skip", "skip", action=0))


def scores(record, options, kind):
    return [float(option.kind == "card") + record.floor + len(kind) for option in options], [0.0] * 3


class Stage2Tests(unittest.TestCase):
    def player(self, *, sample=True, index=0):
        scorer = SimpleNamespace(vocab=SimpleNamespace(bosses=("slime_boss",)), scores_and_value=scores)
        with patch.object(stage2_player, "load_stage2_policy", return_value=scorer):
            player = stage2_player.Stage2Player(
                Path("/policy"), expected_summary_sha256="a" * 64, sample=sample,
                research_seed=2026120201, round=63, run_index=index, expected_epoch=EPOCH)
        player.reader = Mock()
        player.reader.decision.return_value = Decision("card_reward", RECORD, OPTIONS)
        return player

    def test_sampling_deterministic_per_run(self):
        def stream(index):
            player = self.player(index=index)
            stream = []
            for floor in range(1, 65):
                player.reader.decision.return_value = Decision("card_reward", replace(RECORD, floor=floor), OPTIONS)
                stream.append(player.choose(None, [0, 1], None).action)
            return stream

        self.assertEqual(stream(0), stream(0))
        self.assertNotEqual(stream(0), stream(1))

    def test_stage2_non_progress_guard(self):
        original = Decision("card_reward", RECORD, OPTIONS)
        for interruption in (Mechanical("single", 0), replace(original, type="map"),
                             replace(original, record=replace(RECORD, hp=49)),
                             replace(original, options=OPTIONS[::-1])):
            with self.subTest(interruption=interruption):
                player = self.player()
                for _ in range(50):
                    player.choose(None, [0, 1], None)
                player.reader.decision.return_value = interruption
                player.choose(None, [0, 1], None)
                player.reader.decision.return_value = original
                for _ in range(50):
                    player.choose(None, [0, 1], None)
                with self.assertRaisesRegex(Stage2Error, "card_reward"):
                    player.choose(None, [0, 1], None)
                self.assertIsNone(player.last)

    def test_sampling_rng_never_reads_env_seed(self):
        tree = ast.parse(Path(stage2_player.__file__).read_text())
        parameters = inspect.signature(stage2_player.Stage2Player).parameters
        self.assertEqual({name for name in parameters if "seed" in name}, {"research_seed"})
        self.assertFalse(any("env_seed" in node.id for node in ast.walk(tree) if isinstance(node, ast.Name)))
        source = ast.parse(inspect.getsource(full.noncombat_player))
        call, = [node for node in ast.walk(source) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "Stage2Player"]
        self.assertEqual(ast.unparse(next(kw.value for kw in call.keywords if kw.arg == "research_seed")),
                         "research_seed")
        self.assertNotIn("job.seed", ast.unparse(ast.parse(inspect.getsource(full.play_run))).split("env.reset")[0])

    def test_logp_matches_softmax(self):
        player = self.player()
        player.choose(None, [0, 1], None)
        row = player.last
        logits = row["scores"]
        self.assertAlmostEqual(row["logp"], logits[row["chosen"]] - math.log(sum(map(math.exp, logits))))
        self.assertTrue(row["sampled"])

    def test_argmax_ties_lowest(self):
        player = self.player(sample=False)
        player.scorer.scores_and_value = lambda *args: ([2.0, 2.0], [0.0] * 3)
        self.assertEqual(player.choose(None, [0, 1], None).action, 0)
        self.assertFalse(player.last["sampled"])
        self.assertIsNone(player.last["logp"])

    def test_scoring_refuses_hidden_or_unknown_boss(self):
        player = self.player()
        for boss in ("boss_hidden", "guardian"):
            with self.subTest(boss=boss):
                player.reader.decision.return_value = Decision("card_reward", replace(RECORD, boss=boss), OPTIONS)
                with self.assertRaisesRegex(Stage2Error, "cannot score boss"):
                    player.choose(None, [0, 1], None)
                self.assertIsNone(player.last)

    def test_stage2_provenance_checks_pin_and_mode(self):
        data = json.dumps({"architecture": "run-policy-arch-v4", "provenance": {"round": 62}}).encode()
        sha = hashlib.sha256(data).hexdigest()
        spec = full.parse_noncombat_player(f"stage2:/policy,sha={sha},sample=on")
        self.assertEqual(spec.describe(), {"kind": "stage2", "policy": "/policy", "sample": True})
        self.assertFalse(full.parse_noncombat_player(f"stage2:/policy,sha={sha}").sample)
        with self.assertRaises(argparse.ArgumentTypeError):
            full.parse_noncombat_player("stage2:/policy,sample=on")
        with patch.object(Path, "read_bytes", return_value=data):
            evidence = full._stage2_provenance(spec, 63, 2026120201, expected_epoch=LEGACY)
            self.assertEqual(evidence["policy_summary_sha256"], sha)
            self.assertEqual(evidence["round"], 63)
            self.assertEqual(evidence["policy_round"], 62)
            self.assertTrue(evidence["sample"])
            self.assertRegex(evidence["mechanical_set_sha256"], r"^[a-f0-9]{64}$")
            with self.assertRaisesRegex(Stage2Error, "SHA-256"):
                full._stage2_provenance(replace(spec, summary_sha256="0" * 64), 63, 2026120201,
                                        expected_epoch=LEGACY)

    def test_stage2_provenance_policy_round(self):
        # A selection panel has no panel round; the policy's own round is recorded separately.
        def evidence(provenance):
            data = json.dumps({"architecture": "run-policy-arch-v4", "provenance": provenance}).encode()
            spec = full.parse_noncombat_player(f"stage2:/policy,sha={hashlib.sha256(data).hexdigest()}")
            with patch.object(Path, "read_bytes", return_value=data):
                return full._stage2_provenance(spec, None, 2026120101, expected_epoch=LEGACY)

        recorded = evidence({"round": 8})
        self.assertEqual((recorded["round"], recorded["policy_round"]), (0, 8))
        for provenance in ({}, {"round": None}, {"round": True}, {"round": -1}, {"round": "8"}):
            with self.subTest(provenance=provenance), self.assertRaisesRegex(Stage2Error, "round"):
                evidence(provenance)

    def test_row_replay_reproduces_scores(self):
        player = self.player()
        player.choose(None, [0, 1], None)
        row = player.last
        record = RunStateRecord.from_json(row["record"])
        options = [Option.from_json(option) for option in row["options"]]
        logits, _ = scores(record, options, row["type"])
        for expected, actual in zip(row["scores"], logits, strict=True):
            self.assertAlmostEqual(expected, actual, delta=1e-6)

    def play(self, player, kind, count):
        boundary = Boundary("rewards", floor=2)
        boundary.choose("proceed")
        boundary.choose("proceed")
        lifecycle = {"obs": None, "info": _lifecycle(active=False, entered=0, settled=0)}
        env = ScriptedRun([(boundary.obs, lifecycle)] * count, (boundary.obs, "death"))
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
        context = full.PlayContext("checkpoint", None, "fake", None, "fake", "fake", panel="stage2-train",
                                   round_index=63, noncombat=full.NoncombatSpec(kind=kind), policy_summary_sha256="a" * 64)
        with (patch.object(full, "_resources", return_value=(FakeBridge(), FakeView(), heuristic, FakePlayer(), 6)),
              patch.object(full, "noncombat_player", return_value=player)):
            return full.play_run(env, full.RunJob(0, 1, "run-000", 2026120201), context)

    def test_rule_played_zero(self):
        player = self.player()
        decisions = [*(Mechanical(name, 0) for name in sorted(MECHANICAL)),
                     *(Decision(kind, RECORD, OPTIONS) for kind in ALL_TYPES)]
        player.reader.decision.side_effect = decisions
        result = self.play(player, "stage2", len(decisions))
        self.assertEqual(result["run"]["rule_played"], 0)
        self.assertEqual(result["run"]["mechanical"], len(MECHANICAL))
        self.assertEqual(result["run"]["fallback_total"], 0)
        self.assertEqual([row["type"] for row in result["policy_decisions"]], list(ALL_TYPES))

    def test_emerald_virtual_skip_keeps_potion_claim(self):
        b = PublicBoundary("rewards")
        emerald = b.offer(0, "emerald")
        potion = b.offer(1, "potion", potion_kind=1)
        proceed = b.offer(2, "proceed")
        player = self.player()
        player.reader = RunObservationReader(b.descriptor)
        player.scorer.scores_and_value = lambda record, options, kind: (
            [-1000.0 if option.kind == "key" or (option.kind == "skip" and kind == "potion_reward") else 0.0
             for option in options], [0.0] * 3)
        choice = player.choose(b.obs, [emerald, potion, proceed], None)
        self.assertEqual((choice.action, choice.rule), (potion, "policy:potion_reward"))
        self.assertEqual(player.last_virtual["type"], "emerald_reward")
        self.assertEqual(player.last_virtual["options"][player.last_virtual["chosen"]]["kind"], "skip")
        self.assertEqual(player.last_virtual["logp"], 0.0)
        self.assertTrue(player.last_virtual["sampled"])
        self.assertEqual(player.choose(b.obs, [emerald, proceed], None).action, proceed)
        self.assertIsNone(player.last_virtual)
        b.set("context", floor=4)
        player.choose(b.obs, [emerald, proceed], None)
        self.assertEqual(player.last_virtual["type"], "emerald_reward")

    def test_campfire_key_override_clone_preserves_stage1_row_and_summary(self):
        b = campfire()
        scorer = FakeScorer({"smith": 1.0})
        legacy, cloning = stage1_player(scorer=scorer), stage1_player(scorer=scorer)
        with patch.object(legacy, "_record_clone"):
            expected = legacy.choose(b.obs, legal(b), full.RoomFlags())
        choice = cloning.choose(b.obs, legal(b), full.RoomFlags())
        self.assertEqual(choice, expected)
        self.assertEqual(cloning.last, legacy.last)
        self.assertEqual(cloning.summary(), legacy.summary())
        self.assertEqual(cloning.clone_unrouted, 0)
        row = cloning.last_clone
        self.assertTrue(row["clone"])
        self.assertEqual((row["type"], row["rule"]), ("campfire", "key-override:campfire"))
        self.assertEqual((row["options"][row["chosen"]]["kind"], row["options"][row["chosen"]]["ident"]),
                         ("key", "ruby"))

    def test_stage1_clone_chunk_preserves_policy_rows_and_summary(self):
        b = campfire()
        legacy, cloning = stage1_player(), stage1_player()
        legacy_choose, cloning_choose = legacy.choose, cloning.choose
        with (patch.object(legacy, "_record_clone"),
              patch.object(legacy, "choose", side_effect=lambda *_: legacy_choose(b.obs, legal(b), full.RoomFlags())),
              patch.object(cloning, "choose", side_effect=lambda *_: cloning_choose(b.obs, legal(b), full.RoomFlags()))):
            expected = self.play(legacy, "stage1", 1)
            actual = self.play(cloning, "stage1", 1)
        self.assertEqual(actual["policy_decisions"], expected["policy_decisions"])
        self.assertEqual(actual["run"], expected["run"])

        args = argparse.Namespace(panel="stage2-train", round=63, character="ironclad", smoke=False,
                                  runs=(0, 1), seed=2026120201, parallel=1, combat_player=("checkpoint", "/fake"),
                                  noncombat_player=full.parse_noncombat_player("stage1:/policy"),
                                  priority=ROOT / full.PRIORITY_PATH, teachers=None)
        live = SimpleNamespace(rules_epoch="fake", standard_combat_fingerprint="fake")
        compact = {"fingerprint": "fake", "semantics": {"capacity_preset": "fake"}}
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(full, "_check_gym", return_value=({}, "fake", live, None)),
              patch.object(full, "compact_descriptor", return_value=compact),
              patch.object(full.label, "checkpoint_sha256", return_value="fake"),
              patch.object(full, "_stage1_provenance", return_value={"policy_summary_sha256": "a" * 64}),
              patch.object(full, "_results", return_value=iter([actual]))):
            output = Path(directory) / "chunk"
            full.run_chunk(args, output)
            policy_row = json.loads((output / "policy_decisions.jsonl").read_text())
            clone_row = json.loads((output / "clone_decisions.jsonl").read_text())
        self.assertEqual([policy_row], expected["policy_decisions"])
        self.assertEqual([clone_row], actual["clone_decisions"])
        self.assertEqual((clone_row["partition"], clone_row["round"], clone_row["return_before"],
                          clone_row["policy_summary_sha256"], clone_row["record"]),
                         ("train", 63, 0.0, "a" * 64, policy_row["record"]))

    def test_sapphire_and_emerald_rule_choices_are_cloned(self):
        sapphire = treasure()
        emerald = PublicBoundary("rewards")
        emerald.offer(0, "emerald")
        emerald.offer(1, "proceed")
        for boundary, legal_actions, expected in (
                (sapphire, legal(sapphire), "sapphire"), (emerald, [0, 1], "emerald")):
            with self.subTest(key=expected):
                player = stage1_player()
                if expected == "emerald":
                    player.reader = RunObservationReader(emerald.descriptor)
                player.choose(boundary.obs, legal_actions, full.RoomFlags())
                row = player.last_clone
                self.assertEqual(row["options"][row["chosen"]]["ident"], expected)
                self.assertEqual(player.clone_unrouted, 0)

    def test_clone_unrouted_counted(self):
        reader = Mock()
        reader.reward_choices.return_value = []
        reader.decision_type.return_value = None
        reader.decision.side_effect = [Stage2Error("unclassified"), *[Mechanical("proceed", 0)] * 3]
        heuristic = Mock()
        heuristic.choose.return_value = Choice(0, "event:first")
        player = Stage1Player(reader, heuristic, None, None, None, arm="card-only", keys=True)
        result = self.play(player, "stage1", 4)
        self.assertEqual(result["run"]["clone_unrouted"], 1)
        self.assertEqual(result["policy_decisions"], [])
        self.assertEqual(result["clone_decisions"], [])
        self.assertEqual(result["run"]["decisions"], 4)

    def test_clone_emits_emerald_at_mechanical_boundary(self):
        boundary = PublicBoundary("rewards")
        boundary.offer(0, "gold")
        emerald = boundary.offer(1, "emerald")
        boundary.offer(2, "proceed")
        player = stage1_player()
        player.reader = RunObservationReader(boundary.descriptor)
        choice = player.choose(boundary.obs, [0, 1, 2], full.RoomFlags())
        self.assertEqual((choice.action, choice.rule), (emerald, "key:emerald-reward"))
        self.assertEqual(player.last_clone, {
            "type": "emerald_reward", "record": player.reader.record(boundary.obs).to_json(),
            "options": [Option("key", "emerald", action=emerald).to_json(), Option("skip", "skip").to_json()],
            "chosen": 0, "rule": choice.rule, "scores": None, "clone": True,
        })
        self.assertEqual(player.clone_divergent, {})

    def test_emerald_clone_record_error_is_unrouted(self):
        boundary = PublicBoundary("rewards")
        boundary.offer(0, "gold")
        emerald = boundary.offer(1, "emerald")
        boundary.offer(2, "proceed")
        player = stage1_player()
        player.reader = RunObservationReader(boundary.descriptor)
        record = player.reader.record(boundary.obs)
        with patch.object(player.reader, "record", side_effect=[record, RunRecordError("missing field")]):
            choice = player.choose(boundary.obs, [0, 1, 2], full.RoomFlags())
        self.assertEqual((choice.action, choice.rule), (emerald, "key:emerald-reward"))
        self.assertEqual(player.last["record"], record.to_json())
        self.assertIsNone(player.last_clone)
        self.assertEqual(player.clone_unrouted, 1)

    def test_clone_divergent_counts(self):
        reader = Mock()
        reader.reward_choices.return_value = []
        reader.decision_type.return_value = None
        reader.decision.side_effect = [Mechanical("gold", 1), Mechanical("gold", 0),
                                       Decision("card_reward", RECORD, (OPTIONS[0],))]
        heuristic = Mock()
        heuristic.choose.return_value = Choice(0, "rewards:gold")
        player = Stage1Player(reader, heuristic, None, None, None, arm="card-only", keys=True)
        result = self.play(player, "stage1", 3)
        expected = {"gold": 1, "card_reward": 1}
        self.assertEqual(result["run"]["clone_divergent"], expected)
        aggregates = full._aggregate([result["run"]])
        self.assertEqual(aggregates["clone_divergent"], expected)

    def test_virtual_emerald_counted(self):
        player = self.player()
        player.scorer.scores_and_value = lambda *_: ([-1000.0, 0.0], [0.0] * 3)
        emerald = Decision("emerald_reward", RECORD, (Option("key", "emerald", action=1), Option("skip", "skip")))
        player.reader.decision.side_effect = [emerald, Mechanical("proceed", 0)]
        result = self.play(player, "stage2", 1)
        run = result["run"]
        self.assertTrue(result["policy_decisions"][0]["virtual"])
        self.assertEqual(run["heuristic_rules"]["policy:emerald_reward"], 1)
        self.assertEqual(run["rule_played"], 0)
        self.assertEqual(full._aggregate([run])["heuristic_rules"]["policy:emerald_reward"], 1)
