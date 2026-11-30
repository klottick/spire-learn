"""Stage 2 dispatch, sampling and row capture without torch or Gym."""

import argparse
import ast
import inspect
import hashlib
import json
import math
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.neural import full_run_entry as full
from spire_learn.neural.noncombat_heuristic import CardPriority, Choice, NoncombatHeuristic
from spire_learn.neural.run_policy_features import ALL_TYPES
from spire_learn.neural.run_record import MECHANICAL, Decision, Mechanical, Option, RunStateRecord, Stage2Error
from spire_learn.neural import stage2_player
from spire_learn.neural.stage1_player import Stage1Player
from tests.unit.test_full_run_entry import Boundary, DESCRIPTOR, ROOT, FakeBridge, FakePlayer, FakeView, ScriptedRun, _lifecycle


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
                research_seed=2026120201, round=63, run_index=index)
        player.reader = Mock()
        player.reader.decision.return_value = Decision("card_reward", RECORD, OPTIONS)
        return player

    def test_sampling_deterministic_per_run(self):
        def stream(index):
            player = self.player(index=index)
            return [player.choose(None, [0, 1], None).action for _ in range(64)]

        self.assertEqual(stream(0), stream(0))
        self.assertNotEqual(stream(0), stream(1))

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
        data = json.dumps({"architecture": "run-policy-arch-v4"}).encode()
        sha = hashlib.sha256(data).hexdigest()
        spec = full.parse_noncombat_player(f"stage2:/policy,sha={sha},sample=on")
        self.assertEqual(spec.describe(), {"kind": "stage2", "policy": "/policy", "sample": True})
        self.assertFalse(full.parse_noncombat_player(f"stage2:/policy,sha={sha}").sample)
        with self.assertRaises(argparse.ArgumentTypeError):
            full.parse_noncombat_player("stage2:/policy,sample=on")
        with patch.object(Path, "read_bytes", return_value=data):
            evidence = full._stage2_provenance(spec, 63, 2026120201)
            self.assertEqual(evidence["policy_summary_sha256"], sha)
            self.assertEqual(evidence["round"], 63)
            self.assertTrue(evidence["sample"])
            self.assertRegex(evidence["mechanical_set_sha256"], r"^[a-f0-9]{64}$")
            with self.assertRaisesRegex(Stage2Error, "SHA-256"):
                full._stage2_provenance(replace(spec, summary_sha256="0" * 64), 63, 2026120201)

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
                                   round_index=63, noncombat=full.NoncombatSpec(kind=kind))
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
        self.assertEqual(result["run"]["decisions"], 4)
