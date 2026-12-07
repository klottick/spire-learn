"""Stage 2 checkpoint round-trip and four sampled Gym v1.2.8 runs, repeated in-process."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.integration.test_full_run_native import (
    POLICY, POLICY_SUMMARY_SHA256, ROOT, S1_STUDENT, _output_parent, _require_inputs,
)


# Fixed smoke vocabulary. Names beyond this fixture list use the v4 unknown ID.
NEW_NAMES = (
    "monster", "elite", "rest", "shop", "treasure", "question", "event", "boss", "purge", "leave",
    "THREE_CARDS:NONE", "THREE_ENEMY_KILL:NONE", "TEN_PERCENT_HP_BONUS:NONE", "BOSS_RELIC:NONE",
    "bash", "confirm", "cancel", "fire_potion", "discard:fire_potion", "emerald",
)


@unittest.skipUnless(os.environ.get("SPIRE_LEARN_RUN_NATIVE_INTEGRATION") == "1", "runtime container only")
class Stage2NativeTests(unittest.TestCase):
    def test_stage2_native(self):
        from spire_lab import _native
        from scripts.neural import full_run_entry as full
        from spire_learn.neural.gym_contracts import LEGACY_RUN_POLICY_EPOCH  # this test's gym-1.2.4 policies
        from spire_learn.neural.noncombat_heuristic import POTION_VERBS
        from spire_learn.neural.run_policy import (
            ARCHITECTURE_V4, SUMMARY, RunPolicyPlayerModel, load_run_policy, save_run_policy_v4,
            sha256_file, transfer_from_v3,
        )
        from spire_learn.neural.run_policy_features import ALL_TYPES, extend_vocab
        from spire_learn.neural.run_record import OPTION_KINDS, Option, RunStateRecord

        _require_inputs(self, S1_STUDENT, POLICY)
        profile = json.loads((ROOT / "configs/neural/gym-1.2.8/runtime.json").read_bytes())
        self.assertEqual(_native.build_info()["revision"], profile["gym_revision"])
        runner_output = _output_parent().resolve()
        parent = Path(tempfile.mkdtemp(prefix="stage2-native-", dir=runner_output))
        adopted = ROOT / POLICY
        source = load_run_policy(adopted, expected_epoch=LEGACY_RUN_POLICY_EPOCH)
        vocab = extend_vocab(source.vocab, NEW_NAMES, OPTION_KINDS, ALL_TYPES)
        model, _ = transfer_from_v3(adopted, POLICY_SUMMARY_SHA256, vocab, source.model.settings,
                                    expected_epoch=LEGACY_RUN_POLICY_EPOCH)
        policy_dir = parent / "transferred-v4"
        parents = {"v3_summary_sha256": POLICY_SUMMARY_SHA256}
        provenance = {"purpose": "stage2-native", "round": 62}
        saved = save_run_policy_v4(model, vocab, model.settings, policy_dir, rules_epoch=LEGACY_RUN_POLICY_EPOCH,
                                   provenance=provenance, parents=parents)
        self.assertEqual(saved["parents"], parents)
        self.assertEqual(saved["provenance"], provenance)
        with self.assertRaises(FileExistsError):
            save_run_policy_v4(model, vocab, model.settings, policy_dir, rules_epoch=LEGACY_RUN_POLICY_EPOCH,
                               provenance=provenance, parents=parents)
        scorer = load_run_policy(policy_dir, expected_epoch=LEGACY_RUN_POLICY_EPOCH)
        self.assertEqual(scorer.vocab.to_json(), vocab.to_json())
        original = RunPolicyPlayerModel(model, vocab)
        policy_sha = sha256_file(policy_dir / SUMMARY)
        argv = ["--panel", "stage2-train", "--round", "63", "--character", "ironclad",
                "--combat-player", f"student:{ROOT / S1_STUDENT}", "--runs", "0:4", "--seed", "2026120201",
                "--noncombat-player", f"stage2:{policy_dir},sha={policy_sha},sample=on", "--parallel", "1"]
        traces = []
        move = full.noncombat_move

        def check_move(heuristic, observation, legal, flags, rules, fallbacks, player=None):
            action = move(heuristic, observation, legal, flags, rules, fallbacks, player)
            mask_actions = player.reader._actions(observation, legal)
            eligible_actions = [item for item in mask_actions
                                if item["verb"] != "cancel" and item["choice"] != "cancel_skip"]
            self.assertIn(action, [item["index"] for item in eligible_actions])
            if player.last is None and player.last_virtual is None:
                return action
            for row in (player.last_virtual, player.last):
                if row is None:
                    continue
                decision = player.reader.decision(observation, legal)
                if decision.type == "emerald_reward" and row["type"] != "emerald_reward":
                    decision = player.reader.decision(observation, legal, emerald_skipped=True)
                self.assertEqual(decision.type, row["type"])
                options = decision.options
                indices = [option.action for option in options]
                expected = [item["index"] for item in eligible_actions if item["verb"] not in POTION_VERBS]
                if decision.type == "sapphire":
                    expected = [item["index"] for item in eligible_actions if item["choice"] in {"relic", "sapphire"}]
                elif decision.type == "emerald_reward":
                    expected = [item["index"] for item in eligible_actions if item["choice"] == "emerald"]
                    self.assertEqual([option.kind for option in options if option.action is None], ["skip"])
                elif decision.type == "potion_reward":
                    expected = [item["index"] for item in eligible_actions
                                if item["choice"] in {"potion", "proceed", "leave"}]
                    free_slot = any(known[0] and not occupied for known, occupied in
                                    zip(observation["potions_known"], observation["potions_occupied"], strict=True))
                    if (not free_slot and not any(item["choice"] == "potion" for item in mask_actions)
                            and player.reader._pending_potion(observation)):
                        expected.extend(item["index"] for item in eligible_actions
                                        if item["verb"] == "discard_potion" and item["group"] == "potions")
                self.assertCountEqual([index for index in indices if index is not None], expected)
                self.assertEqual(indices[row["chosen"]], None if row.get("virtual") else action)
                traces.append([option.to_json() for option in options])
            return action

        first, second = parent / "first", parent / "second"
        # The controller can mount its owned output outside the repository's default full-run root.
        with patch.object(full, "OUTPUT_ROOT", runner_output):
            with patch.object(full, "noncombat_move", check_move):
                self.assertEqual(full.main([*argv, "--output", str(first)]), 0)
            self.assertEqual(full.main([*argv, "--output", str(second)]), 0)
        rows_path = first / "policy_decisions.jsonl"
        self.assertEqual(rows_path.read_bytes(), (second / rows_path.name).read_bytes())
        for output in (first, second):
            runs = [json.loads(line) for line in (output / "runs.jsonl").read_text().splitlines()]
            self.assertEqual([run["index"] for run in runs], list(range(4)))
            for run in runs:
                self.assertEqual(run["rule_played"], 0)
                self.assertEqual(run["fallback_total"], 0)
                self.assertNotIn("stage1", run)
            evidence = json.loads((output / SUMMARY).read_bytes())["provenance"]
            self.assertNotIn("stage1", evidence)
            self.assertEqual(evidence["noncombat_player"],
                             {"kind": "stage2", "policy": str(policy_dir), "sample": True})
            stage2 = evidence["stage2"]
            self.assertEqual({key: stage2[key] for key in stage2 if key != "mechanical_set_sha256"},
                             {"architecture": ARCHITECTURE_V4, "policy_summary_sha256": policy_sha,
                              "round": 63, "policy_round": 62, "sample": True, "research_seed": 2026120201})
            self.assertRegex(stage2["mechanical_set_sha256"], r"^[a-f0-9]{64}$")

        rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
        self.assertEqual(len({row["run"] for row in rows}), 4)
        for row, traced in zip(rows, traces, strict=True):
            self.assertEqual(row["options"], traced)
            self.assertTrue(row["sampled"])
            self.assertLessEqual(row["logp"], 0.0)
            self.assertEqual((row["partition"], row["round"], row["policy_summary_sha256"]),
                             ("train", 63, policy_sha))
            record = RunStateRecord.from_json(row["record"])
            options = [Option.from_json(option) for option in row["options"]]
            logits, values = scorer.scores_and_value(record, options, row["type"])
            self.assertEqual((logits, values), original.scores_and_value(record, options, row["type"]))
            for actual, expected in zip(logits, row["scores"], strict=True):
                self.assertAlmostEqual(actual, expected, delta=1e-6)
