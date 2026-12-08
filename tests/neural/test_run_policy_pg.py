"""Synthetic CPU checks for the gated PPO route."""

import copy
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

from unittest.mock import patch

from scripts.neural import run_policy_pg_entry
from scripts.neural.run_policy_pg_entry import main
from spire_learn.neural.gym_contracts import GYM_V1_2_8_CONTRACT, LEGACY_RUN_POLICY_EPOCH as LEGACY
from spire_learn.neural.run_policy import (
    RunPolicy, RunPolicyPlayerModel, load_run_policy, save_run_policy_v4, sha256_file,
)
from spire_learn.neural.run_policy_features import V3FeatureVocab, extend_vocab
from spire_learn.neural.run_policy_pg import (
    PgConfig, RolloutRow, RolloutRows, clipped_policy_loss, exact_kl, load_rollout_rows, mc_advantages, pg_update,
)
from spire_learn.neural.run_record import OPTION_KINDS, STAGE2_TYPES
from tests.neural.test_run_policy import _torch
from tests.support import lift_training_holds
from tests.unit.test_run_policy_pg_rows import (
    COMBAT, EPOCH, OPTIONS, PARENT, RECORD, decision, fault, write_chunk,
)


class PolicyGradientTests(unittest.TestCase):
    def setUp(self):
        self.torch = _torch()

    def test_mc_advantage(self):
        torch = self.torch
        g, raw, normalized = mc_advantages(torch.tensor([10., 6., 1.]), torch.tensor([0.1, 0.1, 0.]))
        torch.testing.assert_close(g, torch.tensor([.2, .12, .02]))
        torch.testing.assert_close(raw, torch.tensor([5., 1., 1.]))
        torch.testing.assert_close(normalized, torch.tensor([math.sqrt(2), -1 / math.sqrt(2), -1 / math.sqrt(2)]))

    def test_clip_objective(self):
        torch = self.torch
        loss = clipped_policy_loss(torch.tensor([1.5]), torch.tensor([2.]), .2)
        self.assertAlmostEqual(loss.item(), -2.4, places=6)

    def test_kl_zero_when_equal(self):
        torch = self.torch
        logits = torch.tensor([[3., 0., -math.inf]], requires_grad=True)
        mask = torch.tensor([[True, True, False]])
        logp = logits.log_softmax(-1)
        self.assertEqual(exact_kl(logp, logp.detach(), mask).item(), 0.)
        ref = torch.tensor([[0., 0., -math.inf]]).log_softmax(-1)
        exact_kl(logp, ref, mask).mean().backward()
        self.assertGreater(logits.grad[0, 0].item(), 0.)
        self.assertLess(logits.grad[0, 1].item(), 0.)
        self.assertEqual(logits.grad[0, 2].item(), 0.)

    def fixture(self):
        self.torch.manual_seed(123)
        vocab = extend_vocab(V3FeatureVocab(("skip", "emerald_key"), ("slime_boss",)),
                             (), OPTION_KINDS, STAGE2_TYPES)
        model = RunPolicy(vocab.sizes, embed=8, hidden=16, layers=1, value_outputs=3)
        return RunPolicyPlayerModel(model, vocab)

    def test_pg_moves_logp_up_for_positive_advantage(self):
        torch = self.torch
        actor = self.fixture()
        model = actor.model
        reference = copy.deepcopy(actor)
        logits, _ = actor.scores_and_value(RECORD, OPTIONS, "emerald_reward")
        before = torch.tensor(logits).log_softmax(-1)
        positive = RolloutRow("r0", 5, "emerald_reward", RECORD, OPTIONS, 0, before[0].item(), 10.)
        negative = replace(positive, run="r1", chosen=1, logp=before[1].item(), return_to_go=0.)
        rows = RolloutRows((positive, negative), 1, 2, 0, 0, "0" * 64, (), COMBAT, LEGACY, (), {})
        weight = model.value[-1].weight[:2].detach().clone()
        bias = model.value[-1].bias[:2].detach().clone()
        report = pg_update(actor, reference, rows, PgConfig(threads=1, value_coef=0))
        after, _ = actor.scores_and_value(RECORD, OPTIONS, "emerald_reward")
        self.assertGreater(torch.tensor(after).log_softmax(-1)[0].item(), before[0].item())
        torch.testing.assert_close(model.value[-1].weight[:2], weight, rtol=0, atol=0)
        torch.testing.assert_close(model.value[-1].bias[:2], bias, rtol=0, atol=0)
        self.assertEqual(len(report.epochs), 3)
        self.assertEqual(reference.scores_and_value(RECORD, OPTIONS, "emerald_reward")[0], logits)

    def test_truncated_update_equals_update_without_run(self):
        """A fault-censored run (Ruling 2) is masked whole: the update equals the one on the batch without it."""
        torch = self.torch
        actor = self.fixture()
        logits, _ = actor.scores_and_value(RECORD, OPTIONS, "emerald_reward")
        logp = torch.tensor(logits).log_softmax(-1)
        def row(run, index, chosen, before):
            return decision(run, decision=index, chosen=chosen, virtual=False, logp=logp[chosen].item(),
                            return_before=before)

        complete = [row("r1", 2, 0, 1.0), row("r2", 5, 1, 8.0), row("r3", 4, 0, 0.0)]
        censored = [row("r0", index, index % 2, float(index)) for index in (0, 3, 6)]
        with tempfile.TemporaryDirectory() as directory, lift_training_holds("pg"):
            root = Path(directory)
            # 100 runs with r0 fault-censored, beside the same batch without r0 (runs r1..r99).
            truncated = write_chunk(root / "truncated", [censored[0], *complete[:2], *censored[1:], complete[2]],
                                    runs=100, run_changes={0: fault(decisions=7)})
            without = write_chunk(root / "without", complete, runs=100)
            lines = (without / "runs.jsonl").read_text().splitlines(keepends=True)
            (without / "runs.jsonl").write_text("".join(lines[1:]))
            summary = json.loads((without / "summary.json").read_text())
            summary["aggregates"]["runs"] = 99
            (without / "summary.json").write_text(json.dumps(summary))
            loaded = [load_rollout_rows([chunk], round=1, parent_sha256=PARENT, combat_checkpoint_sha256=COMBAT,
                                        expected_epoch=EPOCH) for chunk in (truncated, without)]
            self.assertEqual(loaded[0].rows, loaded[1].rows)
            self.assertEqual((loaded[0].censored_runs, loaded[0].censored_rows, len(loaded[0].truncations)),
                             (1, 3, 1))
            states = []
            for rows in loaded:
                model, reference = copy.deepcopy(actor), copy.deepcopy(actor)
                pg_update(model, reference, rows, PgConfig(threads=1, minibatch=2))
                states.append(model.model.state_dict())
        self.assertEqual(states[0].keys(), states[1].keys())
        for name, tensor in states[0].items():
            self.assertTrue(torch.equal(tensor, states[1][name]), name)
        original = actor.model.state_dict()  # the update moved the weights: the comparison is not vacuous
        self.assertTrue(any(not torch.equal(tensor, original[name]) for name, tensor in states[0].items()))

    def run_entry(self, root: Path):
        """Run the PG entry on one synthetic chunk; return the saved summary, parent SHA, decision bytes and output."""
        actor = self.fixture()
        parent, chunk, output = (root / name for name in ("parent", "chunk", "output"))
        save_run_policy_v4(actor.model, actor.vocab, {}, parent, rules_epoch="gym-1.2.4", provenance={"round": 0},
                           parents={})
        parent_sha = sha256_file(parent / "summary.json")
        logits, _ = actor.scores_and_value(RECORD, OPTIONS, "emerald_reward")
        logp = self.torch.tensor(logits).log_softmax(-1)[1].item()
        virtual = decision(policy_summary_sha256=parent_sha, logp=logp, scores=logits)
        physical = decision(policy_summary_sha256=parent_sha, type="potion_reward", rule="policy:potion_reward",
                            virtual=False, chosen=0, options=[OPTIONS[1].to_json()], scores=[0.0], logp=0.0)
        write_chunk(chunk, [], parent=parent_sha, rules_epoch=LEGACY)
        raw = "".join(json.dumps(row) + "\n" for row in (virtual, physical)).encode()
        (chunk / "policy_decisions.jsonl").write_bytes(raw)
        config = root / "pg.toml"
        config.write_text("threads = 1\nrollout_runs = 1\n")
        # PG is held in gym-1.2.9 (test_training_holds); the update itself is exercised in its historical epoch,
        # with PG's hold lifted in the entry's preflight and in the library as well.
        with patch.object(run_policy_pg_entry, "PG_HOLD_EPOCHS", frozenset()), lift_training_holds("pg"), \
                patch.object(run_policy_pg_entry, "PINNED_CONTRACT", GYM_V1_2_8_CONTRACT):
            self.assertEqual(main(["--parent", str(parent), "--reference", str(parent), "--rollouts", str(chunk),
                                   "--config", str(config), "--round", "1", "--combat-checkpoint", COMBAT,
                                   "--output", str(output)]), 0)
        return json.loads((output / "summary.json").read_text()), parent_sha, raw, output

    def test_pg_summary_marks_stale_heads(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT")) as directory:
            saved, *_ = self.run_entry(Path(directory))
            self.assertEqual(saved["provenance"]["stale_value_heads"], ["floor", "win"])
            self.assertEqual(saved["provenance"]["combat_checkpoint_sha256"], COMBAT)

    def test_entry_writes_loadable_v4_policy_with_lineage(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT")) as directory:
            saved, parent_sha, raw, output = self.run_entry(Path(directory))
            self.assertEqual(saved["parents"], {"parent_summary_sha256": parent_sha,
                                               "reference_summary_sha256": parent_sha})
            self.assertEqual(saved["hashes"]["dataset_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(saved["provenance"]["round"], 1)
            self.assertEqual(saved["provenance"]["pg_report"]["seed"], 20261203)
            self.assertEqual(saved["provenance"]["censored_runs"], 0)
            self.assertEqual(saved["provenance"]["truncations"], [])
            self.assertEqual(saved["provenance"]["censor_rates"], {"scheduled": 1, "censored": 0, "fault": 0,
                                                                   "cap": 0, "rows_masked_share": 0.0})
            self.assertEqual(load_run_policy(output, expected_epoch=LEGACY).model.value_outputs, 3)
