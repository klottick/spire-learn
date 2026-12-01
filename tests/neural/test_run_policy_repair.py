"""CPU-only emerald repair checks for the gated runtime."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from scripts.neural.run_policy_repair_entry import main
from spire_learn.neural.run_policy import RunPolicy, RunPolicyError, RunPolicyPlayerModel, save_run_policy_v4, sha256_file
from spire_learn.neural.run_policy_features import ALL_TYPES, FeatureVocab
from spire_learn.neural.run_policy_repair import EmeraldRow, EmeraldRows, RepairConfig, repair_emerald
from spire_learn.neural.run_record import Option
from tests.neural.test_run_policy import CARDS, _torch, make_row


class EmeraldRepairTests(unittest.TestCase):
    def setUp(self):
        self.torch = _torch()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.parent = Path(directory.name) / "parent"
        self.vocab = FeatureVocab((*CARDS, "skip"), types=tuple(kind for kind in ALL_TYPES if kind != "emerald_reward"))
        model = RunPolicy(self.vocab.sizes, embed=2, hidden=2, layers=1, value_outputs=3)
        with self.torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.names.weight[self.vocab.name_id("skip"), 0] = -2
            model.score[0].bias[0] = 1
            model.score[0].weight[0, 10] = 1  # first type component
            model.score[0].weight[0, 12] = 1  # first option component
            model.score[-1].weight[0, 0] = 1
        self.actor = RunPolicyPlayerModel(model, self.vocab)
        save_run_policy_v4(model, self.vocab, {}, self.parent, provenance={"round": 8}, parents={})
        self.sha = sha256_file(self.parent / "summary.json")
        row = EmeraldRow("train", make_row(0).state, (Option("key", "emerald"), Option("skip", "skip")), 0)
        self.rows = EmeraldRows((row,), (replace(row, run="held"),), "0" * 64, ())
        self.config = RepairConfig(threads=1)

    def repair(self):
        return repair_emerald(self.parent, self.sha, self.rows, self.config)

    def test_repair_function_preserving_for_other_types(self):
        model, vocab, _ = self.repair()
        actor = RunPolicyPlayerModel(model, vocab)
        for index, kind in enumerate(self.vocab.types):
            row = make_row(index)
            old = self.torch.tensor(self.actor.scores(row.state, row.options, kind))
            new = self.torch.tensor(actor.scores(row.state, row.options, kind))
            self.assertTrue(self.torch.equal(old, new), kind)

    def test_repair_raises_key_probability(self):
        _, _, report = self.repair()
        row = self.rows.holdout[0]
        old = self.torch.tensor(self.actor.scores(row.record, row.options, "emerald_reward")).softmax(0)[0]
        self.assertAlmostEqual(report.initial_holdout_p, old.item())
        self.assertLess(report.initial_holdout_p, 0.95)
        self.assertGreaterEqual(report.holdout_p, 0.95)
        self.assertLess(report.epochs, self.config.max_epochs)

    def test_repair_refuses_unmet_target(self):
        from unittest.mock import patch

        config = replace(self.config, max_epochs=1, lr=0)
        with self.assertRaisesRegex(RunPolicyError, "holdout.*target"):
            repair_emerald(self.parent, self.sha, self.rows, config)
        output = self.parent.with_name("unmet")
        with (patch("scripts.neural.run_policy_repair_entry.load_repair_config", return_value=config),
              patch("scripts.neural.run_policy_repair_entry.load_emerald_rows", return_value=self.rows),
              patch("scripts.neural.run_policy_repair_entry.traceback.print_exc")):
            result = main(["--parent", str(self.parent), "--parent-sha", self.sha, "--rollouts", "/unused",
                           "--config", "/unused.toml", "--output", str(output)])
        self.assertEqual(result, 1)
        self.assertFalse(output.exists())

    def test_repair_only_new_rows_change(self):
        model, _, _ = self.repair()
        old = self.actor.model.state_dict()
        for name, parameter in model.named_parameters():
            original = old[name]
            if name in {"names.weight", "types.weight"}:
                self.assertEqual(parameter.shape[0], original.shape[0] + 1)
                self.assertFalse(self.torch.equal(parameter[-1], original[0]), name)
                parameter = parameter[:-1]
            else:
                self.assertFalse(parameter.requires_grad, name)
            self.assertTrue(self.torch.equal(parameter, original), name)
