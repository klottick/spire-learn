"""CPU arch-v4 checks for the gated runtime."""

from collections.abc import Sequence
import json
from pathlib import Path
import tempfile
import unittest

from scripts.neural.run_policy_fixture_entry import FIXTURE_SCHEMA
from spire_learn.neural.gym_contracts import LEGACY_RUN_POLICY_EPOCH as LEGACY
from spire_learn.neural.run_record import CLONE_TYPES, OPTION_KINDS, STAGE2_TYPES, V3_TYPES, Option, RunStateRecord
from tests.neural.test_run_policy import CONFIG, _torch, make_row

BASELINE_SHA = "3dd4092381b464baba43f8e08c29333419d91d57233999ff8252bf99a4c8bede"
FIXTURE_SHA = "033a1296fd50d71bb45525ad456b1ade35fb53ea8fcab8e0f521b7f7ef0a2dc5"
SETTINGS = {"embed": 8, "hidden": 16, "layers": 2}
ROOT = Path(__file__).resolve().parents[2] / "artifacts/development/neural-combat/run-decisions"


def write_policy(root, torch, model, vocab, version):
    from spire_learn.neural.run_policy import CHECKPOINT, CONFIG as CONFIG_NAME, SUMMARY, VOCAB, sha256_file

    root.mkdir()
    (root / CONFIG_NAME).write_text(CONFIG, encoding="utf-8")
    (root / VOCAB).write_text(json.dumps(vocab.to_json()), encoding="utf-8")
    architecture = f"run-policy-arch-v{version}"
    torch.save({"schema": f"spire-learn-run-policy-checkpoint-v{version}", "architecture": architecture,
                "vocab_sizes": vocab.sizes, "settings": model.settings, "state_dict": model.state_dict()},
               root / CHECKPOINT)
    hashes = {"dataset_sha256": "0" * 64}
    for label, name in (("config", CONFIG_NAME), ("vocab", VOCAB), ("checkpoint", CHECKPOINT)):
        hashes[f"{label}_sha256"] = sha256_file(root / name)
    summary = {"schema": f"spire-learn-run-policy-summary-v{version}", "architecture": architecture,
               "status": "complete", "chosen": {"checkpoint": CHECKPOINT}, "hashes": hashes}
    (root / SUMMARY).write_text(json.dumps(summary), encoding="utf-8")
    return sha256_file(root / SUMMARY)


class RunPolicyV4Tests(unittest.TestCase):
    def setUp(self):
        self.torch = _torch()
        self.torch.set_num_threads(1)

    def fixture(self):
        from spire_learn.neural.run_policy import RunPolicy
        from spire_learn.neural.run_policy_features import V3FeatureVocab, extend_vocab
        from tests.neural.test_run_policy import CARDS

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name) / "v3"
        v3 = V3FeatureVocab((*CARDS, "burning_blood", "fire_potion", "big_fish", "skip"),
                            ("slime_boss", "boss_unknown"))
        self.torch.manual_seed(42)
        model = RunPolicy(v3.sizes, **SETTINGS)
        summary_hash = write_policy(root, self.torch, model, v3, 3)
        v4 = extend_vocab(v3, ["new_name"], OPTION_KINDS, STAGE2_TYPES)
        return root, summary_hash, v4

    def assert_close(self, left: Sequence[float], right: Sequence[float]):
        self.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            self.assertAlmostEqual(a, b, delta=1e-6)

    def test_transfer_preserves_v3_scores(self):
        from spire_learn.neural.run_policy import RunPolicyPlayerModel, load_run_policy, transfer_from_v3

        root, summary_hash, vocab = self.fixture()
        model, _ = transfer_from_v3(root, summary_hash, vocab, SETTINGS, expected_epoch=LEGACY)
        source = load_run_policy(root, expected_epoch=LEGACY)
        target = RunPolicyPlayerModel(model, vocab)
        for index in range(50):
            row = make_row(index)
            kind = V3_TYPES[index % len(V3_TYPES)]
            options = row.options
            if kind == "event":
                options = tuple(Option("event_option", "big_fish", extra=(index % 3, choice))
                                for choice in range(len(options)))
            with self.subTest(index=index, kind=kind):
                old_scores, old_value = source.scores_and_value(row.state, options, kind)
                new_scores, new_value = target.scores_and_value(row.state, options, kind)
                self.assert_close(new_scores, old_scores)
                self.assert_close(new_value[:2], old_value)
                self.assertEqual(new_value[2], 0.0)

        v4_dir = root.with_name("v4")
        write_policy(v4_dir, self.torch, model, vocab, 4)
        self.assertEqual(load_run_policy(v4_dir, expected_epoch=LEGACY).scores_and_value(row.state, options, kind),
                         target.scores_and_value(row.state, options, kind))

    def test_transfer_report_lists_new_params(self):
        from spire_learn.neural.run_policy import load_run_policy, transfer_from_v3

        root, summary_hash, vocab = self.fixture()
        model, report = transfer_from_v3(root, summary_hash, vocab, SETTINGS, expected_epoch=LEGACY)
        old = load_run_policy(root, expected_epoch=LEGACY).model.state_dict()
        new = model.state_dict()
        grown = {"names.weight", "kinds.weight", "types.weight", "extras.weight",
                 "value.2.weight", "value.2.bias"}
        self.assertEqual(set(report.expanded), grown)
        self.assertEqual(set(report.copied), set(old) - grown)
        for name, source in old.items():
            target = new[name].clone()
            prefix = tuple(slice(0, width) for width in source.shape)
            self.assertTrue(self.torch.equal(source, target[prefix]), name)
            target[prefix] = 0
            self.assertEqual(self.torch.count_nonzero(target).item(), 0, name)

    def test_v4_refuses_mismatched_summary_sha(self):
        from spire_learn.neural.run_policy import RunPolicyError, transfer_from_v3

        root, _, vocab = self.fixture()
        with self.assertRaisesRegex(RunPolicyError, "summary.*SHA-256"):
            transfer_from_v3(root, "0" * 64, vocab, SETTINGS, expected_epoch=LEGACY)

    def test_return_value_output_linear(self):
        from spire_learn.neural.run_policy import RunPolicy, RunPolicyPlayerModel

        _, _, vocab = self.fixture()
        model = RunPolicy(vocab.sizes, value_outputs=3, **SETTINGS)
        player = RunPolicyPlayerModel(model, vocab)
        state = make_row(0).state
        for prediction in (-2.0, 3.0):
            with self.torch.no_grad():
                model.value[-1].weight.zero_()
                model.value[-1].bias.copy_(self.torch.tensor([0.0, 0.0, prediction]))
            self.assertEqual(player.scores_and_value(state, [], "map"), ([], [0.5, 0.5, prediction]))

    def test_adopted_v3_still_loads(self):
        from spire_learn.neural.run_policy import SUMMARY, load_run_policy, sha256_file

        policy = ROOT / "seedcheck/v2-s20261201/train"
        fixture_path = ROOT / "v3-score-fixture/fixture/fixture.json"
        self.assertEqual(sha256_file(fixture_path), FIXTURE_SHA)
        self.assertEqual(sha256_file(policy / SUMMARY), BASELINE_SHA)
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        self.assertEqual(fixture["schema"], FIXTURE_SCHEMA)
        self.assertEqual(fixture["policy_summary_sha256"], BASELINE_SHA)
        self.assertEqual(len(fixture["rows"]), 30)
        player = load_run_policy(policy, expected_epoch=LEGACY)
        for index, row in enumerate(fixture["rows"]):
            with self.subTest(index=index, kind=row["decision_type"]):
                record = RunStateRecord.from_json(row["record"])
                options = [Option.from_json(option) for option in row["options"]]
                self.assert_close(player.scores(record, options, row["decision_type"]), row["logits"])

    def test_caller_pin_and_torch_use_one_snapshot(self):
        """RUN-SEARCH M1 (spec §1, "One snapshot"): the Stage-2 load reads the policy once. The directory swapped for
        another policy right after the verified read changes neither the caller's pin check nor the loaded weights."""
        import shutil
        from unittest.mock import patch

        from spire_learn.neural import epoch_import, stage2_player
        from spire_learn.neural.run_policy import SUMMARY, RunPolicy, save_run_policy_v4, sha256_file
        from spire_learn.neural.run_record import Stage2Error

        _, _, vocab = self.fixture()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.torch.manual_seed(1)
        first = RunPolicy(vocab.sizes, value_outputs=3, **SETTINGS)
        self.torch.manual_seed(2)
        second = RunPolicy(vocab.sizes, value_outputs=3, **SETTINGS)
        for name, model, round_index in (("a", first, 9), ("b", second, 10)):
            save_run_policy_v4(model, vocab, {}, root / name, rules_epoch=LEGACY, provenance={"round": round_index},
                               parents={})
        pin = sha256_file(root / "a" / SUMMARY)
        policy = root / "policy"
        shutil.copytree(root / "a", policy)
        real = epoch_import.read_verified_run_policy
        reads = []

        def read_then_swap(*args, **kwargs):
            files = real(*args, **kwargs)
            reads.append(files)
            for path in (root / "b").iterdir():  # every file replaced by the other policy's
                shutil.copyfile(path, policy / path.name)
            return files

        stage2_player.load_stage2_policy.cache_clear()
        self.addCleanup(stage2_player.load_stage2_policy.cache_clear)
        with patch.object(stage2_player, "read_verified_run_policy", side_effect=read_then_swap):
            summary = stage2_player.stage2_summary(policy, pin, expected_epoch=LEGACY)
            shutil.rmtree(policy)
            shutil.copytree(root / "a", policy)
            scorer = stage2_player.load_stage2_policy(policy, pin, expected_epoch=LEGACY)
        self.assertEqual(len(reads), 2)
        self.assertEqual(summary["provenance"]["round"], 9)
        self.assertNotEqual(sha256_file(policy / SUMMARY), pin)  # the directory now holds the other policy
        loaded = scorer.model.state_dict()
        self.assertEqual(set(loaded), set(first.state_dict()))
        for name, tensor in first.state_dict().items():
            self.assertTrue(self.torch.equal(loaded[name], tensor), name)
        self.assertTrue(any(not self.torch.equal(second.state_dict()[name], tensor)
                            for name, tensor in first.state_dict().items()))
        # A fresh load of the swapped directory is refused by the same pin.
        with self.assertRaisesRegex(Stage2Error, "SHA-256 does not match"):
            stage2_player.stage2_summary(policy, pin, expected_epoch=LEGACY)

    def test_round0_summary_records_parents(self):
        from spire_learn.neural.run_policy import (
            SUMMARY, Round0Config, build_clone_rows, load_run_policy, round0_holdout, sha256_file, train_round0,
        )
        from tests.unit.test_run_policy_clone import clone_row, write_chunk, write_rows

        adopted, parent_sha, _ = self.fixture()
        root = adopted.parent
        config = Round0Config(**SETTINGS, threads=1, max_epochs=2, batch=2,
                              waive_zero_types=tuple(kind for kind in CLONE_TYPES if kind != "emerald_reward"))
        runs = {False: [], True: []}
        for i in range(100):
            run = f"run{i}"
            runs[round0_holdout(run, config)].append(run)
        train_run, holdout_run = runs[False][0], runs[True][0]
        train_row = clone_row(train_run, policy_summary_sha256=parent_sha)
        holdout_row = clone_row(holdout_run, policy_summary_sha256=parent_sha)
        holdout_row["options"][0] = {"kind": "key", "ident": "holdout_only"}
        policy = clone_row(train_run, decision=2, type="card_reward", policy_summary_sha256=parent_sha,
                           clone=False, rule="policy:card_reward")
        censored_run = runs[False][1]
        censored = clone_row(censored_run, policy_summary_sha256=parent_sha)
        rows = build_clone_rows([write_chunk(root / "chunk", [train_row, holdout_row, censored], [policy],
                                             censored={censored_run})], expected_epoch=LEGACY)
        expert = root / "expert"
        expert.mkdir()
        dataset = expert / "ironclad.jsonl"
        write_rows(dataset, [make_row(0).to_json(), make_row(1, "selection").to_json(), {"split": "final"}])
        output = root / "round0"
        summary = train_round0(config, rows, expert, adopted, output, adopted_sha=parent_sha, expected_epoch=LEGACY)

        self.assertEqual(summary, json.loads((output / SUMMARY).read_bytes()))
        self.assertEqual(summary["parents"]["v3_summary_sha256"], parent_sha)
        self.assertEqual(summary["hashes"]["clone_dataset_sha256"], rows.dataset_sha256)
        self.assertEqual(summary["hashes"]["expert_dataset_sha256"], sha256_file(dataset))
        self.assertEqual(summary["rows"]["return_train"], 2)
        self.assertEqual(summary["rows"]["clone_train"], 2)
        self.assertEqual(summary["rows"]["clone_holdout"], 1)
        self.assertEqual(summary["return_censored_runs"], 1)
        self.assertEqual(summary["return_censored_rows"], 1)
        self.assertEqual(summary["chosen"]["selection_nll"], min(row["selection_nll"] for row in summary["history"]))
        player = load_run_policy(output, expected_epoch=LEGACY)
        self.assertIn("emerald", player.vocab.names)
        self.assertNotIn("holdout_only", player.vocab.names)
        self.assertEqual(player.model.value_outputs, 3)
