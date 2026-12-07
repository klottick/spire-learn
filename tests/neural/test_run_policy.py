"""Run-policy model, trainer and loader (torch; runtime container only, route ``--run-policy``).

numpy and torch are imported lazily so host discovery skips cleanly.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

from spire_learn.neural.expert_decisions import DecisionRow
from spire_learn.neural.gym_contracts import LEGACY_RUN_POLICY_EPOCH as LEGACY
from spire_learn.neural.run_record import Option, RunStateRecord

CARDS = ("anger", "cleave", "clash", "headbutt", "iron_wave", "pommel_strike", "shrug_it_off", "twin_strike")


def _torch():
    try:
        import numpy  # noqa: F401
        import torch
    except ImportError:
        raise unittest.SkipTest("numpy and torch are only importable in the runtime container")
    return torch


def make_row(index: int, split: str = "train", *, count: int | None = None) -> DecisionRow:
    rng = random.Random(index)
    count = count or rng.randint(2, 5)
    idents = rng.sample(CARDS, count)
    state = RunStateRecord(
        character="ironclad", ascension=20, act=1 + index % 3, floor=1 + index % 50, hp=40 + index % 40, max_hp=80,
        gold=index * 7 % 300, deck=tuple((rng.choice(CARDS), index % 2, 0) for _ in range(5 + index % 7)),
        relics=("burning_blood",), potions=(None, "fire_potion" if index % 2 else None), keys=(False, False, False),
        relic_counters=(("neows_lament", 2),) if index % 4 == 0 else (), boss="slime_boss")
    return DecisionRow(
        run_id=f"run{index}", character="ironclad", split=split, type="card_reward" if index % 3 else "campfire",
        floor=state.floor, state=state, options=tuple(Option("card", ident) for ident in idents),
        chosen=rng.randrange(count), run_floor_reached=57 if index % 5 == 0 else 20 + index % 30,
        run_victory=index % 5 == 0, tags=())


def write_dataset(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row.to_json()) + "\n" for row in rows), encoding="utf-8")


CONFIG = """seed = 7
lr = 3e-3
weight_decay = 1e-4
batch = 16
max_epochs = 2
patience = 4
embed = 8
hidden = 16
layers = 2
device = "cpu"
threads = 1
"""


def train_fixture(root: Path) -> tuple[Path, dict]:
    from spire_learn.neural.run_policy import train_run_policy

    config = root / "config.toml"
    config.write_text(CONFIG)
    dataset = root / "rows.jsonl"
    rows = ([make_row(i) for i in range(48)] + [make_row(100 + i, "selection") for i in range(16)]
            + [make_row(200 + i, "final") for i in range(8)])
    write_dataset(dataset, rows)
    output = root / "out"
    return output, train_run_policy(config, dataset, output, rules_epoch="gym-1.2.4")


class RunPolicyTests(unittest.TestCase):
    def setUp(self):
        self.torch = _torch()

    def test_forward_shapes_and_mask(self):
        from spire_learn.neural.run_policy import RunPolicy, V3FeatureVocab, collate_v3, encode_row, to_tensors

        rows = [make_row(0, count=2), make_row(1, count=5), make_row(2, count=3)]
        vocab = V3FeatureVocab.build(rows)
        model = RunPolicy(vocab.sizes, embed=8, hidden=16, layers=2).eval()
        batch = to_tensors(collate_v3([encode_row(vocab, row) for row in rows]))
        logits, value = model(batch)
        self.assertEqual(tuple(logits.shape), (3, 5))
        self.assertEqual(tuple(value.shape), (3, 2))
        mask = batch["option_mask"] > 0
        self.assertTrue(self.torch.isinf(logits[~mask]).all() and (logits[~mask] < 0).all())
        self.assertTrue(self.torch.isfinite(logits[mask]).all())
        probabilities = self.torch.softmax(logits, dim=-1)
        self.assertTrue(self.torch.allclose(probabilities.sum(-1), self.torch.ones(3)))
        self.assertEqual(float(probabilities[~mask].sum()), 0.0)
        self.assertTrue(((value >= 0) & (value <= 1)).all())

    def test_diagnostics_use_player_scores(self):
        from scripts.neural.run_policy_diagnostics_entry import diagnose
        from spire_learn.neural.run_policy import RunPolicy, RunPolicyPlayerModel, V3FeatureVocab
        from tests.unit.test_run_policy_diagnostics import campfire

        row = campfire()
        vocab = V3FeatureVocab.build([row])
        model = RunPolicy(vocab.sizes, embed=4, hidden=8)
        with self.torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        report = diagnose(RunPolicyPlayerModel(model, vocab), [row])
        metrics = report["decision_types"]["campfire"]
        self.assertEqual(metrics["top1"], 1.0)  # ties pick the first legal option
        self.assertAlmostEqual(metrics["nll"], math.log(2))
        self.assertEqual(report["campfire_rest_smith_gap"]["<20%"]["mean_gap"], 0.0)
        self.assertEqual(report["pre_boss_campfire_rest"]["hexaghost"]["<20%"]["predicted_rest_rate"], 0.0)

    def test_unknown_option_scores_finite(self):
        from spire_learn.neural.run_policy import RunPolicy, RunPolicyPlayerModel, V3FeatureVocab

        vocab = V3FeatureVocab.build([make_row(0)])
        player = RunPolicyPlayerModel(RunPolicy(vocab.sizes, embed=8, hidden=16), vocab)
        state = make_row(0).state
        options = [Option("card", "never_seen"), Option("brand_new_kind", "x", 3, (1, 2, 3, 4, 5)), Option("skip", "skip")]
        scores = player.scores(state, options, "unheard_of_type")
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(isinstance(s, float) and math.isfinite(s) for s in scores))
        self.assertEqual(player.scores(state, [], "card_reward"), [])

    def test_overfit_tiny_dataset(self):
        from spire_learn.neural.run_policy import RunPolicy, V3FeatureVocab, collate_v3, encode_row, losses, to_tensors

        rows = [make_row(i) for i in range(32)]
        vocab = V3FeatureVocab.build(rows)
        self.torch.manual_seed(3)
        model = RunPolicy(vocab.sizes, embed=16, hidden=64, layers=2)
        batch = to_tensors(collate_v3([encode_row(vocab, row) for row in rows]))
        optimizer = self.torch.optim.AdamW(model.parameters(), lr=3e-3)
        for _ in range(200):
            total, _, _ = losses(model, batch, value_weight=0.1)
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
        model.eval()
        logits, _ = model(batch)
        self.assertEqual(float((logits.argmax(-1) == batch["chosen"]).float().mean()), 1.0)

    def test_final_rows_never_reach_training(self):
        with tempfile.TemporaryDirectory() as directory:
            _, summary = train_fixture(Path(directory))
        self.assertEqual(summary["rows"]["train"], 48)
        self.assertEqual(summary["rows"]["selection"], 16)
        self.assertEqual(summary["rows"]["final"], "never read")
        self.assertEqual(sum(summary["selection"][t]["rows"] for t in ("card_reward", "campfire")), 16)

    def test_checkpoint_roundtrip_and_hash_check(self):
        from spire_learn.neural.run_policy import RunPolicyError, load_run_policy

        with tempfile.TemporaryDirectory() as directory:
            output, summary = train_fixture(Path(directory))
            self.assertEqual(set(summary["hashes"]),
                             {"dataset_sha256", "config_sha256", "vocab_sha256", "checkpoint_sha256"})
            self.assertEqual(summary["chosen"]["checkpoint"], "checkpoint-best.pt")
            player = load_run_policy(output, expected_epoch=LEGACY)
            row = make_row(100, "selection")
            first = player.scores(row.state, row.options, row.type)
            reloaded = load_run_policy(output, expected_epoch=LEGACY)
            self.assertEqual(first, reloaded.scores(row.state, row.options, row.type))
            self.assertEqual(len(first), len(row.options))
            self.assertEqual(self.torch.get_num_threads(), 1)
            for name in ("vocab.json", "config.toml", "checkpoint-best.pt"):
                path = output / name
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.subTest(name=name), self.assertRaises(RunPolicyError):
                    load_run_policy(output, expected_epoch=LEGACY)
                path.write_bytes(original)
            load_run_policy(output, expected_epoch=LEGACY)

    def test_non_finite_score_raises(self):
        from spire_learn.neural.run_policy import RunPolicy, RunPolicyError, RunPolicyPlayerModel, V3FeatureVocab

        vocab = V3FeatureVocab.build([make_row(0)])
        model = RunPolicy(vocab.sizes, embed=8, hidden=16)
        with self.torch.no_grad():
            model.score[-1].bias.fill_(float("nan"))
        with self.assertRaises(RunPolicyError):
            RunPolicyPlayerModel(model, vocab).scores(make_row(0).state, make_row(0).options, "card_reward")

    def test_load_refuses_tampered_summary(self):
        from spire_learn.neural.run_policy import RunPolicyError, load_run_policy

        with tempfile.TemporaryDirectory() as directory:
            output, summary = train_fixture(Path(directory))
            path = output / "summary.json"
            original = path.read_text()

            def tampered(edit):
                data = json.loads(original)
                edit(data)
                path.write_text(json.dumps(data))
                with self.assertRaises(RunPolicyError):
                    load_run_policy(output, expected_epoch=LEGACY)

            tampered(lambda d: d["chosen"].pop("checkpoint"))
            tampered(lambda d: d.pop("chosen"))
            tampered(lambda d: d["hashes"].update(dataset_sha256=""))
            tampered(lambda d: d["hashes"].pop("vocab_sha256"))
            tampered(lambda d: d["hashes"].update(config_sha256="xyz"))
            tampered(lambda d: d.update(schema="wrong"))
            path.write_text(original)
            load_run_policy(output, expected_epoch=LEGACY)

    def test_load_refuses_retired_architecture(self):
        from spire_learn.neural.run_policy import RunPolicyError, load_run_policy

        with tempfile.TemporaryDirectory() as directory:
            output, summary = train_fixture(Path(directory))
            self.assertEqual(summary["architecture"], "run-policy-arch-v3")
            path = output / "summary.json"
            original = path.read_text()
            data = json.loads(original)
            data.update(schema="spire-learn-run-policy-summary-v1")
            data.pop("architecture")
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(RunPolicyError, "retired"):
                load_run_policy(output, expected_epoch=LEGACY)
            path.write_text(original)
            # An old checkpoint whose hash is recorded in a (re-written) v3 summary is still refused.
            checkpoint = output / "checkpoint-best.pt"
            payload = self.torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload.update(schema="spire-learn-run-policy-checkpoint-v1")
            payload.pop("architecture")
            self.torch.save(payload, checkpoint)
            from spire_learn.neural.run_policy import sha256_file

            data = json.loads(original)
            data["hashes"]["checkpoint_sha256"] = sha256_file(checkpoint)
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(RunPolicyError, "retired"):
                load_run_policy(output, expected_epoch=LEGACY)

    def test_load_refuses_arch_v2(self):
        from spire_learn.neural.run_policy import RunPolicyError, load_run_policy, sha256_file

        with tempfile.TemporaryDirectory() as directory:
            output, summary = train_fixture(Path(directory))
            path = output / "summary.json"
            old_summary = dict(summary, schema="spire-learn-run-policy-summary-v2",
                               architecture="run-policy-arch-v2")
            path.write_text(json.dumps(old_summary))
            with self.assertRaisesRegex(RunPolicyError, "summary.json.*retired.*run-policy-arch-v3.*retrain"):
                load_run_policy(output, expected_epoch=LEGACY)

            checkpoint = output / "checkpoint-best.pt"
            payload = self.torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload.update(schema="spire-learn-run-policy-checkpoint-v2", architecture="run-policy-arch-v2")
            self.torch.save(payload, checkpoint)
            summary["hashes"]["checkpoint_sha256"] = sha256_file(checkpoint)
            path.write_text(json.dumps(summary))
            with self.assertRaisesRegex(RunPolicyError, "checkpoint.*retired.*run-policy-arch-v3.*retrain"):
                load_run_policy(output, expected_epoch=LEGACY)

    def test_non_finite_selection_nll_names_the_epoch(self):
        from unittest import mock

        from spire_learn.neural import run_policy
        from spire_learn.neural.run_policy import RunPolicyError

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.toml").write_text(CONFIG)
            write_dataset(root / "rows.jsonl", [make_row(i) for i in range(8)]
                          + [make_row(100 + i, "selection") for i in range(4)])
            nan = {"all": {"nll": float("nan"), "top1": 0.0}}
            with mock.patch.object(run_policy, "evaluate", return_value=nan), \
                    self.assertRaisesRegex(RunPolicyError, "epoch 1"):
                run_policy.train_run_policy(root / "config.toml", root / "rows.jsonl", root / "out",
                                            rules_epoch="gym-1.2.4")

    def test_refuses_cuda_device(self):
        from spire_learn.neural.run_policy import RunPolicyError, load_run_policy_config

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"
            config.write_text(CONFIG.replace('device = "cpu"', 'device = "cuda:0"'))
            with self.assertRaises(RunPolicyError):
                load_run_policy_config(config)
        from scripts.neural import run_policy_train_entry as entry

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"
            config.write_text(CONFIG.replace('device = "cpu"', 'device = "cuda"'))
            code = entry.main(["--config", str(config), "--dataset", str(config), "--output",
                               str(Path(directory) / "out")])
            self.assertEqual(code, 1)
            self.assertFalse((Path(directory) / "out").exists())

    def test_scalar_signal_survives_state_encoding(self):
        """Campfire rest-vs-smith depends only on the HP share; the scalars must not be drowned by the deck."""
        import dataclasses

        from spire_learn.neural.run_policy import load_run_policy, train_run_policy

        rng = random.Random(11)
        names = [f"card_{i}" for i in range(30)]
        relics = ("burning_blood", "vajra", "anchor", "lantern", "orrery")
        options = (Option("rest_action", "rest"), Option("rest_action", "smith"))

        def campfire(index: int, split: str, hp_share: float | None = None) -> DecisionRow:
            share = rng.random() if hp_share is None else hp_share
            max_hp = rng.randint(60, 100)
            state = RunStateRecord(
                character="ironclad", ascension=20, act=1 + index % 3, floor=1 + index % 50,
                hp=max(1, round(share * max_hp)), max_hp=max_hp, gold=rng.randint(0, 400),
                deck=tuple((rng.choice(names), rng.choice((0, 0, 1)), 0) for _ in range(rng.randint(15, 40))),
                relics=tuple(rng.sample(relics, rng.randint(1, 4))),
                potions=tuple(rng.choice((None, "fire_potion", "block_potion")) for _ in range(3)),
                keys=(False, False, False), relic_counters=(), boss="slime_boss")
            return DecisionRow(
                run_id=f"run{index}", character="ironclad", split=split, type="campfire", floor=state.floor,
                state=state, options=options, chosen=0 if state.hp / state.max_hp < 0.35 else 1,
                run_floor_reached=30, run_victory=False, tags=())

        import tomllib

        shipped = tomllib.loads((Path(__file__).resolve().parents[2]
                                 / "configs/neural/run-decisions/run-policy-ironclad-v1.toml").read_text())
        shipped.update(batch=32, max_epochs=20, patience=20, threads=2, lr=3e-3)  # architecture stays as shipped
        config_text = "".join(f"{key} = {json.dumps(value)}\n" for key, value in shipped.items())
        rows = [campfire(i, "train") for i in range(512)] + [campfire(1000 + i, "selection") for i in range(128)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.toml").write_text(config_text)
            write_dataset(root / "rows.jsonl", rows)
            summary = train_run_policy(root / "config.toml", root / "rows.jsonl", root / "out",
                                       rules_epoch="gym-1.2.4")
            self.assertEqual(summary["rules_epoch"], "gym-1.2.4")
            self.assertGreaterEqual(summary["selection"]["all"]["top1"], 0.9)
            player = load_run_policy(root / "out", expected_epoch=LEGACY)
        base = campfire(5000, "selection", 0.5).state
        def gap(share: float) -> float:
            state = dataclasses.replace(base, hp=round(share * base.max_hp))
            rest, smith = player.scores(state, options, "campfire")
            return rest - smith

        self.assertGreaterEqual(gap(0.1) - gap(0.9), 1.0)

    def test_boss_signal_survives_state_encoding(self):
        """Each realistic state appears with both bosses and opposite labels."""
        from spire_learn.neural.run_policy import load_run_policy, train_run_policy

        bosses = ("the_guardian", "hexaghost")
        options = (Option("rest_action", "rest"), Option("rest_action", "smith"))

        def paired_rows(indices, split):
            for index in indices:
                template = make_row(index, split, count=2)
                rng = random.Random(index)
                deck = tuple((rng.choice(CARDS), rng.choice((0, 0, 1)), 0) for _ in range(rng.randint(15, 40)))
                state = replace(template.state, deck=deck)
                for chosen, boss in enumerate(bosses):
                    yield replace(template, state=replace(state, boss=boss), type="campfire",
                                  options=options, chosen=chosen)

        rows = [*paired_rows(range(64), "train"), *paired_rows(range(1000, 1032), "selection")]
        config = CONFIG.replace("max_epochs = 2", "max_epochs = 20").replace("patience = 4", "patience = 20")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.toml").write_text(config)
            write_dataset(root / "rows.jsonl", rows)
            summary = train_run_policy(root / "config.toml", root / "rows.jsonl", root / "out",
                                       rules_epoch="gym-1.2.4")
            self.assertGreaterEqual(summary["selection"]["all"]["top1"], 0.9)
            player = load_run_policy(root / "out", expected_epoch=LEGACY)

        for example in paired_rows([5000], "selection"):
            scores = player.scores(example.state, example.options, example.type)
            self.assertGreater(scores[example.chosen], scores[1 - example.chosen])

    def test_shipped_config_loads(self):
        from spire_learn.neural.run_policy import load_run_policy_config

        config = load_run_policy_config(Path(__file__).resolve().parents[2]
                                        / "configs/neural/run-decisions/run-policy-ironclad-v1.toml")
        self.assertEqual((config.seed, config.batch, config.patience, config.device), (20261129, 256, 4, "cpu"))


if __name__ == "__main__":
    unittest.main()
