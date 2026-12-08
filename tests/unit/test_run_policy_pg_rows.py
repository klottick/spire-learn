"""Synthetic rollout contract checks without Torch."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from spire_learn.neural.gym_contracts import PINNED_CONTRACT
from spire_learn.neural.run_policy import RunPolicyError
from spire_learn.neural.run_policy_pg import load_pg_config, load_rollout_rows
from spire_learn.neural.run_record import Option, RunStateRecord
from tests.support import lift_training_holds


PARENT = "a" * 64
EPOCH = PINNED_CONTRACT.rules_epoch  # the chunks' recorded rules epoch, and the loads' expected one
COMBAT = "c0" * 32
RECORD = RunStateRecord("ironclad", 20, 1, 5, 50, 80, 100, (), (), (), (False,) * 3, boss="slime_boss")
OPTIONS = (Option("key", "emerald_key"), Option("skip", "skip"))


def decision(run="r0", **changes):
    return {"run": run, "decision": 5, "type": "emerald_reward", "rule": "policy:emerald_reward",
            "record": RECORD.to_json(), "options": [option.to_json() for option in OPTIONS],
            "scores": [0.0, 0.0], "chosen": 1, "virtual": True, "return_before": 4.0,
            "partition": "train", "round": 1, "policy_summary_sha256": PARENT,
            "sampled": True, "logp": -0.6931471805599453, **changes}


def row_bytes(row):
    return ("  " + json.dumps(row) + "\r\n").encode()


def write_chunk(directory: Path, rows, *, runs=1, censored=0, drop_return=False, panel_changes=None,
                parent=PARENT, checkpoint=COMBAT, run_prefix="r", rules_epoch=EPOCH) -> Path:
    """A completed stage2-train chunk played by combat checkpoint ``checkpoint`` (None records no checkpoint)."""
    panel = {"name": "stage2-train", "partition": "train", "round": 1, "replica": 200}
    panel.update(panel_changes or {})
    summary = {"schema": "spire-learn-full-run-v1", "aggregates": {"runs": runs},
               "provenance": {"partition": "train", "panel": panel, "rules_epoch": rules_epoch, "stage2": {
                   "round": 1, "sample": True, "policy_summary_sha256": parent, "research_seed": 2026120201},
                   "checkpoint": None if checkpoint is None else {
                       "sha256": checkpoint, "files": {"model.pt": "d" * 64}}}}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(json.dumps(summary))
    (directory / "runs.jsonl").write_text("".join(json.dumps({
        "run_id": f"{run_prefix}{i}", "censored": i < censored,
        **({} if drop_return else {"episode_return": 10.0}),
    }) + "\n" for i in range(runs)))
    (directory / "policy_decisions.jsonl").write_bytes(b"".join(row_bytes(row) for row in rows))
    return directory


class RolloutRowsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        # PG is held in gym-1.2.9 (test_training_holds); lift only its hold to reach the reader's checks.
        self.enterContext(lift_training_holds("pg"))

    def load(self, rows, *, pin=COMBAT, **chunk):
        write_chunk(self.root, rows, **chunk)
        return load_rollout_rows([self.root], round=1, parent_sha256=PARENT, combat_checkpoint_sha256=pin,
                                 expected_epoch=EPOCH)

    row_bytes = staticmethod(row_bytes)

    def test_pins_combat_checkpoint(self):
        rows = self.load([decision()])
        self.assertEqual(rows.combat_checkpoint_sha256, COMBAT)
        self.assertEqual(rows.chunks[0]["provenance"]["checkpoint"]["sha256"], COMBAT)
        for label, pin, checkpoint in (("other pin", "b" * 64, COMBAT), ("no checkpoint", COMBAT, None),
                                       ("malformed pin", "C0" * 32, COMBAT)):
            with self.subTest(label), self.assertRaisesRegex(RunPolicyError, "combat checkpoint"):
                self.load([decision()], pin=pin, checkpoint=checkpoint)
        mixed = (write_chunk(self.root / "first", [decision("a0")], run_prefix="a"),
                 write_chunk(self.root / "second", [decision("b0")], run_prefix="b", checkpoint="b" * 64))
        with self.assertRaisesRegex(RunPolicyError, "combat checkpoint"):
            load_rollout_rows(mixed, round=1, parent_sha256=PARENT, combat_checkpoint_sha256=COMBAT,
                              expected_epoch=EPOCH)
        with self.assertRaisesRegex(RunPolicyError, "combat checkpoint"):
            load_rollout_rows(mixed, round=1, parent_sha256=PARENT, combat_checkpoint_sha256="b" * 64,
                              expected_epoch=EPOCH)

    def test_refuses_non_train_rows(self):
        with self.assertRaisesRegex(RunPolicyError, "train partition"):
            self.load([decision(partition="selection")])
        with self.assertRaisesRegex(RunPolicyError, "stage2-train"):
            self.load([decision()], panel_changes={"partition": "final"})

    def test_refuses_wrong_parent(self):
        with self.assertRaisesRegex(RunPolicyError, "parent"):
            self.load([decision(policy_summary_sha256="b" * 64)])

    def test_refuses_unsampled_rows(self):
        with self.assertRaisesRegex(RunPolicyError, "sampled"):
            self.load([decision(sampled=False)])
        row = decision()
        del row["logp"]
        with self.assertRaisesRegex(RunPolicyError, "logp"):
            self.load([row])

    def test_refuses_wrong_round_and_missing_return(self):
        with self.assertRaisesRegex(RunPolicyError, "round"):
            self.load([decision(round=2)])
        with self.assertRaisesRegex(RunPolicyError, "episode_return"):
            self.load([decision()], drop_return=True)

    def test_censored_runs_dropped_and_capped(self):
        kept = decision("r3")
        rows = self.load([decision(), kept], runs=100, censored=1)
        self.assertEqual((rows.total_runs, rows.censored_runs, rows.censored_rows), (100, 1, 1))
        self.assertEqual([row.run for row in rows], ["r3"])
        self.assertEqual(rows.dataset_sha256, hashlib.sha256(self.row_bytes(kept)).hexdigest())
        self.assertEqual(self.load([kept], runs=100, censored=2).censored_runs, 2)
        with self.assertRaisesRegex(RunPolicyError, "censored"):
            self.load([kept], runs=100, censored=3)

    def test_virtual_and_physical_rows_can_share_decision_index(self):
        virtual = decision()
        physical = decision(type="potion_reward", rule="policy:potion_reward", virtual=False, chosen=0)
        rows = self.load([virtual, {"rule": "mechanical:proceed"}, physical])
        self.assertEqual([row.type for row in rows], ["emerald_reward", "potion_reward"])
        self.assertEqual(rows[0].options[1], Option("skip", "skip"))
        self.assertEqual([row.return_to_go for row in rows], [6.0, 6.0])
        self.assertEqual(rows.dataset_sha256,
                         hashlib.sha256(self.row_bytes(virtual) + self.row_bytes(physical)).hexdigest())
        with self.assertRaisesRegex(RunPolicyError, "duplicate"):
            self.load([virtual, virtual])

    def test_pinned_config_and_unknown_key(self):
        config = load_pg_config(Path(__file__).resolve().parents[2] /
                                "configs/neural/run-decisions/run-policy-ironclad-s2-pg.toml")
        self.assertEqual((config.lr, config.epochs, config.minibatch, config.seed_base), (1e-4, 3, 2048, 20261202))
        self.assertEqual(config.rollout_runs, 16384)
        path = self.root / "config.toml"
        path.write_text("mystery = 1\n")
        with self.assertRaisesRegex(RunPolicyError, "unknown"):
            load_pg_config(path)
