"""Host-only checks for the emerald repair dataset."""

import json
from pathlib import Path
import tempfile
import unittest

from spire_learn.neural.gym_contracts import PINNED_CONTRACT
from spire_learn.neural.run_policy import RunPolicyError
from spire_learn.neural.run_policy_repair import load_emerald_rows
from tests.support import lift_training_holds
from tests.unit.test_run_policy_clone import clone_row, write_rows

EPOCH = PINNED_CONTRACT.rules_epoch  # the rollouts' recorded epoch and the loads' expected one
IDENTITY = "e" * 64  # the recorded stage2-train panel identity (full_run_entry.panel_identity)


def write_runs(chunk: Path, runs, **censors) -> None:
    """The chunk's ``runs.jsonl``: one completed row per run, censored with ``censors[run]`` as its reason."""
    write_rows(chunk / "runs.jsonl", [{"run_id": run, "episode_return": 1, "censored": run in censors,
                                       **({"censor_reason": censors[run]} if run in censors else {})}
                                      for run in runs])


class EmeraldRowsTests(unittest.TestCase):
    def setUp(self):
        # Emerald repair is held in gym-1.2.9 (test_training_holds); lift only its hold to reach the reader's checks.
        self.enterContext(lift_training_holds("emerald_repair"))

    def test_load_emerald_rows_relabels_and_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            chunk = Path(directory) / "train" / "round1" / "chunk-10" / "runs"
            chunk.mkdir(parents=True)
            summary = chunk / "summary.json"
            summary.write_text(json.dumps({"aggregates": {"runs": 100}, "provenance": {
                "partition": "train", "panel": {"name": "stage2-train", "identity": IDENTITY, "round": 1},
                "stage2": {"sample": True, "round": 1}, "rules_epoch": EPOCH,
            }}))
            data = chunk / "policy_decisions.jsonl"
            recorded = [clone_row(f"run{i}", decision=j) for i in range(100) for j in (1, 2)]
            for row in recorded[1::2]:
                row["options"].reverse()
                row["chosen"] = 0
            write_rows(data, recorded + [{"type": "card_reward", "run": "run3"}])
            write_runs(chunk, [f"run{i}" for i in range(100)])
            rows = load_emerald_rows([chunk], expected_epoch=EPOCH)
            self.assertTrue(rows.train)
            self.assertTrue(rows.holdout)
            self.assertEqual(len(rows.train) + len(rows.holdout), 200)
            relabelled = (*rows.train, *rows.holdout)
            self.assertEqual({row.chosen for row in relabelled}, {0, 1})
            self.assertTrue(all(row.options[row.chosen].ident == "emerald" and row.rule == "key:emerald-reward"
                                for row in relabelled))
            self.assertFalse({row.run for row in rows.train} & {row.run for row in rows.holdout})
            self.assertEqual(len(rows.dataset_sha256), 64)
            data.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in recorded))
            self.assertEqual(load_emerald_rows([chunk], expected_epoch=EPOCH), rows)

            write_rows(data, [])
            with self.assertRaisesRegex(RunPolicyError, "zero emerald"):
                load_emerald_rows([chunk], expected_epoch=EPOCH)
            write_rows(data, recorded)
            for partition, panel, sample in (("selection", "stage2-train", True),
                                              ("train", "selection", True), ("train", "stage2-train", False)):
                with self.subTest(partition=partition, panel=panel, sample=sample):
                    summary.write_text(json.dumps({"aggregates": {"runs": 100}, "provenance": {
                        "partition": partition, "panel": {"name": panel, "identity": IDENTITY, "round": 1},
                        "stage2": {"sample": sample, "round": 1}, "rules_epoch": EPOCH,
                    }}))
                    with self.assertRaises(RunPolicyError):
                        load_emerald_rows([chunk], expected_epoch=EPOCH)
            summary.unlink()
            with self.assertRaisesRegex(RunPolicyError, "missing summary.json"):
                load_emerald_rows([chunk], expected_epoch=EPOCH)


    def test_same_chunk_name_in_distinct_rounds_uses_distinct_split_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            chunks = [Path(directory) / "train" / f"round{index}" / "chunk-10" / "runs" for index in (1, 2)]
            # Each round's panel records its own identity and round, so the same ordinals are distinct runs.
            for index, chunk in zip((1, 2), chunks):
                chunk.mkdir(parents=True)
                (chunk / "summary.json").write_text(json.dumps({"aggregates": {"runs": 100}, "provenance": {
                    "partition": "train", "stage2": {"sample": True, "round": index}, "rules_epoch": EPOCH,
                    "panel": {"name": "stage2-train", "identity": f"{index}" * 64, "round": index},
                }}))
                write_rows(chunk / "policy_decisions.jsonl", [clone_row(f"run{i}") for i in range(100)])
                write_runs(chunk, [f"run{i}" for i in range(100)])

            first, second = (load_emerald_rows([chunk], expected_epoch=EPOCH) for chunk in chunks)
            self.assertNotEqual({row.run for row in first.holdout}, {row.run for row in second.holdout})
            self.assertNotEqual(first.dataset_sha256, second.dataset_sha256)
            self.assertEqual(load_emerald_rows(chunks, expected_epoch=EPOCH),
                             load_emerald_rows(chunks[::-1], expected_epoch=EPOCH))
