"""Host-only checks for the round-0 datasets."""

import json
from pathlib import Path
import tempfile
import unittest

from tests.neural.test_run_policy import make_row


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def clone_row(run="run0", **changes):
    return {
        "run": run, "decision": 1, "type": "emerald_reward", "partition": "train", "round": 0,
        "clone": True, "rule": "heuristic:rewards:leave", "policy_summary_sha256": "a" * 64,
        "record": make_row(0).state.to_json(), "return_before": 4,
        "options": [{"kind": "key", "ident": "emerald"}, {"kind": "skip", "ident": "skip", "extra2": [0.5]}],
        "chosen": 1, **changes,
    }


def write_chunk(path, rows, policy=()):
    path.mkdir()
    write_rows(path / "clone_decisions.jsonl", rows)
    write_rows(path / "policy_decisions.jsonl", policy)
    write_rows(path / "runs.jsonl", [
        {"run_id": run, "episode_return": 10, "reward_events": {"progress": 10}}
        for run in sorted({row["run"] for row in (*rows, *policy)})
    ])
    return path


class CloneTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "chunk"

    def test_clone_refuses_non_train(self):
        from spire_learn.neural.run_policy import build_clone_rows

        for stream in ("clone_decisions", "policy_decisions"):
            with self.subTest(stream=stream), tempfile.TemporaryDirectory() as directory:
                row = clone_row(partition="selection")
                chunk = write_chunk(Path(directory) / "chunk", [row] if stream == "clone_decisions" else [],
                                    [row] if stream == "policy_decisions" else [])
                with self.assertRaisesRegex(ValueError, "train"):
                    build_clone_rows([chunk])

    def test_clone_drops_single_option_rows_counted(self):
        from spire_learn.neural.run_policy import build_clone_rows

        row = clone_row()
        single = clone_row(decision=2, options=row["options"][:1], chosen=0)
        policy = {**row, "decision": 3, "type": "card_reward", "rule": "policy:card_reward", "clone": False}
        duplicate = {**policy, "decision": 1}
        rows = build_clone_rows([write_chunk(self.path, [row, single], [policy, duplicate])])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows.dropped_single_option, {"emerald_reward": 1})
        self.assertEqual([(item.decision, item.return_to_go) for item in rows.value_rows], [(1, 6), (2, 6), (3, 6)])

    def test_clone_label_is_rule_choice(self):
        from spire_learn.neural.run_policy import build_clone_rows

        [row] = build_clone_rows([write_chunk(self.path, [clone_row()])])
        self.assertEqual(row.chosen, 1)
        self.assertEqual(row.options[row.chosen].ident, "skip")
        self.assertIsNone(row.options[row.chosen].action)
        self.assertEqual(row.options[row.chosen].extra2, (0.5,))

    def test_round0_config_pins_and_refuses_unknown_keys(self):
        from spire_learn.neural.run_policy import load_round0_config, load_run_policy_config

        shipped = Path(__file__).resolve().parents[2] / "configs/neural/run-decisions/run-policy-ironclad-s2-round0.toml"
        config = load_round0_config(shipped)
        self.assertEqual(
            (config.clone_weight, config.expert_weight, config.return_weight, config.clone_holdout_share, config.seed),
            (1.0, 1.0, 0.5, 0.1, 20261202),
        )
        with self.assertRaisesRegex(ValueError, "unknown config keys"):
            load_run_policy_config(shipped)
        self.path.write_text("typo = 123\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unknown config keys"):
            load_round0_config(self.path)

    def test_entry_records_completed_chunk_provenance(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from scripts.neural import run_policy_clone_entry as entry
        from spire_learn.neural.run_policy import ADOPTED_V3_SHA

        chunk = write_chunk(self.path, [clone_row(policy_summary_sha256=ADOPTED_V3_SHA)])
        provenance = {
            "partition": "train", "panel": {"name": "stage2-train", "round": 0},
            "character": "ironclad", "noncombat_player": {"kind": "stage1", "arm": "full", "keys": "on"},
            "stage1": {"policy_summary_sha256": ADOPTED_V3_SHA}, "gym_build": "synthetic",
        }
        (chunk / "summary.json").write_text(json.dumps({"provenance": provenance}), encoding="utf-8")
        config = chunk.parent / "config.toml"
        config.write_text("", encoding="utf-8")
        output = chunk.parent / "output"
        report = {"status": "complete", "chosen": {}, "clone_counts": {}, "clone_census": {}}
        with patch.object(entry, "train_round0", return_value=report) as train, \
                patch.object(entry, "_learner_state", return_value={"dirty": False}), redirect_stdout(StringIO()):
            self.assertEqual(entry.main([
                "--config", str(config), "--clone-runs", str(chunk), "--expert", "expert", "--adopted", "adopted",
                "--adopted-sha", ADOPTED_V3_SHA, "--output", str(output),
            ]), 0)
        self.assertEqual(train.call_args.args[1].chunks[0]["provenance"], provenance)
        self.assertEqual(train.call_args.kwargs["provenance"]["learner"], {"dirty": False})
        self.assertEqual(train.call_args.kwargs["adopted_sha"], ADOPTED_V3_SHA)
