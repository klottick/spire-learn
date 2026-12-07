"""The run-policy trainer records its learner state by the repo convention (stdlib only; no torch)."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.neural import distill_label_entry as label
from scripts.neural import run_policy_train_entry as entry
from spire_learn.neural import run_policy
from spire_learn.neural.gym_contracts import GYM_V1_2_8_CONTRACT
from tests.neural.test_run_policy import CONFIG, make_row


class TrainingDatasetTests(unittest.TestCase):
    def test_training_requires_a_named_boss(self):
        class TrainingReached(Exception):
            pass

        for boss in (None, "slime_boss"):
            with self.subTest(boss=boss), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config, data = root / "config.toml", root / "rows.jsonl"
                config.write_text(CONFIG)
                rows = [make_row(1).to_json(), make_row(2, "selection").to_json()]
                for row in rows:
                    row["state"].pop("boss", None)
                    if boss is not None:
                        row["state"]["boss"] = boss
                data.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with patch.dict("sys.modules", {"torch": object()}), \
                        patch.object(run_policy, "prepare_eval", side_effect=TrainingReached):
                    if boss is None:
                        outcome = self.assertRaisesRegex(run_policy.RunPolicyError, "pre-v2.*no boss field")
                    else:
                        outcome = self.assertRaises(TrainingReached)
                    with outcome:
                        run_policy.train_run_policy(config, data, root / "out", rules_epoch="gym-1.2.4")



class LearnerStateTests(unittest.TestCase):
    def test_runner_manifest_is_the_record(self):
        """Minor 1: in the container the runner's manifest names the head and dirty paths (git is unavailable)."""
        with tempfile.TemporaryDirectory() as directory:
            manifest = {"learner": {"head": "c" * 40, "dirty": [" M src/x.py"]}}
            (Path(directory) / "manifest.json").write_text(json.dumps(manifest))
            with patch.dict(os.environ, {"SPIRE_LEARN_RUNNER_OUTPUT": directory}), \
                    patch.object(entry.subprocess, "run", side_effect=OSError("no git in the container")):
                state = entry._learner_state()
        self.assertEqual(state, {"revision": "c" * 40, "dirty": True, "dirty_paths": [" M src/x.py"],
                                 "source": "runner"})

    def test_falls_back_to_git_then_to_an_explicit_null(self):
        with patch.object(label, "_learner_state", side_effect=subprocess.CalledProcessError(128, "git")), \
                patch.object(entry, "_git_state", return_value={"revision": "d" * 40, "dirty": False}) as git:
            self.assertEqual(entry._learner_state(), {"revision": "d" * 40, "dirty": False})
            git.assert_called_once()
        with patch.dict(os.environ, {}, clear=False), \
                patch.object(label, "_learner_state", side_effect=OSError("no git")), \
                patch.object(entry.subprocess, "run", side_effect=OSError("no git")):
            os.environ.pop("SPIRE_LEARN_RUNNER_OUTPUT", None)
            self.assertEqual(entry._learner_state()["revision"], None)

    def test_main_records_the_convention(self):
        recorded = {}

        def train(config, dataset, output, *, rules_epoch, provenance):
            recorded.update(provenance, rules_epoch=rules_epoch)
            return {"status": "complete", "chosen": {}, "selection": {}}

        fake_torch = type("torch", (), {"__version__": "test"})
        printed = io.StringIO()
        with redirect_stdout(printed), \
                patch.object(entry, "_learner_state", return_value={"revision": "e" * 40, "source": "runner"}), \
                patch.dict("sys.modules", {"torch": fake_torch}), \
                patch("spire_learn.neural.gym_contracts.PINNED_CONTRACT", GYM_V1_2_8_CONTRACT), \
                patch("spire_learn.neural.run_policy.load_run_policy_config", return_value=None), \
                patch("spire_learn.neural.run_policy.train_run_policy", side_effect=train), \
                patch.object(entry, "_check_output", return_value=None):
            code = entry.main(["--config", "c.toml", "--dataset", "d.jsonl", "--output", "/abs/out"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(printed.getvalue()), {"status": "complete", "chosen": {}, "selection_top1": {}})
        self.assertEqual(recorded["learner"], {"revision": "e" * 40, "source": "runner"})
        self.assertEqual(recorded["rules_epoch"], "gym-1.2.4")  # the pinned epoch (patched to an unheld one)


if __name__ == "__main__":
    unittest.main()
