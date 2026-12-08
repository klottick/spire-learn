"""The PG entry's combat-checkpoint pin, checked before any Torch work."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.neural import run_policy_pg_entry as entry
from spire_learn.neural.run_policy import ARCHITECTURE_V4, sha256_file
from tests.support import lift_training_holds
from tests.unit.test_run_policy_pg_rows import COMBAT, EPOCH, decision, write_chunk


class PgEntryCombatPinTests(unittest.TestCase):
    def test_pg_entry_requires_combat_pin(self):
        # PG updates are held in the pinned epoch (test_training_holds); lift PG's hold, in the entry's preflight and
        # in load_rollout_rows, to reach the combat pin.
        with tempfile.TemporaryDirectory() as directory, patch.object(entry, "PG_HOLD_EPOCHS", frozenset()), \
                lift_training_holds("pg"):
            root = Path(directory).resolve()
            parent = root / "parent"
            parent.mkdir()
            (parent / "summary.json").write_text(json.dumps(
                {"architecture": ARCHITECTURE_V4, "provenance": {"round": 0}, "rules_epoch": EPOCH}))
            parent_sha = sha256_file(parent / "summary.json")
            chunks = [write_chunk(root / f"chunk-{i}", [decision(f"c{i}-r0", policy_summary_sha256=parent_sha)],
                                  run_prefix=f"c{i}-r", parent=parent_sha, checkpoint=sha)
                      for i, sha in enumerate((COMBAT, "c" * 64))]
            config = root / "pg.toml"
            config.write_text("threads = 1\n")
            output = root / "output"
            base = ["--parent", str(parent), "--reference", str(parent), "--config", str(config),
                    "--round", "1", "--output", str(output)]

            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exit:
                entry.main([*base, "--rollouts", str(chunks[0])])
            self.assertEqual(exit.exception.code, 2)
            self.assertIn("--combat-checkpoint", stderr.getvalue())

            for label, rollouts, pin in (("mismatch", chunks[:1], "c" * 64), ("mixed", chunks, COMBAT)):
                with self.subTest(label), contextlib.redirect_stderr(io.StringIO()) as stderr:
                    code = entry.main([*base, "--rollouts", *map(str, rollouts), "--combat-checkpoint", pin])
                    self.assertEqual(code, 1)
                    self.assertIn("RunPolicyError", stderr.getvalue())
                    self.assertIn("combat checkpoint", stderr.getvalue())
            self.assertFalse(output.exists())
