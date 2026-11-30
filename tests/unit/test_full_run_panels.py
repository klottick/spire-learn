"""Stage-2 seed allocation and CLI chunk limits."""

import contextlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

from scripts.neural import full_run_entry as full
from spire_learn.neural.cases import environment_seed_for


class Stage2PanelTests(unittest.TestCase):
    def test_stage2_train_ordinals_disjoint(self):
        start = environment_seed_for("train", replica=200, ordinal=0)
        held_out = {
            seed for panel in ("selection-256", "final-512", "smoke")
            for character in full.CHARACTERS for seed in full.panel_seeds(panel, character)
        }
        self.assertTrue(all(not start <= seed < start + 2**32 for seed in held_out))
        for char_index, character in enumerate(full.CHARACTERS):
            for round_index in range(64):
                expected = start + char_index * 2**22 + round_index * 2**16
                actual = [full.stage2_train_seed(character, round_index, i) for i in range(2**16)]
                self.assertEqual(actual, list(range(expected, expected + 2**16)))
                self.assertLess(actual[-1], start + 2**32)

        root = Path(__file__).resolve().parents[2]
        for directory, suffixes in (("configs/neural", {".toml", ".json"}), ("src", {".py"})):
            for path in (root / directory).rglob("*"):
                if path.suffix in suffixes:
                    self.assertIsNone(re.search(r"\breplica\w*['\"]?\s*[:=]\s*200\b",
                                                path.read_text(encoding="utf-8")), path)

    def test_train_chunk_limit(self):
        common = ["--combat-player", "checkpoint:/fake", "--seed", "2026120201",
                  "--output", str(full.OUTPUT_ROOT / "unit-stage2-panel")]
        with patch.object(full, "run_chunk", return_value={"aggregates": {}}) as run, \
                patch.dict(full.os.environ), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(full.main([*common, "--panel", "stage2-train", "--round", "63",
                                        "--runs", "65280:256"]), 0)
            self.assertEqual(run.call_args.args[0].runs, (65280, 256))
        for panel, count, extra in (("stage2-train", 257, ["--round", "0"]),
                                    ("selection-256", full.CHUNK_RUNS + 1, [])):
            with patch.object(full, "run_chunk") as run, contextlib.redirect_stderr(io.StringIO()) as stderr, \
                    self.assertRaises(SystemExit):
                full.main([*common, "--panel", panel, "--runs", f"0:{count}", *extra])
            run.assert_not_called()
            self.assertIn("COUNT", stderr.getvalue())

    def chunk_args(self, **overrides):
        return Namespace(**{
            "panel": "stage2-train", "character": "ironclad", "round": 3, "smoke": False,
            "runs": (0, 1), "seed": 2026120201, "parallel": 1, "combat_player": ("checkpoint", "/fake"),
            "noncombat_player": full.NoncombatSpec(), "priority": full._ROOT / full.PRIORITY_PATH,
            "teachers": None, **overrides,
        })

    def test_stage2_train_chunk_summary_provenance(self):
        live = SimpleNamespace(rules_epoch="fake", standard_combat_fingerprint="fake")
        compact = {"fingerprint": "fake", "semantics": {"capacity_preset": "fake"}}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(full, "_check_gym", return_value=({}, "fake", live, None)), \
                patch.object(full, "compact_descriptor", return_value=compact), \
                patch.object(full.label, "checkpoint_sha256", return_value="fake"), \
                patch.object(full, "_results", return_value=iter(())):
            output = Path(directory) / "chunk"
            full.run_chunk(self.chunk_args(), output)
            panel = json.loads((output / "summary.json").read_text())["provenance"]["panel"]
        self.assertEqual((panel["partition"], panel["round"], panel["replica"]), ("train", 3, 200))

    def test_stage2_train_cli_refuses_invalid_round_or_seed(self):
        common = ["--panel", "stage2-train", "--combat-player", "checkpoint:/fake", "--runs", "0:1",
                  "--output", str(full.OUTPUT_ROOT / "unit-stage2-panel")]
        for round_args, seed, message in (
            ([], "2026120201", "requires --round in 0..63"),
            (["--round", "-1"], "2026120201", "requires --round in 0..63"),
            (["--round", "64"], "2026120201", "requires --round in 0..63"),
            (["--round", "3"], "1", "requires --seed 2026120201"),
        ):
            with self.subTest(round_args=round_args, seed=seed), patch.object(full, "run_chunk") as run, \
                    contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                full.main([*common, *round_args, "--seed", seed])
            run.assert_not_called()
            self.assertIn(message, stderr.getvalue())

    def test_stage2_train_chunk_refuses_unpinned_seed(self):
        with patch.object(full.label, "checkpoint_sha256", side_effect=AssertionError("read checkpoint")), \
                self.assertRaisesRegex(ValueError, "requires --seed 2026120201"):
            full.run_chunk(self.chunk_args(seed=1), Path("/unused"))
