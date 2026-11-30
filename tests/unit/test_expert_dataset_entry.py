"""The expert dataset entry on synthetic raw run directories (stage-0 acceptance, Ruling K)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.neural import expert_dataset_entry as entry

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "tests/fixtures/neural/runs/ironclad-base.json"
ALIASES = ROOT / "configs/neural/standard/name-aliases.json"
EVENTS = ROOT / "configs/neural/run-decisions/event-map.json"


def _base(timestamp: int = 1000000001) -> dict:
    run = json.loads(BASE.read_text())
    run["timestamp"] = timestamp
    return run


def _write(directory: Path, run: dict) -> None:
    (directory / f"{run['timestamp']}.json").write_text(json.dumps(run))


class EntryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.raw = self.tmp / "raw"
        self.raw.mkdir()
        self.out = self.tmp / "out"

    def _run(self, *extra_raw: Path, output: Path | None = None) -> int:
        args = []
        for raw in (self.raw, *extra_raw):
            args += ["--raw", str(raw)]
        args += ["--aliases", str(ALIASES), "--event-map", str(EVENTS), "--output", str(output or self.out)]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return entry.main(args)

    def _coverage(self) -> dict:
        return json.loads((self.out / "coverage.json").read_text())

    def test_entry_writes_rows_and_coverage(self):
        _write(self.raw, _base())
        self.assertEqual(self._run(), 0)
        rows = [json.loads(line) for line in (self.out / "ironclad.jsonl").read_text().splitlines()]
        self.assertTrue(rows)
        self.assertEqual({r["character"] for r in rows}, {"ironclad"})
        self.assertTrue((self.out / "ironclad-weak.jsonl").read_text().strip())
        cov = self._coverage()
        cell = cov["characters"]["ironclad"]["card_reward"]
        self.assertEqual(cell["rows"], sum(r["type"] == "card_reward" for r in rows))
        self.assertEqual(cell["matching_share"], 1.0)
        self.assertEqual(cell["rebuild_share"], 1.0)
        self.assertEqual(len(cov["inputs"][str(self.raw / "1000000001.json")]), 64)
        for key in ("aliases_sha256", "event_map_sha256", "card_metadata_sha256"):
            self.assertEqual(len(cov[key]), 64)
        self.assertIn("head", cov["code"])
        self.assertIn("dirty", cov["code"])
        self.assertEqual(cov["runs"], 1)

    def test_acceptance_failure_exits_3(self):
        run = _base()
        run["event_choices"][0]["player_choice"] = "Danced"  # logged choice not in the event map
        _write(self.raw, run)
        self.assertEqual(self._run(), 3)
        cov = self._coverage()
        cell = cov["characters"]["ironclad"]["event"]
        self.assertEqual((cell["rows"], cell["matching_share"]), (0, 0.0))
        self.assertEqual(cell["drops"], {"event_unmapped:Upgrade Shrine": 1})
        self.assertTrue((self.out / "ironclad.jsonl").exists())  # files are still written

    def test_matching_share_gates_not_rebuild_share(self):
        run = _base()
        run["master_deck"].append("Carnage")  # deck_unrecoverable: a rebuild loss, not a matching one
        _write(self.raw, run)
        self.assertEqual(self._run(), 0)
        cell = self._coverage()["characters"]["ironclad"]["card_reward"]
        self.assertEqual(cell["rows"], 0)
        self.assertEqual(cell["rebuild_share"], 0.0)
        self.assertEqual((cell["matching_drops"], cell["matching_share"]), (0, None))  # undefined, not gated
        self.assertEqual(set(cell["drops"]), {"deck_unrecoverable"})
        # One matching drop among 20 rows is 0.95, which passes; one more fails.
        self.assertEqual(entry.matching_share(19, 1), 0.95)
        self.assertEqual(entry.matching_share(0, 0), None)
        self.assertEqual(entry.share_failures({("ironclad", "event"): 0.9499}), [("ironclad", "event")])
        self.assertEqual(entry.share_failures({("ironclad", "event"): 0.95}), [])

    def test_matching_reasons_constant(self):
        for reason in ("event_unmapped:X", "event_option_unavailable:X", "unmapped_card:Y", "unmapped_relic:Y",
                       "unmapped_potion:Y", "unmapped_item:Y", "campfire_option_unavailable",
                       "smith_target_unavailable", "card_reward_option_unavailable"):
            self.assertTrue(entry.is_matching_reason(reason), reason)
        for reason in ("deck_unrecoverable", "untracked_deck_relic", "hp_unrecorded"):
            self.assertFalse(entry.is_matching_reason(reason), reason)

    def test_bias_check_reported(self):
        kept = _base(1000000001)
        lost = _base(1000000002)
        lost["victory"] = True
        lost["floor_reached"] = 30
        lost["master_deck"].append("Carnage")  # every decision of this run drops for a rebuild reason
        _write(self.raw, kept)
        _write(self.raw, lost)
        self.assertEqual(self._run(), 0)
        bias = self._coverage()["characters"]["ironclad"]["card_reward"]["bias"]
        self.assertGreater(bias["kept"]["n"], 0)
        self.assertEqual(bias["kept"]["victory_share"], 0.0)
        self.assertEqual(bias["kept"]["mean_floor_reached"], 12.0)
        self.assertEqual(bias["dropped"]["victory_share"], 1.0)
        self.assertEqual(bias["dropped"]["mean_floor_reached"], 30.0)
        self.assertEqual(set(bias["dropped"]["acts"]), {"1", "2", "3", "4"})
        self.assertEqual(sum(bias["dropped"]["acts"].values()), bias["dropped"]["n"])
        self.assertEqual(bias["dropped"]["acts"]["1"], bias["dropped"]["n"])

    def test_fit_and_tag_counts(self):
        run = _base()
        run["card_choices"][0]["not_picked"][0] = "Eruption"  # a purple card offered to Ironclad
        _write(self.raw, run)
        self.assertEqual(self._run(), 0)
        cell = self._coverage()["characters"]["ironclad"]["card_reward"]
        self.assertEqual(cell["fit"].get("fit:out_of_pool"), 1)

    def test_refuses_existing_output(self):
        _write(self.raw, _base())
        self.out.mkdir()
        with self.assertRaises(SystemExit):
            self._run()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_non_a20_runs_skipped(self):
        low = _base(1000000003)
        low["ascension_level"] = 15
        _write(self.raw, low)
        _write(self.raw, _base())
        self.assertEqual(self._run(), 0)
        cov = self._coverage()
        self.assertEqual((cov["runs"], cov["skipped_non_a20"]), (1, 1))
        ids = {json.loads(l)["run_id"] for l in (self.out / "ironclad.jsonl").read_text().splitlines()}
        self.assertEqual(ids, {"1000000001"})

    def test_duplicate_run_ids_once(self):
        other = self.tmp / "raw2"
        other.mkdir()
        _write(self.raw, _base())
        _write(other, _base())
        self.assertEqual(self._run(other), 0)
        self.assertEqual(self._coverage()["runs"], 1)
        differing = _base()
        differing["floor_reached"] = 13
        (other / "1000000001.json").write_text(json.dumps(differing))
        with self.assertRaises(ValueError):
            self._run(other, output=self.tmp / "out2")


if __name__ == "__main__":
    unittest.main()
