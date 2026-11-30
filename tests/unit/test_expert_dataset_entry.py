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
    """The fixture run with floor 11 made act 1's boss chest, so every strong type has a row."""
    run = json.loads(BASE.read_text())
    run["path_per_floor"][10] = None
    run["campfire_choices"] = run["campfire_choices"][:1]
    run["master_deck"][run["master_deck"].index("Shrug It Off+1")] = "Shrug It Off"
    run["boss_relics"] = [{"picked": "Black Star", "not_picked": ["Sozu", "Runic Dome"]}]
    run["relics"].append("Black Star")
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

    def _run(self, *extra_raw: Path, output: Path | None = None, raw_dirs: tuple = ()) -> int:
        args = []
        for raw in raw_dirs or (self.raw, *extra_raw):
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
        for field, path in {
            "pickup_deltas_sha256": "run-decisions/pickup-deltas.json",
            "counter_conventions_sha256": "run-decisions/counter-conventions.json",
            "encounter_map_sha256": "standard/encounter-map.json",
        }.items():
            with self.subTest(field=field):
                self.assertEqual(cov[field], hashlib.sha256((ROOT / "configs/neural" / path).read_bytes()).hexdigest())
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
        self.assertEqual(self._run(), 3)  # the cells are undefined, but no share is below the bar
        cov = self._coverage()
        self.assertEqual(cov["failures"], [])
        cell = cov["characters"]["ironclad"]["card_reward"]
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

    def test_conflicting_copies_excluded_in_either_order(self):
        for low_first in (True, False):
            with self.subTest(low_first=low_first):
                a, b = self.tmp / f"a{low_first}", self.tmp / f"b{low_first}"
                a.mkdir(), b.mkdir()
                a20, low = _base(), _base()
                low["ascension_level"] = 15
                first, second = (low, a20) if low_first else (a20, low)
                _write(a, first)
                _write(b, second)
                out = self.tmp / f"out{low_first}"
                self.assertEqual(self._run(output=out, raw_dirs=(a, b)), 3)
                cov = json.loads((out / "coverage.json").read_text())
                self.assertEqual(cov["runs"], 0)
                self.assertEqual([(m["stage"], m["error"]) for m in cov["malformed"]], [("dedup", "ValueError")] * 2)

    def test_malformed_inputs_recorded_and_skipped(self):
        _write(self.raw, _base())
        (self.raw / "bad-json.json").write_text("{not json")
        (self.raw / "bad-utf8.json").write_bytes(b"\xff\xfe")
        (self.raw / "list.json").write_text("[1]")
        (self.raw / "no-ts.json").write_text(json.dumps({"ascension_level": 20, "floor_reached": 3}))
        null_asc = _base(1000000007)
        null_asc["ascension_level"] = None
        _write(self.raw, null_asc)
        broken = _base(1000000008)
        broken["path_per_floor"] = None  # decisions() raises for this run only
        _write(self.raw, broken)
        self.assertEqual(self._run(), 3)
        cov = self._coverage()
        self.assertEqual(cov["runs"], 2)
        stages = sorted((Path(m["path"]).name, m["stage"]) for m in cov["malformed"])
        self.assertIn(("1000000008.json", "decisions"), stages)
        self.assertEqual(sum(m["stage"] == "parse" for m in cov["malformed"]), 5)
        self.assertTrue(all(len(m["message"]) <= 200 and set(m) == {"path", "stage", "error", "message"}
                            for m in cov["malformed"]))
        self.assertGreater(cov["characters"]["ironclad"]["card_reward"]["rows"], 0)

    def test_coverage_written_on_abort(self):
        _write(self.raw, _base())
        original = entry.ed.decisions
        entry.ed.decisions = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            with self.assertRaises(RuntimeError):
                self._run()
        finally:
            entry.ed.decisions = original
        self.assertIn("RuntimeError", self._coverage()["aborted"])

    def test_undefined_cell_exits_3(self):
        run = _base()
        run["master_deck"].append("Carnage")  # every ironclad card_reward drops for a rebuild reason
        _write(self.raw, run)
        self.assertEqual(self._run(), 3)
        cov = self._coverage()
        self.assertIn(["ironclad", "card_reward"], cov["undefined_cells"])
        self.assertIsNone(cov["characters"]["ironclad"]["card_reward"]["matching_share"])

    def test_code_revision_without_git(self):
        original = entry.subprocess.run
        entry.subprocess.run = lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("git"))
        try:
            self.assertEqual(entry._code_revision(), {"head": None, "dirty": None})
        finally:
            entry.subprocess.run = original


if __name__ == "__main__":
    unittest.main()
