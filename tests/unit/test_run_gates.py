"""Gate R2 logic on synthetic chunk directories using the real runs.jsonl/summary.json field names."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.neural import run_gates as rg


def row(i: int, floors: int, heart: bool = False, censored: bool = False) -> dict:
    return {"index": i, "seed": 1000 + i, "floors_reached": floors, "heart_victory": heart,
            "censored": censored, "censor_reason": "run_cap" if censored else None}


def summary(noncombat="noncombat-heuristic-v1", **over) -> dict:
    prov = {"panel": {"identity": "pid", "name": "selection-256"}, "character": "ironclad",
            "combat_player": "student", "checkpoint": "ckpt-hash", "checkpoint_model_config": {"m": 1},
            "seed": rg.R2_SEED, "gym_revision": "rev", "partition": "selection",
            "noncombat_player": noncombat}
    prov.update(over)
    return {"schema": "s", "aggregates": {}, "provenance": prov}


def write_arm(root: Path, name: str, floors, chunks: int = 4, noncombat="noncombat-heuristic-v1",
              heart=lambda i: False, capped=lambda i: False, drop=None, **over) -> list[str]:
    per = rg.PANEL_RUNS // chunks
    dirs = []
    for c in range(chunks):
        d = root / f"{name}-{c}"
        d.mkdir()
        rows = [row(i, floors(i), heart(i), capped(i)) for i in range(c * per, (c + 1) * per) if i != drop]
        (d / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "summary.json").write_text(json.dumps(summary(noncombat, **over)))
        dirs.append(str(d))
    return dirs


class RunGatesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def run_cli(self, *args: str) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = rg.main(list(args))
        return code, err.getvalue()

    def test_rank_key_orders_floors_then_heart(self) -> None:
        self.assertGreater(rg.rank_key(row(0, 30)), rg.rank_key(row(0, 29, True)))
        self.assertGreater(rg.rank_key(row(0, 30, True)), rg.rank_key(row(0, 30)))
        self.assertEqual(rg.rank_key(row(0, 30)), (30, 0))

    def test_compare_counts_and_p(self) -> None:
        a = [row(i, 20 + (i % 3 == 0) * 2 - (i % 5 == 0) * 3 + (i % 7 == 0), i % 11 == 0) for i in range(30)]
        b = [row(i, 20, False) for i in range(30)]
        r = rg.compare(a, b)
        self.assertEqual(r["higher"] + r["lower"] + r["ties"], 30)
        exp_h = sum(rg.rank_key(x) > rg.rank_key(y) for x, y in zip(a, b))
        exp_l = sum(rg.rank_key(x) < rg.rank_key(y) for x, y in zip(a, b))
        self.assertEqual((r["higher"], r["lower"]), (exp_h, exp_l))
        self.assertEqual(r["p"], rg.mcnemar_exact(exp_h, exp_l))
        lo, hi = r["mean_floor_diff_ci95"]
        self.assertLessEqual(lo, r["mean_floor_diff"])
        self.assertGreaterEqual(hi, r["mean_floor_diff"])
        self.assertEqual(r, rg.compare(a, b))  # deterministic bootstrap
        # a Heart win breaks a floors tie
        r = rg.compare([row(0, 50, True)], [row(0, 50, False)])
        self.assertEqual((r["higher"], r["lower"], r["ties"]), (1, 0, 0))

    def test_mismatched_seeds_refused(self) -> None:
        a, b = [row(0, 10)], [{**row(0, 10), "seed": 9}]
        with self.assertRaises(rg.GateInputError):
            rg.compare(a, b)
        with self.assertRaises(rg.GateInputError):
            rg.compare([row(0, 10)], [row(1, 10)])

    def test_r2_pass_and_fail_exit_codes(self) -> None:
        out = self.root / "o.json"
        h = write_arm(self.root, "h", lambda i: 20)
        good = write_arm(self.root, "s", lambda i: 20 + (i % 2) * 3, noncombat={"kind": "stage1"})
        extra = write_arm(self.root, "x", lambda i: 20 - (i % 2) * 3, noncombat={"kind": "stage1", "arm": "c"})
        code, _ = self.run_cli("r2", "--stage1", *good, "--heuristic", *h,
                               "--arm", "worse=" + ",".join(extra), "--out", str(out))
        self.assertEqual(code, 0)
        doc = json.loads(out.read_text())
        self.assertEqual(doc["verdict"], "PASS")
        self.assertEqual(doc["higher"], 128)
        self.assertEqual(doc["report_only"]["worse"]["lower"], 128)  # report-only arm never changes the exit
        self.assertEqual(doc["censoring"]["stage1"]["total"], 0)
        self.assertEqual(doc["provenance"]["panel_identity"], "pid")
        bad = write_arm(self.root, "b", lambda i: 20 - (i % 2) * 3, noncombat={"kind": "stage1"})
        code, _ = self.run_cli("r2", "--stage1", *bad, "--heuristic", *h, "--out", str(out))
        self.assertEqual(code, 5)
        self.assertEqual(json.loads(out.read_text())["verdict"], "FAIL")
        same = write_arm(self.root, "e", lambda i: 20, noncombat={"kind": "stage1"})
        code, _ = self.run_cli("r2", "--stage1", *same, "--heuristic", *h, "--out", str(out))
        self.assertEqual(code, 5)

    def test_incomplete_or_mismatched_arms_refused(self) -> None:
        out = str(self.root / "o.json")
        h = write_arm(self.root, "h", lambda i: 20)
        cases = {
            "missing index": write_arm(self.root, "m", lambda i: 21, drop=7),
            "other panel": write_arm(self.root, "p", lambda i: 21, panel={"identity": "zzz", "name": "x"}),
            "other character": write_arm(self.root, "c", lambda i: 21, character="silent"),
            "other combat player": write_arm(self.root, "k", lambda i: 21, checkpoint="other"),
            "other research seed": write_arm(self.root, "r", lambda i: 21, seed=1),
        }
        for label, s in cases.items():
            code, err = self.run_cli("r2", "--stage1", *s, "--heuristic", *h, "--out", out)
            self.assertEqual(code, 2, label)
        good = write_arm(self.root, "g", lambda i: 21)
        # a report-only arm is checked too
        code, _ = self.run_cli("r2", "--stage1", *good, "--heuristic", *h,
                               "--arm", "x=" + ",".join(cases["other panel"]), "--out", out)
        self.assertEqual(code, 2)
        # a chunk without summary.json
        (Path(good[0]) / "summary.json").unlink()
        code, _ = self.run_cli("r2", "--stage1", *good, "--heuristic", *h, "--out", out)
        self.assertEqual(code, 2)
        # duplicated chunk covers an index twice
        dup = write_arm(self.root, "d", lambda i: 21)
        code, _ = self.run_cli("r2", "--stage1", *dup, dup[0], "--heuristic", *h, "--out", out)
        self.assertEqual(code, 2)

    def test_capped_runs_stop_rule(self) -> None:
        out = self.root / "o.json"
        h = write_arm(self.root, "h", lambda i: 20, capped=lambda i: i < 2)
        # stage-1 would pass, but has 3 more capped runs (5 vs 2)
        s = write_arm(self.root, "s", lambda i: 25, capped=lambda i: i < 5)
        code, _ = self.run_cli("r2", "--stage1", *s, "--heuristic", *h, "--out", out.as_posix())
        self.assertEqual(code, 6)
        doc = json.loads(out.read_text())
        self.assertEqual(doc["verdict"], "STOP")
        self.assertEqual((doc["censoring"]["stage1"]["total"], doc["censoring"]["heuristic"]["total"]), (5, 2))
        # two more is not enough; capped runs keep their floors
        s = write_arm(self.root, "t", lambda i: 25, capped=lambda i: i < 4)
        code, _ = self.run_cli("r2", "--stage1", *s, "--heuristic", *h, "--out", out.as_posix())
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
