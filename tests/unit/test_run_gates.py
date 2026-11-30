"""Gate R2 logic on synthetic chunk directories using the real runs.jsonl/summary.json field names."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.neural import run_gates as rg


FULL = {"kind": "stage1", "policy": "/p", "arm": "full", "keys": "on"}
CARD = {"kind": "stage1", "policy": "/p", "arm": "card-only", "keys": "off"}


def row(i: int, floors: int, heart: bool = False, censored: bool = False) -> dict:
    return {"index": i, "seed": 1000 + i, "floors_reached": floors, "heart_victory": heart,
            "censored": censored, "censor_reason": "run_cap" if censored else None}


def summary(noncombat="noncombat-heuristic-v1", **over) -> dict:
    prov = {"panel": {"identity": "pid", "name": "selection-256"}, "character": "ironclad",
            "combat_player": "student", "checkpoint": "ckpt-hash", "checkpoint_model_config": {"m": 1},
            "seed": rg.R2_SEED, "gym_revision": "rev", "partition": "selection",
            "noncombat_player": noncombat,
            "learner": {"revision": "a" * 40, "dirty": False, "dirty_paths": [], "source": "runner"},
            "gym_build": {"revision": "rev", "dirty": False, "profile": "release"}}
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
        good = write_arm(self.root, "s", lambda i: 20 + (i % 2) * 3, noncombat=FULL)
        extra = write_arm(self.root, "x", lambda i: 20 - (i % 2) * 3, noncombat=CARD)
        code, _ = self.run_cli("r2", "--stage1", *good, "--heuristic", *h,
                               "--arm", "worse=" + ",".join(extra), "--out", str(out))
        self.assertEqual(code, 0)
        doc = json.loads(out.read_text())
        self.assertEqual(doc["verdict"], "PASS")
        self.assertEqual(doc["higher"], 128)
        self.assertEqual(doc["report_only"]["worse"]["lower"], 128)  # report-only arm never changes the exit
        self.assertEqual(doc["censoring"]["stage1"]["total"], 0)
        self.assertEqual(doc["provenance"]["panel_identity"], "pid")
        bad = write_arm(self.root, "b", lambda i: 20 - (i % 2) * 3, noncombat=FULL)
        code, _ = self.run_cli("r2", "--stage1", *bad, "--heuristic", *h, "--out", str(out))
        self.assertEqual(code, 5)
        self.assertEqual(json.loads(out.read_text())["verdict"], "FAIL")
        same = write_arm(self.root, "e", lambda i: 20, noncombat=FULL)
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
        s = write_arm(self.root, "s", lambda i: 25, capped=lambda i: i < 5, noncombat=FULL)
        code, _ = self.run_cli("r2", "--stage1", *s, "--heuristic", *h, "--out", out.as_posix())
        self.assertEqual(code, 6)
        doc = json.loads(out.read_text())
        self.assertEqual(doc["verdict"], "STOP")
        self.assertEqual((doc["censoring"]["stage1"]["total"], doc["censoring"]["heuristic"]["total"]), (5, 2))
        # two more is not enough; capped runs keep their floors
        s = write_arm(self.root, "t", lambda i: 25, capped=lambda i: i < 4, noncombat=FULL)
        code, _ = self.run_cli("r2", "--stage1", *s, "--heuristic", *h, "--out", out.as_posix())
        self.assertEqual(code, 0)

    def test_arm_roles_verified(self) -> None:
        out = str(self.root / "o.json")
        h = write_arm(self.root, "h", lambda i: 20)
        s = write_arm(self.root, "s", lambda i: 25, noncombat=FULL)
        c = write_arm(self.root, "c", lambda i: 25, noncombat=CARD)
        keysoff = write_arm(self.root, "k", lambda i: 25, noncombat={**FULL, "keys": "off"})
        otherpol = write_arm(self.root, "q", lambda i: 25, noncombat={**CARD, "policy": "/z"})
        bad = {
            "swapped": ("r2", "--stage1", *h, "--heuristic", *s),
            "same dir both sides": ("r2", "--stage1", *h, "--heuristic", *h),
            "report-only as stage1": ("r2", "--stage1", *c, "--heuristic", *h),
            "keys off gated": ("r2", "--stage1", *keysoff, "--heuristic", *h),
            "arm is heuristic": ("r2", "--stage1", *s, "--heuristic", *h, "--arm", "x=" + ",".join(h)),
            "arm equals gated": ("r2", "--stage1", *s, "--heuristic", *h, "--arm", "x=" + ",".join(s)),
            "arm other policy": ("r2", "--stage1", *s, "--heuristic", *h, "--arm", "x=" + ",".join(otherpol)),
            "duplicate arms": ("r2", "--stage1", *s, "--heuristic", *h, "--arm", "x=" + ",".join(c),
                               "--arm", "y=" + ",".join(c)),
        }
        for label, args in bad.items():
            self.assertEqual(self.run_cli(*args, "--out", out)[0], 2, label)
        self.assertEqual(self.run_cli("r2", "--stage1", *s, "--heuristic", *h,
                                      "--arm", "x=" + ",".join(c), "--out", out)[0], 0)

    def test_stage1_hash_mismatch_refused(self) -> None:
        out = str(self.root / "o.json")
        h = write_arm(self.root, "h", lambda i: 20)
        blk = {"policy_summary_sha256": "a", "path_rules_sha256": "r", "act_elites_sha256": "e"}
        s = write_arm(self.root, "s", lambda i: 25, noncombat=FULL, stage1=blk)
        c = write_arm(self.root, "c", lambda i: 25, noncombat=CARD,
                      stage1={**blk, "path_rules_sha256": None, "act_elites_sha256": None})
        self.assertEqual(self.run_cli("r2", "--stage1", *s, "--heuristic", *h, "--arm", "x=" + ",".join(c),
                                      "--out", out)[0], 0)
        c2 = write_arm(self.root, "d", lambda i: 25, noncombat=CARD, stage1={**blk, "policy_summary_sha256": "b"})
        self.assertEqual(self.run_cli("r2", "--stage1", *s, "--heuristic", *h, "--arm", "x=" + ",".join(c2),
                                      "--out", out)[0], 2)

    def test_learner_and_gym_build_provenance_compared_and_clean(self) -> None:
        """Minor 5: every arm on one learner commit and Gym build, and neither tree dirty."""
        out = str(self.root / "o.json")
        h = write_arm(self.root, "h", lambda i: 20)
        s = write_arm(self.root, "s", lambda i: 25, noncombat=FULL)
        self.assertEqual(self.run_cli("r2", "--stage1", *s, "--heuristic", *h, "--out", out)[0], 0)
        doc = json.loads(Path(out).read_text())
        self.assertEqual((doc["provenance"]["learner_revision"], doc["provenance"]["learner_dirty"],
                          doc["provenance"]["gym_build_dirty"]), ("a" * 40, False, False))
        clean = {"revision": "a" * 40, "dirty": False, "dirty_paths": [], "source": "runner"}
        cases = {
            "other learner commit": {"learner": {**clean, "revision": "b" * 40}},
            "dirty learner": {"learner": {**clean, "dirty": True, "dirty_paths": [" M x.py"]}},
            "unknown learner dirty state": {"learner": {**clean, "dirty": None}},
            "no learner revision": {"learner": {**clean, "revision": None}},
            "dirty gym build": {"gym_build": {"revision": "rev", "dirty": True, "profile": "release"}},
            "no learner record": {"learner": None},
        }
        for n, (label, over) in enumerate(cases.items()):
            bad = write_arm(self.root, f"b{n}", lambda i: 25, noncombat=FULL, **over)
            code, err = self.run_cli("r2", "--stage1", *bad, "--heuristic", *h, "--out", out)
            self.assertEqual(code, 2, label)
        # The heuristic arm is held to the same rule.
        dirty_h = write_arm(self.root, "dh", lambda i: 20, gym_build={"revision": "rev", "dirty": True})
        code, err = self.run_cli("r2", "--stage1", *s, "--heuristic", *dirty_h, "--out", out)
        self.assertEqual(code, 2)
        self.assertIn("dirty", err)

    def test_partition_and_panel_pinned(self) -> None:
        out = str(self.root / "o.json")
        for label, over in {"partition": {"partition": "final"},
                            "panel": {"panel": {"identity": "pid", "name": "final-512"}}}.items():
            h = write_arm(self.root, "h" + label, lambda i: 20, **over)
            s = write_arm(self.root, "s" + label, lambda i: 25, noncombat=FULL, **over)
            self.assertEqual(self.run_cli("r2", "--stage1", *s, "--heuristic", *h, "--out", out)[0], 2, label)

    def test_malformed_rows_refused(self) -> None:
        out = str(self.root / "o.json")
        h = write_arm(self.root, "h", lambda i: 20)
        for n, (field, value) in enumerate([("floors_reached", None), ("floors_reached", "9"),
                                             ("heart_victory", 1), ("censored", "no"), ("censored", None)]):
            s = write_arm(self.root, f"s{n}", lambda i: 25, noncombat=FULL)
            path = Path(s[0]) / "runs.jsonl"
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            rows[3][field] = value
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(self.run_cli("r2", "--stage1", *s, "--heuristic", *h, "--out", out)[0], 2, (field, value))
        s = write_arm(self.root, "sm", lambda i: 25, noncombat=FULL)
        path = Path(s[0]) / "runs.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        del rows[3]["floors_reached"]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual(self.run_cli("r2", "--stage1", *s, "--heuristic", *h, "--out", out)[0], 2)


if __name__ == "__main__":
    unittest.main()
