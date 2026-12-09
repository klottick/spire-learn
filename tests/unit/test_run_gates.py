"""Paired gates on synthetic chunks with full-run row and provenance fields."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.neural import run_gates as rg
from spire_learn.neural.gym_contracts import PINNED_CONTRACT


FULL = {"kind": "stage1", "policy": "/p", "arm": "full", "keys": "on"}
CARD = {"kind": "stage1", "policy": "/p", "arm": "card-only", "keys": "off"}


# The current pair gates accept only arms played on the pinned Gym (gym_contracts.PINNED_CONTRACT).
PINNED = PINNED_CONTRACT.source_revision
EPOCH = PINNED_CONTRACT.rules_epoch


def row(i: int, floors: int, heart: bool = False, censored: bool = False) -> dict:
    return {"index": i, "seed": 1000 + i, "floors_reached": floors, "heart_victory": heart,
            "censored": censored, "censor_reason": "run_cap" if censored else None}


def summary(noncombat="noncombat-heuristic-v1", **over) -> dict:
    prov = {"panel": {"identity": "pid", "name": "selection-256"}, "character": "ironclad",
            "combat_player": "student", "checkpoint": "ckpt-hash", "checkpoint_model_config": {"m": 1},
            "seed": rg.R2_SEED, "gym_revision": PINNED, "partition": "selection",
            "noncombat_player": noncombat,
            "learner": {"revision": "a" * 40, "dirty": False, "dirty_paths": [], "source": "runner"},
            "gym_build": {"revision": PINNED, "dirty": False, "profile": "release"}}
    prov.update(over)
    return {"schema": "s", "aggregates": {}, "provenance": prov}


def write_arm(root: Path, name: str, floors, chunks: int = 4, noncombat="noncombat-heuristic-v1",
              heart=lambda i: False, capped=lambda i: False, drop=None, runs=256, **over) -> list[str]:
    per = runs // chunks
    dirs = []
    for c in range(chunks):
        d = root / f"{name}-{c}"
        d.mkdir()
        rows = [row(i, floors(i), heart(i), capped(i)) for i in range(c * per, (c + 1) * per) if i != drop]
        (d / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "summary.json").write_text(json.dumps(summary(noncombat, **over)))
        dirs.append(str(d))
    return dirs


def mark_search(dirs, *, summary=True, rows=True) -> list[str]:
    """Give chunks the producer's search-player markers: the summary's search keys and run rows' search_fights."""
    for directory in dirs:
        if summary:
            path = Path(directory) / "summary.json"
            data = json.loads(path.read_text())
            data["provenance"].update(SEARCH)
            path.write_text(json.dumps(data))
        if rows:
            path = Path(directory) / "runs.jsonl"
            lines = [json.loads(line) for line in path.read_text().splitlines()]
            path.write_text("".join(json.dumps({**r, "search_fights": 1}) + "\n" for r in lines))
    return dirs


class GateTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def run_cli(self, *args: str) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = rg.main(list(args))
        return code, err.getvalue()


class RunGatesTest(GateTestCase):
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


class PairGateTest(GateTestCase):
    def pair_arm(self, name, floors=lambda i: 20, **over):
        options = {"noncombat": FULL, "seed": 2026120101, "turn_cap": 500, "fight_cap": 10000,
                   "run_cap": 100000, "rules_epoch": EPOCH, "config_sha256": "config", **over}
        return write_arm(self.root, name, floors, **options)

    def run_pair(self, a, b, name="pair", gate=None, b_sha=None):
        out = self.root / f"{name}.json"
        return self.run_cli("pair", "--a", *a, "--b", *b, "--out", str(out),
                            *(("--gate", gate) if gate else ()), *(("--b-sha", b_sha) if b_sha else ()))

    def run_round(self, candidate, previous, round0, out, previous_sha, round0_sha):
        return self.run_cli("stage2-round", "--candidate", *candidate, "--previous", *previous,
                            "--previous-sha", previous_sha, "--round0", *round0, "--round0-sha", round0_sha,
                            "--out", str(out))

    def stage2_arm(self, name, floors=lambda i: 20, round_index=0, **over):
        return self.pair_arm(
            name, floors, noncombat={"kind": "stage2", "policy": f"/{name}", "sample": False},
            stage2={"policy_summary_sha256": name, "architecture": "s2",
                    "round": round_index, "policy_round": round_index, "sample": False,
                    "research_seed": over.get("seed", 2026120101),
                    "mechanical_set_sha256": "mechanical"},
            **over,
        )

    def test_stage2_gate_declares_rule_difference(self):
        stage1 = {"policy_summary_sha256": "baseline", "path_rules_sha256": "paths",
                  "act_elites_sha256": "elites", "probe": {"fights_per_elite": 8}}
        b = self.pair_arm("b", stage1=stage1)
        a = self.stage2_arm("a")
        self.assertEqual(self.run_pair(a, b, gate="R4")[0], 0)
        doc = json.loads((self.root / "pair.json").read_text())
        self.assertEqual(doc["provenance"]["stage1"], {"a": None, "b": stage1})
        self.assertEqual(doc["provenance"]["stage2"]["a"]["policy_summary_sha256"], "a")
        bad = self.stage2_arm("bad", turn_cap=501)
        code, error = self.run_pair(bad, b, "bad", gate="R4")
        self.assertEqual(code, 2)
        self.assertIn("turn_cap", error)
        path = Path(a[0]) / "summary.json"
        data = json.loads(path.read_text())
        data["provenance"]["stage2"]["mechanical_set_sha256"] = "different"
        path.write_text(json.dumps(data))
        code, error = self.run_pair(a, b, "mixed", gate="R4")
        self.assertEqual(code, 2)
        self.assertIn("first chunk", error)

    def test_stage2_round_rejects_if_either_pair_loses(self):
        a = self.stage2_arm("a", round_index=1)
        good = self.stage2_arm("good")
        bad = self.stage2_arm("bad", lambda i: 21)
        stopped = self.stage2_arm("stopped", capped=lambda i: i < 3)
        for n, (candidate, previous, round0, expected, verdicts, shas) in enumerate((
            (a, good, good, 0, ("PASS", "PASS"), ("good", "good")),
            (a, bad, good, 5, ("FAIL", "PASS"), ("bad", "good")),
            (a, good, bad, 5, ("PASS", "FAIL"), ("good", "bad")),
            (stopped, bad, good, 6, ("STOP", "STOP"), ("bad", "good")),
            (a, bad, [str(self.root / "missing")], 2, None, ("bad", "missing")),
        )):
            with self.subTest(expected=expected, verdicts=verdicts):
                out = self.root / f"round-{n}.json"
                code, error = self.run_round(candidate, previous, round0, out, *shas)
                self.assertEqual(code, expected, error)
                if verdicts is None:
                    self.assertFalse(out.exists())
                else:
                    doc = json.loads(out.read_text())
                    self.assertIs(doc["accepted"], expected == 0)
                    self.assertEqual(tuple(doc["pairs"][key]["verdict"] for key in
                                           ("previous", "round0")), verdicts)

    def test_stage2_round_pins_reference_shas(self):
        a = self.stage2_arm("a", round_index=1)
        previous = self.stage2_arm("previous")
        round0 = self.stage2_arm("round0")
        for n, (shas, field) in enumerate((
            (("previous", "round0"), None),
            (("round0", "round0"), "previous"),
            (("previous", "previous"), "round0"),
        )):
            with self.subTest(shas=shas):
                out = self.root / f"pinned-{n}.json"
                code, error = self.run_round(a, previous, round0, out, *shas)
                if field is None:
                    self.assertEqual(code, 0, error)
                else:
                    self.assertEqual(code, 2)
                    self.assertIn("policy_summary_sha256", error)
                    self.assertIn(f"--{field}:", error)
                    self.assertFalse(out.exists())
        for flag in ("--previous-sha", "--round0-sha"):
            argv = ["stage2-round", "--candidate", *a, "--previous", *previous, "--previous-sha", "previous",
                    "--round0", *round0, "--round0-sha", "round0", "--out", str(self.root / "missing-pin.json")]
            del argv[argv.index(flag):argv.index(flag) + 2]
            with self.subTest(missing=flag), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as exit:
                rg.main(argv)
            self.assertEqual(exit.exception.code, 2)

    def test_s2_final_pins_baseline_sha(self):
        options = {"runs": 512, "partition": "final", "seed": 2026120301,
                   "panel": {"identity": "final-pid", "name": "final-512"}}
        b = self.pair_arm("final-b", stage1={"policy_summary_sha256": "baseline"}, **options)
        a = self.stage2_arm("final-a", **options)
        for label, b_sha in (("missing", None), ("wrong", "other")):
            with self.subTest(label):
                code, error = self.run_pair(a, b, label, gate="S2-FINAL", b_sha=b_sha)
                self.assertEqual(code, 2)
                self.assertIn("--b-sha" if b_sha is None else "policy_summary_sha256", error)
                self.assertFalse((self.root / f"{label}.json").exists())
        self.assertEqual(self.run_pair(a, b, "pinned", gate="S2-FINAL", b_sha="baseline")[0], 0)
        doc = json.loads((self.root / "pinned.json").read_text())
        self.assertEqual(doc["provenance"]["stage1"]["b"]["policy_summary_sha256"], "baseline")
        # The pin is only for the gates that compare against a fixed reference policy.
        r3_a, r3_b = self.pair_arm("r3-a"), self.pair_arm("r3-b")
        code, error = self.run_pair(r3_a, r3_b, "r3", b_sha="baseline")
        self.assertEqual(code, 2)
        self.assertIn("--b-sha", error)

    def test_pair_s2_round_pin_is_optional(self):
        # Direct `pair --gate S2-ROUND` keeps its contract: --b-sha is optional, and checked if given.
        a = self.stage2_arm("a", round_index=1)
        b = self.stage2_arm("b")
        self.assertEqual(self.run_pair(a, b, "unpinned", gate="S2-ROUND"), (0, ""))
        self.assertEqual(json.loads((self.root / "unpinned.json").read_text())["verdict"], "PASS")
        self.assertEqual(self.run_pair(a, b, "pinned", gate="S2-ROUND", b_sha="b")[0], 0)
        code, error = self.run_pair(a, b, "wrong", gate="S2-ROUND", b_sha="other")
        self.assertEqual(code, 2)
        self.assertIn("stage2.policy_summary_sha256", error)
        self.assertFalse((self.root / "wrong.json").exists())
        code, error = self.run_pair(a, self.pair_arm("r4-b", stage1={"policy_summary_sha256": "s1"}), "r4",
                                    gate="R4", b_sha="s1")
        self.assertEqual(code, 2)
        self.assertIn("--b-sha", error)

    def test_s2_final_requires_final_panel(self):
        b = self.pair_arm("b", stage1={"policy_summary_sha256": "baseline"})
        a = self.stage2_arm("a")
        self.assertEqual(self.run_pair(a, b, gate="S2-FINAL", b_sha="baseline")[0], 2)
        options = {"runs": 512, "partition": "final", "seed": 2026120301,
                   "panel": {"identity": "final-pid", "name": "final-512"}}
        b = self.pair_arm("final-b", stage1={"policy_summary_sha256": "baseline"}, **options)
        a = self.stage2_arm("final-a", lambda i: 19, **options)
        self.assertEqual(self.run_pair(a, b, "final", gate="S2-FINAL", b_sha="baseline")[0], 0)
        doc = json.loads((self.root / "final.json").read_text())
        self.assertEqual((doc["lower"], doc["n"]), (512, 512))
        self.assertLess(doc["p"], 0.05)
        self.assertIs(doc["report_only"], True)
        wrong_options = {**options, "seed": 2026120101}
        wrong_a = self.stage2_arm("wrong-a", **wrong_options)
        wrong_b = self.pair_arm("wrong-b", stage1={"policy_summary_sha256": "baseline"}, **wrong_options)
        code, error = self.run_pair(wrong_a, wrong_b, "wrong-seed", gate="S2-FINAL", b_sha="baseline")
        self.assertEqual(code, 2)
        self.assertIn("2026120301", error)
        stopped = self.stage2_arm("final-stop", capped=lambda i: i < 3, **options)
        self.assertEqual(self.run_pair(stopped, b, "stop", gate="S2-FINAL", b_sha="baseline")[0], 6)

    def test_r3_default_unchanged(self):
        # Expected values captured from the base on these same synthetic arms.
        a = self.pair_arm("reg-a", lambda i: 19, stage1={"policy_summary_sha256": "candidate"})
        b = self.pair_arm("reg-b", stage1={"policy_summary_sha256": "baseline"})
        self.assertEqual(self.run_pair(a, b), (5, ""))
        doc = json.loads((self.root / "pair.json").read_text())
        identity = {
            "character": "ironclad", "checkpoint": "ckpt-hash", "checkpoint_model_config": {"m": 1},
            "combat_player": "student", "config_sha256": "config", "fight_cap": 10000,
            "gym_build_dirty": False, "gym_revision": PINNED, "learner_dirty": False,
            "panel_identity": "pid", "panel_name": "selection-256", "partition": "selection",
            "research_seed": 2026120101, "rules_epoch": EPOCH, "run_cap": 100000, "turn_cap": 500,
        }
        clean = {**identity, "learner_revision": "a" * 40}
        spec = {"kind": "stage1", "policy": "/p", "arm": "full", "keys": "on"}
        self.assertEqual(doc, {
            "a_minus_b_censored": 0, "alpha": 0.05,
            "bootstrap": {"resamples": 10000, "seed": 20261129}, "censor_stop_margin": 3,
            # Gym v1.2.9 re-pin, Task 4 (Ruling 2): both censor reason sets, the "observed floors" label and the
            # settled-pair sensitivity (no run is censored here, so it equals the main comparison).
            "censoring": {key: {"by_detail": {}, "by_reason": {}, "cap_total": 0, "fault_total": 0, "total": 0}
                          for key in ("a", "b")},
            "floors": "observed floors",
            "settled_sensitivity": {"bootstrap": {"resamples": 10000, "seed": 20261129}, "excluded_censored": 0,
                                    "higher": 0, "lower": 256, "mean_floor_diff": -1.0,
                                    "mean_floor_diff_ci95": [-1.0, -1.0], "n": 256, "p": 1.727233711018889e-77,
                                    "ties": 0},
            "gate": "R3", "higher": 0, "lower": 256, "mean_floor_diff": -1.0,
            "mean_floor_diff_ci95": [-1.0, -1.0], "n": 256, "p": 1.727233711018889e-77,
            # Since the Gym v1.2.9 re-pin, R3 arms share one learner revision, which the shared provenance records.
            "provenance": {**clean, "identities": {"a": clean, "b": clean},
                           "noncombat_player": {"a": spec, "b": spec},
                           "stage1": {"a": {"policy_summary_sha256": "candidate"},
                                      "b": {"policy_summary_sha256": "baseline"}}},
            "rank_key": ["floors_reached", "heart_victory"], "ties": 0, "verdict": "FAIL",
        })

    def test_pair_refuses_missing_identity_key(self):
        a, b = self.pair_arm("a"), self.pair_arm("b")
        for directory in a + b:
            path = Path(directory) / "summary.json"
            data = json.loads(path.read_text())
            del data["provenance"]["rules_epoch"]
            path.write_text(json.dumps(data))
        for name, arm in (("a", a), ("b", b)):
            with self.subTest(arm=name), self.assertRaisesRegex(rg.GateInputError, "rules_epoch"):
                rg.load_arm(arm, name, pair=True)

    def test_pair_records_stage1_provenance_and_accepts_identical_arms(self):
        stage1 = {"policy_summary_sha256": "policy", "path_rules_sha256": "paths",
                  "act_elites_sha256": "elites"}
        arm = self.pair_arm("identical", stage1=stage1)
        self.assertEqual(self.run_pair(arm, arm)[0], 0)
        result = json.loads((self.root / "pair.json").read_text())
        self.assertEqual(result["provenance"]["stage1"], {"a": stage1, "b": stage1})

    def test_pair_refuses_extended_identity_mismatches(self):
        stage1 = {"path_rules_sha256": "paths", "act_elites_sha256": "elites"}
        identity = {"turn_cap": 500, "fight_cap": 1024, "run_cap": 10000,
                    "rules_epoch": EPOCH, "config_sha256": None}
        baseline = self.pair_arm("b", stage1=stage1, **identity)
        for key in (*stage1, *identity):
            with self.subTest(key=key):
                stage1_a = {**stage1, key: "changed"} if key in stage1 else stage1
                identity_a = {**identity, key: "changed"} if key in identity else identity
                candidate = self.pair_arm(key, stage1=stage1_a, **identity_a)
                code, error = self.run_pair(candidate, baseline, key)
                self.assertEqual(code, 2)
                self.assertIn(key, error)

    def test_pair_accept_rule(self):
        baseline = self.pair_arm("b")
        for name, diff, count, code in (
            ("better", 1, 256, 0), ("small_loss", -1, 3, 0), ("worse", -1, 256, 5),
        ):
            with self.subTest(name=name):
                candidate = self.pair_arm(name, lambda i: 20 + diff * (i < count))
                self.assertEqual(self.run_pair(candidate, baseline, name)[0], code)
                result = json.loads((self.root / f"{name}.json").read_text())
                self.assertEqual(result["gate"], "R3")
                self.assertEqual(result["verdict"], "FAIL" if code else "PASS")
                self.assertEqual(result["higher"], count if diff > 0 else 0)
                self.assertEqual(result["lower"], count if diff < 0 else 0)
                self.assertEqual(result["ties"], 256 - count)
                self.assertEqual(result["p"] < 0.05, name != "small_loss")
                self.assertEqual(result["mean_floor_diff"], diff * count / 256)
                lo, hi = result["mean_floor_diff_ci95"]
                self.assertLessEqual(lo, result["mean_floor_diff"])
                self.assertGreaterEqual(hi, result["mean_floor_diff"])

    def test_pair_refuses_mixed_provenance(self):
        baseline = self.pair_arm("b")
        for field, value, identity_key in (
            ("gym_revision", "other", "not the pinned Gym"),
            ("panel", {"identity": "other", "name": "selection-256"}, "panel_identity"),
            ("checkpoint", "other", "checkpoint"),
            ("combat_player", "other", "combat_player"),
            ("partition", "final", "partition"),
        ):
            with self.subTest(field=field):
                code, err = self.run_pair(self.pair_arm(field, **{field: value}), baseline)
                self.assertEqual(code, 2)
                self.assertIn(identity_key, err)

    def test_pair_allows_only_the_policy_path_to_differ(self):
        """R3 compares two policy paths; since the Gym v1.2.9 re-pin both arms share one learner revision."""
        baseline = self.pair_arm("b")
        candidate = self.pair_arm("a", noncombat={**FULL, "policy": "/other"})
        self.assertEqual(self.run_pair(candidate, baseline)[0], 0)
        out = self.root / "pair.json"
        contents = out.read_text()
        identities = json.loads(contents)["provenance"]["identities"]
        self.assertEqual(identities["a"], identities["b"])
        self.assertEqual(self.run_pair(candidate, baseline)[0], 2)
        learner = {"revision": "b" * 40, "dirty": False}
        other = self.pair_arm("a-other-learner", learner=learner, noncombat={**FULL, "policy": "/other"})
        code, err = self.run_pair(other, baseline, "learner")
        self.assertEqual(code, 2)
        self.assertIn("learner_revision", err)
        self.assertEqual(out.read_text(), contents)
        path = Path(candidate[0]) / "summary.json"
        chunk = json.loads(path.read_text())
        chunk["provenance"]["learner"]["revision"] = "c" * 40
        path.write_text(json.dumps(chunk))
        code, err = self.run_pair(candidate, baseline, "mixed")
        self.assertEqual(code, 2)
        self.assertIn("first chunk", err)

    def test_pair_requires_r3_seed(self):
        for label, overrides, error in (
            ("seed", {"seed": rg.R2_SEED}, "2026120101"),
            ("panel", {"panel": {"identity": "pid", "name": "final-512"}}, "selection-256"),
            ("partition", {"partition": "final"}, "selection"),
        ):
            with self.subTest(label=label):
                code, err = self.run_pair(
                    self.pair_arm(f"a-{label}", **overrides),
                    self.pair_arm(f"b-{label}", **overrides),
                )
                self.assertEqual(code, 2)
                self.assertIn(error, err)

    def test_pair_requires_clean_full_stage1_arms(self):
        baseline = self.pair_arm("b")
        cases = (
            {"noncombat": "noncombat-heuristic-v1"},
            {"noncombat": {**FULL, "arm": "card-only"}},
            {"noncombat": {**FULL, "keys": "off"}},
            {"learner": {"revision": "a" * 40, "dirty": True}},
            {"learner": {"dirty": False}},
        )
        for i, overrides in enumerate(cases):
            with self.subTest(overrides=overrides):
                bad = self.pair_arm(f"bad{i}", **overrides)
                self.assertEqual(self.run_pair(bad, baseline)[0], 2)
                self.assertEqual(self.run_pair(baseline, bad)[0], 2)

    def test_pair_requires_matching_indices_and_seeds(self):
        baseline = self.pair_arm("b")
        self.assertEqual(self.run_pair(self.pair_arm("missing", drop=7), baseline)[0], 2)
        candidate = self.pair_arm("a")
        path = Path(candidate[0]) / "runs.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["seed"] += 1
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        code, err = self.run_pair(candidate, baseline)
        self.assertEqual(code, 2)
        self.assertIn("seeds differ", err)
        self.assertFalse((self.root / "pair.json").exists())

    def test_pair_censor_stop(self):
        baseline = self.pair_arm("b", capped=lambda i: i < 2)
        for count, expected in ((4, 0), (5, 6)):
            with self.subTest(count=count):
                candidate = self.pair_arm(f"a{count}", lambda i: 21, capped=lambda i: i < count)
                name = f"pair{count}"
                self.assertEqual(self.run_pair(candidate, baseline, name)[0], expected)
                result = json.loads((self.root / f"{name}.json").read_text())
                self.assertEqual(result["verdict"], "STOP" if expected else "PASS")
                self.assertEqual(result["a_minus_b_censored"], count - 2)



FINAL_OPTIONS = {"runs": 512, "partition": "final", "seed": 2026120701}
# gate -> (pins that make a passing pair of the default arms, arm a overrides, arm b overrides)
S3_CASES = {
    "S3-COMBAT": ({"--a-checkpoint": "ck-new", "--b-checkpoint": "ck-old", "--policy-sha": "pol-start"},
                  {"checkpoint": "ck-new", "policy": "pol-start"}, {"checkpoint": "ck-old", "policy": "pol-start"}),
    "S3-RUN": ({"--checkpoint": "ck-new", "--a-policy-sha": "pol-end", "--b-policy-sha": "pol-start"},
               {"checkpoint": "ck-new", "policy": "pol-end", "policy_round": 12},
               {"checkpoint": "ck-new", "policy": "pol-start"}),
    "S3-CYCLE": ({"--a-checkpoint": "ck-new", "--b-checkpoint": "ck-old", "--a-policy-sha": "pol-end",
                  "--b-policy-sha": "pol-start"},
                 {"checkpoint": "ck-new", "policy": "pol-end", "policy_round": 12},
                 {"checkpoint": "ck-old", "policy": "pol-start"}),
    "S3-FINAL": ({"--a-checkpoint": "ck-new", "--b-checkpoint": "ck-old", "--a-policy-sha": "pol-end",
                  "--b-policy-sha": "pol-start"},
                 {"checkpoint": "ck-new", "policy": "pol-end", "policy_round": 12, **FINAL_OPTIONS},
                 {"checkpoint": "ck-old", "policy": "pol-start", **FINAL_OPTIONS}),
}


class S3GateTest(GateTestCase):
    pair_arm = PairGateTest.pair_arm
    stage2_arm = PairGateTest.stage2_arm

    def s3_arm(self, name, floors=lambda i: 20, *, checkpoint="ck-new", policy="pol-start", policy_round=8,
               stage2=None, student=None, seeds=None, search=None, **over):
        """A stage-3 arm as ``full_run_entry`` records it: the panel's own identity and per-index seeds.

        ``search`` adds the search-player provenance keys (``SEARCH``) to every chunk and, as the producer does,
        a ``search_fights`` count (zero included) to every run row.
        """
        from scripts.neural import full_run_entry as full

        seed = over.get("seed", rg.R3_SEED)
        panel = "final-512" if over.get("partition") == "final" else "selection-256"
        options = {"noncombat": {"kind": "stage2", "policy": f"/{policy}", "sample": False},
                   "seed": seed, "turn_cap": 500, "fight_cap": 10000, "run_cap": 100000, "rules_epoch": EPOCH,
                   "config_sha256": None, "gym_revision": PINNED, "schema": "spire-learn-full-run-v1",
                   "gym_build": {"revision": PINNED, "dirty": False, "profile": "release", "file_digest": "fd"},
                   "panel": {"identity": full.panel_identity(panel), "name": panel, "size": full.panel_size(panel),
                             "settings": full.panel_settings(panel)},
                   "smoke": False, "capacity_preset": "standard-combat-compact-v1", "compact_fingerprint": "cf",
                   "combat_view_fingerprint": "cv", "priority": {"id": "p", "sha256": "ps"},
                   "thread_pin": {"OMP_NUM_THREADS": "1", "torch_threads": 1},
                   "checkpoint": {"sha256": checkpoint, "files": {"model": checkpoint}},
                   "student": student if isinstance(student, str) else {
                               "checkpoint": f"/students/{checkpoint}/checkpoint-best",
                               "training_output": f"/students/{checkpoint}", "training_summary_sha256": f"t-{checkpoint}",
                               "chosen_name": "checkpoint-best", "chosen_step": 1, "final_step": 2, "tied_steps": [1],
                               "identity": {"model_id": "ff", "config_hashes": {"model": "m", "distill": f"d-{checkpoint}"}},
                               "template": "template.toml", "template_sha256": "ts", **(student or {})},
                   "stage2": {"policy_summary_sha256": policy, "architecture": "s2", "round": 0,
                              "policy_round": policy_round, "sample": False, "research_seed": seed,
                              "mechanical_set_sha256": "mechanical", **(stage2 or {})},
                   **(search or {}), **over}
        dirs = write_arm(self.root, name, floors, **options)
        seed_of = seeds or (lambda i: full.run_seed(i, panel=panel))
        for directory in dirs:
            path = Path(directory) / "runs.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            path.write_text("".join(json.dumps({**r, "seed": seed_of(r["index"]),
                                                **({"search_fights": r["index"] % 3} if search else {})}) + "\n"
                                    for r in rows))
        return dirs

    def run_s3(self, gate, a, b, pins, name=None):
        name = name or f"{gate}-{len(list(self.root.iterdir()))}"
        out = self.root / f"{name}.json"
        argv = ["pair", "--gate", gate, "--a", *a, "--b", *b, "--out", str(out)]
        for flag, value in pins.items():
            argv += [flag, value]
        code, err = self.run_cli(*argv)
        return code, err, (json.loads(out.read_text()) if out.exists() else None)

    def arms(self, gate, a_floors=lambda i: 20, b_floors=lambda i: 20, a_over=None, b_over=None, tag=""):
        _, a_default, b_default = S3_CASES[gate]
        a = self.s3_arm(f"{gate}-a{tag}", a_floors, **{**a_default, **(a_over or {})})
        b = self.s3_arm(f"{gate}-b{tag}", b_floors, **{**b_default, **(b_over or {})})
        return a, b

    def test_s3_gates_pin_identities(self):
        for gate, (pins, _, _) in S3_CASES.items():
            with self.subTest(gate=gate, case="pass"):
                a, b = self.arms(gate)
                code, err, doc = self.run_s3(gate, a, b, pins)
                self.assertEqual(code, 0, err)
                self.assertEqual(doc["gate"], gate)
                self.assertEqual(doc["pins"], {flag[2:].replace("-", "_"): v for flag, v in pins.items()})
                self.assertEqual(doc["provenance"]["learner_revision"], "a" * 40)
            for flag in pins:
                with self.subTest(gate=gate, wrong=flag):
                    code, err, doc = self.run_s3(gate, a, b, {**pins, flag: "wrong"})
                    self.assertEqual(code, 2)
                    self.assertIsNone(doc)
                    self.assertIn("wrong", err)
                with self.subTest(gate=gate, missing=flag):
                    code, err, doc = self.run_s3(gate, a, b, {k: v for k, v in pins.items() if k != flag})
                    self.assertEqual(code, 2)
                    self.assertIn(flag, err)
            unused = [f for f in ("--a-checkpoint", "--b-checkpoint", "--checkpoint", "--policy-sha",
                                  "--a-policy-sha", "--b-policy-sha", "--b-sha") if f not in pins]
            for flag in unused:
                with self.subTest(gate=gate, unused=flag):
                    code, err, _ = self.run_s3(gate, a, b, {**pins, flag: "x"})
                    self.assertEqual(code, 2)
                    self.assertIn(flag, err)
        # Unallowed differences.
        combat_pins, run_pins, cycle_pins = (S3_CASES[g][0] for g in ("S3-COMBAT", "S3-RUN", "S3-CYCLE"))
        for label, gate, pins, a_over, b_over, needle in (
            ("combat: policy differs", "S3-COMBAT", {**combat_pins}, {}, {"policy": "pol-end"}, "policy_summary"),
            ("combat: policy round differs", "S3-COMBAT", combat_pins, {"policy_round": 9}, {}, "policy_round"),
            ("run: checkpoint differs", "S3-RUN", run_pins, {}, {"checkpoint": "ck-old"}, "checkpoint"),
            ("run: architecture differs", "S3-RUN", run_pins, {"stage2": {"architecture": "x"}}, {}, "architecture"),
            ("cycle: learner revision differs", "S3-CYCLE", cycle_pins,
             {"learner": {"revision": "b" * 40, "dirty": False}}, {}, "learner_revision"),
            ("cycle: model config differs", "S3-CYCLE", cycle_pins, {"checkpoint_model_config": {"m": 2}}, {},
             "checkpoint_model_config"),
            ("cycle: turn cap differs", "S3-CYCLE", cycle_pins, {"turn_cap": 501}, {}, "turn_cap"),
            ("cycle: stage1 arm", "S3-CYCLE", cycle_pins, {}, {"noncombat": FULL}, "stage2"),
            ("cycle: sampled play", "S3-CYCLE", cycle_pins, {"stage2": {"sample": True}}, {}, "argmax"),
            ("combat: not the pinned Gym", "S3-COMBAT", combat_pins, {"gym_revision": "rev"}, {"gym_revision": "rev"},
             "not the pinned Gym"),
            ("combat: not a student", "S3-COMBAT", combat_pins, {"combat_player": "checkpoint"},
             {"combat_player": "checkpoint"}, "student"),
            ("run: R2 seed", "S3-RUN", run_pins, {"seed": rg.R2_SEED}, {"seed": rg.R2_SEED}, "2026120101"),
            ("final: selection panel", "S3-FINAL", S3_CASES["S3-FINAL"][0],
             {"runs": 256, "partition": "selection", "seed": rg.R3_SEED, "panel": {"identity": "p", "name":
                                                                                    "selection-256"}},
             {"runs": 256, "partition": "selection", "seed": rg.R3_SEED, "panel": {"identity": "p", "name":
                                                                                    "selection-256"}}, "0-511"),
            ("final: R3 seed", "S3-FINAL", S3_CASES["S3-FINAL"][0], {"seed": rg.R3_SEED}, {"seed": rg.R3_SEED},
             "2026120701"),
        ):
            with self.subTest(label):
                a, b = self.arms(gate, a_over=a_over, b_over=b_over, tag=str(abs(hash(label))))
                code, err, doc = self.run_s3(gate, a, b, pins)
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
                self.assertIn(needle, err)

    def test_s3_seeds_and_panel_pinned(self):
        """The rows must carry the named panel's own per-index seeds and the panel its own identity."""
        pins = S3_CASES["S3-COMBAT"][0]
        common = {"seeds": lambda i: 123456789}
        a, b = self.arms("S3-COMBAT", a_over=common, b_over=common, tag="common")
        code, err, doc = self.run_s3("S3-COMBAT", a, b, pins)
        self.assertEqual(code, 2, err)
        self.assertIsNone(doc)
        self.assertIn("seed", err)
        # S3-FINAL rows seeded as the selection panel (the final ordinal range is 2**34 + i on partition final).
        from scripts.neural import full_run_entry as full
        selection_seeds = {"seeds": lambda i: full.run_seed(i % 256, panel="selection-256") + i // 256}
        a, b = self.arms("S3-FINAL", a_over=selection_seeds, b_over=selection_seeds, tag="selseeds")
        code, err, _ = self.run_s3("S3-FINAL", a, b, S3_CASES["S3-FINAL"][0])
        self.assertEqual(code, 2, err)
        self.assertIn("seed", err)
        other_panel = {"panel": {"identity": "9" * 64, "name": "selection-256", "size": 256}}
        a, b = self.arms("S3-RUN", a_over=other_panel, b_over=other_panel, tag="panel")
        code, err, _ = self.run_s3("S3-RUN", a, b, S3_CASES["S3-RUN"][0])
        self.assertEqual(code, 2, err)
        self.assertIn("panel", err)

    def test_s3_compares_play_provenance(self):
        """Every gameplay-relevant provenance field must match; only the mode's permitted differences may not."""
        for label, gate, a_over, needle in (
            ("capacity preset", "S3-COMBAT", {"capacity_preset": "standard-combat-dense"}, "capacity_preset"),
            ("combat view", "S3-RUN", {"combat_view_fingerprint": "other"}, "combat_view_fingerprint"),
            ("compact fingerprint", "S3-CYCLE", {"compact_fingerprint": "other"}, "compact_fingerprint"),
            ("thread pin", "S3-COMBAT", {"thread_pin": {"OMP_NUM_THREADS": "8", "torch_threads": 1}}, "thread_pin"),
            ("gym build digest", "S3-RUN", {"gym_build": {"revision": PINNED, "dirty": False, "profile": "release",
                                                          "file_digest": "other"}}, "gym_build"),
            ("priority list", "S3-CYCLE", {"priority": {"id": "p", "sha256": "other"}}, "priority"),
            ("student template", "S3-COMBAT", {"student": {"template_sha256": "other"}}, "student"),
            ("student model id", "S3-CYCLE", {"student": {"identity": {"model_id": "tx", "config_hashes": {
                "model": "m", "distill": "d"}}}}, "student"),
            ("run student differs", "S3-RUN", {"student": {"training_summary_sha256": "other"}}, "student"),
            ("smoke", "S3-COMBAT", {"smoke": True}, "smoke"),
        ):
            with self.subTest(label):
                a, b = self.arms(gate, a_over=a_over, tag=str(abs(hash(label))))
                code, err, doc = self.run_s3(gate, a, b, S3_CASES[gate][0])
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
                self.assertIn(needle, err)
        # A chunk that differs from its own arm's first chunk is refused too.
        a, b = self.arms("S3-COMBAT", tag="chunk")
        path = Path(a[1]) / "summary.json"
        data = json.loads(path.read_text())
        data["provenance"]["capacity_preset"] = "other"
        path.write_text(json.dumps(data))
        code, err, _ = self.run_s3("S3-COMBAT", a, b, S3_CASES["S3-COMBAT"][0])
        self.assertEqual(code, 2, err)
        self.assertIn("capacity_preset", err)
        # Paths are not play: the same student and policy found at other paths still pass.
        a, b = self.arms("S3-RUN", a_over={"student": {"training_output": "/elsewhere", "checkpoint": "/elsewhere/c"}},
                         tag="paths")
        self.assertEqual(self.run_s3("S3-RUN", a, b, S3_CASES["S3-RUN"][0])[0], 0)

    def test_s3_malformed_provenance_refused(self):
        """Malformed provenance the S3 checks read exits 2 (never a traceback), even when both arms share it."""
        for label, over, needle in (
            ("string student", {"student": "s1"}, "student"),
            ("string student identity", {"student": {"identity": "ff"}}, "student"),
            ("string config hashes", {"student": {"identity": {"model_id": "ff", "config_hashes": "m"}}}, "student"),
            ("unknown character", {"character": "necromancer"}, "character"),
            ("unhashable character", {"character": ["ironclad"]}, "character"),
            ("string panel", {"panel": "selection-256"}, "malformed"),
        ):
            for gate in ("S3-COMBAT", "S3-RUN"):
                with self.subTest(label, gate=gate):
                    a, b = self.arms(gate, a_over=over, b_over=over, tag=f"{gate}-{abs(hash(label))}")
                    code, err, doc = self.run_s3(gate, a, b, S3_CASES[gate][0])
                    self.assertEqual(code, 2, err)
                    self.assertTrue(err.startswith("error:"), err)
                    self.assertIsNone(doc)
                    self.assertIn(needle, err)

    def test_s3_malformed_rows_refused(self):
        for label, bad in (("string index", lambda r: {**r, "index": "3"}), ("not an object", lambda r: [r]),
                           ("boolean index", lambda r: {**r, "index": True})):
            with self.subTest(label):
                a, b = self.arms("S3-COMBAT", tag=label.replace(" ", "-"))
                path = Path(a[0]) / "runs.jsonl"
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                rows[3] = bad(rows[3])
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                code, err, doc = self.run_s3("S3-COMBAT", a, b, S3_CASES["S3-COMBAT"][0])
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
                self.assertIn("index", err)

    def test_s3_improves_flag(self):
        better, tied = (lambda i: 20 + (i < 30)), (lambda i: 20 + (i < 3) - (3 <= i < 6))
        worse = lambda i: 20 - (i < 30)
        for gate, (pins, _, _) in S3_CASES.items():
            report_only = gate in ("S3-CYCLE", "S3-FINAL")
            for label, floors, improves, code in (("better", better, True, 0), ("tied", tied, False, 0),
                                                  ("worse", worse, False, 0 if report_only else 5)):
                if label == "tied" and gate != "S3-COMBAT":
                    continue  # one tie suffices: the flag is computed alike for every mode
                with self.subTest(gate=gate, case=label):
                    a, b = self.arms(gate, a_floors=floors, tag=label)
                    got, err, doc = self.run_s3(gate, a, b, pins)
                    self.assertEqual(got, code, err)
                    self.assertIs(doc["improves"], improves)
                    self.assertEqual(doc["verdict"], "FAIL" if code else "PASS")
                    self.assertEqual(doc.get("report_only", False), report_only)
                    if label == "tied":
                        self.assertEqual((doc["higher"], doc["lower"]), (3, 3))
                    if label == "better":
                        self.assertLess(doc["p"], 0.05)

    def test_s3_final_requires_512(self):
        pins = S3_CASES["S3-FINAL"][0]
        a, b = self.arms("S3-FINAL", a_over={"runs": 256}, b_over={"runs": 256})
        code, err, doc = self.run_s3("S3-FINAL", a, b, pins)
        self.assertEqual(code, 2)
        self.assertIn("0-511", err)
        # Loaded at 256 runs and handed to the evaluator directly, it is still refused.
        arm_a, arm_b = rg.load_arm(a, "a", pair=True), rg.load_arm(b, "b", pair=True)
        with self.assertRaisesRegex(rg.GateInputError, "512"):
            rg.evaluate_pair(arm_a, arm_b, gate="S3-FINAL", pins={k[2:].replace("-", "_"): v for k, v in pins.items()})
        a, b = self.arms("S3-FINAL", tag="full")
        code, err, doc = self.run_s3("S3-FINAL", a, b, pins)
        self.assertEqual(code, 0, err)
        self.assertEqual(doc["n"], 512)
        self.assertIs(doc["report_only"], True)

    def test_s3_censor_stop(self):
        for gate, (pins, _, _) in S3_CASES.items():
            with self.subTest(gate=gate):
                a, b = self.arms(gate, a_floors=lambda i: 21, a_over={"capped": lambda i: i < 5},
                                 b_over={"capped": lambda i: i < 2})
                code, err, doc = self.run_s3(gate, a, b, pins)
                self.assertEqual(code, 6, err)
                self.assertEqual((doc["verdict"], doc["a_minus_b_censored"]), ("STOP", 3))
                self.assertIs(doc["improves"], True)

    def test_existing_gates_unchanged(self):
        """R3, R4, S2-ROUND and S2-FINAL still refuse a checkpoint difference and take no S3 pin."""
        stage1 = {"policy_summary_sha256": "baseline"}
        pair, stage2 = S3GateTest.pair_arm, S3GateTest.stage2_arm
        selection = {
            "R3": (lambda n, **o: pair(self, n, **o), lambda n, **o: pair(self, n, stage1=stage1, **o), None),
            "R4": (lambda n, **o: stage2(self, n, **o), lambda n, **o: pair(self, n, stage1=stage1, **o), None),
            "S2-ROUND": (lambda n, **o: stage2(self, n, round_index=1, **o), lambda n, **o: stage2(self, n, **o), None),
            "S2-FINAL": (lambda n, **o: stage2(self, n, **o, **FINAL_S2),
                         lambda n, **o: pair(self, n, stage1=stage1, **o, **FINAL_S2), "baseline"),
        }
        for gate, (make_a, make_b, b_sha) in selection.items():
            sha = ("--b-sha", b_sha) if b_sha else ()
            with self.subTest(gate=gate, case="same checkpoint passes"):
                a, b = make_a(f"{gate}-a"), make_b(f"{gate}-b")
                code, err = self.run_cli("pair", "--gate", gate, "--a", *a, "--b", *b, *sha,
                                         "--out", str(self.root / f"{gate}-ok.json"))
                self.assertEqual(code, 0, err)
                self.assertNotIn("improves", json.loads((self.root / f"{gate}-ok.json").read_text()))
            with self.subTest(gate=gate, case="checkpoint differs"):
                other = make_a(f"{gate}-c", checkpoint="other")
                code, err = self.run_cli("pair", "--gate", gate, "--a", *other, "--b", *b, *sha,
                                         "--out", str(self.root / f"{gate}-ck.json"))
                self.assertEqual(code, 2)
                self.assertIn("checkpoint", err)
            for flag in ("--a-checkpoint", "--b-checkpoint", "--checkpoint", "--policy-sha", "--a-policy-sha",
                         "--b-policy-sha"):
                with self.subTest(gate=gate, flag=flag):
                    code, err = self.run_cli("pair", "--gate", gate, "--a", *a, "--b", *b, *sha, flag, "x",
                                             "--out", str(self.root / f"{gate}-{flag}.json"))
                    self.assertEqual(code, 2)
                    self.assertIn(flag, err)


# Arm a's search-player provenance as full_run_entry records it for --search-player teacher:onemove-10x-v2
# --search-kinds elite,boss.
SEARCH = {"search_player": "teacher:onemove-10x-v2", "search_kinds": ["elite", "boss"],
          "search_config_sha256": "search-sha", "search_teacher_config": {"kind": "onemove", "samples": 320},
          "search_teachers_sha256": "teachers-sha", "search_calibrated": False}
BOSS_PINS = {"--checkpoint": "ck-new", "--policy-sha": "pol-start", "--search-config-sha": "search-sha"}


class BossSearchGateTest(GateTestCase):
    pair_arm = PairGateTest.pair_arm
    stage2_arm = PairGateTest.stage2_arm
    s3_arm = S3GateTest.s3_arm
    run_s3 = S3GateTest.run_s3

    def boss_arms(self, a_floors=lambda i: 20, b_floors=lambda i: 20, a_over=None, b_over=None, tag=""):
        """Arm a: S1 with the search player on elite and boss fights; arm b: S1 only. One checkpoint and policy."""
        a = self.s3_arm(f"bs-a{tag}", a_floors, **{"search": SEARCH, **(a_over or {})})
        b = self.s3_arm(f"bs-b{tag}", b_floors, **(b_over or {}))
        return a, b

    def run_boss(self, a, b, pins=None):
        return self.run_s3("BOSS-SEARCH", a, b, BOSS_PINS if pins is None else pins)

    def edit_chunk(self, directory, edit):
        path = Path(directory) / "summary.json"
        data = json.loads(path.read_text())
        edit(data["provenance"])
        path.write_text(json.dumps(data))

    def test_boss_search_passes_on_material_gain(self):
        a, b = self.boss_arms(a_floors=lambda i: 21, a_over={"heart": lambda i: i < 2})
        code, err, doc = self.run_boss(a, b)
        self.assertEqual(code, 0, err)
        self.assertEqual((doc["gate"], doc["verdict"]), ("BOSS-SEARCH", "PASS"))
        self.assertEqual((doc["higher"], doc["lower"], doc["ties"]), (256, 0, 0))
        self.assertEqual(doc["mean_floor_diff"], 1.0)
        self.assertEqual(len(doc["mean_floor_diff_ci95"]), 2)
        self.assertLess(doc["p"], 0.05)
        self.assertEqual(doc["min_mean_floor_diff"], 1.0)
        self.assertEqual(doc["mean_floors"], {"a": 21.0, "b": 20.0})
        self.assertEqual(doc["heart_victory"], {"a": 2, "b": 0})
        self.assertEqual((doc["censoring"]["a"]["total"], doc["censoring"]["b"]["total"]), (0, 0))
        self.assertEqual(doc["pins"], {"checkpoint": "ck-new", "policy_sha": "pol-start",
                                       "search_config_sha": "search-sha"})
        self.assertEqual(doc["provenance"]["search"], SEARCH)
        self.assertEqual(doc["provenance"]["learner_revision"], "a" * 40)

    def test_boss_search_fails_below_margin(self):
        a, b = self.boss_arms(a_floors=lambda i: 20 + (i % 2))
        code, err, doc = self.run_boss(a, b)
        self.assertEqual(code, 5, err)
        self.assertEqual(doc["verdict"], "FAIL")
        self.assertEqual(doc["mean_floor_diff"], 0.5)
        self.assertEqual((doc["higher"], doc["lower"]), (128, 0))
        self.assertLess(doc["p"], 0.05)

    def test_boss_search_fails_without_significance(self):
        for label, floors in (
            # higher > lower, but 11 vs 9 is far from significant.
            ("few large gains, few losses", lambda i: 20 + 30 * (i < 11) - (11 <= i < 20)),
            # the brief's example: a few large gains and many small losses (lower > higher).
            ("few large gains, many losses", lambda i: 20 + 20 * (i < 20) - (20 <= i < 120)),
        ):
            with self.subTest(label):
                a, b = self.boss_arms(a_floors=floors, tag=str(abs(hash(label))))
                code, err, doc = self.run_boss(a, b)
                self.assertEqual(code, 5, err)
                self.assertEqual(doc["verdict"], "FAIL")
                self.assertGreaterEqual(doc["mean_floor_diff"], 1.0)
                if doc["higher"] > doc["lower"]:
                    self.assertGreaterEqual(doc["p"], 0.05)

    def test_boss_search_refuses_b_with_search(self):
        a, b = self.boss_arms(a_floors=lambda i: 21, b_over={"search": SEARCH})
        code, err, doc = self.run_boss(a, b)
        self.assertEqual(code, 2, err)
        self.assertIsNone(doc)
        self.assertIn("search", err)

    def test_boss_search_refuses_teacher_pin_mismatch(self):
        a, b = self.boss_arms(a_floors=lambda i: 21)
        code, err, doc = self.run_boss(a, b, {**BOSS_PINS, "--search-config-sha": "wrong"})
        self.assertEqual(code, 2, err)
        self.assertIsNone(doc)
        self.assertIn("wrong", err)
        # Missing pins are refused too.
        for flag in BOSS_PINS:
            with self.subTest(missing=flag):
                code, err, doc = self.run_boss(a, b, {k: v for k, v in BOSS_PINS.items() if k != flag})
                self.assertEqual(code, 2, err)
                self.assertIn(flag, err)

    def test_boss_search_refuses_other_differences(self):
        for label, b_over, pins, needle in (
            ("checkpoint", {"checkpoint": "ck-old"}, BOSS_PINS, "checkpoint"),
            ("checkpoint pinned wrong", {}, {**BOSS_PINS, "--checkpoint": "wrong"}, "checkpoint"),
            ("policy sha", {"policy": "pol-end"}, BOSS_PINS, "policy_summary"),
            ("policy round", {"policy_round": 9}, BOSS_PINS, "policy_round"),
            ("panel", {"panel": {"identity": "9" * 64, "name": "selection-256", "size": 256}}, BOSS_PINS, "panel"),
            ("research seed", {"seed": rg.R2_SEED}, BOSS_PINS, "research_seed"),
            ("turn cap", {"turn_cap": 501}, BOSS_PINS, "turn_cap"),
            ("capacity preset", {"capacity_preset": "other"}, BOSS_PINS, "capacity_preset"),
            ("not a student", {"combat_player": "checkpoint"}, BOSS_PINS, "student"),
        ):
            with self.subTest(label):
                a, b = self.boss_arms(a_floors=lambda i: 21, b_over=b_over, tag=str(abs(hash(label))))
                code, err, doc = self.run_boss(a, b, pins)
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
                self.assertIn(needle, err)
        # The shared S3 preconditions apply to both arms alike.
        for label, over, needle in (("not the pinned Gym", {"gym_revision": "rev"}, "not the pinned Gym"),
                                    ("sampled play", {"stage2": {"sample": True}}, "argmax"),
                                    ("stage1 arm", {"noncombat": FULL}, "stage2")):
            with self.subTest(label):
                a, b = self.boss_arms(a_over=over, b_over=over, tag=str(abs(hash(label))))
                code, err, doc = self.run_boss(a, b)
                self.assertEqual(code, 2, err)
                self.assertIn(needle, err)

    def test_boss_search_censor_stop(self):
        a, b = self.boss_arms(a_floors=lambda i: 21, a_over={"capped": lambda i: i < 5},
                              b_over={"capped": lambda i: i < 2})
        code, err, doc = self.run_boss(a, b)
        self.assertEqual(code, 6, err)
        self.assertEqual((doc["verdict"], doc["a_minus_b_censored"]), ("STOP", 3))
        self.assertEqual((doc["censoring"]["a"]["total"], doc["censoring"]["b"]["total"]), (5, 2))
        # One fewer capped run is no stop.
        a, b = self.boss_arms(a_floors=lambda i: 21, a_over={"capped": lambda i: i < 4},
                              b_over={"capped": lambda i: i < 2}, tag="two")
        code, err, doc = self.run_boss(a, b)
        self.assertEqual(code, 0, err)

    def test_boss_search_refuses_mixed_chunks(self):
        for label, arm, edit, needle in (
            ("a chunk lacks search_player", "a", lambda p: p.pop("search_player"), "search_player"),
            ("a chunk lacks every search key", "a", lambda p: [p.pop(k) for k in SEARCH], "search"),
            ("a chunk has another config sha", "a", lambda p: p.update(search_config_sha256="other"),
             "search_config_sha256"),
            ("a chunk has other kinds", "a", lambda p: p.update(search_kinds=["boss"]), "search_kinds"),
            ("a chunk has another teacher config", "a",
             lambda p: p.update(search_teacher_config={"kind": "onemove", "samples": 1024}), "search_teacher_config"),
            ("b chunk has search_player", "b", lambda p: p.update(search_player="teacher:onemove-10x-v2"),
             "search_player"),
            ("b chunk has every search key", "b", lambda p: p.update(SEARCH), "search"),
        ):
            with self.subTest(label):
                a, b = self.boss_arms(a_floors=lambda i: 21, tag=str(abs(hash(label))))
                self.edit_chunk((a if arm == "a" else b)[1], edit)
                code, err, doc = self.run_boss(a, b)
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
                self.assertIn(needle, err)

    def test_boss_search_refuses_rows_of_another_player(self):
        """The run rows must come from the player the summaries record (the producer's search_fights marker)."""
        def rows(directory):
            return (Path(directory) / "runs.jsonl").read_text()

        def edit_rows(directory, edit):
            path = Path(directory) / "runs.jsonl"
            lines = [json.loads(line) for line in path.read_text().splitlines()]
            path.write_text("".join(json.dumps(r) + "\n" for r in edit(lines)))

        for label, change, needle in (
            ("a rows from a student-only chunk", lambda a, b: (Path(a[1]) / "runs.jsonl").write_text(rows(b[1])),
             "arm a: run 64"),
            ("b rows from a hybrid chunk", lambda a, b: (Path(b[2]) / "runs.jsonl").write_text(rows(a[2])),
             "arm b: run 128"),
            ("swapped row files", lambda a, b: [((Path(x) / "runs.jsonl").write_text(rows(y)),
                                                 (Path(y) / "runs.jsonl").write_text(text))
                                                for x, y in zip(a, b) for text in [rows(x)]], "search_fights"),
            ("one a row unmarked", lambda a, b: edit_rows(a[0], lambda rs: [
                {k: v for k, v in r.items() if k != "search_fights" or r["index"] != 5} for r in rs]), "arm a: run 5"),
            ("one a row null count", lambda a, b: edit_rows(a[3], lambda rs: [
                {**r, "search_fights": None} if r["index"] == 200 else r for r in rs]), "arm a: run 200"),
            ("one a row boolean count", lambda a, b: edit_rows(a[3], lambda rs: [
                {**r, "search_fights": True} if r["index"] == 201 else r for r in rs]), "arm a: run 201"),
            ("one b row marked", lambda a, b: edit_rows(b[0], lambda rs: [
                {**r, "search_fights": 0} if r["index"] == 7 else r for r in rs]), "arm b: run 7"),
        ):
            with self.subTest(label):
                a, b = self.boss_arms(a_floors=lambda i: 21, tag=str(abs(hash(label))))
                change(a, b)
                code, err, doc = self.run_boss(a, b)
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
                self.assertIn(needle, err)

    def test_boss_search_refuses_other_kinds(self):
        for kinds in (["boss"], ["hallway", "elite", "boss"], ["elite"], ["boss", "elite"]):
            with self.subTest(kinds=kinds):
                a, b = self.boss_arms(a_floors=lambda i: 21, a_over={"search": {**SEARCH, "search_kinds": kinds}},
                                      tag="-".join(kinds))
                code, err, doc = self.run_boss(a, b)
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
                self.assertIn("search_kinds", err)
        # Arm a without any search player is refused as well.
        a, b = self.boss_arms(a_floors=lambda i: 21, a_over={"search": {}}, tag="none")
        code, err, doc = self.run_boss(a, b)
        self.assertEqual(code, 2, err)
        self.assertIn("search_player", err)

    def test_boss_search_pin_flags_are_per_gate(self):
        a, b = self.boss_arms(a_floors=lambda i: 21)
        for flag in ("--b-sha", "--a-checkpoint", "--b-checkpoint", "--a-policy-sha", "--b-policy-sha"):
            with self.subTest(gate="BOSS-SEARCH", flag=flag):
                code, err, doc = self.run_boss(a, b, {**BOSS_PINS, flag: "x"})
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
                self.assertIn(flag, err)
        # --search-config-sha belongs to BOSS-SEARCH alone.
        combat_a, combat_b = (self.s3_arm(f"sc-{side}", **over) for side, over in
                              (("a", S3_CASES["S3-COMBAT"][1]), ("b", S3_CASES["S3-COMBAT"][2])))
        code, err, _ = self.run_s3("S3-COMBAT", combat_a, combat_b,
                                   {**S3_CASES["S3-COMBAT"][0], "--search-config-sha": "search-sha"})
        self.assertEqual(code, 2, err)
        self.assertIn("--search-config-sha", err)
        r3_a, r3_b = S3GateTest.pair_arm(self, "r3-a"), S3GateTest.pair_arm(self, "r3-b")
        code, err = self.run_cli("pair", "--gate", "R3", "--a", *r3_a, "--b", *r3_b, "--search-config-sha", "s",
                                 "--out", str(self.root / "r3.json"))
        self.assertEqual(code, 2, err)
        self.assertIn("--search-config-sha", err)

    def test_other_gates_refuse_search(self):
        """Only BOSS-SEARCH compares a search player: every other gate refuses search summaries or rows."""
        pair, stage2 = BossSearchGateTest.pair_arm, BossSearchGateTest.stage2_arm
        stage1 = {"policy_summary_sha256": "baseline"}
        cases = []
        # S2-ROUND: a hybrid candidate (same checkpoint, new policy) against a student-only baseline.
        cases.append(("S2-ROUND one-sided", ["pair", "--gate", "S2-ROUND"],
                      mark_search(stage2(self, "s2r-a", round_index=1)), stage2(self, "s2r-b"), ()))
        # S2-FINAL: a hybrid stage-2 arm against the stage-1 baseline.
        cases.append(("S2-FINAL one-sided", ["pair", "--gate", "S2-FINAL"],
                      mark_search(stage2(self, "s2f-a", **FINAL_S2)),
                      pair(self, "s2f-b", stage1=stage1, **FINAL_S2), ("--b-sha", "baseline")))
        cases.append(("R3 one-sided", ["pair", "--gate", "R3"], mark_search(pair(self, "r3-a")), pair(self, "r3-b"),
                      ()))
        cases.append(("R4 one-sided", ["pair", "--gate", "R4"], mark_search(stage2(self, "r4-a")),
                      pair(self, "r4-b", stage1=stage1), ()))
        # Every S3 mode: identical search provenance on both arms.
        for gate, (pins, a_over, b_over) in S3_CASES.items():
            cases.append((f"{gate} both arms", ["pair", "--gate", gate],
                          self.s3_arm(f"{gate}-sa", search=SEARCH, **a_over),
                          self.s3_arm(f"{gate}-sb", search=SEARCH, **b_over),
                          tuple(x for flag, value in pins.items() for x in (flag, value))))
        # Rows-only and summary-only markers are refused too.
        combat_pins = tuple(x for flag, value in S3_CASES["S3-COMBAT"][0].items() for x in (flag, value))
        cases.append(("S3-COMBAT rows only", ["pair", "--gate", "S3-COMBAT"],
                      mark_search(self.s3_arm("rows-a", **S3_CASES["S3-COMBAT"][1]), summary=False),
                      self.s3_arm("rows-b", **S3_CASES["S3-COMBAT"][2]), combat_pins))
        cases.append(("S3-COMBAT summary only", ["pair", "--gate", "S3-COMBAT"],
                      self.s3_arm("summ-a", **S3_CASES["S3-COMBAT"][1]),
                      mark_search(self.s3_arm("summ-b", **S3_CASES["S3-COMBAT"][2]), rows=False), combat_pins))
        for n, (label, command, a, b, extra) in enumerate(cases):
            with self.subTest(label):
                out = self.root / f"refuse-{n}.json"
                code, err = self.run_cli(*command, "--a", *a, "--b", *b, *extra, "--out", str(out))
                self.assertEqual(code, 2, err)
                self.assertFalse(out.exists())
                self.assertIn("search", err)
        # stage2-round: a hybrid candidate against plain previous and round-0 policies.
        candidate = mark_search(stage2(self, "round-a", round_index=1))
        previous, round0 = stage2(self, "round-prev"), stage2(self, "round-0")
        out = self.root / "round.json"
        code, err = self.run_cli("stage2-round", "--candidate", *candidate, "--previous", *previous,
                                 "--previous-sha", "round-prev", "--round0", *round0, "--round0-sha", "round-0",
                                 "--out", str(out))
        self.assertEqual(code, 2, err)
        self.assertIn("search", err)
        # R2: a hybrid stage-1 arm against the heuristic.
        heuristic = write_arm(self.root, "r2-h", lambda i: 20)
        hybrid = mark_search(write_arm(self.root, "r2-s", lambda i: 21, noncombat=FULL))
        code, err = self.run_cli("r2", "--stage1", *hybrid, "--heuristic", *heuristic,
                                 "--out", str(self.root / "r2.json"))
        self.assertEqual(code, 2, err)
        self.assertIn("search", err)
        # The unmarked controls still pass (so the refusals above are the search markers, not the fixtures).
        self.assertEqual(self.run_cli("pair", "--gate", "R3", "--a", *pair(self, "ok-a"), "--b", *pair(self, "ok-b"),
                                      "--out", str(self.root / "ok-r3.json"))[0], 0)
        self.assertEqual(self.run_cli("stage2-round", "--candidate", *stage2(self, "ok-c", round_index=1),
                                      "--previous", *previous, "--previous-sha", "round-prev", "--round0", *round0,
                                      "--round0-sha", "round-0", "--out", str(self.root / "ok-round.json"))[0], 0)

    def test_boss_search_refuses_learner_revision_difference(self):
        a, b = self.boss_arms(a_floors=lambda i: 21, b_over={"learner": {"revision": "b" * 40, "dirty": False}})
        code, err, doc = self.run_boss(a, b)
        self.assertEqual(code, 2, err)
        self.assertIsNone(doc)
        self.assertIn("learner_revision", err)


FINAL_S2 = {"runs": 512, "partition": "final", "seed": 2026120301,
            "panel": {"identity": "final-pid", "name": "final-512"}}


class CensorVocabularyCopyTest(unittest.TestCase):
    """run_gates keeps stdlib copies of the censor vocabularies (r2 runs without ``src`` on the path); they must
    stay equal to the shared ones."""

    def test_reason_lists_match_the_shared_ones(self):
        from scripts.neural import full_run_entry
        from spire_learn.neural import censor

        self.assertEqual(rg.FAULT_CENSOR_REASONS, censor.FAULT_CENSOR_REASONS)
        self.assertEqual(rg.CAP_CENSOR_REASONS, full_run_entry.CAP_CENSOR_REASONS)

    def test_detail_validator_matches_censor_detail_key(self):
        from spire_learn.neural import censor

        group = "g" * 64
        probes = [
            ("capacity", {"group": "hand", "required": 11, "capacity": 10}),
            ("capacity", {"group": group, "required": 1, "capacity": 0}),
            ("capacity", {"group": group + "g", "required": 1, "capacity": 0}),
            ("capacity", {"group": "9hand", "required": 11, "capacity": 10}),
            ("capacity", {"group": "hand", "required": 10, "capacity": 10}),
            ("capacity", {"group": "hand", "required": True, "capacity": 0}),
            ("capacity", {"group": "hand", "required": -1, "capacity": -2}),
            ("capacity", {"group": "hand", "required": 1.5, "capacity": 0}),
            ("capacity", {"required": 11, "capacity": 10}),
            ("capacity", None), ("capacity", []), ("capacity", "hand"),
            ("issued_combat_cards", {"counter": "issued_combat_cards", "limit": 5, "attempted": 6}),
            ("issued_combat_cards", {"counter": "issued_combat_cards", "limit": 5, "attempted": 6, "power_id": "x"}),
            ("issued_combat_cards", {"counter": "issued_combat_cards", "limit": 5, "attempted": 5}),
            ("issued_combat_cards", {"counter": "other", "limit": 5, "attempted": 6}),
            ("issued_combat_cards", {"counter": "issued_combat_cards", "limit": False, "attempted": 6}),
            ("issued_combat_cards", {"limit": 5, "attempted": 6}),
            ("issued_combat_cards", {"group": "hand", "required": 11, "capacity": 10}),
            ("capacity", {"counter": "issued_combat_cards", "limit": 5, "attempted": 6}),
            ("turn_cap", {"group": "hand", "required": 11, "capacity": 10}),
        ]
        for reason, detail in probes:
            with self.subTest(reason=reason, detail=detail):
                try:
                    expected = censor.detail_key(reason, detail)
                except ValueError:
                    expected = ValueError
                try:
                    found = rg._detail_key(reason, detail)
                except ValueError:
                    found = ValueError
                self.assertEqual(found, expected)


class ClusterBootstrapTest(unittest.TestCase):
    @staticmethod
    def _reference(diffs, labels, resamples, seed):
        """A seeded reference: one Random(seed) stream, len(distinct labels) cluster draws per resample."""
        import random
        clusters = sorted(set(labels))
        sums = {c: sum(d for d, l in zip(diffs, labels) if l == c) for c in clusters}
        counts = {c: sum(1 for l in labels if l == c) for c in clusters}
        rng = random.Random(seed)
        stats = []
        for _ in range(resamples):
            drawn = [clusters[rng.randrange(len(clusters))] for _ in range(len(clusters))]
            stats.append(sum(sums[c] for c in drawn) / sum(counts[c] for c in drawn))
        stats.sort()
        return sum(diffs) / len(diffs), stats[int(0.025 * resamples)], stats[int(0.975 * resamples) - 1]

    def test_cluster_bootstrap_ci_seeded(self) -> None:
        diffs = [1, 1, 1, 0, -1, 0]
        labels = ["b", "b", "b", "a", "c", "c"]
        first = rg.cluster_bootstrap_ci(diffs, labels, resamples=2000, seed=11)
        # Deterministic for a seed, and repeated calls agree.
        self.assertEqual(first, rg.cluster_bootstrap_ci(diffs, labels, resamples=2000, seed=11))
        self.assertEqual(first, self._reference(diffs, labels, 2000, 11))
        # A different seed resamples differently (the point is unchanged).
        other = rg.cluster_bootstrap_ci(diffs, labels, resamples=2000, seed=12)
        self.assertEqual(other[0], first[0])
        self.assertEqual(other, self._reference(diffs, labels, 2000, 12))
        # Case-weighted point: 2/6, not the run mean of (1 + 0 - 0.5) / 3.
        self.assertAlmostEqual(first[0], 2 / 6)
        # Unequal cluster sizes: 3 cases at +1 in "a", 1 case at 0 in "b". Case-weighted, a resample of {a, b} is
        # 3/4, never the run mean 1/2; so every resampled statistic is one of 0, 3/4 or 1.
        point, lo, hi = rg.cluster_bootstrap_ci([1, 1, 1, 0], ["a", "a", "a", "b"], resamples=400, seed=3)
        self.assertEqual(point, 0.75)
        self.assertIn(lo, (0.0, 0.75, 1.0))
        self.assertIn(hi, (0.0, 0.75, 1.0))
        stats = set()
        import random
        rng = random.Random(3)
        for _ in range(400):
            drawn = [rng.randrange(2) for _ in range(2)]
            stats.add(sum(3 if c == 0 else 0 for c in drawn) / sum(3 if c == 0 else 1 for c in drawn))
        self.assertEqual(stats, {0.0, 0.75, 1.0})
        self.assertNotIn(0.5, stats)
        # Clusters, not rows: one cluster leaves nothing to resample, so the interval collapses to the point.
        self.assertEqual(rg.cluster_bootstrap_ci([1, 0, 1, 0], ["x"] * 4, resamples=100, seed=1), (0.5, 0.5, 0.5))
        # A hand-computed example. Random(5).randrange(2) draws, two per resample, give the resamples
        # (b, b), (a, b), (a, a), (a, a); with a = [1] and b = [0, 0] the statistics are 0, 1/3, 1, 1 (case-weighted:
        # (a, b) is 1/3, not 1/2); the bounds are the sorted statistics at indices int(0.1) = 0 and int(3.9) - 1 = 2.
        rng = random.Random(5)
        self.assertEqual([[rng.randrange(2) for _ in range(2)] for _ in range(4)], [[1, 1], [0, 1], [0, 0], [0, 0]])
        self.assertEqual(rg.cluster_bootstrap_ci([1, 0, 0], ["a", "b", "b"], resamples=4, seed=5),
                         (1 / 3, 0.0, 1.0))
        # Labels are sorted lexicographically: the input order does not change the result.
        self.assertEqual(rg.cluster_bootstrap_ci([0, 0, 1], ["b", "b", "a"], resamples=4, seed=5),
                         (1 / 3, 0.0, 1.0))
        # Lexicographic, not numeric: "10" sorts before "9", so it is cluster 0. Random(0).randrange(2) draws, two
        # per resample, are [1, 1], [0, 1], [1, 1], [1, 1]: with "10" = [1] and "9" = [0, 0, 0] the statistics are
        # 0, 1/4, 0, 0, so the bounds (indices 0 and 2) are (0, 0). Numeric order ("9" first) would give 1, 1/4, 1, 1
        # and bounds (1/4, 1).
        rng = random.Random(0)
        self.assertEqual([[rng.randrange(2) for _ in range(2)] for _ in range(4)], [[1, 1], [0, 1], [1, 1], [1, 1]])
        self.assertEqual(rg.cluster_bootstrap_ci([1, 0, 0, 0], ["10", "9", "9", "9"], resamples=4, seed=0),
                         (0.25, 0.0, 0.0))
        # The percentile convention of bootstrap_mean_ci: indices 250 and 9749 at 10,000 resamples.
        self.assertEqual(rg.cluster_bootstrap_ci(diffs, labels, resamples=10_000, seed=2026120301),
                         self._reference(diffs, labels, 10_000, 2026120301))

    def test_cluster_bootstrap_draw_count_is_distinct_labels(self) -> None:
        import random
        diffs = [1, 0, 1, -1, 0, 1]
        labels = ["r2", "r1", "r3", "r2", "r1", "r3"]  # 6 cases in 3 clusters
        got = rg.cluster_bootstrap_ci(diffs, labels, resamples=500, seed=99)
        self.assertEqual(got, self._reference(diffs, labels, 500, 99))
        # The draw count is checked directly: a stream that records each draw sees exactly 3 per resample.
        calls = []

        class Counting(random.Random):
            def randrange(self, *args, **kwargs):
                calls.append(args)
                return super().randrange(*args, **kwargs)

        with mock.patch.object(rg.random, "Random", Counting):
            rg.cluster_bootstrap_ci(diffs, labels, resamples=7, seed=99)
        self.assertEqual(len(calls), 7 * 3)
        self.assertTrue(all(args == (3,) for args in calls))

    def test_cluster_bootstrap_refuses_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            rg.cluster_bootstrap_ci([1, 0], ["a"], resamples=10, seed=1)
        with self.assertRaises(ValueError):
            rg.cluster_bootstrap_ci([], [], resamples=10, seed=1)
        with self.assertRaises(ValueError):
            rg.cluster_bootstrap_ci([1], ["a"], resamples=0, seed=1)



# -- RUN-SEARCH and RUN-SEARCH-FINAL on admitted arms (RUN-SEARCH M1 Task 9, spec §6) ---------------------------------

import inspect  # noqa: E402
import os  # noqa: E402

from scripts.neural import native_registry as nr  # noqa: E402
from spire_learn.neural import epoch_import as ei  # noqa: E402
from spire_learn.neural import rollout_batch as rb  # noqa: E402
from tests.unit import test_native_registry as tnr  # noqa: E402

CANDIDATE = tnr.fake_sha("run-search candidate")
PSHA = tnr.PSHA
OTHER_IDENTITY = {**tnr.IDENTITY, "search_teachers_sha256": tnr.fake_sha("other teachers")}
RUN_SEARCH_PINS = {"--checkpoint": tnr.S1CK, "--a-policy-sha": CANDIDATE, "--b-policy-sha": PSHA,
                   "--search-config-sha": rb.SCFG, "--alpha": "0.025"}


def gains(higher, lower: int) -> dict:
    """Paired floor differences: runs 0.. gain ``higher`` (one value per run), the next ``lower`` runs lose one."""
    out = dict(enumerate(higher))
    out.update({len(out) + k: -1 for k in range(lower)})
    return out


def story(diffs=None, *, act3: int = 13, boss_won: int = 53, boss_entered: int = 100, heart=(), censored=()):
    """A run story for ``tnr.arm_chunk_files``: floors 20 plus ``diffs``; Act 3 reached by runs below ``act3``; an Act 1
    boss fight in runs below ``boss_entered``, won below ``boss_won``; the Act 3 runs also beat the Act 2 boss, and
    run ``act3`` has a censored Act 2 boss fight."""
    diffs = diffs or {}

    def play(index: int) -> dict:
        fights = [(1, "hallway", "victory")]
        if index < boss_entered:
            fights.append((1, "boss", "victory" if index < boss_won else "death"))
        if index < act3:
            fights.append((2, "boss", "victory"))
        elif index == act3:
            fights.append((2, "boss", "censored"))
        return {"floors": 20 + diffs.get(index, 0), "act": 3 if index < act3 else 2, "heart": index in heart,
                "censored": index in censored, "fights": fights}
    return play


BASELINE = story(act3=5, boss_won=40, boss_entered=100)
PASSING = gains([6] * 27 + [5] * 33, 20)  # 60 higher, 20 lower, sum 307: mean 1.199


class RunSearchGateTest(tnr._Arms):
    s3_arm = S3GateTest.s3_arm
    run_s3 = S3GateTest.run_s3
    boss_arms = BossSearchGateTest.boss_arms
    run_boss = BossSearchGateTest.run_boss

    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch.object(rg, "BOOTSTRAP_RESAMPLES", 500))  # the interval is reported only
        self.outputs = 0

    def run_cli(self, *args: str) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = rg.main(list(args))
        return code, err.getvalue()

    def out(self) -> Path:
        self.outputs += 1
        directory = self.root.parent / "gates"
        directory.mkdir(exist_ok=True)
        return directory / f"gate-{self.outputs}.json"

    def gate(self, a, b=None, *, gate: str = rg.RUN_SEARCH, pins=None, drop=(), extra=()):
        """``pair --gate GATE --a-arm A [--b-arm B]`` with the pins (``RUN_SEARCH_PINS`` by default, less ``drop``);
        returns the exit code, stderr and the document (None if none was written)."""
        out = self.out()
        pins = {**RUN_SEARCH_PINS, **(pins or {})}
        argv = ["pair", "--gate", gate, "--a-arm", str(a), *(("--b-arm", str(b)) if b is not None else ()),
                "--out", str(out), *extra]
        for flag, value in pins.items():
            if flag not in drop:
                argv += [flag, value]
        code, err = self.run_cli(*argv)
        return code, err, (json.loads(out.read_text()) if out.exists() else None)

    def search_arm(self, play=None, *, policy: str = CANDIDATE, panel: str = tnr.SELECTION, identity=tnr.IDENTITY,
                   **options) -> int:
        return self.arm(panel=panel, policy=policy, identity=identity, story=play, policy_round=10, **options)

    def baseline(self, play=BASELINE, **options) -> int:
        return self.search_arm(play, policy=PSHA, **options)

    def test_run_search_pass(self):
        a, b = self.search_arm(story(PASSING)), self.baseline()
        code, err, doc = self.gate(a, b)
        self.assertEqual(code, 0, err)
        self.assertEqual((doc["gate"], doc["verdict"]), ("RUN-SEARCH", "PASS"))
        self.assertEqual((doc["higher"], doc["lower"], doc["ties"], doc["n"]), (60, 20, 176, 256))
        self.assertAlmostEqual(doc["mean_floor_diff"], 307 / 256)
        self.assertEqual(doc["rank_key"], ["floors_reached"])
        criteria = doc["criteria"]
        self.assertTrue(all(criterion["pass"] for criterion in criteria.values()), criteria)
        self.assertEqual((criteria["act3"]["reached"], criteria["act3"]["threshold"]), (13, 13))
        self.assertEqual((criteria["act1_boss"]["won"], criteria["act1_boss"]["entered"]), (53, 100))
        self.assertEqual(criteria["p"]["alpha"], 0.025)
        self.assertEqual(doc["arms"]["b"]["act1_boss"]["won"], 40)
        self.assertEqual(doc["arms"]["a"]["act2_bosses"],
                         {"assigned": {"champ": 256}, "bosses": {"champ": {"fights": 13, "wins": 13, "losses": 0,
                                                                           "other": 0}},
                          "censored": 1, "unmatched": 0})
        self.assertIn("descriptive after selection", doc["wording"])
        self.assertEqual(doc["provenance"]["admitted"]["a"]["seq"], a)
        self.assertEqual(doc["provenance"]["admitted"]["b"]["policy_sha256"], PSHA)
        self.assertEqual(doc["provenance"]["search"], tnr.IDENTITY)
        self.assertEqual(doc["a_minus_b_censored"], 0)

    def test_run_search_each_criterion_fails(self):
        b = self.baseline()
        cases = (
            ("mean 0.99", story(gains([5] * 33 + [4] * 27, 20)), "mean_floor_diff"),
            ("Act 3 12", story(PASSING, act3=12), "act3"),
            ("Act 1 boss 52/100", story(PASSING, boss_won=52), "act1_boss"),
            ("lower > higher", story(gains([16] * 20, 60)), "signs"),
            ("40/22 at 0.025", story(gains([7] * 40, 22)), "p"),
        )
        for label, play, failing in cases:
            with self.subTest(label):
                code, err, doc = self.gate(self.search_arm(play), b)
                self.assertEqual(code, 5, err)
                self.assertEqual(doc["verdict"], "FAIL")
                self.assertEqual([name for name, c in doc["criteria"].items() if not c["pass"]], [failing])
        code, err, doc = self.gate(self.search_arm(story(gains([7] * 40, 22))), b, pins={"--alpha": "0.05"})
        self.assertEqual(code, 0, err)
        self.assertAlmostEqual(doc["p"], 0.030015864, places=6)
        self.assertEqual(doc["alpha"], 0.05)

    def test_heart_does_not_break_floor_ties(self):
        # 40 floor gains and 22 losses (p = 0.030), and 10 floor ties the candidate settles with a Heart victory: the
        # historical rank key would count 50 higher (p < 0.025); the floor-sign test keeps them tied.
        diffs = gains([7] * 40, 22)
        a = self.search_arm(story(diffs, heart=range(100, 110)))
        b = self.baseline()
        code, err, doc = self.gate(a, b)
        self.assertEqual(code, 5, err)
        self.assertEqual((doc["higher"], doc["lower"], doc["ties"]), (40, 22, 194))
        self.assertEqual(doc["arms"]["a"]["heart_victory"], 10)
        rows = {name: [dict(row) for row in nr.load_admitted_arm(seq, panel=tnr.SELECTION, policy_sha=sha).runs]
                for name, seq, sha in (("a", a, CANDIDATE), ("b", b, PSHA))}
        self.assertEqual(rg.compare(rows["a"], rows["b"])["higher"], 50)
        self.assertLess(rg.compare(rows["a"], rows["b"])["p"], 0.025)
        signs = rg.compare_floor_signs(rows["a"], rows["b"])
        self.assertEqual((signs["higher"], signs["lower"], signs["ties"]), (40, 22, 194))

    def test_run_search_censor_stop_reports_both(self):
        a = self.search_arm(story(PASSING, censored=(200, 201, 202)))
        code, err, doc = self.gate(a, self.baseline())
        self.assertEqual(code, 6, err)
        self.assertEqual((doc["verdict"], doc["a_minus_b_censored"], doc["censor_stop_margin"]), ("STOP", 3, 3))
        self.assertTrue(all(criterion["pass"] for criterion in doc["criteria"].values()))
        self.assertEqual(doc["floors"], "observed floors")
        settled = doc["settled_sensitivity"]
        # Excluded: the candidate's runs 200-202 and 13, and the baseline's run 5 (each story's censored Act 2 fight).
        self.assertEqual((settled["excluded_censored"], settled["n"], settled["higher"], settled["lower"]),
                         (5, 251, 58, 20))
        self.assertIn("criteria", settled)
        # Two more censored runs in the baseline than the candidate is not a STOP.
        code, err, doc = self.gate(self.search_arm(story(PASSING)), self.baseline(story(act3=5, boss_won=40,
                                                                                         censored=(1, 2, 3))))
        self.assertEqual((code, doc["a_minus_b_censored"]), (0, -3), err)

    def test_input_errors(self):
        a, b = self.search_arm(story(PASSING)), self.baseline()
        cases = [
            ("mismatched search identity", a, self.baseline(identity=OTHER_IDENTITY), {}, "search"),
            ("baseline without search", a, self.baseline(identity=None), {}, "search"),
            ("candidate without search", self.search_arm(story(PASSING), identity=None), b, {}, "search"),
            ("search config pin", a, b, {"--search-config-sha": "0" * 64}, "search_config_sha256"),
            ("checkpoint pin", a, b, {"--checkpoint": "0" * 64}, "checkpoint"),
            ("learner revision", a, self.baseline(g_run=tnr.OTHER_REVISION), {}, "learner_revision"),
            ("alpha 0.01", a, b, {"--alpha": "0.01"}, "alpha"),
            ("alpha 0.050", a, b, {"--alpha": "0.050"}, "alpha"),
            ("b policy pin", a, b, {"--b-policy-sha": CANDIDATE}, "policy"),
        ]
        for label, a_seq, b_seq, pins, pattern in cases:
            with self.subTest(label):
                code, err, doc = self.gate(a_seq, b_seq, pins=pins)
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
                self.assertIn(pattern, err)
        for flag in ("--alpha", "--search-config-sha", "--checkpoint", "--a-policy-sha", "--b-policy-sha"):
            with self.subTest(missing=flag):
                code, err, doc = self.gate(a, b, drop=(flag,))
                self.assertEqual(code, 2, err)
                self.assertIn(flag, err)
        for label, extra in (("--b-sha", ("--b-sha", PSHA)), ("--policy-sha", ("--policy-sha", PSHA))):
            with self.subTest(refused=label):
                code, err, _ = self.gate(a, b, extra=extra)
                self.assertEqual(code, 2, err)
                self.assertIn(label, err)
        # RUN-SEARCH reads only admitted arms: chunk directories, a missing --b-arm, or a mix are refused.
        dirs = [str(Path(rec["entry_output"])) for rec in (
            json.loads((self.state / "state/jobs" / f"{jid}.json").read_text())
            for jid in ei.registry_entries(tnr.NEW)[a - 1]["jobs"])]
        for label, argv in (("directories", ["--a", *dirs, "--b", *dirs]), ("no b", ["--a-arm", str(a)]),
                            ("mixed", ["--a-arm", str(a), "--b", *dirs])):
            with self.subTest(label):
                out = self.out()
                code, err = self.run_cli("pair", "--gate", rg.RUN_SEARCH, *argv, "--out", str(out),
                                         *(x for item in RUN_SEARCH_PINS.items() for x in item))
                self.assertEqual(code, 2, err)
                self.assertFalse(out.exists())
        # A checkpoint difference between the arms (an admitted arm is always S1's, so it is shown on the loaded
        # arms) and a learner-revision difference are refused by the gate itself.
        candidate = rg.load_admitted(a, "a", panel=tnr.SELECTION, policy_sha=CANDIDATE, panel_runs=256)
        baseline = rg.load_admitted(b, "b", panel=tnr.SELECTION, policy_sha=PSHA, panel_runs=256)
        pins = {key.lstrip("-").replace("-", "_"): value for key, value in RUN_SEARCH_PINS.items()}
        self.assertEqual(rg.evaluate_pair(candidate, baseline, gate=rg.RUN_SEARCH, pins=pins)["verdict"], "PASS")
        baseline["identity"] = {**baseline["identity"], "checkpoint": {"sha256": "0" * 64}}
        with self.assertRaisesRegex(rg.GateInputError, "checkpoint"):
            rg.evaluate_pair(candidate, baseline, gate=rg.RUN_SEARCH, pins=pins)
        # An arm played on another Gym is refused (admission refuses it too: check_arm_chunk).
        old_gym = {**candidate, "identity": {**candidate["identity"], "gym_revision": "f" * 40}}
        with self.assertRaisesRegex(rg.GateInputError, "not the pinned Gym"):
            rg.evaluate_pair(old_gym, rg.load_admitted(b, "b", panel=tnr.SELECTION, policy_sha=PSHA, panel_runs=256),
                             gate=rg.RUN_SEARCH, pins=pins)
        self.assertEqual(rg.ALL_PAIR_GATES, (*rg.PAIR_GATES, rg.RUN_SEARCH, rg.RUN_SEARCH_FINAL))
        # Arms not loaded from the registry are refused by the new modes.
        unadmitted = {key: value for key, value in candidate.items() if key != "admitted"}
        with self.assertRaisesRegex(rg.GateInputError, "admitted"):
            rg.evaluate_pair(unadmitted, candidate, gate=rg.RUN_SEARCH, pins=pins)

    def test_final_mode_pins(self):
        a = self.search_arm(story(PASSING), panel=tnr.FINAL)
        b = self.baseline(panel=tnr.FINAL)

        def gate(a_seq, b_seq, drop=(), extra=()):
            return self.gate(a_seq, b_seq, gate=rg.RUN_SEARCH_FINAL, drop=("--alpha", *drop), extra=extra)

        code, err, doc = gate(a, b)
        self.assertEqual(code, 0, err)
        self.assertEqual((doc["gate"], doc["verdict"], doc["report_only"], doc["paired"], doc["n"]),
                         (rg.RUN_SEARCH_FINAL, "PASS", True, True, 512))
        self.assertNotIn("wording", doc)
        code, err, doc = gate(a, None, drop=("--b-policy-sha",))
        self.assertEqual(code, 0, err)
        self.assertEqual((doc["verdict"], doc["paired"], list(doc["arms"])), ("PASS", False, ["a"]))
        self.assertEqual(doc["arms"]["a"]["act3_reached"], 13)
        for label, b_seq, drop in (("--b-arm without --b-policy-sha", b, ("--b-policy-sha",)),
                                   ("--b-policy-sha without --b-arm", None, ())):
            with self.subTest(label):
                code, err, doc = gate(a, b_seq, drop=drop)
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
        with self.subTest("--alpha on final"):
            code, err, doc = self.gate(a, b, gate=rg.RUN_SEARCH_FINAL)
            self.assertEqual(code, 2, err)
            self.assertIn("--alpha", err)
        with self.subTest("selection arms on final"):
            code, err, doc = gate(self.search_arm(story(PASSING)), self.baseline())
            self.assertEqual(code, 2, err)
            self.assertIn("final-512", err)
        with self.subTest("final arms on RUN-SEARCH"):
            code, err, doc = self.gate(a, b)
            self.assertEqual(code, 2, err)
            self.assertIn("selection-256", err)
        # A censor margin of 3 is still a STOP on the report-only final.
        code, err, doc = gate(self.search_arm(story(PASSING, censored=(1, 2, 3)), panel=tnr.FINAL), b)
        self.assertEqual((code, doc["verdict"]), (6, "STOP"), err)

    def test_boss_search_unchanged(self):
        a, b = self.boss_arms(a_floors=lambda i: 21)
        code, err, doc = self.run_boss(a, b)
        self.assertEqual((code, doc["verdict"], doc["higher"]), (0, "PASS", 256), err)
        a, b = self.boss_arms(a_floors=lambda i: 20 + (i % 2), tag="half")
        code, err, doc = self.run_boss(a, b)
        self.assertEqual((code, doc["verdict"], doc["mean_floor_diff"]), (5, "FAIL", 0.5), err)
        a, b = self.boss_arms(a_floors=lambda i: 21, b_over={"search": SEARCH}, tag="b-search")
        code, err, doc = self.run_boss(a, b)
        self.assertEqual(code, 2, err)
        self.assertIn("search", err)
        loaded = {name: rg.load_arm(dirs, name, pair=True) for name, dirs in (("a", a), ("b", b))}
        with self.assertRaisesRegex(rg.GateInputError, "arm b: .* records search provenance"):
            rg._check_search(loaded, "search-sha")
        # The new modes take search in both arms through their own check.
        self.assertEqual(rg._check_search_both(loaded, "search-sha"), {key: SEARCH[key] for key in SEARCH})
        self.assertEqual(rg.BOSS_SEARCH_PINS, ("checkpoint", "policy_sha", "search_config_sha"))
        self.assertNotIn(rg.BOSS_SEARCH, rg.GATE_PANEL)

    def test_arm_coherent_substitution_refused(self):
        a, b = self.search_arm(story(PASSING)), self.baseline()
        # The candidate's arm entry offered under the baseline's pin, and the reverse.
        code, err, _ = self.gate(a, b, pins={"--a-policy-sha": PSHA})
        self.assertEqual(code, 2, err)
        self.assertIn("policy", err)
        # A coherent substitute: a second baseline arm (same policy, panel and revision) whose chunk is copied over
        # the first's after admission.
        other = self.baseline(story(act3=9, boss_won=70))
        entries = ei.registry_entries(tnr.NEW)
        victim = json.loads((self.state / "state/jobs" / f"{entries[b - 1]['jobs'][0]}.json").read_text())
        donor = json.loads((self.state / "state/jobs" / f"{entries[other - 1]['jobs'][0]}.json").read_text())
        for name in ("summary.json", "runs.jsonl", "fights.jsonl"):
            (Path(victim["entry_output"]) / name).write_bytes((Path(donor["entry_output"]) / name).read_bytes())
        code, err, _ = self.gate(a, b)
        self.assertEqual(code, 2, err)
        self.assertIn("not the file the supervisor digested", err)
        self.assertEqual(self.gate(a, other)[0], 0)
        # Entries outside the chain: past its end, a line that does not chain, and an entry that is not an arm.
        code, err, _ = self.gate(a, len(ei.registry_entries(tnr.NEW)) + 1)
        self.assertEqual(code, 2, err)
        self.assertIn("does not exist", err)
        path = ei.registry_path(tnr.NEW)
        original = path.read_bytes()
        forged = {**json.loads(original.splitlines()[other - 1]), "seq": len(entries) + 1, "prev_sha256": "0" * 64}
        os.chmod(path, 0o644)
        path.write_bytes(original + ei.canonical_entry_line(forged) + b"\n")
        code, err, _ = self.gate(a, len(entries) + 1)
        self.assertEqual(code, 2, err)
        self.assertIn("does not chain", err)
        path.write_bytes(original)
        batch = self.batch()
        code, err, _ = self.gate(a, batch)
        self.assertEqual(code, 2, err)
        self.assertIn("not an arm", err)

    def test_self_consistent_alternate_chain_refused(self):
        a, b = self.search_arm(story(PASSING)), self.baseline()
        self.assertEqual(self.gate(a, b)[0], 0)
        path = ei.registry_path(tnr.NEW)
        original = path.read_bytes()
        entries = [dict(entry) for entry in ei.registry_entries(tnr.NEW)]

        def chain(rewritten) -> None:
            data, previous = b"", ei.ZERO_SHA256
            for seq, entry in enumerate(rewritten, 1):
                entry = {**entry, "seq": seq, "prev_sha256": previous}
                line = ei.canonical_entry_line(entry)
                data += line + b"\n"
                previous = tnr.sha(line)
            os.chmod(path, 0o644)
            path.write_bytes(data)
            self.assertEqual(len(ei.registry_entries(tnr.NEW)), len(rewritten))

        def refused(mutate, pattern):
            rewritten = [dict(entry) for entry in entries]
            mutate(rewritten[a - 1])
            chain(rewritten)
            with self.subTest(pattern=pattern):
                code, err, doc = self.gate(a, b)
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
                self.assertIn(pattern, err)
            path.write_bytes(original)

        # Fabricated arms whose records match no host record.
        fabricated = {f"arm9.f{n}.a1": tnr.fake_sha(f"record {n}") for n in range(2)}
        refused(lambda entry: entry.update(jobs=list(fabricated), job_record_sha256s=fabricated,
                                           digests={jid: entry["digests"][old] for jid, old in
                                                    zip(fabricated, entry["jobs"])}), "has no host job record")
        refused(lambda entry: entry.update(job_record_sha256s={jid: tnr.fake_sha("forged") for jid in entry["jobs"]}),
                "host record is not the one admitted")
        # Real but unrelated job records: another arm's jobs (another policy and path), a smoke job, a rollout job,
        # half the schedule, and digests that are not the records'.
        unrelated = self.arm_jobs(policy=PSHA, identity=tnr.IDENTITY, policy_round=10)
        refused(lambda entry: entry.update(jobs=unrelated, digests={jid: self.end_digests(jid) for jid in unrelated},
                                           job_record_sha256s={jid: self.record_sha(jid) for jid in unrelated}),
                "parent")
        b_entry = entries[b - 1]
        refused(lambda entry: entry.update(jobs=b_entry["jobs"], digests=b_entry["digests"],
                                           job_record_sha256s=b_entry["job_record_sha256s"]), "also cited")
        smoke = self.arm_jobs(scope="smoke", policy=CANDIDATE, identity=tnr.IDENTITY, policy_round=10)
        refused(lambda entry: entry.update(jobs=smoke, digests={jid: self.end_digests(jid) for jid in smoke},
                                           job_record_sha256s={jid: self.record_sha(jid) for jid in smoke}), "scope")
        rollout, _ = self.chunk_job(0, 4, lane="unrelated")
        refused(lambda entry: entry.update(jobs=[rollout], digests={rollout: self.end_digests(rollout)},
                                           job_record_sha256s={rollout: self.record_sha(rollout)}),
                "not selection-chunk")

        def half(entry):
            first = entry["jobs"][0]
            entry.update(jobs=[first], digests={first: entry["digests"][first]},
                         job_record_sha256s={first: entry["job_record_sha256s"][first]})
        refused(half, "do not tile")
        refused(lambda entry: entry.update(digests={jid: {**files, "run/runs.jsonl": "0" * 64}
                                                    for jid, files in entry["digests"].items()}),
                "digests are not job")
        refused(lambda entry: entry.update(policy_round=11), "policy round")
        refused(lambda entry: entry.update(search_identity=OTHER_IDENTITY), "search")
        self.assertEqual(self.gate(a, b)[0], 0)
        # No --registry anywhere.
        for argv in (["pair", "--gate", rg.RUN_SEARCH, "--a-arm", str(a), "--b-arm", str(b), "--registry", "/x",
                      "--out", str(self.out())],
                     ["stage2-round", "--candidate-arm", "1", "--previous-arm", "2", "--previous-sha", PSHA,
                      "--round0-arm", "2", "--round0-sha", PSHA, "--candidate-sha", CANDIDATE, "--candidate-round",
                      "9", "--registry", "/x", "--out", str(self.out())]):
            with self.subTest(argv=argv[0]), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as raised:
                rg.main(argv)
            self.assertEqual(raised.exception.code, 2)
        for function in (rg.load_admitted, rg.evaluate_pair, nr.load_admitted_arm):
            self.assertFalse({"registry", "registry_path", "path_override"} & set(
                inspect.signature(function).parameters))

    def forged(self, play=None, edit=None, *, pattern: str) -> int:
        """A candidate arm's jobs whose chunks carry ``edit``: ``admit-arm`` refuses them, so they are cited by an entry
        appended without admission (what a forger would write). Returns its seq."""
        jobs = self.arm_jobs(policy=CANDIDATE, identity=tnr.IDENTITY, policy_round=10, story=play, edit=edit)
        with self.admission_refused(pattern):
            self.admit_arm(jobs, policy=CANDIDATE, identity=tnr.IDENTITY)
        return nr._append_entry(tnr.NEW, tnr.forged_arm_entry(self, jobs, policy=CANDIDATE, policy_round=10,
                                                              identity=tnr.IDENTITY))["seq"]

    def test_damaged_boss_label_refused(self):
        """Fix round 1 (I1): two losing Act 1 boss fights relabelled ``act: "1"`` would turn 52/100 (FAIL) into
        52/98 (PASS); the label is refused at admission and by the gate."""
        b = self.baseline()
        code, err, doc = self.gate(self.search_arm(story(PASSING, boss_won=52)), b)
        self.assertEqual((code, doc["criteria"]["act1_boss"]["entered"]), (5, 100), err)
        relabel = tnr.edit_jsonl("fights.jsonl", lambda row: row["run"] in (52, 53) and row["kind"] == "boss",
                                 lambda row: row.update(act="1"))
        seq = self.forged(story(PASSING, boss_won=52), relabel, pattern="act '1' is not an integer")
        code, err, doc = self.gate(seq, b)
        self.assertEqual(code, 2, err)
        self.assertIsNone(doc)
        self.assertIn("act '1' is not an integer", err)
        for label, change, pattern in (("missing kind", lambda row: row.pop("kind"), "kind None"),
                                       ("unknown kind", lambda row: row.update(kind="miniboss"), "kind 'miniboss'")):
            with self.subTest(label):
                edit = tnr.edit_jsonl("fights.jsonl", lambda row: row["run"] == 60 and row["kind"] == "boss", change)
                code, err, doc = self.gate(self.forged(story(PASSING), edit, pattern=pattern), b)
                self.assertEqual(code, 2, err)
                self.assertIn(pattern, err)

    def test_inconsistent_censor_rows_refused(self):
        """Fix round 1 (I2): three runs that end in a censored fight but record ``censored: false`` would hide a
        censor margin of 3 (the STOP); they are refused at admission and by the gate."""
        base = story(PASSING)

        def play(index):
            run = base(index)
            if index in (200, 201, 202):
                run = {**run, "fights": [*run["fights"], (1, "elite", "censored")]}
            return run

        b = self.baseline()
        code, err, doc = self.gate(self.search_arm(play), b)
        self.assertEqual((code, doc["verdict"], doc["a_minus_b_censored"]), (6, "STOP", 3), err)
        hide = tnr.edit_jsonl("runs.jsonl", lambda row: row["index"] in (200, 201, 202),
                              lambda row: row.update(censored=False))
        seq = self.forged(play, hide, pattern="uncensored run records")
        code, err, doc = self.gate(seq, b)
        self.assertEqual(code, 2, err)
        self.assertIsNone(doc)
        self.assertIn("uncensored run records", err)

    def test_malformed_shapes_exit_2(self):
        """Fix round 1 (I3): a non-object ``aggregates`` or a malformed Act 2 assignment in an arm the gate reads is
        an input error (exit 2), never a traceback."""
        b = self.baseline()
        for label, edit, pattern in (
                ("aggregates list", tnr.edit_summary(lambda p: None, aggregates=[128]), "aggregates"),
                ("assignment list", tnr.edit_jsonl("runs.jsonl", lambda row: row["index"] == 3,
                                                   lambda row: row.update(act_bosses={"2": ["champ"]})), "act_bosses"),
                ("assignment int", tnr.edit_jsonl("runs.jsonl", lambda row: row["index"] == 3,
                                                  lambda row: row.update(act_bosses={"2": 7})), "act_bosses")):
            with self.subTest(label):
                code, err, doc = self.gate(self.forged(story(PASSING), edit, pattern=pattern), b)
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
                self.assertNotIn("Traceback", err)
                self.assertIn(pattern, err)
        # The report's own guard on an arm dict that reaches it (defence in depth).
        for assignment in (["champ"], 7):
            with self.assertRaisesRegex(rg.GateInputError, "Act 2 assignment"):
                rg.act2_bosses([{"index": 0, "act_reached": 2, "act_bosses": {"2": assignment}}], {})

    def test_act2_report_censored_and_missing_encounter(self):
        """Minor: only ``outcome == "censored"`` is censored; a settled fight without an encounter stays in an
        ``unknown`` bucket and counts as unmatched."""
        rows = [{"index": i, "act_reached": 2, "act_bosses": {"2": "champ"}} for i in range(4)]
        fights = {0: [{"act": 2, "kind": "boss", "encounter": "champ", "outcome": "victory"}],
                  1: [{"act": 2, "kind": "boss", "encounter": None, "outcome": "death"}],
                  2: [{"act": 2, "kind": "boss", "encounter": None, "outcome": "censored"}],
                  3: [{"act": 2, "kind": "boss", "encounter": "collector", "outcome": "escaped"}]}
        self.assertEqual(rg.act2_bosses(rows, fights), {
            "assigned": {"champ": 4},
            "bosses": {"champ": {"fights": 1, "wins": 1, "losses": 0, "other": 0},
                       "collector": {"fights": 1, "wins": 0, "losses": 0, "other": 1},
                       "unknown": {"fights": 1, "wins": 0, "losses": 1, "other": 0}},
            "censored": 1, "unmatched": 2})

    def end_digests(self, jid: str) -> dict:
        return json.loads((self.state / "state/jobs" / f"{jid}.json").read_text())["end"]["digests"]

    def test_no_act1_entrants_fails(self):
        code, err, doc = self.gate(self.search_arm(story(PASSING, boss_entered=0)), self.baseline())
        self.assertEqual(code, 5, err)
        self.assertEqual(doc["verdict"], "FAIL")
        self.assertEqual(doc["criteria"]["act1_boss"],
                         {"won": 0, "entered": 0, "rate": None, "threshold": 0.53, "pass": False})
        self.assertEqual([name for name, c in doc["criteria"].items() if not c["pass"]], ["act1_boss"])

    def round_cli(self, candidate, previous, round0, *, candidate_sha=CANDIDATE, candidate_round="10",
                  previous_sha=PSHA, round0_sha=PSHA, extra=()):
        out = self.out()
        argv = ["stage2-round", "--candidate-arm", str(candidate), "--previous-arm", str(previous),
                "--previous-sha", previous_sha, "--round0-arm", str(round0), "--round0-sha", round0_sha,
                "--candidate-sha", candidate_sha, "--candidate-round", candidate_round, "--out", str(out), *extra]
        code, err = self.run_cli(*argv)
        return code, err, (json.loads(out.read_text()) if out.exists() else None)

    def test_stage2_round_admitted_pins(self):
        candidate = self.search_arm(story(PASSING), identity=None)
        previous = self.baseline(identity=None)
        code, err, doc = self.round_cli(candidate, previous, previous)
        self.assertEqual(code, 0, err)
        self.assertTrue(doc["accepted"])
        self.assertEqual(doc["admitted"]["candidate"]["seq"], candidate)
        self.assertEqual(doc["admitted"]["previous"]["policy_sha256"], PSHA)
        replay = self.baseline(story(act3=9), identity=None)  # another admitted arm of the previous policy
        for label, arms, options, pattern in (
                ("previous offered as the candidate", (previous, previous, previous), {"candidate_sha": PSHA},
                 "previous"),
                ("previous policy's other arm as the candidate", (replay, previous, previous), {}, "policy"),
                ("previous policy's other arm under its own pin", (replay, previous, previous),
                 {"candidate_sha": PSHA}, "previous"),
                ("candidate policy not the pin", (candidate, previous, previous),
                 {"candidate_sha": tnr.fake_sha("another policy")}, "policy"),
                ("candidate round", (candidate, previous, previous), {"candidate_round": "11"}, "round"),
                ("previous pin", (candidate, previous, previous), {"previous_sha": CANDIDATE}, "policy"),
                ("round-0 arm as candidate", (candidate, previous, candidate), {}, "candidate")):
            with self.subTest(label):
                code, err, doc = self.round_cli(*arms, **options)
                self.assertEqual(code, 2, err)
                self.assertIsNone(doc)
                self.assertIn(pattern, err)
        # A significant loss is still exit 5 on admitted arms.
        worse = self.search_arm(story(gains([], 80), boss_won=0), identity=None, policy=tnr.fake_sha("worse"))
        code, err, doc = self.round_cli(worse, previous, previous, candidate_sha=tnr.fake_sha("worse"))
        self.assertEqual(code, 5, err)
        self.assertFalse(doc["accepted"])
        # Arms and chunk directories are not mixed, and the arm flags come together.
        dirs = [json.loads((self.state / "state/jobs" / f"{jid}.json").read_text())["entry_output"]
                for jid in ei.registry_entries(tnr.NEW)[previous - 1]["jobs"]]
        for label, argv in (
                ("mixed", ["--candidate-arm", str(candidate), "--candidate-sha", CANDIDATE, "--candidate-round", "10",
                           "--previous", *dirs, "--round0", *dirs]),
                ("no candidate round", ["--candidate-arm", str(candidate), "--candidate-sha", CANDIDATE,
                                        "--previous-arm", str(previous), "--round0-arm", str(previous)]),
                ("pins without arms", ["--candidate", *dirs, "--candidate-sha", CANDIDATE, "--candidate-round", "10",
                                       "--previous", *dirs, "--round0", *dirs])):
            with self.subTest(label):
                out = self.out()
                code, err = self.run_cli("stage2-round", *argv, "--previous-sha", PSHA, "--round0-sha", PSHA,
                                         "--out", str(out))
                self.assertEqual(code, 2, err)
                self.assertFalse(out.exists())
        # pair --gate S2-ROUND on admitted arms (the boss-init selection check, Task 11 Step 4).
        out = self.out()
        code, err = self.run_cli("pair", "--gate", "S2-ROUND", "--a-arm", str(candidate), "--b-arm", str(previous),
                                 "--b-sha", PSHA, "--out", str(out))
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out.read_text())["provenance"]["admitted"]["b"]["seq"], previous)


if __name__ == "__main__":
    unittest.main()
