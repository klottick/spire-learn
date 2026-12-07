"""``act_boss_report``: arm validation, per-act boss units, the ACT2-MIX verdict and its statistics (stdlib only)."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from scripts.neural import act_boss_report as report

GYM, EPOCH, LEARNER, PANEL = "7130cd19", "gym-1.2.9", "f" * 40, "panel-identity"


def run_row(index, *, act=1, bosses=None, seed=None):
    return {"index": index, "seed": 10_000 + index if seed is None else seed, "act_reached": act,
            "act_bosses": {"1": "hexaghost"} if bosses is None else bosses}


def boss_fight(index, act, encounter, outcome="victory", hp=(40, 80)):
    return {"run": index, "act": act, "kind": "boss", "boss": True, "encounter": encounter, "outcome": outcome,
            "hp_start": hp[0], "max_hp_start": hp[1]}


def write_chunk(directory: Path, first, count, *, runs=None, fights=(), gym=GYM, epoch=EPOCH, learner=LEARNER,
                panel=PANEL):
    directory.mkdir(parents=True)
    runs = [run_row(index) for index in range(first, first + count)] if runs is None else runs
    summary = {"provenance": {"gym_revision": gym, "rules_epoch": epoch, "learner": {"revision": learner},
                              "panel": {"identity": panel}, "runs": [first, count]}}
    (directory / "summary.json").write_text(json.dumps(summary))
    (directory / "runs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in runs))
    (directory / "fights.jsonl").write_text("".join(json.dumps(row) + "\n" for row in fights))
    return directory


class StatisticsTests(unittest.TestCase):
    def test_clopper_pearson_fixtures(self):
        for (k, n), (share, low, high) in {(0, 10): (0.0, 0.0, 0.30850), (10, 10): (1.0, 0.69150, 1.0),
                                           (5, 10): (0.5, 0.18709, 0.81291)}.items():
            with self.subTest(k=k, n=n):
                got = report.clopper_pearson(k, n)
                self.assertEqual(got[0], share)
                self.assertAlmostEqual(got[1], low, places=5)
                self.assertAlmostEqual(got[2], high, places=5)
        self.assertEqual(report.clopper_pearson(0, 0), (None, None, None))
        for bad in ((3, 2), (-1, 2), (1.0, 2)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                report.clopper_pearson(*bad)

    def test_clopper_pearson_endpoints_meet_their_tails(self):
        # The exact definition: P(X >= k | lower) = P(X <= k | upper) = alpha / 2, here at a training-rollout size.
        k, n = 1500, 4096
        _, low, high = report.clopper_pearson(k, n)
        logc = report._log_combs(n)
        self.assertAlmostEqual(1 - report._cdf(k - 1, n, low, logc), 0.025, places=6)
        self.assertAlmostEqual(report._cdf(k, n, high, logc), 0.025, places=6)

    def test_chi2_df2(self):
        x, p = report.chi2_uniform_p([400, 410, 390])
        self.assertAlmostEqual(x, 0.5)
        self.assertAlmostEqual(p, math.exp(-0.25))
        x, p = report.chi2_uniform_p([600, 300, 300])
        self.assertAlmostEqual(x, 150.0)
        self.assertLess(p, 1e-30)
        self.assertEqual(report.chi2_uniform_p([5, 5, 5]), (0.0, 1.0))
        for bad in ([1, 2], [0, 0, 0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                report.chi2_uniform_p(bad)

    def test_act2_mix_verdict(self):
        def verdict(counts, mode, min_n):
            return report.act2_mix_verdict(counts, mode=mode, min_n=min_n)["verdict"]

        balanced = {"champ": 400, "bronze_automaton": 410, "collector": 390}
        self.assertEqual(verdict(balanced, "distribution", 1000), "PASS")
        self.assertEqual(verdict({"champ": 600, "bronze_automaton": 300, "collector": 300}, "distribution", 1000),
                         "FAIL")
        self.assertEqual(verdict({"champ": 170, "bronze_automaton": 170, "collector": 160}, "distribution", 1000),
                         "INSUFFICIENT")
        # A share outside [0.28, 0.39] fails even when the chi-square test passes (p about 0.0013 here).
        result = report.act2_mix_verdict({"champ": 279, "bronze_automaton": 361, "collector": 360},
                                         mode="distribution", min_n=1000)
        self.assertGreaterEqual(result["chi2_p"], 0.001)
        self.assertEqual(result["verdict"], "FAIL")
        self.assertIn("shares outside", result["reasons"][0])
        self.assertEqual(verdict({"champ": 34, "bronze_automaton": 33, "collector": 33}, "presence", 30),
                         "PRESENCE-PASS")
        self.assertEqual(verdict({"champ": 0, "bronze_automaton": 20, "collector": 20}, "presence", 30), "FAIL")
        self.assertEqual(verdict({"bronze_automaton": 20, "collector": 20}, "presence", 30), "FAIL")
        self.assertEqual(verdict({"champ": 7, "bronze_automaton": 7, "collector": 6}, "presence", 30), "INSUFFICIENT")
        for mode, min_n in (("presence", 30), ("distribution", 1000)):
            with self.subTest(mode=mode):
                self.assertEqual(verdict({**balanced, "hexaghost": 1}, mode, min_n), "FAIL")
                self.assertEqual(verdict({"hexaghost": 1, "champ": 1}, mode, min_n), "FAIL")  # even below min_n
        # Unknown assignments are not known ones: reported, never counted in n.
        result = report.act2_mix_verdict({"champ": 10, "bronze_automaton": 10, "collector": 9, "unknown": 5},
                                         mode="presence", min_n=30)
        self.assertEqual((result["verdict"], result["n"], result["unknown"]), ("INSUFFICIENT", 29, 5))
        with self.assertRaises(ValueError):
            report.act2_mix_verdict(balanced, mode="other", min_n=30)


class ReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def build(self, arms, indices=(0, 4), mode="presence", min_n=1):
        return report.build_report(arms, {name: indices for name in arms}, mode=mode, min_n=min_n)

    def test_report_refuses_bad_arms(self):
        good = [write_chunk(self.root / "a0", 0, 2), write_chunk(self.root / "a1", 2, 2)]
        self.build({"a": good})
        cases = {
            "duplicate seed": [write_chunk(self.root / "d0", 0, 2),
                               write_chunk(self.root / "d1", 2, 2, runs=[run_row(2), run_row(3, seed=10_000)])],
            "coverage gap": [write_chunk(self.root / "g0", 0, 2), write_chunk(self.root / "g1", 3, 1)],
            "chunk overlap": [write_chunk(self.root / "o0", 0, 3), write_chunk(self.root / "o1", 2, 2)],
            "mixed Gym revisions": [write_chunk(self.root / "m0", 0, 2), write_chunk(self.root / "m1", 2, 2, gym="x")],
            "mixed rules epochs": [write_chunk(self.root / "e0", 0, 2),
                                   write_chunk(self.root / "e1", 2, 2, epoch="gym-1.2.4")],
            "mixed learners": [write_chunk(self.root / "l0", 0, 2), write_chunk(self.root / "l1", 2, 2, learner="e")],
            "rows not the recorded runs": [write_chunk(self.root / "r0", 0, 2, runs=[run_row(0)]),
                                           write_chunk(self.root / "r1", 2, 2)],
            "missing chunk": [write_chunk(self.root / "x0", 0, 2), self.root / "absent"],
            "no act_bosses": [write_chunk(self.root / "n0", 0, 2),
                              write_chunk(self.root / "n1", 2, 2, runs=[run_row(2), {"index": 3, "seed": 3}])],
            "a chunk twice": [good[0], good[0], good[1]],
        }
        for name, directories in cases.items():
            with self.subTest(name), self.assertRaises(report.ArmError):
                self.build({"a": directories})

    def test_arms_from_different_epochs_are_refused(self):
        # Two internally consistent arms, one per build: never paired by seed.
        v128 = [write_chunk(self.root / "old0", 0, 2, gym="6062571f", epoch="gym-1.2.4", learner="85ef1e8"),
                write_chunk(self.root / "old1", 2, 2, gym="6062571f", epoch="gym-1.2.4", learner="85ef1e8")]
        v129 = [write_chunk(self.root / "new0", 0, 2), write_chunk(self.root / "new1", 2, 2)]
        self.build({"old": v128})
        self.build({"new": v129})
        with self.assertRaisesRegex(report.ArmError, "different Gym revisions or rules epochs"):
            self.build({"old": v128, "new": v129})
        # A different epoch on the same revision string is refused too.
        other = [write_chunk(self.root / "e0", 0, 4, epoch="gym-1.2.4")]
        with self.assertRaises(report.ArmError):
            self.build({"new": v129, "other": other})

    def test_encounter_must_match_the_assignment(self):
        chunk = write_chunk(self.root / "c", 0, 1, runs=[run_row(0)], fights=[boss_fight(0, 1, "slime_boss")])
        with self.assertRaisesRegex(report.ArmError, "act_bosses names 'hexaghost'"):
            self.build({"a": [chunk]}, indices=(0, 1))

    def test_hallway_death_in_act2(self):
        runs = [run_row(0, act=2, bosses={"1": "hexaghost", "2": "champ"}),
                run_row(1, act=2, bosses={"1": "hexaghost", "2": "champ"})]
        fights = [boss_fight(0, 1, "hexaghost"), boss_fight(1, 1, "hexaghost"),
                  boss_fight(1, 2, "champ", "death", hp=(30, 80))]
        out = self.build({"a": [write_chunk(self.root / "c", 0, 2, runs=runs, fights=fights)]}, indices=(0, 2))
        champ = out["arms"]["a"]["acts"]["2"]["bosses"]["champ"]
        # Run 0 died in an Act 2 hallway: assigned, never a boss fight.
        self.assertEqual({key: champ[key] for key in ("assigned", "fights", "wins", "losses", "censored", "other")},
                         {"assigned": 2, "fights": 1, "wins": 0, "losses": 1, "censored": 0, "other": 0})
        self.assertEqual(champ["hp_first"], 30 / 80)
        self.assertEqual(champ["settled_share"], 0.0)
        hexaghost = out["arms"]["a"]["acts"]["1"]["bosses"]["hexaghost"]
        self.assertEqual((hexaghost["assigned"], hexaghost["fights"], hexaghost["wins"]), (2, 2, 2))
        self.assertEqual(out["arms"]["a"]["acts"]["2"]["seeds"], {"champ": [10_000, 10_001]})

    def test_act3_second_boss(self):
        bosses = {"1": "hexaghost", "2": "champ", "3": "awakened_one"}
        runs = [run_row(0, act=4, bosses=bosses), run_row(1, act=3, bosses=bosses), run_row(2, act=3, bosses=bosses)]
        fights = [boss_fight(0, 3, "awakened_one"), boss_fight(0, 3, "time_eater"),
                  boss_fight(1, 3, "awakened_one"), boss_fight(1, 3, "donu_and_deca", "death"),
                  boss_fight(2, 3, "awakened_one", "censored")]
        out = self.build({"a": [write_chunk(self.root / "c", 0, 3, runs=runs, fights=fights)]}, indices=(0, 3))
        act3 = out["arms"]["a"]["acts"]["3"]
        first = act3["bosses"]["awakened_one"]
        self.assertEqual({key: first[key] for key in ("assigned", "fights", "wins", "losses", "censored")},
                         {"assigned": 3, "fights": 3, "wins": 2, "losses": 0, "censored": 1})
        self.assertEqual(set(act3["second_boss"]), {"time_eater", "donu_and_deca"})
        self.assertEqual({boss: (unit["assigned"], unit["fights"], unit["wins"], unit["losses"])
                          for boss, unit in act3["second_boss"].items()},
                         {"time_eater": (None, 1, 1, 0), "donu_and_deca": (None, 1, 0, 1)})
        for unit in [*act3["bosses"].values(), *act3["second_boss"].values()]:
            self.assertLessEqual(unit["wins"], unit["fights"])
        # A third Act 3 boss fight is an error.
        fights.append(boss_fight(0, 3, "time_eater"))
        with self.assertRaises(report.ArmError):
            self.build({"b": [write_chunk(self.root / "d", 0, 3, runs=runs, fights=fights)]}, indices=(0, 3))

    def test_zero_denominators_and_unknown_assignments(self):
        runs = [run_row(0, act=2, bosses={"1": "hexaghost"}), run_row(1, act=1)]
        fights = [boss_fight(0, 1, "hexaghost", "escaped"), boss_fight(0, 2, None, "censored")]
        out = self.build({"a": [write_chunk(self.root / "c", 0, 2, runs=runs, fights=fights)]}, indices=(0, 2))
        act1 = out["arms"]["a"]["acts"]["1"]["bosses"]["hexaghost"]
        self.assertEqual((act1["other"], act1["settled_share"], act1["settled_ci"]), (1, None, [None, None]))
        unknown = out["arms"]["a"]["acts"]["2"]["bosses"]["unknown"]
        self.assertEqual((unknown["assigned"], unknown["fights"], unknown["censored"]), (1, 1, 1))
        self.assertEqual(out["arms"]["a"]["act2_mix"]["n"], 0)
        self.assertEqual(out["arms"]["a"]["acts"]["3"], {"bosses": {}, "seeds": {}, "second_boss": {}})

    def test_cross_arm_disagreement_is_reported(self):
        def arm(name, act2):
            runs = [run_row(index, act=2, bosses={"1": "hexaghost", "2": boss}) for index, boss in enumerate(act2)]
            return [write_chunk(self.root / name, 0, len(runs), runs=runs,
                                fights=[boss_fight(index, 1, "hexaghost", "victory" if name == "a" or index else
                                                   "death") for index in range(len(runs))])]

        out = self.build({"a": arm("a", ["champ", "collector", "champ"]),
                          "b": arm("b", ["champ", "champ", "champ"])}, indices=(0, 3))
        act2 = next(row for row in out["cross_arm"] if row["act"] == 2)
        self.assertEqual((act2["shared_seeds"], act2["known_pairs"], act2["same_boss"]), (3, 3, 2))
        self.assertAlmostEqual(act2["same_share"], 2 / 3)
        self.assertEqual(act2["disagreements"], [{"seed": 10_001, "index_a": 1, "index_b": 1, "a": "collector",
                                                  "b": "champ"}])
        act1 = next(row for row in out["cross_arm"] if row["act"] == 1)
        paired = act1["paired_first_boss"]
        self.assertEqual((paired["pairs"], paired["only_a_won"], paired["only_b_won"]), (3, 1, 0))
        self.assertEqual(paired["mcnemar_p"], 1.0)

    def test_training_indices(self):
        chunks = [write_chunk(self.root / f"t{i}", 256 * i, 256) for i in range(16)]
        out = self.build({"stage2-r40": chunks}, indices=(0, 4096), mode="distribution", min_n=1000)
        self.assertEqual(out["arms"]["stage2-r40"]["runs"], 4096)
        self.assertEqual(out["verdicts"], {"stage2-r40": "INSUFFICIENT"})  # nobody reached Act 2 here
        with self.assertRaises(report.ArmError):
            self.build({"gap": chunks[:7] + chunks[8:]}, indices=(0, 4096))
        beyond = write_chunk(self.root / "t16", 4096, 256)
        with self.assertRaises(report.ArmError):
            self.build({"beyond": [*chunks, beyond]}, indices=(0, 4096))

    def test_command_line(self):
        runs = [run_row(index, act=2, bosses={"1": "hexaghost", "2": boss})
                for index, boss in enumerate(["champ", "bronze_automaton", "collector"] * 10)]
        chunk = write_chunk(self.root / "c0", 0, 30, runs=runs)
        out = self.root / "report.json"
        argv = ["--arm", f"s1={chunk}", "--indices", "0:30", "--act2-mode", "presence", "--min-n", "30",
                "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(report.main(argv), 0)
        self.assertIn("s1: ACT2-MIX PRESENCE-PASS", stdout.getvalue())
        written = json.loads(out.read_text())
        self.assertEqual(written["verdicts"], {"s1": "PRESENCE-PASS"})
        with self.assertRaises(FileExistsError):  # never overwrites a report
            report.main(argv)
        insufficient = [*argv[:-1], str(self.root / "two.json")]
        insufficient[insufficient.index("30", 5)] = "31"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(report.main(insufficient), 1)
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(report.main(["--arm", f"s1={chunk},{self.root / 'absent'}", "--indices", "0:30",
                                          "--act2-mode", "presence", "--min-n", "30",
                                          "--out", str(self.root / "three.json")]), 2)
        self.assertIn("does not exist", stderr.getvalue())
        self.assertFalse((self.root / "three.json").exists())


if __name__ == "__main__":
    unittest.main()
