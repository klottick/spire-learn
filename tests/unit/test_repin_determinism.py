"""``repin_determinism``: identity checks, evidence validation, the complete join and the Act 1 projections."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.neural import repin_determinism as det

RUNS = 4
# The fixtures' schedule (index -> seed); the command line always uses the full selection-256 panel.
SCHEDULE = {index: 1_000 + index for index in range(RUNS)}


def provenance(arm, first, count, seeds):
    old = arm == "old"
    return {"gym_revision": det.OLD_GYM if old else det.NEW_GYM, "rules_epoch": det.OLD_EPOCH if old else det.NEW_EPOCH,
            "stage2": {"policy_summary_sha256": det.OLD_POLICY if old else det.NEW_POLICY},
            "checkpoint": {"sha256": det.OLD_CHECKPOINT if old else det.NEW_CHECKPOINT},
            "student": {"training_summary_sha256": "2140e04d" if old else det.NEW_S1_SUMMARY},
            "seed": det.SEED, "learner": {"revision": "85ef1e8ba541" if old else "a" * 40, "dirty": False},
            "runs": [first, count], "run_seeds": list(seeds)}


def run_row(index, *, died_act1=False):
    row = {field: 0 for field in det.RUN_FIELDS}
    row.update(index=index, seed=1_000 + index, run_id=f"run-{index:03d}", censored=False, censor_reason=None,
               terminal_reason="death", death={"act": 1 if died_act1 else 2, "floor": 9},
               act_reached=1 if died_act1 else 2, episode_return=0.5,
               # Completeness evidence: three fights, four scored non-combat decisions and one virtual Emerald skip
               # (counted in heuristic_rules, as full_run_entry counts it).
               fights=3, decisions=10, noncombat_decisions=4, mechanical=0,
               heuristic_rules={"policy:card_reward": 4, "policy:emerald_reward": 1})
    return row


def fight_row(index, act, step):
    row = {field: 0 for field in det.FIGHT_FIELDS}
    row.update(run=index, run_id=f"run-{index:03d}", case_id=f"run-{index:03d}/fight-{step:03d}", act=act,
               outcome="victory", encounter="cultist", cpu_seconds=0.1 * step, wall_seconds=0.2, censor_reason=None)
    return row


def decision_row(index, decision, act, arm, *, record=True, virtual=False):
    row = {field: 0 for field in det.DECISION_FIELDS}
    row.update(run=f"run-{index:03d}", decision=decision, scores=[0.25, 0.75], rule="policy:card_reward",
               policy_summary_sha256=det.OLD_POLICY if arm == "old" else det.NEW_POLICY)
    if record:
        row["record"] = {"act": act, "floor": decision, "boss": "hexaghost"}
    if virtual:
        # stage2's virtual row: the Emerald skip, written just before the live decision's row at the same number.
        row.update(virtual=True, rule="policy:emerald_reward", options=[{"kind": "skip"}, {"kind": "relic"}],
                   chosen=0)
    return row


def arm_rows(arm):
    """Run 0 died in Act 1; runs 1-3 reach Act 2. Each run: two Act 1 fights and one Act 2 fight; scored decisions
    0, 2, 3 and 4 with a virtual row (no record) sharing decision 2 in Act 1, then Act 2 rows."""
    runs, fights, decisions = [], [], []
    for index in range(RUNS):
        runs.append(run_row(index, died_act1=index == 0))
        fights += [fight_row(index, 1, 0), fight_row(index, 1, 1), fight_row(index, 2, 2)]
        decisions += [decision_row(index, 0, 1, arm), decision_row(index, 2, None, arm, record=False, virtual=True),
                      decision_row(index, 2, 1, arm), decision_row(index, 3, 2, arm),
                      decision_row(index, 4, None, arm, record=False)]
    if arm == "new":
        for row in runs:
            row.update(act_bosses={"1": "hexaghost"}, branch_censor_refusals={},
                       fallbacks_by_kind={"s1_branch_refusal": 0, "public_root_refusal": 0}, new_only=1)
    return runs, fights, decisions


def write_arm(root: Path, arm, rows, *, chunks=2, summary_edit=None):
    runs, fights, decisions = rows
    directories = []
    per = RUNS // chunks
    for chunk in range(chunks):
        directory = root / arm / f"chunk-{chunk}"
        directory.mkdir(parents=True)
        indices = range(chunk * per, (chunk + 1) * per)
        seeds = [row["seed"] for row in runs if row["index"] in indices]
        summary = {"provenance": provenance(arm, chunk * per, per, seeds)}
        if summary_edit is not None:
            summary_edit(summary["provenance"])
        (directory / "summary.json").write_text(json.dumps(summary))
        for name, items, key in (("runs", runs, "index"), ("fights", fights, "run")):
            (directory / f"{name}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in items if row[key] in indices))
        (directory / "policy_decisions.jsonl").write_text("".join(
            json.dumps(row) + "\n" for row in decisions if int(row["run"][4:]) in indices))
        directories.append(directory)
    return directories


class DeterminismTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.count = 0

    def compare(self, old=None, new=None, *, old_edit=None, new_edit=None):
        self.count += 1
        root = self.root / str(self.count)
        old_dirs = write_arm(root, "old", old or arm_rows("old"), summary_edit=old_edit)
        new_dirs = write_arm(root, "new", new or arm_rows("new"), summary_edit=new_edit)
        return det.run(old_dirs, new_dirs, schedule=SCHEDULE)

    def test_determinism_projection(self):
        # Identical projections pass; a new-only field, timing and act_bosses are ignored.
        report = self.compare()
        self.assertEqual((report["verdict"], report["compared"], report["mismatches"]), ("PASS", RUNS, []))
        self.assertEqual(report["identities"]["new"]["policy_summary_sha256"], det.NEW_POLICY)

        # Two different authorised policy SHAs pass after validation (above); an unauthorised one fails.
        for arm in ("old", "new"):
            with self.subTest(unauthorised=arm):
                rows = arm_rows(arm)
                rows[2][3]["policy_summary_sha256"] = "e" * 64
                with self.assertRaisesRegex(det.DeterminismError, "not the authorised"):
                    self.compare(**{arm: rows})

        # A virtual decision row inherits its act: an Act 1 virtual row is compared, an Act 2 one is not.
        new = arm_rows("new")
        new[2][1]["scores"] = [0.5, 0.5]  # run 0's virtual row, after an Act 1 row
        report = self.compare(new=new)
        self.assertEqual([(m["index"], m["what"]) for m in report["mismatches"]], [(0, "act1_policy_decisions")])
        self.assertEqual(report["mismatches"][0]["detail"]["fields"], ["scores"])
        new = arm_rows("new")
        new[2][4]["scores"] = [0.5, 0.5]  # run 0's last row, recordless after an Act 2 row: Act 2
        self.assertEqual(self.compare(new=new)["verdict"], "PASS")
        self.assertEqual([row["decision"] for row in det.act1_decisions(arm_rows("old")[2][:5])], [0, 2, 2])
        self.assertEqual(len(det.act1_decisions([decision_row(0, 0, None, "old", record=False)])), 1)

        # A dropped (re-seeded) run fails the join before anything else.
        new = arm_rows("new")
        new[0][3]["seed"] += 1
        report = self.compare(new=new)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["mismatches"][0]["what"], "join")
        self.assertEqual((report["join"]["missing_new"], report["join"]["extra_new"], report["join"]["missing_old"]),
                         ([(3, 1003)], [(3, 1004)], []))

        # A changed Act 1 fight row fails; a changed Act 2 fight row does not.
        new = arm_rows("new")
        new[1][4]["hp_start"] = 7  # run 1's second Act 1 fight
        report = self.compare(new=new)
        self.assertEqual([(m["index"], m["what"]) for m in report["mismatches"]], [(1, "act1_fights")])
        self.assertEqual(report["mismatches"][0]["detail"]["fields"], ["hp_start"])
        new = arm_rows("new")
        new[1][5]["hp_start"] = 7  # run 1's Act 2 fight
        self.assertEqual(self.compare(new=new)["verdict"], "PASS")

        # A run that died in Act 1 compares its whole projected row; a run reaching Act 2 does not.
        for index, verdict in ((0, "FAIL"), (1, "PASS")):
            new = arm_rows("new")
            new[0][index]["floors_reached"] = 99
            self.assertEqual(self.compare(new=new)["verdict"], verdict, index)

        # An old censored run is excluded and listed; it is never compared. A new censor on the same run is still
        # listed (review minor: independent of the old-pair exclusion).
        old, new = arm_rows("old"), arm_rows("new")
        old[0][2].update(censored=True, censor_reason="turn_cap")
        new[0][2].update(censored=True, censor_reason="capacity")
        new[1][6]["outcome"] = "death"  # run 2's first fight differs, but run 2 is excluded
        report = self.compare(old=old, new=new)
        self.assertEqual((report["verdict"], report["compared"]), ("PASS", RUNS - 1))
        self.assertEqual(report["excluded_old"], [{"index": 2, "seed": 1002, "censor_reason": "turn_cap"}])
        self.assertEqual(report["new_censored"], [{"index": 2, "seed": 1002, "censor_reason": "capacity"}])

        # A new-arm censor in Act 1 is compared and fails; one in Act 2 is listed and still passes.
        new = arm_rows("new")
        new[0][1].update(censored=True, censor_reason="capacity")
        new[1][4]["outcome"] = "censored"  # run 1's second Act 1 fight
        report = self.compare(new=new)
        self.assertEqual([(m["index"], m["what"]) for m in report["mismatches"]], [(1, "act1_fights")])
        self.assertEqual(report["new_censored"], [{"index": 1, "seed": 1001, "censor_reason": "capacity"}])
        new = arm_rows("new")
        new[0][3].update(censored=True, censor_reason="capacity")
        new[1][11]["outcome"] = "censored"  # run 3's Act 2 fight
        report = self.compare(new=new)
        self.assertEqual((report["verdict"], report["compared"]), ("PASS", RUNS))
        self.assertEqual(report["new_censored"], [{"index": 3, "seed": 1003, "censor_reason": "capacity"}])

    def test_identities(self):
        edits = {
            "old Gym": ("old", lambda p: p.update(gym_revision=det.NEW_GYM)),
            "old epoch": ("old", lambda p: p.update(rules_epoch="gym-1.2.9")),
            "old checkpoint": ("old", lambda p: p["checkpoint"].update(sha256=det.NEW_CHECKPOINT)),
            "old learner": ("old", lambda p: p["learner"].update(revision="deadbee")),
            "old seed": ("old", lambda p: p.update(seed=1)),
            "new Gym": ("new", lambda p: p.update(gym_revision=det.OLD_GYM)),
            "new policy": ("new", lambda p: p["stage2"].update(policy_summary_sha256=det.OLD_POLICY)),
            "new checkpoint": ("new", lambda p: p["checkpoint"].update(sha256=det.OLD_CHECKPOINT)),
            "new S1 summary": ("new", lambda p: p["student"].update(training_summary_sha256="0" * 64)),
            "new dirty": ("new", lambda p: p["learner"].update(dirty=True)),
        }
        for name, (arm, edit) in edits.items():
            with self.subTest(name), self.assertRaises(det.DeterminismError):
                self.compare(**{f"{arm}_edit": edit})
        # The imports name the old arm's artifacts as their ruled sources.
        from spire_learn.neural.epoch_import import RULED_IMPORTS
        self.assertEqual(RULED_IMPORTS["stage2-policy"].source_summary_sha256, det.OLD_POLICY)
        self.assertEqual(RULED_IMPORTS["s1"].source_checkpoint_sha256, det.OLD_CHECKPOINT)

    def test_missing_shared_field_and_missing_dir(self):
        new = arm_rows("new")
        del new[1][0]["steps"]
        with self.assertRaisesRegex(det.DeterminismError, "lacks shared field"):
            self.compare(new=new)
        with self.assertRaises(det.DeterminismError):
            det.run([self.root / "absent"], [self.root / "absent-too"], schedule=SCHEDULE)

    def test_evidence_is_validated_before_projection(self):
        """Review fix 2: missing groups, foreign rows, repeated runs and incomplete streams fail; never empty."""
        def drop(rows, which):
            runs, fights, decisions = rows
            return runs, [] if "fights" in which else fights, [] if "decisions" in which else decisions

        # Empty fight and policy streams on both sides (matching run rows, authorised provenance) are refused.
        for which in (("fights",), ("decisions",), ("fights", "decisions")):
            with self.subTest(empty=which), self.assertRaises(det.DeterminismError):
                self.compare(old=drop(arm_rows("old"), which), new=drop(arm_rows("new"), which))
        # One run's group missing, or one scored policy row missing.
        new = arm_rows("new")
        new = new[0], [row for row in new[1] if row["run"] != 2], new[2]
        with self.assertRaisesRegex(det.DeterminismError, "fight rows"):
            self.compare(new=new)
        new = arm_rows("new")
        del new[2][7]  # run 1's decision 2
        with self.assertRaisesRegex(det.DeterminismError, "policy rows"):
            self.compare(new=new)
        # Run rows must be the chunk's recorded runs and seeds.
        with self.assertRaisesRegex(det.DeterminismError, "recorded runs"):
            self.compare(new_edit=lambda p: p["run_seeds"].reverse())
        with self.assertRaisesRegex(det.DeterminismError, "run seeds"):
            self.compare(new_edit=lambda p: p.pop("run_seeds"))

        rows = arm_rows("new")

        def chunk(name, first, count, runs, fights=None, decisions=None):
            directory = self.root / "raw" / name
            directory.mkdir(parents=True)
            ids = {run["run_id"] for run in runs}
            summary = {"provenance": provenance("new", first, count, [run["seed"] for run in runs])}
            (directory / "summary.json").write_text(json.dumps(summary))
            (directory / "runs.jsonl").write_text("".join(json.dumps(run) + "\n" for run in runs))
            fights = [row for row in rows[1] if row["run_id"] in ids] if fights is None else fights
            decisions = [row for row in rows[2] if row["run"] in ids] if decisions is None else decisions
            (directory / "fights.jsonl").write_text("".join(json.dumps(row) + "\n" for row in fights))
            (directory / "policy_decisions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in decisions))
            return directory

        first = chunk("a0", 0, 2, rows[0][:2])
        # A repeated index with a different seed (each chunk self-consistent).
        twin = dict(rows[0][1], seed=9_999, run_id="run-xyz")
        repeated = chunk("a1", 1, 2, [twin, rows[0][2]],
                         fights=[dict(row, run_id="run-xyz", case_id=row["case_id"].replace("run-001", "run-xyz"))
                                 for row in rows[1] if row["run"] == 1] + [r for r in rows[1] if r["run"] == 2],
                         decisions=[dict(row, run="run-xyz") for row in rows[2] if row["run"] == "run-001"]
                         + [r for r in rows[2] if r["run"] == "run-002"])
        with self.assertRaisesRegex(det.DeterminismError, "appears twice"):
            det.load_arm("new", [first, repeated])
        # A repeated run id under another index.
        renamed = chunk("a2", 2, 2, [dict(rows[0][2], run_id="run-001"), rows[0][3]],
                        fights=[], decisions=[])
        with self.assertRaisesRegex(det.DeterminismError, "appears twice"):
            det.load_arm("new", [first, renamed])
        # A fight row or policy row held by another chunk.
        foreign_fight = chunk("a3", 2, 2, rows[0][2:], fights=[r for r in rows[1] if r["run"] in (1, 2, 3)])
        with self.assertRaisesRegex(det.DeterminismError, "another chunk's run"):
            det.load_arm("new", [chunk("a4", 0, 2, rows[0][:2], fights=[r for r in rows[1] if r["run"] == 0]),
                                 foreign_fight])
        foreign_policy = chunk("a5", 2, 2, rows[0][2:],
                               decisions=[r for r in rows[2] if r["run"] in ("run-001", "run-002", "run-003")])
        with self.assertRaisesRegex(det.DeterminismError, "another chunk's run"):
            det.load_arm("new", [foreign_policy])
        # The same chunk named twice.
        with self.assertRaisesRegex(det.DeterminismError, "twice"):
            det.load_arm("new", [first, first])

    def test_policy_rows_are_one_per_recorded_decision(self):
        """Review fix 2, round 2: one scored row per decision in strictly increasing order, at most one virtual
        Emerald skip per live decision (just before its row), and every policy rule count the run row records."""
        def both(edit):
            old, new = arm_rows("old"), arm_rows("new")
            edit(old)
            edit(new)
            return {"old": old, "new": new}

        # The fixture's virtual row shares its live decision's number (2) and passes.
        self.assertEqual([(row["decision"], row.get("virtual", False)) for row in arm_rows("new")[2][:5]],
                         [(0, False), (2, True), (2, False), (3, False), (4, False)])
        self.assertEqual(self.compare()["verdict"], "PASS")

        # A virtual row whose live decision was mechanical has no scored partner; it passes when the run records
        # that mechanical decision (as Gym rounds record the Emerald skip before a mechanical proceed).
        def mechanical_partner(rows):
            for run in rows[0]:
                run.update(noncombat_decisions=5, mechanical=1)
                run["heuristic_rules"]["mechanical:proceed"] = 1
            for row in rows[2]:
                if row.get("virtual"):
                    row["decision"] = 1
        self.assertEqual(self.compare(**both(mechanical_partner))["verdict"], "PASS")

        def duplicate_replaces_missing(rows):  # scored [0, 2, 3, 3] where [0, 2, 3, 4] was recorded
            rows[2][4] = dict(rows[2][3])

        def omit_virtual(rows):  # heuristic_rules still records the Emerald skip
            del rows[2][1]

        def orphan_virtual(rows):  # no scored row at 1 and no mechanical decision for it
            rows[2][1]["decision"] = 1

        def duplicate_virtual(rows):
            rows[2].insert(1, dict(rows[2][1]))
            rows[0][0]["heuristic_rules"]["policy:emerald_reward"] = 2

        def virtual_after_live(rows):
            rows[2][1], rows[2][2] = rows[2][2], rows[2][1]

        def virtual_not_a_skip(rows):
            rows[2][1]["chosen"] = 1

        def miscounted_rule(rows):
            rows[0][0]["heuristic_rules"]["policy:card_reward"] = 3
            rows[0][0]["heuristic_rules"]["policy:neow"] = 1

        def unrecorded_rules(rows):
            del rows[0][0]["heuristic_rules"]

        for edit in (duplicate_replaces_missing, omit_virtual, orphan_virtual, duplicate_virtual, virtual_after_live,
                     virtual_not_a_skip, miscounted_rule, unrecorded_rules):
            # Identical defects in both arms are refused, never a PASS; so is the defect in one arm.
            with self.subTest(edit.__name__, arms="both"), self.assertRaisesRegex(det.DeterminismError, "policy"):
                self.compare(**both(edit))
            new = arm_rows("new")
            edit(new)
            with self.subTest(edit.__name__, arms="new"), self.assertRaisesRegex(det.DeterminismError, "policy"):
                self.compare(new=new)

    def test_production_schedule_is_the_full_panel(self):
        from scripts.neural import full_run_entry as full

        schedule = det.panel_schedule()
        self.assertEqual(list(schedule), list(range(256)))
        self.assertEqual(list(schedule.values()), full.panel_seeds("selection-256"))
        self.assertEqual(schedule[0], 2 ** 40 + 2 ** 34)

    def test_command_line(self):
        old_dirs = write_arm(self.root / "cli", "old", arm_rows("old"))
        new_dirs = write_arm(self.root / "cli", "new", arm_rows("new"))
        out = self.root / "determinism.json"
        argv = ["--old", *map(str, old_dirs), "--new", *map(str, new_dirs), "--out", str(out)]
        # The command line is fixed to the full 256-run panel: a four-run fixture fails the join.
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(det.main(argv), 1)
        self.assertIn("determinism FAIL", stdout.getvalue())
        written = json.loads(out.read_text())
        self.assertEqual((written["verdict"], written["join"]["scheduled"], len(written["join"]["missing_old"])),
                         ("FAIL", 256, 256))
        # There is no way to shrink the production schedule.
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            det.main([*argv[:-1], str(self.root / "other.json"), "--expect-runs", str(RUNS)])
        # With the fixture's schedule the comparison passes (the function, never the command line).
        self.assertEqual(det.run(old_dirs, new_dirs, schedule=SCHEDULE)["verdict"], "PASS")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(det.main(["--old", str(self.root / "absent"), "--new", *map(str, new_dirs),
                                       "--out", str(self.root / "bad.json")]), 2)
        self.assertFalse((self.root / "bad.json").exists())


if __name__ == "__main__":
    unittest.main()
