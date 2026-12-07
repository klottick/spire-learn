"""``repin_determinism``: identity checks, the complete join, and the Act 1 projections (stdlib only)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.neural import repin_determinism as det

RUNS = 4


def provenance(arm, first, count):
    old = arm == "old"
    return {"gym_revision": det.OLD_GYM if old else det.NEW_GYM, "rules_epoch": det.OLD_EPOCH if old else det.NEW_EPOCH,
            "stage2": {"policy_summary_sha256": det.OLD_POLICY if old else det.NEW_POLICY},
            "checkpoint": {"sha256": det.OLD_CHECKPOINT if old else det.NEW_CHECKPOINT},
            "student": {"training_summary_sha256": "2140e04d" if old else det.NEW_S1_SUMMARY},
            "seed": det.SEED, "learner": {"revision": "85ef1e8ba541" if old else "a" * 40, "dirty": False},
            "runs": [first, count]}


def run_row(index, *, died_act1=False):
    row = {field: 0 for field in det.RUN_FIELDS}
    row.update(index=index, seed=1_000 + index, run_id=f"run-{index:03d}", censored=False, censor_reason=None,
               terminal_reason="death", death={"act": 1 if died_act1 else 2, "floor": 9},
               act_reached=1 if died_act1 else 2, episode_return=0.5)
    return row


def fight_row(index, act, step):
    row = {field: 0 for field in det.FIGHT_FIELDS}
    row.update(run=index, run_id=f"run-{index:03d}", case_id=f"run-{index:03d}/fight-{step:03d}", act=act,
               outcome="victory", encounter="cultist", cpu_seconds=0.1 * step, wall_seconds=0.2, censor_reason=None)
    return row


def decision_row(index, decision, act, arm, *, record=True, virtual=False):
    row = {field: 0 for field in det.DECISION_FIELDS}
    row.update(run=f"run-{index:03d}", decision=decision, scores=[0.25, 0.75],
               policy_summary_sha256=det.OLD_POLICY if arm == "old" else det.NEW_POLICY)
    if record:
        row["record"] = {"act": act, "floor": decision, "boss": "hexaghost"}
    if virtual:
        row["virtual"] = True
    return row


def arm_rows(arm):
    """Run 0 died in Act 1; runs 1-3 reach Act 2. Each run: two Act 1 fights and one Act 2 fight; decisions with a
    virtual row (no record) in Act 1, then Act 2 rows."""
    runs, fights, decisions = [], [], []
    for index in range(RUNS):
        runs.append(run_row(index, died_act1=index == 0))
        fights += [fight_row(index, 1, 0), fight_row(index, 1, 1), fight_row(index, 2, 2)]
        decisions += [decision_row(index, 0, 1, arm), decision_row(index, 1, None, arm, record=False, virtual=True),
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
        summary = {"provenance": provenance(arm, chunk * per, per)}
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
        return det.run(old_dirs, new_dirs, expect_runs=RUNS)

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
        self.assertEqual([row["decision"] for row in det.act1_decisions(arm_rows("old")[2][:5])], [0, 1, 2])
        self.assertEqual(len(det.act1_decisions([decision_row(0, 0, None, "old", record=False)])), 1)

        # A dropped seed fails the join before anything else.
        new = arm_rows("new")
        new[0][3]["seed"] += 1
        report = self.compare(new=new)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["mismatches"][0]["what"], "join")
        self.assertEqual((report["join"]["only_old"], report["join"]["only_new"]), ([(3, 1003)], [(3, 1004)]))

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

        # An old censored run is excluded and listed; it is never compared.
        old, new = arm_rows("old"), arm_rows("new")
        old[0][2].update(censored=True, censor_reason="turn_cap")
        new[1][6]["outcome"] = "death"  # run 2's first fight differs, but run 2 is excluded
        report = self.compare(old=old, new=new)
        self.assertEqual((report["verdict"], report["compared"]), ("PASS", RUNS - 1))
        self.assertEqual(report["excluded_old"], [{"index": 2, "seed": 1002, "censor_reason": "turn_cap"}])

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
            det.run([self.root / "absent"], [self.root / "absent-too"], expect_runs=RUNS)

    def test_command_line(self):
        old_dirs = write_arm(self.root / "cli", "old", arm_rows("old"))
        new_dirs = write_arm(self.root / "cli", "new", arm_rows("new"))
        out = self.root / "determinism.json"
        argv = ["--old", *map(str, old_dirs), "--new", *map(str, new_dirs), "--out", str(out),
                "--expect-runs", str(RUNS)]
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(det.main(argv), 0)
        self.assertIn("determinism PASS", stdout.getvalue())
        self.assertEqual(json.loads(out.read_text())["verdict"], "PASS")
        # The default expects the 256-run selection panel: four runs fail the join.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(det.main(["--old", *map(str, old_dirs), "--new", *map(str, new_dirs),
                                       "--out", str(self.root / "short.json")]), 1)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(det.main(["--old", str(self.root / "absent"), "--new", *map(str, new_dirs),
                                       "--out", str(self.root / "bad.json")]), 2)
        self.assertFalse((self.root / "bad.json").exists())


if __name__ == "__main__":
    unittest.main()
