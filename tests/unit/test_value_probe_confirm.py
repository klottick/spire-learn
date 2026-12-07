"""The value-probe confirmation validator and rule P, on small synthetic launcher outputs (no Gym, no torch)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.neural import search_teacher_entry as entry
from scripts.neural import value_probe_confirm as vpc
from spire_learn.neural.run_evidence import create_exclusive_output
from spire_learn.neural.scenario_support import content_sha256

SEED = 2026120203
MAX_STEPS = 1024
# Small, so that a synthetic turn_cap censor (at least max_turn_actions steps) fits the fixture's 3-step fights.
MAX_TURN_ACTIONS = 3
LEARNER_HEAD = "c0ffee" * 6 + "abcd"
# Two documented root refusal classes (search_view.ROOT_REFUSAL_CLASSES).
REFUSED = "hidden intents are not modelled"
REFUSED_DISALLOWED = "a queued Havoc play holds a random target"
PARALLEL = 4
GYM_BUILD = {"revision": "6062571f" + "0" * 32, "dirty": False, "profile": "release"}
RECIPE_SHA = "5d" * 32
PANEL_SHA = "5f" * 32
# Manifest order is deliberately not sorted. (case id, room kind, run id, act, level)
CASES = [
    ("c2", "boss", "r2", 3, 2),
    ("c0", "boss", "r1", 1, 0),
    ("c5", "elite", "r2", 2, 1),
    ("c3", "boss", "r3", 4, 4),
    ("c1", "boss", "r1", 2, 1),
    ("c7", "elite", "r4", 1, 4),
    ("c4", "elite", "r1", 1, 0),
    ("c6", "elite", "r4", 3, 2),
]
BOSSES = [cid for cid, kind, *_ in CASES if kind == "boss"]
ELITES = [cid for cid, kind, *_ in CASES if kind == "elite"]
ROLES = {"arm": ("value-s1-l050", "a1" * 32, "teachers-value.json"),
         "reference": ("onemove-10x-v2", "af" * 32, "teachers-probe.json")}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def read_json(path: Path):
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def research_seed(index: int, step: int) -> int:
    return ((SEED + index) * MAX_STEPS + step) % (1 << 64)


class Probe:
    """Both arms' outer launcher directories, the annotation file and the pins, all valid until mutated."""

    def __init__(self, root: Path, *, outcomes=None, steps=3, cpu=None, roots=None, absolute_output=False,
                 case_steps=None, censors=None):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.manifest = {"schema": "m", "split": "selection", "partition": "selection",
                         "cases": [{"case_id": cid, "environment_seed": 5000 + 7 * i, "entry": {"id": cid}}
                                   for i, (cid, *_) in enumerate(CASES)]}
        annotations = {cid: {"room_kind": kind, "run_id": run, "act": act, "level": level, "floor": 10}
                       for cid, kind, run, act, level in CASES}
        manifest_sha = content_sha256(self.manifest)
        self.annotations_path = root / "boss-panel.json"
        write_json(self.annotations_path, {"annotations": annotations, "manifest": self.manifest,
                                           "manifest_sha256": manifest_sha, "panel_sha256": PANEL_SHA})
        self.expect = {
            "annotations_file_sha256": hashlib.sha256(self.annotations_path.read_bytes()).hexdigest(),
            "annotations_sha256": hashlib.sha256(
                json.dumps(annotations, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "panel_sha256": PANEL_SHA, "manifest_sha256": manifest_sha, "gym_build": dict(GYM_BUILD),
            "recipe_sha256": RECIPE_SHA, "seed": SEED, "max_steps": MAX_STEPS,
            "max_turn_actions": MAX_TURN_ACTIONS, "parallel": PARALLEL, "learner_head": LEARNER_HEAD,
        }
        outcomes = outcomes or {}
        cpu = cpu or {}
        roots = roots or {}
        case_steps = case_steps or {}
        censors = censors or {}
        self.outer = {}
        for role, (teacher, config_sha, teachers) in ROLES.items():
            outer = root / "runs" / f"confirm-{role}"
            outer.mkdir(parents=True)
            output = str(outer.resolve() / "eval") if absolute_output else f"artifacts/runs/confirm-{role}/eval"
            argv = ["--recipe", "configs/neural/baalorlord-standard-gym-1.2.4/recipe.json", "--panel", "boss",
                    "--teacher", teacher, "--teachers", f"configs/neural/search-teacher-gym-1.2.4/{teachers}",
                    "--seed", str(SEED), "--allow-uncalibrated", "--parallel", str(PARALLEL),
                    "--max-steps", str(MAX_STEPS), "--max-turn-actions", str(MAX_TURN_ACTIONS),
                    "--exclusive-output", "--output", output]
            self.expect[role] = {"teacher": teacher, "config_sha256": config_sha, "argv": argv}
            inner = outer / "eval"
            create_exclusive_output(inner, entry="scripts/neural/search_teacher_entry.py", argv=argv)
            fights, decisions = [], []
            for index, (cid, kind, *_rest) in enumerate(CASES):
                outcome = outcomes.get((role, cid), "victory")
                count = case_steps.get((role, cid), steps)
                reason = censors.get((role, cid), "turn_cap" if outcome == "censored" else None)
                fights.append({"case_id": cid, "outcome": outcome, "censor_reason": reason, "steps": count,
                               "cpu_seconds": 1.0})
                for step in range(count):
                    root_kind = roots.get((role, cid, step), "searched" if step else "single_legal")
                    seconds = cpu.get((role, kind), 0.5) if root_kind == "searched" else None
                    decisions.append({"case_id": cid, "step": step, "root": root_kind, "cpu_seconds": seconds,
                                      "research_seed": research_seed(index, step), "branch_refusals": 0})
            write_jsonl(inner / "fights.jsonl", fights)
            write_jsonl(inner / "decisions.jsonl", decisions)
            write_json(inner / "summary.json", {
                "schema": "spire-learn-search-teacher-entry-v1", "cases": len(CASES),
                "wins": sum(row["outcome"] == "victory" for row in fights),
                "cpu_seconds_per_searched_decision": 0.5,
                "provenance": {
                    "gym_revision": GYM_BUILD["revision"], "gym_build": dict(GYM_BUILD),
                    "recipe_sha256": RECIPE_SHA, "panel": "boss", "split": "selection",
                    "panel_sha256": PANEL_SHA, "manifest_sha256": manifest_sha,
                    "case_manifest_sha256": content_sha256(self.manifest["cases"]),
                    "teacher": teacher, "config_sha256": config_sha, "seed": SEED,
                    "environment_seeds": [case["environment_seed"] for case in self.manifest["cases"]],
                    "research_seed_rule": "((seed + case_index) * max_steps + step) modulo 2**64",
                    "parallel": PARALLEL, "max_steps": MAX_STEPS, "max_turn_actions": MAX_TURN_ACTIONS,
                },
            })
            write_json(outer / "manifest-final.json", {"exit_status": 0, "timed_out": False,
                                                       "learner_changed": False,
                                                       "learner": {"head": LEARNER_HEAD, "dirty": []}})
            write_json(root / "runs" / f"confirm-{role}.exit.json", {"exit_status": 0})
            self.outer[role] = outer

    def inner(self, role: str) -> Path:
        return self.outer[role] / "eval"

    def edit_json(self, path: Path, change) -> None:
        value = read_json(path)
        change(value)
        write_json(path, value)

    def edit_rows(self, role: str, name: str, change) -> None:
        path = self.inner(role) / name
        rows = read_jsonl(path)
        rows = change(rows) or rows
        write_jsonl(path, rows)

    def edit_summary(self, role: str, change) -> None:
        self.edit_json(self.inner(role) / "summary.json", change)

    def confirm(self, **over) -> dict:
        expect = {**self.expect, **over}
        return vpc.confirm(self.outer["arm"], self.outer["reference"], self.annotations_path, expect)


class ProbeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def probe(self, **kwargs) -> Probe:
        return Probe(self.tmp, **kwargs)

    def assertInvalid(self, probe: Probe, pattern: str, **over) -> None:
        with self.assertRaisesRegex(vpc.ConfirmationInvalid, pattern):
            probe.confirm(**over)


class ValidPairTest(ProbeTestCase):
    def test_valid_pair_scores_rule_p(self) -> None:
        # The arm loses c0 (a boss the reference wins); the reference loses c3 and an elite.
        probe = self.probe(outcomes={("arm", "c0"): "death", ("reference", "c3"): "censored",
                                     ("reference", "c5"): "escaped"})
        report = probe.confirm()
        rule = report["rule_p"]
        self.assertEqual(rule["cases"], 4)
        self.assertEqual(rule["clusters"], 3)
        self.assertEqual(rule["estimate"], 0.0)  # (-1 + 1) / 4
        self.assertEqual(rule["interval"], list(vpc.cluster_bootstrap_ci(
            [0, -1, 1, 0], ["r2", "r1", "r3", "r1"], resamples=10_000, seed=2026120301)[1:]))
        self.assertEqual(rule["bootstrap"], {"seed": 2026120301, "resamples": 10_000, "cluster": "run_id"})
        self.assertEqual(rule["margin"], -0.05)
        self.assertEqual(rule["cost"]["arm"]["searched_decisions"], 8)  # 4 bosses, steps 1 and 2
        self.assertTrue(rule["cost"]["holds"])
        self.assertEqual(rule["interval"], [-0.5, 1.0])
        self.assertEqual(report["verdict"], "INCONCLUSIVE")  # the cost holds and [-50, 100] points contains -5
        # The reported summary hash is of the summary bytes that were validated.
        self.assertEqual(report["arms"]["arm"]["summary_sha256"],
                         hashlib.sha256((probe.inner("arm") / "summary.json").read_bytes()).hexdigest())
        descriptive = report["descriptive"]
        self.assertEqual(descriptive["boss_mcnemar"], {"arm_only": 1, "reference_only": 1, "p_value": 1.0})
        self.assertEqual(descriptive["elite"]["cases"], 4)
        self.assertEqual(descriptive["elite"]["estimate"], 0.25)
        self.assertEqual(descriptive["all"]["cases"], 8)
        self.assertEqual(descriptive["outcomes"]["reference"]["boss"], {"censored": 1, "victory": 3})
        self.assertEqual(descriptive["outcomes"]["reference"]["elite"], {"escaped": 1, "victory": 3})
        self.assertEqual(descriptive["by_act"]["boss"]["1"], {"cases": 1, "arm_wins": 0, "reference_wins": 1})
        self.assertEqual(descriptive["by_level"]["all"]["4"], {"cases": 2, "arm_wins": 2, "reference_wins": 1})
        self.assertEqual(report["arms"]["arm"]["teacher"], "value-s1-l050")
        self.assertEqual(report["arms"]["reference"]["config_sha256"], "af" * 32)

    def test_main_writes_report_and_refuses_existing_out(self) -> None:
        probe = self.probe()
        expect = self.tmp / "expect.json"
        write_json(expect, probe.expect)
        out = self.tmp / "report.json"
        argv = ["--arm", str(probe.outer["arm"]), "--reference", str(probe.outer["reference"]),
                "--annotations", str(probe.annotations_path), "--expect", str(expect), "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(vpc.main(argv), 0)
        self.assertEqual(read_json(out)["verdict"], "GO")  # identical arms: [0, 0]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(vpc.main(argv), vpc.EXIT_INPUT)

    def test_main_writes_no_verdict_when_invalid(self) -> None:
        probe = self.probe()
        (probe.inner("arm") / "summary.json").unlink()
        expect = self.tmp / "expect.json"
        write_json(expect, probe.expect)
        out = self.tmp / "report.json"
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = vpc.main(["--arm", str(probe.outer["arm"]), "--reference", str(probe.outer["reference"]),
                             "--annotations", str(probe.annotations_path), "--expect", str(expect),
                             "--out", str(out)])
        self.assertEqual(code, vpc.EXIT_INVALID)
        self.assertFalse(out.exists())
        self.assertIn("INVALID", stderr.getvalue())

    def test_expect_shape_is_strict(self) -> None:
        # A malformed --expect is the controller's input error, not invalid evidence.
        probe = self.probe()
        with self.assertRaisesRegex(vpc.ConfirmationInputError, "pins"):
            vpc.confirm(probe.outer["arm"], probe.outer["reference"], probe.annotations_path,
                        {k: v for k, v in probe.expect.items() if k != "seed"})
        for over in ({"extra": 1}, {"arm": {"teacher": "x", "config_sha256": "y"}}, {"seed": "1"},
                     {"reference": {**probe.expect["reference"],
                                    "argv": probe.expect["reference"]["argv"] + ["--output", "x/y"]}}):
            with self.subTest(over=sorted(over)):
                with self.assertRaisesRegex(vpc.ConfirmationInputError, "pins"):
                    probe.confirm(**over)
        expect = self.tmp / "expect.json"
        write_json(expect, {**probe.expect, "extra": 1})
        out = self.tmp / "report.json"
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = vpc.main(["--arm", str(probe.outer["arm"]), "--reference", str(probe.outer["reference"]),
                             "--annotations", str(probe.annotations_path), "--expect", str(expect),
                             "--out", str(out)])
        self.assertEqual(code, vpc.EXIT_INPUT)
        self.assertNotIn("INVALID", stderr.getvalue())
        self.assertFalse(out.exists())
        # A duplicate key in the pins file is an input error too.
        expect.write_text(json.dumps(probe.expect)[:-1] + ', "seed": 1}')
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(vpc.main(["--arm", str(probe.outer["arm"]), "--reference",
                                       str(probe.outer["reference"]), "--annotations", str(probe.annotations_path),
                                       "--expect", str(expect), "--out", str(out)]), vpc.EXIT_INPUT)

    def test_out_without_parent_is_an_input_error(self) -> None:
        probe = self.probe()
        expect = self.tmp / "expect.json"
        write_json(expect, probe.expect)
        out = self.tmp / "missing" / "report.json"
        with contextlib.redirect_stderr(io.StringIO()):
            code = vpc.main(["--arm", str(probe.outer["arm"]), "--reference", str(probe.outer["reference"]),
                             "--annotations", str(probe.annotations_path), "--expect", str(expect),
                             "--out", str(out)])
        self.assertEqual(code, vpc.EXIT_INPUT)
        self.assertFalse(out.parent.exists())

    def test_out_created_concurrently_is_an_input_error(self) -> None:
        # The exists() check passes, then another writer creates --out before the exclusive open.
        probe = self.probe()
        expect = self.tmp / "expect.json"
        write_json(expect, probe.expect)
        out = self.tmp / "report.json"
        confirm = vpc.confirm

        def racing(*args, **kwargs):
            report = confirm(*args, **kwargs)
            out.write_text("other\n")
            return report
        stderr = io.StringIO()
        with mock.patch.object(vpc, "confirm", racing), contextlib.redirect_stderr(stderr):
            code = vpc.main(["--arm", str(probe.outer["arm"]), "--reference", str(probe.outer["reference"]),
                             "--annotations", str(probe.annotations_path), "--expect", str(expect),
                             "--out", str(out)])
        self.assertEqual(code, vpc.EXIT_INPUT)
        self.assertEqual(out.read_text(), "other\n")

    def test_each_input_is_read_once(self) -> None:
        # The annotation file and each summary are read once, so the bytes hashed are the bytes parsed.
        probe = self.probe()
        reads = []
        read_bytes, read_text = Path.read_bytes, Path.read_text

        def counting_bytes(path, *args, **kwargs):
            reads.append(Path(path))
            return read_bytes(path, *args, **kwargs)

        def counting_text(path, *args, **kwargs):
            reads.append(Path(path))
            return read_text(path, *args, **kwargs)
        with mock.patch.object(Path, "read_bytes", counting_bytes), \
                mock.patch.object(Path, "read_text", counting_text):
            probe.confirm()
        for path in (probe.annotations_path, probe.inner("arm") / "summary.json",
                     probe.inner("reference") / "summary.json"):
            self.assertEqual(reads.count(path), 1, path)

    def test_absolute_output_binds_the_outer_directory(self) -> None:
        probe = self.probe(absolute_output=True)
        self.assertTrue(Path(probe.expect["arm"]["argv"][-1]).is_absolute())
        self.assertEqual(probe.confirm()["verdict"], "GO")
        # The same run moved under another parent, keeping its outer name (and its exit record beside it), fails.
        moved = self.tmp / "moved"
        moved.mkdir()
        probe.outer["arm"].rename(moved / "confirm-arm")
        (self.tmp / "runs" / "confirm-arm.exit.json").rename(moved / "confirm-arm.exit.json")
        probe.outer["arm"] = moved / "confirm-arm"
        self.assertInvalid(probe, "not inside the outer directory")


class SummaryAndRowsTest(ProbeTestCase):
    def test_partial_jsonl_without_summary_fails(self) -> None:
        probe = self.probe()
        (probe.inner("reference") / "summary.json").unlink()
        self.assertTrue((probe.inner("reference") / "fights.jsonl").exists())
        self.assertInvalid(probe, "no completion summary")

    def test_missing_fight_row_fails(self) -> None:
        probe = self.probe()
        probe.edit_rows("arm", "fights.jsonl", lambda rows: rows[:-1])
        self.assertInvalid(probe, "exactly one fight row per annotated case id")

    def test_duplicate_fight_row_fails(self) -> None:
        probe = self.probe()
        probe.edit_rows("arm", "fights.jsonl", lambda rows: rows + rows[:1])
        self.assertInvalid(probe, "exactly one fight row per annotated case id")

    def test_unannotated_case_id_fails(self) -> None:
        probe = self.probe()

        def rename(rows):
            rows[0]["case_id"] = "zz"
        probe.edit_rows("reference", "fights.jsonl", rename)
        self.assertInvalid(probe, "outside the annotation map")

    def test_case_order_fails(self) -> None:
        probe = self.probe()
        probe.edit_rows("arm", "fights.jsonl", lambda rows: [rows[1], rows[0], *rows[2:]])
        self.assertInvalid(probe, "differs from the manifest")

    def test_environment_seed_fails(self) -> None:
        probe = self.probe()
        probe.edit_summary("arm", lambda s: s["provenance"]["environment_seeds"].__setitem__(3, 1))
        self.assertInvalid(probe, "differs from the manifest")

    def test_case_manifest_sha_fails(self) -> None:
        probe = self.probe()
        probe.edit_summary("arm", lambda s: s["provenance"].__setitem__("case_manifest_sha256", "0" * 64))
        self.assertInvalid(probe, "differs from the manifest")

    def test_research_seed_fails(self) -> None:
        probe = self.probe()

        def shift(rows):
            rows[4]["research_seed"] += 1
        probe.edit_rows("arm", "decisions.jsonl", shift)
        self.assertInvalid(probe, "research seed")

    def test_research_seed_rule_fails(self) -> None:
        probe = self.probe()
        probe.edit_summary("arm", lambda s: s["provenance"].__setitem__("research_seed_rule", "other"))
        self.assertInvalid(probe, "research seed")

    def test_seed_derivation_matches_the_entry(self) -> None:
        # The validator's derivation is an independent, stdlib-only oracle; it must agree with the entry's own
        # case_research_seed / decision_research_seed and RESEARCH_SEED_RULE, including near 2**64 wraparound.
        self.assertEqual(vpc.RESEARCH_SEED_RULE, entry.RESEARCH_SEED_RULE)
        top = (1 << 64) - 1
        for seed, index, step, max_steps in [
            (SEED, 0, 0, 1024), (SEED, 255, 1023, 1024), (0, 0, 0, 1), (1, 7, 3, 500),
            (top, 0, 0, 1024), (top, 1, 0, 1024), (top, 255, 17, 1024), (top - 3, 5, 1023, 1024),
            ((1 << 64) // 1024, 0, 5, 1024), ((1 << 64) // 1024 - 1, 3, 1023, 1024), (2**63, 2**63, 1, 2),
            (top, top, top, top),
        ]:
            with self.subTest(seed=seed, index=index, step=step, max_steps=max_steps):
                expected = entry.decision_research_seed(entry.case_research_seed(seed, index), step, max_steps)
                self.assertEqual(vpc.decision_research_seed(seed, index, max_steps, step), expected)
                self.assertTrue(0 <= expected < 1 << 64)

    def test_duplicated_step_fails(self) -> None:
        probe = self.probe(steps=7)

        def duplicate(rows):
            for row in rows:
                if row["case_id"] == "c5" and row["step"] == 5:
                    row["step"] = 4
                    row["research_seed"] = research_seed(2, 4)  # c5 is manifest index 2: a valid seed for step 4
        probe.edit_rows("reference", "decisions.jsonl", duplicate)
        rows = [r for r in read_jsonl(probe.inner("reference") / "decisions.jsonl") if r["case_id"] == "c5"]
        self.assertEqual(len(rows), 7)  # the count is unchanged
        self.assertInvalid(probe, r"steps are not exactly 0 \.\.\. steps-1")

    def test_missing_or_extra_step_fails(self) -> None:
        probe = self.probe()
        probe.edit_rows("arm", "decisions.jsonl", lambda rows: [r for r in rows if r["case_id"] != "c1"
                                                                 or r["step"] != 2])
        self.assertInvalid(probe, r"steps are not exactly 0 \.\.\. steps-1")
        probe = Probe(self.tmp / "b")  # a decision row for a case with no fight row
        probe.edit_rows("arm", "decisions.jsonl", lambda rows: rows + [{**rows[0], "case_id": "zz"}])
        self.assertInvalid(probe, "decision row")

    def test_searched_cpu_invalid_fails(self) -> None:
        for label, value in (("missing", ...), ("null", None), ("nan", float("nan")), ("inf", float("inf")),
                             ("negative", -0.1), ("text", "1.0"), ("bool", True)):
            with self.subTest(label):
                probe = Probe(self.tmp / label)

                def corrupt(rows):
                    row = next(r for r in rows if r["root"] == "searched" and r["case_id"] == "c6")
                    if value is ...:
                        del row["cpu_seconds"]
                    else:
                        row["cpu_seconds"] = value
                probe.edit_rows("arm", "decisions.jsonl", corrupt)
                self.assertInvalid(probe, "cpu_seconds|non-finite")

    def test_no_searched_boss_rows_fails(self) -> None:
        roots = {("reference", cid, step): "single_legal" for cid in BOSSES for step in range(3)}
        probe = self.probe(roots=roots)
        self.assertInvalid(probe, "no searched boss")

    def test_duplicate_json_key_fails(self) -> None:
        probe = self.probe()
        path = probe.inner("arm") / "fights.jsonl"
        lines = path.read_text().splitlines()
        lines[0] = lines[0][:-1] + ', "outcome": "death"}'  # a second outcome key: never scored on the last one
        path.write_text("\n".join(lines) + "\n")
        self.assertInvalid(probe, "duplicate JSON key 'outcome'")
        probe = Probe(self.tmp / "summary")
        path = probe.inner("reference") / "summary.json"
        path.write_text(path.read_text().rstrip()[:-1] + ', "schema": "x"}\n')
        self.assertInvalid(probe, "duplicate JSON key 'schema'")
        probe = Probe(self.tmp / "annotations")
        text = probe.annotations_path.read_text().rstrip()[:-1] + ', "panel_sha256": "x"}\n'
        probe.annotations_path.write_text(text)
        self.assertInvalid(probe, "duplicate JSON key 'panel_sha256'",
                           annotations_file_sha256=hashlib.sha256(text.encode()).hexdigest())

    def test_decision_roots_are_the_entry_classes(self) -> None:
        self.assertEqual(vpc.DECISION_ROOTS, {"searched", "single_legal"} | vpc.ROOT_REFUSAL_CLASSES
                         | {"branch_capacity", "branch_issued_combat_cards"})
        # Every documented root refusal class (with the explicit null cost) is accepted.
        roots = {("arm", "c0", 1): REFUSED, ("arm", "c4", 2): REFUSED_DISALLOWED}
        self.assertEqual(Probe(self.tmp / "valid", roots=roots).confirm()["rule_p"]["cost"]["arm"]
                         ["searched_decisions"], 7)

        def relabel(root, cpu=...):
            def change(rows):
                row = next(r for r in rows if r["case_id"] == "c1" and r["step"] == 2)
                row["root"] = root
                if cpu is not ...:
                    row["cpu_seconds"] = cpu
            return change
        cases = {
            # A searched row relabelled with its CPU intact would drop its cost from rule P.
            "relabelled-single-legal": (relabel("single_legal"), "explicit null"),
            "relabelled-refusal": (relabel(REFUSED), "explicit null"),
            "unknown-root": (relabel("fault", None), "not searched, single_legal, a documented root refusal class or a branch refusal"),
            "state-refusal": (relabel("state: the session is closed", None), "documented root refusal"),
        }
        for label, (change, pattern) in cases.items():
            with self.subTest(label):
                probe = Probe(self.tmp / label)
                probe.edit_rows("arm", "decisions.jsonl", change)
                self.assertInvalid(probe, pattern)
        with self.subTest("missing-null"):
            probe = Probe(self.tmp / "missing-null")

            def drop(rows):
                del next(r for r in rows if r["root"] == "single_legal")["cpu_seconds"]
            probe.edit_rows("reference", "decisions.jsonl", drop)
            self.assertInvalid(probe, "explicit null")

    def test_steps_over_the_cap_fail(self) -> None:
        # 1,025 decision rows, every seed correctly derived, against the pinned 1,024-step cap.
        probe = self.probe(case_steps={("arm", "c5"): MAX_STEPS + 1})
        rows = [r for r in read_jsonl(probe.inner("arm") / "decisions.jsonl") if r["case_id"] == "c5"]
        self.assertEqual([r["step"] for r in rows], list(range(MAX_STEPS + 1)))
        self.assertInvalid(probe, "over the max_steps cap")

    def test_censor_reason_and_steps_agree(self) -> None:
        # Valid: a step_cap censor at exactly max_steps steps and a turn_cap censor at max_turn_actions steps.
        probe = self.probe(outcomes={("arm", "c0"): "censored", ("reference", "c3"): "censored"},
                           censors={("arm", "c0"): "step_cap"}, case_steps={("arm", "c0"): MAX_STEPS})
        self.assertEqual(probe.confirm()["descriptive"]["outcomes"]["arm"]["boss"],
                         {"censored": 1, "victory": 3})
        cases = {
            "step-cap-short": (dict(outcomes={("arm", "c0"): "censored"}, censors={("arm", "c0"): "step_cap"}),
                               "not the max_steps cap"),
            "turn-cap-short": (dict(outcomes={("arm", "c0"): "censored"}, case_steps={("arm", "c0"): 2}),
                               "under the max_turn_actions cap"),
            "censored-without-reason": (dict(outcomes={("arm", "c0"): "censored"}, censors={("arm", "c0"): None}),
                                        "disagree"),
            "victory-with-reason": (dict(censors={("arm", "c0"): "turn_cap"}), "disagree"),
            "unknown-reason": (dict(outcomes={("arm", "c0"): "censored"}, censors={("arm", "c0"): "wall_cap"}),
                               "censor reason 'wall_cap'"),
        }
        for label, (kwargs, pattern) in cases.items():
            with self.subTest(label):
                self.assertInvalid(Probe(self.tmp / label, **kwargs), pattern)

    def test_invalid_outcome_fails(self) -> None:
        probe = self.probe()

        def fault(rows):
            rows[2]["outcome"] = "fault"
        probe.edit_rows("arm", "fights.jsonl", fault)
        self.assertInvalid(probe, "outcome")


class PinsTest(ProbeTestCase):
    def test_annotation_digest_pin_fails(self) -> None:
        probe = self.probe()
        self.assertInvalid(probe, "annotation digest", annotations_sha256="0" * 64)
        # Edited annotations under a refreshed file pin: the canonical digest still catches them.
        probe.edit_json(probe.annotations_path, lambda d: d["annotations"]["c0"].__setitem__("room_kind", "elite"))
        file_sha = hashlib.sha256(probe.annotations_path.read_bytes()).hexdigest()
        self.assertInvalid(probe, "annotation digest", annotations_file_sha256=file_sha)

    def test_annotation_file_pin_fails(self) -> None:
        self.assertInvalid(self.probe(), "annotation file", annotations_file_sha256="0" * 64)

    def test_panel_sha_pin_fails(self) -> None:
        probe = self.probe()
        self.assertInvalid(probe, "panel_sha256", panel_sha256="0" * 64)
        probe.edit_summary("reference", lambda s: s["provenance"].__setitem__("panel_sha256", "0" * 64))
        self.assertInvalid(probe, "panel_sha256")

    def test_manifest_sha_pin_fails(self) -> None:
        probe = self.probe()
        self.assertInvalid(probe, "manifest_sha256", manifest_sha256="0" * 64)
        probe.edit_summary("arm", lambda s: s["provenance"].__setitem__("manifest_sha256", "0" * 64))
        self.assertInvalid(probe, "manifest_sha256")

    def test_tampered_manifest_fails(self) -> None:
        probe = self.probe()

        def swap(d):
            cases = d["manifest"]["cases"]
            cases[0], cases[1] = cases[1], cases[0]
        probe.edit_json(probe.annotations_path, swap)
        file_sha = hashlib.sha256(probe.annotations_path.read_bytes()).hexdigest()
        self.assertInvalid(probe, "manifest_sha256", annotations_file_sha256=file_sha)

    def test_provenance_pins_fail(self) -> None:
        changes = {
            "gym_build": ("gym_build", {**GYM_BUILD, "dirty": True}),
            "gym_revision": ("gym_revision", "other"),
            "recipe": ("recipe_sha256", "0" * 64),
            "config": ("config_sha256", "0" * 64),
            "teacher": ("teacher", "onemove-32x-v2"),
            "seed": ("seed", SEED + 1),
            "max_steps": ("max_steps", 512),
            "max_turn_actions": ("max_turn_actions", 100),
            "parallel": ("parallel", PARALLEL + 1),
            "panel": ("panel", "selection"),
        }
        for label, (key, value) in changes.items():
            with self.subTest(label):
                probe = Probe(self.tmp / label)
                probe.edit_summary("arm", lambda s: s["provenance"].__setitem__(key, value))
                self.assertInvalid(probe, key)

    def test_expect_pin_mismatch_fails(self) -> None:
        probe = self.probe()
        self.assertInvalid(probe, "gym_build", gym_build={**GYM_BUILD, "revision": "x"})
        self.assertInvalid(probe, "recipe_sha256", recipe_sha256="0" * 64)
        self.assertInvalid(probe, "seed", seed=SEED + 1)
        self.assertInvalid(probe, "max_steps", max_steps=2048)
        self.assertInvalid(probe, "config_sha256", reference={**probe.expect["reference"], "config_sha256": "0"})


class LauncherTest(ProbeTestCase):
    def test_failed_launcher_fails(self) -> None:
        # A valid inner output under a non-zero manifest-final.json.
        probe = self.probe()
        probe.edit_json(probe.outer["arm"] / "manifest-final.json", lambda m: m.__setitem__("exit_status", 1))
        self.assertInvalid(probe, "manifest-final.json")
        # A zero manifest-final.json with a non-zero launcher exit (75: a failed post-manifest write).
        probe = Probe(self.tmp / "b")
        write_json(probe.outer["reference"].parent / "confirm-reference.exit.json", {"exit_status": 75})
        self.assertInvalid(probe, r"exit\.json")

    def test_launcher_manifest_conditions_fail(self) -> None:
        cases = {
            "missing-final": lambda p: (p.outer["arm"] / "manifest-final.json").unlink(),
            "timed-out": lambda p: p.edit_json(p.outer["arm"] / "manifest-final.json",
                                               lambda m: m.__setitem__("timed_out", True)),
            "learner-changed": lambda p: p.edit_json(p.outer["arm"] / "manifest-final.json",
                                                     lambda m: m.__setitem__("learner_changed", True)),
            "bool-status": lambda p: p.edit_json(p.outer["arm"] / "manifest-final.json",
                                                 lambda m: m.__setitem__("exit_status", False)),
            "post": lambda p: write_json(p.outer["arm"] / "manifest-post.json", {"exit_status": 130}),
            "missing-exit": lambda p: (p.outer["arm"].parent / "confirm-arm.exit.json").unlink(),
        }
        for label, mutate in cases.items():
            with self.subTest(label):
                probe = Probe(self.tmp / label)
                mutate(probe)
                self.assertInvalid(probe, r"manifest-final\.json|manifest-post\.json|exit\.json")

    def test_learner_state_is_clean_shared_and_pinned(self) -> None:
        def final(probe, role):
            return probe.outer[role] / "manifest-final.json"

        # Valid: both arms clean on the pinned head; the report records it.
        report = self.probe().confirm()
        self.assertEqual(report["learner"], {"head": LEARNER_HEAD, "dirty": []})
        self.assertEqual(report["arms"]["reference"]["learner_head"], LEARNER_HEAD)
        # A dirty arm (porcelain status lines) fails, even with learner_changed false.
        probe = Probe(self.tmp / "dirty")
        probe.edit_json(final(probe, "arm"), lambda m: m["learner"].__setitem__("dirty", [" M src/x.py"]))
        self.assertInvalid(probe, "dirty learner checkout")
        # An unrecorded dirty state (the launcher's git_state error form) fails too.
        probe = Probe(self.tmp / "unknown")
        probe.edit_json(final(probe, "reference"), lambda m: m.__setitem__(
            "learner", {"head": None, "dirty": None, "error": "git failed"}))
        self.assertInvalid(probe, "no learner head")
        probe = Probe(self.tmp / "missing")
        probe.edit_json(final(probe, "reference"), lambda m: m.pop("learner"))
        self.assertInvalid(probe, "no learner head")
        # Mixed heads fail.
        probe = Probe(self.tmp / "mixed")
        probe.edit_json(final(probe, "reference"), lambda m: m["learner"].__setitem__("head", "f" * 40))
        self.assertInvalid(probe, "different learner heads")
        # A shared head that is not the pinned one fails.
        probe = Probe(self.tmp / "pin")
        self.assertInvalid(probe, "learner_head pin", learner_head="f" * 40)
        with self.assertRaisesRegex(vpc.ConfirmationInputError, "learner_head"):
            probe.confirm(learner_head="")

    def test_launch_record_fails(self) -> None:
        probe = self.probe()
        (probe.inner("arm") / "launch.json").unlink()
        self.assertInvalid(probe, "launch.json")

        probe = Probe(self.tmp / "argv")
        argv = list(probe.expect["arm"]["argv"])
        argv[argv.index("--parallel") + 1] = "8"
        self.assertInvalid(probe, "argv", arm={**probe.expect["arm"], "argv": argv})

        probe = Probe(self.tmp / "flag")  # pins and record agree, but neither has --exclusive-output
        argv = [item for item in probe.expect["arm"]["argv"] if item != "--exclusive-output"]
        probe.edit_json(probe.inner("arm") / "launch.json", lambda r: r.__setitem__("argv", argv))
        self.assertInvalid(probe, "--exclusive-output", arm={**probe.expect["arm"], "argv": argv})

        probe = Probe(self.tmp / "inode")
        probe.edit_json(probe.inner("arm") / "launch.json", lambda r: r.__setitem__("inode", r["inode"] + 1))
        self.assertInvalid(probe, "inode")

        probe = Probe(self.tmp / "entry")
        probe.edit_json(probe.inner("arm") / "launch.json", lambda r: r.__setitem__("entry", "other.py"))
        self.assertInvalid(probe, "entry")

        probe = Probe(self.tmp / "predates")
        start = read_json(probe.inner("reference") / "launch.json")["start_time_ns"]
        os.utime(probe.inner("reference") / "summary.json", ns=(start - 10**9, start - 10**9))
        self.assertInvalid(probe, "predates")

    def test_output_outside_outer_fails(self) -> None:
        probe = self.probe()
        argv = list(probe.expect["arm"]["argv"])
        argv[argv.index("--output") + 1] = "artifacts/elsewhere/eval"
        probe.edit_json(probe.inner("arm") / "launch.json", lambda r: r.__setitem__("argv", argv))
        self.assertInvalid(probe, "--output", arm={**probe.expect["arm"], "argv": argv})


class RulePTest(ProbeTestCase):
    def test_rule_p_table(self) -> None:
        p = 0.01  # one point
        table = [
            ((-4 * p, -1 * p), True, "GO"),
            ((-9 * p, -6 * p), True, "NO-GO"),
            ((-7 * p, 1 * p), True, "INCONCLUSIVE"),
            ((-4 * p, -1 * p), False, "NO-GO"),  # a failing cost is NO-GO
            ((-7 * p, 1 * p), False, "NO-GO"),
            # At the bounds -5 and 0: the lower bound must be strictly above -5 for GO, and the upper bound strictly
            # below -5 for NO-GO; an interval touching -5 is INCONCLUSIVE.
            ((-0.05, 0.0), True, "INCONCLUSIVE"),
            ((-0.1, -0.05), True, "INCONCLUSIVE"),
            ((-0.049, 0.0), True, "GO"),
            ((0.0, 0.0), True, "GO"),
            ((0.0, 0.03), True, "GO"),
            ((-0.1, -0.051), True, "NO-GO"),
            ((0.0, 0.0), False, "NO-GO"),
        ]
        for (low, high), cost, verdict in table:
            with self.subTest(low=low, high=high, cost=cost):
                self.assertEqual(vpc.rule_p(low, high, cost_holds=cost), verdict)
        # -5 points is 8 of 160 boss cases, exactly at the margin.
        self.assertEqual(-8 / 160, vpc.MARGIN)
        with self.assertRaises(ValueError):
            vpc.rule_p(0.1, 0.0, cost_holds=True)

    def test_rule_p_uses_boss_cases_only(self) -> None:
        # The arm loses every elite and wins every boss; the reference the reverse on elites only.
        outcomes = {("arm", cid): "death" for cid in ELITES}
        probe = self.probe(outcomes=outcomes, cpu={("arm", "elite"): 50.0, ("arm", "boss"): 0.5,
                                                   ("reference", "elite"): 0.1, ("reference", "boss"): 0.5})
        report = probe.confirm()
        self.assertEqual(report["rule_p"]["cases"], len(BOSSES))
        self.assertEqual(report["rule_p"]["estimate"], 0.0)
        self.assertEqual(report["rule_p"]["interval"], [0.0, 0.0])
        self.assertTrue(report["rule_p"]["cost"]["holds"])
        self.assertEqual(report["verdict"], "GO")
        self.assertEqual(report["descriptive"]["elite"]["estimate"], -1.0)
        self.assertEqual(report["descriptive"]["all"]["estimate"], -0.5)
        costs = report["descriptive"]["costs"]
        self.assertGreater(costs["arm"]["all"]["cpu_seconds_per_searched_decision"],
                           costs["reference"]["all"]["cpu_seconds_per_searched_decision"])

    def test_rule_p_cost_is_boss_cohort(self) -> None:
        # 4 boss and 4 elite cases of 25 searched decisions: 100 boss and 100 elite decisions per arm.
        probe = self.probe(steps=25, roots={(role, cid, 0): "searched" for role in ROLES for cid, *_ in CASES},
                           cpu={("arm", "boss"): 1.10, ("arm", "elite"): 0.20,
                                ("reference", "boss"): 1.00, ("reference", "elite"): 0.80})
        report = probe.confirm()
        cost = report["rule_p"]["cost"]
        self.assertEqual(cost["arm"]["searched_decisions"], 100)
        self.assertEqual(cost["reference"]["searched_decisions"], 100)
        self.assertAlmostEqual(cost["arm"]["cpu_seconds_per_searched_decision"], 1.10)
        self.assertAlmostEqual(cost["reference"]["cpu_seconds_per_searched_decision"], 1.00)
        self.assertFalse(cost["holds"])
        pooled = report["descriptive"]["costs"]
        self.assertEqual(pooled["arm"]["all"]["searched_decisions"], 200)
        self.assertAlmostEqual(pooled["arm"]["all"]["cpu_seconds_per_searched_decision"], 0.65)
        self.assertAlmostEqual(pooled["reference"]["all"]["cpu_seconds_per_searched_decision"], 0.90)
        self.assertEqual(report["rule_p"]["interval"], [0.0, 0.0])  # quality alone would be GO
        self.assertEqual(report["verdict"], "NO-GO")

    def test_cost_from_decision_rows(self) -> None:
        # Single-legal (null cost) and root-refused (null cost) boss rows are accepted and excluded from the cost.
        roots = {("arm", "c0", 1): REFUSED, ("arm", "c2", 2): REFUSED_DISALLOWED}
        probe = self.probe(steps=4, roots=roots, cpu={("arm", "boss"): 0.4, ("reference", "boss"): 0.6})
        # Summary totals that disagree with the rows are ignored.
        probe.edit_summary("arm", lambda s: s.__setitem__("cpu_seconds_per_searched_decision", 99.0))
        probe.edit_summary("reference", lambda s: s.__setitem__("cpu_seconds_per_searched_decision", 0.0))
        report = probe.confirm()
        cost = report["rule_p"]["cost"]
        self.assertEqual(cost["arm"]["searched_decisions"], 4 * 3 - 2)
        self.assertAlmostEqual(cost["arm"]["search_cpu_seconds"], 0.4 * 10)
        self.assertAlmostEqual(cost["arm"]["cpu_seconds_per_searched_decision"], 0.4)
        self.assertEqual(cost["reference"]["searched_decisions"], 12)
        self.assertAlmostEqual(cost["reference"]["cpu_seconds_per_searched_decision"], 0.6)
        self.assertTrue(cost["holds"])
        self.assertEqual(report["verdict"], "GO")


if __name__ == "__main__":
    unittest.main()
