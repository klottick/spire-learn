"""Screen G5 (stage 3): a new student against S1 on the selection, boss and RS-256 panels."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.neural import distill_gates as dg

V128 = "6062571f6023f14ba64276776e4a65f5967a0189"
V125 = "731fca0e0341d80e7cf08a8be7a03be1fa32c3f1"
LEARNER = "a" * 40
RS_MANIFEST = "e" * 64
PANEL_CASES = 40
RS_CASES = 256


def checkpoint_dir(root: Path, name: str) -> tuple[Path, str]:
    """A checkpoint directory and its pinned SHA (the file-listing digest the full-run harness records)."""
    from scripts.neural.baseline_entry import checkpoint_sha256

    path = root / name / "checkpoint-best"
    path.mkdir(parents=True)
    (path / "model.safetensors").write_bytes(name.encode())
    (path / "metadata.json").write_text(json.dumps({"name": name}))
    return path, checkpoint_sha256(path)


def panel_file(panel: str, panel_sha: str | None = None) -> dict:
    """The panel file beside a student-eval summary: PANEL_CASES cases with their seeds."""
    from spire_learn.neural.scenario_support import content_sha256

    manifest = {"schema": "spire-learn-neural-cases-v1", "split": "selection", "partition": "selection",
                "cases": [{"case_id": f"{panel}-{i:03d}", "environment_seed": 1000 + i} for i in range(PANEL_CASES)]}
    return {"panel_sha256": panel_sha or dg.G5_PANEL_PINS[panel], "manifest": manifest,
            "manifest_sha256": content_sha256(manifest)}


def student_summary(panel: str, outcomes: dict[str, str], checkpoint: Path, *, training: str,
                    gym: str = V128, learner: str | None = LEARNER, dirty: bool | None = False,
                    panel_sha: str | None = None, manifest: str | None = None, **over) -> dict:
    panel_sha = panel_sha or (dg.G5_SELECTION_PANEL_SHA256 if panel == "selection" else dg.G5_BOSS_PANEL_SHA256)
    manifest = manifest or panel_file(panel)["manifest_sha256"]
    cases = {cid: {"outcome": o, "config_sha256": "c", "run_dir": "/r"} for cid, o in outcomes.items()}
    summary = {
        "schema": "spire-learn-student-eval-summary-v1", "panel": panel, "result": "complete",
        "inputs": {"plan_sha256": "plan", "recipe_sha256": "recipe", "template_sha256": "template"},
        "student": {"checkpoint": str(checkpoint), "training_summary_sha256": training, "chosen_step": 1,
                    "chosen_name": "checkpoint-best", "training_output": str(checkpoint.parent)},
        "checkpoints": [{"label": "final", "path": str(checkpoint), "chosen_step": 1,
                         "chosen_name": "checkpoint-best"}],
        "evaluations": {"final": {
            "status": "complete", "checkpoint": str(checkpoint), "cases": cases, "cases_evaluated": len(cases),
            # The producer's panel summary is "incomplete" whenever a case was censored (no fault).
            "summary": {"panel_sha256": panel_sha, "panel_manifest_sha256": manifest,
                        "status": "incomplete" if "incomplete" in outcomes.values() else "complete",
                        "failures": [], "total": {"scheduled": len(cases), "operational_failures": 0}}}},
        "provenance": {"learner": {"revision": learner, "dirty": dirty},
                       "gym": {"build": {"revision": gym, "dirty": False}}},
    }
    if panel == "boss":
        summary.update(panel_sha256=panel_sha, manifest_sha256=manifest)
    summary.update(over)
    return summary


def rs_summary(outcomes: list[str], checkpoint_sha: str, *, training: str, gym: str = V128,
               learner: str = LEARNER, dirty: bool = False, manifest: str = RS_MANIFEST, **over) -> dict:
    cases = {f"rs256/run-{i:03d}/fight-{i % 7:03d}": {"panel_index": i, "outcome": o}
             for i, o in enumerate(outcomes)}
    counts = {"cases": len(cases), **{w: outcomes.count(w) for w in ("win", "loss", "escaped", "incomplete")}}
    summary = {"schema": "spire-learn-recipe-eval-v1", "result": "complete", "panel": "RS-256",
               "manifest_sha256": manifest, "checkpoint_sha256": checkpoint_sha, "learner_revision": learner,
               "dirty": dirty, "gym_revision": gym, "counts": counts, "cases": cases,
               "provenance": {"student": {"training_summary_sha256": training}, "template_sha256": "template",
                              "learner": {"revision": learner, "dirty": dirty},
                              "gym_build": {"revision": gym, "dirty": False}}}
    summary.update(over)
    return summary


def panel_outcomes(higher: int, lower: int, n: int = PANEL_CASES, prefix: str = "p") -> tuple[dict, dict]:
    """Candidate and S1 outcome maps: ``higher`` candidate-only wins, ``lower`` S1-only wins, the rest both win."""
    a, b = {}, {}
    for i in range(n):
        cid = f"{prefix}-{i:03d}"
        a[cid], b[cid] = ("win", "loss") if i < higher else ("loss", "win") if i < higher + lower else ("win", "win")
    return a, b


class G5TestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        # The fixture panels stand in for the trusted pinned manifests (production pins the real ones).
        patch = mock.patch.dict(dg.G5_PANEL_MANIFESTS, {panel: panel_file(panel)["manifest_sha256"]
                                                        for panel in ("selection", "boss")})
        patch.start()
        self.addCleanup(patch.stop)
        rs_patch = mock.patch.object(dg, "G5_RS_MANIFEST", RS_MANIFEST)
        rs_patch.start()
        self.addCleanup(rs_patch.stop)
        self.cand_ckpt, self.cand_sha = checkpoint_dir(self.root, "cand")
        self.s1_ckpt, self.s1_sha = checkpoint_dir(self.root, "s1")
        self.count = 0

    def write(self, data: dict | str, panel: str = "rs") -> str:
        """The summary in a new directory; a student-eval summary gets its panel file beside it."""
        self.count += 1
        directory = self.root / f"summary-{self.count}"
        directory.mkdir()
        path = directory / "summary.json"
        path.write_text(data if isinstance(data, str) else json.dumps(data))
        if panel != "rs":
            (directory / dg.PANEL_FILES[panel]).write_text(json.dumps(panel_file(panel)))
        return str(path)

    def inputs(self, *, sel=(0, 0), boss=(0, 0), rs=(0, 0), cand: dict | None = None, s1: dict | None = None,
               cand_rs: dict | None = None, s1_rs: dict | None = None) -> dict[str, dict]:
        """Summary dicts for both sides; ``cand``/``s1`` override student-eval fields, ``*_rs`` RS fields."""
        out = {}
        for panel, (higher, lower) in (("selection", sel), ("boss", boss)):
            a, b = panel_outcomes(higher, lower, prefix=panel)
            out[panel] = (student_summary(panel, a, self.cand_ckpt, training="t-cand", **(cand or {})),
                          student_summary(panel, b, self.s1_ckpt, training="t-s1", **(s1 or {})))
        a, b = panel_outcomes(*rs, n=RS_CASES)
        out["rs"] = (rs_summary([a[k] for k in sorted(a)], self.cand_sha, training="t-cand", **(cand_rs or {})),
                     rs_summary([b[k] for k in sorted(b)], self.s1_sha, training="t-s1", **(s1_rs or {})))
        return out

    def run_g5(self, docs: dict, *, cand_sha: str | None = None, s1_sha: str | None = None,
               rs_manifest: str = RS_MANIFEST, out: str = "g5.json") -> tuple[int, str]:
        paths = {panel: [p if isinstance(p, str) and p.endswith(".json") else self.write(p, panel) for p in pair]
                 for panel, pair in docs.items()}
        argv = ["g5", "--candidate-checkpoint", cand_sha or self.cand_sha, "--s1-checkpoint", s1_sha or self.s1_sha,
                "--selection", *paths["selection"], "--boss", *paths["boss"], "--rs", *paths["rs"],
                "--rs-manifest", rs_manifest, "--out", str(self.root / out)]
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = dg.main(argv)
        return code, err.getvalue()

    def result(self, out: str = "g5.json") -> dict:
        return json.loads((self.root / out).read_text())


class G5PinsTest(unittest.TestCase):
    def test_production_pins_the_documented_panels(self) -> None:
        """Unpatched, G5 trusts exactly the documented selection and boss panels and their manifests."""
        self.assertEqual(dg.G5_PANEL_PINS, {
            "selection": "338fcbef860cb83fc35251c10825280e19f257a025752bdbec60e2e84088e47a",
            "boss": "5f9a0f41f77cb892c6913a105132846284e3fda8ae7276dcb50d7d0c231e4b7e"})
        self.assertEqual(dg.G5_PANEL_MANIFESTS, {
            "selection": "95727539babe276a115dd8ef03a735554bc2ef80e6c7fcd83d82558ab137298d",
            "boss": "124f202e9c1f134498be71c775ca268b71bdafe5eff131a4e0fdc905700bdf57"})
        self.assertEqual(dg.G5_RS_MANIFEST, "0d421a32f16d517da22e106e3ca1187fa195919ce85f954eb6956e672963ae30")
        self.assertEqual(dg.G5_CENSOR_STOP_MARGIN, dg.CENSOR_STOP_MARGIN)


class G5Test(G5TestCase):
    def test_g5_passes_on_tie(self) -> None:
        code, err = self.run_g5(self.inputs(sel=(3, 3), boss=(0, 0), rs=(5, 4)))
        self.assertEqual(code, 0, err)
        doc = self.result()
        self.assertEqual((doc["gate"], doc["verdict"]), ("G5", "PASS"))
        sel = doc["panels"]["selection"]
        self.assertEqual((sel["higher"], sel["lower"], sel["ties"], sel["n"]), (3, 3, PANEL_CASES - 6, PANEL_CASES))
        self.assertEqual(sel["p"], 1.0)
        self.assertEqual(sel["win_rate_diff"], 0.0)
        lo, hi = sel["win_rate_diff_ci95"]
        self.assertLessEqual(lo, 0.0)
        self.assertGreaterEqual(hi, 0.0)
        self.assertEqual(sel["panel_sha256"], dg.G5_SELECTION_PANEL_SHA256)
        self.assertEqual(doc["panels"]["boss"]["p"], 1.0)
        rs = doc["panels"]["rs256"]
        self.assertEqual((rs["higher"], rs["lower"], rs["n"]), (5, 4, RS_CASES))
        self.assertEqual(rs["manifest_sha256"], RS_MANIFEST)
        self.assertEqual(doc["provenance"]["candidate_checkpoint"], self.cand_sha)
        self.assertEqual(doc["provenance"]["s1_checkpoint"], self.s1_sha)
        self.assertEqual(doc["provenance"]["learner_revision"], LEARNER)
        self.assertEqual(doc["provenance"]["gym_revision"], V128)
        self.assertEqual(doc["censor_stop_margin"], dg.CENSOR_STOP_MARGIN)
        for result in doc["panels"].values():
            self.assertEqual((result["censored_difference"], result["censor_stop"]), (0, False))
            self.assertEqual(result["censoring"]["candidate"], {"censored": 0, "escaped": 0})
        self.assertEqual(doc["provenance"]["evaluation"]["selection"]["plan_sha256"], "plan")
        # A significant gain is not a loss: still PASS.
        code, _ = self.run_g5(self.inputs(sel=(12, 0)), out="gain.json")
        self.assertEqual(code, 0)
        self.assertLess(self.result("gain.json")["panels"]["selection"]["p"], 0.05)

    def test_g5_fails_on_significant_loss(self) -> None:
        for panel, kwargs in (("selection", {"sel": (0, 12)}), ("boss", {"boss": (1, 12)}),
                              ("rs256", {"rs": (2, 20)})):
            with self.subTest(panel=panel):
                out = f"{panel}.json"
                code, err = self.run_g5(self.inputs(**kwargs), out=out)
                self.assertEqual(code, 5, err)
                doc = self.result(out)
                self.assertEqual(doc["verdict"], "FAIL")
                self.assertTrue(doc["panels"][panel]["significant_loss"])
                self.assertLess(doc["panels"][panel]["p"], 0.05)
                self.assertLess(doc["panels"][panel]["win_rate_diff_ci95"][1], 0.0)
                self.assertEqual([p for p, r in doc["panels"].items() if r["significant_loss"]], [panel])
        # A loss that is not significant passes.
        code, _ = self.run_g5(self.inputs(sel=(0, 3)), out="small.json")
        self.assertEqual(code, 0)

    def test_g5_drops_unsettled_cases_from_pairs(self) -> None:
        docs = self.inputs(sel=(2, 1))
        cand, s1 = docs["selection"]
        cases = cand["evaluations"]["final"]["cases"]
        cases["selection-039"]["outcome"] = "incomplete"
        cand["evaluations"]["final"]["summary"]["status"] = "incomplete"  # as the producer writes it
        s1["evaluations"]["final"]["cases"]["selection-038"]["outcome"] = "escaped"
        code, err = self.run_g5(docs)
        self.assertEqual(code, 0, err)
        sel = self.result()["panels"]["selection"]
        self.assertEqual((sel["n"], sel["dropped_cases"]), (PANEL_CASES - 2, 2))
        self.assertEqual(sel["censoring"], {"candidate": {"censored": 1, "escaped": 0},
                                            "s1": {"censored": 0, "escaped": 1}})
        self.assertEqual((sel["censored_difference"], sel["censor_stop"]), (1, False))

    def censor(self, docs, panel, side, count, start=0):
        """Mark ``count`` cases of one side censored (outcome incomplete), from case ``start``."""
        doc = docs[panel][side]
        cases = doc["cases"] if panel == "rs" else doc["evaluations"]["final"]["cases"]
        for cid in sorted(cases)[start:start + count]:
            cases[cid]["outcome"] = "incomplete"
        if panel != "rs":
            doc["evaluations"]["final"]["summary"]["status"] = "incomplete" if count else "complete"
        else:
            doc["counts"]["incomplete"] = count
        return docs

    def test_g5_censor_stop(self) -> None:
        """Exit 6 when a panel's censored sides differ by at least the run gates' margin, on either side."""
        margin = dg.CENSOR_STOP_MARGIN
        for label, panel, side in (("candidate censors more", "selection", 0), ("baseline censors more", "boss", 1),
                                   ("rs candidate censors more", "rs", 0)):
            with self.subTest(label):
                out = f"stop-{panel}-{side}.json"
                code, err = self.run_g5(self.censor(self.inputs(), panel, side, margin), out=out)
                self.assertEqual(code, 6, err)
                doc = self.result(out)
                self.assertEqual(doc["verdict"], "STOP")
                name = "rs256" if panel == "rs" else panel
                self.assertTrue(doc["panels"][name]["censor_stop"])
                self.assertEqual(abs(doc["panels"][name]["censored_difference"]), margin)
                self.assertEqual(doc["censor_stop_margin"], margin)
        # One fewer is not a STOP.
        code, err = self.run_g5(self.censor(self.inputs(), "selection", 0, margin - 1), out="below.json")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.result("below.json")["verdict"], "PASS")
        # STOP takes precedence over FAIL, as in run_gates.
        docs = self.censor(self.inputs(sel=(0, 12)), "boss", 0, margin)
        code, err = self.run_g5(docs, out="stop-over-fail.json")
        self.assertEqual(code, 6, err)
        doc = self.result("stop-over-fail.json")
        self.assertEqual(doc["verdict"], "STOP")
        self.assertTrue(doc["panels"]["selection"]["significant_loss"])

    def test_g5_refuses_panel_without_settled_pairs(self) -> None:
        """A panel with no settled pairs is invalid input (exit 2), never a zero-width interval; before STOP."""
        for label, sides in (("both sides censored", (0, 1)), ("candidate censored", (0,))):
            with self.subTest(label):
                docs = self.inputs()
                for side in sides:
                    self.censor(docs, "boss", side, PANEL_CASES)
                out = f"empty-{len(sides)}.json"
                code, err = self.run_g5(docs, out=out)
                self.assertEqual(code, 2, err)
                self.assertIn("no settled pairs", err)
                self.assertFalse((self.root / out).exists())

    def test_g5_requires_one_plan(self) -> None:
        docs = self.inputs()
        docs["boss"][1]["inputs"]["plan_sha256"] = "other-plan"
        code, err = self.run_g5(docs)
        self.assertEqual(code, 2, err)
        self.assertIn("plan", err)
        self.assertFalse((self.root / "g5.json").exists())

    def test_g5_rs_manifest_is_pinned(self) -> None:
        """--rs-manifest must be the pinned RS-256 manifest, even when both summaries agree with the flag."""
        other = "d" * 64
        docs = self.inputs(cand_rs={"manifest": other}, s1_rs={"manifest": other})
        code, err = self.run_g5(docs, rs_manifest=other)
        self.assertEqual(code, 2, err)
        self.assertIn("pinned RS-256 manifest", err)
        self.assertFalse((self.root / "g5.json").exists())

    def test_g5_refuses_bad_inputs(self) -> None:
        def swap(docs, panel, side, value):
            pair = list(docs[panel])
            pair[side] = value
            docs[panel] = tuple(pair)
            return docs

        def dropped(docs, panel, side, *, keep_scheduled=True):
            doc = docs[panel][side]
            if panel == "rs":
                del doc["cases"][sorted(doc["cases"])[5]]
                doc["counts"]["cases"] -= 1
            else:
                evaluation = doc["evaluations"]["final"]
                del evaluation["cases"][sorted(evaluation["cases"])[5]]
                evaluation["cases_evaluated"] -= 1
                if not keep_scheduled:
                    evaluation["summary"]["total"]["scheduled"] -= 1
            return docs

        def duplicated(docs, panel, side):
            doc = docs[panel][side]
            text = json.dumps(doc)
            key = "rs256/run-000/fight-000" if panel == "rs" else f"{panel}-000"
            entry = json.dumps((doc if panel == "rs" else doc["evaluations"]["final"])["cases"][key])
            marker = '"cases": {'
            at = text.index(marker) + len(marker)
            return swap(docs, panel, side, text[:at] + json.dumps(key) + ": " + entry + ", " + text[at:])

        def edit(panel, side, fn):
            def apply():
                docs = self.inputs()
                fn(docs[panel][side])
                return docs
            return apply

        swapped_panels = self.inputs()
        swapped_panels["selection"], swapped_panels["boss"] = swapped_panels["boss"], swapped_panels["selection"]
        same_wrong = self.inputs(cand={"panel_sha": "f" * 64}, s1={"panel_sha": "f" * 64})
        cases = {
            "identical but wrong panels": lambda: same_wrong,
            "selection and boss swapped": lambda: swapped_panels,
            "summary and panel file manifests differ": lambda: self.inputs(s1={"manifest": "other"}),
            "rs manifest not pinned": lambda: self.inputs(cand_rs={"manifest": "d" * 64}, s1_rs={"manifest": "d" * 64}),
            "missing case one side": lambda: dropped(self.inputs(), "selection", 0),
            "missing case both sides": lambda: dropped(dropped(self.inputs(), "boss", 0, keep_scheduled=False),
                                                       "boss", 1, keep_scheduled=False),
            "missing rs case": lambda: dropped(dropped(self.inputs(), "rs", 0), "rs", 1),
            "duplicate case": lambda: duplicated(self.inputs(), "selection", 1),
            "duplicate rs case": lambda: duplicated(self.inputs(), "rs", 0),
            "rs panel index mismatch": edit("rs", 1, lambda d: d["cases"]["rs256/run-003/fight-003"].update(
                panel_index=4)),
            "mixed builds": lambda: self.inputs(s1={"gym": V125}),
            "both on v1.2.5": lambda: self.inputs(cand={"gym": V125}, s1={"gym": V125},
                                                  cand_rs={"gym": V125}, s1_rs={"gym": V125}),
            "rs on another build": lambda: self.inputs(s1_rs={"gym": V125}),
            "faulted summary": edit("boss", 0, lambda d: d.update(result="incomplete",
                                                                   evaluation_fault={"type": "X", "message": "m"})),
            "fault field on complete": edit("selection", 1, lambda d: d.update(
                evaluation_fault={"type": "X", "message": "m"})),
            "evaluation not complete": edit("selection", 0, lambda d: d["evaluations"]["final"].update(
                status="operational_failure")),
            "failed case": edit("selection", 0, lambda d: d["evaluations"]["final"]["cases"]["selection-001"].update(
                outcome="failed")),
            "rs not complete": edit("rs", 1, lambda d: d.update(result="incomplete")),
            "other learner revision": lambda: self.inputs(s1={"learner": "b" * 40}),
            "rs other learner revision": lambda: self.inputs(cand_rs={"learner": "b" * 40}),
            "dirty learner": lambda: self.inputs(cand={"dirty": True}),
            "rs dirty learner": lambda: self.inputs(s1_rs={"dirty": True}),
            "no learner revision or runner manifest": lambda: self.inputs(cand={"learner": None, "dirty": None}),
            "dirty gym build": edit("boss", 1, lambda d: d["provenance"]["gym"]["build"].update(dirty=True)),
            "rs wrong checkpoint": lambda: self.inputs(cand_rs={"checkpoint_sha256": self.s1_sha}),
            "selection evaluates other checkpoint": edit("selection", 0, lambda d: d["evaluations"]["final"].update(
                checkpoint=str(self.s1_ckpt))),
            "student other training run": edit("rs", 1, lambda d: d["provenance"]["student"].update(
                training_summary_sha256="t-other")),
            "other recipe": edit("selection", 1, lambda d: d["inputs"].update(recipe_sha256="other")),
            "wrong schema": edit("boss", 0, lambda d: d.update(schema="spire-learn-baseline-summary-v1")),
            "boss summary panel mismatch": edit("boss", 0, lambda d: d.update(panel_sha256="0" * 64)),
        }
        for label, build in cases.items():
            with self.subTest(label):
                out = f"bad-{len(label)}-{abs(hash(label))}.json"
                code, err = self.run_g5(build(), out=out)
                self.assertEqual(code, 2, f"{label}: {err}")
                self.assertTrue(err.startswith("error:"), err)
                self.assertFalse((self.root / out).exists())
        for label, kwargs in (("wrong candidate checkpoint", {"cand_sha": "0" * 64}),
                              ("wrong s1 checkpoint", {"s1_sha": "0" * 64}),
                              ("same checkpoint both sides", {"s1_sha": self.cand_sha}),
                              ("wrong rs manifest pin", {"rs_manifest": "9" * 64})):
            with self.subTest(label):
                code, err = self.run_g5(self.inputs(), out="pin.json", **kwargs)
                self.assertEqual(code, 2, f"{label}: {err}")
                self.assertFalse((self.root / "pin.json").exists())
        code, err = self.run_g5({**self.inputs(), "rs": (str(self.root / "missing.json"), str(self.root / "x.json"))})
        self.assertEqual(code, 2)
        # An existing output is never overwritten.
        self.assertEqual(self.run_g5(self.inputs())[0], 0)
        self.assertEqual(self.run_g5(self.inputs())[0], 2)

    def test_g5_malformed_values_exit_2(self) -> None:
        """Wrongly typed or non-finite values in any input exit 2 with an error, never a traceback."""
        def panel_with_nan(paths):
            (Path(paths["boss"][0]).parent / dg.PANEL_FILES["boss"]).write_text(
                json.dumps(panel_file("boss")).replace('"environment_seed": 1000', '"environment_seed": NaN', 1))
            return paths

        def runner_learner_string(paths):
            (Path(paths["selection"][0]).parent / "manifest.json").write_text(json.dumps(
                {"schema": "spire-learn-runtime-container-manifest-v1", "learner": "a" * 40}))
            return paths

        def edit(panel, side, fn):
            docs = self.inputs()
            fn(docs[panel][side])
            return docs

        cases = {
            "training summary sha is a list": edit("selection", 0, lambda d: d["student"].update(
                training_summary_sha256=["t"])),
            "rs training summary sha is a list": edit("rs", 1, lambda d: d["provenance"]["student"].update(
                training_summary_sha256=["t"])),
            "rs provenance is a string": edit("rs", 0, lambda d: d.update(provenance="p")),
            "evaluations is a list": edit("boss", 1, lambda d: d.update(evaluations=["final"])),
            "case row is a string": edit("selection", 1, lambda d: d["evaluations"]["final"]["cases"].update(
                {"selection-001": "win"})),
            "outcome is a list": edit("rs", 0, lambda d: d["cases"]["rs256/run-002/fight-002"].update(
                outcome=["win"])),
            "gym provenance is a string": edit("boss", 0, lambda d: d["provenance"].update(gym="v1.2.8")),
            "learner provenance is a string": edit("selection", 1, lambda d: d["provenance"].update(learner="a")),
        }
        for label, docs in cases.items():
            with self.subTest(label):
                code, err = self.run_g5(docs, out=f"m-{abs(hash(label))}.json")
                self.assertEqual(code, 2, f"{label}: {err}")
                self.assertTrue(err.startswith("error:"), err)
        for label, mutate in (("NaN seed in a panel file", panel_with_nan),
                              ("runner learner record is a string", runner_learner_string)):
            with self.subTest(label):
                docs = self.inputs(cand={"learner": None, "dirty": None}) if "runner" in label else self.inputs()
                paths = mutate({panel: [self.write(doc, panel) for doc in pair] for panel, pair in docs.items()})
                code, err = self.run_g5(paths, out=f"m-{abs(hash(label))}.json")
                self.assertEqual(code, 2, f"{label}: {err}")
                self.assertTrue(err.startswith("error:"), err)

    def test_g5_refuses_coordinated_omission(self) -> None:
        """Both sides dropping the same case under a self-consistent 39-case manifest is refused."""
        from spire_learn.neural.scenario_support import content_sha256

        docs = self.inputs()
        short = panel_file("selection")
        dropped_id = short["manifest"]["cases"].pop(7)["case_id"]
        short["manifest_sha256"] = content_sha256(short["manifest"])
        for doc in docs["selection"]:
            evaluation = doc["evaluations"]["final"]
            del evaluation["cases"][dropped_id]
            evaluation["cases_evaluated"] -= 1
            evaluation["summary"]["total"]["scheduled"] -= 1
            evaluation["summary"]["panel_manifest_sha256"] = short["manifest_sha256"]
        paths = {panel: [self.write(doc, panel) for doc in pair] for panel, pair in docs.items()}
        for path in paths["selection"]:
            (Path(path).parent / dg.PANEL_FILES["selection"]).write_text(json.dumps(short))
        code, err = self.run_g5(paths)
        self.assertEqual(code, 2, err)
        self.assertIn("pinned", err)
        self.assertFalse((self.root / "g5.json").exists())

    def test_g5_refuses_different_seeds(self) -> None:
        """The manifest binds every case's seed: a side with other seeds, or a tampered panel file, is refused."""
        from spire_learn.neural.scenario_support import content_sha256

        docs = self.inputs()
        other = panel_file("selection")
        other["manifest"]["cases"][0]["environment_seed"] = 7
        other["manifest_sha256"] = content_sha256(other["manifest"])
        docs["selection"][1]["evaluations"]["final"]["summary"]["panel_manifest_sha256"] = other["manifest_sha256"]
        paths = {panel: [self.write(doc, panel) for doc in pair] for panel, pair in docs.items()}
        (Path(paths["selection"][1]).parent / dg.PANEL_FILES["selection"]).write_text(json.dumps(other))
        code, err = self.run_g5(paths)
        self.assertEqual(code, 2)
        self.assertIn("pinned selection manifest", err)
        # The summary keeps the pinned manifest SHA, but the panel file beside it carries another seed.
        paths = {panel: [self.write(doc, panel) for doc in pair] for panel, pair in self.inputs().items()}
        tampered = panel_file("selection")
        tampered["manifest"]["cases"][1]["environment_seed"] = 8
        (Path(paths["selection"][0]).parent / dg.PANEL_FILES["selection"]).write_text(json.dumps(tampered))
        code, err = self.run_g5(paths, out="tampered.json")
        self.assertEqual(code, 2)
        self.assertIn("does not hash", err)

    def test_g5_reads_learner_from_runner_manifest(self) -> None:
        """A container evaluation records no git state; the runtime runner's manifest beside it does."""
        docs = self.inputs(cand={"learner": None, "dirty": None}, s1={"learner": None, "dirty": None})
        paths = {}
        for panel, pair in docs.items():
            paths[panel] = []
            for doc in pair:
                path = Path(self.write(doc, panel))
                if panel != "rs":
                    (path.parent / "manifest.json").write_text(json.dumps(
                        {"schema": "spire-learn-runtime-container-manifest-v1",
                         "learner": {"head": LEARNER, "dirty": []}}))
                paths[panel].append(str(path))
        code, err = self.run_g5(paths)
        self.assertEqual(code, 0, err)
        # A dirty runner tree is refused.
        manifest = Path(paths["boss"][1]).parent / "manifest.json"
        manifest.write_text(json.dumps({"schema": "spire-learn-runtime-container-manifest-v1",
                                        "learner": {"head": LEARNER, "dirty": [" M x.py"]}}))
        code, err = self.run_g5(paths, out="dirty.json")
        self.assertEqual(code, 2)
        self.assertIn("dirty", err)

    def test_existing_gates_cli_unchanged(self) -> None:
        """The G2-G4 command line (no subcommand) still works."""
        out = self.root / "gates.json"
        a = {"c1": "win"}
        paths = []
        for name in ("p1", "p2"):
            path = self.root / f"{name}.json"
            path.write_text(json.dumps({"evaluations": {"final": {"cases": {k: {"outcome": v} for k, v in a.items()}}}}))
            paths.append(str(path))
        with contextlib.redirect_stdout(io.StringIO()):
            code = dg.main(["--arm", "ppo=" + ",".join(paths), "--arm", "distilled=" + ",".join(paths),
                            "--out", str(out)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.read_text())["G4"]["status"], "evaluated")


if __name__ == "__main__":
    unittest.main()
