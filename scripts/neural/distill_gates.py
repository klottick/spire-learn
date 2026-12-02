"""Pre-registered distillation gates G2-G4 from baseline-format summaries.

Exact two-sided McNemar on paired selection-panel cases, final checkpoint
against final checkpoint, seed 1 with seed 1. "Beats" needs both seed pairs to
favour the challenger on paired wins and the pooled discordant test to be
significant. A case that is not a win or a loss on either side (escaped,
censored, incomplete) is dropped from that pair and counted.

Stdlib only. Usage:
  PYTHONPATH=. python3 scripts/neural/distill_gates.py \
      --arm ppo=r1/summary.json,r2/summary.json --arm s1=... --arm s2=... \
      --arm s3=... --arm distilled=... [--gate G2 ...] --out gates.json

Arm names are exactly ppo, s1, s2, s3 and distilled. Each arm takes exactly two
summary paths (seed 1, seed 2) and every summary must cover the same case ids.
A gate with missing arms is "skipped" unless named with --gate, in which case
the run exits non-zero.

Screen G5 (stage 3) is the ``g5`` subcommand; it needs ``PYTHONPATH=.:src``:
  PYTHONPATH=.:src python3 scripts/neural/distill_gates.py g5 \
      --candidate-checkpoint SHA --s1-checkpoint SHA --selection A B --boss A B \
      --rs A B --rs-manifest SHA --out g5.json

A is the candidate's summary and B the baseline's (S1; for a second G5, the
previous student). Selection and boss take ``student_eval_entry`` summaries,
RS-256 takes ``recipe_eval_entry`` summaries. G5 is a regression screen, not a
non-inferiority test: exact two-sided McNemar per panel, FAIL if any panel has
lower > higher and p < 0.05. It reports the discordant pairs and a paired 95%
bootstrap interval of the win-rate difference (``run_gates.bootstrap_mean_ci``).
The selection and boss panels are pinned by panel identity and paired on case
id: the recorded manifest SHA must be the pinned panel's trusted manifest
(``G5_PANEL_MANIFESTS``), the panel file beside each summary
(``development-panel.json`` or ``boss-panel.json``) must hash to it (so its cases
and their seeds are the pinned panel's), and each side covers every manifest
case exactly once. RS-256 is paired on case id under the pinned manifest
``G5_RS_MANIFEST`` (``--rs-manifest`` must equal it), every run index once per
side (Ruling AD(4)). A duplicated key (case id) in any input is refused. Both
sides of a panel must share the evaluation plan, recipe and template.
Censored (incomplete) and escaped cases are dropped from the pairs and counted
per side. As in run_gates, a panel whose sides' censored counts differ by at
least ``CENSOR_STOP_MARGIN`` (3), either way, is a censor STOP (exit 6), and a
panel with no settled pair is invalid input.
Every summary must be complete and unfaulted, on Gym v1.2.8, at one clean
learner revision, and of the pinned checkpoint (a student-eval summary's
checkpoint directory is hashed as the full-run harness does). A student-eval
summary that records no git state takes the learner revision from the runtime
runner's ``manifest.json`` beside it. Exit 0 PASS, 5 FAIL, 6 STOP, 2 input error
(precedence: input error, STOP, FAIL, PASS); the output must be a new file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from scripts.neural.run_gates import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, CENSOR_STOP_MARGIN, bootstrap_mean_ci
from scripts.neural.standard_results import load_outcomes, mcnemar_exact

LABEL = "final"
# gate -> (alpha per test, [(challenger arm, baseline arm), ...])
GATES: dict[str, tuple[float, list[tuple[str, str]]]] = {
    "G2": (0.05 / 3, [("s1", "ppo"), ("s2", "ppo"), ("s3", "ppo")]),
    "G3": (0.025, [("s2", "s1"), ("s3", "s1")]),
    "G4": (0.05, [("distilled", "ppo")]),
}


ARMS = ("ppo", "s1", "s2", "s3", "distilled")
OUTCOMES = ("win", "loss", "escaped", "incomplete")
SEEDS = 2


class GateInputError(ValueError):
    pass


def pair_stats(chal: dict[str, str], base: dict[str, str]) -> dict:
    """Discordant counts for one seed pair; non win/loss cases are dropped."""
    for o in (*chal.values(), *base.values()):
        if o not in OUTCOMES:
            raise GateInputError(f"unknown outcome value {o!r}")
    if set(chal) != set(base):
        raise GateInputError("a seed pair must cover identical case ids")
    both = only_c = only_b = neither = 0
    dropped = {"escaped": 0, "other": 0}
    for cid in sorted(chal):
        x, y = chal[cid], base[cid]
        if x not in ("win", "loss") or y not in ("win", "loss"):
            for o in (x, y):
                if o == "escaped":
                    dropped["escaped"] += 1
                elif o == "incomplete":
                    dropped["other"] += 1
            dropped.setdefault("cases", 0)
            dropped["cases"] += 1
            continue
        if x == "win" and y == "win":
            both += 1
        elif x == "win":
            only_c += 1
        elif y == "win":
            only_b += 1
        else:
            neither += 1
    n = both + only_c + only_b + neither
    return {
        "paired": n, "both_win": both, "only_challenger": only_c,
        "only_baseline": only_b, "neither": neither,
        "dropped_cases": dropped.get("cases", 0),
        "dropped_escaped_sides": dropped["escaped"],
        "dropped_censored_sides": dropped["other"],
        "win_rate_diff": (only_c - only_b) / n if n else 0.0,
        "p": mcnemar_exact(only_c, only_b),
    }


def beats(chal: list[dict[str, str]], base: list[dict[str, str]], alpha: float) -> dict:
    if len(chal) != len(base) or not chal:
        raise GateInputError("each arm needs the same non-zero number of seeds")
    pairs = [pair_stats(c, b) for c, b in zip(chal, base)]
    oc = sum(p["only_challenger"] for p in pairs)
    ob = sum(p["only_baseline"] for p in pairs)
    pooled_p = mcnemar_exact(oc, ob)
    each_favours = all(p["only_challenger"] > p["only_baseline"] for p in pairs)
    n = sum(p["paired"] for p in pairs)
    return {
        "pairs": pairs,
        "pooled": {"only_challenger": oc, "only_baseline": ob, "paired": n,
                   "p": pooled_p,
                   "win_rate_diff": (oc - ob) / n if n else 0.0},
        "alpha": alpha,
        "each_pair_favours_challenger": each_favours,
        "significant": pooled_p < alpha,
        "beats": each_favours and pooled_p < alpha,
        "dropped_cases": sum(p["dropped_cases"] for p in pairs),
    }


def validate(arms: dict[str, list[dict[str, str]]]) -> None:
    unknown = sorted(set(arms) - set(ARMS))
    if unknown:
        raise GateInputError(f"unknown arm names {unknown}; expected {list(ARMS)}")
    cases: set[str] | None = None
    for name, seeds in arms.items():
        if len(seeds) != SEEDS:
            raise GateInputError(f"arm {name} has {len(seeds)} seeds; exactly {SEEDS} required")
        for outcomes in seeds:
            for o in outcomes.values():
                if o not in OUTCOMES:
                    raise GateInputError(f"arm {name}: unknown outcome value {o!r}")
            if cases is None:
                cases = set(outcomes)
            elif set(outcomes) != cases:
                raise GateInputError(f"arm {name}: case ids differ from the other summaries")


def evaluate(arms: dict[str, list[dict[str, str]]], requested: list[str] | None = None) -> dict:
    """Verdict per gate. A gate lacking arms is skipped unless requested."""
    validate(arms)
    requested = requested or []
    bad = sorted(set(requested) - set(GATES))
    if bad:
        raise GateInputError(f"unknown gates {bad}")
    out: dict[str, dict] = {}
    for gate, (alpha, tests) in GATES.items():
        needed = {a for t in tests for a in t}
        missing = needed - set(arms)
        if missing:
            if gate in requested:
                raise GateInputError(f"{gate} cannot run: missing arms {sorted(missing)}")
            out[gate] = {"status": "skipped", "missing_arms": sorted(missing)}
            continue
        results = {f"{c}_vs_{b}": beats(arms[c], arms[b], alpha) for c, b in tests}
        out[gate] = {"status": "evaluated", "alpha_per_test": alpha,
                     "tests": results,
                     "pass": any(r["beats"] for r in results.values())}
    return out


def load_arm(paths: list[str]) -> list[dict[str, str]]:
    return [load_outcomes(json.loads(Path(p).read_text()), LABEL) for p in paths]


# --- Screen G5 (stage 3) -----------------------------------------------------------------------------------------

G5_ALPHA = 0.05
G5_SELECTION_PANEL_SHA256 = "338fcbef860cb83fc35251c10825280e19f257a025752bdbec60e2e84088e47a"
G5_BOSS_PANEL_SHA256 = "5f9a0f41f77cb892c6913a105132846284e3fda8ae7276dcb50d7d0c231e4b7e"
G5_PANEL_PINS = {"selection": G5_SELECTION_PANEL_SHA256, "boss": G5_BOSS_PANEL_SHA256}
# The trusted manifests of the pinned panels (docs/neural-distillation-gym-1.2.4.md; every recorded build of these
# panels has had them). A panel file must hash to its pin, so its cases and their seeds are the pinned panel's.
G5_PANEL_MANIFESTS = {
    "selection": "95727539babe276a115dd8ef03a735554bc2ef80e6c7fcd83d82558ab137298d",
    "boss": "124f202e9c1f134498be71c775ca268b71bdafe5eff131a4e0fdc905700bdf57",
}
# RS-256, built once in stage-3 Task 8 and never rebuilt: its run-cases manifest SHA-256. ``--rs-manifest`` must be it.
G5_RS_MANIFEST = "0d421a32f16d517da22e106e3ca1187fa195919ce85f954eb6956e672963ae30"
# The censor STOP: a panel whose two sides' censored (incomplete) case counts differ by at least the run gates' margin
# stops the gate (exit 6), whichever side censored more. It is the run gates' constant, not a copy.
G5_CENSOR_STOP_MARGIN = CENSOR_STOP_MARGIN
STUDENT_EVAL_SCHEMA = "spire-learn-student-eval-summary-v1"
RECIPE_EVAL_SCHEMA = "spire-learn-recipe-eval-v1"
RUNNER_MANIFEST_SCHEMA = "spire-learn-runtime-container-manifest-v1"
# The panel file ``panel_eval.evaluate_panel`` writes beside each student-eval summary.
PANEL_FILES = {"selection": "development-panel.json", "boss": "boss-panel.json"}
_RS_CASE_ID = re.compile(r"rs256/run-([0-9]{3,})/fight-[0-9]{3,}")
SIDES = ("candidate", "s1")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise GateInputError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _read_json(path: str) -> tuple[dict, str]:
    """The parsed JSON object (a duplicated key, such as a case id, is refused) and its file SHA-256."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise GateInputError(f"{path}: unreadable ({exc.strerror})") from exc
    try:
        data = json.loads(raw, object_pairs_hook=_unique_keys)
    except GateInputError as exc:
        raise GateInputError(f"{path}: {exc}") from exc
    except ValueError as exc:
        raise GateInputError(f"{path}: not valid JSON") from exc
    if not isinstance(data, dict):
        raise GateInputError(f"{path}: not a JSON object")
    return data, hashlib.sha256(raw).hexdigest()


def _gym_v1_2_8() -> tuple[str, ...]:
    from spire_learn.neural.gym_contracts import GYM_V1_2_8_CONTRACT

    return tuple(GYM_V1_2_8_CONTRACT.runtime_revisions)


def _check_build(path: str, revision: object, dirty: object) -> str:
    if revision not in _gym_v1_2_8():
        raise GateInputError(f"{path}: played on Gym {revision!r}, not v1.2.8")
    if dirty is not False:
        raise GateInputError(f"{path}: played on a dirty or unrecorded Gym build (dirty={dirty!r})")
    return str(revision)


def _clean_learner(path: str, revision: object, dirty: object) -> str:
    if not isinstance(revision, str) or not revision:
        raise GateInputError(f"{path}: records no learner revision")
    if dirty is not False:
        raise GateInputError(f"{path}: played on a dirty or unrecorded learner tree (dirty={dirty!r})")
    return revision


def _student_learner(path: str, summary: dict) -> str:
    """The summary's git state, else the runtime runner's record beside it (as ``distill_label_entry._learner_state``)."""
    provenance = summary.get("provenance") or {}
    learner = provenance.get("learner") if isinstance(provenance, dict) else None
    if not isinstance(learner, dict):
        raise GateInputError(f"{path}: provenance.learner must be an object")
    if learner.get("revision") is not None:
        return _clean_learner(path, learner.get("revision"), learner.get("dirty"))
    manifest = Path(path).parent / "manifest.json"
    if not manifest.is_file():
        raise GateInputError(f"{path}: records no learner revision and has no runner manifest.json beside it")
    record, _ = _read_json(str(manifest))
    runner = record.get("learner")
    if (record.get("schema") != RUNNER_MANIFEST_SCHEMA or not isinstance(runner, dict)
            or not isinstance(runner.get("dirty"), list)):
        raise GateInputError(f"{manifest}: not a runtime runner manifest with a learner record")
    return _clean_learner(str(manifest), runner.get("head"), bool(runner["dirty"]))


def _checkpoint_sha256(path: str, directory: object) -> str:
    from scripts.neural.baseline_entry import checkpoint_sha256

    try:
        return checkpoint_sha256(Path(str(directory)))
    except (OSError, ValueError) as exc:
        raise GateInputError(f"{path}: cannot hash its checkpoint directory {directory!r} ({exc})") from exc


def _panel_case_ids(path: str, panel: str, manifest_sha256: str) -> list[str]:
    """The case ids of the panel file beside the summary, whose manifest (cases and seeds) hashes to the recorded SHA."""
    from spire_learn.neural.scenario_support import content_sha256

    panel_path = str(Path(path).parent / PANEL_FILES[panel])
    document, _ = _read_json(panel_path)
    try:
        if document.get("panel_sha256") != G5_PANEL_PINS[panel] or document.get("manifest_sha256") != manifest_sha256:
            raise GateInputError(f"{panel_path}: not the {panel} panel the summary records")
        if content_sha256(document["manifest"]) != manifest_sha256:
            raise GateInputError(f"{panel_path}: its manifest does not hash to its manifest_sha256")
        cases = document["manifest"]["cases"]
        ids = [case["case_id"] for case in cases]
        if any(type(case["environment_seed"]) is not int for case in cases):
            raise GateInputError(f"{panel_path}: a panel case has no integer environment seed")
    except GateInputError:
        raise
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise GateInputError(f"{panel_path}: malformed panel file ({exc!r})") from exc
    if len(set(ids)) != len(ids):
        raise GateInputError(f"{panel_path}: the panel manifest repeats a case id")
    return ids


def _require_sha(path: str, field: str, value: object) -> None:
    if not isinstance(value, str) or not value:
        raise GateInputError(f"{path}: {field} must be a non-empty string (got {value!r})")


def load_student_side(path: str, panel: str) -> dict:
    """One completed, unfaulted ``student_eval_entry`` summary on the pinned ``panel``."""
    summary, digest = _read_json(path)
    try:
        if summary.get("schema") != STUDENT_EVAL_SCHEMA or summary.get("panel") != panel:
            raise GateInputError(f"{path}: not a {panel}-panel student evaluation summary")
        if summary.get("result") != "complete" or "evaluation_fault" in summary or "interrupted" in summary:
            raise GateInputError(f"{path}: the evaluation is not complete and unfaulted (result "
                                 f"{summary.get('result')!r}, fault or interruption recorded: "
                                 f"{'evaluation_fault' in summary or 'interrupted' in summary})")
        if set(summary["evaluations"]) != {LABEL} or [c["label"] for c in summary["checkpoints"]] != [LABEL]:
            raise GateInputError(f"{path}: expected exactly the {LABEL!r} evaluation")
        evaluation = summary["evaluations"][LABEL]
        panel_summary = evaluation["summary"]
        if evaluation.get("status") != "complete":
            raise GateInputError(f"{path}: evaluation status {evaluation.get('status')!r} is not complete")
        if panel_summary.get("failures") or panel_summary["total"].get("operational_failures"):
            raise GateInputError(f"{path}: the panel records operational failures")
        if panel_summary.get("panel_sha256") != G5_PANEL_PINS[panel]:
            raise GateInputError(f"{path}: panel {panel_summary.get('panel_sha256')!r} is not the pinned {panel} "
                                 f"panel {G5_PANEL_PINS[panel]}")
        manifest = panel_summary.get("panel_manifest_sha256")
        if manifest != G5_PANEL_MANIFESTS[panel]:
            raise GateInputError(f"{path}: panel manifest {manifest!r} is not the pinned {panel} manifest "
                                 f"{G5_PANEL_MANIFESTS[panel]}")
        if panel == "boss" and (summary.get("panel_sha256"), summary.get("manifest_sha256")) != (
                G5_PANEL_PINS[panel], manifest):
            raise GateInputError(f"{path}: the boss panel identity differs from its evaluation summary")
        cases = evaluation["cases"]
        scheduled = panel_summary["total"].get("scheduled")
        panel_ids = _panel_case_ids(path, panel, manifest)
        if (not cases or set(cases) != set(panel_ids) or len(cases) != scheduled
                or evaluation.get("cases_evaluated") != scheduled):
            raise GateInputError(f"{path}: {len(cases)} cases evaluated of the panel's {len(panel_ids)} "
                                 f"({scheduled!r} scheduled); every panel case is needed exactly once")
        outcomes = {cid: row["outcome"] for cid, row in cases.items()}
        if not set(outcomes.values()) <= set(OUTCOMES):
            raise GateInputError(f"{path}: unknown or faulted case outcomes {sorted(set(outcomes.values()) - set(OUTCOMES))}")
        student = summary["student"]
        checkpoint = student["checkpoint"]
        if not (checkpoint == evaluation.get("checkpoint") == summary["checkpoints"][0].get("path")):
            raise GateInputError(f"{path}: the evaluated checkpoint is not the student's chosen checkpoint")
        gym = (summary.get("provenance") or {}).get("gym") or {}
        build = gym.get("build") or {}
        side = {
            "summary_sha256": digest, "outcomes": outcomes, "manifest_sha256": manifest,
            "panel_sha256": panel_summary["panel_sha256"],
            "gym_revision": _check_build(path, build.get("revision"), build.get("dirty")),
            "learner_revision": _student_learner(path, summary),
            "training_summary_sha256": student["training_summary_sha256"],
            "evaluation": {"plan_sha256": summary["inputs"]["plan_sha256"],
                           "recipe_sha256": summary["inputs"]["recipe_sha256"],
                           "template_sha256": summary["inputs"]["template_sha256"]},
        }
    except GateInputError:
        raise
    except (KeyError, TypeError, AttributeError, IndexError, ValueError) as exc:
        raise GateInputError(f"{path}: malformed student evaluation summary ({exc!r})") from exc
    _require_sha(path, "student.training_summary_sha256", side["training_summary_sha256"])
    side["checkpoint_sha256"] = _checkpoint_sha256(path, checkpoint)
    return side


def load_rs_side(path: str, rs_manifest: str) -> dict:
    """One ``recipe_eval_entry`` RS-256 summary on the pinned manifest: every panel run index exactly once."""
    from spire_learn.neural.run_cases import RS_PANEL_SIZE

    summary, digest = _read_json(path)
    try:
        if summary.get("schema") != RECIPE_EVAL_SCHEMA or summary.get("panel") != "RS-256":
            raise GateInputError(f"{path}: not an RS-256 recipe evaluation summary")
        if summary.get("result") != "complete":
            raise GateInputError(f"{path}: the evaluation is not complete (result {summary.get('result')!r})")
        if summary.get("manifest_sha256") != rs_manifest:
            raise GateInputError(f"{path}: RS manifest {summary.get('manifest_sha256')!r} is not the pinned "
                                 f"{rs_manifest!r}")
        cases = summary["cases"]
        indices = []
        for cid, row in cases.items():
            match = _RS_CASE_ID.fullmatch(cid)
            if match is None or type(row["panel_index"]) is not int or int(match[1]) != row["panel_index"]:
                raise GateInputError(f"{path}: case {cid!r} is not an RS-256 case of its panel index")
            indices.append(row["panel_index"])
        if sorted(indices) != list(range(RS_PANEL_SIZE)) or summary["counts"]["cases"] != len(cases):
            raise GateInputError(f"{path}: must cover RS-256 run indices 0-{RS_PANEL_SIZE - 1} exactly once "
                                 f"(got {len(indices)} cases, {len(set(indices))} distinct)")
        outcomes = {cid: row["outcome"] for cid, row in cases.items()}
        if not set(outcomes.values()) <= set(OUTCOMES):
            raise GateInputError(f"{path}: unknown case outcomes {sorted(set(outcomes.values()) - set(OUTCOMES))}")
        provenance = summary["provenance"]
        side = {
            "summary_sha256": digest, "outcomes": outcomes, "manifest_sha256": rs_manifest,
            "gym_revision": _check_build(path, summary.get("gym_revision"),
                                         (provenance.get("gym_build") or {}).get("dirty")),
            "learner_revision": _clean_learner(path, summary.get("learner_revision"), summary.get("dirty")),
            "training_summary_sha256": provenance["student"]["training_summary_sha256"],
            "checkpoint_sha256": summary["checkpoint_sha256"],
            "evaluation": {"template_sha256": provenance["template_sha256"]},
        }
    except GateInputError:
        raise
    except (KeyError, TypeError, AttributeError, IndexError, ValueError) as exc:
        raise GateInputError(f"{path}: malformed recipe evaluation summary ({exc!r})") from exc
    _require_sha(path, "provenance.student.training_summary_sha256", side["training_summary_sha256"])
    _require_sha(path, "checkpoint_sha256", side["checkpoint_sha256"])
    return side


def _censoring(outcomes: dict[str, str]) -> dict[str, int]:
    values = list(outcomes.values())
    return {"censored": values.count("incomplete"), "escaped": values.count("escaped")}


def panel_result(candidate: dict[str, str], baseline: dict[str, str]) -> dict:
    """Discordant pairs, exact McNemar, the paired bootstrap interval of the win-rate difference and censoring.

    A panel with no settled pair (win or loss on both sides) is invalid input: it has no comparison to report.
    """
    stats = pair_stats(candidate, baseline)
    if stats["paired"] == 0:
        raise GateInputError("no settled pairs: every case is censored or escaped on at least one side")
    censoring = {"candidate": _censoring(candidate), "s1": _censoring(baseline)}
    censored_difference = censoring["candidate"]["censored"] - censoring["s1"]["censored"]
    settled = ("win", "loss")
    diffs = [int(candidate[c] == "win") - int(baseline[c] == "win") for c in sorted(candidate)
             if candidate[c] in settled and baseline[c] in settled]
    _, lo, hi = bootstrap_mean_ci(diffs)
    higher, lower = stats["only_challenger"], stats["only_baseline"]
    return {
        "higher": higher, "lower": lower, "ties": stats["both_win"] + stats["neither"],
        "both_win": stats["both_win"], "neither": stats["neither"], "n": stats["paired"],
        "candidate_wins": stats["both_win"] + higher, "s1_wins": stats["both_win"] + lower,
        "dropped_cases": stats["dropped_cases"], "dropped_escaped_sides": stats["dropped_escaped_sides"],
        "dropped_censored_sides": stats["dropped_censored_sides"],
        "p": stats["p"], "win_rate_diff": stats["win_rate_diff"], "win_rate_diff_ci95": [lo, hi],
        "significant_loss": lower > higher and stats["p"] < G5_ALPHA,
        "censoring": censoring, "censored_difference": censored_difference,
        "censor_stop": abs(censored_difference) >= G5_CENSOR_STOP_MARGIN,
    }


def evaluate_g5(paths: dict[str, tuple[str, str]], *, candidate_checkpoint: str, s1_checkpoint: str,
                rs_manifest: str) -> dict:
    """``paths`` maps selection, boss and rs to (candidate summary, S1 summary). Returns the verdict document."""
    if candidate_checkpoint == s1_checkpoint:
        raise GateInputError("the candidate and S1 checkpoint pins are the same checkpoint")
    if rs_manifest != G5_RS_MANIFEST:
        raise GateInputError(f"--rs-manifest {rs_manifest!r} is not the pinned RS-256 manifest {G5_RS_MANIFEST}")
    pins = dict(zip(SIDES, (candidate_checkpoint, s1_checkpoint)))
    sides: dict[str, dict[str, dict]] = {}
    for panel, pair in paths.items():
        load = (lambda p: load_rs_side(p, rs_manifest)) if panel == "rs" else (lambda p, k=panel: load_student_side(p, k))
        sides[panel] = {side: load(path) for side, path in zip(SIDES, pair)}
    learners = {s["learner_revision"] for pair in sides.values() for s in pair.values()}
    if len(learners) != 1:
        raise GateInputError(f"the summaries record {len(learners)} learner revisions; G5 needs one shared revision")
    builds = {s["gym_revision"] for pair in sides.values() for s in pair.values()}
    if len(builds) != 1:
        raise GateInputError("the summaries were played on different Gym builds")
    for side in SIDES:
        for panel, pair in sides.items():
            if pair[side]["checkpoint_sha256"] != pins[side]:
                raise GateInputError(f"{panel} {side}: checkpoint {pair[side]['checkpoint_sha256']!r} is not the "
                                     f"pinned {pins[side]!r}")
        training = {pair[side]["training_summary_sha256"] for pair in sides.values()}
        if len(training) != 1:
            raise GateInputError(f"the {side} summaries name different training runs")
    panels = {}
    for panel, pair in sides.items():
        a, b = pair["candidate"], pair["s1"]
        if a["manifest_sha256"] != b["manifest_sha256"]:
            raise GateInputError(f"{panel}: the two sides evaluated different panel manifests")
        if set(a["outcomes"]) != set(b["outcomes"]):
            raise GateInputError(f"{panel}: the two sides cover different case ids")
        if a["evaluation"] != b["evaluation"]:
            raise GateInputError(f"{panel}: the two sides used a different evaluation plan, recipe or template")
        name = "rs256" if panel == "rs" else panel
        try:
            result = panel_result(a["outcomes"], b["outcomes"])
        except GateInputError as exc:
            raise GateInputError(f"{panel}: {exc}") from exc
        panels[name] = {**result,
                        **({"panel_sha256": a["panel_sha256"]} if panel != "rs" else {}),
                        "manifest_sha256": a["manifest_sha256"], "cases": len(a["outcomes"])}
    # As in run_gates: invalid input (raised above) before the censor STOP, before FAIL, before PASS.
    stop = any(r["censor_stop"] for r in panels.values())
    fail = any(r["significant_loss"] for r in panels.values())
    return {
        "gate": "G5", "verdict": "STOP" if stop else "FAIL" if fail else "PASS", "alpha": G5_ALPHA,
        "rule": "regression screen: FAIL if any panel has lower > higher and exact two-sided McNemar p < alpha",
        "censor_stop_margin": G5_CENSOR_STOP_MARGIN,
        "censor_rule": "STOP if any panel's censored case counts differ between the sides by at least the margin; "
                       "censored and escaped cases are dropped from the pairs",
        "interval": {"method": "paired bootstrap of per-case win differences (run_gates.bootstrap_mean_ci)",
                     "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "level": 0.95},
        "panels": panels,
        "provenance": {
            "candidate_checkpoint": candidate_checkpoint, "s1_checkpoint": s1_checkpoint,
            "rs_manifest": rs_manifest, "learner_revision": learners.pop(), "gym_revision": builds.pop(),
            "training_summary_sha256": {side: sides["selection"][side]["training_summary_sha256"] for side in SIDES},
            "evaluation": {panel: pair["candidate"]["evaluation"] for panel, pair in sides.items()},
            "summaries": {panel: {side: {"path": str(Path(path).resolve()),
                                         "sha256": sides[panel][side]["summary_sha256"]}
                                  for side, path in zip(SIDES, pair)}
                          for panel, pair in paths.items()},
        },
    }


def main_g5(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="distill_gates.py g5", description="Screen G5: a new student against S1.")
    ap.add_argument("--candidate-checkpoint", required=True, help="the candidate's checkpoint SHA-256")
    ap.add_argument("--s1-checkpoint", required=True, help="the baseline's checkpoint SHA-256")
    for panel in ("selection", "boss", "rs"):
        ap.add_argument(f"--{panel}", nargs=2, required=True, metavar=("A", "B"),
                        help="candidate summary, then baseline summary")
    ap.add_argument("--rs-manifest", required=True, help=f"the RS-256 manifest SHA-256 (must be {G5_RS_MANIFEST})")
    ap.add_argument("--out", type=Path, required=True, help="a new output file")
    args = ap.parse_args(argv)
    try:
        verdict = evaluate_g5({panel: tuple(getattr(args, panel)) for panel in ("selection", "boss", "rs")},
                              candidate_checkpoint=args.candidate_checkpoint, s1_checkpoint=args.s1_checkpoint,
                              rs_manifest=args.rs_manifest)
        with args.out.open("x") as output:
            output.write(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    except (GateInputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"G5 {verdict['verdict']}: " + " ".join(
        f"{name}={r['higher']}/{r['lower']} p={r['p']:.4g}" for name, r in verdict["panels"].items()))
    return {"PASS": 0, "FAIL": 5, "STOP": 6}[verdict["verdict"]]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["g5"]:
        return main_g5(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=S1,S2")
    ap.add_argument("--gate", action="append", default=[], choices=list(GATES))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    arms: dict[str, list[dict[str, str]]] = {}
    for spec in args.arm:
        name, _, paths = spec.partition("=")
        if not paths or name in arms:
            ap.error(f"bad or duplicate --arm {spec!r}")
        try:
            arms[name] = load_arm(paths.split(","))
        except (OSError, KeyError, ValueError) as exc:
            print(f"error: reading arm {name}: {exc}", file=sys.stderr)
            return 2
    try:
        verdict = evaluate(arms, args.gate)
    except GateInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(verdict, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
