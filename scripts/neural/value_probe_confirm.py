#!/usr/bin/env python3
"""Validate the value-scored search probe's confirmation pair, then apply rule P.

Usage:
  python3 scripts/neural/value_probe_confirm.py --arm <outer> --reference <outer> \
      --annotations <boss-panel.json> --expect <pins.json> --out <report.json>

``--arm`` and ``--reference`` name outer runtime-launcher directories. Each holds the launcher's
``manifest-final.json`` and the entry's inner output (``search_teacher_entry.py --panel boss --exclusive-output``),
whose location is the pinned argv's ``--output`` (``<outer name>/<inner name>``); the controller's
``<outer>.exit.json`` (``{"exit_status": <launcher process exit>}``) sits beside the outer directory.

Both arms are validated first (spec, "Validity"); any failure raises ``ConfirmationInvalid``, prints INVALID and
writes no report. On success rule P (spec, "Rule P") is applied to the boss cases only (``room_kind == "boss"`` in
the pinned annotations): the estimate is the arm's boss win rate minus the reference's, case-weighted, with a
cluster bootstrap over source ``run_id`` (seed 2026120301, 10,000 resamples), and the cost condition compares search
CPU per searched decision over each arm's own validated boss decision rows. Summary totals are never used. The
report adds descriptive tables: a case-level exact McNemar on bosses, the elites and all cases with the same
bootstrap, results by act and fuzz level, costs per cohort, and outcome counts (escapes and censors).

``--expect`` is a JSON object with exactly these keys:
  annotations_file_sha256, annotations_sha256, panel_sha256, manifest_sha256, gym_build, recipe_sha256, seed,
  max_steps, max_turn_actions, parallel, learner_head, arm, reference
(``learner_head``: the learner commit both launcher manifests must record, clean, in ``manifest-final.json``)
where ``arm`` and ``reference`` are ``{"teacher", "config_sha256", "argv"}`` (argv: the entry's arguments exactly as
its launch.json records them; it must name exactly one ``--output``). Exit codes: 0 a verdict was written,
3 INVALID evidence, 2 an input error (a malformed ``--expect``, an unreadable pins file, or an ``--out`` that exists
or has no parent directory). Every JSON input is parsed strictly: duplicate keys and non-finite numbers are refused.
Stdlib plus two spire_learn helpers (no Gym, numpy or torch); importing this module has no side effects.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys

_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]

from scripts.neural.run_gates import cluster_bootstrap_ci
from scripts.neural.standard_results import mcnemar_exact
from spire_learn.neural.censor import FAULT_CENSOR_REASONS, detail_key
from spire_learn.neural.scenario_support import content_sha256
from spire_learn.neural.search_view import BRANCH_REFUSAL_ROOTS, ROOT_REFUSAL_CLASSES

SCHEMA = "spire-learn-value-probe-confirm-v1"
SUMMARY_SCHEMA = "spire-learn-search-teacher-entry-v1"
ENTRY = "scripts/neural/search_teacher_entry.py"
RESEARCH_SEED_RULE = "((seed + case_index) * max_steps + step) modulo 2**64"
BOOTSTRAP_SEED = 2026120301
BOOTSTRAP_RESAMPLES = 10_000
# Non-inferiority margin: -5 points (8 of 160 boss cases), as a win-rate difference.
MARGIN = -0.05
OUTCOMES = ("victory", "death", "escaped", "censored")
# play_fight's cap censors, and (user Ruling 2, gym-1.2.9) a committed live step's fault censors, which carry
# ``censor_detail``. Rule P (pre-registered) still scores any censored case as not a win.
CENSOR_REASONS = ("step_cap", "turn_cap", *FAULT_CENSOR_REASONS)
# The decision roots ``search_teacher_entry._decision`` writes for valid evidence: a searched decision, a single legal
# action, or a documented root refusal (``search_view.ROOT_REFUSAL_CLASSES``; a ``state: `` class or any other text
# is a fault, as in ``full_run_entry`` and ``distill_label_entry``), or a root a search branch's Capacity or
# ``issued_combat_cards`` fault refused (``search_view.BRANCH_REFUSAL_ROOTS``, Learn's own category, never one of the
# Gym's classes). Only ``searched`` rows carry a cost.
SEARCHED, SINGLE_LEGAL = "searched", "single_legal"
DECISION_ROOTS = frozenset({SEARCHED, SINGLE_LEGAL}) | ROOT_REFUSAL_CLASSES | BRANCH_REFUSAL_ROOTS
ROOM_KINDS = ("boss", "elite")
ROLES = ("arm", "reference")
PIN_KEYS = ("annotations_file_sha256", "annotations_sha256", "panel_sha256", "manifest_sha256", "gym_build",
            "recipe_sha256", "seed", "max_steps", "max_turn_actions", "parallel", "learner_head", *ROLES)
ROLE_PIN_KEYS = ("teacher", "config_sha256", "argv")
EXIT_VERDICT, EXIT_INPUT, EXIT_INVALID = 0, 2, 3


class ConfirmationInvalid(ValueError):
    """The evidence is invalid: it is reported, never scored."""


class ConfirmationInputError(ValueError):
    """The controller's inputs (the ``--expect`` pins) are malformed: a usage error, not a fact about the evidence."""


def _int(value) -> bool:
    return type(value) is int


def _reject_constant(name):
    raise ConfirmationInvalid(f"non-finite JSON constant {name}")


def _unique_object(pairs):
    """A JSON object hook that refuses duplicate keys (``json.loads`` would keep the last silently)."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfirmationInvalid(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _strict_json(text: str | bytes):
    """Strict JSON: no duplicate keys, no NaN or Infinity (each raises ``ConfirmationInvalid``)."""
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def _read_bytes(path: Path, what: str) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        raise ConfirmationInvalid(f"{what}: {path} is missing") from None
    except OSError as error:
        raise ConfirmationInvalid(f"{what}: {path} is unreadable: {error}") from None


def _parse(data: bytes, path: Path, what: str):
    """``data`` (the bytes already read from ``path``, so that what is hashed is what is parsed), as strict JSON."""
    try:
        return _strict_json(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ConfirmationInvalid) as error:
        raise ConfirmationInvalid(f"{what}: {path} is unreadable: {error}") from None


def _load(path: Path, what: str):
    return _parse(_read_bytes(path, what), path, what)


def _load_jsonl(path: Path, what: str) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfirmationInvalid(f"{what}: {path} is missing") from None
    except (OSError, UnicodeDecodeError) as error:
        raise ConfirmationInvalid(f"{what}: {path} is unreadable: {error}") from None
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        try:
            row = _strict_json(line)
        except (json.JSONDecodeError, ConfirmationInvalid) as error:
            raise ConfirmationInvalid(f"{what}: {path} line {number} is not strict JSON: {error}") from None
        if not isinstance(row, dict):
            raise ConfirmationInvalid(f"{what}: {path} line {number} is not an object")
        rows.append(row)
    return rows


def decision_research_seed(seed: int, index: int, max_steps: int, step: int) -> int:
    """The entry's decision research seed (``search_teacher_entry._run`` and ``play_fight``): the case's seed
    ``(seed + index) mod 2**64``, then ``(case_seed * max_steps + step) mod 2**64``."""
    case_seed = (seed + index) % (1 << 64)
    return (case_seed * max_steps + step) % (1 << 64)


def check_pins(expect) -> dict:
    """The ``--expect`` object, with exactly the documented keys and types."""
    if not isinstance(expect, dict) or set(expect) != set(PIN_KEYS):
        raise ConfirmationInputError(f"--expect pins must hold exactly the keys {', '.join(PIN_KEYS)}")
    for key in ("annotations_file_sha256", "annotations_sha256", "panel_sha256", "manifest_sha256",
                "recipe_sha256", "learner_head"):
        if not isinstance(expect[key], str) or not expect[key]:
            raise ConfirmationInputError(f"--expect pins: {key} must be a non-empty string")
    if not isinstance(expect["gym_build"], dict):
        raise ConfirmationInputError("--expect pins: gym_build must be an object")
    for key in ("seed", "max_steps", "max_turn_actions", "parallel"):
        if not _int(expect[key]) or expect[key] < (0 if key == "seed" else 1):
            raise ConfirmationInputError(f"--expect pins: {key} must be a non-negative integer")
    for role in ROLES:
        pins = expect[role]
        if not isinstance(pins, dict) or set(pins) != set(ROLE_PIN_KEYS):
            raise ConfirmationInputError(f"--expect pins: {role} must hold exactly {', '.join(ROLE_PIN_KEYS)}")
        if not isinstance(pins["argv"], list) or not all(isinstance(item, str) for item in pins["argv"]):
            raise ConfirmationInputError(f"--expect pins: {role}.argv must be a list of strings")
        _argv_output(pins["argv"], role)
    return expect


def load_annotations(path: Path, expect: dict) -> dict:
    """The pinned boss panel: ``{"annotations": {case_id: {...}}, "cases": [(case_id, environment_seed), ...]}``,
    authenticated by its file sha, its canonical annotation digest and its panel and manifest hashes."""
    path = Path(path)
    data = _read_bytes(path, "annotation file")
    if hashlib.sha256(data).hexdigest() != expect["annotations_file_sha256"]:
        raise ConfirmationInvalid("the annotation file's sha256 differs from its pin")
    panel = _parse(data, path, "annotation file")
    annotations = panel.get("annotations") if isinstance(panel, dict) else None
    if not isinstance(annotations, dict) or not annotations:
        raise ConfirmationInvalid("the annotation file holds no annotations map")
    digest = hashlib.sha256(json.dumps(annotations, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != expect["annotations_sha256"]:
        raise ConfirmationInvalid("the canonical annotation digest differs from its pin")
    if panel.get("panel_sha256") != expect["panel_sha256"]:
        raise ConfirmationInvalid("the annotation file's panel_sha256 differs from its pin")
    manifest = panel.get("manifest")
    if (not isinstance(manifest, dict) or panel.get("manifest_sha256") != expect["manifest_sha256"]
            or content_sha256(manifest) != expect["manifest_sha256"]):
        raise ConfirmationInvalid("the annotation file's manifest_sha256 (or its manifest's content) differs "
                                  "from its pin")
    cases = []
    for case in manifest.get("cases") or []:
        if not isinstance(case, dict) or not isinstance(case.get("case_id"), str) or not _int(
                case.get("environment_seed")):
            raise ConfirmationInvalid("a manifest case lacks a case id or environment seed")
        cases.append((case["case_id"], case["environment_seed"]))
    ids = [case_id for case_id, _ in cases]
    if len(set(ids)) != len(ids) or set(ids) != set(annotations):
        raise ConfirmationInvalid("the manifest's case ids are not exactly the annotation map's")
    for case_id, note in annotations.items():
        if (not isinstance(note, dict) or note.get("room_kind") not in ROOM_KINDS
                or not isinstance(note.get("run_id"), str) or not _int(note.get("act"))
                or not _int(note.get("level"))):
            raise ConfirmationInvalid(f"annotation {case_id} lacks room_kind, run_id, act or level")
    return {"annotations": annotations, "cases": cases, "manifest_cases": manifest["cases"]}


def _argv_output(argv: list[str], role: str) -> str:
    values = [argv[i + 1] for i, item in enumerate(argv[:-1]) if item == "--output"]
    values += [item.split("=", 1)[1] for item in argv if item.startswith("--output=")]
    if len(values) != 1:
        raise ConfirmationInputError(f"--expect pins: {role}.argv must name exactly one --output")
    return values[0]


def _check_launcher(outer: Path, role: str) -> str:
    """The launcher's success contract; returns the clean learner head its ``manifest-final.json`` records."""
    final = _load(outer / "manifest-final.json", f"{role}: launcher manifest-final.json")
    if not isinstance(final, dict) or not (_int(final.get("exit_status")) and final["exit_status"] == 0) \
            or final.get("timed_out") is not False or final.get("learner_changed") is not False:
        raise ConfirmationInvalid(f"{role}: launcher manifest-final.json does not record exit_status 0, timed_out "
                                  "false and learner_changed false")
    # runtime_container.git_state: {"head": rev-parse HEAD, "dirty": the porcelain status lines}.
    learner = final.get("learner")
    if not isinstance(learner, dict) or not isinstance(learner.get("head"), str) or not learner["head"]:
        raise ConfirmationInvalid(f"{role}: launcher manifest-final.json records no learner head")
    if learner.get("dirty") != []:
        raise ConfirmationInvalid(f"{role}: launcher manifest-final.json records a dirty learner checkout "
                                  f"({learner.get('dirty')!r})")
    post = outer / "manifest-post.json"
    if post.exists() or post.is_symlink():
        raise ConfirmationInvalid(f"{role}: the launcher wrote manifest-post.json")
    exit_path = outer.parent / f"{outer.name}.exit.json"
    record = _load(exit_path, f"{role}: controller {outer.name}.exit.json")
    if not isinstance(record, dict) or not (_int(record.get("exit_status")) and record["exit_status"] == 0):
        raise ConfirmationInvalid(f"{role}: controller {outer.name}.exit.json records a non-zero launcher exit")
    return learner["head"]


def _check_launch(outer: Path, role: str, pins: dict) -> tuple[Path, dict]:
    """The inner directory and its launch record, bound to the pinned invocation."""
    argv = pins["argv"]
    if "--exclusive-output" not in argv:
        raise ConfirmationInvalid(f"{role}: the pinned argv lacks --exclusive-output")
    output = PurePosixPath(_argv_output(argv, role))
    if output.parent.name != outer.name or output.name in ("", ".", ".."):
        raise ConfirmationInvalid(f"{role}: the pinned --output {output} is not nested in {outer.name}")
    # An absolute pinned --output (as the plan's <outer>/<inner> is) must be this outer directory's child, so that a
    # moved run, or an --arm aimed at a same-named outer directory elsewhere, fails.
    if output.is_absolute() and Path(output) != outer.resolve() / output.name:
        raise ConfirmationInvalid(f"{role}: the pinned --output {output} is not inside the outer directory "
                                  f"{outer.resolve()}")
    inner = outer / output.name
    launch = _load(inner / "launch.json", f"{role}: inner launch.json")
    if not isinstance(launch, dict) or launch.get("entry") != ENTRY:
        raise ConfirmationInvalid(f"{role}: launch.json does not record the entry {ENTRY}")
    if launch.get("argv") != argv:
        raise ConfirmationInvalid(f"{role}: launch.json argv differs from the pins")
    if not _int(launch.get("inode")) or launch["inode"] != inner.stat().st_ino:
        raise ConfirmationInvalid(f"{role}: launch.json inode differs from the inner directory's")
    if not _int(launch.get("start_time_ns")):
        raise ConfirmationInvalid(f"{role}: launch.json records no start time")
    return inner, launch


def _check_provenance(summary: dict, role: str, expect: dict, panel: dict) -> None:
    if summary.get("schema") != SUMMARY_SCHEMA:
        raise ConfirmationInvalid(f"{role}: the summary schema is not {SUMMARY_SCHEMA}")
    prov = summary.get("provenance")
    if not isinstance(prov, dict):
        raise ConfirmationInvalid(f"{role}: the summary has no provenance")
    pins = expect[role]
    wanted = {
        "gym_build": expect["gym_build"], "gym_revision": expect["gym_build"].get("revision"),
        "recipe_sha256": expect["recipe_sha256"], "panel": "boss", "split": "selection",
        "panel_sha256": expect["panel_sha256"], "manifest_sha256": expect["manifest_sha256"],
        "teacher": pins["teacher"], "config_sha256": pins["config_sha256"], "seed": expect["seed"],
        "max_steps": expect["max_steps"], "max_turn_actions": expect["max_turn_actions"],
        "parallel": expect["parallel"],
    }
    for key, value in wanted.items():
        if key not in prov or prov[key] != value or type(prov[key]) is not type(value):
            raise ConfirmationInvalid(f"{role}: provenance {key} differs from the pins")
    if prov.get("research_seed_rule") != RESEARCH_SEED_RULE:
        raise ConfirmationInvalid(f"{role}: provenance records another research seed rule")
    if (prov.get("environment_seeds") != [seed for _, seed in panel["cases"]]
            or prov.get("case_manifest_sha256") != content_sha256(panel["manifest_cases"])
            or summary.get("cases") != len(panel["cases"])):
        raise ConfirmationInvalid(f"{role}: the summary's case list or environment seeds differs from the manifest")


def _check_fights(rows: list[dict], role: str, panel: dict, expect: dict) -> dict:
    annotations = panel["annotations"]
    for row in rows:
        if not isinstance(row.get("case_id"), str) or row["case_id"] not in annotations:
            raise ConfirmationInvalid(f"{role}: fight row case id {row.get('case_id')!r} is outside the annotation "
                                      "map")
    counts = Counter(row["case_id"] for row in rows)
    if set(counts) != set(annotations) or any(count != 1 for count in counts.values()):
        raise ConfirmationInvalid(f"{role}: not exactly one fight row per annotated case id")
    if [row["case_id"] for row in rows] != [case_id for case_id, _ in panel["cases"]]:
        raise ConfirmationInvalid(f"{role}: the ordered fight case id list differs from the manifest")
    for row in rows:
        if row.get("outcome") not in OUTCOMES:
            raise ConfirmationInvalid(f"{role}: case {row['case_id']} has outcome {row.get('outcome')!r}, not one "
                                      f"of {', '.join(OUTCOMES)}")
        if not _int(row.get("steps")) or row["steps"] < 0:
            raise ConfirmationInvalid(f"{role}: case {row['case_id']} records no step count")
        _check_fight_end(row, role, expect)
    return {row["case_id"]: row for row in rows}


def _check_fight_end(row: dict, role: str, expect: dict) -> None:
    """A fight row's step count and censor reason, as ``play_fight`` writes them under the pinned caps: never more
    than ``max_steps`` steps; ``censored`` exactly when a censor reason is recorded; a ``step_cap`` censor at exactly
    ``max_steps`` steps; a ``turn_cap`` censor after at least ``max_turn_actions`` steps."""
    case_id, steps, reason = row["case_id"], row["steps"], row.get("censor_reason")
    if steps > expect["max_steps"]:
        raise ConfirmationInvalid(f"{role}: case {case_id} records {steps} steps, over the max_steps cap "
                                  f"{expect['max_steps']}")
    if "censor_reason" not in row or (row["outcome"] == "censored") != (reason is not None):
        raise ConfirmationInvalid(f"{role}: case {case_id}'s outcome {row['outcome']!r} and censor reason "
                                  f"{reason!r} disagree")
    if reason is not None and reason not in CENSOR_REASONS:
        raise ConfirmationInvalid(f"{role}: case {case_id} has censor reason {reason!r}, not one of "
                                  f"{', '.join(CENSOR_REASONS)}")
    if reason in FAULT_CENSOR_REASONS:
        try:
            detail_key(reason, row.get("censor_detail"))
        except ValueError:
            raise ConfirmationInvalid(f"{role}: case {case_id} is a {reason} censor without its detail") from None
    if reason == "step_cap" and steps != expect["max_steps"]:
        raise ConfirmationInvalid(f"{role}: case {case_id} is a step_cap censor at {steps} steps, not the max_steps "
                                  f"cap {expect['max_steps']}")
    if reason == "turn_cap" and steps < expect["max_turn_actions"]:
        raise ConfirmationInvalid(f"{role}: case {case_id} is a turn_cap censor at {steps} steps, under the "
                                  f"max_turn_actions cap {expect['max_turn_actions']}")


def _check_decisions(rows: list[dict], role: str, fights: dict, panel: dict, expect: dict) -> dict:
    index = {case_id: i for i, (case_id, _) in enumerate(panel["cases"])}
    by_case: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if not isinstance(row.get("case_id"), str) or row["case_id"] not in fights:
            raise ConfirmationInvalid(f"{role}: a decision row names case {row.get('case_id')!r}, which has no "
                                      "fight row")
        if not _int(row.get("step")) or not isinstance(row.get("root"), str):
            raise ConfirmationInvalid(f"{role}: a decision row of case {row['case_id']} lacks its step or root")
        if row["root"] not in DECISION_ROOTS:
            raise ConfirmationInvalid(f"{role}: case {row['case_id']} step {row['step']} has root {row['root']!r}, "
                                      "not searched, single_legal, a documented root refusal class or a branch refusal")
        by_case[row["case_id"]].append(row)
    for case_id, fight in fights.items():
        case_rows = by_case.get(case_id, [])
        if [row["step"] for row in case_rows] != list(range(fight["steps"])):
            raise ConfirmationInvalid(f"{role}: case {case_id}'s decision-row steps are not exactly 0 ... steps-1 "
                                      f"(steps {fight['steps']})")
        for row in case_rows:
            seed = decision_research_seed(expect["seed"], index[case_id], expect["max_steps"], row["step"])
            if not _int(row.get("research_seed")) or row["research_seed"] != seed:
                raise ConfirmationInvalid(f"{role}: case {case_id} step {row['step']} has the wrong research seed")
            if row["root"] == SEARCHED:
                cpu = row.get("cpu_seconds")
                if type(cpu) not in (int, float) or not math.isfinite(cpu) or cpu < 0:
                    raise ConfirmationInvalid(f"{role}: case {case_id} step {row['step']} is searched but its "
                                              f"cpu_seconds is {cpu!r} (missing, null, non-finite or negative)")
            elif "cpu_seconds" not in row or row["cpu_seconds"] is not None:
                raise ConfirmationInvalid(f"{role}: case {case_id} step {row['step']} has root {row['root']!r} but "
                                          f"cpu_seconds {row.get('cpu_seconds', 'missing')!r}, not the explicit null "
                                          "the entry writes")
    return dict(by_case)


def validate_arm(outer: Path, role: str, panel: dict, expect: dict) -> dict:
    """One arm's validated evidence: ``{"fights": {case_id: row}, "decisions": {case_id: [rows]}, ...}``."""
    outer = Path(outer)
    if not outer.is_dir():
        raise ConfirmationInvalid(f"{role}: the outer launcher directory {outer} is missing")
    learner_head = _check_launcher(outer, role)
    inner, launch = _check_launch(outer, role, expect[role])
    summary_path = inner / "summary.json"
    if not summary_path.is_file():
        raise ConfirmationInvalid(f"{role}: no completion summary in {inner} (partial output is never scored)")
    if summary_path.stat().st_mtime_ns < launch["start_time_ns"]:
        raise ConfirmationInvalid(f"{role}: the summary predates the launch record")
    # Read once: the reported summary_sha256 is the hash of the very bytes validated.
    summary_bytes = _read_bytes(summary_path, f"{role}: summary")
    summary = _parse(summary_bytes, summary_path, f"{role}: summary")
    if not isinstance(summary, dict):
        raise ConfirmationInvalid(f"{role}: the summary is not an object")
    _check_provenance(summary, role, expect, panel)
    fights = _check_fights(_load_jsonl(inner / "fights.jsonl", f"{role}: fight rows"), role, panel, expect)
    decisions = _check_decisions(_load_jsonl(inner / "decisions.jsonl", f"{role}: decision rows"), role, fights,
                                 panel, expect)
    bosses = [cid for cid, note in panel["annotations"].items() if note["room_kind"] == "boss"]
    if not any(row["root"] == "searched" for cid in bosses for row in decisions.get(cid, [])):
        raise ConfirmationInvalid(f"{role}: no searched boss decision rows")
    return {"outer": str(outer), "inner": str(inner), "fights": fights, "decisions": decisions,
            "learner_head": learner_head,
            "summary_sha256": hashlib.sha256(summary_bytes).hexdigest(),
            "teacher": expect[role]["teacher"], "config_sha256": expect[role]["config_sha256"]}


def cohort_cost(evidence: dict, case_ids) -> dict:
    """Search CPU per searched decision over ``case_ids``' validated decision rows (``root == "searched"``)."""
    cpu = [row["cpu_seconds"] for cid in case_ids for row in evidence["decisions"].get(cid, [])
           if row["root"] == "searched"]
    total = math.fsum(cpu)
    return {"searched_decisions": len(cpu), "search_cpu_seconds": total,
            "cpu_seconds_per_searched_decision": total / len(cpu) if cpu else None}


def rule_p(low: float, high: float, *, cost_holds: bool) -> str:
    """Rule P: NO-GO if the cost condition fails or the interval lies below the margin; GO if the cost holds and the
    interval lies above it; INCONCLUSIVE otherwise (the cost holds and the interval contains the margin)."""
    if low > high:
        raise ValueError("rule P needs low <= high")
    if not cost_holds or high < MARGIN:
        return "NO-GO"
    if low > MARGIN:
        return "GO"
    return "INCONCLUSIVE"


def _win(evidence: dict, case_id: str) -> int:
    return int(evidence["fights"][case_id]["outcome"] == "victory")


def _estimate(arm: dict, reference: dict, case_ids: list[str], annotations: dict) -> dict:
    diffs = [_win(arm, cid) - _win(reference, cid) for cid in case_ids]
    labels = [annotations[cid]["run_id"] for cid in case_ids]
    point, low, high = cluster_bootstrap_ci(diffs, labels, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    return {"cases": len(case_ids), "clusters": len(set(labels)),
            "arm_wins": sum(_win(arm, cid) for cid in case_ids),
            "reference_wins": sum(_win(reference, cid) for cid in case_ids),
            "estimate": point, "interval": [low, high],
            "estimate_points": 100 * point, "interval_points": [100 * low, 100 * high]}


def _strata(arm: dict, reference: dict, case_ids: list[str], annotations: dict, key: str) -> dict:
    table: dict[str, dict] = {}
    for value in sorted({annotations[cid][key] for cid in case_ids}):
        ids = [cid for cid in case_ids if annotations[cid][key] == value]
        table[str(value)] = {"cases": len(ids), "arm_wins": sum(_win(arm, cid) for cid in ids),
                             "reference_wins": sum(_win(reference, cid) for cid in ids)}
    return table


def score(arm: dict, reference: dict, panel: dict) -> dict:
    """Rule P on the boss cases, and the descriptive tables, from two validated arms."""
    annotations = panel["annotations"]
    order = [cid for cid, _ in panel["cases"]]
    cohorts = {"boss": [cid for cid in order if annotations[cid]["room_kind"] == "boss"],
               "elite": [cid for cid in order if annotations[cid]["room_kind"] == "elite"], "all": order}
    bosses = cohorts["boss"]
    estimate = _estimate(arm, reference, bosses, annotations)
    cost = {"arm": cohort_cost(arm, bosses), "reference": cohort_cost(reference, bosses)}
    cost["holds"] = (cost["arm"]["cpu_seconds_per_searched_decision"]
                     <= cost["reference"]["cpu_seconds_per_searched_decision"])
    verdict = rule_p(*estimate["interval"], cost_holds=cost["holds"])
    arm_only = sum(_win(arm, cid) and not _win(reference, cid) for cid in bosses)
    reference_only = sum(_win(reference, cid) and not _win(arm, cid) for cid in bosses)
    descriptive = {
        "boss_mcnemar": {"arm_only": arm_only, "reference_only": reference_only,
                         "p_value": mcnemar_exact(arm_only, reference_only)},
        **{name: _estimate(arm, reference, ids, annotations) if ids else None
           for name, ids in cohorts.items() if name != "boss"},
        "by_act": {name: _strata(arm, reference, ids, annotations, "act") for name, ids in cohorts.items()},
        "by_level": {name: _strata(arm, reference, ids, annotations, "level") for name, ids in cohorts.items()},
        "costs": {role: {name: cohort_cost(evidence, ids) for name, ids in cohorts.items()}
                  for role, evidence in (("arm", arm), ("reference", reference))},
        "outcomes": {role: {name: dict(sorted(Counter(evidence["fights"][cid]["outcome"] for cid in ids).items()))
                            for name, ids in cohorts.items()}
                     for role, evidence in (("arm", arm), ("reference", reference))},
    }
    return {
        "schema": SCHEMA, "verdict": verdict,
        "rule_p": {**estimate, "margin": MARGIN,
                   "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES, "cluster": "run_id"},
                   "cost": cost, "outcome_map": {"victory": 1, "death": 0, "escaped": 0, "censored": 0}},
        "descriptive": descriptive,
        "arms": {role: {key: evidence[key] for key in ("outer", "inner", "teacher", "config_sha256",
                                                       "summary_sha256", "learner_head")}
                 for role, evidence in (("arm", arm), ("reference", reference))},
    }


def confirm(arm_outer: Path, reference_outer: Path, annotations_path: Path, expect: dict) -> dict:
    """Validate both arms against the pins and the annotation file, then score rule P; raises
    ``ConfirmationInputError`` on malformed pins and ``ConfirmationInvalid`` on any validation failure."""
    expect = check_pins(expect)
    panel = load_annotations(annotations_path, expect)
    arm = validate_arm(Path(arm_outer), "arm", panel, expect)
    reference = validate_arm(Path(reference_outer), "reference", panel, expect)
    if arm["learner_head"] != reference["learner_head"]:
        raise ConfirmationInvalid(f"the arms ran on different learner heads ({arm['learner_head']} and "
                                  f"{reference['learner_head']})")
    if arm["learner_head"] != expect["learner_head"]:
        raise ConfirmationInvalid(f"the learner head {arm['learner_head']} differs from the learner_head pin")
    report = score(arm, reference, panel)
    report["learner"] = {"head": arm["learner_head"], "dirty": []}
    report["pins"] = expect
    report["annotations"] = str(annotations_path)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--expect", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        print(f"error: --out {args.out} already exists", file=sys.stderr)
        return EXIT_INPUT
    if not args.out.parent.is_dir():
        print(f"error: --out {args.out} has no parent directory", file=sys.stderr)
        return EXIT_INPUT
    try:
        expect = _strict_json(args.expect.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ConfirmationInvalid) as error:
        print(f"error: --expect is unreadable: {error}", file=sys.stderr)
        return EXIT_INPUT
    try:
        report = confirm(args.arm, args.reference, args.annotations, expect)
    except ConfirmationInputError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_INPUT
    except ConfirmationInvalid as error:
        print(f"INVALID: {error}", file=sys.stderr)
        return EXIT_INVALID
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    try:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(text)
    except (FileExistsError, FileNotFoundError) as error:
        print(f"error: cannot create --out {args.out}: {error}", file=sys.stderr)
        return EXIT_INPUT
    print(json.dumps({"verdict": report["verdict"], "estimate": report["rule_p"]["estimate"],
                      "interval": report["rule_p"]["interval"], "cost": report["rule_p"]["cost"]}, sort_keys=True))
    return EXIT_VERDICT


if __name__ == "__main__":
    raise SystemExit(main())
