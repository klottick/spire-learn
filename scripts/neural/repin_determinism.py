#!/usr/bin/env python3
"""Determinism across the Gym v1.2.9 re-pin: the ``s1`` arm on v1.2.8 against the same arm on v1.2.9 (stdlib only).

``repin_determinism.py --old DIR [DIR ...] --new DIR [DIR ...] --out FILE``

Each ``DIR`` is one chunk's explicit ``full_run_entry`` output directory (``summary.json``, ``runs.jsonl``,
``fights.jsonl``, ``policy_decisions.jsonl``); a missing one is an error. Identities are checked first, and any
failure raises ``DeterminismError`` with no report written:

- **Old arm.** Gym ``6062571f`` (v1.2.8), epoch ``gym-1.2.4``, the repaired stage-2 policy ``a0710439``, S1 checkpoint
  ``dc05eaf0``, ``--seed`` 2026120101, learner ``85ef1e8``.
- **New arm.** The pinned v1.2.9 contract and epoch ``gym-1.2.9``, the Ruling-1 imports' targets
  (``epoch_import.PINNED_IMPORTS``: the stage-2 summary, S1's checkpoint and training summary), whose ruled sources
  (``epoch_import.RULED_IMPORTS``) are the old arm's, the same seed, and one clean learner revision.
- Every old policy-decision row's ``policy_summary_sha256`` is ``a0710439`` and every new row's the imported target;
  only then is the field normalised to ``"<policy>"``. Checkpoint SHAs in provenance are validated the same way.

Each arm's evidence is then validated, and a defect raises ``DeterminismError`` (an empty or missing group never
becomes an empty comparison):

- **Ownership.** Each chunk's run rows are exactly its recorded ``runs`` range with its recorded ``run_seeds``; its
  fight rows belong to its own runs (``run`` and ``run_id``) and its policy rows to its own run ids.
- **Uniqueness.** A run index (whatever its seed) or run id appears once per arm.
- **Completeness.** A run's fight rows are exactly ``fights`` rows ``<run_id>/fight-000`` onwards, in order. Its
  scored (non-virtual) policy rows number ``noncombat_decisions - mechanical``, one per scored stage-2 decision
  (mechanical routes write none), with strictly increasing ``decision`` below ``decisions``. A virtual row (an Emerald
  skip) shares its live decision's number, at most one per decision, written just before that decision's scored row;
  at most ``mechanical`` virtual rows stand alone. The rows' ``policy:*`` rules must equal the run's
  ``heuristic_rules`` counts, which include every virtual skip (``check_policy_rows``).

The comparison joins on ``(run index, seed)`` against the scheduled panel: the production command fixes it to the
full ``selection-256`` panel (indices 0-255 and ``full_run_entry.run_seed``); only tests pass a smaller schedule to
``compare``. Both arms must hold exactly the scheduled pairs before any exception applies; a dropped, extra or
re-seeded run fails it. New-arm censored runs are listed (``new_censored``) whatever the old pair; old runs that are
censored (none in the v1.2.8 arm) are then excluded and listed; new censored runs with an eligible old pair are
compared like any other. For each compared run:

- its Act 1 fight rows (``act == 1``), projected on ``FIGHT_FIELDS``, must be equal, in order;
- its Act 1 ``policy_decisions`` rows, projected on ``DECISION_FIELDS``, must be equal, in order. A row's act is its
  ``record.act``; a row without one (a virtual row included) inherits the act of the most recent row that has one,
  or 1 at run start. Each arm's rows are compared up to the first row whose act is 2 or more;
- when the old run died in Act 1, the whole run row projected on ``RUN_FIELDS`` must be equal.

The ``*_FIELDS`` lists are the fields both schemas share. Timing, ``act_bosses``, ``censor_*``,
``branch_censor_refusals``, ``branch_refusal_fallback``, ``fallbacks_by_kind`` and any new-only field are not compared.
The report (``--out``, created exclusively) records the verdict (``PASS`` or ``FAIL``), every mismatch (run, what and
the differing field names), the excluded and censored runs and the checked identities. Exit 0 on PASS, 1 on FAIL,
2 when an identity or input check fails.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]

from spire_learn.neural.epoch_import import PINNED_IMPORTS, RULED_IMPORTS  # noqa: E402
from spire_learn.neural.gym_contracts import GYM_V1_2_8_CONTRACT, PINNED_CONTRACT  # noqa: E402

SCHEMA = "spire-learn-repin-determinism-v1"
SEED = 2026120101
OLD_GYM = GYM_V1_2_8_CONTRACT.source_revision  # 6062571f...
OLD_EPOCH = "gym-1.2.4"
OLD_POLICY = "a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc"
OLD_CHECKPOINT = "dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6"
OLD_LEARNER = "85ef1e8"
NEW_GYM = PINNED_CONTRACT.source_revision
NEW_EPOCH = PINNED_CONTRACT.rules_epoch
NEW_POLICY = PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]
NEW_CHECKPOINT = PINNED_IMPORTS["s1"]["target_checkpoint_sha256"]
NEW_S1_SUMMARY = PINNED_IMPORTS["s1"]["target_summary_sha256"]
POLICY_PLACEHOLDER = "<policy>"
PANEL = "selection-256"
PANEL_RUNS = 256

# The fields both schemas share (the v1.2.8 arm's, less censor_*; the v1.2.9 rows add act_bosses,
# branch_censor_refusals, fallbacks_by_kind and, on a fault censor, censor_detail and censor_fight).
RUN_FIELDS = (
    "act3_cleared", "act_reached", "boss_entries", "branch_refusals", "censored", "combat_decisions", "death",
    "decisions", "episode_return", "fallback_total", "fallbacks", "fight_outcomes", "fights", "floors_reached",
    "heart_victory", "heuristic_rules", "index", "keys", "mechanical", "noncombat_decisions", "potions_discarded",
    "potions_used", "refusal_classes", "refused_roots", "reward_events", "roots", "rule_played", "run_id", "seed",
    "terminal_reason", "victory",
)
FIGHT_FIELDS = (
    "act", "boss", "case_id", "encounter", "end_state", "floor", "hp_after_cleanup", "hp_start", "kind", "max_hp_end",
    "max_hp_start", "outcome", "potion_hp_spent", "potions_end", "potions_start", "roots", "run", "run_id", "steps",
)
DECISION_FIELDS = (
    "chosen", "decision", "logp", "options", "partition", "policy_summary_sha256", "return_before", "round", "rule",
    "run", "sampled", "scores", "type",
)
# Shared fields a row of either schema may omit (a virtual row's flag; the public record, which ``act1_decisions``
# also reads); compared with ``dict.get``, so presence on one side only is a mismatch, never a skip.
OPTIONAL_DECISION_FIELDS = ("record", "virtual")


class DeterminismError(ValueError):
    """An arm whose identity, inputs or schema cannot be compared."""


# --- loading ---------------------------------------------------------------------------------------------------------

def _read_file(path: Path) -> bytes:
    if not path.is_file():
        raise DeterminismError(f"{path} is missing")
    return path.read_bytes()


def _jsonl(path: Path, read: Callable[[Path], bytes] = _read_file) -> list[dict]:
    """The JSON objects of one JSONL file, parsed from the one byte string ``read`` returns."""
    rows = []
    for number, line in enumerate(read(path).decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise DeterminismError(f"{path}:{number} is not a JSON object")
        rows.append(row)
    return rows


def panel_schedule() -> dict[int, int]:
    """The production schedule: every ``selection-256`` index and its environment seed (``full_run_entry.run_seed``)."""
    from scripts.neural import full_run_entry as full

    if full.panel_size(PANEL) != PANEL_RUNS:
        raise DeterminismError(f"{PANEL} is not a {PANEL_RUNS}-run panel")
    return {index: full.run_seed(index, panel=PANEL) for index in range(PANEL_RUNS)}


def _int(value) -> bool:
    return type(value) is int and value >= 0


def _check_run(label: str, run: Mapping, fights: Sequence[Mapping], decisions: Sequence[Mapping]) -> None:
    """A run's fight and policy rows are complete against the counts its run row records."""
    where = f"{label} run {run['index']} ({run['run_id']})"
    for field in ("fights", "decisions", "noncombat_decisions", "mechanical"):
        if not _int(run.get(field)):
            raise DeterminismError(f"{where} does not record {field}")
    expected = [f"{run['run_id']}/fight-{k:03d}" for k in range(run["fights"])]
    if [row.get("case_id") for row in fights] != expected:
        raise DeterminismError(f"{where} has {len(fights)} fight rows, not its {run['fights']} fights in order")
    check_policy_rows(where, run, decisions)


def _virtual_skip(row: Mapping) -> bool:
    """stage2's virtual row is the Emerald skip it played before re-reading the live decision."""
    options, chosen = row.get("options"), row.get("chosen")
    return (row.get("rule") == "policy:emerald_reward" and isinstance(options, list) and type(chosen) is int
            and 0 <= chosen < len(options) and isinstance(options[chosen], dict)
            and options[chosen].get("kind") == "skip")


def check_policy_rows(where: str, run: Mapping, decisions: Sequence[Mapping]) -> None:
    """The policy rows are exactly the run's recorded policy choices (``full_run_entry.play_run``'s format).

    The one implementation of the scored and virtual decision rules, shared by every completeness check that reads
    ``full_run_entry`` chunks (``load_arm``: this re-pin comparison, ``boss_rows_check.py`` and
    ``native_registry.py admit-batch``).

    ``decision`` numbers every decision, combat included, so scored numbers are strictly increasing within
    ``[0, decisions)`` but not contiguous: the run row does not record which numbers were combat or mechanical. What
    it records is checked. There is one scored row per scored non-combat decision (``noncombat_decisions -
    mechanical``). There is at most one virtual Emerald skip per live decision, written just before that decision's
    scored row; it stands alone when the live choice was mechanical, which at most ``mechanical`` virtual rows can be.
    ``heuristic_rules``, which counts every live choice and every virtual skip, equals the rows' ``policy:*`` rules.
    """
    rules = run.get("heuristic_rules")
    if not (isinstance(rules, dict) and all(isinstance(rule, str) and _int(n) for rule, n in rules.items())):
        raise DeterminismError(f"{where} does not record its heuristic_rules policy counts")
    previous, unpaired = None, 0
    for row in decisions:
        number, virtual, rule = row.get("decision"), row.get("virtual", False), row.get("rule")
        if not (_int(number) and number < run["decisions"] and type(virtual) is bool and isinstance(rule, str)
                and rule.startswith("policy:")):
            raise DeterminismError(f"{where} has a policy row without a decision within its decisions, a policy "
                                   "rule or a boolean virtual flag")
        if virtual and not _virtual_skip(row):
            raise DeterminismError(f"{where}'s virtual policy row at decision {number} is not an Emerald skip")
        key = (number, not virtual)  # a virtual row sorts just before its live decision's scored row
        if previous is not None and key <= previous:
            raise DeterminismError(f"{where}'s policy rows are not one scored row per decision in strictly "
                                   f"increasing order with at most one virtual row before it (decision {number})")
        if previous is not None and not previous[1] and previous[0] != number:
            unpaired += 1  # the virtual row before this one had no scored row at its number
        previous = key
    if previous is not None and not previous[1]:
        unpaired += 1
    virtual = sum(1 for row in decisions if row.get("virtual"))
    scored = len(decisions) - virtual
    if scored != run["noncombat_decisions"] - run["mechanical"]:
        raise DeterminismError(f"{where} has {scored} scored policy rows, not its "
                               f"{run['noncombat_decisions'] - run['mechanical']} scored non-combat decisions")
    if unpaired > run["mechanical"]:
        raise DeterminismError(f"{where} has {unpaired} virtual policy rows without a live decision (a scored row "
                               f"at their number, or one of its {run['mechanical']} mechanical decisions)")
    recorded = Counter({rule: n for rule, n in rules.items() if rule.startswith("policy:") and n})
    if (Counter(row["rule"] for row in decisions) != recorded
            or sum(n for rule, n in rules.items() if rule.startswith("mechanical:")) != run["mechanical"]
            or sum(rules.values()) != run["noncombat_decisions"] + virtual):
        raise DeterminismError(f"{where}'s policy rows are not the policy choices its heuristic_rules record "
                               f"({dict(recorded)}, {virtual} virtual)")


_check_policy_rows = check_policy_rows  # the historical private name


def load_arm(label: str, directories: Sequence[Path], *, seeds: bool = True,
             read: Callable[[Path], bytes] = _read_file) -> dict:
    """Every chunk's summary, run rows, fight rows (by run index) and policy rows (by run id), in file order, after
    the ownership, uniqueness and completeness checks (``DeterminismError`` on any defect).

    ``seeds=False`` (the act-boss row check, which reads public fields only) never reads ``provenance.run_seeds`` or a
    run row's ``seed``: run rows are then matched to the recorded ``runs`` range by index and run id alone. ``read``
    returns a file's bytes; each file is read through it exactly once, so a caller can hash the bytes it parses."""
    if not directories:
        raise DeterminismError(f"the {label} arm names no chunk directory")
    if len(set(map(str, directories))) != len(directories):
        raise DeterminismError(f"the {label} arm names a chunk directory twice")
    summaries, runs = [], []
    fights, decisions = defaultdict(list), defaultdict(list)
    indices, run_ids = set(), set()
    for directory in map(Path, directories):
        if not directory.is_dir() or not (directory / "summary.json").is_file():
            raise DeterminismError(f"{label} chunk {directory} is missing or has no summary.json")
        summary = json.loads(read(directory / "summary.json").decode("utf-8"))
        provenance = summary.get("provenance") if isinstance(summary, dict) else None
        if not isinstance(provenance, dict):
            raise DeterminismError(f"{label} chunk {directory}: summary.json is not an object with a provenance "
                                   "object")
        summaries.append((str(directory), summary))
        recorded = provenance.get("runs")
        if not (isinstance(recorded, list) and len(recorded) == 2 and all(map(_int, recorded))):
            raise DeterminismError(f"{label} chunk {directory} does not record its runs")
        if seeds:
            run_seeds = provenance.get("run_seeds")
            if not (isinstance(run_seeds, list) and len(run_seeds) == recorded[1]):
                raise DeterminismError(f"{label} chunk {directory} does not record its runs and run seeds")
        rows = _jsonl(directory / "runs.jsonl", read)
        if ([row.get("index") for row in rows] != list(range(recorded[0], recorded[0] + recorded[1]))
                or (seeds and [row.get("seed") for row in rows] != run_seeds)):
            raise DeterminismError(f"{label} chunk {directory}: its run rows are not exactly its recorded runs "
                                   f"{recorded}{' and seeds' if seeds else ''}")
        owned = {}
        for row in rows:
            run_id = row.get("run_id")
            if not isinstance(run_id, str) or row["index"] in indices or run_id in run_ids:
                raise DeterminismError(f"{label} arm: run index {row['index']} or id {run_id!r} appears "
                                       "twice (or has no id)")
            indices.add(row["index"])
            run_ids.add(run_id)
            owned[row["index"]] = run_id
        for row in _jsonl(directory / "fights.jsonl", read):
            run = row.get("run")
            if not _int(run) or owned.get(run) is None or owned[run] != row.get("run_id"):
                raise DeterminismError(f"{label} chunk {directory} holds a fight row of another chunk's run "
                                       f"({row.get('run')!r}, {row.get('run_id')!r})")
            fights[run].append(row)
        for row in _jsonl(directory / "policy_decisions.jsonl", read):
            if row.get("run") not in owned.values():
                raise DeterminismError(f"{label} chunk {directory} holds a policy row of another chunk's run "
                                       f"{row.get('run')!r}")
            decisions[row["run"]].append(row)
        runs.extend(rows)
    for run in runs:
        _check_run(label, run, fights.get(run["index"], []), decisions.get(run["run_id"], []))
    return {"label": label, "summaries": summaries, "runs": runs, "fights": dict(fights),
            "decisions": dict(decisions)}


# --- identities ------------------------------------------------------------------------------------------------------

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DeterminismError(message)


def check_identities(old: dict, new: dict) -> dict:
    """Validate both arms' provenance; returns the identities the report records."""
    _require(RULED_IMPORTS["stage2-policy"].source_summary_sha256 == OLD_POLICY
             and RULED_IMPORTS["s1"].source_checkpoint_sha256 == OLD_CHECKPOINT,
             "the Ruling-1 imports do not name the old arm's policy and checkpoint as their sources")
    learners = set()
    for directory, summary in old["summaries"]:
        provenance = summary.get("provenance") or {}
        where = f"old chunk {directory}"
        _require(provenance.get("gym_revision") == OLD_GYM, f"{where} is not Gym {OLD_GYM[:8]}")
        _require(provenance.get("rules_epoch") == OLD_EPOCH, f"{where} is not epoch {OLD_EPOCH}")
        _require((provenance.get("stage2") or {}).get("policy_summary_sha256") == OLD_POLICY,
                 f"{where} does not play the stage-2 policy {OLD_POLICY[:8]}")
        _require((provenance.get("checkpoint") or {}).get("sha256") == OLD_CHECKPOINT,
                 f"{where} does not play S1 checkpoint {OLD_CHECKPOINT[:8]}")
        _require(provenance.get("seed") == SEED, f"{where} is not --seed {SEED}")
        revision = (provenance.get("learner") or {}).get("revision") or ""
        _require(revision.startswith(OLD_LEARNER), f"{where} is not learner {OLD_LEARNER}")
    for directory, summary in new["summaries"]:
        provenance = summary.get("provenance") or {}
        where = f"new chunk {directory}"
        _require(provenance.get("gym_revision") == NEW_GYM, f"{where} is not Gym {NEW_GYM[:8]}")
        _require(provenance.get("rules_epoch") == NEW_EPOCH, f"{where} is not epoch {NEW_EPOCH}")
        _require((provenance.get("stage2") or {}).get("policy_summary_sha256") == NEW_POLICY,
                 f"{where} does not play the imported stage-2 policy {NEW_POLICY[:8]}")
        _require((provenance.get("checkpoint") or {}).get("sha256") == NEW_CHECKPOINT,
                 f"{where} does not play the imported S1 checkpoint {NEW_CHECKPOINT[:8]}")
        _require((provenance.get("student") or {}).get("training_summary_sha256") == NEW_S1_SUMMARY,
                 f"{where} does not play the imported S1 training summary {NEW_S1_SUMMARY[:8]}")
        _require(provenance.get("seed") == SEED, f"{where} is not --seed {SEED}")
        learner = provenance.get("learner") or {}
        _require(bool(learner.get("revision")) and learner.get("dirty") is False,
                 f"{where} does not record a clean learner revision")
        learners.add(learner["revision"])
    _require(len(learners) == 1, f"the new arm mixes learner revisions {sorted(learners)}")
    for arm, expected in ((old, OLD_POLICY), (new, NEW_POLICY)):
        for rows in arm["decisions"].values():
            for row in rows:
                _require(row.get("policy_summary_sha256") == expected,
                         f"a {arm['label']} policy decision of {row.get('run')} names policy "
                         f"{str(row.get('policy_summary_sha256'))[:8]}, not the authorised {expected[:8]}")
    return {"old": {"gym_revision": OLD_GYM, "rules_epoch": OLD_EPOCH, "policy_summary_sha256": OLD_POLICY,
                    "checkpoint_sha256": OLD_CHECKPOINT, "seed": SEED, "learner": OLD_LEARNER},
            "new": {"gym_revision": NEW_GYM, "rules_epoch": NEW_EPOCH, "policy_summary_sha256": NEW_POLICY,
                    "checkpoint_sha256": NEW_CHECKPOINT, "s1_training_summary_sha256": NEW_S1_SUMMARY, "seed": SEED,
                    "learner": learners.pop()}}


# --- projections -----------------------------------------------------------------------------------------------------

def _project(row: Mapping, fields: Sequence[str], what: str, optional: Sequence[str] = ()) -> dict:
    missing = [field for field in fields if field not in row]
    if missing:
        raise DeterminismError(f"{what} lacks shared field(s) {missing}")
    projected = {field: row[field] for field in fields}
    projected.update({field: row.get(field) for field in optional})
    return projected


def project_decision(row: Mapping, what: str) -> dict:
    """A policy-decision row on ``DECISION_FIELDS``, its (already validated) policy SHA normalised."""
    return {**_project(row, DECISION_FIELDS, what, OPTIONAL_DECISION_FIELDS),
            "policy_summary_sha256": POLICY_PLACEHOLDER}


def act1_decisions(rows: Sequence[Mapping]) -> list[Mapping]:
    """The run's rows before the first row whose act is 2 or more. A row's act is ``record.act``; a row without one
    (a virtual row included) inherits the most recent row's act, 1 at run start."""
    act, out = 1, []
    for row in rows:
        record = row.get("record")
        if isinstance(record, Mapping) and type(record.get("act")) is int:
            act = record["act"]
        if act >= 2:
            break
        out.append(row)
    return out


def _differing(one: Mapping, other: Mapping) -> list[str]:
    return sorted(key for key in set(one) | set(other) if one.get(key) != other.get(key))


def compare(old: dict, new: dict, *, schedule: Mapping[int, int]) -> dict:
    """The report (a dict) over ``schedule`` (run index -> seed). ``load_arm`` and ``check_identities`` must have
    passed for both arms first; production passes ``panel_schedule()``."""
    if not schedule:
        raise DeterminismError("the schedule is empty")
    mismatches = []
    expected = set(schedule.items())
    old_runs = {(row["index"], row["seed"]): row for row in old["runs"]}
    new_runs = {(row["index"], row["seed"]): row for row in new["runs"]}
    join = {"scheduled": len(expected), "old_pairs": len(old_runs), "new_pairs": len(new_runs),
            "missing_old": sorted(expected - old_runs.keys()), "extra_old": sorted(old_runs.keys() - expected),
            "missing_new": sorted(expected - new_runs.keys()), "extra_new": sorted(new_runs.keys() - expected)}
    report = {"schema": SCHEMA, "join": join, "excluded_old": [], "new_censored": [], "compared": 0,
              "mismatches": mismatches}
    if any(join[key] for key in ("missing_old", "extra_old", "missing_new", "extra_new")):
        mismatches.append({"what": "join", "detail": "the arms do not hold exactly the scheduled (index, seed) pairs"})
        report["verdict"] = "FAIL"
        return report
    for key in sorted(expected):
        index, seed = key
        old_row, new_row = old_runs[key], new_runs[key]
        if new_row.get("censored") or new_row.get("censor_reason") is not None:
            report["new_censored"].append({"index": index, "seed": seed, "censor_reason": new_row.get("censor_reason")})
        if old_row.get("censored") or old_row.get("censor_reason") is not None:
            report["excluded_old"].append({"index": index, "seed": seed, "censor_reason": old_row.get("censor_reason")})
            continue
        report["compared"] += 1
        where = f"run {index} (seed {seed})"
        old_fights = [_project(row, FIGHT_FIELDS, f"old {where} fight") for row in old["fights"].get(index, [])
                      if row.get("act") == 1]
        new_fights = [_project(row, FIGHT_FIELDS, f"new {where} fight") for row in new["fights"].get(index, [])
                      if row.get("act") == 1]
        if old_fights != new_fights:
            first = next((i for i, (a, b) in enumerate(zip(old_fights, new_fights)) if a != b), None)
            mismatches.append({"index": index, "seed": seed, "what": "act1_fights",
                               "detail": {"old_count": len(old_fights), "new_count": len(new_fights),
                                          "first_differing": first,
                                          "fields": _differing(old_fights[first], new_fights[first])
                                          if first is not None else []}})
        run_id = old_row["run_id"]
        old_decisions = [project_decision(row, f"old {where} decision")
                         for row in act1_decisions(old["decisions"].get(run_id, ()))]
        new_decisions = [project_decision(row, f"new {where} decision")
                         for row in act1_decisions(new["decisions"].get(new_row["run_id"], ()))]
        if old_decisions != new_decisions:
            first = next((i for i, (a, b) in enumerate(zip(old_decisions, new_decisions)) if a != b), None)
            mismatches.append({"index": index, "seed": seed, "what": "act1_policy_decisions",
                               "detail": {"old_count": len(old_decisions), "new_count": len(new_decisions),
                                          "first_differing": first,
                                          "fields": _differing(old_decisions[first], new_decisions[first])
                                          if first is not None else []}})
        death = old_row.get("death")
        if old_row.get("terminal_reason") == "death" and isinstance(death, Mapping) and death.get("act") == 1:
            projected_old = _project(old_row, RUN_FIELDS, f"old {where}")
            projected_new = _project(new_row, RUN_FIELDS, f"new {where}")
            if projected_old != projected_new:
                mismatches.append({"index": index, "seed": seed, "what": "act1_death_run_row",
                                   "detail": {"fields": _differing(projected_old, projected_new)}})
    report["verdict"] = "FAIL" if mismatches else "PASS"
    return report


def run(old_dirs: Sequence[Path], new_dirs: Sequence[Path], *, schedule: Mapping[int, int] | None = None) -> dict:
    """Load, validate and compare; ``schedule`` defaults to the full ``selection-256`` panel (tests pass a smaller
    one; the command line never does)."""
    old, new = load_arm("old", old_dirs), load_arm("new", new_dirs)
    identities = check_identities(old, new)
    schedule = panel_schedule() if schedule is None else schedule
    return {**compare(old, new, schedule=schedule), "identities": identities,
            "old_dirs": [str(path) for path in old_dirs], "new_dirs": [str(path) for path in new_dirs]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--old", type=Path, nargs="+", required=True)
    parser.add_argument("--new", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = run(args.old, args.new)
    except DeterminismError as error:
        print(f"repin_determinism: {error}", file=sys.stderr)
        return 2
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=1, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(f"determinism {report['verdict']}: {report['compared']} runs compared, "
          f"{len(report['mismatches'])} mismatches, {len(report['excluded_old'])} old runs excluded")
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
