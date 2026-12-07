#!/usr/bin/env python3
"""Search-teacher audit: self-consistency replays, strength against budget and gate G1.

consistency
  Samples searched decisions from one finished selection-split teacher run
  (search_teacher_entry.py output: decisions.jsonl with summary.json beside it),
  deterministically from --seed. The audit set is never training data. Each
  sampled decision's state is rebuilt by resetting its case exactly as the entry
  did (panel case, case environment seed) and replaying that case's recorded
  choices in step order. The same teacher then searches it again with
  research_seed + 1 (run B; the recorded search is run A). A replay whose legal
  set, terminal state or root differs from the record is an error. Reported:
  top-choice agreement, and mean value lost both ways: run A's value of its own
  choice minus run A's value of run B's choice, and the same from run B's side.
  Tie-aware agreement counts run B's choice in run A's top-valued set; the
  non-tie agreement is top-choice agreement over decisions whose run A top
  value is held by one action. --allow-uncalibrated replays a teacher marked
  uncalibrated and records that in the provenance. The decisions must cover fights.jsonl and summary.json from the same directory
  (one fight per case, its step count of decision rows), every case must be in
  the rebuilt panel, and the native Gym's revision, dirty state and source digest
  must equal the run's. Needs the native Gym.

report
  Aggregates finished teacher runs (stdlib only, no Gym). Inputs are explicit:
    --run TEACHER:PANEL:DIR      a search_teacher_entry.py output directory
                                 (summary.json, fights.jsonl, decisions.jsonl);
                                 TEACHER is any teacher name the run's provenance
                                 records (v1 teachers current, tree-1x, tree-3x,
                                 tree-10x sort first, then others alphabetically);
                                 PANEL in selection, boss. Repeat per run.
    --panel PANEL:FILE           the panel document of each panel used
                                 (development-panel.json or boss-panel.json):
                                 act, room kind, level and starting max HP per case.
    --ppo NAME:PANEL:SUMMARY     optional PPO baseline summary.json, final
                                 evaluation, shown beside the teachers.
    --run-states FILE            optional run-states table; adds Baalorlord's
                                 recorded level-0 outcomes per panel.
    --choose-v2 --v1-control NAME --candidate NAME [--candidate NAME ...]
                                 optional dataset-teacher choice v2 (below);
                                 --candidate order is the tie-break order.
  Selection runs of current, tree-1x and tree-3x are required, except under
  --choose-v2, where G1, the teacher choice and the stop rule run only when they
  are present and are left out otherwise. Every run must be calibrated (under
  --choose-v2, an uncalibrated run is admitted only when its provenance records
  uncalibrated_allowed), name the panel document's panel and manifest SHA256 and
  share one Gym revision, rules epoch, recipe, states table and caps.
  It reports strength against budget per teacher and panel (wins, mean HP kept,
  CPU seconds per searched decision); root outcomes by reason, act and room kind;
  label coverage; G1 (tree-1x and tree-3x each against current on the selection
  panel, exact McNemar, a case censored or escaped on either side dropped; a
  teacher beats current with more paired wins and p < 0.025; the boss panel is
  shown beside and not used); the teacher choice (most selection wins among
  current, tree-1x and tree-3x, ties to the lower nominal budget, current and
  tree-1x 1x and tree-3x 3x, then the lower measured selection CPU seconds per
  searched decision; tree-10x is on the strength curve only); and the stop
  rule (boss_root_share < 0.5 over the chosen teacher's boss-fight decisions on
  every panel given gives STOP). Root shares exclude single-legal decisions,
  which never open a root; labelled shares count every decision.
  HP kept is hp_after_cleanup over the case's starting max HP (panel entry), over
  completed fights (wins, deaths and escapes); PPO's figure is its summary's
  mean_hp_retention, over the same fights with end-of-fight max HP.
  Resources per teacher and panel, signed means over completed fights, from the
  fight row's resource fields (hp_start, max_hp_start, max_hp_end, potions_start,
  potions_end, potion_hp_spent; runs recorded before them show -): HP lost
  (hp_start - hp_after_cleanup) / max_hp_start, a death counting 0 HP after;
  potion HP spent potion_hp_spent / max_hp_start; resource loss, their sum;
  potions used per won fight, potions_start - potions_end; and, from the
  decisions, the share of searched decisions whose top value is tied exactly.
  Censored fights are counted by reason.
  Dataset-teacher choice v2: a candidate is ineligible on a panel when it wins 6
  or more fewer cases than the control, is worse by a one-sided exact McNemar
  test (p < 0.10, censored counted as not won, a case escaped on either side
  dropped) or has more than 3 censored cases; among candidates eligible on both
  panels, the lowest resource loss over all completed fights of both panels
  (unweighted; the panels share base states, counted by run and floor), ties
  within 0.01 of the best to the first in --candidate order; with no eligible
  candidate, the control. The stop rule is also reported for that teacher.

Both write aggregates only (JSON, to --output under artifacts/, never
overwritten); report also prints Markdown tables. Case ids never appear.
Simulator faults are errors: a run without summary.json or with an unknown
outcome is refused, never counted as a loss or censor.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import sys

_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]

from scripts.neural import search_teacher_entry as entry
from spire_learn.neural.gym_contracts import CONTRACTS_BY_REVISION, accepts_recorded_revision
from spire_learn.neural.search_view import BRANCH_REFUSAL_ROOTS, ROOT_REFUSAL_CLASSES
from scripts.neural.standard_results import KIND_ORDER, mcnemar_exact, paired, recorded_wins, root_table

ENTRY_SCHEMA = "spire-learn-search-teacher-entry-v1"
CONSISTENCY_SCHEMA = "spire-learn-teacher-consistency-v1"
REPORT_SCHEMA = "spire-learn-teacher-audit-report-v1"
TEACHERS = ("current", "tree-1x", "tree-3x", "tree-10x")
# Dataset-teacher candidates: at most 3x the current search's cost, cheapest budget first.
CANDIDATES = ("current", "tree-1x", "tree-3x")
# Nominal cost multiples of the current search; tree-1x is calibrated to current's cost.
NOMINAL_BUDGET = {"current": 1, "tree-1x": 1, "tree-3x": 3}
CHALLENGERS = ("tree-1x", "tree-3x")
PANELS = ("selection", "boss")
G1_ALPHA = 0.025
STOP_BOSS_ROOT_SHARE = 0.5
# Entry outcomes in standard_results' paired vocabulary; escaped and incomplete leave a pair.
PAIRED_OUTCOME = {"victory": "win", "death": "loss", "escaped": "escaped", "censored": "incomplete"}
PPO_OUTCOMES = ("win", "loss", "escaped", "incomplete")
# Runs share one rules epoch; each run's gym_revision and gym_build are its own (a drop-in Gym in
# the same epoch, such as v1.2.5 for gym-1.2.4, may have produced some of them).
SHARED_PROVENANCE = ("rules_epoch", "recipe_sha256", "states_table_sha256",
                     "observation_fingerprint", "max_steps", "max_turn_actions")
RUN_BUILD_PROVENANCE = ("gym_revision", "gym_build")
# Fight-row resource fields of search_teacher_entry.py runs; potion_hp_spent is a float, the rest ints.
RESOURCE_FIELDS = ("hp_start", "max_hp_start", "max_hp_end", "potions_start", "potions_end", "potion_hp_spent")
# Dataset-teacher choice v2 (pre-registered).
V2_WIN_FLOOR = 6
V2_ALPHA = 0.10
V2_MAX_CENSORED = 3
V2_TIE_BAND = 0.01
V2_RULE = ("a candidate is ineligible on a panel if it wins 6 or more fewer cases than the control (censored "
           "counted as not won), if a one-sided exact McNemar test finds it worse at p < 0.10 (censored counted "
           "as not won, a case escaped on either side dropped) or if it has more than 3 censored cases; among "
           "candidates eligible on both panels, the lowest resource loss, an unweighted mean over all completed "
           "fights of both panels; candidates within 0.01 of the best go to the first in --candidate order; "
           "with no eligible candidate, the control")


class AuditInputError(ValueError):
    """Audit inputs are incomplete or do not describe one panel, Gym and teacher."""


class ReplayMismatch(RuntimeError):
    """A replayed fight diverged from its recorded run."""


def _jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _load_summary(path, what):
    path = Path(path)
    if not path.is_file():
        raise AuditInputError(f"{what} is incomplete: no summary.json")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("schema") != ENTRY_SCHEMA:
        raise AuditInputError(f"{what} summary is not a {ENTRY_SCHEMA} output")
    return summary


# The roots ``search_teacher_entry._decision`` documents: a search, a single legal action, one of the Gym's root refusal
# classes, or a root a search branch's Capacity or issued_combat_cards fault refused. Anything else is an input error.
DECISION_ROOTS = frozenset({"searched", "single_legal"}) | ROOT_REFUSAL_CLASSES | BRANCH_REFUSAL_ROOTS


def _require_root(root) -> None:
    if root not in DECISION_ROOTS:
        raise AuditInputError(f"decision root {root!r} is not searched, single_legal, a documented Gym root refusal "
                              "class or a branch refusal")


def check_decisions(what, summary, fight_steps, rows, by_case):
    """Every decision case has one fight, each fight's step count is its decision count, roots match the summary and
    are documented roots (``DECISION_ROOTS``)."""
    for row in rows:
        _require_root(row["root"])
    for root in summary.get("roots") or {}:
        _require_root(root)
    if (by_case.keys() - fight_steps.keys()
            or any(len(by_case.get(cid, ())) != steps for cid, steps in fight_steps.items())
            or len(fight_steps) != summary.get("cases")
            or Counter(row["root"] for row in rows) != Counter(summary.get("roots") or {})):
        raise AuditInputError(f"{what} decisions do not match its fights and summary")


def _fight_steps(what, fights):
    steps = {}
    for fight in fights:
        if fight["case_id"] in steps:
            raise AuditInputError(f"{what} has a case played twice")
        steps[fight["case_id"]] = fight["steps"]
    return steps


def case_decisions(rows):
    """Decision rows by case, in step order. Steps must run 0..n-1, each with a prefix of its step."""
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row)
    for items in by_case.values():
        items.sort(key=lambda row: row["step"])
        for index, row in enumerate(items):
            if row["step"] != index or row["action_prefix_length"] != index:
                raise AuditInputError("A case's decision rows are not a contiguous step sequence from 0")
    return dict(by_case)


def teacher_order(name):
    """v1 teachers first in their fixed order, then other teacher names alphabetically."""
    return (0, TEACHERS.index(name), "") if name in TEACHERS else (1, 0, name)


# --- consistency -------------------------------------------------------------------------------

def sample_decisions(summary, rows, count, seed):
    """Searched decisions of a selection-split run, sampled reproducibly from seed, in (case, step) order."""
    if summary.get("schema") != ENTRY_SCHEMA:
        raise AuditInputError(f"Decisions must come from a {ENTRY_SCHEMA} run")
    if (summary.get("provenance") or {}).get("split") != "selection":
        raise AuditInputError("The audit set must come from a selection-split run; it is never training data")
    pool = sorted((row for row in rows if row["root"] == "searched"),
                  key=lambda row: (row["case_id"], row["step"]))
    if len(pool) < count:
        raise AuditInputError(f"Only {len(pool)} searched decisions; cannot sample {count}")
    return sorted(random.Random(seed).sample(pool, count), key=lambda row: (row["case_id"], row["step"]))


def _values(values):
    return {int(action): float(stat[0]) for action, stat in values.items()}


def compare(recorded, choice_b, values_b):
    """Agreement and value lost between the recorded search (A) and its rerun (B)."""
    a, b = _values(recorded["values"]), _values(values_b)
    if a.keys() != b.keys():
        raise ReplayMismatch("Replayed search scored a different legal set than the recorded one")
    choice_a = recorded["choice"]
    if choice_a not in a or choice_b not in b:
        raise ReplayMismatch("A recorded or replayed choice is not among the searched actions")
    best = max(a.values())
    top_a = {action for action, value in a.items() if value == best}
    non_tie = len(top_a) == 1
    return {"agree": choice_a == choice_b,
            "lost_a": a[choice_a] - a[choice_b],
            "lost_b": b[choice_b] - b[choice_a],
            # Tie-aware: B's choice is in A's top-valued set; non-tie decisions have one A top action.
            "tie_aware_agreement": choice_b in top_a,
            "non_tie_decisions": int(non_tie),
            "non_tie_agreement": (choice_a == choice_b) if non_tie else None}


def _check_legal(row, legal):
    legal = sorted(legal)
    root, choice = row["root"], row["choice"]
    _require_root(root)
    if root == "single_legal":
        matches = legal == [choice]
    elif root == "searched":
        matches = sorted(int(action) for action in row["values"]) == legal
    else:
        matches = len(legal) > 1 and choice in legal
    if not matches:
        raise ReplayMismatch(f"Replay legal set differs from the recorded decision at step {row['step']}")


def audit_case(env, case, view, teacher, rows, sampled_steps):
    """Replay one case's recorded choices; rerun the teacher at each sampled step with research_seed + 1."""
    sampled = set(sampled_steps)
    if not sampled or min(sampled) < 0 or max(sampled) >= len(rows):
        raise AuditInputError("Sampled steps lie outside the case's recorded decisions")
    observation, info = env.reset(case)
    results = []
    for row in rows[:max(sampled) + 1]:
        step = row["step"]
        if info.get("phase") == "terminal":
            raise ReplayMismatch(f"Replay reached a terminal state before recorded step {step}")
        legal = view.legal(observation)
        _check_legal(row, legal)
        if step in sampled:
            if row["root"] != "searched":
                raise AuditInputError("Only searched decisions can be audited")
            seed = (row["research_seed"] + 1) % (1 << 64)
            result = entry._decision(env, observation, legal, view, teacher, random.Random(seed), seed)
            if result.root != "searched":
                raise ReplayMismatch(f"Replayed decision at step {step} got no search root ({result.root})")
            results.append({**compare(row, result.choice, result.values), "cpu_seconds": result.cpu_seconds,
                            "simulations": result.simulations, "branch_refusals": result.refusals})
        observation, _, done, truncated, info = env.step(row["choice"])
        if truncated:
            raise ReplayMismatch("Unexpected truncation during replay")
        if done and step != len(rows) - 1:
            raise ReplayMismatch(f"Replay ended at step {step}, before the recorded fight did")
    return results


def summarize_consistency(results):
    n = len(results)
    if not n:
        raise AuditInputError("No audited decisions")
    agreements = sum(result["agree"] for result in results)
    disagreeing = [result for result in results if not result["agree"]]
    non_tie = [result for result in results if result["non_tie_decisions"]]
    return {
        "decisions": n, "agreements": agreements, "top_choice_agreement": agreements / n,
        "tie_aware_agreement": sum(result["tie_aware_agreement"] for result in results) / n,
        "non_tie_decisions": len(non_tie),
        "non_tie_agreement": (sum(result["non_tie_agreement"] for result in non_tie) / len(non_tie)
                              if non_tie else None),
        "mean_value_lost_run_a": sum(result["lost_a"] for result in results) / n,
        "mean_value_lost_run_b": sum(result["lost_b"] for result in results) / n,
        "mean_value_lost_run_a_when_disagreeing": (
            sum(result["lost_a"] for result in disagreeing) / len(disagreeing) if disagreeing else None),
        "mean_value_lost_run_b_when_disagreeing": (
            sum(result["lost_b"] for result in disagreeing) / len(disagreeing) if disagreeing else None),
        "rerun_cpu_seconds_per_decision": sum(result["cpu_seconds"] for result in results) / n,
        "rerun_branch_refusals": sum(result["branch_refusals"] for result in results),
    }


def _audit_job(job):
    case, split, teacher, rows, steps = job
    with entry._fight_env(case, split) as (env, descriptor):
        return audit_case(env, case, entry.View(descriptor), teacher, rows, steps)


def _audit_results(jobs, parallel):
    if parallel == 1:
        yield from map(_audit_job, jobs)
        return
    pool = ProcessPoolExecutor(max_workers=parallel, mp_context=multiprocessing.get_context("spawn"))
    try:
        yield from pool.map(_audit_job, jobs)
    finally:
        pool.shutdown(cancel_futures=True)


def run_consistency(args, output):
    summary_path = args.decisions.parent / "summary.json"
    summary = _load_summary(summary_path, "Teacher run")
    provenance = summary["provenance"]
    if provenance.get("teacher") != args.teacher:
        raise AuditInputError(f"Decisions are from teacher {provenance.get('teacher')}, not {args.teacher}")
    rows = _jsonl(args.decisions)
    by_case = case_decisions(rows)
    sample = sample_decisions(summary, rows, args.sample, args.seed)
    fights = _jsonl(args.decisions.parent / "fights.jsonl")
    check_decisions("Teacher run", summary, _fight_steps("Teacher run", fights), rows, by_case)

    allow_uncalibrated = getattr(args, "allow_uncalibrated", False) is True
    teacher, teacher_sha, _ = entry._teacher(args.teachers, args.teacher, provenance["panel"],
                                             allow_uncalibrated=allow_uncalibrated)
    entry.refuse_value_blend(teacher, "the teacher audit")
    if teacher_sha != provenance["config_sha256"]:
        raise AuditInputError("Teacher config differs from the one that produced the decisions")
    if _file_sha256(args.recipe) != provenance["recipe_sha256"]:
        raise AuditInputError("Recipe differs from the one that produced the decisions")
    from spire_lab import _native
    gym_build = dict(_native.build_info())
    recipe = entry.load_recipe(args.recipe)
    # Exact build parity with the replayed run; the recipe's table may be from any revision of its epoch.
    if not (gym_build.get("revision") == provenance["gym_revision"]
            and accepts_recorded_revision(gym_build.get("revision"), recipe.gym_revision)):
        raise AuditInputError("Native Gym, recipe and decisions name different Gym revisions")
    run_build = provenance.get("gym_build") or {}
    for key in ("revision", "dirty", "source_digest"):
        if gym_build.get(key) != run_build.get(key):
            raise AuditInputError(f"Native Gym build {key} differs from the run's recorded gym_build")
    panel = entry.build_panel(recipe, "selection", kind=provenance["panel"])
    cases = panel["manifest"]["cases"]
    if entry.content_sha256(cases) != provenance["case_manifest_sha256"]:
        raise AuditInputError("Rebuilt panel cases differ from the run's case manifest")
    by_id = {case["case_id"]: case for case in cases}
    absent = sorted(by_case.keys() - by_id.keys())
    if absent:
        raise AuditInputError(f"{len(absent)} decision cases are not in the rebuilt {provenance['panel']} panel")

    steps = defaultdict(list)
    for row in sample:
        steps[row["case_id"]].append(row["step"])
    jobs = [(by_id[case_id], "selection", teacher, by_case[case_id], tuple(steps[case_id]))
            for case_id in sorted(steps)]
    entry.preflight([job[0] for job in jobs], "selection")
    results = [result for case_results in _audit_results(jobs, args.parallel) for result in case_results]
    if len(results) != len(sample):
        raise RuntimeError("Audit returned a different number of decisions than were sampled")

    report = {
        "schema": CONSISTENCY_SCHEMA, **summarize_consistency(results),
        "provenance": {
            "teacher": args.teacher, "config_sha256": teacher_sha, "sample": args.sample, "sample_seed": args.seed,
            "sample_rule": "random.Random(seed).sample of searched rows sorted by (case_id, step)",
            "sample_sha256": entry.content_sha256([[row["case_id"], row["step"]] for row in sample]),
            "rerun_research_seed_rule": "recorded research_seed + 1 modulo 2**64",
            "split": "selection", "panel": provenance["panel"], "audit_only": True,
            "source_summary_sha256": _file_sha256(summary_path),
            "source_decisions_sha256": _file_sha256(args.decisions),
            "source_seed": provenance.get("seed"), "gym_build": gym_build,
            "gym_revision": provenance.get("gym_revision"),
            **{key: provenance.get(key) for key in SHARED_PROVENANCE},
            "parallel": args.parallel, "workers": 1, "gpu_seconds": 0,
            **({"uncalibrated_allowed": True} if allow_uncalibrated else {}),
        },
    }
    _write_json(output, report)
    return report


# --- report ------------------------------------------------------------------------------------

def beats(only_challenger, only_current, alpha=G1_ALPHA):
    """More paired wins on the challenger's side and an exact McNemar p below alpha."""
    return only_challenger > only_current and mcnemar_exact(only_challenger, only_current) < alpha


def g1_test(challenger, current, alpha=G1_ALPHA):
    """Exact McNemar of two teachers' entry outcomes on one panel; censored or escaped cases leave the pair."""
    result = paired({cid: PAIRED_OUTCOME[o] for cid, o in challenger.items()},
                    {cid: PAIRED_OUTCOME[o] for cid, o in current.items()})
    discordant = result["only_a"] - result["only_b"]
    return {
        **result, "alpha": alpha,
        "wins_challenger": result["both_win"] + result["only_a"],
        "wins_current": result["both_win"] + result["only_b"],
        "effect_points": 100 * discordant / result["paired"] if result["paired"] else None,
        "beats": beats(result["only_a"], result["only_b"], alpha),
    }


def choose_teacher(strength):
    """Most selection-panel wins among the candidates; ties to the lower nominal budget, then measured CPU."""
    candidates = {}
    for name in CANDIDATES:
        if name not in strength:
            raise AuditInputError(f"Teacher choice needs the {name} selection run")
        cpu = strength[name]["cpu_seconds_per_searched_decision"]
        if cpu is None:
            raise AuditInputError(f"{name} has no searched decisions to cost")
        candidates[name] = {"wins": strength[name]["wins"], "cpu_seconds_per_searched_decision": cpu}
        candidates[name]["nominal_budget"] = NOMINAL_BUDGET[name]
    chosen = min(candidates, key=lambda name: (-candidates[name]["wins"], NOMINAL_BUDGET[name],
                                               candidates[name]["cpu_seconds_per_searched_decision"],
                                               CANDIDATES.index(name)))
    return {"chosen": chosen, "candidates": candidates,
            "rule": "most selection-panel wins among current, tree-1x and tree-3x; ties to the lower nominal "
                    "budget (current and tree-1x 1x, tree-3x 3x), then the lower selection-panel CPU seconds "
                    "per searched decision, then candidate order"}


def stop_rule(boss_roots):
    """STOP when fewer than half the boss-fight decisions that need a choice get a search root."""
    decisions = sum(count for root, count in boss_roots.items() if root != "single_legal")
    if not decisions:
        raise AuditInputError("Stop rule needs boss-fight decisions with more than one legal action")
    share = boss_roots.get("searched", 0) / decisions
    return {"searched": boss_roots.get("searched", 0), "decisions": decisions, "boss_root_share": share,
            "threshold": STOP_BOSS_ROOT_SHARE, "verdict": "STOP" if share < STOP_BOSS_ROOT_SHARE else "CONTINUE"}


def one_sided_mcnemar(only_control, only_candidate):
    """Exact one-sided McNemar: P(X >= only_control) for X ~ Binomial(n, 1/2), n the discordant pairs."""
    n = only_control + only_candidate
    return sum(math.comb(n, k) for k in range(only_control, n + 1)) / 2 ** n


def v2_panel_test(candidate, control):
    """One panel's v2 eligibility of a candidate's entry outcomes against the control's."""
    if candidate.keys() != control.keys():
        raise AuditInputError("v2 choice runs of one panel cover different cases")
    won = lambda outcome: outcome == "victory"
    pairs = [(won(control[cid]), won(candidate[cid])) for cid in control
             if "escaped" not in (control[cid], candidate[cid])]
    only_control = sum(c and not k for c, k in pairs)
    only_candidate = sum(k and not c for c, k in pairs)
    wins = sum(map(won, candidate.values()))
    control_wins = sum(map(won, control.values()))
    censored = sum(outcome == "censored" for outcome in candidate.values())
    p = one_sided_mcnemar(only_control, only_candidate)
    reasons = []
    if control_wins - wins >= V2_WIN_FLOOR:
        reasons.append("win_floor")
    if only_control > only_candidate and p < V2_ALPHA:
        reasons.append("mcnemar")
    if censored > V2_MAX_CENSORED:
        reasons.append("censored")
    return {"wins": wins, "control_wins": control_wins, "win_deficit": control_wins - wins,
            "paired": len(pairs), "escaped_dropped": len(control) - len(pairs),
            "only_control": only_control, "only_candidate": only_candidate, "p_one_sided": p,
            "censored": censored, "reasons": reasons, "eligible": not reasons}


def _mean(values):
    return sum(values) / len(values) if values else None


def choose_v2(control, candidates, outcomes, losses, shared_base_states=None):
    """Dataset-teacher choice v2.

    outcomes: (teacher, panel) -> {case_id: entry outcome} for the control and every candidate on both
    panels; losses: teacher -> per-fight resource losses over both panels' completed fights, or None
    when its runs lack the resource fields. Candidates are in tie-break order."""
    candidates = list(candidates)
    if not candidates or len(set(candidates)) != len(candidates) or control in candidates:
        raise AuditInputError("v2 choice needs distinct candidates other than the control")
    for name in (control, *candidates):
        absent = [kind for kind in PANELS if (name, kind) not in outcomes]
        if absent:
            raise AuditInputError(f"v2 choice needs {name} runs on both panels; missing {', '.join(absent)}")
    rows = {}
    for name in candidates:
        fights = losses.get(name)
        if not fights:
            raise AuditInputError(f"v2 candidate {name} has no completed fights with resource fields")
        panels = {kind: v2_panel_test(outcomes[name, kind], outcomes[control, kind]) for kind in PANELS}
        rows[name] = {"panels": panels, "eligible": all(p["eligible"] for p in panels.values()),
                      "resource_loss": _mean(fights), "completed_fights": len(fights)}
    eligible = [name for name in candidates if rows[name]["eligible"]]
    best = min((rows[name]["resource_loss"] for name in eligible), default=None)
    band = [name for name in eligible if rows[name]["resource_loss"] <= best + V2_TIE_BAND]
    note = "resource loss pools every completed fight of both panels with equal weight"
    if shared_base_states is not None:
        note += f"; the two panels share {shared_base_states} base states (run and floor), counted on each"
    return {"control": control, "candidate_order": candidates, "candidates": rows,
            "control_resource_loss": _mean(losses.get(control) or []),
            "best_resource_loss": best, "tie_band": V2_TIE_BAND, "within_band": band,
            "chosen": band[0] if band else control, "fell_back_to_control": not band,
            "shared_base_states": shared_base_states, "note": note, "rule": V2_RULE}


def load_panel(path, kind):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest = doc["manifest"]
    if manifest.get("split") != "selection":
        raise AuditInputError(f"{kind} panel document is not a selection-split panel")
    annotations = doc["annotations"]
    cases = {}
    for case in manifest["cases"]:
        cid = case["case_id"]
        if cid in cases or cid not in annotations:
            raise AuditInputError(f"{kind} panel document has a duplicate or unannotated case")
        note = annotations[cid]
        if note["room_kind"] not in KIND_ORDER:
            raise AuditInputError(f"{kind} panel document has room kind {note['room_kind']!r}")
        cases[cid] = {"act": int(note["act"]), "room_kind": note["room_kind"], "level": int(note["level"]),
                      "max_hp": int(case["entry"]["max_hp"]), "run_id": str(note["run_id"]),
                      "floor": int(note["floor"])}
    return {"kind": kind, "panel_sha256": doc["panel_sha256"], "manifest_sha256": doc["manifest_sha256"],
            "states_table_sha256": doc["panel_identity"]["states_table"]["sha256"], "cases": cases,
            "document_sha256": _file_sha256(path)}


def _has_resources(what, fight):
    """Whether a fight row carries the resource fields; a partial or mistyped set is refused."""
    present = [key for key in RESOURCE_FIELDS if key in fight]
    if not present:
        return False
    if len(present) != len(RESOURCE_FIELDS):
        raise AuditInputError(f"{what} has a fight with a partial set of resource fields")
    if any(type(fight[key]) is not int for key in RESOURCE_FIELDS if key != "potion_hp_spent"):
        raise AuditInputError(f"{what} has a fight with a resource field that is not an int")
    spent = fight["potion_hp_spent"]
    if type(spent) is not float or not math.isfinite(spent):
        raise AuditInputError(f"{what} has a fight whose potion_hp_spent resource field is not a finite float")
    if fight["max_hp_start"] <= 0:
        raise AuditInputError(f"{what} has a fight with a resource field max_hp_start that is not positive")
    return True


def load_run(directory, teacher, kind, panel, *, allow_uncalibrated=False):
    """allow_uncalibrated (--choose-v2) admits calibrated false only when the run records uncalibrated_allowed."""
    what = f"{teacher} {kind} run"
    summary_path = Path(directory) / "summary.json"
    summary = _load_summary(summary_path, what)
    provenance = summary["provenance"]
    calibrated = True
    if (allow_uncalibrated and provenance.get("calibrated") is False
            and provenance.get("uncalibrated_allowed") is True):
        calibrated = False
    expected = {"teacher": teacher, "panel": kind, "split": "selection", "calibrated": calibrated,
                "panel_sha256": panel["panel_sha256"], "manifest_sha256": panel["manifest_sha256"]}
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise AuditInputError(f"{what} provenance {key} is {provenance.get(key)!r}, expected {value!r}")

    fights = {}
    resources = set()
    for fight in _jsonl(Path(directory) / "fights.jsonl"):
        resources.add(_has_resources(what, fight))
        outcome = fight["outcome"]
        if outcome not in PAIRED_OUTCOME:
            raise AuditInputError(f"{what} has a fight with unknown outcome {outcome!r}")
        if (outcome == "censored") != (fight.get("censor_reason") is not None):
            raise AuditInputError(f"{what} has a censor reason that does not match its outcome")
        if outcome != "censored" and type(fight.get("hp_after_cleanup")) is not int:
            raise AuditInputError(f"{what} has a completed fight without hp_after_cleanup")
        if fight["case_id"] in fights:
            raise AuditInputError(f"{what} has a case played twice")
        fights[fight["case_id"]] = fight
    if len(resources) > 1:
        raise AuditInputError(f"{what} mixes fights with and without resource fields")
    if fights.keys() != panel["cases"].keys():
        raise AuditInputError(f"{what} cases differ from the {kind} panel document's cases")
    if (len(fights) != summary["cases"]
            or Counter(f["outcome"] for f in fights.values()) != Counter(summary["outcomes"])):
        raise AuditInputError(f"{what} fights do not match its summary")

    rows = _jsonl(Path(directory) / "decisions.jsonl")
    decisions = case_decisions(rows)
    check_decisions(what, summary, {cid: fight["steps"] for cid, fight in fights.items()}, rows, decisions)
    return {"teacher": teacher, "panel": kind, "provenance": provenance, "fights": fights,
            "decisions": decisions, "summary_sha256": _file_sha256(summary_path),
            "resources": resources == {True}}


def load_ppo(path, name, panel):
    summary = json.loads(Path(path).read_text(encoding="utf-8"))
    evaluation = summary["evaluations"]["final"]
    meta = evaluation["summary"]
    if (meta.get("panel_sha256"), meta.get("panel_manifest_sha256")) != (panel["panel_sha256"], panel["manifest_sha256"]):
        raise AuditInputError(f"{name} final evaluation is not on the {panel['kind']} panel document's panel")
    if meta.get("failures") or meta["total"].get("operational_failures"):
        raise AuditInputError(f"{name} final evaluation has operational failures")
    outcomes = {cid: case["outcome"] for cid, case in evaluation["cases"].items()}
    if outcomes.keys() != panel["cases"].keys() or set(outcomes.values()) - set(PPO_OUTCOMES):
        raise AuditInputError(f"{name} final evaluation cases or outcomes do not fit the panel")
    counts = Counter(outcomes.values())
    level0 = [cid for cid, case in panel["cases"].items() if case["level"] == 0]
    return {"cases": len(outcomes), "wins": counts["win"], "deaths": counts["loss"], "escaped": counts["escaped"],
            "censored": counts["incomplete"], "wins_level0": sum(outcomes[cid] == "win" for cid in level0),
            "mean_hp_kept": meta["total"].get("mean_hp_retention"), "summary_sha256": _file_sha256(path)}


def strength_row(run, panel):
    fights = run["fights"]
    counts = Counter(fight["outcome"] for fight in fights.values())
    completed = [(cid, f) for cid, f in fights.items() if f["outcome"] != "censored"]
    kept = [f["hp_after_cleanup"] / panel["cases"][cid]["max_hp"] for cid, f in completed]
    won = [f["hp_after_cleanup"] / panel["cases"][cid]["max_hp"] for cid, f in completed if f["outcome"] == "victory"]
    rows = [row for items in run["decisions"].values() for row in items]
    searched = [row for row in rows if row["root"] == "searched"]
    return {
        "cases": len(fights), "wins": counts["victory"], "deaths": counts["death"], "escaped": counts["escaped"],
        "censored": counts["censored"],
        "wins_level0": sum(f["outcome"] == "victory" for cid, f in fights.items() if panel["cases"][cid]["level"] == 0),
        "mean_hp_kept": sum(kept) / len(kept) if kept else None,
        "mean_hp_kept_on_wins": sum(won) / len(won) if won else None,
        "decisions": len(rows), "searched_decisions": len(searched),
        "cpu_seconds_per_searched_decision": (
            sum(row["cpu_seconds"] for row in searched) / len(searched) if searched else None),
        "fight_cpu_seconds_per_decision": (
            sum(f["cpu_seconds"] for f in fights.values()) / len(rows) if rows else None),
    }


def fight_losses(run):
    """Per completed fight: (HP lost, potion HP spent) over the fight row's starting max HP; None without fields."""
    if not run["resources"]:
        return None
    out = []
    for fight in run["fights"].values():
        if fight["outcome"] == "censored":
            continue
        hp_end = 0 if fight["outcome"] == "death" else fight["hp_after_cleanup"]
        out.append(((fight["hp_start"] - hp_end) / fight["max_hp_start"],
                    fight["potion_hp_spent"] / fight["max_hp_start"]))
    return out


def _top_tie(values):
    means = [float(stat[0]) for stat in values.values()]
    return means.count(max(means)) > 1


def resource_row(run):
    fights = run["fights"]
    censored = Counter(f["censor_reason"] for f in fights.values() if f["outcome"] == "censored")
    completed = [f for f in fights.values() if f["outcome"] != "censored"]
    searched = [row for items in run["decisions"].values() for row in items if row["root"] == "searched"]
    losses = fight_losses(run)
    won = None if losses is None else [f["potions_start"] - f["potions_end"]
                                       for f in completed if f["outcome"] == "victory"]
    return {
        "completed": len(completed), "censored": sum(censored.values()),
        "censored_by_reason": dict(sorted(censored.items())),
        "mean_hp_lost": None if losses is None else _mean([hp for hp, _ in losses]),
        "mean_potion_hp_spent": None if losses is None else _mean([potion for _, potion in losses]),
        "mean_resource_loss": None if losses is None else _mean([hp + potion for hp, potion in losses]),
        "potions_used_per_win": None if won is None else _mean(won),
        "searched_decisions": len(searched),
        "top_tie_share": _mean([_top_tie(row["values"]) for row in searched]),
    }


def root_groups(run, panel):
    groups = defaultdict(Counter)
    for cid, rows in run["decisions"].items():
        case = panel["cases"][cid]
        for row in rows:
            groups[case["act"], case["room_kind"]][row["root"]] += 1
    return groups


def coverage(groups):
    out = {}
    for (act, kind), counts in sorted(groups.items(), key=lambda item: (item[0][0], KIND_ORDER[item[0][1]])):
        total = sum(counts.values())
        attempted = total - counts.get("single_legal", 0)
        out[f"{act}:{kind}"] = {
            "counts": dict(sorted(counts.items())), "decisions": total,
            "root_share": counts.get("searched", 0) / attempted if attempted else None,
            "labelled_share": counts.get("searched", 0) / total if total else None,
        }
    return out


def _shared_provenance(runs):
    shared = {}
    for key in SHARED_PROVENANCE:
        values = {json.dumps(run["provenance"].get(key), sort_keys=True) for run in runs}
        if len(values) != 1:
            raise AuditInputError(f"Teacher runs disagree on {key}")
        shared[key] = runs[0]["provenance"].get(key)
    _check_run_builds(runs, shared["rules_epoch"])
    return shared


def _check_run_builds(runs, epoch):
    """Each run's gym_revision is in the shared rules epoch; runs of one revision share one gym_build.

    Runs of a single revision are accepted as before. Several revisions are accepted only when
    each is registered under ``epoch``; a registered revision must always be under ``epoch``.
    """
    by_revision = {}
    for run in runs:
        provenance = run["provenance"]
        key = json.dumps(provenance.get("gym_revision"), sort_keys=True)
        by_revision.setdefault(key, set()).add(json.dumps(provenance.get("gym_build"), sort_keys=True))
    for key, builds in by_revision.items():
        revision = json.loads(key)
        contract = CONTRACTS_BY_REVISION.get(revision) if type(revision) is str else None
        if ((contract is None and len(by_revision) > 1)
                or (contract is not None and (epoch is None or contract.rules_epoch != epoch))):
            raise AuditInputError(f"Teacher runs disagree on gym_revision: {revision!r} is not a Gym revision "
                                  f"of the runs' rules epoch {epoch!r}")
        if len(builds) != 1:
            raise AuditInputError(f"Teacher runs of Gym revision {revision!r} disagree on gym_build")


def _stop_for(runs, panels, teacher):
    """The stop rule over one teacher's boss-fight decisions on every panel given."""
    boss_roots = Counter()
    panels_used = []
    for (name, kind), run in runs.items():
        if name == teacher:
            panels_used.append(kind)
            for (_, room_kind), counts in root_groups(run, panels[kind]).items():
                if room_kind == "boss":
                    boss_roots.update(counts)
    return {"teacher": teacher, "panels": sorted(panels_used, key=PANELS.index), **stop_rule(boss_roots)}


def shared_base_states(panels):
    """Base states (run and floor) that both panels draw cases from."""
    if not all(kind in panels for kind in PANELS):
        return None
    states = [{(case["run_id"], case["floor"]) for case in panels[kind]["cases"].values()} for kind in PANELS]
    return len(states[0] & states[1])


def build_report(run_specs, panel_specs, ppo_specs=(), run_states=None, v2=None):
    """v2: None, or {"control": NAME, "candidates": [NAME, ...]} for the dataset-teacher choice v2."""
    panels = {}
    for kind, path in panel_specs:
        if kind in panels:
            raise AuditInputError(f"Panel {kind} given twice")
        panels[kind] = load_panel(path, kind)
    runs = {}
    for teacher, kind, directory in run_specs:
        if (teacher, kind) in runs:
            raise AuditInputError(f"Run {teacher}:{kind} given twice")
        if kind not in panels:
            raise AuditInputError(f"Run {teacher}:{kind} needs --panel {kind}:FILE")
        runs[teacher, kind] = load_run(directory, teacher, kind, panels[kind], allow_uncalibrated=v2 is not None)
    missing = [name for name in CANDIDATES if (name, "selection") not in runs]
    if missing and v2 is None:
        raise AuditInputError(f"Selection runs are required for {', '.join(missing)}")
    shared = _shared_provenance(list(runs.values()))

    strength = {kind: {} for kind in panels}
    roots = {kind: {} for kind in panels}
    resources = {kind: {} for kind in panels}
    for (teacher, kind), run in sorted(runs.items(), key=lambda item: (PANELS.index(item[0][1]), teacher_order(item[0][0]))):
        strength[kind][teacher] = strength_row(run, panels[kind])
        roots[kind][teacher] = coverage(root_groups(run, panels[kind]))
        resources[kind][teacher] = resource_row(run)
    teachers = {teacher for teacher, _ in runs}
    ppo = {}
    for name, kind, path in ppo_specs:
        if kind not in panels:
            raise AuditInputError(f"PPO {name}:{kind} needs --panel {kind}:FILE")
        if name in TEACHERS or name in teachers or name in strength[kind]:
            raise AuditInputError(f"PPO name {name} is a teacher name or given twice on {kind}")
        strength[kind][name] = ppo[name, kind] = load_ppo(path, name, panels[kind])

    outcomes = {key: {cid: f["outcome"] for cid, f in run["fights"].items()} for key, run in runs.items()}
    report = {"schema": REPORT_SCHEMA, "strength": strength, "roots": roots}
    if not missing:
        tests = {name: g1_test(outcomes[name, "selection"], outcomes["current", "selection"]) for name in CHALLENGERS}
        boss = {name: g1_test(outcomes[name, "boss"], outcomes["current", "boss"])
                for name in CHALLENGERS if (name, "boss") in runs and ("current", "boss") in runs}
        choice = choose_teacher(strength["selection"])
        report.update({
            "g1": {"tests": tests, "verdict": "PASS" if any(t["beats"] for t in tests.values()) else "FAIL",
                   "rule": "tree-1x and tree-3x each against current on the selection panel; exact two-sided McNemar; "
                           "a case censored or escaped on either side is dropped; beats = more paired wins and p < 0.025",
                   "boss_panel": boss},
            "teacher_choice": choice,
            "stop_rule": _stop_for(runs, panels, choice["chosen"]),
        })
    report["resources"] = resources
    if v2 is not None:
        names = [v2["control"], *v2["candidates"]]
        losses = {}
        for name in names:
            pooled = [fight_losses(runs[name, kind]) for kind in PANELS if (name, kind) in runs]
            losses[name] = None if None in pooled else [hp + potion for fights in pooled for hp, potion in fights]
        choice_v2 = choose_v2(v2["control"], v2["candidates"],
                              {key: value for key, value in outcomes.items() if key[0] in names},
                              losses, shared_base_states(panels))
        choice_v2["stop_rule"] = _stop_for(runs, panels, choice_v2["chosen"])
        report["v2_choice"] = choice_v2
    report.update({
        "provenance": {
            **shared,
            "panels": {kind: {key: panel[key] for key in ("panel_sha256", "manifest_sha256", "document_sha256")}
                       for kind, panel in panels.items()},
            "runs": {f"{teacher}:{kind}": {"config_sha256": run["provenance"].get("config_sha256"),
                                           **{key: run["provenance"].get(key) for key in RUN_BUILD_PROVENANCE},
                                           "seed": run["provenance"].get("seed"),
                                           "summary_sha256": run["summary_sha256"],
                                           "calibrated": run["provenance"].get("calibrated"),
                                           "uncalibrated_allowed": run["provenance"].get("uncalibrated_allowed") is True}
                     for (teacher, kind), run in runs.items()},
            "ppo": {f"{name}:{kind}": row["summary_sha256"] for (name, kind), row in ppo.items()},
            "hp_kept": "hp_after_cleanup / case starting max HP over completed fights; PPO: summary mean_hp_retention",
            "resources": "signed means over completed fights, over the fight row's max_hp_start: HP lost "
                         "(hp_start - hp_after_cleanup, a death counting 0 after), potion HP spent "
                         "(potion_hp_spent at the entry's reference prices) and their sum, resource loss; "
                         "potions used per won fight (potions_start - potions_end); top_tie_share of searched "
                         "decisions; null for runs recorded without the resource fields",
            "claim": "simulator panels of reconstructed public-run states; no original-game transfer claim",
        },
    })
    if run_states is not None:
        data = Path(run_states).read_bytes()
        digest = sha256(data).hexdigest()
        if any(panel["states_table_sha256"] != digest for panel in panels.values()):
            raise AuditInputError("Run-states table is not the panels' states table")
        recorded = recorded_wins(json.loads(data)["states"])
        level0 = {}
        for kind, panel in panels.items():
            cases = [case for case in panel["cases"].values() if case["level"] == 0]
            try:
                wins = sum(recorded[case["run_id"], case["floor"]] for case in cases)
            except KeyError:
                raise AuditInputError(f"Run-states table lacks a {kind} panel level-0 fight") from None
            level0[kind] = {"cases": len(cases), "wins": wins}
        report["baalorlord_level0"] = level0
        report["provenance"]["run_states_sha256"] = digest
    return report


def _fmt(value, digits=3):
    if value is None:
        return "-"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def _row(cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def render(report):
    row = _row
    out = []
    for kind, rows in report["strength"].items():
        out += [f"Strength against budget, {kind} panel:",
                row(["Player", "cases", "wins", "deaths", "escaped", "censored", "L0 wins", "HP kept",
                     "HP kept (wins)", "CPU s / searched decision", "fight CPU s / decision"]),
                row(["---"] * 11)]
        for name, r in rows.items():
            out.append(row([name, r["cases"], r["wins"], r["deaths"], r["escaped"], r["censored"],
                            r["wins_level0"], _fmt(r["mean_hp_kept"]), _fmt(r.get("mean_hp_kept_on_wins")),
                            _fmt(r.get("cpu_seconds_per_searched_decision")),
                            _fmt(r.get("fight_cpu_seconds_per_decision"))]))
        if kind in report.get("baalorlord_level0", {}):
            level0 = report["baalorlord_level0"][kind]
            out.append(f"Baalorlord recorded level-0 wins: {level0['wins']} of {level0['cases']}.")
        out.append("")
    for kind, rows in report.get("resources", {}).items():
        out += [f"Resources, {kind} panel (signed means over completed fights, per starting max HP):",
                row(["Teacher", "completed", "censored", "HP lost", "potion HP spent", "resource loss",
                     "potions used / win", "top-tie share"]),
                row(["---"] * 8)]
        for name, r in rows.items():
            reasons = ", ".join(f"{reason} {count}" for reason, count in r["censored_by_reason"].items())
            out.append(row([name, r["completed"], f"{r['censored']} ({reasons})" if reasons else r["censored"],
                            _fmt(r["mean_hp_lost"]), _fmt(r["mean_potion_hp_spent"]),
                            _fmt(r["mean_resource_loss"]), _fmt(r["potions_used_per_win"]),
                            _fmt(r["top_tie_share"])]))
        out.append("")
    for kind, teachers in report["roots"].items():
        for teacher, groups in teachers.items():
            table = {tuple(int(p) if p.isdigit() else p for p in key.split(":")): group["counts"]
                     for key, group in groups.items()}
            out += root_table(f"Root outcomes, {teacher} on the {kind} panel (shares of decisions with a root attempt):",
                              table, "Act / kind")
            out += [f"Label coverage, {teacher} on the {kind} panel (searched share of all decisions):",
                    row(["Act / kind", "decisions", "labelled"]), row(["---"] * 3)]
            out += [row([key.replace(":", " "), group["decisions"], _fmt(group["labelled_share"])])
                    for key, group in groups.items()]
            out.append("")
    if "g1" in report:
        out += render_g1(report)
    if "v2_choice" in report:
        out += render_v2(report["v2_choice"])
    return "\n".join(out)


def _stop_line(stop):
    return (f"Stop rule ({stop['teacher']}, panels {', '.join(stop['panels'])}): boss_root_share "
            f"{stop['boss_root_share']:.4f} ({stop['searched']} of {stop['decisions']}) -> {stop['verdict']}.")


def render_g1(report):
    row = _row
    out = []
    g1 = report["g1"]
    out += ["G1 (selection panel, exact McNemar, alpha 0.025 each):",
            row(["Challenger", "paired", "excluded", "only challenger", "only current", "wins challenger",
                 "wins current", "effect (points)", "p", "beats"]), row(["---"] * 10)]
    for section, tests in (("", g1["tests"]), (" (boss panel, not used)", g1["boss_panel"])):
        for name, t in tests.items():
            out.append(row([name + section, t["paired"], t["excluded"], t["only_a"], t["only_b"], t["wins_challenger"],
                            t["wins_current"], _fmt(t["effect_points"], 1), f"{t['p']:.4g}", t["beats"]]))
    choice, stop = report["teacher_choice"], report["stop_rule"]
    out += [f"G1 verdict: {g1['verdict']}.", "",
            f"Teacher choice: {choice['chosen']} ({choice['rule']}).",
            _stop_line(stop),
            "Paired cases: " + ", ".join(f"{name} {t['paired']}" for name, t in g1["tests"].items())
            + ". At these sizes, differences below about 4-5 percentage points read as no difference."]
    return out


def render_v2(choice):
    row = _row
    out = ["", f"Dataset-teacher choice v2 (control {choice['control']}; candidates in tie-break order: "
               f"{', '.join(choice['candidate_order'])}):",
           row(["Candidate", "panel", "wins", "control wins", "deficit", "only control", "only candidate",
                "escaped dropped", "one-sided p", "censored", "ineligible by"]),
           row(["---"] * 11)]
    for name, candidate in choice["candidates"].items():
        for kind, t in candidate["panels"].items():
            out.append(row([name, kind, t["wins"], t["control_wins"], t["win_deficit"], t["only_control"],
                            t["only_candidate"], t["escaped_dropped"], f"{t['p_one_sided']:.4g}", t["censored"],
                            ", ".join(t["reasons"]) or "-"]))
    out += ["", row(["Candidate", "eligible", "resource loss (both panels)", "completed fights"]), row(["---"] * 4)]
    out += [row([name, c["eligible"], _fmt(c["resource_loss"], 4), c["completed_fights"]])
            for name, c in choice["candidates"].items()]
    fallback = " (no candidate eligible; fell back to the control)" if choice["fell_back_to_control"] else ""
    out += [f"Control {choice['control']} resource loss: {_fmt(choice['control_resource_loss'], 4)}.",
            f"Chosen dataset teacher (v2): {choice['chosen']}{fallback}.",
            f"Rule: {choice['rule']}.", f"Note: {choice['note']}.", _stop_line(choice["stop_rule"])]
    return out


# --- command line ------------------------------------------------------------------------------

def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _split_spec(text, count, what):
    parts = text.split(":", count - 1)
    if len(parts) != count or not all(parts):
        raise argparse.ArgumentTypeError(f"expected {what}")
    return parts


def _run_spec(text):
    teacher, panel, path = _split_spec(text, 3, "TEACHER:PANEL:DIR")
    if panel not in PANELS:
        raise argparse.ArgumentTypeError(f"PANEL must be one of {PANELS}")
    return teacher, panel, Path(path)


def _panel_spec(text):
    panel, path = _split_spec(text, 2, "PANEL:FILE")
    if panel not in PANELS:
        raise argparse.ArgumentTypeError(f"PANEL must be one of {PANELS}")
    return panel, Path(path)


def _ppo_spec(text):
    name, panel, path = _split_spec(text, 3, "NAME:PANEL:SUMMARY")
    if panel not in PANELS:
        raise argparse.ArgumentTypeError(f"PANEL must be one of {PANELS}")
    return name, panel, Path(path)


def _output(parser, path):
    output = (_ROOT / path).resolve()
    if not output.is_relative_to((_ROOT / "artifacts").resolve()):
        parser.error("--output must resolve under artifacts/")
    expected = os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT")
    if expected and not output.is_relative_to(Path(expected).resolve()):
        parser.error("--output must be inside SPIRE_LEARN_RUNNER_OUTPUT")
    if output.exists() or output.is_symlink():
        parser.error("--output already exists")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    consistency = commands.add_parser("consistency", help="replay and re-search sampled decisions (native Gym)")
    consistency.add_argument("--decisions", type=Path, required=True,
                             help="decisions.jsonl of a finished selection-split teacher run (summary.json beside it)")
    consistency.add_argument("--sample", type=entry._positive, default=2000)
    consistency.add_argument("--seed", type=int, required=True, help="sample seed")
    consistency.add_argument("--teacher", required=True, help="teacher name the run's provenance records")
    consistency.add_argument("--teachers", type=Path, required=True, help="teachers.json the run used")
    consistency.add_argument("--recipe", type=Path, required=True, help="recipe the run used")
    consistency.add_argument("--parallel", type=entry._positive, default=1)
    consistency.add_argument("--output", type=Path, required=True, help="aggregate JSON under artifacts/")
    consistency.add_argument("--allow-uncalibrated", action="store_true",
                             help="replay a teacher marked uncalibrated (recorded in provenance)")

    report = commands.add_parser("report", help="aggregate teacher runs: strength, roots, G1, choice, stop rule",
                                 description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    report.add_argument("--run", action="append", type=_run_spec, required=True, metavar="TEACHER:PANEL:DIR")
    report.add_argument("--panel", action="append", type=_panel_spec, required=True, metavar="PANEL:FILE")
    report.add_argument("--ppo", action="append", type=_ppo_spec, default=[], metavar="NAME:PANEL:SUMMARY")
    report.add_argument("--run-states", type=Path, metavar="FILE")
    report.add_argument("--choose-v2", action="store_true",
                        help="add the dataset-teacher choice v2; admits runs that record uncalibrated_allowed")
    report.add_argument("--v1-control", metavar="NAME", help="v2 choice control teacher (with --choose-v2)")
    report.add_argument("--candidate", action="append", default=[], metavar="NAME",
                        help="v2 choice candidate, repeatable; the order is the tie-break order")
    report.add_argument("--output", type=Path, required=True, help="aggregate JSON under artifacts/")
    args = parser.parse_args(argv)

    if args.command == "report":
        if args.choose_v2 and (args.v1_control is None or not args.candidate):
            parser.error("--choose-v2 needs --v1-control and at least one --candidate")
        if not args.choose_v2 and (args.v1_control is not None or args.candidate):
            parser.error("--v1-control and --candidate need --choose-v2")
    output = _output(parser, args.output)
    if args.command == "consistency":
        if not 0 <= args.seed < 1 << 64:
            parser.error("--seed must be an unsigned 64-bit integer")
        args.decisions, args.teachers, args.recipe = (_ROOT / path for path in (args.decisions, args.teachers, args.recipe))
        print(json.dumps(run_consistency(args, output), sort_keys=True))
        return 0
    result = build_report(
        [(teacher, panel, _ROOT / path) for teacher, panel, path in args.run],
        [(panel, _ROOT / path) for panel, path in args.panel],
        [(name, panel, _ROOT / path) for name, panel, path in args.ppo],
        None if args.run_states is None else _ROOT / args.run_states,
        {"control": args.v1_control, "candidates": args.candidate} if args.choose_v2 else None,
    )
    _write_json(output, result)
    print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
