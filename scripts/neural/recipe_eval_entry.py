#!/usr/bin/env python3
"""Evaluate one distilled student, or one search teacher, on a run-sourced panel: RS-256, RS-129 or RS-129-smoke
(the pinned Gym, CPU).

    recipe_eval_entry.py --manifest RS_MANIFEST --student DIR --out DIR [--kinds K,...]
    recipe_eval_entry.py --manifest RS_MANIFEST --teacher NAME --teachers FILE [--allow-uncalibrated] --seed N
                         --out DIR [--parallel N] [--kinds K,...]

``RS_MANIFEST`` is the ``rs-eval`` run-cases manifest (``run_cases.build_rs_panel`` or ``build_rs129_panel``); every
shard is loaded with ``run_cases.load_shard(..., role="rs-eval")``, which verifies every file and record SHA and each
case's pinned identity and reset seed. The evaluator dispatches on the manifest's ``panel``: an RS-256 case's panel
index is its run number, an RS-129 (or smoke) case's is its annotation's, and the panel must cover indices
``0 .. size-1`` once each; every summary records the loaded ``panel``. ``DIR`` is a finished ``distill_train_entry``
output, resolved as ``full_run_entry.resolve_student`` does (``student_eval_entry.load_student``
against the student-eval template, three value heads), the same resolution the full-run harness used to record RS-256.
``--student`` is the raw text: in a registry epoch it reaches the verified reader unchanged (an alias is refused), and
the actor loads the chosen checkpoint with ``expected_checkpoint_sha256``, the digest ``load_student`` verified.

Every case is played once, in panel order, on a one-entry ``StandardCombatEnv`` (compact view, partition
``selection``) that loads the case's run record (a Gym input only) and resets at the case's pinned seed. The student
plays every move by reflex argmax (``CheckpointPlayer(deterministic=True)``; a single legal action is played
directly). Caps: ``TURN_CAP`` actions in one public turn and ``FIGHT_CAP`` in one fight, as ``student_eval_entry``; a
capped fight is ``incomplete`` with its censor reason. A committed live step's Capacity fault (user Ruling 2,
``censor.scalar_step_censor``; in teacher mode ``play_fight``'s, an ``issued_combat_cards`` bound included when its
slot status shows the commit) is ``incomplete`` too, with ``censor_reason`` ``capacity`` or ``issued_combat_cards`` and
its ``censor_detail``; summaries add ``censored_by_reason`` and ``censored_by_detail``. Outcomes use the panel
evaluation's words: ``win``, ``loss``, ``escaped``, ``incomplete``. Other Gym faults, contract errors and illegal
moves are errors, never losses: the call stops,
nothing is retried and no ``summary.json`` is written; rerun into a fresh ``--out``. Any Gym or player error of a
record-backed env (load, reset, steps, close) keeps only its type, operation, shard, local index and case id
(``distill_label_entry.RecordFault``); the evaluator's own refusals (``RecipeEvalError``, ``PlayFault``) keep their
text. The manifest is read once (its SHA, content and every shard's load share that byte snapshot), and only its
allowlisted identity fields are copied (``distill_label_entry.RUN_CASES_IDENTITY``).

``summary.json`` (schema ``spire-learn-recipe-eval-v1``, written last) holds, at top level, the panel manifest SHA,
the checkpoint SHA (the digest of the chosen checkpoint's bytes ``load_student`` verified, the one the actor loads; in a
historical epoch the chosen directory's ``checkpoint_sha256``, as the full-run harness records it), the learner and Gym
revisions and the learner dirty flag; per case (keyed by case id) the
outcome, terminal and censor reasons, steps and HP and potion fields; per case ``timings`` (load: env construction,
i.e. recipe admission and prefix replay; reset; fight, which includes its reset; CPU and wall seconds as plain
numbers); and provenance. It never holds a reset seed, record bytes, a record seed or a run seed: the manifest SHA
binds the panel's seeds and records.

``--kinds boss,elite`` plays only the cases whose public annotation kind (``annotations.json``, read once and checked
against the manifest's ``annotations_sha256``) is listed; the whole panel is still loaded and verified. A filtered
evaluation is not an RS-256 result for G5: its summary has schema ``spire-learn-recipe-eval-v2``. Kind and act are read
and required only in teacher mode or with ``--kinds``; the unfiltered student path needs no more of the annotations
than ``run_cases.load_shard`` checks.

Every v2 row (teacher, or filtered student) adds ``deck_cards``: the player's permanent deck at the pinned reset, read
from the public observation's ``permanent_cards`` rows (the Standard combat view's master deck) as ``{card id: count}``
sorted by card id, never row order. v2 ``timing`` replaces v1's ``cpu_seconds`` (the driver process only, which with
spawned workers excludes the fights) by ``driver_cpu_seconds`` (the driver outside the cases), ``worker_cpu_seconds``
(each case's load and fight CPU, the fight including its reset and searches, summed over cases where they ran) and
``total_cpu_seconds`` (their sum). v1 keeps its fields and their meaning.

Search-teacher mode (the boss-wall probe, ``--teacher``): each selected case is played once by the named teacher of
``--teachers`` (``search_teacher_entry._teacher``; an uncalibrated teacher needs ``--allow-uncalibrated``), through the
labeller's machinery: ``search_teacher_entry._fight_env(records=)`` (the vector and standalone envs, both loading the
case's record) and ``search_teacher_entry.play_fight`` with the teacher's own move at every decision. Research seeds
follow ``distill_label_entry``: the fight's seed is ``research_seed(seed, shard index, local)`` and decision ``k``'s is
``(fight seed * FIGHT_CAP + k) mod 2**64``, so a case's moves do not depend on the filter, the order or ``--parallel``
(spawned worker processes, as the labeller). Caps and outcome words are the student's (``play_fight``'s ``step_cap`` is
reported as ``fight_cap``). A fault is an error, never a loss: a worker's failure stops the call as a ``WorkerFault``
naming the shard, local index and case id; for a Gym or teacher error the message is withheld (a run record was held),
while the evaluator's own refusals keep their text. No summary is written. The summary (schema
``spire-learn-recipe-eval-v2``, ``player`` ``teacher``) records the teacher name, its config SHA-256, the teachers-file
SHA-256 (of the one byte snapshot that was parsed) and ``--seed`` in place of the checkpoint SHA, with everything else
of v1 but ``timing.cpu_seconds``; each case adds its public kind and act, ``deck_cards``, its searched, single-legal and
refused decision counts, simulations and branch refusals, and its timings add the searched decisions' CPU seconds.
A root a search branch's Capacity or ``issued_combat_cards`` fault refused counts as a refused decision and under
the case's and the summary's ``branch_censor_refusals`` (by ``capacity:<group>`` or ``issued_combat_cards``), never in
its Gym ``refusals``. No
per-decision research seed is written. Every teacher summary adds ``search_payload_sha256`` (each searched decision's
canonical payload, in panel then decision order, carried back in the worker results) and ``memory_evidence`` (the
entry's cgroup, its ``memory.peak`` and the ``oom_kill`` increase since start-up). A value-blend teacher's adds
``value_blend`` (``search_teacher_entry.value_blend_summary``): its model loads once per worker, in the worker
initializer, never charged to a case or decision. If the worker pool breaks, ``main`` writes ``resource-failure.json``
in ``--out`` and exits non-zero. ``--exclusive-output`` creates ``--out`` with an exclusive mkdir (its parent must
exist) and writes its ``launch.json`` before any result.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
from collections.abc import Callable, Mapping
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys
from time import perf_counter, process_time

_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]

from scripts.neural import distill_label_entry as label
from scripts.neural import search_teacher_entry as entry
from spire_learn.neural import censor as fault_censors
from spire_learn.neural import run_cases
from spire_learn.neural.config import model_config_hash_payload
from spire_learn.neural.gym_contracts import require_epoch
from spire_learn.neural.run_evidence import MemoryEvidence
from spire_learn.neural.scenario_support import json_value
from spire_learn.neural.search_value_blend import ValueBlendConfig, search_payload_sha256
from spire_learn.neural.search_view import BRANCH_REFUSAL_ROOTS, View
from spire_learn.neural.worker_faults import WorkerFault

SCHEMA = "spire-learn-recipe-eval-v1"  # a student over the whole panel (G5's RS-256 input), unchanged
SCHEMA_V2 = "spire-learn-recipe-eval-v2"  # a search teacher, or any kinds-filtered evaluation
SUMMARY = "summary.json"
FIGHT_CAP = 1024  # actions in one fight (student_eval_entry.FIGHT_CAP)
TURN_CAP = 500  # actions in one public turn (student_eval_entry.TURN_CAP)
OUTPUT_ROOT = Path("artifacts/development/neural-combat")
_ENTRY = "scripts/neural/recipe_eval_entry.py"
OUTCOMES = {"victory": "win", "death": "loss", "escaped": "escaped"}
OUTCOME_WORDS = ("win", "loss", "escaped", "incomplete")
_RS_CASE_ID = re.compile(r"rs256/run-([0-9]{3,})/fight-[0-9]{3,}")
_RS129_CASE_IDS = {run_cases.RS129_PANEL: re.compile(r"rs129/run-([0-9]{3,})/fight-[0-9]{3,}"),
                   run_cases.RS129_SMOKE_PANEL: re.compile(r"rs129s/run-([0-9]{3,})/fight-[0-9]{3,}")}
TIMING_FIELDS = ("load_cpu_seconds", "load_wall_seconds", "reset_cpu_seconds", "reset_wall_seconds",
                 "fight_cpu_seconds", "fight_wall_seconds")
TEACHER_TIMING_FIELDS = (*TIMING_FIELDS, "search_cpu_seconds")
# play_fight's censor reasons in this evaluator's words; a committed step's fault censor (user Ruling 2) keeps its own.
_CENSORS = {"step_cap": "fight_cap", "turn_cap": "turn_cap",
            **{reason: reason for reason in fault_censors.FAULT_CENSOR_REASONS}}
RESEARCH_SEED_RULE = ("fight: distill_label_entry.research_seed(seed, shard index, local) = H(seed, shard index, "
                      "local); decision k: (fight seed * fight_cap + k) mod 2**64")


def _censor_tallies(cases: Mapping) -> dict:
    """The summary's ``censored_by_reason`` and ``censored_by_detail`` (``censor.tallies``) over the case rows."""
    return fault_censors.tallies(row for row in cases.values() if row.get("censor_reason") is not None)


class RecipeEvalError(ValueError):
    """An rs-eval panel (RS-256, RS-129 or RS-129-smoke), student or Gym this evaluator may not use."""


class PlayFault(RuntimeError):
    """The evaluator's own invariant failed during a fight (a fault, never a loss); its text holds no Gym content."""


# --- the panel ---------------------------------------------------------------------------------------------------

def check_kinds(kinds) -> tuple[str, ...] | None:
    """A kinds filter as a sorted tuple of distinct ``run_cases.FIGHT_KINDS`` (None: no filter)."""
    if kinds is None:
        return None
    kinds = tuple(kinds)
    if not kinds or len(set(kinds)) != len(kinds) or any(kind not in run_cases.FIGHT_KINDS for kind in kinds):
        raise RecipeEvalError(f"kinds must be distinct names from {', '.join(run_cases.FIGHT_KINDS)}")
    return tuple(sorted(kinds))


def _annotations(manifest: Path, block: Mapping) -> dict:
    """A shard's ``annotations.json``, read once and checked against the manifest's ``annotations_sha256``."""
    path = manifest.parent / "shards" / block["name"] / "annotations.json"
    data = run_cases._read_verified(path, block.get("annotations_sha256"), "annotations.json")
    try:
        notes = json.loads(data)
    except ValueError:
        raise RecipeEvalError(f"the annotations of {block['name']} are not JSON") from None
    if not isinstance(notes, dict):
        raise RecipeEvalError(f"the annotations of {block['name']} are not an object")
    return notes


def _panel_rules(panel: str) -> tuple[re.Pattern, Callable[[int], int], int]:
    """An rs-eval panel's case-id pattern, reset-seed function and size, read when called. ``parse_manifest`` has
    already refused any other panel."""
    if panel == run_cases.RS256_PANEL:
        return _RS_CASE_ID, run_cases.rs_reset_seed, run_cases.RS_PANEL_SIZE
    if panel == run_cases.RS129_PANEL:
        return _RS129_CASE_IDS[panel], run_cases.rs129_reset_seed, run_cases.RS129_SIZE
    if panel == run_cases.RS129_SMOKE_PANEL:
        return (_RS129_CASE_IDS[panel], lambda i: run_cases.rs129_reset_seed(i, smoke=True),
                sum(row[3] for row in run_cases.RS129_SMOKE_QUOTAS))
    raise RecipeEvalError("the manifest names no rs-eval panel this evaluator plays")


def _annotated_index(notes: Mapping, case, block_name: str, local: int) -> int:
    """An RS-129 case's panel index: its verified annotation's, never its run number."""
    note = notes.get(case.entry_id)
    panel_index = note.get("panel_index") if isinstance(note, dict) else None
    if type(panel_index) is not int:
        raise RecipeEvalError(f"case {local} of {block_name} has no panel index annotation")
    return panel_index


def _public_kind(notes: Mapping, case, block_name: str, local: int, panel_index: int) -> tuple[str, int]:
    """The case's public annotation kind and act (refused by position, never echoing a value)."""
    note = notes.get(case.entry_id)
    kind = note.get("kind") if isinstance(note, dict) else None
    act = note.get("act") if isinstance(note, dict) else None
    if (kind not in run_cases.FIGHT_KINDS or type(act) is not int or not 1 <= act <= 4
            or note.get("panel_index") != panel_index):
        raise RecipeEvalError(f"case {local} of {block_name} has no public kind, act and panel index annotation")
    return kind, act


def load_panel(manifest: Path, kinds=None, *, expected_epoch: str, annotate: bool = False,
               manifest_bytes: bytes | None = None) -> dict:
    """The ``rs-eval`` manifest of rules epoch ``expected_epoch`` (RS-256, RS-129 or RS-129-smoke, dispatched on its
    ``panel``) and its cases as plain jobs in panel order, every shard verified by ``load_shard``.

    The manifest is read once: its SHA, its parsed content and every shard's load come from that one byte snapshot
    (``manifest_bytes``, when the caller already read it to check the header).
    The whole panel is loaded and checked; ``kinds`` (``check_kinds``) then keeps only the cases of those public
    annotation kinds. Each case's public kind and act are read, and required, only when ``annotate`` (teacher mode) or
    ``kinds`` is given: the unfiltered student path asks nothing more of the annotations than ``load_shard`` does.
    An RS-256 case's panel index is its run number; an RS-129 (or smoke) case's is always its annotation's, and no
    source run may give the panel two cases (across every shard, before the filter). Either way each case must reset
    at its panel's pinned seed for that index, and the panel must cover indices ``0 .. size-1`` exactly once.
    Returns ``data`` (the manifest), ``sha256``, ``identity`` (the allowlisted identity), ``panel`` (the manifest's),
    ``panel_cases`` (the whole panel's case count), ``kinds``, ``annotated`` and ``jobs``: ``case_id``, ``entry``,
    ``environment_seed`` and ``record`` (Gym inputs), ``shard``, ``shard_index``, ``local``, ``panel_index`` and, when
    annotated, ``kind`` and ``act``.
    """
    kinds = check_kinds(kinds)
    annotate = bool(annotate) or kinds is not None
    manifest = Path(manifest).resolve()
    raw = manifest.read_bytes() if manifest_bytes is None else manifest_bytes
    data = run_cases.parse_manifest(raw, manifest, role=run_cases.RS_ROLE, expected_epoch=expected_epoch)
    identity = label.run_cases_identity(data["identity"])
    name = data["panel"]
    case_ids, reset_seed, size = _panel_rules(name)
    by_run = name == run_cases.RS256_PANEL
    jobs, runs = [], set()
    for block in data["shards"]:
        cases = run_cases.load_shard(manifest, block["name"], role=run_cases.RS_ROLE, expected_epoch=expected_epoch,
                                     manifest_bytes=raw)
        notes = _annotations(manifest, block) if annotate or not by_run else None
        for local, case in enumerate(cases):
            match = case_ids.fullmatch(case.case_id)
            if match is None or case.record is None:
                raise RecipeEvalError(f"case {local} of {block['name']} is not an {name} recipe case")
            if not by_run:  # one case per source run (RS-256's run number is its panel index, checked below)
                if int(match[1]) in runs:
                    raise RecipeEvalError(f"case {local} of {block['name']} repeats an {name} source run")
                runs.add(int(match[1]))
            panel_index = int(match[1]) if by_run else _annotated_index(notes, case, block["name"], local)
            if case.environment_seed != reset_seed(panel_index):
                raise RecipeEvalError(f"case {local} of {block['name']} does not carry its pinned reset seed")
            job = {"case_id": case.case_id, "entry": json_value(case.entry),
                   "environment_seed": case.environment_seed, "record": case.record,
                   "shard": block["name"], "shard_index": block["index"], "local": local, "panel_index": panel_index}
            if annotate:
                job["kind"], job["act"] = _public_kind(notes, case, block["name"], local, panel_index)
            jobs.append(job)
    indices = sorted(job["panel_index"] for job in jobs)
    if indices != list(range(size)) or len(jobs) != data["counts"]["fights"]["total"]:
        raise RecipeEvalError(f"the {name} manifest does not cover {'run' if by_run else 'panel'} indices "
                              f"0..{size - 1} exactly once")
    selected = [job for job in jobs if kinds is None or job["kind"] in kinds]
    if not selected:
        raise RecipeEvalError(f"no {name} case has a kind in {', '.join(kinds)}")
    return {"data": data, "sha256": hashlib.sha256(raw).hexdigest(), "identity": identity, "panel": name,
            "panel_cases": len(jobs), "kinds": kinds, "annotated": annotate,
            "jobs": sorted(selected, key=lambda job: job["panel_index"])}


# --- the deck at the pinned reset ---------------------------------------------------------------------------------

class DeckReader:
    """The player's permanent deck at a public observation: the occupied ``permanent_cards`` rows (the public master
    deck of the Standard combat view) as ``{card id: count}``, sorted by card id. Counts only, never row order."""

    def __init__(self, descriptor: Mapping):
        group = {tensor["key"]: tensor for tensor in descriptor["tensors"]}.get("permanent_cards")
        fields = [column["field"] for column in group["columns"]] if group else []
        if "card_kind" not in fields:
            raise RecipeEvalError("the compact view publishes no permanent_cards card_kind column")
        self.column = fields.index("card_kind")
        name = group["columns"][self.column].get("vocabulary") or "card"
        vocabulary = descriptor.get("vocabularies", {}).get(name)
        if not vocabulary:
            raise RecipeEvalError(f"the compact view publishes no {name} vocabulary for permanent cards")
        self.vocabulary = tuple(vocabulary)

    def __call__(self, observation) -> dict:
        occupied, known = observation["permanent_cards_occupied"], observation["permanent_cards_known"]
        rows, column, counts = observation["permanent_cards"], self.column, Counter()
        for row in range(len(occupied)):
            if not occupied[row]:
                continue
            value = int(rows[row][column]) if known[row][column] else -1
            if not 0 <= value < len(self.vocabulary) or self.vocabulary[value] == "padding":
                raise PlayFault(f"occupied permanent card row {row} has no public card kind")
            counts[self.vocabulary[value]] += 1
        if not counts:
            raise PlayFault("the pinned reset publishes an empty permanent deck")
        return dict(sorted(counts.items()))


class _ResetCapture:
    """``play_fight``'s env with the deck read from the reset observation as it is returned (a vector env may reuse
    its buffers after the next step); everything else is the wrapped env's."""

    def __init__(self, env, deck: DeckReader):
        self.env, self.deck_reader, self.deck = env, deck, None

    def reset(self, case):
        observation, info = self.env.reset(case)
        self.deck = self.deck_reader(observation)
        return observation, info

    def __getattr__(self, name):
        return getattr(self.env, name)


# --- one fight ---------------------------------------------------------------------------------------------------

def play_case(env, job: Mapping, view, schema, turn_column: int, player, *, snapshot: Callable,
              deck: DeckReader | None = None) -> tuple[dict, dict]:
    """Play one case with the student's argmax; ``(row, timings)``. Errors raise (never a loss). ``deck`` (v2 rows
    only) adds ``deck_cards``, read from the reset observation."""
    cpu_start, wall_start = process_time(), perf_counter()
    observation, info = env.reset(seed=job["environment_seed"], options={"entry_id": job["entry"]["id"]})
    reset = {"reset_cpu_seconds": process_time() - cpu_start, "reset_wall_seconds": perf_counter() - wall_start}
    deck_cards = None if deck is None else deck(observation)
    start = entry._resources(view, observation)
    steps = turn_actions = 0
    censor_reason = censor_detail = reward = None
    while info.get("phase") != "terminal":
        if steps == FIGHT_CAP:
            censor_reason = "fight_cap"
            break
        turn = entry._public_turn(observation, turn_column)
        legal = view.legal(observation)
        if not legal:
            raise PlayFault(f"live fight has no legal action at step {steps}")
        action = player.act(snapshot(observation, schema), legal)
        if action not in legal:
            raise PlayFault(f"the student played an action outside the legal set at step {steps}")
        try:
            observation, reward, done, truncated, info = env.step(action)
        except Exception as error:
            # Ruling 2: a committed step's Capacity fault censors (the scalar rule, censor.scalar_step_censor);
            # the action is accepted and the env is never stepped again. Every other fault raises.
            fault = fault_censors.scalar_step_censor(env, error)
            if fault is None:
                raise
            steps += 1
            censor_reason, censor_detail = fault.reason, fault.detail_dict()
            break
        steps += 1
        if truncated:
            raise PlayFault("unexpected native Standalone combat truncation")
        if done:
            break
        turn_actions = turn_actions + 1 if entry._public_turn(observation, turn_column) == turn else 0
        if turn_actions == TURN_CAP:
            censor_reason = "turn_cap"
            break
    terminal = None if censor_reason else info.get("terminal_reason")
    if censor_reason is None and (terminal not in entry.TERMINAL_REWARDS
                                  or reward is not None and reward != entry.TERMINAL_REWARDS[terminal]):
        raise PlayFault("terminal fight has an invalid public outcome or reward")
    end = entry._resources(view, observation)
    hp = info.get("hp_after_cleanup") if censor_reason is None else None
    row = {"panel_index": job["panel_index"], "shard": job["shard"], "local": job["local"],
           "outcome": "incomplete" if censor_reason else OUTCOMES[terminal], "terminal_reason": terminal,
           "censor_reason": censor_reason, **({"censor_detail": censor_detail} if censor_detail is not None else {}),
           "steps": steps, "hp_end": int(end[0]),
           "hp_after_cleanup": None if hp is None else int(hp), **entry._resource_fields(view, start, end)}
    if deck is not None:
        row["deck_cards"] = deck_cards
    return row, {**reset, "fight_cpu_seconds": process_time() - cpu_start,
                 "fight_wall_seconds": perf_counter() - wall_start}


# --- one fight with a search teacher -----------------------------------------------------------------------------

@dataclass(frozen=True)
class TeacherJob:
    """One case for a search teacher (plain, picklable values)."""

    case: dict  # case_id, entry and environment_seed: play_fight's case
    shard: str
    local: int
    panel_index: int
    research_seed: int
    # The case's run record: a Gym input only (never in repr, rows, the summary or fault text).
    record: bytes = field(repr=False, compare=False)


@dataclass(frozen=True)
class TeacherContext:
    """What every worker needs besides the case."""

    teacher: object
    expected_view: str
    split: str


def teacher_jobs(jobs, seed: int) -> list[TeacherJob]:
    """The panel's jobs for a teacher; each fight's research seed is the labeller's ``H(seed, shard index, local)``."""
    return [TeacherJob(case={"case_id": job["case_id"], "entry": job["entry"],
                             "environment_seed": job["environment_seed"]},
                       shard=job["shard"], local=job["local"], panel_index=job["panel_index"],
                       research_seed=label.research_seed(seed, job["shard_index"], job["local"]), record=job["record"])
            for job in jobs]


def play_teacher_case(env, job: TeacherJob, view, turn_column: int, teacher, deck: DeckReader, *,
                      search_log: list | None = None) -> tuple[dict, dict]:
    """Play one case with the teacher's own move at every decision (``play_fight``); ``(row, timings)``. The row's
    ``deck_cards`` is the permanent deck at the pinned reset. ``search_log``, a list, receives each searched decision's
    ``SearchRecord`` in order."""
    end = {}

    def finisher(observation, info, outcome, censor_reason):
        end["hp"] = view.player_hp_now(observation)

    capture = _ResetCapture(env, deck)
    fight, decisions = entry.play_fight(capture, job.case, view, turn_column, teacher,
                                        research_seed=job.research_seed, max_steps=FIGHT_CAP,
                                        max_turn_actions=TURN_CAP, finisher=finisher, search_log=search_log)
    roots = [label._root_kind(decision["root"]) for decision in decisions]
    kinds = Counter(roots)
    refusals = Counter(decision["root"] for decision, root in zip(decisions, roots)
                       if root == "refused" and decision["root"] not in BRANCH_REFUSAL_ROOTS)
    branch_censors = Counter(entry.branch_censor_key(decision) for decision in decisions
                             if decision["root"] in BRANCH_REFUSAL_ROOTS)
    searched = [decision for decision, root in zip(decisions, roots) if root == "searched"]
    censor = _CENSORS[fight["censor_reason"]] if fight["censor_reason"] else None
    terminal = None if censor else fight["outcome"]
    row = {"panel_index": job.panel_index, "shard": job.shard, "local": job.local,
           "outcome": "incomplete" if censor else OUTCOMES[terminal], "terminal_reason": terminal,
           "censor_reason": censor, **({"censor_detail": fight["censor_detail"]} if "censor_detail" in fight else {}),
           "steps": fight["steps"], "hp_end": int(end["hp"]),
           "hp_after_cleanup": fight["hp_after_cleanup"],
           **{key: fight[key] for key in ("hp_start", "max_hp_start", "max_hp_end", "potions_start", "potions_end",
                                          "potion_hp_spent")},
           "searched_decisions": kinds["searched"], "single_legal_decisions": kinds["single_legal"],
           "refused_decisions": kinds["refused"], "refusals": dict(sorted(refusals.items())),
           "branch_censor_refusals": dict(sorted(branch_censors.items())),
           "simulations": sum(int(decision["simulations"]) for decision in searched),
           "branch_refusals": sum(int(decision["branch_refusals"]) for decision in decisions),
           "deck_cards": capture.deck}
    return row, {"fight_cpu_seconds": float(fight["cpu_seconds"]), "fight_wall_seconds": float(fight["wall_seconds"]),
                 "search_cpu_seconds": float(sum(decision["cpu_seconds"] for decision in searched))}


def _play_teacher_job(job: TeacherJob, context: TeacherContext, phase: list) -> dict:
    """One case's env lifecycle; ``phase[0]`` names the stage in progress (load, fight, close). The result carries the
    case's search records and this worker's model load (``search_teacher_entry.worker_model_load``)."""
    try:
        model_load = entry.worker_model_load(context.teacher)
    except Exception as error:  # the student load holds no run record: its text is kept
        raise RecipeEvalError(f"the worker's value function did not load: {error}") from None
    records = []
    with ExitStack() as stack:
        cpu, wall = process_time(), perf_counter()
        env, descriptor = stack.enter_context(entry._fight_env(job.case, context.split, records=[job.record]))
        phase[0] = "fight"
        load = {"load_cpu_seconds": process_time() - cpu, "load_wall_seconds": perf_counter() - wall}
        if descriptor.get("fingerprint") != context.expected_view:
            raise RecipeEvalError(f"{job.case['case_id']}: the compact view is not the live Gym's compact preset")
        row, timing = play_teacher_case(env, job, View(descriptor), label._turn_column(descriptor), context.teacher,
                                        DeckReader(descriptor), search_log=records)
        reset = env.reset_timing
        if not isinstance(reset, dict):
            raise PlayFault("the fight env reported no reset timing")
        phase[0] = "close"
    return {"case_id": job.case["case_id"], "row": row, "descriptor": descriptor,
            "timing": {**load, "reset_cpu_seconds": float(reset["cpu_seconds"]),
                       "reset_wall_seconds": float(reset["wall_seconds"]), **timing},
            "search_records": records, "model_load": model_load}


def _guarded_teacher_job(item) -> dict:
    """Play one case; any failure is a picklable ``WorkerFault`` naming the case. A record-backed env (load, reset,
    steps, searches, close) may echo record content in any error, so only the evaluator's own refusals keep text."""
    job, context = item
    phase = ["load"]
    where = {"shard": job.shard, "local": job.local, "case_id": job.case["case_id"]}
    try:
        return _play_teacher_job(job, context, phase)
    except (RecipeEvalError, PlayFault) as error:
        raise WorkerFault("recipe-eval", where, f"{type(error).__module__}.{type(error).__qualname__}", str(error),
                          "omitted") from None
    except Exception as error:
        fault = label.RecordFault(phase[0], error, job.case["case_id"], shard=job.shard, local=job.local)
        raise WorkerFault("recipe-eval", {**where, "operation": phase[0]}, fault.error_type, str(fault),
                          "withheld: the failing operation held a run record") from None


def _teacher_results(items, parallel: int, *, teacher=None):
    """Each case's result in submission order (``pool.map`` surfaces the first failing case in that order). With
    ``teacher``, every worker (serially, this process) runs ``search_teacher_entry.init_search_worker`` first."""
    if parallel == 1:
        if teacher is not None:
            entry.init_search_worker(teacher)
        yield from map(_guarded_teacher_job, items)
        return
    initializer = {} if teacher is None else {"initializer": entry.init_search_worker, "initargs": (teacher,)}
    pool = ProcessPoolExecutor(max_workers=parallel, mp_context=multiprocessing.get_context("spawn"), **initializer)
    try:
        yield from pool.map(_guarded_teacher_job, items)
    finally:
        pool.shutdown(cancel_futures=True)


# --- dependencies (Gym, torch) -----------------------------------------------------------------------------------

def _open_env(job: Mapping):
    from spire_lab.gymnasium import StandardCombatEnv
    from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET

    case = {"case_id": job["case_id"], "entry": job["entry"]}
    return StandardCombatEnv(entry._catalog([case], native=True), records=[job["record"]],
                             partition=run_cases.ROLE_SPLITS[run_cases.RS_ROLE], observation="compact",
                             capacity_preset=STANDARD_COMPACT_PRESET)


def _make_player(checkpoint: str, schema, identity, model_config, checkpoint_sha256: str):
    """The student's actor: it loads ``checkpoint`` (the text the parent verified) and refuses any bytes but
    ``checkpoint_sha256``'s, the digest ``load_student`` verified."""
    from spire_learn.neural.policy_player import CheckpointPlayer

    return CheckpointPlayer(checkpoint, schema, seed=0, model_config=model_config, expected_identity=identity,
                            deterministic=True, expected_checkpoint_sha256=checkpoint_sha256)


def _default_dependencies() -> dict:
    from scripts.neural import full_run_entry as full
    from spire_learn.neural.schema import parse_combat_descriptor
    from spire_learn.neural.snapshot import snapshot_common

    return {"live_contract": label._live_contract, "check_gym": label._check_gym,
            "resolve_student": full.resolve_student, "student_model": full.student_model,
            "template": full.STUDENT_TEMPLATE, "open_env": _open_env,
            "parse_schema": lambda descriptor, revision: parse_combat_descriptor(descriptor, revision=revision),
            "make_player": _make_player, "snapshot": snapshot_common, "learner": label._learner_state}


# --- the evaluation ----------------------------------------------------------------------------------------------

def _evaluate_case(env, job, state: dict, deps, expected_view, live_revision, record, identity, model_config):
    """Check the case's view (the first case also builds the schema, view and student) and play it."""
    spec = env.observation_spec()
    if spec.get("fingerprint") != expected_view:
        raise RecipeEvalError(f"{job['case_id']}: the compact view is not the live Gym's compact preset")
    if state["schema"] is None:
        state.update(descriptor=spec, schema=deps["parse_schema"](spec, live_revision), view=View(spec),
                     turn_column=label._turn_column(spec))
        state["player"] = deps["make_player"](record["checkpoint"], state["schema"], identity, model_config,
                                              record["checkpoint_sha256"])
        state["deck"] = DeckReader(spec) if state["deck_cards"] else None
    return play_case(env, job, state["view"], state["schema"], state["turn_column"], state["player"],
                     snapshot=deps["snapshot"], deck=state["deck"])


def _student_provenance(record: Mapping) -> dict:
    """The resolved student's fields the summary records (an allowlist; its identity's four ids only)."""
    trained = record.get("identity") or {}
    return {**{key: record.get(key) for key in ("training_output", "training_summary_sha256", "chosen_step",
                                               "chosen_name", "checkpoint", "final_step", "checkpoint_sha256",
                                               "admission")},
            "identity": {key: trained.get(key) for key in ("model_id", "features_id", "action_id", "objective_id")}}


def _cpu_fields(cpu_start: float, timings: Mapping, *, in_driver: bool) -> dict:
    """v2 CPU accounting, each phase counted once: the case workers' load and fight CPU (a fight includes its reset and
    searches), summed over cases where they ran; the driver's own CPU outside them; and their total. ``in_driver``: the
    cases ran in this process (serial), so its CPU includes theirs."""
    worker = sum(row["load_cpu_seconds"] + row["fight_cpu_seconds"] for row in timings.values())
    driver = process_time() - cpu_start - (worker if in_driver else 0.0)
    driver = max(0.0, driver)
    return {"driver_cpu_seconds": driver, "worker_cpu_seconds": worker, "total_cpu_seconds": driver + worker}


def _kind_fields(panel: Mapping, cases: Mapping) -> dict:
    """The v2 summary's filter fields: the kinds filter, the whole panel's size and outcome counts by public kind."""
    by_kind: dict = {}
    for row in cases.values():
        cell = by_kind.setdefault(row["kind"], {"cases": 0, **dict.fromkeys(OUTCOME_WORDS, 0)})
        cell["cases"] += 1
        cell[row["outcome"]] += 1
    return {"kinds": None if panel["kinds"] is None else list(panel["kinds"]), "panel_cases": panel["panel_cases"],
            "counts_by_kind": dict(sorted(by_kind.items()))}


def _gate_manifest(manifest: Path, deps: Mapping, teacher) -> tuple:
    """Before any shard loads: resolve the live contract, check the manifest header against its rules epoch (a
    mismatch names both epochs), then the exact-build replay check (``check_gym``) on the same manifest bytes.

    Returns ``(manifest bytes, gym_build, live_revision, live, mapping)``; the shards then load from those bytes."""
    manifest = Path(manifest).resolve()
    raw = manifest.read_bytes()
    live_epoch = deps["live_contract"]().rules_epoch
    header = run_cases.parse_manifest(raw, manifest, role=run_cases.RS_ROLE, expected_epoch=live_epoch)
    gym_build, live_revision, live, mapping = deps["check_gym"](header, teacher)
    require_epoch(live.rules_epoch, live_epoch, what=f"the live Gym {live_revision}")
    return raw, gym_build, live_revision, live, mapping


def run_eval(manifest: Path, student: str, out: Path, *, kinds=None, dependencies: Mapping | None = None,
             output_created: bool = False) -> dict:
    """Play every case of the rs-eval panel (of ``kinds``, when given) once with the student; writes
    ``summary.json`` last.

    Without ``kinds`` the summary is schema v1 exactly as G5 reads it; with ``kinds`` it is v2 (``player`` student,
    the filter fields, each case's public kind, act and ``deck_cards``, and the v2 CPU fields in place of
    ``timing.cpu_seconds``). ``output_created``: ``out`` already exists (``--exclusive-output`` made it)."""
    from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET

    deps = _default_dependencies() if dependencies is None else dict(dependencies)
    wall_start, cpu_start = perf_counter(), process_time()
    raw, gym_build, live_revision, live, mapping = _gate_manifest(manifest, deps, None)
    panel = load_panel(manifest, kinds, expected_epoch=live.rules_epoch, manifest_bytes=raw)
    data = panel["data"]
    # The raw text: in a registry epoch load_student's verified reader refuses an alias, never a normalised spelling.
    record = deps["resolve_student"](student)
    identity, model_config = deps["student_model"]()
    if dict(identity.accepted_raw_mode_mappings).get("standard-standalone") != mapping:
        raise RecipeEvalError("the student's compact view mapping is not the live Gym's")
    checkpoint = record["checkpoint_digest"]  # the receipt of the bytes load_student verified, never a second read
    template = Path(deps["template"])
    learner = deps["learner"]()
    expected_view = live.standard_compact_fingerprints[STANDARD_COMPACT_PRESET]
    out = Path(out)
    _make_output(out, output_created)

    cases, timings = {}, {}
    state = {"schema": None, "deck_cards": panel["kinds"] is not None}
    for job in panel["jobs"]:
        cpu, wall = process_time(), perf_counter()

        def fault(operation, error, job=job):
            return label.RecordFault(operation, error, job["case_id"], shard=job["shard"], local=job["local"])

        # A record-backed env (its load, reset, steps and close) may echo record content in any error: Gym and player
        # errors keep only their type and the case identity. The evaluator's own refusals keep their text.
        try:
            env = deps["open_env"](job)
        except Exception as error:
            raise fault("load", error) from None
        failure = None
        try:
            load = {"load_cpu_seconds": process_time() - cpu, "load_wall_seconds": perf_counter() - wall}
            row, timing = _evaluate_case(env, job, state, deps, expected_view, live_revision, record, identity,
                                         model_config)
        except (RecipeEvalError, PlayFault) as error:
            failure = error
        except Exception as error:
            failure = fault("fight", error)
        try:
            env.close()
        except Exception as error:
            failure = failure or fault("close", error)
        if failure is not None:
            raise failure from None
        cases[job["case_id"]] = row if panel["kinds"] is None else {**row, "kind": job["kind"], "act": job["act"]}
        timings[job["case_id"]] = {**load, **timing}
    schema, descriptor = state["schema"], state["descriptor"]

    counts = Counter(row["outcome"] for row in cases.values())
    template_path = str(template.relative_to(_ROOT)) if template.is_relative_to(_ROOT) else str(template)
    summary = {
        "schema": SCHEMA, "result": "complete", "panel": panel["panel"],
        "manifest_sha256": panel["sha256"], "checkpoint_sha256": checkpoint["sha256"],
        "learner_revision": learner["revision"], "dirty": bool(learner["dirty"]), "gym_revision": live_revision,
        "counts": {"cases": len(cases), **{word: counts.get(word, 0) for word in OUTCOME_WORDS}},
        **_censor_tallies(cases),
        "cases": cases, "timings": timings,
        "timing": {"wall_seconds": perf_counter() - wall_start, "cpu_seconds": process_time() - cpu_start,
                   **{f"total_{name}": sum(row[name] for row in timings.values()) for name in TIMING_FIELDS},
                   "gpu_seconds": 0},
        "provenance": {
            "manifest": str(Path(manifest).resolve()), "role": data["role"], "panel_identity": dict(panel["identity"]),
            "panel_size": panel["panel_cases"], "student": json_value(_student_provenance(record)),
            "checkpoint": checkpoint,
            "checkpoint_model_config": model_config_hash_payload(model_config),
            "template": template_path, "template_sha256": label._file_sha256(template),
            "learner": learner, "gym_build": gym_build, "rules_epoch": live.rules_epoch,
            "observation": {"schema_id": schema.schema_id, "schema_fingerprint": schema.schema_fingerprint,
                            "descriptor_digest": schema.descriptor_digest, "gym_revision": schema.gym_revision},
            "profile": descriptor.get("profile_id"), "capacity_preset": STANDARD_COMPACT_PRESET,
            "partition": run_cases.ROLE_SPLITS[run_cases.RS_ROLE], "action_selection": "argmax",
            "fight_cap": FIGHT_CAP, "turn_cap": TURN_CAP, "reward": dict(entry.TERMINAL_REWARDS),
            "character": panel["identity"]["character"], "ascension": panel["identity"]["ascension"],
            "thread_pin": {name: os.environ.get(name) for name in label._THREAD_VARIABLES},
        },
    }
    if panel["kinds"] is not None:
        summary.update(schema=SCHEMA_V2, player="student", **_kind_fields(panel, cases))
        timing = summary["timing"]
        del timing["cpu_seconds"]
        timing.update(_cpu_fields(cpu_start, timings, in_driver=True))
    label._write_json_atomic(out / SUMMARY, summary)
    return summary


def _teacher_dependencies() -> dict:
    from spire_learn.neural.schema import parse_combat_descriptor

    return {"live_contract": label._live_contract, "check_gym": label._check_gym, "learner": label._learner_state,
            "parse_schema": lambda descriptor, revision: parse_combat_descriptor(descriptor, revision=revision)}


def _make_output(out: Path, created: bool) -> None:
    """Create ``out`` (refused if it exists), or require the directory ``--exclusive-output`` already created, with
    its launch.json."""
    if created:
        entry.require_launch_record(out)
    else:
        out.mkdir(parents=True)


def _relative(path: Path) -> str:
    return str(path.relative_to(_ROOT)) if path.is_relative_to(_ROOT) else str(path)


def run_teacher_eval(manifest: Path, out: Path, *, teacher: str, teachers: Path, seed: int,
                     allow_uncalibrated: bool = False, parallel: int = 1, kinds=None,
                     dependencies: Mapping | None = None, memory: MemoryEvidence | None = None,
                     output_created: bool = False) -> dict:
    """Play every selected case of the rs-eval panel once with the search teacher ``teacher`` of ``teachers``; writes
    ``summary.json`` (schema v2) last and returns it. ``memory`` is the entry's ``MemoryEvidence`` (started here
    when not given); ``output_created``: ``out`` already exists (``--exclusive-output`` made it)."""
    from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET
    from spire_learn.neural.search_one_move import playout_rule_id

    memory = MemoryEvidence.start() if memory is None else memory
    deps = _teacher_dependencies() if dependencies is None else dict(dependencies)
    wall_start, cpu_start = perf_counter(), process_time()
    if type(seed) is not int or not 0 <= seed < 1 << 64:
        raise RecipeEvalError("the research seed must be an unsigned 64-bit integer")
    if type(parallel) is not int or parallel < 1:
        raise RecipeEvalError("parallel must be a positive integer")
    teachers = Path(teachers)
    teachers_bytes = teachers.read_bytes()  # one snapshot: parsed and hashed
    teachers_sha = hashlib.sha256(teachers_bytes).hexdigest()
    config, config_sha, calibrated = entry._teacher(teachers, teacher, None, data=teachers_bytes)
    if not calibrated and not allow_uncalibrated:
        raise RecipeEvalError(f"{teacher} is uncalibrated; pass --allow-uncalibrated")
    raw, gym_build, live_revision, live, _ = _gate_manifest(manifest, deps, config)
    panel = load_panel(manifest, kinds, expected_epoch=live.rules_epoch, annotate=True, manifest_bytes=raw)
    data = panel["data"]
    learner = deps["learner"]()
    split = run_cases.ROLE_SPLITS[run_cases.RS_ROLE]
    context = TeacherContext(teacher=config, expected_view=live.standard_compact_fingerprints[STANDARD_COMPACT_PRESET],
                             split=split)
    jobs = teacher_jobs(panel["jobs"], seed)
    out = Path(out)
    _make_output(out, output_created)

    cases, timings, descriptor = {}, {}, None
    records, loads = [], []
    for job, result in zip(panel["jobs"], _teacher_results([(item, context) for item in jobs], parallel,
                                                           teacher=config), strict=True):
        if result["case_id"] != job["case_id"]:
            raise PlayFault("a worker returned another case's result")
        records.extend(result["search_records"])
        loads.append(result["model_load"])
        if descriptor is None:
            descriptor = result["descriptor"]
        elif result["descriptor"] != descriptor:
            raise RecipeEvalError(f"{job['case_id']}: the compact descriptor differs from the first case's")
        cases[job["case_id"]] = {**result["row"], "kind": job["kind"], "act": job["act"]}
        timings[job["case_id"]] = result["timing"]
    schema = deps["parse_schema"](descriptor, live_revision)

    counts = Counter(row["outcome"] for row in cases.values())
    searched = sum(row["searched_decisions"] for row in cases.values())
    search_cpu = sum(row["search_cpu_seconds"] for row in timings.values())
    _, playout_policy = entry._value_options(config)
    summary = {
        "schema": SCHEMA_V2, "result": "complete", "panel": panel["panel"], "player": "teacher",
        "manifest_sha256": panel["sha256"], "teacher": teacher, "teacher_config_sha256": config_sha,
        "teachers_sha256": teachers_sha, "seed": seed,
        "learner_revision": learner["revision"], "dirty": bool(learner["dirty"]), "gym_revision": live_revision,
        "counts": {"cases": len(cases), **{word: counts.get(word, 0) for word in OUTCOME_WORDS}},
        **_censor_tallies(cases), **_kind_fields(panel, cases),
        "branch_censor_refusals": dict(sorted(sum((Counter(row["branch_censor_refusals"]) for row in cases.values()),
                                                  Counter()).items())),
        "cases": cases, "timings": timings,
        "timing": {"wall_seconds": perf_counter() - wall_start,
                   **_cpu_fields(cpu_start, timings, in_driver=parallel == 1),
                   **{f"total_{name}": sum(row[name] for row in timings.values()) for name in TEACHER_TIMING_FIELDS},
                   "searched_decisions": searched,
                   "search_cpu_seconds_per_searched_decision": search_cpu / searched if searched else None,
                   "gpu_seconds": 0},
        "provenance": {
            "manifest": str(Path(manifest).resolve()), "role": data["role"], "panel_identity": dict(panel["identity"]),
            "panel_size": panel["panel_cases"],
            "teacher": {"name": teacher, "calibrated": calibrated,
                        **({"uncalibrated_allowed": True} if allow_uncalibrated else {}),
                        "config": entry._teacher_config(config), "config_sha256": config_sha,
                        "teachers": _relative(teachers),
                        "teachers_sha256": teachers_sha,
                        **({"playout_backend": "native", "playout_rule_id": playout_rule_id(playout_policy)}
                           if entry._native_backend(config) else {})},
            "seed": seed, "research_seed_rule": RESEARCH_SEED_RULE,
            "learner": learner, "gym_build": gym_build, "rules_epoch": live.rules_epoch,
            "observation": {"schema_id": schema.schema_id, "schema_fingerprint": schema.schema_fingerprint,
                            "descriptor_digest": schema.descriptor_digest, "gym_revision": schema.gym_revision},
            "profile": descriptor.get("profile_id"), "capacity_preset": STANDARD_COMPACT_PRESET,
            "partition": split, "action_selection": "search-teacher", "parallel": parallel,
            "fight_cap": FIGHT_CAP, "turn_cap": TURN_CAP, "reward": dict(entry.TERMINAL_REWARDS),
            "character": panel["identity"]["character"], "ascension": panel["identity"]["ascension"],
            "thread_pin": {name: os.environ.get(name) for name in label._THREAD_VARIABLES},
        },
        "search_payload_sha256": search_payload_sha256(records),
    }
    if isinstance(config, ValueBlendConfig):
        summary["value_blend"] = entry.value_blend_summary(config, records, loads, searched=searched,
                                                           search_cpu=search_cpu, workers=parallel)
    summary["memory_evidence"] = memory.snapshot()
    label._write_json_atomic(out / SUMMARY, summary)
    return summary


def _kinds(text: str) -> tuple[str, ...]:
    try:
        return check_kinds(part.strip() for part in text.split(","))
    except RecipeEvalError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def build_parser() -> argparse.ArgumentParser:
    """The entry's arguments, declared only: ``main`` makes every check after parsing."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="the rs-eval run-cases manifest (RS-256, RS-129 or RS-129-smoke)")
    player = parser.add_mutually_exclusive_group(required=True)
    player.add_argument("--student", type=str, help="an absolute finished distill_train output (as given: never "
                                                   "normalised)")
    player.add_argument("--teacher", help="a search teacher name in --teachers (teacher mode)")
    parser.add_argument("--teachers", type=Path, help="the teachers file (teacher mode)")
    parser.add_argument("--allow-uncalibrated", action="store_true",
                        help="play a teacher marked uncalibrated (teacher mode; recorded)")
    parser.add_argument("--seed", type=int, help="the research seed (teacher mode)")
    parser.add_argument("--parallel", type=entry._positive, help="worker processes (teacher mode; default 1)")
    parser.add_argument("--kinds", type=_kinds, help="play only cases of these public kinds, e.g. boss,elite")
    parser.add_argument("--out", type=Path, required=True, help=f"a fresh directory under {OUTPUT_ROOT}/")
    parser.add_argument("--exclusive-output", action="store_true",
                        help="create --out with an exclusive mkdir (its parent must exist) and write its launch.json "
                             "before any result")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    memory = MemoryEvidence.start()
    if args.student is not None:
        if not os.path.isabs(args.student):
            parser.error("--student must be an absolute path")
        if args.teachers is not None or args.allow_uncalibrated or args.seed is not None or args.parallel is not None:
            parser.error("--teachers, --allow-uncalibrated, --seed and --parallel go with --teacher, not --student")
    else:
        if args.teachers is None or args.seed is None:
            parser.error("--teacher needs --teachers and --seed")
        if not 0 <= args.seed < 1 << 64:
            parser.error("--seed must be an unsigned 64-bit integer")
    out = (_ROOT / args.out).resolve()
    if not out.is_relative_to((_ROOT / OUTPUT_ROOT).resolve()):
        parser.error(f"--out must resolve under {OUTPUT_ROOT}/")
    expected = os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT")
    if expected and not out.is_relative_to(Path(expected).resolve()):
        parser.error("--out must be inside SPIRE_LEARN_RUNNER_OUTPUT")
    if out.exists() or out.is_symlink():
        parser.error("--out already exists; each evaluation is written to a fresh directory")
    if args.exclusive_output:
        entry.exclusive_output(parser, out, entry=_ENTRY, argv=sys.argv[1:] if argv is None else argv)
    # Spawned workers inherit these before any numeric library starts its thread pools.
    os.environ.update(dict.fromkeys(label._THREAD_VARIABLES, "1"))
    manifest = (_ROOT / args.manifest).resolve()
    if args.student is not None:
        summary = run_eval(manifest, args.student, out, kinds=args.kinds, output_created=args.exclusive_output)
    else:
        try:
            summary = run_teacher_eval(manifest, out, teacher=args.teacher,
                                       teachers=(_ROOT / args.teachers).resolve(), seed=args.seed,
                                       allow_uncalibrated=args.allow_uncalibrated, parallel=args.parallel or 1,
                                       kinds=args.kinds, memory=memory, output_created=args.exclusive_output)
        except BrokenProcessPool as error:
            return entry.resource_failure(out, memory, error)
    print(json.dumps({"out": str(out), "result": summary["result"], "counts": summary["counts"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
