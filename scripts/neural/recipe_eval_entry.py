#!/usr/bin/env python3
"""Evaluate one distilled student on the run-sourced RS-256 panel (stage 3; Gym v1.2.8, CPU; torch).

    recipe_eval_entry.py --manifest RS_MANIFEST --student DIR --out DIR

``RS_MANIFEST`` is the ``rs-eval`` run-cases manifest (``run_cases.build_rs_panel``); every shard is loaded with
``run_cases.load_shard(..., role="rs-eval")``, which verifies every file and record SHA and each case's pinned identity
and reset seed. The panel must cover run indices ``0 .. RS_PANEL_SIZE-1`` once each. ``DIR`` is a finished
``distill_train_entry`` output, resolved as ``full_run_entry.resolve_student`` does (``student_eval_entry.load_student``
against the student-eval template, three value heads), the same resolution the full-run harness used to record RS-256.

Every case is played once, in panel order, on a one-entry ``StandardCombatEnv`` (compact view, partition
``selection``) that loads the case's run record (a Gym input only) and resets at the case's pinned seed. The student
plays every move by reflex argmax (``CheckpointPlayer(deterministic=True)``; a single legal action is played
directly). Caps: ``TURN_CAP`` actions in one public turn and ``FIGHT_CAP`` in one fight, as ``student_eval_entry``; a
capped fight is ``incomplete`` with its censor reason. Outcomes use the panel evaluation's words: ``win``, ``loss``,
``escaped``, ``incomplete``. Gym faults, contract errors and illegal moves are errors, never losses: the call stops,
nothing is retried and no ``summary.json`` is written; rerun into a fresh ``--out``. Any Gym or player error of a
record-backed env (load, reset, steps, close) keeps only its type, operation, shard, local index and case id
(``distill_label_entry.RecordFault``); the evaluator's own refusals (``RecipeEvalError``, ``PlayFault``) keep their
text. The manifest is read once (its SHA, content and every shard's load share that byte snapshot), and only its
allowlisted identity fields are copied (``distill_label_entry.RUN_CASES_IDENTITY``).

``summary.json`` (schema ``spire-learn-recipe-eval-v1``, written last) holds, at top level, the panel manifest SHA,
the checkpoint SHA (``distill_label_entry.checkpoint_sha256`` of the chosen checkpoint directory, as the full-run
harness records it), the learner and Gym revisions and the learner dirty flag; per case (keyed by case id) the
outcome, terminal and censor reasons, steps and HP and potion fields; per case ``timings`` (load: env construction,
i.e. recipe admission and prefix replay; reset; fight, which includes its reset; CPU and wall seconds as plain
numbers); and provenance. It never holds a reset seed, record bytes, a record seed or a run seed: the manifest SHA
binds the panel's seeds and records.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from collections.abc import Callable, Mapping
import json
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
from spire_learn.neural import run_cases
from spire_learn.neural.config import model_config_hash_payload
from spire_learn.neural.scenario_support import json_value
from spire_learn.neural.search_view import View

SCHEMA = "spire-learn-recipe-eval-v1"
SUMMARY = "summary.json"
FIGHT_CAP = 1024  # actions in one fight (student_eval_entry.FIGHT_CAP)
TURN_CAP = 500  # actions in one public turn (student_eval_entry.TURN_CAP)
OUTPUT_ROOT = Path("artifacts/development/neural-combat")
OUTCOMES = {"victory": "win", "death": "loss", "escaped": "escaped"}
OUTCOME_WORDS = ("win", "loss", "escaped", "incomplete")
_RS_CASE_ID = re.compile(r"rs256/run-([0-9]{3,})/fight-[0-9]{3,}")
TIMING_FIELDS = ("load_cpu_seconds", "load_wall_seconds", "reset_cpu_seconds", "reset_wall_seconds",
                 "fight_cpu_seconds", "fight_wall_seconds")


class RecipeEvalError(ValueError):
    """An RS-256 panel, student or Gym this evaluator may not use."""


class PlayFault(RuntimeError):
    """The evaluator's own invariant failed during a fight (a fault, never a loss); its text holds no Gym content."""


# --- the panel ---------------------------------------------------------------------------------------------------

def load_panel(manifest: Path) -> dict:
    """The ``rs-eval`` manifest and its cases as plain jobs in panel order, every shard verified by ``load_shard``.

    The manifest is read once: its SHA, its parsed content and every shard's load come from that one byte snapshot.
    Returns ``data`` (the manifest), ``sha256``, ``identity`` (the allowlisted identity) and ``jobs``: ``case_id``,
    ``entry``, ``environment_seed`` and ``record`` (Gym inputs), ``shard``, ``local``, ``panel_index``.
    """
    manifest = Path(manifest).resolve()
    raw = manifest.read_bytes()
    data = run_cases.parse_manifest(raw, manifest, role=run_cases.RS_ROLE)
    identity = label.run_cases_identity(data["identity"])
    jobs = []
    for block in data["shards"]:
        for local, case in enumerate(run_cases.load_shard(manifest, block["name"], role=run_cases.RS_ROLE,
                                                          manifest_bytes=raw)):
            match = _RS_CASE_ID.fullmatch(case.case_id)
            if match is None or case.record is None:
                raise RecipeEvalError(f"case {local} of {block['name']} is not an RS-256 recipe case")
            panel_index = int(match[1])
            if case.environment_seed != run_cases.rs_reset_seed(panel_index):
                raise RecipeEvalError(f"case {local} of {block['name']} does not carry its pinned reset seed")
            jobs.append({"case_id": case.case_id, "entry": json_value(case.entry),
                         "environment_seed": case.environment_seed, "record": case.record,
                         "shard": block["name"], "local": local, "panel_index": panel_index})
    indices = sorted(job["panel_index"] for job in jobs)
    if indices != list(range(run_cases.RS_PANEL_SIZE)) or len(jobs) != data["counts"]["fights"]["total"]:
        raise RecipeEvalError(f"the RS-256 manifest does not cover run indices 0..{run_cases.RS_PANEL_SIZE - 1} "
                              "exactly once")
    return {"data": data, "sha256": hashlib.sha256(raw).hexdigest(), "identity": identity,
            "jobs": sorted(jobs, key=lambda job: job["panel_index"])}


# --- one fight ---------------------------------------------------------------------------------------------------

def play_case(env, job: Mapping, view, schema, turn_column: int, player, *, snapshot: Callable) -> tuple[dict, dict]:
    """Play one case with the student's argmax; ``(row, timings)``. Errors raise (never a loss)."""
    cpu_start, wall_start = process_time(), perf_counter()
    observation, info = env.reset(seed=job["environment_seed"], options={"entry_id": job["entry"]["id"]})
    reset = {"reset_cpu_seconds": process_time() - cpu_start, "reset_wall_seconds": perf_counter() - wall_start}
    start = entry._resources(view, observation)
    steps = turn_actions = 0
    censor_reason = reward = None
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
        observation, reward, done, truncated, info = env.step(action)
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
           "censor_reason": censor_reason, "steps": steps, "hp_end": int(end[0]),
           "hp_after_cleanup": None if hp is None else int(hp), **entry._resource_fields(view, start, end)}
    return row, {**reset, "fight_cpu_seconds": process_time() - cpu_start,
                 "fight_wall_seconds": perf_counter() - wall_start}


# --- dependencies (Gym, torch) -----------------------------------------------------------------------------------

def _open_env(job: Mapping):
    from spire_lab.gymnasium import StandardCombatEnv
    from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET

    case = {"case_id": job["case_id"], "entry": job["entry"]}
    return StandardCombatEnv(entry._catalog([case], native=True), records=[job["record"]],
                             partition=run_cases.ROLE_SPLITS[run_cases.RS_ROLE], observation="compact",
                             capacity_preset=STANDARD_COMPACT_PRESET)


def _make_player(checkpoint: str, schema, identity, model_config):
    from spire_learn.neural.policy_player import CheckpointPlayer

    return CheckpointPlayer(checkpoint, schema, seed=0, model_config=model_config, expected_identity=identity,
                            deterministic=True)


def _default_dependencies() -> dict:
    from scripts.neural import full_run_entry as full
    from spire_learn.neural.schema import parse_combat_descriptor
    from spire_learn.neural.snapshot import snapshot_common

    return {"check_gym": lambda data: label._check_gym(data, None), "resolve_student": full.resolve_student,
            "student_model": full.student_model, "template": full.STUDENT_TEMPLATE, "open_env": _open_env,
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
        state["player"] = deps["make_player"](record["checkpoint"], state["schema"], identity, model_config)
    return play_case(env, job, state["view"], state["schema"], state["turn_column"], state["player"],
                     snapshot=deps["snapshot"])


def _student_provenance(record: Mapping) -> dict:
    """The resolved student's fields the summary records (an allowlist; its identity's four ids only)."""
    trained = record.get("identity") or {}
    return {**{key: record.get(key) for key in ("training_output", "training_summary_sha256", "chosen_step",
                                               "chosen_name", "checkpoint", "final_step")},
            "identity": {key: trained.get(key) for key in ("model_id", "features_id", "action_id", "objective_id")}}


def run_eval(manifest: Path, student: Path, out: Path, *, dependencies: Mapping | None = None) -> dict:
    """Play every RS-256 case once with the student; writes ``summary.json`` last and returns it."""
    from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET

    deps = _default_dependencies() if dependencies is None else dict(dependencies)
    wall_start, cpu_start = perf_counter(), process_time()
    panel = load_panel(manifest)
    data = panel["data"]
    gym_build, live_revision, live, mapping = deps["check_gym"](data)
    record = deps["resolve_student"](str(student))
    identity, model_config = deps["student_model"]()
    if dict(identity.accepted_raw_mode_mappings).get("standard-standalone") != mapping:
        raise RecipeEvalError("the student's compact view mapping is not the live Gym's")
    checkpoint = label.checkpoint_sha256(Path(record["checkpoint"]))
    template = Path(deps["template"])
    learner = deps["learner"]()
    expected_view = live.standard_compact_fingerprints[STANDARD_COMPACT_PRESET]
    out = Path(out)
    out.mkdir(parents=True)

    cases, timings = {}, {}
    state = {"schema": None}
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
        cases[job["case_id"]] = row
        timings[job["case_id"]] = {**load, **timing}
    schema, descriptor = state["schema"], state["descriptor"]

    counts = Counter(row["outcome"] for row in cases.values())
    template_path = str(template.relative_to(_ROOT)) if template.is_relative_to(_ROOT) else str(template)
    summary = {
        "schema": SCHEMA, "result": "complete", "panel": "RS-256",
        "manifest_sha256": panel["sha256"], "checkpoint_sha256": checkpoint["sha256"],
        "learner_revision": learner["revision"], "dirty": bool(learner["dirty"]), "gym_revision": live_revision,
        "counts": {"cases": len(cases), **{word: counts.get(word, 0) for word in OUTCOME_WORDS}},
        "cases": cases, "timings": timings,
        "timing": {"wall_seconds": perf_counter() - wall_start, "cpu_seconds": process_time() - cpu_start,
                   **{f"total_{name}": sum(row[name] for row in timings.values()) for name in TIMING_FIELDS},
                   "gpu_seconds": 0},
        "provenance": {
            "manifest": str(Path(manifest).resolve()), "role": data["role"], "panel_identity": dict(panel["identity"]),
            "panel_size": run_cases.RS_PANEL_SIZE, "student": json_value(_student_provenance(record)),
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
    label._write_json_atomic(out / SUMMARY, summary)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True, help="the rs-eval run-cases manifest (RS-256)")
    parser.add_argument("--student", type=Path, required=True, help="an absolute finished distill_train output")
    parser.add_argument("--out", type=Path, required=True, help=f"a fresh directory under {OUTPUT_ROOT}/")
    args = parser.parse_args(argv)
    if not args.student.is_absolute():
        parser.error("--student must be an absolute path")
    out = (_ROOT / args.out).resolve()
    if not out.is_relative_to((_ROOT / OUTPUT_ROOT).resolve()):
        parser.error(f"--out must resolve under {OUTPUT_ROOT}/")
    expected = os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT")
    if expected and not out.is_relative_to(Path(expected).resolve()):
        parser.error("--out must be inside SPIRE_LEARN_RUNNER_OUTPUT")
    if out.exists() or out.is_symlink():
        parser.error("--out already exists; each evaluation is written to a fresh directory")
    os.environ.update(dict.fromkeys(label._THREAD_VARIABLES, "1"))
    summary = run_eval((_ROOT / args.manifest).resolve(), args.student, out)
    print(json.dumps({"out": str(out), "result": summary["result"], "counts": summary["counts"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
