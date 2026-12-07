#!/usr/bin/env python3
"""Score a public-search teacher on selection or training-split Standard fights.

A failure during fight execution leaves partial fights.jsonl and decisions.jsonl
without a summary.json. Rerun in a fresh output directory. If the worker pool breaks,
the entry also writes resource-failure.json (its cgroup's memory evidence and the
exception) and exits non-zero.

Every summary records ``search_payload_sha256`` (each searched decision's canonical
payload, in case then decision order) and ``memory_evidence`` (the entry's cgroup,
its ``memory.peak`` and the ``oom_kill`` increase since start-up); a value-blend
teacher's adds ``value_blend``. ``--exclusive-output`` creates ``--output`` with an
exclusive mkdir and writes its launch.json before any result.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from itertools import batched
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
from time import perf_counter, process_time
from typing import NamedTuple

_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]

from scripts.neural.boss_winnability import _catalog, _is_train
from spire_learn.neural import censor as fault_censors
from spire_learn.neural import search_view
from spire_learn.neural.cases import environment_seed_for
from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET, accepts_recorded_revision, contract_for_revision
from spire_learn.neural.recipes import build_panel, load_recipe
from spire_learn.neural.run_evidence import LAUNCH, MemoryEvidence, create_exclusive_output, write_resource_failure
from spire_learn.neural.scenario_support import content_sha256, json_value
from spire_learn.neural.censor import FaultCensor
from spire_learn.neural.search_one_move import (
    BranchCensorRefusal, check_value_options, one_move_values, playout_rule_id, require_tiered_playouts,
)
from spire_learn.neural.search_teacher import TeacherConfig, config_identity, config_sha256, search_options, teach
from spire_learn.neural.search_value import RootContext, ValueRule
from spire_learn.neural.search_value_blend import (
    GYM_HARD_CAPS, RootRefused, SearchRecord, ValueBlendConfig, ValueFn, canonical_payload, playout_action_batch,
    playout_arena_options, search_payload_sha256, sum_telemetry, value_blend_values,
)
from spire_learn.neural.search_view import View, refusal_class
from spire_learn.neural.standard_stream import StandardRecipe

TERMINAL_REWARDS = {"victory": 1, "death": -1, "escaped": 0}
_ENTRY = "scripts/neural/search_teacher_entry.py"
RESEARCH_SEED_RULE = "((seed + case_index) * max_steps + step) modulo 2**64"
# The Gym's per-arena hard caps (search_value_blend.GYM_HARD_CAPS): live branches, lifetime branches and total steps.
_MAX_LIVE_BRANCHES = GYM_HARD_CAPS["max_live_branches"]
_MAX_BRANCHES = GYM_HARD_CAPS["max_branches"]
_MAX_TOTAL_STEPS = GYM_HARD_CAPS["max_total_steps"]
# An uncalibrated one-move row may scale its samples up to this. Every action shares one arena, so the arena's lifetime
# branches (samples * legal + 8) and total steps (samples * legal * (playout_steps + 2)) must fit the Gym's caps at the
# widest decision the scaled rows are validated for: a 257-action selection (the Codex review of 841a9da).
_MAX_SCALED_SAMPLES = 1024
_VALIDATED_LEGAL_WIDTH = 257
_FLAT = ValueRule("flat-v1")
# Fight rows price potions on this fixed yardstick, whatever the teacher's own prices.
_REFERENCE_PRICES = ValueRule("resource-v2", potion_hp=12.0,
                              potion_overrides=(("fairy_potion", 30.0), ("fruit_juice", 7.5)))


def case_research_seed(seed: int, case_index: int) -> int:
    """A case's research seed in this entry: ``(seed + case_index) mod 2**64`` (``RESEARCH_SEED_RULE``)."""
    return (seed + case_index) % (1 << 64)


def decision_research_seed(case_seed: int, step: int, max_steps: int) -> int:
    """Decision ``step``'s research seed in ``play_fight``: ``(case_seed * max_steps + step) mod 2**64``."""
    return (case_seed * max_steps + step) % (1 << 64)


def sample_train_cases(states, count, seed):
    """Sample distinct, unmodified training entries in a reproducible order."""
    pool = sorted((state for state in states if _is_train(state["run_id"])),
                  key=lambda state: (state["run_id"], state["floor"]))
    selected = random.Random(seed).sample(pool, count)
    return [
        {"case_id": state["entry"]["id"], "entry": json_value(state["entry"]),
         "environment_seed": environment_seed_for("train", replica=0, ordinal=index)}
        for index, state in enumerate(selected)
    ]


def _records_option(records):
    """``{"records": [...]}`` for a reachable-recipe case's run records, else nothing (the Gym's default)."""
    return {} if records is None else {"records": list(records)}


def _vector_env(case, split, *, records=None):
    """One compact vector env over ``case``; ``records`` (run-sourced recipes only) are Gym inputs, never logged."""
    from spire_lab.gymnasium import StandardCombatVectorEnv

    return StandardCombatVectorEnv(
        _catalog([case], native=True), 1, partition=split, workers=1,
        autoreset_mode="disabled", fault_policy="freeze",
        observation="compact", capacity_preset=STANDARD_COMPACT_PRESET, **_records_option(records),
    )


def _reset_vector(env, case):
    import numpy as np

    return env.reset(seed=[case["environment_seed"]], options={
        "entry_ids": [case["entry"]["id"]], "reset_mask": np.ones(1, dtype=np.bool_),
    })


def preflight(cases, split, *, records=None):
    """Check every compact reset before executing any fights.

    ``records`` (run-sourced recipes) is one item per case: the ``records=`` sequence its env loads, or None.
    """
    if records is not None and len(records) != len(cases):
        raise ValueError("preflight needs one records item per case")
    descriptor = None
    for index, case in enumerate(cases):
        env = _vector_env(case, split) if records is None else _vector_env(case, split, records=records[index])
        try:
            _reset_vector(env, case)
            if descriptor is None:
                descriptor = env.observation_spec()
        finally:
            env.close()
    return descriptor


def _vector_info(info):
    # Whitelist public terminal fields and honor Gymnasium presence masks.
    return {key: info[key][0] for key in ("phase", "terminal_reason", "hp_after_cleanup")
            if key in info and info["_" + key][0]}


class _SearchFight:
    """Play on the vector driver and obtain roots from Gym's standalone API.

    Gym 1.2.0 exposes no vector public_search. Keep the two public views in
    lockstep before using decision-local indices or opening another root.
    """

    def __init__(self, vector, standalone):
        self.vector = vector
        self.standalone = standalone
        self.reset_timing = None
        self._stepping = None  # which env the step in progress is in, for ``step_fault_censor``

    @staticmethod
    def _match(batch, single):
        import numpy as np

        row = {key: values[0] for key, values in batch.items()}
        if row.keys() != single.keys() or any(
            not np.array_equal(values, single[key]) for key, values in row.items()
        ):
            raise RuntimeError("Vector and search session public observations diverged")
        return row

    def reset(self, case):
        cpu, wall = process_time(), perf_counter()
        batch, info = _reset_vector(self.vector, case)
        single, single_info = self.standalone.reset(
            seed=case["environment_seed"], options={"entry_id": case["entry"]["id"]})
        # Both resets (vector and standalone), as plain numbers for the labeller's per-case timings.
        self.reset_timing = {"cpu_seconds": process_time() - cpu, "wall_seconds": perf_counter() - wall}
        public = _vector_info(info)
        self._match_info(public, single_info)
        return self._match(batch, single), public

    @staticmethod
    def _match_info(public, single):
        if any(public.get(key) != single.get(key)
               for key in ("phase", "terminal_reason", "hp_after_cleanup")):
            raise RuntimeError("Vector and search session public boundary info diverged")

    def step(self, action):
        import numpy as np

        self._stepping = "vector"
        batch, rewards, terminated, truncated, info = self.vector.step(np.asarray([action], dtype="=i8"))
        self._stepping = "standalone"
        single, reward, done, cut, single_info = self.standalone.step(action)
        self._stepping = None
        if (float(rewards[0]), bool(terminated[0]), bool(truncated[0])) != (reward, done, cut):
            raise RuntimeError("Vector and search session transition outcomes diverged")
        public = _vector_info(info)
        self._match_info(public, single_info)
        return self._match(batch, single), reward, done, cut, public

    def public_search(self, research_seed, **options):
        return self.standalone.public_search(research_seed, **options)

    def step_fault_censor(self, error):
        """Ruling 2: the vector step's fault censor (its one slot committed at a commit stage, ``fault_cause(0)``),
        or None. A standalone fault after the vector delivered is a divergence and stays an error."""
        if self._stepping != "vector":
            return None
        return fault_censors.single_slot_censor(error, self.vector)


@contextmanager
def _fight_env(case, split, *, records=None):
    """The vector and standalone envs of one fight; ``records`` (run-sourced recipes) reach both."""
    from spire_lab.gymnasium import StandardCombatEnv

    with ExitStack() as resources:
        vector = _vector_env(case, split) if records is None else _vector_env(case, split, records=records)
        resources.callback(vector.close)
        standalone = StandardCombatEnv(
            _catalog([case], native=True), partition=split,
            observation="compact", capacity_preset=STANDARD_COMPACT_PRESET, **_records_option(records),
        )
        resources.callback(standalone.close)
        yield _SearchFight(vector, standalone), vector.observation_spec()


def _value_options(teacher):
    """The teacher's value rule and playout policy, at their v1 defaults when unset."""
    if isinstance(teacher, (TeacherConfig, ValueBlendConfig)):
        return teacher.value_rule, teacher.playout_policy
    return teacher.get("value_rule", _FLAT), teacher.get("playout_policy", "uniform-v1")


def _action_batch(samples):
    """Actions searched per one-move arena: 127 at 32 samples (the calibrated teacher, unchanged), fewer for larger
    sample counts so that ``samples * batch + 8`` stays within the Gym's live-branch cap."""
    return playout_action_batch(samples)


class DecisionResult(NamedTuple):
    """One decision of ``_decision``; callers read it by name.

    ``root`` is ``searched``, ``single_legal``, a Gym root refusal class (``refusal_class``) or one of
    ``search_view.BRANCH_REFUSAL_ROOTS``; ``refusal_detail`` is the branch refusal's ``FaultCensor`` (None otherwise).
    ``refusals`` counts refused branches of a searched root (``branch_refusals`` in rows).
    """

    root: str
    choice: int
    values: dict | None
    cpu_seconds: float | None
    refusals: int
    simulations: object
    refusal_detail: FaultCensor | None = None


def _public_fallback(view, observation, rng, playout_policy):
    """A refused root's policy-specific public move: ``heuristic_choice`` for ``uniform-v1``, else ``playout_choice``."""
    if playout_policy == "uniform-v1":
        return view.heuristic_choice(observation, rng)
    return view.playout_choice(observation, rng, playout_policy)


def _branch_refused(refusal: BranchCensorRefusal, fallback: int) -> DecisionResult:
    """A root refused by a branch Capacity or ``issued_combat_cards`` fault: no values, no other branches' scores."""
    root = search_view.branch_refusal_root(refusal.censor.reason)
    return DecisionResult(root, fallback, None, None, 0, None, refusal.censor)


def _decision(env, observation, legal, view, teacher, rng, research_seed, *, search_log=None) -> DecisionResult:
    """One decision's ``DecisionResult`` ``(root, choice, values, cpu_seconds, refusals, simulations,
    refusal_detail)``.

    ``search_log``, when a list, receives one ``SearchRecord`` per searched decision: its canonical payload at the
    stats boundary and, for a value-blend teacher, its ``ValueTelemetry``. A root refused by the Gym, or because a
    search branch hit a Capacity fault or an ``issued_combat_cards`` bound (``BranchCensorRefusal``, raised after every
    branch and the arena closed), plays the policy-specific public fallback (``_public_fallback``) with no values and
    writes no search record; the branch refusal's root is ``branch_capacity`` or ``branch_issued_combat_cards``.
    """
    if len(legal) == 1:
        return DecisionResult("single_legal", legal[0], None, None, 0, None)
    if isinstance(teacher, ValueBlendConfig):
        return _value_blend_decision(env, observation, legal, view, teacher, rng, research_seed, search_log)
    value_rule, playout_policy = _value_options(teacher)

    if isinstance(teacher, TeacherConfig):
        options = search_options(teacher, len(legal))
    else:
        batch = _action_batch(teacher["samples"])
        options = playout_arena_options(teacher["samples"], teacher["playout_steps"], len(legal))

    unsupported, state_error, _ = search_view._native_errors()
    start = process_time()
    try:
        arena = env.public_search(research_seed, **options)
    except (unsupported, state_error) as error:
        return DecisionResult(refusal_class(error), _public_fallback(view, observation, rng, playout_policy),
                              None, None, 0, None)

    try:
        try:
            # resource-v2 scores branches against this decision's own public resources; v1 passes no root.
            root = ({"root": RootContext.from_observation(view, observation, value_rule)}
                    if value_rule.name == "resource-v2" else {})
            branch_view = View(arena.observation_spec())
            if isinstance(teacher, TeacherConfig):
                result = teach(arena, legal, branch_view, teacher, research_seed=research_seed, **root)
                choice, stats, simulations = result.choice, result.stats, result.simulations
            else:
                simulations = teacher["samples"] * len(legal)
                stats = {}
                for group in batched(legal, batch):
                    stats.update(one_move_values(arena, group, branch_view, **teacher, research_seed=research_seed,
                                                 **root))
                best = max(stat.mean for stat in stats.values())
                choice = rng.choice([action for action, stat in stats.items() if stat.mean == best])
        finally:
            arena.close()
    except BranchCensorRefusal as refusal:
        # Every branch closed inside the search and the arena just above; earlier groups' scores are discarded.
        return _branch_refused(refusal, _public_fallback(view, observation, rng, playout_policy))
    values = {str(action): [stat.mean, stat.visits] for action, stat in stats.items()}
    cpu_seconds = process_time() - start
    if search_log is not None:
        search_log.append(SearchRecord(canonical_payload(choice, stats, legal, simulations), None))
    return DecisionResult("searched", choice, values, cpu_seconds, sum(stat.refused for stat in stats.values()),
                          simulations)


def _value_blend_decision(env, observation, legal, view, teacher, rng, research_seed, search_log):
    """``_decision`` for a value-blend teacher; λ = 0 is the one-move teacher exactly, and loads no model.

    The value function loads (once per process) before the timer starts, so search CPU covers both arenas' creation,
    descriptor checks, stepping, encoding, inference and cleanup, never the model load. The decision row's
    ``simulations`` are the play-out simulations; the record carries both passes' counts and the telemetry.
    """
    if teacher.lam == 0:
        return _decision(env, observation, legal, view, teacher.one_move_fields(), rng, research_seed,
                         search_log=search_log)
    value_fn = value_fn_for(teacher)
    start = process_time()
    try:
        root = RootContext.from_observation(view, observation, teacher.value_rule)
        stats, telemetry = value_blend_values(env.public_search, legal, cfg=teacher, value_fn=value_fn,
                                              research_seed=research_seed, root=root)
    except RootRefused as refusal:
        fallback = view.playout_choice(observation, rng, teacher.playout_policy)
        return DecisionResult(refusal_class(refusal.error), fallback, None, None, 0, None)
    except BranchCensorRefusal as refusal:
        # value_blend_values closed every branch and arena before this reached here.
        return _branch_refused(refusal, view.playout_choice(observation, rng, teacher.playout_policy))
    best = max(stat.mean for stat in stats.values())
    choice = rng.choice([action for action, stat in stats.items() if stat.mean == best])
    values = {str(action): [stat.mean, stat.visits] for action, stat in stats.items()}
    cpu_seconds = process_time() - start
    if search_log is not None:
        simulations = (telemetry.playout_simulations, telemetry.value_rows)
        search_log.append(SearchRecord(canonical_payload(choice, stats, legal, simulations), telemetry))
    return DecisionResult("searched", choice, values, cpu_seconds, sum(stat.refused for stat in stats.values()),
                          telemetry.playout_simulations)


# Loaded students' value functions in this process, by (absolute student directory, checkpoint sha, summary sha).
_VALUE_FNS: dict = {}
# This process's eager loads (``init_search_worker``), by the same key: the load record, or the load's error.
_WORKER_LOADS: dict = {}


def _value_fn_key(teacher: ValueBlendConfig) -> tuple[str, str, str]:
    student = Path(teacher.student)
    student = (student if student.is_absolute() else _ROOT / student).resolve()
    return str(student), teacher.checkpoint_sha256, teacher.training_summary_sha256


def value_fn_for(teacher: ValueBlendConfig) -> ValueFn:
    """The teacher's student value, loaded once per process (``init_search_worker`` calls this first)."""
    key = _value_fn_key(teacher)
    if key not in _VALUE_FNS:
        _VALUE_FNS[key] = load_value_fn(*key)
    return _VALUE_FNS[key]


def _loads_a_model(teacher) -> bool:
    """A value-blend teacher with a value term (λ = 0 delegates to the one-move teacher and loads nothing)."""
    return isinstance(teacher, ValueBlendConfig) and teacher.lam > 0


def init_search_worker(teacher) -> None:
    """The worker initializer (serially, the driver before its first case): load the teacher's value function now,
    once per process, so that no case or decision is charged for it. A failed load is kept, and raised with its own
    message by this process's cases (``worker_model_load``), never as a broken pool. Other teachers load nothing."""
    if not _loads_a_model(teacher):
        return
    key = _value_fn_key(teacher)
    reused = key in _VALUE_FNS
    try:
        value_fn = value_fn_for(teacher)
    except Exception as error:  # kept: every case of this worker re-raises it
        _WORKER_LOADS[key] = error
        return
    _WORKER_LOADS[key] = {"pid": os.getpid(), **value_fn.load_timing, "reused": reused}


def worker_model_load(teacher) -> dict | None:
    """This process's model load for ``teacher`` (``{"pid", "cpu_seconds", "wall_seconds", "reused"}``), or None
    when the teacher loads no model. Raises the load's error, or when the process was never initialised: a case
    never loads the model lazily."""
    if not _loads_a_model(teacher):
        return None
    load = _WORKER_LOADS.get(_value_fn_key(teacher))
    if load is None:
        raise RuntimeError("the worker was not initialised: a value-blend teacher's value function loads in the "
                           "worker initializer, before any case")
    if isinstance(load, BaseException):
        raise load
    return dict(load)


def refuse_value_blend(teacher, where: str) -> None:
    """Value-blend support in ``where`` (the labeller, full runs) is deferred to the round machinery."""
    if isinstance(teacher, ValueBlendConfig):
        raise ValueError(f"value-blend teachers are not supported in {where} (deferred to the round machinery)")


def value_blend_summary(teacher: ValueBlendConfig, records, loads, *, searched: int, search_cpu: float,
                        workers: int) -> dict:
    """A value-blend summary's ``value_blend`` block: the student pins, ``lambda``, ``samples`` and ``value_samples``;
    the summed ``ValueTelemetry`` of ``records`` (None at λ = 0); search CPU per searched decision (model loads
    excluded); each worker's model load (``loads``, one per case, deduplicated by process, in first-seen order); and
    the worker count."""
    telemetry = sum_telemetry(records)
    by_process: dict = {}
    for load in loads:
        if load is not None:
            by_process.setdefault(load["pid"], {key: value for key, value in load.items() if key != "pid"})
    return {"student": teacher.student, "checkpoint_sha256": teacher.checkpoint_sha256,
            "training_summary_sha256": teacher.training_summary_sha256, "lambda": teacher.lam,
            "samples": teacher.samples, "value_samples": teacher.value_samples,
            "telemetry": None if telemetry is None else telemetry.as_dict(), "searched_decisions": searched,
            "search_cpu_seconds_per_searched_decision": search_cpu / searched if searched else None,
            "model_loads": list(by_process.values()), "workers": workers}


def _live_compact_descriptor():
    """The live Gym's compact Standard combat descriptor at the pinned preset (a throwaway env; no gameplay)."""
    from scripts.neural import full_run_entry as full

    return full.compact_descriptor()


def _value_player(checkpoint, schema, identity, model_config):
    """The student checkpoint on CPU, one torch thread, in evaluation mode, after the checkpoint identity checks."""
    from spire_learn.neural.policy_player import CheckpointPlayer

    return CheckpointPlayer(checkpoint, schema, seed=0, model_config=model_config, expected_identity=identity,
                            deterministic=True)


def load_value_fn(student_dir_abs, checkpoint_sha256, training_summary_sha256) -> ValueFn:
    """Load a finished distillation output's chosen checkpoint as a ``realised_v2`` value function (torch).

    The training summary must hash to ``training_summary_sha256`` and the chosen checkpoint directory (resolved and
    identity-checked as ``full_run_entry.resolve_student`` does) to ``checkpoint_sha256``. The student's training view
    is its summary's ``run_metadata.standard_view_fingerprint``; its recorded descriptor and training Gym revision are
    not used (S1 records neither usably). The live compact descriptor, and later every value arena's
    (``ValueFn.check_arena``), must be that view, the live contract's preset view, and map to the checkpoint's
    ``standard-standalone`` raw-mode mapping. ``load_timing`` records the load's CPU and wall seconds.
    """
    from scripts.neural import distill_label_entry as label
    from scripts.neural import full_run_entry as full
    from spire_learn.neural.schema import parse_combat_descriptor

    cpu, wall = process_time(), perf_counter()
    student = Path(student_dir_abs)
    if not student.is_absolute():
        raise ValueError("the value-blend student directory must be an absolute path")
    data = (student / "summary.json").read_bytes()
    if sha256(data).hexdigest() != training_summary_sha256:
        raise ValueError(f"the student training summary {student / 'summary.json'} differs from its pinned sha256")
    fingerprint = (json.loads(data).get("run_metadata") or {}).get("standard_view_fingerprint")
    if not isinstance(fingerprint, str):
        raise ValueError("the student training summary records no run_metadata.standard_view_fingerprint")
    record = full.resolve_student(str(student))
    if record["training_summary_sha256"] != training_summary_sha256:
        raise ValueError("the student training summary changed while loading")
    if label.checkpoint_sha256(Path(record["checkpoint"]))["sha256"] != checkpoint_sha256:
        raise ValueError(f"the student checkpoint {record['checkpoint']} differs from its pinned sha256")
    identity, model_config = full.student_model()
    contract = search_view._native_contract()
    descriptor = _live_compact_descriptor()
    schema = parse_combat_descriptor(descriptor, revision=contract.source_revision)
    player = _value_player(record["checkpoint"], schema, identity, model_config)
    mapping = dict(player.identity["accepted_raw_mode_mappings"]).get("standard-standalone")
    if not isinstance(mapping, str) or not mapping:
        raise ValueError("the student checkpoint records no standard-standalone raw-mode mapping")
    value_fn = ValueFn(player, schema=schema, fingerprint=fingerprint, mapping=mapping, contract=contract)
    value_fn.check_arena(descriptor)
    value_fn.load_timing = {"cpu_seconds": process_time() - cpu, "wall_seconds": perf_counter() - wall}
    return value_fn


def _public_turn(observation, turn_column):
    if observation["player_known"][turn_column] != 1:
        raise RuntimeError("Fight turn cap requires a known public player turn")
    return int(observation["player"][turn_column])


def _resources(view, observation):
    """Public HP, max HP and held potion kinds of one observation."""
    return view.player_hp_now(observation), view.player_max_hp(observation), Counter(view.potion_kinds(observation))


def _resource_fields(view, start, end):
    hp_start, max_hp_start, held = start
    _, max_hp_end, kept = end
    prices = view.potion_price_table(_REFERENCE_PRICES)
    try:
        spent = (sum(prices[kind] * n for kind, n in (held - kept).items())
                 - sum(prices[kind] * n for kind, n in (kept - held).items()))
    except KeyError as error:
        raise ValueError(f"potion kind {error.args[0]} has no price") from None
    return {"hp_start": int(hp_start), "max_hp_start": int(max_hp_start), "max_hp_end": int(max_hp_end),
            "potions_start": sum(held.values()), "potions_end": sum(kept.values()),
            "potion_hp_spent": float(spent)}


def branch_censor_key(row) -> str:
    """The ``FaultCensor.key`` (``capacity:<group>`` or ``issued_combat_cards``) of a decision row refused by a
    search branch; a row whose ``refusal_detail`` is missing or does not match its root raises."""
    censor = fault_censors.censor_from_json(row.get("refusal_detail"))
    if censor is None or search_view.branch_refusal_root(censor.reason) != row["root"]:
        raise RuntimeError(f"decision root {row['root']!r} has no matching branch refusal detail")
    return censor.key


def step_fault_censor(env, error):
    """Ruling 2: the censor for the exception ``env.step`` raised in ``play_fight``, or None (the error stands).

    The labeller's fight (``_SearchFight``) reads its vector's slot status; a scalar ``StandardCombatEnv`` uses the
    scalar rule (``censor.scalar_step_censor``: a ``capacity`` cause read now; an ``issued_combat_cards`` bound has no
    public commit evidence there and stays an error).
    """
    hook = getattr(env, "step_fault_censor", None)
    if callable(hook):
        return hook(error)
    return fault_censors.scalar_step_censor(env, error)


def play_fight(env, case, view, turn_column, teacher, *, research_seed,
               max_steps=1024, max_turn_actions=500, chooser=None, observer=None, finisher=None, search_log=None):
    """Play one fight with the teacher; the caps, censors and resource fields live only here.

    Optional hooks (the defaults play the teacher's move and change nothing):

    - ``chooser(observation, legal, teacher_result, rng) -> action`` picks the move to play;
      ``teacher_result`` is ``_decision``'s ``DecisionResult`` ``(root, choice, values, cpu_seconds,
      refusals, simulations, refusal_detail)`` and ``rng`` the fight's teacher Random. The move must be legal.
      A decision row's ``choice`` is the move actually played; the distillation label entry keeps the
      teacher's choice (from ``teacher_result``) separately from the played move.
    - ``observer(observation, decision, turn)`` sees each decision row with the decision's own
      observation and public turn, before the move is stepped.
    - ``finisher(final_observation, info, outcome, censor_reason)`` sees the fight's end state
      (the observation potion kinds, max HP and cleanup HP are read from), once, before return.
    - ``search_log``, a list, receives each searched decision's ``SearchRecord`` (``_decision``), in order.

    A committed live step's Capacity or ``issued_combat_cards`` fault with positive commit evidence (user Ruling 2,
    ``step_fault_censor``) ends the fight ``censored`` with ``censor_reason`` ``capacity`` or
    ``issued_combat_cards`` and ``censor_detail``; the faulting decision is kept. Every other fault raises.
    A root refused by a search branch's Capacity or ``issued_combat_cards`` fault never censors the fight: its row
    has root ``branch_capacity`` or ``branch_issued_combat_cards`` and ``refusal_detail`` (the ``FaultCensor``'s
    ``to_json``), and the public fallback is stepped like any refused root's.
    """
    wall_start, cpu_start = perf_counter(), process_time()
    observation, info = env.reset(case)
    # Read the reset resources before the first step.
    start = _resources(view, observation)
    rng = random.Random(research_seed)
    decisions = []
    turn_actions = 0
    censor_reason = censor_detail = None
    reward = None
    while info.get("phase") != "terminal":
        step = len(decisions)
        if step == max_steps:
            censor_reason = "step_cap"
            break
        turn = _public_turn(observation, turn_column)
        legal = view.legal(observation)
        if not legal:
            raise RuntimeError(f"Live fight has no legal action at step {step}")
        seed = decision_research_seed(research_seed, step, max_steps)
        extra = {} if search_log is None else {"search_log": search_log}
        teacher_result = _decision(env, observation, legal, view, teacher, rng, seed, **extra)
        action = teacher_result.choice
        if chooser is not None:
            action = chooser(observation, legal, teacher_result, rng)
            if action not in legal:
                raise RuntimeError(f"Chooser played an action outside the legal set at step {step}")
        decision = {
            "case_id": case["case_id"], "step": step, "action_prefix_length": step,
            "root": teacher_result.root, "values": teacher_result.values, "choice": action,
            "cpu_seconds": teacher_result.cpu_seconds, "research_seed": seed,
            "branch_refusals": teacher_result.refusals, "simulations": teacher_result.simulations,
            **({"refusal_detail": teacher_result.refusal_detail.to_json()}
               if teacher_result.refusal_detail is not None else {}),
        }
        if observer is not None:
            observer(observation, decision, turn)
        try:
            observation, reward, done, truncated, info = env.step(action)
        except Exception as error:
            fault = step_fault_censor(env, error)
            if fault is None:
                raise
            # Ruling 2: the committed action is accepted and the fight is censored; the env is never stepped again.
            decisions.append(decision)
            censor_reason, censor_detail = fault.reason, fault.detail_dict()
            break
        decisions.append(decision)
        if truncated:
            raise RuntimeError("Unexpected native Standalone combat truncation")
        if done:
            break
        turn_actions = turn_actions + 1 if _public_turn(observation, turn_column) == turn else 0
        if turn_actions == max_turn_actions:
            censor_reason = "turn_cap"
            break

    outcome = "censored" if censor_reason else info.get("terminal_reason")
    if censor_reason is None and (
        outcome not in TERMINAL_REWARDS or reward is not None and reward != TERMINAL_REWARDS[outcome]
    ):
        raise RuntimeError("Terminal fight has an invalid public outcome or reward")
    if finisher is not None:
        finisher(observation, info, outcome, censor_reason)
    hp = info.get("hp_after_cleanup") if censor_reason is None else None
    return {
        "case_id": case["case_id"], "outcome": outcome, "censor_reason": censor_reason,
        **({"censor_detail": censor_detail} if censor_detail is not None else {}),
        "steps": len(decisions), "hp_after_cleanup": None if hp is None else int(hp),
        **_resource_fields(view, start, _resources(view, observation)),
        "cpu_seconds": process_time() - cpu_start, "wall_seconds": perf_counter() - wall_start,
    }, decisions


def _run_case(job):
    """One fight in a worker: ``(fight row, decision rows, search records, model load)``. The records (a
    ``SearchRecord`` per searched decision) and the worker's model load (``worker_model_load``) travel back with the
    case, so the parent sums telemetry and payloads across workers."""
    case, split, teacher, seed, max_steps, max_turn_actions = job
    model_load = worker_model_load(teacher)
    with _fight_env(case, split) as (env, descriptor):
        player = next(tensor for tensor in descriptor["tensors"] if tensor["key"] == "player")
        turn_column = [column["field"] for column in player["columns"]].index("turn")
        search_log = []
        fight, decisions = play_fight(env, case, View(descriptor), turn_column, teacher, research_seed=seed,
                                      max_steps=max_steps, max_turn_actions=max_turn_actions, search_log=search_log)
        return fight, decisions, search_log, model_load


def _results(jobs, parallel, *, teacher=None):
    """Each case's ``_run_case`` result in job order. With ``teacher``, every worker (serially, this process) runs
    ``init_search_worker`` before its first case."""
    if parallel == 1:
        if teacher is not None:
            init_search_worker(teacher)
        yield from map(_run_case, jobs)
        return
    initializer = {} if teacher is None else {"initializer": init_search_worker, "initargs": (teacher,)}
    pool = ProcessPoolExecutor(max_workers=parallel, mp_context=multiprocessing.get_context("spawn"), **initializer)
    try:
        yield from pool.map(_run_case, jobs)
    finally:
        pool.shutdown(cancel_futures=True)


def _value_fields(fields):
    """Parse optional value_rule and playout_policy; the v1 defaults are dropped so v1 identities hold."""
    parsed = {}
    if "value_rule" in fields:
        if not isinstance(fields["value_rule"], dict):
            raise ValueError("value_rule must be a value rule identity object")
        rule = ValueRule.from_identity(fields["value_rule"])
        if rule != _FLAT:
            parsed["value_rule"] = rule
    if fields.get("playout_policy", "uniform-v1") != "uniform-v1":
        parsed["playout_policy"] = fields["playout_policy"]
    return parsed


def _uncalibrated(name, panel, calibrated, allow_uncalibrated):
    if panel and not calibrated and not allow_uncalibrated:
        raise ValueError(f"{name} is uncalibrated; use --train-sample during calibration "
                         "or --allow-uncalibrated")


def _scaled_one_move_fits(samples, playout_steps):
    """A scaled one-move arena at the validated width stays within the Gym's lifetime branch and total-step caps."""
    width = samples * _VALIDATED_LEGAL_WIDTH
    return width + 8 <= _MAX_BRANCHES and width * (playout_steps + 2) <= _MAX_TOTAL_STEPS


def _teacher(path, name, panel, *, allow_uncalibrated=False, data=None):
    """``data``, when given, is the teachers file's bytes as the caller already read (and hashed) them."""
    teachers = json.loads(path.read_text() if data is None else data)["teachers"]
    if name not in teachers:
        raise ValueError(f"unknown teacher {name!r}; valid teachers: {', '.join(sorted(teachers))}")
    row = teachers[name]
    if row.get("kind") == "value-blend":
        # Its identity is its whole JSON form (every field, lam as lambda).
        teacher = ValueBlendConfig.from_json(row)
        _uncalibrated(name, panel, teacher.calibrated, allow_uncalibrated)
        return teacher, content_sha256(teacher.as_json()), teacher.calibrated
    if row.get("kind") == "one-move":
        # 32 samples is the calibrated cost unit. Only an uncalibrated row may scale it (the boss-wall probe's
        # onemove-10x-v2), within the arena caps above; its identity then hashes its own sample count.
        samples = row.get("samples")
        scaled = (row.get("calibrated", True) is not True and type(samples) is int and samples != 32
                  and 1 <= samples <= _MAX_SCALED_SAMPLES and _scaled_one_move_fits(samples, 80))
        current = {"samples": samples if scaled else 32, "playout_steps": 80}
        expected = {"kind": "one-move", **current}
        extra = {key: row[key] for key in ("calibrated", "value_rule", "playout_policy") if key in row}
        backend = row.get("playout_backend", "python")
        if backend not in ("python", "native"):
            raise ValueError(f"{name} playout_backend must be python or native")
        if backend == "native":
            current["playout_backend"] = expected["playout_backend"] = "native"
        elif "playout_backend" in row:
            expected["playout_backend"] = "python"
        if extra:
            expected.update(extra)
        if row != expected:
            raise ValueError(f"{name} must use one-move search with 32 samples (or, uncalibrated, 1.."
                             f"{_MAX_SCALED_SAMPLES}) and 80 playout steps")
        values = _value_fields(row)
        check_value_options(values.get("value_rule", _FLAT), values.get("playout_policy", "uniform-v1"), backend)
        current.update(values)
        calibrated = row.get("calibrated", True) is True
        _uncalibrated(name, panel, calibrated, allow_uncalibrated)
        identity = {key: value for key, value in row.items()
                    if key not in ("calibrated", "value_rule", "playout_policy")}
        if backend == "python":
            identity.pop("playout_backend", None)
        identity.update({"branch_layout": "compact", "workers": 1})
        if "playout_backend" in current:
            identity["playout_rule_id"] = playout_rule_id(current.get("playout_policy", "uniform-v1"))
        identity.update(_json_values(values))
        return current, content_sha256(identity), calibrated
    calibrated = row["calibrated"] is True
    _uncalibrated(name, panel, calibrated, allow_uncalibrated)
    config = {key: value for key, value in row["config"].items() if key not in ("value_rule", "playout_policy")}
    config.update(_value_fields(row["config"]))
    if config.get("widening") is not None:
        config = {**config, "widening": tuple(config["widening"])}
    teacher = TeacherConfig(**config)
    if teacher.branch_layout != "compact" or teacher.workers != 1:
        raise ValueError("Tree teachers require compact search with one worker")
    return teacher, config_sha256(teacher), calibrated


def _json_values(fields):
    """JSON-safe value fields: a value rule as its identity object."""
    return {key: value.as_identity() if isinstance(value, ValueRule) else value for key, value in fields.items()}


def _teacher_config(teacher):
    if isinstance(teacher, ValueBlendConfig):
        return teacher.as_json()
    return config_identity(teacher) if isinstance(teacher, TeacherConfig) else _json_values(teacher)


def _native_backend(teacher):
    if isinstance(teacher, (TeacherConfig, ValueBlendConfig)):
        return teacher.playout_backend == "native"
    return teacher.get("playout_backend") == "native"


def _run(args, output, *, memory=None):
    """Play the selected fights and write fights.jsonl, decisions.jsonl and summary.json (last) under ``output``.
    ``memory`` is the entry's ``MemoryEvidence`` (started here when not given)."""
    memory = MemoryEvidence.start() if memory is None else memory
    # Callers that build args without the flag keep today's calibration guard.
    allow_uncalibrated = getattr(args, "allow_uncalibrated", False) is True
    teacher, teacher_sha, calibrated = _teacher(args.teachers, args.teacher, args.panel,
                                                allow_uncalibrated=allow_uncalibrated)

    from spire_lab import _native
    recipe = load_recipe(args.recipe)
    gym_build = dict(_native.build_info())
    if not isinstance(recipe, StandardRecipe):
        raise ValueError("Teacher entry requires a Standard recipe")
    try:
        contract = contract_for_revision(recipe.gym_revision)
    except ValueError as error:
        raise ValueError(f"Teacher entry requires a supported Gym revision: {error}") from error
    revision = contract.source_revision
    # The live Gym may be the table's revision or a drop-in in its rules epoch; its own contract
    # decides the compact view, and its revision and build are what the provenance records.
    live_revision = gym_build.get("revision")
    if not accepts_recorded_revision(live_revision, revision):
        raise ValueError(f"Teacher entry requires a Standard recipe and Gym revision {revision} "
                         "(or one in its rules epoch) with compact views")
    live = contract_for_revision(live_revision)
    if STANDARD_COMPACT_PRESET not in live.standard_compact_fingerprints:
        raise ValueError(f"Teacher entry requires a Standard recipe and Gym revision {revision} "
                         "(or one in its rules epoch) with compact views")

    if args.panel:
        split = "selection"
        panel = build_panel(recipe, split, kind=args.panel)
        cases = panel["manifest"]["cases"]
        identity = {key: panel[key] for key in ("panel_identity", "panel_sha256", "manifest_sha256")}
    else:
        split = "train"
        cases = sample_train_cases(recipe.states_for(split), args.train_sample, args.seed)
        identity = {"train_sample": args.train_sample, "level": 0, "sample_seed": args.seed}
    if args.limit:
        cases = cases[::max(1, len(cases) // args.limit)][:args.limit]
    if not cases:
        raise ValueError("No fights selected")
    _, playout_policy = _value_options(teacher)
    if _native_backend(teacher) and playout_policy != "uniform-v1":
        # Native v2 playouts need the live Gym's tiered rule; refuse before any preflight or output.
        require_tiered_playouts(live)
    descriptor = preflight(cases, split)

    if getattr(args, "exclusive_output", False) is True:
        require_launch_record(output)
    else:
        output.mkdir(parents=True, exist_ok=True)
    destinations = [output / filename for filename in ("fights.jsonl", "decisions.jsonl", "summary.json")]
    if any(path.exists() or path.is_symlink() for path in destinations):
        raise FileExistsError("Teacher output files already exist")
    jobs = [(case, split, teacher, case_research_seed(args.seed, index),
             args.max_steps, args.max_turn_actions) for index, case in enumerate(cases)]
    outcomes, roots, branch_censors = Counter(), Counter(), Counter()
    search_cpu = fight_cpu = refusals = 0
    records, loads, censored = [], [], []
    wall_start = perf_counter()
    with destinations[0].open("x", encoding="utf-8") as fights, destinations[1].open("x", encoding="utf-8") as decisions:
        for fight, rows, case_records, model_load in _results(jobs, args.parallel, teacher=teacher):
            records.extend(case_records)
            loads.append(model_load)
            outcomes[fight["outcome"]] += 1
            if fight.get("censor_reason") is not None:
                censored.append(fight)
            fight_cpu += fight["cpu_seconds"]
            fights.write(json.dumps(fight, sort_keys=True, allow_nan=False) + "\n")
            for row in rows:
                roots[row["root"]] += 1
                if row["root"] == "searched":
                    search_cpu += row["cpu_seconds"]
                refusals += row["branch_refusals"]
                if row["root"] in search_view.BRANCH_REFUSAL_ROOTS:
                    branch_censors[branch_censor_key(row)] += 1
                decisions.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")

    searched = roots["searched"]
    summary = {
        "schema": "spire-learn-search-teacher-entry-v1", "cases": len(cases), "wins": outcomes["victory"],
        "outcomes": dict(outcomes), **fault_censors.tallies(censored), "roots": dict(roots),
        "branch_refusals": refusals, "branch_censor_refusals": dict(sorted(branch_censors.items())),
        "searched_decisions": searched, "cpu_seconds_per_searched_decision": search_cpu / searched if searched else None,
        "fight_cpu_seconds": fight_cpu, "fight_run_wall_seconds": perf_counter() - wall_start,
        "provenance": {
            "gym_revision": live_revision, "gym_build": gym_build,
            "recipe_sha256": sha256(args.recipe.read_bytes()).hexdigest(), "states_table_sha256": recipe.table_sha256,
            "panel": args.panel, "split": split, **identity, "case_manifest_sha256": content_sha256(cases),
            "teacher": args.teacher, "calibrated": calibrated, "config_sha256": teacher_sha,
            "teacher_config": _teacher_config(teacher),
            **({"uncalibrated_allowed": True} if allow_uncalibrated else {}),
            "seed": args.seed, "environment_seeds": [case["environment_seed"] for case in cases],
            "research_seed_rule": RESEARCH_SEED_RULE,
            "character": recipe.character, "ascension": recipe.ascension, "profile": descriptor["profile_id"],
            "observation_schema": descriptor["schema_id"], "observation_fingerprint": descriptor["fingerprint"],
            "rules_epoch": live.rules_epoch, "capacity_preset": STANDARD_COMPACT_PRESET,
            "reward": TERMINAL_REWARDS, "branch_layout": "compact",
            **({"playout_backend": "native", "playout_rule_id": playout_rule_id(playout_policy)}
               if _native_backend(teacher) else {}),
            "workers": 1, "parallel": args.parallel, "max_steps": args.max_steps,
            "max_turn_actions": args.max_turn_actions, "gpu_seconds": 0,
        },
        "search_payload_sha256": search_payload_sha256(records),
    }
    if isinstance(teacher, ValueBlendConfig):
        summary["value_blend"] = value_blend_summary(teacher, records, loads, searched=searched,
                                                     search_cpu=search_cpu, workers=args.parallel)
    summary["memory_evidence"] = memory.snapshot()
    with destinations[2].open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return summary


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--panel", choices=("selection", "boss"))
    scope.add_argument("--train-sample", type=_positive, metavar="N")
    parser.add_argument("--teacher", required=True, help="a teacher name in --teachers")
    parser.add_argument("--teachers", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=_positive, default=1024)
    parser.add_argument("--max-turn-actions", type=_positive, default=500)
    parser.add_argument("--workers", type=int, choices=(1,), default=1)
    parser.add_argument("--parallel", type=_positive, default=1)
    parser.add_argument("--limit", type=_positive)
    parser.add_argument("--allow-uncalibrated", action="store_true",
                        help="let a teacher marked uncalibrated run on --panel (recorded in provenance)")
    parser.add_argument("--exclusive-output", action="store_true",
                        help="create --output with an exclusive mkdir (its parent must exist) and write its "
                             "launch.json before any result")
    args = parser.parse_args(argv)
    memory = MemoryEvidence.start()

    output = args.output.resolve()
    if not output.is_relative_to((_ROOT / "artifacts").resolve()):
        parser.error("--output must resolve under artifacts/")
    expected = os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT")
    if expected and not output.is_relative_to(Path(expected).resolve()):
        parser.error("--output must be inside SPIRE_LEARN_RUNNER_OUTPUT")
    if not 0 <= args.seed < 1 << 64:
        parser.error("--seed must be an unsigned 64-bit integer")
    if args.exclusive_output:
        exclusive_output(parser, output, entry=_ENTRY, argv=sys.argv[1:] if argv is None else argv)
    args.recipe = _ROOT / args.recipe
    args.teachers = _ROOT / args.teachers
    try:
        summary = _run(args, output, memory=memory)
    except BrokenProcessPool as error:
        return resource_failure(output, memory, error)
    print(json.dumps(summary, sort_keys=True))
    return 0


def require_launch_record(output: Path) -> None:
    """``--exclusive-output`` runs write only into the directory the flag created: it and its launch.json exist."""
    if not (output / LAUNCH).is_file():
        raise FileNotFoundError(f"the exclusive output directory {output} has no {LAUNCH}")


def exclusive_output(parser, output: Path, *, entry: str, argv) -> None:
    """``--exclusive-output``: create ``output`` exclusively and write its launch.json, or stop with a usage error."""
    try:
        create_exclusive_output(output, entry=entry, argv=argv)
    except FileExistsError:
        parser.error("--exclusive-output: the output directory already exists")
    except FileNotFoundError:
        parser.error("--exclusive-output: the output directory's parent does not exist")


def resource_failure(output: Path, memory: MemoryEvidence, error: BaseException) -> int:
    """A broken worker pool: write resource-failure.json in ``output`` and return the entry's non-zero exit."""
    path = write_resource_failure(output, memory, error)
    print(json.dumps({"resource_failure": str(path), "error": str(error)}, sort_keys=True), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
