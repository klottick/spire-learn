#!/usr/bin/env python3.12
"""Probe how Spire Gym reports a committed ``combat_cards`` Capacity fault (Gym v1.2.9 re-pin, Task 4 Step 1).

Runs in the offline runtime container. It is read-only and uses the Gym only: no Learn model, checkpoint, table or
record. It plays one authored standalone fixture (``standalone_entry``): 998 Strikes plus Transmutation, Transmutation
alone in hand at energy 26, against ``jaw_worm`` at 999 HP and ascension 20, modelled on the input of the Gym test
``tests/python/env/test_k79_long_combat.py::transmutation``. The fight starts with 999 ``combat_cards`` rows and the
first card play adds 26 more, past the 1,024-row capacity of both the dense view and the compact Bounds preset.

It records, for each layout, and writes ``probe.json`` to ``$SPIRE_LEARN_RUNNER_OUTPUT``:
  (a) ``StandardCombatEnv.step``, dense and compact Bounds: the exception class, its text and ``fault_cause()``;
  (b) ``StandardCombatVectorEnv(fault_policy="freeze")``: the batch fault, its slot records (``committed``,
      ``capacity``) and ``fault_cause(0)``;
  (c) ``close()`` after the freeze.
Each env takes one live step only: the fault is recorded with its cause, then the env is closed. Nothing is retried,
and nothing else is played.

    runtime_container.py --profile configs/neural/gym-1.2.9/runtime.json --entry capacity_probe_entry.py \\
        --output <abs dir> --cpus 2 --memory 4g --timeout 600 --authority ...

``--case dense-run --student DIR --policy DIR --policy-sha SHA`` (Task 4 Step 1 (d), after the Task 3 pins merge) is
the dense Run case. ``--policy-sha`` must equal the SHA-256 of ``DIR/summary.json`` (the pinned stage-2 policy's,
``PSHA``); ``--student`` is the receipted S1. It plays ``selection-256`` runs 0, 1, ... 31 in index order (controller
ruling T4-P1) with the ``s1`` arm's players (``full_run_entry.run_chunk``: ``student:`` S1, ``stage2:`` policy,
research seed 2026120101, no recording), logging every accepted action index, each published Run observation's
occupied ``combat_cards`` rows and each boundary's public combat visit, and stops at the first run with a qualifying
fight; its index and seed are recorded (``scan`` lists every run played), and if none of the 32 qualifies the probe
fails with that count. In that run, the first fight whose occupied count rises above its start count ``c0`` (with
every earlier boundary within ``c0``) gives two shapes:

  - ``fight``: ``capacities={"combat_cards": c0}``; the step at prefix ``k`` (the action whose boundary first exceeds
    ``c0``) must raise, an open fight's step;
  - ``entering``: ``capacities={"combat_cards": c0 - 1}``; the step that enters that fight (prefix ``k_enter``) must
    fail at publication: the no-open-fight shape (every earlier boundary within ``c0 - 1``; a fight entered straight
    from another fight is not this shape and is reported as such).

Each shape is verified on a fresh ``RunEnv("ironclad", 20, profile="standard", partition="selection",
capacities=..., record_replay=True)`` replaying the logged indices: every action before ``k`` succeeds, the first
failure is the step at ``k``, and at default capacities the same step publishes the new rows (a control replay per
shape, whose healthy record also classifies the earlier starts). It records the
exception class and text, ``fault_cause()``, ``censor.scalar_step_censor``, the record's ``fault.committed`` and
``fault.gameplay_recorded`` and its step count (never the record, its seed or ``fault.action``), each earlier fight
start's ``run_recipes.classify_start`` class, that nothing was redispatched, ``close()``, and that a fresh env resets
the next run (index + 1) and takes one step. A read fault (case (f)) records its cause and record flags too.
``shape_checks`` lists what each shape must show (group, stage, open-fight state, both record flags and ``k + 1``
steps, earlier starts as on the control, ``close()``, the control); the fixture is emitted only when both shapes and
the fresh run pass every check, and is None otherwise. ``probe.json`` gains ``dense_run`` with a ``fixture`` block (panel, run index, run seed,
``N`` and ``k`` per shape, the S1 and policy target digests) for ``tests/fixtures/repin-129/dense-run.json``; the
fixture PR adds the SHA-256 of ``probe.json``. A smaller ``N`` that fails earlier is never accepted.

    runtime_container.py ... --entry capacity_probe_entry.py --output <abs dir> --cpus 2 --memory 8g \\
        --timeout 7200 -- --case dense-run --student $S1 --policy $P --policy-sha $PSHA
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]

SCHEMA = "spire-learn-capacity-probe-v1"
BOUNDS = "standard-combat-compact-v1"
ENTRY_ID = "repin-129-capacity-transmutation-26"
ENERGY = 26
STRIKES = 998
RESET_SEED = 7
LAYOUTS = {"dense": {}, "compact-bounds": {"observation": "compact", "capacity_preset": BOUNDS}}


def _card(name: str) -> dict:
    return {"card": name, "upgrades": 0, "misc": 0}


def standalone_entry() -> dict:
    """The capacity fixture: 998 Strikes plus Transmutation, Transmutation alone in hand at energy 26."""
    return {
        "id": ENTRY_ID, "character": "ironclad", "ascension": 20, "encounter": "jaw_worm",
        "hp": 999, "max_hp": 999, "gold": 0,
        "deck": [_card("strike")] * STRIKES + [_card("transmutation")],
        "relics": [], "relic_counters": {}, "potions": [None, None],
        "position": {"player": {"energy": ENERGY},
                     "piles": {"hand": [_card("transmutation")], "draw": [_card("strike")] * STRIKES}},
    }


def catalog() -> dict:
    return {"catalog_schema_id": "spire-gym-standard-combat-catalog-v1", "profile_id": "standard-combat-v1",
            "entries": [standalone_entry()]}


def _jsonable(value):
    """Plain JSON values from Gym returns (dicts, sequences, numpy scalars); anything else as its repr."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if callable(getattr(value, "tolist", None)):
        return _jsonable(value.tolist())
    return repr(value)


def _error(error: BaseException) -> dict:
    """An exception's public face: class, text and the typed attributes the Gym attaches."""
    record = {"raised": True, "exception_type": type(error).__name__,
              "exception_mro": [cls.__name__ for cls in type(error).__mro__[1:] if cls is not object],
              "message": str(error)}
    for name in ("bound", "fault_class", "operation", "policy", "slots"):
        if hasattr(error, name):
            record[name] = _jsonable(getattr(error, name))
    return record


def _flat(values) -> list:
    if isinstance(values, list):
        return [item for value in values for item in _flat(value)]
    return [values]


def _rows(occupied) -> int:
    """Occupied ``combat_cards`` rows of one observation slot."""
    return sum(1 for value in _flat(occupied) if value)


def _play_card(spec: dict, mask: list, actions: list) -> int:
    """The first legal ``play_card`` action of one observation slot (the only card in hand is Transmutation)."""
    tensor = next(item for item in spec["tensors"] if item["key"] == "actions")
    verb = tensor["fields"].index("verb")
    verbs = spec["vocabularies"]["verb"]
    for index, legal in enumerate(_flat(mask)):
        if legal and verbs[int(actions[index][verb])] == "play_card":
            return index
    raise RuntimeError("the fixture has no legal play_card action")


def _call(record: dict, name: str, function, *, keep: bool = False) -> object:
    """Run one Gym call once and record its exception (never retried) or ``{"raised": False}``.

    ``keep`` also records the call's JSON-safe return value as ``value``.
    """
    try:
        result = function()
    except Exception as error:  # the probe's purpose is to record the Gym's error
        record[name] = _error(error)
        return None
    record[name] = {"raised": False, **({"value": _jsonable(result)} if keep else {})}
    return result


def probe_scalar(gymnasium, layout: str) -> dict:
    """(a) and (c) on ``StandardCombatEnv`` in one layout."""
    env = gymnasium.StandardCombatEnv(catalog(), partition="train", **LAYOUTS[layout])
    record = {"env": "StandardCombatEnv", "layout": layout, "options": dict(LAYOUTS[layout])}
    try:
        spec = env.observation_spec()
        observation, _ = env.reset(seed=RESET_SEED)
        record["reset_rows"] = _rows(observation["combat_cards_occupied"].tolist())
        action = _play_card(spec, observation["action_mask"].tolist(), observation["actions"].tolist())
        record["action"] = action
        result = _call(record, "step", lambda: env.step(action))
        if result is not None:
            successor, reward, terminated, truncated, _ = result
            record["step"].update(rows=_rows(successor["combat_cards_occupied"].tolist()), reward=float(reward),
                                  terminated=bool(terminated), truncated=bool(truncated))
        _call(record, "fault_cause", env.fault_cause, keep=True)
    finally:
        _call(record, "close", env.close)
    return record


def probe_vector(gymnasium, layout: str) -> dict:
    """(b) and (c) on ``StandardCombatVectorEnv(fault_policy="freeze")`` with one slot in one layout."""
    env = gymnasium.StandardCombatVectorEnv(catalog(), 1, partition="train", fault_policy="freeze",
                                            **LAYOUTS[layout])
    record = {"env": "StandardCombatVectorEnv", "layout": layout, "fault_policy": "freeze",
              "options": dict(LAYOUTS[layout])}
    try:
        spec = env.observation_spec()
        observation, _ = env.reset(seed=[RESET_SEED], options={"entry_ids": [ENTRY_ID]})
        record["reset_rows"] = _rows(observation["combat_cards_occupied"].tolist()[0])
        action = _play_card(spec, observation["action_mask"].tolist()[0], observation["actions"].tolist()[0])
        record["action"] = action
        import numpy

        result = _call(record, "step", lambda: env.step(numpy.asarray([action], dtype=numpy.int64)))
        if result is not None:
            successor, rewards, terminated, truncated, _ = result
            record["step"].update(rows=_rows(successor["combat_cards_occupied"].tolist()[0]),
                                  reward=float(rewards[0]), terminated=bool(terminated[0]),
                                  truncated=bool(truncated[0]))
        _call(record, "fault_cause", lambda: env.fault_cause(0), keep=True)
    finally:
        _call(record, "close", env.close)
    return record


def run_probe() -> dict:
    from spire_lab import _native
    from spire_lab import gymnasium

    entry = standalone_entry()
    document = {
        "schema": SCHEMA,
        "gym_build": _jsonable(dict(_native.build_info())),
        "fixture": {"entry_id": ENTRY_ID,
                    "entry_sha256": hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest(),
                    "strikes": STRIKES, "energy": ENERGY, "encounter": entry["encounter"], "hp": entry["hp"],
                    "ascension": entry["ascension"], "reset_seed": RESET_SEED},
        "cases": {},
    }
    for layout in LAYOUTS:
        document["cases"][f"standalone-{layout}"] = probe_scalar(gymnasium, layout)
    for layout in LAYOUTS:
        document["cases"][f"vector-freeze-{layout}"] = probe_vector(gymnasium, layout)
    return document


# --- (d) the dense Run case ------------------------------------------------------------------------------------------

DENSE_RUN_PANEL = "selection-256"
DENSE_RUN_SCAN = 32  # controller ruling T4-P1: runs 0..31 of the panel, in index order; the first qualifying is used
DENSE_RUN_SEED = 2026120101  # the s1 arm's research seed (Task 6)
COMBAT_CARDS = "combat_cards"


class ProbeError(RuntimeError):
    """The dense Run probe could not establish a fixture (reported, never retried)."""


def _occupied_key(spec: dict) -> str:
    """The Run observation key holding ``combat_cards`` occupancy, from the live descriptor."""
    for tensor in spec.get("tensors", ()):
        if tensor.get("key") == COMBAT_CARDS and tensor.get("occupied_key"):
            return tensor["occupied_key"]
    return f"{COMBAT_CARDS}_occupied"


def _count(observation: dict, key: str) -> int:
    if key not in observation:
        raise ProbeError(f"the Run observation has no {key!r}")
    return _rows(_jsonable(observation[key]))


class PlayLog:
    """The logged run: accepted action indices, each boundary's occupied combat_cards rows and public combat visit."""

    def __init__(self):
        self.actions: list[int] = []
        self.counts: list[int] = []
        self.visits: dict[int, int | None] = {}
        self.key = None


class LoggedRun:
    """A ``RunEnv`` that logs what ``play_run`` does with it; everything else is the wrapped env's."""

    def __init__(self, env, log: PlayLog):
        self._env, self._log = env, log

    def reset(self, *args, **kwargs):
        observation, info = self._env.reset(*args, **kwargs)
        self._log.key = _occupied_key(self._env.observation_spec())
        self._log.actions, self._log.counts, self._log.visits = [], [_count(observation, self._log.key)], {}
        return observation, info

    def step(self, action):
        result = self._env.step(action)
        self._log.actions.append(int(action))
        self._log.counts.append(_count(result[0], self._log.key))
        return result

    def combat_view(self):
        view = self._env.combat_view()
        info = view["info"]
        self._log.visits[len(self._log.actions)] = int(info["active_visit"]) if info.get("active") else None
        return view

    def __getattr__(self, name):
        return getattr(self._env, name)


def _play_logged(student: Path, policy: Path, policy_sha: str, output: Path, index: int) -> tuple[PlayLog, dict]:
    """Play the s1 arm's run ``index`` once (no recording), logging the actions, counts and visits."""
    from scripts.neural import full_run_entry as full

    log = PlayLog()
    opened = full._open_run_env
    args = argparse.Namespace(
        panel=DENSE_RUN_PANEL, character=full.CHARACTER, round=None, smoke=False, runs=(index, 1),
        seed=DENSE_RUN_SEED, parallel=1, combat_player=("student", str(student)),
        noncombat_player=full.parse_noncombat_player(f"stage2:{policy},sha={policy_sha}"),
        priority=(full._ROOT / full.PRIORITY_PATH).resolve(), teachers=None, record_replay=False,
        search_player=None, search_kinds=None)
    full._open_run_env = lambda context: LoggedRun(opened(context), log)
    try:
        summary = full.run_chunk(args, output)
    finally:
        full._open_run_env = opened
    run_seed = full.run_seed(index, panel=DENSE_RUN_PANEL, character=full.CHARACTER)
    return log, {"run_seed": run_seed, "aggregates": summary["aggregates"]}


def find_shapes(log: PlayLog) -> dict:
    """The first fight whose occupied combat_cards rise above its start count ``c0``, with both shapes' N and k.

    Boundary ``b`` is published by accepted action ``b - 1`` (boundary 0 is the reset). Candidates whose earlier
    boundaries exceed the shape's ``N`` are skipped (a smaller ``N`` that fails earlier is never used).
    """
    counts, visits = log.counts, log.visits
    by_visit: dict[int, list[int]] = {}
    for boundary in sorted(visits):
        if visits[boundary] is not None:
            by_visit.setdefault(visits[boundary], []).append(boundary)
    skipped = []
    for visit, boundaries in by_visit.items():
        start = boundaries[0]
        c0 = counts[start]
        rise = next((b for b in boundaries[1:] if counts[b] > c0), None)
        if rise is None:
            continue
        if max(counts[:rise]) > c0 or start == 0:
            skipped.append({"visit": visit, "c0": c0, "reason": "an earlier boundary exceeds c0"})
            continue
        entering = {"combat_cards": c0 - 1, "k": start - 1,
                    "from_noncombat": visits.get(start - 1) is None,
                    "fits_before": max(counts[:start]) <= c0 - 1}
        return {"visit": visit, "c0": c0, "start_boundary": start, "rise_boundary": rise,
                "rows_after": counts[rise], "skipped": skipped,
                "fight": {"combat_cards": c0, "k": rise - 1}, "entering": entering,
                "earlier_starts": [b[0] for v, b in by_visit.items() if b[0] < start]}
    raise ProbeError(f"no fight raised its combat_cards rows above its start count ({len(skipped)} skipped)")


def _run_env(**options):
    """A Standard ``RunEnv`` for ``ironclad`` at A20 on the selection partition (patched by the host tests)."""
    from spire_lab.gymnasium import RunEnv

    return RunEnv("ironclad", 20, profile="standard", partition="selection", **options)


def _record_flags(env) -> tuple[dict, bytes]:
    """The record's step count and ``fault.committed`` / ``fault.gameplay_recorded``; never the record itself."""
    record = env.record()
    document = json.loads(record)
    fault = document.get("fault") if isinstance(document.get("fault"), dict) else {}
    return {"steps": len(document["steps"]), "fault_present": bool(fault),
            "committed": fault.get("committed"), "gameplay_recorded": fault.get("gameplay_recorded")}, record


def _read_flags(document: dict, env) -> bytes | None:
    """Record ``_record_flags`` in ``document["record"]`` (an export or parse failure is recorded, not raised)."""
    try:
        flags, record = _record_flags(env)
    except Exception as error:  # recorded, never retried
        document["record"] = {"error": type(error).__name__}
        return None
    document["record"] = flags
    return record


def _classify_starts(record: bytes, earlier_starts: list[int]) -> dict:
    """Each earlier fight start's ``run_recipes.classify_start`` class (an error is recorded as ``error: <type>``)."""
    from spire_learn.neural import run_recipes

    starts = {}
    for steps in earlier_starts:
        try:
            starts[str(steps)] = run_recipes.classify_start(record, steps, f"probe-start-{steps}",
                                                            partition="selection")
        except Exception as error:  # recorded, never retried
            starts[str(steps)] = f"error: {type(error).__name__}"
    return starts


def verify_shape(actions: list[int], run_seed: int, capacity: int, k: int, earlier_starts: list[int]) -> dict:
    """Replay ``actions[:k]`` at ``capacity``, reading ``combat_view()`` at every boundary as ``play_run`` does, then
    step ``actions[k]``. Records the first failure (an earlier step, or a read: probe case (f)), its ``fault_cause()``
    and the record's flags, the censor, the earlier starts' classes and ``close()``. Nothing is retried; validity is
    ``shape_checks``'s, after cleanup."""
    from spire_learn.neural import censor

    document = {"combat_cards": capacity, "k": k}
    record = None
    env = _run_env(capacities={COMBAT_CARDS: capacity}, record_replay=True)
    try:
        _call(document, "reset", lambda: env.reset(seed=run_seed))
        indices = range(k + 1)
        if document["reset"]["raised"]:
            document["first_failure"] = {"prefix": 0, "phase": "reset", "raised": True}
            indices = ()
        for index in indices:
            try:
                view = env.combat_view()
            except Exception as error:
                document["first_failure"] = {"prefix": index, "phase": "read", **_error(error)}
                break
            try:
                env.step(actions[index])
            except Exception as error:
                # The raw activity flag (absent stays None): shape_checks needs an explicit boolean.
                failure = {"prefix": index, "phase": "step", "active": _jsonable(view["info"].get("active")),
                           **_error(error)}
                if index != k:
                    document["first_failure"] = failure
                    break
                document["step"] = failure
                found = censor.scalar_step_censor(env, error)
                document["censor"] = None if found is None else found.to_json()
                break
        else:
            if indices:
                document["first_failure"] = {"prefix": k, "phase": "none", "raised": False}
        if "step" in document or document.get("first_failure", {}).get("raised", False):
            # The step or read that faulted: its cause and its record flags (probe (f) needs the commit flag too).
            _call(document, "fault_cause", env.fault_cause, keep=True)
            record = _read_flags(document, env)
        if "step" in document and record is not None:
            document["earlier_starts"] = _classify_starts(record, earlier_starts)
        document["redispatched"] = False  # after a fault only fault_cause, record and close reach the env
    finally:
        _call(document, "close", env.close)
    return document


def default_control(actions: list[int], run_seed: int, k: int, key: str, capacity: int,
                    earlier_starts: list[int]) -> dict:
    """The control at default capacities: every step through ``k`` publishes, step ``k`` publishes more than
    ``capacity`` occupied ``combat_cards`` rows, and the earlier starts classify on this healthy record."""
    document = {"k": k}
    env = _run_env(record_replay=True)
    try:
        def play():
            env.reset(seed=run_seed)
            observation = None
            for index in range(k + 1):
                observation = env.step(actions[index])[0]
            return _count(observation, key)

        rows = _call(document, "play", play)
        if rows is not None:
            document["rows"] = rows
            document["above_capacity"] = rows > capacity
            try:
                document["earlier_starts"] = _classify_starts(env.record(), earlier_starts)
            except Exception as error:  # recorded, never retried
                document["earlier_starts"] = {"error": type(error).__name__}
    finally:
        _call(document, "close", env.close)
    return document


def fresh_next_run(index: int) -> dict:
    """A fresh env resets run ``index + 1`` of the panel (the run after the probed one) and takes one legal step."""
    from scripts.neural import full_run_entry as full

    record = {}
    env = _run_env()
    try:
        observation = _call(record, "reset", lambda: env.reset(seed=full.run_seed(
            index + 1, panel=DENSE_RUN_PANEL, character=full.CHARACTER))[0])
        if observation is not None:
            legal = [index for index, flag in enumerate(_flat(_jsonable(observation["action_mask"]))) if flag]
            _call(record, "step", lambda: env.step(legal[0]))
    finally:
        _call(record, "close", env.close)
    return record


START_CLASSES = ("supported", "unsupported_boundary")


def shape_checks(shape: dict, control: dict, *, capacity: int, k: int, active: bool) -> dict:
    """Every check a shape must pass before it is pinned (all must be true):

    - ``first_failure_at_k``: every earlier read and step succeeded and the step at ``k`` raised;
    - ``active``: ``combat_view()`` before step ``k`` showed an open fight (``fight``) or none (``entering``), as an
      explicit boolean (an absent or null flag proves neither);
    - ``censor``: the scalar censor is ``capacity`` on group ``combat_cards`` at ``capacity`` (from the step);
    - ``record``: the record holds ``k + 1`` steps and ``fault.committed`` and ``gameplay_recorded`` are both
      ``true`` (identity, as ``full_run_entry._fault_flags`` reads them: a JSON ``1`` is not ``true``);
    - ``earlier_starts``: each earlier start classifies (``supported`` or ``unsupported_boundary``) as it does on the
      default-capacity control's record;
    - ``close``: ``close()`` succeeded;
    - ``control``: at default capacities every step through ``k`` published, step ``k`` above ``capacity`` rows, and
      the control env closed.
    """
    step = shape.get("step") or {}
    found = shape.get("censor") or {}
    detail = found.get("detail") or {}
    starts, control_starts = shape.get("earlier_starts"), control.get("earlier_starts")
    record = shape.get("record")
    return {
        "first_failure_at_k": ("first_failure" not in shape and step.get("prefix") == k
                               and step.get("phase") == "step" and step.get("raised") is True),
        "active": step.get("active") is active,
        "censor": (found.get("reason") == "capacity" and detail.get("group") == COMBAT_CARDS
                   and detail.get("capacity") == capacity and type(detail.get("required")) is int
                   and detail["required"] > capacity),
        "record": (isinstance(record, dict) and type(record.get("steps")) is int and record["steps"] == k + 1
                   and record.get("fault_present") is True and record.get("committed") is True
                   and record.get("gameplay_recorded") is True),
        "earlier_starts": (isinstance(starts, dict) and starts == control_starts
                           and all(value in START_CLASSES for value in starts.values())),
        "close": shape.get("close") == {"raised": False},
        "control": (control.get("play") == {"raised": False} and control.get("above_capacity") is True
                    and control.get("close") == {"raised": False}),
    }


def scan_runs(student: Path, policy: Path, policy_sha: str, output: Path) -> tuple[int, PlayLog, dict, dict, list]:
    """Controller ruling T4-P1: play the panel's runs ``0 .. DENSE_RUN_SCAN - 1`` in index order (each logged under
    ``output/play-NNN``) and stop at the FIRST whose log has a qualifying fight (``find_shapes``). Returns its index,
    log, play summary, shapes and the scan record (index, run seed and outcome of every run played). If none of the
    runs qualifies, ``ProbeError`` names the count."""
    scanned = []
    for index in range(DENSE_RUN_SCAN):
        log, play = _play_logged(student, policy, policy_sha, output / f"play-{index:03d}", index)
        try:
            shapes = find_shapes(log)
        except ProbeError as error:
            scanned.append({"run_index": index, "run_seed": play["run_seed"], "qualifying": False,
                            "reason": str(error)})
            continue
        scanned.append({"run_index": index, "run_seed": play["run_seed"], "qualifying": True})
        return index, log, play, shapes, scanned
    raise ProbeError(f"none of the first {DENSE_RUN_SCAN} {DENSE_RUN_PANEL} runs has a fight whose combat_cards "
                     f"rows rise above its start count ({len(scanned)} runs scanned)")


def probe_dense_run(student: Path, policy: Path, policy_sha: str, output: Path) -> dict:
    """(d): the dense Run fight and entering shapes, verified against their default-capacity controls, and (f).

    The fixture block is emitted only when both shapes pass every ``shape_checks`` check and a fresh env plays the
    next run; otherwise it is None and the dense Run path stays fake-tested (the gated selector needs both shapes).
    """
    from spire_learn.neural.epoch_import import PINNED_IMPORTS

    actual = hashlib.sha256((policy / "summary.json").read_bytes()).hexdigest()
    if actual != policy_sha:
        raise ProbeError(f"--policy-sha {policy_sha} is not the policy summary's SHA-256 {actual}")
    index, log, play, shapes, scanned = scan_runs(student, policy, policy_sha, output)
    result = {"panel": DENSE_RUN_PANEL, "run_index": index, "research_seed": DENSE_RUN_SEED,
              "run_seed": play["run_seed"], "scan": scanned, "accepted_actions": len(log.actions),
              "occupied_key": log.key,
              "search": {key: shapes[key] for key in ("visit", "c0", "start_boundary", "rise_boundary",
                                                      "rows_after", "skipped")}}
    checks = {}
    for name, active in (("fight", True), ("entering", False)):
        target = shapes[name]
        if name == "entering" and not (target["from_noncombat"] and target["fits_before"]):
            result[name] = {"skipped": "the fight is not entered from a noncombat boundary within c0 - 1",
                            **target}
            checks[name] = {"shape": False}
            continue
        capacity, k = target["combat_cards"], target["k"]
        result[name] = verify_shape(log.actions, play["run_seed"], capacity, k, shapes["earlier_starts"])
        result[name]["control"] = default_control(log.actions, play["run_seed"], k, log.key, capacity,
                                                  shapes["earlier_starts"])
        checks[name] = shape_checks(result[name], result[name]["control"], capacity=capacity, k=k, active=active)
    result["fresh_next_run"] = fresh_next_run(index)
    reads = [{"shape": name, **result[name]["first_failure"], "fault_cause": result[name].get("fault_cause"),
              "record": result[name].get("record")}
             for name in ("fight", "entering")
             if isinstance(result[name].get("first_failure"), dict)
             and result[name]["first_failure"].get("phase") == "read"]
    result["read_fault"] = {"found": bool(reads), "failures": reads}  # (f)
    fresh = result["fresh_next_run"]
    checks["fresh_next_run"] = {"reset": fresh.get("reset") == {"raised": False},
                                "step": fresh.get("step") == {"raised": False},
                                "close": fresh.get("close") == {"raised": False}}
    result["checks"] = checks
    valid = {name: all(checks[name].values()) for name in checks}
    result["valid"] = valid
    if not all(valid.values()):
        result["fixture"] = None
        return result
    result["fixture"] = {
        "panel": DENSE_RUN_PANEL, "run_index": index, "run_seed": play["run_seed"],
        "research_seed": DENSE_RUN_SEED,
        "shapes": {name: {"combat_cards": shapes[name]["combat_cards"], "k": shapes[name]["k"]}
                   for name in ("fight", "entering")},
        "s1_target_checkpoint_sha256": PINNED_IMPORTS["s1"]["target_checkpoint_sha256"],
        "s1_target_summary_sha256": PINNED_IMPORTS["s1"]["target_summary_sha256"],
        "policy_target_summary_sha256": PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"],
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=("standalone", "dense-run"), default="standalone",
                        help="standalone: probe cases (a)-(c) (default); dense-run: probe case (d)")
    parser.add_argument("--student", type=Path, help="dense-run: the receipted S1 directory")
    parser.add_argument("--policy", type=Path, help="dense-run: the receipted stage-2 policy directory")
    parser.add_argument("--policy-sha", help="dense-run: the policy summary's SHA-256 (required)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    dense = args.case == "dense-run"
    given = [name for name in ("student", "policy", "policy_sha") if getattr(args, name) is not None]
    if dense and len(given) != 3:
        parser.error("--case dense-run needs --student, --policy and --policy-sha")
    if not dense and given:
        parser.error("--student, --policy and --policy-sha are only for --case dense-run")
    if dense and (not args.student.is_absolute() or not args.policy.is_absolute()
                  or re.fullmatch(r"[0-9a-f]{64}", args.policy_sha) is None):
        parser.error("--student and --policy must be absolute; --policy-sha 64 lowercase hex digits")
    output = Path(os.environ["SPIRE_LEARN_RUNNER_OUTPUT"])
    if not output.is_dir():
        print(f"runner output {output} is not a directory", file=sys.stderr)
        return 2
    if (output / "probe.json").exists():  # refused before any env opens; the exclusive write below still guards
        print(f"{output / 'probe.json'} already exists", file=sys.stderr)
        return 2
    if dense:
        from spire_lab import _native

        document = {"schema": SCHEMA, "gym_build": _jsonable(dict(_native.build_info())),
                    "cases": {"dense-run": probe_dense_run(args.student, args.policy, args.policy_sha, output)}}
        with (output / "probe.json").open("x") as stream:
            stream.write(json.dumps(document, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"dense-run": document["cases"]["dense-run"]["fixture"]}, sort_keys=True))
        return 0
    document = run_probe()
    with (output / "probe.json").open("x") as stream:
        stream.write(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(json.dumps({name: {"step": case["step"].get("exception_type"), "close": case["close"]["raised"]}
                      for name, case in document["cases"].items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
