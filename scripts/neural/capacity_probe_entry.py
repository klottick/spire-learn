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
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(sys.argv[1:] if argv is None else argv)
    output = Path(os.environ["SPIRE_LEARN_RUNNER_OUTPUT"])
    if not output.is_dir():
        print(f"runner output {output} is not a directory", file=sys.stderr)
        return 2
    if (output / "probe.json").exists():  # refused before any env opens; the exclusive write below still guards
        print(f"{output / 'probe.json'} already exists", file=sys.stderr)
        return 2
    document = run_probe()
    with (output / "probe.json").open("x") as stream:
        stream.write(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(json.dumps({name: {"step": case["step"].get("exception_type"), "close": case["close"]["raised"]}
                      for name, case in document["cases"].items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
