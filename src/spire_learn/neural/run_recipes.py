"""Gym reachable recipes from recorded runs (stage 3): entry ids, the catalog envelope and fight-start classes.

A recorded run (``RunEnv(..., record_replay=True)``, ``env.record()``) serves every fight it played: a fight start is
the recipe entry ``{"id": ..., "recipe": {"record_sha256": <sha of the record>, "steps": <accepted actions before the
fight's first combat decision>}}`` in a ``standard-combat-v1`` catalog, loaded as
``StandardCombatEnv(catalog, records=[record], partition=...)``. At load the Gym replays the prefix, caches the combat's
public root and discards the record's world; each reset re-samples hidden state from that root (Spire Gym
``docs/standard-run-api.md``, "Reachable recipes").

Record bytes are privileged (seed, ordinal and the full action trace). They are Gym inputs only: this module never
logs, formats or returns them, and only their SHA-256 names them.

Start classes:

- ``supported``: the recipe loads;
- ``unsupported_boundary``: the prefix does not stop at a supported combat decision (``RunUnsupportedBoundaryError``);
- ``incompatible_replay``: the prefix diverges or the record's identity is foreign (Gym ``IncompatibleReplay``, raised
  in Python as ``RunInputError`` with one of ``INCOMPATIBLE_REPLAY_MESSAGES``);
- ``censored``: the harness capped the fight before it settled (assigned by the harness; never loaded).

Every other error, including a ``RunInputError`` with any other text, is a fault and propagates.

Importing this module touches no Gym, numpy or device; ``classify_start`` imports the Gym when called.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import re

CATALOG_SCHEMA_ID = "spire-gym-standard-combat-catalog-v1"
PROFILE_ID = "standard-combat-v1"
# The Gym's catalog bounds (docs/standard-run-api.md:293): 1-256 entries; entry ids are [A-Za-z0-9_-]{1,64}.
MAX_CATALOG_ENTRIES = 256
ENTRY_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
# The full-run harness's case ids on the new panels: ``run-{index:03d}/fight-{n:03d}`` (indices may exceed 999).
CASE_ID = re.compile(r"(run-[0-9]{3,})/(fight-[0-9]{3,})")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")

SUPPORTED = "supported"
UNSUPPORTED_BOUNDARY = "unsupported_boundary"
INCOMPATIBLE_REPLAY = "incompatible_replay"
CENSORED = "censored"
START_CLASSES = (SUPPORTED, UNSUPPORTED_BOUNDARY, INCOMPATIBLE_REPLAY, CENSORED)

# The Run-replay ``IncompatibleReplay`` texts of the pinned Gym (v1.2.9, spire-lab 7130cd1; unchanged from v1.2.8):
# crates/spire-env/src/run_replay.rs (record parse and validation; ``incompatible()`` at :18) and
# crates/spire-env/src/run_session.rs:1465-1468 (``RunSession::from_record``), the path a recipe load takes
# (crates/spire-env/src/standard_combat.rs:288-298). Python raises them as ``RunInputError(<text>)`` with the text alone
# (crates/spire-python/src/run_env.rs:54), so the exact text is the only mark that tells them from ``Input`` errors.
INCOMPATIBLE_REPLAY_MESSAGES = frozenset({
    "invalid Run replay value",
    "Run identity mismatch",
    "Run observation fingerprint mismatch",
    "Run action not currently offered",
    "Run reward or terminal mismatch",
    "Run final terminal mismatch",
    "recorded core fault no longer occurs",
    "recorded core fault checkpoint mismatch",
    "recorded reward item fault no longer occurs",
    "reward items do not sum to the recorded reward",
})


def recipe_entry_id(case_id: str) -> str:
    """``run-NNN/fight-NNN`` -> ``run-NNN_fight-NNN``, a Gym entry id (``[A-Za-z0-9_-]{1,64}``)."""
    match = CASE_ID.fullmatch(case_id) if isinstance(case_id, str) else None
    if match is None:
        raise ValueError(f"not a full-run case id (run-NNN/fight-NNN): {case_id!r}")
    entry_id = f"{match[1]}_{match[2]}"
    if not ENTRY_ID.fullmatch(entry_id):
        raise ValueError(f"case id {case_id!r} does not fit a Gym entry id ([A-Za-z0-9_-]{{1,64}})")
    return entry_id


def recipe_entry(entry_id: str, record_sha256: str, steps: int) -> dict:
    """One reachable-recipe catalog entry: the record named by its SHA-256 and the prefix length."""
    if not isinstance(entry_id, str) or not ENTRY_ID.fullmatch(entry_id):
        raise ValueError(f"recipe entry id must match [A-Za-z0-9_-]{{1,64}}: {entry_id!r}")
    if not isinstance(record_sha256, str) or not SHA256_HEX.fullmatch(record_sha256):
        raise ValueError("record_sha256 must be 64 lowercase hex digits")
    if type(steps) is not int or steps < 0:
        raise ValueError(f"recipe steps must be a nonnegative integer: {steps!r}")
    return {"id": entry_id, "recipe": {"record_sha256": record_sha256, "steps": steps}}


def recipe_catalog(entries: Sequence[dict]) -> dict:
    """The ``standard-combat-v1`` catalog envelope over ``entries`` (1-256, unique ids; entries are copied)."""
    entries = [{**entry, "recipe": dict(entry["recipe"])} if "recipe" in entry else dict(entry) for entry in entries]
    if not 1 <= len(entries) <= MAX_CATALOG_ENTRIES:
        raise ValueError(f"a catalog holds 1-{MAX_CATALOG_ENTRIES} entries, not {len(entries)}")
    ids = [entry.get("id") for entry in entries]
    if len(set(ids)) != len(ids):
        raise ValueError("catalog entry ids must be unique")
    return {"catalog_schema_id": CATALOG_SCHEMA_ID, "profile_id": PROFILE_ID, "entries": entries}


def record_sha256(record: bytes) -> str:
    if not isinstance(record, bytes) or not record:
        raise ValueError("a run record must be nonempty bytes")
    return hashlib.sha256(record).hexdigest()


def _gym():
    """(StandardCombatEnv, RunUnsupportedBoundaryError, RunInputError) of the installed Gym (imported lazily)."""
    from spire_lab import _native
    from spire_lab.gymnasium import StandardCombatEnv

    return StandardCombatEnv, _native.RunUnsupportedBoundaryError, _native.RunInputError


def classify_start(record: bytes, steps: int, entry_id: str, *, partition: str) -> str:
    """Load one fight start as a one-entry recipe catalog; ``supported``, ``unsupported_boundary`` or
    ``incompatible_replay``. Any other error propagates (a fault, never a class)."""
    entry = recipe_entry(entry_id, record_sha256(record), steps)
    combat_env, unsupported, input_error = _gym()
    try:
        env = combat_env(recipe_catalog([entry]), records=[record], partition=partition)
    except unsupported:
        return UNSUPPORTED_BOUNDARY
    except input_error as error:
        if str(error) in INCOMPATIBLE_REPLAY_MESSAGES:
            return INCOMPATIBLE_REPLAY
        raise
    env.close()
    return SUPPORTED
