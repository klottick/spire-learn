"""Admitted rollout batches (RUN-SEARCH M1, spec §3): the shapes shared by ``native_registry.py admit-batch`` (host)
and ``run_policy_pg.load_admitted_batch`` (the PG update). Stdlib only; importing it has no side effects.

- **Search identity.** A batch played with search records the six ``SEARCH_PROVENANCE`` values of its chunks (the
  ``search_*`` keys ``full_run_entry`` writes with ``--search-player``); its ``search_config_sha256`` must be the
  frozen teacher ``SCFG``. A batch played without search has none (``null`` in the entry, ``none`` on the command
  line). ``search_identity_digest`` names an identity in a job record's ``expect`` block: the SHA-256 of its canonical
  JSON, or ``"none"``.
- **Where a batch's jobs live.** A rollout job's directory is ``<root>/artifacts/development/neural-combat/<kind
  root>/<lane>/<job id>`` (``cpu_budget.job_directory``), its chunk ``<job dir>/run``: ``rollout-chunk`` jobs under
  ``full-run/gym-1.2.9/run-search``, ``qual-rollout`` jobs (scope ``qualification``) under
  ``full-run/gym-1.2.9/run-search-qual``. A batch entry records job IDs and digests keyed relative to the job directory,
  so the loader derives each chunk's place from its own repository root and the job ID.
- **Index sets** are sorted, merged half-open spans ``[[first, count], ...]``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import json
from pathlib import Path
import re

# The search-player provenance ``full_run_entry`` records with --search-player (``run_gates.SEARCH_PROVENANCE``).
SEARCH_IDENTITY_KEYS = ("search_player", "search_kinds", "search_config_sha256", "search_teacher_config",
                        "search_teachers_sha256", "search_calibrated")
# The frozen search teacher (``onemove-10x-v2``), the plan's ``SCFG``.
SCFG = "afd465f4c5b70b0e40eb0d334b5f12d0a320ff5eed46d07315303843058f6039"
NO_SEARCH = "none"
NEURAL_COMBAT = Path("artifacts/development/neural-combat")
# The kind root of each scope's rollout jobs (``cpu_budget.KINDS``: rollout-chunk, and qual-rollout for qualification).
ROLLOUT_KIND_ROOTS = {"production": "full-run/gym-1.2.9/run-search", "smoke": "full-run/gym-1.2.9/run-search",
                      "qualification": "full-run/gym-1.2.9/run-search-qual"}
ROLLOUT_KINDS = {"production": "rollout-chunk", "smoke": "rollout-chunk", "qualification": "qual-rollout"}
CHUNK_OUTPUT = "run"  # a rollout job's designated output, relative to its job directory
_JOB_ID = re.compile(r"(?P<lane>[A-Za-z0-9][A-Za-z0-9_-]*)\.(?P<label>[A-Za-z0-9][A-Za-z0-9_-]*)\.a[1-9][0-9]*\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def parse_search_identity(data: bytes, what: str) -> dict:
    """A search identity file: one JSON object of exactly the six ``SEARCH_IDENTITY_KEYS``, whose
    ``search_config_sha256`` is ``SCFG``. Raises ``ValueError`` naming ``what``."""
    try:
        identity = json.loads(data)
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError(f"{what} is not JSON ({error})") from None
    if not isinstance(identity, dict) or set(identity) != set(SEARCH_IDENTITY_KEYS):
        raise ValueError(f"{what} must be an object of exactly the search provenance keys "
                         f"{', '.join(SEARCH_IDENTITY_KEYS)}")
    if identity["search_config_sha256"] != SCFG:
        raise ValueError(f"{what}: search_config_sha256 {identity['search_config_sha256']!r} is not the frozen "
                         f"search teacher SCFG {SCFG}")
    return identity


def search_identity_digest(identity: Mapping | None) -> str:
    """How a job record's ``expect.search_identity`` names an identity: ``"none"``, or the SHA-256 of its canonical
    JSON."""
    return NO_SEARCH if identity is None else hashlib.sha256(canonical_json(dict(identity))).hexdigest()


def is_search_identity_digest(value: object) -> bool:
    return value == NO_SEARCH or (isinstance(value, str) and _HEX64.match(value) is not None)


def chunk_search_identity(provenance: Mapping) -> dict | None:
    """The search identity a chunk's provenance records: None if it records no ``search_*`` key, else the six
    values (a partial or extra ``search_*`` set is refused: ``ValueError``)."""
    keys = {key for key in provenance if key.startswith("search_")}
    if not keys:
        return None
    if keys != set(SEARCH_IDENTITY_KEYS):
        raise ValueError(f"its search provenance has keys {sorted(keys)}, not exactly {list(SEARCH_IDENTITY_KEYS)}")
    return {key: provenance[key] for key in SEARCH_IDENTITY_KEYS}


def parse_span(text: str, what: str) -> tuple[int, int]:
    """``FIRST:COUNT`` with a positive count."""
    first, sep, count = str(text).partition(":")
    if not sep or not first.isdigit() or not count.isdigit() or int(count) < 1:
        raise ValueError(f"{what} must be FIRST:COUNT with COUNT >= 1, got {text!r}")
    return int(first), int(count)


def merge_spans(spans: Iterable[tuple[int, int]]) -> list[list[int]]:
    """Sorted, merged ``[first, count]`` spans of the union of ``spans`` (empty spans dropped)."""
    merged: list[list[int]] = []
    for first, count in sorted((int(first), int(count)) for first, count in spans if count):
        if merged and first <= merged[-1][0] + merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], first + count - merged[-1][0])
        else:
            merged.append([first, count])
    return merged


def span_cardinality(spans: Iterable) -> int:
    return sum(count for _, count in spans)


def tiles(ranges: Iterable[tuple[int, int]], index_set: Iterable) -> bool:
    """Whether ``ranges`` are pairwise disjoint and their union is exactly ``index_set``."""
    ranges = sorted((int(first), int(count)) for first, count in ranges)
    for (first, count), (following, _) in zip(ranges, ranges[1:]):
        if first + count > following:
            return False
    return merge_spans(ranges) == [list(span) for span in index_set]


def rollout_job_directory(root: Path, job_id: str, scope: str) -> Path:
    """A ``scope`` rollout job's directory under ``root`` (``cpu_budget.job_directory`` of its kind)."""
    match = _JOB_ID.match(job_id) if isinstance(job_id, str) else None
    if match is None:
        raise ValueError(f"{job_id!r} is not a job ID <lane>.<label>.a<attempt>")
    if scope not in ROLLOUT_KIND_ROOTS:
        raise ValueError(f"unknown scope {scope!r}")
    return Path(root) / NEURAL_COMBAT / ROLLOUT_KIND_ROOTS[scope] / match["lane"] / job_id
