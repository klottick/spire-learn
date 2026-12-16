"""Run-sourced recipe case manifests (stage 3): training shards, the RS-256 panel and their loader.

Sources are recording chunks of ``scripts/neural/full_run_entry.py --record-replay`` (Task 2): a successful chunk holds
``summary.json`` (written last; a faulted chunk has none), ``records/<run_id>.record`` (privileged run records) and
``fight_starts.jsonl`` (one row per fight start, with its ``start_class``). Each selected fight start becomes a Gym
reachable recipe entry ``{"id": run-NNN_fight-NNN, "recipe": {"record_sha256", "steps"}}``.

Pinned rules (plan "Pinned constants"):

- **Fight selection.** Every ``supported`` start, except Act 1 hallway fights (``kind == "hallway"``, Ruling X), which
  are kept when the first byte of ``sha256("s3-hallway:" + case_id)`` is < 64. ``case_id`` is the chunk's
  ``run-NNN/fight-NNN``. This is selection ``s3``, the default; a manifest that names no ``selection`` is ``s3``.
- **Selection ``elite-boss-v1``** (DISTILL-10X M2, the user's uniform choice of 2026-12-15). A ``supported`` start is
  kept iff its ``kind`` is ``elite`` or ``boss`` and the first byte of ``sha256("dx-keep:" + case_id)`` is < 78; every
  other supported start is excluded as ``dx_unselected``. The manifest records ``"selection": "elite-boss-v1"`` and
  the rule as ``rules.selection_elite_boss``. Every other stage-3 rule (the split, shard identity, reset seeds, the
  record cap and the packing) is unchanged. ``plan_train_shards`` is the pure plan of both selections.
- **Validation split.** A run, with all its fights, is validation when the first byte of
  ``sha256("s3-val:" + record_sha256)`` is < 13. Train and validation fights go to separate shards (train first).
- **Shard identity.** Cycle c's shard j has global index ``10000·c + j`` (j < 4096); the case at position ``local`` resets
  with ``environment_seed_for("train", replica=201, ordinal=c·2**20 + j·256 + local)``.
- **RS-256.** One fight per run of the 256 ``selection-256`` runs (recorded with the repaired policy, S1 and
  ``R3_SEED``): the supported boss or elite start with the smallest ``sha256("rs256:" + case_id)``, else the smallest
  over all supported starts. Run i resets with ``environment_seed_for("selection", replica=0, ordinal=2**33 + 2**20 + i)``.
  A run with no supported start stops the build for a ruling.
- **RS-129** (DISTILL-10X). 1,024 cases from ``stage2-train`` round 36 runs 0..4,095 (sampled, recorded, the round-28
  policy and S1 in gym-1.2.9), at most one per run. Strata fill in ``RS129_QUOTAS`` order (the three Act 2 bosses by
  encounter, Act 2 elite, Act 1 elite, Act 1 boss), each from the supported starts of runs not yet used, smallest
  ``sha256("rs129:" + case_id)`` first; a stratum that cannot fill stops the build for a ruling. Panel index i is the
  position after sorting the chosen cases by (run index, fight number), and case i resets with
  ``environment_seed_for("selection", replica=0, ordinal=2**33 + 2**21 + i)``. Its smoke ``RS-129-smoke`` draws on
  runs 65,280..65,311 with ``RS129_SMOKE_QUOTAS`` and resets at ``2**33 + 2**22 + i``. Each source also records the
  SHA-256 of the ``fight_starts.jsonl`` bytes the build parsed.

A shard is ``shards/<name>/``: ``catalog.json`` (the ``standard-combat-v1`` recipe catalog), ``cases.json`` (a
``spire-learn-neural-cases-v1`` manifest), ``annotations.json`` (public per-entry metadata: act, floor, kind, encounter)
and ``records/<sha256>.record``. A shard holds at most 256 entries and 64 MiB of records; a record over 8 MiB cannot be
loaded by the Gym and is excluded with a counted reason. ``manifest.json`` (schema ``spire-learn-run-cases-v1``) names a
role (``train`` or ``rs-eval``), the source chunk summary SHAs, every shard's file SHAs and its record SHAs, counts by
kind, act and split, and exclusions by reason.

Rules epochs (Gym v1.2.9 re-pin): a manifest records ``rules_epoch`` and ``gym_revision`` (the sources' one pinned
revision; each source names it too). ``parse_manifest`` and ``load_shard`` take the caller's ``expected_epoch``, with no
default: a manifest from another epoch is refused (``EpochMismatchError``, naming both), and a manifest without
``rules_epoch`` predates the field and belongs to gym-1.2.4. Every revision a manifest names must be in that epoch, and
every record's ``rules_id`` must be the epoch's Standard rules ID before ``load_shard`` exposes it. The Gym's own replay
admission stays the backstop.

Privacy: record bytes are Gym inputs only. They are copied between files and carried on ``NeuralCase.record``, never
logged or written into JSON; only their SHA-256 names them. The one read of their content is ``record_rules_id``, which
parses a record and keeps only its top-level ``rules_id``. Chunk ``seed`` and ``run_seeds`` (Ruling Z) are read for
validation and never copied. Errors name chunks, runs, cases and SHAs, never record content.

Importing this module touches no Gym, numpy or device.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from spire_learn.neural import run_recipes
from spire_learn.neural.cases import NeuralCase, environment_seed_for, load_neural_cases, parse_neural_cases
from spire_learn.neural.gym_contracts import (
    LEGACY_RUN_POLICY_EPOCH, PINNED_CONTRACT, EpochMismatchError, epoch_of_revision, epoch_of_standard_rules_id,
    pinned_revisions, require_epoch, standard_rules_id_of_epoch,
)

SCHEMA = "spire-learn-run-cases-v1"
CASES_SCHEMA = "spire-learn-neural-cases-v1"
CHUNK_SCHEMA = "spire-learn-full-run-v1"
TRAIN_ROLE, RS_ROLE = "train", "rs-eval"
ROLE_SPLITS = {TRAIN_ROLE: "train", RS_ROLE: "selection"}  # role -> the case manifests' split/partition

# Pinned plan constants.
C_MAX = 3
COLLECT_ROUND_BASE = 32  # COLLECT_ROUND(c) = 32 + c
TRAIN_PANEL, TRAIN_PARTITION, TRAIN_REPLICA = "stage2-train", "train", 200
S2_TRAIN_SEED = 2026120201
SHARD_REPLICA = 201
SHARD_INDEX_STRIDE = 10_000
SHARDS_PER_CYCLE = 4096
CYCLE_ORDINAL_STRIDE = 2**20
SHARD_ORDINAL_STRIDE = 256
HALLWAY_KEEP_BELOW = 64  # 25%
VALIDATION_BELOW = 13  # about 5%
S3_SELECTION, ELITE_BOSS_SELECTION = "s3", "elite-boss-v1"
SELECTIONS = (S3_SELECTION, ELITE_BOSS_SELECTION)
DX_KEEP_BELOW = 78  # about 30%
DX_KINDS = frozenset({"elite", "boss"})
RS_PANEL, RS_PARTITION, RS_PANEL_SIZE = "selection-256", "selection", 256
R3_SEED = 2026120101
RS_ORDINAL_BASE = 2**33 + 2**20
RS_PREFERRED_KINDS = frozenset({"boss", "elite"})
RS256_PANEL = "RS-256"
# RS-256 is recorded with the repaired policy (s2-round8-emerald/train summary) and S1: its training summary and its
# checkpoint digest. The chunk records the digest as ``provenance.checkpoint.sha256``, ``label.checkpoint_sha256`` of
# the chosen checkpoint directory (content_sha256 of its file listing); for S1's checkpoint-best that is dc05eaf0...
REPAIRED_POLICY_SHA256 = "a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc"
S1_TRAINING_SUMMARY_SHA256 = "2140e04d32967c831b066d964835d52186faf300b78100f8864f876ecfe10c1c"
S1_CHECKPOINT_SHA256 = "dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6"
# These three are RS-256's gym-1.2.4 source values and stay so (Ruling F3): re-pinning RS-256 is deferred, and the
# gym-1.2.9 pins dj9 asked for are RS-129's own, below.

# RS-129 (DISTILL-10X M1; plan "Pinned constants"): stage2-train round 36, sampled and recorded, played by the round-28
# run policy (pl-u28.update.a1/policy, its summary SHA) with S1's gym-1.2.9 import (checkpoint and summary SHAs) on
# the pinned Gym. Quotas are (kind, act, encounter or None, count) in fill order.
RS129_PANEL, RS129_SMOKE_PANEL = "RS-129", "RS-129-smoke"
RS129_ROUND = 36
RS129_SIZE = 1024
RS129_SOURCE_INDICES = range(0, 4096)
RS129_SMOKE_INDICES = range(65280, 65312)
RS129_ORDINAL_BASE = 2**33 + 2**21
RS129_SMOKE_ORDINAL_BASE = 2**33 + 2**22
RS129_QUOTAS = (("boss", 2, "bronze_automaton", 54), ("boss", 2, "champ", 54), ("boss", 2, "collector", 54),
                ("elite", 2, None, 162), ("elite", 1, None, 300), ("boss", 1, None, 400))
RS129_SMOKE_QUOTAS = (("boss", 2, "bronze_automaton", 0), ("boss", 2, "champ", 0), ("boss", 2, "collector", 0),
                      ("elite", 2, None, 1), ("elite", 1, None, 2), ("boss", 1, None, 4))
RS129_POLICY_SHA256 = "605f53668a6e66aef9911d0fc7bc834e5984882d0c7255e93a9c900a2971e4bf"
RS129_S1_CHECKPOINT_SHA256 = "b67d1cd76baf96cb2a1c5c448e4c9a8295c336f4e3b53d4dca96ec632bdb45da"
RS129_S1_SUMMARY_SHA256 = "d83917db5633260fa7cbfbc1301c0e9e5964334664ccbbc77f24cc7561aafa0e"
RS129_GYM_REVISION, RS129_RULES_EPOCH = "7130cd19d52d5af6d19c87ed84bf268258029173", "gym-1.2.9"
# Records and recipes come only from the pinned Gym (gym_contracts.PINNED_CONTRACT); a recipe replays only on the
# build that recorded it.
RECIPE_GYM_REVISIONS = pinned_revisions()
# A manifest that records no ``rules_epoch`` predates the field: every one was built in gym-1.2.4.
LEGACY_MANIFEST_EPOCH = LEGACY_RUN_POLICY_EPOCH

# The Gym's caps (docs/standard-run-api.md, "Reachable recipes"; the catalog bound).
MAX_SHARD_ENTRIES = run_recipes.MAX_CATALOG_ENTRIES
MAX_SHARD_RECORD_BYTES = 64 * 2**20
MAX_RECORD_BYTES = 8 * 2**20

FIGHT_KINDS = ("hallway", "elite", "boss", "event", "other")
THINNED = "act1_hallway_unselected"
DX_UNSELECTED = "dx_unselected"
OVER_CAP = "record_over_cap"
NOT_CHOSEN = "not_chosen"
EXCLUSION_REASONS = (run_recipes.UNSUPPORTED_BOUNDARY, run_recipes.INCOMPATIBLE_REPLAY, run_recipes.CENSORED,
                     THINNED, OVER_CAP)
# A train manifest's exclusions by selection, each reason counted from zero.
_SELECTION_EXCLUSIONS = {
    S3_SELECTION: EXCLUSION_REASONS,
    ELITE_BOSS_SELECTION: (run_recipes.UNSUPPORTED_BOUNDARY, run_recipes.INCOMPATIBLE_REPLAY, run_recipes.CENSORED,
                           DX_UNSELECTED, OVER_CAP),
}

_START_KEYS = frozenset({"case_id", "entry_id", "run_id", "record_sha256", "steps", "act", "floor", "boss", "kind",
                         "encounter", "partition", "start_class"})
_SHARD_NAME = re.compile(r"(shard-[0-9]{6}|rs-[0-9]{3})")
_SHA256 = re.compile(r"[0-9a-f]{64}")
# The producer's public formats, so copied metadata cannot smuggle a seed: Gym encounter ids are lowercase words
# joined by underscores (spire-core content/ids/encounters.rs); learner revisions are git object names.
_ENCOUNTER = re.compile(r"[a-z]+(_[a-z]+)*")
_GIT_REVISION = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_CHARACTERS = ("ironclad", "silent", "defect", "watcher")
_PANEL_SIZES = {TRAIN_PANEL: 2**16, RS_PANEL: RS_PANEL_SIZE}  # full_run_entry's run indices per panel (per round)
MAX_ACT = 4
MAX_FLOOR = 64
MAX_STEPS = 10_000  # full_run_entry.RUN_CAP: a run's accepted actions
_RULES = {
    "selection": "supported starts; Act 1 hallway kept iff sha256('s3-hallway:' + case_id)[0] < 64",
    "validation": "run to validation iff sha256('s3-val:' + record_sha256)[0] < 13",
    "shard_identity": "global index 10000*c + j, j < 4096",
    "reset_seed": "environment_seed_for('train', replica=201, ordinal=c*2**20 + j*256 + local)",
}
_ELITE_BOSS_RULES = {
    "selection_elite_boss": "supported starts of kind elite or boss, kept iff sha256('dx-keep:' + case_id)[0] < 78",
    **{key: value for key, value in _RULES.items() if key != "selection"},
}
_SELECTION_RULES = {S3_SELECTION: _RULES, ELITE_BOSS_SELECTION: _ELITE_BOSS_RULES}
_RS_RULES = {
    "selection": "per run: supported boss or elite start with the smallest sha256('rs256:' + case_id), "
                 "else the smallest over all supported starts",
    "reset_seed": "environment_seed_for('selection', replica=0, ordinal=2**33 + 2**20 + i), i = run index",
}


class RunCasesError(ValueError):
    """A source chunk, manifest or shard that may not be used (a refusal, never silently repaired)."""


class RunCasesEpochError(RunCasesError, EpochMismatchError):
    """A source chunk, manifest or record from another rules epoch: both a run-cases refusal and an epoch mismatch."""


def _require_epoch(found, expected: str, *, what: str) -> None:
    """``gym_contracts.require_epoch``, raising ``RunCasesEpochError`` (the message names both epochs)."""
    try:
        require_epoch(found, expected, what=what)
    except EpochMismatchError as error:
        raise RunCasesEpochError(str(error)) from None


# --- pinned rules ----------------------------------------------------------------------------------------------

def _cycle(cycle: object) -> int:
    if type(cycle) is not int or not 1 <= cycle <= C_MAX:
        raise RunCasesError(f"cycle must be an integer in 1..{C_MAX}")
    return cycle


def collect_round(cycle: int) -> int:
    """``COLLECT_ROUND(c) = 32 + c``: the stage2-train round a cycle's recipes come from."""
    return COLLECT_ROUND_BASE + _cycle(cycle)


def _first_byte(text: str) -> int:
    return hashlib.sha256(text.encode("utf-8")).digest()[0]


def hallway_selected(case_id: str) -> bool:
    """Whether an Act 1 hallway start is kept: ``sha256("s3-hallway:" + case_id)`` first byte < 64."""
    return _first_byte("s3-hallway:" + case_id) < HALLWAY_KEEP_BELOW


def validation_split(record_sha256: str) -> str:
    """``"validation"`` if ``sha256("s3-val:" + record_sha256)`` first byte < 13, else ``"train"``."""
    return "validation" if _first_byte("s3-val:" + record_sha256) < VALIDATION_BELOW else "train"


def dx_selected(case_id: str) -> bool:
    """Whether ``elite-boss-v1`` keeps a supported elite or boss start: ``sha256("dx-keep:" + case_id)`` first byte
    < 78."""
    return _first_byte("dx-keep:" + case_id) < DX_KEEP_BELOW


def _check_selection(selection: object) -> str:
    if not isinstance(selection, str) or selection not in SELECTIONS:
        raise RunCasesError(f"selection must be one of {', '.join(SELECTIONS)}")
    return selection


def _selection(starts: Iterable[Mapping], selection: str = S3_SELECTION) -> tuple[list[dict], Counter]:
    """The starts ``selection`` keeps (copies, input order) and the excluded ones counted by reason."""
    _check_selection(selection)
    chosen, excluded = [], Counter()
    for start in starts:
        if start["start_class"] != run_recipes.SUPPORTED:
            excluded[start["start_class"]] += 1
        elif selection == ELITE_BOSS_SELECTION:
            if start["kind"] in DX_KINDS and dx_selected(start["case_id"]):
                chosen.append(dict(start))
            else:
                excluded[DX_UNSELECTED] += 1
        elif start["act"] == 1 and start["kind"] == "hallway" and not hallway_selected(start["case_id"]):
            excluded[THINNED] += 1
        else:
            chosen.append(dict(start))
    return chosen, excluded


def select_fights(starts: Iterable[dict]) -> list[dict]:
    """The pinned fight selection over ``fight_starts`` rows: supported starts, Act 1 hallways thinned to 25%."""
    return _selection(starts)[0]


def shard_index(cycle: int, j: int) -> int:
    """Cycle c's shard j has global index ``10000·c + j``, j < 4096."""
    _cycle(cycle)
    if type(j) is not int or not 0 <= j < SHARDS_PER_CYCLE:
        raise RunCasesError(f"a cycle holds at most {SHARDS_PER_CYCLE} shards (j in 0..{SHARDS_PER_CYCLE - 1})")
    return SHARD_INDEX_STRIDE * cycle + j


def train_reset_seed(cycle: int, j: int, local: int) -> int:
    """``environment_seed_for("train", replica=201, ordinal=c·2**20 + j·256 + local)``."""
    shard_index(cycle, j)
    if type(local) is not int or not 0 <= local < MAX_SHARD_ENTRIES:
        raise RunCasesError(f"a shard position must be in 0..{MAX_SHARD_ENTRIES - 1}")
    return environment_seed_for("train", replica=SHARD_REPLICA,
                                ordinal=cycle * CYCLE_ORDINAL_STRIDE + j * SHARD_ORDINAL_STRIDE + local)


def rs_reset_seed(i: int) -> int:
    """RS-256 case i resets with ``environment_seed_for("selection", replica=0, ordinal=2**33 + 2**20 + i)``."""
    if type(i) is not int or not 0 <= i < RS_PANEL_SIZE:
        raise RunCasesError(f"an RS-256 index must be in 0..{RS_PANEL_SIZE - 1}")
    return environment_seed_for("selection", replica=0, ordinal=RS_ORDINAL_BASE + i)


def _rs_rank(case_id: str) -> str:
    return hashlib.sha256(("rs256:" + case_id).encode("utf-8")).hexdigest()


def rs_choice(starts: Sequence[Mapping]) -> dict:
    """One run's RS-256 fight: the supported boss/elite start with the smallest rank, else the smallest supported."""
    supported = [start for start in starts if start["start_class"] == run_recipes.SUPPORTED]
    if not supported:
        run = starts[0]["run_id"] if starts else "a run"
        raise RunCasesError(f"{run} has no supported fight start; the RS-256 build stops for a ruling")
    preferred = [start for start in supported if start["kind"] in RS_PREFERRED_KINDS]
    return dict(min(preferred or supported, key=lambda start: _rs_rank(start["case_id"])))


def _rs129_panel(smoke: bool) -> tuple[str, str, tuple, range]:
    """(panel, case prefix, quotas, source indices) of RS-129 or its smoke."""
    if type(smoke) is not bool:
        raise RunCasesError("smoke must be True or False")
    if smoke:
        return RS129_SMOKE_PANEL, "rs129s", RS129_SMOKE_QUOTAS, RS129_SMOKE_INDICES
    return RS129_PANEL, "rs129", RS129_QUOTAS, RS129_SOURCE_INDICES


def _rs129_size(smoke: bool) -> int:
    """RS-129's 1,024 cases, or the smoke's: the sum of its quotas."""
    _rs129_panel(smoke)  # the flag's type
    return sum(row[3] for row in RS129_SMOKE_QUOTAS) if smoke else RS129_SIZE


def rs129_reset_seed(i: int, *, smoke: bool = False) -> int:
    """RS-129 case i resets with ``environment_seed_for("selection", replica=0, ordinal=2**33 + 2**21 + i)``; the
    smoke's case i with ordinal ``2**33 + 2**22 + i``."""
    panel, size = _rs129_panel(smoke)[0], _rs129_size(smoke)
    if type(i) is not int or not 0 <= i < size:
        raise RunCasesError(f"an {panel} index must be in 0..{size - 1}")
    return environment_seed_for("selection", replica=0,
                                ordinal=(RS129_SMOKE_ORDINAL_BASE if smoke else RS129_ORDINAL_BASE) + i)


def rs129_strata(annotation: Mapping) -> tuple:
    """A fight start's (or annotation's) RS-129 stratum ``(act, kind, encounter)``: the encounter where a quota names
    one for that act and kind (the Act 2 bosses), else None. The smoke's quotas name the same strata."""
    if not isinstance(annotation, Mapping) or any(key not in annotation for key in ("act", "kind", "encounter")):
        raise RunCasesError("an RS-129 stratum needs a start's act, kind and encounter")
    act, kind = annotation["act"], annotation["kind"]
    named = any(row[0] == kind and row[1] == act and row[2] is not None for row in RS129_QUOTAS)
    return act, kind, annotation["encounter"] if named else None


def _rs129_rank(case_id: str) -> str:
    return hashlib.sha256(("rs129:" + case_id).encode("utf-8")).hexdigest()


def _stratum_name(act: int, kind: str, encounter: str | None) -> str:
    return f"Act {act} {kind}" + (f" {encounter}" if encounter is not None else "")


def _rs129_rules(smoke: bool) -> dict:
    _, _, quotas, _ = _rs129_panel(smoke)
    strata = ", ".join(f"{_stratum_name(act, kind, encounter)} {count}" for kind, act, encounter, count in quotas)
    base = "2**33 + 2**22" if smoke else "2**33 + 2**21"
    return {"selection": f"strata in fill order ({strata}); a stratum takes supported starts of runs not yet used, "
                         "smallest sha256('rs129:' + case_id) first, one case per run; panel index i = position "
                         "by (run index, fight number)",
            "reset_seed": f"environment_seed_for('selection', replica=0, ordinal={base} + i), i = panel index"}


def _rs_panel_rules(panel: object, manifest: Path) -> tuple[str, int, object, range | None]:
    """An ``rs-eval`` panel's case prefix (case id, lineage and cohort), size, reset-seed function and source run
    indices (None: RS-256, whose panel index is its run number); any other panel is refused unechoed."""
    if panel == RS256_PANEL:
        return "rs256", RS_PANEL_SIZE, rs_reset_seed, None
    if panel in (RS129_PANEL, RS129_SMOKE_PANEL):
        smoke = panel == RS129_SMOKE_PANEL
        return (_rs129_panel(smoke)[1], _rs129_size(smoke), lambda i: rs129_reset_seed(i, smoke=smoke),
                _rs129_panel(smoke)[3])
    raise RunCasesError(f"{manifest} names no known rs-eval panel ({RS256_PANEL}, {RS129_PANEL} or "
                        f"{RS129_SMOKE_PANEL})")


# --- source chunks ---------------------------------------------------------------------------------------------

def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON number: {value}")


def _read_bytes(path: Path, what: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise RunCasesError(f"cannot read {what} {path}: {type(error).__name__}") from None


def _parse_json(data: bytes, path: Path, what: str):
    """Parse exactly ``data`` (the bytes already read, and verified where a SHA is known); messages name no content."""
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (UnicodeError, ValueError) as error:
        raise RunCasesError(f"cannot parse {what} {path}: {type(error).__name__}") from None


def _read_verified(path: Path, digest: object, what: str) -> bytes:
    """``path``'s bytes, read once and checked against ``digest``; callers use these bytes, never a second read."""
    data = _read_bytes(path, what)
    if not isinstance(digest, str) or hashlib.sha256(data).hexdigest() != digest:
        raise RunCasesError(f"{path}: {what} does not match the manifest's SHA-256")
    return data


def _read_bounded(path: Path, limit: int, what: str) -> bytes:
    """``path``'s bytes from one open, reading at most ``limit + 1`` bytes: a file over ``limit`` is refused unread."""
    try:
        with path.open("rb") as handle:
            data = handle.read(limit + 1)
    except OSError as error:
        raise RunCasesError(f"cannot read {what} {path}: {type(error).__name__}") from None
    if len(data) > limit:
        raise RunCasesError(f"{path}: {what} is over its {limit}-byte cap")
    return data


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_index(run_id: str) -> int:
    return int(run_id[len("run-"):])


def _fight_number(case_id: str) -> int:
    return int(case_id.rsplit("fight-", 1)[1])


def _is_sha(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _is_int(value: object, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


@dataclass(frozen=True)
class _Chunk:
    """A validated chunk. Only checked, format-constrained values are kept: nothing unchecked is ever copied."""

    path: Path
    summary_sha256: str
    identity: dict
    panel_identity: str
    round: int | None
    runs: tuple[int, int]
    learner: dict
    run_ids: tuple[str, ...]
    records: dict  # run_id -> record SHA-256
    record_sizes: dict  # run_id -> bytes
    starts: tuple[dict, ...]
    fight_starts_sha256: str  # of the exact fight_starts.jsonl bytes parsed into ``starts``

    def source(self) -> dict:
        return {"chunk": str(self.path), "summary_sha256": self.summary_sha256, "panel_identity": self.panel_identity,
                "runs": list(self.runs), "learner": dict(self.learner), "gym_revision": self.identity["gym_revision"]}


def _check_provenance(path: Path, summary: object, *, panel: str, partition: str, seed: int) -> dict:
    """The summary fields a build reads, each checked against the producer's type and format.

    Refusals name the field, never its value: a malformed field may hold anything, a run seed included."""
    def require(condition: bool, field: str) -> None:
        if not condition:
            raise RunCasesError(f"{path}: summary field {field} is missing or malformed")

    require(isinstance(summary, dict) and summary.get("schema") == CHUNK_SCHEMA, "schema")
    provenance, aggregates = summary.get("provenance"), summary.get("aggregates")
    require(isinstance(provenance, dict), "provenance")
    require(isinstance(aggregates, dict), "aggregates")
    block = provenance.get("panel")
    if not isinstance(block, dict) or block.get("name") != panel or provenance.get("partition") != partition:
        raise RunCasesError(f"{path}: not a {panel} chunk (partition {partition})")
    require(_is_sha(block.get("identity")), "provenance.panel.identity")
    round_index = None
    if panel == TRAIN_PANEL:
        require(block.get("partition") == TRAIN_PARTITION and block.get("replica") == TRAIN_REPLICA,
                "provenance.panel partition/replica")
        round_index = block.get("round")
        require(_is_int(round_index, 0, 63), "provenance.panel.round")
    if provenance.get("smoke") is not False:
        raise RunCasesError(f"{path}: a smoke chunk is never a recipe source")
    if provenance.get("record_replay") is not True:
        raise RunCasesError(f"{path}: not a recording chunk (record_replay is not true)")
    # The research seed is compared, never copied or printed.
    if provenance.get("seed") != seed or type(provenance.get("seed")) is not int:
        raise RunCasesError(f"{path}: the chunk's research seed is not the pinned one for {panel}")
    # The rules epoch first (a refusal names both epochs), then the exact pinned revision. A revision that is not a
    # registered Gym is refused without echoing it (a malformed field may hold anything).
    revision = provenance.get("gym_revision")
    try:
        revision_epoch = epoch_of_revision(revision)
    except ValueError:
        raise RunCasesError(f"{path}: not recorded on a registered Gym") from None
    _require_epoch(revision_epoch, PINNED_CONTRACT.rules_epoch,
                   what=f"source chunk {path} (recorded on Gym {revision})")
    if "rules_epoch" in provenance:
        _require_epoch(provenance["rules_epoch"], PINNED_CONTRACT.rules_epoch,
                       what=f"source chunk {path} (provenance.rules_epoch)")
    if revision not in RECIPE_GYM_REVISIONS:
        raise RunCasesError(f"{path}: not recorded on the pinned Gym ({', '.join(RECIPE_GYM_REVISIONS)})")
    require(provenance.get("character") in _CHARACTERS, "provenance.character")
    require(_is_int(provenance.get("ascension"), 0, 20), "provenance.ascension")
    # COLLECT_RUNS and RS-256 are both a stage-2 run policy with a student combat player.
    if provenance.get("combat_player") != "student":
        raise RunCasesError(f"{path}: the combat player is not a student")
    checkpoint, student = provenance.get("checkpoint"), provenance.get("student")
    require(isinstance(checkpoint, dict) and _is_sha(checkpoint.get("sha256")), "provenance.checkpoint.sha256")
    require(isinstance(student, dict) and _is_sha(student.get("training_summary_sha256")),
            "provenance.student.training_summary_sha256")
    noncombat, stage2 = provenance.get("noncombat_player"), provenance.get("stage2")
    if not isinstance(noncombat, dict) or noncombat.get("kind") != "stage2":
        raise RunCasesError(f"{path}: the run policy is not a stage-2 policy")
    require(type(noncombat.get("sample")) is bool, "provenance.noncombat_player.sample")
    require(isinstance(stage2, dict) and _is_sha(stage2.get("policy_summary_sha256")),
            "provenance.stage2.policy_summary_sha256")
    learner = provenance.get("learner")
    require(isinstance(learner, dict) and isinstance(learner.get("revision"), str)
            and _GIT_REVISION.fullmatch(learner["revision"]) is not None, "provenance.learner.revision")
    require(type(learner.get("dirty")) is bool, "provenance.learner.dirty")
    runs = provenance.get("runs")
    require(isinstance(runs, list) and len(runs) == 2 and _is_int(runs[0], 0, _PANEL_SIZES[panel] - 1)
            and _is_int(runs[1], 1, _PANEL_SIZES[panel] - runs[0]), "provenance.runs")
    require(aggregates.get("runs") == runs[1] and type(aggregates.get("runs")) is int, "aggregates.runs")
    return {
        "identity": {
            "gym_revision": provenance["gym_revision"], "character": provenance["character"],
            "ascension": provenance["ascension"], "combat_player": "student",
            "checkpoint_sha256": checkpoint["sha256"],
            "student_training_summary_sha256": student["training_summary_sha256"],
            "noncombat_player": "stage2", "policy_sample": noncombat["sample"],
            "policy_summary_sha256": stage2["policy_summary_sha256"]},
        "panel_identity": block["identity"], "round": round_index, "runs": (runs[0], runs[1]),
        "learner": {"revision": learner["revision"], "dirty": learner["dirty"]},
        "records": provenance.get("records"), "start_classes": aggregates.get("start_classes"),
    }


def _check_start(row: object, number: int, chunk: Path, records: Mapping, partition: str) -> dict:
    """One ``fight_starts`` row against the producer's schema; refusals name the row number, never a value."""
    def require(condition: bool, what: str) -> None:
        if not condition:
            raise RunCasesError(f"{chunk}: fight_starts row {number} has {what}")

    require(isinstance(row, dict) and set(row) == _START_KEYS, "missing or unknown fields")
    require(isinstance(row["run_id"], str) and row["run_id"] in records, "a run id that is not the chunk's")
    match = run_recipes.CASE_ID.fullmatch(row["case_id"]) if isinstance(row["case_id"], str) else None
    require(match is not None and match[1] == row["run_id"], "a malformed case id")
    require(row["entry_id"] == run_recipes.recipe_entry_id(row["case_id"]), "a foreign entry id")
    require(row["record_sha256"] == records[row["run_id"]], "a record SHA-256 that is not its run's")
    require(row["partition"] == partition, f"a partition other than {partition}")
    require(row["start_class"] in run_recipes.START_CLASSES, "an unknown start class")
    require(row["kind"] in FIGHT_KINDS, "an unknown fight kind")
    require(_is_int(row["steps"], 0, MAX_STEPS), "malformed steps")
    require(_is_int(row["act"], 1, MAX_ACT), "a malformed act")
    require(row["floor"] is None or _is_int(row["floor"], 0, MAX_FLOOR), "a malformed floor")
    require(type(row["boss"]) is bool, "a malformed boss flag")
    require(row["encounter"] is None or (isinstance(row["encounter"], str) and len(row["encounter"]) <= 64
                                         and _ENCOUNTER.fullmatch(row["encounter"]) is not None),
            "a malformed encounter")
    return row


def _read_chunk(path: Path, *, panel: str, partition: str, seed: int) -> _Chunk:
    """One successful recording chunk of ``panel``, every record bound to its fight starts by SHA-256."""
    path = Path(path).resolve()
    summary_path = path / "summary.json"
    if not summary_path.is_file():
        raise RunCasesError(f"{path}: no summary.json (a faulted or unfinished chunk is never a recipe source)")
    if (path / "records.partial").exists():
        raise RunCasesError(f"{path}: records.partial is present (an unfinished chunk)")
    summary_bytes = _read_bytes(summary_path, "chunk summary")  # hashed and parsed from the same bytes
    checked = _check_provenance(path, _parse_json(summary_bytes, summary_path, "chunk summary"),
                                panel=panel, partition=partition, seed=seed)
    first, count = checked["runs"]
    run_ids = tuple(f"run-{index:03d}" for index in range(first, first + count))
    records = checked["records"]
    if (not isinstance(records, dict) or set(records) != set(run_ids)
            or not all(_is_sha(digest) for digest in records.values())):
        raise RunCasesError(f"{path}: provenance.records does not name exactly the chunk's runs by SHA-256")
    record_dir = path / "records"
    present = {child.name for child in record_dir.iterdir()} if record_dir.is_dir() else set()
    if present != {f"{run_id}.record" for run_id in run_ids}:
        raise RunCasesError(f"{path}: records/ does not hold exactly one record per run")
    sizes = {}
    for run_id in run_ids:
        record_path = record_dir / f"{run_id}.record"
        if _file_sha256(record_path) != records[run_id]:
            raise RunCasesError(f"{path}: {run_id}'s record does not match its SHA-256 in the summary")
        sizes[run_id] = record_path.stat().st_size
    starts_bytes = _read_bytes(path / "fight_starts.jsonl", "fight starts")  # hashed and parsed from the same bytes
    try:
        rows = [json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
                for line in starts_bytes.decode("utf-8").splitlines()]
    except (UnicodeError, ValueError) as error:
        raise RunCasesError(f"{path}: cannot parse fight_starts.jsonl: {type(error).__name__}") from None
    starts = tuple(_check_start(row, number, path, records, partition) for number, row in enumerate(rows))
    # The producer numbers each run's fights 0, 1, ... in play order; any other number is refused.
    seen = Counter()
    for number, row in enumerate(starts):
        if _fight_number(row["case_id"]) != seen[row["run_id"]]:
            raise RunCasesError(f"{path}: fight_starts row {number} is out of its run's fight order")
        seen[row["run_id"]] += 1
    classes = Counter(row["start_class"] for row in starts)
    declared = checked["start_classes"]
    if (not isinstance(declared, dict)
            or any(declared.get(name, 0) != classes.get(name, 0) for name in run_recipes.START_CLASSES)):
        raise RunCasesError(f"{path}: fight_starts.jsonl does not match the summary's start classes")
    return _Chunk(path, hashlib.sha256(summary_bytes).hexdigest(), checked["identity"], checked["panel_identity"],
                  checked["round"], checked["runs"], checked["learner"], run_ids, dict(records), sizes, starts,
                  hashlib.sha256(starts_bytes).hexdigest())


def _read_chunks(chunks: Sequence[Path], *, panel: str, partition: str, seed: int) -> list[_Chunk]:
    if isinstance(chunks, (str, Path)) or not chunks:
        raise RunCasesError("chunks must be a non-empty sequence of chunk directories")
    paths = [Path(chunk).resolve() for chunk in chunks]
    if len(set(paths)) != len(paths):
        raise RunCasesError("a chunk is named twice")
    read = [_read_chunk(path, panel=panel, partition=partition, seed=seed) for path in paths]
    owner = {}
    for chunk in read:
        for run_id in chunk.run_ids:
            if run_id in owner:
                raise RunCasesError(f"{run_id} is in both {owner[run_id]} and {chunk.path} (duplicate run indices)")
            owner[run_id] = chunk.path
    identity = read[0].identity
    for chunk in read[1:]:
        differs = sorted(key for key, value in chunk.identity.items() if identity[key] != value)
        if differs:
            raise RunCasesError(f"{chunk.path} differs from {read[0].path} in {', '.join(differs)}")
    return sorted(read, key=lambda chunk: _run_index(chunk.run_ids[0]))


# --- shards ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Fight:
    start: dict
    chunk: int  # index into the build's sources
    record_path: Path
    record_size: int

    @property
    def key(self) -> tuple[int, int]:
        return _start_key(self.start)


def _start_key(start: Mapping) -> tuple[int, int]:
    return _run_index(start["run_id"]), _fight_number(start["case_id"])


def _fight_record(fight: _Fight) -> tuple[str, int]:
    return fight.start["record_sha256"], fight.record_size


def _pack(fights: Sequence, record_of=_fight_record) -> list[list]:
    """Consecutive shards of at most 256 entries and 64 MiB of distinct records; nothing is dropped.

    ``record_of(item)`` is an item's record (SHA-256, size); by default the item is a ``_Fight``."""
    shards, current, held, total = [], [], set(), 0
    for fight in fights:
        digest, size = record_of(fight)
        extra = 0 if digest in held else size
        if current and (len(current) == MAX_SHARD_ENTRIES or total + extra > MAX_SHARD_RECORD_BYTES):
            shards.append(current)
            current, held, total, extra = [], set(), 0, size
        current.append(fight)
        if digest not in held:
            held.add(digest)
            total += extra
    if current:
        shards.append(current)
    return shards


def _write_json(path: Path, value) -> str:
    data = (json.dumps(value, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    with path.open("xb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def _write_shard(directory: Path, rows: list[dict], fights: list[_Fight], annotations: dict, split: str,
                 character: str, ascension: int) -> dict:
    """Write one shard; returns its manifest block (without name, index and split)."""
    directory.mkdir(parents=True)
    (directory / "records").mkdir()
    entries = [{"id": fight.start["entry_id"],
                "recipe": {"record_sha256": fight.start["record_sha256"], "steps": fight.start["steps"]}}
               for fight in fights]
    catalog_sha = _write_json(directory / "catalog.json", run_recipes.recipe_catalog(entries))
    cases_sha = _write_json(directory / "cases.json",
                            {"schema": CASES_SCHEMA, "split": split, "partition": split, "cases": rows})
    annotations_sha = _write_json(directory / "annotations.json", annotations)
    total, digests = 0, []
    for fight in fights:
        digest = fight.start["record_sha256"]
        if digest in digests:
            continue
        record = fight.record_path.read_bytes()
        if hashlib.sha256(record).hexdigest() != digest:  # re-checked at copy time, not only at read time
            raise RunCasesError(f"{fight.record_path} changed while the shards were built")
        with (directory / "records" / f"{digest}.record").open("xb") as handle:
            handle.write(record)
        digests.append(digest)
        total += len(record)
    # Self-check: the written cases parse as strict neural cases of this character.
    loaded = load_neural_cases(directory / "cases.json")
    if any((case.character, case.ascension) != (character, ascension) for case in loaded.cases):
        raise RunCasesError(f"{directory}: written cases lost their identity")
    return {"entries": len(fights), "record_bytes": total, "catalog_sha256": catalog_sha, "cases_sha256": cases_sha,
            "annotations_sha256": annotations_sha, "records": sorted(digests)}


def _annotation(fight: _Fight) -> dict:
    start = fight.start
    return {"case_id": start["case_id"], "run_id": start["run_id"], "act": start["act"], "floor": start["floor"],
            "kind": start["kind"], "boss": start["boss"], "encounter": start["encounter"], "steps": start["steps"],
            "source": fight.chunk}


def _fights(chunks: Sequence[_Chunk], starts_of) -> list[_Fight]:
    return [_Fight(start, number, chunk.path / "records" / f"{start['run_id']}.record",
                   chunk.record_sizes[start["run_id"]])
            for number, chunk in enumerate(chunks) for start in starts_of(chunk)]


def _counts(fights: Sequence[_Fight], split_of) -> dict:
    return {"total": len(fights),
            "by_kind": dict(sorted(Counter(fight.start["kind"] for fight in fights).items())),
            "by_act": dict(sorted(Counter(str(fight.start["act"]) for fight in fights).items())),
            "by_split": dict(sorted(Counter(split_of(fight) for fight in fights).items()))}


def _publish(out: Path, build) -> dict:
    """Build into a sibling ``.partial`` directory and rename it to ``out``; a failure leaves nothing behind."""
    out = Path(out).resolve()
    staging = out.with_name(f".{out.name}.partial")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"{out} already exists; manifests are built into a fresh directory")
    if staging.exists() or staging.is_symlink():
        raise FileExistsError(f"{staging} exists (an interrupted build); remove it first")
    staging.mkdir(parents=True)
    try:
        manifest = build(staging)
        _write_json(staging / "manifest.json", manifest)
        # Self-check: the written manifest parses under the pinned epoch, as its consumers will read it.
        parse_manifest((staging / "manifest.json").read_bytes(), staging / "manifest.json", role=manifest["role"],
                       expected_epoch=PINNED_CONTRACT.rules_epoch)
        os.rename(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def plan_train_shards(starts: Sequence[Mapping], record_sizes: Mapping[str, int], *,
                      selection: str) -> tuple[list[tuple[str, list[dict]]], Counter]:
    """The pure shard plan of a cycle's training build over its ``fight_starts`` rows: ``selection``'s fights, those
    whose record (``record_sizes``: bytes by record SHA-256) is over the Gym's 8 MiB cap excluded, sorted by (run,
    fight), split by run record and packed, train shards first.

    Returns ``(split, starts)`` per shard in shard-index order (the starts are copies) and the exclusions by reason,
    each of the selection's reasons counted from zero. ``build_train_shards`` builds exactly this plan."""
    selection = _check_selection(selection)
    excluded = Counter(dict.fromkeys(_SELECTION_EXCLUSIONS[selection], 0))
    chosen, dropped = _selection(starts, selection)
    excluded.update(dropped)
    kept = []
    for start in chosen:
        size = record_sizes.get(start["record_sha256"])
        if type(size) is not int or size < 0:
            raise RunCasesError(f"{start['case_id']}: no size for its record {start['record_sha256']}")
        if size > MAX_RECORD_BYTES:
            excluded[OVER_CAP] += 1
        else:
            kept.append(start)
    kept.sort(key=_start_key)
    record_of = lambda start: (start["record_sha256"], record_sizes[start["record_sha256"]])  # noqa: E731
    plan = [(split, shard) for split in ("train", "validation")
            for shard in _pack([start for start in kept if validation_split(start["record_sha256"]) == split],
                               record_of)]
    return plan, excluded


def build_train_shards(chunks: Sequence[Path], *, cycle: int, out: Path, builder: Mapping | None = None,
                       selection: str = S3_SELECTION) -> dict:
    """Cycle ``cycle``'s training shards from successful ``stage2-train`` recording chunks of ``COLLECT_ROUND(cycle)``,
    by ``selection`` (``s3`` or ``elite-boss-v1``): the shards of ``plan_train_shards``.

    ``builder`` (optional) is recorded as is, for the build's own learner revision and dirty state."""
    selection = _check_selection(selection)
    round_index = collect_round(cycle)
    read = _read_chunks(chunks, panel=TRAIN_PANEL, partition=TRAIN_PARTITION, seed=S2_TRAIN_SEED)
    epoch = PINNED_CONTRACT.rules_epoch  # every source was admitted in it (_check_provenance)
    for chunk in read:  # partition and replica 200 are checked with the summary
        if chunk.round != round_index:
            raise RunCasesError(f"{chunk.path}: not stage2-train round {round_index} (COLLECT_ROUND({cycle}))")
    # COLLECT_RUNS: the cycle-start (stage-2) run policy with the cycle's current student (both checked with the
    # summary); their hashes are recorded in the identity.
    identity = read[0].identity
    fights = {fight.start["case_id"]: fight for fight in _fights(read, lambda chunk: chunk.starts)}
    sizes = {chunk.records[run_id]: chunk.record_sizes[run_id] for chunk in read for run_id in chunk.run_ids}
    plan, excluded = plan_train_shards([fight.start for fight in fights.values()], sizes, selection=selection)
    packed = [(split, [fights[start["case_id"]] for start in shard]) for split, shard in plan]
    selected = [fight for _, shard in packed for fight in shard]
    if not selected:
        # A collection failure, never an empty manifest (read_manifest refuses one). Counts only.
        counts = ", ".join(f"{reason} {count}" for reason, count in excluded.items())
        raise RunCasesError(f"no fight start was selected from {sum(len(chunk.starts) for chunk in read)} starts "
                            f"in {len(read)} chunks (exclusions: {counts}); nothing is published")
    split_of = lambda fight: validation_split(fight.start["record_sha256"])  # noqa: E731
    if len(packed) > SHARDS_PER_CYCLE:
        raise RunCasesError(f"{len(packed)} shards exceed the cycle's {SHARDS_PER_CYCLE}")
    run_splits = Counter(validation_split(digest) for chunk in read for digest in chunk.records.values())

    def build(staging: Path) -> dict:
        shards = []
        for j, (split, fights) in enumerate(packed):
            index = shard_index(cycle, j)
            name = f"shard-{index:06d}"
            rows = [{"case_id": f"s3-c{cycle}/{fight.start['case_id']}",
                     "lineage_id": f"s3-c{cycle}:{fight.start['case_id']}:{index}.{local}",
                     "mode": "standard-standalone", "environment_seed": train_reset_seed(cycle, j, local),
                     "cohort": f"s3-{split}", "character": identity["character"], "ascension": identity["ascension"],
                     "entry": {"id": fight.start["entry_id"],
                               "recipe": {"record_sha256": fight.start["record_sha256"],
                                          "steps": fight.start["steps"]}}}
                    for local, fight in enumerate(fights)]
            annotations = {fight.start["entry_id"]: _annotation(fight) for fight in fights}
            block = _write_shard(staging / "shards" / name, rows, fights, annotations, "train",
                                 identity["character"], identity["ascension"])
            shards.append({"name": name, "index": index, "split": split, **block})
        manifest = {
            "schema": SCHEMA, "role": TRAIN_ROLE, "cycle": cycle, "round": round_index, "identity": identity,
            "rules_epoch": epoch, "gym_revision": identity["gym_revision"],
            "sources": [chunk.source() for chunk in read], "rules": _SELECTION_RULES[selection],
            "caps": {"entries": MAX_SHARD_ENTRIES, "shard_record_bytes": MAX_SHARD_RECORD_BYTES,
                     "record_bytes": MAX_RECORD_BYTES},
            "counts": {"starts": sum(len(chunk.starts) for chunk in read),
                       "runs": {"train": run_splits.get("train", 0), "validation": run_splits.get("validation", 0)},
                       "fights": _counts(selected, split_of),
                       "shards": dict(sorted(Counter(split for split, _ in packed).items())),
                       "record_bytes": sum(shard["record_bytes"] for shard in shards)},
            "exclusions": dict(excluded), "shards": shards, "builder": None if builder is None else dict(builder),
        }
        if selection != S3_SELECTION:  # an s3 manifest names no selection, as before selections existed
            manifest["selection"] = selection
        return manifest

    return _publish(out, build)


def build_rs_panel(chunks: Sequence[Path], *, out: Path, builder: Mapping | None = None) -> dict:
    """RS-256 from the recorded ``selection-256`` chunks (the repaired policy, S1, ``R3_SEED``): one fight per run."""
    read = _read_chunks(chunks, panel=RS_PANEL, partition=RS_PARTITION, seed=R3_SEED)
    epoch = PINNED_CONTRACT.rules_epoch  # every source was admitted in it (_check_provenance)
    identity = read[0].identity
    if identity["noncombat_player"] != "stage2" or identity["policy_summary_sha256"] != REPAIRED_POLICY_SHA256:
        raise RunCasesError("RS-256 chunks must be played by the repaired policy (summary a0710439...)")
    if identity["combat_player"] != "student" or identity["student_training_summary_sha256"] != S1_TRAINING_SUMMARY_SHA256:
        raise RunCasesError("RS-256 chunks must be played by S1 (training summary 2140e04d...)")
    if identity["checkpoint_sha256"] != S1_CHECKPOINT_SHA256:
        raise RunCasesError("RS-256 chunks must be played by S1's checkpoint (provenance.checkpoint.sha256 dc05eaf0...)")
    run_ids = sorted((run_id for chunk in read for run_id in chunk.run_ids), key=_run_index)
    if run_ids != [f"run-{index:03d}" for index in range(RS_PANEL_SIZE)]:
        raise RunCasesError(f"RS-256 needs exactly the {RS_PANEL_SIZE} selection-256 runs, not {len(run_ids)}")
    by_run = {}
    for chunk in read:
        for start in chunk.starts:
            by_run.setdefault(start["run_id"], []).append(start)
    excluded = Counter()
    chosen = {}
    for run_id in run_ids:
        starts = by_run.get(run_id, [])
        if not starts:
            raise RunCasesError(f"{run_id} has no fight start; the RS-256 build stops for a ruling")
        choice = rs_choice(starts)
        chosen[run_id] = choice["case_id"]
        excluded.update(start["start_class"] for start in starts if start["start_class"] != run_recipes.SUPPORTED)
        excluded[NOT_CHOSEN] += sum(start["start_class"] == run_recipes.SUPPORTED for start in starts) - 1
    fights = sorted(_fights(read, lambda chunk: [start for start in chunk.starts
                                                  if chosen[start["run_id"]] == start["case_id"]]),
                    key=lambda fight: fight.key)
    for fight in fights:
        if fight.record_size > MAX_RECORD_BYTES:
            raise RunCasesError(f"{fight.start['run_id']}'s record exceeds the Gym's 8 MiB cap; "
                                "the RS-256 build stops for a ruling")
    packed = _pack(fights)

    def build(staging: Path) -> dict:
        shards = []
        for k, shard in enumerate(packed):
            name = f"rs-{k:03d}"
            rows, annotations = [], {}
            for local, fight in enumerate(shard):
                i = _run_index(fight.start["run_id"])
                rows.append({"case_id": f"rs256/{fight.start['case_id']}",
                             "lineage_id": f"rs256:{fight.start['case_id']}:{k}.{local}",
                             "mode": "standard-standalone", "environment_seed": rs_reset_seed(i), "cohort": "rs256",
                             "character": identity["character"], "ascension": identity["ascension"],
                             "entry": {"id": fight.start["entry_id"],
                                       "recipe": {"record_sha256": fight.start["record_sha256"],
                                                  "steps": fight.start["steps"]}}})
                annotations[fight.start["entry_id"]] = {**_annotation(fight), "panel_index": i}
            block = _write_shard(staging / "shards" / name, rows, shard, annotations, RS_PARTITION,
                                 identity["character"], identity["ascension"])
            shards.append({"name": name, "index": k, "split": RS_PARTITION, **block})
        return {
            "schema": SCHEMA, "role": RS_ROLE, "panel": "RS-256", "identity": identity,
            "rules_epoch": epoch, "gym_revision": identity["gym_revision"],
            "sources": [chunk.source() for chunk in read], "rules": _RS_RULES,
            "caps": {"entries": MAX_SHARD_ENTRIES, "shard_record_bytes": MAX_SHARD_RECORD_BYTES,
                     "record_bytes": MAX_RECORD_BYTES},
            "counts": {"starts": sum(len(chunk.starts) for chunk in read), "runs": {RS_PARTITION: len(run_ids)},
                       "fights": _counts(fights, lambda fight: RS_PARTITION), "shards": {RS_PARTITION: len(packed)},
                       "record_bytes": sum(shard["record_bytes"] for shard in shards)},
            "exclusions": dict(sorted(excluded.items())), "shards": shards,
            "builder": None if builder is None else dict(builder),
        }

    return _publish(out, build)


def build_rs129_panel(chunks: Sequence[Path], *, out: Path, builder: Mapping | None = None,
                      smoke: bool = False) -> dict:
    """RS-129 (``smoke``: RS-129-smoke) from successful ``stage2-train`` round-36 recording chunks, sampled and played
    by the round-28 policy with S1 on the pinned Gym: at most one case per run, the strata filled in quota order.

    ``builder`` (optional) is recorded as is, for the build's own learner revision and dirty state."""
    panel, prefix, quotas, indices = _rs129_panel(smoke)
    size = _rs129_size(smoke)
    if sum(row[3] for row in quotas) != size:
        raise RunCasesError(f"the {panel} quotas do not sum to its {size} cases")
    read = _read_chunks(chunks, panel=TRAIN_PANEL, partition=TRAIN_PARTITION, seed=S2_TRAIN_SEED)
    epoch = PINNED_CONTRACT.rules_epoch  # every source was admitted in it (_check_provenance)
    if epoch != RS129_RULES_EPOCH:
        raise RunCasesError(f"{panel} is built only in {RS129_RULES_EPOCH}")
    for chunk in read:  # partition, replica 200, the research seed, record_replay and not smoke: with the summary
        if chunk.round != RS129_ROUND:
            raise RunCasesError(f"{chunk.path}: not stage2-train round {RS129_ROUND} ({panel})")
        first, count = chunk.runs
        if first < indices.start or first + count > indices.stop:
            raise RunCasesError(f"{chunk.path}: runs {first}..{first + count - 1} are outside {panel}'s source "
                                f"indices {indices.start}..{indices.stop - 1}")
    identity = read[0].identity  # every chunk agrees (_read_chunks)
    if identity["gym_revision"] != RS129_GYM_REVISION:
        raise RunCasesError(f"{panel} chunks must be recorded on Gym {RS129_GYM_REVISION}")
    if identity["policy_sample"] is not True:
        raise RunCasesError(f"{panel} chunks must be sampled (noncombat_player.sample is not true)")
    if identity["policy_summary_sha256"] != RS129_POLICY_SHA256:
        raise RunCasesError(f"{panel} chunks must be played by the round-28 policy (summary 605f5366...)")
    if identity["student_training_summary_sha256"] != RS129_S1_SUMMARY_SHA256:
        raise RunCasesError(f"{panel} chunks must be played by S1 (gym-1.2.9 summary d83917db...)")
    if identity["checkpoint_sha256"] != RS129_S1_CHECKPOINT_SHA256:
        raise RunCasesError(f"{panel} chunks must be played by S1's checkpoint (gym-1.2.9 b67d1cd7...)")
    excluded = Counter(dict.fromkeys((NOT_CHOSEN, *(name for name in run_recipes.START_CLASSES
                                                    if name != run_recipes.SUPPORTED)), 0))
    supported = []
    for fight in _fights(read, lambda chunk: chunk.starts):
        if fight.start["start_class"] == run_recipes.SUPPORTED:
            supported.append(fight)
        else:
            excluded[fight.start["start_class"]] += 1
    used, chosen = set(), []
    for kind, act, encounter, count in quotas:
        candidates = sorted((fight for fight in supported if fight.start["run_id"] not in used
                             and rs129_strata(fight.start) == (act, kind, encounter)),
                            key=lambda fight: _rs129_rank(fight.start["case_id"]))
        supply = len({fight.start["run_id"] for fight in candidates})
        if supply < count:
            raise RunCasesError(f"{panel} stratum {_stratum_name(act, kind, encounter)} needs {count} cases but only "
                                f"{supply} unused runs have a supported start in it; the {panel} build stops for a "
                                "ruling")
        taken = 0
        for fight in candidates:
            if taken == count:
                break
            if fight.start["run_id"] not in used:
                used.add(fight.start["run_id"])
                chosen.append(fight)
                taken += 1
    excluded[NOT_CHOSEN] = len(supported) - len(chosen)
    fights = sorted(chosen, key=lambda fight: fight.key)  # the panel order: (run index, fight number)
    for fight in fights:
        if fight.record_size > MAX_RECORD_BYTES:
            raise RunCasesError(f"{fight.start['run_id']}'s record exceeds the Gym's 8 MiB cap; "
                                f"the {panel} build stops for a ruling")
    packed = _pack(fights)

    def build(staging: Path) -> dict:
        shards, i = [], 0
        for k, shard in enumerate(packed):
            name = f"rs-{k:03d}"
            rows, annotations = [], {}
            for local, fight in enumerate(shard):
                case_id = fight.start["case_id"]
                rows.append({"case_id": f"{prefix}/{case_id}", "lineage_id": f"{prefix}:{case_id}:{k}.{local}",
                             "mode": "standard-standalone", "environment_seed": rs129_reset_seed(i, smoke=smoke),
                             "cohort": prefix, "character": identity["character"],
                             "ascension": identity["ascension"],
                             "entry": {"id": fight.start["entry_id"],
                                       "recipe": {"record_sha256": fight.start["record_sha256"],
                                                  "steps": fight.start["steps"]}}})
                annotations[fight.start["entry_id"]] = {**_annotation(fight), "panel_index": i}
                i += 1
            block = _write_shard(staging / "shards" / name, rows, shard, annotations, RS_PARTITION,
                                 identity["character"], identity["ascension"])
            shards.append({"name": name, "index": k, "split": RS_PARTITION, **block})
        return {
            "schema": SCHEMA, "role": RS_ROLE, "panel": panel, "identity": identity,
            "rules_epoch": epoch, "gym_revision": identity["gym_revision"],
            "sources": [{**chunk.source(), "fight_starts_sha256": chunk.fight_starts_sha256} for chunk in read],
            "rules": _rs129_rules(smoke),
            "caps": {"entries": MAX_SHARD_ENTRIES, "shard_record_bytes": MAX_SHARD_RECORD_BYTES,
                     "record_bytes": MAX_RECORD_BYTES},
            "counts": {"starts": sum(len(chunk.starts) for chunk in read),
                       "runs": {"source": sum(len(chunk.run_ids) for chunk in read), RS_PARTITION: len(fights)},
                       "fights": _counts(fights, lambda fight: RS_PARTITION), "shards": {RS_PARTITION: len(packed)},
                       "record_bytes": sum(shard["record_bytes"] for shard in shards)},
            "exclusions": dict(sorted(excluded.items())), "shards": shards,
            "builder": None if builder is None else dict(builder),
        }

    return _publish(out, build)


# --- loading ---------------------------------------------------------------------------------------------------

def read_manifest(manifest: Path, *, role: str, expected_epoch: str) -> dict:
    """The manifest of ``role`` (``train`` or ``rs-eval``) in rules epoch ``expected_epoch``; any other role, schema,
    epoch or shard list is refused."""
    if role not in ROLE_SPLITS:
        raise RunCasesError(f"role must be {TRAIN_ROLE!r} or {RS_ROLE!r}")
    return parse_manifest(_read_bytes(Path(manifest), "run-cases manifest"), manifest, role=role,
                          expected_epoch=expected_epoch)


def _check_epoch(data: dict, manifest: Path, expected_epoch: str) -> None:
    """The manifest's rules epoch (gym-1.2.4 when it records none) is ``expected_epoch``, and so is the epoch of every
    Gym revision it names: its own, its identity's and (when recorded) each source chunk's. A manifest that records
    its epoch names one revision throughout."""
    _require_epoch(data.get("rules_epoch", LEGACY_MANIFEST_EPOCH), expected_epoch,
                   what=f"run-cases manifest {manifest}")
    current = "rules_epoch" in data
    sources = data.get("sources")
    if not isinstance(sources, list) or not sources or any(not isinstance(source, dict) for source in sources):
        raise RunCasesError(f"{manifest} lists no source chunks")
    named = [("its identity", data["identity"].get("gym_revision"))]
    if current:
        named.append(("the manifest", data.get("gym_revision")))
    named += [(f"source chunk {number}", source.get("gym_revision")) for number, source in enumerate(sources)
              if current or "gym_revision" in source]
    for where, revision in named:
        try:
            epoch = epoch_of_revision(revision)
        except ValueError:
            raise RunCasesError(f"{manifest}: {where} names no registered Gym revision") from None
        _require_epoch(epoch, expected_epoch,
                       what=f"run-cases manifest {manifest}: {where}, recorded on Gym {revision},")
    if current and len({revision for _, revision in named}) != 1:
        raise RunCasesError(f"{manifest}: the manifest, its identity and its source chunks name different Gym "
                            "revisions")


def record_rules_id(data: bytes) -> str:
    """A run record's top-level ``rules_id``: the record is parsed and nothing else in it is read or kept.

    Refusals name no record content (the caller names the case and the record SHA)."""
    try:
        record = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (UnicodeError, ValueError, RecursionError):
        raise RunCasesError("a run record is not strict JSON") from None
    rules_id = record.get("rules_id") if isinstance(record, dict) else None
    if not isinstance(rules_id, str) or not rules_id:
        raise RunCasesError("a run record has no top-level rules_id text")
    return rules_id


def manifest_selection(data: Mapping) -> str:
    """A train manifest's selection: ``elite-boss-v1`` when it names it, ``s3`` when it names none (every manifest
    built before selections existed, and every ``s3`` build since). Any other value is refused unechoed."""
    if "selection" not in data:
        return S3_SELECTION
    if data["selection"] != ELITE_BOSS_SELECTION:
        raise RunCasesError(f"a train manifest's selection must be {ELITE_BOSS_SELECTION!r} or absent ({S3_SELECTION})")
    return ELITE_BOSS_SELECTION


def parse_manifest(data: bytes, manifest: Path, *, role: str, expected_epoch: str) -> dict:
    """``read_manifest`` over manifest bytes the caller has already read (and hashed): one snapshot for both."""
    if role not in ROLE_SPLITS:
        raise RunCasesError(f"role must be {TRAIN_ROLE!r} or {RS_ROLE!r}")
    if not isinstance(data, bytes):
        raise RunCasesError("manifest bytes must be bytes")
    data = _parse_json(data, Path(manifest), "run-cases manifest")
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise RunCasesError(f"{manifest} is not a {SCHEMA} manifest")
    if data.get("role") != role:
        raise RunCasesError(f"{manifest} is not a {role!r} manifest")
    shards = data.get("shards")
    if not isinstance(shards, list) or not shards or any(not isinstance(shard, dict) for shard in shards):
        raise RunCasesError(f"{manifest} lists no shards")
    names = [shard.get("name") for shard in shards]
    if len(set(names)) != len(names) or any(not isinstance(name, str) or not _SHARD_NAME.fullmatch(name)
                                            for name in names):
        raise RunCasesError(f"{manifest} has malformed or duplicate shard names")
    identity = data.get("identity")
    if not isinstance(identity, dict):
        raise RunCasesError(f"{manifest} has no identity")
    _check_epoch(data, Path(manifest), expected_epoch)
    if role == TRAIN_ROLE:
        cycle = _cycle(data.get("cycle"))
        if data.get("round") != collect_round(cycle):
            raise RunCasesError(f"{manifest}: round is not COLLECT_ROUND({cycle})")
        try:
            selection = manifest_selection(data)
        except RunCasesError as error:
            raise RunCasesError(f"{manifest}: {error}") from None
        rules = data.get("rules")
        if selection == ELITE_BOSS_SELECTION and rules != _ELITE_BOSS_RULES:
            raise RunCasesError(f"{manifest}: an {ELITE_BOSS_SELECTION} manifest does not record its rules")
        if selection == S3_SELECTION and isinstance(rules, dict) and "selection_elite_boss" in rules:
            raise RunCasesError(f"{manifest}: names no selection but records the {ELITE_BOSS_SELECTION} rule")
    else:
        if "selection" in data:
            raise RunCasesError(f"{manifest}: an rs-eval manifest names no selection")
        # Dispatch on the panel (RS-256 manifests carry "panel": "RS-256"); an unknown panel is refused.
        _rs_panel_rules(data.get("panel"), Path(manifest))
        if data["panel"] != RS256_PANEL:
            # RS-129 and its smoke exist only in gym-1.2.9 on the pinned Gym, whatever epoch the caller expects.
            _require_epoch(data.get("rules_epoch"), RS129_RULES_EPOCH, what=f"{data['panel']} manifest {manifest}")
            if data.get("gym_revision") != RS129_GYM_REVISION:
                raise RunCasesError(f"{manifest}: a {data['panel']} manifest must be recorded on Gym "
                                    f"{RS129_GYM_REVISION}")
            if any(not _is_sha(source.get("fight_starts_sha256")) for source in data["sources"]):
                raise RunCasesError(f"{manifest}: a {data['panel']} source does not bind its fight starts by SHA-256")
    return data


def _read_shard_files(directory: Path, shard: dict) -> tuple[bytes, bytes, bytes, dict]:
    """Every shard file read exactly once and checked against the manifest: the three JSON payloads and the records
    (SHA-256 -> bytes). Callers parse and return these bytes, never a second read, so a file replaced after its check
    cannot reach them."""
    payloads = [_read_verified(directory / name, shard.get(key), name)
                for name, key in (("catalog.json", "catalog_sha256"), ("cases.json", "cases_sha256"),
                                  ("annotations.json", "annotations_sha256"))]
    digests = shard.get("records")
    if (not isinstance(digests, list) or not digests or len(set(digests)) != len(digests)
            or any(not _is_sha(digest) for digest in digests)):
        raise RunCasesError(f"{directory}: the manifest's record list is malformed")
    record_dir = directory / "records"
    present = {child.name for child in record_dir.iterdir()} if record_dir.is_dir() else set()
    if present != {f"{digest}.record" for digest in digests}:
        raise RunCasesError(f"{directory}: records/ does not hold exactly the manifest's records")
    # The caps are enforced as records accumulate: each record's size is checked (stat) before it is read, the
    # running total before it is retained, and each read is bounded, so a refused shard never holds more than the
    # 64 MiB shard cap (or the manifest's smaller declared total) in records.
    declared = shard.get("record_bytes")
    if type(declared) is not int or not 0 < declared <= MAX_SHARD_RECORD_BYTES:
        raise RunCasesError(f"{directory}: the manifest's record bytes are malformed or exceed the 64 MiB shard cap")
    records, total = {}, 0
    for digest in digests:
        path = record_dir / f"{digest}.record"
        try:
            size = path.stat().st_size
        except OSError as error:
            raise RunCasesError(f"cannot read record {path}: {type(error).__name__}") from None
        if size > MAX_RECORD_BYTES:
            raise RunCasesError(f"{directory}: record {digest} is over the 8 MiB record cap")
        if total + size > declared:
            raise RunCasesError(f"{directory}: the records exceed the manifest's record bytes (64 MiB shard cap)")
        data = _read_bounded(path, MAX_RECORD_BYTES, f"record {digest}")
        if hashlib.sha256(data).hexdigest() != digest:
            raise RunCasesError(f"{directory}: record {digest} does not match the manifest's SHA-256")
        if total + len(data) > declared:  # the file grew after its stat
            raise RunCasesError(f"{directory}: the records exceed the manifest's record bytes (64 MiB shard cap)")
        records[digest] = data
        total += len(data)
    if total != declared:
        raise RunCasesError(f"{directory}: the records' size does not match the manifest")
    catalog, cases, annotations = payloads
    return catalog, cases, annotations, records


def load_shard(manifest: Path, shard: str, *, role: str, expected_epoch: str,
               manifest_bytes: bytes | None = None) -> list[NeuralCase]:
    """One shard's cases, each carrying its run record, after every SHA, the pinned identity and the rules epoch
    (``expected_epoch``: the manifest's, every revision's it names and every record's ``rules_id``) are verified.

    Refuses a role mismatch (the labeller loads ``train``, the recipe evaluator ``rs-eval``), an unknown shard, a
    substituted, missing or extra record, and any edited catalog, cases or annotations file. Each file is read once;
    the bytes that were verified are the bytes parsed and returned. ``manifest_bytes``, when given, is the manifest
    as the caller already read and hashed it: it is parsed instead of reading ``manifest`` again (whose directory
    still locates the shards), so one snapshot serves the caller's SHA and every shard."""
    manifest = Path(manifest).resolve()
    data = (read_manifest(manifest, role=role, expected_epoch=expected_epoch) if manifest_bytes is None
            else parse_manifest(manifest_bytes, manifest, role=role, expected_epoch=expected_epoch))
    matches = [block for block in data["shards"] if block["name"] == shard]
    if not isinstance(shard, str) or len(matches) != 1:
        raise RunCasesError(f"{manifest} has no such shard")
    (block,) = matches
    directory = manifest.parent / "shards" / shard
    catalog_bytes, cases_bytes, annotations_bytes, records = _read_shard_files(directory, block)
    try:
        loaded = parse_neural_cases(cases_bytes, source=directory / "cases.json")
    except ValueError as error:
        raise RunCasesError(f"{directory}: cases.json is not a valid neural case manifest "
                            f"({type(error).__name__})") from None
    split = ROLE_SPLITS[role]
    if loaded.split != split:
        raise RunCasesError(f"{directory}: cases are split {loaded.split!r}, not {split!r} for role {role!r}")
    cases = loaded.cases
    if len(cases) != block.get("entries") or len(cases) > MAX_SHARD_ENTRIES:
        raise RunCasesError(f"{directory}: the case count does not match the manifest")
    catalog = _parse_json(catalog_bytes, directory / "catalog.json", "shard catalog")
    try:
        expected = run_recipes.recipe_catalog([{"id": case.entry_id, "recipe": dict(case.entry["recipe"])}
                                               if case.entry is not None and "recipe" in case.entry else {}
                                               for case in cases])
    except (KeyError, TypeError, ValueError):
        raise RunCasesError(f"{directory}: cases are not recipe cases") from None
    if catalog != expected:
        raise RunCasesError(f"{directory}: catalog.json does not hold exactly the cases' recipe entries")
    annotations = _parse_json(annotations_bytes, directory / "annotations.json", "shard annotations")
    # JSON key order carries no meaning: the builder writes the keys sorted as text, which differs from the cases'
    # numeric run order once a shard spans run-999 -> run-1000 (Ruling AJ). Duplicate keys are refused at parse, and
    # case entry ids are unique, so equal sets with equal counts mean exactly one annotation per case.
    case_ids = [case.entry_id for case in cases]
    if (not isinstance(annotations, dict) or len(annotations) != len(case_ids)
            or set(annotations) != set(case_ids)):
        raise RunCasesError(f"{directory}: annotations.json does not annotate exactly the cases")
    if {case.entry["recipe"]["record_sha256"] for case in cases} != set(block["records"]):
        raise RunCasesError(f"{directory}: the cases do not name exactly the shard's records")
    identity = data["identity"]
    if role == TRAIN_ROLE:
        cycle = data["cycle"]
        index = block.get("index")
        j = index - SHARD_INDEX_STRIDE * cycle if type(index) is int else -1
        if not 0 <= j < SHARDS_PER_CYCLE or block.get("split") not in ("train", "validation") \
                or shard != f"shard-{index:06d}":
            raise RunCasesError(f"{directory}: not a cycle-{cycle} shard")
    else:
        panel = data["panel"]  # one parse_manifest knows (each rs-eval panel's own ids, cohort, seeds and indices)
        prefix, panel_size, reset_seed, source_indices = _rs_panel_rules(panel, manifest)
        if (block.get("split") != RS_PARTITION or type(block.get("index")) is not int
                or shard != f"rs-{block['index']:03d}"):
            raise RunCasesError(f"{directory}: not an {panel} shard")
    for local, case in enumerate(cases):
        note = annotations[case.entry_id]
        source = note.get("case_id") if isinstance(note, dict) else None
        try:
            entry_id = run_recipes.recipe_entry_id(source)
        except ValueError:
            raise RunCasesError(f"{directory}: an annotation names no source case") from None
        if role == TRAIN_ROLE:
            expected_case = (f"s3-c{cycle}/{source}", f"s3-c{cycle}:{source}:{index}.{local}",
                             train_reset_seed(cycle, j, local), f"s3-{block['split']}")
        else:
            panel_index = note.get("panel_index")
            if type(panel_index) is not int or not 0 <= panel_index < panel_size:
                raise RunCasesError(f"{directory}: an {panel} annotation has no panel index")
            if source_indices is not None and _run_index(source.split("/", 1)[0]) not in source_indices:
                raise RunCasesError(f"{directory}: case {local} is not from {panel}'s source runs")
            expected_case = (f"{prefix}/{source}", f"{prefix}:{source}:{block['index']}.{local}",
                             reset_seed(panel_index), prefix)
        if ((case.case_id, case.lineage_id, case.environment_seed, case.cohort) != expected_case
                or case.entry_id != entry_id
                or (case.character, case.ascension) != (identity.get("character"), identity.get("ascension"))):
            raise RunCasesError(f"{directory}: case {local} does not carry its pinned identity and reset seed")
    # Each record is from the expected epoch (its rules_id) before any case exposes it.
    rules_id = standard_rules_id_of_epoch(expected_epoch)
    found = {}
    for case in cases:
        digest = case.entry["recipe"]["record_sha256"]
        if digest not in found:
            try:
                found[digest] = record_rules_id(records[digest])
            except RunCasesError as error:
                raise RunCasesError(f"{directory}: case {case.case_id}'s record {digest}: {error}") from None
        if found[digest] != rules_id:
            found_epoch = epoch_of_standard_rules_id(found[digest])
            _require_epoch(found_epoch if found_epoch not in (None, expected_epoch) else "unregistered",
                           expected_epoch, what=f"{directory}: case {case.case_id}'s record {digest}")
    # ``records`` holds the bytes that were hashed; replace() checks each against its entry once more.
    try:
        return [replace(case, record=records[case.entry["recipe"]["record_sha256"]]) for case in cases]
    except ValueError:
        raise RunCasesError(f"{directory}: a record does not match its entry's SHA-256") from None


__all__ = [
    "EpochMismatchError",
    "RunCasesEpochError",
    "RunCasesError",
    "build_rs129_panel",
    "build_rs_panel",
    "build_train_shards",
    "collect_round",
    "dx_selected",
    "hallway_selected",
    "load_shard",
    "manifest_selection",
    "parse_manifest",
    "plan_train_shards",
    "read_manifest",
    "record_rules_id",
    "rs129_reset_seed",
    "rs129_strata",
    "rs_choice",
    "rs_reset_seed",
    "select_fights",
    "shard_index",
    "train_reset_seed",
    "validation_split",
]
