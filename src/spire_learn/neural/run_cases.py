"""Run-sourced recipe case manifests (stage 3): training shards, the RS-256 panel and their loader.

Sources are recording chunks of ``scripts/neural/full_run_entry.py --record-replay`` (Task 2): a successful chunk holds
``summary.json`` (written last; a faulted chunk has none), ``records/<run_id>.record`` (privileged run records) and
``fight_starts.jsonl`` (one row per fight start, with its ``start_class``). Each selected fight start becomes a Gym
reachable recipe entry ``{"id": run-NNN_fight-NNN, "recipe": {"record_sha256", "steps"}}``.

Pinned rules (plan "Pinned constants"):

- **Fight selection.** Every ``supported`` start, except Act 1 hallway fights (``kind == "hallway"``, Ruling X), which
  are kept when the first byte of ``sha256("s3-hallway:" + case_id)`` is < 64. ``case_id`` is the chunk's
  ``run-NNN/fight-NNN``.
- **Validation split.** A run, with all its fights, is validation when the first byte of
  ``sha256("s3-val:" + record_sha256)`` is < 13. Train and validation fights go to separate shards (train first).
- **Shard identity.** Cycle c's shard j has global index ``10000·c + j`` (j < 4096); the case at position ``local`` resets
  with ``environment_seed_for("train", replica=201, ordinal=c·2**20 + j·256 + local)``.
- **RS-256.** One fight per run of the 256 ``selection-256`` runs (recorded with the repaired policy, S1 and
  ``R3_SEED``): the supported boss or elite start with the smallest ``sha256("rs256:" + case_id)``, else the smallest
  over all supported starts. Run i resets with ``environment_seed_for("selection", replica=0, ordinal=2**33 + 2**20 + i)``.
  A run with no supported start stops the build for a ruling.

A shard is ``shards/<name>/``: ``catalog.json`` (the ``standard-combat-v1`` recipe catalog), ``cases.json`` (a
``spire-learn-neural-cases-v1`` manifest), ``annotations.json`` (public per-entry metadata: act, floor, kind, encounter)
and ``records/<sha256>.record``. A shard holds at most 256 entries and 64 MiB of records; a record over 8 MiB cannot be
loaded by the Gym and is excluded with a counted reason. ``manifest.json`` (schema ``spire-learn-run-cases-v1``) names a
role (``train`` or ``rs-eval``), the source chunk summary SHAs, every shard's file SHAs and its record SHAs, counts by
kind, act and split, and exclusions by reason.

Privacy: record bytes are Gym inputs only. They are copied between files and carried on ``NeuralCase.record``, never
parsed, logged or written into JSON; only their SHA-256 names them. Chunk ``seed`` and ``run_seeds`` (Ruling Z) are
read for validation and never copied. Errors name chunks, runs, cases and SHAs, never record content.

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
from spire_learn.neural.cases import NeuralCase, environment_seed_for, load_neural_cases
from spire_learn.neural.gym_contracts import GYM_V1_2_8_CONTRACT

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
RS_PANEL, RS_PARTITION, RS_PANEL_SIZE = "selection-256", "selection", 256
R3_SEED = 2026120101
RS_ORDINAL_BASE = 2**33 + 2**20
RS_PREFERRED_KINDS = frozenset({"boss", "elite"})
# RS-256 is recorded with the repaired policy (s2-round8-emerald/train summary) and S1 (its training summary).
REPAIRED_POLICY_SHA256 = "a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc"
S1_TRAINING_SUMMARY_SHA256 = "2140e04d32967c831b066d964835d52186faf300b78100f8864f876ecfe10c1c"
# Records and recipes exist only on Gym v1.2.8; a recipe replays only on the build that recorded it.
RECIPE_GYM_REVISIONS = tuple(GYM_V1_2_8_CONTRACT.runtime_revisions)

# The Gym's caps (docs/standard-run-api.md, "Reachable recipes"; the catalog bound).
MAX_SHARD_ENTRIES = run_recipes.MAX_CATALOG_ENTRIES
MAX_SHARD_RECORD_BYTES = 64 * 2**20
MAX_RECORD_BYTES = 8 * 2**20

FIGHT_KINDS = ("hallway", "elite", "boss", "event", "other")
THINNED = "act1_hallway_unselected"
OVER_CAP = "record_over_cap"
NOT_CHOSEN = "not_chosen"
EXCLUSION_REASONS = (run_recipes.UNSUPPORTED_BOUNDARY, run_recipes.INCOMPATIBLE_REPLAY, run_recipes.CENSORED,
                     THINNED, OVER_CAP)

_START_KEYS = frozenset({"case_id", "entry_id", "run_id", "record_sha256", "steps", "act", "floor", "boss", "kind",
                         "encounter", "partition", "start_class"})
_SHARD_NAME = re.compile(r"(shard-[0-9]{6}|rs-[0-9]{3})")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_RULES = {
    "selection": "supported starts; Act 1 hallway kept iff sha256('s3-hallway:' + case_id)[0] < 64",
    "validation": "run to validation iff sha256('s3-val:' + record_sha256)[0] < 13",
    "shard_identity": "global index 10000*c + j, j < 4096",
    "reset_seed": "environment_seed_for('train', replica=201, ordinal=c*2**20 + j*256 + local)",
}
_RS_RULES = {
    "selection": "per run: supported boss or elite start with the smallest sha256('rs256:' + case_id), "
                 "else the smallest over all supported starts",
    "reset_seed": "environment_seed_for('selection', replica=0, ordinal=2**33 + 2**20 + i), i = run index",
}


class RunCasesError(ValueError):
    """A source chunk, manifest or shard that may not be used (a refusal, never silently repaired)."""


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


def _selection(starts: Iterable[Mapping]) -> tuple[list[dict], Counter]:
    """The selected starts (copies, input order) and the excluded ones counted by reason."""
    chosen, excluded = [], Counter()
    for start in starts:
        if start["start_class"] != run_recipes.SUPPORTED:
            excluded[start["start_class"]] += 1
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


def _load_json(path: Path, what: str):
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
                          parse_constant=_reject_constant)
    except (OSError, UnicodeError, ValueError) as error:
        raise RunCasesError(f"cannot read {what} {path}: {type(error).__name__}") from None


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


@dataclass(frozen=True)
class _Chunk:
    path: Path
    summary_sha256: str
    provenance: dict
    run_ids: tuple[str, ...]
    records: dict  # run_id -> record SHA-256
    record_sizes: dict  # run_id -> bytes
    starts: tuple[dict, ...]

    def identity(self) -> dict:
        """What every chunk of one build must share: the Gym, the character and both players."""
        provenance = self.provenance
        noncombat = provenance.get("noncombat_player")
        return {
            "gym_revision": provenance.get("gym_revision"), "character": provenance.get("character"),
            "ascension": provenance.get("ascension"), "combat_player": provenance.get("combat_player"),
            "checkpoint_sha256": (provenance.get("checkpoint") or {}).get("sha256"),
            "student_training_summary_sha256": (provenance.get("student") or {}).get("training_summary_sha256"),
            "noncombat_player": noncombat.get("kind") if isinstance(noncombat, Mapping) else noncombat,
            "policy_sample": noncombat.get("sample") if isinstance(noncombat, Mapping) else None,
            "policy_summary_sha256": (provenance.get("stage2") or {}).get("policy_summary_sha256"),
        }

    def source(self) -> dict:
        learner = self.provenance.get("learner") or {}
        return {"chunk": str(self.path), "summary_sha256": self.summary_sha256,
                "panel_identity": (self.provenance.get("panel") or {}).get("identity"),
                "runs": list(self.provenance["runs"]),
                "learner": {"revision": learner.get("revision"), "dirty": learner.get("dirty")}}


def _check_start(row: object, chunk: Path, records: Mapping, partition: str) -> dict:
    if not isinstance(row, dict) or set(row) != _START_KEYS:
        raise RunCasesError(f"{chunk}: a fight_starts row has missing or unknown fields")
    case_id = row["case_id"]
    match = run_recipes.CASE_ID.fullmatch(case_id) if isinstance(case_id, str) else None
    if match is None or match[1] != row["run_id"] or row["run_id"] not in records:
        raise RunCasesError(f"{chunk}: fight start {case_id!r} does not name one of the chunk's runs")
    if row["entry_id"] != run_recipes.recipe_entry_id(case_id):
        raise RunCasesError(f"{chunk}: {case_id} has a foreign entry id")
    if row["record_sha256"] != records[row["run_id"]]:
        raise RunCasesError(f"{chunk}: {case_id} does not name its run's record")
    if row["partition"] != partition:
        raise RunCasesError(f"{chunk}: {case_id} is not from partition {partition}")
    if row["start_class"] not in run_recipes.START_CLASSES:
        raise RunCasesError(f"{chunk}: {case_id} has an unknown start class")
    if row["kind"] not in FIGHT_KINDS:
        raise RunCasesError(f"{chunk}: {case_id} has an unknown fight kind")
    if type(row["steps"]) is not int or row["steps"] < 0 or type(row["act"]) is not int or row["act"] < 0:
        raise RunCasesError(f"{chunk}: {case_id} needs integer steps and act")
    if row["floor"] is not None and type(row["floor"]) is not int:
        raise RunCasesError(f"{chunk}: {case_id} has a non-integer floor")
    if type(row["boss"]) is not bool or not (row["encounter"] is None or isinstance(row["encounter"], str)):
        raise RunCasesError(f"{chunk}: {case_id} has a malformed boss flag or encounter")
    return row


def _read_chunk(path: Path, *, panel: str, partition: str, seed: int) -> _Chunk:
    """One successful recording chunk of ``panel``, every record bound to its fight starts by SHA-256."""
    path = Path(path).resolve()
    summary_path = path / "summary.json"
    if not summary_path.is_file():
        raise RunCasesError(f"{path}: no summary.json (a faulted or unfinished chunk is never a recipe source)")
    if (path / "records.partial").exists():
        raise RunCasesError(f"{path}: records.partial is present (an unfinished chunk)")
    summary = _load_json(summary_path, "chunk summary")
    if not isinstance(summary, dict) or summary.get("schema") != CHUNK_SCHEMA:
        raise RunCasesError(f"{path}: summary.json is not a {CHUNK_SCHEMA} summary")
    provenance, aggregates = summary.get("provenance"), summary.get("aggregates")
    if not isinstance(provenance, dict) or not isinstance(aggregates, dict):
        raise RunCasesError(f"{path}: summary.json lacks provenance or aggregates")
    block = provenance.get("panel")
    if not isinstance(block, dict) or block.get("name") != panel or provenance.get("partition") != partition:
        raise RunCasesError(f"{path}: not a {panel} chunk (partition {partition})")
    if provenance.get("smoke") is not False:
        raise RunCasesError(f"{path}: a smoke chunk is never a recipe source")
    if provenance.get("record_replay") is not True:
        raise RunCasesError(f"{path}: not a recording chunk (record_replay is not true)")
    # The research seed is compared, never copied or printed.
    if provenance.get("seed") != seed:
        raise RunCasesError(f"{path}: the chunk's research seed is not the pinned one for {panel}")
    if provenance.get("gym_revision") not in RECIPE_GYM_REVISIONS:
        raise RunCasesError(f"{path}: recorded on Gym {provenance.get('gym_revision')!r}, not v1.2.8")
    runs = provenance.get("runs")
    if (not isinstance(runs, list) or len(runs) != 2 or any(type(value) is not int for value in runs)
            or runs[0] < 0 or runs[1] < 1):
        raise RunCasesError(f"{path}: provenance.runs must be [first, count]")
    first, count = runs
    if aggregates.get("runs") != count:
        raise RunCasesError(f"{path}: the summary counts {aggregates.get('runs')!r} runs, not {count}")
    run_ids = tuple(f"run-{index:03d}" for index in range(first, first + count))
    records = provenance.get("records")
    if not isinstance(records, dict) or set(records) != set(run_ids):
        raise RunCasesError(f"{path}: provenance.records does not name exactly the chunk's runs")
    record_dir = path / "records"
    present = {child.name for child in record_dir.iterdir()} if record_dir.is_dir() else set()
    if present != {f"{run_id}.record" for run_id in run_ids}:
        raise RunCasesError(f"{path}: records/ does not hold exactly one record per run")
    sizes = {}
    for run_id in run_ids:
        record_path = record_dir / f"{run_id}.record"
        if not isinstance(records[run_id], str) or _file_sha256(record_path) != records[run_id]:
            raise RunCasesError(f"{path}: {run_id}'s record does not match its SHA-256 in the summary")
        sizes[run_id] = record_path.stat().st_size
    starts_path = path / "fight_starts.jsonl"
    try:
        lines = starts_path.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
                for line in lines]
    except (OSError, UnicodeError, ValueError) as error:
        raise RunCasesError(f"{path}: cannot read fight_starts.jsonl: {type(error).__name__}") from None
    starts = tuple(_check_start(row, path, records, partition) for row in rows)
    if len({row["case_id"] for row in starts}) != len(starts):
        raise RunCasesError(f"{path}: duplicate fight start case ids")
    classes = Counter(row["start_class"] for row in starts)
    declared = aggregates.get("start_classes")
    if (not isinstance(declared, dict)
            or any(declared.get(name, 0) != classes.get(name, 0) for name in run_recipes.START_CLASSES)):
        raise RunCasesError(f"{path}: fight_starts.jsonl does not match the summary's start classes")
    return _Chunk(path, _file_sha256(summary_path), provenance, run_ids, dict(records), sizes, starts)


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
    identity = read[0].identity()
    for chunk in read[1:]:
        differs = sorted(key for key, value in chunk.identity().items() if identity[key] != value)
        if differs:
            raise RunCasesError(f"{chunk.path} differs from {read[0].path} in {', '.join(differs)}")
    if identity["character"] not in ("ironclad", "silent", "defect", "watcher") or type(identity["ascension"]) is not int:
        raise RunCasesError("chunks must record a Standard character and ascension")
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
        return _run_index(self.start["run_id"]), _fight_number(self.start["case_id"])


def _pack(fights: Sequence[_Fight]) -> list[list[_Fight]]:
    """Consecutive shards of at most 256 entries and 64 MiB of distinct records; nothing is dropped."""
    shards, current, held, total = [], [], set(), 0
    for fight in fights:
        digest = fight.start["record_sha256"]
        extra = 0 if digest in held else fight.record_size
        if current and (len(current) == MAX_SHARD_ENTRIES or total + extra > MAX_SHARD_RECORD_BYTES):
            shards.append(current)
            current, held, total, extra = [], set(), 0, fight.record_size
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
        os.rename(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def build_train_shards(chunks: Sequence[Path], *, cycle: int, out: Path, builder: Mapping | None = None) -> dict:
    """Cycle ``cycle``'s training shards from successful ``stage2-train`` recording chunks of ``COLLECT_ROUND(cycle)``.

    ``builder`` (optional) is recorded as is, for the build's own learner revision and dirty state."""
    round_index = collect_round(cycle)
    read = _read_chunks(chunks, panel=TRAIN_PANEL, partition=TRAIN_PARTITION, seed=S2_TRAIN_SEED)
    for chunk in read:
        block = chunk.provenance["panel"]
        if block.get("round") != round_index or block.get("replica") != TRAIN_REPLICA \
                or block.get("partition") != TRAIN_PARTITION:
            raise RunCasesError(f"{chunk.path}: not stage2-train round {round_index} (COLLECT_ROUND({cycle})), "
                                f"replica {TRAIN_REPLICA}")
    identity = read[0].identity()
    # COLLECT_RUNS: the cycle-start (stage-2) run policy with the cycle's current student; the hashes are recorded.
    if identity["noncombat_player"] != "stage2" or identity["combat_player"] != "student":
        raise RunCasesError("training chunks must be played by a stage-2 run policy with a student combat player")
    excluded = Counter(dict.fromkeys(EXCLUSION_REASONS, 0))
    selected = []
    for fight in _fights(read, lambda chunk: chunk.starts):
        chosen, dropped = _selection([fight.start])
        excluded.update(dropped)
        if not chosen:
            continue
        if fight.record_size > MAX_RECORD_BYTES:
            excluded[OVER_CAP] += 1
            continue
        selected.append(fight)
    split_of = lambda fight: validation_split(fight.start["record_sha256"])  # noqa: E731
    selected.sort(key=lambda fight: fight.key)
    packed = ([("train", shard) for shard in _pack([fight for fight in selected if split_of(fight) == "train"])]
              + [("validation", shard) for shard in _pack([fight for fight in selected
                                                            if split_of(fight) == "validation"])])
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
        return {
            "schema": SCHEMA, "role": TRAIN_ROLE, "cycle": cycle, "round": round_index, "identity": identity,
            "sources": [chunk.source() for chunk in read], "rules": _RULES,
            "caps": {"entries": MAX_SHARD_ENTRIES, "shard_record_bytes": MAX_SHARD_RECORD_BYTES,
                     "record_bytes": MAX_RECORD_BYTES},
            "counts": {"starts": sum(len(chunk.starts) for chunk in read),
                       "runs": {"train": run_splits.get("train", 0), "validation": run_splits.get("validation", 0)},
                       "fights": _counts(selected, split_of),
                       "shards": dict(sorted(Counter(split for split, _ in packed).items())),
                       "record_bytes": sum(shard["record_bytes"] for shard in shards)},
            "exclusions": dict(excluded), "shards": shards, "builder": None if builder is None else dict(builder),
        }

    return _publish(out, build)


def build_rs_panel(chunks: Sequence[Path], *, out: Path, builder: Mapping | None = None) -> dict:
    """RS-256 from the recorded ``selection-256`` chunks (the repaired policy, S1, ``R3_SEED``): one fight per run."""
    read = _read_chunks(chunks, panel=RS_PANEL, partition=RS_PARTITION, seed=R3_SEED)
    identity = read[0].identity()
    if identity["noncombat_player"] != "stage2" or identity["policy_summary_sha256"] != REPAIRED_POLICY_SHA256:
        raise RunCasesError("RS-256 chunks must be played by the repaired policy (summary a0710439...)")
    if identity["combat_player"] != "student" or identity["student_training_summary_sha256"] != S1_TRAINING_SUMMARY_SHA256:
        raise RunCasesError("RS-256 chunks must be played by S1 (training summary 2140e04d...)")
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


# --- loading ---------------------------------------------------------------------------------------------------

def read_manifest(manifest: Path, *, role: str) -> dict:
    """The manifest of ``role`` (``train`` or ``rs-eval``); any other role, schema or shard list is refused."""
    if role not in ROLE_SPLITS:
        raise RunCasesError(f"role must be {TRAIN_ROLE!r} or {RS_ROLE!r}")
    data = _load_json(Path(manifest), "run-cases manifest")
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise RunCasesError(f"{manifest} is not a {SCHEMA} manifest")
    if data.get("role") != role:
        raise RunCasesError(f"{manifest} has role {data.get('role')!r}, not {role!r}")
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
    if role == TRAIN_ROLE:
        cycle = _cycle(data.get("cycle"))
        if data.get("round") != collect_round(cycle):
            raise RunCasesError(f"{manifest}: round is not COLLECT_ROUND({cycle})")
    return data


def _verify_shard_files(directory: Path, shard: dict) -> None:
    for name, key in (("catalog.json", "catalog_sha256"), ("cases.json", "cases_sha256"),
                      ("annotations.json", "annotations_sha256")):
        path = directory / name
        if not path.is_file() or _file_sha256(path) != shard.get(key):
            raise RunCasesError(f"{directory}: {name} does not match the manifest's SHA-256")
    digests = shard.get("records")
    if (not isinstance(digests, list) or not digests or len(set(digests)) != len(digests)
            or any(not isinstance(digest, str) or not _SHA256.fullmatch(digest) for digest in digests)):
        raise RunCasesError(f"{directory}: the manifest's record list is malformed")
    record_dir = directory / "records"
    present = {child.name for child in record_dir.iterdir()} if record_dir.is_dir() else set()
    if present != {f"{digest}.record" for digest in digests}:
        raise RunCasesError(f"{directory}: records/ does not hold exactly the manifest's records")
    total = 0
    for digest in digests:
        path = record_dir / f"{digest}.record"
        size = path.stat().st_size
        if size > MAX_RECORD_BYTES or _file_sha256(path) != digest:
            raise RunCasesError(f"{directory}: record {digest} is substituted or over the 8 MiB cap")
        total += size
    if total != shard.get("record_bytes") or total > MAX_SHARD_RECORD_BYTES:
        raise RunCasesError(f"{directory}: the records' size does not match the manifest or exceeds 64 MiB")


def load_shard(manifest: Path, shard: str, *, role: str) -> list[NeuralCase]:
    """One shard's cases, each carrying its run record, after every SHA and the pinned identity are verified.

    Refuses a role mismatch (the labeller loads ``train``, the recipe evaluator ``rs-eval``), an unknown shard, a
    substituted, missing or extra record, and any edited catalog, cases or annotations file."""
    manifest = Path(manifest).resolve()
    data = read_manifest(manifest, role=role)
    matches = [block for block in data["shards"] if block["name"] == shard]
    if not isinstance(shard, str) or len(matches) != 1:
        raise RunCasesError(f"{manifest} has no shard {shard!r}")
    (block,) = matches
    directory = manifest.parent / "shards" / shard
    _verify_shard_files(directory, block)
    try:
        loaded = load_neural_cases(directory / "cases.json")
    except ValueError as error:
        raise RunCasesError(f"{directory}: cases.json is not a valid neural case manifest: {error}") from None
    split = ROLE_SPLITS[role]
    if loaded.split != split:
        raise RunCasesError(f"{directory}: cases are split {loaded.split!r}, not {split!r} for role {role!r}")
    cases = loaded.cases
    if len(cases) != block.get("entries") or len(cases) > MAX_SHARD_ENTRIES:
        raise RunCasesError(f"{directory}: the case count does not match the manifest")
    catalog = _load_json(directory / "catalog.json", "shard catalog")
    try:
        expected = run_recipes.recipe_catalog([{"id": case.entry_id, "recipe": dict(case.entry["recipe"])}
                                               if case.entry is not None and "recipe" in case.entry else {}
                                               for case in cases])
    except (KeyError, TypeError, ValueError):
        raise RunCasesError(f"{directory}: cases are not recipe cases") from None
    if catalog != expected:
        raise RunCasesError(f"{directory}: catalog.json does not hold exactly the cases' recipe entries")
    annotations = _load_json(directory / "annotations.json", "shard annotations")
    if not isinstance(annotations, dict) or list(annotations) != [case.entry_id for case in cases]:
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
    elif (block.get("split") != RS_PARTITION or type(block.get("index")) is not int
          or shard != f"rs-{block['index']:03d}"):
        raise RunCasesError(f"{directory}: not an RS-256 shard")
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
            if type(panel_index) is not int or not 0 <= panel_index < RS_PANEL_SIZE:
                raise RunCasesError(f"{directory}: an RS-256 annotation has no panel index")
            expected_case = (f"rs256/{source}", f"rs256:{source}:{block['index']}.{local}",
                             rs_reset_seed(panel_index), "rs256")
        if ((case.case_id, case.lineage_id, case.environment_seed, case.cohort) != expected_case
                or case.entry_id != entry_id
                or (case.character, case.ascension) != (identity.get("character"), identity.get("ascension"))):
            raise RunCasesError(f"{directory}: case {local} does not carry its pinned identity and reset seed")
    records = {digest: (directory / "records" / f"{digest}.record").read_bytes() for digest in block["records"]}
    try:
        return [replace(case, record=records[case.entry["recipe"]["record_sha256"]]) for case in cases]
    except ValueError:
        # The record changed between verification and reading.
        raise RunCasesError(f"{directory}: a record no longer matches its SHA-256") from None


__all__ = [
    "RunCasesError",
    "build_rs_panel",
    "build_train_shards",
    "collect_round",
    "hallway_selected",
    "load_shard",
    "read_manifest",
    "rs_choice",
    "rs_reset_seed",
    "select_fights",
    "shard_index",
    "train_reset_seed",
    "validation_split",
]
