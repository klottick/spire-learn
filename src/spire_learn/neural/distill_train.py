"""Supervised distillation of search-teacher labels into a combat student.

The trainer reads the labelled decision shards of ``distill_data`` (chunk directories written by
``scripts/neural/distill_label_entry.py``) and fits a three-value-head student of the identity's model
family (``model_families``: the FF student, or the entity transformer of ``transformer``):

* **Policy:** cross-entropy to ``softmax(v / tau)`` over the legal actions, on ``policy_ok`` rows.
* **Value:** three MSE terms with weight 1/3 each, on ``value_ok`` rows: the outcome head
  (``PolicyOutput.values``; +1 win, -1 death, 0 escape) and the two ``aux_values`` heads (HP kept,
  realised v2).

Each term is a mean over its selected rows and 0 when none is selected. Rows are selected by
index before any arithmetic, so a NaN label of a masked-out row never enters an expression.
Adam runs at a fixed learning rate with ``max_grad_norm`` 1.0 for every student.

**Loader.** Labels are copied into RAM once per shard (a few hundred bytes per decision).
Observations stay in the memory-mapped ``.npy`` files and batches are collated straight from
their CSR arrays into the trimmed ``EncodedBatch`` that ``encode_frames(..., trim_padding=True)``
builds for the expanded frames; label files are never read while collating. Batch order comes
from a dedicated seeded RNG domain: every pass permutes the training shards, takes them in
windows of ``SHUFFLE_WINDOW_SHARDS`` and permutes the rows within each window. At most
``OPEN_SHARD_LIMIT`` shards are mapped at a time (least recently used are unmapped), which bounds
the resident observation pages to about two windows (~1.2 GB at the real ~38 MB per shard), far
under the 8 GiB budget.

**Validation** runs every ``eval_every`` steps and at the last step on the ``validation`` shard
series: regret ``max v - v(student argmax)`` over searched decisions that are not all-way ties,
strict (argmax equals the teacher's choice) and tie-aware (argmax has the maximal value)
top-1 agreement, and every loss term. The result is the checkpoint with the lowest regret;
candidates within one run-level SE (delta 11) of it go to the lowest value loss (delta 12).
Only that checkpoint and the final one are kept.

**Dataset.** The trainer takes a dataset manifest (``build_dataset_manifest``, stdlib only): each
chunk directory with the sha256 of its ``chunk-manifest.json``. At start-up every chunk-manifest
hash is checked and ``verify_dataset`` runs ``ShardReader.verify`` on every shard (structure and
file hashes: one read of the data); any mismatch refuses the run. The manifest's own sha256 is
run metadata. Verification records a ``ShardPin`` per shard (its manifest sha256 and each hashed file's
identity, ``file_identity``) and the trainer's later reads are bound to them: each label column is
hashed as it is copied into RAM, each open or LRU reopen maps a file only from a descriptor whose
identity is the verified one, and after the fit ``reverify_pins`` rehashes every shard before any
summary is returned. Any difference fails the job; the dataset is never copied.

**Revision policy.** By default every chunk and shard must record exactly the live observation
schema: schema ID, fingerprint, descriptor digest and Gym revision. A config's
``accepted_gym_revisions`` (drop-in releases of one rules epoch) relaxes only the revision: each
chunk's ``gym_revision`` must be listed, the live schema's own revision among them, while the other
three fields still match exactly. The summary records rows by revision and split.

**RNG layout.** A distillation checkpoint keeps the four standard training-state RNG domains
(``policy``, ``minibatch``, ``curriculum``, ``controller``) but uses them differently from PPO:
``policy`` seeds the model initialisation (no action is ever sampled), ``minibatch`` is the
batch-order generator, and ``curriculum``/``controller`` are unused seeded ``random.Random``
states, recorded only so the training-state contract stays explicit. All four derive from the
one student ``seed`` (``domain_seed``). There is no resume path yet: checkpoints validate for
``purpose="resume"``, but nothing restores the batch order or optimizer from them.

**Warm start.** ``train_student(..., init=WarmStart(...))`` copies a verified student's named tensors into the
freshly built student (``load_state_dict(strict=True)``: the same tensor names and shapes, or a ``RuntimeError``
before step 1). The optimizer is fresh and the batch order is the config seed's. Every checkpoint of a warm-started
run names its parent, ``{"sha256": <checkpoint digest>, "purpose": "warm_start"}``, and the summary records the
initial student (``init_student``). The caller verifies the source; ``WarmStart`` only carries what it read.

**Publication.** ``checkpoint.save_checkpoint`` verifies the format, identity, payloads and experimental trim of what
it writes, not its loadability, so a run publishes native checkpoints in a receipt-only epoch (gym-1.2.9); every
public load of them is still refused until they are admitted. The summary's ``run_metadata.config_file_sha256`` is
the SHA-256 of the config file's parsed bytes (``DistillConfig.source_sha256``; None for a config built in code).

Importing this module imports neither numpy nor torch; the dataset manifest, discovery and the
checkpoint choice are pure Python.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any

from spire_learn.contracts import ContractError
from spire_learn.neural.config import (
    DISTILL_DATASET_SCHEMA, DISTILL_HASH_KEY, DISTILL_OBJECTIVE_ID, DistillConfig, distill_config_hash,
    distill_hash_payload, model_config_hash_payload,
)

BATCH_ROWS = 512
EVAL_EVERY = 1000
MAX_GRAD_NORM = 1.0
ADAM_EPS = 1e-8  # torch's Adam default, fixed for every student
VALUE_HEAD_WEIGHT = 1.0 / 3.0
VALUE_HEADS = ("outcome", "hp_kept", "realised_v2")
SHUFFLE_WINDOW_SHARDS = 16
OPEN_SHARD_LIMIT = 2 * SHUFFLE_WINDOW_SHARDS
RSS_BUDGET_BYTES = 8 * 1024 ** 3
RNG_DOMAINS = ("policy", "minibatch", "curriculum", "controller")
_SEED_DOMAIN = "spire-learn-distill-v1"
CHUNK_SCHEMA = "spire-learn-distill-label-chunk-v1"
CHUNK_MANIFEST = "chunk-manifest.json"
SERIES = ("train", "validation")
# Outcome head targets by distill_data.OUTCOMES name ("none" never has value labels); the stored
# codes are looked up in distill_data at use, never copied here.
OUTCOME_TARGETS = {"win": 1.0, "death": -1.0, "escaped": 0.0}


class DistillError(ContractError):
    """The dataset, its labels or a training invariant is malformed."""


@dataclass(frozen=True)
class WarmStart:
    """A verified initial student for ``train_student``: its named tensors and the digests they were read under.

    ``checkpoint_sha256`` and ``training_summary_sha256`` are the source checkpoint's and training summary's
    digests; ``path`` is the source as given. The trainer copies the tensors and records the rest."""

    tensors: Mapping[str, Any]
    checkpoint_sha256: str
    training_summary_sha256: str
    path: str


def domain_seed(seed: int, domain: str) -> int:
    """A 63-bit seed for one RNG domain of a student seed (domains never share a stream)."""
    if domain not in RNG_DOMAINS:
        raise ValueError(f"unknown RNG domain {domain!r}")
    digest = hashlib.sha256(f"{_SEED_DOMAIN}:{domain}:{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


# --- dataset discovery (stdlib) -------------------------------------------------------------

@dataclass(frozen=True)
class ShardRef:
    series: str
    index: int
    path: Path
    rows: int
    manifest_sha256: str
    gym_revision: str | None = None  # the chunk's recorded observation.gym_revision


@dataclass(frozen=True)
class Dataset:
    chunks: tuple[Path, ...]
    chunk_manifest_sha256: Mapping[str, str]
    train: tuple[ShardRef, ...]  # every training shard, in index order
    validation: tuple[ShardRef, ...]
    manifest_sha256: str | None = None  # the dataset manifest file's own sha256

    def train_prefix(self, fraction: float) -> tuple[ShardRef, ...]:
        """``data_fraction`` of the training shards: a prefix in index order."""
        if type(fraction) not in (int, float) or not 0 < fraction <= 1:
            raise ValueError("data_fraction must be in (0, 1]")
        count = round(fraction * len(self.train))
        if count < 1:
            raise DistillError("data_fraction selects no training shard")
        return self.train[:count]

    def identity(self) -> dict[str, object]:
        """Run metadata: chunk manifests and the shard lists (never part of an identity hash)."""
        return {
            "chunks": [str(path) for path in self.chunks],
            "chunk_manifest_sha256": dict(self.chunk_manifest_sha256),
            "dataset_manifest_sha256": self.manifest_sha256,
            "dataset_sha256": _canonical_sha256(sorted(self.chunk_manifest_sha256.values())),
            "train_shards": [ref.index for ref in self.train],
            "validation_shards": [ref.index for ref in self.validation],
            "train_rows": sum(ref.rows for ref in self.train),
            "validation_rows": sum(ref.rows for ref in self.validation),
            "rows_by_gym_revision": rows_by_gym_revision(self.train, self.validation),
        }


def rows_by_gym_revision(train: Sequence[ShardRef], validation: Sequence[ShardRef] = ()) -> list[dict[str, object]]:
    """``[{gym_revision, train, validation}]`` row counts, one entry per recorded revision, sorted."""
    counts: dict[str | None, dict[str, int]] = {}
    for series, refs in (("train", train), ("validation", validation)):
        for ref in refs:
            counts.setdefault(ref.gym_revision, {"train": 0, "validation": 0})[series] += ref.rows
    order = sorted(counts, key=lambda revision: (revision is not None, revision or ""))
    return [{"gym_revision": revision, **counts[revision]} for revision in order]


# --- observation revision policy (stdlib) ----------------------------------------------------

_OBSERVATION_FIELDS = ("schema_id", "schema_fingerprint", "descriptor_digest", "gym_revision")


def _policy(accepted_gym_revisions: tuple[str, ...] | None) -> frozenset[str] | None:
    """The accepted revisions as a set, or None for exact matching; a malformed policy is refused."""
    if accepted_gym_revisions is None:
        return None
    if (not isinstance(accepted_gym_revisions, tuple) or not accepted_gym_revisions
            or not all(isinstance(item, str) and item for item in accepted_gym_revisions)
            or len(set(accepted_gym_revisions)) != len(accepted_gym_revisions)):
        raise DistillError("accepted_gym_revisions must be a non-empty tuple of distinct revisions")
    return frozenset(accepted_gym_revisions)


def observation_matches(observation: object, schema, accepted_gym_revisions: tuple[str, ...] | None = None) -> bool:
    """Whether a chunk's or shard's recorded observation identity is accepted for the live ``schema``.

    Without a policy it must equal the schema's identity exactly (the established rule). With
    ``accepted_gym_revisions`` the schema ID, fingerprint and descriptor digest still match exactly
    and the recorded ``gym_revision`` must be listed. The live schema's own revision must be listed
    (``DistillError`` otherwise): a policy never excludes the build it runs on.
    """
    expected = {name: getattr(schema, name) for name in _OBSERVATION_FIELDS}
    accepted = _policy(accepted_gym_revisions)
    if accepted is None:
        return observation == expected
    if expected["gym_revision"] not in accepted:
        raise DistillError(f"the live Gym revision {expected['gym_revision']} is not in accepted_gym_revisions")
    return (isinstance(observation, dict) and set(observation) == set(expected)
            and all(observation[name] == expected[name] for name in _OBSERVATION_FIELDS if name != "gym_revision")
            and observation["gym_revision"] in accepted)


def _without_revision(observation: object) -> object:
    if isinstance(observation, dict):
        return {name: value for name, value in observation.items() if name != "gym_revision"}
    return observation


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --- verified-file pins (stdlib) -------------------------------------------------------------

IDENTITY_FIELDS = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")


class FileChangedError(OSError):
    """A file's identity changed while it was read, or differs from the identity it was verified under."""


def file_identity(status: os.stat_result) -> tuple[int, ...]:
    """``(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)``: a replaced file (new inode) or a write in place
    (new mtime and ctime; a user cannot set ctime back) changes it."""
    return tuple(int(getattr(status, name)) for name in IDENTITY_FIELDS)


def sha256_unchanged(handle) -> tuple[str, tuple[int, ...]]:
    """The sha256 of an open binary file's bytes and its identity, unchanged from before the first read to after
    the last (``FileChangedError`` otherwise)."""
    before = file_identity(os.fstat(handle.fileno()))
    handle.seek(0)
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        digest.update(block)
    if file_identity(os.fstat(handle.fileno())) != before:
        raise FileChangedError(f"{getattr(handle, 'name', 'a file')} changed while it was hashed")
    return digest.hexdigest(), before


@dataclass(frozen=True)
class ShardPin:
    """What ``verify_dataset`` verified of one shard: its manifest's sha256 and the identity of every file it hashed.

    A pinned reader parses only manifest bytes with that sha256 and maps only files with those identities, and
    ``reverify_pins`` rehashes them after the fit."""

    manifest_sha256: str
    files: Mapping[str, tuple[int, ...]]


def reverify_pins(pins: Mapping[ShardRef, ShardPin]) -> int:
    """Every pinned shard rehashed after a fit (stdlib only); returns its rows.

    The manifest bytes must still have the pinned sha256 and list exactly the pinned files, and every file must
    still have its pinned identity and its manifest sha256. Any difference, a file swapped and restored included,
    raises ``DistillError``.
    """
    rows = 0
    for ref, pin in pins.items():
        try:
            data = (ref.path / "manifest.json").read_bytes()
            if hashlib.sha256(data).hexdigest() != pin.manifest_sha256:
                raise DistillError("its manifest differs from the verified one")
            files = json.loads(data)["files"]
            if not isinstance(files, dict) or set(files) != set(pin.files):
                raise DistillError("its manifest lists other files than were verified")
            for name in sorted(files):
                with (ref.path / f"{name}.npy").open("rb") as handle:
                    digest, identity = sha256_unchanged(handle)
                if identity != tuple(pin.files[name]):
                    raise DistillError(f"file {name} is not the verified file (its identity changed)")
                if digest != files[name]["sha256"]:
                    raise DistillError(f"file {name} fails its sha256")
        except DistillError as error:
            raise DistillError(f"{ref.path} changed after verification: {error}") from None
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise DistillError(f"{ref.path} changed after verification: {type(error).__name__}: {error}") from None
        rows += ref.rows
    return rows


def build_dataset_manifest(chunk_dirs: Sequence[Path | str], *, relative_to: Path | str | None = None) -> dict:
    """The dataset manifest of finished chunks: each path and its chunk-manifest sha256 (stdlib only).

    Paths are written relative to ``relative_to`` (normally the manifest's own directory) when given,
    so the manifest stays valid where the repository is mounted elsewhere.
    """
    chunks = []
    seen = set()
    for chunk in chunk_dirs:
        chunk = Path(chunk).resolve()
        if chunk in seen:
            raise DistillError(f"{chunk} is listed twice")
        seen.add(chunk)
        manifest = chunk / CHUNK_MANIFEST
        if not manifest.is_file():
            raise DistillError(f"{chunk} is not a finished label chunk")
        path = chunk if relative_to is None else Path(_relative(chunk, Path(relative_to).resolve()))
        chunks.append({"path": str(path), "chunk_manifest_sha256": _file_sha256(manifest)})
    if not chunks:
        raise DistillError("a dataset needs at least one chunk")
    return {"schema": DISTILL_DATASET_SCHEMA, "chunks": chunks}


def _relative(path: Path, base: Path) -> str:
    return os.path.relpath(path, base)


def load_dataset_manifest(path: Path | str) -> tuple[tuple[Path, ...], str]:
    """Chunk dirs of a dataset manifest (relative to it) and the manifest's sha256.

    Every chunk's ``chunk-manifest.json`` must still have its recorded sha256.
    """
    chunks, _, digest = _read_dataset_manifest(path)
    return chunks, digest


def _read_dataset_manifest(path: Path | str) -> tuple[tuple[Path, ...], dict[str, str], str]:
    """``load_dataset_manifest``, also returning each chunk's recorded chunk-manifest sha256 by chunk path."""
    path = Path(path)
    try:
        raw = path.read_bytes()
        document = json.loads(raw)
    except (OSError, ValueError) as error:
        raise DistillError(f"unreadable dataset manifest: {error}") from None
    entries = document.get("chunks") if isinstance(document, dict) else None
    if (not isinstance(document, dict) or set(document) != {"schema", "chunks"}
            or document["schema"] != DISTILL_DATASET_SCHEMA or not isinstance(entries, list) or not entries
            or not all(isinstance(item, dict) and set(item) == {"path", "chunk_manifest_sha256"}
                       and isinstance(item["path"], str) and item["path"]
                       and isinstance(item["chunk_manifest_sha256"], str) for item in entries)):
        raise DistillError(f"a dataset manifest is {{schema: {DISTILL_DATASET_SCHEMA}, "
                           "chunks: [{path, chunk_manifest_sha256}]}")
    chunks, recorded = [], {}
    for item in entries:
        chunk = Path(item["path"])
        chunk = (chunk if chunk.is_absolute() else path.parent / chunk).resolve()
        try:
            actual = _file_sha256(chunk / CHUNK_MANIFEST)
        except OSError as error:
            raise DistillError(f"{chunk} has no readable chunk manifest: {error}") from None
        if actual != item["chunk_manifest_sha256"]:
            raise DistillError(f"{chunk} chunk manifest differs from the dataset manifest")
        chunks.append(chunk)
        recorded[str(chunk)] = item["chunk_manifest_sha256"]
    if len(set(chunks)) != len(chunks):
        raise DistillError("the dataset manifest lists a chunk twice")
    return tuple(chunks), recorded, hashlib.sha256(raw).hexdigest()


def open_dataset(path: Path | str, *, accepted_gym_revisions: tuple[str, ...] | None = None,
                 expected_epoch: str | None = None) -> Dataset:
    """Load a dataset manifest, check its chunk hashes and discover the shards (stdlib only).

    ``expected_epoch``: see ``discover_dataset``."""
    chunks, recorded, digest = _read_dataset_manifest(path)
    # The chunk manifests discovery parses must be the bytes the dataset manifest names (one read each, hashed there).
    dataset = discover_dataset(chunks, accepted_gym_revisions=accepted_gym_revisions, expected_epoch=expected_epoch,
                               expected_chunk_sha256=recorded)
    return Dataset(dataset.chunks, dataset.chunk_manifest_sha256, dataset.train, dataset.validation,
                   manifest_sha256=digest)


def _require_chunk_epoch(chunk: Path, manifest: Mapping, expected_epoch: str) -> None:
    """A label chunk's rules epoch, from the chunk-manifest snapshot that admits it: its ``provenance.rules_epoch``
    and the epoch of its ``observation.gym_revision`` must both be ``expected_epoch`` (``EpochMismatchError`` names
    both epochs)."""
    from spire_learn.neural.gym_contracts import epoch_of_revision, require_epoch

    provenance, observation = manifest.get("provenance"), manifest.get("observation")
    recorded = provenance.get("rules_epoch") if isinstance(provenance, dict) else None
    revision = observation.get("gym_revision") if isinstance(observation, dict) else None
    try:
        revision_epoch = epoch_of_revision(revision)
    except ValueError:
        revision_epoch = None
    require_epoch(recorded, expected_epoch, what=f"label chunk {chunk}")
    require_epoch(revision_epoch, expected_epoch, what=f"label chunk {chunk} (its observation's Gym revision)")


def discover_dataset(chunks: Sequence[Path], *, accepted_gym_revisions: tuple[str, ...] | None = None,
                     expected_epoch: str | None = None,
                     expected_chunk_sha256: Mapping[str, str] | None = None) -> Dataset:
    """Finished chunks' train and validation shards, sorted by shard index (stdlib only).

    Each chunk must hold its ``chunk-manifest.json`` (written last by the labeller); every shard
    directory must match it, and each shard manifest must have the recorded sha256 and rows.
    File hashes are the labeller's ``verify_chunk``; this does not re-hash the arrays.

    Every chunk records the same observation schema. With ``accepted_gym_revisions`` the chunks
    may differ in ``gym_revision`` only, and each recorded revision must be listed; the live
    schema is checked later (``observation_matches``).

    With ``expected_epoch`` (the trainer's: its config's rules epoch) each chunk is admitted only from that epoch,
    checked first, before the observation and revision-policy checks. Without it no epoch is checked: only the
    read-only ``distill_tau_entry`` omits it (``distill_export``'s critic scale checks the epoch itself).

    Each ``chunk-manifest.json`` is read once: its sha256 (``chunk_manifest_sha256``) is of the bytes parsed. With
    ``expected_chunk_sha256`` (``open_dataset``: the dataset manifest's digests by chunk path) those bytes must hash to
    the chunk's expected digest, so the receipt names exactly the chunk manifests the run opened.
    """
    accepted = _policy(accepted_gym_revisions)
    shards: dict[str, dict[int, ShardRef]] = {series: {} for series in SERIES}
    manifests: dict[str, str] = {}
    observation = None
    for chunk in chunks:
        chunk = Path(chunk)
        path = chunk / CHUNK_MANIFEST
        try:
            raw = path.read_bytes()
            manifest = json.loads(raw)
        except (OSError, ValueError) as error:
            raise DistillError(f"{chunk} is not a finished label chunk: {error}") from None
        digest = hashlib.sha256(raw).hexdigest()
        if expected_chunk_sha256 is not None and expected_chunk_sha256.get(str(chunk)) != digest:
            raise DistillError(f"{chunk} chunk manifest differs from the dataset manifest")
        if not isinstance(manifest, dict) or manifest.get("schema") != CHUNK_SCHEMA:
            raise DistillError(f"{chunk} is not a distillation label chunk")
        if expected_epoch is not None:
            _require_chunk_epoch(chunk, manifest, expected_epoch)
        recorded = manifest.get("observation")
        if accepted is None:
            if observation is None:
                observation = recorded
            elif recorded != observation:
                raise DistillError("chunks record different observation schemas")
        else:
            if (not isinstance(recorded, dict) or set(recorded) != set(_OBSERVATION_FIELDS)
                    or not all(isinstance(recorded[name], str) for name in _OBSERVATION_FIELDS)):
                raise DistillError(f"{chunk} records no complete observation schema")
            if observation is None:
                observation = recorded
            elif _without_revision(recorded) != _without_revision(observation):
                raise DistillError("chunks record different observation schemas")
            if recorded["gym_revision"] not in accepted:
                raise DistillError(f"{chunk} gym_revision {recorded['gym_revision']} is not an accepted Gym revision")
        revision = recorded.get("gym_revision") if isinstance(recorded, dict) else None
        revision = revision if isinstance(revision, str) else None
        manifests[str(chunk)] = digest
        for series in SERIES:
            listed = manifest["shards"][series]
            on_disk = {item.name for item in (chunk / series).iterdir()} if (chunk / series).is_dir() else set()
            if set(listed) != on_disk:
                raise DistillError(f"{chunk}/{series} does not hold exactly the chunk's shards")
            for name, entry in listed.items():
                prefix, _, digits = name.partition("-")
                if prefix != "shard" or not digits.isdigit():
                    raise DistillError(f"unexpected shard directory {name}")
                index = int(digits)
                shard_path = chunk / series / name
                if _file_sha256(shard_path / "manifest.json") != entry["manifest_sha256"]:
                    raise DistillError(f"{shard_path} manifest differs from its chunk manifest")
                rows = json.loads((shard_path / "manifest.json").read_text())["rows"]
                if rows != entry["rows"]:
                    raise DistillError(f"{shard_path} rows differ from its chunk manifest")
                if index in shards[series]:
                    raise DistillError(f"shard {index} appears in two chunks")
                shards[series][index] = ShardRef(series, index, shard_path, rows, entry["manifest_sha256"],
                                                 revision)
    if not shards["train"]:
        raise DistillError("the dataset has no training shard")
    return Dataset(
        chunks=tuple(Path(chunk) for chunk in chunks),
        chunk_manifest_sha256=manifests,
        train=tuple(shards["train"][index] for index in sorted(shards["train"])),
        validation=tuple(shards["validation"][index] for index in sorted(shards["validation"])),
    )


# --- checkpoint choice (delta 12; pure) -----------------------------------------------------

def run_level_se(differences: Sequence[float], run_hashes: Sequence[int]) -> tuple[float, float]:
    """``(d_bar, SE)`` of per-row differences grouped by run (delta 11); SE is 0 below 2 runs."""
    if len(differences) != len(run_hashes):
        raise ValueError("one run hash per difference")
    total = len(differences)
    if total == 0:
        return 0.0, 0.0
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for difference, run in zip(differences, run_hashes):
        run = int(run)
        sums[run] = sums.get(run, 0.0) + float(difference)
        counts[run] = counts.get(run, 0) + 1
    d_bar = sum(sums.values()) / total
    groups = len(sums)
    if groups < 2:
        return d_bar, 0.0
    spread = sum((sums[run] - counts[run] * d_bar) ** 2 for run in sums)
    return d_bar, math.sqrt(groups / (groups - 1) * spread) / total


@dataclass(frozen=True)
class EvalRecord:
    """One validation pass, as the checkpoint choice needs it."""

    step: int
    regret: float
    value_loss: float
    regret_rows: Sequence[float]  # per regret row, the same validation rows for every record
    run_hashes: Sequence[int]


def choose_checkpoint(records: Sequence[EvalRecord]) -> tuple[EvalRecord, list[int]]:
    """Lowest regret; candidates within one run-level SE of it go to the lowest value loss.

    Returns the chosen record and the steps tied with the best (ties on equal keys go to the
    earlier step).
    """
    if not records:
        raise ValueError("no validation record to choose from")
    best = min(records, key=lambda item: (item.regret, item.step))
    tied = []
    for record in records:
        if len(record.regret_rows) != len(best.regret_rows) or list(record.run_hashes) != list(best.run_hashes):
            raise ValueError("validation records cover different rows")
        differences = [float(a) - float(b) for a, b in zip(record.regret_rows, best.regret_rows)]
        d_bar, se = run_level_se(differences, best.run_hashes)
        if d_bar <= se:
            tied.append(record)
    chosen = min(tied, key=lambda item: (item.value_loss, item.step))
    return chosen, [record.step for record in tied]


# --- labels and shards (numpy) --------------------------------------------------------------

def _np():
    import numpy
    return numpy


@functools.lru_cache(maxsize=None)
def label_codes() -> tuple[int, dict[int, float]]:
    """The stored ``searched`` root code and the outcome-target of each stored outcome code.

    Both come from ``distill_data.ROOT_KINDS``/``OUTCOMES``; codes without a target (``none``) are
    absent, so a value row carrying one is refused.
    """
    from spire_learn.neural.distill_data import OUTCOMES, ROOT_KINDS

    if set(OUTCOME_TARGETS) != set(OUTCOMES) - {"none"}:
        raise DistillError("the outcome targets do not cover distill_data.OUTCOMES")
    return ROOT_KINDS.index("searched"), {OUTCOMES.index(name): value for name, value in OUTCOME_TARGETS.items()}


def open_shard(ref: ShardRef, schema, accepted_gym_revisions: tuple[str, ...] | None = None, *,
               manifest_sha256: str | None = None, pin: ShardPin | None = None):
    """A ``ShardReader`` for ``ref`` whose observation identity is accepted for ``schema``.

    Without a policy this is ``ShardReader(path, schema)`` (exact identity). With one, the shard's
    identity passes ``observation_matches`` and its revision is the one its chunk recorded;
    ``ShardError`` otherwise. ``manifest_sha256`` makes the reader parse only manifest bytes with that
    sha256; a ``pin`` binds the manifest and every mapped file to what ``verify_dataset`` verified.
    """
    from spire_learn.neural.distill_data import ShardError, ShardReader

    if pin is not None:
        manifest_sha256 = pin.manifest_sha256
    bound = {"manifest_sha256": manifest_sha256, "pins": None if pin is None else pin.files}
    if accepted_gym_revisions is None:
        return ShardReader(ref.path, schema, **bound)
    reader = ShardReader(ref.path, **bound)
    recorded = reader.manifest.get("observation")
    if (not observation_matches(recorded, schema, accepted_gym_revisions)
            or recorded["gym_revision"] != ref.gym_revision):
        reader.close()
        raise ShardError("shard observation schema is not accepted for the given CombatSchema")
    reader.schema = schema
    return reader


def verify_dataset(dataset: "Dataset", schema, *, series: Sequence[str] = SERIES,
                   accepted_gym_revisions: tuple[str, ...] | None = None,
                   pins: dict[ShardRef, ShardPin] | None = None) -> int:
    """``ShardReader.verify`` on every shard (structure and every file hash); returns the rows checked.

    Refuses (``DistillError``) on any mismatch, including a shard manifest that differs from the one
    its chunk recorded, or a shard observation schema the revision policy does not accept. The manifest
    parsed is the one hashed. Given ``pins``, each verified shard's ``ShardPin`` is stored in it under its
    ref, for ``train_student`` to bind its reads to.
    """
    from spire_learn.neural.distill_data import ShardError

    rows = 0
    for ref in (ref for name in series for ref in getattr(dataset, name)):
        if _file_sha256(ref.path / "manifest.json") != ref.manifest_sha256:
            raise DistillError(f"{ref.path} manifest differs from its chunk manifest")
        try:
            with open_shard(ref, schema, accepted_gym_revisions, manifest_sha256=ref.manifest_sha256) as reader:
                reader.verify(schema)
                if reader.rows != ref.rows:
                    raise DistillError(f"{ref.path} has {reader.rows} rows, its chunk records {ref.rows}")
                if pins is not None:
                    pins[ref] = ShardPin(ref.manifest_sha256, dict(reader.verified_identities))
        except ShardError as error:
            raise DistillError(f"{ref.path} fails verification: {error}") from None
        rows += ref.rows
    return rows


@dataclass
class ShardLabels:
    """The label columns a trainer needs, copied into RAM (never a model input)."""

    rows: int
    legal_offsets: Any
    values: Any
    choice: Any
    root: Any
    outcome: Any
    hp_kept: Any
    realised_v2: Any
    value_ok: Any
    policy_ok: Any
    run_hash: Any

    @classmethod
    def read(cls, reader) -> "ShardLabels":
        """Copies every label column from the exact bytes read, each checked against its manifest sha256."""
        np = _np()
        a = lambda name: reader.read_verified(f"labels.{name}")  # noqa: E731 - a hashed in-memory copy
        labels = cls(rows=reader.rows, legal_offsets=a("legal_offsets").astype(np.int64), values=a("values"),
                     choice=a("choice"), root=a("root"), outcome=a("outcome"), hp_kept=a("hp_kept"),
                     realised_v2=a("realised_v2"), value_ok=a("value_ok").astype(bool),
                     policy_ok=a("policy_ok").astype(bool), run_hash=a("run_hash"))
        labels._check()
        return labels

    def _check(self) -> None:
        np = _np()
        searched, targets = label_codes()
        value_rows = self.value_ok
        outcomes = self.outcome[value_rows].astype(np.int64)
        if not np.all(np.isin(outcomes, np.asarray(sorted(targets), dtype=np.int64))):
            raise DistillError("a value_ok row has no fight outcome (code none, negative or unknown)")
        if not (np.all(np.isfinite(self.hp_kept[value_rows])) and np.all(np.isfinite(self.realised_v2[value_rows]))):
            raise DistillError("a value_ok row has a non-finite value target")
        counts = np.diff(self.legal_offsets)
        row_of = np.repeat(np.arange(self.rows), counts)
        nonfinite = np.bincount(row_of[~np.isfinite(self.values)], minlength=self.rows) > 0
        policy = self.policy_ok
        if np.any(policy & ((self.root != searched) | (counts < 1) | nonfinite)):
            raise DistillError("a policy_ok row needs a searched root with finite values")

    def row_values(self, row: int):
        return self.values[self.legal_offsets[row]:self.legal_offsets[row + 1]]

    def regret_row(self, row: int) -> bool:
        """Searched and not an all-way tie (the rows regret and agreement are measured on)."""
        if self.root[row] != label_codes()[0]:
            return False
        values = self.row_values(row)
        return len(values) > 0 and bool(values.max() != values.min())


class ShardSet:
    """Labels of every shard in RAM; observation files mapped lazily, at most ``open_limit`` shards.

    Every shard's observation identity is checked against ``schema`` under ``accepted_gym_revisions``
    (``open_shard``; exact when None). With ``pins`` (``verify_dataset``'s, one per ref) every open,
    the first and each LRU reopen, parses only the verified manifest bytes and maps only files with
    their verified identities (``ShardError`` otherwise); labels are always hashed as they are copied.
    """

    def __init__(self, refs: Sequence[ShardRef], schema, *, open_limit: int = OPEN_SHARD_LIMIT,
                 accepted_gym_revisions: tuple[str, ...] | None = None,
                 pins: Mapping[ShardRef, ShardPin] | None = None):
        if open_limit < 1:
            raise ValueError("open_limit must be positive")
        self.refs = tuple(refs)
        self.schema = schema
        self.accepted_gym_revisions = accepted_gym_revisions
        if pins is not None and (missing := [str(ref.path) for ref in self.refs if ref not in pins]):
            raise DistillError(f"shards without a verification pin: {missing}")
        self.pins = None if pins is None else tuple(pins[ref] for ref in self.refs)
        self._open_limit = open_limit
        self._readers: OrderedDict[int, Any] = OrderedDict()
        self.labels: list[ShardLabels] = []
        for position, ref in enumerate(self.refs):
            with self._open(position) as reader:
                if reader.rows != ref.rows:
                    raise DistillError(f"{ref.path} has {reader.rows} rows, its chunk records {ref.rows}")
                self.labels.append(ShardLabels.read(reader) if reader.rows else None)
        self.row_counts = tuple(ref.rows for ref in self.refs)
        self.peak_open = 0

    def _open(self, position: int):
        return open_shard(self.refs[position], self.schema, self.accepted_gym_revisions,
                          pin=None if self.pins is None else self.pins[position])

    def reader(self, position: int):
        reader = self._readers.pop(position, None)
        if reader is None:
            reader = self._open(position)
            while len(self._readers) >= self._open_limit:
                _, oldest = self._readers.popitem(last=False)
                oldest.close()
        self._readers[position] = reader
        self.peak_open = max(self.peak_open, len(self._readers))
        return reader

    @property
    def open_shards(self) -> int:
        return len(self._readers)

    def close(self) -> None:
        while self._readers:
            _, reader = self._readers.popitem(last=False)
            reader.close()

    def __enter__(self) -> "ShardSet":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


# --- batch order (dedicated RNG domain) -----------------------------------------------------

class BatchOrder:
    """Seeded batches of ``(shard position, row)`` over passes of shard windows.

    The same seed and the same row counts always give the same batches. The CPU torch generator
    of the ``minibatch`` domain draws every permutation.
    """

    def __init__(self, row_counts: Sequence[int], *, seed: int, batch_rows: int,
                 window: int = SHUFFLE_WINDOW_SHARDS):
        import torch

        if sum(row_counts) < 1:
            raise DistillError("no training rows")
        if batch_rows < 1 or window < 1:
            raise ValueError("batch_rows and window must be positive")
        self._counts = tuple(int(count) for count in row_counts)
        self._batch_rows = batch_rows
        self._window = window
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(domain_seed(seed, "minibatch"))
        self._buffer = _np().zeros((0, 2), dtype=_np().int64)
        self.passes = 0

    def _next_pass(self):
        import torch

        np = _np()
        order = torch.randperm(len(self._counts), generator=self.generator).tolist()
        pieces = []
        for start in range(0, len(order), self._window):
            window = order[start:start + self._window]
            items = np.concatenate([
                np.stack((np.full(self._counts[shard], shard, dtype=np.int64),
                          np.arange(self._counts[shard], dtype=np.int64)), axis=1)
                for shard in window])
            permutation = torch.randperm(len(items), generator=self.generator).numpy()
            pieces.append(items[permutation])
        self.passes += 1
        return np.concatenate(pieces)

    def next_batch(self):
        np = _np()
        while len(self._buffer) < self._batch_rows:
            self._buffer = np.concatenate((self._buffer, self._next_pass()))
        batch, self._buffer = self._buffer[:self._batch_rows], self._buffer[self._batch_rows:]
        return batch


# --- collation (observation files only) -----------------------------------------------------

def _layout(schema):
    from spire_learn.neural.distill_data import _layout as layout
    return layout(schema)


def _csr_index(offsets, rows):
    """Flat indices of the CSR entries of ``rows`` (in order) and their per-row lengths."""
    np = _np()
    low = np.asarray(offsets[rows], dtype=np.int64)
    high = np.asarray(offsets[rows + 1], dtype=np.int64)
    lengths = high - low
    total = int(lengths.sum())
    starts = np.repeat(low - (np.cumsum(lengths) - lengths), lengths)
    return starts + np.arange(total, dtype=np.int64), lengths


def collate_observations(shards: ShardSet, items, *, device: str = "cpu"):
    """The trimmed ``EncodedBatch`` of ``items`` (``(shard position, row)`` pairs), from observation files.

    It equals ``encode_frames([expand_decision(...) for each item], schema, device=...,
    trim_padding=True)`` tensor for tensor; no label file is read.
    """
    import torch

    from spire_learn.neural.features import EncodedBatch

    np = _np()
    schema = shards.schema
    view = schema.view
    row_groups, single_groups = _layout(schema)
    items = np.asarray(items, dtype=np.int64).reshape(-1, 2)
    batch = len(items)
    if batch < 1:
        raise ValueError("a batch needs at least one item")
    sparse: dict[str, list[tuple[Any, Any, Any, Any]]] = {spec.key: [] for spec in row_groups}
    dense_names = ["action_mask"]
    dense_names += [f"{spec.key}.{kind}" for spec in single_groups for kind in ("values", "known")]
    dense_names += [f"{spec.key}.known_full" for spec in row_groups if spec.key in view.optional_known_empty_groups]
    dense: dict[str, Any] = {}
    for position in np.unique(items[:, 0]):
        selected = np.flatnonzero(items[:, 0] == position)
        rows = items[selected, 1]
        order = np.argsort(rows, kind="stable")
        selected, rows = selected[order], rows[order]
        reader = shards.reader(int(position))
        if rows.min() < 0 or rows.max() >= reader.rows:
            raise IndexError("batch row outside its shard")
        for spec in row_groups:
            key = spec.key
            flat, lengths = _csr_index(reader.array(f"{key}.offsets"), rows)
            sparse[key].append((np.repeat(selected, lengths), np.asarray(reader.array(f"{key}.rows")[flat]),
                                reader.array(f"{key}.values")[flat], reader.array(f"{key}.known")[flat]))
        for name in dense_names:
            source = reader.array(name)
            if name not in dense:
                dense[name] = np.empty((batch, *source.shape[1:]), dtype=source.dtype)
            dense[name][selected] = source[rows]

    values_out: dict[str, Any] = {}
    known_out: dict[str, Any] = {}
    occupied_out: dict[str, Any] = {}
    coverage_out: dict[str, Any] = {}
    row_padding: list[tuple[str, int]] = []
    known_padding: dict[str, Any] = {}
    dense_rows = view.dense_rows
    singles = {spec.key for spec in single_groups}
    by_key = {spec.key: spec for spec in row_groups}
    for group, spec in schema.tensors.items():
        if not spec.columns:
            continue
        columns = len(spec.columns)
        if group in singles:
            values = torch.from_numpy(dense[f"{group}.values"].reshape(batch, 1, columns)).to(torch.int64)
            known = torch.from_numpy(dense[f"{group}.known"].reshape(batch, 1, columns)).to(torch.bool)
            values_out[group], known_out[group] = values, known
            coverage_out[group] = known[:, 0, :].to(torch.float32)
            continue
        assert group in by_key
        capacity = spec.shape[0]
        pieces = sparse[group]
        batch_index = np.concatenate([piece[0] for piece in pieces])
        row_index = np.concatenate([piece[1] for piece in pieces]).astype(np.int64)
        extent = int(row_index.max()) + 1 if row_index.size else 0
        rows = max(1, extent)
        required = group in view.required_known_empty_groups
        optional = group in view.optional_known_empty_groups
        fill = 0 if required or optional else spec.padding
        values = np.full((batch, rows, columns), fill, dtype=np.dtype(spec.dtype))
        if required:
            known = np.ones((batch, rows, columns), dtype=np.int8)
        elif optional:
            known = np.array(dense[f"{group}.known_full"][:, :rows], dtype=np.int8, copy=True)
        else:
            known = np.zeros((batch, rows, columns), dtype=np.int8)
        occupied = np.zeros((batch, rows), dtype=np.int8)
        if row_index.size:
            values[batch_index, row_index] = np.concatenate([piece[2] for piece in pieces])
            known[batch_index, row_index] = np.concatenate([piece[3] for piece in pieces])
            occupied[batch_index, row_index] = 1
        stop = rows if rows < capacity else None
        if stop is not None:
            row_padding.append((group, capacity - rows))
        values_t = torch.from_numpy(values).to(torch.int64)
        known_t = torch.from_numpy(known).to(torch.bool)
        values_out[group], known_out[group] = values_t, known_t
        occupied_out[group] = torch.from_numpy(occupied).to(torch.bool)
        # Known coverage exactly as encode_frames computes it for the trimmed rows.
        dense_count = dense_rows.get(group, capacity)
        coverage_known = known_t
        if stop is not None and optional:
            tail = torch.from_numpy(np.ascontiguousarray(dense[f"{group}.known_full"][:, rows:capacity])).to(torch.bool)
            known_padding[group] = tail
            coverage_known = torch.cat((known_t, tail), dim=1)
        elif stop is not None and (dense_count == capacity or required):
            coverage_known = torch.nn.functional.pad(known_t, (0, 0, 0, capacity - rows), value=required)
        if dense_count == capacity:
            coverage_out[group] = coverage_known.to(torch.float32).mean(dim=1)
        else:
            coverage_out[group] = coverage_known.to(torch.float32).sum(dim=1).div_(dense_count)
    action_mask = torch.from_numpy(dense["action_mask"]).to(torch.bool)

    def move(mapping: Mapping[str, Any]) -> dict[str, Any]:
        return {key: tensor.to(device=device) for key, tensor in mapping.items()}

    return EncodedBatch(
        schema_fingerprint=schema.schema_fingerprint,
        values=move(values_out), known=move(known_out), occupied=move(occupied_out),
        action_mask=action_mask.to(device=device), known_coverage=move(coverage_out),
        _row_padding=tuple(row_padding), _known_padding=move(known_padding),
    )


# --- targets (labels in RAM) ----------------------------------------------------------------

@dataclass
class BatchTargets:
    """Index-selected targets; every tensor holds only selected rows, so none holds a NaN."""

    policy_index: Any  # int64 (P,) batch positions with policy_ok
    policy_target: Any  # float32 (P, W) softmax(v / tau) over the legal actions, 0 elsewhere
    value_index: Any  # int64 (V,) batch positions with value_ok
    value_target: Any  # float32 (V, 3): outcome, hp_kept, realised_v2
    regret_index: Any  # int64 (R,) searched rows that are not all-way ties
    regret_values: Any  # float64 (R, W) teacher values, -inf on illegal actions
    regret_choice: Any  # int64 (R,) teacher choice
    regret_run_hash: Any  # uint64 (R,)

    @property
    def policy_rows(self) -> int:
        return int(self.policy_index.numel())

    @property
    def value_rows(self) -> int:
        return int(self.value_index.numel())


def batch_targets(shards: ShardSet, items, action_mask, *, tau: float, device: str = "cpu") -> BatchTargets:
    """Targets of ``items`` from the in-RAM labels; ``action_mask`` is the batch's public mask."""
    import torch

    np = _np()
    _searched, outcome_targets = label_codes()
    items = np.asarray(items, dtype=np.int64).reshape(-1, 2)
    mask = action_mask.detach().cpu().numpy().astype(bool)
    width = mask.shape[1]
    policy, value, regret = [], [], []
    value_rows, regret_rows, regret_choice, regret_runs = [], [], [], []
    policy_values = []
    for position, (shard, row) in enumerate(items.tolist()):
        labels = shards.labels[shard]
        if labels is None:
            raise IndexError("batch row in an empty shard")
        legal = np.flatnonzero(mask[position])
        row_values = labels.row_values(row)
        if len(row_values) != len(legal):
            raise DistillError("labels.values do not match the batch action mask")
        if labels.policy_ok[row]:
            policy.append(position)
            policy_values.append((legal, row_values))
        if labels.value_ok[row]:
            value.append(position)
            value_rows.append((outcome_targets[int(labels.outcome[row])], float(labels.hp_kept[row]),
                               float(labels.realised_v2[row])))
        if labels.regret_row(row):
            regret.append(position)
            dense = np.full(width, -np.inf)
            dense[legal] = row_values
            regret_rows.append(dense)
            regret_choice.append(int(labels.choice[row]))
            regret_runs.append(int(labels.run_hash[row]))
    target = np.zeros((len(policy), width), dtype=np.float64)
    for index, (legal, row_values) in enumerate(policy_values):
        scaled = np.asarray(row_values, dtype=np.float64) / tau
        weights = np.exp(scaled - scaled.max())
        target[index, legal] = weights / weights.sum()
    as_index = lambda rows: torch.tensor(rows, dtype=torch.int64, device=device)  # noqa: E731
    return BatchTargets(
        policy_index=as_index(policy),
        policy_target=torch.from_numpy(target).to(device=device, dtype=torch.float32),
        value_index=as_index(value),
        value_target=torch.tensor(value_rows, dtype=torch.float32, device=device).reshape(-1, 3),
        regret_index=as_index(regret),
        regret_values=(np.stack(regret_rows) if regret_rows else np.zeros((0, width))),
        regret_choice=np.asarray(regret_choice, dtype=np.int64),
        regret_run_hash=np.asarray(regret_runs, dtype=np.uint64),
    )


# --- loss -----------------------------------------------------------------------------------

@dataclass
class LossTerms:
    """Sums of each term over the selected rows, divided by the given row counts."""

    total: Any
    policy: Any
    values: tuple[Any, Any, Any]
    policy_rows: int
    value_rows: int


def loss_terms(output, action_mask, targets: BatchTargets, *, policy_count: int | None = None,
               value_count: int | None = None) -> LossTerms:
    """Masked distillation loss. Rows are selected by index first, so masked labels never enter.

    ``policy_count``/``value_count`` default to this batch's selected rows (a mean per term). A
    microbatch passes the full batch's counts, so the accumulated gradient equals one full batch.
    """
    import torch

    if output.aux_values is None:
        raise ContractError("distillation needs a value_heads = 3 student")
    policy_count = targets.policy_rows if policy_count is None else policy_count
    value_count = targets.value_rows if value_count is None else value_count
    zero = output.logits.new_zeros(())
    policy = zero
    if targets.policy_rows:
        logits = output.logits.index_select(0, targets.policy_index)
        mask = action_mask.index_select(0, targets.policy_index)
        log_probs = torch.log_softmax(logits.masked_fill(~mask, -torch.inf), dim=-1)
        # Illegal entries are replaced, never multiplied: 0 * -inf cannot appear.
        safe = torch.where(mask, log_probs, torch.zeros_like(log_probs))
        policy = -(targets.policy_target * safe).sum() / policy_count
    heads = [zero, zero, zero]
    if targets.value_rows:
        predicted = torch.cat((output.values.unsqueeze(-1), output.aux_values), dim=-1)
        predicted = predicted.index_select(0, targets.value_index)
        squared = (predicted - targets.value_target).square()
        heads = [squared[:, head].sum() / value_count for head in range(3)]
    total = policy + VALUE_HEAD_WEIGHT * (heads[0] + heads[1] + heads[2])
    if not total.requires_grad and output.logits.requires_grad:
        # Nothing selected: anchor the graph so backward gives exact zero gradients.
        total = total + 0.0 * (output.logits.sum() + output.values.sum() + output.aux_values.sum())
    return LossTerms(total, policy, tuple(heads), policy_count, value_count)


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize()


def train_step(policy, optimizer, shards: ShardSet, items, *, tau: float, microbatch_rows: int,
               device: str = "cpu", clock: Callable[[], float] = time.perf_counter) -> dict[str, float]:
    """One optimizer step over ``items``, accumulating microbatches to the full-batch gradient.

    ``load_seconds`` is collation plus targets (CPU); ``model_seconds`` is forward, backward,
    clipping and the optimizer step, synchronised on CUDA so it is the device step time.
    """
    import torch

    np = _np()
    items = np.asarray(items, dtype=np.int64).reshape(-1, 2)
    # The full batch's selected-row counts come from the in-RAM labels, before any collation, so
    # each microbatch is collated (and its activations freed) one at a time.
    policy_count = sum(int(shards.labels[shard].policy_ok[row]) for shard, row in items.tolist())
    value_count = sum(int(shards.labels[shard].value_ok[row]) for shard, row in items.tolist())
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    sums = {"policy_loss": 0.0, **{f"{name}_loss": 0.0 for name in VALUE_HEADS}}
    load_seconds = model_seconds = 0.0
    for start in range(0, len(items), microbatch_rows):
        chunk = items[start:start + microbatch_rows]
        began = clock()
        batch = collate_observations(shards, chunk, device=device)
        targets = batch_targets(shards, chunk, batch.action_mask, tau=tau, device=device)
        _sync(device)
        loaded = clock()
        load_seconds += loaded - began
        output = policy(batch)
        terms = loss_terms(output, batch.action_mask, targets, policy_count=max(policy_count, 1),
                           value_count=max(value_count, 1))
        terms.total.backward()
        sums["policy_loss"] += float(terms.policy.detach())
        for name, head in zip(VALUE_HEADS, terms.values):
            sums[f"{name}_loss"] += float(head.detach())
        model_seconds += clock() - loaded
    began = clock()
    parameters = [parameter for parameter in policy.parameters() if parameter.grad is not None]
    grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM)) if parameters else 0.0
    if not math.isfinite(grad_norm):
        raise DistillError("non-finite gradient norm")
    optimizer.step()
    _sync(device)
    model_seconds += clock() - began
    value_loss = VALUE_HEAD_WEIGHT * sum(sums[f"{name}_loss"] for name in VALUE_HEADS)
    return {**sums, "value_loss": value_loss, "loss": sums["policy_loss"] + value_loss,
            "grad_norm": grad_norm, "policy_rows": policy_count, "value_rows": value_count,
            "rows": len(items), "load_seconds": load_seconds, "model_seconds": model_seconds}


# --- validation -----------------------------------------------------------------------------

@dataclass
class ValidationResult:
    metrics: dict[str, float | int]
    regret_rows: list[float]
    run_hashes: list[int]
    load_seconds: float = 0.0  # collation and targets
    model_seconds: float = 0.0  # forward passes and metrics (synchronised on CUDA)


def evaluate(policy, shards: ShardSet, *, tau: float, batch_rows: int, device: str = "cpu",
             clock: Callable[[], float] = time.perf_counter) -> ValidationResult:
    """Every validation row in shard order: regret, strict/tie-aware agreement and each loss term."""
    import torch

    np = _np()
    sums = {"policy": 0.0, "outcome": 0.0, "hp_kept": 0.0, "realised_v2": 0.0}
    policy_rows = value_rows = 0
    regrets: list[float] = []
    runs: list[int] = []
    strict = tie_aware = 0
    load_seconds = model_seconds = 0.0
    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            for position, count in enumerate(shards.row_counts):
                for start in range(0, count, batch_rows):
                    rows = np.arange(start, min(count, start + batch_rows), dtype=np.int64)
                    items = np.stack((np.full(len(rows), position, dtype=np.int64), rows), axis=1)
                    began = clock()
                    batch = collate_observations(shards, items, device=device)
                    targets = batch_targets(shards, items, batch.action_mask, tau=tau, device=device)
                    _sync(device)
                    loaded = clock()
                    load_seconds += loaded - began
                    output = policy(batch)
                    terms = loss_terms(output, batch.action_mask, targets, policy_count=1, value_count=1)
                    sums["policy"] += float(terms.policy)
                    for name, head in zip(VALUE_HEADS, terms.values):
                        sums[name] += float(head)
                    policy_rows += targets.policy_rows
                    value_rows += targets.value_rows
                    if targets.regret_index.numel():
                        logits = output.logits.index_select(0, targets.regret_index)
                        mask = batch.action_mask.index_select(0, targets.regret_index)
                        choice = logits.masked_fill(~mask, -torch.inf).argmax(dim=-1).cpu().numpy()
                        values = targets.regret_values
                        best = values.max(axis=1)
                        chosen = values[np.arange(len(choice)), choice]
                        regrets.extend((best - chosen).tolist())
                        runs.extend(int(run) for run in targets.regret_run_hash)
                        strict += int(np.sum(choice == targets.regret_choice))
                        tie_aware += int(np.sum(chosen == best))
                    model_seconds += clock() - loaded
            shards.close()
    finally:
        policy.train(was_training)
    policy_loss = sums["policy"] / policy_rows if policy_rows else 0.0
    heads = {name: (sums[name] / value_rows if value_rows else 0.0) for name in VALUE_HEADS}
    value_loss = VALUE_HEAD_WEIGHT * sum(heads.values())
    regret_count = len(regrets)
    metrics = {
        "regret": sum(regrets) / regret_count if regret_count else 0.0,
        "strict_agreement": strict / regret_count if regret_count else 0.0,
        "tie_aware_agreement": tie_aware / regret_count if regret_count else 0.0,
        "policy_loss": policy_loss,
        **{f"{name}_mse": heads[name] for name in VALUE_HEADS},
        "value_loss": value_loss,
        "loss": policy_loss + value_loss,
        "regret_rows": regret_count, "policy_rows": policy_rows, "value_rows": value_rows,
        "rows": sum(shards.row_counts),
    }
    return ValidationResult(metrics, regrets, runs, load_seconds, model_seconds)


# --- the training run -----------------------------------------------------------------------

class _NoGate:
    waited_seconds = 0.0

    def wait(self, stage: str) -> None:
        return None

    def release(self) -> None:
        return None


def timing_summary(*, device: str, rows: int, train_wall: float, train_load: float, train_model: float,
                   eval_wall: float, eval_load: float, eval_model: float, wall: float,
                   gpu_wait_seconds: float) -> dict[str, object]:
    """The summary's timing record (pure).

    ``*_load_seconds`` is collation and targets on the CPU, ``*_model_seconds`` the model work,
    synchronised on CUDA; ``gpu_step_seconds`` is their device total (None off CUDA).
    ``train_eval_wall_seconds`` is the wall time of training and validation together, excluding
    GPU waits, checkpoint writes and start-up.
    """
    cuda = device.startswith("cuda")
    return {
        "train_wall_seconds": train_wall, "train_load_seconds": train_load, "train_model_seconds": train_model,
        "eval_wall_seconds": eval_wall, "eval_load_seconds": eval_load, "eval_model_seconds": eval_model,
        "train_eval_wall_seconds": train_wall + eval_wall,
        "gpu_step_seconds": train_model + eval_model if cuda else None,
        "gpu_wait_seconds": float(gpu_wait_seconds),
        "wall_seconds": wall,
        "rows_per_second": rows / train_wall if train_wall else 0.0,
        "model_rows_per_second": rows / train_model if train_model else 0.0,
    }


def _peak_rss_bytes() -> int:
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _rng_state(policy_generator, batch_order: BatchOrder, seed: int) -> dict[str, object]:
    # curriculum and controller are unused by distillation; their seeded states are recorded so the
    # four RNG domains of a training checkpoint stay explicit.
    return {
        "policy": {"torch": policy_generator.get_state()},
        "minibatch": {"torch": batch_order.generator.get_state()},
        "curriculum": {"python": random.Random(domain_seed(seed, "curriculum")).getstate()},
        "controller": {"python": random.Random(domain_seed(seed, "controller")).getstate()},
    }


def build_student(config: DistillConfig, schema, *, device: str):
    """The student of the identity's model family (FF: exactly ``build_policy``; or the transformer)."""
    from spire_learn.neural.model_families import build_family_policy

    identity = config.identity
    return build_family_policy(identity.model_id, schema, config.model, seed=domain_seed(config.seed, "policy"),
                               device=device, objective_id=DISTILL_OBJECTIVE_ID, model_id=identity.model_id,
                               features_id=identity.features_id)


def _save(path: Path, *, policy, optimizer, policy_generator, batch_order, config: DistillConfig,
          step: int, counters: Mapping[str, int], run_metadata: Mapping[str, object],
          parent_checkpoint: Mapping[str, object] | None = None) -> None:
    from spire_learn.neural.checkpoint import identity_payload, save_checkpoint

    if config.identity.objective_id != DISTILL_OBJECTIVE_ID:
        raise ContractError("a distillation checkpoint carries the distillation objective")
    save_checkpoint(
        path, policy=policy, optimizer=optimizer,
        rng_state=_rng_state(policy_generator, batch_order, config.seed),
        metadata={
            "identity": identity_payload(config.identity),
            "run_metadata": {**run_metadata, "step": step},
            "training_state": {
                "optimizer_step": step,
                "hyperparameter_id": config.identity.config_hashes[DISTILL_HASH_KEY],
                "rng_domains": list(RNG_DOMAINS),
                "counters": dict(counters),
                "update_id": f"step-{step}",
                "behavior_policy_version": step,
                "next_environment_seed_ordinal": 0,
                "next_decision_sequence": 0,
                "saved_inflight_record_count": 0,
            },
            "parent_checkpoint": None if parent_checkpoint is None else dict(parent_checkpoint),
        })


def _json_line(handle, event: Mapping[str, object]) -> None:
    handle.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    handle.flush()


def train_student(config: DistillConfig, schema, dataset: Dataset, output: Path, *, device: str = "cpu",
                  gate=None, log_every: int = 50, clock: Callable[[], float] = time.perf_counter,
                  provenance: Mapping[str, object] | None = None,
                  init: WarmStart | None = None,
                  pins: Mapping[ShardRef, ShardPin] | None = None) -> dict[str, object]:
    """Train one student; writes ``train_log.jsonl``, the kept checkpoints and returns the summary.

    ``output`` must be a fresh or empty directory. ``gate`` (``wait(stage)``/``release()``) is consulted before
    training and at every validation interval. ``init`` warm-starts the student from a verified one (see the
    module's "Warm start"). ``pins`` (``verify_dataset``'s) bind every shard read to the verified files and, after
    the fit, ``reverify_pins`` rehashes them before any summary is returned (see the module's "Dataset"). Faults
    raise; nothing is retried.
    """
    import torch

    if config.identity.config_hashes.get(DISTILL_HASH_KEY) != distill_config_hash(config.distill):
        raise ContractError("the identity's distill hash disagrees with the config")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise DistillError(f"{output} must be a fresh or empty directory")
    candidates = output / "candidates"
    candidates.mkdir()
    gate = gate or _NoGate()
    hyper = config.distill
    started = clock()
    train_refs = dataset.train_prefix(hyper.data_fraction)
    if not dataset.validation or not any(ref.rows for ref in dataset.validation):
        raise DistillError("the dataset has no validation rows")
    accepted = config.accepted_gym_revisions
    train_set = ShardSet(train_refs, schema, accepted_gym_revisions=accepted, pins=pins)
    validation_set = ShardSet(dataset.validation, schema, accepted_gym_revisions=accepted, pins=pins)
    run_metadata = {
        "operation": "distill-train",
        "config_sha256": config.config_sha256,
        "seed": config.seed,
        "eval_every": config.eval_every,
        "microbatch_rows": hyper.effective_microbatch_rows,
        "shuffle_window_shards": SHUFFLE_WINDOW_SHARDS,
        "environment_revision": config.environment_revision,
        "standard_view_fingerprint": config.standard_view_fingerprint,
        "device": device,
        "data_fraction": hyper.data_fraction,
        "train_shards": [ref.index for ref in train_refs],
        "dataset_sha256": dataset.identity()["dataset_sha256"],
        "dataset_manifest_sha256": dataset.manifest_sha256,
        "config_file_sha256": config.source_sha256,
    }
    if accepted is not None:  # absent without a policy, so default runs record exactly what they did
        run_metadata["accepted_gym_revisions"] = list(accepted)
    summary: dict[str, object] = {
        "schema": "spire-learn-distill-train-summary-v1",
        "identity": {"model_id": config.identity.model_id, "features_id": config.identity.features_id,
                     "action_id": config.identity.action_id, "objective_id": config.identity.objective_id,
                     "config_hashes": dict(config.identity.config_hashes)},
        "model": model_config_hash_payload(config.model),
        "distill": distill_hash_payload(hyper),
        "optimizer": {"name": "adam", "learning_rate": hyper.learning_rate, "eps": ADAM_EPS,
                      "max_grad_norm": MAX_GRAD_NORM},
        "run_metadata": run_metadata,
        "dataset": {**dataset.identity(), "train_prefix_rows": sum(ref.rows for ref in train_refs),
                    "train_prefix_rows_by_gym_revision": rows_by_gym_revision(train_refs)},
        "seeds": {domain: domain_seed(config.seed, domain) for domain in RNG_DOMAINS},
        "provenance": dict(provenance or {}),
        "init_student": None if init is None else {
            "path": init.path, "checkpoint_sha256": init.checkpoint_sha256,
            "training_summary_sha256": init.training_summary_sha256},
    }
    parent_checkpoint = None if init is None else {"sha256": init.checkpoint_sha256, "purpose": "warm_start"}
    log = (output / "train_log.jsonl").open("x", encoding="utf-8")
    # GPU wait events go to the log as they happen (earlier ones, e.g. before qualification, first).
    attach = getattr(gate, "set_journal", None)
    if attach is not None:
        attach(lambda event: _json_line(log, event))
    train_seconds = eval_seconds = 0.0
    train_load = train_model = eval_load = eval_model = 0.0
    records: list[EvalRecord] = []
    evaluations: list[dict[str, object]] = []
    counters = {"optimizer_steps": 0, "rows_seen": 0, "policy_rows": 0, "value_rows": 0}
    try:
        gate.wait("train-start")
        policy = build_student(config, schema, device=device)
        if init is not None:  # strict: the same tensor names and shapes, before the optimizer and step 1
            policy.load_state_dict(dict(init.tensors), strict=True)
        summary["parameter_count"] = int(sum(parameter.numel() for parameter in policy.parameters()))
        optimizer = torch.optim.Adam(policy.parameters(), lr=hyper.learning_rate, eps=ADAM_EPS)
        policy_generator = torch.Generator(device="cpu")
        policy_generator.manual_seed(domain_seed(config.seed, "policy"))
        order = BatchOrder(train_set.row_counts, seed=config.seed, batch_rows=hyper.batch_rows)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        _json_line(log, {"event": "start", "parameter_count": summary["parameter_count"],
                         "train_shards": len(train_refs), "train_rows": sum(train_set.row_counts),
                         "validation_rows": sum(validation_set.row_counts)})
        window_rows = window_seconds = 0.0
        for step in range(1, hyper.gradient_steps + 1):
            began = clock()
            metrics = train_step(policy, optimizer, train_set, order.next_batch(), tau=hyper.tau,
                                 microbatch_rows=hyper.effective_microbatch_rows, device=device, clock=clock)
            elapsed = clock() - began
            train_load += metrics["load_seconds"]
            train_model += metrics["model_seconds"]
            train_seconds += elapsed
            window_seconds += elapsed
            window_rows += metrics["rows"]
            counters["optimizer_steps"] = step
            counters["rows_seen"] += metrics["rows"]
            counters["policy_rows"] += metrics["policy_rows"]
            counters["value_rows"] += metrics["value_rows"]
            if step % log_every == 0 or step == 1:
                _json_line(log, {"event": "train", "step": step, "passes": order.passes,
                                 "rows_per_second": window_rows / window_seconds if window_seconds else 0.0,
                                 "open_shards": train_set.open_shards, "peak_rss_bytes": _peak_rss_bytes(),
                                 **{key: value for key, value in metrics.items() if key != "rows"}})
                window_rows = window_seconds = 0.0
            if step % config.eval_every == 0 or step == hyper.gradient_steps:
                gate.wait(f"eval-{step}")
                began = clock()
                result = evaluate(policy, validation_set, tau=hyper.tau, batch_rows=hyper.effective_microbatch_rows,
                                  device=device, clock=clock)
                eval_seconds += clock() - began
                eval_load += result.load_seconds
                eval_model += result.model_seconds
                path = candidates / f"step-{step:08d}"
                _save(path, policy=policy, optimizer=optimizer, policy_generator=policy_generator,
                      batch_order=order, config=config, step=step, counters=counters, run_metadata=run_metadata,
                      parent_checkpoint=parent_checkpoint)
                records.append(EvalRecord(step, result.metrics["regret"], result.metrics["value_loss"],
                                          result.regret_rows, result.run_hashes))
                evaluation = {"step": step, **result.metrics}
                evaluations.append(evaluation)
                _json_line(log, {"event": "validation", **evaluation, "peak_rss_bytes": _peak_rss_bytes()})
                gate.release()
        if pins is not None:  # after the fit: the shards read are still the verified bytes, or no summary
            _json_line(log, {"event": "reverified", "shards": len(pins), "rows": reverify_pins(pins)})
        chosen, tied = choose_checkpoint(records)
        final_step = hyper.gradient_steps
        final = output / "checkpoint-final"
        (candidates / f"step-{final_step:08d}").rename(final)
        best_path = final
        if chosen.step != final_step:
            best_path = output / "checkpoint-best"
            (candidates / f"step-{chosen.step:08d}").rename(best_path)
        shutil.rmtree(candidates)
        best_eval = next(item for item in evaluations if item["step"] == chosen.step)
        peak_vram = (int(torch.cuda.max_memory_allocated()) if device.startswith("cuda") else None)
        peak_reserved = (int(torch.cuda.max_memory_reserved()) if device.startswith("cuda") else None)
        total_rows = counters["rows_seen"]
        summary.update({
            "status": "complete",
            "counters": counters,
            "passes": order.passes,
            "evaluations": evaluations,
            "chosen": {"step": chosen.step, "tied_steps": tied, "regret": best_eval["regret"],
                       "value_loss": best_eval["value_loss"],
                       "value_mse": {name: best_eval[f"{name}_mse"] for name in VALUE_HEADS},
                       "checkpoint": str(best_path)},
            "final": {"step": final_step, "checkpoint": str(final)},
            "timing": timing_summary(device=device, rows=total_rows, train_wall=train_seconds,
                                     train_load=train_load, train_model=train_model, eval_wall=eval_seconds,
                                     eval_load=eval_load, eval_model=eval_model, wall=clock() - started,
                                     gpu_wait_seconds=float(getattr(gate, "waited_seconds", 0.0))),
            "memory": {"peak_rss_bytes": _peak_rss_bytes(), "rss_budget_bytes": RSS_BUDGET_BYTES,
                       "within_rss_budget": _peak_rss_bytes() <= RSS_BUDGET_BYTES,
                       "peak_open_shards": max(train_set.peak_open, validation_set.peak_open),
                       "peak_vram_allocated_bytes": peak_vram, "peak_vram_reserved_bytes": peak_reserved},
        })
        _json_line(log, {"event": "complete", "chosen_step": chosen.step, "tied_steps": tied})
        return summary
    finally:
        if attach is not None:
            attach(None)
        log.close()
        train_set.close()
        validation_set.close()


__all__ = [
    "ADAM_EPS", "BATCH_ROWS", "EVAL_EVERY", "MAX_GRAD_NORM", "OPEN_SHARD_LIMIT", "RNG_DOMAINS",
    "SHUFFLE_WINDOW_SHARDS", "VALUE_HEADS", "VALUE_HEAD_WEIGHT", "BatchOrder", "BatchTargets", "Dataset",
    "DistillError", "EvalRecord", "FileChangedError", "LossTerms", "ShardLabels", "ShardPin", "ShardRef", "ShardSet",
    "ValidationResult", "WarmStart", "file_identity", "reverify_pins", "sha256_unchanged",
    "batch_targets", "build_student", "choose_checkpoint", "collate_observations",
    "build_dataset_manifest", "timing_summary", "label_codes", "load_dataset_manifest", "open_dataset", "verify_dataset", "OUTCOME_TARGETS",
    "discover_dataset", "domain_seed", "evaluate", "loss_terms", "observation_matches", "open_shard",
    "rows_by_gym_revision", "run_level_se", "train_step", "train_student",
]
