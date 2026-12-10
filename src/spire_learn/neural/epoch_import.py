"""Receipted cross-epoch imports (user Ruling 1, 2026-12-03) and the one loading boundary. Stdlib only.

Ruling 1 carries exactly two gym-1.2.4 artifacts into gym-1.2.9 as starting weights: S1 (the distilled combat
student) and the repaired round-8 stage-2 run policy (``RULED_IMPORTS``). Every other cross-epoch use stays refused.

**The importer is acyclic.** ``import_student`` and ``import_run_policy`` verify the source against the ruled SHAs,
build the target in ``<dest>.partial-<pid>``, self-verify it (``checkpoint._structural_preflight``), then write the
detached receipt ``epoch-import-receipt.json`` and publish with a no-replace rename. A failed fsync after the rename
is ``PublicationDurabilityError`` (published, durability unconfirmed; ``verify_published`` before recovery). The embedded provenance (``epoch_import`` in the
target summary, and in the checkpoint's ``parent_checkpoint``) names only the sources and the target epoch; the
output digests appear only in the receipt, which is written after the output files are final and is covered by no
digest. Its SHA-256 and the target digests are pinned in ``PINNED_IMPORTS`` by the pins PR.

**The loading boundary.** ``require_loadable`` is the one check every checkpoint load (``checkpoint.
preflight_checkpoint``, for every purpose) and every run-policy load (``run_policy._load_run_policy``,
``stage2_player.stage2_summary``) runs before it reaches the weights. In a ``RECEIPT_ONLY_EPOCHS`` epoch the only
loadable artifacts are the pinned imports: the artifact must match a pinned digest, its import tree must match the
pinned receipt file and the receipt must target the expected epoch. Warm start from a pinned import is allowed;
resume is not. In a historical epoch loading behaves as before, but only when the artifact's recorded epoch is the
expected one.

**Native run policies (RUN-SEARCH M1, spec §1 "Native trust and admission").** In a ``REGISTRY_EPOCHS`` epoch a run
policy loads only if it is a pinned import or an entry admitted to the epoch's hash-chained native registry
(``registry_entries``), which only ``scripts/neural/native_registry.py`` writes, on the host, from the host job record of
a supervised container job that succeeded. ``read_verified_run_policy`` is the one run-policy reader: it reads the
summary, config, vocab and checkpoint once into ``VerifiedPolicyFiles`` and every check, the caller's pin and the
weights use those bytes. Combat checkpoints and students stay receipt-only (``_require_pinned``). The registry's path
is derived from the repository root only (``registry_path``); ``_TEST_ROOT`` is a test-only override of that root.

Every refusal is an ``EpochMismatchError`` naming both epochs, its subclass ``EpochImportError`` for an import that
cannot be made or a receipt that does not verify, or its subclass ``NativeTrustError`` for a registry, path or
admission refusal.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from dataclasses import dataclass
import hashlib
import errno
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tomllib
from types import MappingProxyType

from spire_learn.neural import checkpoint as _checkpoint
from spire_learn.neural.checkpoint_digest import checkpoint_sha256, file_sha256
from spire_learn.neural.contracts import NeuralIdentity
from spire_learn.neural.gym_contracts import (
    LEGACY_RUN_POLICY_EPOCH, PINNED_CONTRACT, PINNED_STUDENT_TEMPLATE, STANDARD_COMPACT_PRESET, EpochMismatchError,
    GymContract,
)


EPOCH_IMPORT_SCHEMA = "spire-learn-epoch-import-v1"
RECEIPT_SCHEMA = "spire-learn-epoch-import-receipt-v1"
RECEIPT_NAME = "epoch-import-receipt.json"
# Epochs whose only loadable checkpoints and run policies are the pinned imports.
RECEIPT_ONLY_EPOCHS = frozenset({"gym-1.2.9"})
RULING_1 = ("user Ruling 1, 2026-12-03: carry S1 and the repaired stage-2 policy into gym-1.2.9 as starting weights, "
            "then re-baseline")
SUMMARY = "summary.json"
STUDENT_CHECKPOINT = "checkpoint-best"
RUN_POLICY_CONFIG, RUN_POLICY_VOCAB, RUN_POLICY_CHECKPOINT = "config.toml", "vocab.json", "checkpoint-best.pt"
STUDENT_MODE = "standard-standalone"
# The student-eval template whose identity a student of each epoch declares (repository-relative). The pinned epoch's
# entry is the pin registry's ``PINNED_STUDENT_TEMPLATE`` (the one place that names it); a later re-pin keeps this
# epoch's entry as a historical literal.
STUDENT_TEMPLATES: Mapping[str, Path] = MappingProxyType({
    "gym-1.2.4": Path("configs/neural/distill-gym-1.2.8/student-eval-template.toml"),
    PINNED_CONTRACT.rules_epoch: PINNED_STUDENT_TEMPLATE,
})
_ROOT = Path(__file__).resolve().parents[3]
_ARTIFACT_KINDS = ("student", "run-policy")
LOADABLE_KINDS = ("checkpoint", "student", "run-policy")
_PURPOSES = ("evaluate", "warm_start", "resume")
_NOUNS = {"checkpoint": "checkpoint", "student": "student", "run-policy": "run policy"}


class EpochImportError(EpochMismatchError):
    """A Ruling-1 import that cannot be made, or an import whose receipt does not verify."""


class NativeTrustError(EpochMismatchError):
    """A run policy refused by the native trust boundary: neither a pinned import nor an admitted registry entry of the
    requested scope, a refused path, or a native registry that does not verify."""


@dataclass(frozen=True)
class RuledImport:
    """One artifact Ruling 1 carries across, with the SHAs its source must have."""

    kind: str  # "student" (a distillation output directory) or "run-policy"
    source_epoch: str
    target_epoch: str
    ruling: str
    source_summary_sha256: str
    source_checkpoint_sha256: str | None = None  # a student's chosen checkpoint directory (checkpoint_sha256)


RULED_IMPORTS: Mapping[str, RuledImport] = MappingProxyType({
    "s1": RuledImport(
        kind="student", source_epoch="gym-1.2.4", target_epoch="gym-1.2.9", ruling=RULING_1,
        source_summary_sha256="2140e04d32967c831b066d964835d52186faf300b78100f8864f876ecfe10c1c",
        source_checkpoint_sha256="dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6"),
    "stage2-policy": RuledImport(
        kind="run-policy", source_epoch="gym-1.2.4", target_epoch="gym-1.2.9", ruling=RULING_1,
        source_summary_sha256="a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc"),
})

# name -> {"receipt_sha256", "target_summary_sha256"[, "target_checkpoint_sha256"]}: the receipts of the imports run
# on the host at the code merge c415e65 (Task 3 Step 5), into artifacts/development/neural-combat/epoch-import/
# gym-1.2.9/{s1,stage2-policy}, each checked with ``epoch_import_entry.py --verify --receipt-sha``. Source SHAs are
# in RULED_IMPORTS (S1 dc05eaf0…/2140e04d…, the repaired stage-2 policy a0710439…).
PINNED_IMPORTS: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "s1": MappingProxyType({
        "receipt_sha256": "9c457ec9c517116aca33182ae0a4302208a58b4918df8795ecef7ec3391b02be",
        "target_summary_sha256": "d83917db5633260fa7cbfbc1301c0e9e5964334664ccbbc77f24cc7561aafa0e",
        "target_checkpoint_sha256": "b67d1cd76baf96cb2a1c5c448e4c9a8295c336f4e3b53d4dca96ec632bdb45da",
    }),
    "stage2-policy": MappingProxyType({
        "receipt_sha256": "e9789b8e57165c450c1fb3badd19143553b95174e9b5cf174a28e2c125d1ec45",
        "target_summary_sha256": "fa3ba7845d94b1e9e594e57dc64b10350090f677afde49e3044b57c5d74b4f39",
    }),
})
# Where the pinned imports live, relative to the repository root (the gated root holds them; they stay out of Git).
IMPORT_ROOT = Path("artifacts/development/neural-combat/epoch-import")


@dataclass(frozen=True)
class Receipt:
    """A published import's receipt: its file, the file's SHA-256 (what ``PINNED_IMPORTS`` records) and content."""

    path: Path
    sha256: str
    document: Mapping[str, object]


# --- helpers ----------------------------------------------------------------------------------------------------

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value}")


def _loads(data: bytes, what: str) -> dict:
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject_constant)
    except (UnicodeError, ValueError) as error:
        raise ValueError(f"{what} is not strict UTF-8 JSON: {error}") from None
    if not isinstance(value, dict):
        raise ValueError(f"{what} is not a JSON object")
    return value


def _dumps(value: object) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _write_new(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _copy_new(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_file():
        raise EpochImportError(f"source file {source} is missing or not a regular file")
    with source.open("rb") as reader, destination.open("xb") as writer:
        shutil.copyfileobj(reader, writer, 1 << 20)
        writer.flush()
        os.fsync(writer.fileno())


def _tree_files(root: Path) -> dict[str, str]:
    """``{relative POSIX path: SHA-256}`` of every file under ``root`` except the receipt; only regular files and
    directories are allowed (each entry's type is checked before it is opened)."""
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise EpochImportError(f"Ruling-1 import {root} contains {path.relative_to(root)}, which is not a regular "
                                   "file (symlinks, FIFOs and other special entries are refused)")
        relative = path.relative_to(root).as_posix()
        if relative != RECEIPT_NAME:
            files[relative] = file_sha256(path)
    return files


def mapping_epoch(mapping: object) -> str | None:
    """The rules epoch a raw-mode mapping ID names in its ``+gym-…`` suffix; None for a pre-epoch mapping."""
    return _checkpoint._mapping_epoch(mapping)


def identity_epoch(mappings: Mapping[str, object]) -> str | None:
    """The one rules epoch an identity's raw-mode mappings name; None for none (pre-epoch). Several raise."""
    epochs = {mapping_epoch(mapping) for mapping in dict(mappings).values()}
    if len(epochs) > 1:
        raise ValueError(f"raw-mode mappings name several rules epochs: {sorted(map(str, epochs))}")
    return epochs.pop() if epochs else None


def template_identity(template: Path) -> NeuralIdentity:
    """The one accepted identity a student-eval template declares (a relative path is repository-relative)."""
    path = Path(template)
    document = tomllib.loads((path if path.is_absolute() else _ROOT / path).read_text(encoding="utf-8"))
    identities = document.get("accepted_identities")
    if not isinstance(identities, list) or len(identities) != 1:
        raise ValueError(f"student template {template} declares exactly one accepted identity")
    declared = identities[0]
    return NeuralIdentity(
        model_id=declared["model_id"], features_id=declared["features_id"], action_id=declared["action_id"],
        objective_id=declared["objective_id"],
        accepted_raw_mode_mappings=dict(declared["accepted_raw_mode_mappings"]),
        config_hashes=dict(declared["config_hashes"]))


def epoch_import_block(name: str, ruled: RuledImport) -> dict:
    """The provenance an import embeds: the schema, the ruled name, both epochs and the ruling (no output digest)."""
    return {"schema": EPOCH_IMPORT_SCHEMA, "name": name, "source_epoch": ruled.source_epoch,
            "target_epoch": ruled.target_epoch, "ruling": ruled.ruling}


def ruled_import(name: str, kind: str | None = None) -> RuledImport:
    """The ruled import ``name`` (of ``kind``, when given); anything else is refused."""
    ruled = RULED_IMPORTS.get(name) if isinstance(name, str) else None
    if ruled is None:
        raise EpochImportError(f"{name!r} is not a Ruling-1 import (only {', '.join(sorted(RULED_IMPORTS))} are "
                               "ruled; every other cross-epoch use is refused)")
    if kind is not None and ruled.kind != kind:
        raise EpochImportError(f"Ruling-1 import {name} is a {ruled.kind}, not a {kind}")
    return ruled


def _check_target_epoch(name: str, ruled: RuledImport, target_epoch: object) -> None:
    if target_epoch != ruled.target_epoch:
        raise EpochImportError(f"Ruling-1 import {name} targets {ruled.target_epoch}, not {target_epoch}")


def _refuse_existing(dest: Path) -> None:
    if dest.exists() or dest.is_symlink():
        raise EpochImportError(f"import destination {dest} already exists; an import publishes into a fresh path")


def _source_summary(name: str, ruled: RuledImport, source: Path) -> dict:
    data = (source / SUMMARY).read_bytes()
    found = _sha256(data)
    if found != ruled.source_summary_sha256:
        raise EpochImportError(f"source {source / SUMMARY} SHA-256 {found} is not the ruled {name} summary "
                               f"{ruled.source_summary_sha256}")
    summary = _loads(data, f"source {source / SUMMARY}")
    if "epoch_import" in summary or summary.get("rules_epoch", ruled.source_epoch) != ruled.source_epoch:
        raise EpochImportError(f"source {source} is not a {ruled.source_epoch} original (it records rules epoch "
                               f"{summary.get('rules_epoch')!r} or an earlier import)")
    return summary


def _partial(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.parent / f"{dest.name}.partial-{os.getpid()}"
    partial.mkdir()
    return partial


def _write_receipt(partial: Path, name: str, ruled: RuledImport) -> tuple[dict, str]:
    """Write ``partial/epoch-import-receipt.json`` over the final files; returns (document, its file SHA-256)."""
    files = _tree_files(partial)
    document = {
        "schema": RECEIPT_SCHEMA, "name": name, "kind": ruled.kind, "source_epoch": ruled.source_epoch,
        "target_epoch": ruled.target_epoch, "ruling": ruled.ruling,
        "source_summary_sha256": ruled.source_summary_sha256,
        "source_checkpoint_sha256": ruled.source_checkpoint_sha256,
        "target_summary_sha256": files[SUMMARY],
        "target_checkpoint_sha256": (checkpoint_sha256(partial / STUDENT_CHECKPOINT)["sha256"]
                                     if ruled.kind == "student" else None),
        "target_files": files,
    }
    data = _dumps(document)
    _write_new(partial / RECEIPT_NAME, data)
    return document, _sha256(data)


class DirectoryDurabilityError(RuntimeError):
    """``publish_directory`` published ``path`` (the no-replace rename succeeded) but the parent directory's fsync
    failed, so its durability is unconfirmed. It is not a refusal: the directory is complete."""

    def __init__(self, path: Path, error: BaseException, message: str | None = None):
        self.path, self.error = Path(path), error
        super().__init__(message or f"published {path}, durability unconfirmed (parent directory fsync failed: "
                                    f"{error!r})")


class PublicationDurabilityError(DirectoryDurabilityError):
    """The import was published at ``path`` (the no-replace rename succeeded) but the parent directory's fsync failed,
    so its durability is unconfirmed. It is not a refusal: verify the published receipt (``verify_published``, or
    ``epoch_import_entry.py --verify``) before any recovery, and never re-run the import over it."""

    def __init__(self, path: Path, receipt_sha256: str, error: BaseException):
        self.receipt_sha256 = receipt_sha256
        super().__init__(path, error, (
            f"published {path}, durability unconfirmed (parent directory fsync failed: {error!r}); "
            f"before recovery verify its receipt {Path(path) / RECEIPT_NAME} (SHA-256 {receipt_sha256}) "
            f"with `scripts/neural/epoch_import_entry.py --verify --name <name> --dest {path} "
            f"--receipt-sha {receipt_sha256}`"))


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_directory(dest: Path, build) -> None:
    """Publish a new directory at ``dest``: run ``build(partial)`` in a fresh ``<dest>.partial-<pid>``, fsync every
    file and directory in it, rename it to ``dest`` without replacing anything, then fsync the parent.

    ``dest`` must not exist. Before the rename any failure (``build``'s, an fsync's, the rename's, or a symlink or
    special file in the partial) removes the partial and propagates, so nothing is published. After it the destination
    is complete: a failed parent fsync raises ``DirectoryDurabilityError`` naming the published path, never a
    refusal."""
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"{dest} already exists; a directory is published only to a fresh path")
    partial = _partial(dest)
    try:
        build(partial)
        directories = {partial}
        for path in sorted(partial.rglob("*")):
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                directories.add(path)
            elif stat.S_ISREG(mode):
                _fsync_file(path)
            else:
                raise ValueError(f"{path} in the partial publication is not a regular file or directory")
        for directory in sorted(directories, reverse=True):
            _checkpoint._fsync_directory(directory)
        _checkpoint._rename_directory_noreplace(partial, dest)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    try:
        _checkpoint._fsync_directory(dest.parent)
    except Exception as error:
        raise DirectoryDurabilityError(dest, error) from error


def _build(dest: Path, build) -> str:
    """Run ``build(partial)`` and publish it through ``publish_directory``; returns the receipt's SHA-256.

    Before the rename any failure removes the partial and propagates. After it the destination is complete: a failed
    parent fsync raises ``PublicationDurabilityError`` naming the published path and its receipt, never a refusal."""
    receipt: list[str] = []

    def build_with_receipt(partial: Path) -> None:
        build(partial)
        receipt.append(_sha256((partial / RECEIPT_NAME).read_bytes()))

    try:
        publish_directory(dest, build_with_receipt)
    except DirectoryDurabilityError as error:
        raise PublicationDurabilityError(dest, receipt[0], error.error) from error.error
    return receipt[0]


# --- the importers ----------------------------------------------------------------------------------------------

def import_student(name: str, source: Path, dest: Path, target: GymContract) -> Receipt:
    """Import a ruled student (S1): its chosen ``checkpoint-best`` for evaluation and warm start only."""
    ruled = ruled_import(name, "student")
    _check_target_epoch(name, ruled, getattr(target, "rules_epoch", None))
    source, dest = Path(source), Path(dest)
    _refuse_existing(dest)

    # 1. The source: the ruled summary and checkpoint, a structurally valid gym-1.2.4 student.
    summary = _source_summary(name, ruled, source)
    chosen = summary.get("chosen")
    if not isinstance(chosen, dict) or Path(str(chosen.get("checkpoint", ""))).name != STUDENT_CHECKPOINT:
        raise EpochImportError(f"source summary {source / SUMMARY} does not choose {STUDENT_CHECKPOINT}")
    checkpoint = source / STUDENT_CHECKPOINT
    inventory = checkpoint_sha256(checkpoint)
    found = inventory["sha256"]
    if found != ruled.source_checkpoint_sha256:
        raise EpochImportError(f"source {checkpoint} digest {found} is not the ruled {name} checkpoint "
                               f"{ruled.source_checkpoint_sha256}")
    source_identity = template_identity(STUDENT_TEMPLATES[ruled.source_epoch])
    target_identity = template_identity(STUDENT_TEMPLATES[ruled.target_epoch])
    compact = target.standard_compact_fingerprints[STANDARD_COMPACT_PRESET]
    target_mappings = {STUDENT_MODE: target.raw_mode_mappings_for_view(compact)[STUDENT_MODE]}
    source_payload, target_payload = (_checkpoint.identity_payload(identity)
                                      for identity in (source_identity, target_identity))
    if (identity_epoch(source_payload["accepted_raw_mode_mappings"]) != ruled.source_epoch
            or target_payload != {**source_payload, "accepted_raw_mode_mappings": target_mappings}):
        raise EpochImportError(f"the {ruled.source_epoch} and {ruled.target_epoch} student templates differ beyond "
                               "the target contract's compact mapping")
    _checkpoint.preflight_checkpoint(checkpoint, source_identity, purpose="evaluate")
    # What is consumed is bound to the verified source inventory (the ruled digest), not to whatever the paths hold
    # later: the metadata bytes read once, and the model copy checked after it is written.
    files = inventory["files"]
    metadata_bytes = (checkpoint / "metadata.json").read_bytes()
    if _sha256(metadata_bytes) != files.get("metadata.json"):
        raise EpochImportError(f"source {checkpoint / 'metadata.json'} changed after its ruled digest was verified")
    metadata = _loads(metadata_bytes, f"source {checkpoint / 'metadata.json'}")
    if set(metadata["identity"]["accepted_raw_mode_mappings"]) != {STUDENT_MODE}:
        raise EpochImportError(f"source {checkpoint} declares modes other than {STUDENT_MODE}")
    model_entry = metadata["payload_inventory"]["model.pt"]
    if files.get("model.pt") != model_entry["sha256"]:
        raise EpochImportError(f"source {checkpoint / 'model.pt'} disagrees with its verified metadata inventory")
    block = epoch_import_block(name, ruled)

    def build(partial: Path) -> None:
        # 2. The target: model.pt byte for byte; metadata remapped, model-only, no training state.
        (partial / STUDENT_CHECKPOINT).mkdir()
        _copy_new(checkpoint / "model.pt", partial / STUDENT_CHECKPOINT / "model.pt")
        if file_sha256(partial / STUDENT_CHECKPOINT / "model.pt") != files["model.pt"]:
            raise EpochImportError(f"copied model.pt is not the verified source {checkpoint / 'model.pt'}")
        _write_new(partial / STUDENT_CHECKPOINT / "metadata.json", _dumps({
            **metadata,
            "identity": {**metadata["identity"], "accepted_raw_mode_mappings": target_mappings},
            "payload_inventory": {"model.pt": model_entry},
            "training_state": None,
            "parent_checkpoint": {"sha256": ruled.source_checkpoint_sha256, "rules_epoch": ruled.source_epoch,
                                  "epoch_import": block},
        }))
        target_summary = {**summary, "identity": {**summary.get("identity", {}),
                                                  "accepted_raw_mode_mappings": target_mappings},
                          "chosen": {**chosen, "checkpoint": STUDENT_CHECKPOINT}}
        if isinstance(summary.get("final"), dict) and "checkpoint" in summary["final"]:
            target_summary["final"] = {**summary["final"], "checkpoint": None}
        if isinstance(summary.get("checkpoints"), list):
            target_summary["checkpoints"] = [
                {key: None if key in ("checkpoint", "path") else value for key, value in item.items()}
                if isinstance(item, dict) else item for item in summary["checkpoints"]]
        target_summary.update(rules_epoch=ruled.target_epoch, epoch_import=block)
        _write_new(partial / SUMMARY, _dumps(target_summary))
        # 3. Self-verify: format and identity only (the private structural preflight grants no runtime use).
        for purpose in ("evaluate", "warm_start"):
            _checkpoint._structural_preflight(partial / STUDENT_CHECKPOINT, target_identity, purpose=purpose)
        try:
            _checkpoint._structural_preflight(partial / STUDENT_CHECKPOINT, target_identity, purpose="resume")
        except _checkpoint.CheckpointCompatibilityError:
            pass
        else:
            raise EpochImportError(f"imported {name} would admit resume")
        # 4. The detached receipt, over the final files.
        nonlocal receipt
        receipt = _write_receipt(partial, name, ruled)

    receipt: tuple[dict, str] | None = None
    _build(dest, build)  # 5. Publish (no-replace).
    assert receipt is not None
    return Receipt(path=dest / RECEIPT_NAME, sha256=receipt[1], document=MappingProxyType(receipt[0]))


def import_run_policy(name: str, source: Path, dest: Path, target_epoch: str) -> Receipt:
    """Import a ruled run policy (the repaired stage-2 policy): its three hashed files and a marked summary."""
    ruled = ruled_import(name, "run-policy")
    _check_target_epoch(name, ruled, target_epoch)
    source, dest = Path(source), Path(dest)
    _refuse_existing(dest)
    summary = _source_summary(name, ruled, source)
    hashes, chosen = summary.get("hashes"), summary.get("chosen")
    if not isinstance(hashes, dict) or not isinstance(chosen, dict) or chosen.get("checkpoint") != RUN_POLICY_CHECKPOINT:
        raise EpochImportError(f"source summary {source / SUMMARY} must hash its files and choose "
                               f"{RUN_POLICY_CHECKPOINT}")
    files = ((RUN_POLICY_CONFIG, "config_sha256"), (RUN_POLICY_VOCAB, "vocab_sha256"),
             (RUN_POLICY_CHECKPOINT, "checkpoint_sha256"))
    for file, key in files:
        if file_sha256(source / file) != hashes.get(key):
            raise EpochImportError(f"source {source / file} does not match the summary's {key}")
    block = epoch_import_block(name, ruled)

    def build(partial: Path) -> None:
        for file, key in files:
            _copy_new(source / file, partial / file)
            if file_sha256(partial / file) != hashes[key]:
                raise EpochImportError(f"copied {file} does not match the summary's {key}")
        _write_new(partial / SUMMARY, _dumps({**summary, "rules_epoch": ruled.target_epoch, "epoch_import": block}))
        nonlocal receipt
        receipt = _write_receipt(partial, name, ruled)

    receipt: tuple[dict, str] | None = None
    _build(dest, build)
    assert receipt is not None
    return Receipt(path=dest / RECEIPT_NAME, sha256=receipt[1], document=MappingProxyType(receipt[0]))


# --- the loading boundary ---------------------------------------------------------------------------------------

def _mismatch(found: object, expected: str | None, what: str) -> None:
    if found != expected:
        raise EpochMismatchError(f"{what} is from rules epoch {found or 'unrecorded'}, not {expected or 'unrecorded'}; "
                                 "cross-epoch use needs a receipted Ruling-1 import")


def _refuse_import_provenance(container: Mapping, what: str, expected_epoch: str | None) -> None:
    """An artifact recording Ruling-1 import provenance is an import into its target epoch, whatever its other labels
    say: it never loads as a historical artifact (a reverse relabel keeps the provenance, so it is refused here)."""
    if "epoch_import" not in container:
        return
    marker = container["epoch_import"]
    source, target = ((marker.get("source_epoch"), marker.get("target_epoch")) if isinstance(marker, dict)
                      else (None, None))
    raise EpochMismatchError(f"{what} records a Ruling-1 import from rules epoch {source or 'unrecorded'} into "
                             f"{target or 'unrecorded'}, not an artifact of {expected_epoch or 'unrecorded'}; an import "
                             "loads only in its target epoch, against its pinned receipt")


def _checkpoint_record(path: Path, what: str, expected_epoch: str | None) -> object:
    """A checkpoint directory's mapping epoch, after refusing any recorded import provenance."""
    metadata = _loads((path / "metadata.json").read_bytes(), f"{what} metadata.json")
    parent = metadata.get("parent_checkpoint")
    if isinstance(parent, Mapping):
        _refuse_import_provenance(parent, what, expected_epoch)
    identity = metadata.get("identity")
    mappings = identity.get("accepted_raw_mode_mappings") if isinstance(identity, dict) else None
    if not isinstance(mappings, dict):
        raise ValueError(f"{what} metadata declares no raw-mode mappings")
    return identity_epoch(mappings)


def _require_historical(kind: str, path: Path, expected_epoch: str | None) -> None:
    """Historical (or pre-epoch) loading: as before, but only an artifact recorded in ``expected_epoch`` and carrying
    no Ruling-1 import provenance."""
    what = f"{_NOUNS[kind]} {path}"
    if kind == "checkpoint":
        _mismatch(_checkpoint_record(path, what, expected_epoch), expected_epoch, what)
        return
    summary = _loads((path / SUMMARY).read_bytes(), f"{what} {SUMMARY}")
    _refuse_import_provenance(summary, what, expected_epoch)
    if kind == "run-policy":
        _mismatch(summary.get("rules_epoch", LEGACY_RUN_POLICY_EPOCH), expected_epoch, what)
        return
    # A student: every epoch it records (the summary's, its identity mapping's) and its chosen checkpoint's, which
    # decides when the summary records none.
    recorded = []
    if "rules_epoch" in summary:
        recorded.append(summary["rules_epoch"])
    mappings = (summary.get("identity") or {}).get("accepted_raw_mode_mappings")
    if isinstance(mappings, dict):
        recorded.append(identity_epoch(mappings))
    chosen = Path(str((summary.get("chosen") or {}).get("checkpoint", ""))).name
    checkpoint = path / chosen if chosen else None
    if checkpoint is not None and (checkpoint / "metadata.json").is_file():
        recorded.append(_checkpoint_record(checkpoint, f"{what} chosen checkpoint {chosen}", expected_epoch))
    elif not recorded:
        raise EpochMismatchError(f"{what} records no rules epoch and its chosen checkpoint has no metadata, so it "
                                 f"cannot be admitted as an artifact of {expected_epoch or 'unrecorded'}")
    for found in recorded:
        _mismatch(found, expected_epoch, what)


def _pair(name: str, ruled: RuledImport, expected_epoch: str) -> str:
    return (f" (Ruling-1 import {name}: from rules epoch {ruled.source_epoch} into {ruled.target_epoch}; "
            f"expected {expected_epoch})")


def _check_receipt_fields(receipt: Mapping, path: Path, name: str, pin: Mapping[str, str],
                          expected_epoch: str) -> None:
    """A receipt document's target epoch and its fields against the ruling and the pin."""
    ruled = RULED_IMPORTS[name]
    pair = _pair(name, ruled, expected_epoch)
    if receipt.get("target_epoch") != expected_epoch or ruled.target_epoch != expected_epoch:
        raise EpochImportError(f"Ruling-1 import {name} receipt targets rules epoch {receipt.get('target_epoch')}, "
                               f"not {expected_epoch} (ruled from {ruled.source_epoch} into {ruled.target_epoch})")
    expected = {"schema": RECEIPT_SCHEMA, "name": name, "kind": ruled.kind, "source_epoch": ruled.source_epoch,
                "ruling": ruled.ruling, "source_summary_sha256": ruled.source_summary_sha256,
                "source_checkpoint_sha256": ruled.source_checkpoint_sha256,
                **{key: value for key, value in pin.items() if key != "receipt_sha256"}}
    wrong = sorted(key for key, value in expected.items() if receipt.get(key) != value)
    if wrong:
        raise EpochImportError(f"receipt {path} disagrees with the ruling or its pin: {wrong}{pair}")


def _verify_receipt(root: Path, name: str, pin: Mapping[str, str], expected_epoch: str) -> dict:
    ruled = RULED_IMPORTS[name]
    pair = _pair(name, ruled, expected_epoch)
    path = root / RECEIPT_NAME
    if path.is_symlink() or not path.is_file():
        raise EpochImportError(f"{root} has no receipt {RECEIPT_NAME}{pair}")
    data = path.read_bytes()
    if _sha256(data) != pin.get("receipt_sha256"):
        raise EpochImportError(f"receipt {path} does not match its pinned SHA-256{pair}")
    receipt = _loads(data, f"receipt {path}")
    _check_receipt_fields(receipt, path, name, pin, expected_epoch)
    files, recorded = _tree_files(root), receipt.get("target_files")
    if not isinstance(recorded, dict) or files != recorded:
        recorded = recorded if isinstance(recorded, dict) else {}
        differ = sorted(path for path in set(files) | set(recorded) if files.get(path) != recorded.get(path))
        raise EpochImportError(f"{root} does not match its receipt: {', '.join(differ)} added, removed or "
                               f"changed{pair}")
    if receipt.get("target_summary_sha256") != files.get(SUMMARY) or (
            ruled.kind == "student"
            and receipt.get("target_checkpoint_sha256") != checkpoint_sha256(root / STUDENT_CHECKPOINT)["sha256"]):
        raise EpochImportError(f"receipt {path} target digests disagree with its files{pair}")
    return receipt


# The exact files a published import of each kind holds besides its receipt.
_TARGET_FILES = MappingProxyType({
    "student": frozenset({SUMMARY, f"{STUDENT_CHECKPOINT}/metadata.json", f"{STUDENT_CHECKPOINT}/model.pt"}),
    "run-policy": frozenset({SUMMARY, RUN_POLICY_CONFIG, RUN_POLICY_VOCAB, RUN_POLICY_CHECKPOINT}),
})


def verify_published(name: str, dest: Path, *, receipt_sha256: str) -> Receipt:
    """Verify a published import at ``dest`` before any recovery or pinning (no pin exists yet).

    ``receipt_sha256`` is the receipt SHA-256 the importer reported when it published (exit 0 or 3); the receipt must
    be that file, so a consistent replacement of receipt and payload is refused. Then the receipt must agree with the
    ruling, the tree must hold exactly the kind's artifact files with the receipt's digests, and the embedded
    ``epoch_import`` markers (and a policy summary's file hashes) must be the import's."""
    ruled = ruled_import(name)
    dest = Path(dest)
    pair = _pair(name, ruled, ruled.target_epoch)
    if not isinstance(receipt_sha256, str) or len(receipt_sha256) != 64:
        raise ValueError("verify_published needs the 64-hex receipt SHA-256 reported at publication")
    path = dest / RECEIPT_NAME
    if path.is_symlink() or not path.is_file():
        raise EpochImportError(f"{dest} has no receipt {RECEIPT_NAME}{pair}")
    data = path.read_bytes()
    if _sha256(data) != receipt_sha256:
        raise EpochImportError(f"receipt {path} is not the one reported at publication ({receipt_sha256}){pair}")
    receipt = _loads(data, f"receipt {path}")
    recorded = receipt.get("target_files")
    if not isinstance(recorded, dict) or set(recorded) != _TARGET_FILES[ruled.kind] or any(
            not isinstance(digest, str) or len(digest) != 64 for digest in recorded.values()):
        raise EpochImportError(f"receipt {path} does not list exactly the {ruled.kind} files "
                               f"{sorted(_TARGET_FILES[ruled.kind])}{pair}")
    pin = {"receipt_sha256": receipt_sha256, "target_summary_sha256": recorded[SUMMARY]}
    if ruled.kind == "student":
        pin["target_checkpoint_sha256"] = checkpoint_sha256(dest / STUDENT_CHECKPOINT)["sha256"]
    _verify_receipt(dest, name, pin, ruled.target_epoch)  # fields, the exact tree and the digests
    block = epoch_import_block(name, ruled)
    summary = _loads((dest / SUMMARY).read_bytes(), f"published {dest / SUMMARY}")
    if summary.get("epoch_import") != block or summary.get("rules_epoch") != ruled.target_epoch:
        raise EpochImportError(f"published {dest / SUMMARY} does not carry the epoch_import marker{pair}")
    if ruled.kind == "student":
        metadata = _loads((dest / STUDENT_CHECKPOINT / "metadata.json").read_bytes(), "published metadata.json")
        if metadata.get("parent_checkpoint") != {"sha256": ruled.source_checkpoint_sha256,
                                                 "rules_epoch": ruled.source_epoch, "epoch_import": block}:
            raise EpochImportError(f"published {dest / STUDENT_CHECKPOINT} does not carry the import marker{pair}")
    else:
        hashes = summary.get("hashes") or {}
        for file, key in ((RUN_POLICY_CONFIG, "config_sha256"), (RUN_POLICY_VOCAB, "vocab_sha256"),
                          (RUN_POLICY_CHECKPOINT, "checkpoint_sha256")):
            if hashes.get(key) != recorded[file]:
                raise EpochImportError(f"published {dest / file} does not match the summary's {key}{pair}")
    return Receipt(path=path, sha256=receipt_sha256, document=MappingProxyType(receipt))


def expected_import_context(expected_epoch: str, *, summary_sha256: str | None = None) -> str:
    """For a refusal in a receipt-only epoch: which import (and its source epoch) the expected digest pins, or which
    source epochs that epoch admits. Empty in a historical epoch."""
    if expected_epoch not in RECEIPT_ONLY_EPOCHS:
        return ""
    for name, pin in PINNED_IMPORTS.items():
        ruled = RULED_IMPORTS.get(name)
        if ruled is not None and summary_sha256 is not None and pin.get("target_summary_sha256") == summary_sha256:
            return (f"; the expected SHA-256 pins Ruling-1 import {name}, from rules epoch {ruled.source_epoch} into "
                    f"{ruled.target_epoch}")
    sources = ", ".join(sorted({ruled.source_epoch for ruled in RULED_IMPORTS.values()
                                if ruled.target_epoch == expected_epoch})) or "no epoch"
    return f"; rules epoch {expected_epoch} loads only the receipted Ruling-1 imports from {sources}"


def _require_pinned(kind: str, path: Path, expected_epoch: str, purpose: str) -> None:
    what = f"{_NOUNS[kind]} {path}"
    sources = ", ".join(sorted({ruled.source_epoch for ruled in RULED_IMPORTS.values()
                                if ruled.target_epoch == expected_epoch})) or "no epoch"
    if purpose == "resume":
        raise EpochMismatchError(f"{what}: resume is refused in rules epoch {expected_epoch}, which loads only the "
                                 f"receipted Ruling-1 imports from {sources}, for evaluation and warm start")
    if kind == "checkpoint":
        root, field, ruled_kind = path.parent, "target_checkpoint_sha256", "student"
        digest = checkpoint_sha256(path)["sha256"]
    else:
        root, field, ruled_kind = path, "target_summary_sha256", kind
        digest = file_sha256(path / SUMMARY)
    matches = [name for name, pin in PINNED_IMPORTS.items()
               if name in RULED_IMPORTS and RULED_IMPORTS[name].kind == ruled_kind and pin.get(field) == digest]
    if len(matches) != 1:
        raise EpochMismatchError(f"{what} is not a pinned Ruling-1 import: rules epoch {expected_epoch} loads only "
                                 f"the receipted imports from {sources} (nothing native yet)")
    name, = matches
    ruled = RULED_IMPORTS[name]
    receipt = _verify_receipt(root, name, PINNED_IMPORTS[name], expected_epoch)
    block = epoch_import_block(name, ruled)
    if kind == "checkpoint":
        metadata = _loads((path / "metadata.json").read_bytes(), f"{what} metadata.json")
        marker = metadata.get("parent_checkpoint")
        if (path.name != STUDENT_CHECKPOINT or not isinstance(marker, dict) or marker.get("epoch_import") != block
                or marker.get("sha256") != receipt["source_checkpoint_sha256"]):
            raise EpochImportError(f"{what} does not carry the epoch_import marker"
                                   f"{_pair(name, ruled, expected_epoch)}")
    else:
        summary = _loads((path / SUMMARY).read_bytes(), f"{what} {SUMMARY}")
        if summary.get("epoch_import") != block or summary.get("rules_epoch") != expected_epoch:
            raise EpochImportError(f"{what} does not carry the epoch_import marker"
                                   f"{_pair(name, ruled, expected_epoch)}")


# --- the native registry (RUN-SEARCH M1, spec §1) ----------------------------------------------------------------

# Rules epochs whose run policies load only as a pinned import or an admitted registry entry (preflight ruling C2).
REGISTRY_EPOCHS = frozenset({"gym-1.2.9"})
# Where each registry epoch's chain lives, relative to the repository root: never under the runner's only writable
# tree (``artifacts/development/neural-combat``), so neither the registry nor any of its ancestors is ever mounted
# writable.
REGISTRY_DIR = Path("artifacts/development/run-search-registry")
SCOPES = ("production", "smoke", "qualification")
ZERO_SHA256 = "0" * 64
MAX_LINEAGE_DEPTH = 32
RUNNER_OUTPUT_ENV = "SPIRE_LEARN_RUNNER_OUTPUT"
REGISTRY_KINDS = ("batch", "run-policy", "boss-init", "arm")
POLICY_ENTRY_KINDS = ("run-policy", "boss-init")
_COMMON_ENTRY_FIELDS = frozenset({"seq", "prev_sha256", "kind", "scope"})
# The exact fields of the entry kinds fixed so far (preflight ruling C3, option 1); ``native_registry.py`` documents
# them. ``boss-init`` is fixed by the task that adds its admission; until then only its common fields and the
# policy-entry fields the reader uses are checked.
RUN_POLICY_ENTRY_FIELDS = _COMMON_ENTRY_FIELDS | {
    "job", "path", "digests", "job_record_sha256", "parent_sha256", "depth", "round", "reward", "inputs"}
# A batch entry admitted before RUN-SEARCH Task 8 has exactly these fields; every later one also records
# ``win_counters`` (``"reconciled"``: admit-batch reconciled every run's public win counters; fix round 1).
LEGACY_BATCH_ENTRY_FIELDS = _COMMON_ENTRY_FIELDS | {
    "round", "parent_sha256", "rules_epoch", "combat_checkpoint_sha256", "search_identity", "scheduled", "replaced",
    "index_set", "jobs", "digests", "job_record_sha256s"}
BATCH_ENTRY_FIELDS = LEGACY_BATCH_ENTRY_FIELDS | {"win_counters"}
# An admitted evaluation arm (RUN-SEARCH Task 9, ``native_registry.py admit-arm``): the panel, the policy its chunks
# played, that policy's training round, its search identity (null or the six search provenance values) and, like a
# batch, its jobs with each job's record digests and host record SHA-256 (preflight ruling C4).
ARM_ENTRY_FIELDS = _COMMON_ENTRY_FIELDS | {
    "panel", "policy_sha256", "policy_round", "search_identity", "jobs", "digests", "job_record_sha256s"}
_POLICY_ENTRY_CORE = frozenset({"job", "path", "digests", "job_record_sha256", "parent_sha256", "depth"})
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
# Test-only: the repository root the registry path and the policy path rule are derived from. Production code never
# sets it, and no production CLI or function takes a registry path.
_TEST_ROOT: Path | None = None
# Host-only: the gated checkout a host controller reads when it runs from another checkout. Only
# ``run_search_steps.py`` sets it, for one command, to its history's recorded root (the clean ``G_RUN`` checkout its
# ``init`` verified), and never inside a runner.
_HOST_ROOT: Path | None = None


def repository_root() -> Path:
    """The trusted repository root (this checkout's, a host controller's bound ``_HOST_ROOT``, or the test-only
    ``_TEST_ROOT``), resolved."""
    if _TEST_ROOT is not None:
        return Path(_TEST_ROOT).resolve()
    return _ROOT if _HOST_ROOT is None else _HOST_ROOT


def _registry_epoch(epoch: object) -> str:
    if not isinstance(epoch, str) or epoch not in REGISTRY_EPOCHS:
        raise ValueError(f"{epoch!r} is not a registry epoch ({', '.join(sorted(REGISTRY_EPOCHS))})")
    return epoch


def registry_path(epoch: str) -> Path:
    """The canonical registry of ``epoch``: ``<root>/artifacts/development/run-search-registry/<epoch>.jsonl``."""
    return repository_root() / REGISTRY_DIR / f"{_registry_epoch(epoch)}.jsonl"


def registry_lock_path(epoch: str) -> Path:
    """The registry's lock, ``<epoch>.lock`` beside it (only the host writer takes it)."""
    return repository_root() / REGISTRY_DIR / f"{_registry_epoch(epoch)}.lock"


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _HEX64.match(value) is not None


def _components_exist(root: Path, target: Path, what: str) -> bool:
    """Refuse a symlink at any component from ``root`` to ``target``; True if every component exists."""
    current = root
    for part in target.relative_to(root).parts:
        current = current / part
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(mode):
            raise NativeTrustError(f"{what}: {current} is a symlink (no component from the repository root may be)")
    return True


def canonical_entry_line(entry: Mapping) -> bytes:
    """An entry's one canonical JSON line (sorted keys, no spaces, no trailing newline)."""
    return json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _check_entry_shape(entry: dict, number: int, what: str) -> None:
    def need(ok: bool, why: str) -> None:
        if not ok:
            raise NativeTrustError(f"{what} line {number}: {why}")

    kind = entry.get("kind")
    need(kind in REGISTRY_KINDS, f"unknown entry kind {kind!r}")
    need(entry.get("scope") in SCOPES, f"unknown scope {entry.get('scope')!r}")
    need(_COMMON_ENTRY_FIELDS <= set(entry), "the entry lacks seq, prev_sha256, kind or scope")
    if kind == "run-policy":
        need(set(entry) == RUN_POLICY_ENTRY_FIELDS, f"a run-policy entry has exactly {sorted(RUN_POLICY_ENTRY_FIELDS)}")
    if kind in POLICY_ENTRY_KINDS:
        need(_POLICY_ENTRY_CORE <= set(entry), f"a {kind} entry needs {sorted(_POLICY_ENTRY_CORE)}")
        path = entry["path"]
        need(isinstance(path, str) and bool(path) and not path.startswith("/")
             and all(part not in ("", ".", "..") for part in path.split("/")),
             "path is not a plain repository-relative path")
        digests = entry["digests"]
        need(isinstance(digests, dict) and SUMMARY in digests and all(
            isinstance(name, str) and _is_sha256(digest) for name, digest in digests.items()),
             "digests is not {file: SHA-256} with the summary")
        need(_is_sha256(entry["parent_sha256"]) and _is_sha256(entry["job_record_sha256"]),
             "parent_sha256 and job_record_sha256 must be SHA-256 values")
        need(type(entry["depth"]) is int and 1 <= entry["depth"] <= MAX_LINEAGE_DEPTH,
             f"depth must be an integer in 1..{MAX_LINEAGE_DEPTH}")
        need(isinstance(entry["job"], str) and bool(entry["job"]), "job is not a job ID")
    if kind == "arm":
        need(set(entry) == ARM_ENTRY_FIELDS, f"an arm entry has exactly {sorted(ARM_ENTRY_FIELDS)}")
        need(isinstance(entry["panel"], str) and bool(entry["panel"]), "panel is not text")
        need(_is_sha256(entry["policy_sha256"]), "policy_sha256 must be a SHA-256 value")
        need(type(entry["policy_round"]) is int and entry["policy_round"] >= 0,
             "policy_round is not a nonnegative integer")
        need(entry["search_identity"] is None or isinstance(entry["search_identity"], dict),
             "search_identity is not null or an object")
        _check_entry_jobs(entry, need)
    if kind == "batch":
        need(set(entry) in (BATCH_ENTRY_FIELDS, LEGACY_BATCH_ENTRY_FIELDS),
             f"a batch entry has exactly {sorted(BATCH_ENTRY_FIELDS)} (a pre-Task-8 entry, without win_counters)")
        need(entry.get("win_counters", "reconciled") == "reconciled", "win_counters is not 'reconciled'")
        need(type(entry["round"]) is int and entry["round"] >= 0, "round is not a nonnegative integer")
        need(_is_sha256(entry["parent_sha256"]) and _is_sha256(entry["combat_checkpoint_sha256"]),
             "parent_sha256 and combat_checkpoint_sha256 must be SHA-256 values")
        need(isinstance(entry["rules_epoch"], str) and bool(entry["rules_epoch"]), "rules_epoch is not text")
        need(entry["search_identity"] is None or isinstance(entry["search_identity"], dict),
             "search_identity is not null or an object")
        scheduled = entry["scheduled"]
        need(isinstance(scheduled, dict) and set(scheduled) == {"first", "count"}
             and all(type(scheduled[key]) is int and scheduled[key] >= 0 for key in ("first", "count")),
             "scheduled is not {first, count}")
        need(isinstance(entry["replaced"], list) and all(
            isinstance(pair, dict) and set(pair) == {"old", "new"} and all(isinstance(v, str) for v in pair.values())
            for pair in entry["replaced"]), "replaced is not a list of {old, new}")
        need(isinstance(entry["index_set"], list) and all(
            isinstance(span, list) and len(span) == 2 and all(type(v) is int and v >= 0 for v in span)
            for span in entry["index_set"]), "index_set is not a list of [first, count]")
        _check_entry_jobs(entry, need)


def _check_entry_jobs(entry: dict, need) -> None:
    """A batch or arm entry's ``jobs``, ``digests`` and ``job_record_sha256s``."""
    jobs = entry["jobs"]
    need(isinstance(jobs, list) and bool(jobs) and all(isinstance(job, str) and job for job in jobs)
         and len(set(jobs)) == len(jobs), "jobs is not a nonempty list of distinct job IDs")
    need(isinstance(entry["digests"], dict) and set(entry["digests"]) == set(jobs) and all(
        isinstance(files, dict) and all(isinstance(k, str) and _is_sha256(v) for k, v in files.items())
        for files in entry["digests"].values()), "digests is not {job: {file: SHA-256}} over the jobs")
    need(isinstance(entry["job_record_sha256s"], dict) and set(entry["job_record_sha256s"]) == set(jobs)
         and all(_is_sha256(v) for v in entry["job_record_sha256s"].values()),
         "job_record_sha256s is not {job: SHA-256} over the jobs")


def parse_registry(data: bytes, *, what: str) -> tuple[dict, ...]:
    """Verify a registry's bytes and return its entries. Each line is one canonical JSON object; line ``n`` has
    ``seq == n`` and ``prev_sha256`` equal to the SHA-256 of line ``n - 1``'s bytes (64 zeros for line 1)."""
    if not data:
        return ()
    if not data.endswith(b"\n"):
        raise NativeTrustError(f"{what} does not end with a newline (a truncated or edited chain)")
    entries, previous = [], ZERO_SHA256
    for number, line in enumerate(data[:-1].split(b"\n"), 1):
        try:
            entry = _loads(line, f"{what} line {number}")
        except ValueError as error:
            raise NativeTrustError(str(error)) from None
        if canonical_entry_line(entry) != line:
            raise NativeTrustError(f"{what} line {number} is not the canonical form of its entry")
        if type(entry.get("seq")) is not int or entry["seq"] != number:
            raise NativeTrustError(f"{what} line {number} has seq {entry.get('seq')!r}, not {number}")
        if entry.get("prev_sha256") != previous:
            raise NativeTrustError(f"{what} line {number}: prev_sha256 does not chain to the previous line")
        _check_entry_shape(entry, number, what)
        entries.append(entry)
        previous = _sha256(line)
    return tuple(entries)


def _refuse_runner_writable(path: Path, what: str) -> None:
    """Inside a runner the registry must come from the read-only repository mount: neither it nor its directory may
    be writable, and it may not be under the runner's output."""
    output = os.environ.get(RUNNER_OUTPUT_ENV)
    if not output:
        return
    if os.access(path, os.W_OK) or os.access(path.parent, os.W_OK):
        raise NativeTrustError(f"{what} is writable inside a runner ({RUNNER_OUTPUT_ENV} is set); the registry is "
                               "read only from the read-only repository mount")
    if path.resolve().is_relative_to(Path(output).resolve()):
        raise NativeTrustError(f"{what} is under the runner output {output}")


def _read_registry(epoch: str) -> tuple[Path, bytes | None]:
    path = registry_path(epoch)
    what = f"native registry {path}"
    if not _components_exist(repository_root(), path, what):
        return path, None
    _refuse_runner_writable(path, what)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as error:
        raise NativeTrustError(f"{what} cannot be opened as a regular file ({error})") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise NativeTrustError(f"{what} is not a regular file")
        chunks = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
    finally:
        os.close(fd)
    return path, b"".join(chunks)


def registry_entries(epoch: str) -> tuple[dict, ...]:
    """The verified entries of ``epoch``'s canonical registry (empty if it does not exist yet).

    Refuses a symlink at any component from the repository root to the registry file, a chain that does not verify
    (``parse_registry``) and, inside a runner, a writable registry or one under the runner output."""
    path, data = _read_registry(epoch)
    return () if data is None else parse_registry(data, what=f"native registry {path}")


@dataclass(frozen=True)
class VerifiedPolicyFiles:
    """A run policy's files, each read once, and the route that admitted them.

    ``route`` is ``pinned-import``, ``admitted`` (``entry`` is the registry entry), ``receipt-only`` or
    ``historical``. Only on the historical route may ``config``, ``vocab`` or ``checkpoint`` be None: a missing file,
    or (``checkpoint``) a summary that names no plain checkpoint file; the loader then refuses it, as before, after
    its summary checks."""

    path: Path
    summary: bytes
    config: bytes | None
    vocab: bytes | None
    checkpoint: bytes | None
    checkpoint_name: str | None
    route: str
    entry: Mapping | None = None

    @property
    def summary_sha256(self) -> str:
        return _sha256(self.summary)

    def named(self) -> dict[str, bytes | None]:
        """``{file name: bytes}`` of the four files read."""
        return {SUMMARY: self.summary, RUN_POLICY_CONFIG: self.config, RUN_POLICY_VOCAB: self.vocab,
                **({self.checkpoint_name: self.checkpoint} if self.checkpoint_name else {})}


def _chosen_name(summary_bytes: bytes) -> str | None:
    try:
        document = json.loads(summary_bytes)
    except ValueError:
        return None
    chosen = document.get("chosen") if isinstance(document, dict) else None
    name = chosen.get("checkpoint") if isinstance(chosen, dict) else None
    if isinstance(name, str) and name and name not in (".", "..") and Path(name).name == name and "/" not in name:
        return name
    return None


def _read_policy_files(directory: Path, *, route: str, check_summary=None) -> VerifiedPolicyFiles:
    """Historical and receipt-only routes: read the summary, config, vocab and chosen checkpoint once, as before
    (paths followed, a missing file recorded as None for the loader to refuse). ``check_summary(summary_bytes)`` runs
    on the summary before any other file is read (the epoch refusals)."""
    def read(name: str) -> bytes | None:
        try:
            return (directory / name).read_bytes()
        except FileNotFoundError:
            return None

    summary = (directory / SUMMARY).read_bytes()
    if check_summary is not None:
        check_summary(summary)
    name = _chosen_name(summary)
    return VerifiedPolicyFiles(path=directory, summary=summary, config=read(RUN_POLICY_CONFIG),
                               vocab=read(RUN_POLICY_VOCAB), checkpoint=None if name is None else read(name),
                               checkpoint_name=name, route=route)


def _open_policy_directory(directory: Path, what: str) -> tuple[int, str]:
    """Before any file is opened: ``directory`` must be lexically under the repository root with no ``.partial-``
    component; then it is reached from a descriptor of the trusted root, one ``O_NOFOLLOW | O_DIRECTORY`` open per
    component, so a symlink anywhere below the root is refused. Returns the directory's descriptor and its
    repository-relative path."""
    root = repository_root()
    try:
        relative = Path(directory).relative_to(root)
    except ValueError:
        raise NativeTrustError(f"{what} is outside the repository root {root}") from None
    if not relative.parts:
        raise NativeTrustError(f"{what} is the repository root itself")
    for part in relative.parts:
        if ".partial-" in part:
            raise NativeTrustError(f"{what}: {part} is a partial publication, never a loadable policy")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        current = root
        for part in relative.parts:
            current = current / part
            try:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            except OSError as error:
                try:
                    link = stat.S_ISLNK(os.stat(part, dir_fd=fd, follow_symlinks=False).st_mode)
                except OSError:
                    link = False
                reason = ("is a symlink (no component from the repository root may be)" if link
                          else f"is not a directory that can be opened ({error.strerror})")
                raise NativeTrustError(f"{what}: {current} {reason}") from None
            os.close(fd)
            fd = child
        return fd, relative.as_posix()
    except BaseException:
        os.close(fd)
        raise


def _read_leaf(directory_fd: int, name: str, what: str) -> bytes:
    """One file of an opened policy directory: opened without following a symlink and without blocking (a FIFO
    never stalls the reader), refused unless it is a regular file, then read once."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=directory_fd)
    except OSError as error:
        reason = "is a symlink" if error.errno == errno.ELOOP else f"cannot be read ({error.strerror})"
        raise NativeTrustError(f"{what}: {name} {reason}") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise NativeTrustError(f"{what}: {name} is not a regular file")
        chunks = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _lexical_policy_path(path: object) -> tuple[Path, str]:
    """A registry-epoch policy path: absolute, with no empty, ``.`` or ``..`` component and no trailing slash (an
    alias or an escape is refused, not normalised)."""
    text = os.fspath(path)
    if not isinstance(text, str):
        raise TypeError("a run-policy path must be text")
    what = f"run policy {text}"
    if not text.startswith("/"):
        raise NativeTrustError(f"{what}: a run policy in a registry epoch is named by an absolute path")
    parts = text[1:].split("/")
    if ".." in parts:
        raise NativeTrustError(f"{what}: '..' components are refused (a path may not escape or alias)")
    if text.endswith("/") or any(part in ("", ".") for part in parts):
        raise NativeTrustError(f"{what}: an aliased path (empty or '.' component, or a trailing slash) is refused")
    return Path(text), what


def policy_relative_path(directory: Path, what: str) -> str:
    """``directory`` as a repository-relative POSIX path: it must be under the repository root, with no symlink and
    no ``.partial-`` component, and be a directory."""
    root = repository_root()
    try:
        relative = Path(directory).relative_to(root)
    except ValueError:
        raise NativeTrustError(f"{what} is outside the repository root {root}") from None
    if not relative.parts:
        raise NativeTrustError(f"{what} is the repository root itself")
    current, mode = root, None
    for part in relative.parts:
        if ".partial-" in part:
            raise NativeTrustError(f"{what}: {part} is a partial publication, never a loadable policy")
        current = current / part
        try:
            mode = os.lstat(current).st_mode
        except OSError as error:
            raise NativeTrustError(f"{what}: {current} cannot be inspected ({error.strerror})") from None
        if stat.S_ISLNK(mode):
            raise NativeTrustError(f"{what}: {current} is a symlink (no component from the repository root may be)")
    if not stat.S_ISDIR(mode):
        raise NativeTrustError(f"{what} is not a directory")
    return relative.as_posix()


def _pinned_policy_name(summary_sha256: str) -> str | None:
    matches = [name for name, pin in PINNED_IMPORTS.items()
               if name in RULED_IMPORTS and RULED_IMPORTS[name].kind == "run-policy"
               and pin.get("target_summary_sha256") == summary_sha256]
    return matches[0] if len(matches) == 1 else None


def _check_pinned_snapshot(files: VerifiedPolicyFiles, summary: Mapping, receipt: Mapping, name: str,
                           expected_epoch: str, what: str) -> VerifiedPolicyFiles:
    """The import's marker is present and the bytes read are exactly the receipted files."""
    ruled = RULED_IMPORTS[name]
    pair = _pair(name, ruled, expected_epoch)
    if summary.get("epoch_import") != epoch_import_block(name, ruled) or summary.get("rules_epoch") != expected_epoch:
        raise EpochImportError(f"{what} does not carry the epoch_import marker{pair}")
    recorded = receipt.get("target_files")
    named = files.named()
    if not isinstance(recorded, dict) or files.checkpoint_name is None or set(named) != set(recorded):
        raise EpochImportError(f"{what}: the files read are not the receipted files{pair}")
    differ = sorted(file for file, data in named.items() if data is None or recorded[file] != _sha256(data))
    if differ or receipt.get("target_summary_sha256") != files.summary_sha256:
        raise EpochImportError(f"{what} does not match its receipt: {', '.join(differ) or SUMMARY} changed{pair}")
    return dataclasses.replace(files, route="pinned-import")


def _bind_to_receipt(files: VerifiedPolicyFiles, summary: Mapping, name: str, expected_epoch: str,
                     what: str) -> VerifiedPolicyFiles:
    """Receipt-only (non-registry) route: the receipt verified over the tree as today, then the bytes bound to it."""
    receipt = _verify_receipt(files.path, name, PINNED_IMPORTS[name], expected_epoch)
    return _check_pinned_snapshot(files, summary, receipt, name, expected_epoch, what)


def _bind_pinned_snapshot(files: VerifiedPolicyFiles, summary: Mapping, name: str, expected_epoch: str, what: str,
                          directory_fd: int) -> VerifiedPolicyFiles:
    """Registry route, the pinned import: the receipt (read through the same directory descriptor) is the pinned one
    and agrees with the ruling, the directory holds exactly the receipted run-policy files and the receipt, all
    regular, and the four digests are checked against the bytes already read; no file is read twice."""
    ruled = RULED_IMPORTS[name]
    pin = PINNED_IMPORTS[name]
    pair = _pair(name, ruled, expected_epoch)
    path = files.path / RECEIPT_NAME
    try:
        data = _read_leaf(directory_fd, RECEIPT_NAME, what)
    except NativeTrustError:
        raise EpochImportError(f"{files.path} has no receipt {RECEIPT_NAME} that is a regular file{pair}") from None
    if _sha256(data) != pin.get("receipt_sha256"):
        raise EpochImportError(f"receipt {path} does not match its pinned SHA-256{pair}")
    receipt = _loads(data, f"receipt {path}")
    _check_receipt_fields(receipt, path, name, pin, expected_epoch)
    recorded = receipt.get("target_files")
    if not isinstance(recorded, dict) or set(recorded) != _TARGET_FILES["run-policy"]:
        raise EpochImportError(f"receipt {path} does not list exactly the run-policy files{pair}")
    present = set(os.listdir(directory_fd))
    expected = set(recorded) | {RECEIPT_NAME}
    if present != expected:
        differ = sorted(present ^ expected)
        raise EpochImportError(f"{files.path} does not match its receipt: {', '.join(differ)} added, removed or "
                               f"changed{pair}")
    for entry in sorted(present):
        if not stat.S_ISREG(os.stat(entry, dir_fd=directory_fd, follow_symlinks=False).st_mode):
            raise EpochImportError(f"{files.path} does not match its receipt: {entry} is not a regular file{pair}")
    return _check_pinned_snapshot(files, summary, receipt, name, expected_epoch, what)


def policy_lineage(entry: Mapping, entries: Sequence[Mapping], *, what: str) -> list[Mapping]:
    """The admitted chain from ``entry`` to the pinned stage-2 import: ``[entry, parent entry, ...]``.

    Every ancestor must be an admitted ``run-policy`` or ``boss-init`` entry of scope ``production`` (the base role,
    ``PINNED_IMPORTS["stage2-policy"]``, ends the chain); the chain has no cycle and is at most ``MAX_LINEAGE_DEPTH``
    entries; each entry's recorded depth is its distance from the import."""
    base = PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]
    by_summary: dict[str, list[Mapping]] = {}
    for candidate in entries:
        if candidate.get("kind") in POLICY_ENTRY_KINDS:
            by_summary.setdefault(candidate["digests"][SUMMARY], []).append(candidate)
    chain, seen = [entry], {entry["digests"][SUMMARY]}
    parent = entry["parent_sha256"]
    while parent != base:
        if parent in seen:
            raise NativeTrustError(f"{what}: its admitted lineage has a cycle at {parent}")
        found = by_summary.get(parent, [])
        if len(found) != 1:
            raise NativeTrustError(f"{what}: parent {parent} is {'ambiguous' if found else 'not admitted'}; the "
                                   "lineage must run through admitted entries to the pinned stage-2 import")
        ancestor = found[0]
        if ancestor["scope"] != "production":
            raise NativeTrustError(f"{what}: ancestor {parent} (seq {ancestor['seq']}) has scope "
                                   f"{ancestor['scope']}; ancestors are production entries or base roles")
        chain.append(ancestor)
        seen.add(parent)
        if len(chain) > MAX_LINEAGE_DEPTH:
            raise NativeTrustError(f"{what}: its admitted lineage is deeper than {MAX_LINEAGE_DEPTH}")
        parent = ancestor["parent_sha256"]
    for distance, node in enumerate(chain):
        if node["depth"] != len(chain) - distance:
            raise NativeTrustError(f"{what}: entry seq {node['seq']} records depth {node['depth']}, but its lineage "
                                   f"has depth {len(chain) - distance}")
    return chain


def _admitted_policy(files: VerifiedPolicyFiles, summary: Mapping, relative: str, expected_epoch: str, scope: str,
                     what: str) -> VerifiedPolicyFiles:
    entries = registry_entries(expected_epoch)
    matches = [entry for entry in entries if entry["kind"] in POLICY_ENTRY_KINDS and entry["path"] == relative]
    if not matches:
        raise NativeTrustError(f"{what} is not a pinned Ruling-1 import and not admitted to the {expected_epoch} "
                               f"native registry: rules epoch {expected_epoch} loads only the receipted imports and "
                               "the policies admitted from successful supervised jobs")
    if len(matches) > 1:
        raise NativeTrustError(f"{what} is admitted more than once (seq {[entry['seq'] for entry in matches]})")
    entry = matches[0]
    if entry["scope"] != scope:
        raise NativeTrustError(f"{what} is admitted with scope {entry['scope']} (seq {entry['seq']}), not the "
                               f"requested scope {scope}")
    if files.checkpoint_name is None:
        raise NativeTrustError(f"{what} names no checkpoint file")
    for file, data in files.named().items():
        if entry["digests"].get(file) != _sha256(data):
            raise NativeTrustError(f"{what}: the {file} read does not match the admitted digest (seq {entry['seq']})")
    parents = summary.get("parents")
    if not isinstance(parents, dict) or parents.get("parent_summary_sha256") != entry["parent_sha256"]:
        raise NativeTrustError(f"{what}: its summary's parent is not the admitted parent {entry['parent_sha256']}")
    policy_lineage(entry, entries, what=what)
    return dataclasses.replace(files, route="admitted", entry=MappingProxyType(dict(entry)))


def read_verified_run_policy(path, *, expected_epoch: str | None, purpose: str,
                             scope: str = "production") -> VerifiedPolicyFiles:
    """The one run-policy reader: each of the summary, config, vocab and checkpoint is read once, and the returned
    bytes are what every later check and the loader use.

    - **A registry epoch** (``REGISTRY_EPOCHS``): before any file is opened, ``path`` (its raw spelling) is absolute
      and plain (no alias, no ``..``) and lexically under the repository root with no ``.partial-`` component; it is
      then reached from a root descriptor with no-follow directory opens, and each file is opened no-follow and
      nonblocking and must be regular. The summary's
      rules epoch must be ``expected_epoch`` and ``resume`` is refused. Accepted are a pinned import (its receipt, its
      marker and the bytes read equal to the receipted files) or an admitted ``run-policy``/``boss-init`` entry of
      ``scope`` whose path and digests equal what was read, with a lineage through admitted entries to the pinned
      stage-2 import (``policy_lineage``).
    - **Another receipt-only epoch**: ``_require_pinned``, unchanged, then the bytes read are bound to the receipt.
    - **Any other epoch** (gym-1.2.4, pre-epoch): the historical rule, unchanged; no registry is read."""
    if purpose not in _PURPOSES:
        raise ValueError(f"purpose must be one of {_PURPOSES}")
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, not {scope!r}")
    if expected_epoch is not None and (not isinstance(expected_epoch, str) or not expected_epoch):
        raise ValueError("the expected rules epoch must be non-empty text or None")
    if expected_epoch in REGISTRY_EPOCHS:
        directory, what = _lexical_policy_path(path)
        directory_fd, relative = _open_policy_directory(directory, what)
        try:
            summary_bytes = _read_leaf(directory_fd, SUMMARY, what)
            summary = _loads(summary_bytes, f"{what} {SUMMARY}")
            _mismatch(summary.get("rules_epoch", LEGACY_RUN_POLICY_EPOCH), expected_epoch, what)
            if purpose == "resume":
                raise NativeTrustError(f"{what}: resume is refused in rules epoch {expected_epoch}; a run policy "
                                       "loads there for evaluation and warm start only")
            name = _chosen_name(summary_bytes)
            if name is None:
                raise NativeTrustError(f"{what}: its summary names no plain checkpoint file")
            files = VerifiedPolicyFiles(
                path=directory, summary=summary_bytes, config=_read_leaf(directory_fd, RUN_POLICY_CONFIG, what),
                vocab=_read_leaf(directory_fd, RUN_POLICY_VOCAB, what),
                checkpoint=_read_leaf(directory_fd, name, what), checkpoint_name=name, route="registry")
            pinned = _pinned_policy_name(files.summary_sha256)
            if pinned is not None:
                return _bind_pinned_snapshot(files, summary, pinned, expected_epoch, what, directory_fd)
        finally:
            os.close(directory_fd)
        return _admitted_policy(files, summary, relative, expected_epoch, scope, what)
    directory = Path(path)
    what = f"{_NOUNS['run-policy']} {directory}"
    if expected_epoch in RECEIPT_ONLY_EPOCHS:
        _require_pinned("run-policy", directory, expected_epoch, purpose)
        files = _read_policy_files(directory, route="receipt-only")
        summary = _loads(files.summary, f"{what} {SUMMARY}")
        name = _pinned_policy_name(files.summary_sha256)
        if name is None:
            raise EpochImportError(f"{what} changed after its pinned receipt was verified")
        return dataclasses.replace(_bind_to_receipt(files, summary, name, expected_epoch, what), route="receipt-only")
    def historical(data: bytes) -> None:
        summary = _loads(data, f"{what} {SUMMARY}")
        _refuse_import_provenance(summary, what, expected_epoch)
        _mismatch(summary.get("rules_epoch", LEGACY_RUN_POLICY_EPOCH), expected_epoch, what)

    return _read_policy_files(directory, route="historical", check_summary=historical)


def require_loadable(kind: str, path: Path, *, expected_epoch: str | None, purpose: str) -> None:
    """Refuse ``path`` unless it may load in rules epoch ``expected_epoch`` for ``purpose``.

    ``kind`` is ``checkpoint`` (a checkpoint directory), ``student`` (a distillation output: ``summary.json`` and its
    chosen ``checkpoint-best``) or ``run-policy`` (a run-policy directory, which ``read_verified_run_policy`` decides,
    in scope ``production``). ``expected_epoch`` None is a pre-epoch identity (historical). Checkpoints and students
    stay receipt-only in a receipt-only epoch: no registry entry ever admits one."""
    if kind not in LOADABLE_KINDS:
        raise ValueError(f"loadable kind must be one of {LOADABLE_KINDS}")
    if purpose not in _PURPOSES:
        raise ValueError(f"purpose must be one of {_PURPOSES}")
    if expected_epoch is not None and (not isinstance(expected_epoch, str) or not expected_epoch):
        raise ValueError("the expected rules epoch must be non-empty text or None")
    if kind == "run-policy":  # the raw spelling: a registry epoch refuses an aliased path, never normalises it
        read_verified_run_policy(path, expected_epoch=expected_epoch, purpose=purpose)
        return
    path = Path(path)
    if expected_epoch in RECEIPT_ONLY_EPOCHS:
        _require_pinned(kind, path, expected_epoch, purpose)
    else:
        _require_historical(kind, path, expected_epoch)


__all__ = [
    "ARM_ENTRY_FIELDS", "BATCH_ENTRY_FIELDS", "EPOCH_IMPORT_SCHEMA", "IMPORT_ROOT", "LEGACY_BATCH_ENTRY_FIELDS",
    "LOADABLE_KINDS", "MAX_LINEAGE_DEPTH", "PINNED_IMPORTS",
    "POLICY_ENTRY_KINDS", "RECEIPT_NAME", "RECEIPT_ONLY_EPOCHS", "RECEIPT_SCHEMA", "REGISTRY_DIR", "REGISTRY_EPOCHS",
    "REGISTRY_KINDS", "RULED_IMPORTS", "RULING_1", "RUN_POLICY_ENTRY_FIELDS", "SCOPES", "STUDENT_TEMPLATES",
    "ZERO_SHA256", "DirectoryDurabilityError", "EpochImportError", "NativeTrustError", "PublicationDurabilityError",
    "Receipt", "RuledImport", "VerifiedPolicyFiles",
    "canonical_entry_line", "epoch_import_block", "expected_import_context", "identity_epoch", "import_run_policy",
    "import_student", "mapping_epoch", "parse_registry", "policy_lineage", "policy_relative_path", "publish_directory",
    "read_verified_run_policy", "registry_entries", "registry_lock_path", "registry_path", "repository_root",
    "require_loadable", "ruled_import", "template_identity", "verify_published",
]
