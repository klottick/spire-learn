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
resume is not. Nothing native exists in gym-1.2.9 yet (no training runs in this re-pin); the next training plan adds
native acceptance with its own durable provenance rule. In a historical epoch loading behaves as before, but only
when the artifact's recorded epoch is the expected one.

Every refusal is an ``EpochMismatchError`` naming both epochs, or its subclass ``EpochImportError`` for an import that
cannot be made or a receipt that does not verify.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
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


class PublicationDurabilityError(RuntimeError):
    """The import was published at ``path`` (the no-replace rename succeeded) but the parent directory's fsync failed,
    so its durability is unconfirmed. It is not a refusal: verify the published receipt (``verify_published``, or
    ``epoch_import_entry.py --verify``) before any recovery, and never re-run the import over it."""

    def __init__(self, path: Path, receipt_sha256: str, error: BaseException):
        self.path, self.receipt_sha256 = Path(path), receipt_sha256
        super().__init__(f"published {path}, durability unconfirmed (parent directory fsync failed: {error!r}); "
                         f"before recovery verify its receipt {Path(path) / RECEIPT_NAME} (SHA-256 {receipt_sha256}) "
                         f"with `scripts/neural/epoch_import_entry.py --verify --name <name> --dest {path} "
                         f"--receipt-sha {receipt_sha256}`")


def _build(dest: Path, build) -> str:
    """Run ``build(partial)`` in a fresh ``<dest>.partial-<pid>`` and publish it (no-replace rename).

    Before the rename any failure removes the partial and propagates. After it the destination is complete: a failed
    parent fsync raises ``PublicationDurabilityError`` naming the published path, never a refusal. Returns the
    receipt's SHA-256."""
    partial = _partial(dest)
    try:
        build(partial)
        receipt_sha256 = _sha256((partial / RECEIPT_NAME).read_bytes())
        for directory in sorted({path for path in partial.rglob("*") if path.is_dir()} | {partial}, reverse=True):
            _checkpoint._fsync_directory(directory)
        _checkpoint._rename_directory_noreplace(partial, dest)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    try:
        _checkpoint._fsync_directory(dest.parent)
    except Exception as error:
        raise PublicationDurabilityError(dest, receipt_sha256, error) from error
    return receipt_sha256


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


def require_loadable(kind: str, path: Path, *, expected_epoch: str | None, purpose: str) -> None:
    """Refuse ``path`` unless it may load in rules epoch ``expected_epoch`` for ``purpose``.

    ``kind`` is ``checkpoint`` (a checkpoint directory), ``student`` (a distillation output: ``summary.json`` and its
    chosen ``checkpoint-best``) or ``run-policy`` (a run-policy directory). ``expected_epoch`` None is a pre-epoch
    identity (historical)."""
    if kind not in LOADABLE_KINDS:
        raise ValueError(f"loadable kind must be one of {LOADABLE_KINDS}")
    if purpose not in _PURPOSES:
        raise ValueError(f"purpose must be one of {_PURPOSES}")
    if expected_epoch is not None and (not isinstance(expected_epoch, str) or not expected_epoch):
        raise ValueError("the expected rules epoch must be non-empty text or None")
    path = Path(path)
    if expected_epoch in RECEIPT_ONLY_EPOCHS:
        _require_pinned(kind, path, expected_epoch, purpose)
    else:
        _require_historical(kind, path, expected_epoch)


__all__ = [
    "EPOCH_IMPORT_SCHEMA", "IMPORT_ROOT", "LOADABLE_KINDS", "PINNED_IMPORTS", "RECEIPT_NAME", "RECEIPT_ONLY_EPOCHS",
    "RECEIPT_SCHEMA", "RULED_IMPORTS", "RULING_1", "STUDENT_TEMPLATES", "EpochImportError",
    "PublicationDurabilityError", "Receipt", "RuledImport",
    "epoch_import_block", "identity_epoch", "import_run_policy", "import_student", "mapping_epoch",
    "expected_import_context", "require_loadable", "ruled_import", "template_identity", "verify_published",
]
