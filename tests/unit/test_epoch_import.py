"""Receipted Ruling-1 imports (Gym v1.2.9 re-pin, Task 3).

User Ruling 1 (2026-12-03) carries S1 and the repaired stage-2 run policy from gym-1.2.4 into gym-1.2.9 as starting
weights. The importer verifies each source, writes the target, self-verifies it (``structural_only``), writes a
detached receipt and publishes atomically. In gym-1.2.9 the only loadable checkpoints and run policies are the
receipted imports pinned in ``PINNED_IMPORTS``; everything else is refused, naming both epochs.

Fake checkpoint directories cannot hash to the ruled source SHAs, so the tests patch ``RULED_IMPORTS`` to the fakes'
real hashes and ``PINNED_IMPORTS`` to the fixture receipts. The identities are the real templates':
``configs/neural/distill-gym-1.2.8/student-eval-template.toml`` (source, gym-1.2.4) and
``configs/neural/gym-1.2.9/student-eval-template.toml`` (target). Nothing here imports torch, numpy or the Gym.
"""

from __future__ import annotations

import builtins
import contextlib
from contextlib import redirect_stderr, redirect_stdout
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from scripts.neural import distill_label_entry as label
from scripts.neural import epoch_import_entry as import_entry
from scripts.neural import full_run_entry as full
from scripts.neural import student_eval_entry as student_eval
from spire_learn.neural import checkpoint as checkpoint_module
from spire_learn.neural import epoch_import as ei
from spire_learn.neural import run_policy, stage2_player
from spire_learn.neural.checkpoint import CheckpointCompatibilityError, identity_payload, preflight_checkpoint
from spire_learn.neural.checkpoint_digest import (
    checkpoint_sha256, checkpoint_sha256_from_digests, checkpoint_sha256_of,
)
from spire_learn.neural.gym_contracts import (
    GYM_V1_2_8_CONTRACT, PINNED_CONTRACT, STANDARD_COMPACT_PRESET, EpochMismatchError,
)
from spire_learn.neural.policy_player import CheckpointPlayer, standard_ff_identity
from spire_learn.neural.run_record import Stage2Error
from tests.unit.test_neural_checkpoint import _metadata


ROOT = Path(__file__).resolve().parents[2]
OLD, NEW = "gym-1.2.4", "gym-1.2.9"
BOTH = f"{OLD}.*{NEW}|{NEW}.*{OLD}"
PAIR = f"from rules epoch {OLD} into {NEW}; expected {NEW}"
SOURCE_TEMPLATE = ROOT / "configs/neural/distill-gym-1.2.8/student-eval-template.toml"
TARGET_TEMPLATE = ROOT / "configs/neural/gym-1.2.9/student-eval-template.toml"
COMPACT = PINNED_CONTRACT.standard_compact_fingerprints[STANDARD_COMPACT_PRESET]
OLD_MAPPING = GYM_V1_2_8_CONTRACT.raw_mode_mappings_for_view(COMPACT)["standard-standalone"]
NEW_MAPPING = PINNED_CONTRACT.raw_mode_mappings_for_view(COMPACT)["standard-standalone"]
V125 = "731fca0e0341d80e7cf08a8be7a03be1fa32c3f1"
_real_import = builtins.__import__
REAL_RULED = ei.RULED_IMPORTS


class TorchReached(Exception):
    """A loader got past every check and reached torch."""


def _refuse_torch(name, *args, **kwargs):
    if name == "torch" or name.startswith("torch."):
        raise TorchReached(name)
    return _real_import(name, *args, **kwargs)


def _fail(what):
    def called(*args, **kwargs):
        raise AssertionError(f"{what} was called")
    return called


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_archive(path: Path, content: bytes) -> dict:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("model/data.bin", content)
    data = path.read_bytes()
    return {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def distill_state(step: int = 300) -> dict:
    return {"optimizer_step": step, "hyperparameter_id": "b" * 64,
            "rng_domains": ["policy", "minibatch", "curriculum", "controller"],
            "counters": {"optimizer_steps": step, "rows_seen": 10 * step, "policy_rows": 9 * step,
                         "value_rows": 8 * step},
            "update_id": f"step-{step}", "behavior_policy_version": step, "next_environment_seed_ordinal": 0,
            "next_decision_sequence": 0, "saved_inflight_record_count": 0}


def write_checkpoint(directory: Path, identity, *, weights: bytes = b"s1 weights", training: bool = True,
                     run_metadata: dict | None = None) -> Path:
    """A structurally valid checkpoint directory (real archives and payload hashes) declaring ``identity``."""
    directory.mkdir(parents=True)
    metadata = _metadata(identity=identity)
    metadata["payload_inventory"] = {"model.pt": write_archive(directory / "model.pt", weights)}
    if training:
        metadata["payload_inventory"]["training.pt"] = write_archive(directory / "training.pt", b"optimizer")
        metadata["training_state"] = distill_state()
    metadata["run_metadata"] = run_metadata or {"mode": "standard-standalone", "gym_revision": V125, "step": 300}
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=1))
    return directory


def write_student_source(root: Path, *, name: str = "s1-source") -> Path:
    """S1's shape: a complete distillation summary choosing ``checkpoint-best`` (plus a final checkpoint)."""
    identity = ei.template_identity(SOURCE_TEMPLATE)
    source = root / name
    write_checkpoint(source / "checkpoint-best", identity)
    write_checkpoint(source / "checkpoint-final", identity, weights=b"final weights")
    trained = {key: getattr(identity, key) for key in ("model_id", "features_id", "action_id", "objective_id")}
    summary = {"schema": "spire-learn-distill-train-summary-v1", "status": "complete",
               "identity": {**trained, "config_hashes": dict(identity.config_hashes)},
               "chosen": {"step": 300, "tied_steps": [], "regret": 0.1, "checkpoint": "/train/s1/checkpoint-best"},
               "final": {"step": 400, "checkpoint": "/train/s1/checkpoint-final"},
               "checkpoints": [{"step": 300, "checkpoint": "/train/s1/checkpoint-best"},
                               {"step": 400, "path": "/train/s1/checkpoint-final"}],
               "run_metadata": {"accepted_gym_revisions": [V125]}}
    (source / "summary.json").write_text(json.dumps(summary, indent=2))
    return source


def write_policy_source(root: Path, *, name: str = "policy-source") -> Path:
    """The repaired stage-2 policy's shape: an arch-v4 summary with the three hashed files beside it."""
    source = root / name
    source.mkdir(parents=True)
    (source / "config.toml").write_text("seed = 1\n")
    (source / "vocab.json").write_text(json.dumps({"schema": "vocab"}))
    (source / "checkpoint-best.pt").write_bytes(b"policy weights")
    (source / "train_log.jsonl").write_text("{}\n")  # not carried
    summary = {"schema": run_policy.SUMMARY_SCHEMA_V4, "architecture": run_policy.ARCHITECTURE_V4,
               "status": "complete", "chosen": {"checkpoint": "checkpoint-best.pt"},
               "hashes": {"config_sha256": sha(source / "config.toml"), "vocab_sha256": sha(source / "vocab.json"),
                          "checkpoint_sha256": sha(source / "checkpoint-best.pt")},
               "provenance": {"round": 8}}
    (source / "summary.json").write_text(json.dumps(summary, indent=2))
    return source


def ruled_for(name: str, source: Path) -> MappingProxyType:
    """``RULED_IMPORTS`` with ``name``'s source SHAs set to the fake source's real hashes (F6(ii))."""
    changes = {"source_summary_sha256": sha(source / "summary.json")}
    if ei.RULED_IMPORTS[name].kind == "student":
        changes["source_checkpoint_sha256"] = checkpoint_sha256(source / "checkpoint-best")["sha256"]
    return MappingProxyType({**ei.RULED_IMPORTS, name: dataclasses.replace(ei.RULED_IMPORTS[name], **changes)})


def pin_of(receipt: ei.Receipt) -> dict:
    """The ``PINNED_IMPORTS`` entry Step 6 will write for ``receipt``."""
    pin = {"receipt_sha256": receipt.sha256, "target_summary_sha256": receipt.document["target_summary_sha256"]}
    if receipt.document["target_checkpoint_sha256"] is not None:
        pin["target_checkpoint_sha256"] = receipt.document["target_checkpoint_sha256"]
    return pin


def pin_fixture_import(test: unittest.TestCase, root: Path, name: str = "s1") -> None:
    """Make the fixture student or run policy at ``root`` the pinned Ruling-1 import ``name`` for the rest of ``test``.

    For tests of other loader behaviour whose fixture is not a real import: the summary gains the import's
    ``rules_epoch`` and ``epoch_import`` marker, a receipt (with the real ruled source SHAs) is written over the
    directory's final files, and ``PINNED_IMPORTS`` holds it. A student's chosen checkpoint metadata gains only the
    import's marker and target mapping (the verified reader checks both markers), so a full checkpoint preflight still
    refuses it (that path is tested above with real imports). A gym-1.2.9 student is read only under the repository
    root: a fixture outside it gets its parent directory as the test root."""
    resolved = Path(root).resolve()
    if not resolved.is_relative_to(ei.repository_root()):
        test.enterContext(patch.object(ei, "_TEST_ROOT", resolved.parent))
    ruled = ei.RULED_IMPORTS[name]
    block = ei.epoch_import_block(name, ruled)
    path = root / "summary.json"
    summary = json.loads(path.read_text())
    summary.update(rules_epoch=ruled.target_epoch, epoch_import=block)
    path.write_text(json.dumps(summary))
    if ruled.kind == "student":
        metadata_path = root / ei.student_chosen_name(summary) / "metadata.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        metadata.setdefault("identity", {}).setdefault("accepted_raw_mode_mappings",
                                                       {"standard-standalone": NEW_MAPPING})
        metadata["parent_checkpoint"] = {"sha256": ruled.source_checkpoint_sha256, "rules_epoch": ruled.source_epoch,
                                         "epoch_import": block}
        metadata_path.write_text(json.dumps(metadata))
    (root / ei.RECEIPT_NAME).unlink(missing_ok=True)  # a fixture rewritten in place is pinned afresh
    document, receipt_sha = ei._write_receipt(root, name, ruled)
    pin = {"receipt_sha256": receipt_sha, "target_summary_sha256": document["target_summary_sha256"]}
    if document["target_checkpoint_sha256"] is not None:
        pin["target_checkpoint_sha256"] = document["target_checkpoint_sha256"]
    test.enterContext(patch.object(ei, "PINNED_IMPORTS", MappingProxyType({**ei.PINNED_IMPORTS, name: pin})))


class _Imports(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="epoch-import-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        # A gym-1.2.9 run policy is read only under the repository root: the fixtures' root stands in for it.
        self.enterContext(patch.object(ei, "_TEST_ROOT", self.root))

    def import_student(self, *, dest_name: str = "s1") -> tuple[Path, Path, ei.Receipt]:
        source = write_student_source(self.root, name=f"{dest_name}-source")
        with patch.object(ei, "RULED_IMPORTS", ruled_for("s1", source)):
            receipt = ei.import_student("s1", source, self.root / "out" / dest_name, PINNED_CONTRACT)
        return source, self.root / "out" / dest_name, receipt

    def import_policy(self, *, dest_name: str = "stage2-policy") -> tuple[Path, Path, ei.Receipt]:
        source = write_policy_source(self.root, name=f"{dest_name}-source")
        with patch.object(ei, "RULED_IMPORTS", ruled_for("stage2-policy", source)):
            receipt = ei.import_run_policy("stage2-policy", source, self.root / "out" / dest_name, NEW)
        return source, self.root / "out" / dest_name, receipt

    def pinned(self, **receipts):
        """Patch ``PINNED_IMPORTS`` (and the matching ``RULED_IMPORTS`` source SHAs) for the rest of the test."""
        ruled = dict(ei.RULED_IMPORTS)
        for name, receipt in receipts.items():
            document = receipt.document
            ruled[name] = dataclasses.replace(ruled[name], source_summary_sha256=document["source_summary_sha256"],
                                              source_checkpoint_sha256=document["source_checkpoint_sha256"])
        self.enterContext(patch.object(ei, "RULED_IMPORTS", MappingProxyType(ruled)))
        self.enterContext(patch.object(ei, "PINNED_IMPORTS",
                                       MappingProxyType({name: pin_of(r) for name, r in receipts.items()})))


class RulingTests(unittest.TestCase):
    def test_ruled_imports_are_exactly_ruling_1(self):
        self.assertEqual(ei.EPOCH_IMPORT_SCHEMA, "spire-learn-epoch-import-v1")
        self.assertEqual(ei.RECEIPT_SCHEMA, "spire-learn-epoch-import-receipt-v1")
        self.assertEqual(ei.RECEIPT_ONLY_EPOCHS, frozenset({NEW}))
        ruling = ("user Ruling 1, 2026-12-03: carry S1 and the repaired stage-2 policy into gym-1.2.9 as starting "
                  "weights, then re-baseline")
        self.assertEqual(dict(ei.RULED_IMPORTS), {
            "s1": ei.RuledImport(
                kind="student", source_epoch=OLD, target_epoch=NEW, ruling=ruling,
                source_summary_sha256="2140e04d32967c831b066d964835d52186faf300b78100f8864f876ecfe10c1c",
                source_checkpoint_sha256="dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6"),
            "stage2-policy": ei.RuledImport(
                kind="run-policy", source_epoch=OLD, target_epoch=NEW, ruling=ruling,
                source_summary_sha256="a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc"),
        })
        # The pins PR (Step 6): the receipts of the host imports at the code merge c415e65.
        self.assertEqual({name: dict(pin) for name, pin in ei.PINNED_IMPORTS.items()}, {
            "s1": {"receipt_sha256": "9c457ec9c517116aca33182ae0a4302208a58b4918df8795ecef7ec3391b02be",
                   "target_summary_sha256": "d83917db5633260fa7cbfbc1301c0e9e5964334664ccbbc77f24cc7561aafa0e",
                   "target_checkpoint_sha256": "b67d1cd76baf96cb2a1c5c448e4c9a8295c336f4e3b53d4dca96ec632bdb45da"},
            "stage2-policy": {
                "receipt_sha256": "e9789b8e57165c450c1fb3badd19143553b95174e9b5cf174a28e2c125d1ec45",
                "target_summary_sha256": "fa3ba7845d94b1e9e594e57dc64b10350090f677afde49e3044b57c5d74b4f39"},
        })

    def test_module_is_stdlib_only(self):
        code = ("import sys; import spire_learn.neural.epoch_import, spire_learn.neural.checkpoint_digest; "
                "heavy = sorted(m for m in ('numpy', 'torch', 'spire_lab') if m in sys.modules); print(heavy)")
        result = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path[:0] = ['{ROOT / 'src'}']; {code}"],
                                capture_output=True, text=True, check=True, timeout=60)
        self.assertEqual(result.stdout.strip(), "[]")

    def test_checkpoint_sha256_moved_not_copied(self):
        """F4: one implementation, re-exported by the labeller for its existing callers."""
        self.assertIs(label.checkpoint_sha256, checkpoint_sha256)

    def test_public_preflight_always_checks_loadability(self):
        """The importer's structural self-verification is a private validator; the public preflight has no way to
        skip the loadability check."""
        import inspect
        self.assertNotIn("structural_only", inspect.signature(preflight_checkpoint).parameters)
        identity = ei.template_identity(TARGET_TEMPLATE)
        with tempfile.TemporaryDirectory() as directory:
            # A gym-1.2.9 checkpoint is read only under the repository root, as a student's chosen checkpoint: the
            # temporary directory stands in for the root, so the refusal below is the trust boundary's.
            root = Path(directory).resolve()
            self.enterContext(patch.object(ei, "_TEST_ROOT", root))
            checkpoint = write_checkpoint(root / "student/checkpoint-best", identity, training=False)
            (root / "student/summary.json").write_text(json.dumps({"chosen": {"checkpoint": "checkpoint-best"}}))
            with self.assertRaises(TypeError):
                preflight_checkpoint(checkpoint, identity, purpose="evaluate", structural_only=True)
            checkpoint_module._structural_preflight(checkpoint, identity, purpose="evaluate")  # format and identity
            # The runtime path (the same checkpoint, full preflight) is the receipt-only refusal.
            with self.assertRaisesRegex(EpochMismatchError, f"not a pinned Ruling-1 import.*{NEW}.*{OLD}"):
                preflight_checkpoint(checkpoint, identity, purpose="evaluate")


class StudentImportTests(_Imports):
    def test_student_import_round_trip(self):
        source, dest, receipt = self.import_student()
        best, target = source / "checkpoint-best", dest / "checkpoint-best"
        self.assertEqual((target / "model.pt").read_bytes(), (best / "model.pt").read_bytes())
        self.assertEqual(sorted(path.name for path in target.iterdir()), ["metadata.json", "model.pt"])
        self.assertEqual(sorted(path.name for path in dest.iterdir()),
                         ["checkpoint-best", "epoch-import-receipt.json", "summary.json"])
        old, new = (json.loads((path / "metadata.json").read_text()) for path in (best, target))
        self.assertEqual(new["payload_inventory"], {"model.pt": old["payload_inventory"]["model.pt"]})
        self.assertIsNone(new["training_state"])
        block = {"schema": ei.EPOCH_IMPORT_SCHEMA, "name": "s1", "source_epoch": OLD, "target_epoch": NEW,
                 "ruling": ei.RULED_IMPORTS["s1"].ruling}
        self.assertEqual(new["parent_checkpoint"], {"sha256": checkpoint_sha256(best)["sha256"], "rules_epoch": OLD,
                                                    "epoch_import": block})
        # Only the mapping changed in the identity; tensors and run metadata are the source's.
        self.assertEqual(old["identity"]["accepted_raw_mode_mappings"], {"standard-standalone": OLD_MAPPING})
        self.assertEqual(new["identity"], {**old["identity"],
                                           "accepted_raw_mode_mappings": {"standard-standalone": NEW_MAPPING}})
        for key in ("schema_id", "model_tensors", "run_metadata"):
            self.assertEqual(new[key], old[key])
        summary = json.loads((dest / "summary.json").read_text())
        source_summary = json.loads((source / "summary.json").read_text())
        self.assertEqual(summary["rules_epoch"], NEW)
        self.assertEqual(summary["epoch_import"], block)
        self.assertEqual(summary["chosen"], {**source_summary["chosen"], "checkpoint": "checkpoint-best"})
        self.assertEqual(summary["final"], {"step": 400, "checkpoint": None})
        self.assertEqual(summary["checkpoints"], [{"step": 300, "checkpoint": None}, {"step": 400, "path": None}])
        self.assertEqual(summary["identity"]["accepted_raw_mode_mappings"], {"standard-standalone": NEW_MAPPING})
        self.assertEqual(receipt.path, dest / "epoch-import-receipt.json")
        self.assertEqual(receipt.sha256, sha(receipt.path))

        identity = ei.template_identity(TARGET_TEMPLATE)
        self.assertEqual(identity, full.student_model()[0])  # the pinned v1.2.9 template's identity
        # Runtime use is the full preflight (never structural_only): refused until PINNED_IMPORTS holds the receipt.
        with self.assertRaisesRegex(EpochMismatchError, "not a pinned Ruling-1 import"):
            preflight_checkpoint(target, identity, purpose="evaluate")
        with self.assertRaisesRegex(EpochMismatchError, "not a pinned Ruling-1 import"):
            full.resolve_student(str(dest))
        self.pinned(s1=receipt)
        for purpose in ("evaluate", "warm_start"):
            preflight_checkpoint(target, identity, purpose=purpose)
        # DISTILL-10X M2: in gym-1.2.9 the verified reader refuses resume on the raw path, before anything is read
        # (it replaced F2's order, where the state check of the model-only import ran first).
        with self.assertRaisesRegex(ei.NativeTrustError, "resume is refused"):
            preflight_checkpoint(target, identity, purpose="resume")
        with self.assertRaisesRegex(EpochMismatchError, "resume is refused"):
            ei.require_loadable("checkpoint", target, expected_epoch=NEW, purpose="resume")
        # The positive pin-site check moved from Task 1: the default student resolution, on the v1.2.9 template.
        record = full.resolve_student(str(dest))
        self.assertEqual(record["checkpoint"], str(target))
        self.assertEqual(record["training_summary_sha256"], receipt.document["target_summary_sha256"])
        declared = student_eval.check_template(TARGET_TEMPLATE, {"gym_revision": full.GYM_REVISION, "gpu_wait": {}})
        self.assertEqual(student_eval.load_student(dest, declared), record)
        # The imported student is still refused under its source epoch.
        with self.assertRaisesRegex(EpochMismatchError, BOTH):
            ei.require_loadable("student", dest, expected_epoch=OLD, purpose="evaluate")
        with self.assertRaisesRegex(CheckpointCompatibilityError, BOTH):
            preflight_checkpoint(target, ei.template_identity(SOURCE_TEMPLATE), purpose="evaluate")

    def test_receipt_is_acyclic(self):
        _, dest, receipt = self.import_student()
        document = json.loads(receipt.path.read_text())
        self.assertEqual(document, dict(receipt.document))
        self.assertEqual(document["target_checkpoint_sha256"], checkpoint_sha256(dest / "checkpoint-best")["sha256"])
        self.assertEqual(document["target_summary_sha256"], sha(dest / "summary.json"))
        self.assertEqual(document["target_files"], {
            "checkpoint-best/metadata.json": sha(dest / "checkpoint-best/metadata.json"),
            "checkpoint-best/model.pt": sha(dest / "checkpoint-best/model.pt"),
            "summary.json": sha(dest / "summary.json")})
        for key in ("schema", "name", "kind", "source_epoch", "target_epoch", "ruling", "source_summary_sha256",
                    "source_checkpoint_sha256"):
            self.assertIn(key, document)
        # The embedded provenance names only the sources and the target, never an output digest.
        for text in ((dest / "summary.json").read_text(), (dest / "checkpoint-best/metadata.json").read_text()):
            self.assertNotIn(document["target_checkpoint_sha256"], text)
            self.assertNotIn(document["target_summary_sha256"], text)
        receipt.path.write_text(receipt.path.read_text() + "\n")
        self.assertEqual(checkpoint_sha256(dest / "checkpoint-best")["sha256"], document["target_checkpoint_sha256"])
        self.assertEqual(sha(dest / "summary.json"), document["target_summary_sha256"])

    def test_import_refusals(self):
        _, dest, receipt = self.import_student()
        identity = ei.template_identity(TARGET_TEMPLATE)
        pristine = self.root / "pristine"
        shutil.copytree(dest, pristine)
        self.pinned(s1=receipt)

        def fresh() -> Path:
            shutil.rmtree(dest)
            shutil.copytree(pristine, dest)
            return dest

        def refused(error=EpochMismatchError, pattern=""):
            target = dest / "checkpoint-best"
            with self.assertRaisesRegex(error, pattern):
                preflight_checkpoint(target, identity, purpose="evaluate")
            with self.assertRaisesRegex(error, pattern):
                full.resolve_student(str(dest))

        for name, tamper in (
                ("model.pt", lambda d: write_archive(d / "checkpoint-best/model.pt", b"other weights")),
                ("metadata.json", lambda d: (d / "checkpoint-best/metadata.json").write_text(
                    (d / "checkpoint-best/metadata.json").read_text() + " ")),
                ("summary.json", lambda d: (d / "summary.json").write_text((d / "summary.json").read_text() + " "))):
            with self.subTest(tampered=name):
                tamper(fresh())
                with self.assertRaisesRegex(EpochMismatchError, BOTH):
                    full.resolve_student(str(dest))
                if name != "summary.json":
                    with self.assertRaisesRegex(EpochMismatchError, BOTH):
                        preflight_checkpoint(dest / "checkpoint-best", identity, purpose="evaluate")
                else:  # the checkpoint itself is intact, but its import tree no longer matches the receipt
                    with self.assertRaisesRegex(ei.EpochImportError, f"does not match its receipt.*{PAIR}"):
                        preflight_checkpoint(dest / "checkpoint-best", identity, purpose="evaluate")
        with self.subTest(receipt="missing"):
            (fresh() / ei.RECEIPT_NAME).unlink()
            refused(ei.EpochImportError, f"no receipt.*{PAIR}")
        with self.subTest(receipt="altered"):
            path = fresh() / ei.RECEIPT_NAME
            path.write_text(path.read_text().replace(NEW, "gym-1.2.10", 1))
            refused(ei.EpochImportError, f"pinned SHA-256.*{PAIR}")
        with self.subTest(file="added"):
            (fresh() / "checkpoint-best.extra").write_text("x")
            refused(ei.EpochImportError, f"does not match its receipt.*{PAIR}")
        with self.subTest(file="fifo"):  # a special entry is refused by type, never opened (it would block)
            os.mkfifo(fresh() / "pipe")
            refused(ei.EpochImportError, "pipe, which is not a regular file")
        with self.subTest(receipt=f"targets {OLD}"):
            path = fresh() / ei.RECEIPT_NAME
            document = json.loads(path.read_text())
            path.write_text(json.dumps({**document, "target_epoch": OLD}))
            with patch.object(ei, "PINNED_IMPORTS", MappingProxyType({"s1": {**pin_of(receipt),
                                                                              "receipt_sha256": sha(path)}})):
                refused(ei.EpochImportError, f"receipt targets rules epoch {OLD}, not {NEW}")
        fresh()

        # A hand-relabelled gym-1.2.4 checkpoint: the mapping edited to +gym-1.2.9, no epoch_import, a v1.2.5
        # training revision, and the rest of S1's shape (even a copied receipt beside it).
        relabelled = write_student_source(self.root, name="relabelled")
        metadata_path = relabelled / "checkpoint-best/metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["identity"]["accepted_raw_mode_mappings"] = {"standard-standalone": NEW_MAPPING}
        metadata_path.write_text(json.dumps(metadata))
        shutil.copy(dest / ei.RECEIPT_NAME, relabelled / ei.RECEIPT_NAME)
        self.assertEqual(metadata["run_metadata"]["gym_revision"], V125)
        with self.assertRaisesRegex(EpochMismatchError, f"not a pinned Ruling-1 import.*{NEW}.*{OLD}"):
            preflight_checkpoint(relabelled / "checkpoint-best", identity, purpose="evaluate")
        with self.assertRaisesRegex(EpochMismatchError, f"not a pinned Ruling-1 import.*{NEW}.*{OLD}"):
            full.resolve_student(str(relabelled))

        # Wrong source SHAs: the real ruled SHAs, which no fake source has.
        source = write_student_source(self.root, name="unruled")
        with patch.object(ei, "RULED_IMPORTS", REAL_RULED), \
                self.assertRaisesRegex(ei.EpochImportError, "is not the ruled s1 summary"):
            ei.import_student("s1", source, self.root / "out/unruled", PINNED_CONTRACT)
        changed = dataclasses.replace(ruled_for("s1", source)["s1"], source_checkpoint_sha256="0" * 64)
        with patch.object(ei, "RULED_IMPORTS", MappingProxyType({**ei.RULED_IMPORTS, "s1": changed})), \
                self.assertRaisesRegex(ei.EpochImportError, "is not the ruled s1 checkpoint"):
            ei.import_student("s1", source, self.root / "out/unruled", PINNED_CONTRACT)
        # A source summary that does not choose checkpoint-best.
        summary = json.loads((source / "summary.json").read_text())
        summary["chosen"]["checkpoint"] = "/train/s1/checkpoint-final"
        (source / "summary.json").write_text(json.dumps(summary))
        with patch.object(ei, "RULED_IMPORTS", ruled_for("s1", source)), \
                self.assertRaisesRegex(ei.EpochImportError, "checkpoint-best"):
            ei.import_student("s1", source, self.root / "out/unruled", PINNED_CONTRACT)
        self.assertFalse((self.root / "out/unruled").exists())
        # A third artifact (the S3-C1 student, any other run policy): never ruled, so never imported.
        for name in ("s3-c1", "s2-round0"):
            with self.subTest(third=name), self.assertRaisesRegex(ei.EpochImportError, "not a Ruling-1 import"):
                ei.import_student(name, source, self.root / "out/third", PINNED_CONTRACT)
            with self.subTest(third=name), self.assertRaisesRegex(ei.EpochImportError, "not a Ruling-1 import"):
                ei.import_run_policy(name, source, self.root / "out/third", NEW)
        # The wrong kind for a ruled name, and the wrong target epoch.
        with self.assertRaisesRegex(ei.EpochImportError, "run-policy"):
            ei.import_student("stage2-policy", source, self.root / "out/third", PINNED_CONTRACT)
        with self.assertRaisesRegex(ei.EpochImportError, f"targets {NEW}"):
            ei.import_student("s1", source, self.root / "out/third", GYM_V1_2_8_CONTRACT)
        self.assertFalse((self.root / "out/third").exists())
        # An existing dest.
        source = write_student_source(self.root, name="again")
        before = sorted(path.relative_to(dest).as_posix() for path in dest.rglob("*"))
        with patch.object(ei, "RULED_IMPORTS", ruled_for("s1", source)), \
                self.assertRaisesRegex(ei.EpochImportError, "already exists"):
            ei.import_student("s1", source, dest, PINNED_CONTRACT)
        self.assertEqual(sorted(path.relative_to(dest).as_posix() for path in dest.rglob("*")), before)

    def test_policy_refusals(self):
        _, dest, receipt = self.import_policy()
        # A policy directory whose checkpoint-best.pt differs from the summary's hash, under a valid summary.
        source = write_policy_source(self.root, name="swapped")
        ruled = ruled_for("stage2-policy", source)
        (source / "checkpoint-best.pt").write_bytes(b"other weights")
        with patch.object(ei, "RULED_IMPORTS", ruled), \
                self.assertRaisesRegex(ei.EpochImportError, "checkpoint-best.pt.*does not match"):
            ei.import_run_policy("stage2-policy", source, self.root / "out/swapped", NEW)
        self.assertFalse((self.root / "out/swapped").exists())
        # Wrong source SHAs, the wrong target epoch, an existing dest.
        source = write_policy_source(self.root, name="unruled")
        with self.assertRaisesRegex(ei.EpochImportError, "is not the ruled stage2-policy summary"):
            ei.import_run_policy("stage2-policy", source, self.root / "out/unruled", NEW)
        with patch.object(ei, "RULED_IMPORTS", ruled_for("stage2-policy", source)):
            with self.assertRaisesRegex(ei.EpochImportError, f"targets {NEW}"):
                ei.import_run_policy("stage2-policy", source, self.root / "out/unruled", OLD)
            with self.assertRaisesRegex(ei.EpochImportError, "already exists"):
                ei.import_run_policy("stage2-policy", source, dest, NEW)
        # Tampered import files (pinned): a copied file that the summary does not cover is caught by the receipt.
        self.pinned(**{"stage2-policy": receipt})
        target_sha = receipt.document["target_summary_sha256"]
        stage2_player.stage2_summary(dest, target_sha, expected_epoch=NEW)
        # The summary edited but still labelled gym-1.2.9, offered with the original pinned SHA: the verified reader
        # refuses it first (it is neither the import nor admitted); the caller's pin never sees other bytes.
        original = (dest / "summary.json").read_bytes()
        edited = json.loads(original)
        edited["provenance"]["round"] = 9
        (dest / "summary.json").write_text(json.dumps(edited))
        with self.assertRaisesRegex(EpochMismatchError, "not a pinned Ruling-1 import and not admitted"):
            stage2_player.stage2_summary(dest, target_sha, expected_epoch=NEW)
        # The pinned import offered under another pin: the refusal names the import's source epoch and the expected
        # epoch.
        (dest / "summary.json").write_bytes(original)
        with self.assertRaisesRegex(Stage2Error, f"rules epoch {NEW}; expected {NEW}; rules epoch {NEW} loads only "
                                                 f"the receipted Ruling-1 imports from {OLD}"):
            stage2_player.stage2_summary(dest, "0" * 64, expected_epoch=NEW)
        (dest / "summary.json").write_bytes(original)
        (dest / "train_log.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ei.EpochImportError, f"does not match its receipt.*{PAIR}"):
            stage2_player.stage2_summary(dest, target_sha, expected_epoch=NEW)
        (dest / "train_log.jsonl").unlink()
        (dest / "checkpoint-best.pt").write_bytes(b"other weights")
        with self.assertRaisesRegex(ei.EpochImportError, f"does not match its receipt.*{PAIR}"):
            stage2_player.stage2_summary(dest, target_sha, expected_epoch=NEW)


class DefaultEntryTests(_Imports):
    """The real default entry points refuse relabels and stripped imports; history still loads in its own epoch."""

    def full_run_checkpoint_player(self, checkpoint: Path, mapping: str):
        """``full_run_entry._resources`` for a ``checkpoint:`` combat player (the worker's load), with the Gym's
        descriptor, bridge and heuristic stubbed and torch faked: ``torch.load`` raises ``TorchReached``."""
        context = full.PlayContext(player_kind="checkpoint", teacher=None, checkpoint=str(checkpoint), mapping=mapping,
                                   priority_path=str(ROOT / full.PRIORITY_PATH), gym_revision="fake",
                                   rules_epoch=NEW)
        env = SimpleNamespace(combat_observation_spec=lambda: None, observation_spec=lambda: None)
        fake_torch = SimpleNamespace(get_num_threads=lambda: 1, get_num_interop_threads=lambda: 1,
                                     load=_fail_torch_load)
        with patch.dict(full._CACHE, clear=True), \
                patch.object(full, "compact_descriptor", return_value={"fingerprint": COMPACT}), \
                patch("spire_learn.neural.schema.parse_combat_descriptor", return_value=None), \
                patch("spire_learn.neural.compact_bridge.CompactBridge", return_value=None), \
                patch.object(full, "NoncombatHeuristic", return_value=None), \
                patch.object(full.CardPriority, "load", return_value=None), \
                patch.dict(sys.modules, {"torch": fake_torch}):
            return full._resources(context, env)

    def test_default_entries_refuse_relabels(self):
        model_config = label.MIXED_MODEL_CONFIG
        ppo = self.root / "ppo-checkpoint"
        old_identity = standard_ff_identity(model_config, OLD_MAPPING)
        write_checkpoint(ppo, dataclasses.replace(old_identity, config_hashes={**old_identity.config_hashes,
                                                                               "ppo": "a" * 64}),
                         run_metadata={"mode": "standard-standalone", "gym_revision": V125})
        metadata = json.loads((ppo / "metadata.json").read_text())
        metadata["training_state"]["counters"] = {"environment_actions": 1}  # a PPO state, not a distill one
        metadata["identity"]["objective_id"] = old_identity.objective_id
        (ppo / "metadata.json").write_text(json.dumps(metadata))
        # The same historical checkpoint still loads under a gym-1.2.4 config: it reaches torch.load.
        with self.assertRaises(TorchReached):
            self.full_run_checkpoint_player(ppo, OLD_MAPPING)
        preflight_checkpoint(ppo, old_identity, purpose="evaluate")
        # Hand-edited to +gym-1.2.9: refused by the full-run checkpoint: player before any model load (in gym-1.2.9 a
        # checkpoint is read as its student's chosen checkpoint, so it is given a summary that chooses it).
        relabelled = self.root / "ppo-relabelled/checkpoint-best"
        shutil.copytree(ppo, relabelled)
        (relabelled.parent / "summary.json").write_text(json.dumps({"chosen": {"checkpoint": "checkpoint-best"}}))
        metadata["identity"]["accepted_raw_mode_mappings"] = {"standard-standalone": NEW_MAPPING}
        (relabelled / "metadata.json").write_text(json.dumps(metadata))
        with self.assertRaisesRegex(EpochMismatchError, f"not a pinned Ruling-1 import.*{NEW}.*{OLD}"):
            self.full_run_checkpoint_player(relabelled, NEW_MAPPING)

        # The receipted student and policy, pinned, load; with epoch_import stripped they are refused.
        _, student, student_receipt = self.import_student()
        _, policy, policy_receipt = self.import_policy()
        self.pinned(s1=student_receipt, **{"stage2-policy": policy_receipt})
        full.resolve_student(str(student))
        policy_sha = policy_receipt.document["target_summary_sha256"]
        with patch.object(builtins, "__import__", _refuse_torch), self.assertRaises(TorchReached):
            run_policy.load_run_policy(policy, expected_epoch=NEW)
        spec = full.parse_noncombat_player(f"stage2:{policy},sha={policy_sha}")
        self.assertEqual(full._stage2_provenance(spec, None, 1, expected_epoch=NEW)["policy_summary_sha256"],
                         policy_sha)
        # A loader handed a summary that is not the file's is refused, even for the pinned import.
        summary = json.loads((policy / "summary.json").read_text())
        with patch.object(builtins, "__import__", _refuse_torch), \
                self.assertRaisesRegex(EpochMismatchError, "not the directory's summary.json"):
            run_policy._load_run_policy(policy, {**summary, "status": "edited"}, expected_epoch=NEW)

        metadata_path = student / "checkpoint-best/metadata.json"
        stripped = json.loads(metadata_path.read_text())
        stripped["parent_checkpoint"] = None
        metadata_path.write_text(json.dumps(stripped, indent=2))
        summary = json.loads((student / "summary.json").read_text())
        del summary["epoch_import"]
        (student / "summary.json").write_text(json.dumps(summary, indent=2))
        identity = ei.template_identity(TARGET_TEMPLATE)
        with self.assertRaisesRegex(EpochMismatchError, "not a pinned Ruling-1 import"):
            full.resolve_student(str(student))
        with self.assertRaisesRegex(EpochMismatchError, "not a pinned Ruling-1 import"):
            preflight_checkpoint(student / "checkpoint-best", identity, purpose="evaluate")
        with patch.dict(sys.modules, {"torch": SimpleNamespace(get_num_threads=lambda: 1,
                                                               get_num_interop_threads=lambda: 1,
                                                               load=_fail_torch_load)}), \
                self.assertRaisesRegex(EpochMismatchError, "not a pinned Ruling-1 import"):
            CheckpointPlayer(student / "checkpoint-best", None, seed=0, expected_identity=identity,
                             model_config=full.student_model()[1], deterministic=True)

        summary = json.loads((policy / "summary.json").read_text())
        del summary["epoch_import"]
        (policy / "summary.json").write_text(json.dumps(summary, indent=2))
        stripped_sha = sha(policy / "summary.json")
        with self.assertRaisesRegex(EpochMismatchError, "not a pinned Ruling-1 import"):
            stage2_player.stage2_summary(policy, stripped_sha, expected_epoch=NEW)
        spec = full.parse_noncombat_player(f"stage2:{policy},sha={stripped_sha}")
        with self.assertRaisesRegex(EpochMismatchError, "not a pinned Ruling-1 import"):
            full._stage2_provenance(spec, None, 1, expected_epoch=NEW)
        with patch.object(builtins, "__import__", _refuse_torch), \
                self.assertRaisesRegex(EpochMismatchError, "not a pinned Ruling-1 import"):
            run_policy.load_run_policy(policy, expected_epoch=NEW)

    def test_policy_import_round_trip(self):
        source, dest, receipt = self.import_policy()
        source_summary = json.loads((source / "summary.json").read_text())
        summary = json.loads((dest / "summary.json").read_text())
        self.assertEqual(summary["hashes"], source_summary["hashes"])
        self.assertEqual(summary, {**source_summary, "rules_epoch": NEW, "epoch_import": {
            "schema": ei.EPOCH_IMPORT_SCHEMA, "name": "stage2-policy", "source_epoch": OLD, "target_epoch": NEW,
            "ruling": ei.RULED_IMPORTS["stage2-policy"].ruling}})
        for name in ("config.toml", "vocab.json", "checkpoint-best.pt"):
            self.assertEqual((dest / name).read_bytes(), (source / name).read_bytes())
        self.assertEqual(sorted(path.name for path in dest.iterdir()),
                         ["checkpoint-best.pt", "config.toml", "epoch-import-receipt.json", "summary.json",
                          "vocab.json"])
        document = receipt.document
        self.assertEqual((document["kind"], document["target_checkpoint_sha256"], document["source_checkpoint_sha256"]),
                         ("run-policy", None, None))
        target_sha = document["target_summary_sha256"]
        self.assertEqual(target_sha, sha(dest / "summary.json"))
        with self.assertRaisesRegex(EpochMismatchError, "not a pinned Ruling-1 import"):
            stage2_player.stage2_summary(dest, target_sha, expected_epoch=NEW)
        self.pinned(**{"stage2-policy": receipt})
        self.assertEqual(stage2_player.stage2_summary(dest, target_sha, expected_epoch=NEW), summary)
        with self.assertRaisesRegex(EpochMismatchError, BOTH):
            stage2_player.stage2_summary(source, sha(source / "summary.json"), expected_epoch=NEW)
        # The intact archived summary offered under the new pin: a cross-epoch refusal naming both epochs.
        with self.assertRaisesRegex(EpochMismatchError, f"{OLD}, not {NEW}"):
            stage2_player.stage2_summary(source, target_sha, expected_epoch=NEW)
        spec = full.parse_noncombat_player(f"stage2:{source},sha={target_sha}")
        with self.assertRaisesRegex(EpochMismatchError, f"{OLD}, not {NEW}"):
            full._stage2_provenance(spec, None, 1, expected_epoch=NEW)
        with self.assertRaisesRegex(EpochMismatchError, BOTH):
            stage2_player.stage2_summary(dest, target_sha, expected_epoch=OLD)
        # The source still loads in its own epoch (it reaches torch).
        stage2_player.stage2_summary(source, sha(source / "summary.json"), expected_epoch=OLD)
        with patch.object(builtins, "__import__", _refuse_torch), self.assertRaises(TorchReached):
            run_policy.load_run_policy(source, expected_epoch=OLD)

    def test_publish_is_atomic(self):
        for stage in ("publish", "receipt", "self-verify"):
            with self.subTest(stage=stage):
                source = write_student_source(self.root, name=f"atomic-{stage}")
                dest = self.root / "out" / f"atomic-{stage}"
                seams = {"publish": (checkpoint_module, "_rename_directory_noreplace"),
                         "receipt": (ei, "_write_receipt"),
                         "self-verify": (checkpoint_module, "validate_checkpoint_metadata")}
                module, attribute = seams[stage]
                original = getattr(module, attribute)
                built = []

                def failing(*args, **kwargs):
                    partials = list(dest.parent.glob(f"{dest.name}.partial-*"))
                    if stage != "self-verify" or kwargs.get("purpose") == "warm_start":
                        built.extend(partials)
                        raise OSError("injected failure")
                    return original(*args, **kwargs)

                with patch.object(ei, "RULED_IMPORTS", ruled_for("s1", source)), \
                        patch.object(module, attribute, failing), self.assertRaisesRegex(OSError, "injected"):
                    ei.import_student("s1", source, dest, PINNED_CONTRACT)
                self.assertEqual([path.name for path in built], [f"{dest.name}.partial-{os.getpid()}"])
                self.assertFalse(dest.exists())
                self.assertEqual(list(dest.parent.glob(f"{dest.name}*")), [])


class ReverseRelabelTests(_Imports):
    """Historical admission refuses an artifact that records Ruling-1 import provenance, whatever its labels say, and
    takes a legacy student's epoch from its chosen checkpoint when the summary records none (review fix 1)."""

    def historical_template(self) -> dict:
        import tomllib
        revision = tomllib.loads(SOURCE_TEMPLATE.read_text())["environment"]["gym_revision"]
        return student_eval.check_template(SOURCE_TEMPLATE, {"gym_revision": revision, "gpu_wait": {}})

    def test_reverse_relabelled_policy_refused(self):
        source, dest, _ = self.import_policy()
        summary = json.loads((dest / "summary.json").read_text())
        summary["rules_epoch"] = OLD  # epoch_import (target gym-1.2.9) left intact
        (dest / "summary.json").write_text(json.dumps(summary))
        pattern = f"records a Ruling-1 import from rules epoch {OLD} into {NEW}, not an artifact of {OLD}"
        with patch.object(builtins, "__import__", _refuse_torch), self.assertRaisesRegex(EpochMismatchError, pattern):
            run_policy.load_run_policy(dest, expected_epoch=OLD)
        with self.assertRaisesRegex(EpochMismatchError, pattern):
            stage2_player.stage2_summary(dest, sha(dest / "summary.json"), expected_epoch=OLD)
        # The untouched source still loads in its own epoch.
        with patch.object(builtins, "__import__", _refuse_torch), self.assertRaises(TorchReached):
            run_policy.load_run_policy(source, expected_epoch=OLD)

    def test_reverse_relabelled_checkpoint_and_student_refused(self):
        source, dest, _ = self.import_student()
        old_identity = ei.template_identity(SOURCE_TEMPLATE)
        declared = self.historical_template()
        self.assertEqual(student_eval.load_student(source, declared)["checkpoint"], str(source / "checkpoint-best"))
        pattern = f"records a Ruling-1 import from rules epoch {OLD} into {NEW}, not an artifact of {OLD}"
        # The checkpoint's mapping edited back to +gym-1.2.4, its parent_checkpoint.epoch_import intact.
        metadata_path = dest / "checkpoint-best/metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["identity"]["accepted_raw_mode_mappings"] = {"standard-standalone": OLD_MAPPING}
        metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(EpochMismatchError, pattern):
            preflight_checkpoint(dest / "checkpoint-best", old_identity, purpose="evaluate")
        # Its summary made legacy-looking (no rules_epoch, epoch_import or mapping): the chosen checkpoint decides.
        summary = json.loads((dest / "summary.json").read_text())
        for key in ("rules_epoch", "epoch_import"):
            del summary[key]
        del summary["identity"]["accepted_raw_mode_mappings"]
        (dest / "summary.json").write_text(json.dumps(summary))
        with self.assertRaisesRegex(EpochMismatchError, pattern):
            student_eval.load_student(dest, declared)
        # The same legacy-looking summary over a checkpoint relabelled forward (no provenance at all): its derived
        # epoch is gym-1.2.9, not the requested gym-1.2.4.
        metadata["identity"]["accepted_raw_mode_mappings"] = {"standard-standalone": NEW_MAPPING}
        metadata["parent_checkpoint"] = None
        metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(EpochMismatchError, f"from rules epoch {NEW}, not {OLD}"):
            student_eval.load_student(dest, declared)
        # A legacy summary whose chosen checkpoint has no metadata records no epoch at all: refused, not assumed.
        metadata_path.unlink()
        with self.assertRaisesRegex(EpochMismatchError, f"records no rules epoch.*{OLD}"):
            student_eval.load_student(dest, declared)


class ImporterHardeningTests(_Imports):
    def test_s1_consumes_only_the_verified_source_snapshot(self):
        """Review fix 2: the metadata and model the importer consumes are bound to the ruled source inventory."""
        for stage in ("metadata", "model"):
            with self.subTest(changed=stage):
                source = write_student_source(self.root, name=f"snapshot-{stage}")
                dest = self.root / "out" / f"snapshot-{stage}"
                best = source / "checkpoint-best"
                if stage == "metadata":
                    original = checkpoint_module.preflight_checkpoint

                    def swap(*args, **kwargs):  # a structurally valid replacement after the digest was matched
                        result = original(*args, **kwargs)
                        metadata = json.loads((best / "metadata.json").read_text())
                        metadata["run_metadata"]["step"] = 301
                        (best / "metadata.json").write_text(json.dumps(metadata, indent=1))
                        return result

                    seam, pattern = patch.object(checkpoint_module, "preflight_checkpoint", swap), "changed after"
                else:
                    original_copy = ei._copy_new

                    def swap(source_file, destination):
                        if source_file.name == "model.pt":
                            write_archive(source_file, b"replacement weights")
                        return original_copy(source_file, destination)

                    seam, pattern = patch.object(ei, "_copy_new", swap), "copied model.pt is not the verified source"
                with patch.object(ei, "RULED_IMPORTS", ruled_for("s1", source)), seam, \
                        self.assertRaisesRegex(ei.EpochImportError, pattern):
                    ei.import_student("s1", source, dest, PINNED_CONTRACT)
                self.assertEqual(list(dest.parent.glob(f"{dest.name}*")), [])

    def test_unconfirmed_durability_is_reported_as_published(self):
        """Review fix 3: a parent fsync failure after the rename is a publication with unconfirmed durability."""
        original = checkpoint_module._fsync_directory
        for how in ("api", "entry"):
            with self.subTest(how=how):
                source = write_student_source(self.root, name=f"durable-{how}")
                dest = self.root / "out" / f"durable-{how}"

                def failing(path):
                    if Path(path) == dest.parent and dest.exists():
                        raise OSError("injected parent fsync failure")
                    return original(path)

                with patch.object(ei, "RULED_IMPORTS", ruled_for("s1", source)), \
                        patch.object(checkpoint_module, "_fsync_directory", failing):
                    if how == "api":
                        with self.assertRaises(ei.PublicationDurabilityError) as raised:
                            ei.import_student("s1", source, dest, PINNED_CONTRACT)
                        error = raised.exception
                        self.assertNotIsInstance(error, ValueError)  # not a refusal
                        self.assertEqual(error.path, dest)
                        self.assertIn("durability unconfirmed", str(error))
                        self.assertIn(f"--verify --name <name> --dest {dest} --receipt-sha {error.receipt_sha256}",
                                      str(error))
                        receipt_sha = error.receipt_sha256
                    else:
                        out, err = io.StringIO(), io.StringIO()
                        with redirect_stdout(out), redirect_stderr(err):
                            code = import_entry.main(["--name", "s1", "--source", str(source), "--dest", str(dest)])
                        self.assertEqual(code, 3)
                        printed = json.loads(out.getvalue())
                        self.assertEqual((printed["published"], printed["durability"]), (str(dest), "unconfirmed"))
                        self.assertNotIn("refused", err.getvalue())
                        receipt_sha = printed["receipt_sha256"]
                    self.assertTrue((dest / ei.RECEIPT_NAME).is_file())
                    self.assertEqual(list(dest.parent.glob(f"{dest.name}.partial-*")), [])
                    self.assertEqual(ei.verify_published("s1", dest, receipt_sha256=receipt_sha).sha256, receipt_sha)
                    out = io.StringIO()
                    with redirect_stdout(out):
                        self.assertEqual(import_entry.main(["--verify", "--name", "s1", "--dest", str(dest),
                                                            "--receipt-sha", receipt_sha]), 0)
                    self.assertEqual(json.loads(out.getvalue())["receipt_sha256"], receipt_sha)
                    # verify_published refuses a published tree that no longer matches its receipt.
                    (dest / "summary.json").write_text("{}")
                    with self.assertRaisesRegex(ei.EpochImportError, f"does not match its receipt.*{PAIR}"):
                        ei.verify_published("s1", dest, receipt_sha256=receipt_sha)

    def test_recovery_verification_needs_the_reported_receipt(self):
        """Review round 2: recovery verification is bound to the receipt SHA reported at publication, and requires the
        kind's exact artifact files, digests and markers."""
        _, student, student_receipt = self.import_student()
        _, policy, policy_receipt = self.import_policy()
        self.pinned(s1=student_receipt, **{"stage2-policy": policy_receipt})  # the fakes' source SHAs (F6(ii))
        for name, dest, receipt in (("s1", student, student_receipt), ("stage2-policy", policy, policy_receipt)):
            self.assertEqual(ei.verify_published(name, dest, receipt_sha256=receipt.sha256).document,
                             receipt.document)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):  # --verify without the reported SHA
            import_entry.main(["--verify", "--name", "s1", "--dest", str(student)])
        # A consistent replacement of both the payload and the receipt: self-consistent, but not the one reported.
        summary = json.loads((policy / "summary.json").read_text())
        summary["provenance"]["round"] = 9
        (policy / "summary.json").write_text(json.dumps(summary))
        (policy / ei.RECEIPT_NAME).unlink()
        _, replaced_sha = ei._write_receipt(policy, "stage2-policy", ei.RULED_IMPORTS["stage2-policy"])
        self.assertEqual(ei.verify_published("stage2-policy", policy, receipt_sha256=replaced_sha).sha256,
                         replaced_sha)  # only the reported SHA tells them apart
        with self.assertRaisesRegex(ei.EpochImportError, f"not the one reported at publication.*{PAIR}"):
            ei.verify_published("stage2-policy", policy, receipt_sha256=policy_receipt.sha256)
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = import_entry.main(["--verify", "--name", "stage2-policy", "--dest", str(policy),
                                      "--receipt-sha", policy_receipt.sha256])
        self.assertEqual(code, 2)
        self.assertIn("not the one reported at publication", err.getvalue())
        # An empty tree: a run-policy receipt with the ruled fields, no target files and no summary digest.
        empty = self.root / "out/empty-policy"
        empty.mkdir()
        ruled = ei.RULED_IMPORTS["stage2-policy"]
        document = {"schema": ei.RECEIPT_SCHEMA, "name": "stage2-policy", "kind": ruled.kind,
                    "source_epoch": ruled.source_epoch, "target_epoch": ruled.target_epoch, "ruling": ruled.ruling,
                    "source_summary_sha256": ruled.source_summary_sha256, "source_checkpoint_sha256": None,
                    "target_checkpoint_sha256": None, "target_files": {}}
        (empty / ei.RECEIPT_NAME).write_text(json.dumps(document))
        with self.assertRaisesRegex(ei.EpochImportError, f"does not list exactly the run-policy files.*{PAIR}"):
            ei.verify_published("stage2-policy", empty, receipt_sha256=sha(empty / ei.RECEIPT_NAME))
        # A student tree missing its model (receipt rewritten to match): not the kind's files.
        (student / "checkpoint-best/model.pt").unlink()
        (student / ei.RECEIPT_NAME).unlink()
        _, partial_sha = ei._write_receipt(student, "s1", ei.RULED_IMPORTS["s1"])
        with self.assertRaisesRegex(ei.EpochImportError, f"does not list exactly the student files.*{PAIR}"):
            ei.verify_published("s1", student, receipt_sha256=partial_sha)


class EntryTests(_Imports):
    def run_entry(self, *argv) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = import_entry.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_entry_imports_and_refuses(self):
        source = write_student_source(self.root)
        dest = self.root / "out/s1"
        code, _, err = self.run_entry("--name", "s3-c1", "--source", str(source), "--dest", str(dest))
        self.assertEqual(code, 2)
        self.assertIn("not a Ruling-1 import", err)
        code, _, err = self.run_entry("--name", "s1", "--source", str(source), "--dest", str(dest))
        self.assertEqual(code, 2)
        self.assertIn("is not the ruled s1 summary", err)
        self.assertFalse(dest.exists())
        with patch.object(ei, "RULED_IMPORTS", ruled_for("s1", source)):
            code, out, _ = self.run_entry("--name", "s1", "--source", str(source), "--dest", str(dest))
            self.assertEqual(code, 0)
            printed = json.loads(out)
            self.assertEqual(printed["receipt_sha256"], sha(dest / ei.RECEIPT_NAME))
            self.assertEqual(printed["receipt"], str(dest / ei.RECEIPT_NAME))
            self.assertEqual(printed["target_checkpoint_sha256"],
                             checkpoint_sha256(dest / "checkpoint-best")["sha256"])
            code, _, err = self.run_entry("--name", "s1", "--source", str(source), "--dest", str(dest))
            self.assertEqual(code, 2)
            self.assertIn("already exists", err)
        policy = write_policy_source(self.root)
        with patch.object(ei, "RULED_IMPORTS", ruled_for("stage2-policy", policy)):
            code, out, _ = self.run_entry("--name", "stage2-policy", "--source", str(policy),
                                          "--dest", str(self.root / "out/stage2-policy"))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["target_summary_sha256"], sha(self.root / "out/stage2-policy/summary.json"))


def pinned_imports_present(imports: Path) -> bool:
    """False only when the whole import tree is absent (a host without artifacts). If the tree exists, every pinned
    import's directory and receipt must exist: a partial publication fails, it never skips."""
    if not os.path.lexists(imports):
        return False
    missing = [name for name in ei.PINNED_IMPORTS if not (imports / name / ei.RECEIPT_NAME).is_file()]
    if missing:
        raise AssertionError(f"{imports} exists but the pinned imports {missing} are missing or have no receipt")
    return True


class PinsTests(unittest.TestCase):
    def test_pins_match_receipts(self):
        """The pinned receipts are the published imports' (Step 6). Skipped only when the whole
        ``epoch-import/gym-1.2.9`` tree is absent (it stays out of Git); if any of it exists, every import must be
        there and pass: each verifies against its pinned receipt SHA, loads through the default paths in gym-1.2.9,
        and is refused in gym-1.2.4."""
        imports = ROOT / ei.IMPORT_ROOT / NEW
        if not pinned_imports_present(imports):
            self.skipTest(f"no Ruling-1 import tree at {imports}")
        self.assertEqual(set(ei.PINNED_IMPORTS), set(ei.RULED_IMPORTS))
        for name, pin in ei.PINNED_IMPORTS.items():
            with self.subTest(name=name):
                ruled = ei.RULED_IMPORTS[name]
                document = ei.verify_published(name, imports / name, receipt_sha256=pin["receipt_sha256"]).document
                self.assertEqual(document["target_summary_sha256"], pin["target_summary_sha256"])
                self.assertEqual(document["target_checkpoint_sha256"], pin.get("target_checkpoint_sha256"))
                self.assertEqual((document["source_epoch"], document["target_epoch"], document["ruling"],
                                  document["source_summary_sha256"], document["source_checkpoint_sha256"]),
                                 (ruled.source_epoch, ruled.target_epoch, ruled.ruling, ruled.source_summary_sha256,
                                  ruled.source_checkpoint_sha256))
        s1, policy = imports / "s1", imports / "stage2-policy"
        record = full.resolve_student(str(s1))
        self.assertEqual((record["checkpoint"], record["training_summary_sha256"]),
                         (str(s1 / "checkpoint-best"), ei.PINNED_IMPORTS["s1"]["target_summary_sha256"]))
        identity = ei.template_identity(TARGET_TEMPLATE)
        for purpose in ("evaluate", "warm_start"):
            preflight_checkpoint(s1 / "checkpoint-best", identity, purpose=purpose)
        # DISTILL-10X M2: the verified reader refuses resume on the raw path, before anything is read.
        with self.assertRaisesRegex(ei.NativeTrustError, f"resume is refused in rules epoch {NEW}, which loads only "
                                                         f"the receipted Ruling-1 imports from {OLD}"):
            preflight_checkpoint(s1 / "checkpoint-best", identity, purpose="resume")
        policy_sha = ei.PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]
        self.assertEqual(stage2_player.stage2_summary(policy, policy_sha, expected_epoch=NEW)["rules_epoch"], NEW)
        with self.assertRaisesRegex(EpochMismatchError, BOTH):
            ei.require_loadable("student", s1, expected_epoch=OLD, purpose="evaluate")
        with self.assertRaisesRegex(EpochMismatchError, BOTH):
            stage2_player.stage2_summary(policy, policy_sha, expected_epoch=OLD)


    def test_partial_publication_fails_rather_than_skips(self):
        with tempfile.TemporaryDirectory() as directory:
            imports = Path(directory) / NEW
            self.assertFalse(pinned_imports_present(imports))  # no tree at all: the one skip case
            (imports / "s1").mkdir(parents=True)
            (imports / "s1" / ei.RECEIPT_NAME).write_text("{}")
            with self.assertRaisesRegex(AssertionError, r"\['stage2-policy'\] are missing"):
                pinned_imports_present(imports)
            (imports / "stage2-policy").mkdir()  # a directory without its receipt is still incomplete
            with self.assertRaisesRegex(AssertionError, r"\['stage2-policy'\] are missing"):
                pinned_imports_present(imports)
            (imports / "s1" / ei.RECEIPT_NAME).unlink()
            (imports / "stage2-policy" / ei.RECEIPT_NAME).write_text("{}")
            with self.assertRaisesRegex(AssertionError, r"\['s1'\] are missing"):
                pinned_imports_present(imports)
            (imports / "s1" / ei.RECEIPT_NAME).write_text("{}")
            self.assertTrue(pinned_imports_present(imports))  # present: then verify_published decides


class NativeBoundaryTests(_Imports):
    """RUN-SEARCH M1 Task 6: the registry epochs, the historical route, publication and the receipt-only checkpoints."""

    def test_registry_epochs(self):
        """Preflight ruling C2: gym-1.2.9 is the one registry epoch (Task 7 adds ``PG_REFERENCES``)."""
        self.assertEqual(ei.REGISTRY_EPOCHS, frozenset({NEW}))
        self.assertTrue(ei.REGISTRY_EPOCHS <= ei.RECEIPT_ONLY_EPOCHS)
        self.assertEqual(ei.REGISTRY_DIR, Path("artifacts/development/run-search-registry"))

    def test_historical_run_policy_loads_without_registry(self):
        source = write_policy_source(self.root)  # a gym-1.2.4 arch-v4 policy (no rules_epoch: legacy)
        summary_sha = sha(source / "summary.json")
        elsewhere = self.root / "another-root"
        elsewhere.mkdir()
        # No registry exists, none may be read, and the historical route has no repository-root rule.
        with patch.object(ei, "_TEST_ROOT", elsewhere), \
                patch.object(ei, "registry_entries", side_effect=_fail("registry_entries")), \
                patch.object(ei, "_read_registry", side_effect=_fail("_read_registry")):
            for purpose in ("evaluate", "warm_start", "resume"):
                with self.subTest(purpose=purpose):
                    files = ei.read_verified_run_policy(source, expected_epoch=OLD, purpose=purpose)
                    self.assertEqual((files.route, files.summary, files.checkpoint_name, files.checkpoint),
                                     ("historical", (source / "summary.json").read_bytes(), "checkpoint-best.pt",
                                      b"policy weights"))
                    ei.require_loadable("run-policy", source, expected_epoch=OLD, purpose=purpose)
            # The Stage-2 wrapper on its normal evaluate route, and the loader, which reaches torch.
            self.assertEqual(stage2_player.stage2_summary(source, summary_sha, expected_epoch=OLD)["provenance"],
                             {"round": 8})
            with patch.object(builtins, "__import__", _refuse_torch), self.assertRaises(TorchReached):
                run_policy.load_run_policy(source, expected_epoch=OLD)
            with patch.object(builtins, "__import__", _refuse_torch), self.assertRaises(TorchReached):
                stage2_player.load_stage2_policy(source, summary_sha, expected_epoch=OLD)
        stage2_player.load_stage2_policy.cache_clear()
        self.assertFalse(ei.registry_path(NEW).exists())
        # The same policy is still refused in gym-1.2.9, naming both epochs.
        with self.assertRaisesRegex(EpochMismatchError, f"{OLD}, not {NEW}"):
            ei.read_verified_run_policy(source, expected_epoch=NEW, purpose="evaluate")

    def test_publish_directory_removes_partial_on_failure(self):
        dest = self.root / "out" / "published"

        def no_partials() -> list:
            return list(dest.parent.glob(f"{dest.name}.partial-*"))

        def failing_build(partial: Path) -> None:
            (partial / "a.bin").write_bytes(b"a")
            raise OSError("injected build failure")

        def symlink_build(partial: Path) -> None:
            (partial / "a.bin").write_bytes(b"a")
            (partial / "link").symlink_to(partial / "a.bin")

        for name, build, seam, error in (
                ("build", failing_build, None, OSError),
                ("symlink", symlink_build, None, ValueError),
                ("rename", lambda partial: (partial / "a.bin").write_bytes(b"a"),
                 (checkpoint_module, "_rename_directory_noreplace"), OSError)):
            with self.subTest(stage=name):
                patcher = (patch.object(*seam, side_effect=OSError("injected rename failure")) if seam
                           else contextlib.nullcontext())
                with patcher, self.assertRaises(error):
                    ei.publish_directory(dest, build)
                self.assertFalse(dest.exists())
                self.assertEqual(no_partials(), [])
        # Success: the files, fsynced and renamed into place; an existing destination is refused before building.
        ei.publish_directory(dest, lambda partial: (partial / "sub").mkdir() or (partial / "sub/b.bin").write_bytes(b"b"))
        self.assertEqual((dest / "sub/b.bin").read_bytes(), b"b")
        self.assertEqual(no_partials(), [])
        with self.assertRaises(FileExistsError):
            ei.publish_directory(dest, _fail("build"))
        # A parent fsync failure after the rename: published, durability unconfirmed (not a refusal).
        later = self.root / "out" / "later"
        original = checkpoint_module._fsync_directory

        def failing_parent(path):
            if Path(path) == later.parent and later.exists():
                raise OSError("injected parent fsync failure")
            return original(path)

        with patch.object(checkpoint_module, "_fsync_directory", failing_parent), \
                self.assertRaises(ei.DirectoryDurabilityError) as raised:
            ei.publish_directory(later, lambda partial: (partial / "c.bin").write_bytes(b"c"))
        self.assertNotIsInstance(raised.exception, ValueError)
        self.assertEqual(raised.exception.path, later)
        self.assertEqual((later / "c.bin").read_bytes(), b"c")

    def test_save_refuses_registry_epoch_without_native(self):
        from spire_learn.neural.run_policy_features import EXTRA_FEATURES

        sizes = {"cards": 3}
        model = SimpleNamespace(value_outputs=3, vocab_sizes=sizes, state_dict=dict,
                                settings={"embed": 64, "hidden": 256, "layers": 2})
        vocab = SimpleNamespace(extra_features=EXTRA_FEATURES, sizes=sizes, to_json=lambda: {"sizes": sizes})

        class FakeTorch:
            __version__ = "fake"
            fail = False

            @classmethod
            def save(cls, payload, path):
                if cls.fail:
                    raise OSError("injected save failure")
                Path(path).write_bytes(json.dumps(sorted(payload)).encode())

        def save(name: str, epoch: str, **kwargs) -> dict:
            return run_policy.save_run_policy_v4(model, vocab, {}, self.root / name, rules_epoch=epoch,
                                                 provenance={"round": 9}, parents={}, **kwargs)

        # Refused before torch is imported and before anything is written.
        with patch.object(builtins, "__import__", _refuse_torch):
            for native in (None, {}, {1: "x"}):
                with self.subTest(native=native), self.assertRaisesRegex(run_policy.RunPolicyError, "native"):
                    save("refused", NEW, native=native)
        self.assertFalse((self.root / "refused").exists())
        with patch.dict(sys.modules, {"torch": FakeTorch}):
            summary = save("native", NEW, native={"writer": "pg", "job": "a1-r9.update.a1"})
            self.assertEqual(summary["native"], {"writer": "pg", "job": "a1-r9.update.a1"})
            self.assertEqual(json.loads((self.root / "native/summary.json").read_bytes()), summary)
            self.assertEqual(sorted(path.name for path in (self.root / "native").iterdir()),
                             ["checkpoint-best.pt", "config.toml", "summary.json", "vocab.json"])
            self.assertNotIn("native", save("historical", OLD))  # gym-1.2.4 needs none
            with self.assertRaises(FileExistsError):
                save("native", NEW, native={"writer": "pg"})
            FakeTorch.fail = True
            with self.assertRaisesRegex(OSError, "injected save failure"):
                save("failed", NEW, native={"writer": "pg"})
        self.assertFalse((self.root / "failed").exists())
        self.assertEqual(list(self.root.glob("failed.partial-*")), [])
        # The native block is descriptive only: the written policy is not loadable until admitted.
        with self.assertRaisesRegex(EpochMismatchError, "not admitted"):
            ei.read_verified_run_policy(self.root / "native", expected_epoch=NEW, purpose="evaluate")

    def test_combat_checkpoints_need_a_student_entry(self):
        from scripts.neural import native_registry

        identity = ei.template_identity(TARGET_TEMPLATE)
        directory = self.root / "artifacts/development/neural-combat/native-student"
        checkpoint = write_checkpoint(directory / "checkpoint-best", identity, training=False)
        (directory / "summary.json").write_text(json.dumps({"rules_epoch": NEW, "chosen": {
            "checkpoint": "checkpoint-best"}}))
        # A registry entry of another kind naming these directories admits nothing: only a student entry does
        # (DISTILL-10X M2), and the run-policy reader is never consulted.
        for path in (checkpoint, directory):
            native_registry._append_entry(NEW, {
                "kind": "run-policy", "scope": "production", "job": "fixture.ckpt.a1",
                "path": path.relative_to(self.root).as_posix(), "digests": {"summary.json": "1" * 64},
                "job_record_sha256": "2" * 64, "parent_sha256": "3" * 64, "depth": 1, "round": 9, "reward": None,
                "inputs": {"batch_seq": 1, "config_sha256": "4" * 64, "g_run": "5" * 40}})
        unadmitted = "not a pinned Ruling-1 import and not admitted"
        with patch.object(ei, "read_verified_run_policy", side_effect=_fail("read_verified_run_policy")):
            for purpose in ("evaluate", "warm_start"):
                with self.subTest(purpose=purpose):
                    with self.assertRaisesRegex(ei.NativeTrustError, unadmitted):
                        ei.require_loadable("checkpoint", checkpoint, expected_epoch=NEW, purpose=purpose)
                    with self.assertRaisesRegex(ei.NativeTrustError, unadmitted):
                        preflight_checkpoint(checkpoint, identity, purpose=purpose)
                    with self.assertRaisesRegex(ei.NativeTrustError, unadmitted):
                        ei.require_loadable("student", directory, expected_epoch=NEW, purpose=purpose)
            with self.assertRaisesRegex(EpochMismatchError, "resume is refused"):
                ei.require_loadable("checkpoint", checkpoint, expected_epoch=NEW, purpose="resume")


# DISTILL-10X M2 Task 2: native students. S1's pinned checkpoint digest is every admitted student's parent.
S1CK = ei.PINNED_IMPORTS["s1"]["target_checkpoint_sha256"]
NATIVE_STUDENT = "artifacts/development/neural-combat/distill/gym-1.2.9/distill-10x/train/dx2-train.fit.a1/train"
DATASET_SHA = "d" * 64


def write_native_student(root: Path, relative: str = NATIVE_STUDENT, *, chosen: str = "checkpoint-best") -> Path:
    """A trainer-shaped native gym-1.2.9 student under ``root``: a complete summary choosing ``chosen`` (by the
    trainer's absolute path), that checkpoint and a final one, and a train log."""
    identity = ei.template_identity(TARGET_TEMPLATE)
    student = root / relative
    write_checkpoint(student / chosen, identity)
    if chosen != "checkpoint-final":
        write_checkpoint(student / "checkpoint-final", identity, weights=b"final weights")
    (student / "train_log.jsonl").write_text("{}\n")
    trained = {key: getattr(identity, key) for key in ("model_id", "features_id", "action_id", "objective_id")}
    summary = {"schema": "spire-learn-distill-train-summary-v1", "status": "complete",
               "identity": {**trained, "config_hashes": dict(identity.config_hashes)},
               "chosen": {"step": 250, "checkpoint": str(student / chosen)},
               "final": {"step": 2625, "checkpoint": str(student / "checkpoint-final")},
               "run_metadata": {"config_file_sha256": ei.S1B_CONFIG_SHA256, "dataset_manifest_sha256": DATASET_SHA},
               "provenance": {"dataset_manifest_sha256": DATASET_SHA},
               "init_student": {"checkpoint_sha256": S1CK, "path": "/s1", "training_summary_sha256": "e" * 64}}
    (student / "summary.json").write_text(json.dumps(summary, indent=1))
    return student


def student_digests(student: Path, chosen: str = "checkpoint-best") -> dict:
    """The digests a student entry records: the summary and every file of the chosen checkpoint."""
    digests = {"summary.json": sha(student / "summary.json")}
    for path in sorted((student / chosen).iterdir()):
        digests[f"{chosen}/{path.name}"] = sha(path)
    return digests


def student_entry(root: Path, student: Path, **changes) -> dict:
    """A student entry for ``student`` (what ``native_registry.append_student`` would append)."""
    return {"kind": "student", "scope": "production", "job": "dx2-train.fit.a1",
            "path": student.relative_to(root).as_posix(),
            "digests": changes.pop("digests") if "digests" in changes else student_digests(student),
            "job_record_sha256": "2" * 64, "parent_sha256": S1CK,
            "inputs": {"config_sha256": ei.S1B_CONFIG_SHA256, "dataset_sha256": DATASET_SHA, "g_run": "5" * 40},
            **changes}


class NativeStudentTests(_Imports):
    """DISTILL-10X M2 Task 2: a native student entry, and the one verified student and checkpoint reader."""

    def setUp(self):
        super().setUp()
        self.enterContext(patch.dict(os.environ))
        os.environ.pop(ei.RUNNER_OUTPUT_ENV, None)

    def admit(self, student: Path, **changes) -> dict:
        from scripts.neural import native_registry

        return native_registry._append_entry(NEW, student_entry(self.root, student, **changes))

    def read(self, path, *, checkpoint: bool = False, purpose: str = "evaluate") -> ei.VerifiedStudentFiles:
        reader = ei.read_verified_checkpoint if checkpoint else ei.read_verified_student
        return reader(str(path), expected_epoch=NEW, purpose=purpose)

    def test_student_entry_shape(self):
        self.assertEqual(ei.NATIVE_STUDENT_CONFIGS, frozenset({ei.S1B_CONFIG_SHA256}))
        self.assertEqual(ei.S1B_CONFIG_SHA256, sha(ROOT / "configs/neural/distill-gym-1.2.9/s1b.toml"))
        self.assertIn("student", ei.REGISTRY_KINDS)
        self.assertEqual(ei.STUDENT_ENTRY_FIELDS, frozenset({
            "seq", "prev_sha256", "kind", "scope", "job", "path", "digests", "job_record_sha256", "parent_sha256",
            "inputs"}))
        self.assertEqual(ei.MAX_STUDENT_BYTES, 257 * 1024 * 1024)
        self.assertEqual(ei.MAX_STUDENT_BYTES,
                         checkpoint_module.MAX_CHECKPOINT_BYTES + checkpoint_module.MAX_METADATA_BYTES)
        student = write_native_student(self.root)

        def parse(entry: dict) -> tuple:
            line = ei.canonical_entry_line({"seq": 1, "prev_sha256": ei.ZERO_SHA256, **entry})
            return ei.parse_registry(line + b"\n", what="registry")

        good = student_entry(self.root, student)
        self.assertEqual(parse(good)[0]["kind"], "student")
        inputs = good["inputs"]
        smoke_config = sha(ROOT / "configs/neural/distill-gym-1.2.9/s1b-smoke.toml")
        for case, entry, pattern in (
                ("extra field", {**good, "round": 1}, "a student entry has exactly"),
                ("missing field", {key: value for key, value in good.items() if key != "inputs"},
                 "a student entry has exactly"),
                ("parent not S1CK", {**good, "parent_sha256": "3" * 64}, "parent_sha256 is not the S1 import"),
                ("unpinned config", {**good, "inputs": {**inputs, "config_sha256": "4" * 64}},
                 "not a pinned native student config"),
                ("the smoke config", {**good, "inputs": {**inputs, "config_sha256": smoke_config}},
                 "not a pinned native student config"),
                ("a list config", {**good, "inputs": {**inputs, "config_sha256": [ei.S1B_CONFIG_SHA256]}},
                 "not a pinned native student config"),
                ("an object config", {**good, "inputs": {**inputs, "config_sha256": {"sha": ei.S1B_CONFIG_SHA256}}},
                 "not a pinned native student config"),
                ("inputs without g_run", {**good, "inputs": {key: value for key, value in inputs.items()
                                                             if key != "g_run"}},
                 "inputs is exactly"),
                ("two chosen checkpoints", {**good, "digests": {**good["digests"], "checkpoint-final/model.pt": "5" * 64}},
                 "one chosen checkpoint"),
                ("no summary", {**good, "digests": {key: value for key, value in good["digests"].items()
                                                    if key != "summary.json"}}, "one chosen checkpoint"),
                ("an aliased path", {**good, "path": f"{good['path']}/../train"}, "plain repository-relative")):
            with self.subTest(case=case), self.assertRaisesRegex(ei.NativeTrustError, pattern):
                parse(entry)

    def test_native_student_routes(self):
        student = write_native_student(self.root)
        entry = self.admit(student)
        chosen = {name.removeprefix("checkpoint-best/"): digest for name, digest in entry["digests"].items()
                  if name.startswith("checkpoint-best/")}
        for checkpoint, path in ((False, student), (True, student / "checkpoint-best")):
            with self.subTest(checkpoint=checkpoint):
                files = self.read(path, checkpoint=checkpoint)
                self.assertEqual((files.route, files.entry["seq"], files.path, files.relative, files.chosen_name),
                                 ("admitted", entry["seq"], str(path), NATIVE_STUDENT, "checkpoint-best"))
                self.assertEqual(files.summary, (student / "summary.json").read_bytes())
                self.assertEqual(files.summary_sha256, entry["digests"]["summary.json"])
                self.assertEqual(dict(files.checkpoint), {child.name: child.read_bytes() for child in
                                                          (student / "checkpoint-best").iterdir()})
                self.assertEqual(files.checkpoint_sha256, checkpoint_sha256_from_digests(chosen))
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    files.route = "pinned"
        ei.require_loadable("student", str(student), expected_epoch=NEW, purpose="evaluate")
        ei.require_loadable("checkpoint", str(student / "checkpoint-best"), expected_epoch=NEW, purpose="evaluate")
        # A student whose summary chooses its final checkpoint is read through that one.
        final = write_native_student(self.root, f"{NATIVE_STUDENT}-final", chosen="checkpoint-final")
        self.admit(final, job="dx2-train.fit.a2", job_record_sha256="6" * 64,
                   digests=student_digests(final, "checkpoint-final"))
        self.assertEqual(self.read(final / "checkpoint-final", checkpoint=True).chosen_name, "checkpoint-final")
        with self.assertRaisesRegex(ei.NativeTrustError, "not its student's chosen checkpoint"):
            self.read(student / "checkpoint-final", checkpoint=True)

    def test_verified_digest_shapes(self):
        student = write_native_student(self.root)
        self.admit(student)
        files = self.read(student)
        directory = checkpoint_sha256(student / "checkpoint-best")
        self.assertEqual(files.checkpoint_digest, directory)
        self.assertEqual(set(files.checkpoint_digest), {"sha256", "files"})
        self.assertIsInstance(files.checkpoint_sha256, str)
        self.assertEqual(files.checkpoint_sha256, files.checkpoint_digest["sha256"])
        self.assertEqual(files.checkpoint_sha256, checkpoint_sha256_from_digests(directory["files"]))
        self.assertEqual(checkpoint_sha256_of(files.checkpoint), directory)

    def test_native_student_refusals(self):
        student = write_native_student(self.root)
        entry = self.admit(student)
        checkpoint = student / "checkpoint-best"
        text = str(student)
        sibling = write_native_student(self.root, NATIVE_STUDENT.replace("fit.a1", "fit.a2"))
        link = self.root / "artifacts/development/neural-combat/linked"
        link.symlink_to(student.parent)
        refusals = [
            ("warm_start", lambda: self.read(student, purpose="warm_start"), "evaluation only"),
            ("checkpoint warm_start", lambda: self.read(checkpoint, checkpoint=True, purpose="warm_start"),
             "evaluation only"),
            ("resume", lambda: self.read(student, purpose="resume"), "resume is refused"),
            ("unadmitted sibling", lambda: self.read(sibling), "not a pinned Ruling-1 import and not admitted"),
            ("//", lambda: self.read(text.replace("/train/", "//train/")), "aliased path"),
            ("/./", lambda: self.read(text.replace("/train/", "/./train/")), "aliased path"),
            ("..", lambda: self.read(f"{text}/../{student.name}"), "'..' components are refused"),
            ("trailing slash", lambda: self.read(f"{text}/"), "aliased path"),
            ("relative", lambda: self.read(NATIVE_STUDENT), "named by an absolute path"),
            ("symlinked component", lambda: self.read(link / student.name), "is a symlink"),
            ("checkpoint alias", lambda: self.read(f"{checkpoint}/", checkpoint=True), "aliased path"),
        ]
        for case, call, pattern in refusals:
            with self.subTest(case=case), self.assertRaisesRegex(ei.NativeTrustError, pattern):
                call()

        def changed(case: str, edit, undo, pattern: str = "not the admitted digests") -> None:
            edit()
            try:
                for reader in (lambda: self.read(student), lambda: self.read(checkpoint, checkpoint=True)):
                    with self.subTest(case=case), self.assertRaisesRegex(ei.NativeTrustError, pattern):
                        reader()
            finally:
                undo()
            self.assertEqual(self.read(student).route, "admitted")

        extra = checkpoint / "extra.bin"
        changed("extra file", lambda: extra.write_bytes(b"x"), extra.unlink)
        for name in ("summary.json", "checkpoint-best/model.pt"):
            original = (student / name).read_bytes()
            changed(f"changed {name}", lambda name=name: (student / name).write_bytes(original + b" "),
                    lambda name=name, original=original: (student / name).write_bytes(original))
        # Two matching entries, and a smoke-scope entry.
        from scripts.neural import native_registry

        native_registry._append_entry(NEW, student_entry(self.root, student, job="dx2-train.fit.a3"))
        with self.assertRaisesRegex(ei.NativeTrustError, "admitted more than once"):
            self.read(student)
        smoke = write_native_student(self.root, NATIVE_STUDENT.replace("train/dx2", "smoke/dx2"))
        self.admit(smoke, scope="smoke", job="dx2-smoke.fit.a1")
        with self.assertRaisesRegex(ei.NativeTrustError, "scope smoke"):
            self.read(smoke)
        self.assertEqual(entry["seq"], 1)

    def test_native_student_byte_allowance(self):
        """One oversized leaf, the last one included, is refused inside its read; the summary has its own cap."""
        student = write_native_student(self.root)
        self.admit(student)
        checkpoint = student / "checkpoint-best"
        names = sorted(path.name for path in checkpoint.iterdir())
        self.assertEqual(names[-1], "training.pt")
        sizes = {name: (checkpoint / name).stat().st_size for name in names}
        summary_size = (student / "summary.json").stat().st_size
        real_read = os.read
        for name in ("model.pt", names[-1]):
            with self.subTest(oversized=name):
                original = (checkpoint / name).read_bytes()
                (checkpoint / name).write_bytes(original + b"\0" * (3 << 20))
                before = summary_size + sum(sizes[other] for other in names if other < name)
                read = []

                def counting(fd, count, read=read):
                    data = real_read(fd, count)
                    read.append(len(data))
                    return data

                try:
                    with patch.object(ei, "MAX_STUDENT_BYTES", before + sizes[name]), \
                            patch("os.read", counting), \
                            self.assertRaisesRegex(ei.NativeTrustError, f"{name} exceeds"):
                        self.read(student)
                finally:
                    (checkpoint / name).write_bytes(original)
                self.assertLessEqual(sum(read), before + sizes[name] + 1)  # never read to EOF
                self.assertEqual(self.read(student).route, "admitted")
        # The allowance itself admits exactly the student's bytes.
        with patch.object(ei, "MAX_STUDENT_BYTES", summary_size + sum(sizes.values())):
            self.assertEqual(self.read(student).route, "admitted")
        # The summary over MAX_METADATA_BYTES, however large the allowance.
        summary = json.loads((student / "summary.json").read_bytes())
        summary["padding"] = "x" * checkpoint_module.MAX_METADATA_BYTES
        (student / "summary.json").write_text(json.dumps(summary))
        with self.assertRaisesRegex(ei.NativeTrustError, "summary.json exceeds"):
            self.read(student)

    def test_read_leaf_limit(self):
        directory = self.root / "leaf"
        directory.mkdir()
        (directory / "data").write_bytes(b"0123456789")
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            self.assertEqual(ei._read_leaf(fd, "data", "leaf"), b"0123456789")
            self.assertEqual(ei._read_leaf(fd, "data", "leaf", limit=10), b"0123456789")
            with self.assertRaisesRegex(ei.NativeTrustError, "data exceeds its 9-byte allowance"):
                ei._read_leaf(fd, "data", "leaf", limit=9)
        finally:
            os.close(fd)

    def test_pinned_s1_unchanged(self):
        _, dest, receipt = self.import_student()
        self.pinned(s1=receipt)
        pin = ei.PINNED_IMPORTS["s1"]
        # Only descriptor reads: no path read, tree walk or directory digest is used on this route.
        with patch.object(ei, "registry_entries", side_effect=_fail("registry_entries")), \
                patch.object(ei, "_tree_files", side_effect=_fail("_tree_files")), \
                patch.object(ei, "checkpoint_sha256", side_effect=_fail("checkpoint_sha256")), \
                patch.object(Path, "read_bytes", _fail("Path.read_bytes")), \
                patch.object(Path, "open", _fail("Path.open")):
            for checkpoint, path in ((False, dest), (True, dest / "checkpoint-best")):
                for purpose in ("evaluate", "warm_start"):
                    with self.subTest(checkpoint=checkpoint, purpose=purpose):
                        files = self.read(path, checkpoint=checkpoint, purpose=purpose)
                        self.assertEqual((files.route, files.entry, files.chosen_name),
                                         ("pinned", None, "checkpoint-best"))
                        self.assertEqual(files.summary_sha256, pin["target_summary_sha256"])
                        self.assertEqual(files.checkpoint_sha256, pin["target_checkpoint_sha256"])
                        ei.require_loadable("checkpoint" if checkpoint else "student", str(path),
                                            expected_epoch=NEW, purpose=purpose)
        for checkpoint, path in ((False, dest), (True, dest / "checkpoint-best")):
            with self.subTest(checkpoint=checkpoint, purpose="resume"), self.assertRaisesRegex(
                    ei.NativeTrustError, f"resume is refused in rules epoch {NEW}, which loads only the receipted "
                                         f"Ruling-1 imports from {OLD}, for evaluation and warm start"):
                self.read(path, checkpoint=checkpoint, purpose="resume")
        # The receipt spends the rest of the student's byte allowance: the exact total is accepted, one byte less is
        # refused inside the receipt read (the last file read), naming it.
        total = sum(path.stat().st_size for path in dest.rglob("*") if path.is_file())
        receipt_size = (dest / ei.RECEIPT_NAME).stat().st_size
        with patch.object(ei, "MAX_STUDENT_BYTES", total):
            self.assertEqual(self.read(dest).route, "pinned")
        for checkpoint, path in ((False, dest), (True, dest / "checkpoint-best")):
            with self.subTest(allowance=total - 1, checkpoint=checkpoint), \
                    patch.object(ei, "MAX_STUDENT_BYTES", total - 1), \
                    self.assertRaisesRegex(ei.NativeTrustError,
                                           f"{ei.RECEIPT_NAME} exceeds its {receipt_size - 1}-byte allowance"):
                self.read(path, checkpoint=checkpoint)
        # The receipt is the pinned file; a stray file is not in the receipted tree.
        stray = dest / "stray.json"
        stray.write_text("{}")
        with self.assertRaisesRegex(ei.EpochImportError, "stray.json added"):
            self.read(dest)
        stray.unlink()
        receipt_path = dest / ei.RECEIPT_NAME
        original = receipt_path.read_bytes()
        receipt_path.write_bytes(original + b" ")
        with self.assertRaisesRegex(ei.EpochImportError, "does not match its pinned SHA-256"):
            self.read(dest)
        receipt_path.write_bytes(original)
        # Both markers are checked in the bytes read: a re-receipted import without one is refused.
        ruled = ei.RULED_IMPORTS["s1"]
        for case, where, edit in (
                ("summary marker", dest / "summary.json", lambda document: document.pop("epoch_import")),
                ("checkpoint marker", dest / "checkpoint-best/metadata.json",
                 lambda document: document["parent_checkpoint"].update(epoch_import={"name": "other"}))):
            saved = where.read_bytes()
            document = json.loads(saved)
            edit(document)
            where.write_text(json.dumps(document))
            receipt_path.unlink()
            remade, remade_sha = ei._write_receipt(dest, "s1", ruled)
            with self.subTest(case=case), patch.object(ei, "PINNED_IMPORTS", MappingProxyType({"s1": {
                    "receipt_sha256": remade_sha, "target_summary_sha256": remade["target_summary_sha256"],
                    "target_checkpoint_sha256": remade["target_checkpoint_sha256"]}})), \
                    self.assertRaisesRegex(ei.EpochImportError, "does not carry the epoch_import marker"):
                self.read(dest)
            where.write_bytes(saved)
            receipt_path.unlink()
            receipt_path.write_bytes(original)
        self.assertEqual(self.read(dest).route, "pinned")


def _fail_torch_load(*args, **kwargs):
    raise TorchReached("torch.load")


if __name__ == "__main__":
    unittest.main()
