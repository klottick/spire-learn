"""The checkpoint writer's own verification in a receipt-only epoch (DISTILL-10X M2, Task 1; stdlib only).

``save_checkpoint`` verifies its temporary directory with the private ``_structural_preflight`` (format, identity,
payloads and experimental trim), not the public loadability check: in gym-1.2.9 a trainer can publish a native
checkpoint, while every public load of it (``preflight_checkpoint``) is still refused until admission.

Torch is faked: the fake tensors satisfy ``_torch_tensor_info`` and the fake ``torch.save`` writes a real zip
archive, so the payload hashes and archive bounds are the real checks. Nothing here imports torch or numpy.
"""

from __future__ import annotations

import builtins
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from spire_learn.neural import checkpoint as checkpoint_module
from spire_learn.neural import epoch_import as ei
from spire_learn.neural.checkpoint import (
    CheckpointCompatibilityError, identity_payload, load_checkpoint, preflight_checkpoint, save_checkpoint,
)
from spire_learn.neural.checkpoint_digest import checkpoint_sha256
from spire_learn.neural.gym_contracts import EpochMismatchError

ROOT = Path(__file__).resolve().parents[2]
TARGET_TEMPLATE = ROOT / "configs/neural/gym-1.2.9/student-eval-template.toml"
DISTILL_HASH = "b" * 64


class _FakeTensor:
    layout = "strided"
    is_quantized = False
    device = SimpleNamespace(type="cpu")
    dtype = "torch.float32"

    def __init__(self, *values: float):
        self.values = values
        self.shape = (len(values),)

    def numel(self) -> int:
        return len(self.values)

    def element_size(self) -> int:
        return 4


def _fake_save(value, stream) -> None:
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("archive/data.pkl", repr(value))


FAKE_TORCH = SimpleNamespace(Tensor=_FakeTensor, strided="strided", save=_fake_save)


def _identity():
    """The gym-1.2.9 student identity (the target template's), with a distill hash so resume metadata validates."""
    identity = ei.template_identity(TARGET_TEMPLATE)
    return dataclasses.replace(identity, config_hashes={**identity.config_hashes, "distill": DISTILL_HASH})


def _metadata(identity, **run_metadata) -> dict:
    return {
        "identity": identity_payload(identity),
        "run_metadata": {"operation": "distill-train", "step": 2, **run_metadata},
        "training_state": {
            "optimizer_step": 2, "hyperparameter_id": DISTILL_HASH,
            "rng_domains": ["policy", "minibatch", "curriculum", "controller"],
            "counters": {"optimizer_steps": 2, "rows_seen": 8, "policy_rows": 6, "value_rows": 5},
            "update_id": "step-2", "behavior_policy_version": 2, "next_environment_seed_ordinal": 0,
            "next_decision_sequence": 0, "saved_inflight_record_count": 0,
        },
        "parent_checkpoint": {"sha256": "c" * 64, "purpose": "warm_start"},
    }


class SavePublicationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.identity = _identity()
        self.assertEqual(ei.identity_epoch(self.identity.accepted_raw_mode_mappings), "gym-1.2.9")
        for patcher in (patch.dict(sys.modules, {"torch": FAKE_TORCH}),
                        patch.object(checkpoint_module, "_snapshot_tensor", lambda name, tensor, torch: tensor),
                        patch.object(checkpoint_module, "_tensor_sha256",
                                     lambda tensor, torch: hashlib.sha256(repr(tensor.values).encode()).hexdigest())):
            patcher.start()
            self.addCleanup(patcher.stop)

    def save(self, name: str, **run_metadata) -> Path:
        destination = self.root / name
        save_checkpoint(
            destination,
            policy=SimpleNamespace(state_dict=lambda: {"layer.weight": _FakeTensor(1.0, 2.0),
                                                       "layer.bias": _FakeTensor(0.5)}),
            optimizer=SimpleNamespace(state_dict=lambda: {"state": {}, "param_groups": [{"lr": 0.0003}]}),
            rng_state={domain: {"python": index} for index, domain in
                       enumerate(("policy", "minibatch", "curriculum", "controller"))},
            metadata=_metadata(self.identity, **run_metadata))
        return destination

    def test_save_publishes_in_receipt_only_epoch(self):
        # A gym-1.2.9 checkpoint is read only under the repository root, as its student's chosen checkpoint (Task 2):
        # the temporary root stands in for it, so the refusal below is admission's.
        self.enterContext(patch.object(ei, "_TEST_ROOT", self.root))
        (self.root / "student").mkdir()
        (self.root / "student/summary.json").write_text(json.dumps({"chosen": {"checkpoint": "checkpoint"}}))
        destination = self.save("student/checkpoint")
        self.assertEqual(sorted(path.name for path in destination.iterdir()),
                         ["metadata.json", "model.pt", "training.pt"])
        self.assertEqual(list(self.root.glob("student/.task6-checkpoint-*")), [])
        # The writer's verification passes for every purpose; it is format, identity and payloads only.
        verified = checkpoint_module._structural_preflight(destination, self.identity, purpose="resume")
        self.assertEqual(verified.metadata["parent_checkpoint"], {"sha256": "c" * 64, "purpose": "warm_start"})
        # Every public load guard still refuses the unadmitted native checkpoint.
        with self.assertRaisesRegex(EpochMismatchError, "not a pinned Ruling-1 import"):
            preflight_checkpoint(destination, self.identity, purpose="evaluate")
        with self.assertRaises(EpochMismatchError):
            preflight_checkpoint(destination, self.identity, purpose="resume")

    def test_save_keeps_trim_checks(self):
        calls = []
        real = checkpoint_module._structural_preflight

        def spy(*args, **kwargs):
            calls.append(kwargs)
            return real(*args, **kwargs)

        with patch.object(checkpoint_module, "_structural_preflight", spy):
            trimmed = self.save("trimmed", experimental_trim_compute=True)
            plain = self.save("plain")
        self.assertEqual(calls, [{"purpose": "resume", "experimental_trim_compute": True},
                                 {"purpose": "resume", "experimental_trim_compute": False}])
        # The writer's verification keeps the experimental-trim checks: a trimmed checkpoint needs a matching
        # profile training destination, never evaluation, and a trimmed destination never resumes a plain one.
        checkpoint_module._structural_preflight(trimmed, self.identity, purpose="resume",
                                                experimental_trim_compute=True)
        for path, purpose, experimental in ((trimmed, "resume", False), (trimmed, "evaluate", True),
                                            (plain, "resume", True)):
            with self.subTest(path=path.name, purpose=purpose, experimental=experimental), \
                    self.assertRaisesRegex(CheckpointCompatibilityError, "experimental_trim_compute"):
                checkpoint_module._structural_preflight(path, self.identity, purpose=purpose,
                                                        experimental_trim_compute=experimental)
        # A save whose own metadata fails the trim check publishes nothing.
        with patch.object(checkpoint_module, "_structural_preflight",
                          side_effect=CheckpointCompatibilityError("injected trim mismatch")), \
                self.assertRaisesRegex(CheckpointCompatibilityError, "injected trim mismatch"):
            self.save("refused")
        self.assertFalse((self.root / "refused").exists())
        self.assertEqual(list(self.root.glob(".task6-checkpoint-*")), [])


class VerifiedLoadTests(unittest.TestCase):
    """DISTILL-10X M2 Task 2: in gym-1.2.9 ``load_checkpoint`` loads the bytes ``read_verified_checkpoint`` read.

    Torch is faked: ``torch.load`` records its source and returns the saved fake tensors, so every metadata,
    inventory, size, SHA-256 and archive check is the real one, over the verified bytes."""

    STUDENT = "artifacts/development/neural-combat/distill/gym-1.2.9/distill-10x/train/dx2-train.fit.a1/train"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.identity = _identity()
        self.loads = []

        def load(source, *, map_location, weights_only):
            self.loads.append((source, map_location, weights_only))
            return {"layer.weight": _FakeTensor(1.0, 2.0), "layer.bias": _FakeTensor(0.5)}

        torch = SimpleNamespace(Tensor=_FakeTensor, strided="strided", save=_fake_save, load=load)
        self.enterContext(patch.object(ei, "_TEST_ROOT", self.root))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop(ei.RUNNER_OUTPUT_ENV, None)
        for patcher in (patch.dict(sys.modules, {"torch": torch}),
                        patch.object(checkpoint_module, "_snapshot_tensor", lambda name, tensor, torch: tensor),
                        patch.object(checkpoint_module, "_require_finite_tensor", lambda name, tensor, torch: None),
                        patch.object(checkpoint_module, "_tensor_sha256",
                                     lambda tensor, torch: hashlib.sha256(repr(tensor.values).encode()).hexdigest())):
            self.enterContext(patcher)

    def student(self, relative: str = STUDENT, *, job: str = "dx2-train.fit.a1", edit=None) -> Path:
        """A saved native checkpoint under an admitted student directory; ``edit(checkpoint)`` changes its files
        before admission."""
        from scripts.neural import native_registry

        student = self.root / relative
        student.mkdir(parents=True)
        checkpoint = student / "checkpoint-best"
        save_checkpoint(
            checkpoint,
            policy=SimpleNamespace(state_dict=lambda: {"layer.weight": _FakeTensor(1.0, 2.0),
                                                       "layer.bias": _FakeTensor(0.5)}),
            optimizer=SimpleNamespace(state_dict=lambda: {"state": {}, "param_groups": [{"lr": 0.0003}]}),
            rng_state={domain: {"python": index} for index, domain in
                       enumerate(("policy", "minibatch", "curriculum", "controller"))},
            metadata=_metadata(self.identity))
        if edit is not None:
            edit(checkpoint)
        (student / "summary.json").write_text(json.dumps({"status": "complete",
                                                          "chosen": {"checkpoint": str(checkpoint)}}))
        digests = {"summary.json": hashlib.sha256((student / "summary.json").read_bytes()).hexdigest()}
        for path in sorted(checkpoint.iterdir()):
            digests[f"checkpoint-best/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
        native_registry._append_entry("gym-1.2.9", {
            "kind": "student", "scope": "production", "job": job, "path": relative, "digests": digests,
            "job_record_sha256": "2" * 64, "parent_sha256": ei.PINNED_IMPORTS["s1"]["target_checkpoint_sha256"],
            "inputs": {"config_sha256": ei.S1B_CONFIG_SHA256, "dataset_sha256": "d" * 64, "g_run": "5" * 40}})
        return checkpoint

    def test_load_from_verified_bytes(self):
        checkpoint = self.student()
        digest = checkpoint_sha256(checkpoint)["sha256"]
        by_path = []
        real_open, real_os_open = io.open, os.open

        def opening(file, *args, **kwargs):
            if isinstance(file, (str, Path)) and os.fspath(file).endswith("model.pt"):
                by_path.append(os.fspath(file))
            return real_open(file, *args, **kwargs)

        def os_opening(path, flags, *args, **kwargs):
            if os.path.basename(os.fspath(path)) == "model.pt" and kwargs.get("dir_fd") is None:
                by_path.append(os.fspath(path))
            return real_os_open(path, flags, *args, **kwargs)

        with patch.object(builtins, "open", opening), patch.object(io, "open", opening), \
                patch("os.open", os_opening):
            loaded = load_checkpoint(str(checkpoint), self.identity, purpose="evaluate", device="cpu")
            again = load_checkpoint(str(checkpoint), self.identity, purpose="evaluate", device="cpu",
                                    expected_checkpoint_sha256=digest)
        self.assertEqual(by_path, [])  # model.pt was read once, by descriptor, and loaded from those bytes
        self.assertEqual(len(self.loads), 2)
        for source, map_location, weights_only in self.loads:
            self.assertIsInstance(source, io.BytesIO)
            self.assertEqual((map_location, weights_only), ("cpu", True))
            self.assertEqual(source.getvalue(), (checkpoint / "model.pt").read_bytes())
        self.assertEqual((loaded.checkpoint_sha256, again.checkpoint_sha256), (digest, digest))
        self.assertEqual(sorted(loaded.model_tensors), ["layer.bias", "layer.weight"])
        self.assertEqual(loaded.metadata["recovery"]["parent_checkpoint"], str(checkpoint))
        # A given expected digest the snapshot does not match is refused before torch.load.
        with self.assertRaisesRegex(ei.NativeTrustError, "not the expected checkpoint"):
            load_checkpoint(str(checkpoint), self.identity, purpose="evaluate", device="cpu",
                            expected_checkpoint_sha256="0" * 64)
        self.assertEqual(len(self.loads), 2)
        # Warm start and resume of an admitted native student are refused by the reader.
        for purpose in ("warm_start", "resume"):
            with self.subTest(purpose=purpose), self.assertRaises(ei.NativeTrustError):
                load_checkpoint(str(checkpoint), self.identity, purpose=purpose, device="cpu")
        # A payload changed after admission is refused before any tensor loads.
        (checkpoint / "model.pt").write_bytes((checkpoint / "model.pt").read_bytes() + b" ")
        with self.assertRaisesRegex(ei.NativeTrustError, "not the admitted digests"):
            load_checkpoint(str(checkpoint), self.identity, purpose="evaluate", device="cpu")
        self.assertEqual(len(self.loads), 2)

    def test_archive_bound_on_verified_bytes(self):
        def bomb(checkpoint: Path) -> None:
            """model.pt becomes a small deflated archive declaring 2 MiB; the inventory is updated to match."""
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("archive/data.pkl", b"\0" * (2 << 20))
            data = stream.getvalue()
            (checkpoint / "model.pt").write_bytes(data)
            metadata = json.loads((checkpoint / "metadata.json").read_bytes())
            metadata["payload_inventory"]["model.pt"] = {"size_bytes": len(data),
                                                         "sha256": hashlib.sha256(data).hexdigest()}
            (checkpoint / "metadata.json").write_text(json.dumps(metadata))

        checkpoint = self.student(edit=bomb)
        self.assertLess((checkpoint / "model.pt").stat().st_size, 1 << 20)
        with patch.object(checkpoint_module, "MAX_CHECKPOINT_BYTES", 1 << 20), \
                self.assertRaisesRegex(ValueError, "uncompressed tensor bytes exceed"):
            load_checkpoint(str(checkpoint), self.identity, purpose="evaluate", device="cpu")
        self.assertEqual(self.loads, [])
        self.assertEqual(preflight_checkpoint(str(checkpoint), self.identity, purpose="evaluate").purpose, "evaluate")


if __name__ == "__main__":
    unittest.main()
