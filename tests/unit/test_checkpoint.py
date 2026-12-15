"""The checkpoint writer's own verification in a receipt-only epoch (DISTILL-10X M2, Task 1; stdlib only).

``save_checkpoint`` verifies its temporary directory with the private ``_structural_preflight`` (format, identity,
payloads and experimental trim), not the public loadability check: in gym-1.2.9 a trainer can publish a native
checkpoint, while every public load of it (``preflight_checkpoint``) is still refused until admission.

Torch is faked: the fake tensors satisfy ``_torch_tensor_info`` and the fake ``torch.save`` writes a real zip
archive, so the payload hashes and archive bounds are the real checks. Nothing here imports torch or numpy.
"""

from __future__ import annotations

import dataclasses
import hashlib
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
    CheckpointCompatibilityError, identity_payload, preflight_checkpoint, save_checkpoint,
)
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
        destination = self.save("checkpoint")
        self.assertEqual(sorted(path.name for path in destination.iterdir()),
                         ["metadata.json", "model.pt", "training.pt"])
        self.assertEqual(list(self.root.glob(".task6-checkpoint-*")), [])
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


if __name__ == "__main__":
    unittest.main()
