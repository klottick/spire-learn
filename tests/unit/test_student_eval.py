"""``student_eval_entry.load_student`` in a registry epoch (DISTILL-10X M2, Task 3; stdlib only).

The student is read once by ``epoch_import.read_verified_student`` on the raw text, and the record is derived from
those bytes. ``NativeWorld`` is the shared fixture of the Task 3 consumer tests: a temporary repository root holding
admitted (or pinned) native students whose checkpoints really load through ``load_checkpoint`` and
``CheckpointPlayer``, with torch faked (``tests.unit.test_checkpoint``'s fake tensors and archives), so every
metadata, inventory, SHA-256 and archive check is the real one. Nothing here imports torch or numpy.
"""

from __future__ import annotations

import builtins
import contextlib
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

from scripts.neural import full_run_entry as full
from scripts.neural import student_eval_entry as student_eval
from spire_learn.neural import checkpoint as checkpoint_module
from spire_learn.neural import epoch_import as ei
from spire_learn.neural import policy_player
from spire_learn.neural.checkpoint import identity_payload, save_checkpoint
from spire_learn.neural.checkpoint_digest import checkpoint_sha256
from tests.unit.test_checkpoint import DISTILL_HASH, _FakeTensor, _fake_save, _metadata
from tests.unit.test_epoch_import import pin_fixture_import

STUDENT_RELATIVE = "artifacts/development/neural-combat/distill/gym-1.2.9/distill-10x/train/dx2-train.fit.a1/train"
TENSORS = {"layer.weight": (1.0, 2.0), "layer.bias": (0.5,)}


class _FakeGenerator:
    def __init__(self, device):
        self.device = device

    def manual_seed(self, seed):
        self.seed = seed


class FakePolicy:
    """What ``build_family_policy`` returns under the fixture: it records the tensors it was given."""

    def load_state_dict(self, state, strict):
        self.state, self.strict = state, strict

    def eval(self):
        return self

    def act(self, frames, *, generator, deterministic):
        (frame,) = frames
        legal = [index for index, flag in enumerate(frame.tensors["action_mask"].data) if flag]
        return [SimpleNamespace(original_action_index=legal[0])]


def student_identity():
    """The student-eval template's identity (three value heads), with a distill hash so the saved training metadata
    validates."""
    identity = full.student_model()[0]
    return dataclasses.replace(identity, config_hashes={**identity.config_hashes, "distill": DISTILL_HASH})


def template_declared() -> dict:
    """``check_template``'s declared identity of the student-eval template (what ``resolve_student`` passes)."""
    return student_eval.check_template(full.STUDENT_TEMPLATE, {"gym_revision": full.GYM_REVISION, "gpu_wait": {}})


class NativeWorld:
    """A temporary repository root (``epoch_import._TEST_ROOT``) for the rest of ``test``, its students and fake torch.

    ``loaded`` holds every ``LoadedCheckpoint`` ``load_checkpoint`` returned and ``loads`` its keyword arguments;
    ``built`` every ``CheckpointPlayer`` constructed (path, keyword arguments)."""

    def __init__(self, test: unittest.TestCase):
        temp = tempfile.TemporaryDirectory(prefix="native-student-")
        test.addCleanup(temp.cleanup)
        self.test, self.root = test, Path(temp.name).resolve()
        self.loaded, self.loads, self.built = [], [], []
        test.enterContext(patch.object(ei, "_TEST_ROOT", self.root))
        test.enterContext(patch.dict(os.environ))
        os.environ.pop(ei.RUNNER_OUTPUT_ENV, None)
        torch = SimpleNamespace(Tensor=_FakeTensor, strided="strided", save=_fake_save, Generator=_FakeGenerator,
                                load=lambda source, *, map_location, weights_only: {
                                    name: _FakeTensor(*values) for name, values in TENSORS.items()})
        test.enterContext(patch.dict(sys.modules, {"torch": torch}))
        for name, value in (("_snapshot_tensor", lambda name, tensor, torch: tensor),
                            ("_require_finite_tensor", lambda name, tensor, torch: None),
                            ("_tensor_sha256",
                             lambda tensor, torch: hashlib.sha256(repr(tensor.values).encode()).hexdigest())):
            test.enterContext(patch.object(checkpoint_module, name, value))
        real_load, real_init = checkpoint_module.load_checkpoint, policy_player.CheckpointPlayer.__init__

        def load(*args, **kwargs):
            self.loads.append(kwargs)
            loaded = real_load(*args, **kwargs)
            self.loaded.append(loaded)
            return loaded

        def init(player, path, schema, **kwargs):
            self.built.append((path, kwargs))
            real_init(player, path, schema, **kwargs)

        test.enterContext(patch.object(checkpoint_module, "load_checkpoint", load))
        test.enterContext(patch.object(policy_player.CheckpointPlayer, "__init__", init))
        test.enterContext(patch.object(policy_player, "pin_torch_threads", lambda torch: None))
        test.enterContext(patch.object(policy_player, "build_family_policy", lambda *args, **kwargs: FakePolicy()))

    def student(self, relative: str = STUDENT_RELATIVE, *, identity=None, route: str = "admitted") -> Path:
        """A finished distillation output at ``root/relative`` choosing ``checkpoint-best``, a saved checkpoint that
        declares ``identity`` (default the student template's), admitted to the gym-1.2.9 registry (``route``
        ``admitted``), pinned as the S1 import (``pinned``) or neither (``none``)."""
        from scripts.neural import native_registry

        identity = student_identity() if identity is None else identity
        directory = self.root / relative
        directory.mkdir(parents=True)
        checkpoint = directory / "checkpoint-best"
        save_checkpoint(
            checkpoint,
            policy=SimpleNamespace(state_dict=lambda: {name: _FakeTensor(*values) for name, values in TENSORS.items()}),
            optimizer=SimpleNamespace(state_dict=lambda: {"state": {}, "param_groups": [{"lr": 0.0003}]}),
            rng_state={domain: {"python": index} for index, domain in
                       enumerate(("policy", "minibatch", "curriculum", "controller"))},
            metadata=_metadata(identity))
        payload = identity_payload(identity)
        summary = {"schema": student_eval.DISTILL_SUMMARY_SCHEMA, "status": "complete",
                   "identity": {key: payload[key] for key in ("model_id", "features_id", "action_id", "objective_id",
                                                              "config_hashes")},
                   "chosen": {"checkpoint": str(checkpoint), "step": 7, "tied_steps": [7]}, "final": {"step": 9}}
        (directory / "summary.json").write_text(json.dumps(summary))
        if route == "pinned":
            pin_fixture_import(self.test, directory)
        elif route == "admitted":
            digests = {"summary.json": hashlib.sha256((directory / "summary.json").read_bytes()).hexdigest()}
            for path in sorted(checkpoint.iterdir()):
                digests[f"checkpoint-best/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
            native_registry._append_entry("gym-1.2.9", {
                "kind": "student", "scope": "production", "job": "dx2-train.fit.a1", "path": relative,
                "digests": digests, "job_record_sha256": "2" * 64,
                "parent_sha256": ei.PINNED_IMPORTS["s1"]["target_checkpoint_sha256"],
                "inputs": {"config_sha256": ei.S1B_CONFIG_SHA256, "dataset_sha256": "d" * 64, "g_run": "5" * 40}})
        return directory

    def aliases(self, directory: Path) -> dict[str, str]:
        return aliases(directory, self.root)


def aliases(directory: Path, root: Path) -> dict[str, str]:
    """Spellings of ``directory`` a registry-epoch reader must refuse, never normalise: ``//``, ``/./``, ``..``, a
    trailing slash and a symlinked component (a link in ``root``, under the repository root, to ``directory``'s
    parent)."""
    link = root / f"link-{len(list(root.glob('link-*')))}"
    link.symlink_to(directory.parent, target_is_directory=True)
    parent, name = str(directory.parent), directory.name
    return {"double slash": f"{parent}//{name}", "dot": f"{parent}/./{name}", "dotdot": f"{directory}/../{name}",
            "trailing slash": f"{directory}/", "symlink": f"{link}/{name}"}


@contextlib.contextmanager
def reader_spy(name: str = "read_verified_student"):
    """Record the raw argument of every ``epoch_import.<name>`` call (the real reader still runs)."""
    seen = []
    real = getattr(ei, name)

    def spy(path, **kwargs):
        seen.append(path)
        return real(path, **kwargs)

    with patch.object(ei, name, spy):
        yield seen


@contextlib.contextmanager
def open_spy(under: Path, events: list):
    """Record (kind, path) for every path-named ``os.open``, ``open``, ``Path.open`` or ``Path.read_bytes`` of a path
    under ``under`` (descriptor-relative ``os.open`` calls, which name no path, are the readers' own)."""
    real_os_open, real_open, real_read_bytes = os.open, builtins.open, Path.read_bytes
    prefix = os.fspath(under)

    def mine(path) -> bool:
        return isinstance(path, (str, os.PathLike)) and os.fspath(path).startswith(prefix)

    def os_opening(path, flags, *args, **kwargs):
        if kwargs.get("dir_fd") is None and mine(path):
            events.append(("os.open", os.fspath(path)))
        return real_os_open(path, flags, *args, **kwargs)

    def opening(file, *args, **kwargs):
        if mine(file):
            events.append(("open", os.fspath(file)))
        return real_open(file, *args, **kwargs)

    def read_bytes(path):
        if mine(path):
            events.append(("read_bytes", os.fspath(path)))
        return real_read_bytes(path)

    with patch("os.open", os_opening), patch.object(builtins, "open", opening), patch.object(io, "open", opening), \
            patch.object(Path, "read_bytes", read_bytes):
        yield events


class LoadStudentTests(unittest.TestCase):
    def setUp(self):
        self.world = NativeWorld(self)
        self.declared = template_declared()

    def test_load_student_verifies_before_reading(self):
        student = self.world.student()
        events = []
        real = ei.read_verified_student

        def reader(path, **kwargs):
            events.append(("reader", path, kwargs))
            return real(path, **kwargs)

        with patch.object(ei, "read_verified_student", reader), open_spy(student, events):
            record = student_eval.load_student(str(student), self.declared)
        # The first act is the verified read of the raw text; nothing under the student is path-opened at all (the
        # reader reaches it from the root's descriptor).
        self.assertEqual(events, [("reader", str(student), {"expected_epoch": "gym-1.2.9", "purpose": "evaluate"})])
        digest = checkpoint_sha256(student / "checkpoint-best")
        self.assertEqual(record["checkpoint_sha256"], digest["sha256"])
        self.assertEqual(record["checkpoint_digest"], digest)
        self.assertEqual(set(record["checkpoint_digest"]), {"sha256", "files"})
        self.assertEqual(record["training_summary_sha256"],
                         hashlib.sha256((student / "summary.json").read_bytes()).hexdigest())
        self.assertEqual((record["training_output"], record["checkpoint"]),
                         (str(student), f"{student}/checkpoint-best"))
        self.assertEqual((record["chosen_step"], record["chosen_name"], record["tied_steps"], record["final_step"]),
                         (7, "checkpoint-best", [7], 9))
        self.assertEqual(record["admission"], {"route": "admitted", "seq": 1, "scope": "production"})
        # An admitted student is for evaluation only; warm start is the pinned import's.
        with self.assertRaisesRegex(ei.NativeTrustError, "evaluation only"):
            student_eval.load_student(str(student), self.declared, purpose="warm_start")
        # An alias opens nothing under the root: the reader refuses its raw text before any open.
        for name, alias in self.world.aliases(student).items():
            opened = []
            with self.subTest(alias=name), reader_spy() as seen, open_spy(self.world.root, opened), \
                    self.assertRaises(ei.NativeTrustError):
                student_eval.load_student(alias, self.declared)
            self.assertEqual((seen, opened), ([alias], []))

    def test_pinned_import_record(self):
        student = self.world.student("artifacts/development/neural-combat/epoch-import/gym-1.2.9/s1", route="pinned")
        record = student_eval.load_student(str(student), self.declared)
        self.assertEqual(record["admission"], {"route": "pinned", "seq": None, "scope": None})
        self.assertEqual(record["checkpoint_sha256"], checkpoint_sha256(student / "checkpoint-best")["sha256"])
        warm = student_eval.load_student(str(student), self.declared, purpose="warm_start")
        self.assertEqual(warm["checkpoint_sha256"], record["checkpoint_sha256"])

    def test_summary_checks_run_on_the_verified_bytes(self):
        student = self.world.student(route="none")
        summary = json.loads((student / "summary.json").read_text())
        summary["status"] = "running"
        (student / "summary.json").write_text(json.dumps(summary))
        # Neither pinned nor admitted: the reader refuses before any summary check.
        with self.assertRaisesRegex(ei.NativeTrustError, "not admitted"):
            student_eval.load_student(str(student), self.declared)
        other = self.world.student("artifacts/other/train", identity=dataclasses.replace(
            student_identity(), model_id="spire-learn-other-model-v1"))
        with self.assertRaisesRegex(ValueError, "model_id"):
            student_eval.load_student(str(other), self.declared)

    def test_cli_paths_refuse_aliases(self):
        """``--student`` reaches the reader verbatim through the actual parser and ``main``."""
        student = self.world.student()
        plan = {"template": str(full.STUDENT_TEMPLATE), "gym_revision": full.GYM_REVISION, "gpu_wait": {}}
        output = self.world.root / "eval-out"
        for name, alias in self.world.aliases(student).items():
            with self.subTest(alias=name), reader_spy() as seen, \
                    patch.object(student_eval, "load_plan", return_value=plan), \
                    patch("scripts.neural.baseline_entry._validate_runner_contract"), \
                    patch.object(student_eval, "run_student_eval", side_effect=AssertionError("evaluation ran")), \
                    contextlib.redirect_stderr(io.StringIO()) as stderr:
                code = student_eval.main(["--plan", "/plan.json", "--student", alias, "--output", str(output),
                                          "--root", str(self.world.root)])
            self.assertEqual((code, seen), (2, [alias]))
            self.assertIn(alias, stderr.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(student_eval.main(["--plan", "p.json", "--student", "relative/train", "--output",
                                                str(output), "--root", str(self.world.root)]), 2)
        self.assertIn("--student must be an absolute path", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
