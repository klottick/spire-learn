"""distill_train_entry: the GPU gate, argument parsing, output checks and summary assembly (stdlib fakes)."""

from __future__ import annotations

import argparse
import contextlib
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

from scripts.neural import distill_train_entry as entry

ROOT = Path(__file__).resolve().parents[2]


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def gate(settings, free, *, device="cuda:0", journal=None):
    clock = FakeClock()
    readings = iter(free)
    released = []
    kwargs = {} if journal is None else {"journal": journal}
    instance = entry.GpuGate(settings, device=device, free_bytes=lambda: next(readings),
                             release=lambda: released.append(True), sleep=clock.sleep, clock=clock, **kwargs)
    return instance, clock, released


class GpuGateTests(unittest.TestCase):
    def test_waits_until_free_and_records_events(self):
        events = []
        instance, clock, released = gate((100, 5, 60), [10, 20, 150], journal=events.append)
        instance.wait("eval-2")
        self.assertEqual(instance.waited_seconds, 10.0)
        self.assertEqual([event["event"] for event in events], ["gpu_wait", "gpu_resumed"])
        self.assertEqual(events[0], {"event": "gpu_wait", "stage": "eval-2", "free_bytes": 10, "min_free_bytes": 100})
        self.assertEqual(events[1]["waited_seconds"], 10.0)
        self.assertEqual(instance.events, events)
        instance.release()
        self.assertEqual(released, [True])

    def test_no_wait_when_free(self):
        instance, clock, _ = gate((100, 5, 60), [500])
        instance.wait("train-start")
        self.assertEqual((instance.waited_seconds, instance.events, clock.now), (0.0, [], 100.0))

    def test_exhaustion_and_cumulative_cap(self):
        # The first wait uses 20 s of the 30 s cap; the second runs out after 10 more.
        instance, clock, _ = gate((100, 10, 30), [0, 0, 200, 0, 0, 0, 0])
        instance.wait("qualify")
        self.assertEqual(instance.waited_seconds, 20.0)
        with self.assertRaises(entry.GpuWaitExhausted):
            instance.wait("eval-4")
        self.assertEqual(instance.waited_seconds, 30.0)
        self.assertEqual(instance.events[-1]["event"], "gpu_wait_exhausted")
        self.assertEqual(instance.events[-1]["stage"], "eval-4")

    def test_inactive_on_cpu_or_without_settings(self):
        for settings, device in (((100, 5, 60), "cpu"), (None, "cuda:0")):
            with self.subTest(device=device):
                instance, _, released = gate(settings, [], device=device)
                instance.wait("qualify")  # would raise StopIteration if it polled
                instance.release()
                self.assertEqual((instance.waited_seconds, instance.events, released), (0.0, [], []))

    def test_journal_attached_later_replays_earlier_events(self):
        instance, _, _ = gate((100, 5, 60), [0, 150, 0, 150])
        instance.wait("qualify")
        log = []
        instance.set_journal(log.append)
        self.assertEqual([event["event"] for event in log], ["gpu_wait", "gpu_resumed"])
        instance.wait("eval-2")
        self.assertEqual(len(log), 4)
        instance.set_journal(None)
        self.assertEqual(len(instance.events), 4)


class ArgumentTests(unittest.TestCase):
    def test_parse_gpu_wait(self):
        self.assertEqual(entry.parse_gpu_wait("1024:5:600"), (1024, 5, 600))
        for bad in ("1024:5", "1024:5:600:1", "a:5:6", "0:5:6", "1:-5:6", ""):
            with self.subTest(text=bad), self.assertRaises(argparse.ArgumentTypeError):
                entry.parse_gpu_wait(bad)

    def test_cuda_config_requires_gpu_wait(self):
        config = SimpleNamespace(device="cuda:0", output_root=ROOT / "artifacts")
        argv = ["--config", "c.toml", "--dataset", "d.json", "--output", str(ROOT / "artifacts/x")]
        with patch("spire_learn.neural.config.load_distill_config", return_value=config), \
             contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as raised:
            entry.main(argv)
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--gpu-wait", stderr.getvalue())

    def test_check_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = SimpleNamespace(output_root=root / "runs")
            fresh = root / "runs" / "s1"
            with patch.dict("os.environ", {}, clear=False):
                import os
                os.environ.pop("SPIRE_LEARN_RUNNER_OUTPUT", None)
                entry._check_output(fresh, config)  # absent is fine
                fresh.mkdir(parents=True)
                entry._check_output(fresh, config)  # empty is fine
                (fresh / "x").write_text("")
                with self.assertRaisesRegex(ValueError, "fresh or empty"):
                    entry._check_output(fresh, config)
                with self.assertRaisesRegex(ValueError, "absolute"):
                    entry._check_output(Path("relative/s1"), config)
                with self.assertRaisesRegex(ValueError, "output_root"):
                    entry._check_output(root / "elsewhere", config)
            with patch.dict("os.environ", {"SPIRE_LEARN_RUNNER_OUTPUT": str(root / "runs" / "other")}):
                with self.assertRaisesRegex(ValueError, "SPIRE_LEARN_RUNNER_OUTPUT"):
                    entry._check_output(root / "runs" / "s2", config)
                entry._check_output(root / "runs" / "other", config)
            runner = root / "runs" / "run-1"
            for name in ("manifest.json", "stdout.txt", "stderr.txt"):  # what the runner writes first
                runner.mkdir(parents=True, exist_ok=True)
                (runner / name).write_text("")
            (runner / ".runtime").mkdir()
            with patch.dict("os.environ", {"SPIRE_LEARN_RUNNER_OUTPUT": str(runner)}):
                entry._check_output(runner / "train", config)  # a fresh directory inside the runner's
                with self.assertRaisesRegex(ValueError, "fresh or empty"):
                    entry._check_output(runner, config)  # the runner's own directory is never empty
                with self.assertRaisesRegex(ValueError, "SPIRE_LEARN_RUNNER_OUTPUT"):
                    entry._check_output(root / "runs" / "run-1-sibling", config)


class SummaryTests(unittest.TestCase):
    def test_finalize_summary_records_waits_and_process_time(self):
        instance, _, _ = gate((100, 5, 60), [0, 150])
        instance.wait("qualify")
        summary = {"status": "complete", "timing": {"train_eval_wall_seconds": 12.0, "gpu_wait_seconds": 0.0}}
        result = entry.finalize_summary(summary, instance, cpu_seconds=30.5, entry_wall_seconds=40.0)
        self.assertIs(result, summary)
        self.assertEqual([event["event"] for event in summary["gpu_waits"]], ["gpu_wait", "gpu_resumed"])
        self.assertEqual(summary["timing"], {"train_eval_wall_seconds": 12.0, "gpu_wait_seconds": 5.0,
                                             "cpu_seconds": 30.5, "entry_wall_seconds": 40.0})


class InitStudentTests(unittest.TestCase):
    """``--init-student DIR`` (DISTILL-10X M2 Task 3): the raw text reaches ``load_student`` (purpose ``warm_start``),
    whose verified checkpoint loads with its digest and becomes the trainer's ``WarmStart``. The trainer is faked;
    the student, its reader and ``load_checkpoint`` are real (``NativeWorld``: torch faked)."""

    def setUp(self):
        from tests.unit.test_student_eval import NativeWorld, student_identity

        self.world = NativeWorld(self)
        self.identity = student_identity()
        torch = sys.modules["torch"]
        torch.__version__ = "fake"
        torch.cuda = SimpleNamespace(mem_get_info=lambda index: (0, 0), empty_cache=lambda: None)
        self.config = SimpleNamespace(device="cpu", output_root=self.world.root / "runs", identity=self.identity,
                                      accepted_gym_revisions=None, source=self.world.root / "s1b.toml")
        self.trained = []

    @contextlib.contextmanager
    def trainer(self):
        def train(config, schema, dataset, output, **kwargs):
            self.trained.append(kwargs)
            return {"status": "complete", "chosen": {"step": 1}, "timing": {"rows_per_second": 1.0}}

        dataset = SimpleNamespace(manifest_sha256="d" * 64)
        with patch("spire_learn.neural.config.load_distill_config", return_value=self.config), \
                patch("spire_learn.neural.device.plan_runtime_device", return_value=SimpleNamespace(device="cpu")), \
                patch("spire_learn.neural.device.require_runtime_execution_gate"), \
                patch("spire_learn.neural.device.qualify_runtime_device", return_value={"device": "cpu"}), \
                patch("spire_learn.neural.distill_train.open_dataset", return_value=dataset), \
                patch("spire_learn.neural.distill_train.verify_dataset", return_value=10), \
                patch("spire_learn.neural.distill_train.train_student", side_effect=train), \
                patch.object(entry, "raise_open_file_limit"), patch.object(entry, "config_epoch"), \
                patch.object(entry, "load_schema"), patch.object(entry, "check_observation"), \
                patch.object(entry, "_git_state", return_value={}), \
                patch.object(entry, "_gym_state", return_value={}), \
                contextlib.redirect_stdout(io.StringIO()):
            yield

    def argv(self, student: str, name: str = "s1b") -> list[str]:
        return ["--config", "s1b.toml", "--dataset", "dataset.json", "--output", str(self.config.output_root / name),
                "--init-student", student]

    def test_init_student_flag(self):
        from spire_learn.neural.checkpoint_digest import checkpoint_sha256
        from spire_learn.neural.distill_train import WarmStart

        s1 = self.world.student("artifacts/development/neural-combat/epoch-import/gym-1.2.9/s1", route="pinned")
        with self.trainer():
            self.assertEqual(entry.main(self.argv(str(s1))), 0)
        ((kwargs),) = self.trained
        init = kwargs["init"]
        digest = checkpoint_sha256(s1 / "checkpoint-best")["sha256"]
        self.assertIsInstance(init, WarmStart)
        self.assertEqual((init.checkpoint_sha256, init.path), (digest, str(s1)))
        self.assertEqual(init.training_summary_sha256,
                         hashlib.sha256((s1 / "summary.json").read_bytes()).hexdigest())
        (loaded,) = self.world.loaded
        self.assertIs(init.tensors, loaded.model_tensors)
        self.assertEqual(sorted(init.tensors), ["layer.bias", "layer.weight"])
        self.assertEqual(self.world.loads, [{"purpose": "warm_start", "device": "cpu",
                                             "expected_checkpoint_sha256": digest}])
        # Without the flag the trainer starts fresh.
        with self.trainer():
            self.assertEqual(entry.main(self.argv(str(s1), "fresh")[:-2]), 0)
        self.assertIsNone(self.trained[-1]["init"])
        # An admitted native student loads for evaluation only: it is never a warm start.
        admitted = self.world.student()
        from spire_learn.neural.epoch_import import NativeTrustError

        with self.trainer(), self.assertRaisesRegex(NativeTrustError, "evaluation only"):
            entry.main(self.argv(str(admitted), "admitted"))
        self.assertEqual(len(self.trained), 2)

    def test_cli_paths_refuse_aliases(self):
        """``--init-student`` reaches the verified reader verbatim through the actual parser and ``main``."""
        from spire_learn.neural.epoch_import import NativeTrustError
        from tests.unit.test_student_eval import reader_spy

        s1 = self.world.student("artifacts/development/neural-combat/epoch-import/gym-1.2.9/s1", route="pinned")
        for index, (name, alias) in enumerate(self.world.aliases(s1).items()):
            with self.subTest(alias=name), self.trainer(), reader_spy() as seen, \
                    self.assertRaises(NativeTrustError):
                entry.main(self.argv(alias, f"alias-{index}"))
            self.assertEqual(seen, [alias])
        self.assertEqual((self.trained, self.world.loaded), ([], []))

    def test_trainer_reads_are_bound_to_the_verification_pins(self):
        """The pins ``verify_dataset`` fills are the ones the trainer binds its reads and its post-fit rehash to."""
        s1 = self.world.student("artifacts/development/neural-combat/epoch-import/gym-1.2.9/s1", route="pinned")
        seen = []

        def verify(dataset, schema, *, accepted_gym_revisions=None, pins=None):
            seen.append(pins)
            pins["shard"] = "pin"
            return 10

        with self.trainer(), patch("spire_learn.neural.distill_train.verify_dataset", side_effect=verify):
            self.assertEqual(entry.main(self.argv(str(s1))), 0)
        (pins,) = seen
        self.assertIs(self.trained[-1]["pins"], pins)
        self.assertEqual(pins, {"shard": "pin"})


class ReverifyPinsTests(unittest.TestCase):
    """``distill_train.reverify_pins`` (stdlib): a shard rehashed after the fit against what was verified."""

    def setUp(self):
        from spire_learn.neural import distill_train

        self.train = distill_train
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.shard = Path(temp.name) / "shard"
        self.shard.mkdir()
        files = {}
        for name, data in (("action_mask", b"observation bytes"), ("labels.values", b"label bytes")):
            (self.shard / f"{name}.npy").write_bytes(data)
            files[name] = {"sha256": hashlib.sha256(data).hexdigest()}
        (self.shard / "manifest.json").write_text(json.dumps({"files": files, "rows": 3}))
        self.ref = distill_train.ShardRef("train", 1, self.shard, 3, self.manifest_sha256())
        self.pins = {self.ref: distill_train.ShardPin(self.ref.manifest_sha256, {
            name: distill_train.file_identity(os.stat(self.shard / f"{name}.npy")) for name in files})}

    def manifest_sha256(self):
        return hashlib.sha256((self.shard / "manifest.json").read_bytes()).hexdigest()

    def swap(self, name, data):
        staged = self.shard / f"{name}.staged"
        staged.write_bytes(data)
        os.replace(staged, self.shard / f"{name}.npy")

    def test_sha256_unchanged(self):
        with (self.shard / "action_mask.npy").open("rb") as handle:
            handle.read(3)
            digest, identity = self.train.sha256_unchanged(handle)
        self.assertEqual(digest, hashlib.sha256(b"observation bytes").hexdigest())
        self.assertEqual(identity, self.train.file_identity(os.stat(self.shard / "action_mask.npy")))
        self.assertEqual(len(identity), len(self.train.IDENTITY_FIELDS))
        self.assertTrue(issubclass(self.train.FileChangedError, OSError))

    def test_unchanged_shard_passes(self):
        self.assertEqual(self.train.reverify_pins(self.pins), 3)
        self.assertEqual(self.train.reverify_pins({}), 0)

    def test_any_difference_fails(self):
        def in_place(name):
            path = self.shard / f"{name}.npy"
            status = path.stat()
            path.write_bytes(path.read_bytes())  # the same bytes, written again
            os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns + 1_000_000_000))

        def manifest_rewritten():
            document = json.loads((self.shard / "manifest.json").read_text())
            (self.shard / "manifest.json").write_text(json.dumps(document, indent=1))

        cases = {
            "observation swapped": (lambda: self.swap("action_mask", b"other bytes"), "action_mask is not the verified"),
            "label swapped and restored": (lambda: self.swap("labels.values", b"label bytes"),
                                           "labels.values is not the verified"),
            "written in place": (lambda: in_place("action_mask"), "action_mask is not the verified"),
            "file removed": (lambda: (self.shard / "action_mask.npy").unlink(), "FileNotFoundError"),
            "manifest rewritten": (manifest_rewritten, "manifest differs"),
        }
        for case, (change, message) in cases.items():
            with self.subTest(case=case):
                self.setUp()
                change()
                with self.assertRaisesRegex(self.train.DistillError, f"changed after verification: .*{message}"):
                    self.train.reverify_pins(self.pins)
        # A file whose identity is kept but whose manifest digest differs, or a pin naming other files.
        self.setUp()
        fewer = {self.ref: self.train.ShardPin(self.ref.manifest_sha256, {
            name: identity for name, identity in self.pins[self.ref].files.items() if name != "labels.values"})}
        with self.assertRaisesRegex(self.train.DistillError, "other files than were verified"):
            self.train.reverify_pins(fewer)
        document = json.loads((self.shard / "manifest.json").read_text())
        document["files"]["action_mask"]["sha256"] = "0" * 64
        (self.shard / "manifest.json").write_text(json.dumps(document))
        stale = {self.ref: self.train.ShardPin(self.manifest_sha256(), self.pins[self.ref].files)}
        with self.assertRaisesRegex(self.train.DistillError, "action_mask fails its sha256"):
            self.train.reverify_pins(stale)


class OpenFileLimitTests(unittest.TestCase):
    def _run(self, soft, hard, wanted=65536):
        calls = []
        result = entry.raise_open_file_limit(wanted, getrlimit=lambda _: (soft, hard),
                                             setrlimit=lambda _, limits: calls.append(limits))
        return result, calls

    def test_raises_the_container_default(self):
        result, calls = self._run(1024, 524288)
        self.assertEqual(calls, [(65536, 524288)])
        self.assertEqual(result, {"soft": 65536, "hard": 524288})

    def test_never_exceeds_the_hard_limit(self):
        result, calls = self._run(1024, 4096)
        self.assertEqual(calls, [(4096, 4096)])
        self.assertEqual(result["soft"], 4096)

    def test_leaves_a_higher_soft_limit_alone(self):
        result, calls = self._run(524288, 524288)
        self.assertEqual(calls, [])
        self.assertEqual(result, {"soft": 524288, "hard": 524288})

    def test_unlimited_hard_limit(self):
        import resource
        result, calls = self._run(1024, resource.RLIM_INFINITY)
        self.assertEqual(calls, [(65536, resource.RLIM_INFINITY)])

if __name__ == "__main__":
    unittest.main()
