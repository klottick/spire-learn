"""``full_run_entry --record-replay`` (stage 3, Task 2): run records and classified fight starts, with fake envs.

A fake Run records its accepted actions as the record; ``classify_start`` is faked by entry id. The chunk is played
through ``run_chunk`` with ``--parallel 1`` so the patches reach the worker.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.neural import full_run_entry as full
from spire_learn.neural import run_recipes
from spire_learn.neural.noncombat_heuristic import CardPriority, NoncombatHeuristic
from tests.unit.test_full_run_entry import FakeBridge, FakePlayer, FakeView, _combat_frame, _lifecycle
from tests.unit.test_noncombat_heuristic import DESCRIPTOR, VOCAB, Boundary

ROOT = Path(__file__).resolve().parents[2]
SECRET = "privileged-record-marker"


def _exit(visit, encounter):
    return {"visit": visit, "encounter": encounter, "outcome": "victory", "hp_after_cleanup": 40,
            "hp_before_healing": 40}


def _room(node_kind, *, floor, resolved=None):
    """A combat-room Run observation whose current map node has ``node_kind`` (and ``resolved`` room, if any)."""
    boundary = Boundary("combat", floor=floor)
    for index in (0, 1):
        boundary.obs["action_mask"][index] = 1
    boundary.obs["current_node"][0], boundary.obs["current_node_known"][0] = 0, 1  # the field is named "row"
    fields = {"kind": VOCAB["map_kind"].index(node_kind)}
    if resolved is not None:
        fields["resolved_room"] = VOCAB["map_kind"].index(resolved)
    boundary.set("map_nodes", 0, **fields)
    return boundary.obs


def _proceed(floor):
    boundary = Boundary("rewards", floor=floor)
    boundary.choose("proceed")
    return boundary.obs


def scenario():
    """Boundaries: a room, two adjacent combats, a room, then a fight capped by FIGHT_CAP = 1.

    Fight starts: fight-000 at 1 accepted action, fight-001 at 2 (adjacent, no boundary between), fight-002 at 4
    (censored by the cap before it settles). The run is censored ``fight_cap`` after 5 accepted actions.
    """
    noncombat = {"obs": None, "info": _lifecycle(active=False, entered=0, settled=0)}
    return [
        (_proceed(1), noncombat),
        (_room("monster", floor=2), {"obs": _combat_frame(50, 80), "info": _lifecycle(active=True, visit=0, entered=1,
                                                                                     settled=0)}),
        (_room("question", floor=2, resolved="event"),
         {"obs": _combat_frame(48, 80), "info": _lifecycle(active=True, visit=1, entered=2, settled=1,
                                                           last_exit=_exit(0, "cultist"))}),
        (_proceed(3), {"obs": _combat_frame(45, 80), "info": _lifecycle(active=False, entered=2, settled=2,
                                                                        last_exit=_exit(1, "lagavulin_event"))}),
        (_room("elite", floor=4), {"obs": _combat_frame(45, 80), "info": _lifecycle(active=True, visit=2, entered=3,
                                                                                  settled=2,
                                                                                  last_exit=_exit(1, "lagavulin_event"))}),
        (_room("elite", floor=4), {"obs": _combat_frame(40, 80), "info": _lifecycle(active=True, visit=2, entered=3,
                                                                                  settled=2,
                                                                                  last_exit=_exit(1, "lagavulin_event"))}),
    ]


class RecordingRun:
    """A fake Run with a record: the accepted actions, the seed and a privileged marker."""

    def __init__(self, boundaries, *, fault_at=None, record=True):
        self.boundaries, self.fault_at, self.with_record = boundaries, fault_at, record
        self.at, self.actions, self.seed, self.closed = 0, [], None, False

    def observation_spec(self):
        return DESCRIPTOR

    def reset(self, seed):
        self.at, self.seed = 0, seed
        return self.boundaries[0][0], {"creation": {"neow": "full", "seen_bosses": [[1, 2, 3]] * 3}}

    def combat_view(self):
        return self.boundaries[self.at][1]

    def step(self, action):
        if self.fault_at is not None and len(self.actions) == self.fault_at:
            raise RuntimeError("native Run fault; inspect privileged reproduction")
        self.actions.append(action)
        self.at += 1
        if self.at == len(self.boundaries):
            self.at -= 1
            return self.boundaries[-1][0], 0.0, True, False, {"terminal_reason": "death", "reward_events": []}
        return self.boundaries[self.at][0], 0.0, False, False, {"reward_events": []}

    def record(self):
        if not self.with_record:
            return None
        return json.dumps({"seed": self.seed, "marker": SECRET,
                           "steps": [{"action": a, "reward": 0, "terminal": None} for a in self.actions]}).encode()

    def close(self):
        self.closed = True


class Raising:
    """A fake StandardCombatEnv class whose construction raises ``error``."""

    def __init__(self, error):
        self.error = error

    def __call__(self, *args, **kwargs):
        raise self.error


def _chunk_args(**overrides):
    return argparse.Namespace(**{
        "panel": "stage2-train", "character": "ironclad", "round": 63, "smoke": False, "runs": (0, 2),
        "seed": full.S2_TRAIN_SEED, "parallel": 1, "combat_player": ("checkpoint", "/fake"),
        "noncombat_player": full.NoncombatSpec(), "priority": ROOT / full.PRIORITY_PATH, "teachers": None,
        "record_replay": True, **overrides})


class ChunkHarness:
    """Plays fake chunks through ``run_chunk`` and keeps what the fakes saw."""

    def __init__(self, case, *, classes=None, fault_run=None, record=True):
        self.case, self.classes, self.fault_run, self.record = case, classes or {}, fault_run, record
        self.envs, self.classified, self.opened = [], [], []

    def open_env(self, context):
        self.opened.append(context.record_replay)
        run = len(self.envs)
        env = RecordingRun(scenario(), fault_at=3 if run == self.fault_run else None, record=self.record)
        self.envs.append(env)
        return env

    def classify(self, record, steps, entry_id, *, partition):
        self.classified.append((hashlib.sha256(record).hexdigest(), steps, entry_id, partition))
        outcome = self.classes.get(entry_id, "supported")
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def run(self, output, args=None, writes=None, fail_on=None):
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
        live = SimpleNamespace(rules_epoch="fake", standard_combat_fingerprint="fake")
        compact = {"fingerprint": "fake", "semantics": {"capacity_preset": "fake"}}
        write = full.label._write_json_atomic

        def watched_write(path, document):
            if writes is not None:
                writes.append((path.name, sorted(p.name for p in path.parent.iterdir()),
                               sorted(p.name for p in (path.parent / "records").glob("*"))))
            if path.name == fail_on:
                raise OSError(f"injected failure writing {path.name}")
            write(path, document)

        with patch.object(full, "_check_gym", return_value=({}, "fake", live, None)), \
                patch.object(full, "compact_descriptor", return_value=compact), \
                patch.object(full.label, "checkpoint_sha256", return_value="fake"), \
                patch.object(full, "_resources", return_value=(FakeBridge(), FakeView(), heuristic, FakePlayer(), 6)), \
                patch.object(full, "_open_run_env", side_effect=self.open_env), \
                patch.object(full.run_recipes, "classify_start", side_effect=self.classify), \
                patch.object(full, "FIGHT_CAP", 1), \
                patch.object(full.label, "_write_json_atomic", side_effect=watched_write):
            return full.run_chunk(args or _chunk_args(), output)


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class RecordReplayChunkTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "chunk"

    def test_record_flag_writes_fight_starts(self):
        harness, writes = ChunkHarness(self, classes={"run-000_fight-001": "unsupported_boundary"}), []
        summary = harness.run(self.output, writes=writes)
        self.assertEqual(harness.opened, [True, True])
        self.assertTrue(all(env.closed for env in harness.envs))

        # Records: the raw bytes, one per run, published before report.json and summary.json.
        records = {path.name: path.read_bytes() for path in (self.output / "records").iterdir()}
        self.assertEqual(sorted(records), ["run-000.record", "run-001.record"])
        self.assertEqual(records["run-000.record"], harness.envs[0].record())
        self.assertFalse((self.output / "records.partial").exists())
        self.assertEqual([name for name, _, _ in writes], ["report.json", "summary.json"])
        for _, present, published in writes:
            self.assertIn("fight_starts.jsonl", present)
            self.assertNotIn("records.partial", present)
            self.assertEqual(published, ["run-000.record", "run-001.record"])
        self.assertIn("summary.json", {p.name for p in self.output.iterdir()})

        # Fight starts: one row per fight, in fights.jsonl order, with the step offset taken at start_fight.
        starts, fights = _read_jsonl(self.output / "fight_starts.jsonl"), _read_jsonl(self.output / "fights.jsonl")
        self.assertEqual([row["case_id"] for row in starts], [row["case_id"] for row in fights])
        shas = {run: hashlib.sha256(records[f"{run}.record"]).hexdigest() for run in ("run-000", "run-001")}
        first = starts[:3]
        self.assertEqual([{key: row[key] for key in ("case_id", "entry_id", "steps", "act", "floor", "boss", "kind",
                                                     "encounter", "start_class")} for row in first], [
            {"case_id": "run-000/fight-000", "entry_id": "run-000_fight-000", "steps": 1, "act": 1, "floor": 2,
             "boss": False, "kind": "hallway", "encounter": "cultist", "start_class": "supported"},
            {"case_id": "run-000/fight-001", "entry_id": "run-000_fight-001", "steps": 2, "act": 1, "floor": 2,
             "boss": False, "kind": "event", "encounter": "lagavulin_event", "start_class": "unsupported_boundary"},
            {"case_id": "run-000/fight-002", "entry_id": "run-000_fight-002", "steps": 4, "act": 1, "floor": 4,
             "boss": False, "kind": "elite", "encounter": None, "start_class": "censored"},
        ])
        for row in starts:
            self.assertEqual(set(row), {"case_id", "entry_id", "run_id", "record_sha256", "steps", "act", "floor",
                                        "boss", "kind", "encounter", "partition", "start_class"})
            self.assertEqual((row["record_sha256"], row["partition"]), (shas[row["run_id"]], "train"))
        # The offsets index the record: its first `steps` actions are the run's actions before the fight.
        self.assertEqual(len(json.loads(records["run-000.record"])["steps"]),
                         _read_jsonl(self.output / "runs.jsonl")[0]["decisions"])

        # Censored starts are never offered to the Gym; every other start is, with its own record and offset.
        self.assertEqual(harness.classified, [
            (shas["run-000"], 1, "run-000_fight-000", "train"), (shas["run-000"], 2, "run-000_fight-001", "train"),
            (shas["run-001"], 1, "run-001_fight-000", "train"), (shas["run-001"], 2, "run-001_fight-001", "train")])

        # Record bytes stay out of every jsonl, the report and the summary; only their SHA-256 appears.
        for path in self.output.iterdir():
            if path.is_file():
                self.assertNotIn(SECRET, path.read_text(), path.name)
        self.assertEqual(summary["provenance"]["records"], shas)
        self.assertTrue(summary["provenance"]["record_replay"])

    def test_fight_start_classes(self):
        harness = ChunkHarness(self, classes={"run-000_fight-001": "unsupported_boundary",
                                              "run-001_fight-000": "incompatible_replay"})
        summary = harness.run(self.output)
        sizes = [len(env.record()) for env in harness.envs]
        aggregates = summary["aggregates"]
        self.assertEqual(aggregates["start_classes"], {"supported": 2, "unsupported_boundary": 1,
                                                       "incompatible_replay": 1, "censored": 2})
        self.assertEqual(aggregates["record_bytes"], {"total": sum(sizes), "max": max(sizes), "records": 2})
        self.assertEqual(sum(aggregates["start_classes"].values()), aggregates["totals"]["fights"])
        self.assertIs(summary["provenance"]["record_replay"], True)
        on_disk = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(on_disk["aggregates"]["start_classes"], aggregates["start_classes"])

    def test_faulted_run_publishes_no_record(self):
        harness, stderr, staged = ChunkHarness(self, fault_run=1), io.StringIO(), []
        write_record = full._write_record

        def spy(staging, result, records, sizes):
            write_record(staging, result, records, sizes)
            staged.extend(path.name for path in staging.iterdir())

        with contextlib.redirect_stderr(stderr), patch.object(full, "_write_record", spy), \
                self.assertRaises(full.WorkerFault) as raised:
            harness.run(self.output)
        self.assertEqual(staged, ["run-000.record"])  # the first run's record was staged, then removed
        self.assertFalse((self.output / "records").exists())
        self.assertFalse((self.output / "records.partial").exists())
        self.assertFalse((self.output / "summary.json").exists())
        payload = json.dumps(vars(raised.exception), default=str) + str(raised.exception) + stderr.getvalue()
        self.assertNotIn(SECRET, payload)
        self.assertIn("run-001", payload)

    def test_classifier_fault_is_redacted_at_the_worker_boundary(self):
        """An unexpected classifier error may carry record content; its text and traceback never leave the worker."""
        error = RuntimeError(f"seed 123456789 and record {SECRET}")
        harness, stderr = ChunkHarness(self, classes={"run-000_fight-001": error}), io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(full.WorkerFault) as raised:
            harness.run(self.output)
        fault = raised.exception
        payload = json.dumps(vars(fault), default=str) + str(fault) + repr(fault) + stderr.getvalue()
        self.assertNotIn(SECRET, payload)
        self.assertNotIn("123456789", payload)
        self.assertEqual((fault.kind, fault.run_id, fault.case_id, fault.operation, fault.error_type),
                         ("run", "run-000", "run-000/fight-001", "classify_start", "builtins.RuntimeError"))
        self.assertIsNone(fault.__cause__)
        self.assertTrue(fault.__suppress_context__)
        # The fault survives the process pool's pickling with the same redacted fields.
        clone = pickle.loads(pickle.dumps(fault))
        self.assertEqual((str(clone), clone.case_id, clone.operation), (str(fault), "run-000/fight-001", "classify_start"))
        self.assertFalse((self.output / "records").exists())
        self.assertFalse((self.output / "records.partial").exists())
        self.assertFalse((self.output / "summary.json").exists())

    def test_classifier_returns_its_refusals_unchanged(self):
        """The direct contract stands: classify_start itself still propagates unexpected errors (no redaction there)."""
        error = RuntimeError(SECRET)
        with patch.object(run_recipes, "_gym", return_value=(Raising(error), KeyError, ValueError)), \
                self.assertRaises(RuntimeError) as raised:
            run_recipes.classify_start(b"{}", 0, "run-000_fight-000", partition="train")
        self.assertIs(raised.exception, error)

    def test_record_read_fault_is_redacted(self):
        harness = ChunkHarness(self)

        def leaking_record(env):
            raise RuntimeError(f"record {SECRET}")

        with patch.object(RecordingRun, "record", leaking_record), self.assertRaises(full.WorkerFault) as raised:
            harness.run(self.output)
        self.assertNotIn(SECRET, json.dumps(vars(raised.exception), default=str) + str(raised.exception))
        self.assertEqual((raised.exception.operation, raised.exception.error_type), ("record", "builtins.RuntimeError"))
        self.assertFalse((self.output / "records").exists())

    def test_publication_failure_removes_published_records(self):
        for name in ("report.json", "summary.json"):
            with self.subTest(fail_on=name):
                output = self.output.with_name(f"chunk-{name}")
                writes = []
                with self.assertRaisesRegex(OSError, "injected"):
                    ChunkHarness(self).run(output, writes=writes, fail_on=name)
                # records/ had been published when the write failed, and the failed chunk removed it.
                self.assertEqual(writes[-1][2], ["run-000.record", "run-001.record"])
                self.assertFalse((output / "records").exists())
                self.assertFalse((output / "records.partial").exists())
                self.assertFalse((output / "summary.json").exists())

    def test_missing_record_is_a_fault(self):
        harness = ChunkHarness(self, record=False)
        with self.assertRaises(full.WorkerFault) as raised:
            harness.run(self.output)
        self.assertIn("record", str(raised.exception))
        self.assertFalse((self.output / "records").exists())
        self.assertFalse((self.output / "summary.json").exists())

    def test_record_step_count_must_match_the_run(self):
        harness = ChunkHarness(self)
        record = RecordingRun.record

        def short(env):
            data = json.loads(record(env))
            data["steps"] = data["steps"][:-1]
            return json.dumps(data).encode()

        with patch.object(RecordingRun, "record", short), self.assertRaises(full.WorkerFault) as raised:
            harness.run(self.output)
        self.assertIn("steps", str(raised.exception))
        self.assertNotIn(SECRET, str(raised.exception))
        self.assertFalse((self.output / "records").exists())

    def test_recording_off_is_unchanged(self):
        harness = ChunkHarness(self)
        summary = harness.run(self.output, _chunk_args(record_replay=False))
        self.assertEqual(harness.opened, [False, False])
        self.assertEqual(harness.classified, [])
        self.assertFalse((self.output / "fight_starts.jsonl").exists())
        self.assertFalse((self.output / "records").exists())
        self.assertIs(summary["provenance"]["record_replay"], False)
        self.assertIsNone(summary["provenance"]["records"])
        self.assertNotIn("start_classes", summary["aggregates"])
        self.assertNotIn("record_bytes", summary["aggregates"])


class RecordReplayPanelTests(unittest.TestCase):
    def test_record_replay_only_on_stage2_train_and_selection_256(self):
        self.assertEqual(full.RECORD_REPLAY_PANELS, ("stage2-train", "selection-256"))
        for panel, extra in (("r1-64", []), ("final-512", []), ("smoke", [])):
            argv = ["--combat-player", "checkpoint:/fake", "--panel", panel, "--runs", "0:1", "--seed", "1",
                    "--record-replay", "--output", str(full.OUTPUT_ROOT / "unit-record-replay"), *extra]
            with self.subTest(panel=panel), patch.object(full, "run_chunk") as run, \
                    contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                full.main(argv)
            run.assert_not_called()
            self.assertIn("--record-replay", stderr.getvalue())
            with self.subTest(panel=panel, route="run_chunk"), \
                    patch.object(full.label, "checkpoint_sha256", side_effect=AssertionError("read checkpoint")), \
                    self.assertRaisesRegex(ValueError, "--record-replay"):
                full.run_chunk(_chunk_args(panel=panel, round=None, seed=1, runs=(0, 1)), Path("/unused"))

    def test_record_replay_flag_reaches_run_chunk(self):
        common = ["--combat-player", "checkpoint:/fake", "--output", str(full.OUTPUT_ROOT / "unit-record-replay")]
        for argv, expected in (
                (["--panel", "stage2-train", "--round", "63", "--runs", "0:2", "--seed", str(full.S2_TRAIN_SEED),
                  "--record-replay"], True),
                (["--panel", "selection-256", "--runs", "0:2", "--seed", "2026120101", "--record-replay"], True),
                (["--panel", "selection-256", "--runs", "0:2", "--seed", "2026120101"], False)):
            with self.subTest(argv=argv), patch.object(full, "run_chunk", return_value={"aggregates": {}}) as run, \
                    patch.dict(full.os.environ), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(full.main([*common, *argv]), 0)
                self.assertIs(run.call_args.args[0].record_replay, expected)


class FightKindTests(unittest.TestCase):
    def test_fight_kind_reads_the_public_map_node(self):
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
        for node, resolved, kind in (("monster", None, "hallway"), ("elite", None, "elite"), ("boss", None, "boss"),
                                     ("question", "monster", "hallway"), ("question", "event", "event"),
                                     ("question", None, "event"), ("event", None, "event"), ("shop", None, "other")):
            with self.subTest(node=node, resolved=resolved):
                self.assertEqual(full._fight_kind(heuristic, _room(node, floor=2, resolved=resolved)), kind)
        self.assertEqual(full._fight_kind(heuristic, Boundary("combat", floor=2).obs), "other")


if __name__ == "__main__":
    unittest.main()
