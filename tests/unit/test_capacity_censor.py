"""The fault censor for committed live steps (Gym v1.2.9 re-pin, Task 4; user Ruling 2, 2026-12-03).

Host tests over fakes shaped from the Task 1 probe (``probe.json`` SHA-256 cf9092f4…, the gated
``artifacts/development/neural-combat/gym-1.2.9/capacity-probe``):

- scalar ``StandardCombatEnv.step``: ``RunFaultError`` "Run capacity combat_cards: 1025 > 1024" (dense) or
  "post-step combat encoding failed" (compact Bounds);
- ``fault_cause()``: ``{"kind": "capacity", "message": "Run capacity exceeded", "capacity": {"group":
  "combat_cards", "required": 1025, "capacity": 1024}}`` (lowercase ``kind``);
- ``StandardCombatVectorEnv(fault_policy="freeze")``: ``BatchFaultError`` with one slot record ``{status: faulted,
  stage: encode, committed: true, recoverable: false, message: ...}`` and the same ``fault_cause(0)``; ``close()``
  after the freeze succeeds.

The Run (``RunEnv``) fakes are shaped from the v1.2.9 source and the documented record shapes before probe (d) runs
(controller ruling F6(v)): a Capacity publication fault raises ``RunFaultError("post-step Run encoding failed")`` and
freezes ``committed=true, gameplay_recorded=true`` (``run_session.rs`` 1382-1387); an engine bound raises
``RunFaultError(bound.to_string())`` with a ``bound`` attribute and a redacted ``core`` cause (``run_env.rs`` 45-50,
``stacking.rs`` 405-412), its record ``fault.committed`` showing whether it committed (1366-1371).

The scalar commit rule is T1-P1: a ``capacity`` cause read after a ``step()`` call; the text is never read.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import dataclasses
import io
import json
from pathlib import Path
import tempfile
import time
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.neural import distill_label_entry as label
from scripts.neural import full_run_entry as full
from scripts.neural import recipe_eval_entry as recipe_eval
from scripts.neural import run_gates
from scripts.neural import search_teacher_entry as teacher_entry
from scripts.neural import value_probe_confirm
from spire_learn.neural import censor, envs, panel_eval, runner, stream_runner
from spire_learn.neural.artifacts import NeuralWriter
from spire_learn.neural.cases import environment_seed_for
from spire_learn.neural.collector import Collector
from spire_learn.neural.config import load_neural_config
from spire_learn.neural.contracts import CollectionDiagnostics, CollectionFault
from spire_learn.neural.gym_contracts import GYM_V1_2_0_CONTRACT
from spire_learn.neural.noncombat_heuristic import CardPriority, NoncombatHeuristic
from spire_learn.neural.run_policy import RunPolicyError
from spire_learn.neural.scenario_support import content_sha256, json_value
from spire_learn.neural.schema import parse_combat_descriptor
from spire_learn.neural.worker_faults import WorkerFault
from tests.unit import test_distill_label_runcases as label_tests
from tests.unit import test_neural_envs_standard as standard_env_tests
from tests.unit.test_full_run_entry import FakeBridge, FakePlayer, FakeView, _combat_frame, _lifecycle
from tests.unit.test_full_run_recording import RecordingRun, _exit, _proceed, scenario as _capped_scenario
from tests.unit.test_neural_standard_compact import COMPACT_TEMPLATE, FakeCompactVector
from tests.unit.test_noncombat_heuristic import DESCRIPTOR

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts/development/neural-combat"

# --- the probe's recorded shapes (Task 1, probe.json) ---------------------------------------------------------------
PROBE_CAUSE = {"kind": "capacity", "message": "Run capacity exceeded",
               "capacity": {"group": "combat_cards", "required": 1025, "capacity": 1024}}
DENSE_TEXT = "Run capacity combat_cards: 1025 > 1024"
COMPACT_TEXT = "post-step combat encoding failed"
RUN_TEXT = "post-step Run encoding failed"
BATCH_TEXT = "native combat fault: batch step failed"
PROBE_SLOT = {"status": "faulted", "stage": "encode", "committed": True, "recoverable": False,
              "message": COMPACT_TEXT}
CAPACITY_DETAIL = {"group": "combat_cards", "required": 1025, "capacity": 1024}
ISSUED_BOUND = {"counter": "issued_combat_cards", "limit": 32_767, "attempted": 32_768}
ISSUED_DETAIL = {"counter": "issued_combat_cards", "limit": 32_767, "attempted": 32_768}
CORE_CAUSE = {"kind": "core", "message": "native Run fault; inspect privileged reproduction"}
NATIVE_TEXTS = (DENSE_TEXT, COMPACT_TEXT, RUN_TEXT, BATCH_TEXT, "Run capacity exceeded", "SECRET")
SECRET_ACTION = {"SECRET": "the faulting action content"}


class RunFaultError(RuntimeError):
    """The Gym's ``RunFaultError`` (matched by class name, as ``censor.is_native_run_fault`` does)."""

    def __init__(self, message, *, bound=None):
        super().__init__(message)
        if bound is not None:
            self.bound = bound


class BatchFaultError(RunFaultError):
    def __init__(self, slots, message=BATCH_TEXT):
        super().__init__(message)
        self.slots = slots


class RunStateError(RuntimeError):
    pass


def _capacity_error(text=RUN_TEXT):
    return RunFaultError(text)


def _bound_error(counter="issued_combat_cards"):
    bound = dict(ISSUED_BOUND, counter=counter)
    return RunFaultError(f"engine bound {counter}: {bound['attempted']} > {bound['limit']}", bound=bound)


class ScalarEnv:
    """A scalar env whose ``fault_cause()`` returns ``cause``."""

    def __init__(self, cause):
        self.cause = cause

    def fault_cause(self):
        return self.cause


# --- censor.fault_censor ------------------------------------------------------------------------------------------

class FaultCensorTests(unittest.TestCase):
    def test_fault_censor_shapes(self):
        expected = censor.FaultCensor("capacity", (("group", "combat_cards"), ("required", 1025),
                                                   ("capacity", 1024)))
        # (a) the standalone dense and compact shapes, and the Run delivery fault: a step and a capacity cause.
        for text in (DENSE_TEXT, COMPACT_TEXT, RUN_TEXT):
            with self.subTest(text=text):
                self.assertEqual(censor.fault_censor(RunFaultError(text), PROBE_CAUSE, phase="step"), expected)
                self.assertEqual(censor.scalar_step_censor(ScalarEnv(PROBE_CAUSE), RunFaultError(text)), expected)
        # (b) the vector slot shape: committed evidence from the slot record, the cause from fault_cause(0).
        vector = SimpleNamespace(fault_cause=lambda slot: PROBE_CAUSE if slot == 0 else None)
        self.assertEqual(censor.single_slot_censor(BatchFaultError([PROBE_SLOT]), vector), expected)
        self.assertEqual(censor.fault_censor(None, PROBE_CAUSE, phase="step", committed=True), expected)
        self.assertEqual(expected.key, "capacity:combat_cards")
        self.assertEqual(expected.to_json(), {"reason": "capacity", "detail": CAPACITY_DETAIL,
                                              "gameplay_recorded": None})
        self.assertEqual(censor.censor_from_json(expected.to_json()), expected)
        # The censor never copies native text.
        self.assertFalse(any(text in repr(expected) for text in NATIVE_TEXTS))

    def test_fault_censor_bound_issued_cards(self):
        expected = censor.FaultCensor("issued_combat_cards", tuple(ISSUED_DETAIL.items()), False)
        error = _bound_error()
        self.assertEqual(censor.fault_censor(error, CORE_CAUSE, phase="step", committed=True,
                                             gameplay_recorded=False), expected)
        # The cause's own public bound is read too (a batch slot whose cause carries it).
        cause = {**CORE_CAUSE, "bound": ISSUED_BOUND}
        self.assertEqual(censor.fault_censor(None, cause, phase="step", committed=True).detail, expected.detail)
        self.assertEqual(expected.key, "issued_combat_cards")
        # Without positive commit evidence the bound is an error, whatever the text or cause.
        for committed in (None, False):
            with self.subTest(committed=committed):
                self.assertIsNone(censor.fault_censor(error, CORE_CAUSE, phase="step", committed=committed))
                self.assertIsNone(censor.fault_censor(error, cause, phase="step", committed=committed))

    def test_not_censored(self):
        cases = {
            "maximum_hp bound": (_bound_error("maximum_hp"), CORE_CAUSE, {"committed": True}),
            "self_forming_clay_block bound": (_bound_error("self_forming_clay_block"), CORE_CAUSE,
                                              {"committed": True}),
            "redacted core fault": (RunFaultError("native Run fault; inspect privileged reproduction"), CORE_CAUSE,
                                    {}),
            "cause None": (RunFaultError(RUN_TEXT), None, {}),
            "non-identifier group": (RunFaultError(RUN_TEXT),
                                     {**PROBE_CAUSE, "capacity": {**CAPACITY_DETAIL, "group": "combat cards!"}}, {}),
            "required within capacity": (RunFaultError(RUN_TEXT),
                                         {**PROBE_CAUSE, "capacity": {**CAPACITY_DETAIL, "required": 1024}}, {}),
            "unknown cause kind": (RunFaultError(RUN_TEXT), {**PROBE_CAUSE, "kind": "budget"}, {}),
            "uppercase kind": (RunFaultError(RUN_TEXT), {**PROBE_CAUSE, "kind": "Capacity"}, {}),
            "delivery fault": (RunFaultError(RUN_TEXT), {"kind": "delivery_fault", "message": "x"}, {}),
            "capacity with committed False": (RunFaultError(RUN_TEXT), PROBE_CAUSE, {"committed": False}),
            "not a native fault": (ValueError(RUN_TEXT), PROBE_CAUSE, {}),
            "a BridgeError": (type("BridgeError", (RuntimeError,), {})("overflow"), PROBE_CAUSE, {}),
            "a state error": (RunStateError("stale"), PROBE_CAUSE, {}),
            "no error and no commit": (None, PROBE_CAUSE, {}),
        }
        for name, (error, cause, options) in cases.items():
            with self.subTest(name):
                self.assertIsNone(censor.fault_censor(error, cause, phase="step", **options))
        for phase in ("reset", "autoreset", "read"):
            with self.subTest(phase=phase):
                self.assertIsNone(censor.fault_censor(RunFaultError(RUN_TEXT), PROBE_CAUSE, phase=phase))
                self.assertIsNone(censor.fault_censor(_bound_error(), CORE_CAUSE, phase=phase, committed=True))
                self.assertIsNone(censor.fault_censor(None, PROBE_CAUSE, phase=phase, committed=True))
        # Slot statuses that do not show a committed step at a commit stage.
        vector = SimpleNamespace(fault_cause=lambda slot: PROBE_CAUSE)
        for record in ({**PROBE_SLOT, "committed": None}, {**PROBE_SLOT, "committed": False},
                       {**PROBE_SLOT, "stage": "reset"}, {**PROBE_SLOT, "stage": "autoreset"},
                       {**PROBE_SLOT, "status": "delivered"}, {k: v for k, v in PROBE_SLOT.items() if k != "stage"}):
            with self.subTest(record=record):
                self.assertIsNone(censor.single_slot_censor(BatchFaultError([record]), vector))
        self.assertIsNone(censor.single_slot_censor(BatchFaultError([PROBE_SLOT, PROBE_SLOT]), vector))
        self.assertIsNone(censor.single_slot_censor(BatchFaultError([]), vector))
        # read_fault_cause never raises, and drops everything outside the allow-list.
        failing = SimpleNamespace(fault_cause=lambda: (_ for _ in ()).throw(RuntimeError("SECRET")))
        self.assertIsNone(censor.read_fault_cause(failing))
        self.assertIsNone(censor.read_fault_cause(object()))
        self.assertEqual(censor.read_fault_cause(ScalarEnv(PROBE_CAUSE)),
                         {"kind": "capacity", "capacity": CAPACITY_DETAIL})

    def test_tallies_and_detail_keys(self):
        rows = [{"censor_reason": None}, {"censor_reason": "turn_cap"},
                {"censor_reason": "capacity", "censor_detail": CAPACITY_DETAIL},
                {"censor_reason": "issued_combat_cards", "censor_detail": ISSUED_DETAIL},
                {"censor_reason": "capacity", "censor_detail": CAPACITY_DETAIL}]
        self.assertEqual(censor.tallies(rows), {
            "censored_by_reason": {"capacity": 2, "issued_combat_cards": 1, "turn_cap": 1},
            "censored_by_detail": {"capacity:combat_cards": 2, "issued_combat_cards": 1}})
        with self.assertRaises(ValueError):
            censor.tallies([{"censor_reason": "capacity", "censor_detail": None}])
        # envs keeps the same bound allow-list.
        sample = {"counter": "slow", "limit": 2, "attempted": 3, "power_id": "x y", "secret": "SECRET"}
        self.assertEqual(censor.bound_fields(sample), envs._bound_from_mapping(sample))


# --- the full-run harness (play_run, _play_job, _record_of) -------------------------------------------------------

class CensorRun(RecordingRun):
    """``RecordingRun`` whose ``fault_at``-th step raises ``error``, freezing with ``cause`` and record ``flags``.

    ``flags`` is ``(committed, gameplay_recorded)``, None for a record without ``fault``, or ``"partial"`` for a
    fault missing ``gameplay_recorded``. A ``gameplay_recorded`` fault keeps the step in the record.
    """

    def __init__(self, boundaries, *, fault_at, error, cause, flags=None, record=True):
        super().__init__(boundaries, record=record)
        self.censor_at, self.error, self.cause, self.flags = fault_at, error, cause, flags
        self.frozen, self.after_fault, self.resets = False, [], 0

    def reset(self, seed):
        self.resets += 1
        if self.frozen:
            self.after_fault.append("reset")
        return super().reset(seed)

    def step(self, action):
        if self.frozen:
            self.after_fault.append("step")
            raise RunStateError("frozen")
        if len(self.actions) == self.censor_at:
            self.frozen = True
            if isinstance(self.flags, tuple) and self.flags[1]:
                self.actions.append(action)
            raise self.error
        return super().step(action)

    def combat_view(self):
        if self.frozen:
            self.after_fault.append("combat_view")
        return super().combat_view()

    def fault_cause(self):
        return self.cause if self.frozen else None

    def record(self):
        raw = super().record()
        if raw is None or not self.frozen or self.flags is None:
            return raw
        document = json.loads(raw)
        if self.flags == "partial":
            document["fault"] = {"action": SECRET_ACTION, "committed": True}
        else:
            document["fault"] = {"action": SECRET_ACTION, "committed": self.flags[0],
                                 "gameplay_recorded": self.flags[1]}
        return json.dumps(document).encode()


def scenario():
    """``test_full_run_recording``'s boundaries plus a settled room after the elite, so a healthy run ends in death."""
    return [*_capped_scenario(), (_proceed(5), {"obs": _combat_frame(40, 80), "info": _lifecycle(
        active=False, entered=3, settled=3, last_exit=_exit(2, "gremlin_nob"))})]


# scenario(): boundary 0 a room, 1-2 two adjacent combats (visits 0 and 1), 3 a room, 4-5 an elite (visit 2).
# Accepted actions: 0 (room), 1 and 2 (combat), 3 (room; enters the elite), 4 and 5 (elite). Combat steps are
# actions 1, 2, 4 and 5; the third combat step is action 4. Fight starts: fight-000 at 1, fight-001 at 2,
# fight-002 at 4.
THIRD_COMBAT_STEP = 4
ENTERING_STEP = 3


class FullRunHarness:
    """Plays ``_play_job`` and ``_guarded_play_job`` over ``CensorRun`` fakes, with ``classify_start`` faked."""

    def __init__(self, *, record_replay, env_factory):
        self.record_replay, self.env_factory = record_replay, env_factory
        self.envs, self.classified = [], []

    def open_env(self, context):
        env = self.env_factory(len(self.envs))
        self.envs.append(env)
        return env

    def classify(self, record, steps, entry_id, *, partition):
        self.classified.append((steps, entry_id))
        return "supported"

    def context(self):
        return full.PlayContext(player_kind="checkpoint", teacher=None, checkpoint="fake", mapping=None,
                                priority_path=str(ROOT / full.PRIORITY_PATH), gym_revision="fake",
                                panel="selection-256", record_replay=self.record_replay)

    @contextlib.contextmanager
    def patched(self):
        heuristic = NoncombatHeuristic(DESCRIPTOR, CardPriority.load(ROOT / full.PRIORITY_PATH))
        with patch.object(full, "_resources", return_value=(FakeBridge(), FakeView(), heuristic, FakePlayer(), 6)), \
                patch.object(full, "_open_run_env", side_effect=self.open_env), \
                patch.object(full.run_recipes, "classify_start", side_effect=self.classify):
            yield

    def play(self, index=0, *, guarded=False):
        job = full.RunJob(index=index, seed=100 + index, run_id=f"run-{index:03d}", research_seed=7)
        with self.patched():
            return (full._guarded_play_job if guarded else full._play_job)((job, self.context()))


def _censor_env(at, error, cause, flags=None, *, record=True):
    def factory(ordinal):
        if ordinal == 0:
            return CensorRun(scenario(), fault_at=at, error=error, cause=cause, flags=flags, record=record)
        return RecordingRun(scenario())
    return factory


class FullRunCensorTests(unittest.TestCase):
    def _healthy(self, record_replay=True):
        harness = FullRunHarness(record_replay=record_replay, env_factory=lambda ordinal: RecordingRun(scenario()))
        return harness.play()

    def _assert_capacity_shape(self, harness, result, *, recorded):
        run, fights, env = result["run"], result["fights"], harness.envs[0]
        healthy = self._healthy(recorded)
        # The fight is censored with its detail; earlier fights settle normally.
        self.assertEqual([row["outcome"] for row in fights], ["victory", "victory", "censored"])
        self.assertEqual((fights[2]["censor_reason"], fights[2]["censor_detail"]), ("capacity", CAPACITY_DETAIL))
        self.assertEqual(fights[2]["steps"], 1)
        self.assertNotIn("censor_detail", fights[0])
        # The run is censored; decisions count the faulting action; no reward was delivered.
        self.assertEqual((run["censored"], run["censor_reason"], run["censor_detail"]),
                         (True, "capacity", CAPACITY_DETAIL))
        self.assertEqual(run["censor_fight"], "run-000/fight-002")
        self.assertEqual(run["censor_at"], {"act": 1, "floor": 4})
        self.assertEqual((run["decisions"], run["combat_decisions"]), (THIRD_COMBAT_STEP + 1, 3))
        self.assertEqual((run["episode_return"], run["reward_events"]), (0.0, {}))
        self.assertIsNone(run["terminal_reason"])
        self.assertFalse(run["victory"] or run["heart_victory"])
        self.assertEqual(set(run) - set(healthy["run"]), {"censor_detail", "censor_fight"})
        # The env is closed once, never reset or stepped (or read) after the fault.
        self.assertTrue(env.closed)
        self.assertEqual((env.after_fault, env.resets), ([], 1))
        self.assertNotIn(SECRET_ACTION["SECRET"], json.dumps({k: v for k, v in result.items() if k != "record"},
                                                              default=str))

    def test_play_job_capacity_shape(self):
        harness = FullRunHarness(record_replay=True, env_factory=_censor_env(
            THIRD_COMBAT_STEP, _capacity_error(), PROBE_CAUSE, (True, True)))
        result = harness.play()
        self._assert_capacity_shape(harness, result, recorded=True)
        # The record holds every accepted action, the faulting one included; earlier starts classify.
        self.assertEqual(len(json.loads(result["record"])["steps"]), THIRD_COMBAT_STEP + 1)
        self.assertEqual(harness.classified, [(1, "run-000_fight-000"), (2, "run-000_fight-001")])
        self.assertEqual([row["start_class"] for row in result["fight_starts"]],
                         ["supported", "supported", "censored"])
        # The next job opens a new env and plays normally.
        following = harness.play(1)
        self.assertEqual(len(harness.envs), 2)
        self.assertFalse(following["run"]["censored"])

    def test_play_job_capacity_shape_unrecorded(self):
        harness = FullRunHarness(record_replay=False, env_factory=_censor_env(
            THIRD_COMBAT_STEP, _capacity_error(), PROBE_CAUSE, record=False))
        result = harness.play()
        self._assert_capacity_shape(harness, result, recorded=False)
        self.assertNotIn("record", result)

    def test_play_job_bound_shape(self):
        harness = FullRunHarness(record_replay=True, env_factory=_censor_env(
            THIRD_COMBAT_STEP, _bound_error(), CORE_CAUSE, (True, False)))
        result = harness.play()
        run, fights, env = result["run"], result["fights"], harness.envs[0]
        self.assertEqual((run["censor_reason"], run["censor_detail"]), ("issued_combat_cards", ISSUED_DETAIL))
        self.assertEqual((fights[2]["outcome"], fights[2]["censor_detail"]), ("censored", ISSUED_DETAIL))
        self.assertEqual(run["decisions"], THIRD_COMBAT_STEP + 1)
        self.assertEqual((run["episode_return"], run["reward_events"]), (0.0, {}))
        # The record holds the accepted prefix only (the action is in fault.action) and is kept intact.
        self.assertEqual(len(json.loads(result["record"])["steps"]), run["decisions"] - 1)
        self.assertEqual(result["record"], env.record())
        self.assertEqual(harness.classified, [(1, "run-000_fight-000"), (2, "run-000_fight-001")])
        self.assertTrue(env.closed)
        self.assertEqual(env.after_fault, [])

    def test_unrecorded_bound_fails_closed(self):
        harness = FullRunHarness(record_replay=False, env_factory=_censor_env(
            THIRD_COMBAT_STEP, _bound_error(), CORE_CAUSE, record=False))
        with self.assertRaises(full.WorkerFault) as raised:
            harness.play(guarded=True)
        self.assertIn("run-000", str(raised.exception))
        env = harness.envs[0]
        self.assertTrue(env.closed)
        self.assertEqual(env.after_fault, [])
        self.assertEqual(len(harness.envs), 1)

    def test_recorded_bound_committed_flag(self):
        cases = {"committed": ((True, False), True), "uncommitted (a bare RunError::Bound)": ((False, False), False),
                 "no fault in the record": (None, False)}
        for name, (flags, censors) in cases.items():
            with self.subTest(name):
                harness = FullRunHarness(record_replay=True, env_factory=_censor_env(
                    THIRD_COMBAT_STEP, _bound_error(), CORE_CAUSE, flags))
                if censors:
                    self.assertEqual(harness.play()["run"]["censor_reason"], "issued_combat_cards")
                else:
                    with self.assertRaises(full.WorkerFault):
                        harness.play(guarded=True)
                self.assertEqual(harness.envs[0].after_fault, [])
                self.assertTrue(harness.envs[0].closed)

    def test_unrecorded_capacity_commit_rule(self):
        """T1-P1: a capacity cause read after a step censors, whatever the text; nothing else does.

        Source (Gym v1.2.9, read with ``git show``): a ``Capacity`` cause after ``step()`` is always a publication
        failure after the action committed.

        - Run (``crates/spire-env/src/run_session.rs`` ``step_with_status_into``, 1356-1390): ``step_offered`` applies
          the action (1366), a core error there is a ``Core`` cause (1367-1371), the step is pushed to the record
          (1375-1376) and only the publication (1382) can fail with ``Capacity``, frozen ``committed=true,
          gameplay_recorded=true`` (1385-1387).
        - Standalone (``crates/spire-env/src/combat_training.rs`` ``step_with_status_into``, 355-380): ``run.step``
          applies the action (360) before ``publish`` (372); a publication failure freezes ``committed=true`` (377),
          a compact ``Capacity`` kept as ``encoding_cause`` (374-375) and returned by ``fault_cause`` (172-174), the
          dense ``Capacity`` as the fault itself.
        """
        for text in (RUN_TEXT, DENSE_TEXT, "any other text"):
            with self.subTest(text=text):
                harness = FullRunHarness(record_replay=False, env_factory=_censor_env(
                    THIRD_COMBAT_STEP, RunFaultError(text), PROBE_CAUSE, record=False))
                self.assertEqual(harness.play()["run"]["censor_reason"], "capacity")
        for cause in (CORE_CAUSE, {"kind": "delivery_fault", "message": RUN_TEXT}, None):
            with self.subTest(cause=cause):
                harness = FullRunHarness(record_replay=False, env_factory=_censor_env(
                    THIRD_COMBAT_STEP, RunFaultError(RUN_TEXT), cause, record=False))
                with self.assertRaises(full.WorkerFault):
                    harness.play(guarded=True)
        # A capacity at reset is an error: play_run never classifies a reset fault.
        class ResetFault(RecordingRun):
            def reset(self, seed):
                raise RunFaultError(DENSE_TEXT)

            def fault_cause(self):
                return PROBE_CAUSE
        harness = FullRunHarness(record_replay=False, env_factory=lambda ordinal: ResetFault(scenario()))
        with self.assertRaises(full.WorkerFault):
            harness.play(guarded=True)

    def test_recorded_unrelated_fault_never_reads_the_record(self):
        """A recorded run's step fault that is not a supported censor shape is classified from its retained cause
        alone: the record is never exported, and the original exception surfaces unchanged."""

        class NoRecordRead(CensorRun):
            def record(self):
                self.record_calls += 1
                raise AssertionError("the record was read for an unrelated fault")

        cases = {"redacted core fault": (RunFaultError("native Run fault; inspect privileged reproduction"),
                                         CORE_CAUSE),
                 "another bound": (_bound_error("maximum_hp"), CORE_CAUSE),
                 "a delivery fault": (RunFaultError(RUN_TEXT), {"kind": "delivery_fault", "message": "x"}),
                 "no cause": (RunFaultError(RUN_TEXT), None),
                 "not a native fault": (ValueError("bad action"), PROBE_CAUSE)}
        for name, (error, cause) in cases.items():
            with self.subTest(name):
                def factory(ordinal, error=error, cause=cause):
                    env = NoRecordRead(scenario(), fault_at=THIRD_COMBAT_STEP, error=error, cause=cause,
                                       flags=(True, True))
                    env.record_calls = 0
                    return env
                harness = FullRunHarness(record_replay=True, env_factory=factory)
                with self.assertRaises(type(error)) as raised:
                    harness.play()
                self.assertIs(raised.exception, error)
                env = harness.envs[0]
                self.assertEqual((env.record_calls, env.after_fault), (0, []))
                self.assertTrue(env.closed)

    def test_recorded_censor_reads_the_record_once(self):
        """An eligible recorded censor reads the record once; ``_record_of`` validates those same bytes."""
        for error, cause, flags in ((_capacity_error(), PROBE_CAUSE, (True, True)),
                                    (_bound_error(), CORE_CAUSE, (True, False))):
            with self.subTest(error=str(error)):
                calls = []

                def factory(ordinal, error=error, cause=cause, flags=flags):
                    env = CensorRun(scenario(), fault_at=THIRD_COMBAT_STEP, error=error, cause=cause, flags=flags)
                    original = env.record

                    def record():
                        calls.append(len(env.actions))
                        return original()
                    env.record = record
                    return env
                harness = FullRunHarness(record_replay=True, env_factory=factory)
                result = harness.play()
                self.assertTrue(result["run"]["censored"])
                self.assertEqual(len(calls), 1)
                self.assertNotIn("fault_record", result)

    def test_record_invariant_violations(self):
        cases = {"capacity with decisions - 1 steps": (_capacity_error(), PROBE_CAUSE, (True, False)),
                 "bound with decisions steps": (_bound_error(), CORE_CAUSE, (True, True)),
                 "a missing flag": (_capacity_error(), PROBE_CAUSE, "partial")}
        for name, (error, cause, flags) in cases.items():
            with self.subTest(name):
                harness = FullRunHarness(record_replay=True,
                                         env_factory=_censor_env(THIRD_COMBAT_STEP, error, cause, flags))
                with patch.object(full, "_play_job", wraps=full._play_job), \
                        self.assertRaises((full.RunFault, full.WorkerFault)) as raised:
                    harness.play()
                self.assertIsInstance(raised.exception, full.RunFault)
                self.assertNotIn(SECRET_ACTION["SECRET"], str(raised.exception))

    def test_record_invariant_unchanged_without_censor(self):
        class Unread(RecordingRun):
            """A record whose fault flags would be inconsistent if anyone read them."""

            def record(self):
                document = json.loads(super().record())
                document["fault"] = {"action": SECRET_ACTION, "committed": "not read", "gameplay_recorded": None}
                return json.dumps(document).encode()

        env = Unread(scenario())
        env.actions = [0, 0, 0]
        job = full.RunJob(index=0, seed=1, run_id="run-000", research_seed=1)
        self.assertEqual(full._record_of(env, job, 3), env.record())
        for reason in (None, "turn_cap", "fight_cap", "run_cap"):
            with self.subTest(reason=reason):
                self.assertEqual(full._record_of(env, job, 3, reason), env.record())
                with self.assertRaises(full.RunFault):
                    full._record_of(env, job, 2, reason)
        # A healthy recorded job still classifies every start.
        harness = FullRunHarness(record_replay=True, env_factory=lambda ordinal: RecordingRun(scenario()))
        result = harness.play()
        self.assertEqual(len(json.loads(result["record"])["steps"]), result["run"]["decisions"])
        self.assertEqual(len(harness.classified), 3)

    def test_bound_prefix_start_kept(self):
        # A start whose prefix ends just before the faulting action (at len(steps)) classifies normally.
        record = json.dumps({"steps": [{"action": 0}] * 4, "fault": {"committed": True,
                                                                     "gameplay_recorded": False}}).encode()
        starts = [{"case_id": "run-000/fight-000", "run_id": "run-000", "steps": 4, "act": 1, "floor": 2,
                   "boss": False, "kind": "hallway", "encounter": "cultist", "censored": False},
                  {"case_id": "run-000/fight-001", "run_id": "run-000", "steps": 4, "act": 1, "floor": 2,
                   "boss": False, "kind": "hallway", "encounter": None, "censored": True}]
        harness = FullRunHarness(record_replay=True, env_factory=None)
        with harness.patched():
            rows = full.classify_fight_starts(starts, record, "selection")
        self.assertEqual(harness.classified, [(4, "run-000_fight-000")])
        self.assertEqual([row["start_class"] for row in rows], ["supported", "censored"])
        # The no-open-fight shape: every earlier start stays eligible.
        harness = FullRunHarness(record_replay=True, env_factory=_censor_env(
            ENTERING_STEP, _bound_error(), CORE_CAUSE, (True, False)))
        result = harness.play()
        self.assertIsNone(result["run"]["censor_fight"])
        self.assertEqual(harness.classified, [(1, "run-000_fight-000"), (2, "run-000_fight-001")])
        self.assertEqual(len(json.loads(result["record"])["steps"]), ENTERING_STEP)

    def test_censor_on_noncombat_step_entering_combat(self):
        harness = FullRunHarness(record_replay=True, env_factory=_censor_env(
            ENTERING_STEP, _capacity_error(), PROBE_CAUSE, (True, True)))
        result = harness.play()
        run = result["run"]
        self.assertEqual(len(result["fights"]), 2)  # the entered fight has no start and no row
        self.assertEqual((run["censored"], run["censor_reason"], run["censor_fight"]), (True, "capacity", None))
        self.assertEqual((run["decisions"], run["combat_decisions"]), (ENTERING_STEP + 1, 2))
        self.assertEqual([row["start_class"] for row in result["fight_starts"]], ["supported", "supported"])

    def test_read_fault_not_counted(self):
        class ReadFault(RecordingRun):
            def combat_view(self):
                if len(self.actions) == 2:
                    raise RunFaultError(DENSE_TEXT)
                return super().combat_view()

            def fault_cause(self):
                return PROBE_CAUSE

        harness = FullRunHarness(record_replay=False, env_factory=lambda ordinal: ReadFault(scenario()))
        with self.assertRaises(full.WorkerFault):
            harness.play(guarded=True)
        self.assertEqual(harness.envs[0].actions, [0, 0])  # no further accepted action
        self.assertTrue(harness.envs[0].closed)

    def test_non_censor_fault_raises(self):
        harness = FullRunHarness(record_replay=True, env_factory=_censor_env(
            THIRD_COMBAT_STEP, RunFaultError("native Run fault; inspect privileged reproduction"), CORE_CAUSE,
            (True, False)))
        with self.assertRaises(full.WorkerFault):
            harness.play(guarded=True)
        self.assertEqual(harness.envs[0].after_fault, [])
        self.assertEqual(len(harness.envs), 1)

    def test_aggregates_and_harness_hook(self):
        harness = FullRunHarness(record_replay=False, env_factory=_censor_env(
            THIRD_COMBAT_STEP, _capacity_error(), PROBE_CAUSE, record=False))
        censored = harness.play()["run"]
        healthy = harness.play(1)["run"]
        capped = {**healthy, "index": 2, "censored": True, "censor_reason": "run_cap"}
        aggregates = full._aggregate([censored, healthy, capped])
        self.assertEqual(aggregates["censored"], {"capacity": 1, "run_cap": 1})
        self.assertEqual(aggregates["censored_by_reason"], {"capacity": 1, "run_cap": 1})
        self.assertEqual(aggregates["censored_by_detail"], {"capacity:combat_cards": 1})
        self.assertEqual(full.CENSOR_REASONS, ("turn_cap", "fight_cap", "run_cap", "capacity",
                                               "issued_combat_cards"))
        # The test-only capacity hook: unset by default, refused with spawned workers, passed to the RunEnv.
        self.assertIsNone(full._TEST_RUN_CAPACITIES)
        with patch.object(full, "_TEST_RUN_CAPACITIES", {"combat_cards": 12}):
            with self.assertRaisesRegex(ValueError, "--parallel 1"):
                full.run_chunk(SimpleNamespace(parallel=2), Path("unused"))
            made = []
            fake_gym = SimpleNamespace(RunEnv=lambda *args, **kwargs: made.append(kwargs) or object())
            with patch.dict("sys.modules", {"spire_lab": SimpleNamespace(gymnasium=fake_gym),
                                            "spire_lab.gymnasium": fake_gym}):
                full._open_run_env(harness.context())
            self.assertEqual(made[0]["capacities"], {"combat_cards": 12})



# --- play_fight and recipe_eval -------------------------------------------------------------------------------------

def _one_legal_frame(turn=1):
    frame = _combat_frame(50, 80, [], turn=turn)
    frame["action_mask"] = [1, 0, 0]
    return frame


class FightEnv:
    """A scalar fight env whose first step raises ``error`` (``fault_cause`` returns ``cause`` afterwards)."""

    def __init__(self, error, cause):
        self.error, self.cause, self.faulted, self.steps = error, cause, False, 0

    def reset(self, *args, **kwargs):
        return _one_legal_frame(), {"phase": "decision"}

    def step(self, action):
        self.steps += 1
        self.faulted = True
        raise self.error

    def fault_cause(self):
        return self.cause if self.faulted else None


class FakeVector:
    def __init__(self, error=None):
        self.error, self.faulted, self.closed = error, False, False

    def step(self, actions):
        self.faulted = True
        raise self.error

    def fault_cause(self, slot):
        return PROBE_CAUSE if self.faulted and slot == 0 else None


class FakeStandalone:
    def __init__(self):
        self.steps = 0

    def step(self, action):
        self.steps += 1
        raise AssertionError("the standalone is stepped only after the vector delivered")


class FightVocabularyTests(unittest.TestCase):
    CASE = {"case_id": "rs256/run-000/fight-000", "entry": {"id": "x"}, "environment_seed": 1}

    def _play(self, env):
        # _SearchFight.step builds its action array with numpy (container-only); a host stand-in suffices.
        numpy = SimpleNamespace(asarray=lambda values, dtype=None: list(values))
        with patch.dict("sys.modules", {"numpy": numpy}):
            return teacher_entry.play_fight(env, self.CASE, FakeView(), 6, {"samples": 1}, research_seed=1)

    def test_play_fight_and_recipe_eval_vocab(self):
        # play_fight on a scalar env: censored, with the detail; the faulting action counts.
        fight, decisions = self._play(FightEnv(RunFaultError(COMPACT_TEXT), PROBE_CAUSE))
        self.assertEqual((fight["outcome"], fight["censor_reason"], fight["censor_detail"], fight["steps"]),
                         ("censored", "capacity", CAPACITY_DETAIL, 1))
        self.assertEqual(len(decisions), 1)
        self.assertIsNone(fight["hp_after_cleanup"])
        # play_fight on the labeller's vector-plus-standalone fight: the vector's slot status is the evidence.
        vector, standalone = FakeVector(BatchFaultError([PROBE_SLOT])), FakeStandalone()
        fight, _ = self._play(_VectorFight(vector, standalone))
        self.assertEqual((fight["outcome"], fight["censor_detail"]), ("censored", CAPACITY_DETAIL))
        self.assertEqual(standalone.steps, 0)
        for record in ({**PROBE_SLOT, "committed": False}, {**PROBE_SLOT, "stage": "reset"}):
            with self.subTest(record=record), self.assertRaises(BatchFaultError):
                self._play(_VectorFight(FakeVector(BatchFaultError([record])), FakeStandalone()))
        # Errors stay errors: an unrecorded bound, a core fault.
        for error, cause in ((_bound_error(), CORE_CAUSE), (RunFaultError("native"), CORE_CAUSE)):
            with self.subTest(error=str(error)), self.assertRaises(RunFaultError):
                self._play(FightEnv(error, cause))

        # recipe_eval student mode: incomplete, with the reason and detail.
        job = {"panel_index": 0, "shard": "s", "local": 0, "environment_seed": 1, "entry": {"id": "x"}}
        env = FightEnv(RunFaultError(COMPACT_TEXT), PROBE_CAUSE)
        row, _ = recipe_eval.play_case(env, job, FakeView(), None, 6, FakePlayer(), snapshot=lambda o, s: o)
        self.assertEqual((row["outcome"], row["censor_reason"], row["censor_detail"], row["steps"]),
                         ("incomplete", "capacity", CAPACITY_DETAIL, 1))
        with self.assertRaises(RunFaultError):
            recipe_eval.play_case(FightEnv(_bound_error(), CORE_CAUSE), job, FakeView(), None, 6, FakePlayer(),
                                  snapshot=lambda o, s: o)
        # recipe_eval teacher mode (the RS teacher row conversion): incomplete, the detail carried.
        self.assertEqual(recipe_eval._CENSORS["capacity"], "capacity")
        self.assertEqual(recipe_eval._CENSORS["issued_combat_cards"], "issued_combat_cards")
        teacher_job = recipe_eval.TeacherJob(case=self.CASE, shard="s", local=0, panel_index=0, research_seed=1,
                                             record=b"")
        row, _ = recipe_eval.play_teacher_case(FightEnv(RunFaultError(COMPACT_TEXT), PROBE_CAUSE), teacher_job,
                                               FakeView(), 6, {"samples": 1}, lambda observation: {"strike": 5})
        self.assertEqual((row["outcome"], row["censor_reason"], row["censor_detail"]),
                         ("incomplete", "capacity", CAPACITY_DETAIL))
        rows = {"a": row, "b": {**row, "outcome": "win", "censor_reason": None}}
        self.assertEqual(recipe_eval._censor_tallies(rows), {
            "censored_by_reason": {"capacity": 1}, "censored_by_detail": {"capacity:combat_cards": 1}})

    def test_labelling_refuses_fault_censored_fights(self):
        from scripts.neural import distill_label_entry as label

        self.assertTrue(hasattr(label, "refuse_fault_censor"))
        with self.assertRaisesRegex(RuntimeError, "truncation rule"):
            label.refuse_fault_censor({"censor_reason": "capacity"})
        label.refuse_fault_censor({"censor_reason": "turn_cap"})
        label.refuse_fault_censor({"censor_reason": None})

    def test_value_probe_confirm_accepts_fault_reasons(self):
        expect = {"max_steps": 1024, "max_turn_actions": 500}
        row = {"case_id": "c", "steps": 3, "outcome": "censored", "censor_reason": "capacity",
               "censor_detail": CAPACITY_DETAIL}
        value_probe_confirm._check_fight_end(row, "arm", expect)
        with self.assertRaises(value_probe_confirm.ConfirmationInvalid):
            value_probe_confirm._check_fight_end({**row, "censor_detail": None}, "arm", expect)
        with self.assertRaises(value_probe_confirm.ConfirmationInvalid):
            value_probe_confirm._check_fight_end({**row, "censor_reason": "budget"}, "arm", expect)


class _VectorFight(teacher_entry._SearchFight):
    """The labeller's fight over fake envs (its step is the real ``_SearchFight.step``)."""

    def __init__(self, vector, standalone):
        super().__init__(vector, standalone)

    def reset(self, case):
        return _one_legal_frame(), {"phase": "decision"}


# --- the driver -> collector -> runner -> panel_eval chain ----------------------------------------------------------

class ProbeVector(FakeCompactVector):
    """The compact fake vector raising the probe's freeze status; ``fault_cause(slot)`` as the probe recorded."""

    plan: dict = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.faulted, self.cause_reads, self.closed_before_cause = False, [], False

    def environment_spec(self):
        return super().environment_spec() | {"partition": self.plan.get("partition", "selection")}

    def reset(self, *, seed=None, options=None):
        if self.plan.get("reset_error") is not None:
            self.calls.append("reset")
            self.faulted = True
            raise self.plan["reset_error"]
        return super().reset(seed=seed, options=options)

    def step(self, actions):
        if self.plan.get("step_error") is not None:
            self.calls.append("step")
            self.faulted = True
            if self.plan.get("close_error") is not None:
                self.next_close_error = self.plan["close_error"]
            raise self.plan["step_error"]
        return super().step(actions)

    def fault_cause(self, slot):
        self.cause_reads.append(slot)
        self.closed_before_cause |= self.closed
        causes = self.plan.get("causes", {0: PROBE_CAUSE})
        return causes.get(slot) if self.faulted else None


def _native(config):
    return SimpleNamespace(
        build_info=lambda: {"extension": "spire-python", "revision": config.environment_revision, "dirty": False,
                            "profile": "release", "source_digest": GYM_V1_2_0_CONTRACT.build.source_digest,
                            "file_digest": GYM_V1_2_0_CONTRACT.build.file_digest,
                            "features": ["spire-python/extension"]},
        CombatInputError=standard_env_tests.FakeCombatInputError, CombatStateError=standard_env_tests.FakeStateError,
        RunInputError=standard_env_tests.FakeInputError, RunStateError=standard_env_tests.FakeStateError,
        RunFaultError=RunFaultError, BatchFaultError=BatchFaultError)


def _panel():
    train = json.loads((ROOT / "configs/cases/neural/standard-standalone-train.json").read_text())
    case = {**train["cases"][0], "case_id": "capacity-case-0", "lineage_id": "lineage:capacity:0",
            "environment_seed": environment_seed_for("selection", replica=0, ordinal=0)}
    manifest = {"schema": train["schema"], "split": "selection", "partition": "selection", "cases": [case]}
    return {"schema": "spire-learn-standard-panel-v2", "manifest": manifest, "split": "selection",
            "manifest_sha256": content_sha256(json_value(manifest)), "panel_sha256": "0" * 64,
            "annotations": {"capacity-case-0": {"level": 0, "act": 1, "room_kind": "monster", "tags": []}}}


class Chain:
    """``panel_eval.evaluate_panel`` -> runner -> collector -> real ``envs`` driver -> ``ProbeVector``."""

    def __init__(self, testcase, **plan):
        directory = tempfile.TemporaryDirectory(dir=ARTIFACTS)
        testcase.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.plan, self.vectors = plan, []

    def run(self):
        made, plan = self.vectors, self.plan

        class Vector(ProbeVector):
            def __init__(inner, *args, **kwargs):
                super().__init__(*args, **kwargs)
                inner.plan = plan
                inner._parsed_schema = parse_combat_descriptor(inner.observation_spec(),
                                                               revision=config_holder[0].environment_revision)
                made.append(inner)

        config_holder = []

        def load_config(path):
            config = load_neural_config(path)
            config_holder[:] = [config]
            return config

        def create_runtime(config, **kwargs):
            native = envs._NativeRuntime(standard_env_tests._NumpyStub(), _native(config), object, object, Vector)
            with patch.object(envs, "_load_native_runtime", return_value=native):
                return runner.create_runtime(config, purpose="evaluate", policy_kind="end-turn-last-v1",
                                             action_selection="deterministic")

        reports = {}

        def evaluate(config, **kwargs):
            report = runner.evaluate_policy(config, **kwargs)
            reports[config.cases.for_mode(config.mode)[0].case_id] = report
            return report

        deps = {"load_recipe": lambda path: SimpleNamespace(gym_revision=None), "build_panel": lambda recipe: _panel(),
                "load_config": load_config, "preflight": lambda *args, **kwargs: None,
                "create_runtime": create_runtime, "evaluate": evaluate,
                "summarize": stream_runner.summarize_standard_reports}
        settings = {"action_selection": "deterministic", "case_actions": 8, "case_seconds": 60}
        summary = {"checkpoints": [{"label": "final", "path": str(self.root / "unused")}]}
        started = time.monotonic()
        budget = panel_eval.Budget(training=started + 3600, total=started + 3600)
        journal = panel_eval.Journal(self.root / "journal.jsonl", time.monotonic, started)
        gate = panel_eval.GpuGate({}, {}, time.monotonic, journal, budget)
        panel_eval.evaluate_panel(summary, deps, {"gym_revision": "fake", "evaluation": settings}, COMPACT_TEMPLATE,
                                  self.root / "recipe", self.root / "out", budget, gate, time.monotonic, journal,
                                  lambda: None, labels=["final"])
        self.reports = reports
        return summary["evaluations"]["final"]

    def texts(self):
        return "".join(path.read_text(errors="replace") for path in self.root.rglob("*") if path.is_file())


class ChainTests(unittest.TestCase):
    def _assert_no_native_text(self, chain, evaluation):
        payload = json.dumps(evaluation, default=str) + chain.texts() + json.dumps(
            {case: report.summary for case, report in chain.reports.items()}, default=str)
        for text in NATIVE_TEXTS:
            self.assertNotIn(text, payload)

    def test_driver_collector_runner_panel_chain(self):
        chain = Chain(self, step_error=BatchFaultError([PROBE_SLOT]))
        evaluation = chain.run()
        case = evaluation["cases"]["capacity-case-0"]
        self.assertEqual((case["outcome"], case["censor_reason"], case["censor_detail"]),
                         ("incomplete", "capacity", CAPACITY_DETAIL))
        self.assertEqual(evaluation["status"], "complete")
        summary = evaluation["summary"]
        self.assertEqual((summary["failures"], summary["censored_cases"]), ([], ["capacity-case-0"]))
        self.assertEqual((summary["censored_by_reason"], summary["censored_by_detail"]),
                         ({"capacity": 1}, {"capacity:combat_cards": 1}))
        # The cause was read once, for slot 0, before the env closed; nothing was retried.
        vector = chain.vectors[0]
        self.assertEqual((vector.cause_reads, vector.closed_before_cause, vector.closed), ([0], False, True))
        self.assertEqual(vector.calls.count("step"), 1)
        report = chain.reports["capacity-case-0"]
        fault = report.summary["collection"]["fault"]
        self.assertEqual((fault["phase"], fault["delivery"], fault["operation_slots"]),
                         ("step", "committed_unpublished", 1))
        self.assertEqual(fault["censor"], {"reason": "capacity", "detail": CAPACITY_DETAIL,
                                           "gameplay_recorded": None})
        self.assertEqual(stream_runner.fault_censor_reason(report), "capacity")
        self._assert_no_native_text(chain, evaluation)

    def test_chain_failures(self):
        cases = {
            "missing slot status": {"step_error": BatchFaultError([])},
            "committed None": {"step_error": BatchFaultError([{**PROBE_SLOT, "committed": None}])},
            "committed False": {"step_error": BatchFaultError([{**PROBE_SLOT, "committed": False}])},
            "wrong stage": {"step_error": BatchFaultError([{**PROBE_SLOT, "stage": "autoreset"}])},
            "failed cleanup": {"step_error": BatchFaultError([PROBE_SLOT]),
                               "close_error": RuntimeError("SECRET close failure")},
            "no cause": {"step_error": BatchFaultError([PROBE_SLOT]), "causes": {}},
            "core cause": {"step_error": BatchFaultError([PROBE_SLOT]), "causes": {0: CORE_CAUSE}},
            "reset fault": {"reset_error": BatchFaultError([{**PROBE_SLOT, "stage": "reset", "committed": False}])},
            "plain RunFaultError": {"step_error": RunFaultError(COMPACT_TEXT)},
        }
        for name, plan in cases.items():
            with self.subTest(name):
                chain = Chain(self, **plan)
                evaluation = chain.run()
                case = evaluation["cases"]["capacity-case-0"]
                self.assertEqual(case["outcome"], "failed")
                self.assertNotIn("censor_reason", case)
                self.assertEqual(evaluation["status"], "operational_failure")
                self.assertIsNone(stream_runner.fault_censor_reason(chain.reports["capacity-case-0"]))
                self._assert_no_native_text(chain, evaluation)

    def test_two_slot_batch_is_never_censored(self):
        config = load_neural_config(COMPACT_TEMPLATE)
        self.assertGreater(config.rollout_rows, 1)
        cases = {"second slot's fault": [{**PROBE_SLOT, "status": "unaffected", "committed": False}, PROBE_SLOT],
                 "both committed": [PROBE_SLOT] + [PROBE_SLOT] * (config.rollout_rows - 1)}
        for name, slots in cases.items():
            with self.subTest(name):
                plan = {"partition": "train", "step_error": BatchFaultError(slots),
                        "causes": {slot: PROBE_CAUSE for slot in range(config.rollout_rows)}}
                made = []

                class Vector(ProbeVector):
                    def __init__(inner, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        inner.plan = plan
                        inner._parsed_schema = parse_combat_descriptor(inner.observation_spec(),
                                                                       revision=config.environment_revision)
                        made.append(inner)

                native = envs._NativeRuntime(standard_env_tests._NumpyStub(), _native(config), object, object, Vector)
                with patch.object(envs, "_load_native_runtime", return_value=native):
                    driver = envs.make_driver(config, config.cases)
                driver.reset(seeds=[1] * driver.batch_size, entry_ids=[None] * driver.batch_size)
                with self.assertRaises(envs.DriverFault) as caught:
                    driver.step([0] * driver.batch_size)
                evidence = caught.exception.evidence
                fault = runner._diagnostic_projection(CollectionDiagnostics(fault=_evaluate_fault(evidence)))["fault"]
                report = SimpleNamespace(summary=_report_summary(fault), exit_code=1)
                self.assertIsNone(stream_runner.fault_censor_reason(report))
                self.assertGreater(evidence.operation_slots, 1)

    def test_each_layer_refuses_on_its_own(self):
        """The predicate and the driver's delivery rule each refuse, whatever the other layers recorded."""
        censored = {"phase": "step", "operation_slots": 1, "delivery": "committed_unpublished",
                    "censor": {"reason": "capacity", "detail": CAPACITY_DETAIL, "gameplay_recorded": None}}
        report = SimpleNamespace(summary=_report_summary(censored), exit_code=1)
        self.assertEqual(stream_runner.fault_censor_reason(report), "capacity")
        for change in ({"close_error": "RuntimeError: close"}, {"delivery": "unknown"}, {"operation_slots": 2},
                       {"phase": "reset"}, {"censor": {"reason": "capacity", "detail": {}, "gameplay_recorded": None}}):
            with self.subTest(change=change):
                summary = _report_summary({**censored, **change})
                self.assertIsNone(stream_runner.fault_censor_reason(SimpleNamespace(summary=summary, exit_code=1)))
        for change in ({"lifecycle": {"close_errors": [{"exception_type": "OSError"}]}},
                       {"stop_reason": "artifact_or_runner_failure"}, {"operation": "train"}):
            with self.subTest(change=change):
                summary = {**_report_summary(censored), **change}
                self.assertIsNone(stream_runner.fault_censor_reason(SimpleNamespace(summary=summary, exit_code=1)))
        statuses = (envs.NativeSlotStatus(0, "encode", None),)
        self.assertFalse(envs.CombatDriver._committed_unpublished(statuses, (0,), 1))
        for status in (envs.NativeSlotStatus(0, "encode", False), envs.NativeSlotStatus(0, "reset", True)):
            self.assertFalse(envs.CombatDriver._committed_unpublished((status,), (0,), 1))
        self.assertTrue(envs.CombatDriver._committed_unpublished((envs.NativeSlotStatus(0, "encode", True),),
                                                                (0,), 1))
        self.assertFalse(envs.CombatDriver._committed_unpublished((), (0,), 1))

    def test_terminal_status_must_be_the_collection_faults(self):
        """The predicate needs the collection fault's own terminal status and a matching receipt; the ordinary
        ``operation_error`` of a valid collection fault is accepted."""
        censored = {"phase": "step", "operation_slots": 1, "delivery": "committed_unpublished",
                    "censor": {"reason": "capacity", "detail": CAPACITY_DETAIL, "gameplay_recorded": None}}
        valid = _report_summary(censored)
        self.assertIn("operation_error", valid["lifecycle"])
        self.assertEqual(stream_runner.fault_censor_reason(SimpleNamespace(summary=valid, exit_code=1)), "capacity")
        finalize = {"exception_type": "RuntimeError", "message": "finalize failed"}
        changes = {
            "artifact status": {"status": "artifact_failure"},
            "receipt status": {"lifecycle": {**valid["lifecycle"], "status": "artifact_failure"}},
            "summary exit code": {"exit_code": 0},
            "receipt exit code": {"lifecycle": {**valid["lifecycle"], "exit_code": 0}},
            "receipt names another error": {"lifecycle": {**valid["lifecycle"], "operation_error": finalize}},
            "no receipt error": {"lifecycle": {k: v for k, v in valid["lifecycle"].items()
                                               if k != "operation_error"}},
            "summary fault differs": {"fault": finalize},
            "not the driver's fault": {"fault": finalize, "lifecycle": {**valid["lifecycle"],
                                                                        "operation_error": finalize}},
            "a fatal error": {"fatal_error": finalize},
        }
        for name, change in changes.items():
            with self.subTest(name):
                report = SimpleNamespace(summary={**valid, **change}, exit_code=1)
                self.assertIsNone(stream_runner.fault_censor_reason(report))
        self.assertIsNone(stream_runner.fault_censor_reason(SimpleNamespace(summary=valid, exit_code=0)))

    def test_finalization_failure_after_eligible_fault(self):
        """``writer.finalize`` fails after an eligible fault and the failure summary cannot be rebuilt, so the
        collection-fault summary survives with the finalization error on its receipt: not a censor."""
        real_finalize, real_base = NeuralWriter.finalize, runner._base_summary
        state = {"failed": False}

        def finalize(writer, summary):
            if summary.get("stop_reason") == "collection_fault" and not state["failed"]:
                state["failed"] = True
                raise RuntimeError("finalize failed")
            return real_finalize(writer, summary)

        def base_summary(*args, **kwargs):
            if state["failed"]:
                raise RuntimeError("failure summary rebuild failed")
            return real_base(*args, **kwargs)

        chain = Chain(self, step_error=BatchFaultError([PROBE_SLOT]))
        with patch.object(NeuralWriter, "finalize", finalize), patch.object(runner, "_base_summary", base_summary):
            evaluation = chain.run()
        report = chain.reports["capacity-case-0"]
        self.assertTrue(state["failed"])
        # The stale summary still names the eligible fault; the receipt names the finalization error.
        self.assertEqual(report.summary["stop_reason"], "collection_fault")
        self.assertEqual(report.summary["collection"]["fault"]["censor"]["reason"], "capacity")
        self.assertEqual(report.summary["lifecycle"]["operation_error"]["exception_type"], "RuntimeError")
        self.assertIsNone(stream_runner.fault_censor_reason(report))
        case = evaluation["cases"]["capacity-case-0"]
        self.assertEqual(case["outcome"], "failed")
        self.assertNotIn("censor_reason", case)

    def test_collector_train_still_fails_closed(self):
        evidence = envs.DriverFaultEvidence(
            phase="step", accepted_prefix=0, failed_operation=1, delivery="committed_unpublished",
            exception_type="BatchFaultError", message="redacted", operation_slots=1, operation_slot_indices=(0,),
            known_current_delivery_slots=1,
            slot_statuses=(envs.NativeSlotStatus(0, "encode", True, censor.fault_censor(
                None, PROBE_CAUSE, phase="step", committed=True)),))
        error = envs.DriverFault(evidence)
        faults = {operation: _collection_fault(evidence, operation) for operation in ("train", "evaluate")}
        self.assertIsNone(faults["train"].censor)
        self.assertEqual(faults["evaluate"].censor.reason, "capacity")
        self.assertEqual((faults["train"].delivery, faults["evaluate"].close_error), ("committed_unpublished", None))
        self.assertIn("committed_unpublished", str(error))
        # A train report keeps the collection fault fatal: no censor is projected.
        projection = runner._diagnostic_projection(CollectionDiagnostics(fault=faults["train"]))
        self.assertNotIn("censor", projection["fault"])
        report = SimpleNamespace(summary=_report_summary(projection["fault"], operation="train"), exit_code=1)
        self.assertIsNone(stream_runner.fault_censor_reason(report))
        with self.assertRaises(Exception):
            CollectionFault(phase="step", exception_type="DriverFault", message="m", censor="capacity")

    def test_stream_runner_aggregates_detail(self):
        chain = Chain(self, step_error=BatchFaultError([PROBE_SLOT]))
        chain.run()
        report = chain.reports["capacity-case-0"]
        summary = stream_runner.summarize_standard_reports(_panel(), {"capacity-case-0": report})
        self.assertEqual((summary["status"], summary["failures"]), ("incomplete", []))
        self.assertEqual(summary["total"]["censored"], 1)
        self.assertEqual(summary["censored_by_reason"], {"capacity": 1})
        self.assertEqual(summary["censored_by_detail"], {"capacity:combat_cards": 1})
        self.assertEqual(stream_runner.case_censor_fields(report),
                         {"censor_reason": "capacity", "censor_detail": CAPACITY_DETAIL})
        # A budget censor keeps its reason and has no detail.
        budget = SimpleNamespace(summary={"stop_reason": "turn_action_budget",
                                          "collection": {"stop_reason": "turn_action_budget"}})
        with patch.object(stream_runner, "is_censored_case_report", return_value=True):
            self.assertEqual(stream_runner.case_censor_fields(budget), {"censor_reason": "turn_action_budget"})


def _collection_fault(evidence, operation):
    fake = SimpleNamespace(config=SimpleNamespace(operation=operation), _phase="step", _batch_size=1,
                           _current_operation_slots=1, _current_operation_kind="step")
    fake._eligible_censor = types.MethodType(Collector._eligible_censor, fake)
    return Collector._fault_from_exception(fake, envs.DriverFault(evidence))


def _evaluate_fault(evidence):
    return _collection_fault(evidence, "evaluate")


DRIVER_FAULT = {"exception_type": "DriverFault", "message": "driver frozen during step; native details omitted"}


def _report_summary(fault, operation="evaluate"):
    """A collection-fault evaluation summary as ``runner.evaluate_policy`` finalizes it (exit code 1, the receipt's
    ``operation_error`` equal to the summary's ``fault``: the collector's ``DriverFault``)."""
    return {"status": "operational_failure", "stop_reason": "collection_fault", "operation": operation,
            "exit_code": 1, "fault": dict(DRIVER_FAULT), "fatal_error": None,
            "collection": {"fault": fault, "uncertain_environment_slots": 0},
            "lifecycle": {"close_errors": [], "status": "operational_failure", "exit_code": 1,
                          "operation_error": dict(DRIVER_FAULT)}}


# --- pairing, run gates and training refusals --------------------------------------------------------------------

def _run_row(index, floors, *, reason=None, detail=None):
    row = {"index": index, "seed": 1000 + index, "floors_reached": floors, "heart_victory": False,
           "censored": reason is not None, "censor_reason": reason}
    if detail is not None:
        row["censor_detail"] = detail
    return row


class PairingTests(unittest.TestCase):
    def test_pairing_excludes_censored(self):
        # Fight level: a pair where either side is censored ('incomplete') leaves the McNemar denominators.
        fresh = {"a": "win", "b": "loss", "c": "incomplete", "d": "win", "e": "loss"}
        final = {"a": "loss", "b": "win", "c": "win", "d": "incomplete", "e": "loss"}
        result = panel_eval.paired(fresh, final, total=5, standard=True)
        self.assertEqual((result["paired_cases"], result["excluded_censored"]), (3, 2))
        self.assertEqual((result["fresh_only_win"], result["final_only_win"]), (1, 1))
        # Run level: observed floors keep the censored runs; the settled sensitivity drops a run censored in either.
        a = [_run_row(0, 10), _run_row(1, 20, reason="capacity", detail=CAPACITY_DETAIL), _run_row(2, 30),
             _run_row(3, 15, reason="run_cap")]
        b = [_run_row(0, 5), _run_row(1, 25), _run_row(2, 31), _run_row(3, 12)]
        observed = run_gates.compare(a, b)
        settled = run_gates.settled_sensitivity(a, b)
        self.assertEqual(observed["n"], 4)
        self.assertEqual((settled["n"], settled["higher"], settled["lower"]), (2, 1, 1))
        self.assertEqual(settled["excluded_censored"], 2)
        self.assertEqual(run_gates.OBSERVED_FLOORS, "observed floors")
        counts = run_gates.censored_count(a)
        self.assertEqual(counts["by_reason"], {"capacity": 1, "run_cap": 1})
        self.assertEqual((counts["cap_total"], counts["fault_total"], counts["by_detail"]),
                         (1, 1, {"capacity:combat_cards": 1}))
        for reason, detail in (("capacity", CAPACITY_DETAIL), ("issued_combat_cards", ISSUED_DETAIL)):
            self.assertEqual(run_gates._detail_key(reason, detail), censor.detail_key(reason, detail))
        # The stdlib copy rejects exactly what censor.detail_key rejects.
        malformed = {
            "required equals capacity": ("capacity", {**CAPACITY_DETAIL, "required": 1024}),
            "required below capacity": ("capacity", {**CAPACITY_DETAIL, "required": 3}),
            "group of 65 characters": ("capacity", {**CAPACITY_DETAIL, "group": "g" * 65}),
            "non-ASCII group": ("capacity", {**CAPACITY_DETAIL, "group": "cärds"}),
            "group with a space": ("capacity", {**CAPACITY_DETAIL, "group": "combat cards"}),
            "negative capacity": ("capacity", {**CAPACITY_DETAIL, "capacity": -1}),
            "bool required": ("capacity", {**CAPACITY_DETAIL, "required": True}),
            "attempted equals limit": ("issued_combat_cards", {**ISSUED_DETAIL, "attempted": 32_767}),
            "attempted below limit": ("issued_combat_cards", {**ISSUED_DETAIL, "attempted": 1}),
            "another counter": ("issued_combat_cards", {**ISSUED_DETAIL, "counter": "maximum_hp"}),
            "no detail": ("capacity", None),
            "unknown reason": ("turn_cap", CAPACITY_DETAIL),
        }
        for name, (reason, detail) in malformed.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    censor.detail_key(reason, detail)
                with self.assertRaises(ValueError):
                    run_gates._detail_key(reason, detail)
                if reason in run_gates.FAULT_CENSOR_REASONS:
                    with self.assertRaises(run_gates.GateInputError):
                        run_gates.censored_count([_run_row(0, 1, reason=reason, detail=detail)])
        self.assertEqual(run_gates._detail_key("capacity", {**CAPACITY_DETAIL, "group": "g" * 64}),
                         censor.detail_key("capacity", {**CAPACITY_DETAIL, "group": "g" * 64}))
        self.assertEqual(run_gates.FAULT_CENSOR_REASONS, censor.FAULT_CENSOR_REASONS)
        with self.assertRaises(run_gates.GateInputError):
            run_gates.censored_count([_run_row(0, 1, reason="mystery")])
        with self.assertRaises(run_gates.GateInputError):
            run_gates.censored_count([_run_row(0, 1, reason="capacity")])

    def test_pg_truncates_fault_censored_runs(self):
        """Ruling 2 in PG training (spec 5hx): a fault censor is a truncation, its run masked whole; a cap censor is
        masked the same way, and a fault censor without a valid detail is refused."""
        from spire_learn.neural.run_policy_pg import load_rollout_rows
        from tests.support import lift_training_holds
        from tests.unit import test_run_policy_pg_rows as rows_tests

        self.enterContext(lift_training_holds("pg"))  # PG is held in gym-1.2.9; lift it to reach the reader
        for reason, detail, key in (("capacity", CAPACITY_DETAIL, "capacity:combat_cards"),
                                    ("issued_combat_cards", ISSUED_DETAIL, "issued_combat_cards"),
                                    ("run_cap", None, None), ("capacity", None, "refused")):
            with self.subTest(reason=reason, detail=detail):
                directory = tempfile.TemporaryDirectory()
                self.addCleanup(directory.cleanup)
                chunk = rows_tests.write_chunk(
                    Path(directory.name), [rows_tests.decision("r0"), rows_tests.decision("r1")], runs=100,
                    run_changes={0: {"censored": True, "reason": reason, "detail": detail}})

                def load():
                    return load_rollout_rows([chunk], round=1, parent_sha256=rows_tests.PARENT,
                                             combat_checkpoint_sha256=rows_tests.COMBAT,
                                             expected_epoch=rows_tests.EPOCH)
                if key == "refused":
                    with self.assertRaisesRegex(RunPolicyError, "malformed detail"):
                        load()
                    continue
                rows = load()
                self.assertEqual([row.run for row in rows], ["r1"])
                self.assertEqual(rows.truncations, ({"run": "r0", "reason": reason, "detail_key": key,
                                                     "committed_decisions": rows_tests.DECISIONS,
                                                     "rows_masked": 1},))
                fault = reason in censor.FAULT_CENSOR_REASONS
                self.assertEqual(rows.censor_rates, {"scheduled": 100, "censored": 1, "fault": int(fault),
                                                     "cap": int(not fault), "rows_masked_share": 0.5})

# --- the probe's dense-run mode, the fixtures and the gated selectors -----------------------------------------------

class ProbeRun:
    """A scripted ``RunEnv`` for ``capacity_probe_entry``: boundary ``b`` publishes ``counts[b]`` occupied
    ``combat_cards`` rows and is a fight when ``visits[b]`` is not None. A step whose boundary exceeds the capacity
    raises ``RunFaultError`` and freezes with a capacity cause and record ``flags`` (the step kept when
    ``gameplay_recorded``); a faulting read freezes ``committed=false``."""

    def __init__(self, plan, capacities=None, record_replay=False):
        self.plan, self.capacity = plan, (capacities or {}).get("combat_cards", 1024)
        self.control, self.fresh = capacities is None, capacities is None and not record_replay
        self.boundary, self.steps, self.fault, self.closed = 0, 0, None, False

    def _observation(self):
        rows = self.plan["counts"][self.boundary]
        if self.control and self.boundary == self.plan.get("control_at"):
            rows = self.plan.get("control_rows", rows)
        return {"combat_cards_occupied": [1] * rows + [0] * 3, "action_mask": [1, 0]}

    def reset(self, seed=None):
        self.plan.setdefault("reset_seeds", []).append((self.fresh, seed))
        self.boundary = self.steps = 0
        return self._observation(), {}

    def combat_view(self):
        if self.boundary == self.plan.get("read_fault_at") and not self.control:
            self.fault = {"cause": {"kind": "capacity", "capacity": {"group": "combat_cards", "required": 99,
                                                                      "capacity": self.capacity}},
                          "flags": (False, False)}
            raise RunFaultError("combat view failed")
        visit = self.plan["visits"][self.boundary]
        active = visit is not None and self.boundary not in self.plan.get("inactive", ())
        if "active_value" in self.plan and not active:  # a malformed flag where the entering shape reads False
            if self.plan["active_value"] == "missing":
                return {"info": {"active_visit": visit}}
            active = self.plan["active_value"]
        return {"info": {"active": active, "active_visit": visit}}

    def step(self, action):
        self.boundary += 1
        self.steps += 1
        rows = self.plan["counts"][self.boundary]
        if rows > self.capacity:
            flags = self.plan.get("flags", (True, True))
            if not flags[1]:
                self.steps -= 1
            kind = self.plan.get("cause_kind", "capacity")
            self.fault = {"flags": flags, "cause": {"kind": kind, "capacity": {
                "group": self.plan.get("group", "combat_cards"), "required": rows, "capacity": self.capacity}}}
            raise RunFaultError(RUN_TEXT)
        if self.fresh and self.plan.get("fresh_step_error"):
            raise RunStateError("fresh step failed")
        return self._observation(), 0.0, False, False, {}

    def fault_cause(self):
        return None if self.fault is None else self.fault["cause"]

    def record(self):
        document = {"steps": [{"action": 0}] * self.steps}
        if self.fault is not None:
            document["fault"] = {"committed": self.fault["flags"][0], "gameplay_recorded": self.fault["flags"][1]}
        return json.dumps(document).encode()

    def close(self):
        self.closed = True
        if self.plan.get("close_error") and not self.control:
            raise RuntimeError("close failed")


def _dense_probe(testcase, *, counts=None, visits=None, start_class=None, qualifying_from=0, plays=None, **plan):
    """``probe_dense_run`` over ``ProbeRun`` (default: ``test_find_shapes``'s run, a fight entered from a room).

    Runs before ``qualifying_from`` (or every run, when None) play a log with no rising fight; ``plays`` collects
    each ``_play_logged`` call's ``(index, output name)``."""
    from scripts.neural import capacity_probe_entry as probe
    from spire_learn.neural import run_recipes

    counts = counts or [0, 10, 10, 10, 0, 11, 11, 12, 0]
    visits = visits or [None, 0, 0, 0, None, 1, 1, 1, None]
    plan = {"counts": counts, "visits": visits, "control_at": len(counts) - 2, **plan}
    if "control_rows" in plan:
        plan["control_at"] = 5
    log = probe.PlayLog()
    log.actions, log.counts, log.key = [0] * (len(counts) - 1), counts, "combat_cards_occupied"
    log.visits = dict(enumerate(visits))

    def classify(record, steps, entry_id, *, partition):
        faulted = "fault" in json.loads(record)
        return start_class if faulted and start_class is not None else "supported"

    directory = tempfile.TemporaryDirectory()
    testcase.addCleanup(directory.cleanup)
    policy = Path(directory.name)
    (policy / "summary.json").write_text("{}")
    sha = __import__("hashlib").sha256(b"{}").hexdigest()
    flat = probe.PlayLog()
    flat.actions, flat.counts, flat.key = [0, 0], [0, 10, 10], "combat_cards_occupied"
    flat.visits = {0: None, 1: 0, 2: 0}
    plays = [] if plays is None else plays
    seeds = {}

    def play_logged(student, policy_dir, policy_sha, output, index):
        plays.append((index, output.name))
        seeds[index] = 1000 + index
        qualifies = qualifying_from is not None and index >= qualifying_from
        return (log if qualifies else flat), {"run_seed": seeds[index], "aggregates": {}}

    testcase.plan = plan
    with patch.object(probe, "_play_logged", side_effect=play_logged), \
            patch.object(probe, "_run_env", side_effect=lambda **options: ProbeRun(plan, **options)), \
            patch.object(run_recipes, "classify_start", side_effect=classify):
        return probe.probe_dense_run(Path("/s"), policy, sha, policy)


class ProbeAndSelectorTests(unittest.TestCase):
    def test_dense_probe_scans_runs_in_order(self):
        """Ruling T4-P1: runs are played in index order and the FIRST with a qualifying fight is probed; its index
        and seed are recorded in the result and the fixture, and the fresh env resets the run after it."""
        from scripts.neural import capacity_probe_entry as probe
        from scripts.neural import full_run_entry as full

        plays = []
        result = _dense_probe(self, qualifying_from=2, plays=plays)
        self.assertEqual(plays, [(0, "play-000"), (1, "play-001"), (2, "play-002")])
        self.assertEqual((result["run_index"], result["run_seed"]), (2, 1002))
        self.assertEqual((result["fixture"]["run_index"], result["fixture"]["run_seed"]), (2, 1002))
        self.assertEqual([(row["run_index"], row["run_seed"], row["qualifying"]) for row in result["scan"]],
                         [(0, 1000, False), (1, 1001, False), (2, 1002, True)])
        self.assertIn("no fight raised", result["scan"][0]["reason"])
        fresh = [seed for is_fresh, seed in self.plan["reset_seeds"] if is_fresh]
        self.assertEqual(fresh, [full.run_seed(3, panel=probe.DENSE_RUN_PANEL, character=full.CHARACTER)])
        # The first run qualifying stops the scan at once.
        plays = []
        self.assertEqual(_dense_probe(self, plays=plays)["run_index"], 0)
        self.assertEqual(plays, [(0, "play-000")])

    def test_dense_probe_scan_bound(self):
        """No qualifying run among the first 32: the probe fails with that count and plays no further run."""
        from scripts.neural import capacity_probe_entry as probe

        plays = []
        self.assertEqual(probe.DENSE_RUN_SCAN, 32)
        with self.assertRaisesRegex(probe.ProbeError, r"none of the first 32 selection-256 runs .*\(32 runs scanned\)"):
            _dense_probe(self, qualifying_from=None, plays=plays)
        self.assertEqual([index for index, _ in plays], list(range(32)))
        # A run past the bound would qualify, but is never played.
        plays = []
        with self.assertRaises(probe.ProbeError):
            _dense_probe(self, qualifying_from=32, plays=plays)
        self.assertEqual(len(plays), 32)

    def test_standalone_fixture_is_the_probe_entry(self):
        import hashlib
        from scripts.neural import capacity_probe_entry as probe

        document = json.loads((ROOT / "tests/fixtures/repin-129/capacity-standalone.json").read_text())
        entry = probe.standalone_entry()
        self.assertEqual(hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest(),
                         document["entry_sha256"])
        self.assertEqual(document["entry_sha256"],
                         "887d20c7ee1da655d39da335d54ac0669c4b9c023aa8d40a66fbffe42f400e46")
        self.assertEqual((document["entry_id"], document["expected"]), (entry["id"], CAPACITY_DETAIL))
        self.assertEqual(document["case"]["environment_seed"],
                         environment_seed_for("selection", replica=0, ordinal=0))

    def test_dense_run_arguments(self):
        from scripts.neural import capacity_probe_entry as probe

        with tempfile.TemporaryDirectory() as directory:
            env = {"SPIRE_LEARN_RUNNER_OUTPUT": directory}
            for argv in (["--case", "dense-run", "--student", "/s", "--policy", "/p"],
                         ["--case", "dense-run", "--student", "/s", "--policy", "/p", "--policy-sha", "AB"],
                         ["--student", "/s"], ["--case", "dense-run", "--student", "s", "--policy", "/p",
                                               "--policy-sha", "a" * 64]):
                with self.subTest(argv=argv), patch.dict("os.environ", env), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    probe.main(argv)
            policy = Path(directory) / "policy"
            policy.mkdir()
            (policy / "summary.json").write_text("{}")
            with patch.object(probe, "_play_logged", side_effect=AssertionError("played")), \
                    self.assertRaisesRegex(probe.ProbeError, "policy-sha"):
                probe.probe_dense_run(Path("/s"), policy, "a" * 64, Path(directory))

    def test_find_shapes(self):
        from scripts.neural import capacity_probe_entry as probe

        log = probe.PlayLog()
        # boundaries: 0 room, 1-3 fight 0 (10 rows, no rise), 4 room, 5-7 fight 1 (11 rows, rising to 12 at 7).
        log.counts = [0, 10, 10, 10, 0, 11, 11, 12, 0]
        log.visits = {0: None, 1: 0, 2: 0, 3: 0, 4: None, 5: 1, 6: 1, 7: 1, 8: None}
        shapes = probe.find_shapes(log)
        self.assertEqual((shapes["c0"], shapes["fight"], shapes["entering"]["k"]),
                         (11, {"combat_cards": 11, "k": 6}, 4))
        self.assertEqual(shapes["entering"]["combat_cards"], 10)
        self.assertTrue(shapes["entering"]["from_noncombat"] and shapes["entering"]["fits_before"])
        self.assertEqual(shapes["earlier_starts"], [1])
        # An earlier boundary above c0 skips the candidate; no rising fight is a ProbeError.
        log.counts = [0, 12, 12, 12, 0, 11, 11, 12, 0]
        with self.assertRaises(probe.ProbeError):
            probe.find_shapes(log)

    def test_dense_probe_emits_only_on_consistent_evidence(self):
        """``probe_dense_run`` emits the two-shape fixture only when both shapes, their default-capacity controls
        and the fresh run pass every ``shape_checks`` check; any contradiction leaves ``fixture`` None."""
        self.assertIsNotNone(_dense_probe(self)["fixture"])
        result = _dense_probe(self)
        self.assertEqual(result["fixture"]["shapes"], {"fight": {"combat_cards": 11, "k": 6},
                                                       "entering": {"combat_cards": 10, "k": 4}})
        self.assertTrue(all(all(checks.values()) for checks in result["checks"].values()))
        self.assertEqual(result["fight"]["record"], {"steps": 7, "fault_present": True, "committed": True,
                                                     "gameplay_recorded": True})
        self.assertEqual(result["entering"]["control"]["rows"], 11)
        cases = {
            "record not committed": ({"flags": (False, True)}, "record"),
            "gameplay not recorded": ({"flags": (True, False)}, "record"),
            "another group": ({"group": "enemies"}, "censor"),
            "a core cause": ({"cause_kind": "core"}, "censor"),
            "a failed close": ({"close_error": True}, "close"),
            "an earlier start fails to replay": ({"start_class": "incompatible_replay"}, "earlier_starts"),
            "an earlier start differs from the control": ({"start_class": "unsupported_boundary"},
                                                          "earlier_starts"),
            "the control does not publish more rows": ({"control_rows": 5}, "control"),
            "the fight shape's step is not in a fight": ({"inactive": {6}}, "active"),
            "numeric record flags": ({"flags": (1, 1)}, "record"),
            "numeric committed flag": ({"flags": (1, True)}, "record"),
            "numeric gameplay flag": ({"flags": (True, 1)}, "record"),
            "a missing activity flag": ({"active_value": "missing"}, "active"),
            "a null activity flag": ({"active_value": None}, "active"),
            "a numeric activity flag": ({"active_value": 0}, "active"),
        }
        for name, (options, check) in cases.items():
            with self.subTest(name):
                result = _dense_probe(self, **options)
                self.assertIsNone(result["fixture"])
                failed = {shape: [key for key, ok in checks.items() if not ok]
                          for shape, checks in result["checks"].items()}
                self.assertTrue(any(check in keys for keys in failed.values()), failed)
        fresh = _dense_probe(self, fresh_step_error=True)
        self.assertIsNone(fresh["fixture"])
        self.assertFalse(fresh["checks"]["fresh_next_run"]["step"])
        self.assertTrue(all(fresh["checks"]["fight"].values()) and all(fresh["checks"]["entering"].values()))
        # An entering fight reached from another fight is not the no-open-fight shape: no partial fixture.
        entering = _dense_probe(self, counts=[0, 10, 10, 11, 11, 12, 0], visits=[None, 0, 0, 1, 1, 1, None])
        self.assertIn("skipped", entering["entering"])
        self.assertIsNone(entering["fixture"])

    def test_dense_probe_read_fault_keeps_its_flags(self):
        """Probe (f): a faulting ``combat_view()`` read is the first failure; its cause and record flags are kept."""
        result = _dense_probe(self, read_fault_at=2)
        self.assertIsNone(result["fixture"])
        failure = result["read_fault"]["failures"][0]
        self.assertEqual((failure["shape"], failure["phase"], failure["prefix"]), ("fight", "read", 2))
        self.assertEqual(failure["record"], {"steps": 2, "fault_present": True, "committed": False,
                                             "gameplay_recorded": False})
        self.assertEqual(result["fight"]["close"], {"raised": False})
        self.assertFalse(result["checks"]["fight"]["first_failure_at_k"])

    def test_gym_position_descriptor(self):
        """The native panel test's expected position is the Gym's normalized descriptor of the raw fixture."""
        from scripts.neural import capacity_probe_entry as probe
        from tests.integration import test_capacity_censor_native as native

        raw = probe.standalone_entry()["position"]
        position = native._normalized_position(raw)
        strike = {"card": "strike", "upgrades": 0, "misc": 0, "generated": False}
        self.assertEqual(position["schema_id"], "spire-gym-combat-position-v1")
        self.assertEqual((position["enemies"], position["player"]),
                         ([], {"powers": {}, "block": None, "energy": 26, "stance": None, "mantra": None,
                               "orb_slots": None, "orbs": None}))
        self.assertEqual(position["piles"], {"hand": [{**strike, "card": "transmutation"}], "draw_top": [],
                                             "draw": [strike] * probe.STRIKES, "discard": [], "exhaust": []})
        plain = {key: value for key, value in probe.standalone_entry().items() if key != "position"}
        with native._expects_gym_position(envs):
            self.assertEqual(envs._normalized_standard_entry(probe.standalone_entry())["position"], position)
            self.assertNotIn("position", envs._normalized_standard_entry(plain))
            self.assertEqual(envs._normalized_standard_entry(probe.standalone_entry())["start_kind"],
                             "synthetic_position")

    def test_gated_selectors_registered(self):
        from scripts.neural import gated_tests_entry

        names = {}

        def capture(selected):
            names["selected"] = selected
            return unittest.TestSuite()

        for selector, first in (("--repin-129-censor", "ScalarCensorTests"),
                                ("--repin-129-dense-run", "test_harness_accepts_capacities")):
            with self.subTest(selector=selector), patch.dict("os.environ",
                                                             {"SPIRE_LEARN_RUN_NATIVE_INTEGRATION": "1"}), \
                    patch.object(unittest.defaultTestLoader, "loadTestsFromNames", side_effect=capture), \
                    contextlib.redirect_stderr(io.StringIO()):
                gated_tests_entry.main([selector])
                self.assertTrue(names["selected"][0].endswith(first))
                suite = unittest.TestLoader().loadTestsFromNames(names["selected"])
                self.assertGreater(suite.countTestCases(), 0)
        loaded = unittest.TestLoader().loadTestsFromName(
            "tests.integration.test_capacity_censor_native.FightCensorTests")
        self.assertEqual(sorted(test.id().rsplit(".", 1)[1] for test in loaded),
                         ["test_compact_bounds_fight_censored", "test_dense_fight_censored"])


if __name__ == "__main__":
    unittest.main()


# --- the labeller's Ruling-2 drop (DISTILL-10X M2 Task 5) -----------------------------------------------------------
#
# The positive drop route is covered here and only here: the live post-merge smoke omits --drop-fault-censored, so a
# committed Capacity fault there stops the smoke label job, as the unflagged labeller does today.

ISSUED_CAUSE = {"kind": "core", "message": "native Run fault", "bound": ISSUED_BOUND}
# _SearchFight.step's numpy, over the scripted observations (one shared object per step for both envs).
LABEL_NUMPY = SimpleNamespace(asarray=lambda values, dtype=None: list(values), array_equal=lambda a, b: a is b)


class _LabelVector:
    """The labeller fight's one-slot freeze vector: it delivers step n's observation, and step ``at`` faults with
    ``slot`` (``fault_cause(0)`` then reads ``cause``)."""

    def __init__(self, observation, at, slot, cause):
        self.observation, self.at, self.slot, self.cause = observation, at, slot, cause
        self.steps, self.faulted = 0, False

    def step(self, actions):
        self.steps += 1
        if self.steps == self.at:
            self.faulted = True
            raise BatchFaultError([self.slot])
        return {key: [value] for key, value in self.observation(self.steps).items()}, [0.0], [False], [False], {}

    def fault_cause(self, slot):
        return self.cause if self.faulted and slot == 0 else None


class _LabelStandalone:
    def __init__(self, observation, error=None):
        self.observation, self.error, self.steps = observation, error, 0

    def step(self, action):
        self.steps += 1
        if self.error is not None:
            raise self.error
        return self.observation(self.steps), 0.0, False, False, {}


class LabelSearchFight(teacher_entry._SearchFight):
    """The labeller's fight with its real ``step`` and ``step_fault_censor`` over the fakes: decision ``at`` is the
    vector step that freezes. ``standalone_error``: the standalone faults after the vector delivered instead."""

    def __init__(self, at, *, slot=PROBE_SLOT, cause=PROBE_CAUSE, standalone_error=None):
        cache = {}

        def observation(step):
            return cache.setdefault(step, label_tests.public(step, verbs=("play_card", "end_turn")))

        vector = _LabelVector(observation, None if standalone_error else at, slot, cause)
        super().__init__(vector, _LabelStandalone(observation, standalone_error))
        self.observation = observation

    def reset(self, case):
        return self.observation(0), {"phase": "combat"}


class _Malformed(LabelSearchFight):
    """A fight whose live-step hook reports ``censor``, a stand-in with a malformed detail."""

    def __init__(self, censor):
        super().__init__(2)
        self.fake = censor

    def step_fault_censor(self, error):
        return self.fake


class _ScalarFault(label_tests.Fight):
    """A scalar labeller fight whose first step raises ``error``; ``fault_cause()`` then reads ``cause``."""

    def __init__(self, error, cause):
        super().__init__(None, "victory")
        self.error, self.cause, self.faulted = error, cause, False

    def step(self, action):
        self.actions.append(action)
        self.faulted = True
        raise self.error

    def fault_cause(self):
        return self.cause if self.faulted else None


def _label_job(mixed=False, local=0):
    return label.FightJob(case={"case_id": "s3-c2/run-000/fight-001", "entry": {"id": "x"}, "environment_seed": 1},
                          run_id="s3-c2/run-000", shard=20000, local=local, series="train", mixed=mixed,
                          research_seed=11, mixed_seed=12)


def _label(fight, job, teacher, *, drop):
    with patch.dict("sys.modules", {"numpy": LABEL_NUMPY}):
        return label.label_fight(fight, job, label_tests.VIEW, label_tests.SCHEMA, label_tests.TURN, teacher,
                                 player=label_tests.FakePlayer() if job.mixed else None, drop_fault_censored=drop)


class LabelFaultDropTests(unittest.TestCase):
    COMMITTED = {"capacity": (PROBE_CAUSE, "capacity:combat_cards", CAPACITY_DETAIL),
                 "issued_combat_cards": (ISSUED_CAUSE, "issued_combat_cards", ISSUED_DETAIL)}

    def setUp(self):
        directory = label_tests.scratch()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.student = label_tests.write_student(self.root, self)

    def label_one(self, fight, *, mixed=False, drop=True):
        with label_tests.labelling():
            return _label(fight, _label_job(mixed, local=1 if mixed else 0), label_tests.TEACHER, drop=drop)

    def run_chunk(self, manifest, fight_for, *, drop=True):
        """``run_chunk`` over ``manifest`` with the real ``label_fight`` on ``fight_for(job)``."""
        def job(item):
            job, context = item
            return _label(fight_for(job), job, context.teacher, drop=context.drop_fault_censored)

        args = label_tests.chunk_args(manifest, str(self.student), (label_tests.first_shard(manifest), 1),
                                      drop_fault_censored=drop,
                                      run_cases_sha256=label._file_sha256(manifest) if drop else None)
        output = self.root / f"chunk-{len(list(self.root.glob('chunk-*')))}"
        with label_tests.labelling(), patch.object(label, "_label_job", side_effect=job):
            return label.run_chunk(args, output), output

    def test_fault_censored_fight_dropped(self):
        for reason, (cause, key, detail) in self.COMMITTED.items():
            for mixed in (False, True):
                with self.subTest(reason=reason, mixed=mixed):
                    fight = LabelSearchFight(3, cause=cause)
                    result = self.label_one(fight, mixed=mixed)
                    self.assertEqual(fight.standalone.steps, 2)  # the faulting step never reached it
                    self.assertEqual((result["rows"], result["fault_dropped"], result["censor_reason"],
                                      result["outcome"], result["decisions"], result["dropped"]),
                                     ([], key, reason, "censored", 3, 3))
                    self.assertEqual(result["fight_type"], "mixed" if mixed else "teacher")
                    counts = label._empty_counts([20000])
                    label._count(counts, result)
                    block = {"fights": 1, "emitting": 0, "zero_row": {"step_cap": 0, "turn_cap": 0, "no_rows": 0},
                             "fault_dropped": {key: 1}, "escaped": 0}
                    self.assertEqual({name: counts[name] for name in block}, block)
                    self.assertEqual(counts["shards"]["shard-020000"], {**block, "rows": 0})
                    self.assertEqual((counts["rows"], counts["value_rows"]), ({"train": 0, "validation": 0}, 0))
                    self.assertEqual(counts["censored"], label._empty_counts()["censored"])  # caps only
        # Through run_chunk on the verified collection: teacher and mixed fights of both kinds dropped and counted.
        manifest = label_tests.build_dx_manifest(self.root)

        def fight_for(job):
            if job.local % 3 == 2:
                return label_tests.Fight(2, "victory")
            return LabelSearchFight(2, cause=(PROBE_CAUSE, ISSUED_CAUSE)[job.local % 3])

        chunk, output = self.run_chunk(manifest, fight_for)
        counts = chunk["counts"]
        entries = json.loads(manifest.read_text())["shards"][0]["entries"]
        kinds = Counter(local % 3 for local in range(entries))
        self.assertEqual(counts["fault_dropped"], {"capacity:combat_cards": kinds[0], "issued_combat_cards": kinds[1]})
        self.assertEqual((counts["fights"], counts["emitting"], sum(counts["rows"].values())),
                         (entries, kinds[2], 2 * kinds[2]))
        self.assertEqual(label.verify_chunk(output, self.expectation(manifest, counts)), chunk)

    def expectation(self, manifest, counts):
        first = label_tests.first_shard(manifest)
        return label.chunk_expectation(
            first_shard=first, shard_count=1, seed=label_tests.SEED, teacher="current-v2", config_sha256="c" * 64,
            recipe_sha256=None, states_table_sha256=None,
            mixed_checkpoint_sha256=label.checkpoint_sha256(self.student / "checkpoint-best")["sha256"],
            mixed_every=2, roundtrip_every=1, gym_revision=label_tests.GYM, rules_epoch=label_tests.EPOCH,
            drop_fault_censored=True,
            **label.run_cases_expectation(manifest, first, 1, expected_epoch=label_tests.EPOCH))

    def test_malformed_detail_raises(self):
        detail = dict(CAPACITY_DETAIL)
        malformed = {
            "capacity at its capacity": ("capacity", {**detail, "required": 1024}),
            "a capacity group with a space": ("capacity", {**detail, "group": "combat cards"}),
            "an extra field": ("capacity", {**detail, "message": "SECRET"}),
            "no detail": ("capacity", None),
            "issued under its limit": ("issued_combat_cards", {**ISSUED_DETAIL, "attempted": 32_767}),
            "another counter": ("issued_combat_cards", {**ISSUED_DETAIL, "counter": "combat_cards"}),
        }
        for what, (reason, value) in malformed.items():
            with self.subTest(what), self.assertRaises(ValueError) as caught:
                self.label_one(_Malformed(SimpleNamespace(reason=reason, detail_dict=lambda value=value: value)))
            self.assertNotIn("SECRET", str(caught.exception))
        # A valid detail without the committed live step's evidence (the step hook never reported it) raises too.
        fight = {"case_id": "c", "outcome": "censored", "censor_reason": "capacity", "censor_detail": CAPACITY_DETAIL,
                 "steps": 0, "max_hp_start": 80, "cpu_seconds": 0.0, "wall_seconds": 0.0}
        with patch.object(teacher_entry, "play_fight", return_value=(fight, [])), \
                self.assertRaisesRegex(RuntimeError, "committed live step"):
            self.label_one(LabelSearchFight(2))
        # Through run_chunk: the job fails and no chunk manifest is written.
        manifest = label_tests.build_dx_manifest(self.root)
        bad = SimpleNamespace(reason="capacity", detail_dict=lambda: {**detail, "required": 1})
        with self.assertRaises(WorkerFault):
            self.run_chunk(manifest, lambda job: _Malformed(bad))
        self.assertEqual(list(self.root.glob(f"chunk-*/{label.CHUNK_MANIFEST}")), [])

    def test_without_flag_refusal_unchanged(self):
        for reason, (cause, _, _) in self.COMMITTED.items():
            for mixed in (False, True):
                with self.subTest(reason=reason, mixed=mixed), self.assertRaisesRegex(RuntimeError, "truncation rule"):
                    self.label_one(LabelSearchFight(2, cause=cause), mixed=mixed, drop=False)
        # An s3 manifest, and the production collection without the flag: the job fails, no chunk manifest.
        for name, manifest in (("s3", label_tests.build_manifest(self.root / "s3")),
                               ("production", label_tests.build_dx_manifest(self.root))):
            with self.subTest(name), self.assertRaises(WorkerFault) as caught:
                self.run_chunk(manifest, lambda job: LabelSearchFight(2), drop=False)
            self.assertIn("truncation rule", str(caught.exception))
        self.assertEqual(list(self.root.glob(f"chunk-*/{label.CHUNK_MANIFEST}")), [])
        # --recipe: the flag is refused outright, and every fight's context leaves the refusal in place.
        context = label.LabelContext(teacher=label_tests.TEACHER, gym_revision=label_tests.GYM,
                                     schema_fingerprint=None, mixed_checkpoint=None, mixed_mapping=None)
        self.assertIs(context.drop_fault_censored, False)
        seen = []

        @contextlib.contextmanager
        def fight_env(case, split, **kwargs):
            yield SimpleNamespace(reset_timing=None), label_tests._descriptor()

        def labelled(*args, drop_fault_censored, **kwargs):
            seen.append(drop_fault_censored)
            return {"rows": []}

        with patch.object(teacher_entry, "_fight_env", fight_env), \
                patch.object(label, "_schema_for", return_value=label_tests.SCHEMA), \
                patch.object(label, "label_fight", side_effect=labelled):
            label._label_job((_label_job(), context))
            label._label_job((_label_job(), dataclasses.replace(context, drop_fault_censored=True)))
        self.assertEqual(seen, [False, True])
        with patch("sys.stderr", io.StringIO()) as err, self.assertRaises(SystemExit):
            label.main(["--recipe", "configs/neural/baalorlord-standard-gym-1.2.4/recipe.json", "--teacher",
                        "current-v2", "--teachers", str(label_tests.TEACHERS), "--seed", "1", "--shards", "1000:1",
                        "--mixed-checkpoint", "/r1", "--output", "artifacts/development/neural-combat/distill/never",
                        "--drop-fault-censored"])
        self.assertIn("--drop-fault-censored needs --run-cases", err.getvalue())

    def test_other_faults_still_fail(self):
        others = {
            "an uncommitted slot": (LabelSearchFight(2, slot={**PROBE_SLOT, "committed": False}), BatchFaultError),
            "a reset-stage slot": (LabelSearchFight(2, slot={**PROBE_SLOT, "stage": "reset"}), BatchFaultError),
            "a committed core fault": (LabelSearchFight(2, cause=CORE_CAUSE), BatchFaultError),
            "a standalone fault after the vector delivered": (
                LabelSearchFight(2, standalone_error=RunFaultError(COMPACT_TEXT)), RunFaultError),
            "a non-native error": (LabelSearchFight(2, standalone_error=RuntimeError("boom")), RuntimeError),
            # A scalar engine bound has no public commit evidence (Gym spire-mda): an error, flag or not.
            "a scalar issued_combat_cards bound": (_ScalarFault(_bound_error(), CORE_CAUSE), RunFaultError),
            "a scalar core fault": (_ScalarFault(RunFaultError("native"), CORE_CAUSE), RunFaultError),
        }
        for what, (fight, error) in others.items():
            with self.subTest(what), self.assertRaises(error):
                self.label_one(fight)
