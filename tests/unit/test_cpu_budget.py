"""Task 1 of RUN-SEARCH M1: the budget ledger and its admission invariants (spec §8, RS-C2, RS-C3)."""

import contextlib
from datetime import datetime, timezone
import fcntl
import inspect
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import stat
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from scripts.neural import cpu_budget
from scripts.neural.cpu_budget import (BudgetRefused, Ledger, job_bound, job_id, measured_charge, parse_time,
                                       render_argv)


ROOT = Path(__file__).resolve().parents[2]
REPLAY = ROOT / "tests/fixtures/run-search/charge-replay/s1-search-chunks.json"

PROFILE = "/repo/configs/neural/gym-1.2.9/runtime.json"
REPO = "/repo"
AUTHORITY = "RUN-SEARCH M1 test authority"
CORE_H = 3600.0


class FakeClock:
    def __init__(self, now=1_800_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def load_replay():
    data = json.loads(REPLAY.read_text())
    chunks = data["chunks"]
    for chunk in chunks:
        chunk["polls_cpu_s"] = [(t, usec / 1e6) for t, usec in chunk["polls"]]
    return data, chunks


def replay_charge(chunk, *, polled=True):
    return measured_charge(
        chunk["cpus"],
        chunk["started_at"],
        chunk["ended_at"],
        chunk["polls_cpu_s"] if polled else [],
        True,
        False,
    )


class LedgerCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.path = self.dir / "budget.json"
        self.clock = FakeClock()

    def tearDown(self):
        self._tmp.cleanup()

    def init(self, cap=700.0):
        with Ledger.open(self.path, cap_core_h=cap, clock=self.clock) as ledger:
            ledger.init(profile=PROFILE, root=REPO, authority=AUTHORITY)

    def open(self, cap=700.0):
        return Ledger.open(self.path, cap_core_h=cap, clock=self.clock)

    def assertRefused(self, code, fn, *args, **kwargs):
        with self.assertRaises(BudgetRefused) as caught:
            fn(*args, **kwargs)
        self.assertIn(code, caught.exception.codes, str(caught.exception))
        return caught.exception


class BoundAndChargeTests(unittest.TestCase):
    def test_job_bound_uses_300s_tail(self):
        self.assertEqual(job_bound(8, 600), 7200.0)
        self.assertEqual(cpu_budget.CLEANUP_TAIL_S, 300.0)
        # Spec §8 table: a search selection chunk is 2.40 core-h, a PG update in A 3.33.
        self.assertAlmostEqual(job_bound(8, 780) / CORE_H, 2.40)
        self.assertAlmostEqual(job_bound(8, 1200) / CORE_H, 10 / 3)
        for cpus, timeout in ((0, 600), (-1, 600), (8, 0), (8, -5), (math.nan, 1), (8, math.inf), (True, 600)):
            with self.subTest(cpus=cpus, timeout=timeout):
                with self.assertRaises(ValueError):
                    job_bound(cpus, timeout)

    def test_measured_charge_rules(self):
        polls = [(110.0, 5.0), (115.0, 9.0), (120.0, 12.5)]
        # Reliable: last poll's CPU plus (end - last poll) x cpus.
        self.assertEqual(measured_charge(8, 100.0, 130.0, polls, True, False), 12.5 + 10.0 * 8)
        # The last persisted poll is used, not the largest counter or the elapsed quota.
        self.assertEqual(measured_charge(4, 100.0, 120.0, polls, True, False), 12.5)
        # Unreliable evidence: elapsed x cpus.
        self.assertEqual(measured_charge(8, 100.0, 130.0, [], True, False), 30.0 * 8)
        self.assertEqual(measured_charge(8, 100.0, 130.0, polls, False, False), 30.0 * 8)
        self.assertEqual(measured_charge(8, 100.0, 130.0, polls, True, True), 30.0 * 8)
        # No start time: the caller charges the bound.
        self.assertIsNone(measured_charge(8, None, 130.0, polls, True, False))
        self.assertIsNone(measured_charge(8, None, 130.0, [], False, True))
        # Never clamped: a long orphan is charged in full.
        self.assertEqual(measured_charge(8, 0.0, 10_000.0, [], False, False), 80_000.0)
        # A poll recorded after the end adds no negative tail.
        self.assertEqual(measured_charge(8, 100.0, 119.0, polls, True, False), 12.5)
        for bad in (
            dict(cpus=0, started=0.0, end=1.0, polls=[], id_confirmed=True, poll_failed=False),
            dict(cpus=8, started=10.0, end=5.0, polls=[], id_confirmed=True, poll_failed=False),
            dict(cpus=8, started=0.0, end=1.0, polls=[(0.5, -1.0)], id_confirmed=True, poll_failed=False),
            dict(cpus=8, started=0.0, end=1.0, polls=[(0.6, 1.0), (0.5, 2.0)], id_confirmed=True, poll_failed=False),
            dict(cpus=8, started=0.0, end=1.0, polls=[], id_confirmed=1, poll_failed=False),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    measured_charge(**bad)


class ChargeEvidenceTests(LedgerCase):
    """Fix round 1, item 4: regressing counters and failed reads cannot erase a measured overrun."""

    def reconcile(self, charge):
        self.init()
        with self.open() as ledger:
            ledger.admit_lane("lane", 24.0)
            ledger.start_job("lane", "lane.c-000.a1", 8, 120)  # bound 8 x 420 = 3,360 CPU-s
            ledger.end_job("lane", "lane.c-000.a1", charge, "failed")
            return ledger.cap_reached

    def test_counter_reset_cannot_erase_confirmed_overrun(self):
        bound = job_bound(8, 120)
        self.assertEqual(bound, 3360.0)
        polls = [(490.0, 3500.0), (499.0, 10.0)]
        # The review's example: start 0, end 500. The regression downgrades to elapsed (4,000), not 18.
        self.assertEqual(measured_charge(8, 0.0, 500.0, polls, True, False), 4000.0)
        # Where elapsed is below the verified sample, the sample is kept as a floor.
        charge = measured_charge(8, 100.0, 500.0, polls, True, False)
        self.assertEqual(charge, 3500.0)
        self.assertGreater(charge, bound)
        self.assertTrue(self.reconcile(charge))

    def test_later_failed_read_cannot_erase_confirmed_overrun(self):
        polls = [(490.0, 3500.0)]
        charge = measured_charge(8, 100.0, 500.0, polls, True, True)
        self.assertEqual(charge, 3500.0)  # elapsed would be 3,200, below the verified 3,500
        self.assertTrue(self.reconcile(charge))

    def test_no_start_time_charges_max_of_bound_and_verified_sample(self):
        polls = [(490.0, 3500.0), (499.0, 10.0)]
        self.assertIsNone(measured_charge(8, None, 500.0, polls, True, False))
        self.assertEqual(cpu_budget.verified_peak(polls, True), 3500.0)
        self.assertIsNone(cpu_budget.verified_peak(polls, False))
        self.assertIsNone(cpu_budget.verified_peak([], True))
        self.init()
        with self.open() as ledger:
            ledger.admit_lane("lane", 24.0)
            ledger.start_job("lane", "lane.c-000.a1", 8, 120)  # bound 3,360
            ledger.start_job("lane", "lane.c-001.a1", 8, 120)
            self.assertRefused(
                "invalid", ledger.end_job, "lane", "lane.c-000.a1", 1.0, "failed", verified_peak_cpu_s=3500.0
            )
            # No verified sample above the bound: the bound is charged and nothing trips.
            ledger.end_job("lane", "lane.c-001.a1", None, "failed", verified_peak_cpu_s=cpu_budget.verified_peak(polls, False))
            self.assertEqual(ledger.snapshot()["jobs"]["lane.c-001.a1"]["charge_cpu_s"], 3360.0)
            self.assertFalse(ledger.cap_reached)
            # A verified sample above the bound with no start time is charged as the sample.
            ledger.end_job("lane", "lane.c-000.a1", None, "failed", verified_peak_cpu_s=cpu_budget.verified_peak(polls, True))
            self.assertEqual(ledger.snapshot()["jobs"]["lane.c-000.a1"]["charge_cpu_s"], 3500.0)
            self.assertTrue(ledger.cap_reached)

    def test_unresolved_ownership_keeps_elapsed_fallback(self):
        polls = [(490.0, 3500.0)]
        self.assertEqual(measured_charge(8, 100.0, 500.0, polls, False, False), 3200.0)
        self.assertEqual(measured_charge(8, 100.0, 500.0, [(490.0, 3500.0), (499.0, 10.0)], False, True), 3200.0)


class ReplayTests(LedgerCase):
    def test_replay_fixture_reproduces_archived_spend(self):
        data, chunks = load_replay()
        self.assertEqual(len(chunks), 32)
        total = math.fsum(replay_charge(c) for c in chunks)
        self.assertAlmostEqual(total, data["source"]["spend_json_counted_cpu_s"], places=6)
        quota = math.fsum((c["ended_at"] - c["started_at"]) * c["cpus"] for c in chunks)
        self.assertAlmostEqual(total / 256, 71.3, places=1)
        self.assertAlmostEqual(quota / 256, 151.1, places=1)

    def test_replay_light_search_job_billed_by_cpu(self):
        _, chunks = load_replay()
        light = chunks[9]  # 211 s wall on 8 CPUs, about 447 CPU-s used
        last_t, last_cpu = light["polls_cpu_s"][-1]
        charge = replay_charge(light)
        self.assertAlmostEqual(charge, last_cpu + (light["ended_at"] - last_t) * 8)
        elapsed_quota = (light["ended_at"] - light["started_at"]) * 8
        self.assertLess(charge, elapsed_quota / 3)

        def replay(charge_of):
            ledger_path = self.dir / charge_of.__name__ / "budget.json"
            ledger_path.parent.mkdir()
            with Ledger.open(ledger_path, clock=self.clock) as ledger:
                ledger.init(profile=PROFILE, root=REPO, authority=AUTHORITY)
                ledger.admit_lane("base-search", 7.5)
            started = []
            for chunk in chunks:
                jid = job_id("base-search", f"c-{chunk['chunk']:03d}")
                with Ledger.open(ledger_path, clock=self.clock) as ledger:
                    try:
                        ledger.start_job("base-search", jid, 8, 780)
                    except BudgetRefused as refused:
                        self.assertEqual(refused.codes, ["lane_reservation"])
                        self.assertFalse(refused.wait)
                        break
                    started.append(chunk["chunk"])
                    ledger.end_job("base-search", jid, charge_of(chunk), "succeeded")
            return started

        def measured(chunk):
            return replay_charge(chunk)

        def quota_time(chunk):
            return (chunk["ended_at"] - chunk["started_at"]) * chunk["cpus"]

        self.assertEqual(replay(measured), list(range(32)))
        # Quota time would bill idle CPUs and refuse chunk 17 onward.
        self.assertEqual(replay(quota_time), list(range(17)))

    def test_replay_orphan_overrun_preserved(self):
        _, chunks = load_replay()
        chunk = chunks[18]
        timeout = 120.0
        deadline = chunk["started_at"] + timeout + cpu_budget.CLEANUP_TAIL_S
        # The container was not removed: polls continue past the deadline at the full quota.
        polls = list(chunk["polls_cpu_s"])
        t, cpu = polls[-1]
        while t < deadline + 600:
            t += 5.0
            cpu += 5.0 * chunk["cpus"]
            polls.append((t, cpu))
        absent_at = t + 2.0
        charge = measured_charge(chunk["cpus"], chunk["started_at"], absent_at, polls, True, False)
        bound = job_bound(chunk["cpus"], timeout)
        self.assertGreater(charge, bound)
        self.assertAlmostEqual(charge, cpu + 2.0 * 8)

        self.init()
        with self.open() as ledger:
            ledger.admit_lane("smoke-a", 4.0)
            jid = job_id("smoke-a", "c-018")
            ledger.start_job("smoke-a", jid, chunk["cpus"], timeout)
            ledger.end_job("smoke-a", jid, charge, "failed")
        with self.open() as ledger:
            job = ledger.snapshot()["jobs"][jid]
            self.assertEqual(job["charge_cpu_s"], charge)
            self.assertEqual(job["status"], "reconciled")
            self.assertTrue(ledger.cap_reached)

    def test_replay_unpolled_job_elapsed_quota(self):
        _, chunks = load_replay()
        chunk = chunks[18]
        elapsed = chunk["ended_at"] - chunk["started_at"]
        self.assertAlmostEqual(replay_charge(chunk, polled=False), elapsed * 8)
        self.assertGreater(replay_charge(chunk, polled=False), 2 * replay_charge(chunk))


class LedgerTests(LedgerCase):
    def test_header_written_once_and_required(self):
        with self.open() as ledger:
            self.assertRefused("uninitialised", ledger.admit_lane, "x", 1.0)
            for bad in (
                dict(profile="relative/runtime.json", root=REPO, authority=AUTHORITY),
                dict(profile=PROFILE, root="", authority=AUTHORITY),
                dict(profile=PROFILE, root=REPO, authority="  "),
            ):
                with self.subTest(bad=bad):
                    self.assertRefused("invalid", ledger.init, **bad)
        self.assertFalse(self.path.exists())
        self.init()
        with self.open() as ledger:
            self.assertRefused("already_initialised", ledger.init, profile="/other", root="/other", authority="x")
            header = ledger.header
        self.assertEqual(header["profile"], PROFILE)
        self.assertEqual(header["root"], REPO)
        self.assertEqual(header["authority"], AUTHORITY)
        self.assertEqual(header["cap_core_h"], 700.0)
        state = json.loads(self.path.read_text())
        self.assertEqual(state["schema"], "spire-learn-run-search-budget-v2")
        self.assertEqual(state["log"][0]["event"], "init")

    def test_open_refuses_cap_mismatch_and_base_cap_above_700(self):
        self.init(cap=1.0)
        self.assertRefused("cap_mismatch", Ledger.open, self.path, clock=self.clock)
        with Ledger.open(self.path, cap_core_h=1.0, clock=self.clock) as ledger:
            self.assertEqual(ledger.cap_core_h, 1.0)
        self.assertRefused("invalid", Ledger.open, self.dir / "other" / "budget.json", cap_core_h=750.0)
        self.assertRefused("invalid", Ledger.open, self.dir / "budget2.json")

    def test_refuses_unknown_schema(self):
        self.path.write_text(json.dumps({"schema": "spire-learn-run-search-budget-v1"}))
        self.assertRefused("schema", Ledger.open, self.path, clock=self.clock)

    def test_overrun_charged_unclamped_sets_cap_reached(self):
        self.init()
        bound = job_bound(8, 600)
        with self.open() as ledger:
            ledger.admit_lane("a1-r9", 24.0)
            ledger.start_job("a1-r9", "a1-r9.c-000.a1", 8, 600)
            ledger.end_job("a1-r9", "a1-r9.c-000.a1", bound + 50, "succeeded")
        with self.open() as ledger:
            self.assertEqual(ledger.snapshot()["jobs"]["a1-r9.c-000.a1"]["charge_cpu_s"], bound + 50)
            self.assertTrue(ledger.cap_reached)
            self.assertRefused("cap_reached", ledger.admit_lane, "a2-r9", 1.0)
            refused = self.assertRefused("cap_reached", ledger.start_job, "a1-r9", "a1-r9.c-001.a1", 8, 600)
            self.assertFalse(refused.wait)
            # A charge exactly at the bound does not trip it.
        other = self.dir / "exact" / "budget.json"
        other.parent.mkdir()
        with Ledger.open(other, clock=self.clock) as ledger:
            ledger.init(profile=PROFILE, root=REPO, authority=AUTHORITY)
            ledger.admit_lane("a1-r9", 24.0)
            ledger.start_job("a1-r9", "a1-r9.c-000.a1", 8, 600)
            ledger.end_job("a1-r9", "a1-r9.c-000.a1", bound, "succeeded")
            self.assertFalse(ledger.cap_reached)

    def test_out_of_range_total_is_inf_and_refuses_admission(self):
        """Task 2-H2: two finite charges whose sum is beyond the float range. The charges stay unclamped, the
        totals are inf (never a finite number or zero), and every admission is refused, latch or not."""
        self.init()
        jobs = ("a1-r9.c-000.a1", "a1-r9.c-001.a1")
        with self.open() as ledger:
            ledger.admit_lane("a1-r9", 24.0)
            ledger.admit_lane("a2-r9", 24.0)
            for jid in jobs:
                ledger.start_job("a1-r9", jid, 8, 600)
            for jid in jobs:
                ledger.end_job("a1-r9", jid, 1e308, "succeeded")
        with self.open() as ledger:
            self.assertEqual([ledger.snapshot()["jobs"][jid]["charge_cpu_s"] for jid in jobs], [1e308, 1e308])
            for total in (ledger.reconciled_cpu_s(), ledger.reconciled_cpu_s("a1-r9"), ledger.lane_spend_cpu_s("a1-r9"),
                          ledger.committed_cpu_s()):
                self.assertEqual(total, math.inf)
            self.assertEqual(ledger.reconciled_cpu_s("a2-r9"), 0.0)
            refused = self.assertRefused("total_out_of_range", ledger.admit_lane, "next", 1.0)
            self.assertIn("cap_reached", refused.codes)
            # Without the cap latch (in memory only), the out-of-range total alone still refuses.
            ledger._require_state()["cap_reached"] = None
            self.assertFalse(ledger.cap_reached)
            refused = self.assertRefused("total_out_of_range", ledger.admit_lane, "next", 1.0)
            self.assertIn("global_cap", refused.codes)
            refused = self.assertRefused("total_out_of_range", ledger.check_start, "a2-r9", "a2-r9.c-000.a1", 8, 600)
            self.assertIn("global_cap", refused.codes)
            self.assertFalse(refused.wait)

    def test_admit_refuses_over_cap(self):
        self.init()
        with self.open() as ledger:
            ledger.admit_lane("big", 600.0)
            # 8 CPUs for 269,700 s plus the 300 s tail is exactly 600 core-h.
            ledger.start_job("big", "big.c-000.a1", 8, 269_700)
            ledger.end_job("big", "big.c-000.a1", 600 * CORE_H, "succeeded")
            ledger.close_lane("big")
        with self.open() as ledger:
            self.assertRefused("global_cap", ledger.admit_lane, "next", 101.0)
            ledger.admit_lane("next", 100.0)
            self.assertRefused("global_cap", ledger.admit_lane, "more", 0.001)
            self.assertRefused("duplicate_lane", ledger.admit_lane, "big", 0.0001)

    def test_admit_validates_lane_fields(self):
        self.init()
        with self.open() as ledger:
            for args, kwargs in (
                (("", 1.0), {}),
                (("a.b", 1.0), {}),
                (("x", 0.0), {}),
                (("x", -1.0), {}),
                (("x", math.nan), {}),
                (("x", True), {}),
                (("x", 1.0), {"stop_censored_at": 0}),
                (("x", 1.0), {"stop_censored_at": 1.5}),
                (("x", 1.0), {"stop_censored_at": True}),
                (("x", 1.0), {"abandon_cpu_s_per_run": 0.0}),
                (("x", 1.0), {"abandon_cpu_s_per_run": math.inf}),
            ):
                with self.subTest(args=args, kwargs=kwargs):
                    self.assertRefused("invalid", ledger.admit_lane, *args, **kwargs)
            ledger.admit_lane("b-r9", 173.4, stop_censored_at=164, abandon_cpu_s_per_run=90.0)
            ledger.admit_lane("a1-r9", 24.0, stop_censored_at=328)
        with self.open() as ledger:
            lanes = ledger.snapshot()["lanes"]
        self.assertEqual(lanes["b-r9"]["stop_censored_at"], 164)
        self.assertEqual(lanes["b-r9"]["abandon_cpu_s_per_run"], 90.0)
        self.assertEqual(lanes["a1-r9"]["stop_censored_at"], 328)
        self.assertIsNone(lanes["a1-r9"]["abandon_cpu_s_per_run"])
        self.assertEqual(lanes["a1-r9"]["status"], "open")

    def test_start_refuses_global_and_lane_bounds(self):
        self.init(cap=10.0)
        with self.open(cap=10.0) as ledger:
            ledger.admit_lane("lane", 4.0)
            # Lane: a 4.33 core-h selector cannot start in a 4 core-h lane.
            refused = self.assertRefused("lane_reservation", ledger.start_job, "lane", "lane.sel.a1", 4, 3600)
            self.assertFalse(refused.wait)
            ledger.start_job("lane", "lane.c-000.a1", 8, 600)
            # Malformed or mismatched job IDs, unknown lanes and reuse are refused.
            self.assertRefused("invalid", ledger.start_job, "lane", "other.c-001.a1", 8, 600)
            self.assertRefused("invalid", ledger.start_job, "lane", "lane.c-001", 8, 600)
            self.assertRefused("unknown_lane", ledger.start_job, "nope", "nope.c-001.a1", 8, 600)
            self.assertRefused("duplicate_job", ledger.start_job, "lane", "lane.c-000.a1", 8, 600)
            self.assertRefused("invalid", ledger.start_job, "lane", "lane.c-001.a1", 0, 600)
        # Global: a ledger whose lanes over-commit the cap (written by hand) still cannot start past it.
        state = json.loads(self.path.read_text())
        state["lanes"]["extra"] = dict(state["lanes"]["lane"], reservation_core_h=9.0)
        self.path.write_text(json.dumps(state))
        with self.open(cap=10.0) as ledger:
            # Two 2.00 jobs reconcile in the extra lane while lane.c-000 (2.00) still runs.
            ledger.start_job("extra", "extra.c-000.a1", 8, 600)
            ledger.end_job("extra", "extra.c-000.a1", 2 * CORE_H, "succeeded")
            ledger.start_job("extra", "extra.c-001.a1", 8, 600)
            ledger.end_job("extra", "extra.c-001.a1", 2 * CORE_H, "succeeded")
            # Reconciled 4 + running 2 + new 4.33 = 10.33 > 10.
            refused = self.assertRefused("global_cap", ledger.start_job, "extra", "extra.sel.a1", 4, 3600)
            self.assertNotIn("lane_reservation", refused.codes)
            self.assertTrue(refused.wait)
            ledger.end_job("lane", "lane.c-000.a1", 2 * CORE_H, "succeeded")
            # Reconciled 6 + new 4.33 > 10 with nothing running: not a wait.
            refused = self.assertRefused("global_cap", ledger.start_job, "extra", "extra.sel.a1", 4, 3600)
            self.assertFalse(refused.wait)
            ledger.start_job("extra", "extra.c-002.a1", 8, 600)

    def test_two_slot_limit_counts_orphans(self):
        self.init()
        with self.open() as ledger:
            ledger.admit_lane("a1-r9", 24.0)
            ledger.admit_lane("a2-r9", 24.0)
            ledger.start_job("a1-r9", "a1-r9.c-000.a1", 8, 600)
            ledger.start_job("a2-r9", "a2-r9.c-000.a1", 8, 600)
            refused = self.assertRefused("slots", ledger.start_job, "a1-r9", "a1-r9.c-001.a1", 8, 600)
            self.assertTrue(refused.wait)
            ledger.mark_orphaned("a1-r9", "a1-r9.c-000.a1", "docker rm failed")
            self.assertRefused("slots", ledger.start_job, "a1-r9", "a1-r9.c-001.a1", 8, 600)
        with self.open() as ledger:
            job = ledger.snapshot()["jobs"]["a1-r9.c-000.a1"]
            self.assertEqual(job["status"], "orphaned")
            self.assertEqual(job["orphan_reason"], "docker rm failed")
            self.assertEqual(ledger.running_exposure_cpu_s(), 2 * job_bound(8, 600))
            self.assertRefused("slots", ledger.start_job, "a1-r9", "a1-r9.c-001.a1", 8, 600)
            ledger.end_job("a1-r9", "a1-r9.c-000.a1", 900.0, "failed")
            ledger.start_job("a1-r9", "a1-r9.c-001.a1", 8, 600)
            self.assertRefused("invalid", ledger.mark_orphaned, "a1-r9", "a1-r9.c-000.a1", "late")
            self.assertRefused("invalid", ledger.mark_orphaned, "a2-r9", "a2-r9.c-000.a1", "")

    def test_lane_throttles_to_one_near_reservation(self):
        self.init()
        with self.open() as ledger:
            ledger.admit_lane("a1-r10", 24.0)
            # One long job whose bound is exactly 20.5 core-h, charged at its bound (no overrun).
            ledger.start_job("a1-r10", "a1-r10.long.a1", 8, 8925)
            ledger.end_job("a1-r10", "a1-r10.long.a1", 20.5 * CORE_H, "succeeded")
            self.assertFalse(ledger.cap_reached)
            # Reconciled 20.5: one 2.00 job fits, a second concurrent one does not (20.5 + 2 + 2 > 24).
            ledger.start_job("a1-r10", "a1-r10.c-001.a1", 8, 600)
            refused = self.assertRefused("lane_reservation", ledger.start_job, "a1-r10", "a1-r10.c-002.a1", 8, 600)
            self.assertEqual(refused.codes, ["lane_reservation"])
            self.assertTrue(refused.wait)  # C26: refused only by a running sibling's exposure -> wait
            ledger.end_job("a1-r10", "a1-r10.c-001.a1", 0.5 * CORE_H, "succeeded")
            ledger.start_job("a1-r10", "a1-r10.c-002.a1", 8, 600)
            ledger.end_job("a1-r10", "a1-r10.c-002.a1", 2.0 * CORE_H, "succeeded")
            # Reconciled 23 + 2 > 24 with nothing running: exhausted, not a wait (C26 HALT case).
            refused = self.assertRefused("lane_reservation", ledger.start_job, "a1-r10", "a1-r10.c-003.a1", 8, 600)
            self.assertFalse(refused.wait)
            self.assertEqual(ledger.lane_spend_cpu_s("a1-r10"), 23.0 * CORE_H)

    def test_reservation_held_until_reconciled(self):
        self.init(cap=10.0)
        with self.open(cap=10.0) as ledger:
            ledger.admit_lane("a", 6.0)
            ledger.start_job("a", "a.c-000.a1", 8, 600)
            self.assertRefused("global_cap", ledger.admit_lane, "b", 5.0)
            self.assertRefused("lane_busy", ledger.close_lane, "a")
            ledger.mark_orphaned("a", "a.c-000.a1", "removal timed out")
            self.assertRefused("lane_busy", ledger.close_lane, "a")
            ledger.end_job("a", "a.c-000.a1", 0.5 * CORE_H, "succeeded")
            # The lane is still open: its whole reservation stays committed.
            self.assertRefused("global_cap", ledger.admit_lane, "b", 5.0)
            ledger.close_lane("a")
            self.assertRefused("lane_closed", ledger.close_lane, "a")
            self.assertRefused("lane_closed", ledger.start_job, "a", "a.c-001.a1", 8, 600)
            # Closed: only its reconciled 0.5 counts.
            self.assertEqual(ledger.committed_cpu_s(), 0.5 * CORE_H)
            ledger.admit_lane("b", 9.5)
            self.assertRefused("unknown_lane", ledger.close_lane, "zzz")

    def test_end_job_refusals(self):
        self.init()
        with self.open() as ledger:
            ledger.admit_lane("x", 10.0)
            ledger.start_job("x", "x.c-000.a1", 8, 600)
            self.assertRefused("unknown_job", ledger.end_job, "x", "x.c-999.a1", 1.0, "succeeded")
            self.assertRefused("invalid", ledger.end_job, "y", "x.c-000.a1", 1.0, "succeeded")
            for bad in (-1.0, math.nan, math.inf, "1", True):
                with self.subTest(charge=bad):
                    self.assertRefused("invalid", ledger.end_job, "x", "x.c-000.a1", bad, "succeeded")
            self.assertRefused("invalid", ledger.end_job, "x", "x.c-000.a1", 1.0, "")
            ledger.end_job("x", "x.c-000.a1", 0, "no-launch")
            self.assertRefused("invalid", ledger.end_job, "x", "x.c-000.a1", 1.0, "succeeded")
            self.assertRefused("duplicate_job", ledger.start_job, "x", "x.c-000.a1", 8, 600)

    def test_halt_refuses_everything_until_clear_halt(self):
        self.init()
        with self.open() as ledger:
            ledger.admit_lane("checks", 6.0)
            ledger.start_job("checks", "checks.sel-1.a1", 4, 3600)
            ledger.halt("failed cgroup read of checks.sel-1.a1")
            self.assertTrue((self.dir / "HALT").exists())
        with self.open() as ledger:
            self.assertTrue(ledger.halted)
            self.assertRefused("halt", ledger.admit_lane, "other", 1.0)
            self.assertRefused("halt", ledger.start_job, "checks", "checks.sel-2.a1", 4, 3600)
            # Live jobs are still reconciled under HALT, and lanes can close.
            ledger.end_job("checks", "checks.sel-1.a1", 1000.0, "succeeded")
            self.assertRefused("halt", ledger.start_job, "checks", "checks.sel-2.a1", 4, 3600)
            self.assertRefused("invalid", ledger.clear_halt, "")
            self.assertRefused("invalid", ledger.clear_halt, "   ")
            self.assertRefused("invalid", ledger.clear_halt, None)
            self.assertTrue((self.dir / "HALT").exists())
            self.clock.now += 60
            ledger.clear_halt("cgroup read failure was a racing removal; job reconciled")
            self.assertFalse((self.dir / "HALT").exists())
            self.assertFalse(ledger.halted)
            ledger.start_job("checks", "checks.sel-2.a1", 4, 3600)
            self.assertRefused("not_halted", ledger.clear_halt, "again")
        log = json.loads(self.path.read_text())["log"]
        events = [entry["event"] for entry in log]
        self.assertIn("halt", events)
        cleared = [entry for entry in log if entry["event"] == "clear_halt"]
        self.assertEqual(len(cleared), 1)
        self.assertEqual(cleared[0]["reason"], "cgroup read failure was a racing removal; job reconciled")
        self.assertEqual(cleared[0]["at"], iso(self.clock.now))
        self.assertIn("failed cgroup read", cleared[0]["halt_text"])

    def test_end_job_halt_reason_is_durable_before_the_release(self):
        """Fix round 3 I1: a C11 trip's HALT is written before, and logged in, the commit that frees the slot."""
        self.init()
        with self.open() as ledger:
            ledger.admit_lane("lane", 24.0)
            ledger.start_job("lane", "lane.c-000.a1", 8, 120)
            self.assertRefused("invalid", ledger.end_job, "lane", "lane.c-000.a1", 10.0, "success", halt_reason="")

        class Crash(BaseException):
            pass

        with self.open() as ledger, patch.object(Ledger, "_commit", side_effect=Crash()), self.assertRaises(Crash):
            ledger.end_job("lane", "lane.c-000.a1", 10.0, "success", halt_reason="lane lane: trip")
        self.assertTrue((self.dir / "HALT").exists())
        with self.open() as ledger:
            self.assertEqual(ledger.snapshot()["jobs"]["lane.c-000.a1"]["status"], "running")  # slot still booked
            self.assertRefused("halt", ledger.check_start, "lane", "lane.c-001.a1", 8, 120)
            ledger.clear_halt("seen")
            ledger.end_job("lane", "lane.c-000.a1", 10.0, "success", halt_reason="lane lane: trip")
            self.assertTrue(ledger.halted)
            log = ledger.snapshot()["log"]
        self.assertEqual([e["event"] for e in log[-2:]], ["halt", "end_job"])
        self.assertEqual(log[-2]["at"], log[-1]["at"])
        self.assertEqual(log[-2]["reason"], "lane lane: trip")

    def test_halt_file_written_externally_refuses(self):
        self.init()
        (self.dir / "HALT").write_text("manual\n")
        with self.open() as ledger:
            self.assertRefused("halt", ledger.admit_lane, "x", 1.0)

    def test_set_cap_750_rule(self):
        self.init()
        with self.open() as ledger:
            ledger.admit_lane("used", 690.0)
            self.assertRefused("stage_b_not_routed", ledger.set_cap, 750.0, "B round 3 needs it")
            self.assertRefused("invalid", ledger.set_stage_b_routed, "")
            ledger.set_stage_b_routed("two stage-A FAILs: A1 exit 5, A2 exit 5")
            self.assertRefused("invalid", ledger.set_stage_b_routed, "again")
            self.assertRefused("invalid", ledger.set_cap, 750.0, "")
            self.assertRefused("invalid", ledger.set_cap, 750.01, "too high")
            self.assertRefused("invalid", ledger.set_cap, 700.0, "not a raise")
            self.assertRefused("global_cap", ledger.admit_lane, "b-r3", 20.0)
            self.clock.now += 5
            ledger.set_cap(750.0, "funded-path check fails at 700, passes at 750 (B round 3)")
            self.assertEqual(ledger.cap_core_h, 750.0)
            self.assertRefused("cap_already_raised", ledger.set_cap, 740.0, "second change")
            ledger.admit_lane("b-r3", 60.0)
        with self.open() as ledger:
            self.assertEqual(ledger.cap_core_h, 750.0)
            self.assertEqual(ledger.header["cap_core_h"], 700.0)
            raised = ledger.snapshot()["cap_raise"]
        self.assertEqual(raised["from_core_h"], 700.0)
        self.assertEqual(raised["to_core_h"], 750.0)
        self.assertEqual(raised["reason"], "funded-path check fails at 700, passes at 750 (B round 3)")
        self.assertEqual(raised["at"], iso(self.clock.now))
        events = [entry["event"] for entry in json.loads(self.path.read_text())["log"]]
        self.assertIn("set_stage_b_routed", events)
        self.assertIn("set_cap", events)

    # -- DISTILL-10X: the exact second raise, 750 -> 800 (user approval 2026-12-14, Q1) ------------------

    def _raised_ledger_path(self, first=750.0):
        """A ledger raised once through the real API (init, set-stage-b-routed, set_cap); returns its path."""
        self.init()
        with self.open() as ledger:
            ledger.set_stage_b_routed("two stage-A FAILs (#1d): RUN-SEARCH M1 stage B")
            ledger.set_cap(first, "C1: stage B round 2 needs it")
        return self.path

    def test_second_cap_raise(self):
        path = self._raised_ledger_path()
        with Ledger.open(path, cap_core_h=700.0) as ledger:
            ledger.set_cap(800.0, "DISTILL-10X: user approval 2026-12-14 (Q1)")
        with Ledger.open(path, cap_core_h=700.0) as ledger:
            self.assertEqual(ledger.cap_core_h, 800.0)
            self.assertEqual(ledger.header["cap_core_h"], 700.0)
            snap = ledger.snapshot()
            raise2 = snap["cap_raise_2"]
        self.assertEqual({k: raise2[k] for k in ("from_core_h", "to_core_h", "reason")},
                         {"from_core_h": 750.0, "to_core_h": 800.0,
                          "reason": "DISTILL-10X: user approval 2026-12-14 (Q1)"})
        self.assertEqual(set(raise2), {"at", "from_core_h", "to_core_h", "reason"})
        parse_time(raise2["at"])
        self.assertEqual((snap["cap_raise"]["from_core_h"], snap["cap_raise"]["to_core_h"]), (700.0, 750.0))
        self.assertEqual(snap["log"][-1], {"at": raise2["at"], "event": "set_cap", "from_core_h": 750.0,
                                           "to_core_h": 800.0, "reason": raise2["reason"]})

    def test_second_raise_destination_must_be_800(self):
        path = self._raised_ledger_path()
        before = path.read_bytes()
        with self.open() as ledger:
            for core_h in (790.0, 800.5, 810.0):
                with self.subTest(core_h=core_h):
                    self.assertRefused("cap_already_raised", ledger.set_cap, core_h, "DISTILL-10X")
            self.assertRefused("invalid", ledger.set_cap, 800.0, "")
            self.assertEqual(ledger.cap_core_h, 750.0)
        self.assertEqual(path.read_bytes(), before)

    def test_second_raise_needs_700_to_750(self):
        self._raised_ledger_path(first=740.0)
        with self.open() as ledger:
            self.assertRefused("cap_already_raised", ledger.set_cap, 800.0, "DISTILL-10X")
            self.assertEqual(ledger.cap_core_h, 740.0)
            self.assertIsNone(ledger.snapshot()["cap_raise_2"])

    def test_third_raise_refused(self):
        self._raised_ledger_path()
        with self.open() as ledger:
            ledger.set_cap(800.0, "DISTILL-10X")
        before = self.path.read_bytes()
        with self.open() as ledger:
            self.assertRefused("cap_already_raised", ledger.set_cap, 800.0, "again")
            self.assertRefused("cap_already_raised", ledger.set_cap, 850.0, "more")
            self.assertEqual(ledger.cap_core_h, 800.0)
        self.assertEqual(self.path.read_bytes(), before)

    def test_second_raise_keeps_cap_reached(self):
        self._raised_ledger_path()
        with self.open() as ledger:
            ledger.admit_lane("a1-r9", 24.0)
            ledger.start_job("a1-r9", "a1-r9.c-000.a1", 8, 600)
            ledger.end_job("a1-r9", "a1-r9.c-000.a1", job_bound(8, 600) + 50, "succeeded")
            reached = ledger.snapshot()["cap_reached"]
            self.assertIsNotNone(reached)
            ledger.set_cap(800.0, "DISTILL-10X")
        with self.open() as ledger:
            self.assertEqual(ledger.cap_core_h, 800.0)
            self.assertTrue(ledger.cap_reached)
            self.assertEqual(ledger.snapshot()["cap_reached"], reached)
            self.assertRefused("cap_reached", ledger.admit_lane, "a2-r9", 1.0)

    def _current_ledger(self):
        """A ledger shaped like the live ``budget.json`` on 2026-12-14: raised once 700 -> 750, stage B routed,
        closed lanes (some with stop limits), a reconciled job, and no ``cap_raise_2`` key."""
        lane = {"abandon_cpu_s_per_run": None, "admitted_at": "2026-12-09T12:03:39.332215+00:00",
                "closed_at": "2026-12-09T12:46:38.607863+00:00", "reservation_core_h": 24.0, "status": "closed",
                "stop_censored_at": 328}
        return {
            "schema": cpu_budget.SCHEMA,
            "header": {"authority": AUTHORITY, "cap_core_h": 700.0, "created_at": "2026-12-08T16:02:55.051763+00:00",
                       "profile": PROFILE, "root": REPO},
            "stage_b_routed": {"at": "2026-12-10T18:16:08.181118+00:00",
                               "reason": "two stage-A FAILs (#1d): RUN-SEARCH M1 stage B"},
            "cap_raise": {"at": "2026-12-11T14:00:38.617575+00:00", "from_core_h": 700.0,
                          "reason": "C1: stage B round 2 needs it", "to_core_h": 750.0},
            "cap_reached": None,
            "lanes": {"a1-r10": lane,
                      "pl-r29": {**lane, "stop_censored_at": None, "abandon_cpu_s_per_run": 5.0}},
            "jobs": {"a1-r10.c-000.a1": {"booked_at": "2026-12-09T12:03:40.0+00:00", "bound_cpu_s": 7200.0,
                                         "charge_cpu_s": 688.198, "cpus": 8.0, "end_status": "success",
                                         "lane": "a1-r10", "orphan_reason": None, "orphaned_at": None,
                                         "reconciled_at": "2026-12-09T12:20:00.0+00:00", "status": "reconciled",
                                         "timeout_s": 600.0}},
            "log": [{"at": "2026-12-08T16:02:55.051763+00:00", "cap_core_h": 700.0, "event": "init"},
                    {"at": "2026-12-10T18:16:08.181118+00:00", "event": "set_stage_b_routed",
                     "reason": "two stage-A FAILs (#1d): RUN-SEARCH M1 stage B"},
                    {"at": "2026-12-11T14:00:38.617575+00:00", "event": "set_cap", "from_core_h": 700.0,
                     "reason": "C1: stage B round 2 needs it", "to_core_h": 750.0}],
        }

    def _status(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cpu_budget.main(["status", "--state-dir", str(self.dir)])
        self.assertEqual(code, cpu_budget.EXIT_OK)
        return json.loads(out.getvalue())

    def test_current_ledger_readable(self):
        self.path.write_text(json.dumps(self._current_ledger(), indent=1, sort_keys=True) + "\n")
        before = self.path.read_bytes()
        with self.open() as ledger:
            self.assertEqual(ledger.cap_core_h, 750.0)
            self.assertNotIn("cap_raise_2", ledger.snapshot())
        status = self._status()
        self.assertEqual((status["base_cap_core_h"], status["cap_core_h"]), (700.0, 750.0))
        self.assertEqual(status["cap_raise"]["to_core_h"], 750.0)
        self.assertIsNone(status["cap_raise_2"])
        self.assertEqual(set(status["lanes"]), {"a1-r10", "pl-r29"})
        self.assertEqual(self.path.read_bytes(), before)
        # The second raise is then allowed on it, and status reports it.
        with self.open() as ledger:
            ledger.set_cap(800.0, "DISTILL-10X: user approval 2026-12-14 (Q1)")
        status = self._status()
        self.assertEqual(status["cap_core_h"], 800.0)
        self.assertEqual((status["cap_raise_2"]["from_core_h"], status["cap_raise_2"]["to_core_h"]), (750.0, 800.0))

    def assertLoadRefused(self, code):
        """``open`` is refused with ``code``; a handle opened by mistake is closed so its lock cannot block."""
        try:
            ledger = self.open()
        except BudgetRefused as exc:
            self.assertIn(code, exc.codes, str(exc))
            return
        ledger.close()
        self.fail(f"the ledger opened; expected a {code} refusal")

    def test_malformed_cap_raise_2_refused_on_load(self):
        good = {"at": "2026-12-14T12:00:00+00:00", "from_core_h": 750.0, "to_core_h": 800.0, "reason": "Q1"}
        cases = {
            "from 740": {**good, "from_core_h": 740.0},
            "to 790": {**good, "to_core_h": 790.0},
            "extra key": {**good, "by": "someone"},
            "missing reason": {k: v for k, v in good.items() if k != "reason"},
            "empty reason": {**good, "reason": ""},
            "blank reason": {**good, "reason": "  "},
            "non-string reason": {**good, "reason": 7},
            "non-string at": {**good, "at": 1_800_000_000.0},
            "unparseable at": {**good, "at": "yesterday"},
            "at without offset": {**good, "at": "2026-12-14T12:00:00"},
            "not a dict": [750.0, 800.0],
        }
        for name, raise2 in cases.items():
            with self.subTest(name):
                self.path.write_text(json.dumps({**self._current_ledger(), "cap_raise_2": raise2}))
                self.assertLoadRefused("schema")
        for name, first in (("cap_raise null", None),
                            ("cap_raise 700 -> 740", {**self._current_ledger()["cap_raise"], "to_core_h": 740.0})):
            with self.subTest(name):
                self.path.write_text(json.dumps({**self._current_ledger(), "cap_raise": first, "cap_raise_2": good}))
                self.assertLoadRefused("schema")
        # The well-formed record loads, and an explicit null reads as no second raise.
        self.path.write_text(json.dumps({**self._current_ledger(), "cap_raise_2": good}))
        with self.open() as ledger:
            self.assertEqual(ledger.cap_core_h, 800.0)
        self.path.write_text(json.dumps({**self._current_ledger(), "cap_raise_2": None}))
        with self.open() as ledger:
            self.assertEqual(ledger.cap_core_h, 750.0)

    def _bad_predecessors(self):
        """First raises (and header base caps) that the second raise may not follow, keyed by name."""
        first = self._current_ledger()["cap_raise"]
        return {
            "first raise lacks from_core_h": (700.0, {k: v for k, v in first.items() if k != "from_core_h"}),
            "first raise lacks to_core_h": (700.0, {k: v for k, v in first.items() if k != "to_core_h"}),
            "first raise not an object": (700.0, [700.0, 750.0]),
            "first raise 700 -> 750 on a 650 base": (650.0, first),
            "first raise 650 -> 750 on a 650 base": (650.0, {**first, "from_core_h": 650.0}),
        }

    def test_second_raise_refuses_a_bad_predecessor(self):
        """Granting the second raise checks the predecessor (an exact 700 base and a 700 -> 750 first-raise object)
        before using it: a malformed or inconsistent one is a named refusal, never an exception, and writes nothing."""
        for name, (base, first) in self._bad_predecessors().items():
            with self.subTest(name):
                self.path.write_text(json.dumps({**self._current_ledger(), "cap_raise": first,
                                                 "header": {**self._current_ledger()["header"], "cap_core_h": base}}))
                before = self.path.read_bytes()
                with self.open(cap=base) as ledger:
                    self.assertRefused("cap_already_raised", ledger.set_cap, 800.0, "DISTILL-10X")
                self.assertEqual(self.path.read_bytes(), before)

    def test_stored_second_raise_refuses_a_bad_predecessor(self):
        """Loading a stored second raise runs the same predecessor check: a refusal named ``schema``."""
        good = {"at": "2026-12-14T12:00:00+00:00", "from_core_h": 750.0, "to_core_h": 800.0, "reason": "Q1"}
        for name, (base, first) in self._bad_predecessors().items():
            with self.subTest(name):
                self.path.write_text(json.dumps({**self._current_ledger(), "cap_raise": first, "cap_raise_2": good,
                                                 "header": {**self._current_ledger()["header"], "cap_core_h": base}}))
                try:
                    ledger = self.open(cap=base)
                except BudgetRefused as exc:
                    self.assertIn("schema", exc.codes, str(exc))
                else:
                    ledger.close()
                    self.fail("the ledger opened; expected a schema refusal")

    def test_init_writes_no_second_raise(self):
        self.init()
        self.assertIsNone(json.loads(self.path.read_text())["cap_raise_2"])
        with self.open() as ledger:
            self.assertEqual(ledger.cap_core_h, 700.0)

    def test_recipe_eval_kind_renders(self):
        header = {"profile": PROFILE, "root": REPO, "authority": AUTHORITY}
        a = f"{REPO}/{cpu_budget.NEURAL_COMBAT}"
        argv = render_argv(header, "recipe-eval", "dx-rs-s1", "dx-rs-s1.boss.a1", 2, 3600, "recipe_eval_entry.py", {},
                           ["--manifest", "/abs/manifest.json", "--student", "/abs/s1", "--kinds", "boss",
                            "--out", "{job_dir}/eval"])
        job_dir = f"{a}/runs/gym-1.2.9/recipe-eval/distill-10x/dx-rs-s1/dx-rs-s1.boss.a1"
        self.assertIn(job_dir, " ".join(argv))
        self.assertNotIn("--gpu", argv)
        self.assertEqual(argv[argv.index("--output") + 1], job_dir)
        self.assertEqual(argv[argv.index("--memory") + 1], "24g")
        self.assertEqual(argv[argv.index("--") + 1:], ["--manifest", "/abs/manifest.json", "--student", "/abs/s1",
                                                       "--kinds", "boss", "--out", f"{job_dir}/eval"])
        spec = cpu_budget.KINDS["recipe-eval"]
        self.assertEqual((spec.root, spec.output, spec.output_flag, spec.memory, spec.entry, spec.scopes, spec.gameplay),
                         ("runs/gym-1.2.9/recipe-eval/distill-10x", "eval", "--out", "24g", "recipe_eval_entry.py",
                          ("production",), False))
        with self.assertRaises(ValueError):  # the pinned entry
            render_argv(header, "recipe-eval", "dx-rs-s1", "dx-rs-s1.boss.a1", 2, 3600, "full_run_entry.py", {},
                        ["--out", "{job_dir}/eval"])
        with self.assertRaises(ValueError):  # the designated output, with its flag
            render_argv(header, "recipe-eval", "dx-rs-s1", "dx-rs-s1.boss.a1", 2, 3600, "recipe_eval_entry.py", {},
                        ["--output", "{job_dir}/eval"])
        cpu_budget.check_scope("recipe-eval", "production", [])
        with self.assertRaises(ValueError):
            cpu_budget.check_scope("recipe-eval", "smoke", [])

    def test_distill_10x_m2_kinds_render(self):
        """DISTILL-10X M2: label-chunk (distill_label_entry) and distill-train (distill_train_entry) render like
        recipe-eval: their pinned entry, the designated output with its --output flag, 24g, production, not gameplay."""
        header = {"profile": PROFILE, "root": REPO, "authority": AUTHORITY}
        a = f"{REPO}/{cpu_budget.NEURAL_COMBAT}"
        for kind, lane, jid, entry, output, args in (
                ("label-chunk", "dx2-lab1", "dx2-lab1.s-20000.a1", "distill_label_entry.py", "label",
                 ["--run-cases", "/abs/manifest.json", "--shards", "20000:1"]),
                ("distill-train", "dx2-train", "dx2-train.fit.a1", "distill_train_entry.py", "train",
                 ["--config", "/abs/s1b.toml", "--dataset", "/abs/dataset.json", "--init-student", "/abs/s1"])):
            with self.subTest(kind=kind):
                spec = cpu_budget.KINDS[kind]
                self.assertEqual((spec.root, spec.output, spec.output_flag, spec.memory, spec.entry, spec.scopes,
                                  spec.gameplay),
                                 (f"distill/gym-1.2.9/distill-10x/{output}", output, "--output", "24g", entry,
                                  ("production",), False))
                argv = render_argv(header, kind, lane, jid, 8, 3600, entry, {}, [*args, "--output",
                                                                                f"{{job_dir}}/{output}"])
                job_dir = f"{a}/distill/gym-1.2.9/distill-10x/{output}/{lane}/{jid}"
                self.assertEqual(argv[argv.index("--output") + 1], job_dir)
                self.assertEqual(argv[argv.index("--memory") + 1], "24g")
                self.assertNotIn("--gpu", argv)
                self.assertEqual(argv[argv.index("--") + 1:], [*args, "--output", f"{job_dir}/{output}"])
                self.assertEqual(cpu_budget.entry_output_path(header, kind, lane, jid), Path(job_dir) / output)
                with self.assertRaises(ValueError):  # the pinned entry
                    render_argv(header, kind, lane, jid, 8, 3600, "full_run_entry.py", {},
                                ["--output", f"{{job_dir}}/{output}"])
                with self.assertRaises(ValueError):  # the designated output, with its flag
                    render_argv(header, kind, lane, jid, 8, 3600, entry, {}, ["--out", f"{{job_dir}}/{output}"])
                cpu_budget.check_scope(kind, "production", [])
                with self.assertRaises(ValueError):
                    cpu_budget.check_scope(kind, "smoke", [])

    def test_set_cap_help_names_both_raises(self):
        sub = next(a for a in cpu_budget._build_parser()._actions if hasattr(a, "_choices_actions"))
        text = next(c.help for c in sub._choices_actions if c.dest == "set-cap")
        self.assertIn("750", text)
        self.assertIn("800", text)

    def test_job_id_format(self):
        self.assertEqual(job_id("a1-r10", "c-012"), "a1-r10.c-012.a1")
        self.assertEqual(job_id("a1-r10", "c-012", attempt=2), "a1-r10.c-012.a2")
        for args, kwargs in (
            (("a.b", "c"), {}),
            (("a", "c.d"), {}),
            (("", "c"), {}),
            (("a", "c"), {"attempt": 0}),
            (("a", "c"), {"attempt": True}),
        ):
            with self.subTest(args=args, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    job_id(*args, **kwargs)

    def test_closed_ledger_refuses_use(self):
        self.init()
        with self.open() as ledger:
            pass
        self.assertRefused("closed", ledger.admit_lane, "x", 1.0)

    def test_failed_commit_leaves_state_unchanged(self):
        self.init()
        with self.open() as ledger:
            with patch.object(cpu_budget.os, "replace", side_effect=OSError("disk")):
                with self.assertRaises(OSError):
                    ledger.admit_lane("x", 1.0)
            self.assertNotIn("x", ledger.snapshot()["lanes"])
            self.assertEqual([p.name for p in self.dir.iterdir() if p.name.endswith(".tmp")], [])
        with self.open() as ledger:
            self.assertNotIn("x", ledger.snapshot()["lanes"])

    def test_atomic_replace_keeps_lock_inode(self):
        self.init()
        lock = self.dir / "budget.lock"
        lock_inode = lock.stat().st_ino
        json_inode = self.path.stat().st_ino
        real_fsync = os.fsync
        synced = []

        def counting_fsync(fd):
            synced.append(fd)
            return real_fsync(fd)

        with self.open() as ledger:
            with patch.object(cpu_budget.os, "fsync", side_effect=counting_fsync):
                ledger.admit_lane("x", 1.0)
        self.assertGreaterEqual(len(synced), 2)  # the temporary file and the directory
        self.assertEqual(lock.stat().st_ino, lock_inode)
        self.assertNotEqual(self.path.stat().st_ino, json_inode)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["budget.json", "budget.lock"])
        # The lock is taken on budget.lock, never on the replaced budget.json.
        with self.open():
            fd = os.open(lock, os.O_RDWR)
            try:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
            fd = os.open(self.path, os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def test_simultaneous_admissions(self):
        self.init(cap=10.0)
        ctx = multiprocessing.get_context("fork")
        barrier = ctx.Barrier(2)
        results = ctx.Queue()
        workers = [ctx.Process(target=_admit_worker, args=(str(self.path), name, barrier, results)) for name in ("p", "q")]
        for worker in workers:
            worker.start()
        outcomes = sorted(results.get(timeout=30) for _ in workers)
        for worker in workers:
            worker.join(timeout=30)
            self.assertEqual(worker.exitcode, 0)
        self.assertEqual([outcome for _, outcome in outcomes].count("admitted"), 1)
        self.assertEqual([outcome for _, outcome in outcomes].count("global_cap"), 1)
        with self.open(cap=10.0) as ledger:
            self.assertEqual(len(ledger.snapshot()["lanes"]), 1)


class HandleSafetyTests(LedgerCase):
    """Fix round 1, items 1-3: persistence is private, a published-then-failed commit invalidates the
    handle, and a handle is single-owner."""

    def test_public_commit_cannot_bypass_transitions(self):
        self.init()
        with self.open() as ledger:
            ledger.admit_lane("lane", 24.0)
            ledger.start_job("lane", "lane.c-000.a1", 8, 120)
            ledger.start_job("lane", "lane.c-001.a1", 8, 120)
            ledger.end_job("lane", "lane.c-001.a1", 4000.0, "failed")  # overrun: cap_reached
            self.assertEqual(list(inspect.signature(ledger.commit).parameters), [])
            forged = ledger.snapshot()
            forged["cap_raise"] = {"at": "x", "from_core_h": 700.0, "to_core_h": 750.0, "reason": "forged"}
            forged["cap_reached"] = None
            del forged["jobs"]["lane.c-000.a1"]
            forged["header"]["cap_core_h"] = 700.0
            with self.assertRaises(TypeError):
                ledger.commit(forged)
            ledger.commit()  # re-persists the ledger's own state; the forged snapshot is not adopted
            self.assertEqual(ledger.cap_core_h, 700.0)
            self.assertTrue(ledger.cap_reached)
            self.assertIn("lane.c-000.a1", ledger.snapshot()["jobs"])
            self.assertRefused("stage_b_not_routed", ledger.set_cap, 750.0, "forged")
        with self.open() as ledger:
            state = ledger.snapshot()
            self.assertEqual(ledger.cap_core_h, 700.0)
            self.assertIsNone(state["cap_raise"])
            self.assertTrue(ledger.cap_reached)
            self.assertEqual(state["jobs"]["lane.c-000.a1"]["status"], "running")
            self.assertRefused("cap_reached", ledger.start_job, "lane", "lane.c-002.a1", 8, 120)

    def test_post_replace_fsync_failure_invalidates_handle(self):
        self.init()
        real_fsync = os.fsync

        def fail_on_directory(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError("injected directory fsync failure")
            return real_fsync(fd)

        with self.open() as ledger:
            ledger.admit_lane("lane", 24.0)
            ledger.start_job("lane", "lane.c-000.a1", 8, 120)
            with patch.object(cpu_budget.os, "fsync", side_effect=fail_on_directory):
                with self.assertRaises(OSError):
                    ledger.end_job("lane", "lane.c-000.a1", 4000.0, "failed")
            # The overrun was published by os.replace before the directory fsync failed.
            on_disk = json.loads(self.path.read_text())
            self.assertEqual(on_disk["jobs"]["lane.c-000.a1"]["charge_cpu_s"], 4000.0)
            self.assertIsNotNone(on_disk["cap_reached"])
            # The stale handle can neither start a job nor overwrite the overrun.
            self.assertRefused("invalidated", ledger.start_job, "lane", "lane.c-001.a1", 8, 120)
            self.assertRefused("invalidated", ledger.end_job, "lane", "lane.c-000.a1", 1.0, "succeeded")
            self.assertRefused("invalidated", ledger.admit_lane, "other", 1.0)
            self.assertRefused("invalidated", ledger.commit)
            self.assertRefused("invalidated", ledger.snapshot)
        self.assertEqual(json.loads(self.path.read_text()), on_disk)
        with self.open() as ledger:
            self.assertTrue(ledger.cap_reached)
            self.assertEqual(ledger.snapshot()["jobs"]["lane.c-000.a1"]["charge_cpu_s"], 4000.0)
            self.assertRefused("cap_reached", ledger.start_job, "lane", "lane.c-001.a1", 8, 120)

    def test_same_handle_three_concurrent_callers_under_two_slot_limit(self):
        self.init()
        with self.open() as ledger:
            ledger.admit_lane("lane", 24.0)
            barrier = threading.Barrier(3)
            outcomes = []

            def caller(i):
                barrier.wait(timeout=30)
                try:
                    ledger.start_job("lane", f"lane.c-00{i}.a1", 8, 120)
                    outcomes.append("started")
                except BudgetRefused as refused:
                    outcomes.append(refused.codes[0])

            threads = [threading.Thread(target=caller, args=(i,)) for i in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
            self.assertEqual(outcomes, ["wrong_owner"] * 3)
            self.assertEqual(ledger.snapshot()["jobs"], {})
            closer = threading.Thread(target=lambda: outcomes.append(_refusal_code(ledger.close)))
            closer.start()
            closer.join(timeout=30)
            self.assertEqual(outcomes[-1], "wrong_owner")
            # The owner still holds the lock and its handle works.
            ledger.start_job("lane", "lane.c-000.a1", 8, 120)
            ledger.start_job("lane", "lane.c-001.a1", 8, 120)
            self.assertRefused("slots", ledger.start_job, "lane", "lane.c-002.a1", 8, 120)

    def test_three_threads_with_own_handles_respect_two_slots(self):
        self.init()
        with self.open() as ledger:
            ledger.admit_lane("lane", 24.0)
        barrier = threading.Barrier(3)
        outcomes = []

        def caller(i):
            barrier.wait(timeout=30)
            try:
                with self.open() as own:
                    time.sleep(0.05)
                    own.start_job("lane", f"lane.c-00{i}.a1", 8, 120)
                outcomes.append("started")
            except BudgetRefused as refused:
                outcomes.append(refused.codes[0])

        threads = [threading.Thread(target=caller, args=(i,)) for i in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertEqual(sorted(outcomes), ["slots", "started", "started"])

    def test_handle_inherited_across_fork_is_refused_and_keeps_lock(self):
        self.init()
        ctx = multiprocessing.get_context("fork")
        results = ctx.Queue()
        lock = self.dir / "budget.lock"
        with self.open() as ledger:
            child = ctx.Process(target=_inherited_handle_worker, args=(ledger, results))
            child.start()
            outcome = results.get(timeout=30)
            child.join(timeout=30)
            self.assertEqual(child.exitcode, 0)
            self.assertEqual(outcome, ["wrong_owner", "wrong_owner"])
            # The child's close did not release the owner's lock.
            fd = os.open(lock, os.O_RDWR)
            try:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
            ledger.admit_lane("lane", 1.0)
        with self.open() as ledger:
            self.assertEqual(list(ledger.snapshot()["lanes"]), ["lane"])


def _refusal_code(fn, *args):
    try:
        fn(*args)
    except BudgetRefused as refused:
        return refused.codes[0]
    return "ok"


def _inherited_handle_worker(ledger, results):
    codes = [_refusal_code(ledger.admit_lane, "child", 1.0), _refusal_code(ledger.snapshot)]
    ledger.close()
    results.put(codes)


def _admit_worker(path, name, barrier, results):
    barrier.wait(timeout=30)
    try:
        with Ledger.open(Path(path), cap_core_h=10.0) as ledger:
            time.sleep(0.2)  # widen the window: without the lock both would read an empty ledger
            ledger.admit_lane(name, 6.0)
        results.put((name, "admitted"))
    except BudgetRefused as refused:
        results.put((name, refused.codes[0]))


if __name__ == "__main__":
    unittest.main()
