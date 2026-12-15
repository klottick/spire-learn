"""PG-LONG (decision 2026-12-11): the round driver and the gate reader (``scripts/neural/pg_long.py``).

Every test works in temporary roots: supervisor state through ``native_registry._TEST_STATE_DIR``, the registry under
``epoch_import._TEST_ROOT``, or fakes of the host evidence. Nothing reads or writes the real host state, registry or
gated checkout. Stdlib only.
"""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import contextlib
import unittest
from unittest.mock import patch

from scripts.neural import cpu_budget as cb
from scripts.neural import full_run_entry as full
from scripts.neural import native_registry as nr
from scripts.neural import pg_long as pl
from scripts.neural import run_gates
from scripts.neural import run_policy_pg_entry as pg_entry
from scripts.neural import run_search_steps as rss
from scripts.neural import runtime_container as rc
from spire_learn.neural import epoch_import as ei
from tests.unit import test_native_registry as registry_tests

REPO = Path(__file__).resolve().parents[2]
G_RUN = "c" * 40
R12 = pl.START_SHA
PSHA = rss.PSHA


# -- the gate (pure arithmetic) ----------------------------------------------------------------------------------------

def batch(*, n: int = 1000, floors: int = 18, extra: int = 0, act3: int = 0, act1=(0, 0), censored: int = 0,
          lane: str = "pl-r13", round_index: int = 13, parent: str = R12) -> dict:
    """A batch's run and fight rows: every run reaches ``floors`` (``extra`` runs one more), the first ``act3`` reach
    Act 3, the first ``act1[1]`` enter the Act 1 boss and the first ``act1[0]`` of those win it, the last ``censored``
    are censored at the turn cap."""
    won, entered = act1
    rows, fights = [], {}
    for index in range(n):
        rows.append({"index": index, "run_id": f"run-{index:05d}", "floors_reached": floors + (index < extra),
                     "act_reached": 3 if index < act3 else 1, "censored": index >= n - censored,
                     "censor_reason": "turn_cap" if index >= n - censored else None})
        fights[index] = [{"act": 1, "kind": "hallway", "outcome": "victory"}]
        if index < entered:
            fights[index].append({"act": 1, "kind": "boss", "outcome": "victory" if index < won else "death"})
        if rows[-1]["censored"]:
            fights[index].append({"act": 1, "kind": "hallway", "outcome": "censored", "censor_reason": "turn_cap"})
    return {"lane": lane, "seq": 1, "round": round_index, "parent_sha256": parent,
            "scheduled": {"first": 0, "count": n}, "rows": rows, "fights": fights}


B0 = dict(floors=18, act3=100, act1=(400, 1000), censored=5)
B8 = dict(floors=19, extra=200, act3=160, act1=(400, 1000), censored=5)  # +1.2 floors, 1.6 x Act 3, equal rate
# The same thresholds on the approved 16,384-run batches (3,277 extra floors: 19.2000488 >= 18 + 1.2).
B0_FULL = dict(n=16384, floors=18, act3=100, act1=(400, 1000), censored=5)
B8_FULL = dict(n=16384, floors=19, extra=3277, act3=160, act1=(400, 1000), censored=5)


def verdict(b0: dict, b8: dict) -> tuple[str, dict]:
    report = pl.evaluate_gate(batch(**b0), batch(lane="pl-r21", round_index=21, **b8))
    return report["verdict"], {name: c["pass"] for name, c in report["criteria"].items()}


class GateArithmeticTests(unittest.TestCase):
    def test_pass_at_every_threshold(self):
        result, criteria = verdict(B0, B8)
        self.assertEqual(result, "PASS")
        self.assertEqual(criteria, {"act3_reached": True, "mean_floors": True, "act1_boss_rate": True,
                                    "censored": True})
        report = pl.evaluate_gate(batch(**B0), batch(lane="pl-r21", **B8))
        self.assertEqual(report["batches"]["b8"]["mean_floors"], 19.2)
        self.assertEqual(report["batches"]["b0"]["act3_reached"], 100)
        self.assertEqual(report["batches"]["b8"]["act1_boss"], {"won": 400, "entered": 1000, "rate": 0.4})
        self.assertEqual(report["batches"]["b0"]["censoring"]["total"], 5)
        self.assertEqual(report["criteria"]["act3_reached"]["threshold"], 160)

    def test_each_criterion_failing_alone(self):
        cases = {
            "act3_reached": {**B8, "act3": 159},  # just under 1.6 x 100
            "mean_floors": {**B8, "extra": 199},  # 19.199: just under 18 + 1.2
            "act1_boss_rate": {**B8, "act1": (399, 1000)},
            "censored": {**B8, "censored": 21},  # 2.1% > 2%
        }
        for name, b8 in cases.items():
            with self.subTest(name):
                result, criteria = verdict(B0, b8)
                self.assertEqual(result, "FAIL")
                self.assertEqual([key for key, ok in criteria.items() if not ok], [name])

    def test_censoring_in_b0_and_at_two_percent(self):
        self.assertEqual(verdict({**B0, "censored": 20}, {**B8, "censored": 20})[0], "PASS")  # exactly 2%
        result, criteria = verdict({**B0, "censored": 21}, B8)
        self.assertEqual((result, criteria["censored"]), ("FAIL", False))

    def test_act1_rate_needs_entries(self):
        result, criteria = verdict(B0, {**B8, "act1": (0, 0)})
        self.assertEqual((result, criteria["act1_boss_rate"]), ("FAIL", False))

    def test_malformed_rows_are_input_errors(self):
        for field, value in (("floors_reached", "18"), ("floors_reached", True), ("act_reached", None),
                             ("censored", 0), ("index", "0")):
            with self.subTest(field=field, value=value):
                bad = batch(**B8)
                bad["rows"][3][field] = value
                with self.assertRaises(rss.StepsError):
                    pl.evaluate_gate(batch(**B0), bad)
        bad = batch(**B8)
        bad["rows"][-1]["censor_reason"] = "mystery"
        with self.assertRaises(rss.StepsError):
            pl.evaluate_gate(batch(**B0), bad)
        # Censor consistency and the producer's fight labels (native_registry's checks).
        cases = {"uncensored with a reason": lambda b: b["rows"][3].update(censor_reason="fight_cap"),
                 "censored without its fight": lambda b: b["fights"][999].pop(),
                 "a boss fight without an outcome": lambda b: b["fights"][3][1].pop("outcome"),
                 "an unknown fight kind": lambda b: b["fights"][3][0].update(kind="shop"),
                 "a fight act out of range": lambda b: b["fights"][3][0].update(act=5),
                 "act_reached out of range": lambda b: b["rows"][3].update(act_reached=0)}
        for name, damage in cases.items():
            with self.subTest(name):
                bad = batch(**B8)
                damage(bad)
                with self.assertRaises(rss.StepsError):
                    pl.evaluate_gate(batch(**B0), bad)
        with self.assertRaises(rss.StepsError):
            pl.evaluate_gate(batch(**B0), {**batch(**B8), "rows": []})


# -- the gate (admitted evidence) -----------------------------------------------------------------------------------

class GateEvidenceTests(registry_tests._Registry):
    """``gate`` reads the current block's B0 and B8 only: each lane's admitted batch (the registry's batch entry, its
    chain verified; each job's ``runs.jsonl`` and ``fights.jsonl``, refused unless their bytes have the admitted
    digests), bound to the schedule ``0:16384``, the block's rounds and the parent pins."""

    def admit_lane(self, lane: str, round_index: int, spec: dict, *, chunks: int = 2, parent: str = R12,
                   damage=None) -> int:
        rows = batch(lane=lane, round_index=round_index, **{"n": 16384, **spec})
        n = len(rows["rows"])
        if damage is not None:
            damage(rows)
        size = n // chunks
        jobs, digests, shas = [], {}, {}
        for chunk in range(chunks):
            def build(output: Path, chunk=chunk) -> None:
                output.mkdir()
                runs = rows["rows"][chunk * size:(chunk + 1) * size]
                fights = [{**f, "run": r["index"], "run_id": r["run_id"]} for r in runs
                          for f in rows["fights"][r["index"]]]
                (output / "summary.json").write_text("{}")
                (output / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
                (output / "fights.jsonl").write_text("".join(json.dumps(f) + "\n" for f in fights))
            jid, record = self.job("rollout-chunk", lane=lane, build=build)
            jobs.append(jid)
            digests[jid] = record["end"]["digests"]
            shas[jid] = self.record_sha(jid)
        entry = nr._append_entry(registry_tests.NEW, {
            "kind": "batch", "scope": "production", "round": round_index, "parent_sha256": parent,
            "rules_epoch": registry_tests.NEW, "combat_checkpoint_sha256": registry_tests.S1CK,
            "search_identity": None, "scheduled": {"first": 0, "count": n}, "replaced": [],
            "index_set": [[0, n]], "jobs": jobs, "digests": digests, "job_record_sha256s": shas,
            "win_counters": "reconciled"})
        return entry["seq"]

    def gate(self, *argv) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = pl.main(["gate", *argv])
        return code, out.getvalue()

    def setUp(self):
        super().setUp()
        self.state.mkdir()
        with cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=700.0) as ledger:
            ledger.init(profile=self.header["profile"], root=str(self.root), authority="test")
        state = initial_state(rss.Plan(root=self.root, state_dir=self.state, g_run=G_RUN))
        state["block"].update(b0_lane="pl-r13", b0_parent_sha256=R12)
        state["next_round"] = 21
        pl.save_state(self.state, state)

    LANES = ("--b0-lane", "pl-r13", "--b8-lane", "pl-r21")

    def test_pass_and_report(self):
        self.admit_lane("pl-r13", 13, B0_FULL)
        self.admit_lane("pl-r21", 21, B8_FULL)
        out = self.root / "gate.json"
        code, printed = self.gate(*self.LANES, "--out", str(out))
        self.assertEqual(code, pl.EXIT_OK, printed)
        report = json.loads(out.read_text())
        self.assertEqual(json.loads(printed), report)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["batches"]["b8"]["n"], 16384)
        self.assertEqual(report["batches"]["b8"]["act3_reached"], 160)
        self.assertEqual(report["batches"]["b0"]["act1_boss"], {"won": 400, "entered": 1000, "rate": 0.4})
        self.assertEqual((report["batches"]["b8"]["lane"], report["batches"]["b8"]["round"]), ("pl-r21", 21))
        self.assertEqual(self.gate(*self.LANES, "--out", str(out))[0], pl.EXIT_ERROR)  # never overwritten
        # Only the current block's lanes: any other pair is refused before anything is read.
        self.assertEqual(self.gate("--b0-lane", "pl-r13", "--b8-lane", "pl-r13")[0], pl.EXIT_ERROR)

    def test_fail(self):
        self.admit_lane("pl-r13", 13, B0_FULL)
        self.admit_lane("pl-r21", 21, {**B8_FULL, "act3": 159})
        self.assertEqual(self.gate(*self.LANES)[0], pl.EXIT_FAIL)

    def test_unbound_or_damaged_evidence_is_an_input_error(self):
        cases = {
            "8 runs": dict(spec=dict(n=8, act3=2, act1=(3, 4))),
            "round 22 as B8": dict(round_index=22),
            "another parent": dict(parent="f" * 64),
            "a damaged censor": dict(damage=lambda b: b["rows"][7].update(censor_reason="fight_cap")),
            "a fight without an outcome": dict(damage=lambda b: b["fights"][7][1].pop("outcome")),
        }
        for name, case in cases.items():
            with self.subTest(name):
                self.setUp()
                self.admit_lane("pl-r13", 13, B0_FULL)
                self.admit_lane("pl-r21", case.pop("round_index", 21), case.pop("spec", B8_FULL), **case)
                self.assertEqual(self.gate(*self.LANES)[0], pl.EXIT_ERROR)

    def test_missing_or_tampered_evidence(self):
        self.admit_lane("pl-r13", 13, B0_FULL)
        self.assertEqual(self.gate(*self.LANES)[0], pl.EXIT_ERROR)
        self.admit_lane("pl-r21", 21, B8_FULL)
        entry = ei.registry_entries(registry_tests.NEW)[-1]
        runs = self.root / "artifacts/development/neural-combat" / cb.KINDS["rollout-chunk"].root / "pl-r21"
        path = next(runs.glob("*/run/runs.jsonl"))
        self.assertTrue(path.parent.parent.name in entry["jobs"])
        path.write_text(path.read_text().replace('"floors_reached": 19', '"floors_reached": 30', 1))
        self.assertEqual(self.gate(*self.LANES)[0], pl.EXIT_ERROR)


# -- limits ---------------------------------------------------------------------------------------------------------

def record(label: str, *, wall: float, cpu: float, status: str = "success", lane: str = "a2-r12",
           job_root: Path | None = None, timed_out: bool | None = None) -> dict:
    """A job record's fields ``pg_long`` reads; with ``job_root``, a failed job's ``manifest-final.json`` (its digest
    in the end block) saying ``timed_out``."""
    jid = cb.job_id(lane, label)
    rec = {"job_id": jid, "label": label, "attempt": 1, "job_dir": str((job_root or Path("/nonexistent")) / jid),
           "end": {"status": status, "charge_start_t": 1000.0, "charge_end_t": 1000.0 + wall, "charged_cpu_s": cpu}}
    if job_root is not None:
        data = json.dumps({"exit_status": 124 if timed_out else 1, "timed_out": timed_out}).encode()
        Path(rec["job_dir"]).mkdir(parents=True)
        (Path(rec["job_dir"]) / "manifest-final.json").write_bytes(data)
        rec["end"]["manifest_final_sha256"] = registry_tests.sha(data)
    return rec


class LimitsTests(unittest.TestCase):
    def test_round_13_from_a2_r12(self):
        """A2 round 12 as played: slowest chunk 88.52 s, 40,752.27 CPU-s over 16,384 runs."""
        limits = pl.rollout_limits([88.52086091041565, 80.0], 40752.272981097776, 16384)
        self.assertEqual(limits["timeout_s"], 600)  # 3 x 88.5 = 265.6 -> 300, floored at 600
        self.assertAlmostEqual(limits["cpu_s_per_run"], 2.48732, places=5)
        self.assertAlmostEqual(limits["last_launch_core_h"], 63 * 256 * 2.487321348943956 / 3600 + 4.0, places=9)
        self.assertAlmostEqual(limits["charge_core_h"], 16.980114, places=6)
        self.assertEqual(limits["reservation_core_h"], 16.980114)

    def test_timeout_rounds_up_to_a_minute(self):
        self.assertEqual(pl.rollout_limits([250.0], 40000.0, 16384)["timeout_s"], 780)  # 750 -> 780
        self.assertEqual(pl.rollout_limits([220.0], 40000.0, 16384)["timeout_s"], 660)
        self.assertEqual(pl.rollout_limits([200.0], 40000.0, 16384)["timeout_s"], 600)
        self.assertEqual(pl.rollout_limits([199.0], 40000.0, 16384)["timeout_s"], 600)

    def test_last_launch_dominates_with_a_long_timeout(self):
        limits = pl.rollout_limits([600.0], 40752.272981097776, 16384)
        self.assertEqual(limits["timeout_s"], 1800)
        bound = 8 * (1800 + 300) / 3600
        self.assertAlmostEqual(limits["bound_core_h"], bound)
        expected = 63 * 256 * (40752.272981097776 / 16384) / 3600 + 2 * bound
        self.assertGreater(expected, limits["charge_core_h"])
        self.assertEqual(limits["reservation_core_h"], rss.ceil_core_h(expected))

    def test_measure_reads_records_and_the_lane_charge(self):
        records = [record(f"c-{i:03d}", wall=80.0 + i, cpu=600.0) for i in range(64)]
        records[7] = record("c-007", wall=900.0, cpu=7200.0, status="failed")  # a timed-out chunk's wall counts
        records.append(record("c-064", wall=95.5, cpu=610.0))
        facts = FakeFacts(records={"a2-r12": records})
        lanes = {"a2-r12": {"status": "closed", "reservation_core_h": 24.0, "reconciled_cpu_s": 46210.0,
                            "spent_cpu_s": 46210.0}}
        limits = pl.measure(facts, lanes, "a2-r12")
        self.assertEqual(limits["slowest_wall_s"], 900.0)
        self.assertEqual(limits["runs"], 64 * 256)
        self.assertEqual(limits["timeout_s"], 2700)
        bound = 8 * (2700 + 300) / 3600
        self.assertEqual(limits["reservation_core_h"], rss.ceil_core_h(max(
            1.5 * 46210.0 / 3600, 63 * 256 * (46210.0 / 16384) / 3600 + 2 * bound)))
        lanes["a2-r12"]["status"] = "open"
        with self.assertRaises(rss.StepsError):
            pl.measure(facts, lanes, "a2-r12")

    def test_the_reservation_completes_a_round_with_one_failure(self):
        """On the real ledger: round 13's reservation books 63 chunks at r12's cost, one failed at its bound, and the
        spare."""
        limits = pl.rollout_limits([88.52], 40752.272981097776, 16384)
        chunk = 256 * limits["cpu_s_per_run"]
        with tempfile.TemporaryDirectory() as state:
            with cb.Ledger.open(Path(state) / cb.LEDGER_NAME, cap_core_h=700.0) as ledger:
                ledger.init(profile="/p", root="/r", authority="test")
                ledger.admit_lane("round", limits["reservation_core_h"])
                for i in range(65):
                    jid = cb.job_id("round", f"c-{i:03d}")
                    ledger.start_job("round", jid, 8, limits["timeout_s"])
                    failed = i == 7
                    ledger.end_job("round", jid, cb.job_bound(8, limits["timeout_s"]) if failed else chunk,
                                   "failed" if failed else "success")


class HelperParameterTests(unittest.TestCase):
    """DISTILL-10X's parameters on the shared helpers: their defaults reproduce PG-LONG's outputs exactly."""

    PL_R29 = ([103.01053595542908, 80.0], 44503.32579156567, 16384)  # pl-r29 as played (closed, 64 chunks)

    def test_rollout_limits_defaults_unchanged(self):
        walls, reconciled, runs = self.PL_R29
        c = reconciled / runs
        bound = 8 * (600 + 300) / 3600
        before = {"slowest_wall_s": 103.01053595542908, "reconciled_cpu_s": reconciled, "runs": runs,
                  "cpu_s_per_run": c, "timeout_s": 600, "bound_core_h": bound,
                  "last_launch_core_h": 63 * 256 * c / 3600 + 2 * bound, "charge_core_h": 1.5 * reconciled / 3600,
                  "reservation_core_h": 18.543053}
        self.assertEqual(pl.rollout_limits(walls, reconciled, runs), before)
        self.assertEqual(pl.rollout_limits(walls, reconciled, runs, target_runs=None, cost_factor=1.0), before)
        records = [record(f"c-{i:03d}", wall=103.01053595542908 if i == 12 else 80.0, cpu=0.0, lane="pl-r29")
                   for i in range(64)]
        lanes = {"pl-r29": ledger_lane(reconciled, reservation=18.404955)}
        measured = pl.measure(FakeFacts(records={"pl-r29": records}), lanes, "pl-r29")
        wall = (1000.0 + 103.01053595542908) - 1000.0  # as measure reads it: charge_end_t - charge_start_t
        self.assertEqual(measured, {"lane": "pl-r29", **before, "slowest_wall_s": wall})

    def test_rollout_limits_target_runs(self):
        walls, reconciled, runs = self.PL_R29
        rss_limits = pl.rollout_limits(walls, reconciled, runs, target_runs=4096, cost_factor=1.06)
        c = 1.06 * reconciled / runs
        self.assertEqual(rss_limits["timeout_s"], 600)
        self.assertEqual(rss_limits["cpu_s_per_run"], c)
        self.assertEqual(rss_limits["charge_core_h"], 1.5 * 4096 * c / 3600)
        self.assertEqual(rss_limits["last_launch_core_h"], (4096 - 256) * c / 3600 + 2 * 2.0)
        self.assertEqual(rss_limits["reservation_core_h"], 7.071194)
        self.assertEqual((rss_limits["target_runs"], rss_limits["cost_factor"]), (4096, 1.06))
        # dx-col from a dx-rss-like closed lane: 16 chunks of 256 runs, no factor.
        col = pl.rollout_limits([95.0, 101.5], 11800.0, 4096, target_runs=16384, cost_factor=1.0)
        c = 11800.0 / 4096
        self.assertEqual(col["timeout_s"], 600)
        self.assertEqual(col["reservation_core_h"], rss.ceil_core_h(max(1.5 * 16384 * c / 3600,
                                                                        (16384 - 256) * c / 3600 + 4.0)))
        slow = pl.rollout_limits([250.0], 11800.0, 4096, target_runs=16384)
        self.assertEqual(slow["timeout_s"], 780)
        self.assertEqual(slow["bound_core_h"], 8 * (780 + 300) / 3600)
        # A reconciled total that is not finite, or puts the rule out of range, is refused before the arithmetic.
        for bad in (math.inf, math.nan, -1.0, 1e308):
            with self.subTest(reconciled=bad), self.assertRaises(rss.StepsError):
                pl.rollout_limits(walls, bad, runs, target_runs=4096, cost_factor=1.06)
        # The factor applies only with a target (today's formulas have no factor).
        with self.assertRaises(rss.StepsError):
            pl.rollout_limits(walls, reconciled, runs, cost_factor=1.06)
        records = [record(f"c-{i:03d}", wall=101.5 if i == 3 else 95.0, cpu=0.0, lane="dx-rss") for i in range(16)]
        lanes = {"dx-rss": ledger_lane(11800.0, reservation=7.071194)}
        measured = pl.measure(FakeFacts(records={"dx-rss": records}), lanes, "dx-rss", target_runs=16384)
        self.assertEqual(measured, {"lane": "dx-rss", **col})
        lanes["dx-rss"]["status"] = "open"
        with self.assertRaises(rss.StepsError):
            pl.measure(FakeFacts(records={"dx-rss": records}), lanes, "dx-rss", target_runs=16384)

    def test_lane_commands_emit_abandon(self):
        plan = rss.Plan(root=REPO, state_dir=Path("/state"), g_run=G_RUN)
        spec = rss.lane_spec("dx-rss", [], stop_censored_at=82, abandon=5.0)
        admit, lane, close = pl.lane_commands(plan, spec, 7.071194)
        self.assertEqual(admit[admit.index("--stop-censored-at") + 1], "82")
        self.assertEqual(admit[admit.index("--abandon-cpu-s-per-run") + 1:], ["5"])
        self.assertEqual(lane[-2:], ["--spec", "/state/state/specs/pg-long-dx-rss.json"])
        _, lane, _ = pl.lane_commands(plan, spec, 7.071194, spec_path=Path("/state/state/specs/dx-rss.json"))
        self.assertEqual(lane[-2:], ["--spec", "/state/state/specs/dx-rss.json"])
        bare = pl.lane_commands(plan, rss.lane_spec("pl-r13", [], stop_censored_at=328), 16.9)
        self.assertNotIn("--abandon-cpu-s-per-run", bare[0])
        self.assertEqual(bare[0][-2:], ["--stop-censored-at", "328"])
        plain = pl.lane_commands(plan, rss.lane_spec("pl-u13", []), 4.0)
        self.assertEqual(plain[0], plan.budget("admit-lane", "--name", "pl-u13", "--reservation", "4"))
        for command in pl.lane_commands(plan, spec, 7.071194):
            self.assertNotIn("--gpu", command)
            cb._build_parser().parse_args(command[2:])


# -- the round driver -------------------------------------------------------------------------------------------------

class FakeFacts:
    """The host evidence ``pg_long`` reads, held in memory: ledger lanes, HALT, job records and registry entries."""

    def __init__(self, plan=None, *, records=None, lanes=None, entries=None, halt=None):
        self.plan = plan
        self._records = records or {}
        self._lanes = lanes or {}
        self.entries = entries or []
        self._halt = halt
        self._booked = {}

    def lanes(self):
        return {name: dict(lane) for name, lane in self._lanes.items()}

    def halt(self):
        return self._halt

    def records(self, lane):
        return list(self._records.get(lane, []))

    def booked(self, lane):
        """The ledger's bookings: ``_booked[lane]`` if set, else the lane's records."""
        if lane in self._booked:
            return list(self._booked[lane])
        return [rec["job_id"] for rec in self._records.get(lane, [])]

    def job_record(self, jid):
        return next((rec for recs in self._records.values() for rec in recs if rec["job_id"] == jid), None)

    def config_sha(self, name):
        return "d" * 64

    def entry(self, kind, match, what):
        found = [e for e in self.entries if e["kind"] == kind and match(e)]
        return found[0] if found else None

    # -- what the controller's commands do, for the walk-through -----------------------------------------------

    def run_lane(self, spec: dict, reservation: float, *, cpu: float = 600.0, wall: float = 85.0) -> None:
        name = spec["lane"]
        labels = [job["label"] for job in spec["jobs"] if job["label"] != spec.get("spare")]
        self._records[name] = [record(label, wall=wall, cpu=cpu, lane=name) for label in labels]
        self._lanes[name] = {"status": "closed", "reservation_core_h": reservation,
                             "reconciled_cpu_s": cpu * len(labels), "spent_cpu_s": cpu * len(labels)}

    def admit(self, kind: str, **fields) -> dict:
        entry = {"seq": len(self.entries) + 1, "kind": kind, "scope": "production", **fields}
        self.entries.append(entry)
        return entry


def ledger_lane(cpu_s: float, status: str = "closed", reservation: float = 24.0) -> dict:
    return {"status": status, "reservation_core_h": reservation, "reconciled_cpu_s": cpu_s, "spent_cpu_s": cpu_s}


def start_facts(plan) -> FakeFacts:
    """The evidence at init: A2 round 12's rollouts (64 chunks of 637 CPU-s, slowest 88.5 s), its policy and arm."""
    facts = FakeFacts(plan)
    facts._records["a2-r12"] = [record(f"c-{i:03d}", wall=88.5 if i == 3 else 80.0, cpu=636.75) for i in range(64)]
    facts._lanes["a2-r12"] = ledger_lane(40752.272981097776)
    facts.admit("arm", jobs=["r0-sel.c-000.a1"], policy_sha256=PSHA, policy_round=8)
    return facts


def initial_state(plan) -> dict:
    return {"schema": pl.SCHEMA, "g_run": G_RUN, "root": str(plan.root), "r0_arm_seq": 1,
            "arm": {"policy_path": str(plan.policy_dir("a2-u12", "a2-u12.update.a1")), "policy_sha": R12,
                    "policy_round": 12, "sel_arm_seq": 29},
            "block": {"index": 1, "first_round": 13, "cap_core_h": 160.0, "b0_lane": None,
                      "b0_parent_sha256": None},
            "next_round": 13, "replays": [], "rounds": {}, "held": None}


class _Driver(unittest.TestCase):
    """A temporary state directory with a real ledger header; the evidence is a ``FakeFacts``."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state_dir = Path(directory.name) / "state"
        self.state_dir.mkdir()
        # The repository root the failed jobs' manifests are reached from (epoch_import._open_policy_directory).
        self.job_root = Path(directory.name).resolve() / "root" / "jobs"
        self.job_root.mkdir(parents=True)
        self.enterContext(patch.object(ei, "_TEST_ROOT", self.job_root.parent))
        with cb.Ledger.open(self.state_dir / cb.LEDGER_NAME, cap_core_h=700.0) as ledger:
            ledger.init(profile=str(REPO / "configs/neural/gym-1.2.9/runtime.json"), root=str(REPO),
                        authority="test")
        self.enterContext(patch.object(nr, "_TEST_STATE_DIR", self.state_dir))
        self.enterContext(patch.object(rss, "gated_state", lambda root: {"head": G_RUN, "dirty": []}))
        self.plan = rss.Plan(root=REPO, state_dir=self.state_dir, g_run=G_RUN)
        self.facts = start_facts(self.plan)
        self.enterContext(patch.object(pl, "Facts", lambda plan: self.facts))
        pl.save_state(self.state_dir, initial_state(self.plan))

    def call(self, *argv) -> tuple[int, dict | None, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = pl.main(list(argv))
        text = out.getvalue()
        return code, (json.loads(text) if text.strip() else None), err.getvalue()

    def step(self, k: int, *extra) -> dict:
        code, out, err = self.call("round", "--round", str(k), *extra)
        self.assertEqual(code, pl.EXIT_OK, err)
        return out

    def state(self) -> dict:
        return pl.load_state(self.state_dir)

    def play(self, k: int, *, accept: int | None = 0, sha: str | None = None) -> list[dict]:
        """Every step of round ``k`` as printed, with the evidence each one leaves; then ``accept`` (None: not)."""
        steps = []
        while True:
            out = self.step(k)
            steps.append(out)
            name = out["step"]
            if name in ("rollouts", "update", "selection"):
                spec = json.loads(Path(out["spec_file"]).read_text())
                self.assertEqual(spec, out["lane_spec"])
                self.facts.run_lane(spec, out["lane"]["reservation_core_h"],
                                    cpu=600.0 if name == "rollouts" else 100.0)
            elif name == "admit-batch":
                command = out["commands"][0]
                self.facts.admit("batch", jobs=command[command.index("--jobs") + 1:command.index("--g-run")],
                                 round=k, parent_sha256=self.state()["arm"]["policy_sha"], search_identity=None,
                                 scheduled={"first": 0, "count": 16384})
            elif name == "admit-policy":
                jid = out["commands"][0][out["commands"][0].index("--job") + 1]
                self.facts.admit("run-policy", job=jid, round=k, path=f"artifacts/policy-{k}",
                                 digests={"summary.json": sha or f"{k:064x}"})
            elif name == "admit-arm":
                command = out["commands"][0]
                jobs = command[command.index("--jobs") + 1:command.index("--g-run")]
                self.facts.admit("arm", jobs=jobs, policy_sha256=command[command.index("--policy-sha") + 1],
                                 policy_round=k)
            elif name == "acceptance":
                if accept is not None:
                    write_acceptance(out["commands"][0], accept)
                    code, _, err = self.call("accept", "--round", str(k), "--exit", str(accept))
                    self.assertEqual(code, pl.EXIT_OK, err)
                return steps
            else:
                return steps


def write_acceptance(command: list[str], code: int) -> None:
    """The document ``stage2-round`` writes for ``command`` with exit ``code`` (0 PASS, 5 FAIL)."""
    flags = dict(zip(command[3::2], command[4::2]))
    verdict = {0: "PASS", 5: "FAIL"}[code]
    admitted = {name: {"seq": int(flags[f"--{name}-arm"]), "policy_sha256": flags[f"--{name}-sha"],
                       "panel": "selection-256"} for name in ("candidate", "previous", "round0")}
    document = {"accepted": code == 0, "candidate_round": int(flags["--candidate-round"]), "admitted": admitted,
                "pairs": {name: {"gate": "S2-ROUND", "alpha": 0.05, "verdict": "PASS" if name == "round0" else verdict}
                          for name in ("previous", "round0")}}
    Path(flags["--out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(flags["--out"]).write_text(json.dumps(document))


class RoundTests(_Driver):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(rss.Plan, "gates", property(lambda plan: self.state_dir / "gates")))

    def test_round_13_steps_in_order(self):
        steps = self.play(13)
        self.assertEqual([s["step"] for s in steps], ["rollouts", "admit-batch", "update", "admit-policy",
                                                       "selection", "admit-arm", "acceptance"])
        rollouts = steps[0]
        self.assertEqual(rollouts["lane"], {"name": "pl-r13", "reservation_core_h": 16.980114,
                                            "stop_censored_at": 328})
        self.assertEqual(rollouts["limits"]["timeout_s"], 600)
        self.assertEqual(rollouts["limits"]["lane"], "a2-r12")
        self.assertEqual(rollouts["block"], {"index": 1, "cap_core_h": 160.0, "spend_core_h": 0.0,
                                             "round_reservations_core_h": 16.980114 + 4 + 1.5})
        spec = rollouts["lane_spec"]
        self.assertEqual(len(spec["jobs"]), 65)
        self.assertEqual(spec["spare"], "c-064")
        self.assertEqual(spec["stop_censored_at"], 328)
        self.assertEqual({j["timeout"] for j in spec["jobs"]}, {600})
        self.assertEqual(spec["jobs"][0]["expect"], {"parent_sha256": R12, "round": 13, "search_identity": "none"})
        self.assertIn(f"stage2:{initial_state(self.plan)['arm']['policy_path']},sha={R12},sample=on",
                      spec["jobs"][0]["args"])
        self.assertEqual(Path(rollouts["spec_file"]).name, "pg-long-pl-r13.json")
        self.assertEqual([c[2] for c in rollouts["commands"]], ["admit-lane", "lane", "close-lane"])
        self.assertEqual(rollouts["commands"][0][-4:], ["--reservation", "16.980114", "--stop-censored-at", "328"])
        batch_ = steps[1]["commands"][0]
        self.assertEqual(batch_[2:11], ["admit-batch", "--scope", "production", "--round", "13", "--parent-sha", R12,
                                        "--scheduled", "0:16384"])
        self.assertEqual(batch_[11:13], ["--search-identity", "none"])
        self.assertEqual(len(batch_[batch_.index("--jobs") + 1:batch_.index("--g-run")]), 64)
        update = steps[2]["lane_spec"]["jobs"][0]
        self.assertEqual(update["timeout"], 1200)
        self.assertEqual(update["expect"], {"parent_sha256": R12, "batch_seq": 2, "config_sha256": "d" * 64,
                                            "round": 13, "search_identity": "none"})
        self.assertEqual(steps[2]["lane"]["reservation_core_h"], 4.0)
        self.assertEqual(steps[3]["commands"][0][2:], ["admit-policy", "--job", "pl-u13.update.a1", "--batch-seq",
                                                       "2", "--config-sha", "d" * 64, "--scope", "production",
                                                       "--g-run", G_RUN])
        self.assertEqual(steps[4]["lane"]["reservation_core_h"], 1.5)
        self.assertEqual(len(steps[4]["lane_spec"]["jobs"]), 32)
        acceptance = steps[6]["commands"][0]
        self.assertEqual(acceptance[2:-2], [
            "stage2-round", "--candidate-arm", "4", "--candidate-sha", f"{13:064x}", "--candidate-round", "13",
            "--previous-arm", "29", "--previous-sha", R12, "--round0-arm", "1", "--round0-sha", PSHA])
        self.assertEqual(Path(acceptance[-1]).name, "pl-r13-acceptance.json")
        state = self.state()
        self.assertEqual(state["arm"], {"policy_path": str(REPO / "artifacts/policy-13"), "policy_sha": f"{13:064x}",
                                        "policy_round": 13, "sel_arm_seq": 4})
        self.assertEqual(state["next_round"], 14)
        self.assertTrue(state["rounds"]["13"]["accepted"])
        self.assertEqual((state["block"]["b0_lane"], state["block"]["b0_parent_sha256"]), ("pl-r13", R12))

    def test_the_next_round_trains_from_the_accepted_policy_and_its_limits(self):
        self.play(13)
        out = self.step(14)
        self.assertEqual(out["limits"]["lane"], "pl-r13")
        self.assertEqual(out["lane_spec"]["jobs"][0]["expect"]["parent_sha256"], f"{13:064x}")
        # pl-r13 charged 64 x 600 CPU-s for 16,384 runs at 85 s per chunk
        self.assertEqual(out["lane"]["reservation_core_h"], rss.ceil_core_h(max(
            1.5 * 64 * 600 / 3600, 63 * 256 * (64 * 600 / 16384) / 3600 + 4)))
        self.assertAlmostEqual(out["block"]["spend_core_h"], (64 * 600 + 100 + 32 * 100) / 3600)

    def test_a_rejected_round_keeps_the_arm(self):
        self.play(13, accept=5)
        state = self.state()
        self.assertEqual(state["arm"], initial_state(self.plan)["arm"])
        self.assertEqual(state["next_round"], 14)
        self.assertFalse(state["rounds"]["13"]["accepted"])
        self.assertEqual(self.step(14)["lane_spec"]["jobs"][0]["expect"]["parent_sha256"], R12)

    def test_other_acceptance_exits_hold(self):
        steps = self.play(13, accept=None)
        for code in (6, 2):
            with self.subTest(code=code):
                pl.save_state(self.state_dir, initial_state(self.plan))
                self.assertEqual(self.call("accept", "--round", "13", "--exit", str(code))[0], pl.EXIT_OK)
                state = self.state()
                self.assertIn("exited", state["held"])
                self.assertEqual((state["arm"], state["next_round"]), (initial_state(self.plan)["arm"], 13))
                self.assertEqual(self.call("round", "--round", "13")[0], pl.EXIT_ERROR)
        # A document that does not confirm the exit changes nothing.
        pl.save_state(self.state_dir, initial_state(self.plan))
        write_acceptance(steps[-1]["commands"][0], 5)
        self.assertEqual(self.call("accept", "--round", "13", "--exit", "0")[0], pl.EXIT_ERROR)
        self.assertEqual(self.state(), initial_state(self.plan))

    def test_refusals(self):
        self.assertEqual(self.call("round", "--round", "14")[0], pl.EXIT_ERROR)  # not the next round
        self.assertEqual(self.call("round", "--round", "13", "--eval-only")[0], pl.EXIT_ERROR)
        self.assertEqual(self.call("accept", "--round", "13", "--exit", "0")[0], pl.EXIT_ERROR)  # nothing admitted
        self.facts._halt = "lane b-r10: second failure (b-r10.c-013.a1)"
        code, _, err = self.call("round", "--round", "13")
        self.assertEqual(code, pl.EXIT_ERROR)
        self.assertIn("HALT", err)
        self.assertFalse((self.state_dir / "state/specs/pg-long-pl-r13.json").exists())

    def to_eval_round(self) -> None:
        """Round 13 played and accepted; rounds 14-20 skipped to the evaluation round (pl-r20 as played)."""
        self.play(13)
        state = self.state()
        state["next_round"] = 21
        pl.save_state(self.state_dir, state)
        self.facts._lanes["pl-r20"] = ledger_lane(64 * 600.0)
        self.facts._records["pl-r20"] = self.facts._records["a2-r12"]

    def test_rollout_cost_over_five_cpu_s_per_run_holds_before_admission(self):
        """Checked on the just-closed rollout lane, B8 included, before its admit-batch (decision §5)."""
        self.to_eval_round()
        out = self.step(21, "--eval-only")
        self.facts.run_lane(out["lane_spec"], out["lane"]["reservation_core_h"], cpu=5.0 * 256)
        self.assertEqual(self.step(21, "--eval-only")["step"], "admit-batch")  # exactly 5: admitted
        self.facts.run_lane(out["lane_spec"], out["lane"]["reservation_core_h"], cpu=6.0 * 256)
        code, out, err = self.call("round", "--round", "21", "--eval-only")
        self.assertEqual((code, out), (pl.EXIT_STOP, None))
        self.assertIn("6.000 CPU-s per completed run", err)
        self.assertIn("CPU-s per completed run", self.state()["held"])
        self.assertEqual(self.call("round", "--round", "21", "--eval-only")[0], pl.EXIT_ERROR)  # held

    def spare_played(self, *, timed_out: bool) -> None:
        """Round 13's rollouts closed with chunk 7 failed and replaced by the spare."""
        job_root = self.job_root
        out = self.step(13)
        self.facts.run_lane(out["lane_spec"], out["lane"]["reservation_core_h"])
        records = self.facts._records["pl-r13"]
        records[7] = record("c-007", wall=600.0, cpu=4800.0, status="failed", lane="pl-r13", job_root=job_root,
                            timed_out=timed_out)
        records.append(record("c-064", wall=85.0, cpu=600.0, lane="pl-r13"))

    def test_a_spare_replaced_timeout_is_admitted(self):
        self.spare_played(timed_out=True)
        command = self.step(13)["commands"][0]
        self.assertEqual(command[2], "admit-batch")
        self.assertEqual(command[command.index("--replaces") + 1], "pl-r13.c-007.a1=pl-r13.c-064.a1")

    def test_a_spare_replaced_fault_holds(self):
        self.spare_played(timed_out=False)
        code, out, err = self.call("round", "--round", "13")
        self.assertEqual((code, out), (pl.EXIT_STOP, None))
        self.assertIn("pl-r13.c-007.a1 failed without a runner timeout", self.state()["held"])
        self.assertEqual(self.facts.entries[1:], [])  # nothing admitted

    def fail_r13(self, *, timed_out=(True, True), records: bool = True) -> dict:
        """Round 13's rollout lane failed twice (chunks 7 and 20; the ledger HALT names chunk 20): open, with the
        failed jobs' records and manifests (``timed_out`` each) unless ``records`` is False."""
        out = self.step(13)
        self.facts._lanes["pl-r13"] = ledger_lane(3000.0, "open", out["lane"]["reservation_core_h"])
        self.facts._records["pl-r13"] = [
            record(f"c-{i:03d}", wall=85.0, cpu=600.0, lane="pl-r13") for i in range(3)] + ([
                record("c-007", wall=600.0, cpu=4800.0, status="failed", lane="pl-r13", job_root=self.job_root,
                       timed_out=timed_out[0]),
                record("c-020", wall=600.0, cpu=4800.0, status="failed", lane="pl-r13", job_root=self.job_root,
                       timed_out=timed_out[1])] if records else [])
        self.facts._halt = "lane pl-r13: second failure (pl-r13.c-020.a1)"
        return out

    def assert_replay_held(self, why: str) -> None:
        code, out, err = self.call("round", "--round", "13", "--replay")
        self.assertEqual((code, out), (pl.EXIT_STOP, None), err)
        state = self.state()
        self.assertIn(why, state["held"])
        self.assertEqual(state["replays"], [])
        self.assertFalse((self.state_dir / "state/specs/pg-long-pl-r13-2.json").exists())

    def test_replay_holds_on_a_fault(self):
        self.fail_r13(timed_out=(True, False))
        self.assert_replay_held("job pl-r13.c-020.a1 failed without a runner timeout")

    def test_replay_holds_without_the_named_jobs_record(self):
        self.fail_r13(records=False)
        self.assert_replay_held("job pl-r13.c-020.a1 of lane pl-r13 has no usable job record")

    def test_replay_holds_when_a_booked_job_has_no_record(self):
        self.fail_r13()
        self.facts._booked["pl-r13"] = [*self.facts.booked("pl-r13"), "pl-r13.c-021.a1"]
        self.assert_replay_held("job pl-r13.c-021.a1 of lane pl-r13 has no usable job record")

    def test_replay_holds_on_a_damaged_manifest(self):
        self.fail_r13()
        manifest = self.job_root / "pl-r13.c-020.a1" / "manifest-final.json"
        manifest.unlink()
        os.mkfifo(manifest)  # read nonblocking as a regular file only: a hold, never a hang
        self.assert_replay_held("job pl-r13.c-020.a1 failed without a runner timeout")

    def test_an_exhaustion_replay_may_cite_an_unbooked_job(self):
        self.fail_r13()
        self.facts._halt = ("lane pl-r13 is at its reservation: job pl-r13.c-040.a1 (bound 7200 CPU-s) no longer "
                            "fits after the lane's spend")
        self.assertEqual(self.step(13, "--replay")["lane"]["name"], "pl-r13-2")

    def test_block_cap(self):
        state = initial_state(self.plan)
        # 140 core-h already spent in block 1 (closed lanes of rounds 13-19): round 20's lanes do not fit 160.
        for k in range(13, 20):
            self.facts._lanes[f"pl-r{k}"] = ledger_lane(20 * 3600.0)
            self.facts._records[f"pl-r{k}"] = self.facts._records["a2-r12"]
        state["next_round"] = 20
        pl.save_state(self.state_dir, state)
        code, _, err = self.call("round", "--round", "20")
        self.assertEqual(code, pl.EXIT_ERROR)
        self.assertIn("block cap", err)
        self.assertFalse((self.state_dir / "state/specs/pg-long-pl-r20.json").exists())
        # Lanes outside the block (A2's, another block's) do not count; an open lane counts its reservation.
        for k in range(13, 20):
            self.facts._lanes[f"pl-r{k}"] = ledger_lane(17 * 3600.0)
        self.facts._lanes["pl-u19"] = ledger_lane(0.0, "open", 3.0)
        self.facts._lanes["a2-u12"] = ledger_lane(900 * 3600.0)
        out = self.step(20)
        self.assertEqual(out["block"]["spend_core_h"], 7 * 17 + 3)
        state["block"].update(cap_core_h=7 * 17 + 3 + out["block"]["round_reservations_core_h"] - 0.01)
        pl.save_state(self.state_dir, state)
        self.assertEqual(self.call("round", "--round", "20")[0], pl.EXIT_ERROR)

    def test_replayed_b0_through_the_gate_and_the_next_block(self):
        self.fail_r13()
        replay = self.step(13, "--replay")
        self.facts._halt = None
        self.facts._lanes["pl-r13"]["status"] = "closed"
        self.facts.run_lane(replay["lane_spec"], replay["lane"]["reservation_core_h"])
        self.play(13)  # from admit-batch on, in pl-r13-2
        state = self.state()
        r13 = f"{13:064x}"
        self.assertEqual((state["block"]["b0_lane"], state["block"]["b0_parent_sha256"]), ("pl-r13-2", R12))
        state["next_round"] = 21
        pl.save_state(self.state_dir, state)
        self.facts._lanes["pl-r20"] = ledger_lane(64 * 600.0)
        self.facts._records["pl-r20"] = self.facts._records["a2-r12"]
        self.assertEqual(self.call("round", "--round", "21")[0], pl.EXIT_ERROR)  # the eval round needs --eval-only
        steps = []
        while True:
            out = self.step(21, "--eval-only")
            steps.append(out)
            if out["step"] == "rollouts":
                self.facts.run_lane(out["lane_spec"], out["lane"]["reservation_core_h"])
                self.assertEqual(out["block"]["round_reservations_core_h"], out["lane"]["reservation_core_h"])
            elif out["step"] == "admit-batch":
                command = out["commands"][0]
                self.facts.admit("batch", jobs=command[command.index("--jobs") + 1:command.index("--g-run")],
                                 round=21, parent_sha256=r13, search_identity=None)
            else:
                break
        self.assertEqual([s["step"] for s in steps], ["rollouts", "admit-batch", None])
        gate = steps[-1]["next"]
        self.assertEqual(gate[2:7], ["gate", "--b0-lane", "pl-r13-2", "--b8-lane", "pl-r21"])
        # The emitted gate reads the replayed B0 (round 13 of R12) and B8 (round 21 of the accepted r13 policy).
        reports = {"pl-r13-2": dict(B0_FULL, round_index=13, parent=R12),
                   "pl-r21": dict(B8_FULL, round_index=21, parent=r13)}
        with patch.object(pl, "load_batch", lambda facts, lane: batch(lane=lane, **reports[lane])):
            self.assertEqual(self.call(*gate[2:-2])[0], pl.EXIT_OK)
            self.assertEqual(self.call("gate", "--b0-lane", "pl-r13", "--b8-lane", "pl-r21")[0], pl.EXIT_ERROR)
            self.assertEqual(self.call("next-block", "--cap", "120")[0], pl.EXIT_ERROR)  # only the approved 110
            reports["pl-r21"] = dict(reports["pl-r21"], round_index=22)
            self.assertEqual(self.call("next-block", "--cap", "110")[0], pl.EXIT_ERROR)  # not round 21
            reports["pl-r21"] = dict(reports["pl-r21"], round_index=21, act3=150)
            self.assertEqual(self.call("next-block", "--cap", "110")[0], pl.EXIT_FAIL)
            self.assertIn("FAIL", self.state()["held"])
            held = self.state()
            pl.save_state(self.state_dir, {**held, "held": None, "gates": []})
            reports["pl-r21"] = dict(reports["pl-r21"], act3=160)
            self.assertEqual(self.call("next-block", "--cap", "110")[0], pl.EXIT_OK)
        state = self.state()
        # B8 -> B0: block 2 starts at round 21 with pl-r21, pinned to the policy that played it.
        self.assertEqual(state["block"], {"index": 2, "first_round": 21, "cap_core_h": 110.0, "b0_lane": "pl-r21",
                                          "b0_parent_sha256": r13})
        self.assertEqual(pl.gate_lanes(state), ("pl-r21", "pl-r29"))
        self.assertEqual(state["next_round"], 21)
        # Round 21 of block 2 trains on the B8 batch: its first step is the update, and pl-r21 is block 1's spend.
        out = self.step(21)
        self.assertEqual(out["step"], "update")
        self.assertEqual(out["block"]["spend_core_h"], 0.0)

    def test_replay_a_failed_lane_once_per_block(self):
        out = self.fail_r13()
        self.facts._halt = None
        code, _, err = self.call("round", "--round", "13", "--replay")
        self.assertEqual(code, pl.EXIT_STOP, err)  # no HALT naming the lane's failure: stop for the user
        self.facts._halt = "lane pl-r13: lane pl-r13: C11 says 330 censored runs reach the STOP at 328 (C11)"
        self.assertEqual(self.call("round", "--round", "13", "--replay")[0], pl.EXIT_STOP)
        self.facts._halt = "lane pl-r13: second failure (pl-r13.c-020.a1)"
        replay = self.step(13, "--replay")
        self.assertEqual(replay["step"], "rollouts")
        self.assertEqual(replay["lane"]["name"], "pl-r13-2")
        self.assertEqual([c[2] for c in replay["commands"]], ["close-lane", "clear-halt", "admit-lane", "lane",
                                                               "close-lane"])
        self.assertEqual(replay["commands"][0][-1], "pl-r13")
        self.assertIn("pl-r13-2", replay["commands"][1][-1])
        self.assertEqual(replay["lane_spec"]["jobs"][0]["args"], out["lane_spec"]["jobs"][0]["args"])
        self.assertEqual(self.state()["replays"], ["pl-r13"])
        self.assertEqual(self.step(13, "--replay")["commands"], replay["commands"])  # printed again, unchanged
        self.facts._halt = None
        self.facts._lanes["pl-r13"]["status"] = "closed"
        self.facts.run_lane(replay["lane_spec"], replay["lane"]["reservation_core_h"])
        self.assertEqual(self.step(13)["step"], "admit-batch")
        self.assertIn("pl-r13-2.c-000.a1", self.step(13)["commands"][0])
        # The block's second failed lane stops for the user.
        self.facts.admit("batch", jobs=[r["job_id"] for r in self.facts.records("pl-r13-2")], round=13,
                         parent_sha256=R12, search_identity=None)
        self.facts._lanes["pl-u13"] = ledger_lane(10.0, "open", 4.0)
        self.facts._halt = "lane pl-u13: job pl-u13.update.a1 failed (timeout)"
        code, _, err = self.call("round", "--round", "13", "--replay")
        self.assertEqual(code, pl.EXIT_STOP)
        self.assertIn("second failed lane", err)


class RenderedCommandTests(_Driver):
    """Every command a round prints parses with its script's real parser; every lane job parses with the runner's
    and its entry's parser (the M1 pattern, ``test_run_search_steps.RenderedCommandTests``)."""

    PARSERS = {"cpu_budget.py": cb._build_parser, "native_registry.py": nr.build_parser,
               "run_gates.py": run_gates.build_parser, "pg_long.py": pl.build_parser}

    def test_commands_and_jobs_parse(self):
        self.enterContext(patch.object(rss.Plan, "gates", property(lambda plan: self.state_dir / "gates")))
        steps = self.play(13)
        state = self.state()
        state["next_round"] = 21
        pl.save_state(self.state_dir, state)
        self.facts._records["pl-r20"] = self.facts._records["a2-r12"]
        self.facts._lanes["pl-r20"] = ledger_lane(64 * 600.0)
        steps.append(self.step(21, "--eval-only"))
        out = self.step(13 + 8, "--eval-only")  # unchanged until the lane runs
        commands = [c for s in steps for c in s.get("commands", [])] + [out["commands"][0]]
        commands += [pl.self_command("accept", "--round", 13, "--exit", 0), pl.self_command("status"),
                     pl.self_command("init", "--g-run", pl.G_RUN, "--block-cap", 160),
                     pl.self_command("next-block", "--cap", 110),
                     pl.self_command("gate", "--b0-lane", "pl-r13", "--b8-lane", "pl-r21", "--out", "/x.json")]
        verbs = set()
        for command in commands:
            self.assertEqual(command[0], "python3.12")
            script = Path(command[1])
            self.assertTrue(script.is_absolute() and script.is_file(), script)
            args = self.PARSERS[script.name]().parse_args(command[2:])
            self.assertEqual(args.command, command[2])
            verbs.add((script.name, command[2]))
        self.assertEqual(verbs, {("cpu_budget.py", v) for v in ("admit-lane", "lane", "close-lane")}
                         | {("native_registry.py", v) for v in ("admit-batch", "admit-policy", "admit-arm")}
                         | {("run_gates.py", "stage2-round")}
                         | {("pg_long.py", v) for v in ("accept", "status", "init", "next-block", "gate")})
        header = {"root": str(REPO), "profile": str(REPO / "configs/neural/gym-1.2.9/runtime.json"),
                  "authority": "rendered command test"}
        kinds = set()
        for step in steps:
            spec = step.get("lane_spec")
            if spec is None:
                continue
            for job in (spec["jobs"][0], spec["jobs"][-1]):
                with self.subTest(lane=spec["lane"], label=job["label"]):
                    prepared = cb.Prepared(cb.JobSpec.from_json(job, spec["lane"]), header)
                    runner = rc.build_parser().parse_args(prepared.runner_argv[2:])
                    job_dir = rc._output_path(REPO, Path(runner.output))
                    entry_args = runner.entry_args[1:] if runner.entry_args[:1] == ["--"] else runner.entry_args
                    kinds.add(job["kind"])
                    if job["kind"] == "pg-update":
                        parser = pg_entry.build_parser()
                        args = parser.parse_args(entry_args)
                        pg_entry.check_route(parser, args, "gym-1.2.9", None)
                        self.assertEqual(args.output, job_dir / "policy")
                        self.assertEqual(args.config, REPO / rss.CONFIGS["a2"])
                        self.assertEqual((args.round, args.batch_scope, args.search_identity), (13, None, "none"))
                        for flag in nr.PG_INPUT_FLAGS:
                            self.assertEqual(len(cb._flag_values(entry_args, (flag,))), 1, flag)
                    else:
                        args = full.build_parser().parse_args(entry_args)
                        self.assertEqual((REPO / args.output).resolve(), job_dir / "run")
                        self.assertEqual(args.noncombat_player.sample, job["kind"] == "rollout-chunk")
                        self.assertIsNone(args.search_player)
        self.assertEqual(kinds, {"rollout-chunk", "pg-update", "selection-chunk"})

    def test_scripts_start_in_a_clean_shell(self):
        with tempfile.TemporaryDirectory() as elsewhere:
            env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
            for verb in ("init", "round", "accept", "gate", "next-block", "status"):
                with self.subTest(verb=verb):
                    shell = f"cd {shlex.quote(elsewhere)} && {shlex.join(pl.self_command(verb))} --help"
                    done = subprocess.run(["bash", "-c", shell], env=env, capture_output=True, text=True, timeout=120)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertIn("usage:", done.stdout)

    def test_status(self):
        code, out, err = self.call("status")
        self.assertEqual(code, pl.EXIT_OK, err)
        self.assertEqual(out["next"], "round --round 13")
        self.assertEqual(out["block"]["spend_core_h"], 0.0)
        self.assertEqual(out["state"]["arm"]["policy_sha"], R12)


# -- init -------------------------------------------------------------------------------------------------------------

class InitTests(registry_tests._Registry):
    """``init`` against a temporary git checkout as ``$G`` (the ledger's root) and a temporary registry."""

    def git(self, *args) -> str:
        return subprocess.run(["git", "-C", str(self.root), *args], check=True, capture_output=True,
                              text=True).stdout.strip()

    def setUp(self):
        super().setUp()
        self.git("init", "-q")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "g-run")
        (self.root / ".gitignore").write_text("*\n")
        self.git("add", "-f", ".gitignore")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "ignore")
        self.head = self.git("rev-parse", "HEAD")
        self.enterContext(patch.object(pl, "G_RUN", self.head))  # the approved revision, for this checkout
        self.state.mkdir()
        with cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=700.0) as ledger:
            ledger.init(profile=self.header["profile"], root=str(self.root), authority="test")
        policy = self.root / "artifacts/development/neural-combat/run-decisions/gym-1.2.9/run-search/a2-u12" \
            / "a2-u12.update.a1/policy"
        (self.state / "state").mkdir(parents=True, exist_ok=True)
        (self.state / "state/a2.json").write_text(json.dumps({
            "accepted_in_stage": True, "policy_path": str(policy), "policy_round": 12, "policy_sha": R12,
            "sel_arm_seq": 3}))
        fake = {"digests": {"x": "1" * 64}, "job_record_sha256s": {"x": "2" * 64}}

        def arm(lane: str, sha: str, round_: int) -> dict:
            jid = f"{lane}.c-000.a1"
            return {"kind": "arm", "scope": "production", "panel": "selection-256", "policy_sha256": sha,
                    "policy_round": round_, "search_identity": None, "jobs": [jid],
                    "digests": {jid: fake["digests"]}, "job_record_sha256s": {jid: "2" * 64}}

        nr._append_entry(registry_tests.NEW, arm("r0-sel", PSHA, 8))
        nr._append_entry(registry_tests.NEW, {
            "kind": "run-policy", "scope": "production", "job": "a2-u12.update.a1",
            "path": str(policy.relative_to(self.root)), "digests": {"summary.json": R12}, "job_record_sha256": "3" * 64,
            "parent_sha256": "4" * 64, "depth": 4, "round": 12, "reward": "floors+wins-v1", "inputs": {}})
        nr._append_entry(registry_tests.NEW, arm("a2-s12", R12, 12))

    def init(self, g_run: str | None = None, cap: str = "160") -> int:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return pl.main(["init", "--g-run", g_run or self.head, "--block-cap", cap])

    def test_init_writes_the_state_once(self):
        self.assertEqual(self.init(), pl.EXIT_OK)
        state = pl.load_state(self.state)
        self.assertEqual(state["arm"], {"policy_path": str(self.root / "artifacts/development/neural-combat/"
                                                           "run-decisions/gym-1.2.9/run-search/a2-u12/"
                                                           "a2-u12.update.a1/policy"),
                                        "policy_sha": R12, "policy_round": 12, "sel_arm_seq": 3})
        self.assertEqual((state["r0_arm_seq"], state["next_round"], state["g_run"]), (1, 13, self.head))
        self.assertEqual(state["block"], {"index": 1, "first_round": 13, "cap_core_h": 160.0, "b0_lane": None,
                                          "b0_parent_sha256": None})
        before = (self.state / "state/pg-long.json").read_bytes()
        self.assertEqual(self.init(), pl.EXIT_ERROR)  # never restarted
        self.assertEqual((self.state / "state/pg-long.json").read_bytes(), before)

    def test_init_refuses_a_dirty_or_other_checkout(self):
        self.assertEqual(self.init("e" * 40), pl.EXIT_ERROR)  # not the approved G_RUN
        self.assertEqual(self.init(cap="170"), pl.EXIT_ERROR)  # not the approved 160
        with patch.object(pl, "G_RUN", "e" * 40):
            self.assertEqual(self.init("e" * 40), pl.EXIT_ERROR)  # approved, but not $G's head
        (self.root / ".gitignore").write_text("")
        self.assertEqual(self.init(), pl.EXIT_ERROR)  # a modified tracked file
        self.assertFalse((self.state / "state/pg-long.json").exists())

    def test_init_refuses_another_start(self):
        a2 = json.loads((self.state / "state/a2.json").read_text())
        (self.state / "state/a2.json").write_text(json.dumps({**a2, "sel_arm_seq": 2}))
        self.assertEqual(self.init(), pl.EXIT_ERROR)  # the registry's a2-s12 arm is seq 3
        self.assertFalse((self.state / "state/pg-long.json").exists())


class ConstantsTests(unittest.TestCase):
    def test_pinned_values(self):
        self.assertEqual(pl.STOP_CENSORED, math.ceil(0.02 * 16384))
        self.assertEqual((pl.UPDATE_RESERVATION, pl.SELECTION_RESERVATION), (4.0, 1.5))
        self.assertEqual(rss.PG_A, (8, 1200))
        self.assertEqual(rss.S1_EVAL, (8, 120))
        self.assertEqual(pl.CONFIG, "a2")


if __name__ == "__main__":
    unittest.main()
