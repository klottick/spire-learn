"""RUN-SEARCH M1 Task 10: the arm configs, the controller step generator (``run_search_steps.py``), the B funding
formulas, the lane reservations' last launch, the rendered production commands against their real parsers, the P11
replay, and the controller rehearsal (the emitted A-FAIL -> B and A-pass sequences run against the fake runner with
real admissions into a temporary registry under a 1 core-h synthetic cap).

Every test works in temporary roots: the rehearsal's supervisor state is a temporary directory reached through
``native_registry._TEST_STATE_DIR``, its registry lives under a temporary ``epoch_import._TEST_ROOT``, and
``run_search_steps._TEST_SIZING``/``_TEST_IO`` are its private overrides. Nothing reads or writes the real host
state, registry or gated checkout. Stdlib only: nothing here imports torch.
"""

from __future__ import annotations

import contextlib
import copy
import fcntl
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.neural import boss_rows_check
from scripts.neural import cpu_budget as cb
from scripts.neural import full_run_entry as full
from scripts.neural import native_registry as nr
from scripts.neural import run_gates
from scripts.neural import run_policy_pg_entry as pg_entry
from scripts.neural import run_search_steps as rss
from scripts.neural import runtime_container as rc
from scripts.neural.run_policy_train_entry import _check_output
from spire_learn.neural import epoch_import as ei
from spire_learn.neural import rollout_batch as rb
from spire_learn.neural.run_policy_pg import load_pg_config
from tests.unit import test_cpu_budget_supervisor as supervisor_tests
from tests.unit import test_native_registry as registry_tests

REPO = Path(__file__).resolve().parents[2]
A = REPO / "artifacts/development/neural-combat"
PSHA = rss.PSHA
S2_CONFIG = REPO / "configs/neural/run-decisions/run-policy-ironclad-s2-pg.toml"
G_RUN = "a" * 40  # the fake runner's learner head


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# -- configs ----------------------------------------------------------------------------------------------------------

class ConfigTests(unittest.TestCase):
    def test_run_search_configs(self):
        """Every key except ``reward`` and ``rollout_runs`` is the stage-2 config's; those two follow the plan's
        table; each loads with the PG config loader."""
        stage2 = tomllib.loads(S2_CONFIG.read_text())
        table = {"a1": ("floors", 16384), "a2": ("floors+wins-v1", 16384), "b-floors": ("floors", 8192),
                 "b-wins": ("floors+wins-v1", 8192), "smoke": ("floors+wins-v1", 0)}
        self.assertEqual(set(rss.CONFIGS), set(table))
        for name, (reward, runs) in table.items():
            with self.subTest(name):
                path = REPO / rss.CONFIGS[name]
                self.assertEqual(path.name, f"run-search-{name}.toml")
                config = tomllib.loads(path.read_text())
                self.assertEqual({k: v for k, v in config.items() if k not in ("reward", "rollout_runs")},
                                 {k: v for k, v in stage2.items() if k not in ("reward", "rollout_runs")})
                self.assertEqual((config["reward"], config["rollout_runs"]), (reward, runs))
                loaded = load_pg_config(path)
                self.assertEqual((loaded.reward, loaded.rollout_runs), (reward, runs))
        self.assertNotIn("reward", stage2)  # the stage-2 config trains floors by default (Task 8)


# -- the step generator, driven with fake host evidence ------------------------------------------------------------

PLAN = rss.Plan(root=REPO, state_dir=Path("/state"), g_run="c" * 40)


class FakeFacts:
    """Host evidence for the pure program: the lanes that ran (as their specs), synthetic registry seqs and SHAs, and
    scenario measurements."""

    def __init__(self, plan: rss.Plan = PLAN, *, c_a=2.2, c_b=60.0, w_b=2100.0, spent=152.0, cap=700.0,
                 c_meas=None, means=None, failures=(), smoke_spend=1.0):
        self.plan = plan
        self.c_a, self.c_b, self.w_b = c_a, c_b, w_b
        self.spent, self.cap, self.raised = spent, cap, False
        self.c_meas = dict(c_meas or {})
        self.means = dict(means or {})
        self.failures = set(failures)  # (lane, label) of failed rollout chunks: their spare plays
        self.smoke_spend = smoke_spend  # smoke-a's reconciled core-h (rollout and update) when it closes
        self.ran: dict[str, list[dict]] = {}
        self.seqs: dict = {}
        self.ledger_calls = 0

    def lane_ran(self, spec: dict) -> None:
        self.ran.setdefault(spec["lane"], []).append(spec)

    def _seq(self, key) -> int:
        return self.seqs.setdefault(key, len(self.seqs) + 1)

    def _jobs(self, lane: str) -> list[dict]:
        out = []
        for spec in self.ran.get(lane, []):
            failed = any((lane, job["label"]) in self.failures for job in spec["jobs"])
            out += [job for job in spec["jobs"] if job["label"] != spec.get("spare") or failed]
        return out

    def records(self, lane: str) -> list[dict]:
        return [{"job_id": cb.job_id(lane, job["label"]), "label": job["label"], "attempt": 1,
                 "end": {"status": "failed" if (lane, job["label"]) in self.failures else "success"}}
                for job in sorted(self._jobs(lane), key=lambda job: job["label"])]

    def batch_seq(self, lane: str) -> int:
        return self._seq(("batch", lane))

    def policy(self, jid: str) -> rss.Policy:
        lane = rss.lane_of(jid)
        job = next(job for job in self._jobs(lane) if job["label"] == jid.split(".")[1])
        return rss.Policy(self._seq(("policy", jid)), self.plan.policy_dir(lane, jid), sha(jid.encode()),
                          job["expect"]["round"])

    def arm(self, lane: str) -> rss.Arm:
        job = self._jobs(lane)[0]
        return rss.Arm(self._seq(("arm", lane)), job["expect"]["parent_sha256"], 0)

    def identity_digest(self) -> str:
        return "e" * 64

    def config_sha(self, name: str) -> str:
        return sha(name.encode())

    def chunk(self, jid: str) -> dict:
        c, wall = (self.c_a, 60.0) if jid.startswith("smoke-a.") else (self.c_b, self.w_b)
        return {"job": jid, "status": "success", "charged_cpu_s": c * 256, "runs": 256, "censored": 0,
                "wall_s": wall}

    def lane_cost(self, lane: str) -> tuple[float, int]:
        k = int(lane.split("-r")[1])
        c = self.c_meas.get(k, self.c_b)
        return c * 8192, 8192

    def closed_lane_spend(self, lane: str) -> float:
        assert lane == "smoke-a", lane
        return self.smoke_spend

    def ledger(self) -> dict:
        self.ledger_calls += 1
        spent = self.spent.get(self.ledger_calls, 152.0) if isinstance(self.spent, dict) else self.spent
        return {"spent_core_h": spent, "cap_core_h": self.cap, "raised": self.raised}

    def gate_document(self, receipt: dict, code: int) -> dict:
        """The document ``run_gates.py`` would write for this receipt and exit (means from ``self.means`` by the
        output's stem)."""
        return gate_document(receipt, code, self.means.get(Path(receipt["path"]).stem, (20.0, 20.0)))


def gate_document(receipt: dict, code: int, means=(20.0, 20.0)) -> dict:
    """The fields ``run_gates.py`` writes that the receipt check reads, as the producer writes them for the command
    (its pins verbatim, its alpha, the admitted arms' panel)."""
    verdict = rss.GATE_VERDICTS[code]
    arms = {name: arm for name, arm in receipt["arms"].items() if arm is not None}
    admitted = {name: {"seq": seq, "policy_sha256": sha, "panel": receipt["panel"]}
                for name, (seq, sha) in arms.items()}
    if receipt["kind"] == "stage2-round":
        pair = {"gate": "S2-ROUND", "alpha": run_gates.R3_ALPHA}
        pairs = {"previous": {**pair, "verdict": verdict}, "round0": {**pair, "verdict": "STOP" if verdict == "STOP"
                                                                     else "PASS"}}
        return {"accepted": verdict == "PASS", "pairs": pairs, "admitted": admitted,
                "candidate_round": receipt["round"]}
    return {"gate": receipt["gate"], "pins": dict(receipt["pins"]), "alpha": receipt["alpha"], "verdict": verdict,
            "paired": "b" in arms,
            "arms": {name: {"runs": 256, "mean_floors": mean} for name, mean in zip(("a", "b"), means) if name in arms},
            "provenance": {"admitted": admitted}}


@dataclass
class Entry:
    item: object
    value: object  # the Outcome sent, or the decision's value
    arms: dict  # the arm tuples after the step


def drive(facts: FakeFacts, exits: dict | None = None, plan: rss.Plan = PLAN, *,
          damaged=(), rulings: dict | None = None) -> tuple[list[Entry], rss.End]:
    """Run the program to its end: every step exits 0 unless ``exits`` names it (``code`` or ``(code, command)``). A
    gate step's receipt is checked (``rss.check_receipt``) on the document ``run_gates.py`` would write, or on no
    document for the steps in ``damaged``. A ``Held`` hold whose step ``rulings`` names is lifted by that ruling (its
    reason, or the whole ruling object), once."""
    exits = exits or {}
    rulings = dict(rulings or {})
    ctx = rss.Ctx()
    gen = rss.M1(plan, facts, ctx).run()
    item = next(gen)
    trace = []
    for _ in range(20000):
        if isinstance(item, rss.Held) and item.step in rulings:
            ruling = rulings.pop(item.step)
            value = ruling if isinstance(ruling, dict) else {"reason": ruling}
            following = gen.send(value)
            trace.append(Entry(item, value, copy.deepcopy(ctx.arms)))
            item = following
            continue
        if isinstance(item, rss.End):
            return trace, item
        if isinstance(item, rss.Decision):
            value = item.evaluate()
        else:
            code = exits.get(item.id, 0)
            code, command = code if isinstance(code, tuple) else (code, None)
            if code == 0:
                if item.spec is not None:
                    facts.lane_ran(item.spec)
                if any("set-cap" in command_ for command_ in item.commands):
                    facts.cap, facts.raised = plan.raised_cap, True
            evidence = None
            if item.receipt is not None and command is None and code in rss.GATE_VERDICTS:
                document = None if item.id in damaged else json.dumps(facts.gate_document(item.receipt, code)).encode()
                evidence = rss.check_receipt(item.receipt, document, code)
            value = rss.Outcome(code, command, evidence)
        following = gen.send(value)
        trace.append(Entry(item, value, copy.deepcopy(ctx.arms)))
        item = following
    raise AssertionError("the program did not end")


def ids(trace) -> list[str]:
    return [entry.item.id for entry in trace if not isinstance(entry.item, rss.End)]


def round_ids(task: int, arm: str, k: int, *, rollouts: bool) -> list[str]:
    prefix = f"t{task}.{arm}.r{k}"
    return ([f"{prefix}.rollouts", f"{prefix}.admit-batch"] if rollouts else []) + [
        f"{prefix}.{name}" for name in ("update", "admit-policy", "selection", "admit-arm", "acceptance")]


TASK11 = ["t11.checks", "t11.r0-sel", "t11.r0-sel.admit-arm", "t11.base-search", "t11.search-identity",
          "t11.base-search.admit-arm", "t11.replay", "t11.smoke-a.rollout", "t11.smoke-a.measure",
          "t11.smoke-a.admit-batch", "t11.smoke-a.update", "t11.smoke-a.admit-policy", "t11.smoke-a.envelope",
          "t11.smoke-a.play"]


def task12_ids() -> list[str]:
    out = ["t12.r9.rollouts", "t12.r9.admit-batch"]
    for k in rss.A_ROUNDS:
        for arm in ("a1", "a2"):
            out += round_ids(12, arm, k, rollouts=k > 9)
    return out


def gate_ids(prefix: str) -> list[str]:
    return [f"{prefix}.gate-arm", f"{prefix}.gate-arm.admit-arm", f"{prefix}.gate"]


def b_round_ids(k: int) -> list[str]:
    return [f"t15.b.r{k}.{name}" for name in ("rollouts", "admit-batch", "update", "admit-policy", "selection",
                                              "admit-arm")]


def final_ids(paired: bool = True) -> list[str]:
    return (["t16.final-cand", "t16.final-cand.admit-arm", "t16.final-base.admit-lane"]
            + (["t16.final-base", "t16.final-base.admit-arm"] if paired else []) + ["t16.final"])


def b_prefix(*, raise_cap: bool = False) -> list[str]:
    return (["t15.route", "t15.smoke-b.rollout", "t15.smoke-b.admit-batch", "t15.smoke-b.measure", "t15.fund.r1"]
            + (["t15.fund.r1.set-cap"] if raise_cap else []) + ["t15.ring-fence"])


def reject_all(arm: str, task: int = 12, rounds=rss.A_ROUNDS) -> dict:
    return {f"t{task}.{arm}.r{k}.acceptance": rss.GATE_FAIL for k in rounds}


def step(trace, step_id: str) -> Entry:
    return next(entry for entry in trace if getattr(entry.item, "id", None) == step_id)


def lane_specs(trace) -> list[dict]:
    return [entry.item.spec for entry in trace if isinstance(entry.item, rss.Step) and entry.item.spec is not None]


class StepGeneratorTests(unittest.TestCase):
    maxDiff = None

    def test_steps_cover_every_branch(self):
        """Every spec §6b branch, in plan order, with the arm tuples after each step."""
        a_pass = TASK11 + task12_ids() + gate_ids("t13.a1") + gate_ids("t13.a2") + ["t14.final-cand.admit-lane"]
        continuation = [i for k in rss.CONTINUATION_ROUNDS for i in round_ids(14, "a1", k, rollouts=True)]
        cgate = gate_ids("t14.a1.continuation")
        b_rounds = [i for k in rss.B_ROUNDS for i in (([f"t15.fund.r{rss.B_ROUNDS.index(k) + 1}"] if k > 9 else [])
                                                    + b_round_ids(k))]
        two_fails = {"t13.a1.gate": rss.GATE_FAIL, "t13.a2.gate": rss.GATE_FAIL}

        def check(name, exits, expected, *, status="complete", facts=None, result=None, candidate=None):
            with self.subTest(name):
                trace, end = drive(facts or FakeFacts(), exits)
                self.assertEqual(ids(trace), expected)
                self.assertEqual(end.status, status, end.reason)
                if status == "complete":
                    # Only a PASS path recommends (#1f); final-512's candidate is the result, or the all-FAIL fallback.
                    self.assertEqual(end.closing, "all-fail" if end.result is None else "recommendation")
                    if end.result is not None:
                        self.assertEqual(end.final["candidate"], end.result)
                if result is not None:
                    self.assertEqual({key: end.result[key] for key in result}, result)
                if candidate is not None:
                    self.assertIsNone(end.result)
                    self.assertEqual({key: end.final["candidate"][key] for key in candidate}, candidate)
                return trace, end

        # A pass (both PASS; the tie on gate mean floors goes to A1), continuation PASS, paired final.
        trace, end = check("A pass, continuation PASS", {}, a_pass + continuation + cgate + final_ids(),
                           result={"arm": "a1", "stage": "continuation", "policy_round": 16})
        self.assertTrue(end.final["paired"])
        # Two PASSes: the higher gate mean floors continues.
        check("A pass, two PASSes, A2 higher", {}, a_pass[:-1] + ["t14.final-cand.admit-lane"]
              + [i.replace(".a1.", ".a2.") for i in continuation + cgate] + final_ids(),
              facts=FakeFacts(means={"a1": (21.0, 20.0), "a2": (22.0, 20.0)}), result={"arm": "a2"})
        # Continuation FAIL: the stage-A candidate is the result.
        check("A pass, continuation FAIL", {"t14.a1.continuation.gate": rss.GATE_FAIL},
              a_pass + continuation + cgate + final_ids(), result={"stage": "A", "policy_round": 12})
        # Continuation with no accepted round: no continuation gate; the stage-A candidate.
        check("A pass, continuation no candidate", reject_all("a1", 14, rss.CONTINUATION_ROUNDS),
              a_pass + continuation + final_ids(), result={"stage": "A", "policy_round": 12})
        # One A arm with no candidate: no gate for it; the other PASSes and continues.
        no_a2 = TASK11 + task12_ids() + gate_ids("t13.a1") + ["t14.final-cand.admit-lane"]
        check("one A arm no candidate", reject_all("a2"), no_a2 + continuation + cgate + final_ids(),
              result={"arm": "a1", "stage": "continuation"})
        # Two A FAILs: stage B, fully funded; B PASS; paired final.
        a_fail = TASK11 + task12_ids() + gate_ids("t13.a1") + gate_ids("t13.a2")
        trace, end = check("two A FAILs to B", two_fails, a_fail + b_prefix() + b_rounds + gate_ids("t15.b")
                           + final_ids(), result={"arm": "b", "stage": "B", "policy_round": 11})
        # One FAIL and one no-candidate arm also go to B.
        check("FAIL and no candidate to B", {"t13.a1.gate": rss.GATE_FAIL, **reject_all("a2")},
              TASK11 + task12_ids() + gate_ids("t13.a1") + b_prefix() + b_rounds + gate_ids("t15.b") + final_ids())
        # B unfunded: a budget STOP before B, no final-512.
        check("B unfunded", two_fails, a_fail + b_prefix()[:-1], status="hold", facts=FakeFacts(spent=400.0))
        # Fails at 700, passes at 750: one set-cap (C1), then B continues.
        trace, _ = check("B at 750", two_fails, a_fail + b_prefix(raise_cap=True) + b_rounds + gate_ids("t15.b")
                         + final_ids(), facts=FakeFacts(c_b=69.0, c_meas={9: 69.0, 10: 69.0}))
        set_cap = step(trace, "t15.fund.r1.set-cap").item.commands[0]
        self.assertEqual(set_cap[2], "set-cap")
        self.assertEqual(set_cap[set_cap.index("--core-h") + 1], "750")
        # Short B after round 1 and after round 2: the gate plays round 9 or 10.
        for j, rounds in ((2, (9,)), (3, (9, 10))):
            spent = {1: 152.0, j: 690.0}
            played = [i for k in rounds for i in (([f"t15.fund.r{rss.B_ROUNDS.index(k) + 1}"] if k > 9 else [])
                                                  + b_round_ids(k))] + [f"t15.fund.r{j}"]
            trace, end = check(f"short B after round {j - 1}", two_fails, a_fail + b_prefix() + played
                               + gate_ids("t15.b") + final_ids(), facts=FakeFacts(spent=spent, c_b=60.0),
                               result={"arm": "b", "policy_round": rounds[-1]})
            self.assertEqual(step(trace, f"t15.fund.r{j}").value["verdict"], "short")
        # B FAIL: every gate failed, so M1 keeps its all-FAIL closing state (no recommendation); final-512 reports the
        # gated candidate with the highest gate mean floors, a tie to the later stage (B), then A1 (P18).
        trace, end = check("B FAIL, tie to B", {**two_fails, "t15.b.gate": rss.GATE_FAIL},
                           a_fail + b_prefix() + b_rounds + gate_ids("t15.b") + final_ids(),
                           candidate={"arm": "b", "stage": "B"})
        self.assertEqual(end.closing, "all-fail")
        self.assertIn("every gate failed", end.reason)
        check("B FAIL, A2 highest", {**two_fails, "t15.b.gate": rss.GATE_FAIL},
              a_fail + b_prefix() + b_rounds + gate_ids("t15.b") + final_ids(),
              facts=FakeFacts(means={"a1": (19.0, 20.0), "a2": (21.0, 20.0), "b": (20.5, 20.0)}),
              candidate={"arm": "a2", "stage": "A"})
        check("B FAIL, A1 and A2 tie", {**two_fails, "t15.b.gate": rss.GATE_FAIL},
              a_fail + b_prefix() + b_rounds + gate_ids("t15.b") + final_ids(),
              facts=FakeFacts(means={"a1": (21.0, 20.0), "a2": (21.0, 20.0), "b": (20.5, 20.0)}),
              candidate={"arm": "a1", "stage": "A"})
        # Final one-arm: final-base is refused for reservation room alone (#4c).
        trace, end = check("final one-arm", {"t16.final-base.admit-lane": rss.EXIT_NO_ROOM},
                           a_pass + continuation + cgate + final_ids(paired=False))
        self.assertFalse(end.final["paired"])
        self.assertEqual(step(trace, "t16.final-base.admit-lane").item.commands[0][1:3],
                         [str(REPO / "scripts/neural/run_search_steps.py"), "admit-final-base"])
        final = step(trace, "t16.final").item.commands[0]
        self.assertNotIn("--b-arm", final)
        self.assertNotIn("--b-policy-sha", final)
        # Each STOP holds: no further step and no final-512.
        stops = {
            "checks": ({"t11.checks": 1}, "t11.checks"),
            "replay r0-sel difference": ({"t11.replay": 6}, "t11.replay"),
            "smoke-a censor trip": ({"t11.smoke-a.rollout": (6, 1)}, "t11.smoke-a.rollout"),
            "acceptance STOP": ({"t12.a1.r10.acceptance": 6}, "t12.a1.r10.acceptance"),
            "acceptance input error": ({"t12.a2.r11.acceptance": 2}, "t12.a2.r11.acceptance"),
            "A gate STOP": ({"t13.a1.gate": 6}, "t13.a1.gate"),
            "A gate input error": ({"t13.a2.gate": 2}, "t13.a2.gate"),
            "continuation gate STOP": ({"t14.a1.continuation.gate": 6}, "t14.a1.continuation.gate"),
            "A round lane exhausted": ({"t12.a2.r12.rollouts": (3, 1)}, "t12.a2.r12.rollouts"),
            "B round C11 trip": ({**two_fails, "t15.b.r10.rollouts": (6, 1)}, "t15.b.r10.rollouts"),
            "B gate STOP": ({**two_fails, "t15.b.gate": 6}, "t15.b.gate"),
            "final-base admission error": ({"t16.final-base.admit-lane": 2}, "t16.final-base.admit-lane"),
            "final-base refused for more than room": ({"t16.final-base.admit-lane": 6}, "t16.final-base.admit-lane"),
            "final STOP": ({"t16.final": 6}, "t16.final"),
        }
        for name, (exits, last) in stops.items():
            with self.subTest(f"STOP: {name}"):
                trace, end = drive(FakeFacts(), exits)
                self.assertEqual(ids(trace)[-1], last)
                self.assertEqual(end.status, "hold")
                self.assertIn(last, end.reason)
                if not last.startswith("t16"):
                    self.assertFalse(any(i.startswith("t16") for i in ids(trace)))
        # A gate exit its document does not confirm (missing or damaged): the exit is kept, and M1 holds (I5).
        for gate_step, exits in (("t12.a1.r9.acceptance", {}), ("t12.a2.r10.acceptance", {"t12.a2.r10.acceptance": 5}),
                                 ("t13.a1.gate", {}), ("t14.a1.continuation.gate", {}),
                                 ("t15.b.gate", two_fails), ("t16.final", {})):
            with self.subTest(f"STOP: unconfirmed {gate_step}"):
                trace, end = drive(FakeFacts(), exits, damaged={gate_step})
                self.assertEqual((ids(trace)[-1], end.status), (gate_step, "hold"))
                self.assertIn("does not confirm", end.reason)
                self.assertFalse(trace[-1].value.evidence["valid"])
        # Smoke A's 4 core-h envelope over its two lanes: smoke-a's spend plus the play's full bound (0.933334).
        with self.subTest("smoke A envelope at its edge"):
            trace, end = drive(FakeFacts(smoke_spend=4.0 - 0.933334))
            self.assertEqual((end.status, step(trace, "t11.smoke-a.envelope").value["verdict"]), ("complete", "pass"))
        for name, facts, last in (("smoke A envelope exceeded", FakeFacts(smoke_spend=0.312889 + 3.2),
                                   "t11.smoke-a.envelope"),
                                  ("smoke-a above 4.4 CPU-s per run", FakeFacts(c_a=4.41), "t11.smoke-a.measure"),
                                  ("B abandoned above 90 CPU-s per run", FakeFacts(c_b=90.5),
                                   "t15.smoke-b.measure")):
            with self.subTest(f"STOP: {name}"):
                trace, end = drive(facts, two_fails)
                self.assertEqual((ids(trace)[-1], end.status), (last, "hold"))
                self.assertFalse(any(i.startswith("t16") for i in ids(trace)))

    def test_arm_tuples_after_each_step(self):
        """The spec §6b tuple ``(policy_path, policy_sha, policy_round, sel_arm_seq, accepted_in_stage)``: the start,
        an accepted round, a discarded round, the continuation's start and the B chain."""
        facts = FakeFacts()
        trace, _ = drive(facts, {"t12.a1.r10.acceptance": rss.GATE_FAIL, **reject_all("a2")})
        r0 = facts.seqs[("arm", "r0-sel")]
        start = {"policy_path": str(PLAN.p), "policy_sha": PSHA, "policy_round": 8, "sel_arm_seq": r0,
                 "accepted_in_stage": False}
        self.assertEqual(step(trace, "t12.r9.rollouts").arms, {"a1": start, "a2": start})
        self.assertEqual(step(trace, "t12.a1.r9.admit-arm").arms["a1"], start)  # nothing changes before acceptance
        accepted = {"policy_path": str(PLAN.policy_dir("a1-u9", "a1-u9.update.a1")),
                    "policy_sha": sha(b"a1-u9.update.a1"), "policy_round": 9,
                    "sel_arm_seq": facts.seqs[("arm", "a1-s9")], "accepted_in_stage": True}
        self.assertEqual(step(trace, "t12.a1.r9.acceptance").arms["a1"], accepted)
        self.assertEqual(step(trace, "t12.a2.r9.acceptance").arms["a2"], start)  # rejected: discarded
        self.assertEqual(step(trace, "t12.a1.r10.acceptance").arms["a1"], accepted)  # rejected: discarded
        # Round 11 trains from the last accepted policy (round 9's).
        rollout = step(trace, "t12.a1.r11.rollouts").item.spec["jobs"][0]
        self.assertIn(f"stage2:{accepted['policy_path']},sha={accepted['policy_sha']},sample=on", rollout["args"])
        self.assertEqual(rollout["expect"]["parent_sha256"], accepted["policy_sha"])
        update = step(trace, "t12.a1.r11.update").item.spec["jobs"][0]
        self.assertEqual(update["args"][update["args"].index("--parent") + 1], accepted["policy_path"])
        final_a1 = step(trace, "t12.a1.r12.acceptance").arms["a1"]
        self.assertEqual((final_a1["policy_round"], final_a1["accepted_in_stage"]), (12, True))
        # The continuation starts from the candidate's tuple with accepted_in_stage false (spec §6b).
        self.assertEqual(step(trace, "t14.a1.r13.rollouts").arms["a1"], {**final_a1, "accepted_in_stage": False})
        self.assertEqual(step(trace, "t14.a1.r13.acceptance").arms["a1"]["policy_round"], 13)
        # B: the tuple chains with no acceptance (#1b), its selection arm the round's diagnostic.
        facts = FakeFacts()
        trace, _ = drive(facts, {"t13.a1.gate": rss.GATE_FAIL, "t13.a2.gate": rss.GATE_FAIL})
        self.assertNotIn("b", step(trace, "t15.fund.r1").arms)
        self.assertEqual(step(trace, "t15.ring-fence").arms["b"], {**start, "sel_arm_seq": start["sel_arm_seq"]})
        for k in rss.B_ROUNDS:
            self.assertEqual(step(trace, f"t15.b.r{k}.admit-arm").arms["b"], {
                "policy_path": str(PLAN.policy_dir(f"b-u{k}", f"b-u{k}.update.a1")),
                "policy_sha": sha(f"b-u{k}.update.a1".encode()), "policy_round": k,
                "sel_arm_seq": facts.seqs[("arm", f"b-s{k}")], "accepted_in_stage": False})

    def test_specs_job_ids_spares_and_timeouts(self):
        """Global job IDs and lane names (never reused), the predeclared spares, the spec §8 CPUs and timeouts, the
        C11 stop rules and the job expectations, on the A-pass and A-FAIL -> B paths."""
        identity = "e" * 64
        for name, exits in (("A pass", {}), ("B", {"t13.a1.gate": rss.GATE_FAIL, "t13.a2.gate": rss.GATE_FAIL})):
            with self.subTest(name):
                trace, _ = drive(FakeFacts(w_b=2100.0), exits)
                specs = lane_specs(trace)
                jids = [cb.job_id(spec["lane"], job["label"]) for spec in specs for job in spec["jobs"]]
                self.assertEqual(len(jids), len(set(jids)), "a job ID is reused")
                admitted = [c[c.index("--name") + 1] for e in trace if isinstance(e.item, rss.Step)
                            for c in e.item.commands if c[2] == "admit-lane"]
                admitted += [rss.FINAL_BASE_LANE for e in trace if isinstance(e.item, rss.Step)
                             for c in e.item.commands if c[2] == "admit-final-base"]
                self.assertEqual(len(admitted), len(set(admitted)), "a lane name is reused")
                for spec in specs:
                    lane, jobs = spec["lane"], spec["jobs"]
                    for job_ in jobs:
                        cb.JobSpec.from_json(job_, lane).validate()
                    kinds = {job_["kind"] for job_ in jobs}
                    search = "--search-player" in jobs[0]["args"]
                    if kinds == {"rollout-chunk"} and spec.get("spare"):
                        b_round = lane.startswith("b-r")
                        count = 32 if b_round else 64
                        self.assertEqual(len(jobs), count + 1)
                        self.assertEqual(spec["spare"], f"c-{count:03d}")
                        self.assertEqual(jobs[-1]["label"], spec["spare"])
                        self.assertEqual([j["args"][j["args"].index("--runs") + 1] for j in jobs],
                                         [f"{256 * i}:256" for i in range(count + 1)])
                        self.assertEqual(spec["stop_censored_at"], 164 if b_round else 328)
                        self.assertEqual(spec.get("abandon_cpu_s_per_run"), 90.0 if b_round else None)
                        self.assertEqual({(j["cpus"], j["timeout"]) for j in jobs},
                                         {(8, rss.t_b(2100.0) if b_round else 600)})
                        self.assertEqual(search, b_round)
                        self.assertEqual({j["expect"]["search_identity"] for j in jobs},
                                         {identity if b_round else "none"})
                        self.assertEqual(spec["parallel"], 2)
                    elif kinds == {"rollout-chunk"}:  # the smokes
                        self.assertEqual([j["label"] for j in jobs], ["rollout"])
                        self.assertEqual(jobs[0]["scope"], "smoke")
                        self.assertEqual(spec["stop_censored_at"], 6)
                        self.assertEqual((jobs[0]["cpus"], jobs[0]["timeout"]),
                                         (8, 4500 if lane == "smoke-b" else 600))
                    elif kinds == {"selection-chunk"} and lane == "smoke-a-play":
                        # The smoke play's own lane: no C11 stop rule (the 6-run stop is the rollout's, I1).
                        self.assertEqual([j["label"] for j in jobs], ["play"])
                        self.assertNotIn("stop_censored_at", spec)
                        self.assertEqual((jobs[0]["cpus"], jobs[0]["timeout"], jobs[0]["scope"]), (8, 120, "smoke"))
                    elif kinds <= {"selection-chunk", "final-chunk"}:
                        runs = 512 if kinds == {"final-chunk"} else 256
                        self.assertEqual([j["label"] for j in jobs], [f"c-{i:03d}" for i in range(runs // 8)])
                        self.assertEqual([j["args"][j["args"].index("--runs") + 1] for j in jobs],
                                         [f"{8 * i}:8" for i in range(runs // 8)])
                        # Search chunks at the 2026-12-10 ruling's 3600 s; base-search keeps its as-played 780 s.
                        search_timeout = rss.BASE_SEARCH_TIMEOUT if lane == "base-search" else 3600
                        self.assertEqual({(j["cpus"], j["timeout"]) for j in jobs},
                                         {(8, search_timeout if search else 120)})
                        self.assertTrue(all(j["expect"].get("round") is None for j in jobs))  # Task 9
                        self.assertNotIn("sample=on", " ".join(jobs[0]["args"]))  # argmax
                        if lane != "base-search":
                            self.assertEqual({j["expect"]["search_identity"] for j in jobs},
                                             {identity if search else "none"})
                    elif kinds == {"pg-update"}:
                        self.assertEqual((jobs[0]["label"], jobs[0]["cpus"]), ("update", 8))
                        self.assertEqual(jobs[0]["timeout"], 600 if lane.startswith("b-") else 1200)
                        self.assertEqual(set(jobs[0]["expect"]), set(cb.EXPECT_KEYS))
                        self.assertTrue(all(value is not None for value in jobs[0]["expect"].values()))
                        self.assertNotIn("--rollouts", jobs[0]["args"])
                    elif kinds == {"gated-selector"}:
                        self.assertEqual([j["args"] for j in jobs], [[s] for s in rss.GATED_SELECTORS])
                        self.assertEqual({(j["cpus"], j["timeout"]) for j in jobs}, {(4, 3600)})
                        self.assertEqual(spec["parallel"], 1)
                # The lanes' reservations (spec §8).
                reservations = {(c[c.index("--name") + 1] if c[2] == "admit-lane" else rss.FINAL_BASE_LANE):
                                float(c[c.index("--reservation") + 1])
                                for e in trace if isinstance(e.item, rss.Step) for c in e.item.commands
                                if c[2] in ("admit-lane", "admit-final-base")}
                expected = {"checks": 6, "r0-sel": 1.5, "base-search": 7.5, "smoke-a": 4,
                            "smoke-a-play": 0.933334, "r9": 24, "a1-u9": 4,
                            "a1-s9": 1.5, "a2-r12": 24, "a1-gate": 16, "final-cand": 22, "final-base": 22}
                if name == "B":
                    expected.update({"smoke-b": 11, "b-gate": 16, "b-u9": 2.5, "b-s11": 1.5,
                                     "b-r9": rss.ceil_core_h(rss.r_b(60.0, rss.t_b(2100.0)))})
                else:
                    expected.update({"a1-r16": 24, "a1-cgate": 16})
                self.assertEqual({lane: reservations[lane] for lane in expected}, expected)
        # A failed chunk's spare: the admission names the replacement and keeps the batch to the schedule.
        facts = FakeFacts(failures={("a1-r10", "c-007")})
        trace, end = drive(facts)
        self.assertEqual(end.status, "complete")
        admit = step(trace, "t12.a1.r10.admit-batch").item.commands[0]
        self.assertEqual(admit[admit.index("--replaces") + 1], "a1-r10.c-007.a1=a1-r10.c-064.a1")
        jobs = admit[admit.index("--jobs") + 1:admit.index("--replaces")]
        self.assertEqual(len(jobs), 64)
        self.assertNotIn("a1-r10.c-007.a1", jobs)
        self.assertIn("a1-r10.c-064.a1", jobs)
        self.assertEqual(admit[admit.index("--scheduled") + 1], "0:16384")


# -- Task 13a: the 2026-12-10 search-chunk timeout ruling --------------------------------------------------------------

RULING = "user ruling 2026-12-10: the search chunk timeout is 3600 s; resume the held gate arm"
# The real history's 69 steps at the hold (written by 3319f3d): Task 11, Task 12 with every round accepted, then
# t13.a1.gate-arm, whose lane command exited 1 (job a1-gate.c-007.a1 timed out at 780 s).
PRE_AMENDMENT_ORDER = TASK11 + task12_ids() + ["t13.a1.gate-arm"]


def pre_amendment_events(plan: rss.Plan = PLAN, hold: dict | None = None) -> list[dict]:
    """A history shaped like the real ``state/m1.json`` at the hold: every step exit 0, the two smoke decisions, each
    acceptance a recorded PASS receipt, and ``hold`` (default: t13.a1.gate-arm's lane command exiting 1) last."""
    events = []
    for sid in PRE_AMENDMENT_ORDER[:-1]:
        if sid == "t11.smoke-a.measure":
            events.append({"step": sid, "decision": {
                "verdict": "pass", "c_A": 2.2, "censored": 0, "charged_cpu_s": 563.2, "job": "smoke-a.rollout.a1",
                "runs": 256, "status": "success", "wall_s": 75.5}})
        elif sid == "t11.smoke-a.envelope":
            events.append({"step": sid, "decision": {
                "verdict": "pass", "envelope_core_h": 4.0, "play_reservation_core_h": 0.933334,
                "smoke_a_spent_core_h": 0.6, "total_core_h": 1.533334}})
        elif sid.endswith(".acceptance"):
            arm, k = sid.split(".")[1:3]
            events.append({"step": sid, "exit": 0, "evidence": {
                "accepted": True, "pairs": {"previous": "PASS", "round0": "PASS"},
                "path": str(plan.gates / f"{arm}-{k}-acceptance.json"), "sha256": "0" * 64, "valid": True,
                "verdict": "PASS"}})
        else:
            events.append({"exit": 0, "step": sid})
    events.append(hold or {"command": 1, "exit": 1, "step": "t13.a1.gate-arm"})
    return events


class RecordingDriver(rss.Driver):
    """``rss.Driver`` that tells the fake facts which lanes ran (as the supervisor's job records would) and keeps
    every item it replayed."""

    def _feed(self, event: dict):
        item = self.item
        self.__dict__.setdefault("seen", []).append(item)
        if isinstance(item, rss.Step) and item.spec is not None and event.get("exit") == 0:
            self.facts.lane_ran(item.spec)
        return super()._feed(event)


def g_run_constants():
    """The constants 3319f3d (G_RUN) rendered with: 780 s search chunks, gate 7.5 and final 12.5 core-h."""
    stack = contextlib.ExitStack()
    stack.enter_context(patch.object(rss, "SEARCH_EVAL", (8, 780)))
    stack.enter_context(patch.dict(rss.RESERVATIONS, {"gate": 7.5, "final": 12.5}))
    return stack


class RulingTests(unittest.TestCase):
    """The ruling's constants, ``rule`` and the reopened attempt, on the pure program (fake host evidence)."""

    maxDiff = None

    def test_ruling_constants(self):
        """SEARCH_EVAL (8, 3600): bound 8.666667 core-h. Gate 16 and final 22 by §8's last-launch rule at 90 CPU-s per
        search run; F = 38 derived; every other timeout and reservation unchanged; base-search keeps 7.5 and its
        as-played 780 s."""
        self.assertEqual(rss.SEARCH_EVAL, (8, 3600))
        self.assertAlmostEqual(rss.bound_core_h(*rss.SEARCH_EVAL), 8.666667, places=6)
        self.assertEqual(rss.RESERVATIONS, {
            "checks": 6.0, "r0-sel": 1.5, "base-search": 7.5, "smoke-a": 4.0, "a-round": 24.0, "a-update": 4.0,
            "selection": 1.5, "gate": 16.0, "final": 22.0, "smoke-b": 11.0, "b-update": 2.5, "b-selection": 1.5})
        self.assertEqual((rss.F, rss.U), (38.0, 4.0))
        self.assertEqual((rss.S1_EVAL, rss.S1_ROLLOUT, rss.SMOKE_B_TIMEOUT, rss.PG_A, rss.PG_B, rss.SELECTOR,
                          rss.BOSS_CHECK, rss.BOSS_INIT),
                         ((8, 120), (8, 600), 4500, (8, 1200), (8, 600), (4, 3600), (2, 3600), (2, 1800)))
        self.assertEqual((rss.A_STOP_CENSORED, rss.B_STOP_CENSORED, rss.SMOKE_STOP_CENSORED,
                          rss.B_ABANDON_CPU_S_PER_RUN, rss.SMOKE_A_MAX_CPU_S_PER_RUN), (328, 164, 6, 90.0, 4.4))
        self.assertEqual(rss.BASE_SEARCH_TIMEOUT, 780)
        self.assertGreater(rss.bound_core_h(*rss.SEARCH_EVAL), rss.RESERVATIONS["base-search"])
        # The last-launch rule at 90 CPU-s per run: the other chunks' expected spend, then the last chunk's bound.
        bound = rss.bound_core_h(*rss.SEARCH_EVAL)
        self.assertAlmostEqual(31 * 8 * 90 / 3600 + bound, 14.866667, places=6)
        self.assertAlmostEqual(63 * 8 * 90 / 3600 + bound, 21.266667, places=6)
        for lane, chunks in (("gate", 32), ("final", 64)):
            with self.subTest(lane):
                self.assertTrue(self.lane_completes(rss.RESERVATIONS[lane], chunks=chunks))
                self.assertFalse(self.lane_completes((chunks - 1) * 8 * 90 / 3600 + bound - 0.01, chunks=chunks))
        # The B funding check follows: F = 38 in the round-1 need.
        self.assertAlmostEqual(rss.funding_need(152.0, 1, 172.0), 152 + 3 * (172 + 4) + 38)

    def lane_completes(self, reservation: float, *, chunks: int) -> bool:
        """Book an evaluation lane on the real ledger, serially, each search chunk charged 8 x 90 CPU-s."""
        with tempfile.TemporaryDirectory() as state:
            clock = supervisor_tests.FakeClock()
            with cb.Ledger.open(Path(state) / cb.LEDGER_NAME, cap_core_h=700.0, clock=clock) as ledger:
                ledger.init(profile="/p", root="/r", authority="test")
                ledger.admit_lane("gate", reservation)
                for i in range(chunks):
                    jid = cb.job_id("gate", f"c-{i:03d}")
                    try:
                        ledger.start_job("gate", jid, *rss.SEARCH_EVAL)
                    except cb.BudgetRefused:
                        return False
                    ledger.end_job("gate", jid, 8 * 90.0, "success")
        return True

    def test_pre_amendment_history_replays_to_the_same_hold(self):
        """A history shaped like the real one replays to the same steps, decisions and hold; the steps are those the
        G_RUN constants rendered, except the held step's search timeout and gate reservation (the ruling's)."""
        events = pre_amendment_events()
        self.assertEqual(len(events), 69)
        driver = RecordingDriver(PLAN, FakeFacts(), events)
        self.assertEqual([item.id for item in driver.seen], PRE_AMENDMENT_ORDER)
        held = driver.item
        self.assertIsInstance(held, rss.Held)
        self.assertEqual((held.status, held.reason, held.step, held.lane, held.closing, held.result),
                         ("hold", "t13.a1.gate-arm: command 1 exited 1", "t13.a1.gate-arm", "a1-gate", None, None))
        self.assertEqual(driver.decide(), [])  # nothing is re-decided
        self.assertEqual(driver.events, events)
        self.assertEqual({arm: (state["policy_round"], state["accepted_in_stage"])
                          for arm, state in driver.ctx.arms.items()}, {"a1": (12, True), "a2": (12, True)})
        end = rss.describe(held, PLAN, driver.ctx)["end"]
        self.assertEqual((end["status"], end["reason"]), ("hold", held.reason))
        self.assertEqual(shlex.split(end["ruling"]["command"]),
                         ["python3.12", str(rss.GENERATOR), "rule", "--step", "t13.a1.gate-arm", "--reason", "TEXT"])
        # The same replay under G_RUN's constants: every step and spec equal but the held one's.
        with g_run_constants():
            old = RecordingDriver(PLAN, FakeFacts(), events)
        self.assertEqual((old.item.status, old.item.reason), (held.status, held.reason))
        self.assertEqual([item.id for item in old.seen], PRE_AMENDMENT_ORDER)
        for before, after in zip(old.seen, driver.seen):
            with self.subTest(before.id):
                if isinstance(before, rss.Decision):
                    continue
                if before.id != "t13.a1.gate-arm":
                    self.assertEqual((before.commands, before.spec, before.lane, before.receipt),
                                     (after.commands, after.spec, after.lane, after.receipt))
                    continue
                self.assertEqual({job["timeout"] for job in before.spec["jobs"]}, {780})
                self.assertEqual({job["timeout"] for job in after.spec["jobs"]}, {3600})
                self.assertEqual([{**job, "timeout": 780} for job in after.spec["jobs"]], before.spec["jobs"])
                self.assertEqual((before.lane["reservation_core_h"], after.lane["reservation_core_h"]), (7.5, 16.0))
                self.assertEqual(before.commands[1:], after.commands[1:])

    def test_rule_reopens_the_held_gate_arm(self):
        """``rule`` reopens t13.a1.gate-arm as t13.a1.gate-arm.r2 in lane a1-gate-2: close the held lane, clear the
        HALT with the ruling's reason, admit 16 core-h, the same 32 jobs at 3600 s, close; the arm is admitted from
        the new lane alone, and M1 continues to the gate with the ruling's constants."""
        driver = RecordingDriver(PLAN, FakeFacts(), pre_amendment_events())
        original = driver.seen[-1]
        event, log = driver.rule("t13.a1.gate-arm", RULING)
        self.assertEqual(event, {"step": "t13.a1.gate-arm", "ruling": {"reason": RULING}})
        self.assertEqual(driver.events[-1], event)
        self.assertIn("t13.a1.gate-arm.r2 in lane a1-gate-2", log[0])
        step = driver.item
        self.assertEqual(step.id, "t13.a1.gate-arm.r2")
        budget = PLAN.budget
        # Three resumable phases of the running generator (fix round 1 I2), applying the gated supervisor's
        # operations in this order.
        self.assertEqual(step.commands, [PLAN.steps("reopen", "--step", "t13.a1.gate-arm.r2", "--phase", phase)
                                         for phase in ("open", "lane", "close")])
        self.assertEqual(step.reopen, {
            "held_lane": "a1-gate", "lane": "a1-gate-2", "reservation_core_h": 16.0, "reason": RULING,
            "applies": {"open": [budget("close-lane", "--name", "a1-gate"), budget("clear-halt", "--reason", RULING),
                                 budget("admit-lane", "--name", "a1-gate-2", "--reservation", "16")],
                        "lane": [budget("lane", "--spec", PLAN.spec_file("t13.a1.gate-arm.r2"))],
                        "close": [budget("close-lane", "--name", "a1-gate-2")]}})
        self.assertEqual(step.lane, {"name": "a1-gate-2", "reservation_core_h": 16.0, "stop_censored_at": None,
                                     "abandon_cpu_s_per_run": None})
        self.assertEqual(step.spec_file, PLAN.spec_file("t13.a1.gate-arm.r2"))
        self.assertEqual(step.spec["lane"], "a1-gate-2")
        self.assertEqual({key: value for key, value in step.spec.items() if key != "lane"},
                         {key: value for key, value in original.spec.items() if key != "lane"})
        self.assertEqual([job["label"] for job in step.spec["jobs"]], [f"c-{i:03d}" for i in range(32)])
        self.assertEqual({(job["cpus"], job["timeout"]) for job in step.spec["jobs"]}, {(8, 3600)})
        self.assertIn("rule --step t13.a1.gate-arm.r2", step.transitions["1"])
        driver.record(step.id, 0, None)
        admit = driver.item.commands[0]
        self.assertEqual(driver.item.id, "t13.a1.gate-arm.admit-arm")
        self.assertEqual(admit[admit.index("--jobs") + 1:admit.index("--g-run")],
                         [f"a1-gate-2.c-{i:03d}.a1" for i in range(32)])
        driver.record(driver.item.id, 0, None)
        self.assertEqual(driver.item.id, "t13.a1.gate")
        gate = driver.item.commands[0]
        self.assertEqual(gate[gate.index("--a-arm") + 1], str(driver.facts.arm("a1-gate-2").seq))
        # The history with its ruling replays to the same place.
        replayed = RecordingDriver(PLAN, FakeFacts(), driver.events)
        self.assertEqual(replayed.item.id, "t13.a1.gate")
        self.assertEqual([getattr(item, "id", None) or f"held at {item.step}" for item in replayed.seen][-4:],
                         ["t13.a1.gate-arm", "held at t13.a1.gate-arm", "t13.a1.gate-arm.r2",
                          "t13.a1.gate-arm.admit-arm"])
        # To the end: a2's gate arm and the continuation's run at the ruling's constants; final-512 at 22 core-h.
        trace, end = drive(FakeFacts(), {"t13.a1.gate-arm": (1, 1)}, rulings={"t13.a1.gate-arm": RULING})
        self.assertEqual((end.status, end.closing), ("complete", "recommendation"))
        order = ids(trace)
        self.assertEqual(order[order.index("t13.a1.gate-arm"):order.index("t13.a1.gate") + 1],
                         ["t13.a1.gate-arm", "t13.a1.gate-arm.r2", "t13.a1.gate-arm.admit-arm", "t13.a1.gate"])
        for sid, lane, reservation in (("t13.a2.gate-arm", "a2-gate", "16"),
                                       ("t14.a1.continuation.gate-arm", "a1-cgate", "16")):
            item = step_of(trace, sid)
            self.assertEqual(item.commands[0][item.commands[0].index("--name") + 1:], [lane, "--reservation",
                                                                                       reservation])
            self.assertEqual({job["timeout"] for job in item.spec["jobs"]}, {3600})
        self.assertEqual({job["timeout"] for job in step_of(trace, "t16.final-cand").spec["jobs"]}, {3600})
        # Without a ruling the hold stays.
        trace, end = drive(FakeFacts(), {"t13.a1.gate-arm": (1, 1)})
        self.assertIsInstance(end, rss.Held)
        self.assertEqual(ids(trace)[-1], "t13.a1.gate-arm")

    def test_later_attempts_and_other_arm_lanes(self):
        """A second ruling reopens .r2 as .r3 (closing a1-gate-2); a pre-admitted lane (b-gate, final-cand) is
        admitted afresh at its reservation; a selection lane reopens at its own."""
        budget = PLAN.budget
        trace, end = drive(FakeFacts(), {"t13.a1.gate-arm": (1, 1), "t13.a1.gate-arm.r2": (1, 1)},
                           rulings={"t13.a1.gate-arm": RULING, "t13.a1.gate-arm.r2": "again"})
        self.assertEqual(end.status, "complete")
        third = step_of(trace, "t13.a1.gate-arm.r3")
        self.assertEqual(third.reopen["applies"]["open"], [
            budget("close-lane", "--name", "a1-gate-2"), budget("clear-halt", "--reason", "again"),
            budget("admit-lane", "--name", "a1-gate-3", "--reservation", "16")])
        admit = step_of(trace, "t13.a1.gate-arm.admit-arm").commands[0]
        self.assertTrue(all(jid.startswith("a1-gate-3.") for jid in admit[admit.index("--jobs") + 1:-2]))
        two_fails = {"t13.a1.gate": rss.GATE_FAIL, "t13.a2.gate": rss.GATE_FAIL}
        trace, end = drive(FakeFacts(), {**two_fails, "t15.b.gate-arm": (1, 0), "t16.final-cand": (1, 0),
                                         "t12.a2.r10.selection": (1, 1)},
                           rulings={"t15.b.gate-arm": RULING, "t16.final-cand": RULING,
                                    "t12.a2.r10.selection": RULING})
        self.assertEqual(end.status, "complete", end.reason)
        for sid, old, new, reservation in (("t15.b.gate-arm.r2", "b-gate", "b-gate-2", "16"),
                                           ("t16.final-cand.r2", "final-cand", "final-cand-2", "22"),
                                           ("t12.a2.r10.selection.r2", "a2-s10", "a2-s10-2", "1.5")):
            with self.subTest(sid):
                item = step_of(trace, sid)
                self.assertEqual(item.reopen["applies"], {
                    "open": [budget("close-lane", "--name", old), budget("clear-halt", "--reason", RULING),
                             budget("admit-lane", "--name", new, "--reservation", reservation)],
                    "lane": [budget("lane", "--spec", PLAN.spec_file(sid))],
                    "close": [budget("close-lane", "--name", new)]})

    def held(self, hold: dict | None = None, *, upto: str | None = None) -> RecordingDriver:
        events = pre_amendment_events(hold=hold)
        if upto is not None:
            events = events[:PRE_AMENDMENT_ORDER.index(upto)] + [hold]
        return RecordingDriver(PLAN, FakeFacts(), events)

    def test_rule_refusals(self):
        """``rule`` refuses (an input error, exit 2, nothing recorded): no hold; a hold that is not a job failure at
        the lane command (another exit, another command, a gate STOP, a non-arm lane); a wrong step ID; a second
        ruling on the same attempt; a reason clear-halt could not take. A recorded ruling where M1 is not held is a
        damaged history."""
        cases = {
            "no hold": (RecordingDriver(PLAN, FakeFacts(), pre_amendment_events()[:-1]), "t13.a1.gate-arm",
                        "M1 is not held"),
            "exit 3 at the lane": (self.held({"step": "t13.a1.gate-arm", "exit": 3, "command": 1}),
                                   "t13.a1.gate-arm", "is not a job failure"),
            "exit 1 at the admission": (self.held({"step": "t13.a1.gate-arm", "exit": 1, "command": 0}),
                                        "t13.a1.gate-arm", "is not a job failure"),
            "exit 1 at the close": (self.held({"step": "t13.a1.gate-arm", "exit": 1}), "t13.a1.gate-arm",
                                    "is not a job failure"),
            "a rollout lane": (self.held({"step": "t12.a1.r10.rollouts", "exit": 1, "command": 1},
                                         upto="t12.a1.r10.rollouts"), "t12.a1.r10.rollouts", "is not a job failure"),
            "an update lane": (self.held({"step": "t12.a1.r10.update", "exit": 1, "command": 1},
                                         upto="t12.a1.r10.update"), "t12.a1.r10.update", "is not a job failure"),
            "wrong step": (self.held(), "t13.a2.gate-arm", "is not the held step t13.a1.gate-arm"),
            "another hold's step": (self.held({"step": "t12.a1.r10.rollouts", "exit": 1, "command": 1},
                                              upto="t12.a1.r10.rollouts"), "t13.a1.gate-arm",
                                    "is not the held step"),
        }
        for name, (driver, step_id, pattern) in cases.items():
            with self.subTest(name):
                before = list(driver.events)
                with self.assertRaisesRegex(rss.StepsError, pattern):
                    driver.rule(step_id, RULING)
                self.assertEqual(driver.events, before)
        driver = self.held()
        for reason in ("", "   ", "-x"):
            with self.subTest(reason=reason), self.assertRaisesRegex(rss.StepsError, "--reason"):
                driver.rule("t13.a1.gate-arm", reason)
        driver.rule("t13.a1.gate-arm", RULING)
        before = list(driver.events)
        with self.assertRaisesRegex(rss.StepsError, "already recorded; it reopened the step as t13.a1.gate-arm.r2"):
            driver.rule("t13.a1.gate-arm", RULING)
        self.assertEqual(driver.events, before)
        # A held .r2 is ruled under its own ID only.
        driver.record("t13.a1.gate-arm.r2", 1, 1)
        with self.assertRaisesRegex(rss.StepsError, "is not the held step t13.a1.gate-arm.r2"):
            driver.rule("t13.a1.gate-arm", RULING)
        # A ruling recorded where M1 is not held, or on another step, is a damaged history.
        ruling = {"step": "t13.a1.gate-arm", "ruling": {"reason": RULING}}
        for name, events in (("not held", pre_amendment_events()[:-1] + [ruling]),
                             ("another step", pre_amendment_events() + [{**ruling, "step": "t13.a2.gate-arm"}]),
                             ("after a STOP", pre_amendment_events(
                                 hold={"step": "t13.a1.gate-arm", "exit": 3, "command": 1}) + [ruling])):
            with self.subTest(name), self.assertRaises(rss.StepsError):
                RecordingDriver(PLAN, FakeFacts(), events)



# -- Task 15a: extending an exhausted stage-B rollout round --------------------------------------------------------

EXTEND_RULING = "user ruling 2026-12-11: extend b-r9's reservation and play its unplayed chunk; continue stage B"
B_HALT = ("lane b-r9 is at its reservation: job b-r9.c-031.a1 (bound 36000 CPU-s) no longer fits after the lane's "
          "reconciled spend")
# The real history's stage-B decisions (state/m1.json events 79 and 80).
B_DECISIONS = {
    "t15.smoke-b.measure": {"T_B": 4200, "c_B": 62.65311269302845, "censored": 0, "charged_cpu_s": 16039.196849415282,
                            "job": "smoke-b.rollout.a1", "runs": 256, "status": "success", "verdict": "pass",
                            "w_B": 2055.4394550323486, "wall_s": 2055.4394550323486},
    "t15.fund.r1": {"R_B": 158.11530620329825, "T_B": 4200, "c": 62.65311269302845, "cap_core_h": 700.0,
                    "need_core_h": 633.0861488835969, "raised": False, "reservation_core_h": 158.115307,
                    "spent_core_h": 108.74022788359694, "verdict": "pass"}}
B_HOLD = {"command": 1, "exit": 3, "step": "t15.b.r9.rollouts"}


def b_hold_events(plan: rss.Plan = PLAN, hold: dict | None = None) -> list[dict]:
    """A history shaped like the real ``state/m1.json`` at the stage-B hold (83 events): the 13a history, its ruling,
    the reopened A1 gate arm, both gates FAIL (recorded receipts), stage B's smoke and round-1 funding with the real
    decisions, the ring-fence, then ``hold`` (default: t15.b.r9.rollouts' lane command exiting 3)."""
    events = pre_amendment_events(plan) + [{"step": "t13.a1.gate-arm", "ruling": {"reason": RULING}}]
    driver = RecordingDriver(plan, FakeFacts(plan), events)
    while driver.item.id != "t15.b.r9.rollouts":
        item = driver.item
        if isinstance(item, rss.Decision):
            event = {"step": item.id, "decision": B_DECISIONS[item.id]}
        elif item.receipt is not None:
            code = rss.GATE_FAIL
            event = {"step": item.id, "exit": code, "evidence": rss.check_receipt(
                item.receipt, json.dumps(gate_document(item.receipt, code)).encode(), code)}
        else:
            event = {"step": item.id, "exit": 0}
        driver._feed(event)
        driver.events.append(event)
    return driver.events + [hold or B_HOLD]


def load_generator(revision: str):
    """``run_search_steps.py`` as committed at ``revision`` (git objects), loaded as a separate module, or None when
    the revision is not reachable."""
    git = shutil.which("git")
    if git is None:
        return None
    done = subprocess.run([git, "-C", str(REPO), "show", f"{revision}:scripts/neural/run_search_steps.py"],
                          capture_output=True)
    if done.returncode != 0:
        return None
    directory = Path(tempfile.mkdtemp(prefix="run-search-generator-"))
    path = directory / "run_search_steps.py"
    path.write_bytes(done.stdout)
    name = f"_run_search_steps_{revision}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "scripts.neural"  # never put the temporary directory on sys.path
    with patch.dict(sys.modules, {name: module}), patch.object(sys, "path", list(sys.path)):
        spec.loader.exec_module(module)
    shutil.rmtree(directory)
    return module


def replay_seen(module, plan, events):
    """Replay ``events`` with ``module``'s driver over fake facts that learn which lanes ran; returns (driver, the
    items it replayed)."""
    facts, seen = FakeFacts(plan), []

    class Recording(module.Driver):
        def _feed(self, event):
            item = self.item
            seen.append(item)
            if getattr(item, "spec", None) is not None and hasattr(item, "commands") and event.get("exit") == 0:
                facts.lane_ran(item.spec)
            return super()._feed(event)

    return Recording(plan, facts, events), seen


class ExtendProgramTests(unittest.TestCase):
    """Task 15a on the pure program: the exit-3 hold of a stage-B rollout lane, its ruling, the ``.x2`` extension in
    the same lane and the batch of all its chunks; nothing else is rulable at exit 3."""

    maxDiff = None
    EXTENSION = {"lane": "b-r9", "missing": ["c-031"], "from_core_h": 158.115307, "to_core_h": 170.990285,
                 "reconciled_cpu_s": 543565.0241773034, "halt": B_HALT}
    TWO_FAILS = {"t13.a1.gate": rss.GATE_FAIL, "t13.a2.gate": rss.GATE_FAIL}

    def facts(self) -> FakeFacts:
        facts = FakeFacts(c_b=62.65311269302845, w_b=2055.4394550323486, spent=108.74022788359694)
        # The 31 chunks b-r9 played before it ran out.
        facts.ran["b-r9"] = [{"lane": "b-r9", "jobs": [{"label": rss.chunk_label(i)} for i in range(31)]}]
        return facts

    def test_pre_amendment_history_replays_to_the_same_hold(self):
        """The real history's shape (83 events) replays to the same steps, specs and decisions as the generator at
        main fe1c065 (Task 13a merged), and the same hold, now a ``Held`` hold a ruling may lift."""
        events = b_hold_events()
        self.assertEqual(len(events), 83)
        driver, seen = replay_seen(rss, PLAN, events)
        held = driver.item
        self.assertIsInstance(held, rss.Held)
        self.assertEqual((held.status, held.reason, held.step, held.lane, held.kind),
                         ("hold", "t15.b.r9.rollouts: command 1 exited 3", "t15.b.r9.rollouts", "b-r9", "exhausted"))
        self.assertEqual([job["label"] for job in held.spec["jobs"]], [rss.chunk_label(i) for i in range(33)])
        self.assertEqual(driver.decide(), [])
        self.assertEqual(driver.events, events)
        old = load_generator("fe1c065")
        if old is None:
            self.skipTest("main fe1c065 is not reachable")
        old_plan = old.Plan(root=PLAN.root, state_dir=PLAN.state_dir, g_run=PLAN.g_run)
        old_driver, old_seen = replay_seen(old, old_plan, events)
        self.assertEqual((type(old_driver.item).__name__, old_driver.item.status, old_driver.item.reason),
                         ("End", "hold", held.reason))
        self.assertEqual([getattr(item, "id", None) for item in old_seen], [getattr(item, "id", None) for item in seen])

        def rendered(item, generator):
            text = json.dumps([item.commands, item.spec, item.lane, item.receipt, item.reopen], default=str)
            return text.replace(str(generator), "<generator>")
        for before, after in zip(old_seen, seen):
            with self.subTest(getattr(after, "id", None)):
                if isinstance(after, rss.Step):
                    self.assertEqual(rendered(before, old.GENERATOR), rendered(after, rss.GENERATOR))

    def test_the_ruling_extends_the_lane_and_the_batch_takes_every_chunk(self):
        facts = self.facts()
        trace, end = drive(facts, {**self.TWO_FAILS, "t15.b.r9.rollouts": (3, 1)},
                           rulings={"t15.b.r9.rollouts": {"reason": EXTEND_RULING, "extension": self.EXTENSION}})
        self.assertEqual(end.status, "complete", end.reason)
        order = ids(trace)
        at = order.index("t15.b.r9.rollouts")
        self.assertEqual(order[at:at + 4], ["t15.b.r9.rollouts", "t15.b.r9.rollouts.x2", "t15.b.r9.admit-batch",
                                            "t15.b.r9.update"])
        held = next(entry.item for entry in trace if isinstance(entry.item, rss.Held))
        self.assertEqual((held.step, held.kind), ("t15.b.r9.rollouts", "exhausted"))
        rollouts, extended = step(trace, "t15.b.r9.rollouts").item, step(trace, "t15.b.r9.rollouts.x2").item
        self.assertIn("a user ruling may extend the lane", rollouts.transitions["3"])
        # The same lane, only the unplayed chunk and the spare, at the ruling's reservation; never admitted again.
        self.assertEqual(extended.spec, {**rollouts.spec, "jobs": rollouts.spec["jobs"][31:]})
        self.assertEqual([job["label"] for job in extended.spec["jobs"]], ["c-031", "c-032"])
        self.assertEqual(extended.lane, {**rollouts.lane, "reservation_core_h": 170.990285})
        self.assertEqual(extended.spec_file, PLAN.spec_file("t15.b.r9.rollouts.x2"))
        self.assertEqual([command[2:] for command in extended.commands],
                         [["reopen", "--step", "t15.b.r9.rollouts.x2", "--phase", phase]
                          for phase in ("open", "lane", "close")])
        self.assertEqual({key: extended.reopen[key] for key in ("kind", "lane", "held_lane", "reason", "missing",
                                                                "from_core_h", "to_core_h", "reservation_core_h",
                                                                "halt")},
                         {"kind": "extend", "lane": "b-r9", "held_lane": "b-r9", "reason": EXTEND_RULING,
                          "missing": ["c-031"], "from_core_h": 158.115307, "to_core_h": 170.990285,
                          "reservation_core_h": 170.990285, "halt": B_HALT})
        self.assertEqual(extended.reopen["schedule"], [rss.chunk_label(i) for i in range(32)])
        self.assertEqual([c[2] for phase in extended.reopen["applies"].values() for c in phase],
                         ["clear-halt", "lane", "close-lane"])
        self.assertFalse(any("admit-lane" in c for command in extended.commands for c in command))
        # admit-batch: all 32 chunks of the one lane b-r9 (31 before the exhaustion, c-031 in the extension).
        admit = step(trace, "t15.b.r9.admit-batch").item.commands[0]
        jobs = admit[admit.index("--jobs") + 1:admit.index("--g-run")]
        self.assertEqual(jobs, [cb.job_id("b-r9", rss.chunk_label(i)) for i in range(32)])
        self.assertNotIn("--replaces", admit)

    def test_nothing_else_is_ruled_at_exit_3(self):
        """Exit 3 at the admission or close command, or of the extension, and exit 3 of another lane step (the
        selection lane, an A rollout round) is a STOP, never a ``Held`` hold."""
        ruling = {"t15.b.r9.rollouts": {"reason": EXTEND_RULING, "extension": self.EXTENSION}}
        for exits in ({"t15.b.r9.rollouts": (3, 2)}, {"t15.b.r9.rollouts": (3, 0)},
                      {"t15.b.r9.rollouts": (3, 1), "t15.b.r9.rollouts.x2": (3, 1)},
                      {"t15.b.r9.selection": (3, 1)}, {"t15.b.r10.update": (3, 1)}):
            with self.subTest(exits):
                facts = self.facts() if exits.get("t15.b.r9.rollouts") == (3, 1) else FakeFacts()
                trace, end = drive(facts, {**self.TWO_FAILS, **exits}, rulings=dict(ruling))
                self.assertEqual(end.status, "hold")
                self.assertNotIsInstance(end, rss.Held)
                self.assertIn("exited 3", end.reason)
        trace, end = drive(FakeFacts(), {"t12.a1.r9.rollouts": (3, 1)})
        self.assertNotIsInstance(end, rss.Held)
        # A ruling without the extension is refused by the program.
        with self.assertRaisesRegex(rss.StepsError, "this lane's extension"):
            drive(self.facts(), {**self.TWO_FAILS, "t15.b.r9.rollouts": (3, 1)},
                  rulings={"t15.b.r9.rollouts": EXTEND_RULING})
        with self.assertRaisesRegex(rss.StepsError, "not its spec's"):
            drive(self.facts(), {**self.TWO_FAILS, "t15.b.r9.rollouts": (3, 1)}, rulings={"t15.b.r9.rollouts": {
                "reason": EXTEND_RULING, "extension": {**self.EXTENSION, "missing": ["c-040"]}}})


class ExtendLedgerTests(unittest.TestCase):
    """Task 15a on a real ledger shaped like the real one at the hold: ``rule`` checks the exhaustion and records the
    extension; ``.x2``'s phases amend the reservation and clear the HALT once, play only the unplayed chunk and close
    the lane."""

    SID = "t15.b.r9.rollouts.x2"
    CHARGE = 543565.0241773034 / 31  # the real lane's reconciled spend, spread over its 31 chunks

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="run-search-extend-")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.state = base / "state"
        self.state.mkdir()
        self.enterContext(patch.object(rss, "_TEST_IO", supervisor_tests.FakeIO(base)))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.plan = rss.Plan(root=REPO, state_dir=self.state, g_run="c" * 40)
        self.path = self.state / cb.LEDGER_NAME
        self.runs = []

    def exhausted(self, *, played=31, failed=(), filler=None, halts=(B_HALT,), halt_file=B_HALT, spare=False,
                  charge=CHARGE):
        """b-r9 admitted at round 1's reservation, ``played`` chunks reconciled (``failed`` labels failed), then the
        supervisor's exhaustion HALT (``halts`` logged; ``halt_file`` the HALT file's reason, None: no file)."""
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            ledger.init(profile="/p", root=str(REPO), authority="extend test")
            if filler:
                ledger.admit_lane("filler", filler)
            ledger.admit_lane("b-r9", 158.115307, stop_censored_at=164, abandon_cpu_s_per_run=90.0)
            labels = [rss.chunk_label(i) for i in range(played)] + (["c-032"] if spare else [])
            for label in labels:
                jid = cb.job_id("b-r9", label)
                ledger.start_job("b-r9", jid, 8, 4200)
                ledger.end_job("b-r9", jid, charge, "failed" if label in failed else "success")
            for reason in halts:
                ledger.halt(reason)
        if halt_file is None:
            (self.state / cb.HALT_NAME).unlink(missing_ok=True)
        else:
            (self.state / cb.HALT_NAME).write_text(json.dumps({"at": "2026-12-11T05:43:44Z", "reason": halt_file}))

    def driver(self, hold: dict | None = None) -> rss.Driver:
        return RecordingDriver(self.plan, FakeFacts(self.plan), b_hold_events(self.plan, hold))

    def snapshot(self) -> dict:
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            return ledger.snapshot()

    def ruled(self) -> rss.Step:
        driver = self.driver()
        event, _ = driver.rule("t15.b.r9.rollouts", EXTEND_RULING)
        self.assertEqual(driver.item.id, self.SID)
        return driver.item

    def test_rule_records_the_extension(self):
        """The real figures: 151.0 core-h reconciled plus c-031's and the spare's 10 core-h bounds: 170.990285."""
        self.exhausted()
        driver = self.driver()
        event, log = driver.rule("t15.b.r9.rollouts", EXTEND_RULING)
        self.assertEqual(event, {"step": "t15.b.r9.rollouts", "ruling": {"reason": EXTEND_RULING, "extension": {
            "lane": "b-r9", "missing": ["c-031"], "from_core_h": 158.115307, "to_core_h": 170.990285,
            "reconciled_cpu_s": rss.cb._cpu_total([self.CHARGE] * 31), "halt": B_HALT}}})
        self.assertEqual(driver.events[-1], event)
        self.assertIn("extends lane b-r9 to 170.990285 core-h", log[0])
        self.assertGreaterEqual(170.990285 * cb.CORE_H_CPU_S, rss.cb._cpu_total([self.CHARGE] * 31) + 72000)
        self.assertEqual((driver.item.id, driver.item.reopen["to_core_h"]), (self.SID, 170.990285))
        # A second ruling on the same hold is refused.
        with self.assertRaisesRegex(rss.StepsError, "already recorded"):
            driver.rule("t15.b.r9.rollouts", EXTEND_RULING)

    def test_rule_refusals(self):
        """Exit 3 for another reason (a failed chunk, the spare played, a second halt, nothing unplayed), a HALT that
        does not match (another reason, none), and exit 3 elsewhere: refused, nothing recorded."""
        other = "an unowned spire-learn-runtime container"
        cases = {
            "another HALT": ({"halt_file": other, "halts": (other,)}, "not its reservation exhaustion alone"),
            "a HALT file of another job": ({"halt_file": B_HALT.replace("c-031", "c-030")}, "exhaustion alone"),
            "no HALT file": ({"halt_file": None}, "HALT None"),
            "a second halt": ({"halts": (B_HALT, other)}, "exhaustion alone"),
            "a failed chunk": ({"failed": ("c-007",)}, "not successful, reconciled chunks"),
            "the spare played": ({"spare": True, "charge": 1000.0}, "not successful, reconciled chunks"),
            "nothing unplayed": ({"played": 32, "halts": (), "charge": 1000.0}, "no unplayed chunk"),
        }
        for name, (setup, pattern) in cases.items():
            with self.subTest(name):
                self.path.unlink(missing_ok=True)
                (self.state / cb.HALT_NAME).unlink(missing_ok=True)
                self.exhausted(**setup)
                driver = self.driver()
                before = list(driver.events)
                with self.assertRaisesRegex(rss.StepsError, pattern):
                    driver.rule("t15.b.r9.rollouts", EXTEND_RULING)
                self.assertEqual(driver.events, before)
                self.assertIsInstance(driver.item, rss.Held)
        self.path.unlink()
        (self.state / cb.HALT_NAME).unlink(missing_ok=True)
        self.exhausted()
        for hold, pattern in (({"command": 0, "exit": 3, "step": "t15.b.r9.rollouts"}, "nor the reservation"),
                              ({"command": 1, "exit": 1, "step": "t15.b.r9.rollouts"}, "nor the reservation")):
            with self.subTest(hold=hold):
                driver = self.driver(hold)
                with self.assertRaisesRegex(rss.StepsError, pattern):
                    driver.rule("t15.b.r9.rollouts", EXTEND_RULING)
        # Exit 3 on a lane step that is not a stage-B rollout round (an evaluation arm's lane).
        driver = RecordingDriver(self.plan, FakeFacts(self.plan),
                                 pre_amendment_events(self.plan, {"command": 1, "exit": 3, "step": "t13.a1.gate-arm"}))
        with self.assertRaisesRegex(rss.StepsError, "nor the reservation exhaustion"):
            driver.rule("t13.a1.gate-arm", EXTEND_RULING)

    def test_open_amends_and_clears_once(self):
        self.exhausted()
        item = self.ruled()
        code, out = rss._reopen_phase(self.plan, item, "open")
        self.assertEqual((code, out["done"]), (0, ["amended b-r9 from 158.115307 to 170.990285 core-h",
                                                   "cleared the HALT"]))
        snap = self.snapshot()
        self.assertEqual(snap["lanes"]["b-r9"]["reservation_core_h"], 170.990285)
        self.assertEqual([{k: v for k, v in e.items() if k != "at"} for e in snap["log"][-2:]],
                         [{"event": rss.AMEND_EVENT, "lane": "b-r9", "from_core_h": 158.115307,
                           "to_core_h": 170.990285, "reason": EXTEND_RULING},
                          {"event": "clear_halt", "reason": EXTEND_RULING, "halt_text": snap["log"][-1]["halt_text"]}])
        self.assertIn(B_HALT, snap["log"][-1]["halt_text"])
        self.assertFalse((self.state / cb.HALT_NAME).exists())
        self.assertEqual(rss._reopen_phase(self.plan, item, "open")[1]["done"], ["nothing: already extended"])
        self.assertEqual(len(self.snapshot()["log"]), len(snap["log"]))

    def test_open_completes_an_interrupted_clear_and_refuses_other_halts(self):
        self.exhausted()
        item = self.ruled()
        real = cb.Ledger.clear_halt

        def clear_then_stop(ledger, reason):
            text = (self.state / cb.HALT_NAME).read_text()
            real(ledger, reason)
            (self.state / cb.HALT_NAME).write_text(text)
            raise RuntimeError("stopped before the unlink")
        with patch.object(cb.Ledger, "clear_halt", clear_then_stop), self.assertRaises(RuntimeError):
            rss._reopen_phase(self.plan, item, "open")
        self.assertEqual(rss._reopen_phase(self.plan, item, "open")[1]["done"], ["completed the interrupted clear"])
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            ledger.halt("lane a2-gate: job a2-gate.c-000.a1 failed (failed)")
        with self.assertRaisesRegex(rss.ReopenStop, "did not leave"):
            rss._reopen_phase(self.plan, item, "open")
        self.assertTrue((self.state / cb.HALT_NAME).exists())

    def test_open_refuses_another_ledger_or_no_room(self):
        """The ledger changed after the ruling (another halt): a STOP, nothing amended. No room under the cap for
        the extension: a ledger refusal (exit 4), nothing amended, the HALT stays."""
        self.exhausted()
        item = self.ruled()
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            ledger.halt("an unowned spire-learn-runtime container")
        with self.assertRaisesRegex(rss.ReopenStop, "granted on another ledger"):
            rss._reopen_phase(self.plan, item, "open")
        self.assertEqual(self.snapshot()["lanes"]["b-r9"]["reservation_core_h"], 158.115307)
        self.path.unlink()
        (self.state / cb.HALT_NAME).unlink()
        self.exhausted(filler=700.0 - 158.115307 - 5.0)
        item = self.ruled()
        with self.assertRaises(cb.BudgetRefused) as refused:
            rss._reopen_phase(self.plan, item, "open")
        self.assertEqual(refused.exception.codes, ["global_cap"])
        self.assertEqual(self.snapshot()["lanes"]["b-r9"]["reservation_core_h"], 158.115307)
        self.assertNotIn(rss.AMEND_EVENT, [e["event"] for e in self.snapshot()["log"]])
        self.assertTrue((self.state / cb.HALT_NAME).exists())

    def supervisor(self, ends: dict, code: int = 0):
        """A stand-in for the gated ``cpu_budget.py lane`` on the extension's spec: books and ends ``ends``, prints the
        supervisor's lane result."""
        def run(command):
            self.runs.append(command)
            with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
                for label, status in ends.items():
                    jid = cb.job_id("b-r9", label)
                    ledger.start_job("b-r9", jid, 8, 4200)
                    ledger.end_job("b-r9", jid, self.CHARGE, status)
            jobs = [{"label": label, "job_id": cb.job_id("b-r9", label), "outcome": status}
                    for label, status in ends.items()]
            return code, json.dumps({"lane": "b-r9", "exit": code, "stop": None, "jobs": jobs, "halted": False})
        return patch.object(rss, "_TEST_RUN_GATED", run)

    def test_lane_plays_only_the_unplayed_chunk_and_close(self):
        self.exhausted()
        item = self.ruled()
        rss._reopen_phase(self.plan, item, "open")
        with self.supervisor({"c-031": "success"}):
            code, out = rss._reopen_phase(self.plan, item, "lane")
        self.assertEqual((code, out["invalid"], len(self.runs)), (0, None, 1))
        self.assertEqual((self.runs[0][2], self.runs[0][-2:]), ("lane", ["--spec", str(self.plan.spec_file(self.SID))]))
        rss.lane_receipt_path(self.plan, self.SID).unlink()  # without the receipt: the 32 chunks' ledger proves it
        self.assertEqual(rss._reopen_phase(self.plan, item, "lane")[1]["derived"],
                         "the lane's full job set succeeded, and no HALT was logged after it started")
        self.assertEqual(rss._reopen_phase(self.plan, item, "close")[1]["done"], "closed")
        snap = self.snapshot()
        self.assertEqual(snap["lanes"]["b-r9"]["status"], "closed")
        self.assertEqual(sorted(jid for jid, job in snap["jobs"].items() if job["lane"] == "b-r9"),
                         [cb.job_id("b-r9", rss.chunk_label(i)) for i in range(32)])

    def reopen_command(self, item: rss.Step, phase: str) -> tuple[int, dict | None, str]:
        """``main(["reopen", "--step", <.x2>, "--phase", phase])`` with this test's plan and ``item`` pending (the
        history, the gated check and the spec write stubbed)."""
        out, err = io.StringIO(), io.StringIO()
        with patch.object(rss, "history_root", contextlib.nullcontext), \
                patch.object(rss, "_driver", return_value=(self.plan, {}, SimpleNamespace(item=item))), \
                patch.object(rss, "check_gated"), patch.object(rss, "_write_spec"), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = rss.main(["reopen", "--step", self.SID, "--phase", phase])
        return code, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()

    def test_rerun_after_close_before_record(self):
        """Fix round 1: the three phases succeeded and the controller stopped before ``record``; ``next`` emits them
        again. Each exits 0 and changes nothing: open reports the amendment and clear done on the closed lane, lane
        returns its receipt without running, close finds the lane closed. A HALT in force still refuses open."""
        self.exhausted()
        item = self.ruled()
        with self.supervisor({"c-031": "success"}):
            for phase in ("open", "lane", "close"):
                self.assertEqual(self.reopen_command(item, phase)[0], 0, phase)
            ledger, receipt = self.path.read_bytes(), rss.lane_receipt_path(self.plan, self.SID).read_bytes()
            outs = {}
            for phase in ("open", "lane", "close"):
                code, outs[phase], err = self.reopen_command(item, phase)
                self.assertEqual(code, 0, f"{phase}: {err}")
        self.assertEqual(outs["open"]["done"], ["nothing: already extended, cleared and closed"])
        self.assertEqual((outs["lane"]["from_receipt"], outs["lane"]["exit"]), (True, 0))
        self.assertEqual(outs["close"]["done"], "already closed")
        self.assertEqual(len(self.runs), 1)
        self.assertEqual((self.path.read_bytes(), rss.lane_receipt_path(self.plan, self.SID).read_bytes()),
                         (ledger, receipt))
        self.assertFalse((self.state / cb.HALT_NAME).exists())
        # A HALT in force after the close (an unrelated one, or the extension's own clear text again) refuses.
        with cb.Ledger.open(self.path, cap_core_h=700.0) as handle:
            handle.halt("lane a2-gate: job a2-gate.c-000.a1 failed (failed)")
        self.assertEqual(self.reopen_command(item, "open")[0], rss.EXIT_STOP)
        (self.state / cb.HALT_NAME).write_text(json.dumps({"reason": B_HALT}))
        self.assertEqual(self.reopen_command(item, "open")[0], rss.EXIT_STOP)
        self.assertTrue((self.state / cb.HALT_NAME).exists())

    def test_a_lane_closed_before_the_clear_is_refused(self):
        self.exhausted()
        item = self.ruled()
        real = cb.Ledger.clear_halt
        with patch.object(cb.Ledger, "clear_halt", side_effect=RuntimeError("stopped before the clear")), \
                self.assertRaises(RuntimeError):
            rss._reopen_phase(self.plan, item, "open")
        self.assertIs(cb.Ledger.clear_halt, real)
        with cb.Ledger.open(self.path, cap_core_h=700.0) as handle:
            handle.close_lane("b-r9")
        with self.assertRaisesRegex(rss.ReopenStop, "closed before this ruling's clear"):
            rss._reopen_phase(self.plan, item, "open")

    def test_lane_keeps_one_replacement_by_the_spare(self):
        """c-031 fails and the spare c-032 plays in its place: the supervisor's exit 0, kept (the batch's
        one-replacement rule); without a receipt it is not proven (exit 2)."""
        self.exhausted()
        item = self.ruled()
        rss._reopen_phase(self.plan, item, "open")
        with self.supervisor({"c-031": "failed", "c-032": "success"}):
            self.assertEqual(rss._reopen_phase(self.plan, item, "lane")[:1], (0,))
        receipt = json.loads(rss.lane_receipt_path(self.plan, self.SID).read_text())
        self.assertEqual((receipt["exit"], receipt["invalid"]), (0, None))
        for outcomes in ({"c-031": "failed", "c-032": "failed"}, {"c-031": "success", "c-032": "success"}):
            with self.subTest(outcomes):
                result = {"lane": "b-r9", "exit": 0, "stop": None, "halted": False,
                          "jobs": [{"job_id": cb.job_id("b-r9", k), "outcome": v} for k, v in outcomes.items()]}
                self.assertIsNotNone(rss._lane_result_problem(item, 0, result))
        rss.lane_receipt_path(self.plan, self.SID).unlink()
        with self.assertRaisesRegex(rss.StepsError, "does not prove an all-success completion"):
            rss._reopen_phase(self.plan, item, "lane")


class ReopenLedgerTests(unittest.TestCase):
    """The open phase on a real ledger (fix round 1 I2): it clears only the held lane's job-failure HALT, keeps any
    other HALT in force, and refuses a ledger the ruling did not leave."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="run-search-reopen-")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.state = base / "state"
        self.state.mkdir()
        self.enterContext(patch.object(rss, "_TEST_IO", supervisor_tests.FakeIO(base)))
        self.plan = rss.Plan(root=base / "root", state_dir=self.state, g_run=G_RUN)
        self.path = self.state / cb.LEDGER_NAME
        self.reopen = {"held_lane": "a1-gate", "lane": "a1-gate-2", "reservation_core_h": 16.0, "reason": RULING}
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            ledger.init(profile="/p", root=str(base / "root"), authority="reopen test")
            ledger.admit_lane("a1-gate", 7.5)
            ledger.start_job("a1-gate", "a1-gate.c-007.a1", 8, 780)
            if "busy" in self._testMethodName:  # a sibling still running when c-007 fails
                ledger.start_job("a1-gate", "a1-gate.c-008.a1", 8, 780)
            ledger.end_job("a1-gate", "a1-gate.c-007.a1", 1363.1, "failed",
                           halt_reason="lane a1-gate: job a1-gate.c-007.a1 failed (failed)")

    def snapshot(self) -> dict:
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            return ledger.snapshot()

    def test_held_lane_failure_is_cleared(self):
        self.assertEqual(rss._reopen_open(self.plan, self.reopen, self.path)[1]["done"],
                         ["closed a1-gate", "cleared the HALT", "admitted a1-gate-2"])
        self.assertFalse((self.state / cb.HALT_NAME).exists())

    def test_unrelated_halt_stays(self):
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            ledger.halt("a supervision HALT: an unowned container")
        with self.assertRaisesRegex(rss.ReopenStop, "not the held lane a1-gate's job failure alone"):
            rss._reopen_open(self.plan, self.reopen, self.path)
        self.assertTrue((self.state / cb.HALT_NAME).exists())
        self.assertNotIn("a1-gate-2", self.snapshot()["lanes"])

    def test_manual_clear_is_refused(self):
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            ledger.clear_halt("someone else's clear")
        with self.assertRaisesRegex(rss.ReopenStop, "HALT present: False"):
            rss._reopen_open(self.plan, self.reopen, self.path)
        self.assertNotIn("a1-gate-2", self.snapshot()["lanes"])

    def test_halt_after_the_clear(self):
        """After this ruling's clear, only the reopened lane's own HALT may stand (its lane phase then reports the
        failure); any other HALT refuses and stays."""
        rss._reopen_open(self.plan, self.reopen, self.path)
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            ledger.halt("lane a1-gate-2: job a1-gate-2.c-003.a1 failed (failed)")
        self.assertEqual(rss._reopen_open(self.plan, self.reopen, self.path)[0], 0)
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            ledger.halt("lane a2-gate: job a2-gate.c-000.a1 failed (failed)")
        with self.assertRaisesRegex(rss.ReopenStop, "is not lane a1-gate-2's"):
            rss._reopen_open(self.plan, self.reopen, self.path)
        self.assertTrue((self.state / cb.HALT_NAME).exists())

    def interrupt_clear(self):
        """``Ledger.clear_halt`` stopped between its durable log write and the unlink: the clear is logged and the
        same HALT file is still in place."""
        real = cb.Ledger.clear_halt

        def clear_then_stop(ledger, reason):
            text = (self.state / cb.HALT_NAME).read_text()
            real(ledger, reason)
            (self.state / cb.HALT_NAME).write_text(text)
            raise RuntimeError("stopped before the unlink")
        return patch.object(cb.Ledger, "clear_halt", clear_then_stop)

    def test_interrupted_clear_is_completed(self):
        with self.interrupt_clear(), self.assertRaisesRegex(RuntimeError, "before the unlink"):
            rss._reopen_open(self.plan, self.reopen, self.path)
        snap = self.snapshot()
        self.assertEqual([e["reason"] for e in snap["log"] if e["event"] == "clear_halt"], [RULING])
        self.assertTrue((self.state / cb.HALT_NAME).exists())
        self.assertNotIn("a1-gate-2", snap["lanes"])
        self.assertEqual(rss._reopen_open(self.plan, self.reopen, self.path)[1]["done"],
                         ["completed the interrupted clear", "admitted a1-gate-2"])
        self.assertFalse((self.state / cb.HALT_NAME).exists())
        self.assertEqual(self.snapshot()["lanes"]["a1-gate-2"]["status"], "open")

    def test_interrupted_clear_then_another_halt_stays(self):
        with self.interrupt_clear(), self.assertRaises(RuntimeError):
            rss._reopen_open(self.plan, self.reopen, self.path)
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            ledger.halt("a supervision HALT: an unowned container")
        with self.assertRaisesRegex(rss.ReopenStop, "did not leave"):
            rss._reopen_open(self.plan, self.reopen, self.path)
        self.assertTrue((self.state / cb.HALT_NAME).exists())
        self.assertNotIn("a1-gate-2", self.snapshot()["lanes"])

    def test_busy_held_lane_and_other_reservation(self):
        with self.assertRaises(cb.BudgetRefused) as refused:
            rss._reopen_open(self.plan, self.reopen, self.path)
        self.assertEqual(refused.exception.codes, ["lane_busy"])
        self.assertTrue((self.state / cb.HALT_NAME).exists())
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            ledger.end_job("a1-gate", "a1-gate.c-008.a1", 10.0, "success")
        rss._reopen_open(self.plan, self.reopen, self.path)
        with self.assertRaisesRegex(rss.ReopenStop, "admitted at 16.0 core-h, not 22.0"):
            rss._reopen_open(self.plan, {**self.reopen, "reservation_core_h": 22.0}, self.path)


class ReopenLaneTests(unittest.TestCase):
    """The lane phase keeps the gated supervisor's real exit (fix round 2): its JSON and exit in a durable receipt a
    rerun returns. Fix round 3: one owner per attempt (a non-blocking lock over the check, the child and the
    publication), a strictly read receipt, and without a receipt only a proven all-success (0); anything else, any
    failure included, is an unrulable hold (exit 2)."""

    SID, LANE = "t13.a1.gate-arm.r2", "a1-gate-2"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="run-search-lane-")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.state = base / "state"
        self.state.mkdir()
        self.plan = rss.Plan(root=base / "root", state_dir=self.state, g_run=G_RUN)
        self.path = self.state / cb.LEDGER_NAME
        command = self.plan.budget("lane", "--spec", self.plan.spec_file(self.SID))
        self.item = rss.Step(self.SID, 13, "a reopened gate arm", [], {}, spec={
            "lane": self.LANE, "jobs": [{"label": "c-000"}, {"label": "c-001"}]},
            reopen={"lane": self.LANE, "applies": {"lane": [command]}})
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            ledger.init(profile="/p", root=str(base / "root"), authority="lane receipt test")
            ledger.admit_lane(self.LANE, 16.0)
        self.runs = []
        self.stderr = self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def supervisor(self, ends: dict, code: int, *, halt: str | None = None, during=None, stdout=None,
                   result=None):
        """A stand-in for the gated ``cpu_budget.py lane``: books and ends the jobs as ``ends`` says, optionally
        writes a HALT, prints its JSON lane result (the supervisor's shape: ``{lane, exit, stop, jobs, halted}``,
        updated by ``result``, or ``stdout`` verbatim) and exits ``code``. ``during`` runs while the child runs."""
        def run(command):
            self.runs.append(command)
            if during is not None:
                during()
            stop = halt
            with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
                for label, status in ends.items():
                    jid = cb.job_id(self.LANE, label)
                    ledger.start_job(self.LANE, jid, 8, 3600)
                    reason = f"lane {self.LANE}: job {jid} failed (failed)" if status == "failed" else None
                    stop = stop or reason
                    ledger.end_job(self.LANE, jid, 0.0 if status == "not_launched" else 500.0, status,
                                   halt_reason=reason)
                if halt is not None:
                    ledger.halt(halt)
            if stdout is not None:
                return code, stdout
            jobs = [{"label": label, "job_id": cb.job_id(self.LANE, label), "kind": "selection-chunk",
                     "outcome": {None: "not_started"}.get(ends.get(label), ends.get(label)),
                     "charge_cpu_s": None if label not in ends else 500.0} for label in ("c-000", "c-001")]
            report = {"lane": self.LANE, "exit": code, "stop": stop, "jobs": jobs,
                      "halted": (self.state / cb.HALT_NAME).exists(), **(result or {})}
            return code, json.dumps(report) + "\n"
        return patch.object(rss, "_TEST_RUN_GATED", run)

    def lane(self) -> tuple[int, dict]:
        return rss._reopen_lane(self.plan, self.item, self.path)

    def derived(self):
        rss.lane_receipt_path(self.plan, self.SID).unlink()  # as if the process stopped before writing it
        return self.lane()

    def assert_unrulable(self, pattern: str):
        with self.assertRaisesRegex(rss.StepsError, pattern) as raised:
            self.derived()
        self.assertIs(type(raised.exception), rss.StepsError)  # an input error, exit 2: never 1, never a STOP 6

    def test_success_receipt_and_derivation(self):
        with self.supervisor({"c-000": "success", "c-001": "success"}, 0):
            code, out = self.lane()
        self.assertEqual((code, out["from_receipt"], out["result"]["exit"]), (0, False, 0))
        self.assertEqual(json.loads(Path(out["receipt"]).read_text())["exit"], 0)
        with self.supervisor({}, 99):
            code, again = self.lane()
        self.assertEqual((code, again["from_receipt"], again["result"], len(self.runs)), (0, True, out["result"], 1))
        self.assertEqual(self.derived()[0], 0)

    def test_exit_4_not_launched(self):
        with self.supervisor({"c-000": "not_launched"}, cb.EXIT_REFUSED):
            self.assertEqual(self.lane()[0], cb.EXIT_REFUSED)
        self.assertEqual(self.lane()[0], cb.EXIT_REFUSED)  # resumed from the receipt
        self.assert_unrulable("does not prove an all-success completion: 1 of 2 jobs ended")

    def test_exit_5_supervision_halt_with_every_job_successful(self):
        with self.supervisor({"c-000": "success", "c-001": "success"}, cb.EXIT_HALTED,
                             halt="an unowned spire-learn-runtime container"):
            self.assertEqual(self.lane()[0], cb.EXIT_HALTED)
        self.assertEqual(self.lane()[0], cb.EXIT_HALTED)
        self.assert_unrulable("HALTs .*supervision|HALTs \\['an unowned")

    def test_single_job_failure_is_rulable_only_through_its_receipt(self):
        with self.supervisor({"c-000": "success", "c-001": "failed"}, cb.EXIT_JOB_FAILED):
            self.assertEqual(self.lane()[0], cb.EXIT_JOB_FAILED)
        self.assertEqual(self.lane()[0], cb.EXIT_JOB_FAILED)  # the receipt's exit 1
        self.assert_unrulable(r"jobs did not succeed: \[\('a1-gate-2.c-001.a1', 'failed'\)\]")  # never inferred

    def test_registration_stops_then_a_running_sibling_fails(self):
        """The supervisor starts c-000, refuses c-001's registration (no HALT for the refusal; the lane keeps that
        first exit, 4) and then reaps c-000 as failed (its HALT): one failure with its own HALT, but not an exit 1.
        Without the receipt this is exit 2, never 1."""
        def run(command):
            self.runs.append(command)
            jid = cb.job_id(self.LANE, "c-000")
            with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
                ledger.start_job(self.LANE, jid, 8, 3600)
                ledger.end_job(self.LANE, jid, 500.0, "failed", halt_reason=f"lane {self.LANE}: job {jid} failed "
                                                                            "(failed)")
            return cb.EXIT_REFUSED, json.dumps({
                "lane": self.LANE, "exit": cb.EXIT_REFUSED, "stop": "refused: global_cap", "halted": True,
                "jobs": [{"label": "c-000", "job_id": jid, "outcome": "failed"},
                         {"label": "c-001", "job_id": cb.job_id(self.LANE, "c-001"), "outcome": "refused"}]}) + "\n"
        with patch.object(rss, "_TEST_RUN_GATED", run):
            self.assertEqual(self.lane()[0], cb.EXIT_REFUSED)
        self.assertEqual(self.lane()[0], cb.EXIT_REFUSED)  # the receipt keeps the real exit
        self.assert_unrulable("1 of 2 jobs ended")

    def test_a_second_invocation_while_the_child_runs_is_busy(self):
        receipt = rss.lane_receipt_path(self.plan, self.SID)
        lock = rss.lane_lock_path(self.plan, self.SID)
        seen = {}

        def second():
            before = sorted(p.name for p in receipt.parent.iterdir())
            with self.assertRaisesRegex(rss.StepsError, "^busy: ") as raised:
                self.lane()
            self.assertIs(type(raised.exception), rss.StepsError)  # exit 2
            # Another process cannot take it either.
            probe = subprocess.run(["python3.12", "-c", "import fcntl, os, sys; fd = os.open(sys.argv[1], os.O_RDWR)\n"
                                    "try:\n fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); print('free')\n"
                                    "except BlockingIOError:\n print('held')", str(lock)],
                                   capture_output=True, text=True, check=True)
            seen.update(probe=probe.stdout.strip(), receipt=receipt.exists(),
                        same=before == sorted(p.name for p in receipt.parent.iterdir()))
        with self.supervisor({"c-000": "success", "c-001": "success"}, 0, during=second):
            code, out = self.lane()
        self.assertEqual(seen, {"probe": "held", "receipt": False, "same": True})  # it wrote nothing
        self.assertEqual((code, len(self.runs)), (0, 1))
        self.assertEqual(json.loads(receipt.read_text())["exit"], 0)  # the owner's exit, published
        self.assertEqual(self.lane()[:1], (0,))  # the lock is released after publication

    def receipt_now(self, text: str | None = None, **changes) -> dict:
        """Run an all-success lane, then replace its receipt by ``text``, or by the receipt with ``changes``."""
        with self.supervisor({"c-000": "success", "c-001": "success"}, 0):
            self.lane()
        receipt = rss.lane_receipt_path(self.plan, self.SID)
        recorded = {**json.loads(receipt.read_text()), **changes}
        receipt.write_text(text if text is not None else json.dumps(recorded))
        return recorded

    def assert_invalid(self, pattern: str):
        with self.assertRaisesRegex(rss.StepsError, "invalid lane receipt .*" + pattern) as raised:
            self.lane()
        self.assertIs(type(raised.exception), rss.StepsError)  # exit 2

    def test_receipt_not_an_object(self):
        self.receipt_now("[0]\n")
        self.assert_invalid("not a JSON object but list")

    def test_receipt_without_result(self):
        recorded = self.receipt_now()
        del recorded["result"]
        rss.lane_receipt_path(self.plan, self.SID).write_text(json.dumps(recorded))
        self.assert_invalid("fields")

    def test_receipt_with_another_argv(self):
        self.receipt_now(argv=[*self.item.reopen["applies"]["lane"][0], "--extra"])
        self.assert_invalid("argv .* not this phase's")

    def test_receipt_unparseable_or_bad_exit(self):
        recorded = self.receipt_now("{")
        self.assert_invalid("unreadable")
        rss.lane_receipt_path(self.plan, self.SID).write_text(json.dumps({**recorded, "exit": True}))
        self.assert_invalid("exit True is not an int")
        rss.lane_receipt_path(self.plan, self.SID).write_text(json.dumps({**recorded, "child_exit": 1.0}))
        self.assert_invalid("child_exit 1.0 is not an int")

    # -- fix round 4: the exit domain and the supervisor's own report ----------------------------------------------

    def fresh(self):
        """Back to an unrun lane: no receipt, no booking of the lane's jobs (a new ledger), no HALT."""
        rss.lane_receipt_path(self.plan, self.SID).unlink(missing_ok=True)
        (self.state / cb.HALT_NAME).unlink(missing_ok=True)
        self.path.unlink()
        for name in (cb.LEDGER_NAME + ".lock",):
            (self.state / name).unlink(missing_ok=True)
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            ledger.init(profile="/p", root=str(self.plan.root), authority="lane receipt test")
            ledger.admit_lane(self.LANE, 16.0)

    def assert_published_as_2(self, pattern: str) -> dict:
        """The child's exit is not a consistent supervisor report: the receipt is published with exit 2 and the
        reason, the phase returns 2, and every rerun returns 2 from the receipt without running the child again."""
        code, out = self.lane()
        recorded = json.loads(rss.lane_receipt_path(self.plan, self.SID).read_text())
        self.assertEqual((code, out["exit"], recorded["exit"]), (rss.EXIT_ERROR,) * 3)
        self.assertRegex(recorded["invalid"], pattern)
        self.assertEqual(out["invalid"], recorded["invalid"])
        runs = len(self.runs)
        with self.supervisor({}, 0):
            again = self.lane()
        self.assertEqual((again[0], again[1]["from_receipt"], len(self.runs)), (rss.EXIT_ERROR, True, runs))
        return recorded

    def test_an_exit_outside_the_supervisors_lane_exits_is_2(self):
        """Exit 257 (the shell would see 1) or a signal's negative exit: published as 2."""
        for code in (257, 7, -9):
            with self.subTest(code=code):
                self.fresh()
                with self.supervisor({"c-000": "success", "c-001": "failed"}, code, result={"exit": code}):
                    recorded = self.assert_published_as_2(r"exit -?\d+ is not one of the gated supervisor's lane "
                                                          r"exits \[0, 1, 2, 3, 4, 5, 6\]")
                self.assertEqual(recorded["child_exit"], code)

    def test_exit_1_contradicted_by_the_supervisors_report_is_2(self):
        jid = cb.job_id(self.LANE, "c-001")
        cases = {
            "nested exit 5": ({"exit": 5}, "says exit 5"),
            "a supervision stop": ({"stop": "an unowned spire-learn-runtime container; " +
                                    f"lane {self.LANE}: job {jid} failed (failed)"}, "is not job .* failure"),
            "another lane": ({"lane": "a1-gate"}, "for lane 'a1-gate'"),
            "no HALT reported": ({"halted": False}, "does not report its HALT"),
            "two failures": ({"jobs": [{"label": label, "job_id": cb.job_id(self.LANE, label), "outcome": "failed"}
                                       for label in ("c-000", "c-001")]}, "not a single job failure"),
            "a held sibling": ({"jobs": [{"label": "c-000", "job_id": cb.job_id(self.LANE, "c-000"),
                                          "outcome": "held"}, {"label": "c-001", "job_id": jid,
                                                               "outcome": "failed"}]}, "not a single job failure"),
            "a not-launched job": ({"stop": f"lane {self.LANE}: job {jid} failed (not_launched)",
                                    "jobs": [{"label": "c-000", "job_id": cb.job_id(self.LANE, "c-000"),
                                              "outcome": "success"}, {"label": "c-001", "job_id": jid,
                                                                       "outcome": "not_launched"}]},
                                   "not a single job failure"),
            "a missing job": ({"jobs": [{"label": "c-001", "job_id": jid, "outcome": "failed"}]}, "lists 1 jobs"),
            "no jobs field": ({"jobs": None}, "malformed jobs"),
        }
        for name, (changes, pattern) in cases.items():
            with self.subTest(name):
                self.fresh()
                with self.supervisor({"c-000": "success", "c-001": "failed"}, cb.EXIT_JOB_FAILED, result=changes):
                    self.assert_published_as_2(pattern)
        # The consistent report of one failure is the rulable exit 1, from the run and from the receipt.
        self.fresh()
        with self.supervisor({"c-000": "success", "c-001": "failed"}, cb.EXIT_JOB_FAILED):
            self.assertEqual(self.lane()[0], cb.EXIT_JOB_FAILED)
        self.assertEqual(self.lane()[:1], (cb.EXIT_JOB_FAILED,))

    def test_a_crashed_supervisor_exiting_1_is_2(self):
        """A traceback (Python's exit 1) with empty, partial or non-object stdout: published as 2, never 1."""
        for stdout in ("", '{"lane": "a1-gate-2", "exit": ', "[1]\n", '{"unparsed_stdout": ""}'):
            with self.subTest(stdout=stdout):
                self.fresh()
                with self.supervisor({"c-000": "success"}, cb.EXIT_JOB_FAILED, stdout=stdout):
                    self.assert_published_as_2("exit 1 with|exit 1 without")

    def test_other_exits_must_match_their_report(self):
        for code, ends, changes in ((0, {"c-000": "success", "c-001": "success"}, {"exit": 1}),
                                    (0, {"c-000": "success", "c-001": "failed"}, {"stop": None}),
                                    (cb.EXIT_HALTED, {"c-000": "success"}, {"exit": 0}),
                                    (cb.EXIT_LANE_EXHAUSTED, {}, None)):
            with self.subTest(code=code, changes=changes):
                self.fresh()
                stdout = "" if changes is None else None
                with self.supervisor(ends, code, result=changes, stdout=stdout):
                    self.assert_published_as_2(f"exit {code}")
        # The gated CLI's usage error and budget refusal print no result: they are kept as they are (not rulable).
        for code in (cb.EXIT_USAGE, cb.EXIT_REFUSED):
            with self.subTest(code=code):
                self.fresh()
                with self.supervisor({}, code, stdout=""):
                    self.assertEqual(self.lane()[0], code)
                self.assertEqual(self.lane()[0], code)
                self.assertIsNone(json.loads(rss.lane_receipt_path(self.plan, self.SID).read_text())["invalid"])

    def test_a_reportless_exit_4_needs_empty_stdout(self):
        """Fix round 5: exit 4 passes without a report only with empty stdout. Non-empty stdout that is not the
        supervisor's report (text, a JSON fragment, even the receipt's own empty-stdout marker) is published as 2."""
        for stdout in ("refused: global_cap\n", "{", "null\n", '{"unparsed_stdout": ""}', " "):
            with self.subTest(stdout=stdout):
                self.fresh()
                with self.supervisor({}, cb.EXIT_REFUSED, stdout=stdout):
                    recorded = self.assert_published_as_2("exit 4 with|exit 4 without")
                self.assertEqual((recorded["child_exit"], recorded["result"]), (cb.EXIT_REFUSED,
                                 {"unparsed_stdout": stdout} if stdout != "null\n" else None))
        self.fresh()
        with self.supervisor({}, cb.EXIT_REFUSED, stdout=""):
            self.assertEqual(self.lane()[0], cb.EXIT_REFUSED)
        self.assertEqual(self.lane()[0], cb.EXIT_REFUSED)  # and from the receipt

    def test_a_success_report_under_halt_is_2(self):
        """Fix round 5: the supervisor samples HALT after choosing its exit, so a full success can report ``halted:
        true`` (an unrelated HALT at the end). Exit 0 needs ``halted`` to be ``false`` exactly: a halted, missing or
        non-bool ``halted`` is published as 2, and is 2 again on reread; a receipt edited to claim 0 for it is
        invalid."""
        everything = {"c-000": "success", "c-001": "success"}
        for changes, pattern in ((None, "reports halted True"), ({"halted": None}, "reports halted None"),
                                 ({"halted": 0}, "reports halted 0"), ({"halted": "false"}, "reports halted 'false'")):
            with self.subTest(changes=changes):
                self.fresh()
                halt = "an unowned spire-learn-runtime container" if changes is None else None
                with self.supervisor(everything, 0, halt=halt, result={"stop": None, **(changes or {})}):
                    recorded = self.assert_published_as_2(pattern)
                self.assertEqual(recorded["child_exit"], 0)
        self.fresh()
        with self.supervisor(everything, 0, result={"stop": None}):
            code, out = self.lane()
        self.assertEqual((code, out["result"]["halted"]), (0, False))
        receipt = rss.lane_receipt_path(self.plan, self.SID)
        published = json.loads(receipt.read_text())
        report = dict(published["result"])
        del report["halted"]
        for result in ({**published["result"], "halted": True}, report):
            receipt.write_text(json.dumps({**published, "result": result}))
            self.assert_invalid("exit 0 for an invalid child result .*reports halted")

    def main_lane(self, ends: dict, code: int, **kwargs) -> tuple[int, str, str]:
        """``main(["reopen", ..., "--phase", "lane"])`` through ``cmd_reopen`` and the lane phase, with this test's
        plan and reopened step as the pending item (the history, the gated check and the spec write stubbed)."""
        out, err = io.StringIO(), io.StringIO()
        driver = SimpleNamespace(item=self.item)
        with self.supervisor(ends, code, **kwargs), \
                patch.object(rss, "history_root", contextlib.nullcontext), \
                patch.object(rss, "_driver", return_value=(self.plan, {}, driver)), \
                patch.object(rss, "check_gated"), patch.object(rss, "_write_spec"), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = rss.main(["reopen", "--step", self.SID, "--phase", "lane"])
        return result, out.getvalue(), err.getvalue()

    def test_the_command_keeps_validated_exits_3_and_5(self):
        """Fix round 5: the full ``reopen --phase lane`` command returns the supervisor's validated exit 3 or 5 (holds
        in the step table, not rulable) with its one JSON document and the nested result, and again from the
        receipt."""
        for code, ends, halt in ((cb.EXIT_LANE_EXHAUSTED, {"c-000": "success"}, "lane a1-gate-2 is at its "
                                  "reservation"), (cb.EXIT_HALTED, {"c-000": "success", "c-001": "success"},
                                                   "an unowned spire-learn-runtime container")):
            with self.subTest(code=code):
                self.fresh()
                for again in (False, True):
                    exit_code, stdout, err = self.main_lane(ends, code, halt=halt)
                    self.assertEqual(exit_code, code, err)
                    document = json.loads(stdout)
                    self.assertEqual((document["phase"], document["exit"], document["child_exit"],
                                      document["invalid"], document["from_receipt"]), ("lane", code, code, None, again))
                    self.assertEqual((document["result"]["exit"], document["result"]["stop"]), (code, halt))
                    self.assertEqual(document["result"], json.loads(rss.lane_receipt_path(
                        self.plan, self.SID).read_text())["result"])
        # Exit 1 and 0 pass the same way; an invalid child exit is 2 with its document.
        self.fresh()
        self.assertEqual(self.main_lane({"c-000": "success", "c-001": "failed"}, cb.EXIT_JOB_FAILED)[0],
                         cb.EXIT_JOB_FAILED)
        self.fresh()
        exit_code, stdout, _ = self.main_lane({}, cb.EXIT_JOB_FAILED, stdout="")
        self.assertEqual((exit_code, json.loads(stdout)["child_exit"]), (rss.EXIT_ERROR, cb.EXIT_JOB_FAILED))

    def test_a_tampered_receipt_cannot_become_1(self):
        """A receipt published as 2 stays 2: turning its exit into 1, with or without clearing its reason, is an
        invalid receipt; so is a receipt whose exit 1 the supervisor's report contradicts, or exit 257."""
        with self.supervisor({"c-000": "success"}, cb.EXIT_JOB_FAILED, stdout=""):
            self.assertEqual(self.lane()[0], rss.EXIT_ERROR)
        receipt = rss.lane_receipt_path(self.plan, self.SID)
        published = json.loads(receipt.read_text())
        for changes, pattern in (({"exit": 1}, "exit 1 for an invalid child result"),
                                 ({"exit": 1, "invalid": None}, "exit 1 for an invalid child result")):
            receipt.write_text(json.dumps({**published, **changes}))
            self.assert_invalid(pattern)
        report = {"lane": self.LANE, "exit": 5, "stop": "x", "jobs": [], "halted": True}
        for changes, pattern in (({"child_exit": 1, "exit": 1, "invalid": None, "result": report},
                                  "exit 1 for an invalid child result .*says exit 5"),
                                 ({"child_exit": 257, "exit": 257, "invalid": None, "result": {**report, "exit": 257}},
                                  "exit 257 for an invalid child result"),
                                 ({"child_exit": 4, "exit": 2, "invalid": "x", "result": {"unparsed_stdout": ""}},
                                  "exit 2 and invalid 'x' for a consistent child exit 4")):
            receipt.write_text(json.dumps({**published, **changes}))
            self.assert_invalid(pattern)

    # -- fix round 4: the gated child holds the attempt's lock -----------------------------------------------------

    WRAPPER = """if True:
        import json, sys
        from pathlib import Path
        sys.path[:0] = json.loads(sys.argv[1])
        from scripts.neural import cpu_budget as cb
        from scripts.neural import run_search_steps as rss
        state, sid, lane, child, g_run, inherit = (Path(sys.argv[2]), sys.argv[3], sys.argv[4],
                                                   json.loads(sys.argv[5]), sys.argv[6], sys.argv[7])
        if inherit == "no":  # the control: the pre-fix-4 spawn, without the lock descriptor
            run_gated = rss._run_gated
            rss._run_gated = lambda command, lock_fd=None: run_gated(command)
        plan = rss.Plan(root=state.parent / "root", state_dir=state, g_run=g_run)
        item = rss.Step(sid, 13, "wrapper", [], {}, spec={"lane": lane, "jobs": [{"label": "c-000"}]},
                        reopen={"lane": lane, "applies": {"lane": [child]}})
        rss._reopen_lane(plan, item, state / cb.LEDGER_NAME)
    """
    CHILD = ("import os, pathlib, sys, time\n"
             "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\n"
             "deadline = time.monotonic() + 60\n"
             "while not pathlib.Path(sys.argv[2]).exists() and time.monotonic() < deadline:\n"
             "    time.sleep(0.02)\n")

    def lock_free(self) -> bool:
        fd = os.open(rss.lane_lock_path(self.plan, self.SID), os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
        finally:
            os.close(fd)

    def kill_the_wrapper_while_its_child_runs(self, inherit: str) -> tuple[Path, int]:
        """A wrapper runs the lane phase with a stand-in gated child that books nothing; the wrapper is SIGKILLed
        once the child has started. Returns the child's release file and its pid."""
        scratch = Path(tempfile.mkdtemp(prefix="lane-wrapper-", dir=self.state.parent))
        started, release = scratch / "started", scratch / "release"
        child = ["python3.12", "-c", self.CHILD, str(started), str(release)]
        self.addCleanup(release.touch)
        with open(scratch / "wrapper.err", "w") as err:
            wrapper = subprocess.Popen(
                ["python3.12", "-c", self.WRAPPER, json.dumps([str(REPO / "src"), str(REPO)]), str(self.state),
                 self.SID, self.LANE, json.dumps(child), G_RUN, inherit], stdout=subprocess.DEVNULL, stderr=err)
        deadline = time.monotonic() + 30
        while not (started.exists() and started.read_text()) and wrapper.poll() is None:
            self.assertLess(time.monotonic(), deadline, "the stand-in child never started")
            time.sleep(0.02)
        self.assertIsNone(wrapper.poll(), (scratch / "wrapper.err").read_text())
        wrapper.kill()
        self.assertEqual(wrapper.wait(timeout=30), -signal.SIGKILL)
        pid = int(started.read_text())
        os.kill(pid, 0)  # the child outlived its wrapper
        return release, pid

    def test_the_gated_child_holds_the_lock_after_its_wrapper_dies(self):
        """The wrapper dies before its child booked anything: the attempt looks idle in the ledger, but a second
        wrapper is busy (exit 2), runs nothing and writes nothing, while that child lives; once it exits, the lock
        is free (no receipt: the next call runs the lane)."""
        release, _ = self.kill_the_wrapper_while_its_child_runs("yes")
        receipt = rss.lane_receipt_path(self.plan, self.SID)
        with cb.Ledger.open(self.path, cap_core_h=700.0) as ledger:
            self.assertEqual(ledger.snapshot()["jobs"], {})  # nothing booked: only the lock tells it is live
        with self.supervisor({"c-000": "success", "c-001": "success"}, 0):
            with self.assertRaisesRegex(rss.StepsError, "^busy: .*or its gated child") as raised:
                self.lane()
        self.assertIs(type(raised.exception), rss.StepsError)  # exit 2
        self.assertEqual((self.runs, receipt.exists(), self.lock_free()), ([], False, False))
        release.touch()
        deadline = time.monotonic() + 30
        while not self.lock_free():
            self.assertLess(time.monotonic(), deadline, "the child never released the lock")
            time.sleep(0.02)
        with self.supervisor({"c-000": "success", "c-001": "success"}, 0):
            self.assertEqual(self.lane()[0], 0)
        self.assertEqual(len(self.runs), 1)

    def test_without_the_inherited_lock_the_attempt_looks_idle(self):
        """The control: a child spawned without the descriptor leaves the lock free once its wrapper dies."""
        self.kill_the_wrapper_while_its_child_runs("no")
        self.assertTrue(self.lock_free())

    def test_an_unexpected_crash_of_a_phase_is_exit_2(self):
        """Never the rulable exit 1: a crash in the reopen command is a named exit 2."""
        empty = self.state / "empty"
        empty.mkdir()
        stderr = io.StringIO()
        with patch.object(nr, "_TEST_STATE_DIR", empty), \
                patch.object(rss, "cmd_reopen", side_effect=KeyError("result")), \
                contextlib.redirect_stderr(stderr):
            code = rss.main(["reopen", "--step", self.SID, "--phase", "lane"])
        self.assertEqual(code, rss.EXIT_ERROR)
        self.assertIn("the reopen lane phase failed unexpectedly: KeyError", stderr.getvalue())

    def test_the_whole_reopen_command_is_guarded(self):
        """Fix round 4: the guard covers the history's root binding and everything after parsing. An unexpected
        exception anywhere is exit 2; a ``ReopenStop`` stays 6, a ledger refusal 4, and an exit outside the phases'
        own is 2."""
        def run(*patches) -> tuple[int, str]:
            stderr = io.StringIO()
            with contextlib.ExitStack() as stack:
                for target in patches:
                    stack.enter_context(target)
                stack.enter_context(contextlib.redirect_stderr(stderr))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                code = rss.main(["reopen", "--step", self.SID, "--phase", "lane"])
            return code, stderr.getvalue()
        argv_seen = []
        code, err = run(patch.object(nr, "state_directory", side_effect=RuntimeError("root lookup")),
                        patch.object(rss, "cmd_reopen", side_effect=lambda *a: argv_seen.append(a)))
        self.assertEqual((code, argv_seen), (rss.EXIT_ERROR, []))
        self.assertIn("the reopen lane phase failed unexpectedly: RuntimeError: root lookup", err)
        (self.state / "state").mkdir(exist_ok=True)
        rss.m1_path(self.state).write_text("{}")
        root = patch.object(nr, "_TEST_STATE_DIR", self.state)
        code, err = run(root, patch.object(rss, "load_history", side_effect=RuntimeError("history")))
        self.assertEqual(code, rss.EXIT_ERROR)
        self.assertIn("RuntimeError: history", err)
        code, err = run(root, patch.object(rss, "load_history", return_value={"root": str(self.plan.root)}),
                        patch.object(rss, "bind_root", side_effect=TypeError("bind")))
        self.assertEqual(code, rss.EXIT_ERROR)
        self.assertIn("TypeError: bind", err)
        free = patch.object(rss, "history_root", contextlib.nullcontext)
        for effect, expected in ((rss.ReopenStop("an unrelated HALT"), rss.EXIT_STOP),
                                 (lambda *a: (cb.EXIT_REFUSED, {"refused": ["halt"]}), cb.EXIT_REFUSED),
                                 (lambda *a: (257, {}), rss.EXIT_ERROR),
                                 (lambda *a: (True, {}), rss.EXIT_ERROR),
                                 (lambda *a: (cb.EXIT_JOB_FAILED, {"exit": 1}), cb.EXIT_JOB_FAILED),
                                 (KeyError("x"), rss.EXIT_ERROR)):
            with self.subTest(effect=effect):
                self.assertEqual(run(free, patch.object(rss, "cmd_reopen", side_effect=effect))[0], expected)

    def test_partial_success_holds(self):
        with self.supervisor({"c-000": "success"}, cb.EXIT_LANE_EXHAUSTED):
            self.assertEqual(self.lane()[0], cb.EXIT_LANE_EXHAUSTED)
        self.assert_unrulable("1 of 2 jobs ended")

    def test_child_stdout_is_captured_once(self):
        """The real subprocess path: the child's stdout JSON is returned, not printed; its exit is kept."""
        code, out = rss._run_gated(["python3.12", "-c", "import json, sys; print(json.dumps({'exit': 3})); "
                                    "sys.exit(3)"])
        self.assertEqual((code, json.loads(out)), (3, {"exit": 3}))


REAL_HOST_FACTS = rss.HostFacts


class PinnedFacts(FakeFacts):
    """Fake replay evidence, except the configs: hashed as the real host evidence does (G_RUN-pinned)."""

    def config_sha(self, name: str) -> str:
        return REAL_HOST_FACTS.config_sha(self, name)


class RecordUnderDriftTests(unittest.TestCase):
    """``record`` after the gated checkout drifted (fix round 2 I1): completed steps replay from the configs pinned
    at G_RUN (git objects), never the working tree, so a tracked config gone after drift does not stop the record."""

    def git(self, *argv) -> str:
        return subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@t", *argv],
                              capture_output=True, text=True, check=True).stdout.strip()

    def setUp(self):
        if shutil.which("git") is None:
            self.skipTest("git is not available")
        temporary = tempfile.TemporaryDirectory(prefix="run-search-drift-")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.state = base / "root", base / "state"
        self.state.mkdir()
        for path in rss.CONFIGS.values():
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / path, self.root / path)
        self.git("init", "-q")
        self.git("add", ".")
        self.git("commit", "-q", "-m", "G_RUN")
        self.g_run = self.git("rev-parse", "HEAD")
        self.enterContext(patch.object(ei, "_TEST_ROOT", self.root))
        self.enterContext(patch.object(nr, "_TEST_STATE_DIR", self.state))
        self.enterContext(patch.object(rss, "_TEST_IO", supervisor_tests.FakeIO(base)))
        self.enterContext(patch.object(rss, "Driver", RecordingDriver))
        self.enterContext(patch.object(rss, "HostFacts", PinnedFacts))
        with cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=700.0) as ledger:
            ledger.init(profile="/p", root=str(self.root), authority="record under drift test")
        self.plan = rss.Plan(root=self.root, state_dir=self.state, g_run=self.g_run)
        rss._save_history(self.plan, {"schema": rss.M1_SCHEMA, "g_run": self.g_run, "root": str(self.root)},
                          pre_amendment_events(self.plan)[:-1])
        # Drift: a new commit deletes the smoke config that t11.smoke-a.update and t11.smoke-a.admit-policy used.
        self.git("rm", "-q", str(rss.CONFIGS["smoke"]))
        self.git("commit", "-q", "-m", "drift")
        self.assertFalse((self.root / rss.CONFIGS["smoke"]).exists())

    def test_record_appends_the_exit(self):
        index = (self.root / ".git/index").stat().st_mtime_ns
        out = rss.cmd_record("t13.a1.gate-arm", 1, 1)
        self.assertEqual(out["recorded"], {"command": 1, "exit": 1, "step": "t13.a1.gate-arm"})
        events = rss.load_history(self.state)["events"]
        self.assertEqual((len(events), events[-1]), (69, out["recorded"]))
        self.assertEqual((self.root / ".git/index").stat().st_mtime_ns, index)  # read only
        self.assertFalse((self.root / ".git/index.lock").exists())
        # The pinned bytes are G_RUN's.
        self.assertEqual(rss.pinned_blob(self.root, self.g_run, rss.CONFIGS["smoke"]),
                         (REPO / rss.CONFIGS["smoke"]).read_bytes())

    def test_the_live_file_would_have_stopped_it(self):
        """The control: hashing the working tree, as before, fails on the missing config."""
        with patch.object(REAL_HOST_FACTS, "config_sha",
                          lambda facts, name: rss._sha256(facts.plan.config(name).read_bytes())):
            with self.assertRaises(FileNotFoundError):
                rss.cmd_record("t13.a1.gate-arm", 1, 1)
        self.assertEqual(len(rss.load_history(self.state)["events"]), 68)

class ConcurrentRulingTests(unittest.TestCase):
    """Two rulings on the same held attempt from two writers (fix round 1 I3): the history lock serializes load,
    transition and save, so one is refused and the winner's reason stays."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="run-search-rulings-")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.state = base / "root", base / "state"
        self.root.mkdir()
        self.state.mkdir()
        self.enterContext(patch.object(ei, "_TEST_ROOT", self.root))
        self.enterContext(patch.object(nr, "_TEST_STATE_DIR", self.state))
        self.enterContext(patch.object(rss, "_TEST_IO", supervisor_tests.FakeIO(base)))
        # The real driver and history; fake host evidence for the replay (no registry in this sandbox).
        self.enterContext(patch.object(rss, "Driver", RecordingDriver))
        self.enterContext(patch.object(rss, "HostFacts", FakeFacts))
        with cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=700.0) as ledger:
            ledger.init(profile="/p", root=str(self.root), authority="concurrent rulings test")
        plan = rss.Plan(root=self.root, state_dir=self.state, g_run=G_RUN)
        rss._save_history(plan, {"schema": rss.M1_SCHEMA, "g_run": G_RUN, "root": str(self.root)},
                          pre_amendment_events(plan))

    def race(self) -> dict:
        """Ruling A pauses between its transition and its save (up to 1 s, or until ruling B has finished); ruling B
        starts while A is paused."""
        a_saving, b_done = threading.Event(), threading.Event()
        real_save = rss._save_history
        results = {}

        def save(plan, history, events):
            if threading.current_thread().name == "A":
                a_saving.set()
                b_done.wait(1.0)
            real_save(plan, history, events)

        def rule(name, reason):
            try:
                results[name] = rss.cmd_rule("t13.a1.gate-arm", reason)
            except rss.StepsError as error:
                results[name] = error
            finally:
                if name == "B":
                    b_done.set()

        with patch.object(rss, "_save_history", save):
            a = threading.Thread(target=rule, args=("A", "ruling A"), name="A")
            a.start()
            self.assertTrue(a_saving.wait(10))
            b = threading.Thread(target=rule, args=("B", "ruling B"), name="B")
            b.start()
            a.join(10)
            b.join(10)
        return results

    def rulings(self) -> list:
        return [e for e in rss.load_history(self.state)["events"] if "ruling" in e]

    def test_one_of_two_concurrent_rulings_is_refused(self):
        results = self.race()
        self.assertEqual(results["A"]["next"], "t13.a1.gate-arm.r2")
        self.assertIsInstance(results["B"], rss.StepsError)
        self.assertIn("already recorded", str(results["B"]))
        self.assertEqual(self.rulings(), [{"step": "t13.a1.gate-arm", "ruling": {"reason": "ruling A"}}])

    def test_without_the_lock_both_would_succeed(self):
        """The control: with the lock removed the same race lets both succeed, and A's save loses B's reason."""
        with patch.object(rss, "history_lock", lambda state_dir: contextlib.nullcontext()):
            results = self.race()
        self.assertEqual((results["A"]["next"], results["B"]["next"]), ("t13.a1.gate-arm.r2", "t13.a1.gate-arm.r2"))
        self.assertEqual(self.rulings(), [{"step": "t13.a1.gate-arm", "ruling": {"reason": "ruling A"}}])

def step_of(trace, step_id: str) -> rss.Step:
    return step(trace, step_id).item


# -- budget arithmetic -------------------------------------------------------------------------------------------------

class BudgetTests(unittest.TestCase):
    def ledger_dir(self) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def round_completes(self, reservation: float, *, chunks: int, chunk_cpu_s: float, cpus: float, timeout: float,
                        failed: int) -> bool:
        """Book a rollout round on the real ledger, serially: ``chunks`` chunks (chunk ``failed`` charged at its bound)
        and then the spare. Returns whether every start passed the lane rule."""
        state = self.ledger_dir()
        clock = supervisor_tests.FakeClock()
        with cb.Ledger.open(state / cb.LEDGER_NAME, cap_core_h=700.0, clock=clock) as ledger:
            ledger.init(profile="/p", root="/r", authority="test")
            ledger.admit_lane("round", reservation)
            labels = [f"c-{i:03d}" for i in range(chunks)] + [f"c-{chunks:03d}"]
            for i, label in enumerate(labels):
                jid = cb.job_id("round", label)
                try:
                    ledger.start_job("round", jid, cpus, timeout)
                except cb.BudgetRefused:
                    return False
                charge = cb.job_bound(cpus, timeout) if i == failed else chunk_cpu_s
                ledger.end_job("round", jid, charge, "failed" if i == failed else "success")
        return True

    def test_lane_reservations_last_launch(self):
        """Spec §8: a stage-A round at P14's 4.4 s per run, chunk 7 failed at its bound, completes its spare within
        24 core-h (63 x 256 x 4.4 / 3600 + 2 x 2.00 = 23.71) but not within 23; a B round at c = 69 and T_B = 4,500
        with one failure completes within R_B = 173.4."""
        a = dict(chunks=64, chunk_cpu_s=256 * 4.4, cpus=8, timeout=600, failed=7)
        self.assertTrue(self.round_completes(rss.RESERVATIONS["a-round"], **a))
        self.assertFalse(self.round_completes(23.0, **a))
        self.assertAlmostEqual(63 * 256 * 4.4 / 3600 + 2 * rss.bound_core_h(8, 600), 23.712, places=3)
        r = rss.r_b(69.0, 4500)
        self.assertAlmostEqual(r, 173.44, places=6)
        self.assertEqual(round(r, 1), 173.4)
        b = dict(chunks=32, chunk_cpu_s=256 * 69.0, cpus=8, timeout=4500, failed=7)
        self.assertTrue(self.round_completes(rss.ceil_core_h(r), **b))
        self.assertFalse(self.round_completes(173.0, **b))
        self.assertAlmostEqual(rss.bound_core_h(8, 4500), 10.6667, places=4)

    def test_b_funding_formulas(self):
        """Spec §5 at T_B 4,500 and reconciled 152, with F = 16 + 22 = 38 (the 2026-12-10 ruling): c_B 65.6 passes the
        round-1 check at 700 and 65.7 does not (a STOP without C1's raise; with it, a single raise to 750); at 750,
        72.9 raises and 73.0 STOPs. The round-j check gives short B; b-gate and final-cand are admitted before the
        first B rollout lane."""
        def verdict(c, *, spent=152.0, j=1, cap=700.0, raised=False, raised_cap=750.0):
            need = rss.funding_need(spent, j, rss.r_b(c, 4500), rss.PRODUCTION)
            return rss.funding_verdict(need, cap=cap, raised=raised, raised_cap=raised_cap, j=j)

        self.assertEqual(rss.F, rss.RESERVATIONS["gate"] + rss.RESERVATIONS["final"])
        self.assertAlmostEqual(rss.funding_need(152.0, 1, 172.0), 152 + 3 * 176 + 38)
        self.assertEqual(verdict(65.6), "pass")
        self.assertEqual(verdict(65.7, raised_cap=700.0), "stop")  # 700 only: a budget STOP
        self.assertEqual(verdict(65.7), "raise")  # C1: fails at 700, passes at 750
        self.assertEqual(verdict(65.7, cap=750.0, raised=True), "pass")
        self.assertEqual(verdict(72.9), "raise")
        self.assertEqual(verdict(73.0), "stop")
        self.assertEqual(verdict(73.0, cap=750.0, raised=True), "stop")
        # The last-launch term binds at 65.6; the 10% term above c = 71.44.
        self.assertGreater(256 * 31 * 65.6 / 3600 + 2 * rss.bound_core_h(8, 4500), 1.1 * 8192 * 65.6 / 3600)
        self.assertEqual(rss.r_b(73.0, 4500), 1.1 * 8192 * 73.0 / 3600)
        # Round j: (4 - j) rounds left; failing at both caps is short B, never a STOP.
        self.assertEqual(verdict(69.0, spent=300.0, j=2), "pass")
        self.assertEqual(verdict(69.0, spent=400.0, j=2), "short")
        self.assertEqual(verdict(69.0, spent=560.0, j=3), "short")
        self.assertEqual(verdict(69.0, spent=480.0, j=3), "pass")
        self.assertEqual(verdict(69.0, spent=520.0, j=3), "raise")
        self.assertEqual(verdict(69.0, spent=520.0, j=3, cap=750.0, raised=True), "pass")
        self.assertEqual(verdict(69.0, spent=600.0, j=3, cap=750.0, raised=True), "short")
        self.assertEqual(rss.t_b(2100.0), 4200)
        self.assertEqual(rss.t_b(2101.0), 4500)
        # Through the program: the ring-fence before the first B rollout lane; the recorded figures.
        two_fails = {"t13.a1.gate": rss.GATE_FAIL, "t13.a2.gate": rss.GATE_FAIL}
        for c_b, expected in ((65.6, "pass"), (65.7, "raise"), (73.0, "stop")):
            with self.subTest(c_b=c_b):
                trace, end = drive(FakeFacts(c_b=c_b, w_b=2250.0, spent=152.0), two_fails)
                fund = step(trace, "t15.fund.r1").value
                self.assertEqual((fund["verdict"], fund["T_B"]), (expected, 4500))
                self.assertEqual(fund["reservation_core_h"], rss.ceil_core_h(rss.r_b(c_b, 4500)))
                if expected == "stop":
                    self.assertEqual(end.status, "hold")
                    self.assertNotIn("t15.ring-fence", ids(trace))
                    continue
                order = ids(trace)
                self.assertLess(order.index("t15.ring-fence"), order.index("t15.b.r9.rollouts"))
                fence = step(trace, "t15.ring-fence").item.commands
                self.assertEqual([c[c.index("--name") + 1] for c in fence], ["b-gate", "final-cand"])
                self.assertEqual([c[c.index("--reservation") + 1] for c in fence], ["16", "22"])
                self.assertEqual(("t15.fund.r1.set-cap" in order), expected == "raise")
                if expected == "raise":
                    self.assertLess(order.index("t15.route"), order.index("t15.fund.r1.set-cap"))
                admit = step(trace, "t15.b.r9.rollouts").item.commands[0]
                self.assertEqual(float(admit[admit.index("--reservation") + 1]), fund["reservation_core_h"])
        # The round-2 and round-3 checks use the measured rate of the completed B rounds with the 2026-12-11 ruling's
        # 15% headroom (Task 15a): c = 1.15 x c_meas, in R_B and in the check, and the lane books that R_B.
        self.assertEqual(rss.B_C_HEADROOM, 1.15)
        trace, _ = drive(FakeFacts(c_b=60.0, c_meas={9: 61.0, 10: 62.0}), two_fails)
        for j, k, c_meas in ((2, 10, 61.0), (3, 11, 61.5)):
            with self.subTest(round=j):
                fund = step(trace, f"t15.fund.r{j}").value
                self.assertEqual((fund["c_meas"], fund["headroom"]), (c_meas, 1.15))
                self.assertEqual(fund["c"], 1.15 * c_meas)
                self.assertEqual(fund["R_B"], rss.r_b(1.15 * c_meas, fund["T_B"]))
                self.assertEqual(fund["reservation_core_h"], rss.ceil_core_h(fund["R_B"]))
                self.assertEqual(fund["need_core_h"], rss.funding_need(fund["spent_core_h"], j,
                                                                        fund["reservation_core_h"]))
                admit = step(trace, f"t15.b.r{k}.rollouts").item.commands[0]
                self.assertEqual(float(admit[admit.index("--reservation") + 1]), fund["reservation_core_h"])
        self.assertNotIn("c_meas", step(trace, "t15.fund.r1").value)  # round 1 stays at the smoke's c_B
        # 1.15 x c_meas decides the verdict: at 750 (raised) and 360 core-h spent, c_meas 64.0 would pass round 2
        # without the headroom; with it, the round is short.
        self.assertEqual(verdict(64.0, spent=360.0, j=2, cap=750.0, raised=True), "pass")
        self.assertEqual(verdict(1.15 * 64.0, spent=360.0, j=2, cap=750.0, raised=True), "short")
        facts = FakeFacts(c_b=60.0, c_meas={9: 64.0}, spent={2: 360.0}, cap=750.0)
        facts.raised = True
        trace, _ = drive(facts, two_fails)
        self.assertEqual([step(trace, f"t15.fund.r{j}").value["spent_core_h"] for j in (1, 2)], [152.0, 360.0])
        self.assertEqual(step(trace, "t15.fund.r2").value["verdict"], "short")
        self.assertNotIn("t15.b.r10.rollouts", ids(trace))


# -- rendered production commands against their real parsers -----------------------------------------------------

class RenderedCommandTests(unittest.TestCase):
    def test_production_rendered_commands_parse(self):
        """One rendered command of every production kind parses with its real parser (the runner's, then the
        entry's), and its output satisfies the entry's root rule."""
        plan = rss.Plan(root=REPO, state_dir=Path("/state"), g_run="c" * 40)
        header = {"root": str(REPO), "profile": str(REPO / "configs/neural/gym-1.2.9/runtime.json"),
                  "authority": "rendered command test"}
        policy = plan.policy_dir("a1-u9", "a1-u9.update.a1")
        identity = "e" * 64
        cases = {
            "rollout": rss.rollout_spec(plan, "a1-r10", round_index=10, parent_dir=policy, parent_sha="b" * 64,
                                        search=None, chunks=64, stop_censored_at=328),
            "B rollout": rss.rollout_spec(plan, "b-r9", round_index=9, parent_dir=plan.p, parent_sha=PSHA,
                                          search=identity, chunks=32, timeout=4500, stop_censored_at=164,
                                          abandon=90.0),
            "update": rss.lane_spec("a1-u10", [rss.pg_job(
                plan, parent_dir=policy, parent_sha="b" * 64, batch_seq=7, config="a1", config_sha="d" * 64,
                round_index=10, search=None, timeout=1200)]),
            "B update": rss.lane_spec("b-u9", [rss.pg_job(
                plan, parent_dir=plan.p, parent_sha=PSHA, batch_seq=9, config="b-wins", config_sha="d" * 64,
                round_index=9, search=identity, timeout=600)]),
            "smoke update": rss.lane_spec("smoke-a", [rss.pg_job(
                plan, parent_dir=plan.p, parent_sha=PSHA, batch_seq=3, config="smoke", config_sha="d" * 64,
                round_index=62, search=None, timeout=1200, scope="smoke")]),
            "selection": rss.eval_spec(plan, "a1-s10", panel="selection-256", policy_dir=policy,
                                       policy_sha="b" * 64, search=None),
            "gate selection": rss.eval_spec(plan, "a1-gate", panel="selection-256", policy_dir=policy,
                                            policy_sha="b" * 64, search=identity),
            "final": rss.eval_spec(plan, "final-cand", panel="final-512", policy_dir=policy, policy_sha="b" * 64,
                                   search=identity),
            "gated selector": rss.selectors_spec(plan),
            "check": rss.boss_check_spec(plan),
        }
        seen = set()
        for name, spec in cases.items():
            for job_ in (spec["jobs"][0], spec["jobs"][-1]):
                with self.subTest(name, label=job_["label"]):
                    prepared = cb.Prepared(cb.JobSpec.from_json(job_, spec["lane"]), header)
                    seen.add(job_["kind"])
                    runner = rc.build_parser().parse_args(prepared.runner_argv[2:])
                    self.assertEqual((runner.entry, runner.output, runner.cpus, runner.timeout),
                                     (job_["entry"], str(prepared.job_dir), float(job_["cpus"]),
                                      float(job_["timeout"])))
                    job_dir = rc._output_path(REPO, Path(runner.output))
                    entry_args = runner.entry_args[1:] if runner.entry_args[:1] == ["--"] else runner.entry_args
                    self.assertEqual(entry_args, prepared.entry_argv)
                    kind = job_["kind"]
                    if kind in ("rollout-chunk", "selection-chunk", "final-chunk"):
                        args = full.build_parser().parse_args(entry_args)
                        output = (REPO / args.output).resolve()
                        self.assertTrue(output.is_relative_to(REPO / full.OUTPUT_ROOT))
                        self.assertEqual(output, job_dir / "run")
                        self.assertEqual(args.combat_player.kind if hasattr(args.combat_player, "kind")
                                         else "student", "student")
                        self.assertEqual(args.noncombat_player.sample, kind == "rollout-chunk")
                        self.assertEqual(args.search_player is not None, "--search-player" in entry_args)
                        if args.search_player is not None:
                            self.assertEqual(args.teachers, REPO / rss.TEACHERS)
                            self.assertTrue(args.teachers.is_file())
                    elif kind == "pg-update":
                        parser = pg_entry.build_parser()
                        args = parser.parse_args(entry_args)
                        pg_entry.check_route(parser, args, "gym-1.2.9", None)
                        self.assertTrue(args.output.is_absolute())
                        self.assertEqual(args.output, job_dir / "policy")
                        self.assertTrue(args.output.is_relative_to(plan.a / "run-decisions/gym-1.2.9/run-search"))
                        with patch.dict(os.environ, {"SPIRE_LEARN_RUNNER_OUTPUT": str(job_dir)}):
                            _check_output(args.output)
                        self.assertTrue(args.config.is_file())
                        self.assertEqual(args.reference, str(plan.p))
                        for flag in nr.PG_INPUT_FLAGS:
                            self.assertEqual(len(cb._flag_values(entry_args, (flag,))), 1, flag)
                        self.assertEqual(args.batch_scope, "smoke" if name == "smoke update" else None)
                        self.assertEqual(args.search_identity,
                                         str(plan.identity_file) if name == "B update" else "none")
                    elif kind == "gated-selector":
                        self.assertEqual(entry_args, job_["args"])
                        self.assertIn(entry_args[0], cb.native_suites())
                        self.assertIn(f"{cb.NATIVE_INTEGRATION_ENV}=1", prepared.runner_argv)
                    elif kind == "check":
                        args = boss_rows_check.build_parser().parse_args(entry_args)
                        self.assertEqual(args.out, job_dir / "check.json")
                        self.assertTrue(job_dir.is_relative_to(plan.a / "run-search-checks"))
                        self.assertEqual(args.policy_sha, PSHA)
                        self.assertEqual(len(args.rollouts), 16)
        self.assertEqual(seen, {"rollout-chunk", "pg-update", "selection-chunk", "final-chunk", "gated-selector",
                                "check"})
        # boss-init (C16): rendered only when its entry exists. Task 3 gave TRAINED, so Task 3b was skipped and the
        # entry does not exist: the kind is not applicable to this run.
        entry = REPO / "scripts/neural/boss_row_init_entry.py"
        self.assertFalse(entry.exists(), "boss_row_init_entry.py now exists: render and parse its command here")
        self.assertIsNone(cb.KINDS["boss-init"].entry)


class HostCommandTests(unittest.TestCase):
    """Every host command line the controller runs (fix round 1 C1) starts from a clean shell: no ``PYTHONPATH``, a
    working directory outside the checkout."""

    PARSERS = {"cpu_budget.py": cb._build_parser, "native_registry.py": nr.build_parser,
               "run_gates.py": run_gates.build_parser, "run_search_steps.py": rss.build_parser}

    def emitted(self, plan: rss.Plan = PLAN) -> list[list[str]]:
        """Every command the program emits on the A-pass and B paths (with a raise, a short B and a one-arm final),
        with the A-pass gate arm held and reopened under a ruling (Task 13a), plus the controller's own loop
        (``init``, ``next``, ``record``, ``rule``, ``status``)."""
        commands = [plan.steps("init", "--g-run", "c" * 40), plan.steps("next"), plan.steps("status"),
                    plan.steps("record", "--step", "t11.checks", "--exit", "0"),
                    plan.steps("rule", "--step", "t13.a1.gate-arm", "--reason", RULING)]
        two_fails = {"t13.a1.gate": rss.GATE_FAIL, "t13.a2.gate": rss.GATE_FAIL}
        for exits, facts in (({"t13.a1.gate-arm": (1, 1)}, FakeFacts(plan)),
                             ({**two_fails, "t16.final-base.admit-lane": rss.EXIT_NO_ROOM},
                              FakeFacts(plan, c_b=69.0, c_meas={9: 69.0, 10: 69.0})),
                             (two_fails, FakeFacts(plan, spent={1: 152.0, 3: 690.0}))):
            trace, end = drive(facts, exits, plan, rulings={"t13.a1.gate-arm": RULING})
            self.assertEqual(end.status, "complete", end.reason)
            for entry in trace:
                if isinstance(entry.item, rss.Step):
                    described = rss.describe(entry.item, plan, rss.Ctx())
                    self.assertEqual([shlex.split(line) for line in described["shell"]], described["commands"])
                    commands += described["commands"]
                    if entry.item.reopen is not None:  # the gated operations its phases apply
                        commands += [c for phase in entry.item.reopen["applies"].values() for c in phase]
                elif isinstance(entry.item, rss.Held):
                    commands.append(shlex.split(rss.describe(entry.item, plan, rss.Ctx())["end"]["ruling"]["command"]))
        return commands

    def test_emitted_commands_parse_and_start_in_a_clean_shell(self):
        commands = self.emitted()
        verbs = {}
        for command in commands:
            self.assertEqual(command[0], "python3.12")
            script = Path(command[1])
            self.assertTrue(script.is_absolute() and script.is_file(), script)
            self.assertEqual(script.parent, REPO / "scripts/neural")
            # The full argument vector parses with the script's own parser.
            args = self.PARSERS[script.name]().parse_args(command[2:])
            self.assertEqual(getattr(args, "command"), command[2])
            verbs.setdefault((command[1], command[2]), command)
        self.assertEqual({(Path(script).name, verb) for script, verb in verbs}, {
            ("cpu_budget.py", verb) for verb in ("admit-lane", "lane", "close-lane", "set-stage-b-routed", "set-cap",
                                                 "clear-halt")
        } | {("native_registry.py", verb) for verb in ("admit-arm", "admit-batch", "admit-policy")} | {
            ("run_gates.py", "pair"), ("run_gates.py", "stage2-round")} | {
            ("run_search_steps.py", verb) for verb in ("init", "next", "status", "record", "rule", "reopen",
                                                       "search-identity", "replay", "admit-final-base")})
        with tempfile.TemporaryDirectory() as elsewhere:
            env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
            for (script, verb), command in sorted(verbs.items()):
                with self.subTest(script=Path(script).name, verb=verb):
                    # Each distinct (script, verb) starts: its imports resolve and its verb's parser answers --help.
                    shell = f"cd {shlex.quote(elsewhere)} && env -u PYTHONPATH {shlex.join(command[:3])} --help"
                    done = subprocess.run(["bash", "-c", shell], env=env, capture_output=True, text=True, timeout=120)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertIn("usage:", done.stdout)
                    self.assertNotIn("Traceback", done.stderr)

    def test_gated_scripts_and_the_running_generator(self):
        """Task 13a: with the gated root elsewhere (``$G``), every container and admission command calls the gated
        root's host scripts and every generator subcommand the running generator."""
        gated = Path("/gated")
        commands = self.emitted(rss.Plan(root=gated, state_dir=Path("/state"), g_run="c" * 40))
        scripts = {}
        for command in commands:
            scripts.setdefault(Path(command[1]).name, set()).add(Path(command[1]))
        self.assertEqual(scripts, {"cpu_budget.py": {gated / "scripts/neural/cpu_budget.py"},
                                   "native_registry.py": {gated / "scripts/neural/native_registry.py"},
                                   "run_gates.py": {gated / "scripts/neural/run_gates.py"},
                                   "run_search_steps.py": {rss.GENERATOR}})


# M1's G_RUN: $G stays detached here for the rest of M1, and its host scripts run every emitted command but the
# generator's own (Task 13a).
G_RUN_REVISION = "3319f3d52e72fe22d3188bb190afeba5327778a5"
# Run inside G_RUN's export: its own cpu_budget, native_registry and run_gates parse every command, load and render
# every lane spec (the ruling's 3600 s and 16/22 core-h included).
G_RUN_CHECK = r"""
import json, sys
from pathlib import Path
tree, commands = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
sys.path[:0] = [str(tree / "src"), str(tree)]
from scripts.neural import cpu_budget as cb, native_registry as nr, run_gates
modules = (cb, nr, run_gates)
assert all(Path(m.__file__).resolve().is_relative_to(tree) for m in modules), [m.__file__ for m in modules]
parsers = {"cpu_budget.py": cb._build_parser, "native_registry.py": nr.build_parser,
           "run_gates.py": run_gates.build_parser}
header = {"root": str(tree), "profile": str(tree / "configs/neural/gym-1.2.9/runtime.json"), "authority": "check"}
seen = {"verbs": set(), "timeouts": set(), "reservations": set(), "jobs": 0}
for command in commands:
    name = Path(command[1]).name
    args = parsers[name]().parse_args(command[2:])
    assert args.command == command[2], command
    seen["verbs"].add(f"{name} {command[2]}")
    if name == "cpu_budget.py" and command[2] == "admit-lane":
        seen["reservations"].add(args.reservation)
    if name == "cpu_budget.py" and command[2] == "lane":
        lane, specs, spare, options = cb.load_lane_spec(args.spec, args.lane)
        for spec in specs + ([spare] if spare else []):
            prepared = cb.Prepared(spec, header)
            assert prepared.runner_argv[prepared.runner_argv.index("--timeout") + 1] == cb._fmt(spec.timeout)
            seen["timeouts"].add(spec.timeout)
            seen["jobs"] += 1
print(json.dumps({key: sorted(value) if isinstance(value, set) else value for key, value in seen.items()}))
"""


class GRunHostScriptsTests(unittest.TestCase):
    """$G's G_RUN copies of the host scripts accept every command the amended generator emits (Task 13a): the
    scripts are exported from the G_RUN commit's own objects (the test skips if the commit is not reachable), then
    G_RUN's parsers and lane-spec loader take every emitted command and spec, and G_RUN's supervisor CLI runs the
    reopened step's ledger commands in the emitted order after a lane failure."""

    def export(self, *paths: str) -> Path:
        git = shutil.which("git")
        if git is None or subprocess.run([git, "-C", str(REPO), "cat-file", "-e", f"{G_RUN_REVISION}^{{commit}}"],
                                         capture_output=True).returncode != 0:
            self.skipTest(f"G_RUN {G_RUN_REVISION} is not reachable from {REPO}")
        temporary = tempfile.TemporaryDirectory(prefix="run-search-g-run-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        tree = self.base / "g"
        archive = subprocess.run([git, "-C", str(REPO), "archive", "--format=tar", G_RUN_REVISION, "scripts/neural",
                                  "src", *paths], capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tree, filter="data")
        return tree

    def assert_g_run_supervisor(self, tree: Path) -> None:
        """The exported tree's ``cpu_budget.py`` is G_RUN's own, byte for byte, so these tests exercise G_RUN's
        supervisor. From DISTILL-10X M1 on, the host module is a backward-compatible superset of it (the second cap
        raise, the ``recipe-eval`` kind), no longer the same bytes; the rest of each test is the compatibility check,
        since G_RUN's code loads ledgers that the host module amended."""
        pinned = subprocess.run([shutil.which("git"), "-C", str(REPO), "show",
                                 f"{G_RUN_REVISION}:scripts/neural/cpu_budget.py"],
                                capture_output=True, check=True).stdout
        self.assertEqual((tree / "scripts/neural/cpu_budget.py").read_bytes(), pinned)

    def run_python(self, *argv, cwd: Path) -> subprocess.CompletedProcess:
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        return subprocess.run(["python3.12", "-B", *map(str, argv)], cwd=cwd, env=env, capture_output=True,
                              text=True, timeout=120)

    def test_g_run_scripts_accept_the_emitted_commands(self):
        tree = self.export()
        state = self.base / "state"
        plan = rss.Plan(root=tree, state_dir=state, g_run=G_RUN_REVISION)
        identity = "e" * 64
        two_fails = {"t13.a1.gate": rss.GATE_FAIL, "t13.a2.gate": rss.GATE_FAIL}
        commands, reopened = [], {}
        for exits, facts, rulings in (
                ({"t13.a1.gate-arm": (1, 1)}, FakeFacts(plan), {"t13.a1.gate-arm": RULING}),
                ({**two_fails, "t15.b.gate-arm": (1, 0), "t16.final-cand": (1, 0)},
                 FakeFacts(plan, c_b=69.0, c_meas={9: 69.0, 10: 69.0}),
                 {"t15.b.gate-arm": RULING, "t16.final-cand": RULING}),
                ({**two_fails, "t16.final-base.admit-lane": rss.EXIT_NO_ROOM}, FakeFacts(plan), {})):
            trace, end = drive(facts, exits, plan, rulings=rulings)
            self.assertEqual(end.status, "complete", end.reason)
            for entry in trace:
                item = entry.item
                if not isinstance(item, rss.Step):
                    continue
                if item.spec is not None:
                    item.spec_file.parent.mkdir(parents=True, exist_ok=True)
                    item.spec_file.write_text(json.dumps(item.spec))
                if ".r2" in item.id:
                    reopened[item.id] = item.reopen["applies"]
                for command in item.commands + [c for phase in (item.reopen or {}).get("applies", {}).values()
                                                for c in phase]:
                    if Path(command[1]) == rss.GENERATOR:
                        continue  # the running generator's own subcommand (tested against its own parser)
                    self.assertTrue(Path(command[1]).is_relative_to(tree / "scripts/neural"), command)
                    self.assertTrue(Path(command[1]).is_file(), command)
                    commands.append(command)
        self.assertEqual(sorted(reopened), ["t13.a1.gate-arm.r2", "t15.b.gate-arm.r2", "t16.final-cand.r2"])
        listing = self.base / "commands.json"
        listing.write_text(json.dumps(commands))
        checker = self.base / "check" / "g_run_check.py"
        checker.parent.mkdir()
        checker.write_text(G_RUN_CHECK)
        done = self.run_python(checker, tree, listing, cwd=self.base)
        self.assertEqual(done.returncode, 0, done.stderr)
        seen = json.loads(done.stdout)
        self.assertEqual(set(seen["timeouts"]), {120.0, 600.0, 780.0, 1200.0, 3600.0, float(rss.t_b(2100.0)), 4500.0})
        self.assertTrue({16.0, 22.0, 7.5} <= set(seen["reservations"]))
        self.assertIn("cpu_budget.py clear-halt", seen["verbs"])
        self.assertGreater(seen["jobs"], 1000)
        # The reopen phases apply the ledger operations in process, through the generator's own cpu_budget module.
        self.assert_g_run_supervisor(tree)

        # G_RUN's supervisor CLI after a gate lane's job failed (reconciled, HALT written): the reopened step's ledger
        # commands as emitted, in order, then admission refused before the HALT is cleared (why that order).
        script = tree / "scripts/neural/cpu_budget.py"
        init = self.run_python(script, "init", "--state-dir", state, "--cap", "700", "--profile",
                               tree / "configs/neural/gym-1.2.9/runtime.json", "--root", tree, "--authority",
                               "Task 13a interface check", cwd=self.base)
        self.assertEqual(init.returncode, 0, init.stderr)
        failed = self.run_python("-c", (
            "import sys; from pathlib import Path; sys.path[:0] = [sys.argv[1] + '/src', sys.argv[1]]\n"
            "from scripts.neural import cpu_budget as cb\n"
            "with cb.Ledger.open(Path(sys.argv[2]) / cb.LEDGER_NAME, cap_core_h=700.0) as ledger:\n"
            "    ledger.admit_lane('a1-gate', 7.5)\n"
            "    ledger.start_job('a1-gate', 'a1-gate.c-007.a1', 8, 780)\n"
            "    ledger.end_job('a1-gate', 'a1-gate.c-007.a1', 1363.1, 'failed',\n"
            "                   halt_reason='a1-gate.c-007.a1 failed')\n"
        ), tree, state, cwd=self.base)
        self.assertEqual(failed.returncode, 0, failed.stderr)
        self.assertTrue((state / cb.HALT_NAME).exists())
        applies = reopened["t13.a1.gate-arm.r2"]
        (close_old, clear, admit), (close_new,) = applies["open"], applies["close"]
        refused = self.run_python(*admit[1:], cwd=self.base)
        self.assertEqual(refused.returncode, cb.EXIT_REFUSED, refused.stderr)
        self.assertIn("halt", refused.stderr)
        for command in (close_old, clear, admit, close_new):
            with self.subTest(command[2]):
                done = self.run_python(*command[1:], cwd=self.base)
                self.assertEqual(done.returncode, 0, done.stderr)
        self.assertFalse((state / cb.HALT_NAME).exists())
        with cb.Ledger.open(state / cb.LEDGER_NAME, cap_core_h=700.0) as ledger:
            snap = ledger.snapshot()
        self.assertEqual({name: (lane["status"], lane["reservation_core_h"]) for name, lane in snap["lanes"].items()},
                         {"a1-gate": ("closed", 7.5), "a1-gate-2": ("closed", 16.0)})
        self.assertEqual([e["event"] for e in snap["log"]][-4:], ["close_lane", "clear_halt", "admit_lane",
                                                                 "close_lane"])


    def test_g_run_runs_an_extended_lane(self):
        """Task 15a: G_RUN's own ``cpu_budget.py`` (exported, with its own supervisor test harness and fake runner)
        exhausts a rollout lane at its last chunk (exit 3, HALT); this generator's ``.x2`` open phase amends the
        reservation and clears the HALT; then G_RUN's code loads the amended ledger, reports a consistent status,
        runs ``lane`` on the extension's spec (only the unplayed chunk and the spare) and closes the lane."""
        tree = self.export("tests/__init__.py", "tests/unit/__init__.py", "tests/unit/test_cpu_budget_supervisor.py",
                           "tests/fixtures/run-search")
        self.assert_g_run_supervisor(tree)
        state = self.base / "state"
        state.mkdir()
        spec = {"lane": "b-r9", "spare": "c-002", "parallel": 1, "stop_censored_at": 164,
                "abandon_cpu_s_per_run": 90.0, "jobs": [
                    {"label": rss.chunk_label(i), "kind": "rollout-chunk", "scope": "production", "cpus": 8,
                     "timeout": 600, "entry": "full_run_entry.py",
                     "args": supervisor_tests.gameplay_args(f"{i * 256}:256"), "expect": {"round": 9}}
                    for i in range(3)]}
        (self.base / "lane.json").write_text(json.dumps(spec))
        script = self.base / "check" / "g_run_lane.py"
        script.parent.mkdir()
        script.write_text(G_RUN_LANE)

        def g_run(phase: str, spec_path: Path) -> dict:
            done = self.run_python(script, tree, self.base, phase, spec_path, cwd=self.base)
            self.assertEqual(done.returncode, 0, done.stderr)
            return json.loads(done.stdout)

        exhausted = g_run("exhaust", self.base / "lane.json")
        self.assertEqual(exhausted["lane"][0], cb.EXIT_LANE_EXHAUSTED)
        self.assertEqual([(j["label"], j["outcome"]) for j in exhausted["lane"][1]["jobs"]],
                         [("c-000", "success"), ("c-001", "refused_lane_exhausted")])
        # This generator's extension, on the ledger G_RUN's code wrote.
        plan = rss.Plan(root=tree, state_dir=state, g_run=G_RUN_REVISION)
        extension = rss.lane_extension(plan, "b-r9", spec)
        self.assertEqual((extension["missing"], extension["from_core_h"]), (["c-001"], 2.5))
        self.assertEqual(extension["to_core_h"], rss.ceil_core_h((extension["reconciled_cpu_s"] + 2 * 7200) / 3600))
        item = rss.M1(plan, FakeFacts(plan), rss.Ctx()).extend_step("t15.b.r9.rollouts.x2", 15, "extension", spec,
                                                                     extension, EXTEND_RULING)
        with patch.object(rss, "_TEST_IO", supervisor_tests.FakeIO(self.base / "io")):
            self.assertEqual(rss._reopen_phase(plan, item, "open")[1]["done"],
                             [f"amended b-r9 from 2.5 to {extension['to_core_h']} core-h", "cleared the HALT"])
        rss._write_spec(item)
        played = g_run("play", item.spec_file)
        before, after = played["status"]
        self.assertTrue(before["consistent"])
        self.assertEqual((before["halt"], before["lanes"]["b-r9"]["reservation_core_h"]),
                         (None, extension["to_core_h"]))
        code, result = played["lane"]
        self.assertEqual((code, result["stop"], result["halted"]), (0, None, False))
        self.assertEqual([(j["label"], j["outcome"]) for j in result["jobs"]], [("c-001", "success")])
        self.assertEqual(played["close"], 0)
        self.assertTrue(after["consistent"])
        self.assertEqual((after["lanes"]["b-r9"]["status"], after["lanes"]["b-r9"]["reservation_core_h"]),
                         ("closed", extension["to_core_h"]))
        self.assertEqual(sorted(after["bookings"]), ["b-r9.c-000.a1", "b-r9.c-001.a1"])


G_RUN_LANE = r"""
import contextlib, io, json, sys
from pathlib import Path
tree, base, phase, spec = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path[:0] = [str(tree / "src"), str(tree)]
from scripts.neural import cpu_budget as cb
from tests.unit import test_cpu_budget_supervisor as harness
assert all(Path(m.__file__).resolve().is_relative_to(tree) for m in (cb, harness))
state = base / "state"
summary = {"run/summary.json": {"aggregates": {"runs": 256, "censored": {}}}}
fake = harness.FakeIO(base / "io", scenarios={"c-000": {"run_s": 500.0, "cpu_rate": 4.0, "outputs": summary},
                                              "c-001": {"outputs": summary}, "c-002": {"outputs": summary}})


def cli(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cb.main([argv[0], "--state-dir", str(state), *argv[1:]], io=fake)
    return code, json.loads(out.getvalue()) if out.getvalue() else None


report = {}
if phase == "exhaust":
    (base / "repo").mkdir()
    assert cli("init", "--profile", str(base / "repo/configs/neural/gym-1.2.9/runtime.json"), "--root",
               str(base / "repo"), "--authority", "Task 15a G_RUN check")[0] == 0
    assert cli("admit-lane", "--name", "b-r9", "--reservation", "2.5", "--stop-censored-at", "164",
               "--abandon-cpu-s-per-run", "90")[0] == 0
    report["lane"] = cli("lane", "--spec", spec)
else:
    before = cli("status")[1]
    report["lane"] = cli("lane", "--spec", spec)
    report["close"] = cli("close-lane", "--name", "b-r9")[0]
    report["status"] = [before, cli("status")[1]]
print(json.dumps(report))
"""


# -- the P11 determinism replay (C12) ---------------------------------------------------------------------------------

def replay_rows(count: int = 8, changes: dict | None = None) -> list[dict]:
    changes = changes or {}
    rows = []
    for index in range(count):
        row = {"index": index, "seed": 1000 + index, "floors_reached": 20, "terminal_reason": "death",
               "censored": False, "censor_reason": None}
        row.update(changes.get(index, {}))
        rows.append(row)
    return rows


class ReplayTests(unittest.TestCase):
    def test_replay_equal_join(self):
        code, report = rss.replay(replay_rows(), replay_rows(), replay_rows(), replay_rows())
        self.assertEqual((code, report["status"]), (0, "PASS"))
        self.assertEqual((report["r0-sel"]["pairs"], report["r0-sel"]["differences"]), (8, []))

    def test_replay_r0_difference_is_stop(self):
        for change in ({"floors_reached": 21}, {"terminal_reason": "heart_victory"},
                       {"censored": True, "censor_reason": "run_cap"}, {"censor_detail": {"group": "x"}}):
            with self.subTest(change):
                code, report = rss.replay(replay_rows(changes={3: change}), replay_rows(), replay_rows(), replay_rows())
                self.assertEqual((code, report["status"]), (rss.EXIT_STOP, "STOP"))
                self.assertEqual([d["index"] for d in report["r0-sel"]["differences"]], [3])

    def test_replay_base_difference_reported_only(self):
        code, report = rss.replay(replay_rows(), replay_rows(), replay_rows(changes={5: {"floors_reached": 9}}),
                                  replay_rows())
        self.assertEqual((code, report["status"]), (0, "PASS"))
        self.assertTrue(report["base-search"]["reported_only"])
        self.assertEqual(report["base-search"]["differences"][0]["fields"], ["floors_reached"])

    def test_replay_missing_or_extra_pair_is_error(self):
        cases = {"missing": (replay_rows(7), replay_rows()), "extra": (replay_rows(9), replay_rows()),
                 "another seed": (replay_rows(changes={2: {"seed": 7}}), replay_rows()),
                 "twice": (replay_rows() + replay_rows(1), replay_rows())}
        for name, (new, old) in cases.items():
            for side in ("r0", "base"):
                with self.subTest(name, side=side), self.assertRaises(rss.ReplayError):
                    if side == "r0":
                        rss.replay(new, old, replay_rows(), replay_rows())
                    else:
                        rss.replay(replay_rows(), replay_rows(), new, old)


class ReplayProvenanceTests(unittest.TestCase):
    """P11's inputs (fix round 1 I4): the archived re-baseline arms by their recorded provenance, not their directory
    names, and the admitted arms by the history's G_RUN."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="run-search-replay-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.plan = rss.Plan(root=self.base / "root", state_dir=self.base / "state", g_run=G_RUN)

    def admitted(self, seq: int, label: str, *, revision: str = G_RUN) -> SimpleNamespace:
        rows = rss.load_rebaseline(self.plan, label)[0]["runs"]
        identity = registry_tests.IDENTITY if label == "s1-search" else None
        return SimpleNamespace(seq=seq, revision=revision, panel="selection-256", policy_sha256=PSHA,
                               search_identity=identity, jobs=tuple(f"x.c-{i:03d}.a1" for i in range(32)), runs=rows)

    def report(self, r0, base):
        arms = {1: r0, 2: base}
        with patch.object(nr, "load_admitted_arm", lambda seq, **_: arms[seq]):
            return rss.replay_report(self.plan, 1, 2, self.base / "replay.json")

    def test_replay_receipt_records_both_sides(self):
        write_rebaseline(self.plan)
        code, report = self.report(self.admitted(1, "s1"), self.admitted(2, "s1-search"))
        self.assertEqual((code, report["status"]), (0, "PASS"))
        inputs = json.loads((self.base / "replay.json").read_text())["inputs"]
        self.assertEqual(inputs["g_run"]["revision"], G_RUN)
        self.assertEqual((inputs["g_run"]["r0-sel"]["revision"], inputs["g_run"]["base-search"]["seq"]), (G_RUN, 2))
        self.assertEqual(inputs["rebaseline"]["s1-search"]["search_identity_digest"],
                         rb.search_identity_digest(registry_tests.IDENTITY))
        self.assertEqual({inputs["rebaseline"][arm]["learner_revision"] for arm in ("s1", "s1-search")},
                         {rss.REBASELINE_REVISION})

    def test_swapped_archive_is_refused(self):
        """A complete copy of s1-search under s1 joins on (index, seed), so its role is checked by provenance."""
        write_rebaseline(self.plan, swap=True)
        with self.assertRaisesRegex(rss.ReplayError, "records a search player"):
            rss.load_rebaseline(self.plan, "s1")
        with self.assertRaisesRegex(rss.ReplayError, "does not record the frozen search teacher"):
            rss.load_rebaseline(self.plan, "s1-search")

    def test_archive_provenance_is_checked(self):
        write_rebaseline(self.plan)
        directory = rss.rebaseline_dirs(self.plan, "s1")[5]
        original = (directory / "summary.json").read_text()
        for name, edit, pattern in (
                ("learner", lambda p: p["learner"].update(revision=G_RUN), "not a clean 0fc27ef"),
                ("dirty learner", lambda p: p["learner"].update(dirty=True), "not a clean 0fc27ef"),
                ("Gym", lambda p: p.update(gym_revision="f" * 40), "Gym"),
                ("panel", lambda p: p["panel"].update(name="final-512"), "panel"),
                ("policy", lambda p: p["stage2"].update(policy_summary_sha256="b" * 64), "not PSHA"),
                ("checkpoint", lambda p: p["checkpoint"].update(sha256="b" * 64), "not the S1 student"),
                ("sampled", lambda p: p["noncombat_player"].update(sample=True), "non-argmax")):
            with self.subTest(name):
                summary = json.loads(original)
                edit(summary["provenance"])
                (directory / "summary.json").write_text(json.dumps(summary))
                with self.assertRaisesRegex(rss.ReplayError, pattern):
                    rss.load_rebaseline(self.plan, "s1")
        (directory / "summary.json").write_text(original)
        rss.load_rebaseline(self.plan, "s1")

    def test_admitted_arms_at_g_run(self):
        write_rebaseline(self.plan)
        for name, r0, base in (("r0-sel", self.admitted(1, "s1", revision="d" * 40), self.admitted(2, "s1-search")),
                               ("base-search", self.admitted(1, "s1"), self.admitted(2, "s1-search", revision="d" * 40))):
            with self.subTest(name), self.assertRaisesRegex(rss.ReplayError, f"the {name} arm .* not the recorded G_RUN"):
                self.report(r0, base)
        self.assertFalse((self.base / "replay.json").exists())


# -- gate receipts (I5) and the final-base admission (I2) ------------------------------------------------------------

class ReceiptTests(unittest.TestCase):
    def receipts(self) -> dict:
        """Receipts captured from rendered commands, as the program emits them."""
        out = Path("/gates")
        pins = ["--checkpoint", rss.S1CK, "--search-config-sha", rss.SCFG]
        return {
            "pair": rss.pair_receipt(PLAN.gate("pair", "--gate", "RUN-SEARCH", "--a-arm", 7, "--b-arm", 2, *pins,
                                               "--a-policy-sha", "b" * 64, "--b-policy-sha", PSHA, "--alpha", "0.025",
                                               "--out", out / "a1.json")),
            "one-arm": rss.pair_receipt(PLAN.gate("pair", "--gate", "RUN-SEARCH-FINAL", "--a-arm", 9, *pins,
                                                  "--a-policy-sha", "b" * 64, "--out", out / "final.json")),
            "round": rss.round_receipt(PLAN.gate("stage2-round", "--candidate-arm", 7, "--candidate-sha", "b" * 64,
                                                 "--candidate-round", 10, "--previous-arm", 5, "--previous-sha",
                                                 "c" * 64, "--round0-arm", 1, "--round0-sha", PSHA, "--out",
                                                 out / "a1-r10.json"))}

    def test_receipt_captures_the_command(self):
        receipts = self.receipts()
        self.assertEqual(receipts["pair"]["pins"], {"checkpoint": rss.S1CK, "search_config_sha": rss.SCFG,
                                                    "a_policy_sha": "b" * 64, "b_policy_sha": PSHA, "alpha": "0.025"})
        self.assertEqual((receipts["pair"]["alpha"], receipts["pair"]["panel"]), (0.025, "selection-256"))
        self.assertEqual((receipts["one-arm"]["alpha"], receipts["one-arm"]["panel"], receipts["one-arm"]["arms"]["b"]),
                         (None, "final-512", None))
        self.assertNotIn("b_policy_sha", receipts["one-arm"]["pins"])
        self.assertEqual(receipts["round"]["arms"], {"candidate": [7, "b" * 64], "previous": [5, "c" * 64],
                                                     "round0": [1, PSHA]})
        self.assertEqual(rss.S2_ROUND_ALPHA, run_gates.R3_ALPHA)

    def test_valid_receipts(self):
        for name, receipt in self.receipts().items():
            for code in (rss.GATE_PASS, rss.GATE_FAIL, rss.GATE_STOP):
                with self.subTest(name, code=code):
                    data = json.dumps(gate_document(receipt, code, (21.5, 20.25))).encode()
                    evidence = rss.check_receipt(receipt, data, code)
                    self.assertTrue(evidence["valid"], evidence)
                    self.assertEqual((evidence["verdict"], evidence["sha256"]), (rss.GATE_VERDICTS[code], sha(data)))
                    if receipt["kind"] == "pair":
                        self.assertEqual(evidence["mean_floors"],
                                         {"a": 21.5, "b": 20.25 if receipt["arms"]["b"] else None})

    def test_invalid_receipts(self):
        receipts = self.receipts()

        def doc(name, code=rss.GATE_PASS):
            return gate_document(receipts[name], code)

        nan = doc("pair")
        nan["arms"]["a"]["mean_floors"] = float("nan")
        # The producer's record of a run at alpha 0.05 (p = 0.03 PASSes there, not at the command's 0.025).
        wrong_alpha = {**doc("pair"), "alpha": 0.05, "p": 0.03,
                       "pins": {**receipts["pair"]["pins"], "alpha": "0.05"}}
        alpha_only = {**doc("pair"), "alpha": 0.05}
        pins_only = {**doc("pair"), "pins": {**receipts["pair"]["pins"], "alpha": "0.05"}}
        overflow = json.dumps(doc("pair")).replace('"mean_floors": 20.0', '"mean_floors": ' + "1" + "0" * 400, 1)
        round_alpha = doc("round")
        round_alpha["pairs"]["round0"]["alpha"] = 0.025
        wrong_panel = doc("pair")
        wrong_panel["provenance"]["admitted"]["b"]["panel"] = "final-512"
        two_arms = doc("one-arm")
        two_arms["arms"]["b"] = {"runs": 512, "mean_floors": 20.0}
        two_arms["provenance"]["admitted"]["b"] = {"seq": 2, "policy_sha256": PSHA}
        cases = {
            "missing": ("pair", None, rss.GATE_PASS),
            "damaged": ("pair", b"{not json", rss.GATE_PASS),
            "not an object": ("pair", b"[]", rss.GATE_PASS),
            "verdict": ("pair", doc("pair", rss.GATE_FAIL), rss.GATE_PASS),
            "gate": ("pair", {**doc("pair"), "gate": "BOSS-SEARCH"}, rss.GATE_PASS),
            "arm seq": ("pair", {**doc("pair"), "provenance": {"admitted": {
                "a": {"seq": 8, "policy_sha256": "b" * 64}, "b": {"seq": 2, "policy_sha256": PSHA}}}}, rss.GATE_PASS),
            "arm sha": ("pair", {**doc("pair"), "provenance": {"admitted": {
                "a": {"seq": 7, "policy_sha256": "d" * 64}, "b": {"seq": 2, "policy_sha256": PSHA}}}}, rss.GATE_PASS),
            "NaN mean": ("pair", nan, rss.GATE_PASS),
            "string mean": ("pair", {**doc("pair"), "arms": {"a": {"mean_floors": "21"}, "b": {"mean_floors": 20}}},
                            rss.GATE_PASS),
            "unexpected arm b": ("one-arm", two_arms, rss.GATE_PASS),
            "not a verdict exit": ("pair", doc("pair"), 2),
            "round accepted": ("round", {**doc("round"), "accepted": False}, rss.GATE_PASS),
            "round number": ("round", {**doc("round"), "candidate_round": 11}, rss.GATE_PASS),
            "round STOP as FAIL": ("round", doc("round", rss.GATE_STOP), rss.GATE_FAIL),
            "wrong alpha PASS": ("pair", wrong_alpha, rss.GATE_PASS),
            "alpha differs from the pins": ("pair", alpha_only, rss.GATE_PASS),
            "pins differ": ("pair", pins_only, rss.GATE_PASS),
            "missing pins": ("pair", {k: v for k, v in doc("pair").items() if k != "pins"}, rss.GATE_PASS),
            "one-arm with an alpha": ("one-arm", {**doc("one-arm"), "alpha": 0.025}, rss.GATE_PASS),
            "paired flag": ("pair", {**doc("pair"), "paired": False}, rss.GATE_PASS),
            "wrong panel": ("pair", wrong_panel, rss.GATE_PASS),
            "overflow mean": ("pair", overflow.encode(), rss.GATE_PASS),
            "round pair alpha": ("round", round_alpha, rss.GATE_PASS),
            "deeply nested": ("pair", b"[" * 100000 + b"]" * 100000, rss.GATE_PASS),
        }
        for name, (kind, document, code) in cases.items():
            with self.subTest(name):
                data = document if document is None or isinstance(document, bytes) else json.dumps(document).encode()
                evidence = rss.check_receipt(receipts[kind], data, code)
                self.assertFalse(evidence["valid"], evidence)
                self.assertIn("error", evidence)
                if name == "unexpected arm b":
                    self.assertIn("the command named none", evidence["error"])

    def advance(self, plan: rss.Plan, facts: FakeFacts, target: str) -> rss.Driver:
        """A driver at ``target``, every earlier step recorded with exit 0 (their gate documents written as the
        producer would write them)."""
        driver = rss.Driver(plan, facts, [])
        for _ in range(2000):
            driver.decide()
            item = driver.item
            if item.id == target:
                return driver
            if item.spec is not None:
                facts.lane_ran(item.spec)
            if item.receipt is not None:
                path = Path(item.receipt["path"])
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(facts.gate_document(item.receipt, 0)))
            driver.record(item.id, 0, None)
        raise AssertionError(f"{target} was not reached")

    def test_record_keeps_the_exit_of_an_unconfirmed_gate(self):
        """``record`` stores the exit whatever the gate document holds (missing, an overflowing mean, or a run at
        the wrong alpha): the evidence says why, M1 holds, and a replay keeps both."""
        cases = {"missing": ("t12.a1.r9.acceptance", None),
                 "overflow mean": ("t13.a1.gate", lambda doc: json.dumps(doc).replace(
                     '"mean_floors": 20.0', '"mean_floors": 1' + "0" * 400, 1)),
                 "wrong-alpha PASS": ("t13.a1.gate", lambda doc: json.dumps(
                     {**doc, "alpha": 0.05, "p": 0.03, "pins": {**doc["pins"], "alpha": "0.05"}}))}
        for name, (target, render) in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory(prefix="run-search-receipt-") as temporary:
                plan = rss.Plan(root=Path(temporary), state_dir=Path(temporary) / "state", g_run="c" * 40)
                facts = FakeFacts(plan)
                driver = self.advance(plan, facts, target)
                item = driver.item
                self.assertIsNotNone(item.receipt)
                path = Path(item.receipt["path"])
                path.parent.mkdir(parents=True, exist_ok=True)
                if render is not None:
                    text = render(facts.gate_document(item.receipt, rss.GATE_PASS))
                    self.assertIn('"mean_floors"', text)
                    path.write_text(text)
                before = len(driver.events)
                event, _ = driver.record(item.id, rss.GATE_PASS, None)
                self.assertEqual((len(driver.events), driver.events[-1]), (before + 1, event))
                self.assertEqual(event["exit"], rss.GATE_PASS)
                self.assertFalse(event["evidence"]["valid"])
                self.assertEqual(driver.item.status, "hold")
                self.assertIn("does not confirm", driver.item.reason)
                # Replaying the history (with a valid document now in place) keeps the recorded evidence and the hold.
                path.write_text(json.dumps(facts.gate_document(item.receipt, rss.GATE_PASS)))
                replayed = rss.Driver(plan, facts, driver.events)
                self.assertEqual((replayed.item.status, replayed.item.reason),
                                 (driver.item.status, driver.item.reason))


class FinalBaseAdmissionTests(unittest.TestCase):
    """``admit-final-base`` (fix round 1 I2) against a real ledger: exit 4 only for a refusal for room alone."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="run-search-final-base-")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.state = base / "state"
        self.state.mkdir()
        self.enterContext(patch.object(ei, "_TEST_ROOT", base / "root"))
        self.enterContext(patch.object(nr, "_TEST_STATE_DIR", self.state))
        self.enterContext(patch.object(rss, "_TEST_IO", supervisor_tests.FakeIO(base)))

    def init(self, cap: float = 700.0, *, committed: float = 0.0, halt: bool = False) -> None:
        with cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=cap) as ledger:
            ledger.init(profile=str(self.state.parent / "profile.json"), root=str(self.state.parent / "root"),
                        authority="final-base test")
            if committed:
                ledger.admit_lane("filler", committed)
            if halt:
                ledger.halt("a supervision HALT")

    def admit(self) -> tuple[int, dict, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = rss.main(["admit-final-base", "--reservation", "12.5"])
        return code, (json.loads(out.getvalue()) if out.getvalue() else {}), err.getvalue()

    def lanes(self) -> dict:
        with cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=700.0) as ledger:
            return ledger.snapshot()["lanes"]

    def test_admitted(self):
        self.init(committed=680.0)
        code, out, _ = self.admit()
        self.assertEqual((code, out["admitted"]), (0, True))
        self.assertEqual(self.lanes()["final-base"]["reservation_core_h"], 12.5)

    def test_no_room_alone_is_one_arm(self):
        self.init(committed=690.0)
        code, out, err = self.admit()
        self.assertEqual((code, out["codes"], out["room_only"]), (rss.EXIT_NO_ROOM, ["global_cap"], True))
        self.assertIn("refused: global_cap", err)
        self.assertNotIn("final-base", self.lanes())

    def test_other_refusals_stop(self):
        for name, kwargs, codes in (("HALT with room", {"halt": True}, ["halt"]),
                                    ("HALT and no room", {"halt": True, "committed": 690.0}, ["halt", "global_cap"])):
            with self.subTest(name):
                for path in self.state.iterdir():
                    shutil.rmtree(path) if path.is_dir() else path.unlink()
                self.init(**kwargs)
                code, out, _ = self.admit()
                self.assertEqual((code, out["codes"], out["room_only"]), (rss.EXIT_STOP, codes, False))
                self.assertNotIn("final-base", self.lanes())
        # cap_reached (a reconciled overrun) and a duplicate lane are not room either.
        for path in self.state.iterdir():
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        self.init()
        with patch.object(cb.Ledger, "cap_reached", new=property(lambda _self: True)):
            code, out, _ = self.admit()
        self.assertEqual((code, out["codes"]), (rss.EXIT_STOP, ["cap_reached"]))
        self.assertEqual(self.admit()[0], 0)
        code, out, _ = self.admit()
        self.assertEqual((code, out["codes"]), (rss.EXIT_STOP, ["duplicate_lane"]))

    def test_production_base_cap_is_700(self):
        """M2: production refuses a ledger whose base cap is not the pre-registered 700 (the rehearsal scales it)."""
        self.init(cap=699.0)
        code, _, err = self.admit()
        self.assertEqual(code, rss.EXIT_ERROR)
        self.assertIn("not the pre-registered 700", err)
        with patch.object(rss, "_TEST_SIZING", REHEARSAL_SIZING):
            self.assertEqual(self.admit()[0], 0)


# -- the controller rehearsal -------------------------------------------------------------------------------------

# 8 CPUs -> 0.01 and 700 core-h -> 0.875 under the 1 core-h cap; two rollout chunks per round; evaluation panels in
# 128-run chunks (admit-arm takes any tiling; the production 32 x 8 and 64 x 8 are tested above).
def write_rebaseline(plan: rss.Plan, *, learner: str = rss.REBASELINE_REVISION, swap: bool = False) -> None:
    """The archived re-baseline arms ``s1`` (no search) and ``s1-search``, 32 chunks of 8 runs each; ``swap`` places
    each arm's chunks under the other's name."""
    for arm, identity in (("s1", None), ("s1-search", registry_tests.IDENTITY)):
        target = {"s1": "s1-search", "s1-search": "s1"}[arm] if swap else arm
        for directory in rss.rebaseline_dirs(plan, target):
            first = int(directory.parent.name.split("-")[1]) * 8
            directory.mkdir(parents=True)
            for name, data in registry_tests.arm_chunk_files(first, 8, panel="selection-256", policy=PSHA,
                                                             identity=identity, learner=learner).items():
                (directory / name).write_bytes(data)


REHEARSAL_SIZING = rss.Sizing(scale=1 / 800, a_chunks=2, b_chunks=2, eval_chunk_runs=128)
REHEARSAL_CAP = 1.0
BETTER = {"floors": 30, "act": 3, "fights": [(1, "boss", "victory")]}
BEST = {"floors": 40, "act": 3, "fights": [(1, "boss", "victory")]}
WORSE = {"floors": 10, "act": 1, "fights": [(1, "hallway", "victory")]}


class ControllerRehearsalTests(unittest.TestCase):
    """The emitted steps, executed: ``next``, every command (the real supervisor with the fake runner, the real
    admissions, the real gates and the step tool's own helpers), then ``record``, to the end of M1."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="run-search-steps-")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.state = base / "root", base / "state"
        self.root.mkdir()
        self.state.mkdir()
        self.enterContext(patch.object(ei, "_TEST_ROOT", self.root))
        self.enterContext(patch.object(nr, "_TEST_STATE_DIR", self.state))
        self.enterContext(patch.object(rss, "_TEST_SIZING", REHEARSAL_SIZING))
        # The bootstrap interval is report-only (no verdict reads it); fewer resamples keep the rehearsal fast.
        self.enterContext(patch.object(run_gates, "BOOTSTRAP_RESAMPLES", 200))
        self.io = supervisor_tests.FakeIO(base)
        self.enterContext(patch.object(rss, "_TEST_IO", self.io))
        # A reopened lane's gated `cpu_budget.py lane` runs through the harness (the real supervisor, the fake runner).
        self.enterContext(patch.object(rss, "_TEST_RUN_GATED", self.run_gated))
        # The temporary gated root is not a git checkout: its configs "at G_RUN" are its files.
        self.enterContext(patch.object(rss, "_TEST_PINNED_READ", lambda root, rev, path: (root / path).read_bytes()))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop(ei.RUNNER_OUTPUT_ENV, None)
        for path in rss.CONFIGS.values():
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / path, self.root / path)
        with cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=REHEARSAL_CAP, clock=self.io.fake_clock) as ledger:
            ledger.init(profile=str(self.root / "configs/neural/gym-1.2.9/runtime.json"), root=str(self.root),
                        authority="run_search_steps rehearsal")
        self.plan = rss.Plan(root=self.root, state_dir=self.state, g_run=G_RUN, base_cap=REHEARSAL_CAP,
                             sizing=REHEARSAL_SIZING)
        # The gym-1.2.9 re-baseline arms the P11 replay joins (played at the re-baseline revision; their rows equal
        # the G_RUN arms' fixtures).
        write_rebaseline(self.plan)
        self.rounds = {PSHA: 8}  # policy SHA -> its round (an arm's policy_round)
        self.rewards = {name: tomllib.loads((REPO / path).read_text())["reward"]
                        for name, path in rss.CONFIGS.items()}
        self.config_names = {str(self.root / path): name for name, path in rss.CONFIGS.items()}
        self.stories: dict = {}
        self.censored: dict = {}  # job ID -> its censored runs (the C11 stop rules read them)
        self.charges: dict = {}  # job ID -> the CPU-s its container uses (default: half its CPUs for 1 s)
        self.run_s: dict = {}  # job ID -> its container's run time (past its timeout: the runner times it out)
        self.executed: list[list[str]] = []
        # Task 13a: the generator may run from another checkout than the gated root its history was started in.
        self.elsewhere = False

    # -- execution -------------------------------------------------------------------------------------------

    def call(self, main, argv, **kwargs) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(argv), **kwargs)
            except SystemExit as exit:
                code = exit.code
        return int(code or 0), out.getvalue(), err.getvalue()

    def generator(self, argv) -> tuple[int, str, str]:
        """The generator's own command. With ``self.elsewhere`` it runs as from another checkout than the gated root
        (the amended generator in the main checkout, $G at G_RUN): epoch_import's test root is unset, so this
        checkout is the running root and only the history's recorded root can point it at the gated evidence."""
        if self.elsewhere:
            with patch.object(ei, "_TEST_ROOT", None):
                self.assertNotEqual(ei.repository_root(), self.root)
                return self.call(rss.main, argv)
        return self.call(rss.main, argv)

    def run_gated(self, command: list[str]) -> tuple[int, str]:
        with patch.object(ei, "_TEST_ROOT", self.root):
            code = self.execute(command)
        return code, self.last[2]

    def steps(self, *argv) -> dict:
        code, out, err = self.generator(argv)
        self.assertEqual(code, 0, err)
        return json.loads(out)

    def execute(self, command: list[str]) -> int:
        self.assertEqual(command[0], "python3.12")
        script, argv = Path(command[1]).name, command[2:]
        # Container and admission commands call the gated root's host scripts; the generator's own subcommands call
        # the generator that is running (Task 13a), here this checkout's.
        self.assertEqual(Path(command[1]), rss.GENERATOR if script == "run_search_steps.py"
                         else self.root / "scripts/neural" / script)
        self.executed.append(command)
        if script == "cpu_budget.py":
            code, out, err = self.call(cb.main, argv, io=self.io, poll_s=5.0, manifest_window_s=60.0)
        elif script == "run_search_steps.py":
            code, out, err = self.generator(argv)
        else:
            main = {"native_registry.py": nr.main, "run_gates.py": run_gates.main}[script]
            code, out, err = self.call(main, argv)
        self.last = (command, code, out, err)
        return code

    def scenario(self, lane: str, job_: dict) -> dict:
        """What the fake runner writes for one job of an emitted lane spec: the real producers' shapes."""
        args = job_["args"]

        def value(flag):
            return args[args.index(flag) + 1]

        search = registry_tests.IDENTITY if "--search-player" in args else None
        outputs: dict = {}
        if job_["kind"] == "rollout-chunk":
            first, count = map(int, value("--runs").split(":"))
            censored = self.censored.get(cb.job_id(lane, job_["label"]), 0)
            files = registry_tests.chunk_files(first, count, round_index=int(value("--round")),
                                               parent=job_["expect"]["parent_sha256"], identity=search,
                                               censored=range(first, first + censored))
            summary = json.loads(files["summary.json"])
            # The producer's censor histogram, read by the C11 stop rule.
            summary["aggregates"]["censored"] = {"capacity": censored} if censored else {}
            files["summary.json"] = json.dumps(summary).encode()
            outputs = {f"run/{name}": data.decode() for name, data in files.items()}
        elif job_["kind"] in ("selection-chunk", "final-chunk") and value("--panel") == "smoke":
            censored = self.censored.get(cb.job_id(lane, job_["label"]), 0)
            outputs = {"run/summary.json": {"aggregates": {"runs": 8,
                                                           "censored": {"turn_cap": censored} if censored else {}}}}
        elif job_["kind"] in ("selection-chunk", "final-chunk"):
            first, count = map(int, value("--runs").split(":"))
            policy = job_["expect"]["parent_sha256"]
            story = self.stories.get(lane)
            files = registry_tests.arm_chunk_files(first, count, panel=value("--panel"), policy=policy,
                                                   policy_round=self.rounds[policy], identity=search, learner=G_RUN,
                                                   story=(lambda index: story) if story else None)
            outputs = {f"run/{name}": data.decode() for name, data in files.items()}
        elif job_["kind"] == "pg-update":
            expect = job_["expect"]
            directory = Path(tempfile.mkdtemp(dir=self.state.parent)) / "policy"
            policy_sha = registry_tests.write_policy(
                directory, parent=expect["parent_sha256"], batch_seq=expect["batch_seq"],
                config_sha=expect["config_sha256"], round_index=expect["round"],
                reward=self.rewards[self.config_names[value("--config")]],
                extra=({"search_identity": registry_tests.IDENTITY} if expect["search_identity"] != "none"
                       else None))
            self.rounds[policy_sha] = expect["round"]
            outputs = {f"policy/{path.name}": path.read_bytes().decode() for path in directory.iterdir()}
        run_s = self.run_s.get(cb.job_id(lane, job_["label"]))
        if run_s is not None:
            return {"outputs": outputs or None, "run_s": run_s, "cpu_rate": float(job_["cpus"]) * 0.5}
        used = self.charges.get(cb.job_id(lane, job_["label"]))
        if used is not None:
            # At least ``used`` CPU-s measured: the supervisor charges the last poll (every 5 s) plus the tail at the
            # job's CPUs, so the container reaches ``used`` by its 95th second of 100.
            return {"outputs": outputs or None, "run_s": 100.0, "cpu_rate": used / 95.0}
        return {"outputs": outputs or None, "run_s": 1.0, "cpu_rate": float(job_["cpus"]) * 0.5}

    def stage(self, pending: dict) -> None:
        """The fake runner's scenario for every job of a pending lane step (its spec file as emitted)."""
        if "lane_spec" in pending:
            spec = pending["lane_spec"]
            self.assertEqual(json.loads(Path(pending["spec_file"]).read_text()), spec)
            for job_ in spec["jobs"]:
                self.io.scenarios[cb.job_id(spec["lane"], job_["label"])] = self.scenario(spec["lane"], job_)

    def rehearse(self, *, until: str | None = None, start: bool = True) -> tuple[dict, list[str]]:
        """Run M1 to its end (or until the pending step is ``until``: then ``(that pending step, order)``), from
        ``init`` when ``start``."""
        if start:
            self.steps("init", "--g-run", G_RUN)
        order = []
        for _ in range(500):
            pending = self.steps("next")
            if pending["step"] is None:
                return pending["end"], order
            if pending["step"] == until:
                return pending, order
            order.append(pending["step"])
            self.stage(pending)
            code, index = 0, None
            for index, command in enumerate(pending["commands"]):
                code = self.execute(command)
                if code != 0:
                    break
            extra = ["--command", str(index)] if code != 0 and index != len(pending["commands"]) - 1 else []
            if code != 0 and pending["step"] not in self.expected_nonzero:
                self.fail(f"{pending['step']}: {self.last}")
            self.steps("record", "--step", pending["step"], "--exit", str(code), *extra)
        self.fail("the rehearsal did not end")

    def assert_within_cap(self) -> None:
        with cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=REHEARSAL_CAP) as ledger:
            snap = ledger.snapshot()
            cap = ledger.cap_core_h * cb.CORE_H_CPU_S
            self.assertLessEqual(ledger.committed_cpu_s(), cap)
            self.assertIsNone(snap["cap_reached"])
        exposure = reconciled = 0.0
        bounds = {}
        for event in snap["log"]:
            if event["event"] == "start_job":
                bounds[event["job_id"]] = event["bound_cpu_s"]
                exposure += event["bound_cpu_s"]
            elif event["event"] == "end_job":
                exposure -= bounds.pop(event["job_id"])
                reconciled += event["charge_cpu_s"]
            self.assertLessEqual(exposure + reconciled, cap + 1e-9)
        self.assertEqual(bounds, {})
        self.assertFalse((self.state / cb.HALT_NAME).exists())

    expected_nonzero = frozenset()

    def test_controller_rehearsal(self):
        """A-FAIL -> B: A2 never accepted (no candidate), A1's gate FAILs, stage B plays its three rounds and FAILs,
        and final-512 is paired; every lane, admission and gate is real."""
        self.stories.update({f"a2-s{k}": WORSE for k in rss.A_ROUNDS})
        self.expected_nonzero = frozenset({*(f"t12.a2.r{k}.acceptance" for k in rss.A_ROUNDS), "t13.a1.gate",
                                           "t15.b.gate"})
        end, order = self.rehearse()
        self.assertEqual(end["status"], "complete", end)
        self.assertNotIn("t13.a2.gate", order)  # no candidate, no gate
        self.assertIn("t15.b.r11.admit-arm", order)
        self.assertEqual(order[-1], "t16.final")
        # Every gate failed: M1 closes all-FAIL with no recommendation; final-512 reports the highest gate mean floors,
        # a tie to the later stage (B).
        self.assertEqual((end["closing"], end["result"]), ("all-fail", None))
        self.assertEqual((end["final"]["candidate"]["arm"], end["final"]["candidate"]["stage"]), ("b", "B"))
        self.assertTrue(end["final"]["paired"])
        status = self.steps("status")
        self.assertFalse(status["arms"]["a2"]["accepted_in_stage"])
        self.assertEqual(status["arms"]["a1"]["policy_round"], 12)
        self.assertEqual(status["arms"]["b"]["policy_round"], 11)
        for arm in ("a1", "a2", "b"):
            self.assertEqual(json.loads((self.state / "state" / f"{arm}.json").read_text()), status["arms"][arm])
        decided = {event["step"]: event["decision"] for event in status["events"] if "decision" in event}
        self.assertEqual(decided["t15.fund.r1"]["verdict"], "pass")
        self.assertEqual(decided["t15.smoke-b.measure"]["T_B"], 300)
        replay = json.loads((self.plan.gates / "replay-p11.json").read_text())
        self.assertEqual(replay["status"], "PASS")
        self.assertEqual({replay["inputs"]["g_run"][arm]["revision"] for arm in ("r0-sel", "base-search")}, {G_RUN})
        self.assertEqual({replay["inputs"]["rebaseline"][arm]["learner_revision"] for arm in ("s1", "s1-search")},
                         {rss.REBASELINE_REVISION})
        self.assertIsNone(replay["inputs"]["rebaseline"]["s1"]["search_identity"])
        self.assertTrue(replay["inputs"]["search_identity_equal"])
        # The gate routing reads the receipts recorded in the history, never the files (I5).
        recorded = {event["step"]: event["evidence"] for event in status["events"] if "evidence" in event}
        self.assertEqual((recorded["t13.a1.gate"]["verdict"], recorded["t15.b.gate"]["verdict"]), ("FAIL", "FAIL"))
        self.assertTrue(all(evidence["valid"] for evidence in recorded.values()))
        self.assertIn("RUN-SEARCH-FINAL", (self.plan.gates / "final.json").read_text())
        gate = json.loads((self.plan.gates / "b.json").read_text())
        self.assertEqual((gate["gate"], gate["verdict"]), ("RUN-SEARCH", "FAIL"))
        kinds = [entry["kind"] for entry in ei.registry_entries("gym-1.2.9")]
        self.assertEqual(kinds.count("batch"), 1 + 1 + 6 + 1 + 3)  # smoke-a, r9, a1/a2 x 3, smoke-b, B x 3
        self.assert_within_cap()
        # Receipts edited after recording change nothing (I5): A1's mean below the baseline would route B to
        # b-wins (#1e) and B's verdict PASS would make it a recommendation, if replay reread the files.
        self.assertEqual(decided["t15.smoke-b.measure"]["verdict"], "pass")
        self.assertIn("run-search-b-floors.toml", " ".join(
            json.loads((self.state / "state/specs/t15.b.r9.update.json").read_text())["jobs"][0]["args"]))
        for name, edit in (("a1", lambda doc: doc["arms"]["a"].update(mean_floors=0.0)),
                           ("b", lambda doc: doc.update(verdict="PASS"))):
            path = self.plan.gates / f"{name}.json"
            document = json.loads(path.read_text())
            edit(document)
            path.write_text(json.dumps(document))
        (self.plan.gates / "final.json").unlink()
        self.assertEqual(self.steps("status"), status)
        self.assertEqual(self.steps("next")["end"], end)

    def test_history_guards(self):
        """``record`` takes only the pending step's outcome; the history is never restarted; spec files are written
        once; a STOP ends M1 held."""
        self.steps("init", "--g-run", G_RUN)
        code, _, err = self.call(rss.main, ["init", "--g-run", G_RUN])
        self.assertEqual(code, 2)
        self.assertIn("never restarted", err)
        pending = self.steps("next")
        self.assertEqual(pending["step"], "t11.checks")
        for argv, pattern in ((["--step", "t11.r0-sel", "--exit", "0"], "not the pending step"),
                              (["--step", "t11.checks", "--exit", "0", "--command", "1"], "cannot have exited 0"),
                              (["--step", "t11.checks", "--exit", "1", "--command", "7"], "is not one of")):
            code, _, err = self.call(rss.main, ["record", *argv])
            self.assertEqual(code, 2, argv)
            self.assertIn(pattern, err)
        self.assertEqual(self.steps("next")["step"], "t11.checks")  # nothing was recorded
        Path(pending["spec_file"]).write_text("{}\n")
        code, _, err = self.call(rss.main, ["next"])
        self.assertEqual(code, 2)
        self.assertIn("exists with another lane spec", err)
        Path(pending["spec_file"]).unlink()
        record = self.steps("record", "--step", "t11.checks", "--exit", "1", "--command", "1")
        self.assertEqual((record["next"], record["end"]["status"]), (None, "hold"))
        self.assertIsNone(self.steps("next")["step"])

    def test_smoke_a_censor_rule_is_the_rollouts(self):
        """Five censored rollout runs and one censored play run: no STOP (I1). The 6-run stop counts the 256-run
        rollout alone (lane smoke-a); the 8-run play has its own lane without a stop rule and exits 0."""
        self.censored.update({"smoke-a.rollout.a1": 5, "smoke-a-play.play.a1": 1})
        pending, order = self.rehearse(until="t12.r9.rollouts")
        self.assertEqual(order[-3:], ["t11.smoke-a.update", "t11.smoke-a.admit-policy", "t11.smoke-a.play"])
        self.assertFalse((self.state / cb.HALT_NAME).exists())
        with cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=REHEARSAL_CAP) as ledger:
            lanes = ledger.snapshot()["lanes"]
        self.assertEqual((lanes["smoke-a"]["stop_censored_at"], lanes["smoke-a"]["status"]), (6, "closed"))
        self.assertEqual((lanes["smoke-a-play"]["stop_censored_at"], lanes["smoke-a-play"]["status"]), (None, "closed"))
        decided = {event["step"]: event["decision"] for event in self.steps("status")["events"] if "decision" in event}
        self.assertEqual(decided["t11.smoke-a.measure"]["censored"], 5)

    def test_smoke_a_envelope_high_charges(self):
        """Smoke A's envelope with the split lanes (fix round 2): the rollout at 4.4 CPU-s per run (0.312889 core-h)
        and an update charged 3.2 core-h (within its own 3.333333 bound) leave no room for the play's full 0.933334
        bound inside 4 core-h, so smoke-a-play is never booked: M1 holds at the envelope (scaled by 1/800 here)."""
        scale = REHEARSAL_SIZING.scale
        self.charges.update({"smoke-a.rollout.a1": 0.312889 * scale * cb.CORE_H_CPU_S,
                             "smoke-a.update.a1": 3.2 * scale * cb.CORE_H_CPU_S})
        end, order = self.rehearse()
        self.assertEqual((order[-2:], end["status"]), (["t11.smoke-a.update", "t11.smoke-a.admit-policy"], "hold"))
        self.assertIn("t11.smoke-a.envelope: Smoke A exceeded its envelope", end["reason"])
        decided = {event["step"]: event["decision"] for event in self.steps("status")["events"] if "decision" in event}
        envelope = decided["t11.smoke-a.envelope"]
        self.assertEqual(envelope["verdict"], "stop")
        # The measured charges are at least the review's case, 0.312889 + 3.2 core-h (unscaled), and at most one
        # poll interval's usage more.
        self.assertGreaterEqual(envelope["smoke_a_spent_core_h"] / scale, 3.512889 - 1e-6)
        self.assertLess(envelope["smoke_a_spent_core_h"] / scale, 3.512889 * 100 / 95 + 0.01)
        self.assertAlmostEqual(envelope["play_reservation_core_h"], rss.ceil_core_h(0.01 * 420 / 3600))
        self.assertEqual(envelope["envelope_core_h"], 4.0 * scale)
        self.assertGreater(envelope["total_core_h"], envelope["envelope_core_h"])
        with cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=REHEARSAL_CAP) as ledger:
            lanes = ledger.snapshot()["lanes"]
            spent = ledger.reconciled_cpu_s("smoke-a") / cb.CORE_H_CPU_S
        self.assertEqual(lanes["smoke-a"]["status"], "closed")
        self.assertNotIn("smoke-a-play", lanes)  # never booked
        self.assertEqual(spent, envelope["smoke_a_spent_core_h"])

    def test_smoke_a_rollout_stop_at_six(self):
        """Six censored runs in the smoke rollout: the supervisor's C11 STOP, and M1 holds before stage A."""
        self.censored["smoke-a.rollout.a1"] = 6
        self.expected_nonzero = frozenset({"t11.smoke-a.rollout"})
        end, order = self.rehearse()
        self.assertEqual((order[-1], end["status"]), ("t11.smoke-a.rollout", "hold"))
        self.assertIn("exited 6", end["reason"])

    def test_controller_rehearsal_a_pass(self):
        """A pass: A1's gate PASSes, A2's FAILs; the continuation's gate PASSes; paired final-512."""
        self.stories.update({"a1-gate": BETTER, "a1-cgate": BEST})
        self.expected_nonzero = frozenset({"t13.a2.gate"})
        end, order = self.rehearse()
        self.assertEqual(end["status"], "complete", end)
        self.assertEqual((end["result"]["arm"], end["result"]["stage"], end["result"]["policy_round"]),
                         ("a1", "continuation", 16))
        self.assertEqual((end["closing"], end["final"]["candidate"]), ("recommendation", end["result"]))
        self.assertTrue(end["final"]["paired"])
        self.assertLess(order.index("t14.final-cand.admit-lane"), order.index("t14.a1.r13.rollouts"))
        self.assertFalse(any(step_.startswith("t15") for step_ in order))
        self.assertEqual(order[-1], "t16.final")
        self.assertEqual(json.loads((self.plan.gates / "a1.json").read_text())["verdict"], "PASS")
        self.assertEqual(json.loads((self.plan.gates / "a1-continuation.json").read_text())["verdict"], "PASS")
        self.assert_within_cap()


    def ledger(self) -> dict:
        with cb.Ledger.open(self.state / cb.LEDGER_NAME, cap_core_h=REHEARSAL_CAP) as ledger:
            return ledger.snapshot()

    def test_exhausted_b_round_is_extended(self):
        """Task 15a, rehearsed with the real supervisor and the fake runner (B rounds of 3 chunks here): b-r9 reserved
        at the smoke's c_B runs out at its last chunk (the chunks cost more): exit 3, HALT, a ``Held`` hold. ``rule``
        records the extension; t15.b.r9.rollouts.x2 amends b-r9's reservation, clears the HALT, plays only c-002 in
        b-r9 and closes it; admit-batch takes b-r9's 3 chunks, and M1 runs on, rounds 2 and 3 sized at 1.15 x
        c_meas, to its end."""
        sizing = rss.Sizing(scale=1 / 800, a_chunks=2, b_chunks=3, eval_chunk_runs=128)
        self.enterContext(patch.object(rss, "_TEST_SIZING", sizing))
        self.plan = rss.Plan(root=self.root, state_dir=self.state, g_run=G_RUN, base_cap=REHEARSAL_CAP, sizing=sizing)
        self.stories.update({f"a2-s{k}": WORSE for k in rss.A_ROUNDS})
        # c_B 0.005 CPU-s per run reserves R_B = 512 x 0.005 + 2 x 6 = 14.56 CPU-s (a 6 CPU-s bound per chunk); the
        # first two chunks charge 5.5 each (within their bound), so the third no longer fits: 11 + 6 > 14.56.
        self.charges.update({"smoke-b.rollout.a1": 0.005 * 256, "b-r9.c-000.a1": 5.5, "b-r9.c-001.a1": 5.5})
        self.expected_nonzero = frozenset({*(f"t12.a2.r{k}.acceptance" for k in rss.A_ROUNDS), "t13.a1.gate",
                                           "t15.b.r9.rollouts", "t15.b.gate"})
        end, order = self.rehearse()
        self.assertEqual((order[-1], end["status"], end["reason"]),
                         ("t15.b.r9.rollouts", "hold", "t15.b.r9.rollouts: command 1 exited 3"))
        self.assertEqual((end["ruling"]["step"], end["ruling"]["lane"]), ("t15.b.r9.rollouts", "b-r9"))
        halt = json.loads((self.state / cb.HALT_NAME).read_text())["reason"]
        self.assertRegex(halt, r"^lane b-r9 is at its reservation: job b-r9\.c-002\.a1 \(bound \d+ CPU-s\) no longer")
        snap = self.ledger()
        reserved = snap["lanes"]["b-r9"]["reservation_core_h"]
        self.assertEqual(sorted(jid for jid, job in snap["jobs"].items() if job["lane"] == "b-r9"),
                         ["b-r9.c-000.a1", "b-r9.c-001.a1"])
        # Another step, or a second ruling, is refused; the ruling records the extension.
        code, _, err = self.generator(["rule", "--step", "t15.b.r10.rollouts", "--reason", EXTEND_RULING])
        self.assertEqual(code, 2, err)
        ruled = self.steps("rule", "--step", "t15.b.r9.rollouts", "--reason", EXTEND_RULING)
        extension = ruled["ruled"]["ruling"]["extension"]
        bound = rss.bound_core_h(sizing.cpus(rss.GAMEPLAY_CPUS), 300) * cb.CORE_H_CPU_S
        spent = sum(job["charge_cpu_s"] for job in snap["jobs"].values() if job["lane"] == "b-r9")
        self.assertEqual((ruled["next"], extension["missing"], extension["from_core_h"], extension["halt"]),
                         ("t15.b.r9.rollouts.x2", ["c-002"], reserved, halt))
        self.assertEqual(extension["to_core_h"], rss.ceil_core_h((spent + 2 * bound) / cb.CORE_H_CPU_S))
        self.assertGreater(extension["to_core_h"], reserved)
        code, _, err = self.generator(["rule", "--step", "t15.b.r9.rollouts", "--reason", EXTEND_RULING])
        self.assertEqual(code, 2)
        self.assertIn("already recorded", err)
        pending = self.steps("next")
        self.assertEqual([job["label"] for job in pending["lane_spec"]["jobs"]], ["c-002", "c-003"])

        end, order = self.rehearse(start=False)
        self.assertEqual(end["status"], "complete", end)
        self.assertEqual(order[:3], ["t15.b.r9.rollouts.x2", "t15.b.r9.admit-batch", "t15.b.r9.update"])
        snap = self.ledger()
        amended = [e for e in snap["log"] if e["event"] == rss.AMEND_EVENT]
        self.assertEqual([(e["lane"], e["from_core_h"], e["to_core_h"], e["reason"]) for e in amended],
                         [("b-r9", reserved, extension["to_core_h"], EXTEND_RULING)])
        self.assertEqual((snap["lanes"]["b-r9"]["reservation_core_h"], snap["lanes"]["b-r9"]["status"]),
                         (extension["to_core_h"], "closed"))
        self.assertEqual(sorted(jid for jid, job in snap["jobs"].items() if job["lane"] == "b-r9"),
                         ["b-r9.c-000.a1", "b-r9.c-001.a1", "b-r9.c-002.a1"])  # the spare never played
        admit = next(c for c in self.executed if c[2] == "admit-batch" and "b-r9.c-000.a1" in c)
        self.assertEqual(admit[admit.index("--jobs") + 1:admit.index("--g-run")],
                         ["b-r9.c-000.a1", "b-r9.c-001.a1", "b-r9.c-002.a1"])
        decided = {event["step"]: event["decision"] for event in self.steps("status")["events"] if "decision" in event}
        for j, k in ((2, 10), (3, 11)):
            fund = decided[f"t15.fund.r{j}"]
            self.assertEqual(fund["c"], 1.15 * fund["c_meas"])
            self.assertEqual(fund["R_B"], rss.r_b(fund["c"], fund["T_B"], sizing))
            self.assertEqual(self.ledger()["lanes"][f"b-r{k}"]["reservation_core_h"], fund["reservation_core_h"])
        spent_r9 = sum(job["charge_cpu_s"] for job in snap["jobs"].values() if job["lane"] == "b-r9")
        self.assertAlmostEqual(decided["t15.fund.r2"]["c_meas"], spent_r9 / (3 * 256))
        self.assert_within_cap()

    def test_gate_chunk_timeout_ruling(self):
        """Task 13a, rehearsed, with every generator call (init included) from another checkout than the gated root:
        M1 to Task 13 under G_RUN's constants (780 s search chunks, gate 7.5); a1-gate's chunk c-001 runs 781 s and
        times out: exit 1, HALT, held. After the ruling (the amended constants): ``rule`` records it; drift of the
        gated checkout holds ``next`` and the reopen with nothing emitted; t13.a1.gate-arm.r2's three phases close
        a1-gate, clear the HALT, admit a1-gate-2 (16 core-h, scaled), replay the same jobs at 3600 s (c-001's 781 s
        now fits) and close it, each phase surviving an interruption and a rerun; ``record`` works under drift; the
        arm is admitted from a1-gate-2's jobs only, and M1 runs on to final-512. No spec written before the hold is
        rewritten."""
        scale = REHEARSAL_SIZING.scale
        self.stories.update({"a1-gate-2": BETTER, "a1-cgate": BEST})
        self.run_s.update({"a1-gate.c-001.a1": 781.0, "a1-gate-2.c-001.a1": 781.0})
        self.elsewhere = True
        queried = []
        git_state = self.io.git_state
        self.io.git_state = lambda root: queried.append(root) or git_state(root)
        init = self.steps("init", "--g-run", G_RUN)
        # init checked the ledger header's checkout (the gated root), not the generator's own.
        self.assertEqual((init["root"], set(queried)), (str(self.root), {str(self.root)}))
        self.assertEqual(json.loads((self.state / "state/m1.json").read_text())["root"], str(self.root))
        artifacts = REPO / "artifacts/development"
        existed = {name: (artifacts / name).exists() for name in ("run-search-registry", "neural-combat")}
        self.expected_nonzero = frozenset({"t13.a1.gate-arm"})
        with g_run_constants():
            end, order = self.rehearse(start=False)
        self.assertEqual((order[-1], end["status"], end["reason"]),
                         ("t13.a1.gate-arm", "hold", "t13.a1.gate-arm: command 1 exited 1"))
        self.assertEqual((end["ruling"]["step"], end["ruling"]["lane"]), ("t13.a1.gate-arm", "a1-gate"))
        self.assertTrue((self.state / cb.HALT_NAME).exists())
        snap = self.ledger()
        self.assertEqual((snap["lanes"]["a1-gate"]["status"], snap["lanes"]["a1-gate"]["reservation_core_h"]),
                         ("open", 7.5 * scale))
        ended = {e["job_id"]: e["status"] for e in snap["log"] if e["event"] == "end_job" and e["lane"] == "a1-gate"}
        self.assertEqual(ended["a1-gate.c-001.a1"], "failed")
        specs = self.state / "state/specs"
        written = {path.name: (path.read_bytes(), path.stat().st_ino) for path in specs.iterdir()}
        held_spec = json.loads((specs / "t13.a1.gate-arm.json").read_text())
        self.assertEqual({job["timeout"] for job in held_spec["jobs"]}, {780})
        # The real supervisor's report of that timeout is the single job failure a receipt may keep as exit 1 (fix
        # round 4's check, applied to a1-gate as if it were a reopened lane).
        command, code, out, _ = self.last
        self.assertEqual((Path(command[1]).name, command[2], code), ("cpu_budget.py", "lane", 1))
        as_reopened = rss.Step("t13.a1.gate-arm", 13, "held", [], {}, spec=held_spec, reopen={"lane": "a1-gate"})
        self.assertIsNone(rss._lane_result_problem(as_reopened, code, json.loads(out)))
        self.assertIsNotNone(rss._lane_result_problem(as_reopened, code, {**json.loads(out), "halted": False}))

        # The ruling: refusals first (exit 2, nothing recorded), then the ruling itself, once.
        events = len(self.steps("status")["events"])
        for argv, pattern in ((["rule", "--step", "t13.a2.gate-arm", "--reason", RULING], "is not the held step"),
                              (["rule", "--step", "t13.a1.gate-arm", "--reason", " "], "--reason"),
                              (["record", "--step", "t13.a1.gate-arm", "--exit", "0"], "no step is pending")):
            code, _, err = self.generator(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn(pattern, err)
        # A drifted gated checkout refuses the ruling too.
        self.io.head = "d" * 40
        code, out, err = self.generator(["rule", "--step", "t13.a1.gate-arm", "--reason", RULING])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("is not clean at G_RUN", err)
        self.io.head = G_RUN
        self.assertEqual(len(self.steps("status")["events"]), events)
        # Without the history's root binding, a generator elsewhere would not find the gated evidence.
        with patch.object(rss, "history_root", contextlib.nullcontext):
            code, _, err = self.generator(["next"])
        self.assertEqual(code, 2)
        self.assertIn("not this checkout", err)
        ruled = self.steps("rule", "--step", "t13.a1.gate-arm", "--reason", RULING)
        self.assertEqual((ruled["ruled"], ruled["next"]),
                         ({"step": "t13.a1.gate-arm", "ruling": {"reason": RULING}}, "t13.a1.gate-arm.r2"))
        code, _, err = self.generator(["rule", "--step", "t13.a1.gate-arm", "--reason", RULING])
        self.assertEqual(code, 2)
        self.assertIn("already recorded", err)
        self.assertTrue((self.state / cb.HALT_NAME).exists())  # cleared by the reopened step, not by rule

        # Drift between rule and next (I1): next and the reopen hold, exit 2, and emit nothing.
        self.io.head = "d" * 40
        for argv in (["next"], ["reopen", "--step", "t13.a1.gate-arm.r2", "--phase", "open"]):
            code, out, err = self.generator(argv)
            self.assertEqual((code, out), (2, ""), argv)
            self.assertIn("M1 holds", err)
        self.assertFalse((specs / "t13.a1.gate-arm.r2.json").exists())
        self.assertNotIn("a1-gate-2", self.ledger()["lanes"])
        self.io.head = G_RUN
        pending = self.steps("next")
        self.assertEqual(pending["step"], "t13.a1.gate-arm.r2")
        self.stage(pending)
        self.assertEqual(pending["commands"], [rss.Plan(self.root, self.state, G_RUN).steps(
            "reopen", "--step", "t13.a1.gate-arm.r2", "--phase", phase) for phase in ("open", "lane", "close")])

        def phase(name: str) -> tuple[int, dict]:
            command = pending["commands"][("open", "lane", "close").index(name)]
            code = self.execute(command)
            return code, json.loads(self.last[2]) if self.last[2] else {}

        # The open phase interrupted right after the held lane's durable close (I2): HALT still in force.
        real_clear = cb.Ledger.clear_halt
        with patch.object(cb.Ledger, "clear_halt", side_effect=RuntimeError("interrupted")):
            self.assertEqual(phase("open"), (2, {}))  # a crash is exit 2, never the rulable 1 (fix round 3)
        self.assertIn("the reopen open phase failed unexpectedly: RuntimeError: interrupted", self.last[3])
        snap = self.ledger()
        self.assertEqual(snap["lanes"]["a1-gate"]["status"], "closed")
        self.assertTrue((self.state / cb.HALT_NAME).exists())
        self.assertNotIn("a1-gate-2", snap["lanes"])
        self.assertIs(cb.Ledger.clear_halt, real_clear)
        # Run again: the close is skipped, the HALT cleared with the ruling's reason, a1-gate-2 admitted.
        self.assertEqual(phase("open"), (0, {"phase": "open", "lane": "a1-gate-2",
                                             "done": ["cleared the HALT", "admitted a1-gate-2"]}))
        # Interrupted after the admission and run again: nothing left to do.
        self.assertEqual(phase("open")[0], 0)
        self.assertEqual(self.last[2].count("already open"), 1)
        executed = len(self.executed)
        code, out = phase("lane")
        # One JSON document: the gated supervisor's result nested in the phase's (fix round 2).
        self.assertEqual((code, out["from_receipt"], out["result"]["lane"], out["result"]["exit"]),
                         (0, False, "a1-gate-2", 0))
        receipt = json.loads(Path(out["receipt"]).read_text())
        self.assertEqual((receipt["exit"], receipt["result"], receipt["step"]),
                         (0, out["result"], "t13.a1.gate-arm.r2"))
        lane_run = self.executed[executed + 1]
        self.assertEqual((Path(lane_run[1]), lane_run[2], lane_run[-1]),
                         (self.root / "scripts/neural/cpu_budget.py", "lane", str(specs / "t13.a1.gate-arm.r2.json")))
        # Interrupted after the lane ran, before its close: the lane phase returns its receipt and runs nothing.
        executed, records = len(self.executed), sorted((self.state / cb.JOBS_SUBDIR).glob("a1-gate-2.*.json"))
        code, again = phase("lane")
        self.assertEqual((code, len(self.executed), again["from_receipt"], again["result"]),
                         (0, executed + 1, True, out["result"]))
        self.assertEqual(sorted((self.state / cb.JOBS_SUBDIR).glob("a1-gate-2.*.json")), records)
        self.assertEqual(phase("close"), (0, {"phase": "close", "lane": "a1-gate-2", "done": "closed"}))
        self.assertEqual(phase("close"), (0, {"phase": "close", "lane": "a1-gate-2", "done": "already closed"}))
        # record of a command already run stays available under drift; next does not.
        self.io.head = "d" * 40
        self.assertEqual(self.steps("record", "--step", "t13.a1.gate-arm.r2", "--exit", "0")["next"],
                         "t13.a1.gate-arm.admit-arm")
        code, out, _ = self.generator(["next"])
        self.assertEqual((code, out), (2, ""))
        self.io.head = G_RUN

        self.expected_nonzero = frozenset({"t13.a2.gate"})
        executed = len(self.executed)
        end, order = self.rehearse(start=False)
        self.assertEqual((end["status"], end["closing"]), ("complete", "recommendation"), end)
        self.assertEqual((end["result"]["arm"], end["result"]["stage"]), ("a1", "continuation"))
        self.assertEqual(order[:3], ["t13.a1.gate-arm.admit-arm", "t13.a1.gate", "t13.a2.gate-arm"])
        self.assertEqual(order[-1], "t16.final")
        admit = self.executed[executed]
        self.assertEqual((Path(admit[1]).name, admit[2]), ("native_registry.py", "admit-arm"))
        self.assertEqual(admit[admit.index("--jobs") + 1:admit.index("--g-run")],
                         ["a1-gate-2.c-000.a1", "a1-gate-2.c-001.a1"])
        snap = self.ledger()
        log = [(e["event"], e.get("lane")) for e in snap["log"]]
        self.assertEqual(log.count(("close_lane", "a1-gate")), 1)
        self.assertEqual(log.count(("admit_lane", "a1-gate-2")), 1)
        self.assertEqual(log.count(("close_lane", "a1-gate-2")), 1)
        self.assertEqual(log.count(("clear_halt", None)), 1)
        self.assertLess(log.index(("halt", None)), log.index(("close_lane", "a1-gate")))
        self.assertLess(log.index(("close_lane", "a1-gate")), log.index(("clear_halt", None)))
        self.assertLess(log.index(("clear_halt", None)), log.index(("admit_lane", "a1-gate-2")))
        self.assertEqual(next(e for e in snap["log"] if e["event"] == "clear_halt")["reason"], RULING)
        self.assertEqual((snap["lanes"]["a1-gate"]["status"], snap["lanes"]["a1-gate-2"]["status"]),
                         ("closed", "closed"))
        self.assertEqual(snap["lanes"]["a1-gate-2"]["reservation_core_h"], 16.0 * scale)
        self.assertEqual(snap["lanes"]["a2-gate"]["reservation_core_h"], 16.0 * scale)
        self.assertEqual(snap["lanes"]["final-cand"]["reservation_core_h"], 22.0 * scale)
        ended = {e["job_id"]: e["status"] for e in snap["log"] if e["event"] == "end_job"}
        self.assertEqual(ended["a1-gate-2.c-001.a1"], "success")
        self.assert_within_cap()  # also: no HALT
        # Specs: the held step's and every earlier one untouched; the reopened one the same jobs at 3600 s.
        for name, (data, inode) in written.items():
            self.assertEqual(((specs / name).read_bytes(), (specs / name).stat().st_ino), (data, inode), name)
        reopened = json.loads((specs / "t13.a1.gate-arm.r2.json").read_text())
        self.assertEqual(reopened["lane"], "a1-gate-2")
        self.assertEqual([{**job, "timeout": 780} for job in reopened["jobs"]], held_spec["jobs"])
        self.assertEqual({job["timeout"] for job in json.loads((specs / "t13.a2.gate-arm.json").read_text())["jobs"]},
                         {3600})
        status = self.steps("status")
        self.assertEqual([e for e in status["events"] if "ruling" in e],
                         [{"step": "t13.a1.gate-arm", "ruling": {"reason": RULING}}])
        self.assertEqual(self.steps("next")["end"], end)
        # The generator ran from this checkout throughout and wrote nothing under it.
        self.assertEqual({name: (artifacts / name).exists() for name in existed}, existed)

if __name__ == "__main__":
    unittest.main()
