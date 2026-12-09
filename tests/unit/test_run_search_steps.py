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
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import tomllib
import unittest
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
                 c_meas=None, means=None, failures=()):
        self.plan = plan
        self.c_a, self.c_b, self.w_b = c_a, c_b, w_b
        self.spent, self.cap, self.raised = spent, cap, False
        self.c_meas = dict(c_meas or {})
        self.means = dict(means or {})
        self.failures = set(failures)  # (lane, label) of failed rollout chunks: their spare plays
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

    def ledger(self) -> dict:
        self.ledger_calls += 1
        spent = self.spent.get(self.ledger_calls, 152.0) if isinstance(self.spent, dict) else self.spent
        return {"spent_core_h": spent, "cap_core_h": self.cap, "raised": self.raised}

    def gate_means(self, path: Path) -> tuple[float, float]:
        return self.means.get(Path(path).stem, (20.0, 20.0))


@dataclass
class Entry:
    item: object
    value: object  # the Outcome sent, or the decision's value
    arms: dict  # the arm tuples after the step


def drive(facts: FakeFacts, exits: dict | None = None, plan: rss.Plan = PLAN) -> tuple[list[Entry], rss.End]:
    """Run the program to its end: every step exits 0 unless ``exits`` names it (``code`` or ``(code, command)``)."""
    exits = exits or {}
    ctx = rss.Ctx()
    gen = rss.M1(plan, facts, ctx).run()
    item = next(gen)
    trace = []
    for _ in range(20000):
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
            value = rss.Outcome(code, command)
        following = gen.send(value)
        trace.append(Entry(item, value, copy.deepcopy(ctx.arms)))
        item = following
    raise AssertionError("the program did not end")


def ids(trace) -> list[str]:
    return [entry.item.id for entry in trace]


def round_ids(task: int, arm: str, k: int, *, rollouts: bool) -> list[str]:
    prefix = f"t{task}.{arm}.r{k}"
    return ([f"{prefix}.rollouts", f"{prefix}.admit-batch"] if rollouts else []) + [
        f"{prefix}.{name}" for name in ("update", "admit-policy", "selection", "admit-arm", "acceptance")]


TASK11 = ["t11.checks", "t11.r0-sel", "t11.r0-sel.admit-arm", "t11.base-search", "t11.search-identity",
          "t11.base-search.admit-arm", "t11.replay", "t11.smoke-a.rollout", "t11.smoke-a.measure",
          "t11.smoke-a.admit-batch", "t11.smoke-a.update", "t11.smoke-a.admit-policy", "t11.smoke-a.play"]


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
    return next(entry for entry in trace if entry.item.id == step_id)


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

        def check(name, exits, expected, *, status="complete", facts=None, result=None):
            with self.subTest(name):
                trace, end = drive(facts or FakeFacts(), exits)
                self.assertEqual(ids(trace), expected)
                self.assertEqual(end.status, status, end.reason)
                if result is not None:
                    self.assertEqual({key: end.result[key] for key in result}, result)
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
        # B FAIL: every gate failed; the highest gate mean floors, a tie to the later stage (B).
        check("B FAIL, tie to B", {**two_fails, "t15.b.gate": rss.GATE_FAIL},
              a_fail + b_prefix() + b_rounds + gate_ids("t15.b") + final_ids(), result={"arm": "b"})
        check("B FAIL, A2 highest", {**two_fails, "t15.b.gate": rss.GATE_FAIL},
              a_fail + b_prefix() + b_rounds + gate_ids("t15.b") + final_ids(),
              facts=FakeFacts(means={"a1": (19.0, 20.0), "a2": (21.0, 20.0), "b": (20.5, 20.0)}),
              result={"arm": "a2", "stage": "A"})
        # Final one-arm: the ledger refuses final-base (#4c).
        trace, end = check("final one-arm", {"t16.final-base.admit-lane": cb.EXIT_REFUSED},
                           a_pass + continuation + cgate + final_ids(paired=False))
        self.assertFalse(end.final["paired"])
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
        for name, facts, last in (("smoke-a above 4.4 CPU-s per run", FakeFacts(c_a=4.41), "t11.smoke-a.measure"),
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
                    elif kinds <= {"selection-chunk", "final-chunk"} and lane != "smoke-a":
                        runs = 512 if kinds == {"final-chunk"} else 256
                        self.assertEqual([j["label"] for j in jobs], [f"c-{i:03d}" for i in range(runs // 8)])
                        self.assertEqual([j["args"][j["args"].index("--runs") + 1] for j in jobs],
                                         [f"{8 * i}:8" for i in range(runs // 8)])
                        self.assertEqual({(j["cpus"], j["timeout"]) for j in jobs}, {(8, 780 if search else 120)})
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
                reservations = {c[c.index("--name") + 1]: float(c[c.index("--reservation") + 1])
                                for e in trace if isinstance(e.item, rss.Step) for c in e.item.commands
                                if c[2] == "admit-lane"}
                expected = {"checks": 6, "r0-sel": 1.5, "base-search": 7.5, "smoke-a": 4, "r9": 24, "a1-u9": 4,
                            "a1-s9": 1.5, "a2-r12": 24, "a1-gate": 7.5, "final-cand": 12.5, "final-base": 12.5}
                if name == "B":
                    expected.update({"smoke-b": 11, "b-gate": 7.5, "b-u9": 2.5, "b-s11": 1.5,
                                     "b-r9": rss.ceil_core_h(rss.r_b(60.0, rss.t_b(2100.0)))})
                else:
                    expected.update({"a1-r16": 24, "a1-cgate": 7.5})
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
        """Spec §5 at T_B 4,500 and reconciled 152: c_B 68.3 passes the round-1 check at 700 and 68.4 does not (a STOP
        without C1's raise; with it, a single raise to 750); at 750, 75.3 raises and 75.4 STOPs. The round-j check
        gives short B; b-gate and final-cand are admitted before the first B rollout lane."""
        def verdict(c, *, spent=152.0, j=1, cap=700.0, raised=False, raised_cap=750.0):
            need = rss.funding_need(spent, j, rss.r_b(c, 4500), rss.PRODUCTION)
            return rss.funding_verdict(need, cap=cap, raised=raised, raised_cap=raised_cap, j=j)

        self.assertAlmostEqual(rss.funding_need(152.0, 1, 172.0), 152 + 3 * 176 + 20)
        self.assertEqual(verdict(68.3), "pass")
        self.assertEqual(verdict(68.4, raised_cap=700.0), "stop")  # 700 only: a budget STOP
        self.assertEqual(verdict(68.4), "raise")  # C1: fails at 700, passes at 750
        self.assertEqual(verdict(68.4, cap=750.0, raised=True), "pass")
        self.assertEqual(verdict(75.3), "raise")
        self.assertEqual(verdict(75.4), "stop")
        self.assertEqual(verdict(75.4, cap=750.0, raised=True), "stop")
        # The last-launch term binds at 68.3; the 10% term above c = 71.44.
        self.assertGreater(256 * 31 * 68.3 / 3600 + 2 * rss.bound_core_h(8, 4500), 1.1 * 8192 * 68.3 / 3600)
        self.assertEqual(rss.r_b(75.4, 4500), 1.1 * 8192 * 75.4 / 3600)
        # Round j: (4 - j) rounds left; failing at both caps is short B, never a STOP.
        self.assertEqual(verdict(69.0, spent=320.0, j=2), "pass")
        self.assertEqual(verdict(69.0, spent=400.0, j=2), "short")
        self.assertEqual(verdict(69.0, spent=560.0, j=3), "short")
        self.assertEqual(verdict(69.0, spent=500.0, j=3), "pass")
        self.assertEqual(verdict(69.0, spent=540.0, j=3), "raise")
        self.assertEqual(verdict(69.0, spent=540.0, j=3, cap=750.0, raised=True), "pass")
        self.assertEqual(verdict(69.0, spent=600.0, j=3, cap=750.0, raised=True), "short")
        self.assertEqual(rss.t_b(2100.0), 4200)
        self.assertEqual(rss.t_b(2101.0), 4500)
        # Through the program: the ring-fence before the first B rollout lane; the recorded figures.
        two_fails = {"t13.a1.gate": rss.GATE_FAIL, "t13.a2.gate": rss.GATE_FAIL}
        for c_b, expected in ((68.3, "pass"), (68.4, "raise"), (75.4, "stop")):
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
                self.assertEqual([c[c.index("--reservation") + 1] for c in fence], ["7.5", "12.5"])
                self.assertEqual(("t15.fund.r1.set-cap" in order), expected == "raise")
                if expected == "raise":
                    self.assertLess(order.index("t15.route"), order.index("t15.fund.r1.set-cap"))
                admit = step(trace, "t15.b.r9.rollouts").item.commands[0]
                self.assertEqual(float(admit[admit.index("--reservation") + 1]), fund["reservation_core_h"])
        # The round-2 check uses the measured rate of the completed B rounds.
        trace, _ = drive(FakeFacts(c_b=60.0, c_meas={9: 61.0, 10: 62.0}), two_fails)
        self.assertEqual(step(trace, "t15.fund.r2").value["c"], 61.0)
        self.assertEqual(step(trace, "t15.fund.r3").value["c"], 61.5)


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


# -- the controller rehearsal -------------------------------------------------------------------------------------

# 8 CPUs -> 0.01 and 700 core-h -> 0.875 under the 1 core-h cap; two rollout chunks per round; evaluation panels in
# 128-run chunks (admit-arm takes any tiling; the production 32 x 8 and 64 x 8 are tested above).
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
        # The gym-1.2.9 re-baseline arms the P11 replay joins (equal to the G_RUN arms' fixtures).
        for arm, identity in (("s1", None), ("s1-search", registry_tests.IDENTITY)):
            for directory in rss.rebaseline_dirs(self.plan, arm):
                first = int(directory.parent.name.split("-")[1]) * 8
                directory.mkdir(parents=True)
                for name, data in registry_tests.arm_chunk_files(first, 8, panel="selection-256", policy=PSHA,
                                                                 identity=identity, learner=G_RUN).items():
                    (directory / name).write_bytes(data)
        self.rounds = {PSHA: 8}  # policy SHA -> its round (an arm's policy_round)
        self.rewards = {name: tomllib.loads((REPO / path).read_text())["reward"]
                        for name, path in rss.CONFIGS.items()}
        self.config_names = {str(self.root / path): name for name, path in rss.CONFIGS.items()}
        self.stories: dict = {}
        self.executed: list[list[str]] = []

    # -- execution -------------------------------------------------------------------------------------------

    def call(self, main, argv, **kwargs) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(argv), **kwargs)
            except SystemExit as exit:
                code = exit.code
        return int(code or 0), out.getvalue(), err.getvalue()

    def steps(self, *argv) -> dict:
        code, out, err = self.call(rss.main, argv)
        self.assertEqual(code, 0, err)
        return json.loads(out)

    def execute(self, command: list[str]) -> int:
        self.assertEqual(command[0], "python3.12")
        script, argv = Path(command[1]).name, command[2:]
        self.assertEqual(Path(command[1]).parent, self.root / "scripts/neural")
        self.executed.append(command)
        if script == "cpu_budget.py":
            code, out, err = self.call(cb.main, argv, io=self.io, poll_s=5.0, manifest_window_s=60.0)
        else:
            main = {"native_registry.py": nr.main, "run_gates.py": run_gates.main,
                    "run_search_steps.py": rss.main}[script]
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
            files = registry_tests.chunk_files(first, count, round_index=int(value("--round")),
                                               parent=job_["expect"]["parent_sha256"], identity=search)
            summary = json.loads(files["summary.json"])
            summary["aggregates"]["censored"] = {}  # the producer's censor histogram, read by the C11 stop rule
            files["summary.json"] = json.dumps(summary).encode()
            outputs = {f"run/{name}": data.decode() for name, data in files.items()}
        elif job_["kind"] in ("selection-chunk", "final-chunk") and value("--panel") == "smoke":
            outputs = {"run/summary.json": {"aggregates": {"runs": 8, "censored": {}}}}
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
        return {"outputs": outputs or None, "run_s": 1.0, "cpu_rate": float(job_["cpus"]) * 0.5}

    def rehearse(self) -> tuple[dict, list[str]]:
        self.steps("init", "--g-run", G_RUN)
        order = []
        for _ in range(500):
            pending = self.steps("next")
            if pending["step"] is None:
                return pending["end"], order
            order.append(pending["step"])
            if "lane_spec" in pending:
                spec = pending["lane_spec"]
                self.assertEqual(json.loads(Path(pending["spec_file"]).read_text()), spec)
                for job_ in spec["jobs"]:
                    self.io.scenarios[cb.job_id(spec["lane"], job_["label"])] = self.scenario(spec["lane"], job_)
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
        self.assertEqual((end["result"]["arm"], end["result"]["stage"]), ("b", "B"))  # every gate failed: tie to B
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
        self.assertEqual(json.loads((self.plan.gates / "replay-p11.json").read_text())["status"], "PASS")
        self.assertIn("RUN-SEARCH-FINAL", (self.plan.gates / "final.json").read_text())
        gate = json.loads((self.plan.gates / "b.json").read_text())
        self.assertEqual((gate["gate"], gate["verdict"]), ("RUN-SEARCH", "FAIL"))
        kinds = [entry["kind"] for entry in ei.registry_entries("gym-1.2.9")]
        self.assertEqual(kinds.count("batch"), 1 + 1 + 6 + 1 + 3)  # smoke-a, r9, a1/a2 x 3, smoke-b, B x 3
        self.assert_within_cap()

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

    def test_controller_rehearsal_a_pass(self):
        """A pass: A1's gate PASSes, A2's FAILs; the continuation's gate PASSes; paired final-512."""
        self.stories.update({"a1-gate": BETTER, "a1-cgate": BEST})
        self.expected_nonzero = frozenset({"t13.a2.gate"})
        end, order = self.rehearse()
        self.assertEqual(end["status"], "complete", end)
        self.assertEqual((end["result"]["arm"], end["result"]["stage"], end["result"]["policy_round"]),
                         ("a1", "continuation", 16))
        self.assertTrue(end["final"]["paired"])
        self.assertLess(order.index("t14.final-cand.admit-lane"), order.index("t14.a1.r13.rollouts"))
        self.assertFalse(any(step_.startswith("t15") for step_ in order))
        self.assertEqual(order[-1], "t16.final")
        self.assertEqual(json.loads((self.plan.gates / "a1.json").read_text())["verdict"], "PASS")
        self.assertEqual(json.loads((self.plan.gates / "a1-continuation.json").read_text())["verdict"], "PASS")
        self.assert_within_cap()


if __name__ == "__main__":
    unittest.main()
