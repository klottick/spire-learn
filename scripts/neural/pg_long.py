#!/usr/bin/env python3.12
"""PG-LONG (decision 2026-12-11): plain S1 run-policy PG from the A2 round-12 policy, in gated 8-round blocks.

A host tool (stdlib) that prints the commands of each round and keeps PG-LONG's state; it runs nothing itself. It
reuses M1's step generator (``run_search_steps``) for every rendered lane spec and command shape, and nothing of its
history. Every emitted command calls the gated checkout's scripts (the ledger header's root, ``$G``) and every
evidence read is of that checkout's registry and job outputs, whichever checkout runs this script.

```sh
python3.12 pg_long.py init --g-run G_RUN --block-cap 160     # once (only the approved G_RUN and 160)
python3.12 pg_long.py round --round K                         # print round K's next step (JSON); run its commands
python3.12 pg_long.py round --round K --replay                # a lane's job failed: replay it whole as <lane>-2
python3.12 pg_long.py accept --round K --exit N               # record the round's stage2-round exit
python3.12 pg_long.py round --round 21 --eval-only            # B8: the extra rollout batch and its admission
python3.12 pg_long.py gate --b0-lane B0 --b8-lane B8 [--out FILE]  # the argv round prints: 0 PASS, 5 FAIL, 2 error
python3.12 pg_long.py next-block --cap 110                    # after a PASS: B8 becomes the next block's B0
python3.12 pg_long.py status
```

- **A round** is M1's stage-A round (``run_search_steps.M1.a_round``) under new lane names: rollouts ``pl-r<K>``
  (64 chunks of 256 runs and the spare, sampled, S1 combat, stop at 328 censored runs), ``admit-batch``, the PG update
  ``pl-u<K>`` (``run-search-a2.toml``), ``admit-policy``, the S1 ``selection-256`` arm ``pl-s<K>``, ``admit-arm`` and
  the pinned ``stage2-round`` against the last accepted arm and ``r0-sel``. ``round`` derives the round's next step
  from the evidence (the ledger's lanes, the registry's entries) and prints only that step: each step needs what the
  one before admitted (a batch seq, a policy SHA, an arm seq).
- **Limits** follow the previous rollout round (``a2-r12`` for round 13): the chunk timeout is 3 x its slowest chunk
  wall (every chunk with a measured wall, failed ones included), rounded up to a minute and at least 600 s; the lane reserves the larger of 1.5 x its reconciled charge and
  spec §8's last launch ``63 x 256 x c + 2 x bound``.
- **The block cap**: the block's PG-LONG lanes' commitment (an open lane its reservation or more, a closed lane its
  reconciled spend, as the ledger commits them) plus the round's lanes not yet admitted must fit the block cap.
- **A failed lane** (its ``lane`` command's HALT names its job failure or its reservation exhaustion) is replayed whole
  once per block as ``<lane>-2``; anything else, or a second failed lane in the block, stops for the user (exit 6).
- **Holds** (exit 6, ``held`` set; decision §5): before a closed rollout lane's ``admit-batch``, and before any
  ``--replay``, every job the ledger booked in the lane must have its record, and every failed one (a spare-replaced
  one too) must have timed out (its digested ``manifest-final.json``, read nonblocking as a regular file, says
  ``timed_out: true``); a job-failure HALT's named job must have a record that failed and timed out (an exhaustion
  may name an unbooked job). Anything else is a fault. Before ``admit-batch`` (B8 too) the
  lane's reconciled CPU-s per completed run must be at most 5.
- **Pinned values**: ``init`` takes only G_RUN ``3319f3d`` and block cap 160; ``next-block`` only 110; three blocks.
- **The state** is ``<state dir>/state/pg-long.json``, replaced atomically under ``state/pg-long.lock``.
- **The gate** reads only the current block's B0 (saved by ``accept`` of block 1's first round, or by
  ``next-block``) and B8, replay-resolved. Each must be the whole ``0:16384`` schedule of the block's first or
  evaluation round, played by its pinned parent. It reads each lane's admitted batch (the registry's batch entry, its chain verified; each job's
  ``runs.jsonl`` and ``fights.jsonl`` read once and refused unless they have the admitted digests) and computes the
  pre-registered criteria with ``run_gates``'s field definitions, after ``native_registry``'s act, kind, outcome and
  censor-consistency (``check_run_censor``) checks.

Importing this module has no side effects.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import sys

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from scripts.neural import cpu_budget as cb  # noqa: E402
from scripts.neural import native_registry as nr  # noqa: E402
from scripts.neural import run_gates as rg  # noqa: E402
from scripts.neural import run_search_steps as rss  # noqa: E402
from spire_learn.neural import epoch_import as ei  # noqa: E402
from spire_learn.neural import rollout_batch as rb  # noqa: E402

SCHEMA = "spire-learn-pg-long-v1"
SCRIPT = Path(__file__).resolve()
# The start (decision 2026-12-11): the A2 round-12 policy, its rollouts, update and selection arm (M1's lanes).
START_SHA = "e3574946b8123df5f893bc4f1461524aa402027924191e159105ddfc24fbb345"
START_ROUND = 12
START_ROLLOUTS, START_UPDATE_JOB, START_SELECTION, R0_LANE = "a2-r12", "a2-u12.update.a1", "a2-s12", "r0-sel"
CONFIG = "a2"  # run-search-a2.toml, unchanged
FIRST_ROUND, BLOCK_ROUNDS = 13, 8
CHUNKS = 64
RUNS = CHUNKS * rss.ROLLOUT_CHUNK_RUNS  # 16,384
STOP_CENSORED = rss.A_STOP_CENSORED  # 2% of 16,384 scheduled runs, rounded up
UPDATE_RESERVATION = rss.RESERVATIONS["a-update"]
SELECTION_RESERVATION = rss.RESERVATIONS["selection"]
MIN_TIMEOUT_S, TIMEOUT_FACTOR, TIMEOUT_STEP_S, CHARGE_FACTOR = 600, 3, 60, 1.5
MAX_CPU_S_PER_RUN = 5.0  # decision §5: rollout cost above this abandons PG-LONG
G_RUN = "3319f3d52e72fe22d3188bb190afeba5327778a5"  # $G's approved revision (M1's G_RUN)
BLOCK_CAPS = (160.0, 110.0, 110.0)  # core-h: block 1, then at most two further blocks (decision 2026-12-11 §3)
ACT3_FACTOR, FLOORS_MARGIN, MAX_CENSORED_SHARE = Fraction(8, 5), Fraction(6, 5), Fraction(1, 50)
EXIT_OK, EXIT_ERROR, EXIT_FAIL, EXIT_STOP = 0, 2, 5, 6
DECISION = "decision 2026-12-11"


class Stop(Exception):
    """Stop for the user (exit 6)."""


class Hold(Stop):
    """Stop for the user and mark the state held (exit 6): a fault or the cost limit (decision §5)."""


def _error(message: str) -> rss.StepsError:
    return rss.StepsError(message)


def self_command(verb: str, *args) -> list[str]:
    return ["python3.12", str(SCRIPT), verb, *map(str, args)]


# -- state -----------------------------------------------------------------------------------------------------------

def state_path(state_dir: Path) -> Path:
    return state_dir / "state" / "pg-long.json"


@contextlib.contextmanager
def locked(state_dir: Path):
    path = state_dir / "state" / "pg-long.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def load_state(state_dir: Path) -> dict:
    path = state_path(state_dir)
    try:
        state = json.loads(path.read_text())
    except FileNotFoundError:
        raise _error(f"{path} does not exist: run init first") from None
    except ValueError as error:
        raise _error(f"{path} is not JSON ({error})") from None
    if not isinstance(state, dict) or state.get("schema") != SCHEMA:
        raise _error(f"{path} is not a {SCHEMA} state")
    return state


def save_state(state_dir: Path, state: dict) -> None:
    rss._write_atomic(state_path(state_dir), json.dumps(state, indent=1, sort_keys=True) + "\n")


def make_plan(state_dir: Path, root: Path, g_run: str) -> rss.Plan:
    ledger = state_dir / cb.LEDGER_NAME
    try:
        base_cap = float(json.loads(ledger.read_text())["header"]["cap_core_h"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise _error(f"the ledger {ledger} has no readable header ({error})") from None
    return rss.Plan(root=root, state_dir=state_dir, g_run=g_run, base_cap=base_cap)


def check_gated(root: Path, g_run: str) -> None:
    gated = rss.gated_state(root)
    if gated.get("head") != g_run or gated.get("dirty"):
        raise _error(f"the gated checkout {root} is not clean at G_RUN {g_run} ({gated}); nothing is emitted")


# -- host evidence ---------------------------------------------------------------------------------------------------

class Facts(rss.HostFacts):
    """M1's evidence reader, plus lookups that may find nothing and the ledger's lanes."""

    def entry(self, kind: str, match, what: str) -> dict | None:
        found = [entry for entry in self._entries() if entry.get("kind") == kind and match(entry)]
        if len(found) > 1:
            raise _error(f"{len(found)} registry {kind} entries for {what}, not at most one")
        return found[0] if found else None

    def lanes(self) -> dict:
        """Every ledger lane: status, reservation, reconciled CPU-s and spend (reconciled plus live exposure), the
        figures ``cpu_budget.py status`` prints."""
        with cb.Ledger.open(self.plan.state_dir / cb.LEDGER_NAME, cap_core_h=self.plan.base_cap) as ledger:
            return {name: {"status": lane["status"], "reservation_core_h": lane["reservation_core_h"],
                           "reconciled_cpu_s": ledger.reconciled_cpu_s(name),
                           "spent_cpu_s": ledger.reconciled_cpu_s(name) + ledger.running_exposure_cpu_s(name)}
                    for name, lane in ledger.snapshot()["lanes"].items()}

    def booked(self, lane: str) -> list[str]:
        """The jobs the ledger booked in ``lane`` (live or reconciled)."""
        with cb.Ledger.open(self.plan.state_dir / cb.LEDGER_NAME, cap_core_h=self.plan.base_cap) as ledger:
            return sorted(jid for jid, job in ledger.snapshot()["jobs"].items() if job["lane"] == lane)

    def job_record(self, jid: str) -> dict | None:
        """A job's validated host record, or None if it is missing or damaged."""
        try:
            return nr.load_job(jid)[0]
        except nr.AdmissionRefused:
            return None

    def halt(self) -> str | None:
        path = self.plan.state_dir / cb.HALT_NAME
        if not path.exists():
            return None
        text = path.read_text().strip()
        try:
            return str(json.loads(text)["reason"])
        except (ValueError, KeyError, TypeError):
            return text


def in_lane(lane: str):
    return lambda entry: {rss.lane_of(job) for job in entry["jobs"]} == {lane}


def batch_entry(facts, lane: str) -> dict | None:
    return facts.entry("batch", in_lane(lane), f"lane {lane}")


def batch_jobs(facts, lane: str) -> tuple[list[str], list[str]]:
    """A finished rollout lane's batch: its successful jobs, and ``J_OLD=J_NEW`` if one chunk failed and the spare
    played (M1's ``batch_jobs``)."""
    records = facts.records(lane)
    labels = {rss.chunk_label(i) for i in range(CHUNKS)}
    spare = rss.chunk_label(CHUNKS)
    ok = [rec["job_id"] for rec in records if (rec.get("end") or {}).get("status") == "success"]
    failed = [rec["job_id"] for rec in records if (rec.get("end") or {}).get("status") != "success"]
    replaces = []
    if spare in {rec["label"] for rec in records}:
        if len(failed) != 1 or failed[0].split(".")[1] not in labels:
            raise _error(f"lane {lane}: its spare played, but its failures are {failed}, not one chunk")
        replaces = [f"{failed[0]}={cb.job_id(lane, spare)}"]
    elif failed:
        raise _error(f"lane {lane}: failed jobs {failed} without the spare")
    expected = (labels - {failed[0].split(".")[1]}) | {spare} if replaces else labels
    if {jid.split(".")[1] for jid in ok} != expected or len(ok) != len(expected):
        raise _error(f"lane {lane}: its successful jobs {sorted(ok)} are not the schedule's chunks")
    return ok, replaces


# -- limits and the block cap --------------------------------------------------------------------------------------

def rollout_limits(walls_s, reconciled_cpu_s: float, runs: int, *, target_runs: int | None = None,
                   cost_factor: float = 1.0) -> dict:
    """A rollout lane's chunk timeout and reservation from the previous rollout round: its slowest chunk wall, its
    reconciled charge and its completed runs.

    With ``target_runs`` (DISTILL-10X's recording rule) the lane plays that many runs at c = ``cost_factor`` x the
    previous round's CPU-s per completed run: the charge is 1.5 x ``target_runs`` x c and the last launch
    (``target_runs`` - 256) x c + 2 x bound. Without it, PG-LONG's 64-chunk formulas apply (and no factor)."""
    walls = [float(wall) for wall in walls_s]
    if not walls or runs <= 0 or not all(math.isfinite(w) and w >= 0 for w in walls):
        raise _error("the previous rollout round has no measured chunk")
    if target_runs is None and cost_factor != 1.0:
        raise _error("a cost factor applies only with target_runs")
    timeout = max(MIN_TIMEOUT_S, math.ceil(TIMEOUT_FACTOR * max(walls) / TIMEOUT_STEP_S) * TIMEOUT_STEP_S)
    bound = rss.bound_core_h(rss.GAMEPLAY_CPUS, timeout)
    target = {}
    if target_runs is None:
        c = reconciled_cpu_s / runs
        last_launch = (CHUNKS - 1) * rss.ROLLOUT_CHUNK_RUNS * c / cb.CORE_H_CPU_S + 2 * bound
        charge = CHARGE_FACTOR * reconciled_cpu_s / cb.CORE_H_CPU_S
        reservation = rss.ceil_core_h(max(charge, last_launch))
    else:
        if type(target_runs) is not int or target_runs <= 0:
            raise _error(f"target_runs must be a positive int, got {target_runs!r}")
        if not (math.isfinite(cost_factor) and cost_factor > 0):
            raise _error(f"cost_factor must be positive and finite, got {cost_factor!r}")
        if not (math.isfinite(reconciled_cpu_s) and reconciled_cpu_s >= 0):
            raise _error(f"the previous rollout round's reconciled charge {reconciled_cpu_s!r} is not a finite "
                         "nonnegative CPU-s total")
        c = cost_factor * reconciled_cpu_s / runs
        last_launch = (target_runs - rss.ROLLOUT_CHUNK_RUNS) * c / cb.CORE_H_CPU_S + 2 * bound
        charge = CHARGE_FACTOR * target_runs * c / cb.CORE_H_CPU_S
        try:  # a finite total can still put the reservation past what ceil_core_h can round
            reservation = rss.ceil_core_h(max(charge, last_launch)) if math.isfinite(max(charge, last_launch)) \
                else math.inf
        except ArithmeticError:
            reservation = math.inf
        if not math.isfinite(reservation):
            raise _error(f"the recording rule is out of range for the reconciled charge {reconciled_cpu_s!r} CPU-s")
        target = {"target_runs": target_runs, "cost_factor": cost_factor}
    return {"slowest_wall_s": max(walls), "reconciled_cpu_s": reconciled_cpu_s, "runs": runs, "cpu_s_per_run": c,
            "timeout_s": timeout, "bound_core_h": bound, "last_launch_core_h": last_launch, "charge_core_h": charge,
            "reservation_core_h": reservation, **target}


def measure(facts, lanes: dict, lane: str, **limits) -> dict:
    """``rollout_limits`` of a closed rollout lane: walls of its successful chunks (``charge_end_t -
    charge_start_t``), the ledger's reconciled charge (failed work included) and 256 runs per successful chunk.
    ``limits`` (``target_runs``, ``cost_factor``) pass through to ``rollout_limits``."""
    if (lanes.get(lane) or {}).get("status") != "closed":
        raise _error(f"the previous rollout lane {lane} is not closed")
    ends = [rec.get("end") or {} for rec in facts.records(lane)]
    walls = [end["charge_end_t"] - end["charge_start_t"] for end in ends
             if end.get("charge_start_t") is not None and end.get("charge_end_t") is not None]
    runs = sum(end.get("status") == "success" for end in ends) * rss.ROLLOUT_CHUNK_RUNS
    return {"lane": lane, **rollout_limits(walls, lanes[lane]["reconciled_cpu_s"], runs, **limits)}


def timed_out(rec: dict) -> bool:
    """A failed job's ``manifest-final.json`` says the runner timed it out: reached as the admission path reaches it
    (``epoch_import._open_policy_directory`` and ``_read_leaf``: no-follow, nonblocking, a regular file only), with the
    digest its record holds. Damaged or missing evidence is False (a hold), never a hang."""
    expected = (rec.get("end") or {}).get("manifest_final_sha256")
    what = f"job {rec.get('job_id')} directory"
    try:
        fd, _ = ei._open_policy_directory(Path(rec["job_dir"]), what)
        try:
            data = ei._read_leaf(fd, "manifest-final.json", what)
        finally:
            os.close(fd)
        final = json.loads(data)
    except (ei.NativeTrustError, OSError, ValueError, KeyError, TypeError):
        return False
    return expected is not None and rss._sha256(data) == expected and isinstance(final, dict) \
        and final.get("timed_out") is True


def check_failures(facts, lane: str, cited: str | None = None) -> None:
    """Every job the ledger booked in ``lane`` must have its record, and every failed one (a spare-replaced one too)
    must have timed out; ``cited``, the job a job-failure HALT names, must have a record that failed and timed out.
    Anything else is a fault under decision §5: a hold, with no admission and no replay."""
    def hold(why: str) -> Hold:
        return Hold(f"{why}: a fault under {DECISION} §5, for the user")

    records = {}
    for jid in [*facts.booked(lane), *([cited] if cited is not None else [])]:
        records[jid] = facts.job_record(jid)
        if records[jid] is None:
            raise hold(f"job {jid} of lane {lane} has no usable job record")
    if cited is not None and (records[cited].get("end") or {}).get("status") == "success":
        raise hold(f"job {cited}, which the HALT names, did not fail")
    for jid, rec in records.items():
        if (rec.get("end") or {}).get("status") != "success" and not timed_out(rec):
            raise hold(f"job {jid} failed without a runner timeout (manifest-final.json timed_out is not true)")


def check_cost(lanes: dict, lane: str, facts) -> None:
    """A closed rollout lane's reconciled CPU-s per completed run, before its batch is admitted (decision §5)."""
    runs = sum((rec.get("end") or {}).get("status") == "success" for rec in facts.records(lane)) \
        * rss.ROLLOUT_CHUNK_RUNS
    cost = lanes[lane]["reconciled_cpu_s"] / runs if runs else math.inf
    if cost > MAX_CPU_S_PER_RUN:
        raise Hold(f"lane {lane} cost {cost:.3f} CPU-s per completed run, over {MAX_CPU_S_PER_RUN} ({DECISION} "
                   "§5): for the user")


def eval_round(block: dict) -> int:
    return block["first_round"] + BLOCK_ROUNDS


def block_lanes(block: dict) -> set[str]:
    """The lanes a block books: rollouts of its rounds and of its evaluation round (block 1 also its first round's;
    a later block's first rollouts are the previous block's B8), updates and selections of its training rounds, each
    with its replay."""
    first, last = block["first_round"], eval_round(block)
    bases = [f"pl-r{k}" for k in range(first + (block["index"] > 1), last + 1)]
    bases += [f"pl-{kind}{k}" for k in range(first, last) for kind in "us"]
    return {name for base in bases for name in (base, f"{base}-2")}


def commitment_core_h(lane: dict) -> float:
    spent = lane["spent_cpu_s"]
    if lane["status"] == "open":
        spent = max(lane["reservation_core_h"] * cb.CORE_H_CPU_S, spent)
    return spent / cb.CORE_H_CPU_S


def block_spend(block: dict, lanes: dict) -> float:
    names = block_lanes(block)
    return float(sum(commitment_core_h(lane) for name, lane in lanes.items() if name in names))


# -- a round ---------------------------------------------------------------------------------------------------------

def resolve(state: dict, base: str) -> str:
    return f"{base}-2" if base in state["replays"] else base


def spec_file(plan: rss.Plan, lane: str) -> Path:
    return plan.state_dir / "state" / "specs" / f"pg-long-{lane}.json"


def lane_commands(plan: rss.Plan, spec: dict, reservation: float, *, spec_path: Path | None = None) -> list[list[str]]:
    """M1's lane step: admit (with the spec's stop rule and abandon limit), run the spec (at ``spec_path``, default
    PG-LONG's ``spec_file``), close."""
    name = spec["lane"]
    limits = ["--stop-censored-at", spec["stop_censored_at"]] if spec.get("stop_censored_at") is not None else []
    if spec.get("abandon_cpu_s_per_run") is not None:
        limits += ["--abandon-cpu-s-per-run", rss._fmt(spec["abandon_cpu_s_per_run"])]
    return [plan.budget("admit-lane", "--name", name, "--reservation", rss._fmt(reservation), *limits),
            plan.budget("lane", "--spec", spec_file(plan, name) if spec_path is None else spec_path),
            plan.budget("close-lane", "--name", name)]


def acceptance_command(plan: rss.Plan, state: dict, k: int, sel_seq: int, policy_sha: str) -> list[str]:
    arm = state["arm"]
    return plan.gate("stage2-round", "--candidate-arm", sel_seq, "--candidate-sha", policy_sha, "--candidate-round", k,
                     "--previous-arm", arm["sel_arm_seq"], "--previous-sha", arm["policy_sha"],
                     "--round0-arm", state["r0_arm_seq"], "--round0-sha", rss.PSHA,
                     "--out", plan.gates / f"pl-r{k}-acceptance.json")


def policy_of(plan: rss.Plan, entry: dict) -> rss.Policy:
    return rss.Policy(entry["seq"], plan.root / entry["path"], entry["digests"][ei.SUMMARY], entry["round"])


def gate_lanes(state: dict) -> tuple[str, str]:
    """The current block's B0 (saved once its batch was admitted, replay-resolved) and B8 (replay-resolved)."""
    block = state["block"]
    if block.get("b0_lane") is None:
        raise _error(f"block {block['index']} has no admitted B0 yet")
    return block["b0_lane"], resolve(state, f"pl-r{eval_round(block)}")


def gate_command(plan: rss.Plan, state: dict) -> list[str]:
    b0, b8 = gate_lanes(state)
    return self_command("gate", "--b0-lane", b0, "--b8-lane", b8,
                        "--out", plan.gates / f"pg-long-block{state['block']['index']}.json")


def check_round(state: dict, k: int, eval_only: bool) -> None:
    if state.get("held"):
        raise _error(f"PG-LONG is held: {state['held']}")
    last = eval_round(state["block"])
    if k != state["next_round"]:
        raise _error(f"round {k} is not the next round ({state['next_round']})")
    if eval_only != (k == last):
        raise _error(f"round {last} is block {state['block']['index']}'s evaluation round: it, and only it, is "
                     "played with --eval-only")


def round_lanes(state: dict, k: int, eval_only: bool) -> list[tuple[str, str]]:
    kinds = ("r",) if eval_only else ("r", "u", "s")
    return [(kind, f"pl-{kind}{k}") for kind in kinds]


def lane_spec_for(plan, facts, state: dict, k: int, kind: str, name: str, lanes: dict, policy=None,
                  batch_seq=None) -> tuple[dict, float, dict | None]:
    """A round's lane spec under ``name`` and its reservation (and the rollout limits)."""
    arm = state["arm"]
    if kind == "r":
        previous = START_ROLLOUTS if k == FIRST_ROUND else resolve(state, f"pl-r{k - 1}")
        limits = measure(facts, lanes, previous)
        spec = rss.rollout_spec(plan, name, round_index=k, parent_dir=Path(arm["policy_path"]),
                                parent_sha=arm["policy_sha"], search=None, chunks=CHUNKS,
                                timeout=limits["timeout_s"], stop_censored_at=STOP_CENSORED)
        return spec, limits["reservation_core_h"], limits
    if kind == "u":
        update = rss.pg_job(plan, parent_dir=Path(arm["policy_path"]), parent_sha=arm["policy_sha"],
                            batch_seq=batch_seq, config=CONFIG, config_sha=facts.config_sha(CONFIG), round_index=k,
                            search=None, timeout=rss.PG_A[1])
        return rss.lane_spec(name, [update], parallel=1), UPDATE_RESERVATION, None
    spec = rss.eval_spec(plan, name, panel=rss.SELECTION_PANEL, policy_dir=policy.path, policy_sha=policy.sha,
                         search=None)
    return spec, SELECTION_RESERVATION, None


def round_step(plan: rss.Plan, facts, state: dict, k: int, *, eval_only: bool) -> dict:
    """Round ``k``'s next step from the evidence: a lane (admit, run, close), an admission, the acceptance, or (an
    evaluation round, once its batch is admitted) none, with the gate command."""
    halt = facts.halt()
    if halt is not None:
        raise _error(f"the ledger is HALTed ({halt}): if it is this round's lane failure, run round --round {k} "
                     "--replay; otherwise it is the user's to clear")
    lanes = facts.lanes()
    names = {kind: resolve(state, base) for kind, base in round_lanes(state, k, eval_only)}
    arm = state["arm"]
    out = {"round": k}

    def lane_step(step: str, kind: str, **inputs) -> dict:
        spec, reservation, limits = lane_spec_for(plan, facts, state, k, kind, names[kind], lanes, **inputs)
        commands = lane_commands(plan, spec, reservation)
        lane = {"name": spec["lane"], "reservation_core_h": reservation,
                "stop_censored_at": spec.get("stop_censored_at")}
        return {**out, "step": step, "commands": commands, "lane": lane, "lane_spec": spec,
                "spec_file": str(spec_file(plan, spec["lane"])), **({"limits": limits} if limits else {})}

    def command_step(step: str, command: list[str], **extra) -> dict:
        return {**out, "step": step, "commands": [command], **extra}

    def closed(kind: str) -> bool:
        if names[kind] not in lanes:
            return False
        if lanes[names[kind]]["status"] != "closed":
            raise _error(f"lane {names[kind]} is open: run its close-lane if its lane command succeeded; if that "
                         f"failed, see round --round {k} --replay")
        return True

    if not closed("r"):
        return lane_step("rollouts", "r")
    batch = batch_entry(facts, names["r"])
    if batch is None:
        check_failures(facts, names["r"])
        check_cost(lanes, names["r"], facts)
        jobs, replaces = batch_jobs(facts, names["r"])
        return command_step("admit-batch", plan.registry(
            "admit-batch", "--scope", "production", "--round", k, "--parent-sha", arm["policy_sha"], "--scheduled",
            f"0:{RUNS}", "--search-identity", rb.NO_SEARCH, "--jobs", *jobs,
            *[arg for pair in replaces for arg in ("--replaces", pair)], "--g-run", plan.g_run))
    if (batch["round"], batch["parent_sha256"], batch["search_identity"]) != (k, arm["policy_sha"], None):
        raise _error(f"lane {names['r']}'s batch {batch['seq']} is round {batch['round']} of "
                     f"{batch['parent_sha256']}, not round {k} of the arm's {arm['policy_sha']} without search")
    if eval_only:
        return {**out, "step": None, "next": gate_command(plan, state)}
    if not closed("u"):
        return lane_step("update", "u", batch_seq=batch["seq"])
    jid = cb.job_id(names["u"], "update")
    entry = facts.entry("run-policy", lambda e: e.get("job") == jid, f"job {jid}")
    if entry is None:
        return command_step("admit-policy", plan.registry(
            "admit-policy", "--job", jid, "--batch-seq", batch["seq"], "--config-sha", facts.config_sha(CONFIG),
            "--scope", "production", "--g-run", plan.g_run))
    policy = policy_of(plan, entry)
    if not closed("s"):
        return lane_step("selection", "s", policy=policy)
    sel = facts.entry("arm", in_lane(names["s"]), f"lane {names['s']}")
    if sel is None:
        return command_step("admit-arm", plan.registry(
            "admit-arm", "--panel", rss.SELECTION_PANEL, "--policy-sha", policy.sha, "--search-identity",
            rb.NO_SEARCH, "--jobs", *[rec["job_id"] for rec in facts.records(names["s"])], "--g-run", plan.g_run))
    if sel["policy_sha256"] != policy.sha:
        raise _error(f"lane {names['s']}'s arm plays {sel['policy_sha256']}, not {policy.sha}")
    return command_step("acceptance", acceptance_command(plan, state, k, sel["seq"], policy.sha),
                        then=self_command("accept", "--round", k, "--exit", "N"),
                        exits={"0": "accepted: the arm advances", "5": "rejected: the round is discarded",
                               "6": "STOP: a censor margin of 3 or more", "2": "STOP: an input error"})


def replay_step(plan: rss.Plan, facts, state: dict, k: int, *, eval_only: bool) -> tuple[dict, str]:
    """The round's latest lane failed: replay it whole as ``<lane>-2`` (close it, clear its HALT, then the fresh
    lane), once per block. Returns the step and the replayed base lane."""
    lanes = facts.lanes()
    present = [(kind, base) for kind, base in round_lanes(state, k, eval_only)
               if base in lanes or base in state["replays"]]
    if not present:
        raise _error(f"round {k} has no lane to replay")
    kind, base = present[-1]
    replayed = base in state["replays"]
    if replayed and f"{base}-2" in lanes:
        raise Stop(f"lane {base} was replayed as {base}-2 already: a second failed lane in block "
                   f"{state['block']['index']} stops for the user")
    others = [name for name in state["replays"] if name != base and name in block_lanes(state["block"])]
    if others:
        raise Stop(f"lane {others[0]} was replayed in block {state['block']['index']} already: a second failed "
                   "lane in a block stops for the user")
    halt = facts.halt()
    failure = re.compile(rf"lane {re.escape(base)}(?:: second failure \((?P<second>[^)\s]+)\)|: job (?P<job>\S+) "
                         r"failed \(| is at its reservation:)")
    match = failure.match(halt) if halt is not None else None
    if (halt is None and not replayed) or (halt is not None and match is None):
        raise Stop(f"the ledger's HALT ({halt}) is not lane {base}'s job failure or reservation exhaustion: stop for "
                   "the user")
    # A job-failure HALT names its job, which must have failed and timed out; an exhaustion may name an unbooked job.
    check_failures(facts, base, cited=(match.group("second") or match.group("job")) if match else None)
    name = f"{base}-2"
    inputs = {}
    if kind == "u":
        inputs["batch_seq"] = batch_entry(facts, resolve(state, f"pl-r{k}"))["seq"]
    elif kind == "s":
        jid = cb.job_id(resolve(state, f"pl-u{k}"), "update")
        inputs["policy"] = policy_of(plan, facts.entry("run-policy", lambda e: e.get("job") == jid, f"job {jid}"))
    spec, reservation, limits = lane_spec_for(plan, facts, state, k, kind, name, lanes, **inputs)
    commands = [plan.budget("close-lane", "--name", base)] if lanes.get(base, {}).get("status") == "open" else []
    if halt is not None:
        commands.append(plan.budget("clear-halt", "--reason", f"PG-LONG: lane {base} failed ({halt}); replayed "
                                    f"whole as {name}, block {state['block']['index']}'s one replay ({DECISION})"))
    commands += lane_commands(plan, spec, reservation)
    step = {"round": k, "step": {"r": "rollouts", "u": "update", "s": "selection"}[kind], "replay_of": base,
            "commands": commands, "lane": {"name": name, "reservation_core_h": reservation,
                                           "stop_censored_at": spec.get("stop_censored_at")},
            "lane_spec": spec, "spec_file": str(spec_file(plan, name)), **({"limits": limits} if limits else {})}
    return step, base


def check_cap(state: dict, lanes: dict, step: dict, k: int, eval_only: bool) -> dict:
    """The block's commitment plus the round's lanes not yet admitted must fit the block cap."""
    block = state["block"]
    pending = 0.0
    for kind, base in round_lanes(state, k, eval_only):
        name = resolve(state, base)
        if name in lanes:
            continue
        if step.get("lane", {}).get("name") == name:
            pending += step["lane"]["reservation_core_h"]
        elif kind == "r":
            raise _error(f"round {k}'s rollout lane {name} is not admitted")  # it is always the first step
        else:
            pending += UPDATE_RESERVATION if kind == "u" else SELECTION_RESERVATION
    spend = block_spend(block, lanes)
    if spend + pending > block["cap_core_h"] + 1e-9:
        raise _error(f"block {block['index']}'s cap: {spend:.6f} core-h committed plus round {k}'s {pending:.6f} "
                     f"core-h exceeds the block cap {block['cap_core_h']}")
    return {"index": block["index"], "cap_core_h": block["cap_core_h"], "spend_core_h": spend,
            "round_reservations_core_h": pending}


def write_spec(step: dict) -> None:
    """The lane spec, written once (an existing file must be identical)."""
    data = json.dumps(step["lane_spec"], indent=1, sort_keys=True) + "\n"
    path = Path(step["spec_file"])
    if path.exists():
        if path.read_text() != data:
            raise _error(f"{path} exists with another lane spec")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(data)
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


# -- the gate --------------------------------------------------------------------------------------------------------

def _jsonl(data: bytes, what: str) -> list[dict]:
    try:
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    except (ValueError, UnicodeDecodeError) as error:
        raise _error(f"{what} is not JSON lines ({error})") from None
    if not all(isinstance(row, dict) for row in rows):
        raise _error(f"{what} holds a row that is not an object")
    return rows


def load_batch(facts, lane: str) -> dict:
    """Lane ``lane``'s admitted batch: the registry's batch entry (its chain verified) and each job's ``runs.jsonl``
    and ``fights.jsonl``, read once through no-follow opens and refused unless they have the admitted digests; the
    run rows must cover the admitted index set exactly once, and each fight row belong to one of them."""
    entry = batch_entry(facts, lane)
    if entry is None:
        raise _error(f"lane {lane} has no admitted batch")
    if entry["scope"] != "production" or entry["search_identity"] is not None:
        raise _error(f"lane {lane}'s batch {entry['seq']} is not a production batch without search")
    root = ei.repository_root()
    rows, fight_rows = [], []
    for jid in entry["jobs"]:
        output = rb.rollout_job_directory(root, jid, entry["scope"]) / rb.CHUNK_OUTPUT
        what = f"batch {entry['seq']} job {jid}"
        try:
            fd, _ = ei._open_policy_directory(output, what)
            try:
                for name, sink in (("runs.jsonl", rows), ("fights.jsonl", fight_rows)):
                    digest = entry["digests"][jid].get(f"{rb.CHUNK_OUTPUT}/{name}")
                    if digest is None:
                        raise _error(f"{what}: the batch admitted no {name}")
                    data = ei._read_leaf(fd, name, what)
                    if rss._sha256(data) != digest:
                        raise _error(f"{what}: {name} does not have the admitted digest")
                    sink.extend(_jsonl(data, f"{what} {name}"))
            finally:
                os.close(fd)
        except ei.NativeTrustError as error:
            raise _error(str(error)) from None
    indices = [row.get("index") for row in rows]
    expected = [index for first, count in entry["index_set"] for index in range(first, first + count)]
    if not all(type(index) is int for index in indices) or sorted(indices) != expected:
        raise _error(f"lane {lane}: its run rows are not its admitted index set exactly once")
    owners = {row["index"]: row.get("run_id") for row in rows}
    fights: dict[int, list[dict]] = {}
    for fight in fight_rows:
        if type(fight.get("run")) is not int or owners.get(fight["run"], ()) != fight.get("run_id"):
            raise _error(f"lane {lane}: a fight row ({fight.get('run')!r}, {fight.get('run_id')!r}) is no run's")
        fights.setdefault(fight["run"], []).append(fight)
    return {"lane": lane, "seq": entry["seq"], "round": entry["round"], "parent_sha256": entry["parent_sha256"],
            "scheduled": entry["scheduled"], "rows": rows, "fights": fights}


def gate_batches(facts, state: dict) -> tuple[dict, dict]:
    """The current block's B0 and B8 (``gate_lanes``), each bound to its schedule (``0:16384``, all of it), its round
    (the block's first round and evaluation round) and its parent pin (the policy that played it)."""
    block = state["block"]
    batches = []
    for lane, round_index, parent in zip(gate_lanes(state), (block["first_round"], eval_round(block)),
                                         (block.get("b0_parent_sha256"), state["arm"]["policy_sha"])):
        batch = load_batch(facts, lane)
        found = (batch["scheduled"], len(batch["rows"]), batch["round"], batch["parent_sha256"])
        if found != ({"first": 0, "count": RUNS}, RUNS, round_index, parent):
            raise _error(f"lane {lane}'s batch has schedule, runs, round and parent {found}, not "
                         f"(0:{RUNS}, {RUNS}, {round_index}, {parent})")
        batches.append(batch)
    return batches[0], batches[1]


def batch_report(batch: dict) -> dict:
    """The raw counts, with ``run_gates``'s field definitions: Act 3 reached is ``act_reached >= 3``, the Act 1 boss
    counts every ``act == 1`` boss fight row (escapes and censors included) as an entry and ``victory`` as a win
    (``act1_boss``), and censoring is ``censored_count`` (a cap or a Ruling-2 fault censor)."""
    rows = batch["rows"]
    if not rows:
        raise _error(f"lane {batch['lane']}: its batch has no runs")
    for row in rows:
        for field, kind in (("index", int), ("floors_reached", int), ("act_reached", int), ("censored", bool)):
            if type(row.get(field)) is not kind:
                raise _error(f"lane {batch['lane']}: run {row.get('index')!r} has no {kind.__name__} {field}")
        where = f"lane {batch['lane']} run {row['index']}"
        fights = batch["fights"].get(row["index"], ())
        labels_ok = 1 <= row["act_reached"] <= 4 and all(
            type(f.get("act")) is int and 1 <= f["act"] <= 4 and f.get("kind") in nr.ARM_FIGHT_KINDS
            and f.get("outcome") in nr.ARM_FIGHT_OUTCOMES for f in fights)
        if not labels_ok:  # native_registry.check_arm_completeness's act, kind and outcome labels
            raise _error(f"{where}: an act_reached or a fight's act, kind or outcome is not a producer label")
        try:
            nr.check_run_censor(where, row, fights)
        except nr.AdmissionRefused as error:
            raise _error(str(error)) from None
    try:
        censoring = rg.censored_count(rows)
    except rg.GateInputError as error:
        raise _error(f"lane {batch['lane']}: {error}") from None
    act1 = rg.act1_boss(rows, batch["fights"])
    floors = sum(row["floors_reached"] for row in rows)
    return {"lane": batch["lane"], "seq": batch["seq"], "round": batch["round"],
            "parent_sha256": batch["parent_sha256"], "n": len(rows), "floors_sum": floors,
            "mean_floors": floors / len(rows), "act3_reached": sum(row["act_reached"] >= 3 for row in rows),
            "act1_boss": {key: act1[key] for key in ("won", "entered", "rate")}, "censoring": censoring}


def evaluate_gate(b0: dict, b8: dict) -> dict:
    """Gate PG-LONG (pre-registered, B8 against B0): PASS needs all four criteria, in exact arithmetic."""
    r0, r8 = batch_report(b0), batch_report(b8)
    a0, a8 = r0["act1_boss"], r8["act1_boss"]
    criteria = {
        "act3_reached": {"b0": r0["act3_reached"], "b8": r8["act3_reached"],
                         "threshold": float(ACT3_FACTOR * r0["act3_reached"]),
                         "pass": r8["act3_reached"] >= ACT3_FACTOR * r0["act3_reached"]},
        "mean_floors": {"b0": r0["mean_floors"], "b8": r8["mean_floors"],
                        "threshold": float(Fraction(r0["floors_sum"], r0["n"]) + FLOORS_MARGIN),
                        "pass": Fraction(r8["floors_sum"], r8["n"]) >= Fraction(r0["floors_sum"], r0["n"])
                        + FLOORS_MARGIN},
        "act1_boss_rate": {"b0": a0, "b8": a8, "pass": a0["entered"] > 0 and a8["entered"] > 0
                           and Fraction(a8["won"], a8["entered"]) >= Fraction(a0["won"], a0["entered"])},
        "censored": {"b0": r0["censoring"]["total"], "b8": r8["censoring"]["total"],
                     "max_share": float(MAX_CENSORED_SHARE),
                     "pass": all(r["censoring"]["total"] <= MAX_CENSORED_SHARE * r["n"] for r in (r0, r8))},
    }
    return {"gate": "PG-LONG", "verdict": "PASS" if all(c["pass"] for c in criteria.values()) else "FAIL",
            "criteria": criteria, "batches": {"b0": r0, "b8": r8}}


# -- commands --------------------------------------------------------------------------------------------------------

def _context(state_dir: Path, state: dict) -> tuple[rss.Plan, object]:
    plan = make_plan(state_dir, Path(state["root"]), state["g_run"])
    return plan, Facts(plan)


def cmd_init(g_run: str, block_cap: float) -> dict:
    if g_run != G_RUN:
        raise _error(f"--g-run must be the approved G_RUN {G_RUN}")
    if block_cap != BLOCK_CAPS[0]:
        raise _error(f"--block-cap must be block 1's approved cap {BLOCK_CAPS[0]:g}")
    state_dir = nr.state_directory()
    with locked(state_dir):
        path = state_path(state_dir)
        if path.exists():
            raise _error(f"{path} exists; PG-LONG's state is never restarted")
        root = rss.ledger_root(state_dir)
        gated = rss.gated_state(root)
        if gated.get("head") != g_run or gated.get("dirty"):
            raise _error(f"--g-run {g_run} is not the gated checkout {root}'s clean head ({gated})")
        a2 = json.loads((state_dir / "state" / "a2.json").read_text())
        with rss.bind_root(root):
            plan = make_plan(state_dir, root, g_run)
            facts = Facts(plan)
            policy, sel, r0 = facts.policy(START_UPDATE_JOB), facts.arm(START_SELECTION), facts.arm(R0_LANE)
        expected = {"policy_path": str(policy.path), "policy_sha": START_SHA, "policy_round": START_ROUND,
                    "sel_arm_seq": sel.seq, "accepted_in_stage": True}
        if {key: a2.get(key) for key in expected} != expected or (policy.sha, policy.round, sel.policy_sha,
                                                                  r0.policy_sha) != (START_SHA, START_ROUND,
                                                                                     START_SHA, rss.PSHA):
            raise _error(f"state/a2.json {a2} is not the A2 round-12 arm the registry holds ({expected})")
        state = {"schema": SCHEMA, "g_run": g_run, "root": str(root), "r0_arm_seq": r0.seq,
                 "arm": {key: expected[key] for key in ("policy_path", "policy_sha", "policy_round", "sel_arm_seq")},
                 "block": {"index": 1, "first_round": FIRST_ROUND, "cap_core_h": BLOCK_CAPS[0],
                           "b0_lane": None, "b0_parent_sha256": None},
                 "next_round": FIRST_ROUND, "replays": [], "rounds": {}, "held": None}
        save_state(state_dir, state)
    return {"init": str(path), "state": state}


def cmd_round(k: int, *, eval_only: bool, replay: bool) -> dict:
    state_dir = nr.state_directory()
    with locked(state_dir):
        state = load_state(state_dir)
        check_round(state, k, eval_only)
        with rss.bind_root(Path(state["root"])):
            plan, facts = _context(state_dir, state)
            check_gated(plan.root, plan.g_run)
            lanes = facts.lanes()
            try:
                if replay:
                    step, base = replay_step(plan, facts, state, k, eval_only=eval_only)
                else:
                    step = round_step(plan, facts, state, k, eval_only=eval_only)
            except Hold as hold:
                save_state(state_dir, {**state, "held": str(hold)})
                raise
            if replay:
                state = {**state, "replays": sorted(set(state["replays"]) | {base})}
                if base in lanes:  # its commands close it first: it commits its spend, not its reservation
                    lanes[base]["status"] = "closed"
            if step["step"] is not None:
                step["block"] = check_cap(state, lanes, step, k, eval_only)
            if "lane_spec" in step:
                write_spec(step)
            if replay:
                save_state(state_dir, state)
    step["shell"] = [rss._shell(command) for command in step.get("commands", [])]
    step["commands"] = [[str(part) for part in command] for command in step.get("commands", [])]
    if "next" in step:
        step["next"] = [str(part) for part in step["next"]]
    if "then" in step:
        step["then"] = [str(part) for part in step["then"]]
    return step


def cmd_accept(k: int, code: int) -> dict:
    state_dir = nr.state_directory()
    with locked(state_dir):
        state = load_state(state_dir)
        if state.get("held"):
            raise _error(f"PG-LONG is held: {state['held']}")
        if k != state["next_round"] or k >= eval_round(state["block"]):
            raise _error(f"round {k} is not the next training round ({state['next_round']})")
        outcome = {"exit": code}
        if code in (rss.GATE_PASS, rss.GATE_FAIL):
            with rss.bind_root(Path(state["root"])):
                plan, facts = _context(state_dir, state)
                jid = cb.job_id(resolve(state, f"pl-u{k}"), "update")
                entry = facts.entry("run-policy", lambda e: e.get("job") == jid, f"job {jid}")
                sel = facts.entry("arm", in_lane(resolve(state, f"pl-s{k}")), f"round {k}'s selection")
                if entry is None or sel is None:
                    raise _error(f"round {k} has no admitted policy and selection arm")
                policy = policy_of(plan, entry)
                receipt = rss.round_receipt(acceptance_command(plan, state, k, sel["seq"], policy.sha))
                evidence = rss.read_receipt(receipt, code)
            if not evidence["valid"]:
                raise _error(f"the acceptance document does not confirm exit {code}: {evidence['error']}")
            outcome.update(accepted=code == rss.GATE_PASS, policy_sha=policy.sha, sel_arm_seq=sel["seq"],
                           document_sha256=evidence["sha256"])
            block = state["block"]
            if k == block["first_round"] and block.get("b0_lane") is None:  # B0: block 1's first rollouts
                lane = resolve(state, f"pl-r{k}")
                with rss.bind_root(Path(state["root"])):
                    if batch_entry(facts, lane) is None:
                        raise _error(f"round {k}'s rollout lane {lane} has no admitted batch")
                block.update(b0_lane=lane, b0_parent_sha256=state["arm"]["policy_sha"])
            if code == rss.GATE_PASS:
                state["arm"] = {"policy_path": str(policy.path), "policy_sha": policy.sha, "policy_round": k,
                                "sel_arm_seq": sel["seq"]}
            state["next_round"] = k + 1
        else:
            outcome["held"] = True
            state["held"] = (f"round {k}: stage2-round exited {code} (6: a censor STOP; 2: an input error; other: "
                             "unknown): stop for the user")
        state["rounds"][str(k)] = outcome
        save_state(state_dir, state)
    return {"round": k, **outcome, "arm": state["arm"], "next_round": state["next_round"], "held": state["held"]}


def cmd_gate(b0_lane: str, b8_lane: str, out: Path | None) -> tuple[int, dict]:
    """Gate PG-LONG on the current block's B0 and B8 only (the lanes given must be the state's)."""
    state_dir = nr.state_directory()
    state = load_state(state_dir)
    if (b0_lane, b8_lane) != gate_lanes(state):
        raise _error(f"the current block's B0 and B8 are {gate_lanes(state)}, not {(b0_lane, b8_lane)}")
    with rss.bind_root(Path(state["root"])):
        _, facts = _context(state_dir, state)
        report = evaluate_gate(*gate_batches(facts, state))
    if out is not None:
        with Path(out).open("x") as handle:
            handle.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return (EXIT_OK if report["verdict"] == "PASS" else EXIT_FAIL), report


def cmd_next_block(cap: float) -> tuple[int, dict]:
    state_dir = nr.state_directory()
    with locked(state_dir):
        state = load_state(state_dir)
        block = state["block"]
        last = eval_round(block)
        if state.get("held"):
            raise _error(f"PG-LONG is held: {state['held']}")
        if state["next_round"] != last:
            raise _error(f"block {block['index']} has training rounds left (next {state['next_round']})")
        if block["index"] >= len(BLOCK_CAPS):
            raise _error(f"block {block['index']} is the last block")
        if cap != BLOCK_CAPS[block["index"]]:
            raise _error(f"--cap must be block {block['index'] + 1}'s approved cap {BLOCK_CAPS[block['index']]:g}")
        b0_lane, b8_lane = gate_lanes(state)
        with rss.bind_root(Path(state["root"])):
            _, facts = _context(state_dir, state)
            report = evaluate_gate(*gate_batches(facts, state))
        if report["verdict"] == "PASS":
            state["block"] = {"index": block["index"] + 1, "first_round": last, "cap_core_h": cap,
                              "b0_lane": b8_lane, "b0_parent_sha256": state["arm"]["policy_sha"]}
        else:
            state["held"] = (f"gate PG-LONG FAIL in block {block['index']}: run-policy PG with frozen S1 is closed "
                             f"({DECISION})")
        state.setdefault("gates", []).append({"block": block["index"], "b0_lane": b0_lane,
                                              "b8_lane": b8_lane, "verdict": report["verdict"]})
        save_state(state_dir, state)
    return (EXIT_OK if report["verdict"] == "PASS" else EXIT_FAIL), {"gate": report, "state": state}


def next_action(state: dict, facts) -> str:
    if state.get("held"):
        return f"held: {state['held']}"
    k, last = state["next_round"], eval_round(state["block"])
    if k < last:
        return f"round --round {k}"
    if batch_entry(facts, resolve(state, f"pl-r{last}")) is None:
        return f"round --round {last} --eval-only"
    if state["block"]["index"] >= len(BLOCK_CAPS):
        return "gate: the last block (after a PASS, the report-only search pair is outside this tool)"
    return "gate, then next-block --cap 110 on a PASS (the decision pre-authorises blocks 2 and 3)"


def cmd_status() -> dict:
    state_dir = nr.state_directory()
    state = load_state(state_dir)
    with rss.bind_root(Path(state["root"])):
        _, facts = _context(state_dir, state)
        lanes = facts.lanes()
        block = state["block"]
        return {"state": state, "next": next_action(state, facts), "halt": facts.halt(),
                "block": {"index": block["index"], "cap_core_h": block["cap_core_h"],
                          "spend_core_h": block_spend(block, lanes),
                          "lanes": sorted(name for name in lanes if name in block_lanes(block))}}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pg_long.py", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="start PG-LONG's state at the A2 round-12 arm (once)")
    init.add_argument("--g-run", required=True)
    init.add_argument("--block-cap", type=float, required=True, help="block 1's cap: only the approved 160")
    round_ = sub.add_parser("round", help="print round K's next step")
    round_.add_argument("--round", type=int, required=True)
    round_.add_argument("--eval-only", action="store_true", help="the block's evaluation round (B8)")
    round_.add_argument("--replay", action="store_true", help="replay the round's failed lane whole as <lane>-2")
    accept = sub.add_parser("accept", help="record round K's stage2-round exit")
    accept.add_argument("--round", type=int, required=True)
    accept.add_argument("--exit", type=int, required=True, dest="exit_code")
    gate = sub.add_parser("gate", help="gate PG-LONG on the current block's B0 and B8 (the lanes `round` prints; "
                          "exit 0 PASS, 5 FAIL, 2 input error)")
    gate.add_argument("--b0-lane", required=True)
    gate.add_argument("--b8-lane", required=True)
    gate.add_argument("--out", type=Path)
    block = sub.add_parser("next-block", help="after the block's gate PASSes, start the next block")
    block.add_argument("--cap", type=float, required=True, help="the next block's cap: only the approved 110")
    sub.add_parser("status", help="print the state, the block's spend and the next action")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    code = EXIT_OK
    try:
        if os.environ.get(ei.RUNNER_OUTPUT_ENV):
            raise _error(f"the controller never runs inside a runner ({ei.RUNNER_OUTPUT_ENV} is set)")
        if args.command == "init":
            out = cmd_init(args.g_run, args.block_cap)
        elif args.command == "round":
            out = cmd_round(args.round, eval_only=args.eval_only, replay=args.replay)
        elif args.command == "accept":
            out = cmd_accept(args.round, args.exit_code)
        elif args.command == "gate":
            code, out = cmd_gate(args.b0_lane, args.b8_lane, args.out)
        elif args.command == "next-block":
            code, out = cmd_next_block(args.cap)
        else:
            out = cmd_status()
    except Stop as stop:
        print(f"STOP: {stop}", file=sys.stderr)
        return EXIT_STOP
    except (rss.StepsError, cb.BudgetRefused, nr.AdmissionRefused, OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
