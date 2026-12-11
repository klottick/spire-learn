#!/usr/bin/env python3.12
"""RUN-SEARCH M1 controller steps (plan Tasks 11-16; spec §6b, §5 and §8): every lane spec, admission, gate command and
state transition the controller runs after ``G_RUN``.

The controller drives M1 as a loop of three host commands. ``init`` ran once (it checks that the ledger header's
checkout ``$G`` is clean at ``G_RUN``, and records that root in the history). Since Task 13a the generator itself runs
from the main checkout ``$M`` while ``$G`` stays at ``G_RUN``:

```sh
python3.12 $M/scripts/neural/run_search_steps.py init --g-run G_RUN       # once (done, from $G)
python3.12 $M/scripts/neural/run_search_steps.py next                      # print the pending step (JSON)
#   ... run the step's "commands" in order; stop at the first nonzero exit ...
python3.12 $M/scripts/neural/run_search_steps.py record --step ID --exit N [--command I]
python3.12 $M/scripts/neural/run_search_steps.py rule --step ID --reason TEXT   # only under a user ruling
```

Every command after ``init`` reads the evidence (registry, job outputs, policies) of the history's recorded root,
whichever checkout the generator runs from (``history_root``). Emitted container and admission commands call the
gated root's host scripts (``cpu_budget.py``, ``native_registry.py``, ``run_gates.py``); the generator's own
subcommands call the generator that is running (``GENERATOR``).

- **The program.** ``M1.run`` is the whole of Tasks 11-16 as one generator, in plan order: the gated selectors, the
  baseline arms and the P11 replay, the stage-A smoke, stage A (round 9 shared, then the two arms round by round),
  the stage-A gates, then the continuation (#1c) or stage B (#1d, #1e, #4a, C1), then ``final-512`` (#4b, #4c). It
  yields one ``Step`` at a time (a short command list whose first nonzero exit ends it) and receives the step's
  ``Outcome``; every branch of spec §6b is decided from those exit codes and from the host evidence (``HostFacts``:
  the supervisor's job records, the canonical registry, the ledger and the gate documents).
- **Decisions** that read mutable evidence (the smoke measurements, the stage-B funding checks) are ``Decision`` items:
  ``next`` evaluates each once and records its value with the evidence it used, so replaying the history never
  re-decides.
- **History.** ``state/m1.json`` in the supervisor's host state (``native_registry.state_directory()``, never mounted)
  holds ``G_RUN`` and every recorded outcome and decision. Each command replays the program over it, so the history is
  the authority; the arm tuples of spec §6b (``{policy_path, policy_sha, policy_round, sel_arm_seq,
  accepted_in_stage}``) are written whole to ``state/<arm>.json`` (``a1``, ``a2``, ``b``) after every change.
- **Lane specs** are written to ``state/specs/<step>.json`` and run with ``cpu_budget.py lane --spec``; job IDs are
  the supervisor's global ``<lane>.<label>.a<attempt>``. Timeouts, CPUs and reservations are spec §8's; rollout lanes
  carry their predeclared spare (A ``c-064`` ``16384:256``, B ``c-032`` ``8192:256``) and the C11 stop rules (A 328
  censored runs; B 164 and 90 CPU-s per completed run; each smoke 6).

Helpers the steps call: ``search-identity`` (C7: writes ``$FR/search-identity.json`` from ``base-search``'s
provenance, checked against ``SCFG``), ``replay`` (C12: the P11 determinism replay, which also checks both sides'
revisions and input identities) and ``admit-final-base`` (#4c: exit 4 only for a refusal for reservation room alone).
``status`` prints the history and arm states. Public information only: every input is a job's own output, an admitted
registry entry or the ledger.

- **Gate receipts.** A gate step's ``receipt`` is captured from its own command: the document path, the gate (the
  mode), panel, every outcome-defining pin as given (``alpha`` included) and the admitted arms. ``record`` checks the
  document once against it (the producer's recorded pins and alpha, the verdict the exit means, the arms, finite
  means) and keeps the evidence in the history with the exit; routing (acceptance, the stage-A, continuation and B
  gates, #1e) reads only that recorded copy. The check never raises: a missing, damaged or mismatched document is
  recorded as invalid evidence with the exit, and M1 holds.
- **Rulings (Task 13a).** An evaluation arm's lane step (the lanes ``admit-arm`` admits) whose ``lane`` command exits 1
  (a job failed or timed out; HALT) holds as a ``Held`` end. ``rule`` records a user ruling on it, and the step reopens
  as ``<step>.r2`` (then ``.r3`` ...) in the fresh lane ``<lane>-2``, as three ``reopen`` phases, each safe to run
  again: ``open`` closes the held lane, clears its HALT with the ruling's reason and admits the new lane at the
  current reservation; ``lane`` runs the gated ``cpu_budget.py lane`` on the same jobs at the current constants,
  under the attempt's non-blocking lane lock (inherited by the gated child, so it is held while the child lives),
  and keeps its exit and result in a strictly checked receipt: exit 1 only for the supervisor's own report of a
  single job failure, and any exit inconsistent with its result is published as exit 2 (without a receipt, only a
  proven all-success continues; anything else is exit 2); ``close`` closes it. Any crash of the ``reopen`` command
  is exit 2. **Task 15a:** a stage-B rollout lane step whose ``lane`` command exits 3 (its reservation exhausted;
  HALT) is a ``Held`` hold too. ``rule`` accepts it only when the ledger shows that lane's exhaustion alone, and records
  the extension with the ruling (``lane_extension``: reconciled spend plus the bounds of the unplayed chunks and the
  spare). The step reopens as ``<step>.x2`` in the same lane with the same phases: ``open`` amends the reservation (an
  ``amend_lane_reservation`` ledger commit; G_RUN's cpu_budget.py reads the lane record, never the log) and clears the
  HALT; ``lane`` plays only the unplayed chunks; ``close`` closes the lane. Rounds 2 and 3 are sized at 1.15 x c_meas.
  Every other hold, and any other step's failure, stays a STOP.
- **The gated checkout and the history lock.** ``init`` starts the history at the ledger header's checkout;
  ``next``, ``rule`` and ``reopen`` refuse (exit 2, nothing emitted) unless the history's root is that checkout and it
  is clean at ``G_RUN`` (read-only git queries); ``record`` stays available. ``state/m1.lock`` serializes every
  history writer's load, transition and save.
- **Smoke A's envelope.** The play runs in lane ``smoke-a-play`` (the 6-run stop is the rollout's), booked at its
  full job bound only if closed ``smoke-a``'s reconciled spend plus that bound fits 4 core-h; otherwise a STOP.
- **The end.** ``complete`` with ``closing`` ``recommendation`` (a stage-A or continuation candidate, or a B PASS:
  ``result``) or ``all-fail`` (no ``result``; ``final.candidate`` is the report-only fallback, P18); or ``hold``.
- **Commands** are absolute ``python3.12 <checkout>/scripts/neural/<script>.py`` lines that run from any directory
  without ``PYTHONPATH`` (each script puts its checkout on ``sys.path`` when run as a script).

``_TEST_SIZING`` and ``_TEST_IO`` are the unit tests' private overrides (a synthetic cap rehearsal); production never
sets them. Importing this module has no side effects.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, Decimal
import hashlib
import json
import math
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Callable

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from scripts.neural import cpu_budget as cb  # noqa: E402
from scripts.neural import native_registry as nr  # noqa: E402
from scripts.neural import repin_determinism as completeness  # noqa: E402
from spire_learn.neural import epoch_import as ei  # noqa: E402
from spire_learn.neural import rollout_batch as rb  # noqa: E402
from spire_learn.neural.gym_contracts import PINNED_CONTRACT  # noqa: E402

# -- pinned constants (plan "Pinned constants"; spec §4, §5, §6, §8) -------------------------------------------------

PSHA = ei.PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]
S1CK = ei.PINNED_IMPORTS["s1"]["target_checkpoint_sha256"]
SCFG = rb.SCFG
EPOCH = "gym-1.2.9"
ROLLOUT_SEED, SELECTION_SEED, FINAL_SEED = 2026120201, 2026120101, 2026120301
A_ROUNDS, CONTINUATION_ROUNDS, B_ROUNDS = (9, 10, 11, 12), (13, 14, 15, 16), (9, 10, 11)
SMOKE_A_ROUND, SMOKE_B_ROUND = 62, 61
START_ROUND = 8  # the imported stage-2 policy's round (P0 = $P, PSHA: Task 3 gave TRAINED, so no boss-init)
ROLLOUT_CHUNK_RUNS = 256
SMOKE_PLAY_RUNS = 8
SELECTION_PANEL, FINAL_PANEL = "selection-256", "final-512"
FINAL_BASE_LANE = "final-base"
PANEL_RUNS = {SELECTION_PANEL: 256, FINAL_PANEL: 512}
PANEL_SEEDS = {SELECTION_PANEL: SELECTION_SEED, FINAL_PANEL: FINAL_SEED}
PANEL_KINDS = {SELECTION_PANEL: "selection-chunk", FINAL_PANEL: "final-chunk"}
PARALLEL = "8"  # the gameplay entry's workers per container (--cpus 8 --parallel 8)
GATED_SELECTORS = ("--run-policy-pg", "--run-policy-v4", "--run-policy-repair", "--repin-129-gym",
                   "--repin-129-censor")
SEARCH_PLAYER = "teacher:onemove-10x-v2"
TEACHERS = Path("configs/neural/search-teacher-gym-1.2.4/teachers-probe.json")
SEARCH_KINDS = "elite,boss"
CONFIGS = {name: Path(f"configs/neural/run-decisions/run-search-{name}.toml")
           for name in ("a1", "a2", "b-floors", "b-wins", "smoke")}
BOSS_CHECK_ROUND0 = Path("run-decisions/s2-round0/train/summary.json")  # under $A (plan Task 3 Step 6)
# The gym-1.2.9 re-baseline (docs/neural-gym-1.2.9-rebaseline.md): every arm the P11 replay joins was played at it.
REBASELINE_REVISION = "0fc27ef2f8505b84cc54e1f75fb00ed5e4b430ff"
BOSS_CHECK_CHUNKS = 16

# Job sizes (spec §8 "Job timeouts"): (cpus, timeout s).
S1_EVAL = (8, 120)  # an S1 selection or smoke-play chunk of 8 runs
S1_ROLLOUT = (8, 600)  # an S1 rollout chunk of 256 runs
# A search selection or final chunk of 8 runs. The user's ruling of 2026-12-10 (spec §8 "Calls") raised it from 780 s
# after job a1-gate.c-007.a1 timed out at Task 13: the trained policy plays deeper under search than the import the
# 780 s was sized from. Bound 8 x (3600 + 300) / 3600 = 8.666667 core-h. Gate statistics are unchanged.
SEARCH_EVAL = (8, 3600)
# base-search keeps the timeout it was played with at Task 11 (before the ruling), as it keeps its 7.5 core-h: a
# 3600 s chunk's bound (8.67 core-h) would not fit that lane at all.
BASE_SEARCH_TIMEOUT = 780
SMOKE_B_TIMEOUT = 4500  # the B smoke's search rollout chunk; B rounds use T_B from it
PG_A = (8, 1200)  # a PG update on 16,384 runs (and the smoke's)
PG_B = (8, 600)  # a PG update on 8,192 runs
SELECTOR = (4, 3600)
BOSS_CHECK = (2, 3600)
BOSS_INIT = (2, 1800)
GAMEPLAY_CPUS = 8

# Lane reservations in core-h (spec §8 "Reservations"; RS-C1). The 2026-12-10 ruling resized the search gate and
# final lanes by §8's last-launch rule at 90 CPU-s per search run (measured 72.9 on a1-gate, 73.1 on base-search) and
# the new search-chunk bound: gate 31 x 8 x 90 / 3600 + 8.67 = 14.87 -> 16; final 63 x 8 x 90 / 3600 + 8.67 = 21.27
# -> 22. base-search (already played) stays 7.5.
RESERVATIONS = {"checks": 6.0, "r0-sel": 1.5, "base-search": 7.5, "smoke-a": 4.0, "a-round": 24.0, "a-update": 4.0,
                "selection": 1.5, "gate": 16.0, "final": 22.0, "smoke-b": 11.0, "b-update": 2.5, "b-selection": 1.5}
U = RESERVATIONS["b-update"] + RESERVATIONS["b-selection"]  # 4: the per-round non-rollout reserve of stage B
F = RESERVATIONS["gate"] + RESERVATIONS["final"]  # 38: the ring-fenced B gate arm and final-512 candidate
BASE_CAP, RAISED_CAP = 700.0, 750.0  # C1: the raise to 750 only if stage B is reached and its rounds need it

# Stop rules (C11; spec §1 "The 2% rule", §4 P14/P15, §5).
A_STOP_CENSORED, B_STOP_CENSORED, SMOKE_STOP_CENSORED = 328, 164, 6
B_ABANDON_CPU_S_PER_RUN = 90.0
# User ruling 2026-12-11 (Task 15a): rounds j >= 2 size R_B and the funding check from the measured cost with 15%
# headroom, c = 1.15 x c_meas (round 1 measured 68.49 CPU-s per run against the smoke's c_B of 62.65).
B_C_HEADROOM = 1.15
# A ledger amendment of an exhausted rollout lane's reservation under a ruling (Task 15a): the lane record's
# ``reservation_core_h`` and this log event, in one commit. G_RUN's cpu_budget.py reads the lane record, never the log.
AMEND_EVENT = "amend_lane_reservation"
SMOKE_A_MAX_CPU_S_PER_RUN = 4.4

M1_SCHEMA = "spire-learn-run-search-m1-v1"
REPLAY_SCHEMA = "spire-learn-run-search-replay-v1"
REPLAY_FIELDS = ("floors_reached", "terminal_reason", "censored", "censor_reason", "censor_detail", "censor_fight")
EXIT_OK, EXIT_ERROR, EXIT_STOP = 0, 2, 6
EXIT_NO_ROOM = cb.EXIT_REFUSED  # admit-final-base: refused for reservation room alone (#4c: a one-arm final)
GATE_PASS, GATE_FAIL, GATE_STOP, GATE_INPUT = 0, 5, 6, 2
GATE_VERDICTS = {GATE_PASS: "PASS", GATE_FAIL: "FAIL", GATE_STOP: "STOP"}


@dataclass(frozen=True)
class Sizing:
    """The run's geometry and budget scale. Production is spec §8's; a unit test may scale CPUs, reservations and the
    B reserves by ``scale`` (with the ledger's cap) and shrink the rollout schedules, to rehearse every step against
    the fake runner under a synthetic cap (with fewer, larger evaluation chunks; ``admit-arm`` takes any tiling of
    the panel)."""

    scale: float = 1.0
    a_chunks: int = 64
    b_chunks: int = 32
    eval_chunk_runs: int = 8  # an evaluation chunk's runs (Task 9: selection-256 32 x 8, final-512 64 x 8)

    def cpus(self, base: int):
        return base if self.scale == 1.0 else base * self.scale

    def core_h(self, base: float) -> float:
        return base if self.scale == 1.0 else base * self.scale


PRODUCTION = Sizing()
# The generator actually running: its own subcommands (``record``, ``rule``, ``search-identity``, ``replay``,
# ``admit-final-base``) are emitted with this path, which may be another checkout than the gated root whose host
# scripts every container and admission command calls (Task 13a: M1 keeps $G at G_RUN).
GENERATOR = Path(__file__).resolve()
_TEST_SIZING: Sizing | None = None  # test-only: the rehearsal's synthetic sizing
_TEST_IO: cb.HostIO | None = None  # test-only: the supervisor's host I/O, for the gated root's revision check
# Test-only: runs a reopened lane's gated ``cpu_budget.py lane`` command in place of a subprocess (the fake runner).
_TEST_RUN_GATED: Callable[[list[str]], tuple[int, str]] | None = None  # -> (exit, stdout)
REOPEN_PHASES = ("open", "lane", "close")
# Test-only: reads a tracked file as pinned at a revision (the rehearsal's gated root is not a git checkout).
_TEST_PINNED_READ: Callable[[Path, str, Path], bytes] | None = None


class StepsError(Exception):
    """The history, the host evidence or the arguments are not usable: an input error (exit 2)."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fmt(value) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() else repr(value)


def ceil_core_h(value: float) -> float:
    """A reservation rounded up to 1e-6 core-h, so a formula's exact fit is never lost to float rounding."""
    return float(Decimal(repr(value)).quantize(Decimal("0.000001"), rounding=ROUND_CEILING))


# -- B funding (spec §5; RS-C1; C1) --------------------------------------------------------------------------------

def bound_core_h(cpus: float, timeout_s: float) -> float:
    """A job's booked bound ``cpus × (timeout + 300 s)`` in core-h (RS-C2)."""
    return cpus * (timeout_s + cb.CLEANUP_TAIL_S) / cb.CORE_H_CPU_S


def t_b(w_b: float) -> int:
    """The B chunk timeout ``ceil(2 × w_B / 300) × 300`` from the B smoke's chunk wall time."""
    return int(math.ceil(2 * w_b / 300.0)) * 300


def r_b(c: float, t_b_s: float, sizing: Sizing = PRODUCTION) -> float:
    """``R_B(c) = max(1.1 × N × c / 3600, (N − 256) × c / 3600 + 2 × bound_B)`` core-h, N = 8,192 runs: 10% over the
    expected spend, or the last launch after one failure (the other chunks, the failed job at its bound and the spare's
    bound), whichever is larger."""
    runs = sizing.b_chunks * ROLLOUT_CHUNK_RUNS
    bound = bound_core_h(sizing.cpus(GAMEPLAY_CPUS), t_b_s)
    return max(1.1 * runs * c / 3600.0, (runs - ROLLOUT_CHUNK_RUNS) * c / 3600.0 + 2 * bound)


def funding_need(spent: float, j: int, r: float, sizing: Sizing = PRODUCTION) -> float:
    """``reconciled + (4 − j) × (R_B + U) + F`` core-h before B round ``j`` (``j`` = 1 is the round-1 check)."""
    return spent + (4 - j) * (r + sizing.core_h(U)) + sizing.core_h(F)


def funding_verdict(need: float, *, cap: float, raised: bool, raised_cap: float, j: int) -> str:
    """``pass`` within the effective cap; ``raise`` when it fails at 700 but passes at 750 and the cap was never
    raised (C1: one ``set-cap``, after ``set-stage-b-routed``); otherwise ``stop`` before round 1 (a budget STOP) or
    ``short`` before round j ≥ 2 (the gate plays round j − 1)."""
    if need <= cap:
        return "pass"
    if not raised and need <= raised_cap:
        return "raise"
    return "stop" if j == 1 else "short"


# -- the plan's roots and commands ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Plan:
    """Where everything is (plan "Roots") and how commands are rendered."""

    root: Path
    state_dir: Path
    g_run: str
    base_cap: float = BASE_CAP
    sizing: Sizing = PRODUCTION

    @property
    def a(self) -> Path:
        return self.root / cb.NEURAL_COMBAT

    @property
    def fr(self) -> Path:
        return self.a / "full-run/gym-1.2.9/run-search"

    @property
    def p(self) -> Path:
        return self.root / ei.IMPORT_ROOT / EPOCH / "stage2-policy"

    @property
    def s1(self) -> Path:
        return self.root / ei.IMPORT_ROOT / EPOCH / "s1"

    @property
    def identity_file(self) -> Path:
        return self.fr / "search-identity.json"  # C7: inside the checkout, readable by the containers

    @property
    def gates(self) -> Path:
        return self.fr / "gates"

    @property
    def raised_cap(self) -> float:
        return self.base_cap * RAISED_CAP / BASE_CAP

    def config(self, name: str) -> Path:
        return self.root / CONFIGS[name]

    def script(self, name: str) -> str:
        return str(self.root / "scripts/neural" / name)

    def budget(self, verb: str, *args) -> list[str]:
        return ["python3.12", self.script("cpu_budget.py"), verb, "--state-dir", str(self.state_dir),
                "--cap", _fmt(self.base_cap), *map(str, args)]

    def registry(self, verb: str, *args) -> list[str]:
        return ["python3.12", self.script("native_registry.py"), verb, *map(str, args)]

    def gate(self, verb: str, *args) -> list[str]:
        return ["python3.12", self.script("run_gates.py"), verb, *map(str, args)]

    def steps(self, verb: str, *args) -> list[str]:
        """A call of the running generator (``GENERATOR``), not of the gated root's copy."""
        return ["python3.12", str(GENERATOR), verb, *map(str, args)]

    def spec_file(self, step_id: str) -> Path:
        return self.state_dir / "state/specs" / f"{step_id}.json"

    def job_dir(self, kind: str, lane: str, jid: str) -> Path:
        return cb.job_directory({"root": str(self.root)}, kind, lane, jid)

    def policy_dir(self, lane: str, jid: str) -> Path:
        return self.job_dir("pg-update", lane, jid) / "policy"


def search_args(plan: Plan) -> list[str]:
    return ["--search-player", SEARCH_PLAYER, "--teachers", str(plan.root / TEACHERS), "--search-kinds", SEARCH_KINDS]


def job(label: str, kind: str, cpus, timeout, entry: str, args: list[str], *, scope: str = "production",
        expect: dict | None = None) -> dict:
    """One lane-spec job (``cpu_budget.JobSpec.from_json``'s keys)."""
    return {"label": label, "kind": kind, "scope": scope, "cpus": cpus, "timeout": timeout, "entry": entry,
            "args": list(args), "expect": dict(expect or {})}


def lane_spec(name: str, jobs: list[dict], *, spare: dict | None = None, parallel: int = 2,
              stop_censored_at: int | None = None, abandon: float | None = None) -> dict:
    spec = {"lane": name, "parallel": parallel, "jobs": [*jobs, *([spare] if spare else [])]}
    if spare is not None:
        spec["spare"] = spare["label"]
    if stop_censored_at is not None:
        spec["stop_censored_at"] = stop_censored_at
    if abandon is not None:
        spec["abandon_cpu_s_per_run"] = abandon
    return spec


def chunk_label(index: int) -> str:
    return f"c-{index:03d}"


def rollout_spec(plan: Plan, name: str, *, round_index: int, parent_dir: Path, parent_sha: str, search: str | None,
                 scope: str = "production", chunks: int | None = None, timeout: int | None = None,
                 stop_censored_at: int | None = None, abandon: float | None = None, spare: bool = True) -> dict:
    """A rollout lane: ``chunks`` sampled ``stage2-train`` chunks of 256 runs from the parent, S1 combat, the search
    player at elites and bosses iff ``search`` (the identity digest, or None), and the predeclared spare with fresh
    indices right after the schedule (``chunks`` × 256, 256)."""
    cpus = plan.sizing.cpus(GAMEPLAY_CPUS)
    timeout = S1_ROLLOUT[1] if timeout is None else timeout
    expect = {"parent_sha256": parent_sha, "round": round_index, "search_identity": search or rb.NO_SEARCH}

    def chunk(index: int) -> dict:
        args = ["--panel", "stage2-train", "--round", str(round_index), "--runs",
                f"{index * ROLLOUT_CHUNK_RUNS}:{ROLLOUT_CHUNK_RUNS}", "--seed", str(ROLLOUT_SEED),
                "--combat-player", f"student:{plan.s1}", "--noncombat-player",
                f"stage2:{parent_dir},sha={parent_sha},sample=on", "--parallel", PARALLEL,
                *(search_args(plan) if search else []), "--output", f"{cb.JOB_DIR_TOKEN}/run"]
        return job(chunk_label(index), "rollout-chunk", cpus, timeout, "full_run_entry.py", args, scope=scope,
                   expect=expect)

    count = chunks if chunks is not None else 1
    return lane_spec(name, [chunk(i) for i in range(count)], spare=chunk(count) if spare else None,
                     stop_censored_at=stop_censored_at, abandon=abandon)


def eval_spec(plan: Plan, name: str, *, panel: str, policy_dir: Path, policy_sha: str, search: str | None,
              expect_identity: bool = True, timeout: int | None = None) -> dict:
    """An evaluation arm's lane: the panel in 8-run chunks (``selection-256`` 32 × 8, ``final-512`` 64 × 8), argmax
    stage-2 play of the pinned policy with S1 combat, plus the search player iff ``search``. ``expect`` binds the
    policy (``parent_sha256``) and, unless ``expect_identity`` is false (``base-search``, whose identity is derived from
    its own chunks), the search identity; ``round`` is never set (Task 9). ``timeout`` overrides the chunk timeout
    (``base-search``'s, as played)."""
    cpus, default_timeout = SEARCH_EVAL if search is not None else S1_EVAL
    timeout = default_timeout if timeout is None else timeout
    cpus = plan.sizing.cpus(cpus)
    expect = {"parent_sha256": policy_sha}
    if expect_identity:
        expect["search_identity"] = search or rb.NO_SEARCH
    jobs = []
    size = plan.sizing.eval_chunk_runs
    for index in range(PANEL_RUNS[panel] // size):
        args = ["--panel", panel, "--seed", str(PANEL_SEEDS[panel]), "--runs",
                f"{index * size}:{size}", "--combat-player", f"student:{plan.s1}",
                "--noncombat-player", f"stage2:{policy_dir},sha={policy_sha}", "--parallel", PARALLEL,
                *(search_args(plan) if search is not None else []), "--output", f"{cb.JOB_DIR_TOKEN}/run"]
        jobs.append(job(chunk_label(index), PANEL_KINDS[panel], cpus, timeout, "full_run_entry.py", args,
                        expect=expect))
    return lane_spec(name, jobs)


def pg_job(plan: Plan, *, parent_dir: Path, parent_sha: str, batch_seq: int, config: str, config_sha: str,
           round_index: int, search: str | None, timeout: int, scope: str = "production") -> dict:
    """The PG update: ``run_policy_pg_entry.py`` on the admitted batch (Tasks 6-7's job contract: all five ``expect``
    keys, each bound input flag once, absolute plain paths, the canonical ``$P`` reference, ``--batch-scope`` for a
    nonproduction batch, ``--search-identity`` the batch's)."""
    args = ["--parent", str(parent_dir), "--reference", str(plan.p), "--batch-seq", str(batch_seq),
            *(["--batch-scope", scope] if scope != "production" else []),
            "--search-identity", str(plan.identity_file) if search else rb.NO_SEARCH,
            "--config", str(plan.config(config)), "--round", str(round_index), "--combat-checkpoint", S1CK,
            "--output", f"{cb.JOB_DIR_TOKEN}/policy"]
    expect = {"parent_sha256": parent_sha, "batch_seq": batch_seq, "config_sha256": config_sha,
              "round": round_index, "search_identity": search or rb.NO_SEARCH}
    return job("update", "pg-update", plan.sizing.cpus(PG_A[0]), timeout, "run_policy_pg_entry.py", args,
               scope=scope, expect=expect)


def selectors_spec(plan: Plan) -> dict:
    """The five gated selectors at ``G_RUN`` (Task 11 Step 2), one job each, serial; each is the sole entry argument
    (the supervisor adds the integration switch)."""
    cpus, timeout = SELECTOR
    jobs = [job(selector.lstrip("-"), "gated-selector", plan.sizing.cpus(cpus), timeout, "gated_tests_entry.py",
                [selector]) for selector in GATED_SELECTORS]
    return lane_spec("checks", jobs, parallel=1)


def boss_check_spec(plan: Plan) -> dict:
    """The act-boss row check (plan Task 3 Step 6; ran before ``G_RUN``, rendered here for the parser rehearsal)."""
    cpus, timeout = BOSS_CHECK
    rollouts = [str(plan.a / f"full-run/gym-1.2.9/stage2-r40/chunk-{i}/run") for i in range(BOSS_CHECK_CHUNKS)]
    args = ["--policy", str(plan.p), "--policy-sha", PSHA, "--round0-summary", str(plan.a / BOSS_CHECK_ROUND0),
            "--rollouts", *rollouts, "--out", f"{cb.JOB_DIR_TOKEN}/check.json"]
    return lane_spec("boss-check", [job("check", "check", plan.sizing.cpus(cpus), timeout, "boss_rows_check.py",
                                        args)], parallel=1)


# -- host evidence -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Policy:
    seq: int
    path: Path
    sha: str
    round: int


@dataclass(frozen=True)
class Arm:
    seq: int
    policy_sha: str
    policy_round: int


def lane_of(jid: str) -> str:
    return jid.split(".", 1)[0]


def _chunk_summary(rec: dict) -> dict:
    """A gameplay job's chunk summary, read once and checked against the digest the supervisor recorded."""
    output = Path(rec["entry_output"])
    relative = f"{output.relative_to(Path(rec['job_dir'])).as_posix()}/{ei.SUMMARY}"
    digest = (rec.get("end") or {}).get("digests", {}).get(relative)
    if digest is None:
        raise StepsError(f"job {rec['job_id']}: its record digests no {relative}")
    try:
        fd, _ = ei._open_policy_directory(output, f"job {rec['job_id']} output")
        try:
            data = ei._read_leaf(fd, ei.SUMMARY, f"job {rec['job_id']} output")
        finally:
            os.close(fd)
    except ei.NativeTrustError as error:
        raise StepsError(str(error)) from None
    if _sha256(data) != digest:
        raise StepsError(f"job {rec['job_id']}: its chunk summary is not the one the supervisor digested")
    try:
        summary = json.loads(data)
    except (ValueError, UnicodeDecodeError) as error:
        raise StepsError(f"job {rec['job_id']}: its chunk summary is not JSON ({error})") from None
    if not isinstance(summary, dict):
        raise StepsError(f"job {rec['job_id']}: its chunk summary is not an object")
    return summary


class HostFacts:
    """The host evidence the program reads: supervisor job records (validated), the canonical registry and the
    ledger. Every lookup is of evidence that never changes once written, except ``ledger``, which only ``Decision``s
    read (and record). Gate documents are read once, at ``record``, into the history (``check_receipt``)."""

    def __init__(self, plan: Plan):
        self.plan = plan

    def _entries(self) -> tuple[dict, ...]:
        try:
            return ei.registry_entries(EPOCH)
        except ei.NativeTrustError as error:
            raise StepsError(str(error)) from None

    def records(self, lane: str) -> list[dict]:
        """Every host job record of ``lane``, validated, in (label, attempt) order."""
        directory = self.plan.state_dir / cb.JOBS_SUBDIR
        out = []
        for path in sorted(directory.glob(f"{lane}.*.json")):
            jid = path.name[:-len(".json")]
            if cb._JOB_ID.match(jid) is None or lane_of(jid) != lane:
                continue
            try:
                out.append(nr.load_job(jid)[0])
            except nr.AdmissionRefused as error:
                raise StepsError(str(error)) from None
        return sorted(out, key=lambda rec: (rec["label"], rec["attempt"]))

    def record(self, jid: str) -> dict:
        try:
            return nr.load_job(jid)[0]
        except nr.AdmissionRefused as error:
            raise StepsError(str(error)) from None

    def _one(self, kind: str, match: Callable[[dict], bool], what: str) -> dict:
        found = [entry for entry in self._entries() if entry.get("kind") == kind and match(entry)]
        if len(found) != 1:
            raise StepsError(f"{len(found)} registry {kind} entries for {what}, not exactly one")
        return found[0]

    def batch_seq(self, lane: str) -> int:
        entry = self._one("batch", lambda e: {lane_of(j) for j in e["jobs"]} == {lane}, f"lane {lane}")
        return entry["seq"]

    def policy(self, jid: str) -> Policy:
        entry = self._one("run-policy", lambda e: e.get("job") == jid, f"job {jid}")
        return Policy(entry["seq"], self.plan.root / entry["path"], entry["digests"][ei.SUMMARY], entry["round"])

    def arm(self, lane: str) -> Arm:
        entry = self._one("arm", lambda e: {lane_of(j) for j in e["jobs"]} == {lane}, f"lane {lane}")
        return Arm(entry["seq"], entry["policy_sha256"], entry["policy_round"])

    def identity_digest(self) -> str:
        path = self.plan.identity_file
        try:
            identity = rb.parse_search_identity(path.read_bytes(), str(path))
        except (OSError, ValueError) as error:
            raise StepsError(f"the search identity file: {error}") from None
        return rb.search_identity_digest(identity)

    def config_sha(self, name: str) -> str:
        """The config's SHA-256 as pinned at ``G_RUN`` (its git object in the gated checkout), never the live file:
        a completed step replays the same whatever the working tree holds later (fix round 2)."""
        return _sha256(pinned_blob(self.plan.root, self.plan.g_run, CONFIGS[name]))

    def chunk(self, jid: str) -> dict:
        """A finished gameplay job's measurement: charged CPU-s, runs, censored runs and wall time."""
        rec = self.record(jid)
        end = rec.get("end") or {}
        summary = _chunk_summary(rec) if end.get("status") == "success" else {}
        aggregates = summary.get("aggregates") if isinstance(summary.get("aggregates"), dict) else {}
        censored = aggregates.get("censored") if isinstance(aggregates.get("censored"), dict) else {}
        return {"job": jid, "status": end.get("status"), "charged_cpu_s": end.get("charged_cpu_s"),
                "runs": aggregates.get("runs"), "censored": sum(censored.values()),
                "wall_s": (end["charge_end_t"] - end["charge_start_t"]) if end.get("charge_start_t") is not None
                and end.get("charge_end_t") is not None else None}

    def lane_cost(self, lane: str) -> tuple[float, int]:
        """A rollout lane's charged CPU-s (every job, failed ones included: failed work is charged) and its completed
        runs (successful chunks)."""
        cpu, runs = 0.0, 0
        for rec in self.records(lane):
            measured = self.chunk(rec["job_id"])
            cpu += measured["charged_cpu_s"] or 0.0
            if measured["status"] == "success":
                runs += measured["runs"] or 0
        return cpu, runs

    def closed_lane_spend(self, lane: str) -> float:
        """A closed lane's reconciled spend in core-h (what it still commits against the cap)."""
        path = self.plan.state_dir / cb.LEDGER_NAME
        with cb.Ledger.open(path, cap_core_h=self.plan.base_cap) as ledger:
            record = ledger.snapshot()["lanes"].get(lane)
            if record is None or record["status"] != "closed":
                raise StepsError(f"lane {lane} is {'not admitted' if record is None else record['status']}, not closed")
            return ledger.reconciled_cpu_s(lane) / cb.CORE_H_CPU_S

    def ledger(self) -> dict:
        """The ledger now: spend (reconciled plus live exposure) and the effective cap, in core-h."""
        path = self.plan.state_dir / cb.LEDGER_NAME
        with cb.Ledger.open(path, cap_core_h=self.plan.base_cap) as ledger:
            snap = ledger.snapshot()
            spent = (ledger.reconciled_cpu_s() + ledger.running_exposure_cpu_s()) / cb.CORE_H_CPU_S
            return {"spent_core_h": spent, "cap_core_h": ledger.cap_core_h, "raised": snap["cap_raise"] is not None}


# -- the program ---------------------------------------------------------------------------------------------------

@dataclass
class Step:
    """One controller step: run ``commands`` in order; the first nonzero exit (or the last command's exit) is the
    outcome, recorded with ``record --step ID --exit N [--command I]``."""

    id: str
    task: int
    title: str
    commands: list[list[str]]
    transitions: dict[str, str]
    spec: dict | None = None
    spec_file: Path | None = None
    lane: dict | None = None  # {name, reservation_core_h, stop_censored_at, abandon_cpu_s_per_run} when admitted here
    receipt: dict | None = None  # a gate step: the document its command writes and what it must say (``check_receipt``)
    reopen: dict | None = None  # a reopened attempt (Task 13a): {held_lane, lane, reservation_core_h, reason, ...}


@dataclass
class Decision:
    """A branch the program decides from mutable host evidence: evaluated once by ``next`` and recorded."""

    id: str
    task: int
    title: str
    evaluate: Callable[[], dict]


@dataclass
class End:
    status: str  # "complete" | "hold"
    reason: str
    result: dict | None = None  # the M1 recommendation (#1f); None when every gate failed or M1 held
    final: dict | None = None  # final-512's report, with its "candidate" (the result, or the all-FAIL fallback)
    closing: str | None = None  # "recommendation" | "all-fail" (complete), None (hold)


@dataclass
class Held(End):
    """A hold a user ruling may lift. ``job-failure`` (Task 13a): an evaluation arm's lane step whose ``lane`` command
    exited 1 (a job failed or timed out; the supervisor wrote HALT); the ruling reopens it as a new attempt in a fresh
    lane. ``exhausted`` (Task 15a): a stage-B rollout lane step whose ``lane`` command exited 3 (the lane's reservation
    no longer fits its next chunk; HALT); the ruling, which carries the ledger's extension (``lane_extension``),
    extends the same lane and plays its unplayed chunks. Without a ruling it is the same hold as ever."""

    step: str = ""  # the held attempt's step ID
    lane: str = ""  # the held attempt's lane
    kind: str = "job-failure"  # "job-failure" | "exhausted"
    spec: dict | None = None  # the held lane step's spec (``exhausted``)


@dataclass(frozen=True)
class Outcome:
    exit: int
    command: int | None = None  # the index of the command that exited nonzero (None: all ran; ``exit`` is the last's)
    evidence: dict | None = None  # a gate step's checked receipt, recorded with the exit (``check_receipt``)

    @property
    def ok(self) -> bool:
        return self.exit == 0


class Hold(Exception):
    """A STOP (or an abandon or budget STOP): M1 holds for the user, with no ``final-512`` (#4b)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class Ctx:
    """What the program knows: the arm tuples (spec §6b) and its transition log."""

    arms: dict = field(default_factory=dict)
    log: list = field(default_factory=list)

    def set_arm(self, arm: str, *, policy_path, policy_sha: str, policy_round: int, sel_arm_seq, accepted: bool,
                why: str) -> None:
        self.arms[arm] = {"policy_path": str(policy_path), "policy_sha": policy_sha, "policy_round": policy_round,
                          "sel_arm_seq": sel_arm_seq, "accepted_in_stage": accepted}
        self.log.append(f"{why}: {arm} := {self.arms[arm]}")


LANE_EXITS = {1: "a job failed (HALT)", 2: "refused before booking", 3: "the lane reservation is exhausted (HALT)",
              4: "a budget refusal", 5: "a supervision HALT", 6: "a C11 stop rule tripped (HALT)"}
STOP_ALWAYS = "any other exit, at any command: STOP (hold for the user; no final-512)"


def _describe(outcome: Outcome, step: Step) -> str:
    where = f"command {outcome.command}" if outcome.command is not None else "its last command"
    return f"{step.id}: {where} exited {outcome.exit}"


# -- gate receipts (I5): checked once, at record, and kept in the history ---------------------------------------------

# The pins ``run_gates.py pair`` takes as flags and records verbatim in its document's ``pins`` (non-null values only).
PAIR_PIN_FLAGS = {"--checkpoint": "checkpoint", "--a-policy-sha": "a_policy_sha", "--b-policy-sha": "b_policy_sha",
                  "--search-config-sha": "search_config_sha", "--alpha": "alpha"}
GATE_PANELS = {"RUN-SEARCH": SELECTION_PANEL, "RUN-SEARCH-FINAL": FINAL_PANEL}
# ``stage2-round``'s two pairs are S2-ROUND at the producer's fixed alpha (``run_gates.R3_ALPHA``); no flag sets them.
S2_ROUND_GATE, S2_ROUND_ALPHA = "S2-ROUND", 0.05


def _flags(command: list) -> dict:
    """A rendered command's ``--flag value`` pairs (every gate flag the steps emit takes one value)."""
    parts = [str(part) for part in command]
    verb = parts.index("pair") if "pair" in parts else parts.index("stage2-round")
    args = parts[verb + 1:]
    if len(args) % 2 or not all(flag.startswith("--") for flag in args[::2]):
        raise StepsError(f"cannot read the gate flags of {parts}")
    return dict(zip(args[::2], args[1::2]))


def pair_receipt(command: list) -> dict:
    """What the document of an emitted ``run_gates.py pair`` RUN-SEARCH(-FINAL) command must say, captured from the
    command itself: its gate (the mode), panel, every outcome-defining pin as given (``alpha`` included) and the
    admitted arms (``[seq, policy sha]``; arm b None for a one-arm final)."""
    flags = _flags(command)
    gate = flags["--gate"]
    pins = {name: flags[flag] for flag, name in PAIR_PIN_FLAGS.items() if flag in flags}
    b = [int(flags["--b-arm"]), flags["--b-policy-sha"]] if "--b-arm" in flags else None
    return {"path": flags["--out"], "kind": "pair", "gate": gate, "panel": GATE_PANELS[gate], "pins": pins,
            "alpha": float(pins["alpha"]) if "alpha" in pins else None,
            "arms": {"a": [int(flags["--a-arm"]), flags["--a-policy-sha"]], "b": b}}


def round_receipt(command: list) -> dict:
    """What the document of an emitted ``run_gates.py stage2-round`` command on admitted arms must say, captured from
    the command: its three arms, the candidate round, the panel and the producer's fixed S2-ROUND pairs."""
    flags = _flags(command)
    return {"path": flags["--out"], "kind": "stage2-round", "round": int(flags["--candidate-round"]),
            "panel": SELECTION_PANEL, "pair_gate": S2_ROUND_GATE, "pair_alpha": S2_ROUND_ALPHA,
            "arms": {name: [int(flags[f"--{name}-arm"]), flags[f"--{name}-sha"]]
                     for name in ("candidate", "previous", "round0")}}


def _finite(value, what: str) -> float:
    """A JSON number as a finite float: a bool, a string, a non-finite value or an integer beyond the float range
    (``10**400``: ``OverflowError``) is refused as a ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} is not a number ({value!r})")
    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError):
        raise ValueError(f"{what} is not a finite float ({str(value)[:40]}...)") from None
    if not math.isfinite(number):
        raise ValueError(f"{what} is not a finite number ({value!r})")
    return number


def _admitted_matches(admitted, name: str, expected: list, panel: str) -> None:
    entry = admitted.get(name) if isinstance(admitted, dict) else None
    if not isinstance(entry, dict):
        raise ValueError(f"it records no admitted arm {name}")
    seq, sha = entry.get("seq"), entry.get("policy_sha256")
    if type(seq) is not int or [seq, sha] != list(expected):
        raise ValueError(f"its arm {name} is registry seq {seq!r} of policy {sha!r}, not the command's "
                         f"{expected[0]} of {expected[1]}")
    if entry.get("panel") != panel:
        raise ValueError(f"its arm {name} is a {entry.get('panel')!r} arm, not {panel}")


def _check_document(receipt: dict, document, verdict: str) -> dict:
    if not isinstance(document, dict):
        raise ValueError("the gate document is not a JSON object")
    if receipt["kind"] == "pair":
        if document.get("gate") != receipt["gate"]:
            raise ValueError(f"it is a {document.get('gate')!r} document, not {receipt['gate']}")
        if document.get("pins") != receipt["pins"]:
            raise ValueError(f"its pins {document.get('pins')!r} are not the command's {receipt['pins']}")
        alpha = document.get("alpha")
        if receipt["alpha"] is None:
            if alpha is not None:
                raise ValueError(f"its alpha {alpha!r} is not the command's (none)")
        elif _finite(alpha, "its alpha") != receipt["alpha"]:
            raise ValueError(f"its alpha {alpha!r} is not the command's {receipt['alpha']}")
        if document.get("paired") is not (receipt["arms"]["b"] is not None):
            raise ValueError(f"its paired flag {document.get('paired')!r} does not match the command's arms")
        if document.get("verdict") != verdict:
            raise ValueError(f"its verdict {document.get('verdict')!r} is not the exit's {verdict}")
        admitted = (document.get("provenance") or {}).get("admitted")
        arms = document.get("arms")
        if not isinstance(arms, dict):
            raise ValueError("it has no arms object")
        means = {}
        for name, expected in receipt["arms"].items():
            if expected is None:
                if arms.get(name) is not None or (isinstance(admitted, dict) and name in admitted):
                    raise ValueError(f"it has an arm {name}, but the command named none")
                means[name] = None
                continue
            _admitted_matches(admitted, name, expected, receipt["panel"])
            means[name] = _finite((arms.get(name) or {}).get("mean_floors"), f"arm {name}'s mean_floors")
        return {"gate": receipt["gate"], "alpha": receipt["alpha"], "verdict": verdict, "mean_floors": means}
    if receipt["kind"] == "stage2-round":
        pairs = document.get("pairs")
        if not isinstance(pairs, dict) or not all(isinstance(pairs.get(name), dict) for name in ("previous", "round0")):
            raise ValueError("it has no previous and round0 pairs")
        for name in ("previous", "round0"):
            pair = pairs[name]
            if pair.get("gate") != receipt["pair_gate"] or _finite(pair.get("alpha"), f"its {name} alpha") \
                    != receipt["pair_alpha"]:
                raise ValueError(f"its {name} pair is {pair.get('gate')!r} at alpha {pair.get('alpha')!r}, not "
                                 f"{receipt['pair_gate']} at {receipt['pair_alpha']}")
        verdicts = {name: pairs[name].get("verdict") for name in ("previous", "round0")}
        if not all(value in ("PASS", "FAIL", "STOP") for value in verdicts.values()):
            raise ValueError(f"its pair verdicts {verdicts} are not PASS, FAIL or STOP")
        accepted = document.get("accepted")
        derived = "STOP" if "STOP" in verdicts.values() else "PASS" if set(verdicts.values()) == {"PASS"} else "FAIL"
        if type(accepted) is not bool or accepted != (set(verdicts.values()) == {"PASS"}) or derived != verdict:
            raise ValueError(f"accepted {accepted!r} with pair verdicts {verdicts} is not the exit's {verdict}")
        for name, expected in receipt["arms"].items():
            _admitted_matches(document.get("admitted"), name, expected, receipt["panel"])
        if type(document.get("candidate_round")) is not int or document["candidate_round"] != receipt["round"]:
            raise ValueError(f"its candidate round {document.get('candidate_round')!r} is not {receipt['round']}")
        return {"verdict": verdict, "accepted": accepted, "pairs": verdicts}
    raise ValueError(f"unknown receipt kind {receipt['kind']!r}")


def check_receipt(receipt: dict, data: bytes | None, exit_code: int) -> dict:
    """A gate step's evidence: its document (``data``, None if unreadable) checked against the completed command (the
    verdict its exit code means; the gate, panel, pins and alpha the command gave; the admitted arms it named; finite
    means). Never raises: anything wrong with the document (missing, damaged, mismatched, a number that is not a
    finite float, or any other failure while reading it) is evidence ``{"valid": false, "error": ...}``, recorded with
    the exit before anything else can fail, and the program holds. Routing reads this recorded evidence alone, never
    the file, which may change after recording."""
    try:
        verdict = GATE_VERDICTS.get(exit_code)
        if verdict is None:
            raise ValueError(f"exit {exit_code} is not a gate verdict")
        if data is None:
            raise ValueError("the gate document is missing or unreadable")
        found = _check_document(receipt, json.loads(data), verdict)
        return {"valid": True, "path": receipt["path"], "sha256": _sha256(data), **found}
    except Exception as error:  # noqa: BLE001 -- the exit must be recorded whatever the document holds (I5)
        return {"valid": False, "path": receipt.get("path") if isinstance(receipt, dict) else None,
                "error": f"{type(error).__name__}: {str(error)[:500]}"}


def read_receipt(receipt: dict, exit_code: int) -> dict:
    """``check_receipt`` on the document as it is now (at record time); never raises."""
    try:
        data = Path(receipt["path"]).read_bytes()
    except Exception:  # noqa: BLE001 -- unreadable is invalid evidence, recorded with the exit
        data = None
    return check_receipt(receipt, data, exit_code)


class M1:
    """RUN-SEARCH M1 after ``G_RUN`` (plan Tasks 11-16), as a generator of ``Step``/``Decision`` items ending in an
    ``End``."""

    def __init__(self, plan: Plan, facts, ctx: Ctx):
        self.plan, self.facts, self.ctx = plan, facts, ctx
        self.sizing = plan.sizing
        self.r0: Arm | None = None
        self.base: Arm | None = None
        self.p0 = (plan.p, PSHA, START_ROUND)

    # -- step makers -----------------------------------------------------------------------------------------

    def command(self, step_id: str, task: int, title: str, commands: list[list[str]], transitions=None) -> Step:
        return Step(step_id, task, title, commands,
                    transitions or {"0": "continue", "other": STOP_ALWAYS})

    def lane_step(self, step_id: str, task: int, title: str, spec: dict, *, reservation: float | None,
                  close: bool = True) -> Step:
        """A lane step: the lane's admission when ``reservation`` is given (with the spec's C11 limits), the lane
        itself, and its close when ``close``."""
        name = spec["lane"]
        commands, lane = [], None
        if reservation is not None:
            limits = []
            if spec.get("stop_censored_at") is not None:
                limits += ["--stop-censored-at", spec["stop_censored_at"]]
            if spec.get("abandon_cpu_s_per_run") is not None:
                limits += ["--abandon-cpu-s-per-run", _fmt(spec["abandon_cpu_s_per_run"])]
            commands.append(self.plan.budget("admit-lane", "--name", name, "--reservation", _fmt(reservation),
                                             *limits))
            lane = {"name": name, "reservation_core_h": reservation,
                    "stop_censored_at": spec.get("stop_censored_at"),
                    "abandon_cpu_s_per_run": spec.get("abandon_cpu_s_per_run")}
        spec_file = self.plan.spec_file(step_id)
        commands.append(self.plan.budget("lane", "--spec", spec_file))
        if close:
            commands.append(self.plan.budget("close-lane", "--name", name))
        transitions = {"0": "every job succeeded (a failed rollout chunk replaced once by its spare): continue"}
        transitions.update({str(code): f"STOP: {text}" for code, text in LANE_EXITS.items()})
        transitions["other"] = STOP_ALWAYS
        return Step(step_id, task, title, commands, transitions, spec=spec, spec_file=spec_file, lane=lane)

    def lane(self, step_id: str, task: int, title: str, spec: dict, *, reservation: float | None,
             close: bool = True):
        """Run a lane spec (``lane_step``). Any nonzero exit is a STOP."""
        step = self.lane_step(step_id, task, title, spec, reservation=reservation, close=close)
        outcome = yield step
        if not outcome.ok:
            raise Hold(_describe(outcome, step))
        return outcome

    def arm_lane(self, step_id: str, task: int, title: str, make_spec: Callable[[str], dict], lane: str, *,
                 reservation: float | None, reopen: float):
        """An evaluation arm's lane (the lane ``admit-arm`` admits next), run as ``lane``; returns the lane that
        played. Its job failing (the ``lane`` command's exit 1: a failed or timed-out job; HALT) is a ``Held`` hold
        that a user ruling may lift (Task 13a). Each ruling reopens the step as attempt ``n`` = 2, 3, ...: step
        ``<step_id>.r<n>`` in the fresh lane ``<lane>-<n>`` (lane names are never reused), with a fresh spec of the
        same jobs at the current constants, run as a ``reopen_step`` (resumable phases): close the held lane (its
        unused reservation is released; ``close-lane`` has no HALT gate and the failed job is already reconciled),
        clear the HALT with the ruling's reason (admission needs it cleared), admit the new lane at ``reopen`` core-h,
        run it and close it. A reopened attempt is ruled on again only for exit 1 at its ``lane`` phase."""
        attempt, sid, name, held, reason = 1, step_id, lane, None, None
        while True:
            if attempt == 1:
                step = self.lane_step(sid, task, title, make_spec(name), reservation=reservation)
                lane_command = 1 if reservation is not None else 0
            else:
                step = self.reopen_step(sid, task, f"{title} (attempt {attempt}, under a ruling)", make_spec(name),
                                        held_lane=held, reservation=reopen, reason=reason)
                lane_command = REOPEN_PHASES.index("lane")
            step.transitions[str(cb.EXIT_JOB_FAILED)] += (f"; a user ruling may reopen it (run_search_steps.py rule "
                                                          f"--step {sid} --reason TEXT)")
            outcome = yield step
            if outcome.ok:
                return name
            if outcome.exit != cb.EXIT_JOB_FAILED or outcome.command != lane_command:
                raise Hold(_describe(outcome, step))
            ruling = yield Held("hold", _describe(outcome, step), step=sid, lane=name)
            if not isinstance(ruling, dict) or not isinstance(ruling.get("reason"), str):
                raise StepsError(f"the ruling on {sid} is not an object with a reason")
            attempt += 1
            held, reason = name, ruling["reason"]
            self.ctx.log.append(f"{sid}: a ruling reopens it as {step_id}.r{attempt} in lane {lane}-{attempt} "
                                f"({reason})")
            sid, name = f"{step_id}.r{attempt}", f"{lane}-{attempt}"

    def reopen_step(self, step_id: str, task: int, title: str, spec: dict, *, held_lane: str, reservation: float,
                    reason: str) -> Step:
        """A reopened attempt (Task 13a): three phases of ``run_search_steps.py reopen``, each safe to run again
        after an interruption (it checks the ledger and skips what is done). ``open``, under the ledger lock: close
        the held lane, clear the HALT with the ruling's reason (only a HALT of the held lane's failed job), admit the
        new lane. ``lane``: run the gated ``cpu_budget.py lane`` once (if the new lane's jobs already ran, their
        outcome instead). ``close``: close the new lane."""
        name = spec["lane"]
        spec_file = self.plan.spec_file(step_id)
        commands = [self.plan.steps("reopen", "--step", step_id, "--phase", phase) for phase in REOPEN_PHASES]
        reopen = {"held_lane": held_lane, "lane": name, "reservation_core_h": reservation, "reason": reason,
                  "applies": {"open": [self.plan.budget("close-lane", "--name", held_lane),
                                       self.plan.budget("clear-halt", "--reason", reason),
                                       self.plan.budget("admit-lane", "--name", name, "--reservation",
                                                        _fmt(reservation))],
                              "lane": [self.plan.budget("lane", "--spec", spec_file)],
                              "close": [self.plan.budget("close-lane", "--name", name)]}}
        transitions = {"0": "every job succeeded: continue",
                       f"{EXIT_ERROR} at open, lane or close": "STOP: an input error, $G off G_RUN, or the new lane's "
                                                                "jobs only partly run (see recover)",
                       f"{cb.EXIT_REFUSED} at open or close": "STOP: a ledger refusal (the held lane busy, no room)",
                       f"{EXIT_STOP} at open": "STOP: the ledger is not in the state this ruling left (an unrelated "
                                               "HALT, a manual clear, another reservation)"}
        transitions.update({str(code): f"STOP at lane: {text}" for code, text in LANE_EXITS.items()})
        transitions["other"] = STOP_ALWAYS
        lane = {"name": name, "reservation_core_h": reservation, "stop_censored_at": spec.get("stop_censored_at"),
                "abandon_cpu_s_per_run": spec.get("abandon_cpu_s_per_run")}
        return Step(step_id, task, title, commands, transitions, spec=spec, spec_file=spec_file, lane=lane,
                    reopen=reopen)

    def rollout_lane(self, step_id: str, task: int, title: str, spec: dict, *, reservation: float):
        """A stage-B rollout lane, run as ``lane``. Its reservation running out (the ``lane`` command's exit 3; HALT)
        is a ``Held`` hold a user ruling may lift once (Task 15a): ``rule`` checks the ledger and records the lane's
        extension with the ruling, and the step reopens as ``<step_id>.x2`` in the same lane (``extend_step``). Any
        other nonzero exit, and any nonzero exit of the extension, is a STOP."""
        step = self.lane_step(step_id, task, title, spec, reservation=reservation)
        step.transitions[str(cb.EXIT_LANE_EXHAUSTED)] += (
            f"; if the HALT is this lane's reservation exhaustion alone, a user ruling may extend the lane "
            f"(run_search_steps.py rule --step {step_id} --reason TEXT)")
        outcome = yield step
        if outcome.ok:
            return
        if outcome.exit != cb.EXIT_LANE_EXHAUSTED or outcome.command != 1:
            raise Hold(_describe(outcome, step))
        ruling = yield Held("hold", _describe(outcome, step), step=step_id, lane=spec["lane"], kind="exhausted",
                            spec=spec)
        extension = ruling.get("extension") if isinstance(ruling, dict) else None
        if not isinstance(extension, dict) or not isinstance(ruling.get("reason"), str) or \
                extension.get("lane") != spec["lane"]:
            raise StepsError(f"the ruling on {step_id} is not an object with a reason and this lane's extension")
        self.ctx.log.append(f"{step_id}: a ruling extends lane {spec['lane']} to {extension['to_core_h']} core-h and "
                            f"reopens it as {step_id}.x2 for {extension['missing']} ({ruling['reason']})")
        step = self.extend_step(f"{step_id}.x2", task, f"{title} (extended under a ruling)", spec, extension,
                                ruling["reason"])
        outcome = yield step
        if not outcome.ok:
            raise Hold(_describe(outcome, step))

    def extend_step(self, step_id: str, task: int, title: str, spec: dict, extension: dict, reason: str) -> Step:
        """The extension of an exhausted rollout lane (Task 15a), as ``reopen`` phases in the same lane: ``open``,
        under the ledger lock, amends the lane's reservation to the recorded ``to_core_h`` (its reconciled spend plus
        the bounds of its unplayed chunks and of the spare) and clears the HALT with the ruling's reason; ``lane``
        plays only the unplayed chunks, with the spare as the spec had it; ``close`` closes the lane."""
        name = spec["lane"]
        missing = set(extension["missing"])
        jobs = [job for job in spec["jobs"] if job["label"] in missing or job["label"] == spec.get("spare")]
        if {job["label"] for job in jobs} - {spec.get("spare")} != missing:
            raise StepsError(f"the extension of {name} names chunks {sorted(missing)} that are not its spec's")
        schedule = [job["label"] for job in spec["jobs"] if job["label"] != spec.get("spare")]
        spec = {**spec, "jobs": jobs}
        spec_file = self.plan.spec_file(step_id)
        commands = [self.plan.steps("reopen", "--step", step_id, "--phase", phase) for phase in REOPEN_PHASES]
        reopen = {"kind": "extend", "held_lane": name, "lane": name, "reason": reason, "schedule": schedule, **{
                      key: extension[key] for key in EXTENSION_KEYS if key != "lane"},
                  "reservation_core_h": extension["to_core_h"],
                  "applies": {"open": [self.plan.budget("clear-halt", "--reason", reason)],
                              "lane": [self.plan.budget("lane", "--spec", spec_file)],
                              "close": [self.plan.budget("close-lane", "--name", name)]}}
        transitions = {"0": "the unplayed chunks succeeded (a failure replaced once by the spare): continue",
                       f"{EXIT_ERROR} at open, lane or close": "STOP: an input error, $G off G_RUN, or the chunks "
                                                                "only partly run (see recover)",
                       f"{cb.EXIT_REFUSED} at open or close": "STOP: a ledger refusal (no room under the cap)",
                       f"{EXIT_STOP} at open": "STOP: the ledger is not in the state the ruling was granted on"}
        transitions.update({str(code): f"STOP at lane: {text}" for code, text in LANE_EXITS.items()})
        transitions["other"] = STOP_ALWAYS
        lane = {"name": name, "reservation_core_h": extension["to_core_h"],
                "stop_censored_at": spec.get("stop_censored_at"),
                "abandon_cpu_s_per_run": spec.get("abandon_cpu_s_per_run")}
        return Step(step_id, task, title, commands, transitions, spec=spec, spec_file=spec_file, lane=lane,
                    reopen=reopen)

    def run_command(self, step_id: str, task: int, title: str, commands: list[list[str]]):
        step = self.command(step_id, task, title, commands)
        outcome = yield step
        if not outcome.ok:
            raise Hold(_describe(outcome, step))

    # -- admissions ------------------------------------------------------------------------------------------

    def admit_arm(self, step_id: str, task: int, lane: str, *, panel: str, policy_sha: str, search: bool):
        jobs = [rec["job_id"] for rec in self.facts.records(lane)]
        yield from self.run_command(step_id, task, f"admit the {panel} arm of lane {lane}", [self.plan.registry(
            "admit-arm", "--panel", panel, "--policy-sha", policy_sha, "--search-identity",
            self.plan.identity_file if search else rb.NO_SEARCH, "--jobs", *jobs, "--g-run", self.plan.g_run)])
        arm = self.facts.arm(lane)
        if arm.policy_sha != policy_sha:
            raise StepsError(f"lane {lane}'s admitted arm plays {arm.policy_sha}, not {policy_sha}")
        return arm

    def batch_jobs(self, lane: str, *, chunks: int, spare: str | None) -> tuple[list[str], list[str]]:
        """A finished rollout lane's batch: the successful jobs, and the one ``J_OLD=J_NEW`` replacement if a chunk
        failed and its spare played (spec §4 "Faults"). Anything else is an input error."""
        records = self.facts.records(lane)
        labels = {chunk_label(i) for i in range(chunks)}
        ok = [rec["job_id"] for rec in records if (rec.get("end") or {}).get("status") == "success"]
        failed = [rec["job_id"] for rec in records if (rec.get("end") or {}).get("status") != "success"]
        played = {rec["label"] for rec in records}
        replaces = []
        if spare is not None and spare in played:
            if len(failed) != 1 or failed[0].split(".")[1] not in labels:
                raise StepsError(f"lane {lane}: its spare played, but its failures are {failed}, not one chunk")
            replaces = [f"{failed[0]}={cb.job_id(lane, spare)}"]
        elif failed:
            raise StepsError(f"lane {lane}: failed jobs {failed} without the spare")
        expected = (labels - {failed[0].split(".")[1]}) | {spare} if replaces else labels
        if {jid.split(".")[1] for jid in ok} != expected or len(ok) != len(expected):
            raise StepsError(f"lane {lane}: its successful jobs {sorted(ok)} are not the schedule's chunks")
        return ok, replaces

    def admit_batch(self, step_id: str, task: int, lane: str, *, scope: str, round_index: int, parent_sha: str,
                    chunks: int, spare: str | None, search: bool) -> int:
        jobs, replaces = self.batch_jobs(lane, chunks=chunks, spare=spare)
        command = self.plan.registry(
            "admit-batch", "--scope", scope, "--round", round_index, "--parent-sha", parent_sha, "--scheduled",
            f"0:{chunks * ROLLOUT_CHUNK_RUNS}", "--search-identity",
            self.plan.identity_file if search else rb.NO_SEARCH, "--jobs", *jobs,
            *[arg for pair in replaces for arg in ("--replaces", pair)], "--g-run", self.plan.g_run)
        yield from self.run_command(step_id, task, f"admit the round-{round_index} batch of lane {lane}", [command])
        return self.facts.batch_seq(lane)

    def admit_policy(self, step_id: str, task: int, jid: str, *, batch_seq: int, config: str,
                     scope: str = "production") -> Policy:
        yield from self.run_command(step_id, task, f"admit the policy of {jid}", [self.plan.registry(
            "admit-policy", "--job", jid, "--batch-seq", batch_seq, "--config-sha", self.facts.config_sha(config),
            "--scope", scope, "--g-run", self.plan.g_run)])
        return self.facts.policy(jid)

    # -- the program -----------------------------------------------------------------------------------------

    def run(self):
        try:
            result, final = yield from self.m1()
            if result is not None:
                end = End("complete", "M1 ended with a recommendation only (#1f)", result=result, final=final,
                          closing="recommendation")
            else:
                end = End("complete", "every gate failed (B FAIL): M1 closes with no recommendation and no "
                          "retuning; the next project is self-play (spire-5ir). final-512 reports the gated candidate "
                          "with the highest gate mean floors (P18)", final=final, closing="all-fail")
        except Hold as hold:
            end = End("hold", hold.reason)
        while True:
            yield end

    def m1(self):
        """Returns ``(result, final)``: ``result`` the recommendation (a stage-A or continuation candidate, or a B
        PASS), None when every gate failed; ``final`` the final-512 report, whose ``candidate`` is the result or, when
        every gate failed, the gated candidate with the highest gate mean floors."""
        yield from self.task11()
        candidates = yield from self.task12()
        gates = yield from self.task13(candidates)
        if any(verdict == "PASS" for verdict, _ in gates.values()):
            result, gated = yield from self.task14(candidates, gates)
            candidate = result
        else:
            result, gated, candidate = yield from self.task15(candidates, gates)
        final = yield from self.task16(candidate, gated)
        return result, final

    def gate_evidence(self, outcome: Outcome, step: Step) -> dict:
        """A gate step's recorded receipt; a PASS or FAIL its document does not confirm is a STOP (I5)."""
        evidence = outcome.evidence
        if not isinstance(evidence, dict) or evidence.get("valid") is not True:
            why = evidence.get("error") if isinstance(evidence, dict) else "no receipt was recorded"
            raise Hold(f"{_describe(outcome, step)}, but its gate document does not confirm it: {why}")
        return evidence

    # Task 11 ------------------------------------------------------------------------------------------------

    def task11(self):
        plan = self.plan
        yield from self.lane("t11.checks", 11, "the five gated selectors at G_RUN, serial (any failure is a STOP)",
                             selectors_spec(plan), reservation=self.sizing.core_h(RESERVATIONS["checks"]))
        r0_sel = self.sizing.core_h(RESERVATIONS["r0-sel"])
        played = yield from self.arm_lane("t11.r0-sel", 11, "r0-sel: the import with S1 on selection-256 (32 x 8, "
                                          "argmax)", lambda name: eval_spec(plan, name, panel=SELECTION_PANEL,
                                                                            policy_dir=plan.p, policy_sha=PSHA,
                                                                            search=None),
                                          "r0-sel", reservation=r0_sel, reopen=r0_sel)
        self.r0 = yield from self.admit_arm("t11.r0-sel.admit-arm", 11, played, panel=SELECTION_PANEL,
                                            policy_sha=PSHA, search=False)
        base_search = self.sizing.core_h(RESERVATIONS["base-search"])
        played = yield from self.arm_lane("t11.base-search", 11, "base-search: the import with S1 and search at elites "
                                          "and bosses", lambda name: eval_spec(plan, name, panel=SELECTION_PANEL,
                                                                               policy_dir=plan.p, policy_sha=PSHA,
                                                                               search="identity",
                                                                               expect_identity=False,
                                                                               timeout=BASE_SEARCH_TIMEOUT),
                                          "base-search", reservation=base_search, reopen=base_search)
        yield from self.run_command("t11.search-identity", 11, "write $FR/search-identity.json from base-search's "
                                    "provenance and check it against SCFG (C7)",
                                    [plan.steps("search-identity", "--lane", played)])
        self.base = yield from self.admit_arm("t11.base-search.admit-arm", 11, played, panel=SELECTION_PANEL,
                                              policy_sha=PSHA, search=True)
        step = self.command("t11.replay", 11, "the P11 determinism replay of r0-sel and base-search (C12)",
                            [plan.steps("replay", "--r0-sel-arm", self.r0.seq, "--base-search-arm",
                                        self.base.seq)],
                            {"0": "no r0-sel difference (base-search differences are reported only): continue",
                             "6": "STOP: an r0-sel floor or outcome difference (P11)",
                             "2": "STOP: a missing or extra (index, seed) pair, or unreadable evidence",
                             "other": STOP_ALWAYS})
        outcome = yield step
        if not outcome.ok:
            raise Hold(_describe(outcome, step) + (" (P11: an r0-sel difference)" if outcome.exit == 6 else ""))
        # Task 11 Step 4 (boss-init) does not apply: Task 3 gave TRAINED, so P0 is the import and PREV_SEL r0-sel.
        yield from self.smoke_a()

    def smoke_a(self):
        plan = self.plan
        p_dir, p_sha, _ = self.p0
        spec = rollout_spec(plan, "smoke-a", round_index=SMOKE_A_ROUND, parent_dir=p_dir, parent_sha=p_sha,
                            search=None, scope="smoke", stop_censored_at=SMOKE_STOP_CENSORED, spare=False)
        spec["jobs"][0]["label"] = "rollout"
        yield from self.lane("t11.smoke-a.rollout", 11, "smoke A: one 256-run chunk at round 62 from P0 "
                             "(STOP at 6 censored runs)", spec,
                             reservation=self.sizing.core_h(RESERVATIONS["smoke-a"]), close=False)
        rollout = cb.job_id("smoke-a", "rollout")

        def measure() -> dict:
            chunk = self.facts.chunk(rollout)
            c_a = chunk["charged_cpu_s"] / chunk["runs"]
            return {"verdict": "stop" if c_a > SMOKE_A_MAX_CPU_S_PER_RUN else "pass", "c_A": c_a, **chunk}

        decision = yield Decision("t11.smoke-a.measure", 11, f"STOP if c_A > {SMOKE_A_MAX_CPU_S_PER_RUN} CPU-s per "
                                  "run (P14)", measure)
        if decision["verdict"] != "pass":
            raise Hold(f"t11.smoke-a.measure: c_A {decision['c_A']:.3f} CPU-s per run exceeds "
                       f"{SMOKE_A_MAX_CPU_S_PER_RUN} (P14)")
        yield from self.run_command("t11.smoke-a.admit-batch", 11, "admit the smoke batch (counter reconciliation)",
                                    [plan.registry("admit-batch", "--scope", "smoke", "--round", SMOKE_A_ROUND,
                                                   "--parent-sha", p_sha, "--scheduled", f"0:{ROLLOUT_CHUNK_RUNS}",
                                                   "--search-identity", rb.NO_SEARCH, "--jobs", rollout,
                                                   "--g-run", plan.g_run)])
        batch = self.facts.batch_seq("smoke-a")
        update = pg_job(plan, parent_dir=p_dir, parent_sha=p_sha, batch_seq=batch, config="smoke",
                        config_sha=self.facts.config_sha("smoke"), round_index=SMOKE_A_ROUND, search=None,
                        timeout=PG_A[1], scope="smoke")
        yield from self.lane("t11.smoke-a.update", 11, "the smoke update (run-search-smoke.toml, rollout_runs 0); "
                             "then close smoke-a", lane_spec("smoke-a", [update], parallel=1), reservation=None,
                             close=True)
        policy = yield from self.admit_policy("t11.smoke-a.admit-policy", 11, cb.job_id("smoke-a", "update"),
                                              batch_seq=batch, config="smoke", scope="smoke")
        cpus, timeout = S1_EVAL
        cpus = self.sizing.cpus(cpus)
        play = job("play", "selection-chunk", cpus, timeout, "full_run_entry.py",
                   ["--panel", "smoke", "--runs", f"0:{SMOKE_PLAY_RUNS}", "--seed", str(SELECTION_SEED),
                    "--combat-player", f"student:{plan.s1}", "--noncombat-player",
                    f"stage2:{policy.path},sha={policy.sha}", "--policy-scope", "smoke", "--parallel", PARALLEL,
                    "--output", f"{cb.JOB_DIR_TOKEN}/run"], scope="smoke", expect={"parent_sha256": policy.sha})
        # Its own lane (fix round 1 I1): the 6-run stop is the 256-run rollout's (plan Task 11 Step 5.2); a lane's C11
        # rules count every gameplay job in it, so the play, which must only exit 0, never shares smoke-a's rule.
        # Smoke A's envelope (spec §8, 4 core-h) still bounds the two lanes together (fix round 2): smoke-a is closed,
        # so its reconciled spend is final, and the play is booked at its full job bound only if both fit.
        play_reservation = ceil_core_h(bound_core_h(cpus, timeout))
        envelope = self.sizing.core_h(RESERVATIONS["smoke-a"])

        def within_envelope() -> dict:
            spent = self.facts.closed_lane_spend("smoke-a")
            total = spent + play_reservation
            return {"verdict": "pass" if total <= envelope else "stop", "smoke_a_spent_core_h": spent,
                    "play_reservation_core_h": play_reservation, "total_core_h": total, "envelope_core_h": envelope}

        fit = yield Decision("t11.smoke-a.envelope", 11, "book smoke-a-play only if smoke-a's reconciled spend plus "
                             "the play's full bound fits Smoke A's 4 core-h; otherwise STOP", within_envelope)
        if fit["verdict"] != "pass":
            raise Hold(f"t11.smoke-a.envelope: Smoke A exceeded its envelope: smoke-a spent "
                       f"{fit['smoke_a_spent_core_h']:.6f} core-h, and the play's bound "
                       f"{fit['play_reservation_core_h']:.6f} would make {fit['total_core_h']:.6f} > "
                       f"{fit['envelope_core_h']:g} core-h")
        yield from self.lane("t11.smoke-a.play", 11, "play the admitted smoke policy for 8 runs (must exit 0)",
                             lane_spec("smoke-a-play", [play], parallel=1), reservation=play_reservation)

    # Task 12 ------------------------------------------------------------------------------------------------

    def task12(self):
        p_dir, p_sha, p_round = self.p0
        for arm in ("a1", "a2"):
            self.ctx.set_arm(arm, policy_path=p_dir, policy_sha=p_sha, policy_round=p_round,
                             sel_arm_seq=self.r0.seq, accepted=False, why="stage A starts (spec §6b)")
        chunks = self.sizing.a_chunks
        spare = chunk_label(chunks)
        yield from self.lane("t12.r9.rollouts", 12, "round 9, shared by A1 and A2 (#5b): 64 chunks from P0 and the "
                             "spare c-064", rollout_spec(self.plan, "r9", round_index=9, parent_dir=p_dir,
                                                        parent_sha=p_sha, search=None, chunks=chunks,
                                                        stop_censored_at=A_STOP_CENSORED),
                             reservation=self.sizing.core_h(RESERVATIONS["a-round"]))
        shared = yield from self.admit_batch("t12.r9.admit-batch", 12, "r9", scope="production", round_index=9,
                                             parent_sha=p_sha, chunks=chunks, spare=spare, search=False)
        for k in A_ROUNDS:
            for arm in ("a1", "a2"):
                yield from self.a_round(arm, k, task=12, batch_seq=shared if k == 9 else None)
        return {arm: (dict(self.ctx.arms[arm]) if self.ctx.arms[arm]["accepted_in_stage"] else None)
                for arm in ("a1", "a2")}

    def a_round(self, arm: str, k: int, *, task: int, batch_seq: int | None):
        """One stage-A (or continuation) round of ``arm`` (Task 12 Step 2): rollouts (k > 9), update, selection and
        the pinned ``stage2-round`` acceptance (#1a)."""
        plan, state = self.plan, self.ctx.arms[arm]
        prefix = f"t{task}.{arm}.r{k}"
        chunks = self.sizing.a_chunks
        if batch_seq is None:
            lane = f"{arm}-r{k}"
            yield from self.lane(f"{prefix}.rollouts", task, f"{arm} round {k}: rollouts from its last accepted "
                                 "policy", rollout_spec(plan, lane, round_index=k,
                                                       parent_dir=Path(state["policy_path"]),
                                                       parent_sha=state["policy_sha"], search=None, chunks=chunks,
                                                       stop_censored_at=A_STOP_CENSORED),
                                 reservation=self.sizing.core_h(RESERVATIONS["a-round"]))
            batch_seq = yield from self.admit_batch(f"{prefix}.admit-batch", task, lane, scope="production",
                                                    round_index=k, parent_sha=state["policy_sha"], chunks=chunks,
                                                    spare=chunk_label(chunks), search=False)
        update_lane = f"{arm}-u{k}"
        update = pg_job(plan, parent_dir=Path(state["policy_path"]), parent_sha=state["policy_sha"],
                        batch_seq=batch_seq, config=arm, config_sha=self.facts.config_sha(arm), round_index=k,
                        search=None, timeout=PG_A[1])
        yield from self.lane(f"{prefix}.update", task, f"{arm} round {k}: the PG update (run-search-{arm}.toml)",
                             lane_spec(update_lane, [update], parallel=1),
                             reservation=self.sizing.core_h(RESERVATIONS["a-update"]))
        policy = yield from self.admit_policy(f"{prefix}.admit-policy", task, cb.job_id(update_lane, "update"),
                                              batch_seq=batch_seq, config=arm)
        sel_reservation = self.sizing.core_h(RESERVATIONS["selection"])
        sel_lane = yield from self.arm_lane(f"{prefix}.selection", task, f"{arm} round {k}: S1 selection-256 of the "
                                            "new policy", lambda name: eval_spec(plan, name, panel=SELECTION_PANEL,
                                                                                 policy_dir=policy.path,
                                                                                 policy_sha=policy.sha, search=None),
                                            f"{arm}-s{k}", reservation=sel_reservation, reopen=sel_reservation)
        selection = yield from self.admit_arm(f"{prefix}.admit-arm", task, sel_lane, panel=SELECTION_PANEL,
                                              policy_sha=policy.sha, search=False)
        out = plan.gates / f"{arm}-r{k}-acceptance.json"
        step = self.command(f"{prefix}.acceptance", task, f"{arm} round {k}: pinned stage2-round acceptance",
                            [plan.gate("stage2-round", "--candidate-arm", selection.seq, "--candidate-sha",
                                       policy.sha, "--candidate-round", k, "--previous-arm", state["sel_arm_seq"],
                                       "--previous-sha", state["policy_sha"], "--round0-arm", self.r0.seq,
                                       "--round0-sha", PSHA, "--out", out)],
                            {"0": f"accepted: {arm} := (this round's policy, sha, {k}, its selection arm, true)",
                             "5": f"rejected: the round is discarded; {arm} keeps its last accepted policy (#1a)",
                             "6": "STOP: a censor margin of 3 or more", "2": "STOP: an input error",
                             "other": STOP_ALWAYS})
        step.receipt = round_receipt(step.commands[0])
        outcome = yield step
        if outcome.exit not in (GATE_PASS, GATE_FAIL) or outcome.command is not None:
            raise Hold(_describe(outcome, step))
        self.gate_evidence(outcome, step)
        if outcome.exit == GATE_PASS:
            self.ctx.set_arm(arm, policy_path=policy.path, policy_sha=policy.sha, policy_round=k,
                             sel_arm_seq=selection.seq, accepted=True, why=f"{arm} round {k} accepted")
        else:
            self.ctx.log.append(f"{arm} round {k} rejected: discarded")

    # Task 13 ------------------------------------------------------------------------------------------------

    def gate_arm(self, prefix: str, task: int, lane: str, policy_dir, policy_sha: str, *, reservation):
        """A search ``selection-256`` gate arm of the policy, admitted with the search identity (from the lane that
        played: a reopened attempt's, after a ruling)."""
        identity = self.facts.identity_digest()
        played = yield from self.arm_lane(
            f"{prefix}.gate-arm", task, f"the gate arm of {policy_sha[:12]} (32 x 8 with search)",
            lambda name: eval_spec(self.plan, name, panel=SELECTION_PANEL, policy_dir=Path(policy_dir),
                                   policy_sha=policy_sha, search=identity),
            lane, reservation=reservation, reopen=self.sizing.core_h(RESERVATIONS["gate"]))
        return (yield from self.admit_arm(f"{prefix}.gate-arm.admit-arm", task, played, panel=SELECTION_PANEL,
                                          policy_sha=policy_sha, search=True))

    def run_search_gate(self, step_id: str, task: int, *, a_arm: Arm, a_sha: str, b_arm: Arm, b_sha: str,
                        alpha: str, out: Path, what: str):
        """A RUN-SEARCH gate: ``(verdict, mean floors {a, b})`` from its recorded receipt (I5)."""
        step = self.command(step_id, task, f"gate RUN-SEARCH: {what}, alpha {alpha}", [self.plan.gate(
            "pair", "--gate", "RUN-SEARCH", "--a-arm", a_arm.seq, "--b-arm", b_arm.seq, "--checkpoint", S1CK,
            "--a-policy-sha", a_sha, "--b-policy-sha", b_sha, "--search-config-sha", SCFG, "--alpha", alpha,
            "--out", out)], {"0": "PASS", "5": "FAIL", "6": "STOP: a censor margin of 3 or more (#2b): hold",
                             "2": "STOP: an input error: hold", "other": STOP_ALWAYS})
        step.receipt = pair_receipt(step.commands[0])
        outcome = yield step
        if outcome.exit not in (GATE_PASS, GATE_FAIL) or outcome.command is not None:
            raise Hold(_describe(outcome, step))
        evidence = self.gate_evidence(outcome, step)
        return evidence["verdict"], evidence["mean_floors"]

    def task13(self, candidates: dict):
        """The stage-A gates, for each arm with a candidate, at 0.025 against ``base-search``. Returns
        ``{arm: (verdict, gate)}``; ``gate`` is ``{arm seq, sha, path, round, mean}`` (None for no candidate)."""
        gates = {}
        for arm in ("a1", "a2"):
            candidate = candidates[arm]
            if candidate is None:
                self.ctx.log.append(f"{arm}: FAIL, no candidate (#1a); its #1e mean is the baseline's")
                gates[arm] = ("FAIL", None)
                continue
            gate = yield from self.gate_arm(f"t13.{arm}", 13, f"{arm}-gate", candidate["policy_path"],
                                            candidate["policy_sha"],
                                            reservation=self.sizing.core_h(RESERVATIONS["gate"]))
            out = self.plan.gates / f"{arm}.json"
            verdict, means = yield from self.run_search_gate(
                f"t13.{arm}.gate", 13, a_arm=gate, a_sha=candidate["policy_sha"], b_arm=self.base, b_sha=PSHA,
                alpha="0.025", out=out, what=f"{arm}'s candidate against base-search")
            mean, baseline = means["a"], means["b"]
            gates[arm] = (verdict, {"arm": arm, "seq": gate.seq, "sha": candidate["policy_sha"],
                                    "path": candidate["policy_path"], "round": candidate["policy_round"],
                                    "mean": mean, "baseline_mean": baseline, "stage": "A"})
            self.ctx.log.append(f"{arm} gate: {verdict} (mean floors {mean})")
        return gates

    # Task 14 ------------------------------------------------------------------------------------------------

    def task14(self, candidates: dict, gates: dict):
        passing = [arm for arm in ("a1", "a2") if gates[arm][0] == "PASS"]
        arm = passing[0] if len(passing) == 1 else max(passing, key=lambda a: (gates[a][1]["mean"], a == "a1"))
        stage_a = gates[arm][1]
        self.ctx.log.append(f"continuation with {arm} (#1c)")
        # final-512's candidate is reserved up front (#4b): admitted now, before any continuation lane.
        yield from self.run_command("t14.final-cand.admit-lane", 14, "reserve the final-512 candidate lane up front",
                                    [self.plan.budget("admit-lane", "--name", "final-cand", "--reservation",
                                                      _fmt(self.sizing.core_h(RESERVATIONS["final"])))])
        candidate = candidates[arm]
        self.ctx.set_arm(arm, policy_path=candidate["policy_path"], policy_sha=candidate["policy_sha"],
                         policy_round=candidate["policy_round"], sel_arm_seq=candidate["sel_arm_seq"],
                         accepted=False, why="the continuation starts from the passing candidate (spec §6b)")
        for k in CONTINUATION_ROUNDS:
            yield from self.a_round(arm, k, task=14, batch_seq=None)
        state = self.ctx.arms[arm]
        gated = {a: gates[a][1] for a in ("a1", "a2") if gates[a][1] is not None}
        if not state["accepted_in_stage"]:
            self.ctx.log.append("continuation: no candidate; the M1 result is the stage-A candidate")
            return self.result(stage_a, "the stage-A candidate (the continuation had no accepted round)"), gated
        gate = yield from self.gate_arm(f"t14.{arm}.continuation", 14, f"{arm}-cgate", state["policy_path"],
                                        state["policy_sha"], reservation=self.sizing.core_h(RESERVATIONS["gate"]))
        out = self.plan.gates / f"{arm}-continuation.json"
        verdict, means = yield from self.run_search_gate(
            f"t14.{arm}.continuation.gate", 14, a_arm=gate, a_sha=state["policy_sha"],
            b_arm=Arm(stage_a["seq"], stage_a["sha"], stage_a["round"]), b_sha=stage_a["sha"], alpha="0.025",
            out=out, what=f"{arm}'s continuation candidate against the stage-A candidate's gate arm")
        if verdict == "PASS":
            mean = means["a"]
            cont = {"arm": arm, "seq": gate.seq, "sha": state["policy_sha"], "path": state["policy_path"],
                    "round": state["policy_round"], "mean": mean, "stage": "continuation"}
            return self.result(cont, "the continuation candidate (continuation gate PASS)"), gated
        return self.result(stage_a, "the stage-A candidate (continuation gate FAIL)"), gated

    @staticmethod
    def result(gate: dict, why: str) -> dict:
        return {"why": why, "arm": gate["arm"], "stage": gate["stage"], "policy_path": gate["path"],
                "policy_sha": gate["sha"], "policy_round": gate["round"]}

    # Task 15 ------------------------------------------------------------------------------------------------

    def b_variant(self, gates: dict) -> str:
        """#1e: B's return follows the A arm whose candidate has the higher gate mean floors; a no-candidate arm counts
        the baseline's mean; a tie goes to floors."""
        baseline = next((gate["baseline_mean"] for _, gate in gates.values() if gate is not None), None)
        means = {arm: (gate["mean"] if gate is not None else baseline) for arm, (_, gate) in gates.items()}
        if means["a1"] is None or means["a2"] is None or means["a2"] <= means["a1"]:
            return "b-floors"
        return "b-wins"

    def task15(self, candidates: dict, gates: dict):
        plan, sizing = self.plan, self.sizing
        variant = self.b_variant(gates)
        self.ctx.log.append(f"two stage-A FAILs: stage B (#1d), return {variant} (#1e)")
        yield from self.run_command("t15.route", 15, "record that M1 is routed to stage B (C1's precondition)",
                                    [plan.budget("set-stage-b-routed", "--reason",
                                                 "two stage-A FAILs (#1d): RUN-SEARCH M1 stage B")])
        p_dir, p_sha, p_round = self.p0
        identity = self.facts.identity_digest()
        spec = rollout_spec(plan, "smoke-b", round_index=SMOKE_B_ROUND, parent_dir=p_dir, parent_sha=p_sha,
                            search=identity, scope="smoke", timeout=SMOKE_B_TIMEOUT,
                            stop_censored_at=SMOKE_STOP_CENSORED, spare=False)
        spec["jobs"][0]["label"] = "rollout"
        yield from self.lane("t15.smoke-b.rollout", 15, "smoke B: one 256-run chunk at round 61 from P0 with the "
                             "search flags (STOP at 6 censored runs)", spec,
                             reservation=sizing.core_h(RESERVATIONS["smoke-b"]))
        rollout = cb.job_id("smoke-b", "rollout")
        yield from self.run_command("t15.smoke-b.admit-batch", 15, "admit the B smoke batch as a check of its "
                                    "provenance against $FR/search-identity.json",
                                    [plan.registry("admit-batch", "--scope", "smoke", "--round", SMOKE_B_ROUND,
                                                   "--parent-sha", p_sha, "--scheduled", f"0:{ROLLOUT_CHUNK_RUNS}",
                                                   "--search-identity", plan.identity_file, "--jobs", rollout,
                                                   "--g-run", plan.g_run)])

        def measure() -> dict:
            chunk = self.facts.chunk(rollout)
            c_b = chunk["charged_cpu_s"] / chunk["runs"]
            return {"verdict": "abandon" if c_b > B_ABANDON_CPU_S_PER_RUN else "pass", "c_B": c_b,
                    "w_B": chunk["wall_s"], "T_B": t_b(chunk["wall_s"]), **chunk}

        smoke = yield Decision("t15.smoke-b.measure", 15, "c_B, w_B and T_B from the B smoke; abandon B if c_B > 90",
                               measure)
        if smoke["verdict"] != "pass":
            raise Hold(f"t15.smoke-b.measure: B abandoned, c_B {smoke['c_B']:.2f} CPU-s per run exceeds "
                       f"{B_ABANDON_CPU_S_PER_RUN}")
        timeout_b = smoke["T_B"]
        candidate_round = None
        for j, k in enumerate(B_ROUNDS, start=1):
            fund = yield from self.funding(j, smoke["c_B"], timeout_b)
            if fund["verdict"] == "stop":
                raise Hold(f"t15.fund.r1: stage B is not funded (a budget STOP, no final-512; report stage A and "
                           f"ask the user): needs {fund['need_core_h']:.2f} core-h")
            if fund["verdict"] == "short":
                self.ctx.log.append(f"short B: the round-{j} check failed; the gate plays round {k - 1}")
                break
            if fund["verdict"] == "raise":
                yield from self.run_command(f"t15.fund.r{j}.set-cap", 15, "raise the cap to 750 core-h, once (C1)",
                                            [plan.budget("set-cap", "--core-h", _fmt(plan.raised_cap), "--reason",
                                                         f"C1: stage B round {j} needs it")])
            if j == 1:
                # F is ring-fenced: b-gate and final-cand are admitted before any B rollout lane.
                yield from self.run_command("t15.ring-fence", 15, "admit b-gate and final-cand before any B rollout",
                                            [plan.budget("admit-lane", "--name", "b-gate", "--reservation",
                                                         _fmt(sizing.core_h(RESERVATIONS["gate"]))),
                                             plan.budget("admit-lane", "--name", "final-cand", "--reservation",
                                                         _fmt(sizing.core_h(RESERVATIONS["final"])))])
                self.ctx.set_arm("b", policy_path=p_dir, policy_sha=p_sha, policy_round=p_round,
                                 sel_arm_seq=self.r0.seq, accepted=False, why="stage B starts from P0 (#1b)")
            yield from self.b_round(j, k, variant=variant, identity=identity, timeout_b=timeout_b,
                                    reservation=fund["reservation_core_h"])
            candidate_round = k
        if candidate_round is None:
            raise StepsError("stage B ended without a round")  # unreachable: round 1 is played or STOPs
        state = self.ctx.arms["b"]
        gate = yield from self.gate_arm("t15.b", 15, "b-gate", state["policy_path"], state["policy_sha"],
                                        reservation=None)
        out = plan.gates / "b.json"
        label = "round 3" if candidate_round == B_ROUNDS[-1] else f"short B, round {candidate_round}"
        verdict, means = yield from self.run_search_gate("t15.b.gate", 15, a_arm=gate, a_sha=state["policy_sha"],
                                                         b_arm=self.base, b_sha=PSHA, alpha="0.05", out=out,
                                                         what=f"the B candidate ({label}) against base-search")
        b_gate = {"arm": "b", "seq": gate.seq, "sha": state["policy_sha"], "path": state["policy_path"],
                  "round": state["policy_round"], "mean": means["a"], "stage": "B"}
        gated = {a: gates[a][1] for a in ("a1", "a2") if gates[a][1] is not None}
        gated["b"] = b_gate
        if verdict == "PASS":
            result = self.result(b_gate, f"the B candidate ({label}; B gate PASS, no continuation #1f)")
            return result, gated, result
        self.ctx.log.append("B FAIL: every gate failed; M1 closes with no recommendation and no retuning; the next "
                            "project is self-play (spire-5ir)")
        # final-512's candidate only (never a recommendation): the gated candidate with the highest gate mean floors;
        # a tie goes to the later stage, then to A1 (P18).
        order = {"b": 2, "a1": 1, "a2": 0}
        best = max(gated.values(), key=lambda g: (g["mean"], order[g["arm"]]))
        return None, gated, self.result(best, "every gate failed: final-512's report-only candidate, the gated "
                                              "candidate with the highest gate mean floors (P18)")

    def funding(self, j: int, c_b: float, timeout_b: int):
        """The funded-path check before B round ``j`` (#4a, RS-C1, C1), decided once and recorded."""
        sizing = self.sizing

        def evaluate() -> dict:
            ledger = self.facts.ledger()
            measured = {}
            if j == 1:
                c = c_b
            else:
                cpu = runs = 0
                for k in B_ROUNDS[:j - 1]:
                    lane_cpu, lane_runs = self.facts.lane_cost(f"b-r{k}")
                    cpu, runs = cpu + lane_cpu, runs + lane_runs
                # The 2026-12-11 ruling: 15% headroom over the measured cost, in R_B and the check alike.
                measured = {"c_meas": cpu / runs, "headroom": B_C_HEADROOM}
                c = B_C_HEADROOM * measured["c_meas"]
            r = r_b(c, timeout_b, sizing)
            booked = ceil_core_h(r)  # the reservation the lane books, also the amount checked (fix round 1 M1)
            need = funding_need(ledger["spent_core_h"], j, booked, sizing)
            verdict = funding_verdict(need, cap=ledger["cap_core_h"], raised=ledger["raised"],
                                      raised_cap=self.plan.raised_cap, j=j)
            return {"verdict": verdict, "c": c, "R_B": r, "reservation_core_h": booked, "need_core_h": need,
                    "spent_core_h": ledger["spent_core_h"], "cap_core_h": ledger["cap_core_h"],
                    "raised": ledger["raised"], "T_B": timeout_b, **measured}

        what = "c_B" if j == 1 else "1.15 x c_meas"
        title = (f"funded-path check before B round {j}: reconciled + {4 - j} x (R_B({what}) + U) + F <= cap; "
                 "fails at 700 but passes at 750: raise once (C1); else " + ("a budget STOP" if j == 1 else
                                                                               "short B"))
        return (yield Decision(f"t15.fund.r{j}", 15, title, evaluate))

    def b_round(self, j: int, k: int, *, variant: str, identity: str, timeout_b: int, reservation: float):
        plan, sizing, state = self.plan, self.sizing, self.ctx.arms["b"]
        prefix = f"t15.b.r{k}"
        lane = f"b-r{k}"
        chunks = sizing.b_chunks
        yield from self.rollout_lane(f"{prefix}.rollouts", 15, f"B round {j} (k = {k}): 32 search chunks and the "
                                     "spare c-032 (STOP at 164 censored; abandon above 90 CPU-s per completed run)",
                                     rollout_spec(plan, lane, round_index=k, parent_dir=Path(state["policy_path"]),
                                                  parent_sha=state["policy_sha"], search=identity, chunks=chunks,
                                                  timeout=timeout_b, stop_censored_at=B_STOP_CENSORED,
                                                  abandon=B_ABANDON_CPU_S_PER_RUN),
                                     reservation=reservation)
        batch = yield from self.admit_batch(f"{prefix}.admit-batch", 15, lane, scope="production", round_index=k,
                                            parent_sha=state["policy_sha"], chunks=chunks, spare=chunk_label(chunks),
                                            search=True)
        update_lane = f"b-u{k}"
        update = pg_job(plan, parent_dir=Path(state["policy_path"]), parent_sha=state["policy_sha"], batch_seq=batch,
                        config=variant, config_sha=self.facts.config_sha(variant), round_index=k, search=identity,
                        timeout=PG_B[1])
        yield from self.lane(f"{prefix}.update", 15, f"B round {j}: the PG update (run-search-{variant}.toml)",
                             lane_spec(update_lane, [update], parallel=1),
                             reservation=sizing.core_h(RESERVATIONS["b-update"]))
        policy = yield from self.admit_policy(f"{prefix}.admit-policy", 15, cb.job_id(update_lane, "update"),
                                              batch_seq=batch, config=variant)
        sel_reservation = sizing.core_h(RESERVATIONS["b-selection"])
        sel_lane = yield from self.arm_lane(f"{prefix}.selection", 15, f"B round {j}: the flagged diagnostic S1 "
                                            "selection-256 (no acceptance, #1b)",
                                            lambda name: eval_spec(plan, name, panel=SELECTION_PANEL,
                                                                   policy_dir=policy.path, policy_sha=policy.sha,
                                                                   search=None),
                                            f"b-s{k}", reservation=sel_reservation, reopen=sel_reservation)
        selection = yield from self.admit_arm(f"{prefix}.admit-arm", 15, sel_lane, panel=SELECTION_PANEL,
                                              policy_sha=policy.sha, search=False)
        self.ctx.set_arm("b", policy_path=policy.path, policy_sha=policy.sha, policy_round=k,
                         sel_arm_seq=selection.seq, accepted=False, why=f"B round {j} chains (#1b)")

    # Task 16 ------------------------------------------------------------------------------------------------

    def task16(self, candidate: dict, gated: dict):
        """``final-512`` (#4b, #4c): the candidate (the M1 result, or the all-FAIL fallback) in the up-front
        ``final-cand`` lane, then the import if the ledger has room for ``final-base``, then RUN-SEARCH-FINAL
        (report-only)."""
        plan, sizing = self.plan, self.sizing
        identity = self.facts.identity_digest()
        sha, path = candidate["policy_sha"], Path(candidate["policy_path"])
        final = sizing.core_h(RESERVATIONS["final"])
        played = yield from self.arm_lane("t16.final-cand", 16, f"final-512 of the M1 result {sha[:12]} (64 x 8 with "
                                          "search)", lambda name: eval_spec(plan, name, panel=FINAL_PANEL,
                                                                            policy_dir=path, policy_sha=sha,
                                                                            search=identity),
                                          "final-cand", reservation=None, reopen=final)
        cand = yield from self.admit_arm("t16.final-cand.admit-arm", 16, played, panel=FINAL_PANEL,
                                         policy_sha=sha, search=True)
        step = self.command("t16.final-base.admit-lane", 16, "try to admit final-base for the import (#4c)",
                            [plan.steps("admit-final-base", "--reservation",
                                        _fmt(sizing.core_h(RESERVATIONS["final"])))],
                            {"0": "admitted: play and admit the import's final-512 arm; the final is paired",
                             str(EXIT_NO_ROOM): "refused for reservation room alone (global_cap and no other "
                                                "refusal): the final is one-arm (#4c)",
                             "6": "STOP: refused for anything else (HALT, cap_reached, an out-of-range total, ...)",
                             "other": STOP_ALWAYS})
        outcome = yield step
        base = None
        if outcome.ok:
            played = yield from self.arm_lane("t16.final-base", 16, "final-512 of the import with search",
                                              lambda name: eval_spec(plan, name, panel=FINAL_PANEL, policy_dir=plan.p,
                                                                     policy_sha=PSHA, search=identity),
                                              FINAL_BASE_LANE, reservation=None, reopen=final)
            base = yield from self.admit_arm("t16.final-base.admit-arm", 16, played, panel=FINAL_PANEL,
                                             policy_sha=PSHA, search=True)
        elif outcome.exit != EXIT_NO_ROOM or outcome.command is not None:
            raise Hold(_describe(outcome, step))
        pair = ["--b-arm", base.seq, "--b-policy-sha", PSHA] if base is not None else []
        out = plan.gates / "final.json"
        step = self.command("t16.final", 16, "RUN-SEARCH-FINAL (report-only: PASS unless STOP)", [plan.gate(
            "pair", "--gate", "RUN-SEARCH-FINAL", "--a-arm", cand.seq, *pair, "--checkpoint", S1CK,
            "--a-policy-sha", sha, "--search-config-sha", SCFG, "--out", out)],
            {"0": "PASS (report-only): M1 complete", "6": "STOP: a censor margin of 3 or more: hold",
             "2": "STOP: an input error: hold", "other": STOP_ALWAYS})
        step.receipt = pair_receipt(step.commands[0])
        outcome = yield step
        if not outcome.ok:
            raise Hold(_describe(outcome, step))
        evidence = self.gate_evidence(outcome, step)
        return {"candidate": candidate, "candidate_arm": cand.seq, "baseline_arm": None if base is None else base.seq,
                "paired": base is not None, "mean_floors": evidence["mean_floors"], "gated": gated}


# -- the driver: history, replay, next and record ------------------------------------------------------------------

def m1_path(state_dir: Path) -> Path:
    return state_dir / "state" / "m1.json"


def arm_path(state_dir: Path, arm: str) -> Path:
    return state_dir / "state" / f"{arm}.json"


def _write_atomic(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cb._replace_atomic(path, data)


def load_history(state_dir: Path) -> dict:
    path = m1_path(state_dir)
    try:
        history = json.loads(path.read_text())
    except FileNotFoundError:
        raise StepsError(f"{path} does not exist: run init --g-run G_RUN first") from None
    except ValueError as error:
        raise StepsError(f"{path} is not JSON ({error})") from None
    if not isinstance(history, dict) or history.get("schema") != M1_SCHEMA or not isinstance(history.get("events"),
                                                                                             list):
        raise StepsError(f"{path} is not a {M1_SCHEMA} history")
    return history


class Driver:
    """The program replayed over a recorded history."""

    def __init__(self, plan: Plan, facts, events: list):
        self.plan, self.facts = plan, facts
        self.ctx = Ctx()
        self.gen = M1(plan, facts, self.ctx).run()
        self.item = next(self.gen)
        self.events = list(events)
        for event in events:
            self._feed(event)

    def _feed(self, event: dict):
        item = self.item
        if isinstance(item, Held) and "ruling" in event:
            # A user ruling on the held attempt (Task 13a): the program reopens it as the next attempt.
            if event.get("step") != item.step:
                raise StepsError(f"the history records a ruling on {event.get('step')!r} where M1 is held at "
                                 f"{item.step!r}")
            before = len(self.ctx.log)
            self.item = self.gen.send(event["ruling"])
            return self.ctx.log[before:]
        if isinstance(item, End):
            raise StepsError(f"the history continues after M1 ended ({event.get('step')})")
        if "ruling" in event:
            raise StepsError(f"the history records a ruling on {event.get('step')!r} where M1 is not held")
        if event.get("step") != item.id:
            raise StepsError(f"the history records {event.get('step')!r} where the program is at {item.id!r}")
        if isinstance(item, Decision):
            if "decision" not in event:
                raise StepsError(f"{item.id} is a decision; the history records no decision for it")
            value = event["decision"]
        else:
            if "exit" not in event:
                raise StepsError(f"{item.id} is a step; the history records no exit for it")
            value = Outcome(event["exit"], event.get("command"), event.get("evidence"))
        before = len(self.ctx.log)
        self.item = self.gen.send(value)
        return self.ctx.log[before:]

    def decide(self) -> list[dict]:
        """Evaluate pending decisions (each once), returning their new events."""
        added = []
        while isinstance(self.item, Decision):
            value = self.item.evaluate()
            event = {"step": self.item.id, "decision": value}
            self._feed(event)
            self.events.append(event)
            added.append(event)
        return added

    def record(self, step_id: str, exit_code: int, command: int | None) -> tuple[dict, list[str]]:
        if not isinstance(self.item, Step):
            raise StepsError(f"no step is pending (the program is at {getattr(self.item, 'id', 'its end')})")
        if step_id != self.item.id:
            raise StepsError(f"--step {step_id} is not the pending step {self.item.id}")
        if command is not None:
            if not 0 <= command < len(self.item.commands):
                raise StepsError(f"--command {command} is not one of the step's {len(self.item.commands)} commands")
            if command == len(self.item.commands) - 1:
                command = None
        if command is not None and exit_code == 0:
            raise StepsError("--command names the command that exited nonzero; it cannot have exited 0")
        event = {"step": step_id, "exit": exit_code, **({"command": command} if command is not None else {})}
        if self.item.receipt is not None and command is None and exit_code in GATE_VERDICTS:
            # The gate's document, checked against the completed command now and kept with its exit (I5): replay
            # routes on this copy, never on the file. A missing or damaged document still records the exit.
            event["evidence"] = read_receipt(self.item.receipt, exit_code)
        log = self._feed(event)
        self.events.append(event)
        return event, log

    def rule(self, step_id: str, reason: str) -> tuple[dict, list[str]]:
        """Record a user ruling that lifts the hold of ``step_id``: only for a ``Held`` hold, the history's last outcome
        being that step's exit 1 at its ``lane`` command in an evaluation arm's lane (Task 13a; the program reopens it
        as its next attempt, ``M1.arm_lane``) or its exit 3 at the ``lane`` command of a stage-B rollout lane whose
        ledger shows that lane's reservation exhaustion alone (Task 15a; ``lane_extension``, recorded with the
        ruling; the program extends the lane, ``M1.rollout_lane``)."""
        item, last = self.item, (self.events[-1] if self.events else None)
        if not isinstance(item, Held):
            if isinstance(last, dict) and "ruling" in last and last.get("step") == step_id:
                raise StepsError(f"a ruling on {step_id} is already recorded; it reopened the step as "
                                 f"{getattr(item, 'id', None) or 'a later attempt'}")
            if not isinstance(item, End) or item.status != "hold":
                pending = item.id if not isinstance(item, End) else f"its end ({item.status})"
                raise StepsError(f"M1 is not held (the program is at {pending}); a ruling lifts a hold only")
            if isinstance(last, dict) and last.get("step") == step_id:
                raise StepsError(f"the hold of {step_id} ({item.reason}) is not a job failure (exit 1 at the lane "
                                 "command) of an evaluation arm's lane step, nor the reservation exhaustion (exit 3 "
                                 "at the lane command) of a stage-B rollout lane step: no ruling lifts it")
            raise StepsError(f"--step {step_id} is not the held step: M1 holds at {item.reason}")
        if step_id != item.step:
            raise StepsError(f"--step {step_id} is not the held step {item.step}")
        if not isinstance(reason, str) or not reason.strip() or reason.startswith("-"):
            raise StepsError("--reason must be non-empty text not starting with '-' (it is the clear-halt reason)")
        ruling = {"reason": reason}
        if item.kind == "exhausted":
            # Task 15a: only for this lane's reservation exhaustion alone, as the ledger shows it now; the extension
            # is recorded with the ruling, so replay never rereads the ledger.
            ruling["extension"] = lane_extension(self.plan, item.lane, item.spec)
        event = {"step": step_id, "ruling": ruling}
        log = self._feed(event)
        self.events.append(event)
        return event, log


def _plan_from_state(history: dict | None = None) -> Plan:
    root = ei.repository_root()
    state_dir = nr.state_directory()
    sizing = _TEST_SIZING or PRODUCTION
    ledger = state_dir / cb.LEDGER_NAME
    try:
        base_cap = json.loads(ledger.read_text())["header"]["cap_core_h"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise StepsError(f"the ledger {ledger} has no readable header ({error})") from None
    if _TEST_SIZING is None and base_cap != BASE_CAP:
        # The funding verdicts and the C1 raise are pre-registered at 700 -> 750 (fix round 1 M2); only the
        # rehearsal's synthetic sizing scales the cap.
        raise StepsError(f"the ledger's base cap is {base_cap} core-h, not the pre-registered {_fmt(BASE_CAP)}")
    g_run = history["g_run"] if history is not None else ""
    return Plan(root=root, state_dir=state_dir, g_run=g_run, base_cap=float(base_cap), sizing=sizing)


def _sync_arms(plan: Plan, ctx: Ctx) -> list[str]:
    """Write each changed arm tuple whole to ``state/<arm>.json`` (spec §6b)."""
    written = []
    for arm, tuple_ in ctx.arms.items():
        path = arm_path(plan.state_dir, arm)
        data = json.dumps(tuple_, indent=1, sort_keys=True) + "\n"
        if not path.exists() or path.read_text() != data:
            _write_atomic(path, data)
            written.append(arm)
    return written


def _save_history(plan: Plan, history: dict, events: list) -> None:
    history = {**history, "events": events}
    _write_atomic(m1_path(plan.state_dir), json.dumps(history, indent=1, sort_keys=True) + "\n")


def _shell(command: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def describe(item, plan: Plan, ctx: Ctx) -> dict:
    if isinstance(item, End):
        end = {"status": item.status, "closing": item.closing, "reason": item.reason, "result": item.result,
               "final": item.final}
        if isinstance(item, Held):
            # A hold a user ruling may lift (Task 13a): how to record one.
            end["ruling"] = {"step": item.step, "lane": item.lane, "command": _shell(plan.steps(
                "rule", "--step", item.step, "--reason", "TEXT"))}
        return {"step": None, "end": end, "arms": ctx.arms}
    out = {"step": item.id, "task": item.task, "title": item.title,
           "commands": [[str(part) for part in command] for command in item.commands],
           "shell": [_shell(command) for command in item.commands], "transitions": item.transitions,
           "record": _shell(plan.steps("record", "--step", item.id, "--exit", "N")) + " [--command I]",
           "arms": ctx.arms}
    if item.spec is not None:
        out["spec_file"] = str(item.spec_file)
        out["lane_spec"] = item.spec
    if item.lane is not None:
        out["lane"] = item.lane
    if item.receipt is not None:
        out["receipt"] = item.receipt
    if item.reopen is not None:
        out["reopen"] = item.reopen
    return out


def _write_spec(item: Step) -> None:
    """The step's lane spec file, written once (an existing file must be identical)."""
    data = json.dumps(item.spec, indent=1, sort_keys=True) + "\n"
    path = item.spec_file
    if path.exists():
        if path.read_text() != data:
            raise StepsError(f"{path} exists with another lane spec")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(data)
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


# -- the gated checkout and the history lock (Task 13a fix round 1) --------------------------------------------------

def ledger_root(state_dir: Path) -> Path:
    """The checkout the ledger header names (``cpu_budget.py init --root``): the gated ``$G`` every job runs."""
    ledger = state_dir / cb.LEDGER_NAME
    try:
        root = json.loads(ledger.read_text())["header"]["root"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise StepsError(f"the ledger {ledger} names no checkout root ({error})") from None
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise StepsError(f"the ledger {ledger} names no absolute checkout root ({root!r})")
    return Path(root)


def gated_state(root: Path) -> dict:
    """``{head, dirty}`` of the gated checkout, read only: ``git rev-parse HEAD`` and ``git status --porcelain`` with
    optional locks off, so not even the index's stat cache is written."""
    if _TEST_IO is not None:
        return _TEST_IO.git_state(str(root))
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        head = subprocess.run(["git", "--no-optional-locks", "-C", str(root), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True, env=env).stdout.strip()
        dirty = subprocess.run(["git", "--no-optional-locks", "-C", str(root), "status", "--porcelain"],
                               capture_output=True, text=True, check=True, env=env).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError) as error:
        raise StepsError(f"cannot read the gated checkout {root}'s revision ({error})") from None
    return {"head": head, "dirty": dirty}


def pinned_blob(root: Path, revision: str, path: Path) -> bytes:
    """A tracked file's bytes at ``revision`` from the checkout's object store (``git cat-file blob REV:PATH``,
    optional locks off): read only, and independent of the working tree."""
    if _TEST_PINNED_READ is not None:
        return _TEST_PINNED_READ(root, revision, path)
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        return subprocess.run(["git", "--no-optional-locks", "-C", str(root), "cat-file", "blob",
                               f"{revision}:{Path(path).as_posix()}"], capture_output=True, check=True, env=env).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise StepsError(f"cannot read {path} at {revision} in {root} ({error})") from None


def check_gated(plan: Plan, history: dict) -> None:
    """Before anything runs gameplay or reopens a lane (fix round 1 I1): the history's root is the checkout the
    ledger header names, and it is clean at ``G_RUN``. Otherwise M1 holds (an input error, exit 2) and nothing
    executable is emitted; ``record`` of a command already run stays available."""
    gated = ledger_root(plan.state_dir)
    if Path(history.get("root") or "") != gated:
        raise StepsError(f"M1 holds: the history's root {history.get('root')} is not the ledger's checkout {gated}")
    state = gated_state(gated)
    if state.get("head") != history["g_run"] or state.get("dirty"):
        raise StepsError(f"M1 holds: the gated checkout {gated} is not clean at G_RUN {history['g_run']} ({state}); "
                         "nothing is emitted until it is")


@contextlib.contextmanager
def history_lock(state_dir: Path):
    """Serialize every history writer's load, transition and save (fix round 1 I3): ``flock`` on
    ``state/m1.lock`` beside the history."""
    path = state_dir / "state" / "m1.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def cmd_init(g_run: str) -> dict:
    """Start M1's history at the ledger header's checkout (``$G``), which must be clean at ``g_run``, whichever
    checkout runs this generator."""
    if not isinstance(g_run, str) or len(g_run) != 40 or any(ch not in "0123456789abcdef" for ch in g_run):
        raise StepsError("--g-run must be a 40-hex revision")
    state_dir = nr.state_directory()
    with history_lock(state_dir), bind_root(ledger_root(state_dir)):
        plan = _plan_from_state({"g_run": g_run})
        path = m1_path(plan.state_dir)
        if path.exists():
            raise StepsError(f"{path} exists; M1's history is never restarted")
        learner = gated_state(plan.root)
        if learner.get("head") != g_run or learner.get("dirty"):
            raise StepsError(f"--g-run {g_run} is not the gated checkout {plan.root}'s clean head ({learner})")
        history = {"schema": M1_SCHEMA, "g_run": g_run, "root": str(plan.root), "events": []}
        _save_history(plan, history, [])
    return {"init": str(path), "g_run": g_run, "root": str(plan.root)}


def _driver() -> tuple[Plan, dict, Driver]:
    history = load_history(nr.state_directory())
    plan = _plan_from_state(history)
    if history.get("root") != str(plan.root):
        raise StepsError(f"the history was started in {history.get('root')}, not this checkout {plan.root}")
    return plan, history, Driver(plan, HostFacts(plan), history["events"])


def cmd_next() -> dict:
    with history_lock(nr.state_directory()):
        return _next()


def _next() -> dict:
    plan, history, driver = _driver()
    if not isinstance(driver.item, End):
        check_gated(plan, history)
    added = driver.decide()
    if added:
        _save_history(plan, history, driver.events)
    written = _sync_arms(plan, driver.ctx)
    item = driver.item
    if isinstance(item, Step):
        if item.spec is not None:
            _write_spec(item)
        plan.gates.mkdir(parents=True, exist_ok=True)
    out = describe(item, plan, driver.ctx)
    out["decided"] = added
    out["arm_writes"] = written
    return out


def cmd_record(step_id: str, exit_code: int, command: int | None) -> dict:
    with history_lock(nr.state_directory()):
        return _record(step_id, exit_code, command)


def _record(step_id: str, exit_code: int, command: int | None) -> dict:
    plan, history, driver = _driver()
    if isinstance(driver.item, Decision):
        raise StepsError(f"decision {driver.item.id} is pending: run next first")
    event, log = driver.record(step_id, exit_code, command)
    _save_history(plan, history, driver.events)
    written = _sync_arms(plan, driver.ctx)
    item = driver.item
    following = item.id if not isinstance(item, End) else None
    out = {"recorded": event, "transitions": log, "arm_writes": written, "arms": driver.ctx.arms, "next": following}
    if isinstance(item, End):
        out["end"] = describe(item, plan, driver.ctx)["end"]
    return out


def cmd_rule(step_id: str, reason: str) -> dict:
    with history_lock(nr.state_directory()):
        return _rule(step_id, reason)


def _rule(step_id: str, reason: str) -> dict:
    plan, history, driver = _driver()
    check_gated(plan, history)
    event, log = driver.rule(step_id, reason)
    _save_history(plan, history, driver.events)
    item = driver.item
    out = {"ruled": event, "transitions": log, "next": item.id if not isinstance(item, End) else None}
    if isinstance(item, End):
        out["end"] = describe(item, plan, driver.ctx)["end"]
    return out


class ReopenStop(StepsError):
    """The ledger is not in a state this ruling's reopen left or can continue from: a STOP (exit 6)."""


def cmd_reopen(step_id: str, phase: str) -> tuple[int, dict]:
    """One phase of the pending reopened attempt (fix round 1 I2), safe to run again after an interruption: each
    checks the ledger and skips what is already done."""
    plan, history, driver = _driver()
    check_gated(plan, history)
    item = driver.item
    if not isinstance(item, Step) or item.id != step_id or item.reopen is None:
        raise StepsError(f"--step {step_id} is not the pending reopened attempt "
                         f"({getattr(item, 'id', None) or 'M1 is at its end'})")
    _write_spec(item)  # written by next; identical or refused
    try:
        return _reopen_phase(plan, item, phase)
    except cb.BudgetRefused as refusal:  # the held lane busy, no room, ...: a ledger refusal (exit 4)
        print(f"refused: {refusal}", file=sys.stderr)
        return cb.EXIT_REFUSED, {"phase": phase, "refused": list(refusal.codes), "reason": str(refusal)}


def _reopen_phase(plan: Plan, item: Step, phase: str) -> tuple[int, dict]:
    reopen = item.reopen
    path = plan.state_dir / cb.LEDGER_NAME
    if phase == "open":
        if reopen.get("kind") == "extend":
            return _extend_open(plan, item, path)
        return _reopen_open(plan, reopen, path)
    if phase == "close":
        with cb.Ledger.open(path, cap_core_h=plan.base_cap) as ledger:
            record = ledger.snapshot()["lanes"].get(reopen["lane"])
            if record is None:
                raise ReopenStop(f"lane {reopen['lane']} was never admitted")
            if record["status"] == "closed":
                return EXIT_OK, {"phase": "close", "lane": reopen["lane"], "done": "already closed"}
            ledger.close_lane(reopen["lane"])
        return EXIT_OK, {"phase": "close", "lane": reopen["lane"], "done": "closed"}
    return _reopen_lane(plan, item, path)


def _halts_since(log: list, start: int) -> list[str]:
    return [event.get("reason", "") for event in log[start:] if event.get("event") == "halt"]


# -- extending an exhausted rollout lane (Task 15a) -------------------------------------------------------------------

EXTENSION_KEYS = ("lane", "missing", "from_core_h", "to_core_h", "reconciled_cpu_s", "halt")


def _halt_reason(path: Path) -> str | None:
    """The reason in the ``HALT`` file (``{"at", "reason"}``), or None when it is absent or unreadable."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data.get("reason") if isinstance(data, dict) else None


def exhaustion_reason(lane: str, label: str, job_: dict) -> str:
    """The supervisor's exhaustion stop for ``label`` of ``lane`` (cpu_budget.py ``_run_lane``), its HALT reason."""
    return (f"lane {lane} is at its reservation: job {cb.job_id(lane, label)} (bound "
            f"{cb.job_bound(job_['cpus'], job_['timeout']):.0f} CPU-s) no longer fits after the lane's reconciled spend")


def _extension(snap: dict, halt: str | None, lane: str, schedule: list[str], jobs: dict, spare: str | None) -> dict:
    """The extension a ruling may grant an exhausted rollout lane, from a ledger snapshot and the HALT file's reason,
    or a ``StepsError`` naming why the lane's hold is not its reservation exhaustion alone. ``schedule`` is the
    lane's chunk labels in order (the spare excluded); ``jobs`` maps labels to their spec jobs (the unplayed chunks
    and the spare at least). The lane must be open with every booked job a successful, reconciled chunk of the
    schedule and the spare unplayed; the HALT, and the only halt logged since the lane's admission (with no clear or
    amendment since), must be the exhaustion stop of the first unplayed chunk. The new reservation is the lane's
    reconciled spend plus the bounds of the unplayed chunks and of the spare (the one-replacement rule), rounded up
    to 1e-6 core-h."""
    record = snap["lanes"].get(lane)
    if record is None or record["status"] != "open":
        raise StepsError(f"lane {lane} is not an open lane of the ledger")
    booked = {jid: job for jid, job in snap["jobs"].items() if job["lane"] == lane}
    chunks = {cb.job_id(lane, label): label for label in schedule}
    odd = sorted(jid for jid, job in booked.items() if jid not in chunks or job["status"] != cb.RECONCILED
                 or job["end_status"] != "success")
    if odd:
        raise StepsError(f"lane {lane} has jobs that are not successful, reconciled chunks of its schedule: {odd}")
    missing = [label for jid, label in chunks.items() if jid not in booked]
    if not missing:
        raise StepsError(f"lane {lane} has no unplayed chunk")
    expected = exhaustion_reason(lane, missing[0], jobs[missing[0]])
    log = snap["log"]
    admitted = max(i for i, e in enumerate(log) if e.get("event") == "admit_lane" and e.get("lane") == lane)
    since = log[admitted + 1:]
    halts = _halts_since(log, admitted + 1)
    other = sorted({e["event"] for e in since if e.get("event") in ("clear_halt", AMEND_EVENT)})
    if halt != expected or halts != [expected] or other:
        raise StepsError(f"the hold of lane {lane} is not its reservation exhaustion alone: HALT {halt!r}, halts "
                         f"since its admission {halts}, {other or 'no'} clear or amendment since, expected "
                         f"{expected!r}")
    reconciled = cb._cpu_total(job["charge_cpu_s"] for job in booked.values())
    need = reconciled + cb._cpu_total(cb.job_bound(jobs[label]["cpus"], jobs[label]["timeout"])
                                      for label in [*missing, *([spare] if spare else [])])
    to = ceil_core_h(need / cb.CORE_H_CPU_S)
    while to * cb.CORE_H_CPU_S < need:
        to = ceil_core_h(to + 1e-6)
    return {"lane": lane, "missing": missing, "from_core_h": record["reservation_core_h"], "to_core_h": to,
            "reconciled_cpu_s": reconciled, "halt": expected}


def lane_extension(plan: Plan, lane: str, spec: dict) -> dict:
    """``_extension`` for a held rollout lane step's spec, read from the ledger and HALT now (``rule``)."""
    spare = spec.get("spare")
    with cb.Ledger.open(plan.state_dir / cb.LEDGER_NAME, cap_core_h=plan.base_cap) as ledger:
        snap = ledger.snapshot()
        halt = _halt_reason(plan.state_dir / cb.HALT_NAME)
    return _extension(snap, halt, lane, [job["label"] for job in spec["jobs"] if job["label"] != spare],
                      {job["label"]: job for job in spec["jobs"]}, spare)


def _extend_open(plan: Plan, item: Step, path: Path) -> tuple[int, dict]:
    """The extension's ``open`` phase, under the ledger lock, safe to run again: amend the lane's reservation once to
    the ruling's ``to_core_h`` (only on the ledger the ruling was granted on, and only within the cap: a refusal is
    exit 4), then clear the HALT with the ruling's reason (finishing a clear interrupted after its log write)."""
    reopen, spec = item.reopen, item.spec
    lane, reason = reopen["lane"], reopen["reason"]
    halt_path = plan.state_dir / cb.HALT_NAME
    done = []
    with cb.Ledger.open(path, cap_core_h=plan.base_cap) as ledger:
        snap = ledger.snapshot()
        log = snap["log"]
        amends = [i for i, e in enumerate(log) if e.get("event") == AMEND_EVENT and e.get("lane") == lane]
        if not amends:
            try:
                found = _extension(snap, _halt_reason(halt_path), lane, reopen["schedule"],
                                   {job["label"]: job for job in spec["jobs"]}, spec.get("spare"))
            except StepsError as error:
                raise ReopenStop(f"{error}; the ruling was granted on another ledger") from None
            granted = {"lane": lane, **{key: reopen[key] for key in EXTENSION_KEYS if key != "lane"}}
            if found != granted:
                raise ReopenStop(f"the ledger now gives the extension {found}, not the ruling's {granted}")
            old, new = reopen["from_core_h"], reopen["to_core_h"]
            committed = (ledger.committed_cpu_s() - max(old * cb.CORE_H_CPU_S, found["reconciled_cpu_s"])
                         + new * cb.CORE_H_CPU_S)
            if committed > ledger.cap_core_h * cb.CORE_H_CPU_S:
                raise cb._refuse("global_cap", f"lane {lane} at {new} core-h would commit "
                                               f"{committed / cb.CORE_H_CPU_S:.4f} core-h against a "
                                               f"{ledger.cap_core_h} core-h cap")

            def mutate(state, _at):
                state["lanes"][lane]["reservation_core_h"] = new
                return {"event": AMEND_EVENT, "lane": lane, "from_core_h": old, "to_core_h": new, "reason": reason}

            ledger._apply(mutate)
            done.append(f"amended {lane} from {old} to {new} core-h")
            log = ledger.snapshot()["log"]
            amends = [len(log) - 1]
        at = amends[-1]
        event, record = log[at], ledger.snapshot()["lanes"][lane]
        if len(amends) != 1 or (event.get("from_core_h"), event.get("to_core_h"), event.get("reason")) != (
                reopen["from_core_h"], reopen["to_core_h"], reason) or record["reservation_core_h"] != \
                reopen["to_core_h"] or record["status"] not in ("open", "closed"):
            raise ReopenStop(f"lane {lane}'s amendments {[log[i] for i in amends]} or its record {record} are not "
                             "this ruling's")
        cleared = next((i for i, e in enumerate(log) if i > at and e.get("event") == "clear_halt"
                        and e.get("reason") == reason), None)
        # Fix round 1: rerun after the extension closed the lane (an interruption before ``record``): the same
        # amendment and this ruling's completed clear are done; nothing changes, and a HALT in force still refuses.
        closed = record["status"] == "closed"
        if closed and cleared is None:
            raise ReopenStop(f"lane {lane} was closed before this ruling's clear")
        if cleared is None:
            if _halt_reason(halt_path) != reopen["halt"] or _halts_since(log, at + 1):
                raise ReopenStop(f"the HALT is not lane {lane}'s exhaustion alone (HALT {_halt_reason(halt_path)!r}, "
                                 f"halts since the amendment {_halts_since(log, at + 1)}); it stays in force")
            ledger.clear_halt(reason)
            done.append("cleared the HALT")
        elif halt_path.exists():
            later = _halts_since(log, cleared + 1)
            if not later and halt_path.read_text() == log[cleared].get("halt_text") and not closed:
                halt_path.unlink()  # the clear was logged; the process stopped before HALT was removed
                cb._fsync_directory(plan.state_dir)
                done.append("completed the interrupted clear")
            elif not later or closed or any(not text.startswith(f"lane {lane}") for text in later):
                raise ReopenStop(f"a HALT is in force that this ruling's clear did not leave and that is not lane "
                                 f"{lane}'s own: {later or halt_path.read_text()}; it stays in force")
    nothing = "nothing: already extended, cleared and closed" if closed else "nothing: already extended"
    return EXIT_OK, {"phase": "open", "lane": lane, "done": done or [nothing]}


def _reopen_open(plan: Plan, reopen: dict, path: Path) -> tuple[int, dict]:
    held, lane, reason = reopen["held_lane"], reopen["lane"], reopen["reason"]
    done = []
    io = _TEST_IO if _TEST_IO is not None else cb.HostIO()
    with cb.Ledger.open(path, cap_core_h=plan.base_cap) as ledger:
        lanes = ledger.snapshot()["lanes"]
        if held not in lanes:
            raise ReopenStop(f"the held lane {held} was never admitted")
        if lanes[held]["status"] == "open":
            ledger.close_lane(held)  # refused (exit 4) while a job of it is not reconciled
            done.append(f"closed {held}")
        log = ledger.snapshot()["log"]
        closed_at = max(i for i, e in enumerate(log) if e.get("event") == "close_lane" and e.get("lane") == held)
        cleared_at = next((i for i, e in enumerate(log) if i > closed_at and e.get("event") == "clear_halt"
                           and e.get("reason") == reason), None)
        halted = (plan.state_dir / cb.HALT_NAME).exists()
        if cleared_at is None:
            last_clear = max((i for i, e in enumerate(log) if e.get("event") == "clear_halt"), default=-1)
            halts = _halts_since(log, last_clear + 1)
            if not halted or not halts or any(not text.startswith(f"lane {held}: job ") for text in halts):
                raise ReopenStop(f"the HALT is not the held lane {held}'s job failure alone (HALT present: {halted}; "
                                 f"halts since the last clear: {halts}); an unrelated HALT stays in force")
            ledger.clear_halt(reason)
            done.append("cleared the HALT")
        elif halted:
            halt_path = plan.state_dir / cb.HALT_NAME
            later = _halts_since(log, cleared_at + 1)
            if not later and halt_path.read_text() == log[cleared_at].get("halt_text"):
                # This ruling's clear was logged, but the process stopped before HALT was removed (Ledger.clear_halt
                # logs first): the active HALT is the one it cleared, with no HALT since. Finish the clear.
                halt_path.unlink()
                cb._fsync_directory(plan.state_dir)
                done.append("completed the interrupted clear")
            elif not later or any(not text.startswith(f"lane {lane}: ") for text in later):
                raise ReopenStop(f"a HALT is in force that this ruling's clear did not leave and that is not lane "
                                 f"{lane}'s own: {later or halt_path.read_text()}; it stays in force")
        record = ledger.snapshot()["lanes"].get(lane)
        if record is None:
            cb.Supervisor(plan.state_dir, cap_core_h=plan.base_cap, io=io)._settle_ended(ledger)
            ledger.admit_lane(lane, reopen["reservation_core_h"])
            done.append(f"admitted {lane}")
        elif record["reservation_core_h"] != reopen["reservation_core_h"]:
            raise ReopenStop(f"lane {lane} was admitted at {record['reservation_core_h']} core-h, not "
                             f"{reopen['reservation_core_h']}")
    return EXIT_OK, {"phase": "open", "lane": lane, "done": done or ["nothing: already open"]}


def lane_receipt_path(plan: Plan, step_id: str) -> Path:
    """The durable receipt of a reopened attempt's gated lane run, keyed by step (the attempt is in the ID)."""
    return plan.state_dir / "state" / "reopen" / f"{step_id}.lane.json"


def _run_gated(command: list[str], lock_fd: int | None = None) -> tuple[int, str]:
    """The gated ``cpu_budget.py lane``: its stdout captured (one JSON document), its stderr passed through. The
    attempt's lane lock descriptor ``lock_fd`` is inherited by the child (fix round 4): the ``flock`` belongs to the
    open file description, so the child holds the attempt's lock for its whole life, even if this wrapper dies."""
    if _TEST_RUN_GATED is not None:
        return _TEST_RUN_GATED(command)
    done = subprocess.run(command, stdout=subprocess.PIPE, text=True,
                          pass_fds=() if lock_fd is None else (lock_fd,))
    return done.returncode, done.stdout


def lane_lock_path(plan: Plan, step_id: str) -> Path:
    """The reopened attempt's lane ownership lock (fix round 3), beside its receipt."""
    return plan.state_dir / "state" / "reopen" / f"{step_id}.lane.lock"


@contextlib.contextmanager
def _lane_owner(plan: Plan, step_id: str):
    """Own the attempt's lane phase: an exclusive non-blocking ``flock`` held across the receipt check, the gated
    child and the receipt's publication. Yields the descriptor, which the gated child inherits (fix round 4), so the
    lock is held while this wrapper or that child lives. A caller that cannot take it is busy: exit 2, and it writes
    nothing."""
    path = lane_lock_path(plan, step_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StepsError(f"busy: another lane phase of {step_id}, or its gated child, holds {path}; it writes "
                             "the receipt") from None
        yield fd
    finally:
        os.close(fd)


RECEIPT_FIELDS = frozenset({"step", "lane", "argv", "child_exit", "exit", "result", "invalid"})
# The gated supervisor's documented lane exits (cpu_budget.py ``EXIT_*``; G_RUN's ``lane`` CLI returns only these).
SUPERVISOR_LANE_EXITS = frozenset({cb.EXIT_OK, cb.EXIT_JOB_FAILED, cb.EXIT_USAGE, cb.EXIT_LANE_EXHAUSTED,
                                   cb.EXIT_REFUSED, cb.EXIT_HALTED, cb.EXIT_LIMIT_TRIP})
# The fields of the supervisor's ``run_lane`` result (``{lane, exit, stop, jobs}``, plus ``halted`` once it ran).
LANE_RESULT_FIELDS = frozenset({"lane", "exit", "stop", "jobs"})
# Exits the gated ``lane`` CLI can return without printing a lane result, and then with empty stdout (fix round 5):
# its argument and spec errors (usage) and a budget refusal raised outside ``run_lane``.
EXITS_WITHOUT_RESULT = frozenset({cb.EXIT_USAGE, cb.EXIT_REFUSED})
# The receipt's ``result`` for a child stdout that is not one JSON document: the raw text. Empty stdout is
# ``{"unparsed_stdout": ""}`` and nothing else is (a child printing that very object is kept as raw text).
NO_REPORT = {"unparsed_stdout": ""}


def _lane_result_problem(item: Step, child_exit, result) -> str | None:
    """``None`` when the child's exit is a documented supervisor lane exit consistent with its own nested lane
    result; otherwise why not (fix round 4). Exit 1, the only exit a ruling can lift, needs the supervisor's own
    report of a single job failure: its lane, exit 1, HALT present, the spec's full job set listed, exactly one job
    ``failed``, every other job ``success`` or ``not_started``, and ``stop`` naming that job's failure. Exit 0 needs
    every job ``success`` and no stop. Exits 2 and 4 may come without a result (the CLI's usage error or refusal);
    every other exit needs one, and any result present must carry the same exit and lane."""
    lane = item.reopen["lane"]
    if type(child_exit) is not int or child_exit not in SUPERVISOR_LANE_EXITS:
        return f"exit {child_exit!r} is not one of the gated supervisor's lane exits {sorted(SUPERVISOR_LANE_EXITS)}"
    if isinstance(result, dict) and set(result) == {"unparsed_stdout"}:
        if child_exit in EXITS_WITHOUT_RESULT and result == NO_REPORT:
            return None  # a reportless usage error or refusal: only with empty stdout (fix round 5)
        stdout = str(result["unparsed_stdout"])[:200]
        return f"exit {child_exit} without the supervisor's lane result (stdout {stdout!r})"
    if not isinstance(result, dict) or not LANE_RESULT_FIELDS <= set(result):
        return f"exit {child_exit} with a result that is not the supervisor's lane result ({str(result)[:200]})"
    if type(result["exit"]) is not int or result["exit"] != child_exit:
        return f"exit {child_exit}, but the supervisor's result says exit {result['exit']!r}"
    if result["lane"] != lane:
        return f"the supervisor's result is for lane {result['lane']!r}, not {lane!r}"
    jobs = result["jobs"]
    if not isinstance(jobs, list) or any(not isinstance(job, dict) or not isinstance(job.get("job_id"), str)
                                         or not isinstance(job.get("outcome"), str) for job in jobs):
        return "the supervisor's result has malformed jobs"
    outcomes = {job["job_id"]: job["outcome"] for job in jobs}
    if len(outcomes) != len(jobs):
        return "the supervisor's result lists a job twice"
    if child_exit not in (cb.EXIT_OK, cb.EXIT_JOB_FAILED):
        return None
    spare = item.spec.get("spare")
    expected = {cb.job_id(lane, job["label"]) for job in item.spec["jobs"] if job["label"] != spare}
    replaced = {}
    if child_exit == cb.EXIT_OK and spare is not None and set(outcomes) == expected | {cb.job_id(lane, spare)}:
        # A rollout lane's one replacement (Task 15a): exactly one chunk failed, and the spare played in its place.
        replaced = {jid: o for jid, o in outcomes.items() if o == "failed"}
        if len(replaced) != 1 or next(iter(replaced)) not in expected:
            return f"exit 0, but the supervisor's result has failures {sorted(replaced)} with the spare played"
        expected = expected | {cb.job_id(lane, spare)}
    if set(outcomes) != expected:
        return f"the supervisor's result lists {len(outcomes)} jobs, not the spec's {len(expected)}"
    if child_exit == cb.EXIT_OK:
        unsuccessful = sorted((jid, o) for jid, o in outcomes.items() if o != "success" and jid not in replaced)
        if unsuccessful or result["stop"] is not None:
            return f"exit 0, but the supervisor's result has {unsuccessful} and stop {result['stop']!r}"
        if result.get("halted") is not False:  # the HALT is sampled after the exit is chosen (fix round 5)
            return f"exit 0, but the supervisor's result reports halted {result.get('halted', 'missing')!r}"
        return None
    failed = sorted(jid for jid, outcome in outcomes.items() if outcome == "failed")
    others = sorted((jid, o) for jid, o in outcomes.items() if o not in ("failed", "success", "not_started"))
    if len(failed) != 1 or others:
        return f"exit 1, but the supervisor's result is not a single job failure (failed {failed}, other {others})"
    if result["stop"] != f"lane {lane}: job {failed[0]} failed (failed)":
        return f"exit 1, but the supervisor's stop {result['stop']!r} is not job {failed[0]}'s failure"
    if result.get("halted") is not True:
        return "exit 1, but the supervisor's result does not report its HALT"
    return None


def _read_receipt(receipt: Path, item: Step, lane: str, command: list[str]) -> dict:
    """The attempt's receipt, strictly: a JSON object of exactly the fields written, for this step, lane and argv,
    with int exits; ``exit`` is the child's exit when it is consistent with its result (``invalid`` null), and 2 with
    the reason in ``invalid`` otherwise, rechecked here. Anything else is a named input error (exit 2), never an
    uncaught exception, and never a rulable exit 1."""
    def invalid(why: str) -> StepsError:
        return StepsError(f"invalid lane receipt {receipt}: {why}; hold for the controller")
    try:
        recorded = json.loads(receipt.read_text())
    except (OSError, ValueError) as error:
        raise invalid(f"unreadable ({error})") from None
    if not isinstance(recorded, dict):
        raise invalid(f"not a JSON object but {type(recorded).__name__}")
    if set(recorded) != RECEIPT_FIELDS:
        raise invalid(f"fields {sorted(recorded)}, not {sorted(RECEIPT_FIELDS)}")
    if recorded["step"] != item.id or recorded["lane"] != lane:
        raise invalid(f"step {recorded['step']!r} lane {recorded['lane']!r}, not {item.id!r} {lane!r}")
    if recorded["argv"] != command:
        raise invalid(f"argv {recorded['argv']!r}, not this phase's {command!r}")
    for key in ("child_exit", "exit"):
        if type(recorded[key]) is not int:
            raise invalid(f"{key} {recorded[key]!r} is not an int")
    problem = _lane_result_problem(item, recorded["child_exit"], recorded["result"])
    if problem is None:
        if recorded["exit"] != recorded["child_exit"] or recorded["invalid"] is not None:
            raise invalid(f"exit {recorded['exit']} and invalid {recorded['invalid']!r} for a consistent child exit "
                          f"{recorded['child_exit']}")
    elif recorded["exit"] != EXIT_ERROR or not isinstance(recorded["invalid"], str) or not recorded["invalid"]:
        raise invalid(f"exit {recorded['exit']} for an invalid child result ({problem})")
    return recorded


def _publish_receipt(receipt: Path, item: Step, lane: str, command: list[str], child_exit: int,
                     stdout: str) -> dict:
    """Write the attempt's receipt once (exclusive create, fsynced). The child's result is checked first, exactly as
    a later read checks it: an exit or result that is not a consistent supervisor lane report (an unsupported exit,
    exit 1 with empty, unparsable or contradictory stdout) is published normalized to exit 2 with the reason in
    ``invalid``, so neither this run nor any rerun can surface it as the rulable exit 1."""
    try:
        result = json.loads(stdout)
    except ValueError:
        result = {"unparsed_stdout": stdout}
    if isinstance(result, dict) and set(result) == {"unparsed_stdout"}:
        result = {"unparsed_stdout": stdout}  # the raw text: only empty stdout is NO_REPORT
    problem = _lane_result_problem(item, child_exit, result)
    recorded = {"step": item.id, "lane": lane, "argv": command, "child_exit": child_exit,
                "exit": child_exit if problem is None else EXIT_ERROR, "result": result, "invalid": problem}
    cb._write_exclusive(receipt, json.dumps(recorded, indent=1, sort_keys=True) + "\n")
    return recorded


def _reopen_lane(plan: Plan, item: Step, path: Path) -> tuple[int, dict]:
    """Run the gated lane once and keep its exit and JSON result in a durable receipt (fix round 2); a rerun returns
    the receipt. The attempt's lane lock covers the receipt check, the child and the receipt's publication (fix
    round 3); the gated child inherits it (fix round 4), so a second invocation is busy while any child of the
    attempt lives, even after its wrapper died. Both the published and the reread receipt are checked against the
    supervisor's own lane result (fix round 4): exit 1 surfaces only for its report of a single job failure, and an
    inconsistent child exit is published as exit 2. Without a receipt but with the lane's jobs booked (the
    process stopped before writing it), the only disposition returned is a proven all-success: 0 when the lane's
    full job set succeeded, no HALT was logged after the lane started and none is present. Every other state (a
    failure, a refused or not-launched job, a supervision HALT, live jobs, a partial run) is an input error, exit 2:
    an unrulable hold. A failure is rulable only through a receipt that records exit 1."""
    lane, command = item.reopen["lane"], item.reopen["applies"]["lane"][0]
    receipt = lane_receipt_path(plan, item.id)
    out = {"phase": "lane", "lane": lane, "ran": command, "receipt": str(receipt)}
    with _lane_owner(plan, item.id) as lock_fd:
        if receipt.exists():
            recorded = _read_receipt(receipt, item, lane, command)
            return _receipt_out(out, recorded, from_receipt=True)
        with cb.Ledger.open(path, cap_core_h=plan.base_cap) as ledger:
            snap = ledger.snapshot()
        booked = {jid: job for jid, job in snap["jobs"].items() if job["lane"] == lane and _attempts(item, jid)}
        if not booked:
            if (plan.state_dir / cb.HALT_NAME).exists():
                raise ReopenStop("a HALT is in force: run the open phase first")
            child_exit, stdout = _run_gated(command, lock_fd)
            recorded = _publish_receipt(receipt, item, lane, command, child_exit, stdout)
            return _receipt_out(out, recorded, from_receipt=False)
        why = _lane_all_success(plan, item, snap, booked)
        if why is not None:
            raise StepsError(f"lane {lane} ran without a receipt, and the ledger does not prove an all-success "
                             f"completion: {why}; hold for the controller (run cpu_budget.py recover if a job is "
                             "live)")
        return EXIT_OK, {**out, "from_receipt": False, "exit": EXIT_OK,
                         "derived": "the lane's full job set succeeded, and no HALT was logged after it started"}


def _receipt_out(out: dict, recorded: dict, *, from_receipt: bool) -> tuple[int, dict]:
    if recorded["invalid"] is not None:
        print(f"error: the gated lane exited {recorded['child_exit']} without a consistent supervisor report "
              f"({recorded['invalid']}): exit 2, hold for the controller", file=sys.stderr)
    return recorded["exit"], {**out, "from_receipt": from_receipt, "exit": recorded["exit"],
                              "child_exit": recorded["child_exit"], "invalid": recorded["invalid"],
                              "result": recorded["result"]}


def _attempts(item: Step, jid: str) -> bool:
    """Whether a job of the attempt's lane belongs to this attempt: every job of a fresh lane (Task 13a); in an
    extended lane (Task 15a), only the jobs of its spec (the unplayed chunks and the spare), not the ones played
    before the exhaustion."""
    return item.reopen.get("kind") != "extend" or jid in {cb.job_id(item.reopen["lane"], job["label"])
                                                           for job in item.spec["jobs"]}


def _lane_all_success(plan: Plan, item: Step, snap: dict, booked: dict) -> str | None:
    """``None`` when the ledger proves the attempt's lane jobs completed with every job successful (the spare
    unplayed); otherwise why not."""
    lane = item.reopen["lane"]
    live = sorted(jid for jid, job in booked.items() if job["status"] != cb.RECONCILED)
    if live:
        return f"jobs {live} are not reconciled"
    log = snap["log"]
    started = min(i for i, e in enumerate(log) if e.get("event") == "start_job" and e.get("lane") == lane
                  and _attempts(item, e.get("job_id")))
    halts = _halts_since(log, started)
    halted = (plan.state_dir / cb.HALT_NAME).exists()
    ended = {e["job_id"]: e["status"] for e in log if e.get("event") == "end_job" and e.get("lane") == lane
             and _attempts(item, e["job_id"])}
    expected = {cb.job_id(lane, job["label"]) for job in item.spec["jobs"] if job["label"] != item.spec.get("spare")}
    if set(booked) != expected or set(ended) != expected:
        return f"{len(ended)} of {len(expected)} jobs ended ({len(booked)} booked)"
    failed = sorted((jid, status) for jid, status in ended.items() if status != "success")
    if failed:
        return f"jobs did not succeed: {failed}"
    if halts or halted:
        return f"HALTs {halts} since the lane started (HALT present: {halted})"
    return None


def cmd_status() -> dict:
    plan, history, driver = _driver()
    return {"g_run": history["g_run"], "events": driver.events, "arms": driver.ctx.arms, "log": driver.ctx.log,
            "pending": describe(driver.item, plan, driver.ctx)}


# -- C7: the search identity file ----------------------------------------------------------------------------------

def write_search_identity(lane: str = "base-search") -> dict:
    """``$FR/search-identity.json`` from the six ``search_*`` provenance values of every chunk of ``lane`` (each read
    once against its record's digest): all equal, ``search_config_sha256 == SCFG``. Written once; an existing file
    must hold the same identity."""
    plan = _plan_from_state()
    facts = HostFacts(plan)
    records = facts.records(lane)
    if not records:
        raise StepsError(f"lane {lane} has no job records")
    identities = []
    for rec in records:
        if (rec.get("end") or {}).get("status") != "success":
            raise StepsError(f"job {rec['job_id']} did not succeed")
        provenance = _chunk_summary(rec).get("provenance")
        if not isinstance(provenance, dict):
            raise StepsError(f"job {rec['job_id']}: its chunk summary has no provenance object")
        try:
            identities.append(rb.chunk_search_identity(provenance))
        except ValueError as error:
            raise StepsError(f"job {rec['job_id']}: {error}") from None
    first = identities[0]
    if first is None or any(identity != first for identity in identities):
        raise IdentityStop(f"lane {lane}'s chunks do not record one search identity")
    if first["search_config_sha256"] != SCFG:
        raise IdentityStop(f"lane {lane} played search config {first['search_config_sha256']}, not SCFG {SCFG}")
    data = rb.canonical_json(first) + b"\n"
    rb.parse_search_identity(data, "the search identity")
    path = plan.identity_file
    if path.exists():
        existing = rb.parse_search_identity(path.read_bytes(), str(path))
        if existing != first:
            raise StepsError(f"{path} exists with another search identity")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        temporary.write_bytes(data)
        try:
            os.link(temporary, path)
        finally:
            temporary.unlink()
    return {"search_identity": str(path), "digest": rb.search_identity_digest(first), "chunks": len(records)}


class IdentityStop(StepsError):
    """The baseline's search provenance is not the frozen teacher: a STOP (exit 6)."""


# -- C12: the P11 determinism replay -------------------------------------------------------------------------------

class ReplayError(StepsError):
    """A missing or extra (index, seed) pair, or unreadable evidence: an input error (exit 2)."""


def rebaseline_dirs(plan: Plan, arm: str) -> list[Path]:
    """The gym-1.2.9 re-baseline arm (``s1`` or ``s1-search``, played at ``REBASELINE_REVISION``): 32 chunks of 8
    runs."""
    return [plan.a / f"full-run/gym-1.2.9/{arm}/chunk-{i}/run" for i in range(PANEL_RUNS[SELECTION_PANEL] // 8)]


REBASELINE_ROLES = {"s1": False, "s1-search": True}  # each archived arm's search role


def check_rebaseline(label: str, loaded: dict) -> dict:
    """The provenance that makes an archived re-baseline arm the one P11 compares (fix round 1 I4), from every chunk
    summary ``completeness.load_arm`` read: played at ``REBASELINE_REVISION`` on a clean tree, on the pinned Gym (a
    clean build) in its epoch, on ``selection-256`` (its seed), with the S1 student (``S1CK``) and the imported policy
    (``PSHA``) at argmax, and in the arm's search role: ``s1`` records no ``search_*`` key; ``s1-search`` one search
    identity, the frozen teacher (``SCFG``), in every chunk. Returns the identity the replay receipt records."""
    search = REBASELINE_ROLES[label]
    found = set()
    identity = None
    for directory, summary in loaded["summaries"]:
        where = f"the re-baseline arm {label}, chunk {directory}"
        p = summary["provenance"]
        learner, build = p.get("learner") or {}, p.get("gym_build") or {}
        stage2, checkpoint = p.get("stage2") or {}, p.get("checkpoint") or {}
        noncombat, panel = p.get("noncombat_player") or {}, p.get("panel") or {}
        checks = (
            (learner.get("revision") == REBASELINE_REVISION and learner.get("dirty") is False,
             f"learner {learner.get('revision')!r} (dirty {learner.get('dirty')!r}), not a clean "
             f"{REBASELINE_REVISION}"),
            (p.get("gym_revision") == PINNED_CONTRACT.source_revision and build.get("dirty") is False,
             f"Gym {p.get('gym_revision')!r} (build dirty {build.get('dirty')!r}), not a clean "
             f"{PINNED_CONTRACT.source_revision}"),
            (p.get("rules_epoch") == EPOCH, f"rules epoch {p.get('rules_epoch')!r}, not {EPOCH}"),
            (panel.get("name") == SELECTION_PANEL and p.get("seed") == SELECTION_SEED,
             f"panel {panel.get('name')!r} with seed {p.get('seed')!r}, not {SELECTION_PANEL} ({SELECTION_SEED})"),
            (stage2.get("policy_summary_sha256") == PSHA, f"policy {stage2.get('policy_summary_sha256')!r}, not PSHA"),
            (noncombat.get("kind") == "stage2" and noncombat.get("sample") is False and stage2.get("sample") is False,
             "a non-argmax or non-stage-2 non-combat player"),
            (p.get("combat_player") == "student" and checkpoint.get("sha256") == S1CK,
             f"combat {p.get('combat_player')!r} with checkpoint {checkpoint.get('sha256')!r}, not the S1 student"),
        )
        for ok, why in checks:
            if not ok:
                raise ReplayError(f"{where} records {why}")
        try:
            chunk_identity = rb.chunk_search_identity(p)
        except ValueError as error:
            raise ReplayError(f"{where}: {error}") from None
        if not search and chunk_identity is not None:
            raise ReplayError(f"{where} records a search player ({chunk_identity.get('search_player')!r}); {label} "
                              "is the arm without search")
        if search and (chunk_identity is None or chunk_identity["search_config_sha256"] != SCFG):
            raise ReplayError(f"{where} does not record the frozen search teacher (SCFG {SCFG}); {label} is the arm "
                              "with search")
        found.add(rb.canonical_json(chunk_identity) if chunk_identity is not None else None)
        identity = chunk_identity
    if len(found) != 1:
        raise ReplayError(f"the re-baseline arm {label}'s chunks record {len(found)} search identities, not one")
    return {"learner_revision": REBASELINE_REVISION, "gym_revision": PINNED_CONTRACT.source_revision,
            "rules_epoch": EPOCH, "panel": SELECTION_PANEL, "policy_sha256": PSHA, "checkpoint_sha256": S1CK,
            "search_identity": identity,
            "search_identity_digest": None if identity is None else rb.search_identity_digest(identity),
            "chunks": len(loaded["summaries"])}


def load_rebaseline(plan: Plan, label: str) -> tuple[dict, dict]:
    """An archived re-baseline arm: its rows (seeded ``load_arm``: ownership, coverage and seeds) and its checked
    identity (``check_rebaseline``)."""
    try:
        loaded = completeness.load_arm(label, rebaseline_dirs(plan, label), seeds=True)
    except (completeness.DeterminismError, OSError, ValueError) as error:
        raise ReplayError(f"the re-baseline arm {label}: {error}") from None
    return loaded, check_rebaseline(label, loaded)


def replay_join(label: str, new_runs, old_runs) -> dict:
    """Join two arms' run rows on the complete set of (index, seed) pairs and compare ``REPLAY_FIELDS``. A pair present
    in one arm only is a ``ReplayError``."""
    def keyed(runs, side):
        out = {}
        for row in runs:
            key = (row.get("index"), row.get("seed"))
            if key in out:
                raise ReplayError(f"{label} {side}: (index, seed) {key} appears twice")
            out[key] = row
        return out

    new, old = keyed(new_runs, "G_RUN arm"), keyed(old_runs, "re-baseline arm")
    missing, extra = sorted(set(old) - set(new)), sorted(set(new) - set(old))
    if missing or extra:
        raise ReplayError(f"{label}: the (index, seed) sets differ: {len(missing)} missing from the G_RUN arm "
                          f"{missing[:3]}, {len(extra)} extra {extra[:3]}")
    differences = []
    for key in sorted(new):
        fields = [name for name in REPLAY_FIELDS if new[key].get(name) != old[key].get(name)]
        if fields:
            differences.append({"index": key[0], "seed": key[1], "fields": fields,
                                "g_run": {name: new[key].get(name) for name in fields},
                                "rebaseline": {name: old[key].get(name) for name in fields}})
    return {"pairs": len(new), "differences": differences}


def replay(r0_new, r0_old, base_new, base_old) -> tuple[int, dict]:
    """P11: an ``r0-sel`` difference is a STOP (exit 6); ``base-search`` differences are reported only (exit 0)."""
    r0 = replay_join("r0-sel", r0_new, r0_old)
    base = replay_join("base-search", base_new, base_old)
    status = "STOP" if r0["differences"] else "PASS"
    report = {"schema": REPLAY_SCHEMA, "status": status, "fields": list(REPLAY_FIELDS), "r0-sel": r0,
              "base-search": {**base, "reported_only": True}}
    return (EXIT_STOP if r0["differences"] else EXIT_OK), report


def run_replay(r0_seq: int, base_seq: int, out: Path | None) -> tuple[int, dict]:
    history = load_history(nr.state_directory())
    return replay_report(_plan_from_state(history), r0_seq, base_seq, out)


def _admitted_identity(arm) -> dict:
    identity = arm.search_identity
    return {"seq": arm.seq, "revision": arm.revision, "panel": arm.panel, "policy_sha256": arm.policy_sha256,
            "search_identity": identity,
            "search_identity_digest": None if identity is None else rb.search_identity_digest(identity),
            "jobs": len(arm.jobs)}


def replay_report(plan: Plan, r0_seq: int, base_seq: int, out: Path | None) -> tuple[int, dict]:
    """P11 (C12): the admitted ``r0-sel`` and ``base-search`` arms, each played at the history's ``G_RUN``, joined to
    the archived re-baseline arms ``s1`` and ``s1-search`` (``load_rebaseline``). The receipt records both sides'
    revisions and input identities."""
    try:
        r0 = nr.load_admitted_arm(r0_seq, panel=SELECTION_PANEL, policy_sha=PSHA)
        base = nr.load_admitted_arm(base_seq, panel=SELECTION_PANEL, policy_sha=PSHA)
    except nr.AdmissionRefused as error:
        raise ReplayError(str(error)) from None
    if r0.search_identity is not None or base.search_identity is None:
        raise ReplayError("--r0-sel-arm must be the arm without search and --base-search-arm the arm with search")
    if base.search_identity["search_config_sha256"] != SCFG:
        raise ReplayError(f"--base-search-arm plays search config {base.search_identity['search_config_sha256']}, "
                          f"not SCFG {SCFG}")
    for name, arm in (("r0-sel", r0), ("base-search", base)):
        if arm.revision != plan.g_run:
            raise ReplayError(f"the {name} arm (registry seq {arm.seq}) was played at learner {arm.revision}, not "
                              f"the recorded G_RUN {plan.g_run}")
    old_r0, old_r0_identity = load_rebaseline(plan, "s1")
    old_base, old_base_identity = load_rebaseline(plan, "s1-search")
    code, report = replay(r0.runs, old_r0["runs"], base.runs, old_base["runs"])
    report["arms"] = {"r0-sel": r0_seq, "base-search": base_seq}
    report["inputs"] = {
        "g_run": {"revision": plan.g_run, "r0-sel": _admitted_identity(r0), "base-search": _admitted_identity(base)},
        "rebaseline": {"s1": old_r0_identity, "s1-search": old_base_identity},
        "search_identity_equal": old_base_identity["search_identity"] == base.search_identity,
    }
    path = out if out is not None else plan.gates / "replay-p11.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        handle.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    report["report"] = str(path)
    return code, report


# -- #4c: the optional final-base admission --------------------------------------------------------------------------

def admit_final_base(reservation: float) -> tuple[int, dict]:
    """Admit lane ``final-base`` as ``cpu_budget.py admit-lane`` does (under the ledger lock, a crash-left trip
    published first), keeping the refusal's codes (fix round 1 I2): exit 0 admitted; ``EXIT_NO_ROOM`` refused for
    reservation room alone (``global_cap`` and no other code: a one-arm final, #4c); ``EXIT_STOP`` any other refusal
    (HALT, cap_reached, an out-of-range total, a pending end, ...), which is never read as room."""
    plan = _plan_from_state()
    io = _TEST_IO if _TEST_IO is not None else cb.HostIO()
    try:
        with cb.Ledger.open(plan.state_dir / cb.LEDGER_NAME, cap_core_h=plan.base_cap) as ledger:
            cb.Supervisor(plan.state_dir, cap_core_h=plan.base_cap, io=io)._settle_ended(ledger)
            ledger.admit_lane(FINAL_BASE_LANE, reservation)
    except cb.BudgetRefused as refusal:
        room = refusal.codes == ["global_cap"]
        return (EXIT_NO_ROOM if room else EXIT_STOP), {
            "lane": FINAL_BASE_LANE, "admitted": False, "codes": list(refusal.codes), "room_only": room,
            "refusal": str(refusal)}
    return EXIT_OK, {"lane": FINAL_BASE_LANE, "admitted": True, "reservation_core_h": reservation}


# -- CLI -------------------------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_search_steps.py", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="start M1's history at G_RUN (once)")
    init.add_argument("--g-run", required=True)
    sub.add_parser("next", help="print the pending step (deciding and recording any pending decision)")
    record = sub.add_parser("record", help="record the pending step's outcome")
    record.add_argument("--step", required=True)
    record.add_argument("--exit", type=int, required=True, dest="exit_code")
    record.add_argument("--command", type=int, dest="command_index",
                        help="the index of the command that exited nonzero (default: the last)")
    rule = sub.add_parser("rule", help="record a user ruling that reopens a held evaluation lane step whose job "
                          "failed or timed out (exit 1) as its next attempt in a fresh lane")
    rule.add_argument("--step", required=True, help="the held step's ID")
    rule.add_argument("--reason", required=True, help="the ruling (also the clear-halt reason)")
    reopen = sub.add_parser("reopen", help="one phase of the pending reopened attempt (open, lane, close); safe to "
                            "run again after an interruption")
    reopen.add_argument("--step", required=True)
    reopen.add_argument("--phase", required=True, choices=REOPEN_PHASES)
    sub.add_parser("status", help="print the history, the arm states and the pending step")
    identity = sub.add_parser("search-identity", help="write $FR/search-identity.json from a lane's chunks (C7)")
    identity.add_argument("--lane", default="base-search")
    replay_parser = sub.add_parser("replay", help="the P11 determinism replay (C12)")
    replay_parser.add_argument("--r0-sel-arm", type=int, required=True)
    replay_parser.add_argument("--base-search-arm", type=int, required=True)
    replay_parser.add_argument("--out", type=Path)
    final_base = sub.add_parser("admit-final-base", help="admit lane final-base, or say why not (#4c): exit 0 "
                                "admitted, 4 no room alone (one-arm final), 6 any other refusal (STOP)")
    final_base.add_argument("--reservation", type=float, required=True, help="core-h")
    return parser


@contextlib.contextmanager
def bind_root(root: Path):
    """Read the evidence under ``root`` for the rest of this command (``epoch_import._HOST_ROOT``)."""
    if os.environ.get(ei.RUNNER_OUTPUT_ENV):
        raise StepsError(f"the controller never runs inside a runner ({ei.RUNNER_OUTPUT_ENV} is set)")
    saved = ei._HOST_ROOT
    ei._HOST_ROOT = Path(root).resolve()
    try:
        yield
    finally:
        ei._HOST_ROOT = saved


@contextlib.contextmanager
def history_root():
    """For one command after ``init``: read the evidence (the registry, job outputs and policies) of the checkout
    M1's history was started in, the gated ``$G`` ``init`` verified at ``G_RUN``, whichever checkout this generator
    runs from (Task 13a: the amended generator runs from the main checkout while $G stays at G_RUN). Without a history
    (before ``init``) nothing is bound."""
    state_dir = nr.state_directory()
    if not m1_path(state_dir).exists():
        yield
        return
    root = load_history(state_dir).get("root")
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise StepsError(f"the history records no absolute root ({root!r})")
    with bind_root(Path(root)):
        yield


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "reopen":
        return _main_reopen(args)
    try:
        if args.command == "init":
            out, code = cmd_init(args.g_run), EXIT_OK
        else:
            with history_root():
                code, out = _command(args)
    except (IdentityStop, ReopenStop) as stop:
        print(f"STOP: {stop}", file=sys.stderr)
        return EXIT_STOP
    except (StepsError, cb.BudgetRefused, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return code


def _main_reopen(args) -> int:
    """The whole ``reopen`` command after parsing (fix round 4): the history's root binding, the phase and its
    output. ``open`` and ``close`` exit 0, 2, 4 (a ledger refusal) or 6 (``ReopenStop``); ``lane`` exits with its
    validated receipt's exit, any supervisor lane exit 0-6 (fix round 5: 3 and 5 too, with the one JSON document and
    the nested result), of which only 1 can be ruled on. Any unexpected exception, or any other exit, is exit 2, never
    the rulable exit 1."""
    try:
        with history_root():
            code, out = cmd_reopen(args.step, args.phase)
        allowed = SUPERVISOR_LANE_EXITS if args.phase == "lane" else (EXIT_OK, EXIT_ERROR, cb.EXIT_REFUSED, EXIT_STOP)
        if type(code) is not int or code not in allowed:  # the lane phase: every validated supervisor exit (round 5)
            raise StepsError(f"the reopen {args.phase} phase returned exit {code!r}")
        print(json.dumps(out, indent=1, sort_keys=True, default=str))
        return code
    except (IdentityStop, ReopenStop) as stop:
        print(f"STOP: {stop}", file=sys.stderr)
        return EXIT_STOP
    except (StepsError, cb.BudgetRefused, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as error:  # noqa: BLE001 - a crash is exit 2, never the rulable exit 1 (fix rounds 3-4)
        print(f"error: the reopen {args.phase} phase failed unexpectedly: {type(error).__name__}: {error}",
              file=sys.stderr)
        return EXIT_ERROR


def _command(args) -> tuple[int, dict]:
    if args.command == "next":
        return EXIT_OK, cmd_next()
    if args.command == "record":
        return EXIT_OK, cmd_record(args.step, args.exit_code, args.command_index)
    if args.command == "rule":
        return EXIT_OK, cmd_rule(args.step, args.reason)
    if args.command == "status":
        return EXIT_OK, cmd_status()
    if args.command == "search-identity":
        return EXIT_OK, write_search_identity(args.lane)
    if args.command == "admit-final-base":
        code, out = admit_final_base(args.reservation)
        if code != EXIT_OK:
            print(f"refused: {out['refusal']}", file=sys.stderr)
        return code, out
    return run_replay(args.r0_sel_arm, args.base_search_arm, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
