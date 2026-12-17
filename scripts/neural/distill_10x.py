#!/usr/bin/env python3.12
"""DISTILL-10X (decision 2026-12-14): the host controller for headroom rule H (M1) and M2's lanes and evidence.

A small, stateless host tool (stdlib). It prints each lane's commands and checks the evidence lanes leave; it never
launches anything. Every emitted command calls the gated checkout's scripts (the ledger header's root, ``$G``), and
every evidence read happens inside ``run_search_steps.bind_root`` of that root after ``run_search_steps.gated_state``
shows it clean at ``--g-run`` (``G_1``), whichever checkout runs this script.

```sh
distill_10x.py --state-dir DIR --g-run G_1 spec LANE                     # the lane's spec file and three commands
distill_10x.py --state-dir DIR --g-run G_1 sources LANE                  # a closed recording lane's evidence
distill_10x.py --state-dir DIR --g-run G_1 panel --manifest PATH [--smoke]   # the RS-129 (smoke) panel SHA
distill_10x.py --state-dir DIR --g-run G_1 headroom --manifest PATH [--smoke]  # headroom rule H and its document
```

The two global options come before the verb and are both required: ``--g-run`` is 40-hex and ``--state-dir`` an
absolute directory holding ``budget.json`` (the supervisor's own host state); otherwise exit 2 before anything is read.

- **Lanes** run strictly in ``LANE_ORDER``. ``spec`` refuses (STOP) unless every earlier lane is settled, writes
  ``state/specs/<lane>.json`` by exclusive create, and prints ``pg_long.lane_commands``' admit (with the C11 limits),
  lane and close-lane commands, the reservation, the project commitment, the M2 replay reserve and the room.
- **A settled lane** (spec §5) is closed in the ledger; its stored spec equals the regenerated one; the ledger's booked
  job IDs and the host records are exactly the scheduled ``cpu_budget.job_id(lane, label)``; and every record passes
  ``require_rendering`` and ``require_success`` at ``G_1``, ran from the ledger's header, and is the rendering of the
  job scheduled under its ID (kind, scope, expectations and ``render_argv``). PG-LONG's ``check_failures`` (which
  accepts attested timeouts) is not used: any failed job is a STOP.
- **The budget.** Every ``spec`` refuses (STOP) unless the project's commitment (every ledger lane named ``dx-*``, as
  ``pg_long.commitment_core_h`` counts it), the new lane's reservation and the M2 replay reserve fit ``PROJECT_CAP``,
  and, separately, unless the ledger admits the reservation.
- **The recording lanes** (``sources``): settled, each job's designated output unchanged, its chunk summary (read once
  against its recorded digest) a clean-learner ``G_1`` chunk on the pinned Gym of the expected round, seed, players,
  sample and record flags, and the jobs' runs tiling the lane's schedule exactly once.
- **The panel** (``panel``): the manifest read once (its SHA-256 is the panel SHA), parsed by
  ``run_cases.parse_manifest``; its sources exactly the recording lane's jobs by their recorded summary and
  fight-start digests; its annotations, read from the bytes the manifest pins, equal to the recorded fight starts and
  meeting the frozen panel (quotas, one case per run, panel indices 0..n-1 in (run, fight) order).
- **Headroom rule H** (``headroom``, spec §6): the panel contract first; then every job of the closed arm lanes
  (``dx-rs-s1`` and ``dx-rs-10x``, or the smoke's ``dx-smoke-eval``): settled, its output unchanged, its
  ``eval/summary.json`` read once against its recorded digest and parsed strictly, of the panel's SHA, its job's
  ``--kinds`` and the pinned player (S1's checkpoint and summary, or the teacher, its config, its teachers file and
  seed), its rows exactly the panel's cases of that kind by annotation, each outcome matching its terminal reason and
  censor state, its aggregate counts and censor tallies its rows'; only then the arithmetic: PASS iff ``Fraction(W10 -
  W1, 1024) >= 6/100`` and the exact McNemar ``p(a, b) < 0.01`` (``standard_results.mcnemar_exact``'s p, kept a
  fraction: ``mcnemar_exact_p``), else FAIL (the smoke: SMOKE). Censored cases are non-wins, reported by reason and
  detail key, with no ceiling. The document ``$DX/gates/headroom.json`` (``headroom-smoke.json``) is written by
  exclusive create; ``spec dx-col`` proceeds only if it is, byte for byte, H re-derived now, with verdict PASS.

**DISTILL-10X M2** (plan 2026-12-15; ``--g-run`` is ``G_2``, and M1's evidence is read at ``M1_REVISION``, ``G_1``,
through ``m1_facts``):

```sh
distill_10x.py ... spec dx2-<lane>                        # an M2 lane, in M2_ORDER, after the serial forecast
distill_10x.py ... sources dx-col|dx2-smoke-rec|dx2-*rep*  # dx-col at G_1; the smoke recording; a report lane's chunks
distill_10x.py ... collection --manifest PATH [--smoke]   # the collection against its recording lane (I5)
distill_10x.py ... labels dx2-smoke-lab|dx2-lab1|dx2-lab|dx2-lab-s|dx2-lab-r  # a closed label lane's chunks
distill_10x.py ... projection                             # P from dx2-lab1: GO, STOP or ABANDON (projection.json)
distill_10x.py ... dataset [--smoke]                      # the dataset manifest and its document
distill_10x.py ... admit                                  # the only writer of a production student entry
distill_10x.py ... student                                # the admitted S1b: its seq and path
distill_10x.py ... smoke                                  # the M2 smoke (m2-smoke.json, verdict SMOKE)
distill_10x.py ... gate                                   # gate DISTILL-10X (gate.json: PASS or FAIL)
distill_10x.py ... report                                 # the three-arm report (report.json, descriptive)
```

- **An M2 spec** needs every earlier M2 lane settled at ``G_2``, ``dx-rss`` and ``dx-col`` settled and H's PASS
  re-derived at ``G_1``, its own prerequisite (``M2_PREREQUISITES``) and Sol's serial booking forecast: ``need_k =
  max(C + R_k, C + E_k + max_j(sum E_i (k < i < j) + R_j))`` within ``PROJECT_CAP_M2`` and, separately, the ledger
  (``ledger_committed + need_k - C`` within its cap), the ledger also admitting R_k. ``dx2-lab`` books exactly the
  approved term ``ceil_core_h(1.5 x c1 x F_rest / 3600)``; a last-launch floor above it is a STOP for a user ruling.
- **A replay** (``spec <L>-2``, plan fix 1): a failed M2 lane L, closed, whose HALT the ledger's history names and the
  user's ruling cleared, is replayed once as ``<L>-2``, exactly L's spec under that name (job IDs ``<L>-2.<label>.a1``)
  at ``--g-run``, after L's predecessors, prerequisite and forecast. Every later M2 read of L reads ``<L>-2``
  (``effective_lane``); L itself is never settled. ``<L>-3`` is a STOP.
- **Resuming ``dx2-lab``** (fix 2, user ruling 2026-12-16): after one failed ``dx2-lab`` chunk (closed, the ledger's
  history naming exactly that failed job, the ruling cleared the HALT, never replayed: ``lab_partial``), two lanes
  follow it in ``M2_ORDER``: ``dx2-lab-s`` (the failed job's shard alone, parallel 1, 14,400 s, booked at its bound)
  and ``dx2-lab-r`` (the shards whose job never started, parallel 2, ``dx2-lab``'s timeout, booked ``ceil_core_h(1.5 x
  c1 x F_U / 3600)`` with its last-launch floor a check). Their jobs are ``dx2-lab``'s for those shards; only the job
  IDs and the straggler's timeout differ. Their prerequisite is the stored GO projection's ``lab1`` equal to ``c1_of``
  now and the collection checked again. ``dx2-lab`` is then read only through its partial evidence (its successful
  jobs), and the labels are the union with ``dx2-lab-s`` and ``dx2-lab-r``, each shard exactly once. Otherwise both
  lanes STOP and are no one's predecessors. Neither is replayed. Nothing of this runs in a container.
- **Dropping the straggler's shard** (fix 3, user ruling 2026-12-17, ``DROPPED_SHARDS``): when ``dx2-lab-s`` closed
  on its one job's runner timeout (exactly one HALT naming it, the record and booking both ``failed``, the record
  valid against its booking) and its shard is exactly ``DROPPED_SHARDS`` (``straggler_drop``), ``dx2-lab-s`` is no
  predecessor (its charge stays in C), ``dx2-lab-r`` and every later lane proceed without it, and the bulk labels are
  ``dx2-lab``'s successes and ``dx2-lab-r``, every scheduled shard but the dropped one exactly once. The dataset
  document records the drop; the collection's ``PLANNED`` check is unchanged. Any other state reads as fix 2.
- **The collection** (I5): the manifest read once (its SHA-256 is the collection SHA), ``elite-boss-v1`` of cycle 2
  round 34 (the smoke: 3, 35) with the identity pins, its sources exactly the recording lane's jobs by recorded
  digest, and every shard exactly ``run_cases.plan_train_shards`` recomputed from the jobs' recorded fight starts and
  record sizes; counts other than ``PLANNED`` are a STOP.
- **Labels, dataset and admission**: each label chunk verified (``distill_label_entry.verify_chunk``) against the
  pinned expectation; the dataset manifest built over exactly the collection's shards, each chunk manifest the digest
  its job record holds; ``admit`` appends S1b only after its train job, ``dx2-gated``, the dataset re-derived, the
  train argv and summary and ``native_registry.student_evidence`` all check. Documents and dataset manifests are
  written by exclusive create.
- **The smoke** (``smoke``): the five smoke lanes settled, ``collection --smoke``, ``labels`` and ``dataset --smoke``
  passing, the smoke train job's receipt (the smoke dataset, ``s1b-smoke.toml``, S1's warm start, 100 steps and the
  trainer's published checkpoints, nothing admitted), the three report-shaped chunks passing
  ``report_chunk_contract`` and the ``s1-student`` chunk routing both ways; ``spec dx2-rs-s1`` needs its SMOKE
  document re-derived.
- **Report chunks** (``report_chunk_contract``, I6): each argmax chunk read through the arm gate's digest-checked
  reader, its summary attested and of the scheduled runs and seeds, its argv, search identity and every fight row's
  routing the arm's, its rows complete (``load_arm`` and ``check_arm_completeness``).
- **Gate DISTILL-10X** (``gate``): the RS-129 panel contract through ``m1_facts`` (H's panel SHA), ``student``, the
  three ``dx2-rs-*`` arms at ``--g-run``, then PASS iff ``2 (W_b - W_1) >= W_10 - W_1``, ``c > d`` with the exact
  McNemar ``p(c, d) < 1/20``, at most 6 fewer Act 2 wins and at most 20 censored (outcome ``incomplete``) cases in
  each arm; else FAIL. The report lanes and ``report`` need its document re-derived, PASS or FAIL.
- **The report** (``report``): the three report lanes' chunks checked and tiling 0-511, then descriptive counts per
  arm and each search arm's paired floor signs and boss-clear McNemar against S1 (``report.json``, no verdict).

Exits: 0 OK (PASS or SMOKE for ``headroom``, GO for ``projection``, SMOKE for ``smoke``, PASS for ``gate``), 5
FAIL, 2 VOID or an input error, 6 STOP (ABANDON included; ``pg_long``'s codes). Importing this module has no side
effects.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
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
from scripts.neural import distill_label_entry as labeller  # noqa: E402
from scripts.neural import native_registry as nr  # noqa: E402
from scripts.neural import pg_long as pl  # noqa: E402
from scripts.neural import recipe_eval_entry as rev  # noqa: E402
from scripts.neural import repin_determinism as completeness  # noqa: E402
from scripts.neural import run_search_steps as rss  # noqa: E402
from spire_learn.neural import censor as fault_censors  # noqa: E402
from spire_learn.neural import distill_train  # noqa: E402
from spire_learn.neural import epoch_import as ei  # noqa: E402
from spire_learn.neural import rollout_batch as rb  # noqa: E402
from spire_learn.neural import run_cases  # noqa: E402
from spire_learn.neural.config import load_distill_config  # noqa: E402

EXIT_OK, EXIT_VOID, EXIT_FAIL, EXIT_STOP = pl.EXIT_OK, pl.EXIT_ERROR, pl.EXIT_FAIL, pl.EXIT_STOP
Stop = pl.Stop

# -- pinned values (plan "Global Constraints") ------------------------------------------------------------------------

PROJECT_CAP = 205.0  # core-h: DISTILL-10X's whole booking (decision §3)
M2_REPLAY_RESERVE = 53.8  # core-h: M2's replay of dx-rs-s1 (4.4) and dx-rs-10x (49.4), as bookings (R-H)
RECORD_FACTOR = 1.06  # stage 3's recording overhead, applied once to pl-r29's c for dx-rss
LANE_ORDER = ("dx-gated", "dx-smoke-rec", "dx-smoke-eval", "dx-rss", "dx-rs-s1", "dx-rs-10x", "dx-col")
EPOCH = run_cases.RS129_RULES_EPOCH
POLICY28 = run_cases.RS129_POLICY_SHA256
S1CK = run_cases.RS129_S1_CHECKPOINT_SHA256
S1_SUMMARY = run_cases.RS129_S1_SUMMARY_SHA256
ASCENSION = 20  # every recording and panel case is A20 (full_run_entry.ASCENSION)
TEACHER, TEACHER_SEED = "onemove-10x-v2", 2026121402
TEACHERS_SHA256 = "68443fc43ebe3ac3959467f8348bba88c047094b2a429a9aa5e4101f56d3bf75"
TEACHER_CONFIG_SHA256 = rb.SCFG  # onemove-10x-v2's config in that file (SCFG)
GATED_SELECTORS = ("--repin-129-gym", "--repin-129-censor")
SELECTOR = (4, 3600)  # cpus, timeout s
RECORDING_TIMEOUT_S = 600  # the smoke recording's chunk timeout (dx-rss and dx-col take the recording rule's)
# Recording lanes: (round, first index, runs per chunk, chunks). dx-rss's c is pl-r29's x RECORD_FACTOR; dx-col's
# is the closed dx-rss's.
RECORDING = {"dx-smoke-rec": (36, 65280, 32, 1), "dx-rss": (36, 0, 256, 16), "dx-col": (34, 0, 256, 64),
             "dx2-smoke-rec": (35, 65280, 256, 1)}  # M2's smoke recording (cycle 3's collect round, disjoint indices)
M1_RECORDING = ("dx-smoke-rec", "dx-rss", "dx-col")  # M1's recording lanes: their evidence is read at G_1
PREDECESSORS = {"dx-rss": ("pl-r29", RECORD_FACTOR), "dx-col": ("dx-rss", 1.0)}
C11 = {"dx-rss": (82, 5.0), "dx-col": (328, 5.0)}  # --stop-censored-at, --abandon-cpu-s-per-run
# Arm lanes: (label, player, --kinds, cpus, timeout s) on the RS-129 manifest (the smoke's for dx-smoke-eval).
ARMS = {
    "dx-smoke-eval": (("s1-boss", "s1", "boss", 2, 3600), ("s1-elite", "s1", "elite", 2, 3600),
                      ("10x-boss", "10x", "boss", 8, 3600), ("10x-elite", "10x", "elite", 8, 3600)),
    "dx-rs-s1": (("boss", "s1", "boss", 2, 3600), ("elite", "s1", "elite", 2, 3600)),
    "dx-rs-10x": (("boss", "10x", "boss", 8, 14400), ("elite", "10x", "elite", 8, 7200)),
}
# Fixed reservations in core-h (the lane table); dx-rss and dx-col take the recording rule's.
RESERVATIONS = {"dx-gated": 6.0, "dx-smoke-rec": 2.0, "dx-smoke-eval": 21.7, "dx-rs-s1": 4.4, "dx-rs-10x": 49.4}
# H's arm lanes: RS-129's two, or the smoke's one (every ARMS row names its player).
HEADROOM_LANES = {False: ("dx-rs-s1", "dx-rs-10x"), True: ("dx-smoke-eval",)}
PLAYERS = ("s1", "10x")
H_MARGIN, H_ALPHA = Fraction(6, 100), Fraction(1, 100)  # rule H (spec §6): W10 - W1 >= 6%, exact McNemar p < 0.01
CAP_CENSORS = ("fight_cap", "turn_cap")  # recipe_eval_entry's cap censors; Ruling 2's are FAULT_CENSOR_REASONS
HEADROOM_SCHEMA = "spire-learn-distill-10x-headroom-v1"
SMOKE_REC, RSS = "dx-smoke-rec", "dx-rss"
PANEL_LANES = {False: RSS, True: SMOKE_REC}  # smoke -> the recording lane its panel is built from
DX = Path("distill/gym-1.2.9/distill-10x")  # under $A
_REVISION = re.compile(r"[0-9a-f]{40}\Z")


def _void(message: str) -> rss.StepsError:
    return rss.StepsError(message)


def spec_path(plan: rss.Plan, lane: str) -> Path:
    return plan.state_dir / "state" / "specs" / f"{lane}.json"


def spec_text(spec: dict) -> str:
    return json.dumps(spec, indent=1, sort_keys=True) + "\n"


def manifest_path(plan: rss.Plan, *, smoke: bool) -> Path:
    """Where the runbook builds RS-129 (``rs129``) or its smoke (``rs129-smoke``), under ``$DX/panels``."""
    return plan.a / DX / "panels" / ("rs129-smoke" if smoke else "rs129") / "manifest.json"


def policy28_dir(plan: rss.Plan) -> Path:
    return plan.policy_dir("pl-u28", "pl-u28.update.a1")


# -- lane specs ------------------------------------------------------------------------------------------------------

def recording_jobs(plan: rss.Plan, lane: str, timeout: int) -> list[dict]:
    """A recording lane's chunks: ``rss.rollout_spec``'s chunk argv (sampled ``stage2-train``, the round-28 policy,
    S1 combat) plus ``--record-replay`` and the chunk's index range, without a spare."""
    round_index, first, size, chunks = RECORDING[lane]
    expect = {"parent_sha256": POLICY28, "round": round_index, "search_identity": rb.NO_SEARCH}
    jobs = []
    for i in range(chunks):
        args = ["--panel", "stage2-train", "--round", str(round_index), "--runs", f"{first + i * size}:{size}",
                "--seed", str(rss.ROLLOUT_SEED), "--combat-player", f"student:{plan.s1}",
                "--noncombat-player", f"stage2:{policy28_dir(plan)},sha={POLICY28},sample=on", "--record-replay",
                "--parallel", rss.PARALLEL, "--output", f"{cb.JOB_DIR_TOKEN}/run"]
        jobs.append(rss.job(rss.chunk_label(i), "rollout-chunk", rss.GAMEPLAY_CPUS, timeout, "full_run_entry.py",
                            args, expect=expect))
    return jobs


def arm_job(plan: rss.Plan, label: str, player: str, kinds: str, cpus: int, timeout: int, manifest: Path,
            student: str | None = None) -> dict:
    """One ``recipe_eval_entry`` job on the panel manifest: S1 (``--student``), M2's admitted S1b (``player`` ``s1b``,
    ``--student`` its raw path ``student``) or the 10x teacher at its pinned teachers file and seed."""
    args = ["--manifest", str(manifest)]
    if player == "s1":
        args += ["--student", str(plan.s1)]
    elif player == "s1b":
        args += ["--student", str(student)]
    else:
        args += ["--teacher", TEACHER, "--teachers", str(plan.root / rss.TEACHERS), "--allow-uncalibrated",
                 "--seed", str(TEACHER_SEED), "--parallel", rss.PARALLEL]
    args += ["--kinds", kinds, "--out", f"{cb.JOB_DIR_TOKEN}/eval"]
    return rss.job(label, "recipe-eval", cpus, timeout, "recipe_eval_entry.py", args)


def build_lane(plan: rss.Plan, facts, lane: str, lanes: dict) -> tuple[dict, float, dict | None]:
    """The lane's spec, its reservation and (a recording lane under the recording rule) its measured limits; an M2
    lane's from ``build_m2_lane`` (a replay ``<L>-2``: exactly L's under the replay's name)."""
    if lane in M2_ORDER:
        return build_m2_lane(plan, facts, lane, lanes)
    if lane in M2_REPLAYS:
        spec, reservation, built = build_m2_lane(plan, facts, M2_REPLAYS[lane], lanes)
        return {**spec, "lane": lane}, reservation, built
    if lane == "dx-gated":
        cpus, timeout = SELECTOR
        jobs = [rss.job(selector.lstrip("-"), "gated-selector", cpus, timeout, "gated_tests_entry.py", [selector])
                for selector in GATED_SELECTORS]
        return rss.lane_spec(lane, jobs, parallel=1), RESERVATIONS[lane], None
    if lane in RECORDING:
        limits = None
        timeout, reservation = RECORDING_TIMEOUT_S, RESERVATIONS.get(lane)
        if lane in PREDECESSORS:
            predecessor, factor = PREDECESSORS[lane]
            _, _, size, chunks = RECORDING[lane]
            limits = pl.measure(facts, lanes, predecessor, target_runs=size * chunks, cost_factor=factor)
            timeout, reservation = limits["timeout_s"], limits["reservation_core_h"]
        stop, abandon = C11.get(lane, (None, None))
        spec = rss.lane_spec(lane, recording_jobs(plan, lane, timeout), stop_censored_at=stop, abandon=abandon)
        return spec, reservation, limits
    if lane in ARMS:
        manifest = manifest_path(plan, smoke=lane == "dx-smoke-eval")
        jobs = [arm_job(plan, *row, manifest) for row in ARMS[lane]]
        return rss.lane_spec(lane, jobs), RESERVATIONS[lane], None
    raise _void(f"{lane!r} is not a DISTILL-10X lane ({', '.join(LANE_ORDER)})")


# -- a settled lane --------------------------------------------------------------------------------------------------

def ledger_view(plan: rss.Plan) -> dict:
    with cb.Ledger.open(plan.state_dir / cb.LEDGER_NAME, cap_core_h=plan.base_cap) as ledger:
        snap = ledger.snapshot()
        return {"header": ledger.header, "cap_core_h": ledger.cap_core_h, "committed_cpu_s": ledger.committed_cpu_s(),
                "halted": ledger.halted, "cap_reached": ledger.cap_reached, "lanes": snap["lanes"],
                "jobs": snap["jobs"],
                "halts": [entry.get("reason") for entry in snap["log"] if entry.get("event") == "halt"],
                "late_limits": [entry.get("lane") for entry in snap["log"] if entry.get("event") == "set_lane_limits"]}


def _halted_lane(reasons, lane: str) -> str | None:
    """The first ledger HALT reason that names ``lane`` (the supervisor's ``lane <name>: ...`` or ``lane <name> is
    at its reservation``), even after the HALT was cleared."""
    named = re.compile(rf"lane {re.escape(lane)}[: ]")
    return next((reason for reason in reasons if isinstance(reason, str) and named.match(reason)), None)


def _settled(facts, lane: str, lanes: dict | None = None) -> tuple[dict, dict]:
    """``settled``, returning the regenerated spec and the lane's records by job ID."""
    plan = facts.plan
    lanes = facts.lanes() if lanes is None else lanes
    status = (lanes.get(lane) or {}).get("status")
    if status != "closed":
        raise Stop(f"lane {lane} is {'not admitted' if status is None else status}, not closed: it is not settled")
    spec, _, _ = build_lane(plan, facts, lane, lanes)
    _stored_spec(plan, lane, spec)
    scheduled = {cb.job_id(lane, job["label"]): job for job in spec["jobs"]}
    booked = facts.booked(lane)
    if sorted(booked) != sorted(scheduled):
        raise Stop(f"lane {lane}: the ledger booked {booked}, not exactly its scheduled jobs {sorted(scheduled)}")
    try:
        records = facts.records(lane)
    except rss.StepsError as error:
        raise Stop(f"lane {lane}: {error}") from None
    found = {rec["job_id"]: rec for rec in records}
    if len(found) != len(records) or set(found) != set(scheduled):
        raise Stop(f"lane {lane}: its host records {sorted(found)} are not exactly its scheduled jobs "
                   f"{sorted(scheduled)}")
    ledger = ledger_view(plan)
    header = _admitted_as_specced(ledger, lane, spec)
    halt = _halted_lane(ledger["halts"], lane)
    if halt is not None:
        raise Stop(f"lane {lane} HALTed the ledger ({halt}): it is not settled")
    for jid, job in scheduled.items():
        _check_job(plan, lane, jid, job, found[jid], header, success=True)
    return spec, found


def _stored_spec(plan: rss.Plan, lane: str, spec: dict) -> None:
    """The lane's stored spec must be, byte for byte, ``spec`` (the one regenerated now)."""
    path = spec_path(plan, lane)
    try:
        stored = path.read_text()
    except FileNotFoundError:
        raise Stop(f"lane {lane} has no stored spec {path}") from None
    if stored != spec_text(spec):
        raise Stop(f"lane {lane}'s stored spec {path} is not the spec regenerated now")


def _admitted_as_specced(ledger: dict, lane: str, spec: dict) -> dict:
    """The lane was admitted with its spec's C11 limits (never set later); returns the ledger header its jobs must
    have run from."""
    header = {key: ledger["header"][key] for key in ("profile", "root", "authority")}
    admitted = ledger["lanes"][lane]
    if lane in ledger["late_limits"]:  # set after admission: the jobs before it ran without them
        raise Stop(f"lane {lane}'s C11 limits were set after its admission (set_lane_limits), not admitted with it")
    for key in ("stop_censored_at", "abandon_cpu_s_per_run"):  # the C11 limits the supervisor enforced
        if admitted.get(key) != spec.get(key) or type(admitted.get(key)) is bool:
            raise Stop(f"lane {lane} was admitted with {key} {admitted.get(key)!r}, not its spec's {spec.get(key)!r}")
    return header


def _check_job(plan: rss.Plan, lane: str, jid: str, job: dict, rec: dict, header: dict, *, success: bool) -> None:
    """A job's host record is the rendering of the job its spec schedules under ``jid``, run from the ledger's
    ``header``, with no C11 trip; with ``success``, also ``require_success`` at ``--g-run``."""
    try:
        nr.require_rendering(rec)
        if success:
            nr.require_success(rec, g_run=plan.g_run)
        rendered = cb.render_argv(rec["header"], job["kind"], lane, jid, job["cpus"], job["timeout"],
                                  job["entry"], job.get("env", {}), job["args"])
        expect = cb.normalize_expect(job["expect"], job["scope"])
    except (nr.AdmissionRefused, ValueError, TypeError, KeyError) as error:
        raise Stop(f"lane {lane}: {error}") from None
    if {key: rec["header"].get(key) for key in header} != header:
        raise Stop(f"lane {lane}: job {jid} ran from another ledger header")
    if (rec["kind"], rec["scope"], rec["expect"], rec["runner_argv"]) != (job["kind"], job["scope"], expect,
                                                                          rendered):
        raise Stop(f"lane {lane}: job {jid} is not the rendering of the job its spec schedules under that ID")
    trip = ((rec.get("end") or {}).get("c11") or {}).get("trip")
    if trip is not None:
        raise Stop(f"lane {lane}: job {jid}'s end records a C11 trip ({trip}): the lane stopped")


def settled(facts, lane: str) -> None:
    """Raise a STOP unless ``lane`` is settled (spec §5)."""
    _settled(facts, lane)


# -- the recording lanes ---------------------------------------------------------------------------------------------

def _flag(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def _output_relative(rec: dict) -> str:
    return Path(rec["entry_output"]).relative_to(Path(rec["job_dir"])).as_posix()


def recording_contract(facts, lane: str) -> list[dict]:
    """A settled recording lane's evidence, job by job in schedule order: its runs and the recorded digests of its
    ``run/summary.json`` and ``run/fight_starts.jsonl`` (with its record). Any breach is VOID."""
    if lane not in RECORDING:
        raise _void(f"{lane} is not a recording lane ({', '.join(RECORDING)})")
    round_index, first, size, chunks = RECORDING[lane]
    lane = effective_lane(facts, lane)
    spec, records = _settled(facts, lane)
    g_run = facts.plan.g_run
    jobs = []
    for job in spec["jobs"]:
        jid = cb.job_id(lane, job["label"])
        rec = records[jid]
        span = rb.parse_span(_flag(job["args"], "--runs"), f"job {jid} --runs")
        try:
            nr.require_designated_output(rec)
            nr.require_current_digests(rec)
            summary = nr.attested_chunk_summary(rec, round_index=round_index, parent_sha256=POLICY28,
                                                rules_epoch=EPOCH, combat_checkpoint_sha256=S1CK, what="lane")
            if not isinstance(summary.get("aggregates"), dict):  # before the shared checker reads it
                raise nr.AdmissionRefused(f"job {jid}: its chunk summary's aggregates are not an object")
            nr.check_rollout_chunk(rec, summary, span, round_index, None)
        except nr.AdmissionRefused as error:
            raise _void(f"lane {lane}: {error}") from None
        provenance = summary["provenance"]
        learner, student, noncombat = (provenance.get(key) if isinstance(provenance.get(key), dict) else {}
                                       for key in ("learner", "student", "noncombat_player"))
        found = {"learner": (learner.get("revision"), learner.get("dirty")),
                 "record_replay": provenance.get("record_replay"), "smoke": provenance.get("smoke"),
                 "combat player": provenance.get("combat_player"), "ascension": provenance.get("ascension"),
                 "S1 summary": student.get("training_summary_sha256"),
                 "run policy": (noncombat.get("kind"), noncombat.get("sample"))}
        wanted = {"learner": (g_run, False), "record_replay": True, "smoke": False, "combat player": "student",
                  "ascension": ASCENSION, "S1 summary": S1_SUMMARY, "run policy": ("stage2", True)}
        for name in found:
            if not _exact(found[name], wanted[name]):
                raise _void(f"lane {lane}: job {jid}'s chunk records {name} {found[name]!r}, not {wanted[name]!r}")
        rel, digests = _output_relative(rec), rec["end"]["digests"]
        starts = digests.get(f"{rel}/fight_starts.jsonl")
        if starts is None:
            raise _void(f"lane {lane}: job {jid}'s record digests no {rel}/fight_starts.jsonl")
        jobs.append({"job": jid, "runs": list(span), "summary_sha256": digests[f"{rel}/{ei.SUMMARY}"],
                     "fight_starts_sha256": starts, "record": rec})
    cursor = first
    for job in sorted(jobs, key=lambda item: item["runs"]):
        if job["runs"][0] != cursor:
            raise _void(f"lane {lane}: its runs do not tile {first}:{size * chunks} exactly once (job {job['job']} "
                        f"plays {job['runs'][0]}:{job['runs'][1]}, expected to start at {cursor})")
        cursor += job["runs"][1]
    if cursor != first + size * chunks:
        raise _void(f"lane {lane}: its runs end at {cursor}, not {first + size * chunks}")
    return jobs


def _exact(found, wanted) -> bool:
    """Equal with the same types (so ``0`` is not ``False`` and ``1`` not ``True`` or ``1.0``), tuples, lists and
    dicts item by item."""
    if isinstance(wanted, (tuple, list)):
        return (type(found) is type(wanted) and len(found) == len(wanted)
                and all(map(_exact, found, wanted)))
    if isinstance(wanted, dict):
        return (type(found) is dict and found.keys() == wanted.keys()
                and all(_exact(found[key], wanted[key]) for key in wanted))
    return type(found) is type(wanted) and found == wanted


def _read_output(rec: dict, name: str, digest: str) -> bytes:
    """``<entry output>/<name>`` read once through the trusted root descriptor, against its recorded digest."""
    what = f"job {rec['job_id']} output"
    try:
        fd, _ = ei._open_policy_directory(Path(rec["entry_output"]), what)
        try:
            data = ei._read_leaf(fd, name, what)
        finally:
            os.close(fd)
    except ei.NativeTrustError as error:
        raise _void(str(error)) from None
    if hashlib.sha256(data).hexdigest() != digest:
        raise _void(f"job {rec['job_id']}: its {name} is not the one the supervisor digested")
    return data


def _finite_float(text: str) -> float:
    """A JSON decimal as a finite float: an exponent past the float range (``1e309``) is refused, never infinity."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {text}")
    return value


def _read_sole_output(rec: dict, name: str) -> bytes:
    """An output that is exactly one file, ``name``: the record's digests name only it, the output directory (opened
    from the trusted root) holds only it, and its bytes, read once without blocking, are the ones the supervisor
    digested. So the output is unchanged (``require_current_digests``) on the same single read that is parsed."""
    rel, jid = _output_relative(rec), rec["job_id"]
    recorded = rec["end"]["digests"]
    if set(recorded) != {f"{rel}/{name}"}:
        raise _void(f"job {jid}: its record digests {sorted(recorded)}, not its {rel}/{name} alone")
    what = f"job {jid} output"
    try:
        fd, _ = ei._open_policy_directory(Path(rec["entry_output"]), what)
        try:
            present = sorted(os.listdir(fd))
            if present != [name]:
                raise _void(f"job {jid}: its output holds {present}, not {name} alone: it changed after the job ended")
            data = ei._read_leaf(fd, name, what)
        finally:
            os.close(fd)
    except ei.NativeTrustError as error:
        raise _void(str(error)) from None
    if hashlib.sha256(data).hexdigest() != recorded[f"{rel}/{name}"]:
        raise _void(f"job {jid}: its {name} is not the one the supervisor digested (it changed after the job ended)")
    return data


def _strict(text: str, what: str):
    try:
        return json.loads(text, object_pairs_hook=run_cases._unique_object, parse_constant=run_cases._reject_constant,
                          parse_float=_finite_float)
    except ValueError as error:
        raise _void(f"{what} is not strict JSON ({error})") from None


# -- the panel -------------------------------------------------------------------------------------------------------

def _quotas(smoke: bool) -> Counter:
    quotas = run_cases.RS129_SMOKE_QUOTAS if smoke else run_cases.RS129_QUOTAS
    return Counter({(act, kind, encounter): count for kind, act, encounter, count in quotas if count})


def panel_contract(facts, manifest: Path, *, smoke: bool) -> dict:
    """The RS-129 (or smoke) manifest against its closed recording lane (spec §5); returns the panel SHA and
    counts. Any breach is VOID."""
    return _panel_contract(facts, manifest, smoke=smoke)[0]


def _panel_contract(facts, manifest: Path, *, smoke: bool) -> tuple[dict, dict]:
    """``panel_contract``, also returning each case's checked annotation by panel case id: ``act``, ``kind`` and
    ``panel_index``."""
    lane = PANEL_LANES[smoke]
    jobs = recording_contract(facts, lane)
    manifest = Path(manifest).resolve()
    data = manifest.read_bytes()  # read once: its SHA-256 is the panel SHA and parse_manifest parses these bytes
    panel_sha = hashlib.sha256(data).hexdigest()
    m = run_cases.parse_manifest(data, manifest, role=run_cases.RS_ROLE, expected_epoch=EPOCH)
    panel = run_cases.RS129_SMOKE_PANEL if smoke else run_cases.RS129_PANEL
    if m["panel"] != panel:
        raise _void(f"{manifest} is panel {m['panel']!r}, not {panel}")
    identity = {key: m["identity"].get(key) for key in ("gym_revision", "character", "ascension", "combat_player",
                                                         "checkpoint_sha256", "student_training_summary_sha256",
                                                         "noncombat_player", "policy_sample",
                                                         "policy_summary_sha256")}
    pinned = {"gym_revision": run_cases.RS129_GYM_REVISION, "character": "ironclad", "ascension": ASCENSION,
              "combat_player": "student",
              "checkpoint_sha256": S1CK, "student_training_summary_sha256": S1_SUMMARY, "noncombat_player": "stage2",
              "policy_sample": True, "policy_summary_sha256": POLICY28}
    if not all(_exact(identity[key], pinned[key]) for key in pinned):
        raise _void(f"{manifest}: its identity {identity} is not the pinned {pinned}")
    by_digests = {(job["summary_sha256"], job["fight_starts_sha256"]): job for job in jobs}
    sources = m["sources"]
    found = [(source.get("summary_sha256"), source.get("fight_starts_sha256")) for source in sources]
    if len(found) != len(jobs) or set(found) != set(by_digests):
        raise _void(f"{manifest}: its sources are not exactly lane {lane}'s jobs (by their recorded summary and "
                    "fight-start digests)")
    for source, key in zip(sources, found):
        if source.get("runs") != by_digests[key]["runs"]:
            raise _void(f"{manifest}: a source's runs {source.get('runs')!r} are not job {by_digests[key]['job']}'s")
    starts = {}
    for key, job in by_digests.items():
        text = _read_output(job["record"], "fight_starts.jsonl", key[1]).decode("utf-8")
        rows = [_strict(line, f"job {job['job']} fight_starts.jsonl") for line in text.splitlines()]
        starts[key] = {row.get("case_id"): row for row in rows if isinstance(row, dict)}
    position, previous, runs, strata, annotated = 0, None, set(), Counter(), {}
    for k, block in enumerate(m["shards"]):
        name = f"rs-{k:03d}"
        if block.get("name") != name or block.get("index") != k:
            raise _void(f"{manifest}: shard {k} is not {name}")
        cases = run_cases.load_shard(manifest, name, role=run_cases.RS_ROLE, expected_epoch=EPOCH,
                                     manifest_bytes=data)
        notes = _strict(run_cases._read_verified(manifest.parent / "shards" / name / "annotations.json",
                                                 block.get("annotations_sha256"), "annotations.json")
                        .decode("utf-8"), f"shard {name} annotations")
        for case in cases:
            note = notes[case.entry_id]
            index = note.get("source")
            if type(index) is not int or not 0 <= index < len(sources):
                raise _void(f"shard {name}: case {case.case_id} names no source")
            start = starts[found[index]].get(note.get("case_id"))
            if start is None or start.get("start_class") != "supported":
                raise _void(f"shard {name}: case {case.case_id} is no supported fight start of its source")
            expected = {**{key: start.get(key) for key in ("case_id", "run_id", "act", "floor", "kind", "boss",
                                                          "encounter", "steps")},
                        "source": index, "panel_index": position}
            recipe = case.entry.get("recipe")
            if (note != expected or case.entry.get("id") != start.get("entry_id")
                    or dict(recipe) != {"record_sha256": start.get("record_sha256"), "steps": start.get("steps")}):
                raise _void(f"shard {name}: case {case.case_id}'s annotation or recipe is not its recorded fight "
                            f"start at panel index {position}")
            order = (run_cases._run_index(start["run_id"]), run_cases._fight_number(start["case_id"]))
            if start["run_id"] in runs or (previous is not None and order <= previous):
                raise _void(f"shard {name}: case {case.case_id} repeats a run or breaks the (run, fight) order")
            runs.add(start["run_id"])
            strata[run_cases.rs129_strata(start)] += 1
            if case.case_id in annotated:
                raise _void(f"shard {name}: case {case.case_id} appears twice in the panel")
            annotated[case.case_id] = {"act": note["act"], "kind": note["kind"], "panel_index": position}
            previous, position = order, position + 1
    if strata != _quotas(smoke):
        raise _void(f"{manifest}: its strata {dict(strata)} are not {panel}'s quotas {dict(_quotas(smoke))}")
    return ({"panel": panel, "manifest": str(manifest), "panel_sha256": panel_sha, "cases": position,
             "lane": lane, "jobs": [job["job"] for job in jobs]}, annotated)


# -- headroom rule H -------------------------------------------------------------------------------------------------

def headroom_path(plan: rss.Plan, *, smoke: bool) -> Path:
    """H's document, ``$DX/gates/headroom.json`` (the smoke's ``headroom-smoke.json``)."""
    return plan.a / DX / "gates" / ("headroom-smoke.json" if smoke else "headroom.json")


def mcnemar_exact_p(a: int, b: int) -> Fraction:
    """``standard_results.mcnemar_exact``'s two-sided exact McNemar p-value, kept a ``Fraction`` through the division:
    the shared helper's ``2.0 * tail / 2**n`` overflows a float at 1,024 discordant pairs, which RS-129 allows. Its
    float is the shared helper's wherever that one does not overflow."""
    n = a + b
    if n == 0:
        return Fraction(1)
    tail = sum(math.comb(n, k) for k in range(min(a, b) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**n))


def headroom_verdict(w10: int, w1: int, a: int, b: int) -> str:
    """Rule H (spec §6) on RS-129's wins: PASS iff ``Fraction(w10 - w1, 1024) >= 6/100`` and the exact McNemar
    ``p(a, b) < 0.01`` (``mcnemar_exact_p``, compared as fractions), else FAIL. ``w10 - w1`` must be ``a - b`` (the
    same paired cases)."""
    if any(type(count) is not int or count < 0 for count in (w10, w1, a, b)) or w10 - w1 != a - b:
        raise ValueError(f"H needs counts with W10 - W1 = a - b, got W10 {w10!r}, W1 {w1!r}, a {a!r}, b {b!r}")
    margin = Fraction(w10 - w1, run_cases.RS129_SIZE) >= H_MARGIN
    return "PASS" if margin and mcnemar_exact_p(a, b) < H_ALPHA else "FAIL"


def check_outcome(row, where: str) -> str | None:
    """A summary row's outcome against its censor state (spec §5); returns its censor key (``fight_cap``,
    ``turn_cap``, or Ruling 2's ``censor.detail_key``), None if uncensored. Anything else is VOID."""
    if not isinstance(row, dict):
        raise _void(f"{where}: its row is not an object")
    outcome = row.get("outcome")
    if type(outcome) is not str or outcome not in rev.OUTCOME_WORDS:
        raise _void(f"{where}: outcome {outcome!r} is not one of {', '.join(rev.OUTCOME_WORDS)}")
    if "censor_reason" not in row:
        raise _void(f"{where}: its row has no censor_reason")
    reason = row["censor_reason"]
    if "terminal_reason" not in row:
        raise _void(f"{where}: its row has no terminal_reason")
    terminal = row["terminal_reason"]
    if outcome != "incomplete":
        if reason is not None or "censor_detail" in row:
            raise _void(f"{where}: outcome {outcome} carries a censor (censor_reason {reason!r}"
                        f"{', a censor_detail' if 'censor_detail' in row else ''})")
        if type(terminal) is not str or rev.OUTCOMES.get(terminal) != outcome:  # the producer's public mapping
            raise _void(f"{where}: outcome {outcome} does not follow from its terminal reason {terminal!r}")
        return None
    if terminal is not None:
        raise _void(f"{where}: an incomplete case has terminal reason {terminal!r}")
    if reason in CAP_CENSORS and type(reason) is str:
        if "censor_detail" in row:
            raise _void(f"{where}: its {reason} censor carries a detail")
        return reason
    if reason not in fault_censors.FAULT_CENSOR_REASONS or type(reason) is not str:
        raise _void(f"{where}: an incomplete case names censor {reason!r}, not {', '.join(CAP_CENSORS)} or a "
                    f"Ruling-2 reason ({', '.join(fault_censors.FAULT_CENSOR_REASONS)})")
    detail = row.get("censor_detail")
    censor = fault_censors.censor_from_json({"reason": reason, "detail": detail, "gameplay_recorded": None})
    try:
        key = fault_censors.detail_key(reason, detail)
    except ValueError as error:
        raise _void(f"{where}: {error}") from None
    if censor is None or censor.key != key:  # exactly the allow-listed detail, no other field
        raise _void(f"{where}: its {reason} censor detail is not the exact allow-listed detail")
    return key


def _arm_summary(summary, jid: str, player: str, kinds: str, panel: dict, cases: dict, g_run: str, *,
                 student: dict | None = None) -> dict:
    """One arm job's checked ``eval/summary.json``: its rows by case id, exactly the panel's cases of ``kinds``.
    M2's ``s1b`` (``student``: ``admitted_student``'s receipt) records the admitted entry's checkpoint (the hash of
    its chosen files' digests), summary (``digests["summary.json"]``) and admission ``{"route": "admitted", "seq",
    "scope": "production"}``; M1's players are unchanged."""
    if (player == "s1b") != (student is not None):
        raise ValueError(f"_arm_summary: player {player!r} with student {student!r}")
    if not isinstance(summary, dict) or not isinstance(summary.get("provenance"), dict):
        raise _void(f"job {jid}: its eval summary is not a summary object")
    provenance = summary["provenance"]
    receipt = provenance.get("student") if isinstance(provenance.get("student"), dict) else {}
    found = {"schema": summary.get("schema"), "result": summary.get("result"), "panel": summary.get("panel"),
             "manifest_sha256": summary.get("manifest_sha256"), "kinds": summary.get("kinds"),
             "panel_cases": summary.get("panel_cases"), "panel_size": provenance.get("panel_size"),
             "learner_revision": summary.get("learner_revision"), "dirty": summary.get("dirty"),
             "gym_revision": summary.get("gym_revision"), "rules_epoch": provenance.get("rules_epoch"),
             "player": summary.get("player")}
    wanted = {"schema": rev.SCHEMA_V2, "result": "complete", "panel": panel["panel"],
              "manifest_sha256": panel["panel_sha256"], "kinds": [kinds], "panel_cases": panel["cases"],
              "panel_size": panel["cases"], "learner_revision": g_run, "dirty": False,
              "gym_revision": run_cases.RS129_GYM_REVISION, "rules_epoch": EPOCH,
              "player": "teacher" if player == "10x" else "student"}
    if player == "s1":
        found.update(checkpoint=summary.get("checkpoint_sha256"), s1_summary=receipt.get("training_summary_sha256"))
        wanted.update(checkpoint=S1CK, s1_summary=S1_SUMMARY)
    elif player == "s1b":
        found.update(checkpoint=summary.get("checkpoint_sha256"), s1b_summary=receipt.get("training_summary_sha256"),
                     admission=receipt.get("admission"))
        wanted.update(checkpoint=student["checkpoint_sha256"], s1b_summary=student["training_summary_sha256"],
                      admission=student["admission"])
    else:
        found.update({key: summary.get(key) for key in ("teacher", "teacher_config_sha256", "teachers_sha256",
                                                        "seed")})
        wanted.update(teacher=TEACHER, teacher_config_sha256=TEACHER_CONFIG_SHA256, teachers_sha256=TEACHERS_SHA256,
                      seed=TEACHER_SEED)
    for name in wanted:
        if not _exact(found[name], wanted[name]):
            raise _void(f"job {jid}: its eval summary records {name} {found[name]!r}, not {wanted[name]!r}")
    rows = summary.get("cases")
    if not isinstance(rows, dict):
        raise _void(f"job {jid}: its eval summary's cases are not an object")
    for case_id, row in rows.items():
        where = f"job {jid} case {case_id}"
        note = cases.get(case_id)
        if note is None:
            raise _void(f"{where}: not a case of the panel")
        check_outcome(row, where)
        if note["kind"] != kinds:
            raise _void(f"{where}: an Act {note['act']} {note['kind']} case in a --kinds {kinds} job")
        if not all(_exact(row.get(key), note[key]) for key in ("act", "kind", "panel_index")):
            raise _void(f"{where}: its act, kind and panel index are not its annotation's")
    missing = sorted(set(case_id for case_id, note in cases.items() if note["kind"] == kinds) - set(rows))
    if missing:
        raise _void(f"job {jid}: its eval summary misses {len(missing)} {kinds} case(s) of the panel ({missing[0]})")
    counts = Counter(row["outcome"] for row in rows.values())
    outcomes = {word: counts[word] for word in rev.OUTCOME_WORDS}
    reconciled = {"counts": {"cases": len(rows), **outcomes}, **fault_censors.tallies(rows.values()),
                  "counts_by_kind": {kinds: {"cases": len(rows), **outcomes}}}
    for name, want in reconciled.items():  # the producer's aggregates must be its rows' (the rows stay H's source)
        if not _exact(summary.get(name), want):
            raise _void(f"job {jid}: its eval summary's {name} {summary.get(name)!r} is not its rows' {want!r}")
    return rows


def arm_contract(facts, lane: str, panel: dict, cases: dict, *, student: dict | None = None) -> dict:
    """A settled arm lane (spec §5; H's, or M2's ``dx2-rs-*`` with ``student`` for S1b's): each job's record checks
    and its ``eval/summary.json`` read once against its recorded digest and checked (``_arm_summary``). Returns
    ``{player: {"lane", "jobs": {job ID: record SHA}, "rows": {case id: row}}}``. Raises a STOP for an unsettled
    lane, VOID for any other breach."""
    rows_of = ARMS[lane] if lane in ARMS else M2_ARMS[lane]
    lane = effective_lane(facts, lane)
    spec, records = _settled(facts, lane)
    out = {}
    for job, (label, player, kinds, _, _) in zip(spec["jobs"], rows_of, strict=True):
        jid = cb.job_id(lane, label)
        rec = records[jid]
        try:
            loaded, record_sha = nr.load_job(jid)
            if loaded != rec:
                raise nr.AdmissionRefused(f"job {jid}: its host record changed while it was read")
            nr.require_designated_output(rec)
        except nr.AdmissionRefused as error:
            raise _void(f"lane {lane}: {error}") from None
        data = _read_sole_output(rec, rev.SUMMARY)
        summary = _strict(data.decode("utf-8"), f"job {jid} eval summary")
        rows = _arm_summary(summary, jid, player, kinds, panel, cases, facts.plan.g_run,
                            student=student if player == "s1b" else None)
        arm = out.setdefault(player, {"lane": lane, "jobs": {}, "rows": {}})
        if set(rows) & set(arm["rows"]):
            raise _void(f"lane {lane}: job {jid}'s cases overlap its arm's other job")
        arm["jobs"][jid] = record_sha
        arm["rows"].update(rows)
    return out


def headroom_score(rows: dict, cases: dict) -> dict:
    """H's arithmetic on checked rows (``{player: {case id: row}}`` over the same cases): W10, W1, a (only 10x
    wins), b (only S1 wins), the exact McNemar p and, per arm, wins, outcomes, censors (by reason and detail key,
    non-wins with no ceiling) and wins by act and kind."""
    wins = {player: {case_id for case_id, row in rows[player].items() if row["outcome"] == "win"}
            for player in PLAYERS}
    a, b = len(wins["10x"] - wins["s1"]), len(wins["s1"] - wins["10x"])
    arms = {}
    for player in PLAYERS:
        cells = {}
        for case_id, note in sorted(cases.items(), key=lambda item: item[1]["panel_index"]):
            cell = cells.setdefault(f"act {note['act']} {note['kind']}", {"cases": 0, "wins": 0})
            cell["cases"] += 1
            cell["wins"] += int(case_id in wins[player])
        outcomes = Counter(row["outcome"] for row in rows[player].values())
        arms[player] = {"wins": len(wins[player]), "outcomes": {word: outcomes[word] for word in rev.OUTCOME_WORDS},
                        **fault_censors.tallies(rows[player].values()), "wins_by_act_kind": dict(sorted(cells.items()))}
    return {"w10": len(wins["10x"]), "w1": len(wins["s1"]), "a": a, "b": b, "p_value": float(mcnemar_exact_p(a, b)),
            "arms": arms}


def derive_headroom(facts, manifest: Path, *, smoke: bool = False) -> dict:
    """H's document, derived read-only and written nowhere: the panel contract first, then every arm job, then the
    arithmetic. Any breach, an unsettled lane included, is VOID. The smoke applies the same contract to RS-129-smoke
    and its quotas; its verdict is SMOKE."""
    plan = facts.plan
    scheduled = manifest_path(plan, smoke=smoke)
    if Path(manifest).resolve() != scheduled.resolve():
        raise _void(f"{manifest} is not the manifest the arms were scheduled on ({scheduled})")
    try:
        panel, cases = _panel_contract(facts, scheduled, smoke=smoke)
        arms = {}
        for lane in HEADROOM_LANES[smoke]:
            arms.update(arm_contract(facts, lane, panel, cases))
    except Stop as stop:  # H reads only settled lanes: anything else is no evidence
        raise _void(f"headroom: {stop}") from None
    for player in PLAYERS:
        if player not in arms or set(arms[player]["rows"]) != set(cases):
            raise _void(f"headroom: the {player} arm does not cover the panel's {len(cases)} cases exactly once")
    score = headroom_score({player: arms[player]["rows"] for player in PLAYERS}, cases)
    verdict = "SMOKE" if smoke else headroom_verdict(score["w10"], score["w1"], score["a"], score["b"])
    return {"schema": HEADROOM_SCHEMA, "panel": panel["panel"], "manifest": panel["manifest"],
            "panel_sha256": panel["panel_sha256"], "cases": panel["cases"], "g_run": plan.g_run,
            "rule": (f"PASS iff Fraction(W10 - W1, {run_cases.RS129_SIZE}) >= Fraction(6, 100) and "
                     "the exact McNemar p(a, b) < Fraction(1, 100); censored cases are non-wins"),
            "w10": score["w10"], "w1": score["w1"], "a": score["a"], "b": score["b"], "p_value": score["p_value"],
            "arms": {player: {"lane": arms[player]["lane"], "jobs": dict(sorted(arms[player]["jobs"].items())),
                              **score["arms"][player]} for player in PLAYERS},
            "verdict": verdict}


def cmd_headroom(facts, manifest: Path, *, smoke: bool) -> tuple[dict, int]:
    """Derive H and write its document by exclusive create; exit 0 PASS (or SMOKE), 5 FAIL."""
    path = headroom_path(facts.plan, smoke=smoke)
    if os.path.lexists(path):
        raise _void(f"{path} exists: H's document is never written twice")
    document = derive_headroom(facts, manifest, smoke=smoke)
    write_exclusive(path, document, "H's document")
    return document, EXIT_FAIL if document["verdict"] == "FAIL" else EXIT_OK


# -- prerequisites, the budget and the spec --------------------------------------------------------------------------

def collection_handoff(plan: rss.Plan, facts) -> dict:
    """``spec dx-col``'s prerequisite: H's stored document must be, byte for byte, H re-derived now
    (``derive_headroom``) from RS-129 and the closed arm lanes, so the document is never trusted on its own; an
    edited or foreign document is VOID. No document, or H's FAIL, is a STOP."""
    path = headroom_path(plan, smoke=False)
    if not os.path.lexists(path):
        raise Stop(f"spec dx-col needs headroom rule H's PASS document {path}: there is none")
    try:  # from the trusted root, a regular file only, never blocking (a FIFO is refused, not waited on)
        fd, _ = ei._open_policy_directory(path.parent, "H's document directory")
        try:
            stored = ei._read_leaf(fd, path.name, "H's document")
        finally:
            os.close(fd)
    except ei.NativeTrustError as error:
        raise _void(str(error)) from None
    derived = derive_headroom(facts, manifest_path(plan, smoke=False))
    if stored != spec_text(derived).encode("utf-8"):
        try:
            document = _strict(stored.decode("utf-8"), f"H's document {path}")
            differ = sorted(key for key in set(document) | set(derived) if document.get(key) != derived.get(key))
        except (rss.StepsError, UnicodeDecodeError, AttributeError):
            differ = ["the whole document"]
        raise _void(f"{path} is not H re-derived from its panel and jobs (differs: {', '.join(differ) or 'bytes'})")
    if derived["verdict"] != "PASS":
        raise Stop(f"H is {derived['verdict']} ({path}): no collection, the project stops before labelling")
    return {"document": str(path), "sha256": hashlib.sha256(stored).hexdigest(), "verdict": derived["verdict"],
            "panel_sha256": derived["panel_sha256"]}


def check_teachers(plan: rss.Plan) -> None:
    """The 10x lanes' teachers file at the gated root (clean at G_1) is the pinned one."""
    path = plan.root / rss.TEACHERS
    if hashlib.sha256(path.read_bytes()).hexdigest() != TEACHERS_SHA256:
        raise _void(f"{path} is not the pinned teachers file {TEACHERS_SHA256}")


def prerequisite(plan: rss.Plan, facts, lane: str) -> dict | None:
    """A lane's own prerequisite: the smoke panel (dx-smoke-eval), RS-129 (the arms), H's PASS (dx-col)."""
    if lane in ARMS:
        if any(row[1] == "10x" for row in ARMS[lane]):
            check_teachers(plan)
        smoke = lane == "dx-smoke-eval"
        return panel_contract(facts, manifest_path(plan, smoke=smoke), smoke=smoke)
    if lane == "dx-col":
        return collection_handoff(plan, facts)
    return None


def project_commitment(lanes: dict) -> float:
    """The project's commitment in core-h: every ledger lane named ``dx-*`` (M1) or ``dx2-*`` (M2), as
    ``pg_long.commitment_core_h`` counts it (an open lane its reservation or more, a closed one its reconciled
    spend)."""
    return float(sum(pl.commitment_core_h(lane) for name, lane in lanes.items()
                     if name.startswith(("dx-", "dx2-"))))


def write_spec(path: Path, spec: dict) -> None:
    """The lane spec, by exclusive create (never over an existing file)."""
    write_exclusive(path, spec, "a spec")


def write_exclusive(path: Path, document: dict, what: str) -> None:
    """``spec_text(document)`` at ``path`` by exclusive create (never over an existing file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(spec_text(document))
    try:
        os.link(temporary, path)
    except FileExistsError:
        raise _void(f"{path} exists: {what} is never written twice") from None
    finally:
        temporary.unlink()


def cmd_spec(facts, lane: str) -> dict:
    plan = facts.plan
    if lane in (*M2_ORDER, *M2_REPLAYS, *M2_SECOND_REPLAYS, *M2_NO_REPLAYS):
        return cmd_spec_m2(facts, lane)
    if lane not in LANE_ORDER:
        raise _void(f"{lane!r} is not a DISTILL-10X lane ({', '.join(LANE_ORDER)})")
    lanes = facts.lanes()
    for earlier in LANE_ORDER[:LANE_ORDER.index(lane)]:
        _settled(facts, earlier, lanes)
    if lane in lanes:
        raise Stop(f"lane {lane} was already admitted ({lanes[lane]['status']}); lane names are never reused")
    path = spec_path(plan, lane)
    if os.path.lexists(path):
        raise _void(f"{path} exists: a spec is never written twice")
    checked = prerequisite(plan, facts, lane)
    spec, reservation, limits = build_lane(plan, facts, lane, lanes)
    commitment = project_commitment(lanes)
    room = PROJECT_CAP - commitment - reservation
    if commitment + reservation + M2_REPLAY_RESERVE > PROJECT_CAP + 1e-9:
        raise Stop(f"the project cap: {commitment:.6f} core-h committed plus {lane}'s reservation {reservation:g} plus "
                   f"the M2 replay reserve {M2_REPLAY_RESERVE:g} exceeds {PROJECT_CAP:g} core-h")
    ledger = ledger_view(plan)
    if ledger["halted"] or ledger["cap_reached"]:
        raise Stop(f"the ledger is {'HALTed' if ledger['halted'] else 'at cap_reached'}: it admits no lane")
    if ledger["committed_cpu_s"] + reservation * cb.CORE_H_CPU_S > ledger["cap_core_h"] * cb.CORE_H_CPU_S:
        raise Stop(f"the ledger cap: {ledger['committed_cpu_s'] / cb.CORE_H_CPU_S:.6f} core-h committed plus "
                   f"{lane}'s reservation {reservation:g} exceeds its {ledger['cap_core_h']:g} core-h cap")
    write_spec(path, spec)
    commands = [[str(part) for part in command]
                for command in pl.lane_commands(plan, spec, reservation, spec_path=path)]
    out = {"lane": lane, "spec_file": str(path), "lane_spec": spec, "commands": commands,
           "shell": [rss._shell(command) for command in commands], "reservation_core_h": reservation,
           "commitment_core_h": commitment, "m2_reserve_core_h": M2_REPLAY_RESERVE, "room_core_h": room,
           "project_cap_core_h": PROJECT_CAP,
           "ledger": {"cap_core_h": ledger["cap_core_h"],
                      "committed_core_h": ledger["committed_cpu_s"] / cb.CORE_H_CPU_S}}
    if limits is not None:
        out["limits"] = limits
    if checked is not None:
        out["headroom" if lane == "dx-col" else "panel"] = checked
    return out


def cmd_sources(facts, lane: str) -> dict:
    """A closed recording lane's evidence (M1's at ``G_1``, through ``m1_facts``; ``dx2-smoke-rec`` at ``--g-run``),
    or a report lane's chunks (``report_jobs``)."""
    if lane in REPORT_LANES:
        return {"lane": effective_lane(facts, lane),
                "jobs": [{key: job[key] for key in ("job", "arm", "runs", "summary_sha256")}
                         for job in report_jobs(facts, lane)]}
    if lane in M1_RECORDING:
        facts = m1_facts(facts.plan)
    jobs = recording_contract(facts, lane)
    out = {"lane": effective_lane(facts, lane), "runs": [job["runs"] for job in jobs],
           "jobs": [{key: job[key] for key in ("job", "runs", "summary_sha256", "fight_starts_sha256")}
                    for job in jobs]}
    if lane == RSS:  # dx-col's limits, measured from this closed lane
        _, _, size, chunks = RECORDING["dx-col"]
        out["dx_col_limits"] = pl.measure(facts, facts.lanes(), RSS, target_runs=size * chunks)
    return out


# == DISTILL-10X M2 (plan 2026-12-15): lanes, the booking forecast, the collection, labels, dataset and admission ======

M1_REVISION = "cada1af05b54a4eeca0e3527c47164f4f2988e24"  # G_1: M1's evidence is read there, whatever --g-run is
PROJECT_CAP_M2 = 240.0  # core-h (user ruling 2026-12-15; M1's lanes keep PROJECT_CAP's 205 checks)
TRAIN_TIMEOUT_S = 14400  # dx2-train's fixed four-hour bound
TRAIN_EXPECTED_CORE_H = 5.834  # 2,625 steps at about 8 CPU-s each
LABEL_SEED, SMOKE_LABEL_SEED = 2026121401, 2026121403
LABEL_CPU_S_ESTIMATE = 39.72  # CPU-s per attempted fight until dx2-lab1 measures c1
ABANDON_CORE_H = 170.0  # P = c1 x PLANNED fights / 3600 above this abandons (decision)
S1B_CONFIG = Path("configs/neural/distill-gym-1.2.9/s1b.toml")
S1B_SMOKE_CONFIG = Path("configs/neural/distill-gym-1.2.9/s1b-smoke.toml")
S1B_CONFIG_SHA256 = "ed54017b45d9d046c9324e99c050a349879975bb5225d46e3b9a40dde8367a6c"  # epoch_import's pin too
S1B_SMOKE_CONFIG_SHA256 = "bcb9736c74ffec15d7052952808facf5186d15e5be76953b3494d4889bb43b95"  # never admittable
TRAIN_LABEL = "fit"
TRAIN_JOB = "dx2-train.fit.a1"
M2_ORDER = ("dx2-gated", "dx2-smoke-rec", "dx2-smoke-lab", "dx2-smoke-train", "dx2-smoke-rep", "dx2-rs-s1",
            "dx2-rs-10x", "dx2-lab1", "dx2-lab", "dx2-lab-s", "dx2-lab-r", "dx2-train", "dx2-rs-s1b", "dx2-rep-s1",
            "dx2-rep-s1b", "dx2-rep-10x")
# Fix 2 (user ruling 2026-12-16): the resume lanes, which exist only after a failed dx2-lab chunk (``lab_resumed``):
# the straggler ``dx2-lab-s`` (the failed job's shard, alone, under a four-hour bound) and the rest ``dx2-lab-r`` (the
# shards whose dx2-lab job never started). After a dx2-lab that settled normally they are skipped, never predecessors.
LAB, STRAGGLER, REST = "dx2-lab", "dx2-lab-s", "dx2-lab-r"
RESUME_LANES = (STRAGGLER, REST)
STRAGGLER_TIMEOUT_S = 14400
# A failed M2 lane L may be replayed once, on a user ruling, as L-2: exactly L's spec under that name, at the current
# --g-run (``replay_refusal``); every later read of L reads L-2 (``effective_lane``). L-3 parses only to be refused.
# The resume lanes are never replayed: their L-2 and L-3 parse only to be refused.
M2_REPLAYS = {f"{lane}-2": lane for lane in M2_ORDER if lane not in RESUME_LANES}
M2_SECOND_REPLAYS = {f"{lane}-3": lane for lane in M2_ORDER if lane not in RESUME_LANES}
M2_NO_REPLAYS = {f"{lane}-{n}": lane for lane in RESUME_LANES for n in (2, 3)}
# dx2-gated's selectors, serial. The historical label selectors (--distill-native, --distill-runcases) read gym-1.2.4
# inputs and cannot pass on gym-1.2.9 (docs/gym-repin.md); the live dx2-smoke-lab lane exercises the native labeller.
M2_SELECTORS = ("--distill-10x", "--distill-train", "--repin-129-gym", "--repin-129-censor")
# PLANNED (the collection's only accepted build): each shard's entries in shard-index order from 10000·2 + 0, train
# shards first. 9,714 fights: 9,177 train in 20000-20035 (35 x 256, then 217), 537 validation in 20036-20038.
PLANNED = {"train": (256,) * 35 + (217,), "validation": (256, 256, 25)}
COLLECTION = {False: (2, 34), True: (3, 35)}  # (cycle, round): dx-col's collection, and the smoke's
COLLECTION_LANES = {False: "dx-col", True: "dx2-smoke-rec"}
LABEL_LANES = {False: ("dx2-lab1", "dx2-lab"), True: ("dx2-smoke-lab",)}
GAMEPLAY_CPUS = 8
LABEL_LAB1_TIMEOUT_S = 7200
SMOKE_LABEL_TIMEOUT_S = SMOKE_TRAIN_TIMEOUT_S = 1800
SMOKE_CASE_LIMIT = 4
# The dx2-rs arms: M1's jobs and argv (dx2-rs-10x at 3 x M1's walls), and S1b's.
M2_ARMS = {"dx2-rs-s1": (("boss", "s1", "boss", 2, 3600), ("elite", "s1", "elite", 2, 3600)),
           "dx2-rs-10x": (("boss", "10x", "boss", 8, 11820), ("elite", "10x", "elite", 8, 4860)),
           "dx2-rs-s1b": (("boss", "s1b", "boss", 2, 3600), ("elite", "s1b", "elite", 2, 3600))}
# Report-shaped argmax chunks (stage2-train round 37, seed 2026120201): (label, arm, first run, timeout s) for the
# smoke; the report lanes' arm, chunk timeout and parallel, each 64 chunks of 8 over runs 0-511.
REPORT_ROUND, REPORT_SEED, REPORT_RUNS, REPORT_CHUNK = 37, 2026120201, 512, 8
SMOKE_REPORT = (("s1", "s1", 65280, 600), ("s1-student", "s1-student", 65288, 600), ("10x", "10x", 65296, 2460))
REPORT_LANES = {"dx2-smoke-rep": None, "dx2-rep-s1": ("s1", 600, 2), "dx2-rep-s1b": ("s1b", 600, 2),
                "dx2-rep-10x": ("10x", 2460, 1)}
SEARCH_KINDS = "elite,boss"
# The lane table's reservations and expected spend (core-h); dx2-lab's reservation is the label rule's and the label
# lanes' expected spend is c x their planned fights.
M2_RESERVATIONS = {"dx2-gated": 8.0, "dx2-smoke-rec": 2.0, "dx2-smoke-lab": 9.4, "dx2-smoke-train": 4.7,
                   "dx2-smoke-rep": 10.133334, "dx2-rs-s1": 4.4, "dx2-rs-10x": 38.4, "dx2-lab1": 16.666667,
                   "dx2-train": 32.666667, "dx2-rs-s1b": 4.4, "dx2-rep-s1": 4.655589, "dx2-rep-s1b": 4.655589,
                   "dx2-rep-10x": 17.758103}
M2_EXPECTED = {"dx2-gated": 1.0, "dx2-smoke-rec": 0.2, "dx2-smoke-lab": 0.2, "dx2-smoke-train": 0.1,
               "dx2-smoke-rep": 0.3, "dx2-rs-s1": 0.09, "dx2-rs-10x": 11.76, "dx2-train": TRAIN_EXPECTED_CORE_H,
               "dx2-rs-s1b": 0.09, "dx2-rep-s1": 0.67, "dx2-rep-s1b": 0.67, "dx2-rep-10x": 11.81}
LABEL_FACTOR = 1.5  # the approved term: 1.5 x c1 x F_rest
DECISION_ROWS = 224_000  # the decision's "about 224k rows": total rows (train plus validation)
STEPS, BATCH_ROWS = 2625, 512  # s1b.toml's fixed step count and batch
PROJECTION_SCHEMA = "spire-learn-distill-10x-projection-v1"
DATASET_SCHEMA = "spire-learn-distill-10x-dataset-v1"
COLLECTION_SCHEMA = "spire-learn-distill-10x-collection-v1"
CONTROLLER_ROOT = Path(__file__).resolve().parents[2]  # this checkout (spire-learn-steps), not the gated root
_FIT = 1e-9  # a cap check's float allowance (an exact fit is never lost to rounding; 1e-6 over is refused)


def m1_facts(plan: rss.Plan):
    """M1's evidence reader: the same host state and gated root, at ``M1_REVISION`` (``G_1``). Every M1 evidence
    read in M2 uses it, so M1's lanes settle at ``G_1`` whatever ``--g-run`` (``G_2``) is."""
    return pl.Facts(pl.make_plan(plan.state_dir, plan.root, M1_REVISION))


def m1_evidence(plan: rss.Plan) -> dict:
    """Every M2 lane's M1 prerequisite: ``dx-rss`` and ``dx-col`` settled at ``G_1`` (their specs regenerated, byte
    for byte) and headroom rule H's PASS re-derived from its panel and arm lanes there."""
    m1 = m1_facts(plan)
    lanes = m1.lanes()
    for lane in (RSS, "dx-col"):
        _settled(m1, lane, lanes)
    return {"g_1": M1_REVISION, "settled": [RSS, "dx-col"], "headroom": collection_handoff(m1.plan, m1)}


# -- a failed M2 lane's one replay -----------------------------------------------------------------------------------

def effective_lane(facts, lane: str, lanes: dict | None = None) -> str:
    """The lane that stands for M2 lane ``lane``: its replay ``<lane>-2`` once that was admitted to the ledger or
    specced, else ``lane`` itself (an M1 lane is always itself). A failed lane is never settled (its HALT stays in the
    ledger's history), so before its replay every read of it STOPs."""
    replay = f"{lane}-2"
    if lane not in M2_ORDER or lane in RESUME_LANES:  # M1's lanes and the resume lanes are never replayed
        return lane
    lanes = facts.lanes() if lanes is None else lanes
    return replay if replay in lanes or os.path.lexists(spec_path(facts.plan, replay)) else lane


def replay_refusal(facts, lane: str, lanes: dict) -> None:
    """Raise a STOP unless ``lane`` (``<L>-2``) may replay M2 lane L now: L closed in the ledger, the ledger's HALT
    history naming L (``_halted_lane``), the ledger not HALTed now (the user's ruling cleared it) and ``<L>-2`` never
    admitted or specced. ``<L>-3`` is always refused: each lane is replayed once. A resume lane is never replayed,
    and ``dx2-lab-2`` is refused once a resume lane was admitted or specced (the two routes never mix)."""
    if lane in M2_NO_REPLAYS:
        base = M2_NO_REPLAYS[lane]
        raise Stop(f"lane {base} is never replayed (fix 2): {lane} is for the user")
    if lane in M2_SECOND_REPLAYS:
        base = M2_SECOND_REPLAYS[lane]
        raise Stop(f"lane {base} is replayed at most once, as {base}-2: {lane} is for the user")
    base = M2_REPLAYS[lane]
    status = (lanes.get(base) or {}).get("status")
    if status != "closed":
        raise Stop(f"lane {lane} replays {base}, which is {'not admitted' if status is None else status}, not closed")
    ledger = ledger_view(facts.plan)
    if _halted_lane(ledger["halts"], base) is None:
        raise Stop(f"lane {base} never HALTed the ledger: only a failed lane is replayed")
    if ledger["halted"]:
        raise Stop(f"the ledger is HALTed: {base}'s replay needs the user's ruling recorded by clear-halt first")
    if lane in lanes or os.path.lexists(spec_path(facts.plan, lane)):
        raise Stop(f"lane {base} was replayed as {lane} already: each M2 lane is replayed once")
    if base == LAB and any(name in lanes or os.path.lexists(spec_path(facts.plan, name)) for name in RESUME_LANES):
        raise Stop(f"lane {LAB} is resumed through {', '.join(RESUME_LANES)}: it is not also replayed as {lane}")


# -- fix 2: resuming dx2-lab after one failed chunk ------------------------------------------------------------------

_LAB_JOB_FAILED = re.compile(rf"lane {re.escape(LAB)}: job ({re.escape(LAB)}\.[^ ]+) failed \(([^()]*)\)\Z")


def lab_resumed(facts, lanes: dict | None = None) -> bool:
    """Whether ``dx2-lab`` stands for its partial evidence (``lab_partial``): a HALT in the ledger's history names
    it and it was never replayed (no ``dx2-lab-2`` admitted or specced). Otherwise it is read as any lane (settled,
    or through its replay) and the resume lanes are skipped."""
    lanes = facts.lanes() if lanes is None else lanes
    if effective_lane(facts, LAB, lanes) != LAB:
        return False
    return _halted_lane(ledger_view(facts.plan)["halts"], LAB) is not None


def lab_partial(facts, lanes: dict | None = None) -> dict:
    """``dx2-lab``'s partial evidence after one failed chunk (fix 2), the only reading of a resumed ``dx2-lab``
    (never "settled"): the lane closed and never replayed; exactly one HALT in the ledger's history naming it, and
    that one ``lane dx2-lab: job <jid> failed (<outcome>)`` of a scheduled job; its stored spec the one regenerated
    now, admitted with its limits; its booked jobs a subset of its schedule holding that job, with host records for
    exactly them, each the rendering of its scheduled job from the ledger's header with no C11 trip. The failed job's
    record and booking both show status ``failed`` (a timeout included); every other booked job succeeded
    (``require_success`` at ``--g-run`` and a ``success`` booking); every booked record also passes
    ``cpu_budget.validate_job_record`` against its booking; the scheduled jobs never booked never started. Any breach
    is a STOP.

    Returns the regenerated spec and what it was built from, the successful jobs' records by job ID, the failed job
    (its ID, scheduled job, record and whether the runner timed it out) and the jobs never started, in schedule
    order."""
    plan = facts.plan
    lanes = facts.lanes() if lanes is None else lanes
    status = (lanes.get(LAB) or {}).get("status")
    if status != "closed":
        raise Stop(f"lane {LAB} is {'not admitted' if status is None else status}, not closed: it is not resumed")
    if effective_lane(facts, LAB, lanes) != LAB:
        raise Stop(f"lane {LAB} was replayed as {LAB}-2: it is not resumed")
    ledger = ledger_view(plan)
    named = [reason for reason in ledger["halts"] if _halted_lane([reason], LAB) is not None]
    if len(named) != 1:
        raise Stop(f"lane {LAB}: the ledger's history holds {len(named)} HALTs naming it, not exactly one failed job")
    match = _LAB_JOB_FAILED.match(named[0])
    if match is None:
        raise Stop(f"lane {LAB}'s HALT ({named[0]}) names no failed job")
    failed = match.group(1)
    spec, _, built = build_lane(plan, facts, LAB, lanes)
    _stored_spec(plan, LAB, spec)
    scheduled = {cb.job_id(LAB, job["label"]): job for job in spec["jobs"]}
    if failed not in scheduled:
        raise Stop(f"lane {LAB}'s HALT names job {failed}, not one of its scheduled jobs")
    booked = facts.booked(LAB)
    if failed not in booked or not set(booked) <= set(scheduled):
        raise Stop(f"lane {LAB}: the ledger booked {booked}, not a subset of its scheduled jobs holding {failed}")
    try:
        records = facts.records(LAB)
    except rss.StepsError as error:
        raise Stop(f"lane {LAB}: {error}") from None
    found = {rec["job_id"]: rec for rec in records}
    if len(found) != len(records) or set(found) != set(booked):
        raise Stop(f"lane {LAB}: its host records {sorted(found)} are not exactly its booked jobs {booked}")
    header = _admitted_as_specced(ledger, LAB, spec)
    logs = nr.state_directory() / cb.LOGS_SUBDIR
    for jid in booked:
        booking = ledger["jobs"].get(jid)
        outcome = (booking or {}).get("end_status")
        # The host reader validated the record without its booking; validate it against its booking too, so a
        # record that contradicts its booking (a never_booked end block on a booked job, another lane, CPUs, timeout
        # or bound) is refused here.
        checked = cb.validate_job_record(found[jid], jid, booking, logs_dir=logs)
        if not isinstance(checked, cb.ValidRecord):
            raise Stop(f"lane {LAB}: job {jid}'s host record contradicts its booking ({checked})")
        rec = checked.rec
        _check_job(plan, LAB, jid, scheduled[jid], rec, header, success=jid != failed)
        if jid == failed:  # an affirmative failure in both: the record's end status and the booking's
            end = rec.get("end") if isinstance(rec.get("end"), dict) else {}
            if (rec.get("phase") != "ended" or rec.get("expected_failure") is not None
                    or end.get("status") != "failed" or outcome != "failed"):
                raise Stop(f"lane {LAB}: job {failed}'s record (end status {end.get('status')!r}) and booking (end "
                           f"status {outcome!r}) do not both show the failure its HALT names")
        elif outcome != "success":
            raise Stop(f"lane {LAB}: job {jid} was reconciled {outcome!r}, not success: only {failed} failed")
    unstarted = [jid for jid in scheduled if jid not in booked]
    return {"spec": spec, "built": built, "succeeded": {jid: found[jid] for jid in booked if jid != failed},
            "failed": {"job": failed, "scheduled": scheduled[failed], "record": found[failed],
                       "outcome": match.group(2), "timed_out": pl.timed_out(found[failed])},
            "unstarted": unstarted}


def resume_refusal(facts, lane: str, lanes: dict) -> dict:
    """Raise a STOP unless resume lane ``lane`` may be specced now: ``dx2-lab`` resumed (``lab_resumed``) with its
    partial evidence standing (``lab_partial``), and the ledger not HALTed now (the user's ruling cleared it).
    Returns the partial evidence."""
    if not lab_resumed(facts, lanes):
        raise Stop(f"lane {lane} exists only after a failed {LAB} chunk (a HALT naming {LAB}, never replayed): "
                   f"{LAB} is not resumed")
    if ledger_view(facts.plan)["halted"]:
        raise Stop(f"the ledger is HALTed: {lane} needs the user's ruling recorded by clear-halt first")
    return lab_partial(facts, lanes)


def _shard_of(job: dict) -> int:
    return int(_flag(job["args"], "--shards").partition(":")[0])


def planned_entries() -> dict[int, int]:
    """``PLANNED``'s planned fights by shard index (20000 onwards, train shards first)."""
    shards = [*PLANNED["train"], *PLANNED["validation"]]
    return {run_cases.shard_index(COLLECTION[False][0], j): n for j, n in enumerate(shards)}


def resume_figures(evidence: dict) -> dict:
    """Both resume lanes from ``dx2-lab``'s partial evidence (pure): their jobs, exactly ``dx2-lab``'s jobs for the
    same shards (its builder's, the same args) with only the straggler's timeout changed; their planned fights; and
    their (E, R) at dx2-lab's c1. The straggler: the failed job's shard at ``STRAGGLER_TIMEOUT_S``, booked at its
    bound. The rest: the jobs never started, in shard order, at dx2-lab's timeout, booked ``ceil_core_h(1.5 x c1 x
    F_U / 3600)``, with the last-launch floor ``(F_U - F_last) x c1 / 3600 + k x bound`` over its last ``k = min(2,
    n)`` jobs only a check."""
    spec, built = evidence["spec"], evidence["built"]
    c1, planned = built["lab1"]["c1"], planned_entries()
    by_id = {cb.job_id(LAB, job["label"]): job for job in spec["jobs"]}
    straggler = [{**evidence["failed"]["scheduled"], "timeout": STRAGGLER_TIMEOUT_S}]
    rest = sorted((dict(by_id[jid]) for jid in evidence["unstarted"]), key=_shard_of)
    fights = {name: sum(planned[_shard_of(job)] for job in jobs) for name, jobs in ((STRAGGLER, straggler),
                                                                                   (REST, rest))}
    bound = rss.bound_core_h(GAMEPLAY_CPUS, built["label_rule"]["timeout_s"])
    last = rest[-2:]
    rest_rule = {"c1_cpu_s_per_fight": c1, "timeout_s": built["label_rule"]["timeout_s"], "bound_core_h": bound,
                 "f_u": fights[REST], "f_last": sum(planned[_shard_of(job)] for job in last), "last_jobs": len(last),
                 "reservation_core_h": rss.ceil_core_h(LABEL_FACTOR * c1 * fights[REST] / cb.CORE_H_CPU_S)}
    rest_rule["last_launch_floor_core_h"] = ((rest_rule["f_u"] - rest_rule["f_last"]) * c1 / cb.CORE_H_CPU_S
                                             + len(last) * bound)
    rest_rule["floor_fits"] = floor_fits(rest_rule["last_launch_floor_core_h"], rest_rule["reservation_core_h"])
    reservations = {STRAGGLER: rss.ceil_core_h(sum(rss.bound_core_h(job["cpus"], job["timeout"])
                                                   for job in straggler)),
                    REST: rest_rule["reservation_core_h"]}
    return {"jobs": {STRAGGLER: straggler, REST: rest}, "fights": fights, "rest_rule": rest_rule,
            "estimates": {name: (c1 * fights[name] / cb.CORE_H_CPU_S, reservations[name]) for name in RESUME_LANES}}


def build_resume_lane(plan: rss.Plan, facts, lane: str, lanes: dict) -> tuple[dict, float, dict]:
    """A resume lane's spec (the straggler parallel 1, the rest parallel 2), its reservation and what it was built
    from (``dx2-lab``'s collection pin and lab1, the failed job, the shards, both lanes' estimates and the rest's
    rule). No job, or a rest lane with none, is a STOP."""
    evidence = lab_partial(facts, lanes)
    figures = resume_figures(evidence)
    jobs = figures["jobs"][lane]
    if not jobs:
        raise Stop(f"lane {lane} has no shard to label: {LAB}'s every other job was booked")
    spec = rss.lane_spec(lane, jobs, parallel=1 if lane == STRAGGLER else 2)
    used = {key: evidence["built"][key] for key in ("collection", "collection_sha256", "lab1")}
    built = {**used, "failed_job": evidence["failed"]["job"], "failed_outcome": evidence["failed"]["outcome"],
             "failed_timed_out": evidence["failed"]["timed_out"], "shards": [_shard_of(job) for job in jobs],
             "fights": figures["fights"][lane], "estimates": figures["estimates"]}
    if lane == REST:
        built["rest_rule"] = figures["rest_rule"]
    return spec, figures["estimates"][lane][1], built


def resume_handoff(plan: rss.Plan, facts) -> dict:
    """The resume lanes' prerequisite: the stored GO projection's ``lab1`` (its job, c1, charge, fights, wall and
    collection SHA) exactly ``c1_of`` re-derived now and its verdict GO, then the collection checked again now. The
    whole projection is not re-derived: its forecast recorded the commitments before ``dx2-lab`` ran."""
    path = gate_document(plan, "projection.json")
    if not os.path.lexists(path):
        raise Stop(f"the projection {path} has not been written")
    stored = _read_trusted(path, "the projection")
    document = _strict(stored.decode("utf-8"), f"the projection {path}")
    if not isinstance(document, dict) or document.get("schema") != PROJECTION_SCHEMA:
        raise _void(f"{path} is not a {PROJECTION_SCHEMA} document")
    if document.get("verdict") != "GO":
        raise Stop(f"the projection is {document.get('verdict')!r}, not GO: {document.get('reason')}")
    measured = c1_of(facts)
    if not _exact(document.get("lab1"), measured):
        raise Stop(f"the projection's lab1 {document.get('lab1')!r} is not c1 re-derived now {measured!r}")
    checked = collection_contract(facts, collection_manifest(plan, smoke=False))
    return {"verdict": "GO", "projection_sha256": hashlib.sha256(stored).hexdigest(),
            "c1_cpu_s_per_fight": measured["c1"], "collection_sha256": measured["collection_sha256"],
            "checked_collection_sha256": checked["sha256"]}


# -- fix 3: dropping the straggler's shard (user ruling 2026-12-17) ----------------------------------------------------

DROPPED_SHARDS = (20012,)  # the ruling: the shard dx2-lab-s timed out on, twice, leaves the labelled set
DROP_RULING = ("user ruling 2026-12-17, 'Drop 20012, finish M2': dx2-lab-s timed out on shard 20012 at its 14,400 s "
               "bound (as dx2-lab's job had at 4,380 s), so the shard's 256 planned fights leave the labelled set; "
               "dx2-lab-r labels the 23 unstarted shards and M2 finishes as planned")
_STRAGGLER_JOB_FAILED = re.compile(rf"lane {re.escape(STRAGGLER)}: job ({re.escape(STRAGGLER)}\.[^ ]+) failed "
                                   r"\(([^()]*)\)\Z")
TIMEOUT_EXIT = 124  # the runner's exit status for a job it timed out


def straggler_drop(facts, lanes: dict | None = None) -> dict:
    """The drop mode's evidence (fix 3): a resumed ``dx2-lab`` (``lab_partial``) whose straggler failed as the ruling
    describes. ``dx2-lab-s`` is closed, its stored spec the one regenerated now and admitted with its limits; exactly
    one HALT in the ledger's history names it, ``lane dx2-lab-s: job <jid> failed (<outcome>)`` of its one scheduled
    job; the ledger booked exactly that job, whose host record passes ``cpu_budget.validate_job_record`` against its
    booking and is the rendering of its scheduled job; the record's end status and the booking's are both ``failed``,
    and the end shows a runner timeout (exit 124 in the record and ``timed_out`` in its digested
    ``manifest-final.json``); ``dx2-lab``'s failed job also timed out the same way; both failed jobs' learners
    were clean at ``--g-run`` (``_learner_at_g_run``); and the straggler's shards are exactly ``DROPPED_SHARDS``. Any
    breach is a STOP (the mode does not hold). With all of that standing, a ledger HALTed now is ``DropHalted``: the
    drop holds only on a clear ledger, the same for every command."""
    plan = facts.plan
    lanes = facts.lanes() if lanes is None else lanes
    if not lab_resumed(facts, lanes):
        raise Stop(f"lane {LAB} is not resumed: there is no straggler to drop")
    partial = lab_partial(facts, lanes)
    status = (lanes.get(STRAGGLER) or {}).get("status")
    if status != "closed":
        raise Stop(f"lane {STRAGGLER} is {'not admitted' if status is None else status}, not closed: its shard is "
                   "not dropped")
    ledger = ledger_view(plan)
    named = [reason for reason in ledger["halts"] if _halted_lane([reason], STRAGGLER) is not None]
    if len(named) != 1:
        raise Stop(f"lane {STRAGGLER}: the ledger's history holds {len(named)} HALTs naming it, not exactly one failed "
                   "job")
    match = _STRAGGLER_JOB_FAILED.match(named[0])
    if match is None:
        raise Stop(f"lane {STRAGGLER}'s HALT ({named[0]}) names no failed job")
    jid = match.group(1)
    spec, _, _ = build_lane(plan, facts, STRAGGLER, lanes)
    _stored_spec(plan, STRAGGLER, spec)
    scheduled = {cb.job_id(STRAGGLER, job["label"]): job for job in spec["jobs"]}
    if list(scheduled) != [jid]:
        raise Stop(f"lane {STRAGGLER}'s HALT names job {jid}, not its one scheduled job {sorted(scheduled)}")
    booked = facts.booked(STRAGGLER)
    if booked != [jid]:
        raise Stop(f"lane {STRAGGLER}: the ledger booked {booked}, not exactly {jid}")
    try:
        records = facts.records(STRAGGLER)
    except rss.StepsError as error:
        raise Stop(f"lane {STRAGGLER}: {error}") from None
    if [rec["job_id"] for rec in records] != [jid]:
        raise Stop(f"lane {STRAGGLER}: its host records {[rec['job_id'] for rec in records]} are not exactly {jid}")
    header = _admitted_as_specced(ledger, STRAGGLER, spec)
    booking = ledger["jobs"].get(jid)
    checked = cb.validate_job_record(records[0], jid, booking, logs_dir=nr.state_directory() / cb.LOGS_SUBDIR)
    if not isinstance(checked, cb.ValidRecord):
        raise Stop(f"lane {STRAGGLER}: job {jid}'s host record contradicts its booking ({checked})")
    rec = checked.rec
    _check_job(plan, STRAGGLER, jid, scheduled[jid], rec, header, success=False)
    end = rec.get("end") if isinstance(rec.get("end"), dict) else {}
    outcome = (booking or {}).get("end_status")
    if (rec.get("phase") != "ended" or rec.get("expected_failure") is not None or end.get("status") != "failed"
            or outcome != "failed"):
        raise Stop(f"lane {STRAGGLER}: job {jid}'s record (end status {end.get('status')!r}) and booking (end status "
                   f"{outcome!r}) do not both show the failure its HALT names")
    if not (_exact(end.get("final_exit_status"), TIMEOUT_EXIT) and pl.timed_out(rec)):
        raise Stop(f"lane {STRAGGLER}: job {jid} failed without a runner timeout (exit "
                   f"{end.get('final_exit_status')!r}): only a timed-out straggler is dropped")
    original = partial["failed"]
    original_end = original["record"].get("end") if isinstance(original["record"].get("end"), dict) else {}
    if not (_exact(original_end.get("final_exit_status"), TIMEOUT_EXIT) and original["timed_out"]):
        raise Stop(f"lane {LAB}: job {original['job']} failed without a runner timeout (exit "
                   f"{original_end.get('final_exit_status')!r}): only a shard that timed out twice is dropped")
    for name, failed_rec in ((LAB, original["record"]), (STRAGGLER, rec)):
        _learner_at_g_run(plan, name, failed_rec)
    shards = tuple(sorted(_shard_of(job) for job in spec["jobs"]))
    if shards != DROPPED_SHARDS:
        raise Stop(f"lane {STRAGGLER} labelled shards {list(shards)}, not the ruling's {list(DROPPED_SHARDS)}")
    if ledger["halted"]:  # the drop is a ruling's state: under any HALT nothing that depends on it proceeds
        raise DropHalted(f"the ledger is HALTed: the drop of shards {list(DROPPED_SHARDS)} needs the user's ruling "
                         "recorded by clear-halt before anything that depends on it proceeds")
    return {"job": jid, "lab_job": original["job"], "shards": list(shards), "outcome": match.group(2),
            "timed_out": True, "charge_cpu_s": booking.get("charge_cpu_s"), "ruling": DROP_RULING}


class DropHalted(Stop):
    """The drop's evidence stands but the ledger is HALTed now: a STOP everywhere, never a fallback to fix 2."""


def _learner_at_g_run(plan: rss.Plan, lane: str, rec: dict) -> None:
    """A failed job's recorded learner (``require_success``'s revision evidence, without its success checks): clean
    and unchanged, and every recorded revision (registration, end, start, finish) ``--g-run`` with no dirty path."""
    jid, end = rec["job_id"], rec.get("end") if isinstance(rec.get("end"), dict) else {}
    if end.get("learner_clean") is not True or end.get("learner_changed") is not False:
        raise Stop(f"lane {lane}: job {jid}'s learner was not clean and unchanged (learner_clean "
                   f"{end.get('learner_clean')!r}, learner_changed {end.get('learner_changed')!r})")
    for label, state in (("registration", rec.get("revision")), ("end", end.get("revision")),
                         ("start", end.get("learner_start")), ("finish", end.get("learner_end"))):
        if not (isinstance(state, dict) and state.get("head") == plan.g_run and state.get("dirty") == []):
            raise Stop(f"lane {lane}: job {jid}'s learner at {label} is {state!r}, not clean at --g-run {plan.g_run}")


def straggler_dropped(facts, lanes: dict | None = None) -> dict | None:
    """``straggler_drop``'s evidence when the drop mode holds, else None: every other state keeps fix 2's reading
    (``dx2-lab-s`` must settle). A drop whose evidence stands while the ledger is HALTed raises ``DropHalted``, a STOP
    for every command that depends on it."""
    try:
        return straggler_drop(facts, lanes)
    except DropHalted:
        raise
    except Stop:
        return None


def settle_predecessors(facts, lane: str, lanes: dict) -> dict | None:
    """Every M2 lane before ``lane`` (a base lane) settled, each as its effective lane; a resumed ``dx2-lab``
    (``lab_resumed``) through its partial evidence, and the resume lanes only then (otherwise they are skipped). In
    the drop mode (fix 3, ``straggler_dropped``) ``dx2-lab-s`` stands for its drop evidence, never settled. Returns
    that evidence (None outside the drop mode), read once here."""
    resumed = lab_resumed(facts, lanes)
    dropped = (straggler_dropped(facts, lanes) if resumed and STRAGGLER in M2_ORDER[:M2_ORDER.index(lane)]
               else None)
    for earlier in M2_ORDER[:M2_ORDER.index(lane)]:
        if earlier == LAB and resumed:
            lab_partial(facts, lanes)
        elif earlier in RESUME_LANES and not resumed:
            continue
        elif earlier == STRAGGLER and dropped is not None:
            continue  # straggler_dropped checked its evidence
        else:
            _settled(facts, effective_lane(facts, earlier, lanes), lanes)
    return dropped


# -- the label rule and the serial booking forecast ------------------------------------------------------------------

def planned_fights() -> dict:
    """``PLANNED``'s figures: all fights, dx2-lab1's (the first shard), F_rest (the rest) and F_last2 (the last two
    shards, whose jobs run live together)."""
    shards = [*PLANNED["train"], *PLANNED["validation"]]
    return {"total": sum(shards), "first": shards[0], "rest": sum(shards[1:]), "last2": sum(shards[-2:]),
            "shards": len(shards)}


def label_reservation(c: float) -> float:
    """The approved term ``R_lab = ceil_core_h(1.5 x c x F_rest / 3600)``."""
    return rss.ceil_core_h(LABEL_FACTOR * c * planned_fights()["rest"] / cb.CORE_H_CPU_S)


def floor_fits(floor: float, reservation: float) -> bool:
    """The last-launch floor is a check, never a booking: it must not exceed the approved term."""
    return floor <= reservation


def label_rule(c1: float, wall_s: float) -> dict:
    """``dx2-lab``'s limits from the closed ``dx2-lab1``: c1 (CPU-s per attempted fight) and its wall. The timeout is
    ``max(3600, ceil60(3 x wall))``, the booking exactly the approved term, and the last-launch floor
    ``(F_rest - F_last2) x c1 / 3600 + 2 x bound`` (the supervisor counts a live job at its bound) only a check."""
    if not all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in (c1, wall_s)):
        raise _void(f"the label rule needs a positive finite c1 and wall, got {c1!r} and {wall_s!r}")
    figures = planned_fights()
    timeout = max(3600, math.ceil(3 * wall_s / 60) * 60)
    bound = rss.bound_core_h(GAMEPLAY_CPUS, timeout)
    reservation = label_reservation(c1)
    floor = (figures["rest"] - figures["last2"]) * c1 / cb.CORE_H_CPU_S + 2 * bound
    return {"c1_cpu_s_per_fight": c1, "lab1_wall_s": wall_s, "timeout_s": timeout, "bound_core_h": bound,
            "f_rest": figures["rest"], "f_last2": figures["last2"], "reservation_core_h": reservation,
            "last_launch_floor_core_h": floor, "floor_fits": floor_fits(floor, reservation)}


def lane_estimates(c: float) -> dict:
    """Every M2 lane's (expected spend, reservation) in core-h at c CPU-s per attempted fight: the lane table's, the
    label lanes' spend at c and ``dx2-lab``'s reservation the approved term at c."""
    figures = planned_fights()
    out = {lane: (M2_EXPECTED[lane], M2_RESERVATIONS[lane]) for lane in M2_ORDER if lane in M2_EXPECTED}
    out["dx2-lab1"] = (figures["first"] * c / cb.CORE_H_CPU_S, M2_RESERVATIONS["dx2-lab1"])
    out["dx2-lab"] = (figures["rest"] * c / cb.CORE_H_CPU_S, label_reservation(c))
    return out


def _booking(commitment: float, current: tuple, later: list) -> tuple[float, int | None]:
    expected, reservation = current
    best, peak, between = float(reservation), None, 0.0
    for j, (e_j, r_j) in enumerate(later):
        term = expected + between + r_j
        if term > best:
            best, peak = term, j
        between += e_j
    return commitment + best, peak


def booking_need(commitment: float, current: tuple, later: list) -> float:
    """Sol's serial forecast for booking lane k (pure): ``need_k = max(C + R_k, C + E_k + max over later lanes j of
    (sum of E_i for k < i < j, plus R_j))``. ``current`` is (E_k, R_k) and ``later`` the (E, R) of every later lane in
    order; C is the project commitment."""
    return _booking(commitment, current, later)[0]


def forecast_values(lane: str, *, commitment: float, ledger_committed: float, ledger_cap: float, c: float,
                    reservation: float, resume: dict | None = None) -> dict:
    """The forecast for booking ``lane`` at ``reservation`` (pure): the need, the lane that peaks it, the ledger's
    need (``ledger_committed + need - C``) and both caps' separate checks. The resume lanes are later lanes only with
    ``resume`` (``{lane: (E, R)}``, fix 2's resumed ``dx2-lab``); otherwise they are skipped."""
    resume = resume or {}
    estimates = {**lane_estimates(c), **resume}
    later = tuple(name for name in M2_ORDER[M2_ORDER.index(lane) + 1:] if name not in RESUME_LANES or name in resume)
    expected = estimates[lane][0]
    need, peak = _booking(commitment, (expected, reservation), [estimates[name] for name in later])
    ledger_need = ledger_committed + (need - commitment)
    return {"lane": lane, "c_cpu_s_per_fight": c, "commitment_core_h": commitment, "expected_core_h": expected,
            "reservation_core_h": reservation, "need_core_h": need,
            "peak_lane": lane if peak is None else later[peak], "project_cap_core_h": PROJECT_CAP_M2,
            "project_fits": need <= PROJECT_CAP_M2 + _FIT, "ledger_committed_core_h": ledger_committed,
            "ledger_need_core_h": ledger_need, "ledger_cap_core_h": ledger_cap,
            "ledger_fits": ledger_need <= ledger_cap + _FIT,
            "later": [{"lane": name, "expected_core_h": estimates[name][0], "reservation_core_h": estimates[name][1]}
                      for name in later]}


def forecast(facts, lane: str, *, reservation: float | None = None, c1: float | None = None,
             resume: dict | None = None) -> dict:
    """``forecast_values`` now: C is the project commitment (every ``dx-*`` and ``dx2-*`` lane; a settled lane counts
    its reconciled charge there and is never a later lane), the ledger as it stands, and c the measured c1 once
    ``dx2-lab1`` is behind the lane (else ``LABEL_CPU_S_ESTIMATE``); ``resume`` as ``forecast_values``."""
    if c1 is None:
        c1 = c1_of(facts)["c1"] if M2_ORDER.index(lane) > M2_ORDER.index("dx2-lab1") else LABEL_CPU_S_ESTIMATE
    if reservation is None:
        reservation = {**lane_estimates(c1), **(resume or {})}[lane][1]
    ledger = ledger_view(facts.plan)
    return forecast_values(lane, commitment=project_commitment(facts.lanes()),
                           ledger_committed=ledger["committed_cpu_s"] / cb.CORE_H_CPU_S,
                           ledger_cap=ledger["cap_core_h"], c=c1, reservation=reservation, resume=resume)


def projection_verdict(c1: float, *, wall_s: float, commitment: float, ledger_committed: float,
                       ledger_cap: float) -> dict:
    """``projection``'s arithmetic (pure): P = c1 x PLANNED / 3600; ABANDON past 170 core-h; otherwise STOP if
    ``dx2-lab``'s forecast fails either cap or its last-launch floor is above the approved term; else GO."""
    total = planned_fights()["total"]
    projected = c1 * total / cb.CORE_H_CPU_S
    rule = label_rule(c1, wall_s)
    fc = forecast_values("dx2-lab", commitment=commitment, ledger_committed=ledger_committed, ledger_cap=ledger_cap,
                         c=c1, reservation=rule["reservation_core_h"])
    if projected > ABANDON_CORE_H:
        verdict, reason = "ABANDON", (f"the first labelling chunk projects {projected:.3f} core-h for the planned "
                                      f"{total} fights, past {ABANDON_CORE_H:g}")
    elif not fc["project_fits"]:
        verdict, reason = "STOP", (f"dx2-lab's forecast needs {fc['need_core_h']:.6f} core-h, past the project cap "
                                   f"{PROJECT_CAP_M2:g}: ask the user about a smaller booking")
    elif not fc["ledger_fits"]:
        verdict, reason = "STOP", (f"dx2-lab's forecast needs {fc['ledger_need_core_h']:.6f} core-h of the ledger, "
                                   f"past its {ledger_cap:g} cap: ask the user about a smaller booking")
    elif not rule["floor_fits"]:
        verdict, reason = "STOP", "last-launch floor above the approved reservation: ask the user about the booking"
    else:
        verdict, reason = "GO", None
    return {"planned_fights": total, "projected_core_h": projected, "abandon_core_h": ABANDON_CORE_H,
            "label_rule": rule, "forecast": fc, "verdict": verdict, "reason": reason}


# -- M2 lane specs ---------------------------------------------------------------------------------------------------

def collection_manifest(plan: rss.Plan, *, smoke: bool) -> Path:
    """Where the runbook builds the collection: ``$DX/run-cases/dx-c2`` (the smoke's ``$DX/smoke/run-cases``)."""
    return plan.a / DX / ("smoke/run-cases" if smoke else "run-cases/dx-c2") / "manifest.json"


def dataset_path(plan: rss.Plan, *, smoke: bool) -> Path:
    return plan.a / DX / ("smoke" if smoke else "dataset") / "dataset.json"


def gate_document(plan: rss.Plan, name: str) -> Path:
    return plan.a / DX / "gates" / name


def _read_trusted(path: Path, what: str) -> bytes:
    """A file read once from the trusted root (no symlink, a regular file, never blocking)."""
    try:
        fd, _ = ei._open_policy_directory(path.parent, f"{what} directory")
        try:
            return ei._read_leaf(fd, path.name, what)
        finally:
            os.close(fd)
    except ei.NativeTrustError as error:
        raise _void(str(error)) from None


def collection_pin(plan: rss.Plan, *, smoke: bool) -> dict:
    """The scheduled collection manifest as the label lanes name it: its path, the SHA-256 of its current bytes and
    its shards (index, split, entries) in order. Only parsed here; ``collection`` is its contract."""
    path = collection_manifest(plan, smoke=smoke)
    data = _read_trusted(path, "the collection manifest")
    try:
        manifest = run_cases.parse_manifest(data, path, role=run_cases.TRAIN_ROLE, expected_epoch=EPOCH)
    except ValueError as error:
        raise _void(f"the collection manifest {path}: {error}") from None
    shards = []
    for block in manifest["shards"]:
        index, split, entries = block.get("index"), block.get("split"), block.get("entries")
        if type(index) is not int or split not in ("train", "validation") or type(entries) is not int:
            raise _void(f"the collection manifest {path} has a malformed shard block")
        shards.append((index, split, entries))
    return {"manifest": path, "sha256": hashlib.sha256(data).hexdigest(), "shards": shards}


def smoke_label_shards(pin: dict) -> list[int]:
    """The smoke manifest's first train and first validation shard."""
    first = {}
    for index, split, _ in pin["shards"]:
        first.setdefault(split, index)
    if set(first) != {"train", "validation"}:
        raise _void(f"the smoke collection {pin['manifest']} lacks a train or a validation shard")
    return [first["train"], first["validation"]]


def label_job(plan: rss.Plan, pin: dict, index: int, *, smoke: bool, timeout: int) -> dict:
    """The pinned label job on shard ``index`` of the pinned collection (the smoke: its seed, ``--case-limit 4`` and
    no ``--drop-fault-censored``); stage 3's mixed-every 5 and roundtrip-every 50 are the entry's defaults."""
    args = ["--run-cases", str(pin["manifest"]), "--run-cases-sha256", pin["sha256"],
            *([] if smoke else ["--drop-fault-censored"]), "--teacher", TEACHER,
            "--teachers", str(plan.root / rss.TEACHERS), "--allow-uncalibrated",
            "--seed", str(SMOKE_LABEL_SEED if smoke else LABEL_SEED), "--mixed-student", str(plan.s1),
            "--shards", f"{index}:1",
            *(["--case-limit", str(SMOKE_CASE_LIMIT)] if smoke else []), "--parallel", rss.PARALLEL,
            "--output", f"{cb.JOB_DIR_TOKEN}/label"]
    return rss.job(f"s-{index}", "label-chunk", GAMEPLAY_CPUS, timeout, "distill_label_entry.py", args)


def train_job(plan: rss.Plan, *, smoke: bool) -> dict:
    """The fine-tune: ``s1b.toml`` (the smoke's ``s1b-smoke.toml``) on the dataset manifest, warm-started from S1 (the
    raw path)."""
    args = ["--config", str(plan.root / (S1B_SMOKE_CONFIG if smoke else S1B_CONFIG)),
            "--dataset", str(dataset_path(plan, smoke=smoke)), "--init-student", str(plan.s1),
            "--output", f"{cb.JOB_DIR_TOKEN}/train"]
    return rss.job(TRAIN_LABEL, "distill-train", GAMEPLAY_CPUS, SMOKE_TRAIN_TIMEOUT_S if smoke else TRAIN_TIMEOUT_S,
                   "distill_train_entry.py", args)


def train_lane(dataset_sha: str, *, plan: rss.Plan) -> dict:
    """The ``dx2-train`` lane for dataset ``dataset_sha`` (pure: it reads no facts, so nothing of the smoke
    fine-tune's timing reaches it): one job, the fixed 14,400 s timeout, reserved at its bound."""
    if type(dataset_sha) is not str or re.fullmatch(r"[0-9a-f]{64}", dataset_sha) is None:
        raise _void(f"the dataset SHA-256 must be 64 lowercase hex, got {dataset_sha!r}")
    return {"lane_spec": rss.lane_spec("dx2-train", [train_job(plan, smoke=False)]), "timeout_s": TRAIN_TIMEOUT_S,
            "reservation_core_h": rss.ceil_core_h(rss.bound_core_h(GAMEPLAY_CPUS, TRAIN_TIMEOUT_S)),
            "dataset_sha256": dataset_sha}


def report_job(plan: rss.Plan, label: str, arm: str, first: int, timeout: int, *, student: str | None = None) -> dict:
    """One argmax report-shaped chunk (M1's recording chunk shape: ``stage2-train`` round 37, the round-28 policy
    without ``sample=on``, S1 combat, no ``--record-replay``) of ``REPORT_CHUNK`` runs, with the arm's search player at
    elites and bosses: none (``s1``), the pinned S1 (``s1-student``, the smoke), the 10x teacher, or S1b
    (``student``, its raw path)."""
    search = {"s1": [], "s1-student": ["--search-player", f"student:{plan.s1}", "--search-kinds", SEARCH_KINDS],
              "10x": ["--search-player", f"teacher:{TEACHER}", "--teachers", str(plan.root / rss.TEACHERS),
                      "--search-kinds", SEARCH_KINDS],
              "s1b": ["--search-player", f"student:{student}", "--search-kinds", SEARCH_KINDS]}[arm]
    args = ["--panel", "stage2-train", "--round", str(REPORT_ROUND), "--runs", f"{first}:{REPORT_CHUNK}",
            "--seed", str(REPORT_SEED), "--combat-player", f"student:{plan.s1}",
            "--noncombat-player", f"stage2:{policy28_dir(plan)},sha={POLICY28}", "--parallel", rss.PARALLEL,
            *search, "--output", f"{cb.JOB_DIR_TOKEN}/run"]
    expect = {"parent_sha256": POLICY28, "round": REPORT_ROUND, **({"search_identity": rb.NO_SEARCH}
                                                                    if arm == "s1" else {})}
    return rss.job(label, "rollout-chunk", GAMEPLAY_CPUS, timeout, "full_run_entry.py", args, expect=expect)


def student_pin(facts) -> str:
    """The admitted S1b's raw path (the one production ``student`` entry citing ``train_job_id``), for its lanes' specs;
    ``student`` is its contract."""
    entry = _student_entry(facts)
    return str(facts.plan.root / entry["path"])


def build_m2_lane(plan: rss.Plan, facts, lane: str, lanes: dict) -> tuple[dict, float, dict | None]:
    """An M2 lane's spec, its reservation and (the label and train lanes) what it was built from."""
    if lane == "dx2-gated":
        cpus, timeout = SELECTOR
        jobs = [rss.job(selector.lstrip("-"), "gated-selector", cpus, timeout, "gated_tests_entry.py", [selector])
                for selector in M2_SELECTORS]
        return rss.lane_spec(lane, jobs, parallel=1), M2_RESERVATIONS[lane], None
    if lane == "dx2-smoke-rec":
        return rss.lane_spec(lane, recording_jobs(plan, lane, RECORDING_TIMEOUT_S)), M2_RESERVATIONS[lane], None
    if lane in ("dx2-smoke-lab", "dx2-lab1", "dx2-lab"):
        smoke = lane == "dx2-smoke-lab"
        pin = collection_pin(plan, smoke=smoke)
        used = {"collection": str(pin["manifest"]), "collection_sha256": pin["sha256"]}
        if smoke:
            jobs = [label_job(plan, pin, index, smoke=True, timeout=SMOKE_LABEL_TIMEOUT_S)
                    for index in smoke_label_shards(pin)]
            return rss.lane_spec(lane, jobs, parallel=1), M2_RESERVATIONS[lane], used
        first = run_cases.shard_index(COLLECTION[False][0], 0)
        if not pin["shards"] or pin["shards"][0][0] != first:
            raise _void(f"the collection {pin['manifest']} does not start at shard {first}")
        if lane == "dx2-lab1":
            job = label_job(plan, pin, first, smoke=False, timeout=LABEL_LAB1_TIMEOUT_S)
            return rss.lane_spec(lane, [job]), M2_RESERVATIONS[lane], used
        measured = c1_of(facts)
        rule = label_rule(measured["c1"], measured["wall_s"])
        jobs = [label_job(plan, pin, index, smoke=False, timeout=rule["timeout_s"])
                for index, _, _ in pin["shards"][1:]]
        return rss.lane_spec(lane, jobs, parallel=2), rule["reservation_core_h"], {**used, "lab1": measured,
                                                                                    "label_rule": rule}
    if lane in RESUME_LANES:  # fix 2: dx2-lab's own jobs, from its partial evidence
        return build_resume_lane(plan, facts, lane, lanes)
    if lane == "dx2-smoke-train":
        return rss.lane_spec(lane, [train_job(plan, smoke=True)]), M2_RESERVATIONS[lane], None
    if lane == "dx2-train":
        built = train_lane(hashlib.sha256(_read_trusted(dataset_path(plan, smoke=False), "the dataset manifest"))
                           .hexdigest(), plan=plan)
        return built["lane_spec"], built["reservation_core_h"], {"dataset_sha256": built["dataset_sha256"]}
    if lane in M2_ARMS:
        manifest = manifest_path(plan, smoke=False)
        student = student_pin(facts) if lane == "dx2-rs-s1b" else None
        jobs = [arm_job(plan, *row, manifest, student=student) for row in M2_ARMS[lane]]
        return rss.lane_spec(lane, jobs), M2_RESERVATIONS[lane], None
    if lane == "dx2-smoke-rep":
        jobs = [report_job(plan, label, arm, first, timeout) for label, arm, first, timeout in SMOKE_REPORT]
        return rss.lane_spec(lane, jobs, parallel=1), M2_RESERVATIONS[lane], None
    if lane in REPORT_LANES:
        arm, timeout, parallel = REPORT_LANES[lane]
        student = student_pin(facts) if arm == "s1b" else None
        jobs = [report_job(plan, rss.chunk_label(i), arm, i * REPORT_CHUNK, timeout, student=student)
                for i in range(REPORT_RUNS // REPORT_CHUNK)]
        return rss.lane_spec(lane, jobs, parallel=parallel), M2_RESERVATIONS[lane], None
    raise _void(f"{lane!r} is not a DISTILL-10X M2 lane ({', '.join(M2_ORDER)})")


# -- the collection (I5) ---------------------------------------------------------------------------------------------

def _record_sizes(rec: dict, span) -> tuple[dict[str, str], dict[str, int]]:
    """``{run id: record SHA-256}`` of a recording job's ``records/``, each record digested by the supervisor; and
    the sizes by SHA-256, each read once from the trusted root against that digest."""
    rel, digests = _output_relative(rec), rec["end"]["digests"]
    records, sizes = {}, {}
    what = f"job {rec['job_id']} records"
    try:
        fd, _ = ei._open_policy_directory(Path(rec["entry_output"]) / "records", what)
        try:
            for index in range(span[0], span[0] + span[1]):
                run_id = f"run-{index:03d}"
                digest = digests.get(f"{rel}/records/{run_id}.record")
                if digest is None:
                    raise _void(f"job {rec['job_id']}: its record digests no records/{run_id}.record")
                data = ei._read_leaf(fd, f"{run_id}.record", what)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise _void(f"job {rec['job_id']}: its {run_id}.record is not the one the supervisor digested")
                records[run_id], sizes[digest] = digest, len(data)
        finally:
            os.close(fd)
    except ei.NativeTrustError as error:
        raise _void(str(error)) from None
    return records, sizes


def _identity_pins(manifest: dict, where: str) -> None:
    identity = manifest["identity"]
    pinned = {"gym_revision": run_cases.RS129_GYM_REVISION, "character": "ironclad", "ascension": ASCENSION,
              "combat_player": "student", "checkpoint_sha256": S1CK, "student_training_summary_sha256": S1_SUMMARY,
              "noncombat_player": "stage2", "policy_sample": True, "policy_summary_sha256": POLICY28}
    found = {key: identity.get(key) for key in pinned}
    if not all(_exact(found[key], pinned[key]) for key in pinned):
        raise _void(f"{where}: its identity {found} is not the pinned {pinned}")
    if not (_exact(manifest.get("gym_revision"), run_cases.RS129_GYM_REVISION)
            and _exact(manifest.get("rules_epoch"), EPOCH)):
        raise _void(f"{where} is not recorded on the pinned Gym in {EPOCH}")


def collection_contract(facts, manifest: Path, *, smoke: bool = False) -> dict:
    """The collection manifest against its recording lane (I5): ``elite-boss-v1``, cycle 2 round 34 (the smoke: 3,
    35), the identity pins, its sources exactly the lane's jobs by their recorded digests; then the plan recomputed
    from the jobs' recorded fight starts and record sizes (``run_cases.plan_train_shards``), and every manifest shard
    exactly it: index, split, its entries in order (case, lineage, entry, recipe, reset seed and cohort), its
    annotations and its records. Any breach is VOID; a build whose counts are not ``PLANNED`` (the smoke: at least
    one train and one validation shard) is a STOP."""
    plan = facts.plan
    scheduled = collection_manifest(plan, smoke=smoke)
    if Path(manifest).resolve() != scheduled.resolve():
        raise _void(f"{manifest} is not the collection the label lanes are scheduled on ({scheduled})")
    lane = COLLECTION_LANES[smoke]
    jobs = recording_contract(facts if smoke else m1_facts(plan), lane)
    data = _read_trusted(scheduled, "the collection manifest")  # read once: its SHA-256 is the collection SHA
    sha = hashlib.sha256(data).hexdigest()
    cycle, round_index = COLLECTION[smoke]
    try:
        m = run_cases.parse_manifest(data, scheduled, role=run_cases.TRAIN_ROLE, expected_epoch=EPOCH)
        selection = run_cases.manifest_selection(m)
    except ValueError as error:
        raise _void(f"{scheduled}: {error}") from None
    if selection != run_cases.ELITE_BOSS_SELECTION or not _exact(m.get("cycle"), cycle) \
            or not _exact(m.get("round"), round_index):
        raise _void(f"{scheduled} is {selection} cycle {m.get('cycle')!r} round {m.get('round')!r}, not "
                    f"{run_cases.ELITE_BOSS_SELECTION} cycle {cycle} round {round_index}")
    _identity_pins(m, str(scheduled))
    ordered = sorted(jobs, key=lambda job: job["runs"])  # the builder's source order (by first run)
    sources = m.get("sources")
    found = [(source.get("summary_sha256"), source.get("runs"), source.get("chunk")) if isinstance(source, dict)
             else None for source in sources] if isinstance(sources, list) else None
    wanted = [(job["summary_sha256"], job["runs"], job["record"]["entry_output"]) for job in ordered]
    if found != wanted:
        raise _void(f"{scheduled}: its sources are not exactly lane {lane}'s jobs (by their recorded summary "
                    "digests, runs and outputs, in run order)")
    starts, sizes, source_of = [], {}, {}
    for number, job in enumerate(ordered):
        rec = job["record"]
        records, job_sizes = _record_sizes(rec, job["runs"])
        sizes.update(job_sizes)
        text = _read_output(rec, "fight_starts.jsonl", job["fight_starts_sha256"]).decode("utf-8")
        seen = Counter()
        for row_number, line in enumerate(text.splitlines()):
            row = _strict(line, f"job {job['job']} fight_starts.jsonl")
            try:
                start = run_cases._check_start(row, row_number, Path(rec["entry_output"]), records,
                                               run_cases.TRAIN_PARTITION)
            except ValueError as error:
                raise _void(f"job {job['job']}: {error}") from None
            if run_cases._fight_number(start["case_id"]) != seen[start["run_id"]]:  # as the builder reads them
                raise _void(f"job {job['job']}: fight_starts row {row_number} is out of its run's fight order")
            seen[start["run_id"]] += 1
            starts.append(start)
        for run_id in records:
            source_of[run_id] = number
    try:
        planned, excluded = run_cases.plan_train_shards(starts, sizes, selection=run_cases.ELITE_BOSS_SELECTION)
    except ValueError as error:
        raise _void(f"{scheduled}: the plan cannot be recomputed from lane {lane}'s fight starts ({error})") from None
    blocks = m["shards"]
    if len(blocks) != len(planned) or len(planned) > run_cases.SHARDS_PER_CYCLE:
        raise _void(f"{scheduled} holds {len(blocks)} shards, not the plan's {len(planned)}")
    shards = []
    for j, (block, (split, fights)) in enumerate(zip(blocks, planned)):
        index = run_cases.shard_index(cycle, j)
        name = f"shard-{index:06d}"
        held = list(dict.fromkeys(start["record_sha256"] for start in fights))
        expected = {"name": name, "index": index, "split": split, "entries": len(fights),
                    "records": sorted(held), "record_bytes": sum(sizes[digest] for digest in held)}
        if not all(_exact(block.get(key), value) for key, value in expected.items()):
            raise _void(f"{scheduled}: shard {j} is not the plan's {name} ({split}, {len(fights)} entries and its "
                        "records)")
        try:
            cases = run_cases.load_shard(scheduled, name, role=run_cases.TRAIN_ROLE, expected_epoch=EPOCH,
                                         manifest_bytes=data)
            notes = json.loads(run_cases._read_verified(scheduled.parent / "shards" / name / "annotations.json",
                                                        block.get("annotations_sha256"), "annotations.json"),
                               object_pairs_hook=run_cases._unique_object)
        except ValueError as error:
            raise _void(f"{scheduled}: shard {name}: {error}") from None
        if len(cases) != len(fights):
            raise _void(f"{scheduled}: shard {name} holds {len(cases)} cases, not the plan's {len(fights)}")
        for local, (case, start) in enumerate(zip(cases, fights)):
            source = start["case_id"]
            wanted_case = (f"s3-c{cycle}/{source}", f"s3-c{cycle}:{source}:{index}.{local}", start["entry_id"],
                           {"record_sha256": start["record_sha256"], "steps": start["steps"]},
                           run_cases.train_reset_seed(cycle, j, local), f"s3-{split}")
            found_case = (case.case_id, case.lineage_id, case.entry_id,
                          dict(case.entry["recipe"]) if case.entry is not None else None, case.environment_seed,
                          case.cohort)
            note = {**{key: start[key] for key in ("case_id", "run_id", "act", "floor", "kind", "boss", "encounter",
                                                   "steps")}, "source": source_of[start["run_id"]]}
            if not _exact(list(found_case), list(wanted_case)) or not _exact(notes.get(case.entry_id), note):
                raise _void(f"{scheduled}: shard {name} case {local} is not the plan's {source} (its case, lineage, "
                            "entry, recipe, reset seed, cohort or annotation)")
        shards.append({"name": name, "index": index, "split": split, "entries": len(fights)})
    if not _exact(m.get("exclusions"), dict(excluded)):
        raise _void(f"{scheduled}: its exclusions are not the plan's {dict(excluded)}")
    entries = {split: tuple(shard["entries"] for shard in shards if shard["split"] == split)
               for split in ("train", "validation")}
    counts = {"fights": sum(map(sum, entries.values())), **{split: sum(entries[split]) for split in entries},
              "shards": {split: len(entries[split]) for split in entries}}
    recorded = m.get("counts") if isinstance(m.get("counts"), dict) else {}
    fights_block = recorded.get("fights") if isinstance(recorded.get("fights"), dict) else {}
    if not (_exact(fights_block.get("total"), counts["fights"])
            and _exact(recorded.get("shards"), {split: n for split, n in counts["shards"].items() if n})):
        raise _void(f"{scheduled}: its recorded counts are not its shards'")
    if smoke:
        if not (entries["train"] and entries["validation"]):
            raise Stop(f"the smoke collection {scheduled} has {counts['shards']} shards, not at least one train and "
                       "one validation shard")
    elif entries != PLANNED:
        raise Stop(f"the collection {scheduled} builds {counts['fights']} fights ({counts['train']} train in "
                   f"{counts['shards']['train']} shards, {counts['validation']} validation in "
                   f"{counts['shards']['validation']}), not PLANNED")
    return {"schema": COLLECTION_SCHEMA, "manifest": str(scheduled), "sha256": sha, "smoke": smoke, "cycle": cycle,
            "round": round_index, "lane": lane, "jobs": [job["job"] for job in ordered], "shards": shards,
            "counts": counts, "exclusions": dict(excluded)}


# -- labels ----------------------------------------------------------------------------------------------------------

def label_expectation(pin: dict, index: int, *, smoke: bool) -> dict:
    """What a label job of shard ``index`` must have produced: the pinned seed, teacher and its config (SCFG), the
    collection's SHA and shard descriptors, S1 as the mixed checkpoint, the epoch and the pinned Gym, the smoke's case
    limit, and the job's drop mode (``--drop-fault-censored`` in production only)."""
    pinned = labeller.run_cases_expectation(pin["manifest"], index, 1, sha256=pin["sha256"], expected_epoch=EPOCH)
    return labeller.chunk_expectation(
        first_shard=index, shard_count=1, seed=SMOKE_LABEL_SEED if smoke else LABEL_SEED, teacher=TEACHER,
        config_sha256=TEACHER_CONFIG_SHA256, recipe_sha256=None, states_table_sha256=None,
        mixed_checkpoint_sha256=S1CK, mixed_every=labeller.MIXED_EVERY, roundtrip_every=labeller.ROUNDTRIP_EVERY,
        gym_revision=run_cases.RS129_GYM_REVISION, rules_epoch=EPOCH,
        case_limit=SMOKE_CASE_LIMIT if smoke else None, drop_fault_censored=not smoke, **pinned)


def labels_contract(facts, lane: str) -> list[dict]:
    """A settled label lane's chunks, job by job: each output unchanged since its job ended, and its chunk verified
    (``distill_label_entry.verify_chunk``) against ``label_expectation`` for its shard, so its fight counts add up
    (fights = emitting + zero-row + fault-dropped, per shard and in total) and match the report's per-fight
    evidence. Returns each job's shard, chunk directory, recorded chunk-manifest digest and counts.

    A resumed ``dx2-lab`` (fix 2, ``lab_resumed``) is never settled: here, the internal read, its chunks are its
    successful jobs' alone (``lab_partial_chunks``); the ``labels dx2-lab`` verb and every dataset read take the bulk
    union (``resumed_bulk_labels``). The resume lanes are label lanes like any other."""
    if lane not in (*LABEL_LANES[False], *LABEL_LANES[True], *RESUME_LANES):
        raise _void(f"{lane} is not a label lane "
                    f"({', '.join((*LABEL_LANES[True], *LABEL_LANES[False], *RESUME_LANES))})")
    if lane == LAB and lab_resumed(facts):
        return lab_partial_chunks(facts)
    smoke = lane in LABEL_LANES[True]
    lane = effective_lane(facts, lane)
    spec, records = _settled(facts, lane)
    return _label_chunks(facts, lane, spec["jobs"], records, smoke=smoke)


def lab_partial_chunks(facts) -> list[dict]:
    """A resumed ``dx2-lab``'s label evidence (fix 2): ``lab_partial``, then each successful job's chunk checked as
    ``labels_contract`` checks a settled lane's, in schedule order. The failed job is never read."""
    evidence = lab_partial(facts)
    jobs = [job for job in evidence["spec"]["jobs"] if cb.job_id(LAB, job["label"]) in evidence["succeeded"]]
    return _label_chunks(facts, LAB, jobs, evidence["succeeded"], smoke=False)


def _label_chunks(facts, lane: str, jobs: list[dict], records: dict, *, smoke: bool) -> list[dict]:
    pin = collection_pin(facts.plan, smoke=smoke)
    out = []
    for job in jobs:
        jid = cb.job_id(lane, job["label"])
        rec = records[jid]
        index = int(_flag(job["args"], "--shards").partition(":")[0])
        try:
            nr.require_designated_output(rec)
            nr.require_current_digests(rec)
        except nr.AdmissionRefused as error:
            raise _void(f"lane {lane}: {error}") from None
        chunk = Path(rec["entry_output"])
        try:
            manifest = labeller.verify_chunk(chunk, label_expectation(pin, index, smoke=smoke))
        except ValueError as error:
            raise _void(f"lane {lane}: job {jid}'s chunk: {error}") from None
        recorded = rec["end"]["digests"].get(f"{_output_relative(rec)}/{labeller.CHUNK_MANIFEST}")
        current = hashlib.sha256(_read_trusted(chunk / labeller.CHUNK_MANIFEST,
                                               f"job {jid} chunk manifest")).hexdigest()
        if recorded is None or current != recorded:
            raise _void(f"lane {lane}: job {jid}'s {labeller.CHUNK_MANIFEST} is not the one the supervisor digested")
        out.append({"job": jid, "shard": index, "chunk": str(chunk), "chunk_manifest_sha256": recorded,
                    "run_cases_sha256": manifest["provenance"]["run_cases_sha256"], "counts": manifest["counts"]})
    return out


def label_totals(jobs: list[dict]) -> dict:
    """The disjoint fight counts and rows of label chunks, summed."""
    zero, dropped = Counter(), Counter()
    totals = {"fights": 0, "emitting": 0, "escaped": 0, "rows": {"train": 0, "validation": 0}}
    for job in jobs:
        counts = job["counts"]
        for key in ("fights", "emitting", "escaped"):
            totals[key] += counts[key]
        for split in totals["rows"]:
            totals["rows"][split] += counts["rows"][split]
        zero.update(counts["zero_row"])
        dropped.update(counts["fault_dropped"])
    return {**totals, "zero_row": {key: zero[key] for key in labeller.ZERO_ROW_REASONS},
            "fault_dropped": dict(sorted((key, n) for key, n in dropped.items() if n))}


def c1_of(facts) -> dict:
    """c1 from the closed ``dx2-lab1`` alone: its reconciled CPU-s per attempted fight (the lane's one job's charge
    over its verified chunk manifest's ``counts.fights``), its job's charged wall and the collection its verified
    chunk was labelled from (``collection_sha256``: the chunk's ``run_cases_sha256``)."""
    (job,) = labels_contract(facts, "dx2-lab1")
    rec = facts.record(job["job"])
    lane = effective_lane(facts, "dx2-lab1")
    charge = facts.lanes()[lane]["reconciled_cpu_s"]
    fights = job["counts"]["fights"]
    end = rec["end"]
    if type(fights) is not int or fights <= 0 or end.get("charge_start_t") is None or end.get("charge_end_t") is None:
        raise _void(f"lane {lane}: job {job['job']} has no attempted fights or no charged wall")
    return {"job": job["job"], "c1": charge / fights, "charge_cpu_s": charge, "fights": fights,
            "wall_s": end["charge_end_t"] - end["charge_start_t"], "collection_sha256": job["run_cases_sha256"]}


# -- documents re-derived --------------------------------------------------------------------------------------------

def _handoff(path: Path, derived: dict, what: str, *, mismatch=_void) -> dict:
    """A stored document must be, byte for byte, the one derived now; none is a STOP, another is ``mismatch``."""
    if not os.path.lexists(path):
        raise Stop(f"{what} {path} has not been written")
    stored = _read_trusted(path, what)
    if stored != spec_text(derived).encode("utf-8"):
        try:
            document = _strict(stored.decode("utf-8"), f"{what} {path}")
            differ = sorted(key for key in set(document) | set(derived) if document.get(key) != derived.get(key))
        except (rss.StepsError, UnicodeDecodeError, AttributeError):
            differ = ["the whole document"]
        raise mismatch(f"{path} is not {what} re-derived now (differs: {', '.join(differ) or 'bytes'})")
    return derived


def derive_projection(facts) -> dict:
    """``projection``'s document from the closed ``dx2-lab1`` and the ledger now (``projection_verdict``)."""
    measured = c1_of(facts)
    ledger = ledger_view(facts.plan)
    verdict = projection_verdict(measured["c1"], wall_s=measured["wall_s"],
                                 commitment=project_commitment(facts.lanes()),
                                 ledger_committed=ledger["committed_cpu_s"] / cb.CORE_H_CPU_S,
                                 ledger_cap=ledger["cap_core_h"])
    return {"schema": PROJECTION_SCHEMA, "g_run": facts.plan.g_run, "lab1": measured, **verdict}


def cmd_projection(facts) -> tuple[dict, int]:
    path = gate_document(facts.plan, "projection.json")
    if os.path.lexists(path):
        raise _void(f"{path} exists: the projection is never written twice")
    document = derive_projection(facts)
    write_exclusive(path, document, "the projection")
    return document, EXIT_OK if document["verdict"] == "GO" else EXIT_STOP


def projection_handoff(facts) -> dict:
    """``spec dx2-lab``'s prerequisite: a GO projection, re-derived now (a changed commitment or ledger is a STOP),
    with the collection its ``dx2-lab1`` chunk was labelled from."""
    document = _handoff(gate_document(facts.plan, "projection.json"), derive_projection(facts), "the projection",
                        mismatch=Stop)
    if document["verdict"] != "GO":
        raise Stop(f"the projection is {document['verdict']}: {document['reason']}")
    return {"verdict": "GO", "projected_core_h": document["projected_core_h"],
            "c1_cpu_s_per_fight": document["lab1"]["c1"], "collection_sha256": document["lab1"]["collection_sha256"]}


def _prerequisite_bulk_labels(plan, facts):
    """``dx2-lab``'s: the GO projection (its ``collection_sha256`` the dx2-lab1 chunk's), then the collection
    checked again now (``checked_collection_sha256``)."""
    projection = projection_handoff(facts)
    checked = collection_contract(facts, collection_manifest(plan, smoke=False))
    return {**projection, "checked_collection_sha256": checked["sha256"]}


def label_union(facts, *, smoke: bool = False) -> tuple[tuple[str, ...], list[dict], dict | None]:
    """The lanes read, the label lanes' chunks every dataset read takes (``labels_contract``) and the drop evidence:
    the smoke's lanes, or ``dx2-lab1`` and ``dx2-lab``, with no drop (None). A resumed ``dx2-lab`` (fix 2) gives
    ``dx2-lab1``'s chunk and ``resumed_bulk_labels``: its successful jobs' chunks, then ``dx2-lab-s``'s and
    ``dx2-lab-r``'s, which together must cover ``dx2-lab``'s scheduled shards exactly once and never hold its failed
    job; in the drop mode (fix 3) ``dx2-lab-r``'s alone, every shard but ``DROPPED_SHARDS``, with ``straggler_drop``'s
    evidence as the third item. Otherwise VOID."""
    if smoke or not lab_resumed(facts):
        lanes = LABEL_LANES[smoke]
        return lanes, [job for lane in lanes for job in labels_contract(facts, lane)], None
    first = labels_contract(facts, "dx2-lab1")
    lanes, bulk, dropped = resumed_bulk_labels(facts)
    return ("dx2-lab1", *lanes), first + bulk, dropped


def resumed_bulk_labels(facts) -> tuple[tuple[str, ...], list[dict], dict | None]:
    """A resumed ``dx2-lab``'s bulk labels (fix 2), as ``label_union`` and ``labels dx2-lab`` read them: its
    successful jobs' chunks (``lab_partial_chunks``), then the settled ``dx2-lab-s``'s and ``dx2-lab-r``'s (an
    unsettled resume lane is a STOP), covering ``dx2-lab``'s scheduled shards exactly once and never its failed job
    (otherwise VOID). In the drop mode (fix 3, ``straggler_dropped``) ``dx2-lab-s`` is never read: the successes and
    ``dx2-lab-r`` cover every scheduled shard but ``DROPPED_SHARDS`` exactly once, and no job of a dropped shard
    (either failed job's) is read. Returns the lanes read, the chunks and the drop evidence (None outside the mode)."""
    evidence = lab_partial(facts)
    dropped = straggler_dropped(facts)
    lanes = (LAB, REST) if dropped is not None else (LAB, *RESUME_LANES)
    bulk = [job for lane in lanes for job in labels_contract(facts, lane)]
    skipped = set(DROPPED_SHARDS) if dropped is not None else set()
    wanted = sorted(_shard_of(job) for job in evidence["spec"]["jobs"] if _shard_of(job) not in skipped)
    found = [job["shard"] for job in bulk]
    if sorted(found) != wanted or len(set(found)) != len(found):
        raise _void(f"the resumed {LAB}'s bulk labels ({', '.join(lanes)}) label shards {sorted(found)}, not "
                    f"{LAB}'s scheduled {wanted} exactly once{' (its dropped shards excluded)' if skipped else ''}")
    failed = {evidence["failed"]["job"], *([dropped["job"]] if dropped is not None else [])}
    if any(job["job"] in failed for job in bulk):
        raise _void(f"the resumed {LAB}'s labels hold a failed job ({', '.join(sorted(failed))})")
    return lanes, bulk, dropped


def derive_dataset(facts, *, smoke: bool = False) -> tuple[dict, bytes]:
    """The dataset document and manifest bytes, derived read-only: the collection re-run, the label lanes settled and
    passing ``labels``, their shards covering the manifest exactly once (the smoke: its two named shards), and
    ``build_dataset_manifest`` over the job outputs (paths relative to the manifest's directory), each chunk-manifest
    SHA-256 the job record's digest of ``label/chunk-manifest.json``."""
    plan = facts.plan
    collection = collection_contract(facts, collection_manifest(plan, smoke=smoke), smoke=smoke)
    label_lanes, jobs, dropped = label_union(facts, smoke=smoke)
    pin = {"manifest": collection_manifest(plan, smoke=smoke), "sha256": collection["sha256"],
           "shards": [(shard["index"], shard["split"], shard["entries"]) for shard in collection["shards"]]}
    wanted = smoke_label_shards(pin) if smoke else [shard["index"] for shard in collection["shards"]
                                                    if dropped is None or shard["index"] not in DROPPED_SHARDS]
    for job in jobs:  # each verified chunk was labelled from the collection checked here, not one read elsewhere
        if job["run_cases_sha256"] != collection["sha256"]:
            raise _void(f"job {job['job']}'s chunk was labelled from collection {job['run_cases_sha256']}, not the "
                        f"collection {collection['sha256']} checked now")
    found = [job["shard"] for job in jobs]
    if sorted(found) != sorted(wanted) or len(set(found)) != len(found):
        raise _void(f"the label lanes {', '.join(label_lanes)} label shards {sorted(found)}, not the "
                    f"collection's {sorted(wanted)} exactly once")
    jobs.sort(key=lambda job: job["shard"])
    path = dataset_path(plan, smoke=smoke)
    try:
        manifest = distill_train.build_dataset_manifest([job["chunk"] for job in jobs], relative_to=path.parent)
    except ValueError as error:
        raise _void(f"the dataset manifest: {error}") from None
    for item, job in zip(manifest["chunks"], jobs, strict=True):
        if item["chunk_manifest_sha256"] != job["chunk_manifest_sha256"]:
            raise _void(f"job {job['job']}: its chunk manifest is not the one its record digests")
    data = spec_text(manifest).encode("utf-8")
    totals = label_totals(jobs)
    train_rows = totals["rows"]["train"]
    document = {
        "schema": DATASET_SCHEMA, "smoke": smoke, "g_run": plan.g_run, "dataset": str(path),
        "dataset_sha256": hashlib.sha256(data).hexdigest(), "collection_sha256": collection["sha256"],
        "jobs": {job["job"]: {"shard": job["shard"], "chunk_manifest_sha256": job["chunk_manifest_sha256"]}
                 for job in jobs},
        "fights": totals["fights"], "emitting": totals["emitting"], "rows": totals["rows"],
        "fault_dropped": totals["fault_dropped"], "zero_row": totals["zero_row"], "escaped": totals["escaped"],
        "decision_rows": DECISION_ROWS,
        "decision_rows_note": "the decision's about 224k rows are its total-row figure (train plus validation)",
        "steps": STEPS, "batch_rows": BATCH_ROWS,
        "projected_passes": STEPS * BATCH_ROWS / train_rows if train_rows else None}
    if dropped is not None:  # fix 3: the labelled set without the dropped shards; the collection is unchanged
        kept = [shard for shard in collection["shards"] if shard["index"] not in DROPPED_SHARDS]
        document.update({
            "dropped_shards": list(DROPPED_SHARDS),
            "dropped_fights": sum(shard["entries"] for shard in collection["shards"]
                                  if shard["index"] in DROPPED_SHARDS),
            "dropped_jobs": sorted([dropped["lab_job"], dropped["job"]]),  # never read
            "planned_fights": sum(shard["entries"] for shard in kept),
            "planned_fights_by_split": {split: sum(shard["entries"] for shard in kept if shard["split"] == split)
                                        for split in ("train", "validation")},
            "drop_ruling": dropped["ruling"]})
    return document, data


def _write_bytes_exclusive(path: Path, data: bytes, what: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_bytes(data)
    try:
        os.link(temporary, path)
    except FileExistsError:
        raise _void(f"{path} exists: {what} is never written twice") from None
    finally:
        temporary.unlink()


def cmd_dataset(facts, *, smoke: bool) -> dict:
    """Write the dataset manifest and its document, each by exclusive create: the smoke's ``$DX/smoke/dataset.json``
    and ``gates/smoke-dataset.json`` only, production's ``$DX/dataset/dataset.json`` and ``gates/dataset.json``
    only. A manifest left by an interrupted run is kept only if it is exactly the derived bytes (and its document is
    absent); any other existing file is refused."""
    plan = facts.plan
    path, doc = dataset_path(plan, smoke=smoke), gate_document(plan, "smoke-dataset.json" if smoke else "dataset.json")
    if os.path.lexists(doc):
        raise _void(f"{doc} exists: the dataset is never written twice")
    document, data = derive_dataset(facts, smoke=smoke)
    if os.path.lexists(path):  # an interrupted publication resumes only on exactly the derived bytes
        if _read_trusted(path, "the dataset manifest") != data:
            raise _void(f"{path} exists and is not the dataset derived now: the dataset is never written twice")
    else:
        _write_bytes_exclusive(path, data, "the dataset manifest")
    write_exclusive(doc, document, "the dataset document")
    return document


def dataset_handoff(facts, *, smoke: bool = False) -> dict:
    """The dataset document re-derived now (``derive_dataset``), its manifest's current bytes the derived ones."""
    return _dataset_evidence(facts, smoke=smoke)[0]


def _dataset_evidence(facts, *, smoke: bool = False) -> tuple[dict, dict]:
    """``dataset_handoff``'s document and the job-attested chunk map ``{chunk path: chunk-manifest SHA-256}`` as the
    trainer resolves it from the verified manifest bytes (paths relative to the manifest's directory)."""
    plan = facts.plan
    document, data = derive_dataset(facts, smoke=smoke)
    _handoff(gate_document(plan, "smoke-dataset.json" if smoke else "dataset.json"), document,
             "the smoke dataset document" if smoke else "the dataset document")
    current = _read_trusted(dataset_path(plan, smoke=smoke), "the dataset manifest")
    if current != data or hashlib.sha256(current).hexdigest() != document["dataset_sha256"]:
        raise _void(f"{dataset_path(plan, smoke=smoke)}'s bytes are not the dataset document's")
    base = dataset_path(plan, smoke=smoke).parent
    chunks = {str((base / item["path"]).resolve()): item["chunk_manifest_sha256"]
              for item in json.loads(data)["chunks"]}
    return document, chunks


# -- admission and the student ---------------------------------------------------------------------------------------

def train_job_id(facts) -> str:
    """The fine-tune's job ID: ``TRAIN_JOB``, or its replay's (``dx2-train-2.fit.a1``) once ``dx2-train`` was
    replayed."""
    return cb.job_id(effective_lane(facts, "dx2-train"), TRAIN_LABEL)


def _student_entry(facts) -> dict:
    """The one production ``student`` entry citing the fine-tune's job (``train_job_id``): none is a STOP, more than
    one VOID."""
    jid = train_job_id(facts)
    try:
        entries = ei.registry_entries(EPOCH)
    except ei.NativeTrustError as error:
        raise _void(str(error)) from None
    found = [entry for entry in entries if entry.get("kind") == "student" and entry.get("scope") == "production"
             and entry.get("job") == jid]
    if not found:
        raise Stop(f"no production student entry cites {jid}: run dx admit first")
    if len(found) > 1:
        raise _void(f"{len(found)} production student entries cite {jid}, not exactly one")
    return found[0]


def _once(args: list[str], flag: str, jid: str) -> str:
    values = [args[i + 1] for i, arg in enumerate(args[:-1]) if arg == flag]
    if len(values) != 1 or args[-1] == flag:
        raise _void(f"job {jid}: its argv names {flag} {len(values)} times, not once")
    return values[0]


def admission_evidence(facts) -> dict:
    """``admit``'s checks, before any registry write: ``dx2-train`` settled (exactly its one job, ``TRAIN_JOB`` or its
    replay's, the rendering of its regenerated spec, successful at the clean ``--g-run``, from the ledger's header),
    ``dx2-gated`` (or its replay) settled at that revision, the dataset document re-derived with its file's current
    bytes, the train argv naming that file, the pinned config and ``$S1``, the summary attesting the consumed bytes
    (the dataset manifest, and in its ``dataset`` receipt that manifest and exactly the re-derived, job-attested chunk
    manifests by path; the config file and canonical config; S1 as the warm start), and
    ``native_registry.student_evidence``. Returns the entry fields."""
    plan = facts.plan
    lane, jid = effective_lane(facts, "dx2-train"), train_job_id(facts)
    spec, records = _settled(facts, lane)
    if set(records) != {jid}:
        raise Stop(f"lane {lane} holds {sorted(records)}, not exactly {jid}")
    _settled(facts, effective_lane(facts, "dx2-gated"))
    dataset, chunks = _dataset_evidence(facts)
    rec = records[jid]
    config = plan.root / S1B_CONFIG
    wanted = {"--dataset": str(dataset_path(plan, smoke=False)), "--config": str(config),
              "--init-student": str(plan.s1)}
    for flag, value in wanted.items():
        if _once(rec["entry_args"], flag, jid) != value:
            raise _void(f"job {jid}: its {flag} is not {value}")
    config_bytes = _read_trusted(config, "the pinned S1b config")
    if hashlib.sha256(config_bytes).hexdigest() != S1B_CONFIG_SHA256:
        raise _void(f"{config} is not the pinned S1b config {S1B_CONFIG_SHA256}")
    # load_distill_config keeps output_root under its own checkout's artifacts, so the host parse is of this
    # checkout's copy, which must hold the same pinned bytes (the canonical hash is of those bytes alone).
    own = CONTROLLER_ROOT / S1B_CONFIG
    if hashlib.sha256(own.read_bytes()).hexdigest() != S1B_CONFIG_SHA256:
        raise _void(f"the controller's {own} is not the pinned S1b config {S1B_CONFIG_SHA256}")
    canonical = load_distill_config(own).config_sha256
    try:
        designated, _ = nr.require_designated_output(rec)
        nr.require_current_digests(rec)
        _, summary = nr.read_output_summary(designated, nr._output_digests(rec), jid)
    except nr.AdmissionRefused as error:
        raise _void(str(error)) from None
    run_metadata, provenance, init, opened = (summary.get(key) if isinstance(summary.get(key), dict) else {}
                                              for key in ("run_metadata", "provenance", "init_student", "dataset"))
    found = {"dataset": provenance.get("dataset_manifest_sha256"),
             "opened dataset": opened.get("dataset_manifest_sha256"),
             "opened chunks": opened.get("chunk_manifest_sha256"),
             "config file": run_metadata.get("config_file_sha256"), "config": run_metadata.get("config_sha256"),
             "warm start": init.get("checkpoint_sha256")}
    attested = {"dataset": dataset["dataset_sha256"], "opened dataset": dataset["dataset_sha256"],
                "opened chunks": chunks, "config file": S1B_CONFIG_SHA256, "config": canonical,
                "warm start": S1CK}
    for name, value in attested.items():
        if not _exact(found[name], value):
            raise _void(f"job {jid}: its summary attests {name} {found[name]!r}, not {value!r}")
    try:
        fields = nr.student_evidence(job=jid, g_run=plan.g_run, config_sha=S1B_CONFIG_SHA256,
                                     dataset_sha=dataset["dataset_sha256"])
    except nr.AdmissionRefused as error:
        raise _void(str(error)) from None
    return {"fields": fields, "dataset_sha256": dataset["dataset_sha256"], "config_sha256": canonical}


def cmd_admit(facts) -> dict:
    """The only writer of a production ``student`` entry: ``admission_evidence``, then ``native_registry.append_
    student`` (its absence check and the append under one registry lock)."""
    evidence = admission_evidence(facts)
    try:
        seq = nr.append_student(evidence["fields"])
    except nr.AdmissionRefused as error:
        raise _void(str(error)) from None
    return {"seq": seq, "job": evidence["fields"]["job"], "path": str(facts.plan.root / evidence["fields"]["path"]),
            "dataset_sha256": evidence["dataset_sha256"], "config_sha256": evidence["config_sha256"]}


def student_contract(facts) -> dict:
    """The admitted S1b, for every S1b lane, ``gate`` and ``report``: exactly one production ``student`` entry citing
    the fine-tune's job (``train_job_id``), ``admit``'s evidence checks rerun (not its absence check), the entry's
    fields exactly what ``student_evidence`` derives, ``native_registry.recheck_entry`` and the student re-read through
    ``read_verified_student``."""
    entry = _student_entry(facts)
    evidence = admission_evidence(facts)
    recorded = {key: value for key, value in entry.items() if key not in ("seq", "prev_sha256")}
    differ = sorted(key for key in set(recorded) | set(evidence["fields"])
                    if recorded.get(key) != evidence["fields"].get(key))
    if differ:
        raise _void(f"registry entry seq {entry['seq']}: its {', '.join(differ)} are not what its evidence derives")
    path = str(facts.plan.root / entry["path"])
    try:
        nr.recheck_entry(entry, ei.registry_entries(EPOCH))
        ei.read_verified_student(path, expected_epoch=EPOCH, purpose="evaluate")
    except (nr.AdmissionRefused, ei.NativeTrustError) as error:
        raise _void(f"the admitted student seq {entry['seq']}: {error}") from None
    return {"seq": entry["seq"], "path": path, "job": entry["job"], "digests": entry["digests"],
            "dataset_sha256": evidence["dataset_sha256"]}


# -- the report chunk contract (I6) ----------------------------------------------------------------------------------

REPORT_ARMS = ("s1", "s1-student", "10x", "s1b")  # report_chunk_contract's arms (s1-student: the smoke's S1 search)
STUDENT_ARMS = ("s1-student", "s1b")
SEARCHED_KINDS = ("elite", "boss")  # --search-kinds elite,boss as the producer records it (SEARCH_KINDS order)


def pinned_s1_student(plan: rss.Plan) -> dict:
    """The pinned S1 as a student search player (the smoke's ``s1-student`` chunk): its raw path, its checkpoint and
    summary hashes and the ``pinned`` route."""
    return {"path": str(plan.s1), "checkpoint_sha256": S1CK, "training_summary_sha256": S1_SUMMARY,
            "admission": {"route": "pinned", "seq": None, "scope": None}}


def admitted_student(student: dict) -> dict:
    """The admitted S1b (``student_contract``'s result) as a player's receipt: its raw path, the checkpoint hash of
    its chosen files' digests (``checkpoint_sha256_from_digests``), ``digests["summary.json"]`` and the admitted
    route with its seq."""
    digests = student["digests"]
    chosen = {name.partition("/")[0] for name in digests if "/" in name}
    if len(chosen) != 1 or ei.SUMMARY not in digests:
        raise _void(f"the admitted student seq {student['seq']}: its digests name no single chosen checkpoint")
    prefix = f"{next(iter(chosen))}/"
    files = {name[len(prefix):]: digest for name, digest in digests.items() if name.startswith(prefix)}
    return {"seq": student["seq"], "path": student["path"], "job": student["job"],
            "checkpoint_sha256": ei.checkpoint_sha256_from_digests(files),
            "training_summary_sha256": digests[ei.SUMMARY],
            "admission": {"route": "admitted", "seq": student["seq"], "scope": "production"}}


def _report_search(jid: str, provenance: dict, arm: str, student: dict | None) -> None:
    """The chunk's search provenance is the arm's: none (``s1``: no ``search_*`` key, so ``chunk_search_identity`` is
    None), the pinned 10x teacher with SCFG and the teachers file, or the student search player."""
    keys = {key for key in provenance if key.startswith("search_")}
    if arm == "s1":
        if keys or rb.chunk_search_identity(provenance) is not None:
            raise _void(f"job {jid}: an S1 report chunk records search provenance {sorted(keys)}")
        return
    if arm == "10x":
        played = rb.chunk_search_identity(provenance)
        wanted = {"search_player": f"teacher:{TEACHER}", "search_kinds": list(SEARCHED_KINDS),
                  "search_config_sha256": TEACHER_CONFIG_SHA256, "search_teachers_sha256": TEACHERS_SHA256}
        found = None if played is None else {key: played[key] for key in wanted}
        if not _exact(found, wanted):
            raise _void(f"job {jid}: its search identity {found!r} is not the pinned teacher's {wanted!r}")
        return
    if keys != {"search_player", "search_kinds", "search_student"}:
        raise _void(f"job {jid}: its search provenance {sorted(keys)} is not a student search player's")
    record = provenance["search_student"] if isinstance(provenance["search_student"], dict) else {}
    found = {"search_player": provenance["search_player"], "search_kinds": provenance["search_kinds"],
             **{key: record.get(key) for key in ("checkpoint_sha256", "training_summary_sha256", "admission")}}
    wanted = {"search_player": f"student:{student['path']}", "search_kinds": list(SEARCHED_KINDS),
              **{key: student[key] for key in ("checkpoint_sha256", "training_summary_sha256", "admission")}}
    for name in wanted:
        if not _exact(found[name], wanted[name]):
            raise _void(f"job {jid}: its search player records {name} {found[name]!r}, not {wanted[name]!r}")


def _report_summary(jid: str, summary: dict, span: tuple[int, int], *, arm: str, student, g_run: str) -> None:
    """The attested summary: a complete argmax ``stage2-train`` round-37 replica-200 chunk of exactly ``span`` with
    the scheduled seeds, S1 combat on the pinned Gym, a clean learner at ``g_run`` and the arm's search identity."""
    first, count = span
    provenance = summary["provenance"]
    stage2, panel, learner, s1 = (provenance.get(key) if isinstance(provenance.get(key), dict) else {}
                                  for key in ("stage2", "panel", "learner", "student"))
    aggregates = summary.get("aggregates") if isinstance(summary.get("aggregates"), dict) else {}
    found = {"status": summary.get("status", "complete"), "aggregated runs": aggregates.get("runs"),
             "runs": provenance.get("runs"), "gym": provenance.get("gym_revision"),
             "panel": (panel.get("name"), panel.get("partition"), panel.get("replica"), panel.get("round")),
             "partition": provenance.get("partition"), "character": provenance.get("character"),
             "research seed": provenance.get("seed"), "sample": stage2.get("sample"),
             "learner": (learner.get("revision"), learner.get("dirty")), "smoke": provenance.get("smoke"),
             "combat player": provenance.get("combat_player"), "S1 summary": s1.get("training_summary_sha256"),
             "ascension": provenance.get("ascension"), "record_replay": provenance.get("record_replay")}
    wanted = {"status": "complete", "aggregated runs": count, "runs": [first, count],
              "gym": nr.PINNED_CONTRACT.source_revision,
              "panel": (nr.ROLLOUT_PANEL, "train", nr.ROLLOUT_REPLICA, REPORT_ROUND), "partition": "train",
              "character": nr.ROLLOUT_CHARACTER, "research seed": REPORT_SEED, "sample": False,
              "learner": (g_run, False), "smoke": False, "combat player": "student", "S1 summary": S1_SUMMARY,
              "ascension": ASCENSION, "record_replay": False}
    for name in wanted:
        if not _exact(found[name], wanted[name]):
            raise _void(f"job {jid}: its report chunk records {name} {found[name]!r}, not {wanted[name]!r}")
    if provenance.get("run_seeds") != nr._seeds(REPORT_ROUND, first, count):  # read here only, never copied
        raise _void(f"job {jid}: its chunk's run seeds are not the scheduled ones of indices {first}:{count}")
    _report_search(jid, provenance, arm, student)


def _report_argv(rec: dict, span: tuple[int, int], *, arm: str, student) -> None:
    """The job's effective argv (``full_run_entry.build_parser`` of its entry argv) plays the arm's report chunk: the
    panel, round, runs and research seed, S1 combat, the argmax production round-28 policy, no recording, and the
    arm's search player at elites and bosses (none for ``s1``)."""
    jid = rec["job_id"]
    played = nr._effective_gameplay(rec)
    spec = played.noncombat_player
    s1 = Path(rec["header"]["root"]) / ei.IMPORT_ROOT / EPOCH / "s1"
    search = (None if arm == "s1" else ("teacher", TEACHER) if arm == "10x" else ("student", student["path"]))
    found = {"panel": played.panel, "round": played.round, "runs": tuple(played.runs), "research seed": played.seed,
             "combat player": tuple(played.combat_player),
             "non-combat player": (getattr(spec, "kind", None), getattr(spec, "summary_sha256", None),
                                   getattr(spec, "sample", None), played.policy_scope),
             "record_replay": played.record_replay, "smoke": played.smoke,
             "search player": None if played.search_player is None else tuple(played.search_player),
             "search kinds": None if played.search_kinds is None else tuple(played.search_kinds)}
    wanted = {"panel": nr.ROLLOUT_PANEL, "round": REPORT_ROUND, "runs": tuple(span), "research seed": REPORT_SEED,
              "combat player": ("student", str(s1)), "non-combat player": ("stage2", POLICY28, False, "production"),
              "record_replay": False, "smoke": False, "search player": search,
              "search kinds": None if arm == "s1" else SEARCHED_KINDS}
    for name in wanted:
        if not _exact(found[name], wanted[name]):
            raise _void(f"job {jid}: it rendered {name} {found[name]!r}, not the {arm} report chunk's "
                        f"{wanted[name]!r}")


def _report_routing(jid: str, chunk: dict, arm: str) -> None:
    """Every fight row's ``player``: in a search arm on every row, ``search`` exactly for elite and boss fights and
    ``combat`` for every other kind, and each run's ``search_fights`` its search rows; in ``s1`` on none (an absent
    field means combat, as the producer writes it), and no run counts search fights."""
    for run in chunk["runs"]:
        rows = chunk["fights"].get(run["index"], [])
        if arm == "s1":
            if "search_fights" in run or any("player" in row for row in rows):
                raise _void(f"job {jid}: run {run['index']} of an S1 report chunk records a search player")
            continue
        for row in rows:
            wanted = "search" if row.get("kind") in SEARCHED_KINDS else "combat"
            if "player" not in row or row["player"] != wanted:
                raise _void(f"job {jid}: {row.get('case_id')!r}, a {row.get('kind')!r} fight, was played by "
                            f"{row.get('player', 'no recorded player')!r}, not {wanted!r}")
        searched = sum(row["player"] == "search" for row in rows)
        if not _exact(run.get("search_fights"), searched):
            raise _void(f"job {jid}: run {run['index']} records search_fights {run.get('search_fights')!r}, not its "
                        f"{searched} search rows")


TERMINALS = ("death", "empty_deck", "act3_no_keys", "heart_victory")  # full_run_entry's accepted terminal reasons


def _report_rows(jid: str, chunk: dict) -> None:
    """The run and fight rows' public fields the report reads, as ``full_run_entry.play_run`` writes them (on top of
    ``load_arm``, which joins by value, and ``check_arm_completeness``):

    - every run's ``index`` and every fight's ``run`` an exact int (not ``8.0`` or ``True``);
    - ``floors_reached`` a nonnegative int, ``victory`` and ``heart_victory`` booleans, equal (a non-legacy panel's
      victory is the Heart), and true when the terminal is ``heart_victory``;
    - the terminal and censor contract: a censored run has no terminal reason, a cap or Ruling-2 reason and its
      ``censor_at``; an uncensored run one of ``TERMINALS`` and no ``censor_at``; ``death`` is set exactly on a
      ``death`` terminal; a run ends in a ``death`` fight only on a ``death`` terminal, and only in its last fight;
    - fault detail on both sides of the join: a fault-censored run carries ``censor_detail`` (``detail_key`` valid)
      and ``censor_fight``, which is None (outside combat: no censored fight) or exactly its censored fight, whose
      ``censor_reason`` and ``censor_detail`` are the run's; a cap-censored run, a cap-censored fight and an
      uncensored fight carry no ``censor_detail`` (a cap-censored or uncensored run no ``censor_fight`` either); a
      censored fight settles no encounter.

    Any breach is VOID."""
    for run in chunk["runs"]:
        where = f"job {jid}: run {run.get('index')!r}"
        rows = chunk["fights"].get(run["index"], [])
        if type(run["index"]) is not int:
            raise _void(f"{where}: its index is not an integer")
        if any(type(row.get("run")) is not int for row in rows):
            raise _void(f"{where}: a fight row's run is not an integer")
        floors = run.get("floors_reached")
        if type(floors) is not int or floors < 0:
            raise _void(f"{where}: floors_reached {floors!r} is not a nonnegative integer")
        victory, heart = run.get("victory"), run.get("heart_victory")
        terminal, censored, reason = run.get("terminal_reason"), run["censored"], run.get("censor_reason")
        if type(victory) is not bool or type(heart) is not bool or victory != heart or (
                terminal == "heart_victory" and not heart):
            raise _void(f"{where}: victory {victory!r} and heart_victory {heart!r} disagree with terminal "
                        f"{terminal!r}")
        if censored:
            if terminal is not None or not isinstance(run.get("censor_at"), dict):
                raise _void(f"{where}: a censored run records terminal {terminal!r} or no censor_at")
        elif terminal not in TERMINALS or type(terminal) is not str or run.get("censor_at") is not None:
            raise _void(f"{where}: terminal_reason {terminal!r} is not one of {', '.join(TERMINALS)} (or a censor "
                        "point is recorded on an uncensored run)")
        if (terminal == "death") != isinstance(run.get("death"), dict) or (
                terminal != "death" and run.get("death") is not None):
            raise _void(f"{where}: its death {run.get('death')!r} disagrees with terminal {terminal!r}")
        deaths = [k for k, row in enumerate(rows) if row["outcome"] == "death"]
        if deaths and (terminal != "death" or deaths != [len(rows) - 1]):
            raise _void(f"{where}: a death fight at {deaths} does not end a run whose terminal is death")
        fault = censored and reason in fault_censors.FAULT_CENSOR_REASONS
        censored_rows = [row for row in rows if row["outcome"] == "censored"]
        if fault:
            if "censor_detail" not in run or "censor_fight" not in run:
                raise _void(f"{where}: its {reason} censor records no censor_detail or censor_fight")
            target = run["censor_fight"]
            wanted = [] if target is None else [target]
            if target is not None and type(target) is not str or [row["case_id"] for row in censored_rows] != wanted:
                raise _void(f"{where}: its censor_fight {target!r} is not its censored fight "
                            f"{[row['case_id'] for row in censored_rows]}")
            for row in censored_rows:
                if not _exact(row.get("censor_detail"), run["censor_detail"]) or "censor_detail" not in row:
                    raise _void(f"{where}: its censored fight's detail {row.get('censor_detail')!r} is not the run's "
                                f"{run['censor_detail']!r}")
        elif "censor_detail" in run or "censor_fight" in run:
            raise _void(f"{where}: a {'cap-censored' if censored else 'uncensored'} run records a fault censor's "
                        "detail or fight")
        for row in rows:
            if "censor_detail" in row and not (fault and row["outcome"] == "censored"):
                raise _void(f"{where}: fight {row['case_id']!r} records a censor_detail without a fault censor")
            if row["outcome"] == "censored" and row.get("encounter") is not None:
                raise _void(f"{where}: censored fight {row['case_id']!r} records encounter {row['encounter']!r}")


def report_chunk_contract(rec: dict, span: tuple[int, int], *, arm: str, student: dict | None = None,
                          g_run: str) -> dict:
    """An argmax report chunk (I6), read through the arm gate's digest-checked path (``nr.check_arm_chunk``'s
    model). Its summary is attested (``attested_chunk_summary`` through ``_verified_reader`` over the job's record:
    round 37, ``POLICY28``, ``S1CK``, the epoch) and is a complete ``stage2-train`` replica-200 chunk of exactly
    ``span`` with the scheduled seeds, argmax, S1 combat on the pinned Gym, a clean learner at ``g_run`` and the arm's
    search identity: none (``s1``), the pinned teacher, SCFG and teachers file at elites and bosses (``10x``), or
    ``student``'s path, checkpoint and summary hashes and admission (``s1-student``, the pinned S1; ``s1b``, the
    admitted entry's). The effective argv is the arm's. ``runs.jsonl`` and ``fights.jsonl`` are read once each through
    that reader and parsed by ``repin_determinism.load_arm`` (run rows exactly the span's runs, fight rows
    ``fight-000`` onwards), then ``check_arm_completeness`` (``check_run_censor`` included), the report's own row
    contract (``_report_rows``: exact indices, floors, the terminal and censor contract and fault detail on both sides
    of the run/fight join), then the routing of every fight row. Seeds are read only to check the schedule. Returns
    the summary, run rows and fight rows by run index; any breach is VOID."""
    if arm not in REPORT_ARMS or (arm in STUDENT_ARMS) != (student is not None):
        raise ValueError(f"report_chunk_contract: arm {arm!r} with student {student!r}")
    jid, span = rec["job_id"], tuple(span)
    reader = nr._verified_reader({rec["entry_output"]: rec}, {})
    try:
        summary = nr.attested_chunk_summary(rec, round_index=REPORT_ROUND, parent_sha256=POLICY28,
                                            rules_epoch=EPOCH, combat_checkpoint_sha256=S1CK, read=reader,
                                            what="report")
        _report_summary(jid, summary, span, arm=arm, student=student, g_run=g_run)
        _report_argv(rec, span, arm=arm, student=student)
        chunk = completeness.load_arm("report", [Path(rec["entry_output"])], seeds=True, read=reader)
        nr.check_arm_completeness(chunk)
        _report_rows(jid, chunk)
    except (ValueError, KeyError, TypeError, AttributeError) as error:  # AdmissionRefused, DeterminismError too
        raise _void(f"job {jid}: its report chunk: {error}") from None
    _report_routing(jid, chunk, arm)
    return {"summary": summary, "runs": chunk["runs"], "fights": chunk["fights"]}


# -- report lanes ----------------------------------------------------------------------------------------------------

def report_jobs(facts, lane: str, *, student: dict | None = None) -> list[dict]:
    """A settled report lane's chunks in schedule order: each job's host record the one read, its designated output
    unchanged since it ended, its chunk passing ``report_chunk_contract`` as its arm (the smoke's ``s1-student``
    against the pinned S1, ``dx2-rep-s1b`` against ``student``, S1b's receipt, derived from ``student_contract`` when
    not given), and the runs tiling the lane's schedule exactly once."""
    plan = facts.plan
    arms = {label: arm for label, arm, _, _ in SMOKE_REPORT} if lane == "dx2-smoke-rep" else None
    if lane == "dx2-rep-s1b" and student is None:
        student = admitted_student(student_contract(facts))
    arm_of = None if arms else REPORT_LANES[lane][0]
    lane = effective_lane(facts, lane)
    spec, records = _settled(facts, lane)
    jobs = []
    for job in spec["jobs"]:
        jid = cb.job_id(lane, job["label"])
        rec = records[jid]
        try:
            loaded, record_sha = nr.load_job(jid)
            if loaded != rec:
                raise nr.AdmissionRefused(f"job {jid}: its host record changed while it was read")
            nr.require_designated_output(rec)
            nr.require_current_digests(rec)
        except nr.AdmissionRefused as error:
            raise _void(f"lane {lane}: {error}") from None
        summary = rec["end"]["digests"].get(f"{_output_relative(rec)}/{ei.SUMMARY}")
        if summary is None:
            raise _void(f"lane {lane}: job {jid}'s record digests no {ei.SUMMARY}")
        arm = arms[job["label"]] if arms else arm_of
        span = rb.parse_span(_flag(job["args"], "--runs"), f"job {jid} --runs")
        player = pinned_s1_student(plan) if arm == "s1-student" else student if arm == "s1b" else None
        chunk = report_chunk_contract(rec, span, arm=arm, student=player, g_run=plan.g_run)
        jobs.append({"job": jid, "arm": arm, "runs": list(span), "summary_sha256": summary,
                     "record_sha256": record_sha, "record": rec, "chunk": chunk})
    wanted = ([[first, REPORT_CHUNK] for _, _, first, _ in SMOKE_REPORT] if arms
              else [[i * REPORT_CHUNK, REPORT_CHUNK] for i in range(REPORT_RUNS // REPORT_CHUNK)])
    if sorted(job["runs"] for job in jobs) != wanted:
        raise _void(f"lane {lane}: its runs do not tile its schedule exactly once")
    return jobs


def _fight_rows(chunk: dict) -> list[dict]:
    return [row for run in chunk["runs"] for row in chunk["fights"].get(run["index"], [])]


# -- the M2 smoke ----------------------------------------------------------------------------------------------------

SMOKE_LANES = ("dx2-gated", "dx2-smoke-rec", "dx2-smoke-lab", "dx2-smoke-train", "dx2-smoke-rep")
SMOKE_STEPS = 100  # s1b-smoke.toml's gradient_steps
SMOKE_EVAL_STEPS = (50, 100)  # its eval_every 50: the steps a checkpoint can be chosen at
FINAL_CHECKPOINT, BEST_CHECKPOINT = "checkpoint-final", "checkpoint-best"
WARM_START = {"sha256": S1CK, "purpose": "warm_start"}  # each published checkpoint's parent_checkpoint
SMOKE_SCHEMA = "spire-learn-distill-10x-m2-smoke-v1"


def smoke_train_receipt(rec: dict, *, dataset_sha256: str, chunks: dict) -> dict:
    """The smoke train job's receipt attests its exact inputs and outputs: its designated output unchanged since it
    ended; a complete trainer summary (read once, the recorded digest) of the smoke dataset ``dataset_sha256``, both
    as its outer provenance and in its ``dataset`` receipt, whose chunk map must be exactly ``chunks`` (Task 6's
    re-derived, job-attested map, as ``admit`` compares it); the pinned ``s1b-smoke.toml`` file and S1's warm start,
    with 100 completed steps; and the checkpoints as ``distill_train`` publishes them: ``checkpoint-final`` always,
    and the chosen one (``checkpoint-final`` itself when the chosen evaluation step is the last, otherwise
    ``checkpoint-best``; the pinned config evaluates at ``SMOKE_EVAL_STEPS``), with no ``candidates/`` left and no
    other directory. Each named directory's files are in the record digests (``metadata.json`` and ``model.pt``
    among them), and its ``metadata.json`` carries the warm-start ``parent_checkpoint`` and the step of its role
    (``run_metadata.step`` and ``training_state.optimizer_step``: 100 for the final, the chosen step for the best).
    Any breach is VOID."""
    jid = rec["job_id"]
    try:
        designated, _ = nr.require_designated_output(rec)
        nr.require_current_digests(rec)
        digests = nr._output_digests(rec)
        _, summary = nr.read_output_summary(designated, digests, jid)
    except nr.AdmissionRefused as error:
        raise _void(f"job {jid}: {error}") from None
    run_metadata, provenance, init, counters, final, chosen, opened = (
        summary.get(key) if isinstance(summary.get(key), dict) else {}
        for key in ("run_metadata", "provenance", "init_student", "counters", "final", "chosen", "dataset"))
    found = {"schema": summary.get("schema"), "status": summary.get("status"),
             "dataset": provenance.get("dataset_manifest_sha256"),
             "opened dataset": opened.get("dataset_manifest_sha256"),
             "opened chunks": opened.get("chunk_manifest_sha256"),
             "config file": run_metadata.get("config_file_sha256"), "warm start": init.get("checkpoint_sha256"),
             "completed steps": counters.get("optimizer_steps"), "final step": final.get("step")}
    wanted = {"schema": nr.TRAIN_SUMMARY_SCHEMA, "status": "complete", "dataset": dataset_sha256,
              "opened dataset": dataset_sha256, "opened chunks": chunks, "config file": S1B_SMOKE_CONFIG_SHA256,
              "warm start": S1CK, "completed steps": SMOKE_STEPS, "final step": SMOKE_STEPS}
    for name in wanted:
        if not _exact(found[name], wanted[name]):
            raise _void(f"job {jid}: its train summary attests {name} {found[name]!r}, not {wanted[name]!r}")
    step = chosen.get("step")
    if type(step) is not int or step not in SMOKE_EVAL_STEPS:
        raise _void(f"job {jid}: its train summary chooses step {step!r}, not one of its evaluation steps "
                    f"{list(SMOKE_EVAL_STEPS)}")
    name = ei.student_chosen_name(summary)
    expected = FINAL_CHECKPOINT if step == SMOKE_STEPS else BEST_CHECKPOINT
    final_name = final.get("checkpoint").rpartition("/")[2] if isinstance(final.get("checkpoint"), str) else None
    if name != expected or final_name != FINAL_CHECKPOINT:
        raise _void(f"job {jid}: its summary chooses {name!r} at step {step} (final {final_name!r}), not the trainer's "
                    f"{expected} with {FINAL_CHECKPOINT}")
    published = sorted({FINAL_CHECKPOINT, expected})
    steps = {FINAL_CHECKPOINT: SMOKE_STEPS, BEST_CHECKPOINT: step}
    try:
        fd, _ = ei._open_policy_directory(designated, f"job {jid} output")
        try:
            present = sorted(os.listdir(fd))
        finally:
            os.close(fd)
    except ei.NativeTrustError as error:
        raise _void(str(error)) from None
    directories = sorted({entry.partition("/")[0] for entry in digests if "/" in entry})
    if "candidates" in present or directories != published:
        raise _void(f"job {jid}: its output holds {present} with checkpoint directories {directories}, not exactly the "
                    f"published {published} (no candidates/)")
    for directory in published:
        files = {entry[len(directory) + 1:] for entry in digests if entry.startswith(f"{directory}/")}
        if not {"metadata.json", "model.pt"} <= files:
            raise _void(f"job {jid}: its {directory}'s files {sorted(files)} are not in the record digests")
        data = _read_trusted(designated / directory / "metadata.json", f"job {jid} {directory} metadata")
        if hashlib.sha256(data).hexdigest() != digests[f"{directory}/metadata.json"]:
            raise _void(f"job {jid}: its {directory}/metadata.json is not the one the supervisor digested")
        metadata = _strict(data.decode("utf-8"), f"job {jid} {directory}/metadata.json")
        parent = metadata.get("parent_checkpoint") if isinstance(metadata, dict) else None
        if not _exact(parent, WARM_START):
            raise _void(f"job {jid}: its {directory} carries parent_checkpoint {parent!r}, not the warm start "
                        f"{WARM_START!r}")
        recorded = {key: (metadata.get(key) if isinstance(metadata.get(key), dict) else {}).get(field)
                    for key, field in (("run_metadata", "step"), ("training_state", "optimizer_step"))}
        if not all(_exact(value, steps[directory]) for value in recorded.values()):
            raise _void(f"job {jid}: its {directory} records steps {recorded}, not its role's step "
                        f"{steps[directory]}")
    return {"job": jid, "summary_sha256": digests[ei.SUMMARY], "chosen": name, "chosen_step": step,
            "published": published, "completed_steps": SMOKE_STEPS}


def _record_shas(lane: str, records: dict) -> dict:
    """``{job ID: record SHA-256}`` of a settled lane, each record the one read."""
    out = {}
    for jid in sorted(records):
        try:
            loaded, record_sha = nr.load_job(jid)
        except nr.AdmissionRefused as error:
            raise _void(f"lane {lane}: {error}") from None
        if loaded != records[jid]:
            raise _void(f"lane {lane}: job {jid}'s host record changed while it was read")
        out[jid] = record_sha
    return out


def _routing_counts(rows: list[dict]) -> dict:
    """A chunk's fight rows by kind and player (an absent player is combat)."""
    counts = Counter(f"{row['kind']} {row.get('player', 'combat')}" for row in rows)
    return dict(sorted(counts.items()))


def derive_smoke(facts) -> dict:
    """The M2 smoke's document, derived read-only: the five smoke lanes settled; ``collection --smoke``, ``labels``
    and ``dataset --smoke`` passing (``_dataset_evidence``, ``dataset_handoff``'s, re-runs the first two inside
    ``derive_dataset`` and gives the re-derived chunk map); the smoke train job's receipt (``smoke_train_receipt``,
    against that map), with nothing of the smoke in the registry; the three report-shaped chunks passing
    ``report_chunk_contract`` as ``s1``, ``s1-student`` and ``10x``; and the ``s1-student`` chunk with at least one
    elite or boss fight played ``search`` and one hallway or event fight played ``combat``. Any breach, an unsettled
    lane included, is VOID."""
    plan = facts.plan
    try:
        lanes = facts.lanes()
        names = {lane: effective_lane(facts, lane, lanes) for lane in SMOKE_LANES}  # a replayed lane's L-2
        records = {lane: _settled(facts, names[lane], lanes)[1] for lane in SMOKE_LANES}
        dataset, chunks = _dataset_evidence(facts, smoke=True)  # dataset_handoff's document and its chunk map
        train = records["dx2-smoke-train"]
        if len(train) != 1:
            raise _void(f"lane {names['dx2-smoke-train']} holds {sorted(train)}, not exactly one train job")
        receipt = smoke_train_receipt(next(iter(train.values())), dataset_sha256=dataset["dataset_sha256"],
                                      chunks=chunks)
        chunks = report_jobs(facts, "dx2-smoke-rep")
    except Stop as stop:
        raise _void(f"the M2 smoke: {stop}") from None
    try:
        entries = ei.registry_entries(EPOCH)
    except ei.NativeTrustError as error:
        raise _void(str(error)) from None
    smoke_jobs = {jid for lane_records in records.values() for jid in lane_records}
    cited = sorted({jid for entry in entries for jid in nr.entry_jobs(entry)} & smoke_jobs)
    if cited:
        raise _void(f"the M2 smoke: registry entries cite its jobs {cited}; nothing of the smoke is admitted")
    rows = _fight_rows(next(job["chunk"] for job in chunks if job["arm"] == "s1-student"))
    if not any(row["kind"] in SEARCHED_KINDS and row["player"] == "search" for row in rows):
        raise _void("the M2 smoke: the s1-student chunk plays no elite or boss fight by its search player")
    if not any(row["kind"] in ("hallway", "event") and row["player"] == "combat" for row in rows):
        raise _void("the M2 smoke: the s1-student chunk plays no hallway or event fight by its combat player")
    return {
        "schema": SMOKE_SCHEMA, "g_run": plan.g_run,
        "lanes": {names[lane]: _record_shas(names[lane], records[lane]) for lane in SMOKE_LANES},
        "dataset": {key: dataset[key] for key in ("dataset", "dataset_sha256", "collection_sha256", "fights",
                                                  "emitting", "rows", "fault_dropped", "zero_row", "escaped")},
        "train": receipt,
        "report_chunks": {job["job"]: {"arm": job["arm"], "runs": job["runs"], "summary_sha256": job["summary_sha256"],
                                       "fights": _routing_counts(_fight_rows(job["chunk"]))} for job in chunks},
        "verdict": "SMOKE"}


def cmd_smoke(facts) -> dict:
    """Derive the M2 smoke and write ``$DX/gates/m2-smoke.json`` by exclusive create (exit 0; any breach exits 2)."""
    path = gate_document(facts.plan, "m2-smoke.json")
    if os.path.lexists(path):
        raise _void(f"{path} exists: the M2 smoke document is never written twice")
    document = derive_smoke(facts)
    write_exclusive(path, document, "the M2 smoke document")
    return document


def smoke_handoff(facts) -> dict:
    """``spec dx2-rs-s1``'s prerequisite: the stored M2 smoke document must be, byte for byte, the SMOKE document
    re-derived now (``derive_smoke``); none is a STOP, another document VOID."""
    path = gate_document(facts.plan, "m2-smoke.json")
    if not os.path.lexists(path):
        raise Stop(f"spec dx2-rs-s1 needs the M2 smoke's SMOKE document {path} (dx smoke): there is none")
    document = _handoff(path, derive_smoke(facts), "the M2 smoke document")
    return {"document": str(path), "sha256": hashlib.sha256(spec_text(document).encode("utf-8")).hexdigest(),
            "verdict": document["verdict"]}


# -- gate DISTILL-10X ------------------------------------------------------------------------------------------------

RS129_PANEL_SHA256 = "25c08353713c90101a18dac2769c4dde72d495d0d2dd78ec2d4d51a60496e94d"  # H's document's panel
GATE_CASES, GATE_ACT2_CASES = 1024, 324  # RS-129's cases and its Act 2 cases (the gate's fixed denominators)
GATE_ALPHA = Fraction(1, 20)
GATE_ACT2_MARGIN = Fraction(-2, 100)  # at most 6 fewer Act 2 wins
GATE_CENSOR_CEILING = Fraction(2, 100)  # at most 20 censored cases in each arm
GATE_LANES = (("s1", "dx2-rs-s1"), ("10x", "dx2-rs-10x"), ("s1b", "dx2-rs-s1b"))
GATE_PLAYERS = tuple(player for player, _ in GATE_LANES)
GATE_SCHEMA = "spire-learn-distill-10x-gate-v1"
GATE_RULE = ("PASS iff 2 * (W_b - W_1) >= W_10 - W_1; c > d and the exact McNemar p(c, d) < Fraction(1, 20); "
             "Fraction(W_b^A2 - W_1^A2, 324) >= Fraction(-2, 100); and Fraction(censored, 1024) <= Fraction(2, 100) "
             "in each arm (censored: outcome incomplete; escaped is a non-win, not censored); else FAIL")


def gate_criteria(w1: int, w10: int, wb: int, c: int, d: int, wb_a2: int, w1_a2: int, censored: dict) -> dict:
    """Gate DISTILL-10X's four criteria (``Fraction`` only), each with its values and ``pass``. ``wb - w1`` must be
    ``c - d`` (the same paired cases) and ``censored`` the three arms' counts."""
    counts = (w1, w10, wb, c, d, wb_a2, w1_a2)
    if (any(type(count) is not int or count < 0 for count in counts) or wb - w1 != c - d
            or not isinstance(censored, dict) or set(censored) != set(GATE_PLAYERS)
            or any(type(count) is not int or count < 0 for count in censored.values())):
        raise ValueError(f"the gate needs counts with W_b - W_1 = c - d and the three arms' censors, got W_1 {w1!r}, "
                         f"W_10 {w10!r}, W_b {wb!r}, c {c!r}, d {d!r}, Act 2 {wb_a2!r}/{w1_a2!r}, censored "
                         f"{censored!r}")
    p = mcnemar_exact_p(c, d)
    return {
        "margin": {"twice_wb_minus_w1": 2 * (wb - w1), "w10_minus_w1": w10 - w1,
                   "pass": 2 * (wb - w1) >= w10 - w1},
        "mcnemar": {"c": c, "d": d, "p_value": float(p), "alpha": float(GATE_ALPHA), "pass": c > d and p < GATE_ALPHA},
        "act2": {"wb_a2": wb_a2, "w1_a2": w1_a2, "difference": wb_a2 - w1_a2, "cases": GATE_ACT2_CASES,
                 "pass": Fraction(wb_a2 - w1_a2, GATE_ACT2_CASES) >= GATE_ACT2_MARGIN},
        "censors": {"censored": {player: censored[player] for player in GATE_PLAYERS}, "cases": GATE_CASES,
                    "pass": all(Fraction(censored[player], GATE_CASES) <= GATE_CENSOR_CEILING
                                for player in GATE_PLAYERS)}}


def gate_verdict(w1: int, w10: int, wb: int, c: int, d: int, wb_a2: int, w1_a2: int, censored: dict) -> str:
    """Gate DISTILL-10X (the plan's "Exact gate DISTILL-10X"): PASS iff all four criteria of ``gate_criteria`` pass,
    else FAIL (valid evidence below the gate)."""
    criteria = gate_criteria(w1, w10, wb, c, d, wb_a2, w1_a2, censored)
    return "PASS" if all(item["pass"] for item in criteria.values()) else "FAIL"


def _act_kind_cells(cases: dict, won: set) -> dict:
    """Cases and wins per ``act N kind`` cell, in panel order."""
    cells = {}
    for case_id, note in sorted(cases.items(), key=lambda item: item[1]["panel_index"]):
        cell = cells.setdefault(f"act {note['act']} {note['kind']}", {"cases": 0, "wins": 0})
        cell["cases"] += 1
        cell["wins"] += int(case_id in won)
    return dict(sorted(cells.items()))


def gate_score(rows: dict, cases: dict) -> dict:
    """The gate's arithmetic on checked rows (``{player: {case id: row}}`` over the same cases): W_1, W_10, W_b; c
    (only S1b wins) and d (only S1 wins); the Act 2 wins; and per arm its wins, outcomes, censors (outcome
    ``incomplete``, by reason and detail key) and wins by act and kind."""
    wins = {player: {case_id for case_id, row in rows[player].items() if row["outcome"] == "win"}
            for player in GATE_PLAYERS}
    act2 = {case_id for case_id, note in cases.items() if note["act"] == 2}
    arms = {}
    for player in GATE_PLAYERS:
        outcomes = Counter(row["outcome"] for row in rows[player].values())
        arms[player] = {"wins": len(wins[player]), "act2_wins": len(wins[player] & act2),
                        "outcomes": {word: outcomes[word] for word in rev.OUTCOME_WORDS},
                        "censored": outcomes["incomplete"], **fault_censors.tallies(rows[player].values()),
                        "wins_by_act_kind": _act_kind_cells(cases, wins[player])}
    return {"w1": len(wins["s1"]), "w10": len(wins["10x"]), "wb": len(wins["s1b"]),
            "c": len(wins["s1b"] - wins["s1"]), "d": len(wins["s1"] - wins["s1b"]),
            "wb_a2": arms["s1b"]["act2_wins"], "w1_a2": arms["s1"]["act2_wins"], "act2_cases": len(act2),
            "censored": {player: arms[player]["censored"] for player in GATE_PLAYERS}, "arms": arms}


def derive_gate(facts) -> dict:
    """Gate DISTILL-10X's document, derived read-only and written nowhere. Every check runs before any arithmetic:
    first the RS-129 panel contract through ``m1_facts`` (its SHA H's, ``RS129_PANEL_SHA256``), then ``student``,
    then the three settled arm lanes at ``--g-run`` (``dx2-rs-s1``, ``dx2-rs-10x`` and ``dx2-rs-s1b``, S1b's
    summaries the admitted entry's), each covering the panel's cases exactly once. Any breach, an unsettled lane
    included, is VOID."""
    plan = facts.plan
    try:
        panel, cases = _panel_contract(m1_facts(plan), manifest_path(plan, smoke=False), smoke=False)
        if panel["panel_sha256"] != RS129_PANEL_SHA256:
            raise _void(f"gate DISTILL-10X: the RS-129 panel is {panel['panel_sha256']}, not H's {RS129_PANEL_SHA256}")
        student = admitted_student(student_contract(facts))
        arms = {}
        for player, lane in GATE_LANES:
            arms.update(arm_contract(facts, lane, panel, cases, student=student if player == "s1b" else None))
    except DropHalted:  # fix 3: a HALT under the drop is a STOP for the user, not VOID evidence
        raise
    except Stop as stop:  # the gate reads only settled evidence: anything else is no evidence
        raise _void(f"gate DISTILL-10X: {stop}") from None
    for player in GATE_PLAYERS:
        if player not in arms or set(arms[player]["rows"]) != set(cases):
            raise _void(f"gate DISTILL-10X: the {player} arm does not cover the panel's {len(cases)} cases exactly "
                        "once")
    score = gate_score({player: arms[player]["rows"] for player in GATE_PLAYERS}, cases)
    counts = {key: score[key] for key in ("w1", "w10", "wb", "c", "d", "wb_a2", "w1_a2", "censored")}
    criteria = gate_criteria(**counts)
    return {"schema": GATE_SCHEMA, "gate": "DISTILL-10X", "g_run": plan.g_run, "panel": panel["panel"],
            "manifest": panel["manifest"], "panel_sha256": panel["panel_sha256"], "cases": panel["cases"],
            "act2_cases": score["act2_cases"],
            "student": {key: student[key] for key in ("seq", "path", "job", "checkpoint_sha256",
                                                      "training_summary_sha256", "admission")},
            "arms": {player: {"lane": arms[player]["lane"], "jobs": dict(sorted(arms[player]["jobs"].items())),
                              **score["arms"][player]} for player in GATE_PLAYERS},
            **{key: score[key] for key in ("w1", "w10", "wb", "c", "d")},
            "p_value": criteria["mcnemar"]["p_value"], "wb_a2": score["wb_a2"], "w1_a2": score["w1_a2"],
            "criteria": criteria, "rule": GATE_RULE,
            "verdict": "PASS" if all(item["pass"] for item in criteria.values()) else "FAIL"}


def cmd_gate(facts) -> tuple[dict, int]:
    """Derive gate DISTILL-10X and write ``$DX/gates/gate.json`` by exclusive create; exit 0 PASS, 5 FAIL (VOID
    writes nothing and exits 2)."""
    path = gate_document(facts.plan, "gate.json")
    if os.path.lexists(path):
        raise _void(f"{path} exists: gate DISTILL-10X's document is never written twice")
    document = derive_gate(facts)
    write_exclusive(path, document, "gate DISTILL-10X's document")
    return document, EXIT_OK if document["verdict"] == "PASS" else EXIT_FAIL


def gate_handoff(facts) -> dict:
    """The report lanes' (and ``report``'s) prerequisite: the stored gate document must be, byte for byte,
    ``derive_gate`` re-run now, with verdict PASS or FAIL (a completed FAIL still reaches the report). No document,
    or a gate that is VOID now, is a STOP; an edited document is VOID."""
    path = gate_document(facts.plan, "gate.json")
    if not os.path.lexists(path):
        raise Stop(f"the report needs gate DISTILL-10X's document {path} (dx gate): there is none")
    try:  # any evidence error re-deriving the gate (a VOID, or a reader's own error such as RunCasesError)
        derived = derive_gate(facts)
    except (rss.StepsError, ValueError, KeyError, TypeError, OSError, cb.BudgetRefused) as error:
        raise Stop(f"gate DISTILL-10X is VOID now ({error}): no report") from None
    document = _handoff(path, derived, "gate DISTILL-10X's document")
    if document["verdict"] not in ("PASS", "FAIL"):
        raise Stop(f"gate DISTILL-10X is {document['verdict']}: no report")
    return {"document": str(path), "sha256": hashlib.sha256(spec_text(document).encode("utf-8")).hexdigest(),
            "verdict": document["verdict"], "panel_sha256": document["panel_sha256"],
            "student_seq": document["student"]["seq"]}


# -- the report ------------------------------------------------------------------------------------------------------

REPORT_LANE_ARMS = (("s1", "dx2-rep-s1"), ("s1b", "dx2-rep-s1b"), ("10x", "dx2-rep-10x"))
REPORT_SEARCH_ARMS = ("s1b", "10x")
REPORT_SCHEMA = "spire-learn-distill-10x-report-v1"


def _boss_cleared(rows: list[dict], act: int) -> bool:
    return any(row["kind"] == "boss" and row["act"] == act and row["outcome"] == "victory" for row in rows)


def _boss_status(run: dict, rows: list[dict], act: int) -> bool | None:
    """A run's Act ``act`` boss clear as the report knows it: True once a won boss fight of that act is observed (a
    later censor leaves it known), False for an uncensored run that did not clear it, and None (unresolved) for a
    censored run that had not cleared it, whether the censor fell in that boss fight or before it (Ruling 2 settles
    neither; the RS-129 gate's own non-win rule is not this report's)."""
    if _boss_cleared(rows, act):
        return True
    return None if run["censored"] else False


def report_arm(lane: str, jobs: list[dict]) -> dict:
    """One report arm's descriptive counts over its checked chunks: runs, mean floors, Act 1 and Act 2 boss clears
    (runs that won that act's boss fight) and how many of each are unresolved by a censor (``_boss_status``), Act 3
    reach, deaths by the act and kind of the fight that ended the run, censored runs by reason and detail key and
    the floors observed at their censors, CPU-s per run (the jobs' charged CPU-s) and search fights by kind."""
    runs = [run for job in jobs for run in job["chunk"]["runs"]]
    fights = {run["index"]: job["chunk"]["fights"].get(run["index"], []) for job in jobs
              for run in job["chunk"]["runs"]}
    deaths = Counter()
    for run in runs:
        if run.get("terminal_reason") == "death":
            fatal = next((row for row in fights[run["index"]] if row["outcome"] == "death"), None)
            deaths[f"act {fatal['act']} {fatal['kind']}" if fatal else f"act {run['act_reached']} outside a fight"] += 1
    searched = Counter(row["kind"] for rows in fights.values() for row in rows if row.get("player") == "search")
    cpu = sum(job["record"]["end"]["charged_cpu_s"] for job in jobs)
    return {"lane": lane, "jobs": {job["job"]: job["record_sha256"] for job in jobs}, "runs": len(runs),
            "mean_floors": sum(run["floors_reached"] for run in runs) / len(runs),
            "floors_at_censor": {"runs": sum(run["censored"] for run in runs),
                                 "by_floor": {str(floor): n for floor, n in sorted(Counter(
                                     run["floors_reached"] for run in runs if run["censored"]).items())}},
            "act1_boss_clears": sum(_boss_cleared(fights[run["index"]], 1) for run in runs),
            "act2_boss_clears": sum(_boss_cleared(fights[run["index"]], 2) for run in runs),
            "boss_clear_unresolved": {f"act{act}": sum(_boss_status(run, fights[run["index"]], act) is None
                                                       for run in runs) for act in (1, 2)},
            "act3_reached": sum(run["act_reached"] >= 3 for run in runs),
            "deaths": {"runs": sum(deaths.values()), "by_act_kind": dict(sorted(deaths.items()))},
            "censored": {"runs": sum(run["censored"] for run in runs), **fault_censors.tallies(runs)},
            "cpu_s_per_run": cpu / len(runs),
            "search_fights": {"total": sum(searched.values()), "by_kind": dict(sorted(searched.items()))}}


def report_paired(arm: list[dict], s1: list[dict]) -> dict:
    """A search arm against S1, run by run on the same indices (the same seeds): the paired floor signs and mean
    difference (descriptive, with ``censored_pairs``: pairs where either arm's floors were observed at a censor), and
    the exact McNemar p of each act's boss clear (``a``: only the search arm clears it, ``b``: only S1) over the pairs
    whose status is known in both arms, ``excluded`` counting the pairs a censor left unresolved in either."""
    def by_index(jobs):
        return {run["index"]: (run, job["chunk"]["fights"].get(run["index"], [])) for job in jobs
                for run in job["chunk"]["runs"]}

    mine, theirs = by_index(arm), by_index(s1)
    if set(mine) != set(theirs):
        raise _void("the report: a search arm and S1 do not play the same runs")
    diffs = [mine[i][0]["floors_reached"] - theirs[i][0]["floors_reached"] for i in sorted(mine)]
    out = {"runs": len(diffs), "higher": sum(diff > 0 for diff in diffs), "lower": sum(diff < 0 for diff in diffs),
           "ties": sum(diff == 0 for diff in diffs), "mean_floor_diff": sum(diffs) / len(diffs),
           "censored_pairs": sum(mine[i][0]["censored"] or theirs[i][0]["censored"] for i in mine)}
    for act in (1, 2):
        status = {i: (_boss_status(*mine[i], act), _boss_status(*theirs[i], act)) for i in mine}
        known = [pair for pair in status.values() if None not in pair]
        a = sum(ours and not other for ours, other in known)
        b = sum(other and not ours for ours, other in known)
        out[f"act{act}_boss_clear"] = {"pairs": len(known), "excluded": len(status) - len(known), "a": a, "b": b,
                                       "p_value": float(mcnemar_exact_p(a, b))}
    return out


def derive_report(facts) -> dict:
    """The report's document, derived read-only and descriptive (no verdict): gate DISTILL-10X's document re-derived
    with verdict PASS or FAIL (``gate_handoff``: none, or a gate VOID now, is a STOP); each ``dx2-rep-*`` lane
    settled, every chunk passing ``report_chunk_contract`` (S1b's against the admitted entry) and each arm's chunks
    tiling 0-511 exactly once; then per arm ``report_arm`` and, for each search arm against S1, ``report_paired`` (the
    paired floor signs and the boss-clear McNemar that settle PG-LONG's owed search report)."""
    plan = facts.plan
    gate = gate_handoff(facts)
    student = admitted_student(student_contract(facts))
    jobs = {arm: report_jobs(facts, lane, student=student if arm == "s1b" else None)
            for arm, lane in REPORT_LANE_ARMS}
    return {"schema": REPORT_SCHEMA, "g_run": plan.g_run,
            "panel": {"name": nr.ROLLOUT_PANEL, "round": REPORT_ROUND, "runs": [0, REPORT_RUNS],
                      "policy_sha256": POLICY28, "action_selection": "argmax"},
            "gate": {"document": gate["document"], "sha256": gate["sha256"], "result": gate["verdict"]},
            "student": {key: student[key] for key in ("seq", "path", "checkpoint_sha256", "training_summary_sha256")},
            "arms": {arm: report_arm(effective_lane(facts, lane), jobs[arm]) for arm, lane in REPORT_LANE_ARMS},
            "against_s1": {arm: report_paired(jobs[arm], jobs["s1"]) for arm in REPORT_SEARCH_ARMS},
            "note": "descriptive: the paired floor signs and each search arm's boss-clear McNemar against S1 settle "
                    "PG-LONG's owed search report; nothing here is a gate"}


def cmd_report(facts) -> dict:
    """Derive the report and write ``$DX/gates/report.json`` by exclusive create (exit 0; VOID 2, STOP 6)."""
    path = gate_document(facts.plan, "report.json")
    if os.path.lexists(path):
        raise _void(f"{path} exists: the report is never written twice")
    document = derive_report(facts)
    write_exclusive(path, document, "the report")
    return document


# -- the M2 spec -----------------------------------------------------------------------------------------------------

def _prerequisite_collection(smoke: bool):
    def check(plan, facts):
        return collection_contract(facts, collection_manifest(plan, smoke=smoke), smoke=smoke)
    return check


def _prerequisite_teachers(plan, facts):
    check_teachers(plan)
    return None


def _prerequisite_gate(plan, facts):
    return {"gate": gate_handoff(facts)}


def _prerequisite_gate_10x(plan, facts):
    check_teachers(plan)
    return {"gate": gate_handoff(facts)}


def _prerequisite_s1b_report(plan, facts):
    return {"student": student_contract(facts), "gate": gate_handoff(facts)}


# Each M2 lane's own prerequisite (plan, facts) -> its evidence or None, after its predecessors and M1's evidence.
M2_PREREQUISITES = {
    "dx2-smoke-lab": _prerequisite_collection(True),
    "dx2-smoke-train": lambda plan, facts: dataset_handoff(facts, smoke=True),
    "dx2-smoke-rep": _prerequisite_teachers,
    "dx2-rs-s1": lambda plan, facts: smoke_handoff(facts),
    "dx2-rs-10x": _prerequisite_teachers,
    "dx2-lab1": _prerequisite_collection(False),
    "dx2-lab": _prerequisite_bulk_labels,
    "dx2-lab-s": resume_handoff,
    "dx2-lab-r": resume_handoff,
    "dx2-train": lambda plan, facts: dataset_handoff(facts),
    "dx2-rs-s1b": lambda plan, facts: student_contract(facts),
    "dx2-rep-s1": _prerequisite_gate,
    "dx2-rep-s1b": _prerequisite_s1b_report,
    "dx2-rep-10x": _prerequisite_gate_10x,
}


def m2_prerequisite(plan: rss.Plan, facts, lane: str) -> dict | None:
    check = M2_PREREQUISITES.get(lane)
    return None if check is None else check(plan, facts)


def cmd_spec_m2(facts, lane: str) -> dict:
    """An M2 lane's spec: every earlier M2 lane settled at ``--g-run``; ``dx-rss`` and ``dx-col`` settled and H's
    PASS re-derived at ``G_1`` (``m1_evidence``); the lane's own prerequisite; then the forecast (the project cap
    and the ledger cap checked separately, and the ledger admitting the reservation) and, for ``dx2-lab``, the
    last-launch floor. A label lane's jobs must pin the collection its prerequisite checked (``dx2-lab``: also the one
    its ``dx2-lab1`` chunk was labelled from, in the GO projection and as the builder read it); otherwise VOID. Only
    then is the spec written (exclusive create) and its three commands printed.

    A replay ``<L>-2`` first passes ``replay_refusal`` (``<L>-3`` never does), then runs exactly L's checks: L's
    predecessors, L's prerequisite and L's forecast, for L's spec under the replay's name. Every earlier lane is read
    as its effective lane (``effective_lane``).

    A resume lane (fix 2) first passes ``resume_refusal``; its predecessors read a resumed ``dx2-lab`` through
    ``lab_partial`` (``settle_predecessors``, which skips the resume lanes otherwise), its forecast counts the resume
    lanes still ahead, and ``dx2-lab-r`` refuses (STOP) a last-launch floor above its reservation."""
    plan = facts.plan
    lanes = facts.lanes()
    if lane in M2_REPLAYS or lane in M2_SECOND_REPLAYS or lane in M2_NO_REPLAYS:
        replay_refusal(facts, lane, lanes)
    base = M2_REPLAYS.get(lane, lane)
    if base in RESUME_LANES:
        resume_refusal(facts, lane, lanes)
    dropped = settle_predecessors(facts, base, lanes)  # carried forward: nothing is read after the spec is written
    m1 = m1_evidence(plan)
    if lane in lanes:
        raise Stop(f"lane {lane} was already admitted ({lanes[lane]['status']}); lane names are never reused")
    path = spec_path(plan, lane)
    if os.path.lexists(path):
        raise _void(f"{path} exists: a spec is never written twice")
    checked = m2_prerequisite(plan, facts, base)
    spec, reservation, built = build_lane(plan, facts, lane, lanes)
    if base in ("dx2-smoke-lab", "dx2-lab1", LAB, *RESUME_LANES):  # the jobs pin the one collection every read saw
        seen = {"its prerequisite checked": checked["sha256"]} if base not in (LAB, *RESUME_LANES) else {
            "its prerequisite checked": checked["checked_collection_sha256"],
            "dx2-lab1's chunk was labelled from (the GO projection's)": checked["collection_sha256"],
            "dx2-lab1's chunk was labelled from (read by the lane builder)": built["lab1"]["collection_sha256"]}
        for what, value in seen.items():
            if built["collection_sha256"] != value:
                raise _void(f"lane {lane}'s label jobs would pin collection {built['collection_sha256']}, not the "
                            f"collection {value} {what}: the manifest changed in between")
    fc = forecast(facts, base, reservation=reservation,
                  resume=built["estimates"] if base in RESUME_LANES else None)
    if not fc["project_fits"]:
        raise Stop(f"the project cap: booking {lane} needs {fc['need_core_h']:.6f} core-h (peak at "
                   f"{fc['peak_lane']}), past {PROJECT_CAP_M2:g}")
    if not fc["ledger_fits"]:
        raise Stop(f"the ledger cap: booking {lane} needs {fc['ledger_need_core_h']:.6f} core-h of the ledger (peak "
                   f"at {fc['peak_lane']}), past its {fc['ledger_cap_core_h']:g}")
    ledger = ledger_view(plan)
    if ledger["halted"] or ledger["cap_reached"]:
        raise Stop(f"the ledger is {'HALTed' if ledger['halted'] else 'at cap_reached'}: it admits no lane")
    if ledger["committed_cpu_s"] + reservation * cb.CORE_H_CPU_S > ledger["cap_core_h"] * cb.CORE_H_CPU_S:
        raise Stop(f"the ledger cap: {ledger['committed_cpu_s'] / cb.CORE_H_CPU_S:.6f} core-h committed plus "
                   f"{lane}'s reservation {reservation:g} exceeds its {ledger['cap_core_h']:g} core-h cap")
    if base == "dx2-lab" and not built["label_rule"]["floor_fits"]:
        rule = built["label_rule"]
        raise Stop(f"last-launch floor above the approved reservation: {rule['last_launch_floor_core_h']:.6f} core-h "
                   f"against {rule['reservation_core_h']:.6f} at c1 {rule['c1_cpu_s_per_fight']:g} and timeout "
                   f"{rule['timeout_s']} s, for a user ruling (the controller never books above the approved term)")
    if base == REST and not built["rest_rule"]["floor_fits"]:
        rule = built["rest_rule"]
        raise Stop(f"last-launch floor above the approved reservation: {rule['last_launch_floor_core_h']:.6f} core-h "
                   f"against {rule['reservation_core_h']:.6f} for {REST}'s {rule['f_u']} fights at c1 "
                   f"{rule['c1_cpu_s_per_fight']:g} and timeout {rule['timeout_s']} s, for a user ruling (the "
                   "controller never books above the approved term)")
    write_spec(path, spec)
    commands = [[str(part) for part in command]
                for command in pl.lane_commands(plan, spec, reservation, spec_path=path)]
    out = {"lane": lane, "spec_file": str(path), "lane_spec": spec, "commands": commands,
           "shell": [rss._shell(command) for command in commands], "reservation_core_h": reservation,
           "commitment_core_h": fc["commitment_core_h"], "project_cap_core_h": PROJECT_CAP_M2, "forecast": fc,
           "m1": m1, "ledger": {"cap_core_h": ledger["cap_core_h"],
                                "committed_core_h": ledger["committed_cpu_s"] / cb.CORE_H_CPU_S}}
    if built is not None:
        out["built_from"] = built
    if checked is not None:
        out["prerequisite"] = checked
    if base != lane:
        out["replay_of"] = base
    if dropped is not None:  # fix 3: dx2-lab-s stood for its drop evidence among the predecessors
        out["dropped_straggler"] = dropped
    return out


# -- the command line ------------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="distill_10x.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--state-dir", required=True, help="the supervisor's host state (absolute, holds budget.json)")
    parser.add_argument("--g-run", required=True, help="the 40-hex revision the gated checkout is clean at (G_1 for "
                                                        "M1, G_2 for M2)")
    sub = parser.add_subparsers(dest="command", required=True)
    spec = sub.add_parser("spec", help="write a lane's spec and print its three commands")
    spec.add_argument("lane", metavar="LANE", choices=(*LANE_ORDER, *M2_ORDER, *M2_REPLAYS, *M2_SECOND_REPLAYS,
                                                         *M2_NO_REPLAYS),
                      help=f"a lane of {', '.join((*LANE_ORDER, *M2_ORDER))}, or a failed M2 lane's replay <lane>-2")
    sources = sub.add_parser("sources", help="check a closed recording lane's (or a report lane's) evidence")
    sources.add_argument("lane", choices=(*RECORDING, *REPORT_LANES))
    panel = sub.add_parser("panel", help="check the RS-129 (or smoke) manifest against its recording lane")
    panel.add_argument("--manifest", type=Path, required=True)
    panel.add_argument("--smoke", action="store_true", help="RS-129-smoke, from dx-smoke-rec")
    headroom = sub.add_parser("headroom", help="derive headroom rule H from the closed arm lanes and write its "
                                               "document (exit 0 PASS or SMOKE, 5 FAIL, 2 VOID)")
    headroom.add_argument("--manifest", type=Path, required=True)
    headroom.add_argument("--smoke", action="store_true", help="RS-129-smoke, from dx-smoke-eval (verdict SMOKE)")
    collection = sub.add_parser("collection", help="check the collection manifest against its recording lane (I5)")
    collection.add_argument("--manifest", type=Path, required=True)
    collection.add_argument("--smoke", action="store_true", help="the smoke collection, from dx2-smoke-rec")
    labels = sub.add_parser("labels", help="check a closed label lane's chunks")
    labels.add_argument("lane", choices=(*LABEL_LANES[True], *LABEL_LANES[False], *RESUME_LANES))
    sub.add_parser("projection", help="project the labels from dx2-lab1 and write projection.json (exit 0 GO, "
                                      "6 STOP or ABANDON)")
    dataset = sub.add_parser("dataset", help="write the dataset manifest and its document")
    dataset.add_argument("--smoke", action="store_true", help="the smoke dataset, from dx2-smoke-lab")
    sub.add_parser("admit", help="admit S1b from dx2-train (the only writer of a production student entry)")
    sub.add_parser("student", help="check the admitted S1b and print its seq and path")
    sub.add_parser("smoke", help="check the M2 smoke and write m2-smoke.json (exit 0 SMOKE, 2 VOID)")
    sub.add_parser("gate", help="derive gate DISTILL-10X from the closed dx2-rs lanes and write gate.json (exit 0 "
                                "PASS, 5 FAIL, 2 VOID)")
    sub.add_parser("report", help="check the report lanes and write report.json (exit 0, 2 VOID, 6 STOP)")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:
        return int(exit_.code or 0)
    if _REVISION.match(args.g_run) is None:
        print(f"error: --g-run must be a 40-hex revision, got {args.g_run!r}", file=sys.stderr)
        return EXIT_VOID
    if not os.path.isabs(args.state_dir) or not (Path(args.state_dir) / cb.LEDGER_NAME).is_file():
        print(f"error: --state-dir must be an absolute directory holding {cb.LEDGER_NAME}, got {args.state_dir!r}",
              file=sys.stderr)
        return EXIT_VOID
    state_dir = Path(args.state_dir)
    code = EXIT_OK
    try:
        if os.environ.get(ei.RUNNER_OUTPUT_ENV):
            raise _void(f"the controller never runs inside a runner ({ei.RUNNER_OUTPUT_ENV} is set)")
        if nr.state_directory().resolve() != state_dir.resolve():
            raise _void(f"--state-dir {state_dir} is not the supervisor's host state {nr.state_directory()}")
        root = rss.ledger_root(state_dir)
        pl.check_gated(root, args.g_run)
        with rss.bind_root(root):
            plan = pl.make_plan(state_dir, root, args.g_run)
            facts = pl.Facts(plan)
            if args.command == "spec":
                out = cmd_spec(facts, args.lane)
            elif args.command == "sources":
                out = cmd_sources(facts, args.lane)
            elif args.command == "headroom":
                out, code = cmd_headroom(facts, args.manifest, smoke=args.smoke)
            elif args.command == "collection":
                out = collection_contract(facts, args.manifest, smoke=args.smoke)
            elif args.command == "labels":
                if args.lane == LAB and lab_resumed(facts):  # fix 2: the logical dx2-lab is the bulk union
                    read, jobs, dropped = resumed_bulk_labels(facts)
                    out = {"lane": args.lane, "resumed": True, "lanes": list(read), "jobs": jobs,
                           "totals": label_totals(jobs)}
                    if dropped is not None:
                        out["dropped_shards"] = list(DROPPED_SHARDS)
                else:
                    jobs = labels_contract(facts, args.lane)
                    out = {"lane": args.lane, "jobs": jobs, "totals": label_totals(jobs)}
            elif args.command == "projection":
                out, code = cmd_projection(facts)
            elif args.command == "dataset":
                out = cmd_dataset(facts, smoke=args.smoke)
            elif args.command == "admit":
                out = cmd_admit(facts)
            elif args.command == "student":
                out = student_contract(facts)
            elif args.command == "smoke":
                out = cmd_smoke(facts)
            elif args.command == "gate":
                out, code = cmd_gate(facts)
            elif args.command == "report":
                out = cmd_report(facts)
            else:
                try:
                    out = panel_contract(facts, args.manifest, smoke=args.smoke)
                except Stop as stop:  # the panel verb gives a panel SHA or VOID: an unsettled lane is no panel
                    raise _void(str(stop)) from None
    except Stop as stop:
        print(f"STOP: {stop}", file=sys.stderr)
        return EXIT_STOP
    except (rss.StepsError, cb.BudgetRefused, ValueError, OSError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_VOID
    print(json.dumps(out, indent=1, sort_keys=True, default=str))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
