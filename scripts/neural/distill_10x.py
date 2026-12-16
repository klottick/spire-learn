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
distill_10x.py ... labels dx2-smoke-lab|dx2-lab1|dx2-lab  # a closed label lane's chunks
distill_10x.py ... projection                             # P from dx2-lab1: GO, STOP or ABANDON (projection.json)
distill_10x.py ... dataset [--smoke]                      # the dataset manifest and its document
distill_10x.py ... admit                                  # the only writer of a production student entry
distill_10x.py ... student                                # the admitted S1b: its seq and path
```

- **An M2 spec** needs every earlier M2 lane settled at ``G_2``, ``dx-rss`` and ``dx-col`` settled and H's PASS
  re-derived at ``G_1``, its own prerequisite (``M2_PREREQUISITES``) and Sol's serial booking forecast: ``need_k =
  max(C + R_k, C + E_k + max_j(sum E_i (k < i < j) + R_j))`` within ``PROJECT_CAP_M2`` and, separately, the ledger
  (``ledger_committed + need_k - C`` within its cap), the ledger also admitting R_k. ``dx2-lab`` books exactly the
  approved term ``ceil_core_h(1.5 x c1 x F_rest / 3600)``; a last-launch floor above it is a STOP for a user ruling.
- **The collection** (I5): the manifest read once (its SHA-256 is the collection SHA), ``elite-boss-v1`` of cycle 2
  round 34 (the smoke: 3, 35) with the identity pins, its sources exactly the recording lane's jobs by recorded
  digest, and every shard exactly ``run_cases.plan_train_shards`` recomputed from the jobs' recorded fight starts and
  record sizes; counts other than ``PLANNED`` are a STOP.
- **Labels, dataset and admission**: each label chunk verified (``distill_label_entry.verify_chunk``) against the
  pinned expectation; the dataset manifest built over exactly the collection's shards, each chunk manifest the digest
  its job record holds; ``admit`` appends S1b only after its train job, ``dx2-gated``, the dataset re-derived, the
  train argv and summary and ``native_registry.student_evidence`` all check. Documents and dataset manifests are
  written by exclusive create; ``smoke`` (``m2-smoke.json``), ``gate`` and ``report`` are Task 7's.

Exits: 0 OK (PASS or SMOKE for ``headroom``, GO for ``projection``), 5 FAIL, 2 VOID or an input error, 6 STOP
(ABANDON included; ``pg_long``'s codes). Importing this module has no side effects.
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
    lane's from ``build_m2_lane``."""
    if lane in M2_ORDER:
        return build_m2_lane(plan, facts, lane, lanes)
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
    path = spec_path(plan, lane)
    try:
        stored = path.read_text()
    except FileNotFoundError:
        raise Stop(f"lane {lane} has no stored spec {path}") from None
    if stored != spec_text(spec):
        raise Stop(f"lane {lane}'s stored spec {path} is not the spec regenerated now")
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
    header = {key: ledger["header"][key] for key in ("profile", "root", "authority")}
    admitted = ledger["lanes"][lane]
    if lane in ledger["late_limits"]:  # set after admission: the jobs before it ran without them
        raise Stop(f"lane {lane}'s C11 limits were set after its admission (set_lane_limits), not admitted with it")
    for key in ("stop_censored_at", "abandon_cpu_s_per_run"):  # the C11 limits the supervisor enforced
        if admitted.get(key) != spec.get(key) or type(admitted.get(key)) is bool:
            raise Stop(f"lane {lane} was admitted with {key} {admitted.get(key)!r}, not its spec's {spec.get(key)!r}")
    halt = _halted_lane(ledger["halts"], lane)
    if halt is not None:
        raise Stop(f"lane {lane} HALTed the ledger ({halt}): it is not settled")
    for jid, job in scheduled.items():
        rec = found[jid]
        try:
            nr.require_rendering(rec)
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
        trip = (rec["end"].get("c11") or {}).get("trip")
        if trip is not None:
            raise Stop(f"lane {lane}: job {jid}'s end records a C11 trip ({trip}): the lane stopped")
    return spec, found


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
    spec, records = _settled(facts, lane)
    g_run = facts.plan.g_run
    round_index, first, size, chunks = RECORDING[lane]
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


def _arm_summary(summary, jid: str, player: str, kinds: str, panel: dict, cases: dict, g_run: str) -> dict:
    """One arm job's checked ``eval/summary.json``: its rows by case id, exactly the panel's cases of ``kinds``."""
    if not isinstance(summary, dict) or not isinstance(summary.get("provenance"), dict):
        raise _void(f"job {jid}: its eval summary is not a summary object")
    provenance = summary["provenance"]
    student = provenance.get("student") if isinstance(provenance.get("student"), dict) else {}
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
              "player": "student" if player == "s1" else "teacher"}
    if player == "s1":
        found.update(checkpoint=summary.get("checkpoint_sha256"), s1_summary=student.get("training_summary_sha256"))
        wanted.update(checkpoint=S1CK, s1_summary=S1_SUMMARY)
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


def arm_contract(facts, lane: str, panel: dict, cases: dict) -> dict:
    """A settled H arm lane (spec §5): each job's record checks and its ``eval/summary.json`` read once against its
    recorded digest and checked (``_arm_summary``). Returns ``{player: {"lane", "jobs": {job ID: record SHA},
    "rows": {case id: row}}}``. Raises a STOP for an unsettled lane, VOID for any other breach."""
    spec, records = _settled(facts, lane)
    out = {}
    for job, (label, player, kinds, _, _) in zip(spec["jobs"], ARMS[lane], strict=True):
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
        rows = _arm_summary(summary, jid, player, kinds, panel, cases, facts.plan.g_run)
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
    if lane in M2_ORDER:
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
        return {"lane": lane, "jobs": [{key: job[key] for key in ("job", "arm", "runs", "summary_sha256")}
                                       for job in report_jobs(facts, lane)]}
    if lane in M1_RECORDING:
        facts = m1_facts(facts.plan)
    jobs = recording_contract(facts, lane)
    out = {"lane": lane, "runs": [job["runs"] for job in jobs],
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
            "dx2-rs-10x", "dx2-lab1", "dx2-lab", "dx2-train", "dx2-rs-s1b", "dx2-rep-s1", "dx2-rep-s1b",
            "dx2-rep-10x")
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
                    reservation: float) -> dict:
    """The forecast for booking ``lane`` at ``reservation`` (pure): the need, the lane that peaks it, the ledger's
    need (``ledger_committed + need - C``) and both caps' separate checks."""
    estimates = lane_estimates(c)
    later = M2_ORDER[M2_ORDER.index(lane) + 1:]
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


def forecast(facts, lane: str, *, reservation: float | None = None, c1: float | None = None) -> dict:
    """``forecast_values`` now: C is the project commitment (every ``dx-*`` and ``dx2-*`` lane; a settled lane counts
    its reconciled charge there and is never a later lane), the ledger as it stands, and c the measured c1 once
    ``dx2-lab1`` is behind the lane (else ``LABEL_CPU_S_ESTIMATE``)."""
    if c1 is None:
        c1 = c1_of(facts)["c1"] if M2_ORDER.index(lane) > M2_ORDER.index("dx2-lab1") else LABEL_CPU_S_ESTIMATE
    if reservation is None:
        reservation = lane_estimates(c1)[lane][1]
    ledger = ledger_view(facts.plan)
    return forecast_values(lane, commitment=project_commitment(facts.lanes()),
                           ledger_committed=ledger["committed_cpu_s"] / cb.CORE_H_CPU_S,
                           ledger_cap=ledger["cap_core_h"], c=c1, reservation=reservation)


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
    """The admitted S1b's raw path (the one production ``student`` entry citing ``TRAIN_JOB``), for its lanes' specs;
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
    evidence. Returns each job's shard, chunk directory, recorded chunk-manifest digest and counts."""
    if lane not in (*LABEL_LANES[False], *LABEL_LANES[True]):
        raise _void(f"{lane} is not a label lane ({', '.join((*LABEL_LANES[True], *LABEL_LANES[False]))})")
    smoke = lane in LABEL_LANES[True]
    spec, records = _settled(facts, lane)
    pin = collection_pin(facts.plan, smoke=smoke)
    out = []
    for job in spec["jobs"]:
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
    charge = facts.lanes()["dx2-lab1"]["reconciled_cpu_s"]
    fights = job["counts"]["fights"]
    end = rec["end"]
    if type(fights) is not int or fights <= 0 or end.get("charge_start_t") is None or end.get("charge_end_t") is None:
        raise _void(f"lane dx2-lab1: job {job['job']} has no attempted fights or no charged wall")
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


def derive_dataset(facts, *, smoke: bool = False) -> tuple[dict, bytes]:
    """The dataset document and manifest bytes, derived read-only: the collection re-run, the label lanes settled and
    passing ``labels``, their shards covering the manifest exactly once (the smoke: its two named shards), and
    ``build_dataset_manifest`` over the job outputs (paths relative to the manifest's directory), each chunk-manifest
    SHA-256 the job record's digest of ``label/chunk-manifest.json``."""
    plan = facts.plan
    collection = collection_contract(facts, collection_manifest(plan, smoke=smoke), smoke=smoke)
    jobs = [job for lane in LABEL_LANES[smoke] for job in labels_contract(facts, lane)]
    pin = {"manifest": collection_manifest(plan, smoke=smoke), "sha256": collection["sha256"],
           "shards": [(shard["index"], shard["split"], shard["entries"]) for shard in collection["shards"]]}
    wanted = smoke_label_shards(pin) if smoke else [shard["index"] for shard in collection["shards"]]
    for job in jobs:  # each verified chunk was labelled from the collection checked here, not one read elsewhere
        if job["run_cases_sha256"] != collection["sha256"]:
            raise _void(f"job {job['job']}'s chunk was labelled from collection {job['run_cases_sha256']}, not the "
                        f"collection {collection['sha256']} checked now")
    found = [job["shard"] for job in jobs]
    if sorted(found) != sorted(wanted) or len(set(found)) != len(found):
        raise _void(f"the label lanes {', '.join(LABEL_LANES[smoke])} label shards {sorted(found)}, not the "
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


def smoke_handoff(facts) -> dict:
    """``spec dx2-rs-s1``'s prerequisite: the M2 smoke's SMOKE document re-derived (``dx smoke``, DISTILL-10X M2
    Task 7)."""
    raise Stop("spec dx2-rs-s1 needs the M2 smoke's SMOKE document (dx smoke): DISTILL-10X M2 Task 7 adds it")


def gate_handoff(facts) -> dict:
    """The report lanes' prerequisite: gate DISTILL-10X's document re-derived, verdict PASS or FAIL (``dx gate``,
    DISTILL-10X M2 Task 7)."""
    raise Stop("the report lanes need gate DISTILL-10X's document (dx gate): DISTILL-10X M2 Task 7 adds it")


# -- admission and the student ---------------------------------------------------------------------------------------

def _student_entry(facts) -> dict:
    """The one production ``student`` entry citing ``TRAIN_JOB``: none is a STOP, more than one VOID."""
    try:
        entries = ei.registry_entries(EPOCH)
    except ei.NativeTrustError as error:
        raise _void(str(error)) from None
    found = [entry for entry in entries if entry.get("kind") == "student" and entry.get("scope") == "production"
             and entry.get("job") == TRAIN_JOB]
    if not found:
        raise Stop(f"no production student entry cites {TRAIN_JOB}: run dx admit first")
    if len(found) > 1:
        raise _void(f"{len(found)} production student entries cite {TRAIN_JOB}, not exactly one")
    return found[0]


def _once(args: list[str], flag: str, jid: str) -> str:
    values = [args[i + 1] for i, arg in enumerate(args[:-1]) if arg == flag]
    if len(values) != 1 or args[-1] == flag:
        raise _void(f"job {jid}: its argv names {flag} {len(values)} times, not once")
    return values[0]


def admission_evidence(facts) -> dict:
    """``admit``'s checks, before any registry write: ``dx2-train`` settled (exactly ``TRAIN_JOB``, the rendering of
    its regenerated spec, successful at the clean ``--g-run``, from the ledger's header), ``dx2-gated`` settled at
    that revision, the dataset document re-derived with its file's current bytes, the train argv naming that file,
    the pinned config and ``$S1``, the summary attesting the consumed bytes (the dataset manifest, and in its
    ``dataset`` receipt that manifest and exactly the re-derived, job-attested chunk manifests by path; the config
    file and canonical config; S1 as the warm start), and ``native_registry.student_evidence``. Returns the entry
    fields."""
    plan = facts.plan
    spec, records = _settled(facts, "dx2-train")
    if set(records) != {TRAIN_JOB}:
        raise Stop(f"lane dx2-train holds {sorted(records)}, not exactly {TRAIN_JOB}")
    _settled(facts, "dx2-gated")
    dataset, chunks = _dataset_evidence(facts)
    rec = records[TRAIN_JOB]
    config = plan.root / S1B_CONFIG
    wanted = {"--dataset": str(dataset_path(plan, smoke=False)), "--config": str(config),
              "--init-student": str(plan.s1)}
    for flag, value in wanted.items():
        if _once(rec["entry_args"], flag, TRAIN_JOB) != value:
            raise _void(f"job {TRAIN_JOB}: its {flag} is not {value}")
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
        _, summary = nr.read_output_summary(designated, nr._output_digests(rec), TRAIN_JOB)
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
            raise _void(f"job {TRAIN_JOB}: its summary attests {name} {found[name]!r}, not {value!r}")
    try:
        fields = nr.student_evidence(job=TRAIN_JOB, g_run=plan.g_run, config_sha=S1B_CONFIG_SHA256,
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
    return {"seq": seq, "job": TRAIN_JOB, "path": str(facts.plan.root / evidence["fields"]["path"]),
            "dataset_sha256": evidence["dataset_sha256"], "config_sha256": evidence["config_sha256"]}


def student_contract(facts) -> dict:
    """The admitted S1b, for every S1b lane, ``gate`` and ``report``: exactly one production ``student`` entry citing
    ``TRAIN_JOB``, ``admit``'s evidence checks rerun (not its absence check), the entry's fields exactly what
    ``student_evidence`` derives, ``native_registry.recheck_entry`` and the student re-read through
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
    return {"seq": entry["seq"], "path": path, "job": TRAIN_JOB, "digests": entry["digests"],
            "dataset_sha256": evidence["dataset_sha256"]}


# -- report lanes (Task 7 checks each chunk) -------------------------------------------------------------------------

def report_jobs(facts, lane: str) -> list[dict]:
    """A settled report lane's chunks in schedule order: each output unchanged since its job ended, the runs tiling
    the lane's schedule exactly once. ``report_chunk_contract`` (Task 7) checks each chunk itself."""
    spec, records = _settled(facts, lane)
    arms = {label: arm for label, arm, _, _ in SMOKE_REPORT} if lane == "dx2-smoke-rep" else None
    jobs = []
    for job in spec["jobs"]:
        jid = cb.job_id(lane, job["label"])
        rec = records[jid]
        try:
            nr.require_designated_output(rec)
            nr.require_current_digests(rec)
        except nr.AdmissionRefused as error:
            raise _void(f"lane {lane}: {error}") from None
        summary = rec["end"]["digests"].get(f"{_output_relative(rec)}/{ei.SUMMARY}")
        if summary is None:
            raise _void(f"lane {lane}: job {jid}'s record digests no {ei.SUMMARY}")
        jobs.append({"job": jid, "arm": arms[job["label"]] if arms else REPORT_LANES[lane][0],
                     "runs": list(rb.parse_span(_flag(job["args"], "--runs"), f"job {jid} --runs")),
                     "summary_sha256": summary, "record": rec})
    wanted = ([[first, REPORT_CHUNK] for _, _, first, _ in SMOKE_REPORT] if arms
              else [[i * REPORT_CHUNK, REPORT_CHUNK] for i in range(REPORT_RUNS // REPORT_CHUNK)])
    if sorted(job["runs"] for job in jobs) != wanted:
        raise _void(f"lane {lane}: its runs do not tile its schedule exactly once")
    return jobs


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
    then is the spec written (exclusive create) and its three commands printed."""
    plan = facts.plan
    lanes = facts.lanes()
    for earlier in M2_ORDER[:M2_ORDER.index(lane)]:
        _settled(facts, earlier, lanes)
    m1 = m1_evidence(plan)
    if lane in lanes:
        raise Stop(f"lane {lane} was already admitted ({lanes[lane]['status']}); lane names are never reused")
    path = spec_path(plan, lane)
    if os.path.lexists(path):
        raise _void(f"{path} exists: a spec is never written twice")
    checked = m2_prerequisite(plan, facts, lane)
    spec, reservation, built = build_lane(plan, facts, lane, lanes)
    if lane in ("dx2-smoke-lab", "dx2-lab1", "dx2-lab"):  # the jobs pin the one collection every read saw
        seen = {"its prerequisite checked": checked["sha256"]} if lane != "dx2-lab" else {
            "its prerequisite checked": checked["checked_collection_sha256"],
            "dx2-lab1's chunk was labelled from (the GO projection's)": checked["collection_sha256"],
            "dx2-lab1's chunk was labelled from (read by the lane builder)": built["lab1"]["collection_sha256"]}
        for what, value in seen.items():
            if built["collection_sha256"] != value:
                raise _void(f"lane {lane}'s label jobs would pin collection {built['collection_sha256']}, not the "
                            f"collection {value} {what}: the manifest changed in between")
    fc = forecast(facts, lane, reservation=reservation)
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
    if lane == "dx2-lab" and not built["label_rule"]["floor_fits"]:
        rule = built["label_rule"]
        raise Stop(f"last-launch floor above the approved reservation: {rule['last_launch_floor_core_h']:.6f} core-h "
                   f"against {rule['reservation_core_h']:.6f} at c1 {rule['c1_cpu_s_per_fight']:g} and timeout "
                   f"{rule['timeout_s']} s, for a user ruling (the controller never books above the approved term)")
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
    return out


# -- the command line ------------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="distill_10x.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--state-dir", required=True, help="the supervisor's host state (absolute, holds budget.json)")
    parser.add_argument("--g-run", required=True, help="the 40-hex revision the gated checkout is clean at (G_1 for "
                                                        "M1, G_2 for M2)")
    sub = parser.add_subparsers(dest="command", required=True)
    spec = sub.add_parser("spec", help="write a lane's spec and print its three commands")
    spec.add_argument("lane", choices=(*LANE_ORDER, *M2_ORDER))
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
    labels.add_argument("lane", choices=(*LABEL_LANES[True], *LABEL_LANES[False]))
    sub.add_parser("projection", help="project the labels from dx2-lab1 and write projection.json (exit 0 GO, "
                                      "6 STOP or ABANDON)")
    dataset = sub.add_parser("dataset", help="write the dataset manifest and its document")
    dataset.add_argument("--smoke", action="store_true", help="the smoke dataset, from dx2-smoke-lab")
    sub.add_parser("admit", help="admit S1b from dx2-train (the only writer of a production student entry)")
    sub.add_parser("student", help="check the admitted S1b and print its seq and path")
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
