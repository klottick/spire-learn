#!/usr/bin/env python3.12
"""DISTILL-10X M1 (decision 2026-12-14): the host controller for headroom rule H.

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

Exits: 0 OK (PASS or SMOKE for ``headroom``), 5 FAIL, 2 VOID or an input error, 6 STOP (``pg_long``'s codes).
Importing this module has no side effects.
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
from scripts.neural import native_registry as nr  # noqa: E402
from scripts.neural import pg_long as pl  # noqa: E402
from scripts.neural import recipe_eval_entry as rev  # noqa: E402
from scripts.neural import run_search_steps as rss  # noqa: E402
from spire_learn.neural import censor as fault_censors  # noqa: E402
from spire_learn.neural import epoch_import as ei  # noqa: E402
from spire_learn.neural import rollout_batch as rb  # noqa: E402
from spire_learn.neural import run_cases  # noqa: E402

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
RECORDING = {"dx-smoke-rec": (36, 65280, 32, 1), "dx-rss": (36, 0, 256, 16), "dx-col": (34, 0, 256, 64)}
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


def arm_job(plan: rss.Plan, label: str, player: str, kinds: str, cpus: int, timeout: int, manifest: Path) -> dict:
    """One ``recipe_eval_entry`` job on the panel manifest: S1 (``--student``) or the 10x teacher at its pinned
    teachers file and seed."""
    args = ["--manifest", str(manifest)]
    if player == "s1":
        args += ["--student", str(plan.s1)]
    else:
        args += ["--teacher", TEACHER, "--teachers", str(plan.root / rss.TEACHERS), "--allow-uncalibrated",
                 "--seed", str(TEACHER_SEED), "--parallel", rss.PARALLEL]
    args += ["--kinds", kinds, "--out", f"{cb.JOB_DIR_TOKEN}/eval"]
    return rss.job(label, "recipe-eval", cpus, timeout, "recipe_eval_entry.py", args)


def build_lane(plan: rss.Plan, facts, lane: str, lanes: dict) -> tuple[dict, float, dict | None]:
    """The lane's spec, its reservation and (a recording lane under the recording rule) its measured limits."""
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
    """The project's commitment in core-h: every ledger lane named ``dx-*``, as ``pg_long.commitment_core_h``
    counts it (an open lane its reservation or more, a closed one its reconciled spend)."""
    return float(sum(pl.commitment_core_h(lane) for name, lane in lanes.items() if name.startswith("dx-")))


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
    jobs = recording_contract(facts, lane)
    out = {"lane": lane, "runs": [job["runs"] for job in jobs],
           "jobs": [{key: job[key] for key in ("job", "runs", "summary_sha256", "fight_starts_sha256")}
                    for job in jobs]}
    if lane == RSS:  # dx-col's limits, measured from this closed lane
        _, _, size, chunks = RECORDING["dx-col"]
        out["dx_col_limits"] = pl.measure(facts, facts.lanes(), RSS, target_runs=size * chunks)
    return out


# -- the command line ------------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="distill_10x.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--state-dir", required=True, help="the supervisor's host state (absolute, holds budget.json)")
    parser.add_argument("--g-run", required=True, help="G_1: the 40-hex revision the gated checkout is clean at")
    sub = parser.add_subparsers(dest="command", required=True)
    spec = sub.add_parser("spec", help="write a lane's spec and print its three commands")
    spec.add_argument("lane", choices=LANE_ORDER)
    sources = sub.add_parser("sources", help="check a closed recording lane's evidence")
    sources.add_argument("lane", choices=tuple(RECORDING))
    panel = sub.add_parser("panel", help="check the RS-129 (or smoke) manifest against its recording lane")
    panel.add_argument("--manifest", type=Path, required=True)
    panel.add_argument("--smoke", action="store_true", help="RS-129-smoke, from dx-smoke-rec")
    headroom = sub.add_parser("headroom", help="derive headroom rule H from the closed arm lanes and write its "
                                               "document (exit 0 PASS or SMOKE, 5 FAIL, 2 VOID)")
    headroom.add_argument("--manifest", type=Path, required=True)
    headroom.add_argument("--smoke", action="store_true", help="RS-129-smoke, from dx-smoke-eval (verdict SMOKE)")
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
