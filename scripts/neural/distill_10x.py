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

Exits: 0 OK, 2 VOID or an input error, 6 STOP (``pg_long``'s codes). Importing this module has no side effects.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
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
from scripts.neural import run_search_steps as rss  # noqa: E402
from spire_learn.neural import epoch_import as ei  # noqa: E402
from spire_learn.neural import rollout_batch as rb  # noqa: E402
from spire_learn.neural import run_cases  # noqa: E402

EXIT_OK, EXIT_VOID, EXIT_STOP = pl.EXIT_OK, pl.EXIT_ERROR, pl.EXIT_STOP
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
    """Equal with the same types (so ``0`` is not ``False`` and ``1`` not ``True`` or ``1.0``), tuples item by item."""
    if isinstance(wanted, tuple):
        return isinstance(found, tuple) and len(found) == len(wanted) and all(map(_exact, found, wanted))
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


def _strict(text: str, what: str):
    try:
        return json.loads(text, object_pairs_hook=run_cases._unique_object, parse_constant=run_cases._reject_constant)
    except ValueError as error:
        raise _void(f"{what} is not strict JSON ({error})") from None


# -- the panel -------------------------------------------------------------------------------------------------------

def _quotas(smoke: bool) -> Counter:
    quotas = run_cases.RS129_SMOKE_QUOTAS if smoke else run_cases.RS129_QUOTAS
    return Counter({(act, kind, encounter): count for kind, act, encounter, count in quotas if count})


def panel_contract(facts, manifest: Path, *, smoke: bool) -> dict:
    """The RS-129 (or smoke) manifest against its closed recording lane (spec §5); returns the panel SHA and
    counts. Any breach is VOID."""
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
    position, previous, runs, strata = 0, None, set(), Counter()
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
            previous, position = order, position + 1
    if strata != _quotas(smoke):
        raise _void(f"{manifest}: its strata {dict(strata)} are not {panel}'s quotas {dict(_quotas(smoke))}")
    return {"panel": panel, "manifest": str(manifest), "panel_sha256": panel_sha, "cases": position,
            "lane": lane, "jobs": [job["job"] for job in jobs]}


# -- prerequisites, the budget and the spec --------------------------------------------------------------------------

def collection_handoff(plan: rss.Plan, facts) -> None:
    """``spec dx-col``'s prerequisite: H's PASS document, re-derived from the panel and jobs it cites. The headroom
    reader is DISTILL-10X Task 5; until it lands, ``dx-col`` is never specified."""
    raise Stop("spec dx-col needs headroom rule H's PASS document, re-derived by the headroom reader (not here yet)")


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
        collection_handoff(plan, facts)
    return None


def project_commitment(lanes: dict) -> float:
    """The project's commitment in core-h: every ledger lane named ``dx-*``, as ``pg_long.commitment_core_h``
    counts it (an open lane its reservation or more, a closed one its reconciled spend)."""
    return float(sum(pl.commitment_core_h(lane) for name, lane in lanes.items() if name.startswith("dx-")))


def write_spec(path: Path, spec: dict) -> None:
    """The lane spec, by exclusive create (never over an existing file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(spec_text(spec))
    try:
        os.link(temporary, path)
    except FileExistsError:
        raise _void(f"{path} exists: a spec is never written twice") from None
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
        out["panel"] = checked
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
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
