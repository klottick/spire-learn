#!/usr/bin/env python3.12
"""The native qualification (RUN-SEARCH M1 spec §1, "Lifting the hold"): host orchestration at ``G_Q``.

``run_search_qual.py --g-q SHA [--attempt N]``, run on the host from the gated checkout ``$G`` (at ``G_Q``, clean)
once the controller has admitted lane ``native-qual`` (4 core-h). It proves, end to end and with tiny jobs, the chain
every gym-1.2.9 PG update will follow, as four booked jobs of the real supervisor (``cpu_budget.Supervisor``, the only
launch path) with real host admissions between them, all of scope ``qualification``:

1. ``rollout`` (``qual-rollout``): a sampled ``stage2-train`` rollout of 8 runs from ``PSHA``, round 62, S1 combat;
2. ``admit-batch`` (``native_registry.admit_batch``);
3. ``pg`` (``qual-pg``): the update through ``run_search_qual_entry.py`` on that batch, with ``run-search-qual.toml``;
4. ``play-pre`` (``qual-play``): a ``--panel smoke`` play of the new policy before admission, declared to the
   supervisor as an expected failure (exit 1 with the guard's no-admission diagnostic, ``NO_ADMISSION``), so the lane
   does not HALT on it;
5. ``admit-policy`` (``native_registry.admit_policy``);
6. ``play-post`` (``qual-play``): the same play after admission, which must succeed and record the admitted policy's
   summary SHA-256 as its ``provenance.stage2.policy_summary_sha256``.

Each step's outcome is checked, and every job's record must show the learner at ``G_Q`` and clean at registration,
start and finish (the declared refusal included). A failure at any step, including any ordinary evidence, I/O or
refusal error once the first step has started, is a STOP (exit 1, the report written) and nothing after it runs. The
report is
written once, exclusively, to ``$A/run-search-qual/report.json`` (``report-a<N>.json`` for ``--attempt N > 1``,
whose job IDs are ``native-qual.<label>.a<N>``). Exit 0 on PASS, 1 on STOP, 2 when a precondition fails before any
job (``--g-q`` is not the checkout's clean head, the ledger's root is not this checkout, or the report exists).

The supervisor state is the trust root of the admissions (``native_registry.state_directory()``); nothing here takes
another. ``_TEST_IO`` is the unit tests' private override of the supervisor's host I/O (with
``native_registry._TEST_STATE_DIR`` and ``epoch_import._TEST_ROOT``).
"""

from __future__ import annotations

import argparse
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
from scripts.neural.run_search_qual_entry import QUAL_CONFIG, QUAL_OUTPUT_ROOT  # noqa: E402
from spire_learn.neural import epoch_import as ei  # noqa: E402

LANE = "native-qual"
SCOPE = "qualification"
QUAL_ROUND = 62
QUAL_RUNS = 8
PLAY_RUNS = 8
ROLLOUT_SEED = 2026120201
PLAY_SEED = 2026120101
# Job sizes (spec §8 "Job timeouts"): the qualification rollout, the qualification update and a smoke-play chunk.
ROLLOUT_CPUS, ROLLOUT_TIMEOUT = 8, 600
PG_CPUS, PG_TIMEOUT = 8, 1200
PLAY_CPUS, PLAY_TIMEOUT = 8, 120
PARALLEL = 8
# The guard's refusal of a policy that is neither the pinned import nor admitted (epoch_import._admitted_policy).
NO_ADMISSION = "not a pinned Ruling-1 import and not admitted"
REPORT_SCHEMA = "spire-learn-run-search-qualification-v1"
_REVISION = re.compile(r"[0-9a-f]{40}\Z")

# Test-only: the supervisor's host I/O (the fake runner and Docker). Production uses ``cpu_budget.HostIO()``.
_TEST_IO: cb.HostIO | None = None


class QualificationStop(Exception):
    """A step of the qualification failed: a STOP before Task 10."""

    def __init__(self, step: str, reason: str):
        super().__init__(f"{step}: {reason}")
        self.step, self.reason = step, reason


def report_path(attempt: int) -> Path:
    """The report's repository-relative path."""
    return QUAL_OUTPUT_ROOT / ("report.json" if attempt == 1 else f"report-a{attempt}.json")


def _imports(root: Path) -> tuple[Path, Path, str]:
    """The S1 student, the stage-2 import and ``PSHA``, at their canonical places under ``root``."""
    base = Path(root) / ei.IMPORT_ROOT / nr.registry_epoch()
    return base / "s1", base / "stage2-policy", ei.PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]


def rollout_spec(root: Path, *, attempt: int = 1) -> cb.JobSpec:
    s1, stage2, psha = _imports(root)
    return cb.JobSpec(
        lane=LANE, label="rollout", kind="qual-rollout", scope=SCOPE, cpus=ROLLOUT_CPUS, timeout=ROLLOUT_TIMEOUT,
        entry="full_run_entry.py", attempt=attempt, expect={"parent_sha256": psha, "round": QUAL_ROUND},
        args=["--panel", "stage2-train", "--round", str(QUAL_ROUND), "--runs", f"0:{QUAL_RUNS}",
              "--seed", str(ROLLOUT_SEED), "--combat-player", f"student:{s1}",
              "--noncombat-player", f"stage2:{stage2},sha={psha},sample=on", "--parallel", str(PARALLEL),
              "--output", f"{cb.JOB_DIR_TOKEN}/run"])


def pg_spec(root: Path, *, batch_seq: int, config_sha: str, attempt: int = 1) -> cb.JobSpec:
    _, stage2, psha = _imports(root)
    return cb.JobSpec(
        lane=LANE, label="pg", kind="qual-pg", scope=SCOPE, cpus=PG_CPUS, timeout=PG_TIMEOUT,
        entry="run_search_qual_entry.py", attempt=attempt,
        expect={"parent_sha256": psha, "batch_seq": batch_seq, "config_sha256": config_sha, "round": QUAL_ROUND,
                "search_identity": "none"},
        args=["--parent", str(stage2), "--reference", str(stage2), "--batch-seq", str(batch_seq),
              "--batch-scope", SCOPE, "--search-identity", "none", "--config", str(Path(root) / QUAL_CONFIG),
              "--round", str(QUAL_ROUND), "--combat-checkpoint", ei.PINNED_IMPORTS["s1"]["target_checkpoint_sha256"],
              "--output", f"{cb.JOB_DIR_TOKEN}/policy"])


def play_spec(root: Path, label: str, *, policy_dir: Path, policy_sha: str, refused: bool,
              attempt: int = 1) -> cb.JobSpec:
    s1, _, _ = _imports(root)
    return cb.JobSpec(
        lane=LANE, label=label, kind="qual-play", scope=SCOPE, cpus=PLAY_CPUS, timeout=PLAY_TIMEOUT,
        entry="full_run_entry.py", attempt=attempt,
        expected_failure={"exit_code": 1, "diagnostic": NO_ADMISSION} if refused else None,
        args=["--panel", "smoke", "--runs", f"0:{PLAY_RUNS}", "--seed", str(PLAY_SEED),
              "--combat-player", f"student:{s1}", "--noncombat-player", f"stage2:{policy_dir},sha={policy_sha}",
              "--policy-scope", SCOPE, "--parallel", str(PARALLEL), "--output", f"{cb.JOB_DIR_TOKEN}/run"])


def job_specs(root: Path, *, batch_seq: int, config_sha: str, policy_dir: Path, policy_sha: str,
              attempt: int = 1) -> list[cb.JobSpec]:
    """The four jobs, in order (the rehearsal renders and parses them; ``run_qualification`` builds each when its
    inputs exist)."""
    return [rollout_spec(root, attempt=attempt),
            pg_spec(root, batch_seq=batch_seq, config_sha=config_sha, attempt=attempt),
            play_spec(root, "play-pre", policy_dir=policy_dir, policy_sha=policy_sha, refused=True, attempt=attempt),
            play_spec(root, "play-post", policy_dir=policy_dir, policy_sha=policy_sha, refused=False,
                      attempt=attempt)]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Run:
    """One qualification attempt: the supervisor, the steps so far and the report."""

    def __init__(self, g_q: str, attempt: int, supervisor: cb.Supervisor, root: Path):
        self.g_q, self.attempt, self.supervisor, self.root = g_q, attempt, supervisor, root
        self.steps: list[dict] = []
        self.current: str | None = None  # the step under way: an ordinary error inside it is that step's STOP

    def job(self, spec: cb.JobSpec, expected: str) -> dict:
        """Run one booked job; its outcome must be ``expected``, the lane result clean, and its record's learner
        ``G_Q`` and clean at registration, start and finish (``_require_revision``)."""
        self.current = spec.label
        result = self.supervisor.run_lane(LANE, [spec])
        entries = result.get("jobs") or [{}]
        outcome = entries[0].get("outcome")
        step = {"step": spec.label, "job_id": cb.job_id(LANE, spec.label, spec.attempt), "outcome": outcome,
                "exit": result.get("exit")}
        self.steps.append(step)
        if outcome != expected or result.get("exit") != cb.EXIT_OK:
            raise QualificationStop(spec.label, f"outcome {outcome}, lane exit {result.get('exit')}, not {expected} "
                                                f"(stop: {result.get('stop')})")
        record, _ = nr.load_job(step["job_id"])
        _require_revision(record, self.g_q, spec.label)
        return record

    def admit(self, step: str, call) -> dict:
        self.current = step
        try:
            entry = call()
        except nr.AdmissionRefused as error:
            self.steps.append({"step": step, "refused": str(error)})
            raise QualificationStop(step, str(error)) from None
        self.steps.append({"step": step, "seq": entry["seq"]})
        return entry


def _require_revision(record: dict, g_q: str, step: str) -> None:
    """Every qualification job, the declared refusal included, ran at ``G_Q``: its learner is ``G_Q`` and clean at
    registration, at start, at finish and in the end record (the supervisor's own check is only relative to each job's
    registration revision, so a clean checkout change between jobs would otherwise mix evidence of two revisions)."""
    end = record.get("end") if isinstance(record.get("end"), dict) else {}
    for label, state in (("registration", record.get("revision")), ("start", end.get("learner_start")),
                         ("finish", end.get("learner_end")), ("end", end.get("revision"))):
        if not isinstance(state, dict) or state.get("head") != g_q or state.get("dirty") != []:
            raise QualificationStop(step, f"job {record.get('job_id')}: its learner at {label} is {state!r}, not "
                                          f"clean at G_Q {g_q}")


def _attested_play(record: dict, policy_sha: str) -> None:
    """The post-admission play's chunk summary (read once, with the digest the supervisor recorded) records the
    admitted policy."""
    output = Path(record["entry_output"])
    relative = f"{output.relative_to(Path(record['job_dir'])).as_posix()}/{ei.SUMMARY}"
    digest = record["end"]["digests"].get(relative)
    if digest is None:
        raise QualificationStop("play-post", f"its record digests no {relative}")
    try:
        fd, _ = ei._open_policy_directory(output, f"job {record['job_id']} output")
        try:
            data = ei._read_leaf(fd, ei.SUMMARY, f"job {record['job_id']} output")
        finally:
            os.close(fd)
    except ei.NativeTrustError as error:
        raise QualificationStop("play-post", str(error)) from None
    if _sha256(data) != digest:
        raise QualificationStop("play-post", "its chunk summary is not the one the supervisor digested")
    try:
        summary = json.loads(data)
    except (ValueError, UnicodeDecodeError) as error:
        raise QualificationStop("play-post", f"its chunk summary is not JSON ({error})") from None
    provenance = summary.get("provenance") if isinstance(summary, dict) else None
    stage2 = provenance.get("stage2") if isinstance(provenance, dict) else None
    if not isinstance(stage2, dict):
        raise QualificationStop("play-post", "its chunk summary is not an object with a provenance.stage2 object")
    if stage2.get("policy_summary_sha256") != policy_sha:
        raise QualificationStop("play-post", f"its provenance records policy {stage2.get('policy_summary_sha256')!r}, "
                                             f"not the admitted {policy_sha}")


def run_qualification(g_q: str, *, attempt: int = 1) -> dict:
    """The six steps; returns the report (``status`` PASS or STOP). Preconditions raise ``ValueError``."""
    if not isinstance(g_q, str) or _REVISION.fullmatch(g_q) is None:
        raise ValueError("--g-q must be a 40-hex revision")
    if type(attempt) is not int or attempt < 1:
        raise ValueError("--attempt must be a positive integer")
    root = ei.repository_root()
    report = root / report_path(attempt)
    if report.exists() or report.is_symlink():
        raise ValueError(f"{report} exists; a qualification report is never overwritten (use --attempt)")
    io = _TEST_IO if _TEST_IO is not None else cb.HostIO()
    supervisor = cb.Supervisor(nr.state_directory(), io=io)
    header = supervisor.header()
    if Path(header["root"]).resolve() != root:
        raise ValueError(f"the ledger's root {header['root']} is not this checkout {root}")
    learner = io.git_state(str(root))
    if learner.get("head") != g_q or learner.get("dirty"):
        raise ValueError(f"--g-q {g_q} is not the checkout's clean head ({learner})")
    run = _Run(g_q, attempt, supervisor, root)
    outcome: dict = {"status": "PASS", "stop": None, "batch_seq": None, "policy": None}
    try:
        run.job(rollout_spec(root, attempt=attempt), "success")
        rollout = cb.job_id(LANE, "rollout", attempt)
        batch = run.admit("admit-batch", lambda: nr.admit_batch(
            scope=SCOPE, round_index=QUAL_ROUND, parent_sha=_imports(root)[2], scheduled=(0, QUAL_RUNS),
            search_identity=None, jobs=[rollout], replaces=[], g_run=g_q))
        outcome["batch_seq"] = batch["seq"]
        run.current = "pg"
        config_sha = _sha256((root / QUAL_CONFIG).read_bytes())
        pg_record = run.job(pg_spec(root, batch_seq=batch["seq"], config_sha=config_sha, attempt=attempt), "success")
        policy_dir = Path(pg_record["entry_output"])
        policy_sha = pg_record["end"]["digests"].get(f"{policy_dir.name}/{ei.SUMMARY}")
        if policy_sha is None:
            raise QualificationStop("pg", "its record digests no policy summary")
        run.job(play_spec(root, "play-pre", policy_dir=policy_dir, policy_sha=policy_sha, refused=True,
                          attempt=attempt), "expected_failure")
        entry = run.admit("admit-policy", lambda: nr.admit_policy(
            job=cb.job_id(LANE, "pg", attempt), batch_seq=batch["seq"], config_sha=config_sha, scope=SCOPE,
            g_run=g_q))
        outcome["policy"] = {"seq": entry["seq"], "path": entry["path"], "summary_sha256": policy_sha}
        post = run.job(play_spec(root, "play-post", policy_dir=policy_dir, policy_sha=policy_sha, refused=False,
                                 attempt=attempt), "success")
        _attested_play(post, policy_sha)
    except QualificationStop as stop:
        outcome.update(status="STOP", stop={"step": stop.step, "reason": stop.reason})
    except Exception as error:  # noqa: BLE001 -- once a step has started, any ordinary error is that step's STOP
        step = run.current or "rollout"
        reason = f"{type(error).__name__}: {error}"
        run.steps.append({"step": step, "error": reason})
        outcome.update(status="STOP", stop={"step": step, "reason": reason})
    document = {"schema": REPORT_SCHEMA, "g_q": g_q, "attempt": attempt, "lane": LANE, "scope": SCOPE,
                "round": QUAL_ROUND, **outcome, "steps": run.steps}
    _write_exclusive(report, document)
    return document


def _write_exclusive(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(document, indent=1, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--g-q", required=True, help="the qualification revision (the Task 7 merge)")
    parser.add_argument("--attempt", type=int, default=1, help="the job attempt number (default 1)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        document = run_qualification(args.g_q, attempt=args.attempt)
    except (ValueError, OSError, cb.BudgetRefused) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"status": document["status"], "stop": document["stop"],
                      "report": str(ei.repository_root() / report_path(args.attempt))}, sort_keys=True))
    return 0 if document["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
