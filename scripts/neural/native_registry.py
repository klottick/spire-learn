#!/usr/bin/env python3.12
"""The native admission registry (RUN-SEARCH M1, spec §1 "Native trust and admission"): the only writer.

In a ``REGISTRY_EPOCHS`` epoch (``gym-1.2.9``) a run policy loads only if it is the pinned import or an entry of this
registry (``epoch_import.read_verified_run_policy``). An entry is appended only here, on the host, under the registry
lock, from the host job record of a supervised container job that succeeded (``cpu_budget.py``'s
``state/jobs/<job_id>.json``, read through ``cpu_budget.validate_job_record``), with the job's output bytes verified
against the digests the supervisor recorded. Admissions name a job ID, never a directory.

**Where.** ``epoch_import.registry_path(epoch)``: ``<root>/artifacts/development/run-search-registry/<epoch>.jsonl``
with the lock ``<epoch>.lock`` beside it, derived from this checkout's own repository root. No command takes a registry
path (``epoch_import._TEST_ROOT`` is the unit tests' override of the root). The registry sits outside
``artifacts/development/neural-combat``, the only tree a runner mounts writable, so no container can write it.

**The chain.** JSON lines, one canonical object per line (``epoch_import.canonical_entry_line``: sorted keys, no
spaces). Every entry has ``seq`` (its 1-based line number), ``prev_sha256`` (the SHA-256 of the previous line's bytes,
without its newline; 64 zeros on line 1), ``kind`` (``batch``, ``run-policy``, ``boss-init``, ``arm`` or ``student``) and
``scope``
(``production``, ``smoke`` or ``qualification``). A write rereads and verifies the chain, appends one line and replaces
the file atomically (temporary file, fsync, ``os.replace``, directory fsync), so a reader sees a whole chain.

**The ``run-policy`` entry** (``admit-policy``; exactly these fields)::

    {seq, prev_sha256, kind: "run-policy", scope,
     job,                 # the admitted job's ID
     path,                # the policy directory, repository-relative POSIX (the job's designated output)
     digests,             # {file name relative to the policy directory: SHA-256}, the job record's end digests
     job_record_sha256,   # SHA-256 of the host job record file's bytes
     parent_sha256,       # the summary's parents.parent_summary_sha256: PSHA or an admitted entry's summary
     depth,               # 1 for a child of the pinned import; parent depth + 1 otherwise (at most 32)
     round,               # the summary's provenance.round
     reward,              # the summary's provenance.reward: a REWARD_VARIANTS key (Task 8; the variant lineage)
     inputs}              # {batch_seq, config_sha256, g_run}: what the admission was asked to bind

**The ``batch`` entry** (preflight ruling C3, option 1; Task 7's ``admit-batch`` appends it; exactly these fields)::

    {seq, prev_sha256, kind: "batch", scope,
     round,                     # the rollout round K (int)
     parent_sha256,             # the summary SHA-256 of the policy that played the batch
     rules_epoch,               # the validated rules epoch of every chunk
     combat_checkpoint_sha256,  # the validated S1 checkpoint SHA-256 of every chunk
     search_identity,           # null (no search) or the object of the six SEARCH_PROVENANCE values
     scheduled,                 # {first, count}: the schedule FIRST:COUNT
     replaced,                  # [{old, new}]: each replaced job ID and its spare's job ID
     index_set,                 # [[first, count], ...]: the expected index set as sorted, merged half-open spans
     jobs,                      # [job ID, ...], the admitted rollout jobs in index order
     digests,                   # {job ID: {path relative to the job directory: SHA-256}}, from each job record
     job_record_sha256s,        # {job ID: SHA-256 of its host job record file}
     win_counters}              # "reconciled": every run's public win counters reconciled at admission (Task 8)

**The ``arm`` entry** (Task 9, ``admit-arm``; exactly these fields, ``epoch_import.ARM_ENTRY_FIELDS``)::

    {seq, prev_sha256, kind: "arm", scope: "production",
     panel,                # selection-256 or final-512
     policy_sha256,        # the stage-2 policy every chunk played (each chunk's stage2.policy_summary_sha256)
     policy_round,         # that policy's training round (each chunk's stage2.policy_round)
     search_identity,      # null (no search) or the object of the six SEARCH_PROVENANCE values
     jobs,                 # [job ID, ...], the evaluation jobs in index order
     digests,              # {job ID: {path relative to the job directory: SHA-256}}, from each job record
     job_record_sha256s}   # {job ID: SHA-256 of its host job record file} (preflight ruling C4)

**The ``student`` entry** (DISTILL-10X M2; exactly these fields, ``epoch_import.STUDENT_ENTRY_FIELDS``)::

    {seq, prev_sha256, kind: "student", scope: "production",
     job,                 # the admitted distill-train job's ID
     path,                # the student directory, repository-relative POSIX (the job's designated output)
     digests,             # {"summary.json": SHA-256, "<chosen>/<file>": SHA-256 for each file of the chosen checkpoint}
     job_record_sha256,   # SHA-256 of the host job record file's bytes
     parent_sha256,       # S1's pinned checkpoint digest (the summary's init_student.checkpoint_sha256)
     inputs}              # {config_sha256, dataset_sha256, g_run}: the pinned config, the dataset manifest, the revision

``student_evidence`` derives these fields from the host record alone (no uniqueness check, no write) and
``append_student`` appends them, its absence check and append under one lock. There is no CLI: DISTILL-10X's
``dx admit`` is the only caller.

An entry admitted before Task 8 has no ``win_counters`` (``epoch_import.LEGACY_BATCH_ENTRY_FIELDS``). Its recheck
accepts counterless chunks only when its jobs ran at ``PRE_COUNTER_REVISION`` or an ancestor (Git ancestry), and such
a batch is not counter-reconciled: only a ``floors`` policy may cite it.

**PG output provenance that binds a policy to its batch and config** (C3): the PG summary records
``provenance.batch_seq`` (int, the batch entry's ``seq``) and ``provenance.input_config_sha256`` (the SHA-256 of the
config file the update read). ``admit-policy`` requires them to equal ``--batch-seq`` and ``--config-sha``, entry
``--batch-seq`` to be a ``batch`` entry of scope ``--scope``, its round and parent to be the policy's round and parent.

**What an admissible PG job must carry** (``require_pg_inputs``; Task 7 registers and renders it so):

- the supervisor's ``--expect`` keys ``parent_sha256``, ``batch_seq``, ``config_sha256``, ``round`` and
  ``search_identity``, all set and equal to the admitted values (the summary's parent and round, ``--batch-seq``,
  ``--config-sha``, and the batch's search identity as ``rollout_batch.search_identity_digest`` names it);
- entry flags ``--parent`` (the pinned import's directory for a ``PSHA`` parent, else the admitted parent entry's
  directory), ``--reference`` (the pinned import's directory), ``--batch-seq N``, ``--config FILE`` (a file of this
  checkout whose bytes have ``--config-sha``), ``--round K`` and ``--search-identity FILE|none`` (the batch's
  identity), each exactly once, unabbreviated, and no ``--rollouts``; ``--batch-scope S`` once for a nonproduction
  scope (absent or ``production`` otherwise).

**The reward** (Task 8, fix round 1; ``require_reward_binding``): the config bytes whose SHA-256 is checked are parsed
by the PG entry's own loader (``run_policy_pg.parse_pg_config``); their effective ``reward`` must equal the summary's
``provenance.reward`` and the registry entry's ``reward``, at admission and on every recheck. A counted reward (any but
``floors``) must cite a batch whose entry records ``win_counters: "reconciled"``. A run-policy parent was trained under
the same reward. A run-policy entry admitted before Task 8 (no reward anywhere) rechecks only when its job ran at
``PRE_COUNTER_REVISION`` or an ancestor and its config trains ``floors``.

**Host rechecks** (``recheck_entry``): every entry an admission relies on (its batch, each ancestor policy) is
re-derived from the host job records it cites: the role (kind, entry, scope), the rendering, runner success at the
authorized revision (a policy's ``inputs.g_run``; a batch's single registration revision), the designated output, the
recorded digests, and for a policy the parent, round and reward its attested summary records (the reward bound
to its config, as above). A counted-reward policy's recheck first rechecks its batch, whose ``win_counters`` marker it
relies on; one operation (an admission) shares a cache, so it reads each batch at most once.

**``admit-batch``** (spec §3 "Rollout batches", Task 7) admits a rollout batch from its jobs' host records: each job is
a ``rollout-chunk`` (``qual-rollout`` for qualification) of the requested scope, rendered, successful at ``--g-run``,
with its designated output and unchanged digests, never in another entry; its attested chunk summary is the batch's
round, parent, epoch and S1 checkpoint (``attested_chunk_summary``), a complete sampled ``stage2-train`` chunk on
replica 200 at the pinned Gym, of exactly its rendered ``--runs`` range with the scheduled seeds, and carries the
declared search identity (or none). At most one failed chunk of a production batch is replaced (``--replaces``, given
at most once; a failed smoke or qualification rollout is a STOP): the failed job is this batch's (its round, parent,
revision, scope and lane, and its effective argv's round and parent pin) and justifies no other replacement; its
spare plays the M1 schedule's predeclared spare
(``SPARE_RANGES``: ``16384:256`` of ``0:16384``, ``8192:256`` of ``0:8192``; no other schedule has one). The expected
index set is the schedule, minus the failed job's range, plus the spare's; the jobs' ranges must tile it with the
schedule's cardinality. A batch is one round's booking: all its jobs, and a replaced job, ran in one lane (every
scope). Each cited record is read and parsed once. The
chunks are then checked complete (``repin_determinism.load_arm``: ownership, uniqueness, and the scored and virtual
decision rules of ``check_policy_rows``), every file read through the trusted root and checked against the job
record's digest. Every run's public win counters must be present and reconcile (``check_win_counters``, which
delegates each run to ``win_counters.check_win_counters``, the PG loader's own check); the entry records
``win_counters: "reconciled"``. A host recheck of a batch entry reruns all of these checks from the records it cites,
with its recorded schedule and replacement as the inputs, and requires the entry's index set, job order, replacement
and ``win_counters`` to be what they derive (a pre-Task-8 entry: see the ``batch`` entry above).

**``admit-arm``** (spec §6, Task 9) admits a gate or acceptance arm from its jobs' host records: each job is a
production ``selection-chunk`` (panel ``selection-256``) or ``final-chunk`` (``final-512``), rendered, successful at
``--g-run``, with its designated output and unchanged digests, never in another entry, all in one lane. Each chunk's
attested summary (``attested_chunk_summary``: rules epoch, panel round 0, ``stage2.policy_summary_sha256 ==
--policy-sha`` and the S1 checkpoint; the job's ``expect`` where set) is a complete argmax chunk of the panel (its
name, partition, identity, research seed, scheduled seeds of exactly its rendered ``--runs``) at the clean learner
``--g-run`` with the declared search identity, one ``stage2.policy_round`` across chunks; the effective argv plays
that panel, range, seed and production policy pin, with ``--search-player`` exactly when an identity is declared.
The jobs tile the panel's indices exactly. The chunks are then checked complete (``repin_determinism.load_arm``:
ownership, unique run IDs and indices, the scheduled seeds, fight rows ``<run_id>/fight-NNN`` matching each run's
``fights``) plus ``check_arm_completeness`` (``aggregates.runs``, ``act_reached`` an int 1-4, fight outcomes in
``ARM_FIGHT_OUTCOMES`` matching ``fight_outcomes``).

**``load_admitted_arm``** (the gates' only arm reader) reads the canonical registry, requires an ``arm`` entry of
the requested scope, panel and policy pin, rechecks it against its host job records (``_recheck_arm``: the record
SHA-256s and digests, no other entry citing its jobs, one revision, then every ``admit-arm`` check again on that
snapshot), and reads each chunk file once through the trusted root, refusing any byte that is not the recorded digest.

Commands (exit 0 on success, 2 on a refusal or a usage error):

- ``admit-batch --scope S --round K --parent-sha SHA --scheduled FIRST:COUNT --search-identity FILE|none
  --jobs J... [--replaces J_OLD=J_NEW] --g-run SHA``.
- ``admit-policy --job J --batch-seq N --config-sha SHA --scope S --g-run SHA``. The job records are read only from
  the supervisor's host state (``cpu_budget.DEFAULT_STATE_DIR``), the trust root; no command takes another.
- ``admit-arm --panel P --policy-sha S --search-identity FILE|none --jobs J... --g-run SHA``.
- ``verify``: verify the canonical chain and print its length and head.

Stdlib only; importing this module has no side effects.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
import contextlib
from dataclasses import dataclass
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from types import MappingProxyType

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from scripts.neural import cpu_budget as cb  # noqa: E402
from scripts.neural import repin_determinism as completeness  # noqa: E402
from spire_learn.neural import epoch_import as ei  # noqa: E402
from spire_learn.neural import rollout_batch as rb  # noqa: E402
from spire_learn.neural import win_counters  # noqa: E402
from spire_learn.neural.gym_contracts import PINNED_CONTRACT  # noqa: E402

EXIT_OK, EXIT_REFUSED = 0, 2
_CHECKOUT = Path(__file__).resolve().parents[2]  # this learner checkout (its Git history dates legacy evidence)
_REVISION = re.compile(r"[0-9a-f]{40}\Z")
# The PG job kind of each scope: qualification updates run the qualification entry, the others the PG entry.
PG_KINDS = {"production": "pg-update", "smoke": "pg-update", "qualification": "qual-pg"}


class AdmissionRefused(ValueError):
    """An admission or registry operation refused (the message names the check)."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _need(ok, why: str) -> None:
    if not ok:
        raise AdmissionRefused(why)


def registry_epoch() -> str:
    """The pinned contract's rules epoch, which must be a registry epoch."""
    epoch = PINNED_CONTRACT.rules_epoch
    _need(epoch in ei.REGISTRY_EPOCHS, f"the pinned rules epoch {epoch} has no native registry")
    return epoch


# Test-only: the supervisor state directory the unit tests stand up. Production admission always uses the
# supervisor's own host state (``cpu_budget.DEFAULT_STATE_DIR``); no command or public function takes another.
_TEST_STATE_DIR: Path | None = None


def state_directory() -> Path:
    """The trust root for host job records: the supervisor's host state directory (``cpu_budget.DEFAULT_STATE_DIR``).
    It is never inside the repository, so no runner mount can reach the job records."""
    configured = _TEST_STATE_DIR if _TEST_STATE_DIR is not None else os.path.expanduser(cb.DEFAULT_STATE_DIR)
    path = Path(configured).absolute()
    resolved = path.resolve()
    _need(not resolved.is_relative_to(ei.repository_root()),
          f"the state directory {path} is inside the repository; host job records live outside every mount")
    return path


# -- the registry file: lock, read, append -------------------------------------------------------------------

@contextlib.contextmanager
def registry_lock(epoch: str):
    """Hold the registry lock (``flock`` on ``<epoch>.lock``), creating the registry directory if needed. No
    component from the repository root may be a symlink."""
    root, lock = ei.repository_root(), ei.registry_lock_path(epoch)
    current = root
    for part in lock.parent.relative_to(root).parts:
        current = current / part
        try:
            current.mkdir()
        except FileExistsError:
            pass  # it existed, or a concurrent first admission created it: checked below either way
        mode = os.lstat(current).st_mode
        _need(not stat.S_ISLNK(mode) and stat.S_ISDIR(mode), f"registry directory component {current} is not a "
                                                              "plain directory")
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _append_locked(epoch: str, entry: dict) -> dict:
    """Append ``entry`` (without ``seq``/``prev_sha256``) to the canonical registry; the caller holds the lock."""
    _need("seq" not in entry and "prev_sha256" not in entry, "seq and prev_sha256 are assigned by the writer")
    path, data = ei._read_registry(epoch)
    data = data or b""
    entries = ei.parse_registry(data, what=f"native registry {path}")
    previous = ei.ZERO_SHA256 if not entries else _sha256(data[:-1].rsplit(b"\n", 1)[-1])
    written = {**entry, "seq": len(entries) + 1, "prev_sha256": previous}
    new_data = data + ei.canonical_entry_line(written) + b"\n"
    ei.parse_registry(new_data, what=f"native registry {path} (as it would be written)")
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o444)
    try:
        try:
            view = memoryview(new_data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise
    _fsync_directory(path.parent)
    return written


def _append_entry(epoch: str, entry: dict) -> dict:
    """Private: append one entry under the lock. ``admit-policy`` (and Task 7's ``admit-batch``) are its callers; unit
    tests use it to write fixture entries into a temporary registry."""
    with registry_lock(epoch):
        return _append_locked(epoch, entry)


# -- host job records ------------------------------------------------------------------------------------------

def _read_job_record(job_id: str) -> tuple[bytes, Path]:
    """Reach ``state/jobs/<job_id>.json`` from a descriptor of the trusted state directory, one ``O_NOFOLLOW`` open per
    component (a symlinked ``state``, ``jobs`` or record is refused), and read the record once (nonblocking, regular
    files only)."""
    state = state_directory()
    path = state / cb.JOBS_SUBDIR / f"{job_id}.json"
    try:
        fd = os.open(state, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError as error:
        raise AdmissionRefused(f"the supervisor state directory {state} cannot be opened ({error.strerror})") from None
    try:
        current = state
        for part in cb.JOBS_SUBDIR.parts:
            current = current / part
            try:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            except OSError as error:
                raise AdmissionRefused(f"{current} is not a plain directory of the supervisor state "
                                       f"({error.strerror}); host job records are read only below the trust root, "
                                       "never through a symlink") from None
            os.close(fd)
            fd = child
        try:
            record_fd = os.open(f"{job_id}.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                                dir_fd=fd)
        except FileNotFoundError:
            raise AdmissionRefused(f"job {job_id} has no host job record at {path}") from None
        except OSError as error:
            raise AdmissionRefused(f"the host job record {path} cannot be opened ({error.strerror})") from None
    finally:
        os.close(fd)
    try:
        _need(stat.S_ISREG(os.fstat(record_fd).st_mode), f"the host job record {path} is not a regular file")
        chunks = []
        while chunk := os.read(record_fd, 1 << 20):
            chunks.append(chunk)
    finally:
        os.close(record_fd)
    return b"".join(chunks), path


def load_job(job_id: str) -> tuple[dict, str]:
    """``job_id``'s host job record from the trusted supervisor state, validated by ``cpu_budget.validate_job_record``,
    and the SHA-256 of its bytes."""
    _need(isinstance(job_id, str) and cb._JOB_ID.match(job_id) is not None,
          f"{job_id!r} is not a job ID <lane>.<label>.a<attempt>")
    data, path = _read_job_record(job_id)
    try:
        record = ei._loads(data, f"host job record {path}")
    except ValueError as error:
        raise AdmissionRefused(str(error)) from None
    checked = cb.validate_job_record(record, job_id, None, logs_dir=state_directory() / cb.LOGS_SUBDIR)
    if isinstance(checked, cb.RecordDefect):
        raise AdmissionRefused(f"the host job record is not valid: {checked}")
    return checked.rec, _sha256(data)


def require_rendering(rec: dict) -> None:
    """The record's runner argv (and entry argv) must be exactly ``render_argv`` of its recorded inputs."""
    try:
        rendered = cb.render_argv(rec["header"], rec["kind"], rec["lane"], rec["job_id"], rec["cpus"],
                                  rec["timeout_s"], rec["entry"], rec["env"], rec["entry_args"])
    except (ValueError, TypeError, KeyError) as error:
        raise AdmissionRefused(f"job {rec['job_id']}: its inputs do not render ({error})") from None
    _need(rendered == rec["runner_argv"], f"job {rec['job_id']}: its runner argv is not the rendering of its inputs")
    _need(rendered[rendered.index("--") + 1:] == rec["entry_argv"],
          f"job {rec['job_id']}: its entry argv is not the rendering of its inputs")


def require_success(rec: dict, *, g_run: str) -> None:
    _need(isinstance(g_run, str) and _REVISION.match(g_run) is not None,
          f"job {rec['job_id']}: its authorized revision {g_run!r} is not a 40-hex revision")
    _require_success(rec, g_run=g_run)


def _require_success(rec: dict, *, g_run: str) -> None:
    """The runner's full contract and a clean learner at ``g_run``, from the record and the job directory now: process
    exit 0, ``manifest-final.json`` exit status 0 and unchanged since the record, no ``manifest-post.json``, the learner
    clean and unchanged at start and end, every recorded revision ``g_run``."""
    jid, end = rec["job_id"], rec["end"]
    _need(rec["phase"] == "ended" and isinstance(end, dict), f"job {jid} has not ended")
    _need(end["status"] == "success" and end["runner_success"] is True and end["output_ok"] is True,
          f"job {jid} did not succeed (end status {end['status']})")
    _need(end["process_exit"] == 0, f"job {jid}: the runner process exited {end['process_exit']}, not 0")
    _need(type(end["final_exit_status"]) is int and end["final_exit_status"] == 0,
          f"job {jid}: manifest-final.json exit_status is {end['final_exit_status']!r}, not 0")
    _need(end["manifest_post_present"] is False, f"job {jid}: manifest-post.json was present")
    _need(end["learner_clean"] is True and end["learner_changed"] is False,
          f"job {jid}: the learner was not clean and unchanged (learner_clean {end['learner_clean']}, "
          f"learner_changed {end['learner_changed']})")
    for label, state in (("registration", rec["revision"]), ("end", end["revision"]),
                         ("start", end["learner_start"]), ("finish", end["learner_end"])):
        _need(isinstance(state, dict) and state.get("head") == g_run and state.get("dirty") == [],
              f"job {jid}: the learner at {label} is {state!r}, not clean at --g-run {g_run}")
    _need(not end["digest_errors"], f"job {jid}: its output digests had errors {end['digest_errors']}")
    # The job directory, reached from the root descriptor without following a symlink; the final manifest opened
    # no-follow and nonblocking and required to be a regular file (a damaged one is a refusal, never a hang under
    # the registry lock).
    job_dir = _job_directory(rec)
    final = job_dir / "manifest-final.json"
    try:
        fd, _ = ei._open_policy_directory(job_dir, f"job {jid} directory {job_dir}")
        try:
            try:
                os.stat("manifest-post.json", dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise AdmissionRefused(f"job {jid}: {job_dir / 'manifest-post.json'} exists")
            data = ei._read_leaf(fd, "manifest-final.json", f"job {jid} directory {job_dir}")
        finally:
            os.close(fd)
    except ei.NativeTrustError as error:
        raise AdmissionRefused(f"job {jid}: its final manifest cannot be read: {error}") from None
    _need(_sha256(data) == end["manifest_final_sha256"],
          f"job {jid}: {final} is not the final manifest the supervisor recorded")


def _job_directory(rec: dict) -> Path:
    """The job's directory, which must be under this repository root (the record's header root)."""
    jid, root = rec["job_id"], ei.repository_root()
    _need(Path(rec["header"]["root"]).resolve() == root,
          f"job {jid} ran under root {rec['header']['root']}, not this repository {root}")
    job_dir = Path(rec["job_dir"])
    _need(job_dir == cb.job_directory(rec["header"], rec["kind"], rec["lane"], jid),
          f"job {jid}: its directory {job_dir} is not the job's directory")
    return job_dir


def require_designated_output(rec: dict) -> tuple[Path, str]:
    """The job's designated output under this repository root (the record's header root), named once in its entry
    argv with the kind's flag, with no symlink or partial component. Returns it and its repository-relative path."""
    jid = rec["job_id"]
    _job_directory(rec)
    designated = cb.entry_output_path(rec["header"], rec["kind"], rec["lane"], jid)
    _need(designated is not None and rec["entry_output"] == str(designated),
          f"job {jid}: its output {rec['entry_output']} is not the job's designated output {designated}")
    spec = cb.KINDS[rec["kind"]]
    _need(cb._flag_values(rec["entry_argv"], cb.OUTPUT_FLAGS) == [(spec.output_flag, str(designated))],
          f"job {jid}: its entry argv does not name the designated output {designated} once")
    try:
        relative = ei.policy_relative_path(designated, f"job {jid} output {designated}")
    except ei.NativeTrustError as error:
        raise AdmissionRefused(str(error)) from None
    return designated, relative


def require_current_digests(rec: dict) -> dict[str, str]:
    """The output's bytes now (every regular file, keyed by its path relative to the job directory, as the supervisor
    digests them) must equal the record's end digests exactly."""
    current, errors = cb.Supervisor._digest_outputs(None, rec)  # uses only ``rec``: the supervisor's own walk
    _need(not errors, f"job {rec['job_id']}: its output cannot be digested now ({errors})")
    recorded = rec["end"]["digests"]
    differ = sorted(name for name in set(current) | set(recorded) if current.get(name) != recorded.get(name))
    _need(not differ, f"job {rec['job_id']}: its output changed after the job ended ({', '.join(differ)})")
    return current


def entry_jobs(entry: dict) -> dict[str, str]:
    """``{job ID: record SHA-256}`` an entry cites (``job`` and ``job_record_sha256``, or ``job_record_sha256s``)."""
    jobs = {}
    if isinstance(entry.get("job"), str):
        jobs[entry["job"]] = entry.get("job_record_sha256")
    if isinstance(entry.get("job_record_sha256s"), dict):
        jobs.update(entry["job_record_sha256s"])
    return jobs


def _output_digests(rec: dict) -> dict[str, str]:
    """The record's end digests keyed relative to the entry output (a policy directory's file names)."""
    prefix = Path(rec["entry_output"]).relative_to(Path(rec["job_dir"])).as_posix() + "/"
    digests = rec["end"]["digests"]
    _need(all(name.startswith(prefix) for name in digests), f"job {rec['job_id']}: a digest is outside its output")
    return {name[len(prefix):]: digest for name, digest in digests.items()}


# The PG entry's inputs that admission binds to the registered expectations (Task 7 keeps these flag names).
PG_INPUT_FLAGS = ("--parent", "--reference", "--batch-seq", "--config", "--round", "--search-identity")
_PG_KNOWN_FLAGS = (*PG_INPUT_FLAGS, "--rollouts", "--combat-checkpoint", "--output", "--batch-scope")


def import_path(epoch: str) -> str:
    """The pinned stage-2 import's repository-relative directory (where ``PSHA`` lives)."""
    return (ei.IMPORT_ROOT / epoch / "stage2-policy").as_posix()


def _repo_relative(value: str, what: str) -> str:
    """An absolute, plain path under this repository root, as a repository-relative POSIX path (lexical only)."""
    try:
        path, _ = ei._lexical_policy_path(value)
        return path.relative_to(ei.repository_root()).as_posix()
    except (ei.NativeTrustError, ValueError, TypeError):
        raise AdmissionRefused(f"{what} {value!r} is not an absolute, plain path under this repository") from None


def _read_repo_file(value: str, what: str) -> bytes:
    """A file named by an entry argument, read from the trusted root descriptor with no-follow opens."""
    relative = _repo_relative(value, what)
    parent, name = relative.rpartition("/")[::2]
    try:
        fd, _ = ei._open_policy_directory(ei.repository_root() / parent, f"{what} {value}")
        try:
            return ei._read_leaf(fd, name, f"{what} {value}")
        finally:
            os.close(fd)
    except ei.NativeTrustError as error:
        raise AdmissionRefused(str(error)) from None


def _config_reward(data: bytes, jid: str, named: str) -> str:
    """The effective ``reward`` of PG config bytes, parsed by the PG entry's own loader (``parse_pg_config``)."""
    from spire_learn.neural.run_policy import RunPolicyError
    from spire_learn.neural.run_policy_pg import parse_pg_config

    try:
        return parse_pg_config(data).reward
    except (RunPolicyError, ValueError, TypeError) as error:
        raise AdmissionRefused(f"job {jid}: its --config {named} is not a valid PG config ({error})") from None


def require_pg_inputs(rec: dict, *, parent: str, batch_seq: int, config_sha: str, round_index: int, epoch: str,
                      entries, search_identity=None, scope: str = "production") -> str:
    """A PG job's registered inputs are the admitted ones; returns the effective reward of its config (fix round 1:
    the same bytes whose SHA-256 is checked, parsed by ``run_policy_pg.parse_pg_config``).

    - ``expect``: ``parent_sha256``, ``batch_seq``, ``config_sha256``, ``round`` and ``search_identity`` are all
      recorded (none null) and equal the admitted values (the batch's ``search_identity`` by its digest).
    - The effective entry argv names each of ``--parent``, ``--reference``, ``--batch-seq``, ``--config``, ``--round``
      and ``--search-identity`` exactly once and no ``--rollouts`` (nor an abbreviation of any of them):
      ``--batch-seq`` and ``--round`` equal the admitted values; ``--config`` is a file of this repository whose bytes
      have the admitted config SHA-256; ``--reference`` is the pinned import's directory; ``--parent`` is the pinned
      import's directory for a ``PSHA`` parent, or the directory of the admitted policy entry whose summary is the
      parent; ``--search-identity`` is ``none`` for a batch without search, else a file of this repository holding the
      batch's identity; ``--batch-scope`` names a nonproduction ``scope`` once (and is absent or ``production``
      otherwise)."""
    jid, expect = rec["job_id"], rec["expect"]
    admitted = {"parent_sha256": parent, "batch_seq": batch_seq, "config_sha256": config_sha, "round": round_index,
                "search_identity": rb.search_identity_digest(search_identity)}
    for key, value in admitted.items():
        _need(expect.get(key) is not None, f"job {jid} was registered without expect {key}; an admissible PG job "
                                           "records all of parent_sha256, batch_seq, config_sha256, round and "
                                           "search_identity")
        _need(expect[key] == value, f"job {jid} was registered expecting {key} {expect[key]!r}, not {value!r}")
    argv = rec["entry_argv"]
    for token in argv:
        if not isinstance(token, str) or not token.startswith("--") or token == "--":
            continue
        name = token.partition("=")[0]
        _need(not name.startswith("--rollout"), f"job {jid} read rollouts by path ({name}); an admissible update "
                                                "reads only its admitted batch")
        _need(name in _PG_KNOWN_FLAGS or not any(flag.startswith(name) for flag in PG_INPUT_FLAGS),
              f"job {jid}: entry argument {name} abbreviates a bound input option")
    values = {}
    for flag in PG_INPUT_FLAGS:
        found = cb._flag_values(argv, (flag,))
        _need(len(found) == 1 and found[0][1] is not None, f"job {jid}: its entry argv must name {flag} exactly once")
        values[flag] = found[0][1]
    for flag, value in (("--batch-seq", batch_seq), ("--round", round_index)):
        _need(values[flag] == str(value), f"job {jid}: its entry argv has {flag} {values[flag]}, not {value}")
    config_bytes = _read_repo_file(values["--config"], f"job {jid} --config")
    _need(_sha256(config_bytes) == config_sha,
          f"job {jid}: its --config {values['--config']} does not have the admitted config SHA-256 {config_sha}")
    effective = _config_reward(config_bytes, jid, values["--config"])
    home = import_path(epoch)
    _need(_repo_relative(values["--reference"], f"job {jid} --reference") == home,
          f"job {jid}: its --reference {values['--reference']} is not the pinned import {home}")
    parent_path = _repo_relative(values["--parent"], f"job {jid} --parent")
    if parent == ei.PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]:
        _need(parent_path == home, f"job {jid}: its --parent {values['--parent']} is not the pinned import {home}")
    else:
        _need(any(entry["kind"] in ei.POLICY_ENTRY_KINDS and entry["path"] == parent_path
                  and entry["digests"][ei.SUMMARY] == parent for entry in entries),
              f"job {jid}: its --parent {values['--parent']} is not the admitted policy {parent}")
    named = values["--search-identity"]
    if named == rb.NO_SEARCH:
        _need(search_identity is None, f"job {jid}: its --search-identity none is not the batch's search identity")
    else:
        try:
            identity = rb.parse_search_identity(_read_repo_file(named, f"job {jid} --search-identity"),
                                                f"job {jid} --search-identity {named}")
        except ValueError as error:
            raise AdmissionRefused(str(error)) from None
        _need(identity == search_identity, f"job {jid}: its --search-identity {named} is not the batch's search "
                                           "identity")
    scopes = [value for _, value in cb._flag_values(argv, ("--batch-scope",))]
    if scope == "production":
        _need(scopes in ([], ["production"]), f"job {jid}: a production update names --batch-scope {scopes}")
    else:
        _need(scopes == [scope], f"job {jid}: its entry argv must name --batch-scope {scope} once, not {scopes}")
    return effective


def require_reward_binding(where: str, *, effective: str, claimed, batch: dict, batch_seq: int) -> None:
    """The reward a PG output claims (its summary's ``provenance.reward``, and the registry entry's ``reward``) is its
    config's effective reward, and a counted reward (any but ``floors``) trained on a batch whose win counters were
    reconciled at admission (its entry's ``win_counters``)."""
    _need(claimed == effective and type(claimed) is str,
          f"{where}: its reward {claimed!r} is not its --config's effective reward {effective!r}")
    if effective != win_counters.FLOORS:
        _need(batch.get("win_counters") == WIN_COUNTERS_RECONCILED,
              f"{where}: a {effective} policy trains only on a counter-reconciled batch; batch {batch_seq} records "
              f"win_counters {batch.get('win_counters')!r} (a pre-Task-8 batch carries no counters)")


def read_output_summary(designated: Path, digests: dict, jid: str) -> tuple[bytes, dict]:
    """The output policy's summary, read once through the trusted root descriptor; its bytes must have the recorded
    digest. Returns the bytes and the parsed summary."""
    try:
        fd, _ = ei._open_policy_directory(designated, f"job {jid} output {designated}")
        try:
            data = ei._read_leaf(fd, ei.SUMMARY, f"job {jid} output {designated}")
        finally:
            os.close(fd)
        summary = ei._loads(data, f"job {jid} summary")
    except ValueError as error:
        raise AdmissionRefused(str(error)) from None
    _need(_sha256(data) == digests.get(ei.SUMMARY), f"job {jid}: its summary is not the one the supervisor digested")
    return data, summary


# The full-run chunk summary schema (``full_run_entry.SCHEMA``, kept literal: importing the gameplay entry here is
# not needed to check its output).
CHUNK_SUMMARY_SCHEMA = "spire-learn-full-run-v1"


def attested_chunk_summary(rec: dict, *, round_index: int, parent_sha256: str, rules_epoch: str,
                           combat_checkpoint_sha256: str, read=None, what: str = "batch") -> dict:
    """A rollout job's chunk summary as attested by its host record, checked against a batch's claims; returns it.

    The summary (``<entry output>/summary.json``) is read once through the trusted root descriptor (no-follow,
    nonblocking, regular) and its bytes must have the record's end digest. It must be a full-run chunk summary of
    ``rules_epoch`` (``provenance.rules_epoch``) played by the policy ``parent_sha256``
    (``provenance.stage2.policy_summary_sha256``) on round ``round_index`` (``provenance.stage2.round``) with the
    combat checkpoint ``combat_checkpoint_sha256`` (``provenance.checkpoint.sha256``). The job's registered
    expectations, where set, must agree. Shared by the host recheck and Task 7's ``admit-batch``, which adds the
    schedule, seed and completeness checks on the same parsed summary. ``read`` (a ``_verified_reader`` with a cache)
    reads the summary instead, so an arm's later completeness pass reuses these very bytes (one read per file)."""
    jid = rec["job_id"]
    output = Path(rec["entry_output"])
    rel = f"{output.relative_to(Path(rec['job_dir'])).as_posix()}/{ei.SUMMARY}"
    _need(rel in rec["end"]["digests"], f"job {jid}: its record digests no chunk summary {rel}")
    try:
        if read is not None:
            data = read(output / ei.SUMMARY)
        else:
            fd, _ = ei._open_policy_directory(output, f"job {jid} output {output}")
            try:
                data = ei._read_leaf(fd, ei.SUMMARY, f"job {jid} output {output}")
            finally:
                os.close(fd)
        summary = ei._loads(data, f"job {jid} chunk summary")
    except ValueError as error:
        raise AdmissionRefused(str(error)) from None
    _need(_sha256(data) == rec["end"]["digests"][rel], f"job {jid}: its chunk summary is not the one the supervisor "
                                                       "digested")
    provenance = summary.get("provenance")
    stage2 = provenance.get("stage2") if isinstance(provenance, dict) else None
    checkpoint = provenance.get("checkpoint") if isinstance(provenance, dict) else None
    _need(summary.get("schema") == CHUNK_SUMMARY_SCHEMA and isinstance(stage2, dict) and isinstance(checkpoint, dict),
          f"job {jid}: its chunk summary is not a {CHUNK_SUMMARY_SCHEMA} stage-2 chunk summary")
    attested = {"rules epoch": (provenance.get("rules_epoch"), rules_epoch),
                "round": (stage2.get("round"), round_index),
                "parent": (stage2.get("policy_summary_sha256"), parent_sha256),
                "combat checkpoint": (checkpoint.get("sha256"), combat_checkpoint_sha256)}
    for name, (found, claimed) in attested.items():
        _need(found == claimed and (name != "round" or type(found) is int),
              f"job {jid}: its attested chunk {name} is {found!r}, not the {what}'s {claimed!r}")
    for key, claimed in (("round", round_index), ("parent_sha256", parent_sha256)):
        _need(rec["expect"][key] is None or rec["expect"][key] == claimed,
              f"job {jid} was registered expecting {key} {rec['expect'][key]!r}, not the {what}'s {claimed!r}")
    return summary


def recheck_entry(entry: dict, entries=(), *, checked: dict | None = None) -> None:
    """A host consumer's recheck of an entry it uses, against the host job records it cites (spec §1, I3): each
    cited job is reloaded from the trusted state and must be the right role (kind, entry and scope), have the
    rendered argv, have succeeded at its authorized revision and own its designated output; the entry's own claims
    must be what that evidence attests. A self-consistent chain the host never wrote fails here.

    - ``batch``: every job is a ``rollout-chunk`` (``qual-rollout`` for qualification) that succeeded, all at one
      revision, and the entry's digests per job are its record's.
    - ``run-policy``: the job is the PG job of the entry's scope that succeeded at ``inputs.g_run``; its output is the
      entry's path and digests; the summary those digests cover names the entry's parent, round and reward; its
      registered inputs are the entry's (``require_pg_inputs``).
    - ``boss-init``: the job is a ``boss-init`` job that succeeded at its registration revision, with the entry's
      path, digests and parent. (Task 3b adds its role checks.)
    - ``arm``: every check ``admit-arm`` ran, rerun from the records it cites (``_recheck_arm``, Task 9).
    - ``student``: ``student_evidence`` rerun from the cited job with the entry's inputs; the entry's fields must be
      exactly what it derives. No uniqueness test runs, so an admitted entry rechecks cleanly.

    A run-policy trained on a counted reward (any but ``floors``) relies on its batch's ``win_counters`` marker, so
    that batch is rechecked first (``_recheck_batch``: the marker is re-derived from its chunks; fix round 2).
    ``checked`` is one operation's cache of batch entries already rechecked (keyed by seq and the entry line's
    SHA-256), so an operation reads each batch at most once however many of its entries cite it."""
    kind, scope, seq = entry["kind"], entry["scope"], entry.get("seq")
    if kind == "batch":
        key = (seq, _sha256(ei.canonical_entry_line(entry)))
        if checked is not None and key in checked:
            return
        _recheck_batch(entry, entries)
        if checked is not None:
            checked[key] = True
        return
    if kind == "arm":
        _recheck_arm(entry, entries)
        return
    if kind == "student":
        inputs = entry["inputs"]
        derived = student_evidence(job=entry["job"], g_run=inputs["g_run"], config_sha=inputs["config_sha256"],
                                   dataset_sha=inputs["dataset_sha256"])
        recorded = {key: value for key, value in entry.items() if key not in ("seq", "prev_sha256")}
        differ = sorted(key for key in set(derived) | set(recorded) if derived.get(key) != recorded.get(key))
        _need(not differ, f"registry entry seq {seq}: its {', '.join(differ)} are not what its host evidence derives")
        return
    _need(kind in ei.POLICY_ENTRY_KINDS, f"registry entry seq {seq}: no host recheck exists for a {kind} entry yet")
    jid = entry["job"]
    rec, found = load_job(jid)
    _need(found == entry["job_record_sha256"], f"registry entry seq {seq}: job {jid}'s host record is not the one "
                                               "admitted")
    _require_role(rec, PG_KINDS[scope] if kind == "run-policy" else "boss-init", scope, seq)
    inputs = entry.get("inputs") if kind == "run-policy" else None
    require_success(rec, g_run=inputs.get("g_run") if isinstance(inputs, dict) else rec["revision"].get("head"))
    designated, relative = require_designated_output(rec)
    _need(relative == entry["path"], f"registry entry seq {seq}: its path is not job {jid}'s output")
    _need(_output_digests(rec) == entry["digests"],
          f"registry entry seq {seq}: its digests are not job {jid}'s recorded digests")
    _, summary = read_output_summary(designated, entry["digests"], jid)
    parents = summary.get("parents") if isinstance(summary.get("parents"), dict) else {}
    _need(parents.get("parent_summary_sha256") == entry["parent_sha256"],
          f"registry entry seq {seq}: its parent {entry['parent_sha256']} is not the parent its attested summary "
          f"records ({parents.get('parent_summary_sha256')!r})")
    if kind == "run-policy":
        provenance = summary.get("provenance") if isinstance(summary.get("provenance"), dict) else {}
        psha = ei.PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]
        for name, found, claimed in (
                ("round", provenance.get("round"), entry["round"]),
                ("reward", provenance.get("reward"), entry["reward"]),
                ("batch seq", provenance.get("batch_seq"), inputs["batch_seq"]),
                ("input config SHA-256", provenance.get("input_config_sha256"), inputs["config_sha256"]),
                ("reference", parents.get("reference_summary_sha256"), psha),
                ("rules epoch", summary.get("rules_epoch"), registry_epoch())):
            _need(found == claimed and type(found) is type(claimed),
                  f"registry entry seq {seq}: its {name} {claimed!r} is not what its attested summary records "
                  f"({found!r})")
        batch = _batch_entry(entries, inputs["batch_seq"], seq)
        effective = require_pg_inputs(rec, parent=entry["parent_sha256"], batch_seq=inputs["batch_seq"],
                                      config_sha=inputs["config_sha256"], round_index=entry["round"],
                                      epoch=registry_epoch(), entries=entries,
                                      search_identity=batch["search_identity"], scope=entry["scope"])
        if entry["reward"] is None and provenance.get("reward") is None:
            # An entry admitted before Task 8 (no reward recorded anywhere): its job predates the counters, and its
            # config trained floors.
            _need(predates_counters(rec["revision"].get("head")) and effective == win_counters.FLOORS,
                  f"registry entry seq {seq} records no reward, but its job ran at {rec['revision'].get('head')!r} "
                  f"(not {PRE_COUNTER_REVISION} or an ancestor) or its config trains {effective!r}")
        else:
            if effective != win_counters.FLOORS:
                # The binding relies on the batch's win_counters marker: re-derive it from the host evidence first.
                recheck_entry(batch, entries, checked=checked)
            require_reward_binding(f"registry entry seq {seq}", effective=effective, claimed=entry["reward"],
                                   batch=batch, batch_seq=inputs["batch_seq"])


def _recheck_batch(entry: dict, entries) -> None:
    """A batch entry re-derived from the host records it cites (fix rounds 1 and 2, I3). Each cited record (every job,
    the spare included, and the replaced job) is read and parsed once; that one snapshot must be the record admitted
    (its SHA-256) with the entry's digests, and the same snapshot is what every ``admit-batch`` check runs on again
    (``_batch_evidence``: role, runner success at one revision, designated output, current digests, the attested
    summary's round, parent, epoch and checkpoint, the per-chunk checks including all six search provenance values
    against the entry's search identity, the replacement's binding, the tiling and completeness), with the entry's
    recorded schedule and replacement as the inputs. The entry's index set, job order and replacement must then be
    exactly what that evidence derives."""
    seq, scope = entry.get("seq"), entry["scope"]
    _need(scope in ei.SCOPES and scope in rb.ROLLOUT_KINDS, f"registry entry seq {seq}: unknown scope {scope!r}")
    _need(entry["rules_epoch"] == registry_epoch(),
          f"registry entry seq {seq}: its rules epoch {entry['rules_epoch']!r} is not {registry_epoch()}")
    identity = entry["search_identity"]
    if identity is not None:
        try:
            identity = rb.parse_search_identity(rb.canonical_json(identity), f"registry entry seq {seq} search identity")
        except (TypeError, ValueError) as error:
            raise AdmissionRefused(str(error)) from None
    jobs = list(entry["jobs"])
    replaces = [(pair["old"], pair["new"]) for pair in entry["replaced"]]
    loaded = _load_once([*jobs, *(old for old, _ in replaces)])
    heads = set()
    for jid in jobs:
        rec, found = loaded[jid]
        _need(found == entry["job_record_sha256s"][jid],
              f"registry entry seq {seq}: job {jid}'s host record is not the one admitted")
        _require_role(rec, rb.ROLLOUT_KINDS[scope], scope, seq)
        heads.add(rec["revision"].get("head"))
        _need(isinstance(rec["end"], dict) and rec["end"].get("digests") == entry["digests"][jid],
              f"registry entry seq {seq}: its digests are not job {jid}'s recorded digests")
    _need(len(heads) == 1, f"registry entry seq {seq}: its jobs ran at several revisions {sorted(map(str, heads))}")
    g_run = heads.pop()
    # An entry admitted before Task 8 records no win_counters; its counterless evidence is accepted only when its jobs
    # ran at a revision that predates the counters (``_batch_evidence``; fix round 1), never on the absence of the
    # fields alone.
    legacy = "win_counters" not in entry
    scheduled = entry["scheduled"]
    evidence = _batch_evidence(scope=scope, round_index=entry["round"], parent_sha=entry["parent_sha256"],
                               scheduled=(scheduled["first"], scheduled["count"]), identity=identity, jobs=jobs,
                               replaces=replaces, g_run=g_run, epoch=entry["rules_epoch"],
                               combat_checkpoint_sha256=entry["combat_checkpoint_sha256"], entries=entries,
                               loaded=loaded, seq=seq, legacy=legacy)
    if not legacy:
        _need(evidence["win_counters"] == entry["win_counters"],
              f"registry entry seq {seq}: its win_counters {entry['win_counters']!r} is not what its host evidence "
              f"derives ({evidence['win_counters']!r})")
    for name, derived, recorded in (
            ("index set", evidence["index_set"], entry["index_set"]),
            ("job order", evidence["ordered"], jobs),
            ("replacement", [{"old": old, "new": new} for old, new, _, _ in evidence["replaced"]], entry["replaced"]),
            ("record SHA-256s", evidence["record_shas"], entry["job_record_sha256s"]),
            ("digests", {jid: rec["end"]["digests"] for jid, rec in evidence["records"].items()}, entry["digests"])):
        _need(derived == recorded, f"registry entry seq {seq}: its {name} {recorded!r} is not what its host evidence "
                                   f"derives ({derived!r})")


def _load_once(jids) -> dict[str, tuple[dict, str]]:
    """Each job's host record, read and parsed once: ``{job ID: (record, record SHA-256)}``. Every check of an
    admission or recheck uses this one snapshot, so no check runs on a record other than the one whose SHA-256 is
    compared or recorded."""
    loaded = {}
    for jid in jids:
        if jid not in loaded:
            loaded[jid] = load_job(jid)
    return loaded


def _batch_entry(entries, batch_seq: int, seq) -> dict:
    """The batch entry a policy entry (seq ``seq``) cites."""
    _need(type(batch_seq) is int and 1 <= batch_seq <= len(entries) and entries[batch_seq - 1]["kind"] == "batch",
          f"registry entry seq {seq}: its batch {batch_seq!r} is not a batch entry")
    return entries[batch_seq - 1]


def _require_role(rec: dict, expected_kind: str, scope: str, seq) -> None:
    jid = rec["job_id"]
    _need(rec["kind"] == expected_kind, f"registry entry seq {seq}: job {jid} is a {rec['kind']} job, not "
                                        f"{expected_kind}")
    expected_entry = cb.KINDS[expected_kind].entry
    _need(expected_entry is None or rec["entry"] == expected_entry,
          f"registry entry seq {seq}: job {jid} ran {rec['entry']}, not {expected_entry}")
    _need(rec["scope"] == scope and rec["expect"]["scope"] == scope,
          f"registry entry seq {seq}: job {jid} has scope {rec['scope']}")
    require_rendering(rec)


def require_unadmitted(entries, jid: str, record_sha: str, relative: str, summary_sha: str) -> None:
    """No output of the job is in any entry: not its ID, its record, its path or its summary."""
    for entry in entries:
        cited = entry_jobs(entry)
        _need(jid not in cited and record_sha not in cited.values(),
              f"job {jid} is already admitted (registry entry seq {entry['seq']})")
        _need(entry.get("path") != relative, f"{relative} is already admitted (registry entry seq {entry['seq']})")
        _need(not isinstance(entry.get("digests"), dict) or entry["digests"].get(ei.SUMMARY) != summary_sha,
              f"a policy with summary {summary_sha} is already admitted (registry entry seq {entry['seq']})")


# -- admit-batch -------------------------------------------------------------------------------------------------

# The rollout chunk a batch admits: the pinned panel and seed of stage-2 rollouts (``full_run_entry``).
ROLLOUT_PANEL, ROLLOUT_REPLICA, ROLLOUT_SEED, ROLLOUT_CHARACTER = "stage2-train", 200, 2026120201, "ironclad"


def _entry_runs(rec: dict) -> tuple[int, int]:
    """The ``--runs FIRST:COUNT`` (or ``--runs=FIRST:COUNT``) the job's rendered entry argv names, exactly once."""
    found = cb._flag_values(rec["entry_argv"], ("--runs",))
    _need(len(found) == 1 and found[0][1] is not None,
          f"job {rec['job_id']}: its entry argv must name --runs FIRST:COUNT (or --runs=FIRST:COUNT) exactly once")
    try:
        return rb.parse_span(found[0][1], f"job {rec['job_id']} --runs")
    except ValueError as error:
        raise AdmissionRefused(str(error)) from None


def _require_rollout_role(rec: dict, scope: str) -> None:
    _require_job_role(rec, rb.ROLLOUT_KINDS[scope], scope)


def _require_job_role(rec: dict, expected: str, scope: str) -> None:
    """The job is a rendered ``expected`` job of its kind's pinned entry, registered with ``scope``."""
    jid = rec["job_id"]
    _need(rec["kind"] == expected, f"job {jid} is a {rec['kind']} job, not {expected}")
    _need(rec["entry"] == cb.KINDS[expected].entry, f"job {jid} ran {rec['entry']}, not {cb.KINDS[expected].entry}")
    _need(rec["scope"] == scope and rec["expect"]["scope"] == scope,
          f"job {jid} was registered with scope {rec['expect']['scope']}, not --scope {scope}")
    require_rendering(rec)


def _seeds(round_index: int, first: int, count: int) -> list[int]:
    """The scheduled ``stage2-train`` environment seeds of indices ``first:count`` (``full_run_entry``'s rule)."""
    from scripts.neural import full_run_entry

    return [full_run_entry.stage2_train_seed(ROLLOUT_CHARACTER, round_index, index)
            for index in range(first, first + count)]


def check_rollout_chunk(rec: dict, summary: dict, span: tuple[int, int], round_index: int, identity) -> None:
    """A batch member's attested chunk summary (``attested_chunk_summary`` has checked its epoch, round, parent and
    S1 checkpoint): complete, of exactly the job's ``--runs`` range with the scheduled seeds, a sampled
    ``stage2-train`` chunk on replica 200 with the rollout seed at the pinned Gym, and the declared search identity
    (``identity``; None: no ``search_*`` provenance at all)."""
    jid = rec["job_id"]
    provenance = summary["provenance"]
    panel = provenance.get("panel") if isinstance(provenance.get("panel"), dict) else {}
    first, count = span
    _need(summary.get("status", "complete") == "complete" and (summary.get("aggregates") or {}).get("runs") == count,
          f"job {jid}: its chunk summary is not a complete chunk of {count} runs")
    _need(provenance.get("runs") == [first, count],
          f"job {jid}: its chunk attests runs {provenance.get('runs')!r}, not its rendered --runs {first}:{count}")
    _need(provenance.get("gym_revision") == PINNED_CONTRACT.source_revision,
          f"job {jid}: its chunk was played on Gym {provenance.get('gym_revision')!r}, not the pinned "
          f"{PINNED_CONTRACT.source_revision}")
    _need(panel.get("name") == ROLLOUT_PANEL and panel.get("partition") == "train"
          and panel.get("replica") == ROLLOUT_REPLICA and type(panel.get("round")) is int
          and panel["round"] == round_index and provenance.get("partition") == "train",
          f"job {jid}: its chunk is not a {ROLLOUT_PANEL} chunk of round {round_index} on replica {ROLLOUT_REPLICA}")
    _need(provenance["stage2"].get("sample") is True, f"job {jid}: its chunk was not sampled")
    _need(provenance.get("character") == ROLLOUT_CHARACTER and provenance.get("seed") == ROLLOUT_SEED,
          f"job {jid}: its chunk is not the {ROLLOUT_CHARACTER} rollout with --seed {ROLLOUT_SEED}")
    _need(provenance.get("run_seeds") == _seeds(round_index, first, count),
          f"job {jid}: its chunk's run seeds are not the scheduled seeds of indices {first}:{count}")
    _check_chunk_identity(jid, provenance, identity, "batch")


def _check_chunk_identity(jid: str, provenance: dict, identity, what: str) -> None:
    """The chunk's six ``search_*`` provenance values are the declared search identity (None: it records none)."""
    try:
        played = rb.chunk_search_identity(provenance)
    except ValueError as error:
        raise AdmissionRefused(f"job {jid}: {error}") from None
    if identity is None:
        _need(played is None, f"job {jid}: its chunk records search provenance; the {what} was declared without "
                              "search (--search-identity none)")
        return
    _need(played is not None, f"job {jid}: its chunk records no search provenance; the {what} declares a search "
                              "identity")
    for key in rb.SEARCH_IDENTITY_KEYS:
        _need(played[key] == identity[key],
              f"job {jid}: its chunk's {key} {played[key]!r} is not the search identity's {identity[key]!r}")


# The last learner revision whose gameplay wrote no win counters (the Task 7 merge, the qualification's G_Q). Only
# batch evidence played at it or at one of its ancestors may lack the counters, and only on the recheck of an entry
# admitted before Task 8 (fix round 1): every new batch carries them.
PRE_COUNTER_REVISION = "0125d7595575639b59945e6246be791361b873a5"
WIN_COUNTERS_RECONCILED = "reconciled"


def predates_counters(revision: object) -> bool:
    """Whether learner ``revision`` is ``PRE_COUNTER_REVISION`` or one of its ancestors in this checkout's Git history
    (``git merge-base --is-ancestor``). Anything else (a later or unrelated commit, an unknown object, a malformed
    revision, no Git history) is False: the legacy path fails closed."""
    if not isinstance(revision, str) or _REVISION.match(revision) is None:
        return False
    try:
        done = subprocess.run(["git", "-C", str(_CHECKOUT), "merge-base", "--is-ancestor", revision,
                               PRE_COUNTER_REVISION], capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def check_win_counters(arm: dict, *, legacy: bool = False) -> str | None:
    """The win-counter reconciliation (spec §3 "Counters"; Task 8) of the completeness-checked ``arm``
    (``repin_determinism.load_arm``'s result): each run goes through the one shared check,
    ``win_counters.check_win_counters`` (C19; the PG loader runs the same one under ``floors+wins-v1``). Returns
    ``WIN_COUNTERS_RECONCILED`` once every run reconciles.

    A new batch must carry complete counter evidence whatever reward will train on it (A1 and A2 share a batch): a
    missing counter field anywhere is refused. Only ``legacy`` evidence (the recheck of a batch entry admitted before
    Task 8, whose jobs ran at a revision that predates the counters; ``_recheck_batch`` checks that) may carry none at
    all, which returns None: such a batch is not counter-reconciled, and only ``floors`` trains on it."""
    runs = arm["runs"]
    decisions = [arm["decisions"].get(run["run_id"], []) for run in runs]
    if not any(win_counters.counters_present(run, rows) for run, rows in zip(runs, decisions)):
        if legacy:
            return None
        raise AdmissionRefused("batch win counters: its rows carry no win counters; a new batch must carry complete "
                               "counter evidence (elites_won, bosses_won, bonus_fights on every run row, "
                               "elites_won_before and bosses_won_before on every decision row)")
    for run, rows in zip(runs, decisions):
        try:
            win_counters.check_win_counters(run, rows, arm["fights"].get(run["index"], []))
        except win_counters.WinCounterError as error:
            raise AdmissionRefused(f"batch win counters: {error}") from None
    return WIN_COUNTERS_RECONCILED


def _verified_reader(records: dict[str, dict], cache: dict | None = None):
    """``load_arm``'s ``read``: each chunk file reached from the trusted root (no-follow, nonblocking, regular) and
    required to have its job record's end digest. With ``cache`` (an arm's evidence pass), a file is read from disk
    once and its verified bytes are reused by every later parse."""
    def read(path: Path) -> bytes:
        if cache is not None and str(path) in cache:
            return cache[str(path)]
        output = Path(path).parent
        rec = records.get(str(output))
        _need(rec is not None, f"{path} is not a file of an admitted job's chunk")
        jid = rec["job_id"]
        relative = f"{output.relative_to(Path(rec['job_dir'])).as_posix()}/{Path(path).name}"
        digest = rec["end"]["digests"].get(relative)
        _need(digest is not None, f"job {jid}: its record digests no {relative}")
        try:
            fd, _ = ei._open_policy_directory(output, f"job {jid} chunk {output}")
            try:
                data = ei._read_leaf(fd, Path(path).name, f"job {jid} chunk {output}")
            finally:
                os.close(fd)
        except ei.NativeTrustError as error:
            raise AdmissionRefused(str(error)) from None
        _need(_sha256(data) == digest, f"job {jid}: its {relative} is not the file the supervisor digested")
        if cache is not None:
            cache[str(path)] = data
        return data
    return read


# The M1 spare of each production round schedule (spec §4 "Faults"): stage A's 64 chunks of 256 runs (``0:16384``,
# spare chunk 64, ``16384:256``) and stage B's 32 (``0:8192``, spare chunk 32, ``8192:256``). No other schedule has a
# spare, so no other batch admits a replacement.
SPARE_RANGES = MappingProxyType({(0, 16384): (16384, 256), (0, 8192): (8192, 256)})


def _effective_gameplay(rec: dict):
    """The failed job's entry argv as the gameplay entry itself parses it (``full_run_entry.build_parser``): the
    effective ``--panel``, ``--round``, ``--runs`` and stage-2 policy pin, whatever its registered ``expect`` says."""
    from scripts.neural import full_run_entry

    try:
        with contextlib.redirect_stderr(io.StringIO()):
            return full_run_entry.build_parser().parse_args(list(rec["entry_argv"]))
    except SystemExit:
        raise AdmissionRefused(f"job {rec['job_id']}: its entry argv does not parse as a gameplay command") from None


def _replacement_ranges(replaces, *, scope: str, schedule: range, round_index: int, parent_sha: str, g_run: str,
                        entries, loaded, seq=None) -> list[tuple[str, str, tuple, tuple]]:
    """The batch's replacement (spec §4 "Faults"), bound to this batch's booking: at most one, in a production batch
    whose schedule has a predeclared spare (``SPARE_RANGES``: a failed smoke or qualification rollout, or a second
    failure, is a STOP). The old job is a rollout of the scope that ended without success, registered (``expect``) and
    actually rendered (its effective argv: panel, ``--round``, ``--runs`` and the stage-2 policy pin) for this batch's
    round and parent, at the authorized revision ``g_run``, playing one spare-sized range inside the schedule, and it
    justifies no other entry's replacement (``seq``: the entry being rechecked, if any). The spare is in the old job's
    lane and plays exactly the schedule's predeclared spare range. (``_batch_evidence`` binds the kept jobs to the same
    lane.) ``loaded`` holds each record's one parsed snapshot."""
    _need(len(replaces) <= 1, f"a batch replaces at most one failed chunk, not {len(replaces)}: a second failure in a "
                              "round is a STOP")
    out = []
    for old, new in replaces:
        _need(scope == "production", f"a failed {scope} rollout ({old}) is a STOP: only a production batch replaces a "
                                     "failed chunk by its spare")
        spare = SPARE_RANGES.get((schedule.start, len(schedule)))
        _need(spare is not None, f"schedule {schedule.start}:{len(schedule)} has no predeclared spare (only "
                                 f"{', '.join(f'{f}:{c}' for f, c in SPARE_RANGES)}): its failed chunk is a STOP")
        for entry in entries:
            if seq is not None and entry.get("seq") == seq:
                continue
            _need(old not in entry_jobs(entry) and all(
                old not in (pair.get("old"), pair.get("new")) for pair in entry.get("replaced") or ()),
                f"failed job {old} is already cited by registry entry seq {entry['seq']}; a failure record justifies "
                "one replacement in one batch")
        rec, _ = loaded[old]
        _require_rollout_role(rec, scope)
        end = rec["end"]
        _need(rec["phase"] == "ended" and isinstance(end, dict), f"replaced job {old} has not ended")
        _need(not (end["status"] == "success" or end["runner_success"] is True),
              f"replaced job {old} succeeded; only a failed chunk is replaced by a spare")
        expect, revision = rec["expect"], rec["revision"]
        _need(type(expect.get("round")) is int and expect["round"] == round_index
              and expect.get("parent_sha256") == parent_sha,
              f"replaced job {old} was registered for round {expect.get('round')!r} and parent "
              f"{expect.get('parent_sha256')!r}, not this batch's round {round_index} and parent {parent_sha}")
        _need(isinstance(revision, dict) and revision.get("head") == g_run and revision.get("dirty") == [],
              f"replaced job {old} was registered at {revision!r}, not clean at the batch's revision {g_run}")
        played = _effective_gameplay(rec)
        pin = getattr(played.noncombat_player, "summary_sha256", None)
        _need(played.panel == ROLLOUT_PANEL and played.round == round_index and pin == parent_sha,
              f"replaced job {old} actually rendered --panel {played.panel} --round {played.round} with policy pin "
              f"{pin!r}, not this batch's {ROLLOUT_PANEL} round {round_index} with parent {parent_sha}")
        old_first, old_count = _entry_runs(rec)
        _need(tuple(played.runs) == (old_first, old_count),
              f"replaced job {old}: its effective --runs {played.runs} is not {old_first}:{old_count}")
        _need(schedule.start <= old_first and old_first + old_count <= schedule.stop,
              f"replaced job {old} plays {old_first}:{old_count}, outside the schedule "
              f"{schedule.start}:{len(schedule)}")
        _need(old_count == spare[1], f"replaced job {old} plays {old_count} runs, not the {spare[1]} runs of the "
                                     f"schedule's spare chunk {spare[0]}:{spare[1]}")
        new_rec, _ = loaded[new]
        new_first, new_count = _entry_runs(new_rec)
        _need((new_first, new_count) == spare,
              f"spare {new} plays {new_first}:{new_count}, not the predeclared spare {spare[0]}:{spare[1]} of schedule "
              f"{schedule.start}:{len(schedule)}: a spare's indices are fresh, outside the schedule, immediately "
              "after it (the failed range is never replayed)")
        _need(new_rec["lane"] == rec["lane"],
              f"spare {new} ran in lane {new_rec['lane']}, not lane {rec['lane']} of the failed job {old}")
        out.append((old, new, (old_first, old_count), (new_first, new_count)))
    return out


def _batch_evidence(*, scope: str, round_index: int, parent_sha: str, scheduled: tuple[int, int], identity, jobs,
                    replaces, g_run: str, epoch: str, combat_checkpoint_sha256: str, entries, loaded,
                    seq=None, legacy: bool = False) -> dict:
    """Every check a batch's host evidence must pass (spec §3), shared by ``admit-batch`` and the host recheck of an
    admitted batch, so a recheck re-derives the entry rather than trusting its claims. ``loaded`` is each cited
    record's one parsed snapshot (``_load_once``: every job and the replaced job); nothing here reopens a record.
    Returns the evidence: ``records``, ``record_shas``, ``spans``, ``ordered`` jobs, ``replaced`` and ``index_set``."""
    first, count = scheduled
    schedule = range(first, first + count)
    for old, new in replaces:
        _need(old not in jobs, f"job {old} is both replaced and cited in --jobs")
        _need(new in jobs, f"spare {new} is not one of --jobs")
    replaced = _replacement_ranges(replaces, scope=scope, schedule=schedule, round_index=round_index,
                                   parent_sha=parent_sha, g_run=g_run, entries=entries, loaded=loaded, seq=seq)
    # One round's booking is one lane (fix round 3): every job, kept or spare, and the failed job it replaces ran in
    # the same lane, in every scope (the plan books r9, <arm>-r$k, b-r$k; smoke and qualification are one lane too),
    # so the lane's censor and CPU checks (C11) covered every chunk of the batch.
    lanes = {loaded[jid][0]["lane"] for jid in jobs}
    _need(len(lanes) == 1, f"the batch's jobs ran in lanes {sorted(map(str, lanes))}; a batch is one round's booking "
                           "and its jobs run in one lane")
    if replaced:
        old = replaced[0][0]
        old_lane = loaded[old][0]["lane"]
        _need(lanes == {old_lane}, f"the batch's jobs ran in lane {next(iter(lanes))}, not lane {old_lane} of the "
                                   f"round's booking (its failed job {old})")
    records, record_shas, spans = {}, {}, {}
    for jid in jobs:
        rec, record_sha = loaded[jid]
        _require_rollout_role(rec, scope)
        require_success(rec, g_run=g_run)
        require_designated_output(rec)
        require_current_digests(rec)
        summary = attested_chunk_summary(rec, round_index=round_index, parent_sha256=parent_sha, rules_epoch=epoch,
                                         combat_checkpoint_sha256=combat_checkpoint_sha256)
        spans[jid] = _entry_runs(rec)
        check_rollout_chunk(rec, summary, spans[jid], round_index, identity)
        records[jid], record_shas[jid] = rec, record_sha
    # The expected index set: the schedule, minus the failed job's range, plus its spare's fresh range.
    expected = set(schedule)
    for _, _, (old_first, old_count), (new_first, new_count) in replaced:
        expected -= set(range(old_first, old_first + old_count))
        expected |= set(range(new_first, new_first + new_count))
    index_set = rb.merge_spans((index, 1) for index in expected)
    _need(len(expected) == count, f"the expected index set holds {len(expected)} runs, not the {count} scheduled")
    _need(rb.tiles(spans.values(), index_set),
          f"the jobs' --runs ranges {sorted(spans.values())} do not tile the expected index set {index_set}")
    if legacy:
        _need(predates_counters(g_run),
              f"registry entry seq {seq} records no win_counters (a pre-Task-8 batch entry), but its jobs ran at "
              f"{g_run!r}, which is not {PRE_COUNTER_REVISION} or one of its ancestors: only pre-Task-8 evidence "
              "may lack the counters")
    # Completeness, on bytes read through the trusted root and checked against each record's digests.
    ordered = sorted(jobs, key=lambda jid: spans[jid])
    outputs = {rec["entry_output"]: rec for rec in records.values()}
    try:
        arm = completeness.load_arm("batch", [Path(records[jid]["entry_output"]) for jid in ordered], seeds=True,
                                    read=_verified_reader(outputs))
    except completeness.DeterminismError as error:
        raise AdmissionRefused(str(error)) from None
    counters = check_win_counters(arm, legacy=legacy)
    return {"records": records, "record_shas": record_shas, "spans": spans, "ordered": ordered,
            "win_counters": counters,
            "replaced": replaced, "index_set": index_set}


def admit_batch(*, scope: str, round_index: int, parent_sha: str, scheduled: tuple[int, int], search_identity,
                jobs, replaces=(), g_run: str) -> dict:
    """Admit the rollout batch of host jobs ``jobs`` (spec §3 "Rollout batches"); returns the appended entry.

    ``scheduled`` is ``(FIRST, COUNT)``; ``search_identity`` is None (no search) or the six-value identity, whose
    ``search_config_sha256`` must be ``SCFG``; ``replaces`` lists ``(J_OLD, J_NEW)``: a failed job and the spare that
    replaces it. Everything is checked on the host, under the registry lock, before the entry is appended."""
    _need(scope in ei.SCOPES, f"--scope must be one of {', '.join(ei.SCOPES)}")
    _need(type(round_index) is int and 0 <= round_index < 64, "--round must be an integer in [0, 64)")
    _need(ei._is_sha256(parent_sha), "--parent-sha must be a lowercase SHA-256")
    _need(isinstance(g_run, str) and _REVISION.match(g_run) is not None, "--g-run must be a 40-hex revision")
    first, count = scheduled
    _need(type(first) is int and type(count) is int and first >= 0 and count >= 1,
          "--scheduled must be FIRST:COUNT with COUNT >= 1")
    identity = None
    if search_identity is not None:
        try:
            identity = rb.parse_search_identity(rb.canonical_json(dict(search_identity)), "--search-identity")
        except (TypeError, ValueError) as error:
            raise AdmissionRefused(str(error)) from None
    jobs, replaces = list(jobs), [tuple(pair) for pair in replaces]
    _need(bool(jobs) and len(set(jobs)) == len(jobs), "--jobs must name distinct jobs")
    _need(len(replaces) <= 1, f"a batch replaces at most one failed chunk, not {len(replaces)}: a second failure in a "
                              "round is a STOP")
    for old, new in replaces:
        _need(old not in jobs, f"job {old} is both replaced and cited in --jobs")
        _need(new in jobs, f"spare {new} is not one of --jobs")
    epoch = registry_epoch()
    s1ck = ei.PINNED_IMPORTS["s1"]["target_checkpoint_sha256"]
    state_directory()
    with registry_lock(epoch):
        try:
            entries = ei.registry_entries(epoch)
        except ei.NativeTrustError as error:
            raise AdmissionRefused(str(error)) from None
        loaded = _load_once([*jobs, *(old for old, _ in replaces)])
        for jid in jobs:  # a job is admitted once
            _, record_sha = loaded[jid]
            for entry in entries:
                cited = entry_jobs(entry)
                _need(jid not in cited and record_sha not in cited.values(),
                      f"job {jid} is already admitted (registry entry seq {entry['seq']})")
        evidence = _batch_evidence(scope=scope, round_index=round_index, parent_sha=parent_sha,
                                   scheduled=(first, count), identity=identity, jobs=jobs, replaces=replaces,
                                   g_run=g_run, epoch=epoch, combat_checkpoint_sha256=s1ck, entries=entries,
                                   loaded=loaded)
        ordered, records = evidence["ordered"], evidence["records"]
        return _append_locked(epoch, {
            "kind": "batch", "scope": scope, "round": round_index, "parent_sha256": parent_sha, "rules_epoch": epoch,
            "combat_checkpoint_sha256": s1ck, "search_identity": identity,
            "scheduled": {"first": first, "count": count},
            "replaced": [{"old": old, "new": new} for old, new, _, _ in evidence["replaced"]],
            "index_set": evidence["index_set"], "jobs": ordered,
            "digests": {jid: records[jid]["end"]["digests"] for jid in ordered},
            "job_record_sha256s": {jid: evidence["record_shas"][jid] for jid in ordered},
            "win_counters": evidence["win_counters"]})


# -- admit-policy ------------------------------------------------------------------------------------------------

def admit_policy(*, job: str, batch_seq: int, config_sha: str, scope: str, g_run: str) -> dict:
    """Admit the PG output of host job ``job`` (spec §1 "Admission"); returns the appended entry."""
    _need(scope in ei.SCOPES, f"--scope must be one of {', '.join(ei.SCOPES)}")
    _need(type(batch_seq) is int and batch_seq >= 1, "--batch-seq must be a positive registry sequence number")
    _need(ei._is_sha256(config_sha), "--config-sha must be a lowercase SHA-256")
    _need(isinstance(g_run, str) and _REVISION.match(g_run) is not None, "--g-run must be a 40-hex revision")
    epoch = registry_epoch()
    state_directory()  # the trust root: the supervisor's host state, outside the repository
    with registry_lock(epoch):
        try:
            entries = ei.registry_entries(epoch)
        except ei.NativeTrustError as error:
            raise AdmissionRefused(str(error)) from None
        rec, record_sha = load_job(job)
        for entry in entries:  # a job is admitted once, whatever else changed since (a replaced round, a new batch)
            cited = entry_jobs(entry)
            _need(job not in cited and record_sha not in cited.values(),
                  f"job {job} is already admitted (registry entry seq {entry['seq']})")
        expected_kind = PG_KINDS[scope]
        _need(rec["kind"] == expected_kind, f"job {job} is a {rec['kind']} job, not {expected_kind}")
        _need(rec["entry"] == cb.KINDS[expected_kind].entry, f"job {job} ran {rec['entry']}, not "
                                                              f"{cb.KINDS[expected_kind].entry}")
        _need(rec["scope"] == scope and rec["expect"]["scope"] == scope,
              f"job {job} was registered with scope {rec['expect']['scope']}, not --scope {scope}")
        require_rendering(rec)
        require_success(rec, g_run=g_run)
        designated, relative = require_designated_output(rec)
        current = require_current_digests(rec)
        digests = _output_digests(rec)
        for name in (ei.SUMMARY, ei.RUN_POLICY_CONFIG, ei.RUN_POLICY_VOCAB, ei.RUN_POLICY_CHECKPOINT):
            _need(name in digests, f"job {job}: its output has no {name}")
        summary_bytes, summary = read_output_summary(designated, digests, job)
        summary_sha = _sha256(summary_bytes)
        _need(summary_sha == current[f"{Path(rec['entry_output']).name}/{ei.SUMMARY}"],
              f"job {job}: its summary changed after the job ended")
        _need(summary.get("rules_epoch") == epoch, f"job {job}: its summary is from rules epoch "
                                                   f"{summary.get('rules_epoch')!r}, not {epoch}")
        _need(summary.get("architecture") == "run-policy-arch-v4" and summary.get("status") == "complete",
              f"job {job}: its summary is not a complete arch-v4 run policy")
        _need(summary.get("chosen", {}).get("checkpoint") == ei.RUN_POLICY_CHECKPOINT,
              f"job {job}: its summary does not choose {ei.RUN_POLICY_CHECKPOINT}")
        hashes = summary.get("hashes") or {}
        for name, key in ((ei.RUN_POLICY_CONFIG, "config_sha256"), (ei.RUN_POLICY_VOCAB, "vocab_sha256"),
                          (ei.RUN_POLICY_CHECKPOINT, "checkpoint_sha256")):
            _need(hashes.get(key) == digests[name], f"job {job}: its summary's {key} is not the digest of {name}")
        parents, provenance = summary.get("parents"), summary.get("provenance")
        _need(isinstance(parents, dict) and isinstance(provenance, dict), f"job {job}: its summary lacks parents or "
                                                                          "provenance")
        psha = ei.PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]
        _need(parents.get("reference_summary_sha256") == psha,
              f"job {job}: its reference is {parents.get('reference_summary_sha256')!r}, not PSHA {psha}")
        parent = parents.get("parent_summary_sha256")
        _need(ei._is_sha256(parent), f"job {job}: its summary names no parent SHA-256")
        round_index = provenance.get("round")
        _need(type(round_index) is int and round_index >= 0, f"job {job}: its summary records no round")
        _need(type(provenance.get("batch_seq")) is int and provenance["batch_seq"] == batch_seq,
              f"job {job}: its summary's provenance.batch_seq is {provenance.get('batch_seq')!r}, not {batch_seq}")
        _need(provenance.get("input_config_sha256") == config_sha,
              f"job {job}: its summary's provenance.input_config_sha256 is not --config-sha {config_sha}")
        reward = provenance.get("reward")
        _need(type(reward) is str and reward in win_counters.REWARD_VARIANTS,
              f"job {job}: its summary's provenance.reward is {reward!r}, not one of "
              f"{sorted(win_counters.REWARD_VARIANTS)}")
        # The batch: entry --batch-seq, a batch of this scope, round and parent, rechecked against its host records.
        _need(batch_seq <= len(entries), f"registry entry {batch_seq} does not exist")
        batch = entries[batch_seq - 1]
        _need(batch["kind"] == "batch", f"registry entry {batch_seq} is a {batch['kind']} entry, not a batch")
        _need(batch["scope"] == scope, f"batch {batch_seq} has scope {batch['scope']}, not --scope {scope}")
        _need(provenance.get("search_identity") == batch["search_identity"],
              f"job {job}: its summary's provenance.search_identity is not batch {batch_seq}'s")
        _need(batch["rules_epoch"] == epoch and batch["round"] == round_index and batch["parent_sha256"] == parent,
              f"batch {batch_seq} (round {batch['round']}, parent {batch['parent_sha256']}) is not the update's "
              f"inputs (round {round_index}, parent {parent})")
        checked: dict = {}  # this admission's rechecked batches: each is read at most once (fix round 2)
        recheck_entry(batch, entries, checked=checked)
        # The parent: the pinned import (base role) or an admitted policy whose lineage is production.
        if parent == psha:
            depth = 1
        else:
            found = [entry for entry in entries
                     if entry["kind"] in ei.POLICY_ENTRY_KINDS and entry["digests"][ei.SUMMARY] == parent]
            _need(len(found) == 1, f"job {job}: parent {parent} is not admitted (and is not the pinned import)")
            _need(found[0]["scope"] == "production",
                  f"job {job}: parent {parent} has scope {found[0]['scope']}; a parent is a production entry or a "
                  "base role")
            try:
                chain = ei.policy_lineage(found[0], entries, what=f"parent {parent}")
            except ei.NativeTrustError as error:
                raise AdmissionRefused(str(error)) from None
            for ancestor in chain:
                recheck_entry(ancestor, entries, checked=checked)
            # The variant lineage (spec §3): a run-policy parent was trained under this variant; a boss-init (a base
            # role, like the pinned import) carries none.
            _need(found[0]["kind"] != "run-policy" or found[0].get("reward") == reward,
                  f"job {job}: parent {parent} was trained under reward {found[0].get('reward')!r}, not {reward!r}")
            depth = found[0]["depth"] + 1
            _need(depth <= ei.MAX_LINEAGE_DEPTH, f"job {job}: its lineage would be deeper than "
                                                 f"{ei.MAX_LINEAGE_DEPTH}")
        effective = require_pg_inputs(rec, parent=parent, batch_seq=batch_seq, config_sha=config_sha,
                                      round_index=round_index, epoch=epoch, entries=entries,
                                      search_identity=batch["search_identity"], scope=scope)
        require_reward_binding(f"job {job}", effective=effective, claimed=reward, batch=batch, batch_seq=batch_seq)
        require_unadmitted(entries, job, record_sha, relative, summary_sha)
        return _append_locked(epoch, {
            "kind": "run-policy", "scope": scope, "job": job, "path": relative, "digests": digests,
            "job_record_sha256": record_sha, "parent_sha256": parent, "depth": depth, "round": round_index,
            "reward": reward,
            "inputs": {"batch_seq": batch_seq, "config_sha256": config_sha, "g_run": g_run}})


# -- the native student (DISTILL-10X M2) ----------------------------------------------------------------------------

# The job kind a native student is trained by, and the trainer's summary schema (``distill_train_entry``).
STUDENT_JOB_KIND = "distill-train"
TRAIN_SUMMARY_SCHEMA = "spire-learn-distill-train-summary-v1"


def student_evidence(*, job: str, g_run: str, config_sha: str, dataset_sha: str) -> dict:
    """The evidence a native student entry rests on, checked from host job ``job``'s record alone; returns the entry
    fields it derives (without ``seq``/``prev_sha256``). No uniqueness test and no write (``append_student`` does
    those).

    The job is a rendered production ``distill-train`` record, successful at ``g_run``, with its designated output
    unchanged since it ended. Its summary (read once, the recorded digest) is a complete trainer summary attesting the
    bytes the trainer consumed: ``run_metadata.config_file_sha256 == config_sha``, a pinned native student config
    (``epoch_import.NATIVE_STUDENT_CONFIGS``); ``provenance.dataset_manifest_sha256 == dataset_sha``; and
    ``init_student.checkpoint_sha256`` is the S1 import's. The checkpoint its ``chosen.checkpoint`` basename names has
    its files (``metadata.json`` and ``model.pt`` among them) in the record digests."""
    _need(ei._is_sha256(config_sha) and config_sha in ei.NATIVE_STUDENT_CONFIGS,
          f"config SHA-256 {config_sha!r} is not a pinned native student config "
          f"({', '.join(sorted(ei.NATIVE_STUDENT_CONFIGS))})")
    _need(ei._is_sha256(dataset_sha), "the dataset SHA-256 must be a lowercase SHA-256")
    _need(isinstance(g_run, str) and _REVISION.match(g_run) is not None, "--g-run must be a 40-hex revision")
    state_directory()  # the trust root: the supervisor's host state, outside the repository
    rec, record_sha = load_job(job)
    _require_job_role(rec, STUDENT_JOB_KIND, "production")
    require_success(rec, g_run=g_run)
    designated, relative = require_designated_output(rec)
    require_current_digests(rec)
    digests = _output_digests(rec)
    _need(ei.SUMMARY in digests, f"job {job}: its output has no {ei.SUMMARY}")
    _, summary = read_output_summary(designated, digests, job)
    _need(summary.get("schema") == TRAIN_SUMMARY_SCHEMA and summary.get("status") == "complete",
          f"job {job}: its summary is not a complete {TRAIN_SUMMARY_SCHEMA} summary")
    run_metadata, provenance, init = (summary.get(key) for key in ("run_metadata", "provenance", "init_student"))
    found = run_metadata.get("config_file_sha256") if isinstance(run_metadata, dict) else None
    _need(found == config_sha, f"job {job}: its summary's run_metadata.config_file_sha256 is {found!r}, not the pinned "
                               f"config {config_sha}")
    found = provenance.get("dataset_manifest_sha256") if isinstance(provenance, dict) else None
    _need(found == dataset_sha, f"job {job}: its summary's provenance.dataset_manifest_sha256 is {found!r}, not the "
                                f"dataset {dataset_sha}")
    s1ck = ei.PINNED_IMPORTS["s1"]["target_checkpoint_sha256"]
    found = init.get("checkpoint_sha256") if isinstance(init, dict) else None
    _need(found == s1ck, f"job {job}: its summary's init_student.checkpoint_sha256 is {found!r}, not the S1 import's "
                         f"{s1ck}")
    chosen = ei.student_chosen_name(summary)
    _need(chosen is not None, f"job {job}: its summary chooses no plain checkpoint directory")
    prefix = f"{chosen}/"
    files = {name: digest for name, digest in digests.items() if name.startswith(prefix)}
    _need({f"{prefix}metadata.json", f"{prefix}model.pt"} <= set(files)
          and all("/" not in name[len(prefix):] for name in files),
          f"job {job}: its chosen checkpoint {chosen}'s files are not in the record digests")
    return {"kind": "student", "scope": "production", "job": job, "path": relative,
            "digests": {ei.SUMMARY: digests[ei.SUMMARY], **dict(sorted(files.items()))},
            "job_record_sha256": record_sha, "parent_sha256": s1ck,
            "inputs": {"config_sha256": config_sha, "dataset_sha256": dataset_sha, "g_run": g_run}}


def append_student(fields: dict) -> int:
    """Append a ``student`` entry (``student_evidence``'s fields) and return its seq. Under the registry lock the
    verified chain is reread and ``require_unadmitted`` refuses a job, record, path or summary already in any entry;
    the absence check and the append share that one lock."""
    expected = ei.STUDENT_ENTRY_FIELDS - {"seq", "prev_sha256"}
    _need(isinstance(fields, dict) and fields.get("kind") == "student" and set(fields) == expected,
          f"a student entry to append has exactly {sorted(expected)}, with kind student")
    _need(isinstance(fields["digests"], dict), "a student entry's digests is a mapping")
    epoch = registry_epoch()
    with registry_lock(epoch):
        try:
            entries = ei.registry_entries(epoch)
        except ei.NativeTrustError as error:
            raise AdmissionRefused(str(error)) from None
        require_unadmitted(entries, fields["job"], fields["job_record_sha256"], fields["path"],
                           fields["digests"].get(ei.SUMMARY))
        try:
            return _append_locked(epoch, dict(fields))["seq"]
        except ei.NativeTrustError as error:
            raise AdmissionRefused(f"the student entry does not verify: {error}") from None


# -- admit-arm and the admitted-arm reader (Task 9, spec §6) -------------------------------------------------------

# The job kind of each evaluation panel's chunks; the panel's research seed and size are ``run_gates.GATE_PANEL``'s.
ARM_KINDS = MappingProxyType({"selection-256": "selection-chunk", "final-512": "final-chunk"})
ARM_CHARACTER = "ironclad"
ARM_FIGHT_OUTCOMES = ("victory", "death", "escaped", "censored")
# The producer's fight kinds (``full_run_entry.FIGHT_KINDS`` values, and ``other`` for a non-fight room).
ARM_FIGHT_KINDS = ("hallway", "elite", "boss", "event", "other")


def arm_panels() -> dict[str, tuple[int, int]]:
    """``{panel: (research seed, runs)}`` of the evaluation panels: ``run_gates.GATE_PANEL`` (``selection-256`` with
    ``R3_SEED`` and 256 runs, ``final-512`` with ``S2_FINAL_SEED`` and 512)."""
    from scripts.neural import run_gates

    return {panel: (seed, runs) for panel, seed, runs in run_gates.GATE_PANEL.values()}


@dataclass(frozen=True)
class ArmEvidence:
    """An admitted arm as the gate reads it (``load_admitted_arm``): its entry, rechecked against the host records,
    and its chunks' bytes, each file read once and checked against its record's digest.

    ``chunks`` holds ``(chunk directory, summary, run rows)`` in index order; ``runs`` every run row in index order;
    ``fights`` the fight rows by run index. ``revision`` is the learner revision every job ran at."""

    seq: int
    entry: Mapping
    panel: str
    policy_sha256: str
    policy_round: int
    search_identity: dict | None
    revision: str
    jobs: tuple
    chunks: tuple
    runs: tuple
    fights: Mapping


def check_arm_chunk(rec: dict, summary: dict, span: tuple[int, int], *, panel: str, policy_sha: str, identity,
                    g_run: str) -> int:
    """An evaluation job's attested chunk summary (``attested_chunk_summary`` has checked its epoch, panel round 0,
    policy and S1 checkpoint) and its effective argv: a complete ``panel`` chunk of exactly the job's rendered
    ``--runs`` with the panel's scheduled seeds and identity, played argmax by ``policy_sha`` with the panel's research
    seed on the pinned Gym at the clean learner ``g_run``, with the declared search identity (None: no ``search_*``
    provenance). Returns the chunk's ``stage2.policy_round``."""
    from scripts.neural import full_run_entry as full

    jid = rec["job_id"]
    seed, _ = arm_panels()[panel]
    provenance = summary["provenance"]
    stage2 = provenance["stage2"]
    block = provenance.get("panel") if isinstance(provenance.get("panel"), dict) else {}
    learner = provenance.get("learner") if isinstance(provenance.get("learner"), dict) else {}
    first, count = span
    aggregates = summary.get("aggregates")
    _need(summary.get("status", "complete") == "complete" and isinstance(aggregates, dict)
          and aggregates.get("runs") == count, f"job {jid}: its chunk summary is not a complete chunk of {count} runs "
                                               "(an aggregates object whose runs is the count)")
    _need(provenance.get("runs") == [first, count],
          f"job {jid}: its chunk attests runs {provenance.get('runs')!r}, not its rendered --runs {first}:{count}")
    _need(provenance.get("gym_revision") == PINNED_CONTRACT.source_revision,
          f"job {jid}: its chunk was played on Gym {provenance.get('gym_revision')!r}, not the pinned "
          f"{PINNED_CONTRACT.source_revision}")
    _need(block.get("name") == panel and provenance.get("partition") == full.panel_partition(panel)
          and provenance.get("smoke") is False and block.get("identity") == full.panel_identity(panel, ARM_CHARACTER),
          f"job {jid}: its chunk is not a {panel} panel chunk (panel {block.get('name')!r}, partition "
          f"{provenance.get('partition')!r})")
    _need(provenance.get("character") == ARM_CHARACTER and provenance.get("seed") == seed
          and stage2.get("research_seed") == seed,
          f"job {jid}: its chunk is not the {ARM_CHARACTER} {panel} play with research seed {seed} (seed "
          f"{provenance.get('seed')!r})")
    _need(provenance.get("run_seeds") == [full.run_seed(index, panel=panel, character=ARM_CHARACTER)
                                          for index in range(first, first + count)],
          f"job {jid}: its chunk's run seeds are not {panel}'s seeds of indices {first}:{count}")
    _need(stage2.get("sample") is False, f"job {jid}: its chunk was not played argmax (stage2.sample "
                                         f"{stage2.get('sample')!r})")
    _need(learner.get("revision") == g_run and learner.get("dirty") is False,
          f"job {jid}: its chunk records learner {learner.get('revision')!r} (dirty {learner.get('dirty')!r}), not "
          f"the clean revision {g_run} the job ran at")
    _check_chunk_identity(jid, provenance, identity, "arm")
    policy_round = stage2.get("policy_round")
    _need(type(policy_round) is int and policy_round >= 0,
          f"job {jid}: its chunk records no policy round (stage2.policy_round {policy_round!r})")
    # What the job was asked to play (its effective argv, as the gameplay entry itself parses it).
    played = _effective_gameplay(rec)
    spec = played.noncombat_player
    _need(played.panel == panel and tuple(played.runs) == span and played.seed == seed,
          f"job {jid}: it rendered --panel {played.panel} --runs {played.runs} --seed {played.seed}, not {panel} "
          f"{first}:{count} with seed {seed}")
    _need(getattr(spec, "kind", None) == "stage2" and spec.summary_sha256 == policy_sha and spec.sample is False
          and played.policy_scope == "production",
          f"job {jid}: it rendered a non-combat player other than the argmax production stage-2 policy {policy_sha}")
    _need((played.search_player is None) == (identity is None),
          f"job {jid}: its rendered --search-player {played.search_player!r} is not the arm's search identity")
    return policy_round


def check_arm_completeness(arm: dict) -> None:
    """Spec §6's completeness rules on top of ``repin_determinism.load_arm`` (which has checked that each chunk's run
    rows are its recorded runs and seeds, that run indices and IDs are unique, that every fight row belongs to a run
    of its own chunk, and that each run's fight rows are exactly ``<run_id>/fight-000`` onwards, ``fights`` of them):

    - each chunk's ``aggregates`` is an object whose ``runs`` is its run-row count;
    - each run's ``act_reached`` is an int from 1 to 4, and its public ``act_bosses`` maps act numbers to boss ids
      (text), so the Act 2 assignment is text or absent;
    - every fight row carries the producer's labels: ``act`` an int from 1 to 4, ``kind`` one of ``ARM_FIGHT_KINDS``
      (``full_run_entry.FIGHT_KINDS``' values and ``other``), ``encounter`` text or null, and an outcome in
      ``ARM_FIGHT_OUTCOMES`` (fix round 1: a damaged label is refused, never silently dropped from a criterion);
    - each run's ``fight_outcomes`` is its fight rows' histogram;
    - the censor evidence agrees (``check_run_censor``)."""
    for directory, summary in arm["summaries"]:
        recorded = summary["provenance"]["runs"]
        aggregates = summary.get("aggregates")
        _need(isinstance(aggregates, dict) and aggregates.get("runs") == recorded[1],
              f"arm chunk {directory}: its aggregates are not an object whose runs is its {recorded[1]} run rows")
    for run in arm["runs"]:
        where = f"run {run['index']} ({run['run_id']})"
        act = run.get("act_reached")
        _need(type(act) is int and 1 <= act <= 4, f"{where}: act_reached {act!r} is not an integer from 1 to 4")
        bosses = run.get("act_bosses")
        _need(isinstance(bosses, dict) and all(type(key) is str and type(value) is str
                                               for key, value in bosses.items()),
              f"{where}: act_bosses {bosses!r} is not an object of act numbers to boss ids (text)")
        fights = arm["fights"].get(run["index"], ())
        for fight in fights:
            label = f"{where} fight {fight.get('case_id')!r}"
            _need(type(fight.get("act")) is int and 1 <= fight["act"] <= 4,
                  f"{label}: act {fight.get('act')!r} is not an integer from 1 to 4")
            _need(type(fight.get("kind")) is str and fight["kind"] in ARM_FIGHT_KINDS,
                  f"{label}: kind {fight.get('kind')!r} is not one of {list(ARM_FIGHT_KINDS)}")
            _need(fight.get("encounter") is None or type(fight["encounter"]) is str,
                  f"{label}: encounter {fight.get('encounter')!r} is not text or null")
        outcomes = [row.get("outcome") for row in fights]
        unknown = sorted({str(outcome) for outcome in outcomes if outcome not in ARM_FIGHT_OUTCOMES})
        _need(not unknown, f"{where}: fight outcome(s) {unknown} are not in {list(ARM_FIGHT_OUTCOMES)}")
        recorded = run.get("fight_outcomes")
        _need(isinstance(recorded, dict) and all(type(n) is int for n in recorded.values())
              and recorded == dict(Counter(outcomes)),
              f"{where}: its fight_outcomes {recorded!r} are not its fight rows' outcomes {dict(Counter(outcomes))}")
        check_run_censor(where, run, fights)


def check_run_censor(where: str, run: dict, fights) -> None:
    """A run's censor evidence agrees (fix round 1; ``full_run_entry.play_run``'s contract):

    - ``censored`` is a boolean; an uncensored run has no ``censor_reason`` and no censored fight;
    - a censored run's reason is a cap (``censor.CAP_CENSOR_REASONS``) or a fault censor
      (``censor.FAULT_CENSOR_REASONS``) whose ``censor_detail`` passes ``censor.detail_key``;
    - a fight is ``censored`` exactly when it records a ``censor_reason``; a censored run has at most one censored
      fight, its last, with the run's reason; a ``turn_cap`` or ``fight_cap`` (always inside a fight) has one; a
      ``run_cap`` or fault censor outside combat has none."""
    from spire_learn.neural import censor

    flag, reason = run.get("censored"), run.get("censor_reason")
    _need(type(flag) is bool, f"{where}: censored {flag!r} is not a boolean")
    for fight in fights:
        _need((fight.get("outcome") == "censored") == (fight.get("censor_reason") is not None),
              f"{where} fight {fight.get('case_id')!r}: outcome {fight.get('outcome')!r} and censor_reason "
              f"{fight.get('censor_reason')!r} disagree")
    censored = [index for index, fight in enumerate(fights) if fight.get("outcome") == "censored"]
    if not flag:
        _need(reason is None and not censored,
              f"{where}: an uncensored run records censor_reason {reason!r} and {len(censored)} censored fight(s)")
        return
    _need(reason in censor.CAP_CENSOR_REASONS + censor.FAULT_CENSOR_REASONS,
          f"{where}: a censored run records no recognised censor_reason ({reason!r})")
    if reason in censor.FAULT_CENSOR_REASONS:
        try:
            censor.detail_key(reason, run.get("censor_detail"))
        except ValueError:
            raise AdmissionRefused(f"{where}: its {reason} censor has no valid censor_detail") from None
    _need(len(censored) <= 1 and (not censored or censored[0] == len(fights) - 1),
          f"{where}: a censored run's censored fight is its last and only one (got positions {censored})")
    if censored:
        found = fights[censored[0]].get("censor_reason")
        _need(found == reason, f"{where}: its censored fight records {found!r}, not the run's {reason!r}")
    _need(reason not in ("turn_cap", "fight_cap") or censored,
          f"{where}: a {reason} censor ends a fight, but no fight of the run is censored")


def _arm_evidence(*, panel: str, policy_sha: str, identity, jobs, loaded, g_run: str, current: bool) -> dict:
    """Every check an arm's host evidence must pass (spec §6), shared by ``admit-arm`` and the gate's reader, so the
    reader re-derives the entry rather than trusting it. ``loaded`` is each job's one parsed record (``_load_once``).
    ``current`` (admission) also re-digests every output file now; the reader instead relies on each file it parses
    being read once and checked against its record's digest. Returns ``records``, ``record_shas``, ``ordered`` jobs,
    ``policy_round`` and the completeness-checked ``arm``."""
    _need(panel in ARM_KINDS, f"--panel must be one of {', '.join(ARM_KINDS)}, not {panel!r}")
    kind, (_, size) = ARM_KINDS[panel], arm_panels()[panel]
    s1ck = ei.PINNED_IMPORTS["s1"]["target_checkpoint_sha256"]
    for jid in jobs:
        rec, _ = loaded[jid]
        _require_job_role(rec, kind, "production")
    lanes = {loaded[jid][0]["lane"] for jid in jobs}
    _need(len(lanes) == 1, f"the arm's jobs ran in lanes {sorted(map(str, lanes))}; an arm is one booking and its "
                           "jobs run in one lane")
    records, record_shas, spans, rounds = {}, {}, {}, {}
    cache: dict = {}
    reader = _verified_reader({loaded[jid][0]["entry_output"]: loaded[jid][0] for jid in jobs}, cache)
    for jid in jobs:
        rec, record_sha = loaded[jid]
        require_success(rec, g_run=g_run)
        require_designated_output(rec)
        if current:
            require_current_digests(rec)
        summary = attested_chunk_summary(rec, round_index=0, parent_sha256=policy_sha, rules_epoch=registry_epoch(),
                                         combat_checkpoint_sha256=s1ck, read=reader, what="arm")
        spans[jid] = _entry_runs(rec)
        rounds[jid] = check_arm_chunk(rec, summary, spans[jid], panel=panel, policy_sha=policy_sha,
                                      identity=identity, g_run=g_run)
        _need(rec["expect"].get("search_identity") in (None, rb.search_identity_digest(identity)),
              f"job {jid} was registered expecting search identity {rec['expect'].get('search_identity')!r}, not "
              "the arm's")
        records[jid], record_shas[jid] = rec, record_sha
    _need(len(set(rounds.values())) == 1,
          f"the arm's chunks record several policy rounds {sorted(set(rounds.values()))}")
    _need(rb.tiles(spans.values(), [[0, size]]),
          f"the jobs' --runs ranges {sorted(spans.values())} do not tile {panel}'s indices 0:{size}")
    ordered = sorted(jobs, key=lambda jid: spans[jid])
    try:
        arm = completeness.load_arm("arm", [Path(records[jid]["entry_output"]) for jid in ordered], seeds=True,
                                    read=reader)
    except completeness.DeterminismError as error:
        raise AdmissionRefused(str(error)) from None
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise AdmissionRefused(f"the arm's chunks are malformed ({error!r})") from None
    check_arm_completeness(arm)
    return {"records": records, "record_shas": record_shas, "ordered": ordered,
            "policy_round": next(iter(rounds.values())), "arm": arm}


def _arm_identity(identity, what: str):
    if identity is None:
        return None
    try:
        return rb.parse_search_identity(rb.canonical_json(dict(identity)), what)
    except (TypeError, ValueError) as error:
        raise AdmissionRefused(str(error)) from None


def admit_arm(*, panel: str, policy_sha: str, search_identity, jobs, g_run: str) -> dict:
    """Admit the evaluation arm of host jobs ``jobs`` (spec §6): ``selection-chunk`` (``selection-256``) or
    ``final-chunk`` (``final-512``) jobs of production scope that succeeded at ``g_run``, rendered, with their
    designated outputs and unchanged digests, never in another entry, covering exactly the panel's indices, each chunk
    played by ``policy_sha`` with ``search_identity`` (None: no search). Returns the appended entry."""
    _need(panel in ARM_KINDS, f"--panel must be one of {', '.join(ARM_KINDS)}")
    _need(ei._is_sha256(policy_sha), "--policy-sha must be a lowercase SHA-256")
    _need(isinstance(g_run, str) and _REVISION.match(g_run) is not None, "--g-run must be a 40-hex revision")
    identity = _arm_identity(search_identity, "--search-identity")
    jobs = list(jobs)
    _need(bool(jobs) and len(set(jobs)) == len(jobs), "--jobs must name distinct jobs")
    epoch = registry_epoch()
    state_directory()
    with registry_lock(epoch):
        try:
            entries = ei.registry_entries(epoch)
        except ei.NativeTrustError as error:
            raise AdmissionRefused(str(error)) from None
        loaded = _load_once(jobs)
        for jid in jobs:  # a job is admitted once
            _, record_sha = loaded[jid]
            for entry in entries:
                cited = entry_jobs(entry)
                _need(jid not in cited and record_sha not in cited.values(),
                      f"job {jid} is already admitted (registry entry seq {entry['seq']})")
        evidence = _arm_evidence(panel=panel, policy_sha=policy_sha, identity=identity, jobs=jobs, loaded=loaded,
                                 g_run=g_run, current=True)
        ordered, records = evidence["ordered"], evidence["records"]
        return _append_locked(epoch, {
            "kind": "arm", "scope": "production", "panel": panel, "policy_sha256": policy_sha,
            "policy_round": evidence["policy_round"], "search_identity": identity, "jobs": ordered,
            "digests": {jid: records[jid]["end"]["digests"] for jid in ordered},
            "job_record_sha256s": {jid: evidence["record_shas"][jid] for jid in ordered}})


def _recheck_arm(entry: dict, entries) -> dict:
    """An arm entry re-derived from the host records it cites (C4): each record, read once, must be the one admitted
    (its SHA-256) with the entry's digests; no other entry cites its jobs; all ran at one revision; and every
    ``admit-arm`` check passes again on that snapshot (``_arm_evidence``) with the entry's panel, policy and search
    identity as the inputs. Its job order, policy round, record SHA-256s and digests must be what the evidence
    derives. Returns the evidence."""
    seq = entry.get("seq")
    _need(entry["scope"] == "production",
          f"registry entry seq {seq}: an arm has production scope, not {entry['scope']} (admit-arm writes only "
          "production arms)")
    _need(entry["panel"] in ARM_KINDS, f"registry entry seq {seq}: unknown panel {entry['panel']!r}")
    identity = _arm_identity(entry["search_identity"], f"registry entry seq {seq} search identity")
    jobs = list(entry["jobs"])
    loaded = _load_once(jobs)
    heads = set()
    for jid in jobs:
        rec, found = loaded[jid]
        _need(found == entry["job_record_sha256s"][jid],
              f"registry entry seq {seq}: job {jid}'s host record is not the one admitted")
        _need(isinstance(rec["end"], dict) and rec["end"].get("digests") == entry["digests"][jid],
              f"registry entry seq {seq}: its digests are not job {jid}'s recorded digests")
        heads.add(rec["revision"].get("head"))
    shas = set(entry["job_record_sha256s"].values())
    for other in entries:
        if other.get("seq") == seq:
            continue
        cited = entry_jobs(other)
        _need(not set(jobs) & set(cited) and not shas & set(cited.values()),
              f"registry entry seq {seq}: its jobs are also cited by registry entry seq {other['seq']}")
    _need(len(heads) == 1, f"registry entry seq {seq}: its jobs ran at several revisions {sorted(map(str, heads))}")
    g_run = heads.pop()
    evidence = _arm_evidence(panel=entry["panel"], policy_sha=entry["policy_sha256"], identity=identity, jobs=jobs,
                             loaded=loaded, g_run=g_run, current=False)
    for name, derived, recorded in (
            ("job order", evidence["ordered"], jobs),
            ("policy round", evidence["policy_round"], entry["policy_round"]),
            ("record SHA-256s", evidence["record_shas"], entry["job_record_sha256s"]),
            ("digests", {jid: rec["end"]["digests"] for jid, rec in evidence["records"].items()}, entry["digests"])):
        _need(derived == recorded, f"registry entry seq {seq}: its {name} {recorded!r} is not what its host evidence "
                                   f"derives ({derived!r})")
    evidence["revision"] = g_run
    evidence["identity"] = identity
    return evidence


def load_admitted_arm(seq: int, *, panel: str, policy_sha: str | None, scope: str = "production") -> ArmEvidence:
    """The admitted arm at registry ``seq`` for a gate (spec §6, I3): read from the canonical registry only (its chain
    verified), of ``scope`` and ``panel``, played by ``policy_sha`` (None only for a gate mode that pins no policy for
    this arm), rechecked against its host job records (``_recheck_arm``), with each chunk's ``summary.json``,
    ``runs.jsonl`` and ``fights.jsonl`` read once and refused unless its bytes have the recorded digest, and the
    spec §6 completeness rules applied. Any refusal raises ``AdmissionRefused`` before a statistic is computed."""
    _need(scope in ei.SCOPES, f"scope must be one of {', '.join(ei.SCOPES)}")
    _need(panel in ARM_KINDS, f"panel must be one of {', '.join(ARM_KINDS)}, not {panel!r}")
    _need(type(seq) is int and seq >= 1, f"an arm is named by its positive registry seq, not {seq!r}")
    _need(policy_sha is None or ei._is_sha256(policy_sha), f"the policy pin {policy_sha!r} is not a SHA-256")
    epoch = registry_epoch()
    state_directory()
    try:
        entries = ei.registry_entries(epoch)
    except ei.NativeTrustError as error:
        raise AdmissionRefused(str(error)) from None
    _need(seq <= len(entries), f"registry entry {seq} does not exist (the canonical chain has {len(entries)} entries)")
    entry = entries[seq - 1]
    _need(entry["kind"] == "arm", f"registry entry {seq} is a {entry['kind']} entry, not an arm")
    _need(entry["scope"] == scope, f"registry entry {seq} is an arm of scope {entry['scope']}, not {scope}")
    _need(entry["panel"] == panel, f"registry entry {seq} is a {entry['panel']} arm, not {panel}")
    _need(policy_sha is None or entry["policy_sha256"] == policy_sha,
          f"registry entry {seq} is an arm of policy {entry['policy_sha256']}, not the pinned policy {policy_sha}")
    evidence = _recheck_arm(entry, entries)
    arm = evidence["arm"]
    chunks = []
    for directory, summary in arm["summaries"]:
        first, count = summary["provenance"]["runs"]
        chunks.append((directory, summary, tuple(run for run in arm["runs"] if first <= run["index"] < first + count)))
    return ArmEvidence(seq=seq, entry=MappingProxyType(dict(entry)), panel=entry["panel"],
                       policy_sha256=entry["policy_sha256"], policy_round=entry["policy_round"],
                       search_identity=evidence["identity"], revision=evidence["revision"], jobs=tuple(entry["jobs"]),
                       chunks=tuple(chunks), runs=tuple(sorted(arm["runs"], key=lambda run: run["index"])),
                       fights=MappingProxyType(dict(arm["fights"])))


def verify() -> dict:
    """Verify the canonical chain; returns its epoch, length and head (the SHA-256 of its last line)."""
    epoch = registry_epoch()
    try:
        path, data = ei._read_registry(epoch)
        entries = () if data is None else ei.parse_registry(data, what=f"native registry {path}")
    except ei.NativeTrustError as error:
        raise AdmissionRefused(str(error)) from None
    head = ei.ZERO_SHA256 if not entries else _sha256(data[:-1].rsplit(b"\n", 1)[-1])
    return {"epoch": epoch, "registry": str(path), "entries": len(entries), "head_sha256": head}


def _positive_int(text: str) -> int:
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return int(text)


def _span(text: str) -> tuple[int, int]:
    try:
        return rb.parse_span(text, "--scheduled")
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _replacement(text: str) -> tuple[str, str]:
    old, sep, new = text.partition("=")
    if not sep or not old or not new:
        raise argparse.ArgumentTypeError("must be J_OLD=J_NEW")
    return old, new


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    batch = commands.add_parser("admit-batch", help="admit a rollout batch from its jobs")
    batch.add_argument("--scope", choices=ei.SCOPES, required=True)
    batch.add_argument("--round", type=int, required=True, help="the rollout round K")
    batch.add_argument("--parent-sha", required=True, help="the summary SHA-256 of the policy that played the batch")
    batch.add_argument("--scheduled", type=_span, required=True, metavar="FIRST:COUNT")
    batch.add_argument("--search-identity", required=True, metavar="FILE|none",
                       help="a JSON file of the six search provenance values, or none")
    batch.add_argument("--jobs", nargs="+", required=True, help="the rollout jobs' global job IDs")
    batch.add_argument("--replaces", type=_replacement, action="append", default=[], metavar="J_OLD=J_NEW",
                       help="the one failed job of a production batch and its spare (in --jobs); at most once")
    batch.add_argument("--g-run", required=True, help="the revision every job record must name")
    admit = commands.add_parser("admit-policy", help="admit a PG job's output policy")
    admit.add_argument("--job", required=True, help="the PG job's global job ID")
    admit.add_argument("--batch-seq", type=_positive_int, required=True, help="the batch entry's seq")
    admit.add_argument("--config-sha", required=True, help="SHA-256 of the PG config the job read")
    admit.add_argument("--scope", choices=ei.SCOPES, required=True)
    admit.add_argument("--g-run", required=True, help="the revision every job record must name")
    arm = commands.add_parser("admit-arm", help="admit an evaluation arm from its jobs")
    arm.add_argument("--panel", choices=tuple(ARM_KINDS), required=True)
    arm.add_argument("--policy-sha", required=True, help="the summary SHA-256 of the stage-2 policy every chunk played")
    arm.add_argument("--search-identity", required=True, metavar="FILE|none",
                     help="a JSON file of the six search provenance values, or none")
    arm.add_argument("--jobs", nargs="+", required=True, help="the evaluation jobs' global job IDs")
    arm.add_argument("--g-run", required=True, help="the revision every job record must name")
    commands.add_parser("verify", help="verify the canonical chain")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "admit-batch":
            identity = None
            if args.search_identity != rb.NO_SEARCH:
                try:
                    identity = rb.parse_search_identity(Path(args.search_identity).read_bytes(),
                                                        f"--search-identity {args.search_identity}")
                except (OSError, ValueError) as error:
                    raise AdmissionRefused(str(error)) from None
            result = admit_batch(scope=args.scope, round_index=args.round, parent_sha=args.parent_sha,
                                 scheduled=args.scheduled, search_identity=identity, jobs=args.jobs,
                                 replaces=args.replaces, g_run=args.g_run)
        elif args.command == "admit-policy":
            result = admit_policy(job=args.job, batch_seq=args.batch_seq, config_sha=args.config_sha,
                                  scope=args.scope, g_run=args.g_run)
        elif args.command == "admit-arm":
            identity = None
            if args.search_identity != rb.NO_SEARCH:
                try:
                    identity = rb.parse_search_identity(Path(args.search_identity).read_bytes(),
                                                        f"--search-identity {args.search_identity}")
                except (OSError, ValueError) as error:
                    raise AdmissionRefused(str(error)) from None
            result = admit_arm(panel=args.panel, policy_sha=args.policy_sha, search_identity=identity,
                               jobs=args.jobs, g_run=args.g_run)
        else:
            result = verify()
    except AdmissionRefused as error:
        print(f"refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(result, sort_keys=True))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
