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
without its newline; 64 zeros on line 1), ``kind`` (``batch``, ``run-policy``, ``boss-init`` or ``arm``) and ``scope``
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
     reward,              # the summary's provenance.reward (null until Task 8 records it)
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
     job_record_sha256s}        # {job ID: SHA-256 of its host job record file}

**PG output provenance that binds a policy to its batch and config** (C3): the PG summary records
``provenance.batch_seq`` (int, the batch entry's ``seq``) and ``provenance.input_config_sha256`` (the SHA-256 of the
config file the update read). ``admit-policy`` requires them to equal ``--batch-seq`` and ``--config-sha``, entry
``--batch-seq`` to be a ``batch`` entry of scope ``--scope``, its round and parent to be the policy's round and parent.

**What an admissible PG job must carry** (``require_pg_inputs``; Task 7 registers and renders it so):

- the supervisor's ``--expect`` keys ``parent_sha256``, ``batch_seq``, ``config_sha256`` and ``round``, all set and
  equal to the admitted values (the summary's parent and round, ``--batch-seq``, ``--config-sha``);
- entry flags ``--parent`` (the pinned import's directory for a ``PSHA`` parent, else the admitted parent entry's
  directory), ``--reference`` (the pinned import's directory), ``--batch-seq N``, ``--config FILE`` (a file of this
  checkout whose bytes have ``--config-sha``) and ``--round K``, each exactly once, unabbreviated, and no
  ``--rollouts``.

**Host rechecks** (``recheck_entry``): every entry an admission relies on (its batch, each ancestor policy) is
re-derived from the host job records it cites: the role (kind, entry, scope), the rendering, runner success at the
authorized revision (a policy's ``inputs.g_run``; a batch's single registration revision), the designated output, the
recorded digests, and for a policy the parent and round its attested summary records.

Commands (exit 0 on success, 2 on a refusal or a usage error):

- ``admit-policy --job J --batch-seq N --config-sha SHA --scope S --g-run SHA``. The job records are read only from
  the supervisor's host state (``cpu_budget.DEFAULT_STATE_DIR``), the trust root; no command takes another.
- ``verify``: verify the canonical chain and print its length and head.

Stdlib only; importing this module has no side effects.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from scripts.neural import cpu_budget as cb  # noqa: E402
from spire_learn.neural import epoch_import as ei  # noqa: E402
from spire_learn.neural.gym_contracts import PINNED_CONTRACT  # noqa: E402

EXIT_OK, EXIT_REFUSED = 0, 2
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
PG_INPUT_FLAGS = ("--parent", "--reference", "--batch-seq", "--config", "--round")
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


def require_pg_inputs(rec: dict, *, parent: str, batch_seq: int, config_sha: str, round_index: int, epoch: str,
                      entries) -> None:
    """A PG job's registered inputs are the admitted ones.

    - ``expect``: ``parent_sha256``, ``batch_seq``, ``config_sha256`` and ``round`` are all recorded (none null) and
      equal the admitted values.
    - The effective entry argv names each of ``--parent``, ``--reference``, ``--batch-seq``, ``--config`` and
      ``--round`` exactly once and no ``--rollouts`` (nor an abbreviation of any of them): ``--batch-seq`` and
      ``--round`` equal the admitted values; ``--config`` is a file of this repository whose bytes have the admitted
      config SHA-256; ``--reference`` is the pinned import's directory; ``--parent`` is the pinned import's directory
      for a ``PSHA`` parent, or the directory of the admitted policy entry whose summary is the parent."""
    jid, expect = rec["job_id"], rec["expect"]
    admitted = {"parent_sha256": parent, "batch_seq": batch_seq, "config_sha256": config_sha, "round": round_index}
    for key, value in admitted.items():
        _need(expect[key] is not None, f"job {jid} was registered without expect {key}; an admissible PG job "
                                       "records all four of parent_sha256, batch_seq, config_sha256 and round")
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
    _need(_sha256(_read_repo_file(values["--config"], f"job {jid} --config")) == config_sha,
          f"job {jid}: its --config {values['--config']} does not have the admitted config SHA-256 {config_sha}")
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
                           combat_checkpoint_sha256: str) -> dict:
    """A rollout job's chunk summary as attested by its host record, checked against a batch's claims; returns it.

    The summary (``<entry output>/summary.json``) is read once through the trusted root descriptor (no-follow,
    nonblocking, regular) and its bytes must have the record's end digest. It must be a full-run chunk summary of
    ``rules_epoch`` (``provenance.rules_epoch``) played by the policy ``parent_sha256``
    (``provenance.stage2.policy_summary_sha256``) on round ``round_index`` (``provenance.stage2.round``) with the
    combat checkpoint ``combat_checkpoint_sha256`` (``provenance.checkpoint.sha256``). The job's registered
    expectations, where set, must agree. Shared by the host recheck and Task 7's ``admit-batch``, which adds the
    schedule, seed and completeness checks on the same parsed summary."""
    jid = rec["job_id"]
    output = Path(rec["entry_output"])
    rel = f"{output.relative_to(Path(rec['job_dir'])).as_posix()}/{ei.SUMMARY}"
    _need(rel in rec["end"]["digests"], f"job {jid}: its record digests no chunk summary {rel}")
    try:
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
              f"job {jid}: its attested chunk {name} is {found!r}, not the batch's {claimed!r}")
    for key, claimed in (("round", round_index), ("parent_sha256", parent_sha256)):
        _need(rec["expect"][key] is None or rec["expect"][key] == claimed,
              f"job {jid} was registered expecting {key} {rec['expect'][key]!r}, not the batch's {claimed!r}")
    return summary


def recheck_entry(entry: dict, entries=()) -> None:
    """A host consumer's recheck of an entry it uses, against the host job records it cites (spec §1, I3): each
    cited job is reloaded from the trusted state and must be the right role (kind, entry and scope), have the
    rendered argv, have succeeded at its authorized revision and own its designated output; the entry's own claims
    must be what that evidence attests. A self-consistent chain the host never wrote fails here.

    - ``batch``: every job is a ``rollout-chunk`` (``qual-rollout`` for qualification) that succeeded, all at one
      revision, and the entry's digests per job are its record's.
    - ``run-policy``: the job is the PG job of the entry's scope that succeeded at ``inputs.g_run``; its output is the
      entry's path and digests; the summary those digests cover names the entry's parent and round; its registered
      inputs are the entry's (``require_pg_inputs``).
    - ``boss-init``: the job is a ``boss-init`` job that succeeded at its registration revision, with the entry's
      path, digests and parent. (Task 3b adds its role checks.)"""
    kind, scope, seq = entry["kind"], entry["scope"], entry.get("seq")
    if kind == "batch":
        expected_kind = "qual-rollout" if scope == "qualification" else "rollout-chunk"
        heads = set()
        for jid in entry["jobs"]:
            rec, found = load_job(jid)
            _need(found == entry["job_record_sha256s"][jid],
                  f"registry entry seq {seq}: job {jid}'s host record is not the one admitted")
            _require_role(rec, expected_kind, scope, seq)
            head = rec["revision"].get("head")
            require_success(rec, g_run=head)
            require_designated_output(rec)
            _need(rec["end"]["digests"] == entry["digests"][jid],
                  f"registry entry seq {seq}: its digests are not job {jid}'s recorded digests")
            attested_chunk_summary(rec, round_index=entry["round"], parent_sha256=entry["parent_sha256"],
                                   rules_epoch=entry["rules_epoch"],
                                   combat_checkpoint_sha256=entry["combat_checkpoint_sha256"])
            heads.add(head)
        _need(len(heads) == 1, f"registry entry seq {seq}: its jobs ran at several revisions {sorted(heads)}")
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
                ("batch seq", provenance.get("batch_seq"), inputs["batch_seq"]),
                ("input config SHA-256", provenance.get("input_config_sha256"), inputs["config_sha256"]),
                ("reference", parents.get("reference_summary_sha256"), psha),
                ("rules epoch", summary.get("rules_epoch"), registry_epoch())):
            _need(found == claimed and type(found) is type(claimed),
                  f"registry entry seq {seq}: its {name} {claimed!r} is not what its attested summary records "
                  f"({found!r})")
        require_pg_inputs(rec, parent=entry["parent_sha256"], batch_seq=inputs["batch_seq"],
                          config_sha=inputs["config_sha256"], round_index=entry["round"],
                          epoch=registry_epoch(), entries=entries)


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
        # The batch: entry --batch-seq, a batch of this scope, round and parent, rechecked against its host records.
        _need(batch_seq <= len(entries), f"registry entry {batch_seq} does not exist")
        batch = entries[batch_seq - 1]
        _need(batch["kind"] == "batch", f"registry entry {batch_seq} is a {batch['kind']} entry, not a batch")
        _need(batch["scope"] == scope, f"batch {batch_seq} has scope {batch['scope']}, not --scope {scope}")
        _need(batch["rules_epoch"] == epoch and batch["round"] == round_index and batch["parent_sha256"] == parent,
              f"batch {batch_seq} (round {batch['round']}, parent {batch['parent_sha256']}) is not the update's "
              f"inputs (round {round_index}, parent {parent})")
        recheck_entry(batch, entries)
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
                recheck_entry(ancestor, entries)
            depth = found[0]["depth"] + 1
            _need(depth <= ei.MAX_LINEAGE_DEPTH, f"job {job}: its lineage would be deeper than "
                                                 f"{ei.MAX_LINEAGE_DEPTH}")
        require_pg_inputs(rec, parent=parent, batch_seq=batch_seq, config_sha=config_sha, round_index=round_index,
                          epoch=epoch, entries=entries)
        require_unadmitted(entries, job, record_sha, relative, summary_sha)
        return _append_locked(epoch, {
            "kind": "run-policy", "scope": scope, "job": job, "path": relative, "digests": digests,
            "job_record_sha256": record_sha, "parent_sha256": parent, "depth": depth, "round": round_index,
            "reward": provenance.get("reward"),
            "inputs": {"batch_seq": batch_seq, "config_sha256": config_sha, "g_run": g_run}})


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    admit = commands.add_parser("admit-policy", help="admit a PG job's output policy")
    admit.add_argument("--job", required=True, help="the PG job's global job ID")
    admit.add_argument("--batch-seq", type=_positive_int, required=True, help="the batch entry's seq")
    admit.add_argument("--config-sha", required=True, help="SHA-256 of the PG config the job read")
    admit.add_argument("--scope", choices=ei.SCOPES, required=True)
    admit.add_argument("--g-run", required=True, help="the revision every job record must name")
    commands.add_parser("verify", help="verify the canonical chain")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "admit-policy":
            result = admit_policy(job=args.job, batch_seq=args.batch_seq, config_sha=args.config_sha,
                                  scope=args.scope, g_run=args.g_run)
        else:
            result = verify()
    except AdmissionRefused as error:
        print(f"refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(result, sort_keys=True))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
