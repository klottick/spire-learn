"""The native admission registry and verified-byte run-policy loading (RUN-SEARCH M1 Task 6, spec §1).

In gym-1.2.9 a run policy loads only as the pinned import or as an entry of the hash-chained native registry, which
``scripts/neural/native_registry.py`` appends on the host from the host job record of a supervised job that succeeded.
Every test works in its own temporary repository root (``epoch_import._TEST_ROOT``) and state directory; the real
registry is never touched. The job records are built to the supervisor's schema and checked with its validator. Nothing
here imports torch: a load that passes every check stops at a refused ``import torch``.
"""

from __future__ import annotations

import builtins
import contextlib
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.neural import cpu_budget as cb
from scripts.neural import full_run_entry as full
from scripts.neural import native_registry as nr
from scripts.neural import runtime_container as rc
from spire_learn.neural import epoch_import as ei
from spire_learn.neural import run_policy, stage2_player
from spire_learn.neural.gym_contracts import EpochMismatchError

REPO = Path(__file__).resolve().parents[2]
NEW, OLD = "gym-1.2.9", "gym-1.2.4"
G_RUN = "c" * 40
OTHER_REVISION = "d" * 40
CONFIG_SHA = hashlib.sha256(b"run-search pg config").hexdigest()
PSHA = ei.PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]
_real_import = builtins.__import__


class TorchReached(Exception):
    """A load passed every check and reached ``import torch``."""


def _refuse_torch(name, *args, **kwargs):
    if name == "torch" or name.startswith("torch."):
        raise TorchReached(name)
    return _real_import(name, *args, **kwargs)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fake_sha(text: str) -> str:
    return sha(text.encode())


def write_policy(directory: Path, *, parent: str = PSHA, reference: str = PSHA, batch_seq: int | None = 1,
                 config_sha: str = CONFIG_SHA, round_index: int = 9, epoch: str = NEW, weights: bytes = b"weights",
                 extra: dict | None = None) -> str:
    """A v4 PG output policy directory (fake bytes; the loader never reaches torch here). Returns its summary SHA."""
    directory.mkdir(parents=True)
    (directory / "config.toml").write_text("seed = 1\n")
    (directory / "vocab.json").write_text(json.dumps({"schema": "vocab"}))
    (directory / "checkpoint-best.pt").write_bytes(weights)
    provenance = {"round": round_index, "input_config_sha256": config_sha, **(extra or {})}
    if batch_seq is not None:
        provenance["batch_seq"] = batch_seq
    summary = {"schema": run_policy.SUMMARY_SCHEMA_V4, "architecture": run_policy.ARCHITECTURE_V4,
               "status": "complete", "chosen": {"checkpoint": "checkpoint-best.pt"}, "rules_epoch": epoch,
               "hashes": {name: sha((directory / file).read_bytes()) for name, file in (
                   ("config_sha256", "config.toml"), ("vocab_sha256", "vocab.json"),
                   ("checkpoint_sha256", "checkpoint-best.pt"))},
               "parents": {"parent_summary_sha256": parent, "reference_summary_sha256": reference},
               "provenance": provenance, "native": {"writer": "pg"}}
    data = json.dumps(summary, indent=1).encode()
    (directory / "summary.json").write_bytes(data)
    return sha(data)


def policy_digests(directory: Path) -> dict:
    return {path.name: sha(path.read_bytes()) for path in sorted(directory.iterdir()) if path.is_file()}


class _Registry(unittest.TestCase):
    """A temporary repository root and supervisor state directory, and builders for host job records."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="native-registry-")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.state = base / "root", base / "state"
        self.root.mkdir()
        self.enterContext(patch.object(ei, "_TEST_ROOT", self.root))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop(ei.RUNNER_OUTPUT_ENV, None)
        self.addCleanup(stage2_player.load_stage2_policy.cache_clear)
        self.header = {"root": str(self.root), "profile": str(self.root / "configs/neural/gym-1.2.9/runtime.json"),
                       "authority": "native registry unit test"}
        self.labels = 0

    # -- host job records ---------------------------------------------------------------------------------

    def job(self, kind: str = "pg-update", *, scope: str = "production", lane: str = "a1-r9",
            expect: dict | None = None, build=None, revision: str = G_RUN, entry_args=None) -> tuple[str, dict]:
        """Register, "run" and end a job as the supervisor would: its output is written by ``build(output)``, its
        end block records success, its digests are the supervisor's own walk. Returns its ID and record."""
        self.labels += 1
        jid = cb.job_id(lane, f"u{self.labels:03d}", 1)
        spec = cb.KINDS[kind]
        entry = spec.entry or "boss_rows_check.py"
        if entry_args is None:
            entry_args = [spec.output_flag, f"{cb.JOB_DIR_TOKEN}/{spec.output}"]
        runner_argv = cb.render_argv(self.header, kind, lane, jid, 8.0, 3600.0, entry, {}, entry_args)
        job_dir = cb.job_directory(self.header, kind, lane, jid)
        output = cb.entry_output_path(self.header, kind, lane, jid)
        job_dir.mkdir(parents=True)
        (build or (lambda path: path.mkdir()))(output)
        final = json.dumps({"exit_status": 0, "container_removed": True}).encode()
        (job_dir / "manifest-final.json").write_bytes(final)
        digests, errors = cb.Supervisor._digest_outputs(None, {"entry_output": str(output), "job_dir": str(job_dir)})
        self.assertEqual(errors, [])
        learner = {"head": revision, "dirty": []}
        logs = self.state / cb.LOGS_SUBDIR
        nonce = "1" * 32
        record = {
            "schema": cb.JOB_SCHEMA, "job_id": jid, "lane": lane, "label": f"u{self.labels:03d}", "attempt": 1,
            "kind": kind, "scope": scope, "entry": entry, "env": {}, "entry_args": list(entry_args),
            "entry_argv": runner_argv[runner_argv.index("--") + 1:], "runner_argv": runner_argv,
            "job_dir": str(job_dir), "entry_output": str(output), "cpus": 8.0, "timeout_s": 3600.0,
            "memory": spec.memory, "bound_cpu_s": cb.job_bound(8.0, 3600.0),
            "expect": cb.normalize_expect(expect or {}, scope), "revision": dict(learner), "header": dict(self.header),
            "expected_failure": None, "registered_t": 100.0, "monitor": "2" * 32, "claims": [], "phase": "ended",
            "spawn_intent": {"t": 101.0, "nonce": nonce},
            "runner": {"pid": 4242, "start_time": "boot:1", "spawned_t": 101.5, "log": str(logs / f"{jid}.log"),
                       "exit_file": str(logs / f"{jid}.exit"), "nonce": nonce},
            "manifest": {"container_name": cb.RUNTIME_PREFIX + "3" * 20, "started_t": 102.0, "sha256": "4" * 64,
                         "learner": dict(learner), "read_t": 103.0},
            "manifest_overdue": False, "deadline_t": 5000.0,
            "container": {"id": "5" * 64, "resolved_t": 103.5, "created_t": 102.0},
            "polls": [[110.0, 4.0]], "poll_failed": False, "absence_t": 200.0, "events": [],
            "held_kind": None, "held_reason": None, "held_phase": None,
            "end": {"t": 201.0, "status": "success", "runner_success": True, "output_ok": True, "process_exit": 0,
                    "manifest_final_sha256": sha(final), "final_exit_status": 0, "manifest_post_present": False,
                    "revision": dict(learner), "learner_start": dict(learner), "learner_end": dict(learner),
                    "learner_changed": False, "learner_clean": True, "container_removed": True,
                    "removal_proven": True, "absence_t": 200.0, "charge_start_t": 102.0, "charge_end_t": 199.0,
                    "id_confirmed": True, "charge_cpu_s": 40.0, "verified_peak_cpu_s": 4.0, "charged_cpu_s": 40.0,
                    "digests": digests, "digest_errors": [], "c11": {"t": 201.0, "trip": None}}}
        self.assertIsInstance(cb.validate_job_record(record, jid, None, logs_dir=logs), cb.ValidRecord)
        self.write_record(record)
        return jid, record

    def write_record(self, record: dict) -> None:
        path = self.state / cb.JOBS_SUBDIR / f"{record['job_id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")

    def record_sha(self, jid: str) -> str:
        return sha((self.state / cb.JOBS_SUBDIR / f"{jid}.json").read_bytes())

    # -- batches and policies -----------------------------------------------------------------------------

    def batch(self, *, scope: str = "production", round_index: int = 9, parent: str = PSHA) -> int:
        """A rollout job and a batch entry citing it (Task 7's ``admit-batch`` writes these; here the private helper)."""
        def build(output: Path) -> None:
            output.mkdir()
            (output / "summary.json").write_text(json.dumps({"round": round_index}))

        kind = "qual-rollout" if scope == "qualification" else "rollout-chunk"
        jid, record = self.job(kind, scope=scope, lane=f"{scope[:4]}-r{round_index}", build=build)
        entry = nr._append_entry(NEW, {
            "kind": "batch", "scope": scope, "round": round_index, "parent_sha256": parent, "rules_epoch": NEW,
            "combat_checkpoint_sha256": fake_sha("s1"), "search_identity": None,
            "scheduled": {"first": 0, "count": 256}, "replaced": [], "index_set": [[0, 256]], "jobs": [jid],
            "digests": {jid: record["end"]["digests"]}, "job_record_sha256s": {jid: self.record_sha(jid)}})
        return entry["seq"]

    def pg_job(self, *, scope: str = "production", batch_seq: int = 1, parent: str = PSHA, round_index: int = 9,
               expect: dict | None = None, **policy) -> tuple[str, dict, Path]:
        kind = nr.PG_KINDS[scope]
        weights = f"weights {self.labels}".encode()
        jid, record = self.job(kind, scope=scope, expect=expect, lane=f"pg-{scope[:4]}", build=lambda output: write_policy(
            output, parent=parent, batch_seq=batch_seq, round_index=round_index, weights=weights, **policy))
        return jid, record, Path(record["entry_output"])

    def admit(self, jid: str, batch_seq: int = 1, *, scope: str = "production", config_sha: str = CONFIG_SHA,
              g_run: str = G_RUN) -> dict:
        return nr.admit_policy(job=jid, batch_seq=batch_seq, config_sha=config_sha, scope=scope, g_run=g_run,
                               state_dir=self.state)

    def admitted(self, *, scope: str = "production", parent: str = PSHA, round_index: int = 9) -> tuple[dict, Path]:
        """A batch, a PG job on it and the policy's admission."""
        seq = self.batch(scope=scope, round_index=round_index, parent=parent)
        jid, _, policy = self.pg_job(scope=scope, batch_seq=seq, parent=parent, round_index=round_index)
        return self.admit(jid, seq, scope=scope), policy

    def fixture_entry(self, directory: Path, *, parent: str, depth: int, scope: str = "production",
                      digests: dict | None = None) -> dict:
        """A run-policy entry appended directly (the guard does not reread host records; admissions do)."""
        return nr._append_entry(NEW, {
            "kind": "run-policy", "scope": scope, "job": f"fixture.e{depth}-{self.labels}.a1",
            "path": directory.relative_to(self.root).as_posix(),
            "digests": digests if digests is not None else policy_digests(directory),
            "job_record_sha256": fake_sha(f"record {directory}"), "parent_sha256": parent, "depth": depth,
            "round": 9, "reward": None, "inputs": {"batch_seq": 1, "config_sha256": CONFIG_SHA, "g_run": G_RUN}})

    def read(self, path, **kwargs):
        return ei.read_verified_run_policy(path, expected_epoch=NEW, purpose=kwargs.pop("purpose", "evaluate"),
                                           **kwargs)

    def refused(self, pattern: str, *, error=ei.NativeTrustError):
        return self.assertRaisesRegex(error, pattern)

    def admission_refused(self, pattern: str):
        return self.assertRaisesRegex(nr.AdmissionRefused, pattern)


class AdmissionTests(_Registry):
    def test_admit_policy_round_trip(self):
        seq = self.batch()
        jid, record, policy = self.pg_job(batch_seq=seq, expect={"batch_seq": seq, "config_sha256": CONFIG_SHA,
                                                                 "parent_sha256": PSHA, "round": 9})
        # Before admission the policy is refused, with the default scope and every other.
        for scope in ei.SCOPES:
            with self.subTest(scope=scope), self.refused("not a pinned Ruling-1 import and not admitted"):
                self.read(policy, scope=scope)
        entry = self.admit(jid, seq)
        self.assertEqual(set(entry), ei.RUN_POLICY_ENTRY_FIELDS)
        self.assertEqual({key: entry[key] for key in ("seq", "kind", "scope", "job", "path", "job_record_sha256",
                                                      "parent_sha256", "depth", "round", "reward", "inputs")},
                         {"seq": 2, "kind": "run-policy", "scope": "production", "job": jid,
                          "path": policy.relative_to(self.root).as_posix(), "job_record_sha256": self.record_sha(jid),
                          "parent_sha256": PSHA, "depth": 1, "round": 9, "reward": None,
                          "inputs": {"batch_seq": seq, "config_sha256": CONFIG_SHA, "g_run": G_RUN}})
        self.assertEqual(entry["digests"], policy_digests(policy))
        files = self.read(policy)
        self.assertEqual((files.route, files.entry["seq"], files.summary), ("admitted", 2,
                                                                            (policy / "summary.json").read_bytes()))
        self.assertEqual(stat.S_IMODE(ei.registry_path(NEW).stat().st_mode), 0o444)
        # A child of the admitted policy, on a batch the admitted policy played, at depth 2; it rechecks the parent.
        parent_sha = entry["digests"]["summary.json"]
        child_seq = self.batch(round_index=10, parent=parent_sha)
        child_job, _, child = self.pg_job(batch_seq=child_seq, parent=parent_sha, round_index=10)
        self.assertEqual(self.admit(child_job, child_seq)["depth"], 2)
        self.assertEqual(self.read(child).route, "admitted")
        # verify: the canonical chain.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(nr.main(["verify"]), 0)
        report = json.loads(out.getvalue())
        self.assertEqual((report["entries"], report["registry"]), (4, str(ei.registry_path(NEW))))
        lines = ei.registry_path(NEW).read_bytes().splitlines()
        self.assertEqual(report["head_sha256"], sha(lines[-1]))
        self.assertEqual(json.loads(lines[0])["prev_sha256"], "0" * 64)

    def test_cli_admits_and_refuses_with_exit_codes(self):
        seq = self.batch()
        jid, _, _ = self.pg_job(batch_seq=seq)
        argv = ["admit-policy", "--job", jid, "--batch-seq", str(seq), "--config-sha", CONFIG_SHA,
                "--scope", "production", "--g-run", G_RUN, "--state-dir", str(self.state)]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(nr.main(argv), 0)
            self.assertEqual(nr.main(argv), 2)
        self.assertEqual(json.loads(out.getvalue())["job"], jid)
        self.assertIn("already admitted", err.getvalue())

    def test_admit_refuses_substituted_output(self):
        for change in ("payload", "added", "removed"):
            with self.subTest(change=change):
                seq = self.batch()
                jid, _, policy = self.pg_job(batch_seq=seq)
                if change == "payload":
                    (policy / "checkpoint-best.pt").write_bytes(b"substituted weights")
                elif change == "added":
                    (policy / "extra.bin").write_bytes(b"x")
                else:
                    (policy / "vocab.json").unlink()
                with self.admission_refused("changed after the job ended|cannot be digested"):
                    self.admit(jid, seq)

    def test_admit_refuses_replaced_final_manifest_or_manifest_post(self):
        seq = self.batch()
        jid, record, _ = self.pg_job(batch_seq=seq)
        job_dir = Path(record["job_dir"])
        original = (job_dir / "manifest-final.json").read_bytes()
        (job_dir / "manifest-final.json").write_text(json.dumps({"exit_status": 0, "replaced": True}))
        with self.admission_refused("not the final manifest the supervisor recorded"):
            self.admit(jid, seq)
        (job_dir / "manifest-final.json").write_bytes(original)
        (job_dir / "manifest-post.json").write_text("{}")
        with self.admission_refused("manifest-post.json exists"):
            self.admit(jid, seq)
        (job_dir / "manifest-post.json").unlink()
        record["end"]["manifest_post_present"] = True
        self.write_record(record)
        with self.admission_refused("manifest-post.json was present"):
            self.admit(jid, seq)

    def test_admit_refuses_failed_dirty_or_foreign_runner(self):
        seq = self.batch()
        cases = {
            "process exit 1": (lambda end: end.update(process_exit=1), "exited 1"),
            "final exit 3": (lambda end: end.update(final_exit_status=3), "exit_status is 3"),
            "learner changed": (lambda end: end.update(learner_changed=True), "not clean and unchanged"),
            "learner dirty": (lambda end: end.update(learner_clean=False), "not clean and unchanged"),
            "failed status": (lambda end: end.update(status="failed", runner_success=False), "did not succeed"),
        }
        for name, (mutate, pattern) in cases.items():
            with self.subTest(name):
                jid, record, _ = self.pg_job(batch_seq=seq)
                mutate(record["end"])
                self.write_record(record)
                with self.admission_refused(pattern):
                    self.admit(jid, seq)
        # Another revision: the job ran at OTHER_REVISION, admitted at --g-run G_RUN (and the reverse).
        jid, _ = self.job("pg-update", lane="pg-prod", revision=OTHER_REVISION,
                          build=lambda output: write_policy(output, batch_seq=seq, weights=b"foreign"))
        with self.admission_refused(f"not clean at --g-run {G_RUN}"):
            self.admit(jid, seq)
        jid, _, _ = self.pg_job(batch_seq=seq)
        with self.admission_refused(f"not clean at --g-run {OTHER_REVISION}"):
            self.admit(jid, seq, g_run=OTHER_REVISION)

    def test_admit_refuses_argv_or_output_mismatch(self):
        seq = self.batch()
        # The runner argv is not the rendering of the recorded inputs.
        jid, record, _ = self.pg_job(batch_seq=seq)
        record["runner_argv"] = [*record["runner_argv"], "--extra"]
        self.write_record(record)
        with self.admission_refused("runner argv is not the rendering"):
            self.admit(jid, seq)
        jid, record, _ = self.pg_job(batch_seq=seq)
        record["entry_argv"] = [*record["entry_argv"], "--parent", "/elsewhere"]
        self.write_record(record)
        with self.admission_refused("entry argv is not the rendering"):
            self.admit(jid, seq)
        # An output other than the job's designated one: the record is not a valid host record.
        jid, record, policy = self.pg_job(batch_seq=seq)
        moved = policy.with_name("other")
        shutil.copytree(policy, moved)
        record["entry_output"] = str(moved)
        self.write_record(record)
        with self.admission_refused("entry_output is not this job kind's output path"):
            self.admit(jid, seq)
        # A job run under another repository root.
        jid, record, _ = self.pg_job(batch_seq=seq)
        with patch.object(ei, "_TEST_ROOT", self.root.parent / "elsewhere"), \
                self.admission_refused("not this repository"):
            (self.root.parent / "elsewhere").mkdir(exist_ok=True)
            self.admit(jid, seq)

    def test_admit_refuses_missing_job_record(self):
        seq = self.batch()
        with self.admission_refused("has no host job record"):
            self.admit("pg-prod.u999.a1", seq)
        jid, _, _ = self.pg_job(batch_seq=seq)
        (self.state / cb.JOBS_SUBDIR / f"{jid}.json").write_text("{}")
        with self.admission_refused("not valid"):
            self.admit(jid, seq)
        with self.admission_refused("not a job ID"):
            self.admit("../escape", seq)
        self.assertEqual(len(ei.registry_entries(NEW)), 1)

    def test_admit_refuses_unadmitted_parent(self):
        seq = self.batch(parent=fake_sha("unadmitted"))
        jid, _, _ = self.pg_job(batch_seq=seq, parent=fake_sha("unadmitted"))
        with self.admission_refused("is not admitted"):
            self.admit(jid, seq)
        # The other inputs: another reference, batch or config.
        seq = self.batch()
        for policy, pattern in (({"reference": fake_sha("other reference")}, "not PSHA"),
                                ({"config_sha": fake_sha("other config")}, "input_config_sha256"),
                                ({"batch_seq": seq + 5}, "provenance.batch_seq")):
            with self.subTest(policy=policy):
                jid, _, _ = self.pg_job(**{"batch_seq": seq, **policy})
                with self.admission_refused(pattern):
                    self.admit(jid, seq)
        jid, _, _ = self.pg_job(batch_seq=seq, round_index=10)
        with self.admission_refused("is not the update's inputs"):
            self.admit(jid, seq)
        # Entry --batch-seq must be a batch.
        entry, _ = self.admitted()
        jid, _, _ = self.pg_job(batch_seq=entry["seq"])
        with self.admission_refused("not a batch"):
            self.admit(jid, entry["seq"])
        jid, _, _ = self.pg_job(batch_seq=99)
        with self.admission_refused("registry entry 99 does not exist"):
            self.admit(jid, 99)

    def test_scope_relabel_refused(self):
        smoke_seq, qual_seq = self.batch(scope="smoke"), self.batch(scope="qualification")
        smoke_job, _, _ = self.pg_job(scope="smoke", batch_seq=smoke_seq)
        with self.admission_refused("registered with scope smoke, not --scope production"):
            self.admit(smoke_job, smoke_seq, scope="production")
        qual_job, _, _ = self.pg_job(scope="qualification", batch_seq=qual_seq)
        with self.admission_refused("is a qual-pg job, not pg-update"):
            self.admit(qual_job, qual_seq, scope="production")
        # A production job on a smoke batch, and a production job admitted as smoke.
        prod_job, _, _ = self.pg_job(batch_seq=smoke_seq)
        with self.admission_refused("batch .* has scope smoke, not --scope production"):
            self.admit(prod_job, smoke_seq)
        with self.admission_refused("registered with scope production, not --scope smoke"):
            self.admit(prod_job, smoke_seq, scope="smoke")
        # Each in its own scope is admitted.
        self.assertEqual(self.admit(smoke_job, smoke_seq, scope="smoke")["scope"], "smoke")
        self.assertEqual(self.admit(qual_job, qual_seq, scope="qualification")["scope"], "qualification")

    def test_job_admitted_once(self):
        seq = self.batch()
        jid, _, _ = self.pg_job(batch_seq=seq)
        self.admit(jid, seq)
        with self.admission_refused("already admitted"):
            self.admit(jid, seq)
        # Its round replaced by a second batch of the same inputs: the job is still admitted once.
        second = self.batch()
        with self.admission_refused("already admitted"):
            self.admit(jid, second)

    def test_qualification_or_smoke_entry_not_a_production_parent(self):
        for scope in ("smoke", "qualification"):
            with self.subTest(scope=scope):
                entry, _ = self.admitted(scope=scope)
                parent = entry["digests"]["summary.json"]
                seq = self.batch(round_index=10, parent=parent)
                jid, _, child = self.pg_job(batch_seq=seq, parent=parent, round_index=10)
                with self.admission_refused(f"has scope {scope}; a parent is a production entry or a base role"):
                    self.admit(jid, seq)
                # A production entry forged under it (no admission): the reader refuses the chain.
                self.fixture_entry(child, parent=parent, depth=2)
                with self.refused(f"has scope {scope}; ancestors are production entries or base roles"):
                    self.read(child)

    def test_admit_rechecks_cited_records(self):
        """A batch or parent entry whose cited host record is missing or different is refused at admission."""
        seq = self.batch()
        batch_job = ei.registry_entries(NEW)[seq - 1]["jobs"][0]
        (self.state / cb.JOBS_SUBDIR / f"{batch_job}.json").unlink()
        jid, _, _ = self.pg_job(batch_seq=seq)
        with self.admission_refused(f"job {batch_job} has no host job record"):
            self.admit(jid, seq)
        # A self-consistent parent entry the host never admitted (a fabricated record SHA).
        parent_dir = self.root / "artifacts/development/neural-combat/fabricated/policy"
        parent_sha = write_policy(parent_dir)
        self.fixture_entry(parent_dir, parent=PSHA, depth=1)
        seq = self.batch(round_index=10, parent=parent_sha)
        jid, _, _ = self.pg_job(batch_seq=seq, parent=parent_sha, round_index=10)
        with self.admission_refused("has no host job record"):
            self.admit(jid, seq)

    def test_state_directory_outside_the_repository(self):
        with self.admission_refused("inside the repository"):
            nr.admit_policy(job="pg-prod.u001.a1", batch_seq=1, config_sha=CONFIG_SHA, scope="production",
                            g_run=G_RUN, state_dir=self.root / "state")
        self.assertEqual(ei.SCOPES, cb.SCOPES)


class GuardTests(_Registry):
    def test_fabricated_child_of_import_refused(self):
        policy = self.root / "artifacts/development/neural-combat/run-decisions/fabricated/policy"
        write_policy(policy)  # a native block, the import as parent and reference, no entry
        with patch.object(builtins, "__import__", _refuse_torch):
            for reader in (lambda: self.read(policy),
                           lambda: run_policy.load_run_policy(policy, expected_epoch=NEW),
                           lambda: ei.require_loadable("run-policy", policy, expected_epoch=NEW, purpose="evaluate"),
                           lambda: stage2_player.stage2_summary(policy, sha((policy / "summary.json").read_bytes()),
                                                                expected_epoch=NEW)):
                with self.subTest(reader=reader), self.refused("not a pinned Ruling-1 import and not admitted"):
                    reader()

    def test_payload_changed_with_recomputed_summary_hashes_refused(self):
        entry, policy = self.admitted()
        self.assertEqual(self.read(policy).route, "admitted")
        (policy / "checkpoint-best.pt").write_bytes(b"swapped weights")
        summary = json.loads((policy / "summary.json").read_text())
        summary["hashes"]["checkpoint_sha256"] = sha(b"swapped weights")
        (policy / "summary.json").write_text(json.dumps(summary))
        with patch.object(builtins, "__import__", _refuse_torch):
            with self.refused("summary.json read does not match the admitted digest"):
                self.read(policy)
            with self.refused("does not match the admitted digest"):
                run_policy.load_run_policy(policy, expected_epoch=NEW)
            with self.refused("does not match the admitted digest"):
                stage2_player.load_stage2_policy(policy, sha((policy / "summary.json").read_bytes()),
                                                 expected_epoch=NEW)
        # Only the payload changed (the admitted summary restored): refused on the checkpoint digest.
        summary["hashes"]["checkpoint_sha256"] = entry["digests"]["checkpoint-best.pt"]
        (policy / "summary.json").write_text(json.dumps(summary, indent=1))
        self.assertEqual(sha((policy / "summary.json").read_bytes()), entry["digests"]["summary.json"])
        with self.refused("checkpoint-best.pt read does not match the admitted digest"):
            self.read(policy)

    def test_symlinked_component_or_file_refused(self):
        entry, policy = self.admitted()
        # A symlinked directory component on the way to the policy.
        lane_dir = policy.parent.parent
        alias = lane_dir.with_name("alias-lane")
        alias.symlink_to(lane_dir, target_is_directory=True)
        with self.refused("is a symlink"):
            self.read(alias / policy.parent.name / policy.name)
        # A symlinked policy directory and a symlinked file inside the admitted directory.
        link = policy.parent / "policy-link"
        link.symlink_to(policy, target_is_directory=True)
        with self.refused("symlink"):
            self.read(link)
        vocab = policy / "vocab.json"
        real = policy.parent / "vocab-real.json"
        vocab.rename(real)
        vocab.symlink_to(real)
        with self.refused("vocab.json is a symlink"):
            self.read(policy)
        vocab.unlink()
        real.rename(vocab)
        self.assertEqual(self.read(policy).route, "admitted")
        # A symlinked ancestor of the registry: the chain itself is refused.
        artifacts = self.root / "artifacts"
        moved = self.root / "artifacts-real"
        artifacts.rename(moved)
        artifacts.symlink_to(moved, target_is_directory=True)
        with self.refused("is a symlink"):
            ei.registry_entries(NEW)
        with self.refused("is a symlink"):
            self.read(policy)
        with self.admission_refused("not a plain directory"):
            nr._append_entry(NEW, {"kind": "arm", "scope": "production"})

    def test_path_alias_refused(self):
        _, policy = self.admitted()
        text = str(policy)
        parent, name = str(policy.parent), policy.name
        grand = policy.parent.parent
        for alias in (f"{parent}/./{name}", f"{grand}/../{grand.name}/{policy.parent.name}/{name}", f"{text}/",
                      f"{parent}//{name}", text[len(str(self.root)) + 1:]):
            with self.subTest(alias=alias), self.refused("alias|escape|absolute"):
                self.read(alias)
        self.assertEqual(self.read(text).route, "admitted")

    def test_escaped_path_refused(self):
        outside = self.root.parent / "outside/policy"
        write_policy(outside)
        with self.refused("outside the repository root"):
            self.read(outside)
        with self.refused("escape"):
            self.read(f"{self.root}/../outside/policy")

    def test_partial_directory_refused(self):
        entry, policy = self.admitted()
        partial = policy.with_name(f"policy.partial-{os.getpid()}")
        shutil.copytree(policy, partial)
        self.fixture_entry(partial, parent=PSHA, depth=1, digests=entry["digests"])
        with self.refused("partial publication"):
            self.read(partial)
        nested = partial / "inner"
        shutil.copytree(policy, nested)
        with self.refused("partial publication"):
            self.read(nested)

    def test_registry_chain_tamper_refused(self):
        _, policy = self.admitted()
        path = ei.registry_path(NEW)
        original = path.read_bytes()
        lines = original.splitlines()
        os.chmod(path, 0o644)

        def tampered(data: bytes, pattern: str) -> None:
            path.write_bytes(data)
            with self.subTest(pattern=pattern):
                with self.refused(pattern):
                    ei.registry_entries(NEW)
                with self.refused(pattern):
                    self.read(policy)
                with self.admission_refused(pattern):
                    nr.verify()

        rechained = json.loads(lines[0])
        rechained["round"] = 10
        tampered(ei.canonical_entry_line(rechained) + b"\n" + lines[1] + b"\n", "line 2: prev_sha256 does not chain")
        tampered(lines[1] + b"\n", "has seq 2, not 1")
        tampered(lines[1] + b"\n" + lines[0] + b"\n", "has seq 2, not 1")
        tampered(original[:-1], "does not end with a newline")
        tampered(lines[0] + b"\n\n" + lines[1] + b"\n", "line 2")
        spaced = json.dumps(json.loads(lines[0])).encode()
        tampered(spaced + b"\n" + lines[1] + b"\n", "not the canonical form")
        duplicate = lines[0][:-1] + b',"kind":"batch"}'
        tampered(duplicate + b"\n" + lines[1] + b"\n", "duplicate JSON key")
        unknown = json.loads(lines[1])
        unknown["note"] = "added"
        tampered(lines[0] + b"\n" + ei.canonical_entry_line(unknown) + b"\n", "a run-policy entry has exactly")
        # The last line rewritten (its chain still verifies): the reader refuses the relabel, and the host's recheck
        # refuses an entry its job record does not support.
        edited = json.loads(lines[1])
        edited["scope"] = "smoke"
        path.write_bytes(lines[0] + b"\n" + ei.canonical_entry_line(edited) + b"\n")
        with self.refused("admitted with scope smoke"):
            self.read(policy)
        with self.admission_refused("has scope production"):
            nr.recheck_entry(edited, self.state)
        edited = {**json.loads(lines[1]), "digests": {**json.loads(lines[1])["digests"], "vocab.json": "0" * 64}}
        path.write_bytes(lines[0] + b"\n" + ei.canonical_entry_line(edited) + b"\n")
        with self.refused("vocab.json read does not match the admitted digest"):
            self.read(policy)
        with self.admission_refused("digests are not job"):
            nr.recheck_entry(edited, self.state)
        path.write_bytes(original)
        self.assertEqual(self.read(policy).route, "admitted")

    def test_no_production_registry_flag(self):
        # No production function or command takes a registry path.
        for function in (ei.read_verified_run_policy, ei.registry_entries, ei.require_loadable, nr.admit_policy,
                         stage2_player.stage2_summary, run_policy.load_run_policy):
            with self.subTest(function=function.__qualname__):
                self.assertFalse({"registry", "registry_path", "path_override"} & set(
                    inspect.signature(function).parameters))
        for argv in (["verify", "--registry", "/x"], ["admit-policy", "--registry", "/x"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as raised:
                nr.main(argv)
            self.assertEqual(raised.exception.code, 2)
        self.assertNotIn("--registry", nr.build_parser().format_help())
        # A complete, self-consistent chain admitting a policy, at any path but the canonical one, is never read.
        policy = self.root / "artifacts/development/neural-combat/run-decisions/alternate/policy"
        write_policy(policy)
        canonical = ei.registry_path(NEW)
        self.fixture_entry(policy, parent=PSHA, depth=1)
        alternate = self.root / "alternate-registry" / canonical.name
        alternate.parent.mkdir()
        shutil.move(canonical, alternate)
        with self.refused("not admitted"):
            self.read(policy)
        # The canonical path derives from the (overridden) root alone.
        self.assertEqual(canonical, self.root / "artifacts/development/run-search-registry/gym-1.2.9.jsonl")
        with patch.object(ei, "_TEST_ROOT", None):
            self.assertEqual(ei.registry_path(NEW), REPO / "artifacts/development/run-search-registry/gym-1.2.9.jsonl")

    def test_registry_cycle_and_over_depth_refused(self):
        base = self.root / "artifacts/development/neural-combat/lineage"
        # A cycle: A's parent is B, B's parent is A.
        a, b = base / "a", base / "b"
        b_sha = fake_sha("b summary")
        a_sha = write_policy(a, parent=b_sha)
        self.fixture_entry(a, parent=b_sha, depth=2)
        nr._append_entry(NEW, {**self.fixture_entry_fields(b, parent=a_sha, depth=1),
                               "digests": {"summary.json": b_sha}})
        with self.refused("has a cycle"):
            self.read(a)
        # 33 entries deep (each the child of the previous; the first a child of the import).
        parent, last = PSHA, None
        for depth in range(1, 34):
            last = base / f"deep-{depth:02d}"
            summary = write_policy(last, parent=parent, weights=f"w{depth}".encode())
            self.fixture_entry(last, parent=parent, depth=min(depth, 32))
            parent = summary
        with self.refused("deeper than 32"):
            self.read(last)
        self.assertEqual(self.read(base / "deep-32").route, "admitted")
        # A recorded depth that is not the lineage's.
        wrong = base / "wrong-depth"
        write_policy(wrong)
        self.fixture_entry(wrong, parent=PSHA, depth=3)
        with self.refused("records depth 3, but its lineage has depth 1"):
            self.read(wrong)

    def fixture_entry_fields(self, directory: Path, *, parent: str, depth: int) -> dict:
        return {"kind": "run-policy", "scope": "production", "job": f"fixture.b{depth}.a1",
                "path": directory.relative_to(self.root).as_posix(), "job_record_sha256": fake_sha("record b"),
                "parent_sha256": parent, "depth": depth, "round": 9, "reward": None,
                "inputs": {"batch_seq": 1, "config_sha256": CONFIG_SHA, "g_run": G_RUN}}

    def test_registry_writable_in_runner_refused(self):
        _, policy = self.admitted()
        registry = ei.registry_path(NEW)
        output = self.root / "artifacts/development/neural-combat/runner-output"
        output.mkdir(parents=True)
        directory_mode = stat.S_IMODE(registry.parent.stat().st_mode)
        self.addCleanup(os.chmod, registry.parent, directory_mode)
        with patch.dict(os.environ, {ei.RUNNER_OUTPUT_ENV: str(output)}):
            # The host writer leaves the file read-only, but its directory is writable: refused in a runner.
            with self.refused("writable inside a runner"):
                ei.registry_entries(NEW)
            with self.refused("writable inside a runner"):
                self.read(policy)
            os.chmod(registry.parent, 0o555)
            self.assertEqual(self.read(policy).route, "admitted")  # the read-only mount's view
            os.chmod(registry.parent, directory_mode)
            os.chmod(registry, 0o644)
            os.chmod(registry.parent, 0o555)
            with self.refused("writable inside a runner"):
                self.read(policy)
            os.chmod(registry.parent, directory_mode)
            os.chmod(registry, 0o444)
        # A registry under the runner's output (a runner given the registry directory as its output).
        with patch.dict(os.environ, {ei.RUNNER_OUTPUT_ENV: str(registry.parent)}):
            os.chmod(registry.parent, 0o555)
            with self.refused("under the runner output"):
                ei.registry_entries(NEW)
        # Outside a runner the host reads it.
        os.chmod(registry.parent, directory_mode)
        self.assertEqual(len(ei.registry_entries(NEW)), 2)

    def test_registry_outside_writable_tree(self):
        with patch.object(ei, "_TEST_ROOT", None):
            root = ei.repository_root()
            registry = ei.registry_path(NEW)
        self.assertEqual(root, REPO)
        self.assertFalse(registry.is_relative_to(root / "artifacts/development/neural-combat"))
        self.assertFalse(registry.is_relative_to(root / rc.CANONICAL_LEDGER))
        for path in (registry, *registry.parents):
            if not path.is_relative_to(root):
                break
            with self.subTest(path=path), self.assertRaises(ValueError):
                rc._output_path(root, path)

    def test_real_mount_layout(self):
        """For one rendered command of each production kind, the real ``docker_command`` mounts the root read-only,
        the job output and nothing else writable; none of the writable mounts holds the registry or an ancestor."""
        with patch.object(ei, "_TEST_ROOT", None):
            registry = ei.registry_path(NEW)
        header = {"root": str(REPO), "profile": str(REPO / "configs/neural/gym-1.2.9/runtime.json"),
                  "authority": "mount layout test"}
        profile = SimpleNamespace(dependency_venv=Path("runtime/venv"), overlay=Path("runtime/overlay"))
        stand_in = {"boss-init": "run_policy_repair_entry.py", "check": "boss_rows_check.py"}
        kinds = [kind for kind, spec in cb.KINDS.items() if "production" in spec.scopes]
        self.assertEqual(set(kinds), {"rollout-chunk", "selection-chunk", "final-chunk", "pg-update", "boss-init",
                                      "check", "gated-selector"})
        for kind in kinds:
            with self.subTest(kind=kind):
                spec = cb.KINDS[kind]
                jid = cb.job_id("mounts", kind, 1)
                entry = spec.entry or stand_in[kind]
                args = ([next(iter(cb.native_suites()))] if kind == "gated-selector"
                        else [spec.output_flag, f"{cb.JOB_DIR_TOKEN}/{spec.output}"])
                argv = cb.render_argv(header, kind, "mounts", jid, 8.0, 3600.0, entry, {}, args)
                self.assertNotIn("--ledger-bind", argv)
                output = Path(argv[argv.index("--output") + 1])
                command = rc.docker_command(profile, root=Path(argv[argv.index("--root") + 1]), entry=entry,
                                            args=argv[argv.index("--") + 1:], output=output,
                                            name="spire-learn-runtime-" + "0" * 20, gpu_uuid=None, cpus=8.0,
                                            memory=spec.memory, env={}, image_id="sha256:" + "0" * 64,
                                            timeout_seconds=3600.0, ledger_bind=None)
                mounts = [command[index + 1] for index, token in enumerate(command) if token == "-v"]
                writable = []
                for mount in mounts:
                    source, destination, *mode = mount.split(":")
                    self.assertEqual(source, destination)
                    if mode != ["ro"]:
                        writable.append(Path(source))
                self.assertIn(f"{REPO}:{REPO}:ro", mounts)
                self.assertEqual(writable, [output])
                self.assertTrue(output.is_relative_to(REPO / "artifacts/development/neural-combat"))
                for path in writable:
                    self.assertFalse(registry.is_relative_to(path), f"{path} would expose {registry}")
                tmpfs = command[command.index("--tmpfs") + 1].split(":")[0]
                self.assertFalse(registry.is_relative_to(tmpfs))
        # The one other writable mount the runner allows, the gated tests' ledger file, is a file under
        # neural-combat: never the registry or an ancestor of it.
        ledger = REPO / rc.CANONICAL_LEDGER
        self.assertFalse(registry.is_relative_to(ledger))
        self.assertTrue(ledger.is_relative_to(REPO / "artifacts/development/neural-combat"))

    def test_production_gameplay_refuses_smoke_policy(self):
        entry, policy = self.admitted(scope="smoke")
        policy_sha = entry["digests"]["summary.json"]
        spec = full.parse_noncombat_player(f"stage2:{policy},sha={policy_sha}")
        with patch.object(builtins, "__import__", _refuse_torch):
            with self.refused("admitted with scope smoke .*not the requested scope production"):
                stage2_player.stage2_summary(policy, policy_sha, expected_epoch=NEW)
            with self.refused("admitted with scope smoke"):
                full._stage2_provenance(spec, 9, 1, expected_epoch=NEW)
            # The Stage-2 worker's model load (the cached loader the player uses), refused before torch.
            with self.refused("admitted with scope smoke"):
                stage2_player.load_stage2_policy(policy, policy_sha, expected_epoch=NEW)
            with self.refused("admitted with scope smoke"):
                stage2_player.Stage2Player(policy, expected_summary_sha256=policy_sha, sample=True, research_seed=1,
                                           round=9, run_index=0, expected_epoch=NEW)
            with self.refused("admitted with scope smoke"):
                run_policy.load_run_policy(policy, expected_epoch=NEW)
            # With the smoke scope it passes the guard: the summary, and the worker's load reaches torch.
            self.assertEqual(stage2_player.stage2_summary(policy, policy_sha, expected_epoch=NEW, scope="smoke")[
                "provenance"]["round"], 9)
            self.assertEqual(full._stage2_provenance(full.dataclasses.replace(spec, scope="smoke"), 9, 1,
                                                     expected_epoch=NEW, scope="smoke")["policy_summary_sha256"],
                             policy_sha)
            with self.assertRaises(TorchReached):
                stage2_player.load_stage2_policy(policy, policy_sha, expected_epoch=NEW, scope="smoke")
            with self.refused("not the requested scope qualification"):
                stage2_player.stage2_summary(policy, policy_sha, expected_epoch=NEW, scope="qualification")

    def test_resume_refused(self):
        _, policy = self.admitted()
        for purpose in ("evaluate", "warm_start"):
            self.assertEqual(self.read(policy, purpose=purpose).route, "admitted")
        with self.refused("resume is refused in rules epoch gym-1.2.9"):
            self.read(policy, purpose="resume")
        with self.refused("resume is refused"):
            ei.require_loadable("run-policy", policy, expected_epoch=NEW, purpose="resume")

    def test_pinned_import_still_loads_and_binds_its_bytes(self):
        from tests.unit.test_epoch_import import ruled_for, write_policy_source

        source = write_policy_source(self.root / "sources")
        dest = self.root / ei.IMPORT_ROOT / NEW / "stage2-policy"
        with patch.object(ei, "RULED_IMPORTS", ruled_for("stage2-policy", source)):
            receipt = ei.import_run_policy("stage2-policy", source, dest, NEW)
            pin = {"receipt_sha256": receipt.sha256,
                   "target_summary_sha256": receipt.document["target_summary_sha256"]}
            with patch.object(ei, "PINNED_IMPORTS", MappingProxyType({**ei.PINNED_IMPORTS, "stage2-policy": pin})):
                for scope in ei.SCOPES:  # a base role, for every scope
                    self.assertEqual(self.read(dest, scope=scope).route, "pinned-import")
                with self.refused("resume is refused"):
                    self.read(dest, purpose="resume")
                # The import reads its bytes once: a receipted tree read through a symlinked path is refused.
                link = dest.with_name("stage2-link")
                link.symlink_to(dest, target_is_directory=True)
                with self.refused("symlink"):
                    self.read(link)
                with self.assertRaisesRegex(EpochMismatchError, f"{OLD}, not {NEW}"):
                    self.read(self.root / "sources/policy-source")


if __name__ == "__main__":
    unittest.main()
