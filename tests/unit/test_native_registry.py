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
import subprocess
import tempfile
import threading
from collections import Counter
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.neural import cpu_budget as cb
from scripts.neural import full_run_entry as full
from scripts.neural import native_registry as nr
from scripts.neural import runtime_container as rc
from spire_learn.neural import epoch_import as ei
from spire_learn.neural import rollout_batch as rb
from spire_learn.neural import run_policy, run_policy_pg, stage2_player, win_counters
from spire_learn.neural.gym_contracts import PINNED_CONTRACT, EpochMismatchError
from spire_learn.neural.run_record import Option, RunStateRecord
from tests.support import impose_training_holds, lift_training_holds

REPO = Path(__file__).resolve().parents[2]
NEW, OLD = "gym-1.2.9", "gym-1.2.4"
G_RUN = "c" * 40
OTHER_REVISION = "d" * 40
# The arms' PG configs (Task 8 fix round 1): valid TOML the PG entry's loader parses, each pinned by its SHA-256. A1
# trains the floors return and A2 floors+wins-v1; admission binds a policy's reward to the config bytes it read.
A1_CONFIG_BYTES = b'# RUN-SEARCH A1 test pin: the floors return\nthreads = 1\nreward = "floors"\n'
A1_CONFIG_SHA = "ff19f693b9bdc12ca2490c378aacb49d2f5321bb6b21368df647a859146c6398"
A1_CONFIG_PATH = Path("configs/neural/run-decisions/run-search-a1.toml")
A2_CONFIG_BYTES = b'# RUN-SEARCH A2 test pin: the floors+wins-v1 return\nthreads = 1\nreward = "floors+wins-v1"\n'
A2_CONFIG_SHA = "a85aaee5740a58597441aa4552df4bd7d395e50ce6e1ab288b1d01d8d0f925e8"
A2_CONFIG_PATH = Path("configs/neural/run-decisions/run-search-a2.toml")
ARM_CONFIGS = {"a1": (A1_CONFIG_PATH, A1_CONFIG_BYTES, A1_CONFIG_SHA, "floors"),
               "a2": (A2_CONFIG_PATH, A2_CONFIG_BYTES, A2_CONFIG_SHA, "floors+wins-v1")}
CONFIG_BYTES, CONFIG_SHA, CONFIG_PATH = A1_CONFIG_BYTES, A1_CONFIG_SHA, A1_CONFIG_PATH
PSHA = ei.PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]
COUNTERS_COMMIT = "469bf4d077780f9c1278e0260b3af5f04018caf1"  # the Task 8 commit that introduced the win counters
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
                 extra: dict | None = None, reward: str | None = "floors") -> str:
    """A v4 PG output policy directory (fake bytes; the loader never reaches torch here). Returns its summary SHA.
    ``reward`` is the recorded ``provenance.reward`` (Task 8), None to record none."""
    directory.mkdir(parents=True)
    (directory / "config.toml").write_text("seed = 1\n")
    (directory / "vocab.json").write_text(json.dumps({"schema": "vocab"}))
    (directory / "checkpoint-best.pt").write_bytes(weights)
    provenance = {"round": round_index, "input_config_sha256": config_sha,
                  **({"reward": reward} if reward is not None else {}), **(extra or {})}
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


POLICY_FILES = ("summary.json", "config.toml", "vocab.json", "checkpoint-best.pt")


@contextlib.contextmanager
def counting_opens():
    """Record the path argument of every ``os.open`` (a name relative to a directory descriptor, or a path)."""
    opened, real = [], os.open

    def counting(path, flags, *args, **kwargs):
        opened.append(os.path.basename(os.fspath(path)))
        return real(path, flags, *args, **kwargs)

    with patch("os.open", counting):
        yield opened


S1_CHECKPOINT = fake_sha("s1")


def chunk_summary(*, round_index: int = 9, parent: str = PSHA, epoch: str = NEW, checkpoint: str = S1_CHECKPOINT,
                  first: int = 0, count: int = 256) -> dict:
    """A rollout chunk summary in the real producer's shape (``full_run_entry``; e.g. stage2-r40 chunk 0)."""
    return {"schema": nr.CHUNK_SUMMARY_SCHEMA, "aggregates": {"runs": count, "deaths": count},
            "provenance": {"rules_epoch": epoch, "runs": [first, count], "checkpoint": {"sha256": checkpoint},
                           "panel": {"name": "stage2-train", "round": round_index, "replica": 200},
                           "stage2": {"architecture": "run-policy-arch-v4", "policy_summary_sha256": parent,
                                      "round": round_index, "sample": True, "policy_round": 8}}}


# -- realistic stage2-train chunks (Task 7: admit-batch and load_admitted_batch) ------------------------------------

S1CK = ei.PINNED_IMPORTS["s1"]["target_checkpoint_sha256"]
ROLLOUT_SEED = 2026120201
IDENTITY = {"search_player": "teacher:onemove-10x-v2", "search_kinds": ["elite", "boss"],
            "search_config_sha256": rb.SCFG, "search_teacher_config": {"name": "onemove-10x-v2", "playouts": 10},
            "search_teachers_sha256": fake_sha("teachers"), "search_calibrated": False}
CAPACITY_DETAIL = {"group": "combat_cards", "required": 1025, "capacity": 1024}
_RECORD = RunStateRecord("ironclad", 20, 1, 5, 50, 80, 100, (), (), (), (False,) * 3, boss="slime_boss").to_json()
_OPTIONS = [Option("key", "emerald_key").to_json(), Option("skip", "skip").to_json()]


def won_run(run_id: str, index: int, events, *, episode_return: float = 20.0, round_index: int = 9,
            parent: str = PSHA) -> tuple[dict, list[dict], list[dict]]:
    """One run in ``full_run_entry``'s shape with its public win counters (RUN-SEARCH M1 Task 8): its run row's
    fields (no ``seed``), fight rows and policy rows. Each event is one decision: ``("decision", return_before)`` a
    scored ``policy:potion_reward`` row, ``(kind, outcome)`` a one-decision fight of ``kind`` (``hallway``, ``elite``,
    ``boss``) that exits with ``outcome``. A fight is finished at the next decision (so ``settled_before`` is its
    decision + 1; the last event's fight settles at the terminal step, the run's ``decisions``)."""
    fights, decisions, bonus = [], [], []
    for number, event in enumerate(events):
        if event[0] == "decision":
            won = Counter(fight["kind"] for fight in bonus if fight["settled_before"] <= number)
            decisions.append({"run": run_id, "decision": number, "type": "potion_reward",
                              "rule": "policy:potion_reward", "record": _RECORD, "options": _OPTIONS,
                              "scores": [0.0, 0.0], "chosen": 0, "virtual": False, "return_before": event[1],
                              "partition": "train", "round": round_index, "policy_summary_sha256": parent,
                              "sampled": True, "logp": -0.5, "elites_won_before": won["elite"],
                              "bosses_won_before": won["boss"]})
            continue
        kind, outcome = event
        case_id = f"{run_id}/fight-{len(fights):03d}"
        fights.append({"run": index, "run_id": run_id, "case_id": case_id, "kind": kind, "outcome": outcome})
        if outcome == "victory" and kind in ("elite", "boss"):
            bonus.append({"case_id": case_id, "kind": kind, "settled_before": number + 1})
    run = {"index": index, "run_id": run_id, "censored": False, "censor_reason": None, "decisions": len(events),
           "fights": len(fights), "noncombat_decisions": len(decisions), "mechanical": 0,
           "heuristic_rules": {"policy:potion_reward": len(decisions)} if decisions else {},
           "episode_return": episode_return, "elites_won": sum(fight["kind"] == "elite" for fight in bonus),
           "bosses_won": sum(fight["kind"] == "boss" for fight in bonus), "bonus_fights": bonus}
    return run, fights, decisions


# A run that wins two elites and a boss: rows before (0, 0) and (1, 1); the last elite is a terminal win.
WINS_STORY = (("decision", 0.0), ("elite", "victory"), ("boss", "victory"), ("decision", 10.0), ("elite", "victory"))
# The two Act 3 bosses back to back, no decision between them: a legitimate jump of 2.
ACT3_STORY = (("decision", 0.0), ("hallway", "victory"), ("boss", "victory"), ("boss", "victory"),
              ("decision", 5.0))


def chunk_files(first: int, count: int, *, round_index: int = 9, parent: str = PSHA, identity: dict | None = None,
                censored=(), stories=None, counters: bool = True) -> dict[str, bytes]:
    """A complete ``stage2-train`` chunk in ``full_run_entry``'s shape: its summary (the scheduled seeds, the pinned
    Gym, S1 and the sampled parent), and one run row, one fight row and one scored policy row per run. A run index in
    ``censored`` is fault-censored (a Capacity fault after 7 committed decisions). ``stories`` (a ``won_run`` event
    list, or a map from run index to one) plays those runs instead. Every run row and decision row carries the public
    win counters (none won: the one fight is a hallway) unless ``counters`` is False (a pre-Task-8 chunk)."""
    indices = range(first, first + count)
    seeds = [full.stage2_train_seed("ironclad", round_index, index) for index in indices]
    provenance = {"schema": nr.CHUNK_SUMMARY_SCHEMA, "gym_revision": PINNED_CONTRACT.source_revision,
                  "rules_epoch": NEW, "checkpoint": {"sha256": S1CK, "files": {"model.pt": fake_sha("model")}},
                  "panel": {"name": "stage2-train", "partition": "train", "round": round_index, "replica": 200},
                  "stage2": {"architecture": "run-policy-arch-v4", "policy_summary_sha256": parent,
                             "round": round_index, "policy_round": 8, "sample": True, "research_seed": ROLLOUT_SEED},
                  "partition": "train", "character": "ironclad", "runs": [first, count], "run_seeds": seeds,
                  "seed": ROLLOUT_SEED, "smoke": False}
    if identity is not None:
        provenance.update(identity, branch_refusal_fallback="combat_player")
    runs, fights, decisions = [], [], []
    for index, seed in zip(indices, seeds):
        run_id = full.run_id(index, panel="stage2-train")
        story = stories.get(index) if isinstance(stories, dict) else stories
        if story is not None:
            run, run_fights, run_decisions = won_run(run_id, index, story, round_index=round_index, parent=parent)
            runs.append({"seed": seed, **run})
            fights.extend(run_fights)
            decisions.extend(run_decisions)
            continue
        run = {"index": index, "seed": seed, "run_id": run_id, "censored": False, "censor_reason": None,
               "decisions": 10, "fights": 1, "noncombat_decisions": 1, "mechanical": 0,
               "heuristic_rules": {"policy:potion_reward": 1}, "episode_return": 5.0}
        if index in censored:
            run.update(censored=True, censor_reason="capacity", censor_detail=CAPACITY_DETAIL,
                       censor_fight=f"{run_id}/fight-000", decisions=7)
        if counters:
            run.update(elites_won=0, bosses_won=0, bonus_fights=[])
        runs.append(run)
        fights.append({"run": index, "run_id": run_id, "case_id": f"{run_id}/fight-000", "kind": "hallway",
                       "outcome": "victory"})
        decisions.append({"run": run_id, "decision": 2, "type": "potion_reward", "rule": "policy:potion_reward",
                          "record": _RECORD, "options": _OPTIONS, "scores": [0.0, 0.0], "chosen": 0,
                          "virtual": False, "return_before": 1.0, "partition": "train", "round": round_index,
                          "policy_summary_sha256": parent, "sampled": True, "logp": -0.5,
                          **({"elites_won_before": 0, "bosses_won_before": 0} if counters else {})})
    summary = {"schema": nr.CHUNK_SUMMARY_SCHEMA, "aggregates": {"runs": count}, "provenance": provenance}

    def lines(rows):
        return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()

    return {"summary.json": json.dumps(summary).encode(), "runs.jsonl": lines(runs), "fights.jsonl": lines(fights),
            "policy_decisions.jsonl": lines(decisions)}


def gameplay_args(first: int, count: int, *, round_index: int = 9, parent: str = PSHA, root: Path = REPO) -> list:
    """A rollout job's entry arguments, as the plan renders them."""
    stage2 = root / ei.IMPORT_ROOT / NEW / "stage2-policy"
    return ["--panel", "stage2-train", "--round", str(round_index), "--runs", f"{first}:{count}", "--seed",
            str(ROLLOUT_SEED), "--combat-player", f"student:{root / ei.IMPORT_ROOT / NEW / 's1'}",
            "--noncombat-player", f"stage2:{stage2},sha={parent},sample=on", "--parallel", "8",
            "--output", f"{cb.JOB_DIR_TOKEN}/run"]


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
        self.enterContext(patch.object(nr, "_TEST_STATE_DIR", self.state))
        (self.root / CONFIG_PATH).parent.mkdir(parents=True)
        for path, data, _, _ in ARM_CONFIGS.values():
            (self.root / path).write_bytes(data)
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

    def rollout_job(self, *, scope: str = "production", lane: str = "rollouts", **chunk) -> tuple[str, dict]:
        """A rollout-chunk job whose output holds a realistic chunk summary (``chunk_summary(**chunk)``, or the raw
        ``summary`` given)."""
        document = chunk.pop("summary", None)
        document = chunk_summary(**chunk) if document is None else document

        def build(output: Path) -> None:
            output.mkdir()
            (output / "summary.json").write_text(json.dumps(document))
            (output / "runs.jsonl").write_text("{}\n")

        kind = "qual-rollout" if scope == "qualification" else "rollout-chunk"
        return self.job(kind, scope=scope, lane=lane, build=build)

    def batch(self, *, scope: str = "production", round_index: int = 9, parent: str = PSHA,
              claim: dict | None = None, **chunk) -> int:
        """A rollout job and a batch entry citing it, appended directly (a host recheck re-derives it from the job).
        Without ``chunk``: a realistic 4-run chunk (``chunk_job``) and the entry ``admit-batch`` would write for it.
        ``chunk`` instead shapes a bare attested chunk summary (``rollout_job``) for the attested-claim refusals;
        ``claim`` overrides the batch entry's claims."""
        lane = f"{scope[:4]}-r{round_index}"
        if chunk:
            jid, record = self.rollout_job(scope=scope, lane=lane,
                                           **{"round_index": round_index, "parent": parent, **chunk})
            checkpoint, count = S1_CHECKPOINT, 256
        else:
            jid, record = self.chunk_job(0, 4, scope=scope, lane=lane, round_index=round_index, parent=parent)
            checkpoint, count = S1CK, 4
        entry = nr._append_entry(NEW, {
            "kind": "batch", "scope": scope, "round": round_index, "parent_sha256": parent, "rules_epoch": NEW,
            "combat_checkpoint_sha256": checkpoint, "search_identity": None, **(claim or {}),
            "scheduled": {"first": 0, "count": count}, "replaced": [], "index_set": [[0, count]], "jobs": [jid],
            "digests": {jid: record["end"]["digests"]}, "job_record_sha256s": {jid: self.record_sha(jid)},
            "win_counters": "reconciled"})
        return entry["seq"]

    def legacy_batch(self, *, revision: str = nr.PRE_COUNTER_REVISION, counters: bool = False,
                     lane: str = "legacy-r9") -> int:
        """A batch entry admitted before Task 8, as the Task 7 code wrote it (no ``win_counters``), citing a realistic
        4-run chunk played at ``revision`` (default the last pre-counter revision) without counters."""
        jid, record = self.chunk_job(0, 4, lane=lane, revision=revision, counters=counters)
        entry = nr._append_entry(NEW, {
            "kind": "batch", "scope": "production", "round": 9, "parent_sha256": PSHA, "rules_epoch": NEW,
            "combat_checkpoint_sha256": S1CK, "search_identity": None,
            "scheduled": {"first": 0, "count": 4}, "replaced": [], "index_set": [[0, 4]], "jobs": [jid],
            "digests": {jid: record["end"]["digests"]}, "job_record_sha256s": {jid: self.record_sha(jid)}})
        self.assertEqual(set(entry), ei.LEGACY_BATCH_ENTRY_FIELDS)
        return entry["seq"]

    def chunk_job(self, first: int, count: int, *, scope: str = "production", round_index: int = 9,
                  parent: str = PSHA, lane: str = "a1-r9", identity: dict | None = None, censored=(), edit=None,
                  revision: str = G_RUN, failed: bool = False, inline_runs: bool = False,
                  argv_round: int | None = None, argv_parent: str | None = None, stories=None,
                  counters: bool = True) -> tuple[str, dict]:
        """A rollout job of ``scope`` that played ``first:count``; ``edit(files)`` changes the chunk's bytes before
        the supervisor digests them, and a ``failed`` job's record ends in a runner failure."""
        files = chunk_files(first, count, round_index=round_index, parent=parent, identity=identity,
                            censored=censored, stories=stories, counters=counters)
        if edit is not None:
            edit(files)

        def build(output: Path) -> None:
            output.mkdir()
            for name, data in files.items():
                if data is not None:
                    (output / name).write_bytes(data)

        kind = rb.ROLLOUT_KINDS[scope]
        # argv_round / argv_parent: what the job actually renders, where it differs from what it registers (expect).
        args = gameplay_args(first, count, round_index=round_index if argv_round is None else argv_round,
                             parent=parent if argv_parent is None else argv_parent, root=self.root)
        if inline_runs:  # --runs=FIRST:COUNT, the inline spelling the renderer and gameplay parser accept
            at = args.index("--runs")
            args[at:at + 2] = [f"--runs={first}:{count}"]
        jid, record = self.job(kind, scope=scope, lane=lane, build=build, revision=revision, entry_args=args,
                               expect={"round": round_index, "parent_sha256": parent})
        if failed:
            record["end"].update(status="failed", runner_success=False, process_exit=1, final_exit_status=1)
            self.write_record(record)
        return jid, record

    def parent_dir(self, parent: str) -> str:
        """Where a PG job's ``--parent`` points: the pinned import for PSHA, else the admitted entry's directory."""
        if parent == PSHA:
            return str(self.root / nr.import_path(NEW))
        for entry in ei.registry_entries(NEW):
            if entry["kind"] == "run-policy" and entry["digests"]["summary.json"] == parent:
                return str(self.root / entry["path"])
        return str(self.root / "artifacts/development/neural-combat/unadmitted/policy")

    def pg_args(self, *, parent: str, batch_seq: int, round_index: int, scope: str = "production",
                config: str = "a1") -> list[str]:
        """The PG entry's arguments as Task 7 renders them (registry epoch: ``--batch-seq``, no ``--rollouts``; a
        nonproduction scope names its ``--batch-scope``)."""
        return ["--parent", self.parent_dir(parent), "--reference", str(self.root / nr.import_path(NEW)),
                "--batch-seq", str(batch_seq), "--config", str(self.root / ARM_CONFIGS[config][0]),
                "--round", str(round_index),
                "--search-identity", "none", "--combat-checkpoint", fake_sha("s1"),
                *(["--batch-scope", scope] if scope != "production" else []),
                "--output", f"{cb.JOB_DIR_TOKEN}/policy"]

    def pg_job(self, *, scope: str = "production", batch_seq: int = 1, parent: str = PSHA, round_index: int = 9,
               expect: dict | None = None, args=None, revision: str = G_RUN, config: str = "a1",
               **policy) -> tuple[str, dict, Path]:
        """A PG job registered as Task 7 will register it: all four ``--expect`` inputs and the bound entry flags.
        ``args`` edits the rendered entry arguments; ``expect`` replaces the registered expectations. ``config`` names
        the arm config it reads (``ARM_CONFIGS``); its output records that config's SHA-256 and reward unless
        ``config_sha`` or ``reward`` say otherwise."""
        kind = nr.PG_KINDS[scope]
        weights = f"weights {self.labels}".encode()
        _, _, config_sha, reward = ARM_CONFIGS[config]
        policy = {"config_sha": config_sha, "reward": reward, **policy}
        entry_args = self.pg_args(parent=parent, batch_seq=batch_seq, round_index=round_index, scope=scope,
                                  config=config)
        if args is not None:
            entry_args = args(entry_args)
        if expect is None:
            expect = {"parent_sha256": parent, "batch_seq": batch_seq, "config_sha256": config_sha,
                      "round": round_index, "search_identity": "none"}
        jid, record = self.job(kind, scope=scope, expect=expect, lane=f"pg-{scope[:4]}", entry_args=entry_args,
                               revision=revision, build=lambda output: write_policy(
                                   output, parent=parent, batch_seq=batch_seq, round_index=round_index,
                                   weights=weights, **policy))
        return jid, record, Path(record["entry_output"])

    def admit(self, jid: str, batch_seq: int = 1, *, scope: str = "production", config_sha: str = CONFIG_SHA,
              g_run: str = G_RUN) -> dict:
        return nr.admit_policy(job=jid, batch_seq=batch_seq, config_sha=config_sha, scope=scope, g_run=g_run)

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

    def rewrite_entry(self, seq: int, mutate) -> None:
        """Rewrite one registry entry in place and rebuild a self-consistent chain (what a forger would write)."""
        path = ei.registry_path(NEW)
        entries = [dict(entry) for entry in ei.registry_entries(NEW)]
        mutate(entries[seq - 1])
        data, previous = b"", ei.ZERO_SHA256
        for entry in entries:
            entry["prev_sha256"] = previous
            line = ei.canonical_entry_line(entry)
            data += line + b"\n"
            previous = sha(line)
        os.chmod(path, 0o644)
        path.write_bytes(data)
        self.assertEqual(len(ei.registry_entries(NEW)), len(entries))

    def assert_refused_without_hanging(self, call, pattern: str, fifo: Path) -> None:
        """``call()`` must raise ``AdmissionRefused`` matching ``pattern`` promptly; a reader stuck on ``fifo`` is
        released and the test fails."""
        outcome = []

        def run() -> None:
            try:
                call()
            except BaseException as error:
                outcome.append(error)
            else:
                outcome.append(None)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(timeout=10)
        if worker.is_alive():
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            worker.join(timeout=10)
            self.fail(f"blocked opening {fifo}")
        self.assertIsInstance(outcome[0], nr.AdmissionRefused, outcome[0])
        self.assertRegex(str(outcome[0]), pattern)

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
                                                                 "parent_sha256": PSHA, "round": 9,
                                                                 "search_identity": "none"})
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
                          "parent_sha256": PSHA, "depth": 1, "round": 9, "reward": "floors",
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
                "--scope", "production", "--g-run", G_RUN]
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
        jid, _, _ = self.pg_job(batch_seq=seq, revision=OTHER_REVISION)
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

    def test_admit_policy_variant_lineage(self):
        """Task 8: a PG output records its reward variant (``provenance.reward``), which the entry records and the
        recheck rederives; a run-policy parent must have been trained under the same variant (the pinned import and
        a boss-init, the base roles, carry none). A1 and A2 read their own pinned configs."""
        for config, (path, data, digest, reward) in ARM_CONFIGS.items():
            self.assertEqual(sha(data), digest)
            self.assertEqual(run_policy_pg.parse_pg_config((self.root / path).read_bytes()).reward, reward)
        wins = "floors+wins-v1"
        for reward, pattern in ((None, "provenance.reward is None"), ("wins", "provenance.reward is 'wins'")):
            with self.subTest(reward=reward):
                seq = self.batch()
                jid, _, _ = self.pg_job(batch_seq=seq, reward=reward)
                with self.admission_refused(pattern):
                    self.admit(jid, seq)
        seq = self.batch()
        jid, _, _ = self.pg_job(batch_seq=seq, config="a2")
        parent_entry = self.admit(jid, seq, config_sha=A2_CONFIG_SHA)  # a child of the pinned import, either variant
        self.assertEqual(parent_entry["reward"], wins)
        parent = parent_entry["digests"]["summary.json"]
        child_seq = self.batch(round_index=10, parent=parent)
        jid, _, _ = self.pg_job(batch_seq=child_seq, parent=parent, round_index=10, config="a1")
        with self.admission_refused("was trained under reward 'floors\\+wins-v1', not 'floors'"):
            self.admit(jid, child_seq)
        jid, _, _ = self.pg_job(batch_seq=child_seq, parent=parent, round_index=10, config="a2")
        self.assertEqual(self.admit(jid, child_seq, config_sha=A2_CONFIG_SHA)["reward"], wins)
        # An entry whose recorded reward is not its attested summary's is refused by the host recheck.
        self.rewrite_entry(parent_entry["seq"], lambda entry: entry.update(reward="floors"))
        with self.admission_refused("its reward 'floors' is not what its attested summary records"):
            nr.recheck_entry(ei.registry_entries(NEW)[parent_entry["seq"] - 1], ei.registry_entries(NEW))

    def test_policy_reward_bound_to_its_config(self):
        """Fix round 1: the reward a PG output claims is its config's effective reward, parsed (by the PG entry's own
        loader) from the very bytes whose SHA-256 the job's inputs bind, at admission and on every recheck."""
        seq = self.batch()
        for config, claimed, effective in (("a1", "floors+wins-v1", "floors"), ("a2", "floors", "floors+wins-v1")):
            with self.subTest(config=config):
                jid, _, _ = self.pg_job(batch_seq=seq, config=config, reward=claimed)
                with self.admission_refused(f"its reward {claimed!r} is not its --config's effective reward "
                                            f"{effective!r}".replace("+", "\\+")):
                    self.admit(jid, seq, config_sha=ARM_CONFIGS[config][2])
        # A config the PG loader refuses (not TOML, or an unknown variant) is refused too.
        for name, data in (("garbage.toml", b"run-search pg config\n"), ("mystery.toml", b'reward = "wins"\n')):
            with self.subTest(config=name):
                path = self.root / "configs/neural/run-decisions" / name
                path.write_bytes(data)
                jid, _, _ = self.pg_job(
                    batch_seq=seq, config_sha=sha(data), expect={
                        "parent_sha256": PSHA, "batch_seq": seq, "config_sha256": sha(data), "round": 9,
                        "search_identity": "none"},
                    args=lambda args: [str(path) if i and args[i - 1] == "--config" else arg
                                       for i, arg in enumerate(args)])
                with self.admission_refused("is not a valid PG config"):
                    self.admit(jid, seq, config_sha=sha(data))
        # The recheck: an entry (and its summary) claiming floors+wins-v1 over the A1 config, written directly.
        jid, record, policy = self.pg_job(batch_seq=seq, config="a1", reward="floors+wins-v1")
        prefix = "policy/"
        forged = nr._append_entry(NEW, {
            "kind": "run-policy", "scope": "production", "job": jid, "path": policy.relative_to(self.root).as_posix(),
            "digests": {name[len(prefix):]: digest for name, digest in record["end"]["digests"].items()},
            "job_record_sha256": self.record_sha(jid), "parent_sha256": PSHA,
            "depth": 1, "round": 9, "reward": "floors+wins-v1",
            "inputs": {"batch_seq": seq, "config_sha256": A1_CONFIG_SHA, "g_run": G_RUN}})
        with self.admission_refused("its reward 'floors\\+wins-v1' is not its --config's effective reward 'floors'"):
            nr.recheck_entry(forged, ei.registry_entries(NEW))

    def test_counted_policy_needs_reconciled_batch(self):
        """Fix round 1: a floors+wins-v1 policy must cite a batch whose counters admit-batch reconciled; a pre-Task-8
        batch (no counters) trains floors only."""
        seq = self.legacy_batch()
        jid, _, _ = self.pg_job(batch_seq=seq, config="a2")
        with self.admission_refused("trains only on a counter-reconciled batch; batch 1 records win_counters None"):
            self.admit(jid, seq, config_sha=A2_CONFIG_SHA)
        jid, _, _ = self.pg_job(batch_seq=seq, config="a1")
        self.assertEqual(self.admit(jid, seq)["reward"], "floors")
        # On a reconciled batch the same A2 output is admitted.
        reconciled = self.batch()
        jid, _, _ = self.pg_job(batch_seq=reconciled, config="a2")
        self.assertEqual(self.admit(jid, reconciled, config_sha=A2_CONFIG_SHA)["reward"], "floors+wins-v1")
        # A forged A2 entry over the counterless batch is refused by the recheck too.
        jid, record, policy = self.pg_job(batch_seq=seq, config="a2")
        forged = nr._append_entry(NEW, {
            "kind": "run-policy", "scope": "production", "job": jid, "path": policy.relative_to(self.root).as_posix(),
            "digests": {name[len("policy/"):]: digest for name, digest in record["end"]["digests"].items()},
            "job_record_sha256": self.record_sha(jid), "parent_sha256": PSHA, "depth": 1, "round": 9,
            "reward": "floors+wins-v1", "inputs": {"batch_seq": seq, "config_sha256": A2_CONFIG_SHA, "g_run": G_RUN}})
        with self.admission_refused("trains only on a counter-reconciled batch"):
            nr.recheck_entry(forged, ei.registry_entries(NEW))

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

    def test_batch_claims_checked_against_attested_chunks(self):
        """The batch's claimed round, parent, rules epoch and checkpoint are what its jobs' attested chunk summaries
        (the bytes their recorded digests cover) record; an empty summary attests nothing."""
        cases = {
            "round": ({"claim": {"round": 10}}, 10, PSHA, "attested chunk round is 9, not the batch's 10"),
            "parent": ({"claim": {"parent_sha256": fake_sha("claimed")}}, 9, fake_sha("claimed"),
                       "attested chunk parent"),
            "rules epoch": ({"epoch": OLD}, 9, PSHA, "attested chunk rules epoch is 'gym-1.2.4'"),
            "checkpoint": ({"checkpoint": fake_sha("other s1")}, 9, PSHA, "attested chunk combat checkpoint"),
            "empty summary": ({"summary": {}}, 9, PSHA, "is not a spire-learn-full-run-v1 stage-2 chunk summary"),
            "flat summary": ({"summary": {"schema": nr.CHUNK_SUMMARY_SCHEMA, "round": 9}}, 9, PSHA,
                             "stage-2 chunk summary"),
        }
        for name, (shape, round_index, parent, pattern) in cases.items():
            with self.subTest(name):
                seq = self.batch(**shape)
                jid, _, _ = self.pg_job(batch_seq=seq, parent=parent, round_index=round_index)
                with self.admission_refused(pattern):
                    self.admit(jid, seq)
        # A rollout job registered for another round than the batch claims.
        rollout, record = self.rollout_job(lane="expect")
        record["expect"]["round"] = 7
        self.write_record(record)
        batch = nr._append_entry(NEW, {
            "kind": "batch", "scope": "production", "round": 9, "parent_sha256": PSHA, "rules_epoch": NEW,
            "combat_checkpoint_sha256": S1_CHECKPOINT, "search_identity": None,
            "scheduled": {"first": 0, "count": 256}, "replaced": [], "index_set": [[0, 256]], "jobs": [rollout],
            "digests": {rollout: record["end"]["digests"]}, "job_record_sha256s": {rollout: self.record_sha(rollout)},
            "win_counters": "reconciled"})
        jid, _, _ = self.pg_job(batch_seq=batch["seq"])
        with self.admission_refused("registered expecting round 7, not the batch's 9"):
            self.admit(jid, batch["seq"])
        # The shared helper accepts the real producer's shape.
        good, good_record = self.rollout_job(lane="good")
        self.assertEqual(nr.attested_chunk_summary(good_record, round_index=9, parent_sha256=PSHA, rules_epoch=NEW,
                                                   combat_checkpoint_sha256=S1_CHECKPOINT)["provenance"]["runs"],
                         [0, 256])

    def test_ancestor_claims_checked_against_attested_summary(self):
        for name, mutate, pattern in (
                ("batch seq", lambda entry: entry["inputs"].update(batch_seq=entry["inputs"]["batch_seq"] + 40),
                 "its batch seq .* is not what its attested summary records"),
                ("config", lambda entry: entry["inputs"].update(config_sha256=fake_sha("other config")),
                 "its input config SHA-256 .* is not what its attested summary records")):
            with self.subTest(name):
                parent, _ = self.admitted()
                parent_sha = parent["digests"]["summary.json"]
                seq = self.batch(round_index=10, parent=parent_sha)
                jid, _, _ = self.pg_job(batch_seq=seq, parent=parent_sha, round_index=10)
                self.rewrite_entry(parent["seq"], mutate)
                with self.admission_refused(pattern):
                    self.admit(jid, seq)
        # The reference: an entry citing a real, successful job whose attested summary names another reference.
        seq = self.batch()
        jid, record, policy = self.pg_job(batch_seq=seq, reference=fake_sha("other reference"))
        prefix = "policy/"
        forged = nr._append_entry(NEW, {
            "kind": "run-policy", "scope": "production", "job": jid, "path": policy.relative_to(self.root).as_posix(),
            "digests": {name[len(prefix):]: digest for name, digest in record["end"]["digests"].items()},
            "job_record_sha256": self.record_sha(jid), "parent_sha256": PSHA, "depth": 1, "round": 9,
            "reward": "floors", "inputs": {"batch_seq": seq, "config_sha256": CONFIG_SHA, "g_run": G_RUN}})
        with self.admission_refused("its reference .* is not what its attested summary records"):
            nr.recheck_entry(forged, ei.registry_entries(NEW))

    def test_damaged_final_manifest_refused_without_blocking(self):
        """A cited job's final manifest replaced by a FIFO (or a symlink) is a refusal, never a hang under the lock."""
        # On a batch's rollout job.
        seq = self.batch()
        rollout = ei.registry_entries(NEW)[seq - 1]["jobs"][0]
        rollout_dir = Path(json.loads((self.state / cb.JOBS_SUBDIR / f"{rollout}.json").read_text())["job_dir"])
        jid, _, _ = self.pg_job(batch_seq=seq)
        manifest = rollout_dir / "manifest-final.json"
        manifest.unlink()
        os.mkfifo(manifest)
        self.assert_refused_without_hanging(lambda: self.admit(jid, seq),
                                            "final manifest cannot be read.*not a regular file", manifest)
        manifest.unlink()
        manifest.symlink_to(rollout_dir / "elsewhere.json")
        with self.admission_refused("final manifest cannot be read.*symlink"):
            self.admit(jid, seq)
        # On an ancestor policy's job.
        parent, _ = self.admitted()
        parent_sha = parent["digests"]["summary.json"]
        child_seq = self.batch(round_index=10, parent=parent_sha)
        child, _, _ = self.pg_job(batch_seq=child_seq, parent=parent_sha, round_index=10)
        parent_dir = Path(json.loads((self.state / cb.JOBS_SUBDIR / f"{parent['job']}.json").read_text())["job_dir"])
        manifest = parent_dir / "manifest-final.json"
        manifest.unlink()
        os.mkfifo(manifest)
        self.assert_refused_without_hanging(lambda: self.admit(child, child_seq),
                                            f"job {parent['job']}: its final manifest cannot be read", manifest)

    def test_state_directory_outside_the_repository(self):
        with patch.object(nr, "_TEST_STATE_DIR", self.root / "state"), self.admission_refused("inside the repository"):
            nr.admit_policy(job="pg-prod.u001.a1", batch_seq=1, config_sha=CONFIG_SHA, scope="production",
                            g_run=G_RUN)
        self.assertEqual(ei.SCOPES, cb.SCOPES)

    def test_job_records_only_from_the_supervisor_trust_root(self):
        """Production admission reads job records only from the supervisor's host state: no command or function
        takes another state directory, and ``state``, ``jobs`` and the record are reached without following a
        symlink."""
        self.assertNotIn("state_dir", inspect.signature(nr.admit_policy).parameters)
        self.assertNotIn("--state-dir", nr.build_parser().format_help())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            nr.main(["admit-policy", "--job", "pg-prod.u001.a1", "--batch-seq", "1", "--config-sha", CONFIG_SHA,
                     "--scope", "production", "--g-run", G_RUN, "--state-dir", str(self.state)])
        self.assertEqual(raised.exception.code, 2)
        with patch.object(nr, "_TEST_STATE_DIR", None):
            self.assertEqual(nr.state_directory(), Path(os.path.expanduser(cb.DEFAULT_STATE_DIR)).absolute())
        seq = self.batch()
        jid, _, _ = self.pg_job(batch_seq=seq)
        # A symlinked state/jobs descendant: the same records, reached through a link, are refused.
        for component in (self.state / "state", self.state / "state" / "jobs"):
            with self.subTest(component=component.name):
                real = component.with_name(component.name + "-real")
                component.rename(real)
                component.symlink_to(real, target_is_directory=True)
                with self.admission_refused("is not a plain directory of the supervisor state"):
                    self.admit(jid, seq)
                component.unlink()
                real.rename(component)
        record = self.state / cb.JOBS_SUBDIR / f"{jid}.json"
        moved = self.state / "elsewhere.json"
        record.rename(moved)
        record.symlink_to(moved)
        with self.admission_refused("cannot be opened"):
            self.admit(jid, seq)
        record.unlink()
        moved.rename(record)
        self.assertEqual(self.admit(jid, seq)["job"], jid)

    def test_admit_requires_registered_pg_inputs(self):
        seq = self.batch()
        inputs = {"parent_sha256": PSHA, "batch_seq": seq, "config_sha256": CONFIG_SHA, "round": 9,
                  "search_identity": "none"}
        for key in inputs:  # each expectation missing
            with self.subTest(missing=key):
                jid, _, _ = self.pg_job(batch_seq=seq, expect={k: v for k, v in inputs.items() if k != key})
                with self.admission_refused(f"registered without expect {key}"):
                    self.admit(jid, seq)
        jid, _, _ = self.pg_job(batch_seq=seq, expect={**inputs, "parent_sha256": fake_sha("other parent")})
        with self.admission_refused("registered expecting parent_sha256"):
            self.admit(jid, seq)
        jid, _, _ = self.pg_job(batch_seq=seq, expect={**inputs, "search_identity": fake_sha("identity")})
        with self.admission_refused("registered expecting search_identity"):
            self.admit(jid, seq)
        identity_file = self.root / "configs/neural/run-decisions/search-identity.json"
        identity_file.write_text(json.dumps(IDENTITY))
        other_config = self.root / "configs/neural/run-decisions/other.toml"
        other_config.write_bytes(b"another config\n")
        linked_config = self.root / "configs/neural/run-decisions/linked.toml"
        linked_config.symlink_to(self.root / CONFIG_PATH)

        def replace(flag, value):
            return lambda args: [value if i and args[i - 1] == flag else arg for i, arg in enumerate(args)]

        cases = {
            "batch seq": (replace("--batch-seq", str(seq + 1)), "has --batch-seq"),
            "round": (replace("--round", "10"), "has --round 10, not 9"),
            "config bytes": (replace("--config", str(other_config)), "does not have the admitted config"),
            "config symlink": (replace("--config", str(linked_config)), "is a symlink"),
            "config outside": (replace("--config", "/etc/hostname"), "not an absolute, plain path under this"),
            "reference": (replace("--reference", str(self.root / "artifacts/other")), "--reference .* is not the "
                                                                                    "pinned import"),
            "parent": (replace("--parent", str(self.root / "artifacts/other")), "--parent .* is not the pinned"),
            "missing config": (lambda args: args[:args.index("--config")] + args[args.index("--config") + 2:],
                               "must name --config exactly once"),
            "twice": (lambda args: [*args, "--round", "9"], "must name --round exactly once"),
            "rollouts": (lambda args: [*args, "--rollouts", "/chunks"], "read rollouts by path"),
            "search identity": (replace("--search-identity", str(identity_file)), "is not the batch's search identity"),
            "no search identity": (lambda args: [arg for i, arg in enumerate(args) if "--search-identity" not in
                                                 (arg, args[i - 1] if i else None)],
                                   "must name --search-identity exactly once"),
            "batch scope": (lambda args: [*args, "--batch-scope", "smoke"], "--batch-scope"),
            "abbreviation": (lambda args: [*args, "--refer", "/x"], "abbreviates a bound input option"),
        }
        for name, (edit, pattern) in cases.items():
            with self.subTest(argv=name):
                jid, _, _ = self.pg_job(batch_seq=seq, args=edit)
                with self.admission_refused(pattern):
                    self.admit(jid, seq)
        self.assertEqual(len(ei.registry_entries(NEW)), 1)

    def test_recheck_refuses_a_batch_citing_a_failed_or_foreign_job(self):
        for kind, failed, pattern in (("check", True, "is a check job, not rollout-chunk"),
                                      ("rollout-chunk", True, "did not succeed"),
                                      ("rollout-chunk", False, None)):
            with self.subTest(kind=kind, failed=failed):
                if kind == "check":
                    jid, record = self.job(kind, lane="cited", build=lambda output: output.write_text("{}"))
                else:
                    jid, record = self.chunk_job(0, 4, lane="cited")
                if failed:
                    record["end"].update(status="failed", runner_success=False)
                    self.write_record(record)
                batch = nr._append_entry(NEW, {
                    "kind": "batch", "scope": "production", "round": 9, "parent_sha256": PSHA, "rules_epoch": NEW,
                    "combat_checkpoint_sha256": S1CK, "search_identity": None,
                    "scheduled": {"first": 0, "count": 4}, "replaced": [], "index_set": [[0, 4]],
                    "jobs": [jid], "digests": {jid: record["end"]["digests"]},
                    "job_record_sha256s": {jid: self.record_sha(jid)}, "win_counters": "reconciled"})
                update, _, _ = self.pg_job(batch_seq=batch["seq"])
                if pattern is None:
                    self.assertEqual(self.admit(update, batch["seq"])["job"], update)
                else:
                    with self.admission_refused(pattern):
                        self.admit(update, batch["seq"])

    def test_rewritten_ancestor_parent_link_refused(self):
        first, _ = self.admitted()
        first_sha = first["digests"]["summary.json"]
        second, _ = self.admitted(parent=first_sha, round_index=10)
        second_sha = second["digests"]["summary.json"]
        seq = self.batch(round_index=11, parent=second_sha)
        jid, _, _ = self.pg_job(batch_seq=seq, parent=second_sha, round_index=11)
        # The second entry's parent link rewritten to the import (depth 1), its path and digests kept, the chain
        # rebuilt: the lineage verifies, but its attested summary names the first policy.
        self.rewrite_entry(second["seq"], lambda entry: entry.update(parent_sha256=PSHA, depth=1))
        with self.admission_refused(f"its parent {PSHA} is not the parent its attested summary records"):
            self.admit(jid, seq)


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
            nr.recheck_entry(edited)
        edited = {**json.loads(lines[1]), "digests": {**json.loads(lines[1])["digests"], "vocab.json": "0" * 64}}
        path.write_bytes(lines[0] + b"\n" + ei.canonical_entry_line(edited) + b"\n")
        with self.refused("vocab.json read does not match the admitted digest"):
            self.read(policy)
        with self.admission_refused("digests are not job"):
            nr.recheck_entry(edited)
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
                                      "check", "gated-selector", "recipe-eval", "label-chunk", "distill-train"})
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

    def test_outside_path_refused_before_any_open(self):
        outside = self.root.parent / "outside/policy"
        write_policy(outside)
        partial = self.root / f"artifacts/development/neural-combat/run.partial-{os.getpid()}/policy"
        write_policy(partial)
        for path, pattern in ((outside, "outside the repository root"), (partial, "partial publication")):
            with self.subTest(path=path.name), counting_opens() as opened:
                with self.refused(pattern):
                    self.read(path)
            self.assertEqual(opened, [])

    def test_intermediate_symlink_refused_before_any_file_read(self):
        _, policy = self.admitted()
        lane_dir = policy.parent.parent
        alias = lane_dir.with_name("alias-lane")
        alias.symlink_to(lane_dir, target_is_directory=True)
        with counting_opens() as opened, self.refused(f"{alias} is a symlink"):
            self.read(alias / policy.parent.name / policy.name)
        self.assertFalse(set(opened) & set(POLICY_FILES), opened)

    def test_fifo_leaf_refused_without_blocking(self):
        _, policy = self.admitted()
        (policy / "vocab.json").unlink()
        os.mkfifo(policy / "vocab.json")
        outcome = []

        def read() -> None:
            try:
                self.read(policy)
            except BaseException as error:  # reported to the test thread
                outcome.append(error)
            else:
                outcome.append(None)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        reader.join(timeout=10)
        if reader.is_alive():  # the reader blocked on the FIFO: release it, then fail
            os.close(os.open(policy / "vocab.json", os.O_WRONLY | os.O_NONBLOCK))
            reader.join(timeout=10)
            self.fail("the reader blocked opening a FIFO leaf")
        self.assertIsInstance(outcome[0], ei.NativeTrustError)
        self.assertIn("vocab.json is not a regular file", str(outcome[0]))

    def test_gameplay_keeps_the_raw_path_spelling(self):
        entry, policy = self.admitted()
        policy_sha = entry["digests"]["summary.json"]
        for alias in (f"{policy}/", f"{policy.parent}/./{policy.name}"):
            spec = full.parse_noncombat_player(f"stage2:{alias},sha={policy_sha}")
            self.assertEqual(spec.policy, alias)
            context = SimpleNamespace(noncombat=spec, round_index=9, rules_epoch=NEW)
            env = SimpleNamespace(observation_spec=lambda: {})
            with self.subTest(alias=alias), patch.object(builtins, "__import__", _refuse_torch):
                with self.refused("aliased path"):
                    full._stage2_provenance(spec, 9, 1, expected_epoch=NEW)
                with self.refused("aliased path"):
                    full.noncombat_player(context, None, env=env, research_seed=1, run_index=0)
                with self.refused("aliased path"):
                    run_policy.load_run_policy(alias, expected_epoch=NEW)
        # The plain spelling passes the guard (the worker's load then reaches torch).
        spec = full.parse_noncombat_player(f"stage2:{policy},sha={policy_sha}")
        self.assertEqual(full._stage2_provenance(spec, 9, 1, expected_epoch=NEW)["policy_summary_sha256"], policy_sha)
        with patch.object(builtins, "__import__", _refuse_torch), self.assertRaises(TorchReached):
            full.noncombat_player(SimpleNamespace(noncombat=spec, round_index=9, rules_epoch=NEW), None,
                                  env=SimpleNamespace(observation_spec=lambda: {}), research_seed=1, run_index=0)

    def test_require_loadable_keeps_the_raw_path_spelling(self):
        _, policy = self.admitted()
        ei.require_loadable("run-policy", str(policy), expected_epoch=NEW, purpose="evaluate")
        for alias in (f"{policy}/", f"{policy.parent}/./{policy.name}"):
            with self.subTest(alias=alias), counting_opens() as opened, self.refused("aliased path"):
                ei.require_loadable("run-policy", alias, expected_epoch=NEW, purpose="evaluate")
            self.assertEqual(opened, [])

    def test_stage1_provenance_reads_through_the_guard(self):
        """Stage-1 provenance in a registry epoch reads the policy only through the verified reader: an alias of the
        pinned import is refused before any open, and the plain path records the verified summary."""
        from tests.unit.test_epoch_import import ruled_for, write_policy_source

        source = write_policy_source(self.root / "sources")
        dest = self.root / ei.IMPORT_ROOT / NEW / "stage2-policy"
        with patch.object(ei, "RULED_IMPORTS", ruled_for("stage2-policy", source)):
            receipt = ei.import_run_policy("stage2-policy", source, dest, NEW)
            pin = {"receipt_sha256": receipt.sha256,
                   "target_summary_sha256": receipt.document["target_summary_sha256"]}
            with patch.object(ei, "PINNED_IMPORTS", MappingProxyType({**ei.PINNED_IMPORTS, "stage2-policy": pin})):
                for alias in (f"{dest}/", f"{dest.parent}/./{dest.name}"):
                    spec = full.parse_noncombat_player(f"stage1:{alias},arm=card-only")
                    self.assertEqual(spec.policy, alias)
                    with self.subTest(alias=alias), counting_opens() as opened, self.refused("aliased path"):
                        full._stage1_provenance(spec, "selection-256", expected_epoch=NEW)
                    self.assertEqual(opened, [])
                spec = full.parse_noncombat_player(f"stage1:{dest},arm=card-only")
                with counting_opens() as opened:
                    provenance = full._stage1_provenance(spec, "selection-256", expected_epoch=NEW)
                self.assertEqual(provenance["policy_summary_sha256"], pin["target_summary_sha256"])
                self.assertEqual(Counter(opened)["summary.json"], 1)
                # A policy that is neither the import nor admitted is refused there too.
                stray = self.root / "artifacts/development/neural-combat/stage1-stray"
                write_policy(stray)
                with self.refused("not a pinned Ruling-1 import and not admitted"):
                    full._stage1_provenance(full.parse_noncombat_player(f"stage1:{stray},arm=card-only"),
                                            "selection-256", expected_epoch=NEW)

    def test_registry_directory_created_concurrently(self):
        """Two first admissions: the directory appears between this writer's look and its mkdir. A plain directory
        is accepted; a symlink planted in its place is refused before the lock."""
        real_mkdir = Path.mkdir

        def racing(target):
            def mkdir(path, *args, **kwargs):
                if path.name == "run-search-registry" and not os.path.lexists(path):
                    target(path)
                    raise FileExistsError(17, "created concurrently", str(path))
                return real_mkdir(path, *args, **kwargs)
            return mkdir

        with patch.object(Path, "mkdir", racing(lambda path: real_mkdir(path))):
            self.assertEqual(self.batch(), 1)
        shutil.rmtree(self.root / ei.REGISTRY_DIR)
        elsewhere = self.root.parent / "planted"
        elsewhere.mkdir()
        with patch.object(Path, "mkdir", racing(lambda path: path.symlink_to(elsewhere, target_is_directory=True))), \
                self.admission_refused("is not a plain directory"):
            nr._append_entry(NEW, {"kind": "arm", "scope": "production"})
        self.assertEqual(list(elsewhere.iterdir()), [])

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
                # One read: each receipted file and the receipt are opened once; nothing rehashes the tree.
                with patch.object(ei, "_tree_files", side_effect=AssertionError("tree rehashed")), \
                        patch.object(ei, "file_sha256", side_effect=AssertionError("file rehashed")), \
                        counting_opens() as opened:
                    files = self.read(dest)
                self.assertEqual(files.route, "pinned-import")
                counts = Counter(opened)
                self.assertEqual({name: counts[name] for name in (*POLICY_FILES, ei.RECEIPT_NAME)},
                                 dict.fromkeys((*POLICY_FILES, ei.RECEIPT_NAME), 1))
                self.assertEqual(files.config, (source / "config.toml").read_bytes())
                for scope in ei.SCOPES:  # a base role, for every scope
                    self.assertEqual(self.read(dest, scope=scope).route, "pinned-import")
                # The tree is still exactly the receipt's: an extra file, or a changed file, is refused.
                (dest / "extra.json").write_text("{}")
                with self.assertRaisesRegex(ei.EpochImportError, "does not match its receipt: extra.json"):
                    self.read(dest)
                (dest / "extra.json").unlink()
                original = (dest / "vocab.json").read_bytes()
                (dest / "vocab.json").write_bytes(b"other vocab")
                with self.assertRaisesRegex(ei.EpochImportError, "does not match its receipt: vocab.json changed"):
                    self.read(dest)
                (dest / "vocab.json").write_bytes(original)
                with self.refused("resume is refused"):
                    self.read(dest, purpose="resume")
                # The import reads its bytes once: a receipted tree read through a symlinked path is refused.
                link = dest.with_name("stage2-link")
                link.symlink_to(dest, target_is_directory=True)
                with self.refused("symlink"):
                    self.read(link)
                with self.assertRaisesRegex(EpochMismatchError, f"{OLD}, not {NEW}"):
                    self.read(self.root / "sources/policy-source")


class _Batches(_Registry):
    """Rollout jobs with realistic chunks, admitted through ``admit-batch``."""

    def pinned_import(self, source: Path | None = None) -> tuple[Path, str]:
        """A receipted stand-in for the stage-2 import at its canonical path, pinned for this test (with
        ``run_policy_pg.PG_REFERENCES``); ``source`` is a gym-1.2.4 policy directory (default: fake bytes, round 8).
        Returns the import's directory and its summary SHA-256 (this test's ``PSHA``)."""
        from tests.unit.test_epoch_import import ruled_for, write_policy_source

        if source is None:
            source = write_policy_source(self.root.parent / "sources")
        dest = self.root / ei.IMPORT_ROOT / NEW / "stage2-policy"
        self.enterContext(patch.object(ei, "RULED_IMPORTS", ruled_for("stage2-policy", source)))
        receipt = ei.import_run_policy("stage2-policy", source, dest, NEW)
        psha = receipt.document["target_summary_sha256"]
        pin = {"receipt_sha256": receipt.sha256, "target_summary_sha256": psha}
        self.enterContext(patch.object(ei, "PINNED_IMPORTS", MappingProxyType({**ei.PINNED_IMPORTS,
                                                                               "stage2-policy": pin})))
        self.enterContext(patch.object(run_policy_pg, "PG_REFERENCES", MappingProxyType({NEW: psha})))
        return dest, psha

    def small_spare(self) -> None:
        """A test-scale stand-in for the M1 spare table: schedule ``0:8`` in chunks of 4 has the spare ``8:4`` (the
        real table names only ``0:16384`` -> ``16384:256`` and ``0:8192`` -> ``8192:256``)."""
        self.enterContext(patch.object(nr, "SPARE_RANGES", MappingProxyType({(0, 8): (8, 4)})))

    def chunk_jobs(self, scheduled: int, size: int, **options) -> list[str]:
        return [self.chunk_job(first, size, **options)[0] for first in range(0, scheduled, size)]

    def admit_batch(self, jobs, *, scope: str = "production", round_index: int = 9, parent: str = PSHA,
                    scheduled=None, identity: dict | None = None, replaces=(), g_run: str = G_RUN) -> dict:
        if scheduled is None:
            scheduled = (0, 8)
        return nr.admit_batch(scope=scope, round_index=round_index, parent_sha=parent, scheduled=scheduled,
                              search_identity=identity, jobs=list(jobs), replaces=list(replaces), g_run=g_run)

    def load(self, seq: int, *, scope: str = "production", round_index: int = 9, parent: str = PSHA,
             identity: dict | None = None, epoch: str = NEW, checkpoint: str = S1CK, reward: str = "floors"):
        with lift_training_holds("pg"):
            return run_policy_pg.load_admitted_batch(seq, round=round_index, parent_sha256=parent,
                                                     search_identity=identity, expected_epoch=epoch,
                                                     combat_checkpoint_sha256=checkpoint, scope=scope,
                                                     reward=reward)


def edit_jsonl(name: str, select, change):
    """A ``chunk_job`` edit: ``change(row)`` on every row of chunk file ``name`` that ``select(row)`` picks."""
    def edit(files):
        rows = [json.loads(line) for line in files[name].splitlines()]
        for row in rows:
            if select(row):
                change(row)
        files[name] = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    return edit


def first_run(row) -> bool:
    return row.get("run_id", row.get("run")) == full.run_id(0, panel="stage2-train")


class WinCounterAdmissionTests(_Batches):
    """``admit-batch`` reconciles the public win counters (spec §3) whenever they are present, through the one shared
    check (``win_counters.check_win_counters``) the PG loader runs under ``floors+wins-v1``."""

    def story_jobs(self, story=WINS_STORY, *, edit=None, lane="wins") -> list[str]:
        return [self.chunk_job(0, 4, stories=story, edit=edit, lane=lane)[0],
                self.chunk_job(4, 4, stories=story, lane=lane)[0]]

    def test_counters_reconciled_at_admission(self):
        """Admission and the loader run the one shared check, once per run (C19)."""
        shared = win_counters.check_win_counters
        self.assertIs(run_policy_pg.check_win_counters, shared)
        with patch.object(win_counters, "check_win_counters", wraps=shared) as admitted:
            seq = self.admit_batch(self.story_jobs())["seq"]
        self.assertEqual(sorted(call.args[0]["index"] for call in admitted.call_args_list), list(range(8)))
        with patch.object(run_policy_pg, "check_win_counters", wraps=shared) as loaded:
            rows = self.load(seq, reward="floors+wins-v1")
        self.assertEqual(loaded.call_count, 8)
        self.assertEqual([row.return_to_go for row in rows], [34.0, 12.0] * 8)

    def test_adjacent_act3_bosses_jump_two(self):
        seq = self.admit_batch(self.story_jobs(ACT3_STORY, lane="act3"))["seq"]
        rows = self.load(seq, reward="floors+wins-v1")
        self.assertEqual([(row.elites_won_before, row.bosses_won_before) for row in rows][:2], [(0, 0), (0, 2)])
        self.assertEqual([row.return_to_go for row in rows][:2], [40.0, 15.0])

    def refused_story(self, edit, pattern, *, story=WINS_STORY, lane="refused"):
        with self.admission_refused(pattern):
            self.admit_batch(self.story_jobs(story, edit=edit, lane=lane))
        self.assertEqual(ei.registry_entries(NEW), ())

    def test_counter_jump_without_settled_win_refused(self):
        jump = edit_jsonl("policy_decisions.jsonl", lambda row: first_run(row) and row["decision"] == 0,
                          lambda row: row.update(bosses_won_before=1))
        self.refused_story(jump, "jump without a settled win")

    def test_counter_decrease_refused(self):
        decrease = edit_jsonl("policy_decisions.jsonl", lambda row: first_run(row) and row["decision"] == 2,
                              lambda row: row.update(elites_won_before=0))
        self.refused_story(decrease, "decrease",
                           story=(("elite", "victory"), ("decision", 0.0), ("decision", 1.0)))

    def test_bonus_fights_mismatch_with_fights_refused(self):
        cases = {
            "escaped": edit_jsonl("fights.jsonl", lambda row: first_run(row) and row["case_id"].endswith("-000"),
                                  lambda row: row.update(outcome="escaped")),
            "kind": edit_jsonl("fights.jsonl", lambda row: first_run(row) and row["kind"] == "boss",
                               lambda row: row.update(kind="hallway")),
            "total": edit_jsonl("runs.jsonl", first_run, lambda row: row.update(bosses_won=2)),
        }
        for name, edit in cases.items():
            with self.subTest(name):
                self.refused_story(edit, "not its fight rows' elite and boss victories|bosses_won is 2",
                                   lane=f"mismatch-{name}")

    def test_missing_owned_row_refused(self):
        drop = edit_jsonl("policy_decisions.jsonl", lambda row: first_run(row) and row["decision"] == 3,
                          lambda row: row.update(drop=True))

        def dropped(files):
            drop(files)
            files["policy_decisions.jsonl"] = b"".join(line for line in files["policy_decisions.jsonl"].splitlines(
                keepends=True) if b'"drop": true' not in line)

        self.refused_story(dropped, "scored policy rows|owned row is missing")
        # The shared check names it too, on the same rows (the run's heuristic_rules still count the row).
        files = chunk_files(0, 4, stories=WINS_STORY)
        dropped(files)
        runs = [json.loads(line) for line in files["runs.jsonl"].splitlines()]
        rows = [json.loads(line) for line in files["policy_decisions.jsonl"].splitlines()]
        fights = [json.loads(line) for line in files["fights.jsonl"].splitlines()]
        with self.assertRaisesRegex(win_counters.WinCounterError, "owned row is missing"):
            win_counters.check_win_counters(runs[0], [r for r in rows if r["run"] == runs[0]["run_id"]],
                                            [f for f in fights if f["run_id"] == runs[0]["run_id"]])

    def test_counters_partial_refused(self):
        """Counters on some rows only are refused."""
        def strip(row):
            for field in ("elites_won", "bosses_won", "bonus_fights", "elites_won_before", "bosses_won_before"):
                row.pop(field, None)

        self.refused_story(edit_jsonl("policy_decisions.jsonl", first_run, strip), "elites_won_before",
                           lane="partial-rows")
        self.refused_story(edit_jsonl("runs.jsonl", first_run, strip), "bonus_fights|elites_won", lane="partial-run")

    def test_fresh_counterless_batch_refused(self):
        """Fix round 1: every new batch carries complete counter evidence, whatever reward will train on it (A1 and
        A2 share one batch); a batch with every counter field missing is refused, whatever revision its jobs ran at."""
        for revision in (G_RUN, nr.PRE_COUNTER_REVISION):
            with self.subTest(revision=revision):
                jobs = self.chunk_jobs(8, 4, lane=f"absent-{revision[:4]}", revision=revision, counters=False)
                with self.admission_refused("its rows carry no win counters; a new batch must carry complete counter "
                                            "evidence"):
                    self.admit_batch(jobs, g_run=revision)
        self.assertEqual(ei.registry_entries(NEW), ())
        entry = self.admit_batch(self.chunk_jobs(8, 4, lane="present"))
        self.assertEqual(entry["win_counters"], "reconciled")
        self.assertEqual(set(entry), ei.BATCH_ENTRY_FIELDS)

    def test_legacy_batch_recheck(self):
        """Fix round 1: the recheck of a batch entry admitted before Task 8 (no ``win_counters``) accepts its
        counterless chunks only when its jobs ran at ``PRE_COUNTER_REVISION`` or an ancestor (Git ancestry in this
        checkout), never on the absence of the fields alone; a new-format entry's claim is rederived."""
        self.assertTrue(nr.predates_counters(nr.PRE_COUNTER_REVISION))
        self.assertFalse(nr.predates_counters(COUNTERS_COMMIT))
        self.assertFalse(nr.predates_counters(G_RUN))
        self.assertFalse(nr.predates_counters("HEAD"))
        seq = self.legacy_batch()
        nr.recheck_entry(ei.registry_entries(NEW)[seq - 1], ei.registry_entries(NEW))
        # An ancestor of the pre-counter revision is pre-Task-8 evidence too.
        parent_rev = subprocess.run(["git", "-C", str(nr._CHECKOUT), "rev-parse", f"{nr.PRE_COUNTER_REVISION}^"],
                                    capture_output=True, text=True, check=True).stdout.strip()
        seq = self.legacy_batch(revision=parent_rev, lane="legacy-older")
        nr.recheck_entry(ei.registry_entries(NEW)[seq - 1], ei.registry_entries(NEW))
        # The same pre-Task-8 shape at a revision that has the counters, or at no known commit: refused.
        for revision, lane in ((COUNTERS_COMMIT, "legacy-new"), (G_RUN, "legacy-unknown")):
            with self.subTest(revision=revision):
                seq = self.legacy_batch(revision=revision, lane=lane)
                with self.admission_refused("records no win_counters .* only pre-Task-8 evidence may lack the "
                                            "counters"):
                    nr.recheck_entry(ei.registry_entries(NEW)[seq - 1], ei.registry_entries(NEW))
        # A new-format entry (win_counters "reconciled") over counterless chunks is refused: its claim is rederived.
        jid, record = self.chunk_job(0, 4, lane="forged-claim", counters=False)
        forged = nr._append_entry(NEW, {
            "kind": "batch", "scope": "production", "round": 9, "parent_sha256": PSHA, "rules_epoch": NEW,
            "combat_checkpoint_sha256": S1CK, "search_identity": None,
            "scheduled": {"first": 0, "count": 4}, "replaced": [], "index_set": [[0, 4]], "jobs": [jid],
            "digests": {jid: record["end"]["digests"]}, "job_record_sha256s": {jid: self.record_sha(jid)},
            "win_counters": "reconciled"})
        with self.admission_refused("its rows carry no win counters"):
            nr.recheck_entry(forged, ei.registry_entries(NEW))

    def a2_policy_entry(self, batch_seq: int) -> tuple[dict, str]:
        """An A2 run-policy entry citing batch ``batch_seq``, written directly (as a forger, or an older admission,
        would leave it) over a real PG job; returns the entry and its summary SHA-256."""
        jid, record, policy = self.pg_job(batch_seq=batch_seq, config="a2")
        entry = nr._append_entry(NEW, {
            "kind": "run-policy", "scope": "production", "job": jid, "path": policy.relative_to(self.root).as_posix(),
            "digests": {name[len("policy/"):]: digest for name, digest in record["end"]["digests"].items()},
            "job_record_sha256": self.record_sha(jid), "parent_sha256": PSHA, "depth": 1, "round": 9,
            "reward": "floors+wins-v1",
            "inputs": {"batch_seq": batch_seq, "config_sha256": A2_CONFIG_SHA, "g_run": G_RUN}})
        return entry, entry["digests"]["summary.json"]

    def test_policy_recheck_rederives_its_batch_marker(self):
        """Fix round 2: a counted policy's recheck relies on its batch's win_counters marker only after rechecking that
        batch, both standalone and as an ancestor inside a child's admission; one admission reads each batch at most
        once."""
        jid, record = self.chunk_job(0, 4, lane="forged-marker", counters=False)
        forged = nr._append_entry(NEW, {
            "kind": "batch", "scope": "production", "round": 9, "parent_sha256": PSHA, "rules_epoch": NEW,
            "combat_checkpoint_sha256": S1CK, "search_identity": None,
            "scheduled": {"first": 0, "count": 4}, "replaced": [], "index_set": [[0, 4]], "jobs": [jid],
            "digests": {jid: record["end"]["digests"]}, "job_record_sha256s": {jid: self.record_sha(jid)},
            "win_counters": "reconciled"})
        policy, policy_sha = self.a2_policy_entry(forged["seq"])
        # Standalone: the policy recheck rechecks the cited batch and refuses its forged marker.
        with self.admission_refused("its rows carry no win counters"):
            nr.recheck_entry(policy, ei.registry_entries(NEW))
        # As an ancestor: a child's admission rechecks its parent, and so the parent's batch.
        child_batch = self.batch(round_index=10, parent=policy_sha)
        child, _, _ = self.pg_job(batch_seq=child_batch, parent=policy_sha, round_index=10, config="a2")
        with self.admission_refused("its rows carry no win counters"):
            self.admit(child, child_batch, config_sha=A2_CONFIG_SHA)
        # The same lineage over a genuinely reconciled batch: accepted, each batch read once.
        genuine = self.batch()
        policy, policy_sha = self.a2_policy_entry(genuine)
        nr.recheck_entry(policy, ei.registry_entries(NEW))
        child_batch = self.batch(round_index=10, parent=policy_sha)
        child, _, _ = self.pg_job(batch_seq=child_batch, parent=policy_sha, round_index=10, config="a2")
        with patch.object(nr, "_recheck_batch", wraps=nr._recheck_batch) as rechecked:
            self.assertEqual(self.admit(child, child_batch, config_sha=A2_CONFIG_SHA)["parent_sha256"], policy_sha)
        self.assertEqual(sorted(call.args[0]["seq"] for call in rechecked.call_args_list),
                         sorted([genuine, child_batch]))
        # The per-operation cache: one recheck however often the batch is cited; an edited entry is a new key.
        entries = ei.registry_entries(NEW)
        checked: dict = {}
        with patch.object(nr, "_recheck_batch", wraps=nr._recheck_batch) as rechecked:
            for _ in range(3):
                nr.recheck_entry(policy, entries, checked=checked)
                nr.recheck_entry(entries[genuine - 1], entries, checked=checked)
            self.assertEqual(rechecked.call_count, 1)
            with self.admission_refused("its index set"):
                nr.recheck_entry({**entries[genuine - 1], "index_set": [[0, 3]]}, entries, checked=checked)
            self.assertEqual(rechecked.call_count, 2)
        # A floors policy does not rely on the marker: its recheck reads no batch.
        jid, _, _ = self.pg_job(batch_seq=genuine, config="a1")
        floors = self.admit(jid, genuine)
        with patch.object(nr, "_recheck_batch", wraps=nr._recheck_batch) as rechecked:
            nr.recheck_entry(floors, ei.registry_entries(NEW))
        self.assertEqual(rechecked.call_count, 0)


class BatchAdmissionTests(_Batches):
    def test_admit_batch_round_trip(self):
        jobs = self.chunk_jobs(8, 4)
        entry = self.admit_batch(jobs)
        self.assertEqual(set(entry), ei.BATCH_ENTRY_FIELDS)
        self.assertEqual({key: entry[key] for key in ("seq", "kind", "scope", "round", "parent_sha256", "rules_epoch",
                                                      "combat_checkpoint_sha256", "search_identity", "scheduled",
                                                      "replaced", "index_set", "jobs")},
                         {"seq": 1, "kind": "batch", "scope": "production", "round": 9, "parent_sha256": PSHA,
                          "rules_epoch": NEW, "combat_checkpoint_sha256": S1CK, "search_identity": None,
                          "scheduled": {"first": 0, "count": 8}, "replaced": [], "index_set": [[0, 8]],
                          "jobs": jobs})
        self.assertEqual(entry["job_record_sha256s"], {jid: self.record_sha(jid) for jid in jobs})
        for jid in jobs:
            self.assertEqual(entry["digests"][jid], nr.load_job(jid)[0]["end"]["digests"])
        rows = self.load(1)
        self.assertEqual((rows.batch_seq, rows.search_identity, rows.scope, rows.total_runs, len(rows)),
                         (1, None, "production", 8, 8))
        self.assertEqual([chunk["job"] for chunk in rows.chunks], jobs)
        # Each job is admitted once, and the CLI refuses with exit 2.
        with self.admission_refused("already admitted"):
            self.admit_batch(jobs)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(nr.main(["admit-batch", "--scope", "production", "--round", "9", "--parent-sha", PSHA,
                                      "--scheduled", "0:8", "--search-identity", "none", "--jobs", *jobs,
                                      "--g-run", G_RUN]), 2)
        self.assertIn("already admitted", err.getvalue())

    def test_cli_admit_batch(self):
        jobs = self.chunk_jobs(8, 4, identity=IDENTITY)
        identity = self.root.parent / "identity.json"
        identity.write_text(json.dumps(IDENTITY, indent=2))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(nr.main(["admit-batch", "--scope", "production", "--round", "9", "--parent-sha", PSHA,
                                      "--scheduled", "0:8", "--search-identity", str(identity), "--jobs", *jobs,
                                      "--g-run", G_RUN]), 0)
        self.assertEqual(json.loads(out.getvalue())["search_identity"], IDENTITY)
        self.assertEqual(self.load(1, identity=IDENTITY).search_identity, IDENTITY)

    def test_batch_refuses_mixed_revision(self):
        jobs = [self.chunk_job(0, 4)[0], self.chunk_job(4, 4, revision=OTHER_REVISION)[0]]
        with self.admission_refused(f"not clean at --g-run {G_RUN}"):
            self.admit_batch(jobs)
        with self.admission_refused(f"not clean at --g-run {OTHER_REVISION}"):
            self.admit_batch(jobs, g_run=OTHER_REVISION)
        self.assertEqual(ei.registry_entries(NEW), ())

    def test_batch_refuses_failed_runner_or_manifest_post(self):
        good = self.chunk_job(0, 4)[0]
        failed = self.chunk_job(4, 4, failed=True)[0]
        with self.admission_refused("did not succeed"):
            self.admit_batch([good, failed])
        posted, record = self.chunk_job(4, 4)
        (Path(record["job_dir"]) / "manifest-post.json").write_text("{}")
        with self.admission_refused("manifest-post.json exists"):
            self.admit_batch([good, posted])
        (Path(record["job_dir"]) / "manifest-post.json").unlink()
        record["end"]["manifest_post_present"] = True
        self.write_record(record)
        with self.admission_refused("manifest-post.json was present"):
            self.admit_batch([good, posted])
        # A job that is not a rollout of the batch's scope, or whose argv is not its rendering.
        smoke = self.chunk_job(4, 4, scope="smoke")[0]  # same lane: the scope is what is refused
        with self.admission_refused("scope smoke"):
            self.admit_batch([good, smoke])
        edited, record = self.chunk_job(4, 4)
        record["entry_argv"] = [*record["entry_argv"], "--runs", "4:4"]
        self.write_record(record)
        with self.admission_refused("entry argv is not the rendering"):
            self.admit_batch([good, edited])
        self.assertEqual(ei.registry_entries(NEW), ())

    def test_batch_refuses_unscheduled_seed_or_gap_or_overlap(self):
        def reseed(files):  # another seed for run 1, in the summary and the run row alike
            summary = json.loads(files["summary.json"])
            summary["provenance"]["run_seeds"][1] += 1
            files["summary.json"] = json.dumps(summary).encode()
            rows = [json.loads(line) for line in files["runs.jsonl"].splitlines()]
            rows[1]["seed"] += 1
            files["runs.jsonl"] = "".join(json.dumps(row) + "\n" for row in rows).encode()

        cases = {
            "unscheduled seed": ([(0, 4, reseed), (4, 4, None)], (0, 8), "seeds"),
            "gap": ([(0, 4, None), (6, 2, None)], (0, 8), "do not tile"),
            "overlap": ([(0, 4, None), (2, 4, None), (6, 2, None)], (0, 8), "do not tile"),
            "outside the schedule": ([(0, 4, None), (4, 4, None), (8, 4, None)], (0, 8), "do not tile"),
            "short of the schedule": ([(0, 4, None)], (0, 8), "do not tile"),
        }
        for name, (chunks, scheduled, pattern) in cases.items():
            with self.subTest(name):
                jobs = [self.chunk_job(first, count, edit=edit, lane=f"r-{len(name)}")[0]
                        for first, count, edit in chunks]
                with self.admission_refused(pattern):
                    self.admit_batch(jobs, scheduled=scheduled)
        # A chunk whose summary attests another range than its rendered --runs.
        def shift(files):
            summary = json.loads(files["summary.json"])
            summary["provenance"]["runs"] = [8, 4]
            files["summary.json"] = json.dumps(summary).encode()

        jobs = [self.chunk_job(0, 4, edit=shift)[0], self.chunk_job(4, 4)[0]]
        with self.admission_refused("attests runs"):
            self.admit_batch(jobs)
        self.assertEqual(ei.registry_entries(NEW), ())

    def test_batch_refuses_missing_or_swapped_rows(self):
        def drop(name, keep=lambda number: number != 1):
            def edit(files):
                lines = files[name].splitlines(keepends=True)
                files[name] = b"".join(line for number, line in enumerate(lines) if keep(number))
            return edit

        def missing_file(files):
            files["fights.jsonl"] = None

        cases = {
            "missing run row": (drop("runs.jsonl"), "not exactly its recorded runs"),
            "missing policy row": (drop("policy_decisions.jsonl"), "scored policy rows"),
            "missing fight row": (drop("fights.jsonl"), "fight rows"),
            "missing fights file": (missing_file, "digests no|fights.jsonl"),
        }
        for name, (edit, pattern) in cases.items():
            with self.subTest(name):
                jobs = [self.chunk_job(0, 4, edit=edit, lane=f"m-{len(name)}")[0],
                        self.chunk_job(4, 4, lane=f"m-{len(name)}")[0]]
                with self.admission_refused(pattern):
                    self.admit_batch(jobs)
        # Swapped: a policy row of chunk 0's run sits in chunk 1 (an orphan there), and chunk 0 lacks it.
        moved = chunk_files(0, 4)["policy_decisions.jsonl"].splitlines(keepends=True)[0]

        def take(files):
            files["policy_decisions.jsonl"] = b"".join(files["policy_decisions.jsonl"].splitlines(keepends=True)[1:])

        def give(files):
            files["policy_decisions.jsonl"] += moved

        jobs = [self.chunk_job(0, 4, edit=take, lane="swap")[0], self.chunk_job(4, 4, edit=give, lane="swap")[0]]
        with self.admission_refused("policy row of another chunk's run"):
            self.admit_batch(jobs)
        # The chunk bytes changed after the job ended.
        jid, record = self.chunk_job(0, 4, lane="late")
        other = self.chunk_job(4, 4, lane="late")[0]
        (Path(record["entry_output"]) / "runs.jsonl").write_bytes(b"{}\n")
        with self.admission_refused("changed after the job ended"):
            self.admit_batch([jid, other])
        self.assertEqual(ei.registry_entries(NEW), ())

    def test_batch_refuses_teacher_mismatch(self):
        jobs = self.chunk_jobs(8, 4, identity=IDENTITY)
        for name, identity, pattern in (
                ("teacher config", {**IDENTITY, "search_teacher_config": {"name": "other"}}, "search_teacher_config"),
                ("kinds", {**IDENTITY, "search_kinds": ["boss"]}, "search_kinds"),
                ("teacher", {**IDENTITY, "search_config_sha256": fake_sha("other teacher")}, "SCFG"),
                ("missing key", {k: v for k, v in IDENTITY.items() if k != "search_calibrated"}, "exactly"),
                ("no identity", None, "search provenance")):
            with self.subTest(name), self.admission_refused(pattern):
                self.admit_batch(jobs, identity=identity)
        # The CLI reads the identity file once and checks it the same way.
        bad = self.root.parent / "bad-identity.json"
        bad.write_text(json.dumps({**IDENTITY, "search_config_sha256": fake_sha("other teacher")}))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(nr.main(["admit-batch", "--scope", "production", "--round", "9", "--parent-sha", PSHA,
                                      "--scheduled", "0:8", "--search-identity", str(bad), "--jobs", *jobs,
                                      "--g-run", G_RUN]), 2)
        self.assertIn("SCFG", err.getvalue())
        self.assertEqual(ei.registry_entries(NEW), ())

    def test_batch_refuses_search_in_stage_a(self):
        searched = self.chunk_job(0, 4, identity=IDENTITY)[0]
        plain = self.chunk_job(4, 4)[0]
        with self.admission_refused("search provenance"):
            self.admit_batch([searched, plain])
        with self.admission_refused("search provenance"):
            self.admit_batch([searched, plain], identity=IDENTITY)

    def test_batch_replacement_accounting(self):
        self.small_spare()
        first = self.chunk_job(0, 4)[0]
        failed = self.chunk_job(4, 4, failed=True)[0]
        spare = self.chunk_job(8, 4)[0]
        # Refused: the failed job still cited, the spare not cited, a successful job replaced, an unknown old job,
        # an old job outside the schedule, a spare of another size, a replacement repeated.
        short_spare = self.chunk_job(8, 2, lane="short")[0]
        refusals = {
            "old job cited": ([first, failed, spare], [(failed, spare)], "is both replaced and cited"),
            "spare not cited": ([first], [(failed, spare)], "is not one of --jobs"),
            "successful job replaced": ([failed, spare], [(first, spare)], "succeeded"),
            "unknown old job": ([first, spare], [("a1-r9.u999.a1", spare)], "has no host job record"),
            "other size": ([first, short_spare], [(failed, short_spare)], "plays 8:2, not the predeclared spare 8:4"),
            "repeated": ([first, spare], [(failed, spare), (failed, spare)], "at most one failed chunk"),
        }
        for name, (jobs, replaces, pattern) in refusals.items():
            with self.subTest(name), self.admission_refused(pattern):
                self.admit_batch(jobs, replaces=replaces)
        entry = self.admit_batch([first, spare], replaces=[(failed, spare)])
        self.assertEqual((entry["scheduled"], entry["replaced"], entry["index_set"], entry["jobs"]),
                         ({"first": 0, "count": 8}, [{"old": failed, "new": spare}], [[0, 4], [8, 4]],
                          [first, spare]))
        self.assertNotIn(failed, entry["digests"])
        rows = self.load(entry["seq"])
        self.assertEqual((rows.total_runs, rows.censor_rates["scheduled"]), (8, 8))
        self.assertEqual(sorted(row.run for row in rows), [full.run_id(i, panel="stage2-train")
                                                           for i in (0, 1, 2, 3, 8, 9, 10, 11)])
        # The failed job's record is the old job's: never admitted later as a member.
        with self.admission_refused("already admitted|did not succeed"):
            self.admit_batch([failed], scheduled=(4, 4))

    def test_replacement_bound_to_this_batch(self):
        """Fix round 1 (I2): the failed job is this batch's (round, parent, revision, lane), its spare is the lane's
        predeclared range right after the schedule, a batch replaces at most one chunk, a failure record justifies one
        replacement only, and a failed smoke or qualification rollout is a STOP."""
        self.small_spare()
        first, spare = self.chunk_job(0, 4)[0], self.chunk_job(8, 4)[0]
        foreign = {
            "another round": (dict(round_index=10), "registered for round 10"),
            "another parent": (dict(parent=fake_sha("other parent")), "registered for round 9 and parent"),
            "another revision": (dict(revision=OTHER_REVISION), f"not clean at the batch's revision {G_RUN}"),
            "another lane": (dict(lane="elsewhere"), "not lane elsewhere"),
        }
        for name, (options, pattern) in foreign.items():
            failed = self.chunk_job(4, 4, failed=True, **options)[0]
            with self.subTest(name), self.admission_refused(pattern):
                self.admit_batch([first, spare], replaces=[(failed, spare)])
        failed = self.chunk_job(4, 4, failed=True)[0]
        far = self.chunk_job(20_000, 4)[0]
        with self.admission_refused("plays 20000:4, not the predeclared spare 8:4"):
            self.admit_batch([first, far], replaces=[(failed, far)])
        # Two failures in one round: a STOP, through the API and the CLI (--replaces at most once).
        failed_first, second_spare = self.chunk_job(0, 4, failed=True)[0], self.chunk_job(12, 4)[0]
        with self.admission_refused("at most one failed chunk"):
            self.admit_batch([spare, second_spare], scheduled=(0, 8),
                             replaces=[(failed_first, spare), (failed, second_spare)])
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(nr.main(["admit-batch", "--scope", "production", "--round", "9", "--parent-sha", PSHA,
                                      "--scheduled", "0:8", "--search-identity", "none", "--jobs", spare,
                                      second_spare, "--replaces", f"{failed_first}={spare}", "--replaces",
                                      f"{failed}={second_spare}", "--g-run", G_RUN]), 2)
        self.assertIn("at most one failed chunk", err.getvalue())
        # Smoke and qualification: no replacement.
        for scope, lane in (("smoke", "smoke-a"), ("qualification", "native-qual")):
            kept = self.chunk_job(0, 4, scope=scope, lane=lane)[0]
            lost = self.chunk_job(4, 4, scope=scope, lane=lane, failed=True)[0]
            extra = self.chunk_job(8, 4, scope=scope, lane=lane)[0]
            with self.subTest(scope), self.admission_refused(f"a failed {scope} rollout .* is a STOP"):
                self.admit_batch([kept, extra], scope=scope, replaces=[(lost, extra)])
        # The one good replacement is admitted; its failure record never justifies a second batch's spare.
        self.assertEqual(self.admit_batch([first, spare], replaces=[(failed, spare)])["replaced"],
                         [{"old": failed, "new": spare}])
        again, again_spare = self.chunk_job(0, 4)[0], self.chunk_job(8, 4)[0]
        with self.admission_refused(f"failed job {failed} is already cited by registry entry seq 1"):
            self.admit_batch([again, again_spare], replaces=[(failed, again_spare)])
        self.assertEqual(len(ei.registry_entries(NEW)), 1)

    def test_recheck_rederives_batch_claims(self):
        """Fix round 1 (I3): the host recheck of a batch reruns the batch checks from its records; a rewritten,
        self-consistent entry claiming a search identity, schedule, index set, order or replacement its evidence does
        not support is refused."""
        self.small_spare()
        jobs = self.chunk_jobs(8, 4)
        seq = self.admit_batch(jobs)["seq"]
        nr.recheck_entry(ei.registry_entries(NEW)[seq - 1], ei.registry_entries(NEW))
        stray = self.chunk_job(4, 4, failed=True, lane="stray")[0]
        forgeries = {
            "search identity": (dict(search_identity=IDENTITY), "records no search provenance; the batch declares"),
            "schedule": (dict(scheduled={"first": 0, "count": 4}), "do not tile the expected index set"),
            "index set": (dict(index_set=[[0, 4], [4, 4]]), r"its index set \[\[0, 4\], \[4, 4\]\] is not"),
            "job order": (dict(jobs=jobs[::-1]), "its job order"),
            "replacement": (dict(replaced=[{"old": stray, "new": jobs[1]}]), "not the predeclared spare 8:4"),
        }
        original = dict(ei.registry_entries(NEW)[seq - 1])
        for name, (claims, pattern) in forgeries.items():
            with self.subTest(name):
                self.rewrite_entry(seq, lambda entry: entry.update({**original, **claims}))
                entries = ei.registry_entries(NEW)
                with self.admission_refused(pattern):
                    nr.recheck_entry(entries[seq - 1], entries)
        # A PG admission rechecks its batch the same way.
        self.rewrite_entry(seq, lambda entry: entry.update({**original, "index_set": [[0, 4], [4, 4]]}))
        jid, _, _ = self.pg_job(batch_seq=seq)
        with self.admission_refused("its index set"):
            self.admit(jid, seq)

    def test_batch_is_one_lane(self):
        """Fix round 3: a batch is one round's booking, so its jobs ran in one lane, with no replacement too (and in
        smoke and qualification as in production)."""
        for scope, lane in (("production", "a1-r9"), ("smoke", "smoke-a"), ("qualification", "native-qual")):
            with self.subTest(scope):
                jobs = [self.chunk_job(0, 4, scope=scope, lane=lane)[0],
                        self.chunk_job(4, 4, scope=scope, lane=f"{lane}-other")[0]]
                with self.admission_refused(rf"ran in lanes \['{lane}', '{lane}-other'\]; a batch is one round's "
                                            "booking"):
                    self.admit_batch(jobs, scope=scope)
        self.assertEqual(ei.registry_entries(NEW), ())
        jobs = self.chunk_jobs(8, 4)
        self.assertEqual(self.admit_batch(jobs)["jobs"], jobs)
        # A rewritten entry whose second job is from another lane is refused by the host recheck too.
        other = self.chunk_job(4, 4, lane="a1-r9-other")[0]
        seq = 1

        def swap(entry):
            entry["jobs"] = [jobs[0], other]
            entry["digests"] = {jobs[0]: entry["digests"][jobs[0]], other: nr.load_job(other)[0]["end"]["digests"]}
            entry["job_record_sha256s"] = {jobs[0]: entry["job_record_sha256s"][jobs[0]],
                                           other: self.record_sha(other)}

        self.rewrite_entry(seq, swap)
        entries = ei.registry_entries(NEW)
        with self.admission_refused(r"ran in lanes \['a1-r9', 'a1-r9-other'\]"):
            nr.recheck_entry(entries[0], entries)

    def test_spare_is_the_m1_spare_range(self):
        """Fix round 2 (I2): the real table. Schedule ``0:16384`` has only the spare ``16384:256``, ``0:8192`` only
        ``8192:256``; a failed 128-run job never justifies a 128-run spare, and no other schedule has a spare."""
        for stage, scheduled in (("A", 16_384), ("B", 8_192)):
            lane = f"{stage.lower()}-r9"
            with self.subTest(stage=stage, case="128-run failure and spare"):
                # Everything else in order: the kept jobs tile the schedule minus 0:128, plus the 128-run spare.
                failed = self.chunk_job(0, 128, lane=lane, failed=True)[0]
                spare = self.chunk_job(scheduled, 128, lane=lane)[0]
                kept = [self.chunk_job(128, 128, lane=lane)[0],
                        *(self.chunk_job(first, 256, lane=lane)[0] for first in range(256, scheduled, 256))]
                with self.admission_refused(f"plays 128 runs, not the 256 runs of the schedule's spare chunk "
                                            f"{scheduled}:256"):
                    self.admit_batch([*kept, spare], scheduled=(0, scheduled), replaces=[(failed, spare)])
            with self.subTest(stage=stage, case="256-run failure, 128-run spare"):
                failed = self.chunk_job(256, 256, lane=lane, failed=True)[0]
                spare = self.chunk_job(scheduled, 128, lane=lane)[0]
                with self.admission_refused(f"plays {scheduled}:128, not the predeclared spare {scheduled}:256"):
                    self.admit_batch([spare], scheduled=(0, scheduled), replaces=[(failed, spare)])
        failed, spare = self.chunk_job(4, 4, failed=True)[0], self.chunk_job(8, 4)[0]
        with self.admission_refused("schedule 0:8 has no predeclared spare"):
            self.admit_batch([self.chunk_job(0, 4)[0], spare], replaces=[(failed, spare)])
        self.assertEqual(ei.registry_entries(NEW), ())

    def test_failed_job_effective_argv_and_lane_bound(self):
        """Fix round 2 (I2): the failed job's effective argv (not only its registered expect) is this batch's round
        and parent pin, and the kept jobs, the failed job and the spare are one lane (the round's booking)."""
        self.small_spare()
        first, spare = self.chunk_job(0, 4)[0], self.chunk_job(8, 4)[0]
        cases = {
            "effective round": (dict(argv_round=10), r"actually rendered --panel stage2-train --round 10"),
            "effective parent pin": (dict(argv_parent=fake_sha("other parent")), "with policy pin"),
        }
        for name, (options, pattern) in cases.items():
            failed, record = self.chunk_job(4, 4, failed=True, **options)
            self.assertEqual((record["expect"]["round"], record["expect"]["parent_sha256"]), (9, PSHA))
            with self.subTest(name), self.admission_refused(pattern):
                self.admit_batch([first, spare], replaces=[(failed, spare)])
        failed = self.chunk_job(4, 4, failed=True)[0]
        elsewhere = self.chunk_job(0, 4, lane="elsewhere")[0]
        with self.admission_refused(r"ran in lanes \['a1-r9', 'elsewhere'\]"):
            self.admit_batch([elsewhere, spare], replaces=[(failed, spare)])
        moved_failed = self.chunk_job(4, 4, failed=True, lane="moved")[0]
        moved_spare = self.chunk_job(8, 4, lane="moved")[0]
        with self.admission_refused(r"ran in lanes \['a1-r9', 'moved'\]"):
            self.admit_batch([first, moved_spare], replaces=[(moved_failed, moved_spare)])
        self.assertEqual(ei.registry_entries(NEW), ())
        self.assertEqual(self.admit_batch([first, spare], replaces=[(failed, spare)])["replaced"],
                         [{"old": failed, "new": spare}])

    def test_recheck_reads_each_record_once(self):
        """Fix round 2 (I3): the recheck parses each cited record (every job, the spare and the replaced job) once and
        runs every check on that snapshot; a record that would read differently a second time is never read twice."""
        self.small_spare()
        first, spare = self.chunk_job(0, 4)[0], self.chunk_job(8, 4)[0]
        failed = self.chunk_job(4, 4, failed=True)[0]
        entry = self.admit_batch([first, spare], replaces=[(failed, spare)])
        real, reads = nr.load_job, {}

        def load_job(jid):
            reads[jid] = reads.get(jid, 0) + 1
            rec, record_sha = real(jid)
            if reads[jid] > 1:  # a second read would see another record: other digests, another round
                rec = {**rec, "expect": {**rec["expect"], "round": 10},
                       "end": {**rec["end"], "digests": {key: fake_sha(key) for key in rec["end"]["digests"]}}}
            return rec, record_sha

        with patch.object(nr, "load_job", side_effect=load_job):
            nr.recheck_entry(entry, ei.registry_entries(NEW))
        self.assertEqual(reads, {first: 1, spare: 1, failed: 1})
        # Admission reads each record once too.
        reads.clear()
        jobs = self.chunk_jobs(8, 4, lane="again", round_index=10)
        with patch.object(nr, "load_job", side_effect=load_job):
            self.admit_batch(jobs, round_index=10)
        self.assertEqual(reads, {jid: 1 for jid in jobs})

    def test_inline_runs_flag_admitted(self):
        """Minor: ``--runs=FIRST:COUNT`` (the inline spelling) is read like ``--runs FIRST:COUNT``; twice is refused."""
        jobs = [self.chunk_job(0, 4, inline_runs=True)[0], self.chunk_job(4, 4)[0]]
        self.assertEqual(self.admit_batch(jobs)["index_set"], [[0, 8]])
        twice, record = self.chunk_job(8, 4, lane="twice")
        record["entry_argv"] = [*record["entry_argv"], "--runs=8:4"]
        self.write_record(record)
        with self.admission_refused("exactly once"):
            nr._entry_runs(nr.load_job(twice)[0])

    def test_replacement_keeping_failed_range_refused(self):
        self.small_spare()
        first = self.chunk_job(0, 4)[0]
        failed = self.chunk_job(4, 4, failed=True)[0]
        same = self.chunk_job(4, 4, lane="same")[0]
        overlapping = self.chunk_job(6, 4, lane="overlap")[0]
        inside = self.chunk_job(0, 4, lane="inside")[0]
        for name, spare in (("the failed range", same), ("overlapping the schedule", overlapping),
                            ("inside the schedule", inside)):
            with self.subTest(name), self.admission_refused("outside the schedule"):
                self.admit_batch([first, spare], replaces=[(failed, spare)])
        self.assertEqual(ei.registry_entries(NEW), ())

    def test_spare_end_to_end(self):
        """Chunk 7 fails and the spare succeeds: the batch admits the scheduled count with the spare's seeds, and
        load_admitted_batch and the PG row loader accept it (stage A: 16,384 runs; stage B: 8,192)."""
        for stage, scheduled in (("A", 16_384), ("B", 8_192)):
            with self.subTest(stage=stage):
                lane = f"{stage.lower()}-r9"
                jobs = []
                for chunk, first in enumerate(range(0, scheduled, 256)):
                    jobs.append(self.chunk_job(first, 256, lane=lane, failed=chunk == 7)[0])
                failed = jobs.pop(7)
                spare = self.chunk_job(scheduled, 256, lane=lane)[0]
                jobs.append(spare)
                entry = self.admit_batch(jobs, scheduled=(0, scheduled), replaces=[(failed, spare)])
                # The spare's fresh range follows the schedule, so its span merges with the last one.
                self.assertEqual(entry["index_set"], [[0, 7 * 256], [8 * 256, scheduled + 256 - 8 * 256]])
                self.assertEqual(entry["replaced"], [{"old": failed, "new": spare}])
                spare_summary = json.loads((Path(nr.load_job(spare)[0]["entry_output"]) / "summary.json")
                                           .read_bytes())
                self.assertEqual(spare_summary["provenance"]["run_seeds"],
                                 [full.stage2_train_seed("ironclad", 9, i) for i in range(scheduled, scheduled + 256)])
                rows = self.load(entry["seq"])
                self.assertEqual((rows.batch_seq, rows.total_runs, rows.censor_rates["scheduled"], len(rows)),
                                 (entry["seq"], scheduled, scheduled, scheduled))
                runs = {row.run for row in rows}
                self.assertIn(full.run_id(scheduled, panel="stage2-train"), runs)
                self.assertNotIn(full.run_id(7 * 256, panel="stage2-train"), runs)

    def test_fault_censored_run_masked_and_counted(self):
        """Ruling 2 in an admitted batch: a fault-censored run is admitted, then masked whole and counted."""
        jobs = [self.chunk_job(0, 4, censored=(1,))[0], *self.chunk_jobs(52, 4)[1:]]  # one round's lane
        entry = self.admit_batch(jobs, scheduled=(0, 52))
        rows = self.load(entry["seq"])
        self.assertEqual((rows.total_runs, rows.censored_runs, rows.censored_rows, len(rows)), (52, 1, 1, 51))
        self.assertEqual(rows.truncations, ({"run": "run-001", "reason": "capacity",
                                             "detail_key": "capacity:combat_cards", "committed_decisions": 7,
                                             "rows_masked": 1},))
        self.assertEqual(rows.chunks[0]["censored_runs"], 1)
        self.assertNotIn("run-001", {row.run for row in rows})

    def test_production_pg_refuses_qualification_batch(self):
        jobs = self.chunk_jobs(8, 4, scope="qualification", lane="native-qual")
        seq = self.admit_batch(jobs, scope="qualification")["seq"]
        with self.assertRaisesRegex(run_policy.RunPolicyError, "scope qualification"):
            self.load(seq)
        self.assertEqual(self.load(seq, scope="qualification").scope, "qualification")
        # The qualification hold lift is accepted only with a qualification batch.
        with self.assertRaisesRegex(run_policy.RunPolicyError, "qualification"):
            run_policy_pg.load_admitted_batch(seq, round=9, parent_sha256=PSHA, search_identity=None,
                                              expected_epoch=NEW, combat_checkpoint_sha256=S1CK,
                                              hold_override="qualification")
        rows = run_policy_pg.load_admitted_batch(seq, round=9, parent_sha256=PSHA, search_identity=None,
                                                 expected_epoch=NEW, combat_checkpoint_sha256=S1CK,
                                                 scope="qualification", hold_override="qualification")
        self.assertEqual(rows.scope, "qualification")
        # Without the lift, a hold in force refuses (imposed again: RUN-SEARCH lifted PG's hold in production).
        with impose_training_holds("pg"), self.assertRaisesRegex(run_policy.TrainingHoldError, "held"):
            run_policy_pg.load_admitted_batch(seq, round=9, parent_sha256=PSHA, search_identity=None,
                                              expected_epoch=NEW, combat_checkpoint_sha256=S1CK,
                                              scope="qualification")
        # A qualification batch may not be admitted with rollout-chunk jobs, nor a production one with qual-rollouts.
        with self.admission_refused("is a rollout-chunk job, not qual-rollout"):
            self.admit_batch(self.chunk_jobs(8, 4, lane="prod"), scope="qualification")



# -- admitted evaluation arms (RUN-SEARCH M1 Task 9, spec §6) --------------------------------------------------------

SELECTION, FINAL = "selection-256", "final-512"
# panel -> (job kind, research seed, runs, partition); the seeds are run_gates' R3_SEED and S2_FINAL_SEED.
ARM_PANELS = {SELECTION: ("selection-chunk", 2026120101, 256, "selection"),
              FINAL: ("final-chunk", 2026120301, 512, "final")}
ENCOUNTERS = {(1, "boss"): "hexaghost", (2, "boss"): "champ", (3, "boss"): "time_eater", (1, "hallway"): "cultist",
              (1, "elite"): "gremlin_nob", (2, "hallway"): "chosen", (2, "elite"): "book_of_stabbing"}
ARM_STUDENT = {"checkpoint": "/students/s1/checkpoint-best", "training_output": "/students/s1",
               "training_summary_sha256": fake_sha("s1 training"), "chosen_name": "checkpoint-best", "chosen_step": 1,
               "final_step": 2, "tied_steps": [1],
               "identity": {"model_id": "ff", "config_hashes": {"model": "m", "distill": "d"}},
               "template": "template.toml", "template_sha256": "ts"}


def default_story(index: int) -> dict:
    """A run that reaches Act 2 on floor 20 after one Act 1 hallway win (no Act 1 boss fight)."""
    return {"floors": 20, "act": 2, "fights": [(1, "hallway", "victory")]}


_PANEL_IDENTITIES: dict = {}


def panel_identity(panel: str) -> str:
    if panel not in _PANEL_IDENTITIES:
        _PANEL_IDENTITIES[panel] = full.panel_identity(panel)
    return _PANEL_IDENTITIES[panel]


def arm_run(index: int, *, panel: str, floors: int = 20, act: int = 2, heart: bool = False, censored: bool = False,
            fights=(), search: bool = False) -> tuple[dict, list[dict]]:
    """One evaluation run in ``full_run_entry``'s shape: its run row and fight rows. Each fight is ``(act, kind,
    outcome)``; a censored outcome settles no encounter."""
    run_id = full.run_id(index, panel=panel)
    rows = []
    # The producer's censor contract (fix round 1): a censored fight is the last fight of a censored run (run_cap).
    censored = censored or any(outcome == "censored" for _, _, outcome in fights)
    for number, (fight_act, kind, outcome) in enumerate(fights):
        rows.append({"case_id": f"{run_id}/fight-{number:03d}", "run": index, "run_id": run_id, "act": fight_act,
                     "floor": 3 + number, "boss": kind == "boss", "kind": kind,
                     "encounter": None if outcome == "censored" else ENCOUNTERS[(fight_act, kind)],
                     "outcome": outcome, "censor_reason": "run_cap" if outcome == "censored" else None,
                     "steps": 5, **({"player": "search" if kind in ("elite", "boss") else "combat"} if search else {})})
    run = {"index": index, "seed": full.run_seed(index, panel=panel), "run_id": run_id, "floors_reached": floors,
           "act_reached": act, "heart_victory": heart, "victory": heart,
           "terminal_reason": None if censored else ("heart_victory" if heart else "death"),
           "censored": censored, "censor_reason": "run_cap" if censored else None, "decisions": 10,
           "combat_decisions": 10, "noncombat_decisions": 0, "mechanical": 0, "heuristic_rules": {},
           "fights": len(rows), "fight_outcomes": dict(Counter(row["outcome"] for row in rows)),
           "act_bosses": {str(n): ENCOUNTERS[(n, "boss")] for n in range(1, min(act, 3) + 1)}}
    if search:
        run["search_fights"] = sum(row["player"] == "search" for row in rows)
    return run, rows


def arm_chunk_files(first: int, count: int, *, panel: str, policy: str, policy_round: int = 8,
                    identity: dict | None = None, learner: str = G_RUN, story=None, checkpoint: str = S1CK) -> dict:
    """A complete evaluation chunk (``selection-256`` or ``final-512``) in ``full_run_entry``'s shape: a stage-2
    (argmax) policy ``policy`` with the S1 student, on the pinned Gym at learner ``learner``, optionally with the
    search player ``identity``. ``story(index)`` gives each run's ``arm_run`` options (default ``default_story``)."""
    _, seed, _, partition = ARM_PANELS[panel]
    indices = range(first, first + count)
    provenance = {
        "schema": nr.CHUNK_SUMMARY_SCHEMA, "gym_revision": PINNED_CONTRACT.source_revision,
        "gym_build": {"revision": PINNED_CONTRACT.source_revision, "dirty": False, "profile": "release"},
        "rules_epoch": NEW, "learner": {"revision": learner, "dirty": False, "dirty_paths": [], "source": "runner"},
        "combat_player": "student", "teacher": None, "config_sha256": None,
        "checkpoint": {"sha256": checkpoint, "files": {"model.pt": fake_sha("model")}},
        "checkpoint_model_config": {"m": 1}, "student": ARM_STUDENT,
        "noncombat_player": {"kind": "stage2", "policy": f"/policies/{policy[:12]}", "sample": False},
        "stage2": {"policy_summary_sha256": policy, "architecture": "run-policy-arch-v4", "round": 0,
                   "policy_round": policy_round, "sample": False, "research_seed": seed,
                   "mechanical_set_sha256": fake_sha("mechanical")},
        "priority": {"id": "p", "sha256": "ps"},
        "panel": {"identity": panel_identity(panel), "size": ARM_PANELS[panel][2], "name": panel},
        "smoke": False, "partition": partition, "runs": [first, count],
        "run_seeds": [full.run_seed(index, panel=panel) for index in indices], "seed": seed,
        "turn_cap": 500, "fight_cap": 10000, "run_cap": 100000, "character": "ironclad",
        "capacity_preset": "standard-combat-compact-v1", "compact_fingerprint": "cf", "combat_view_fingerprint": "cv",
        "thread_pin": {"OMP_NUM_THREADS": "1", "torch_threads": 1}, "parallel": 8, "gpu_seconds": 0,
        "record_replay": False}
    if identity is not None:
        provenance.update(identity, branch_refusal_fallback="combat_player")
    runs, fights = [], []
    for index in indices:
        run, rows = arm_run(index, panel=panel, search=identity is not None, **(story or default_story)(index))
        runs.append(run)
        fights.extend(rows)
    summary = {"schema": nr.CHUNK_SUMMARY_SCHEMA, "aggregates": {"runs": count}, "provenance": provenance}

    def lines(rows):
        return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()

    return {"summary.json": json.dumps(summary).encode(), "runs.jsonl": lines(runs), "fights.jsonl": lines(fights),
            "policy_decisions.jsonl": b""}


def arm_args(first: int, count: int, *, panel: str, policy: str, identity: dict | None, root: Path) -> list[str]:
    """An evaluation job's entry arguments, as the plan renders them (spec §6; Task 11 Step 3)."""
    _, seed, _, _ = ARM_PANELS[panel]
    stage2 = root / ei.IMPORT_ROOT / NEW / "stage2-policy"
    args = ["--panel", panel, "--seed", str(seed), "--runs", f"{first}:{count}",
            "--combat-player", f"student:{root / ei.IMPORT_ROOT / NEW / 's1'}",
            "--noncombat-player", f"stage2:{stage2},sha={policy}", "--parallel", "8"]
    if identity is not None:
        args += ["--search-player", "teacher:onemove-10x-v2", "--teachers",
                 str(root / "configs/neural/search-teacher-gym-1.2.4/teachers-probe.json"), "--search-kinds",
                 "elite,boss"]
    return args + ["--output", f"{cb.JOB_DIR_TOKEN}/run"]


class _Arms(_Registry):
    """Evaluation jobs with realistic chunks, admitted through ``admit-arm`` (Task 9)."""

    def setUp(self):
        super().setUp()
        self.lanes = 0

    def arm_job(self, first: int, count: int, *, panel: str = SELECTION, policy: str = PSHA, lane: str = "arm",
                scope: str = "production", kind: str | None = None, identity: dict | None = None, story=None,
                revision: str = G_RUN, learner: str | None = None, edit=None, policy_round: int = 8,
                expect: dict | None = None, args=None) -> tuple[str, dict]:
        """An evaluation job that played ``first:count`` of ``panel``; ``edit(files)`` changes the chunk's bytes
        before the supervisor digests them, ``args(entry_args)`` its rendered arguments."""
        files = arm_chunk_files(first, count, panel=panel, policy=policy, policy_round=policy_round,
                                identity=identity, learner=revision if learner is None else learner, story=story)
        if edit is not None:
            edit(files)

        def build(output: Path) -> None:
            output.mkdir()
            for name, data in files.items():
                if data is not None:
                    (output / name).write_bytes(data)

        entry_args = arm_args(first, count, panel=panel, policy=policy, identity=identity, root=self.root)
        if args is not None:
            entry_args = args(entry_args)
        return self.job(kind or ARM_PANELS[panel][0], scope=scope, lane=lane, build=build, revision=revision,
                        entry_args=entry_args, expect={"parent_sha256": policy} if expect is None else expect)

    def arm_jobs(self, *, panel: str = SELECTION, chunks: int = 2, lane: str | None = None, **options) -> list[str]:
        """The jobs of one whole panel in ``chunks`` equal chunks, in one lane."""
        if lane is None:
            self.lanes += 1
            lane = f"arm{self.lanes}"
        size = ARM_PANELS[panel][2] // chunks
        return [self.arm_job(first, size, panel=panel, lane=lane, **options)[0]
                for first in range(0, ARM_PANELS[panel][2], size)]

    def admit_arm(self, jobs, *, panel: str = SELECTION, policy: str = PSHA, identity: dict | None = None,
                  g_run: str = G_RUN) -> dict:
        return nr.admit_arm(panel=panel, policy_sha=policy, search_identity=identity, jobs=list(jobs), g_run=g_run)

    def arm(self, *, panel: str = SELECTION, policy: str = PSHA, identity: dict | None = None, g_run: str = G_RUN,
            chunks: int = 2, **options) -> int:
        """A whole-panel arm, admitted; returns its registry seq."""
        jobs = self.arm_jobs(panel=panel, policy=policy, identity=identity, revision=g_run, chunks=chunks, **options)
        return self.admit_arm(jobs, panel=panel, policy=policy, identity=identity, g_run=g_run)["seq"]

    def write_identity(self, identity: dict | None, name: str = "search-identity.json") -> str:
        if identity is None:
            return rb.NO_SEARCH
        path = self.root.parent / name
        path.write_text(json.dumps(identity))
        return str(path)

    def cli_admit_arm(self, jobs, *, panel: str = SELECTION, policy: str = PSHA, identity: dict | None = None,
                      g_run: str = G_RUN) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = nr.main(["admit-arm", "--panel", panel, "--policy-sha", policy, "--search-identity",
                            self.write_identity(identity), "--jobs", *jobs, "--g-run", g_run])
        return code, err.getvalue()


ARM_POLICY = fake_sha("candidate policy")


class ArmAdmissionTests(_Arms):
    def test_admit_arm_round_trip(self):
        jobs = self.arm_jobs(policy=ARM_POLICY, policy_round=10)
        code, err = self.cli_admit_arm(jobs, policy=ARM_POLICY)
        self.assertEqual(code, 0, err)
        entry = ei.registry_entries(NEW)[-1]
        self.assertEqual(set(entry), ei.ARM_ENTRY_FIELDS)
        self.assertEqual((entry["kind"], entry["scope"], entry["panel"], entry["policy_sha256"],
                          entry["policy_round"], entry["search_identity"]),
                         ("arm", "production", SELECTION, ARM_POLICY, 10, None))
        self.assertEqual(entry["jobs"], jobs)
        self.assertEqual(entry["job_record_sha256s"], {jid: self.record_sha(jid) for jid in jobs})
        evidence = nr.load_admitted_arm(entry["seq"], panel=SELECTION, policy_sha=ARM_POLICY)
        self.assertIsInstance(evidence, nr.ArmEvidence)
        self.assertEqual((evidence.seq, evidence.policy_round, len(evidence.runs), evidence.revision),
                         (entry["seq"], 10, 256, G_RUN))
        self.assertEqual([run["index"] for run in evidence.runs], list(range(256)))
        nr.recheck_entry(entry, ei.registry_entries(NEW))
        # With search: the identity is recorded and rechecked; a final-512 arm covers 512 runs.
        seq = self.arm(panel=FINAL, identity=IDENTITY)
        evidence = nr.load_admitted_arm(seq, panel=FINAL, policy_sha=PSHA)
        self.assertEqual((evidence.search_identity, len(evidence.runs)), (IDENTITY, 512))
        # A job is admitted once.
        with self.admission_refused("already admitted"):
            self.admit_arm(jobs, policy=ARM_POLICY)

    def test_load_reads_each_chunk_file_once(self):
        seq = self.arm(chunks=2)
        with counting_opens() as opened:
            nr.load_admitted_arm(seq, panel=SELECTION, policy_sha=PSHA)
        for name in ("summary.json", "runs.jsonl", "fights.jsonl"):
            self.assertEqual(opened.count(name), 2, name)

    def test_admit_arm_refuses_manifest_post_or_failed_job(self):
        def admit(mutate, pattern, *, on_disk=None):
            jobs = self.arm_jobs()
            rec = json.loads((self.state / cb.JOBS_SUBDIR / f"{jobs[1]}.json").read_text())
            if mutate is not None:
                mutate(rec)
                self.write_record(rec)
            if on_disk is not None:
                on_disk(Path(rec["job_dir"]))
            with self.subTest(pattern=pattern), self.admission_refused(pattern):
                self.admit_arm(jobs)

        admit(lambda rec: rec["end"].update(status="failed", runner_success=False, process_exit=1,
                                            final_exit_status=1), "did not succeed")
        admit(lambda rec: rec["end"].update(manifest_post_present=True), "manifest-post.json was present")
        admit(None, "manifest-post.json exists",
              on_disk=lambda job_dir: (job_dir / "manifest-post.json").write_text("{}"))
        admit(None, "not the final manifest",
              on_disk=lambda job_dir: (job_dir / "manifest-final.json").write_text('{"exit_status": 0}'))
        admit(lambda rec: rec["end"].update(learner_clean=False), "not clean and unchanged")
        admit(lambda rec: rec.update(runner_argv=rec["runner_argv"][:-1] + ["--output=/elsewhere"]),
              "runner argv is not the rendering")
        admit(None, "output changed after the job ended",
              on_disk=lambda job_dir: (job_dir / "run" / "fights.jsonl").write_text(""))
        # At another revision than --g-run.
        jobs = self.arm_jobs()
        with self.admission_refused("not clean at --g-run"):
            self.admit_arm(jobs, g_run=OTHER_REVISION)

    def test_admit_arm_refuses_incomplete_panel(self):
        lane = "partial"
        first = self.arm_job(0, 128, lane=lane)[0]
        with self.admission_refused("do not tile"):
            self.admit_arm([first])
        overlap = self.arm_job(64, 128, lane=lane)[0]
        rest = self.arm_job(128, 128, lane=lane)[0]
        with self.admission_refused("do not tile"):
            self.admit_arm([first, overlap, rest])
        # A chunk whose run rows miss one of its recorded runs.
        short = self.arm_job(128, 128, lane="short", edit=edit_jsonl("runs.jsonl", lambda row: row["index"] == 200,
                                                                    lambda row: row.update(index=999)))[0]
        with self.admission_refused("run rows are not exactly"):
            self.admit_arm([self.arm_job(0, 128, lane="short")[0], short])
        # A chunk that attests a range other than its rendered --runs.
        good = self.arm_job(0, 128, lane="argv")[0]
        bad = self.arm_job(128, 128, lane="argv", args=lambda args: [
            "128:64" if arg == "128:128" else arg for arg in args])[0]
        with self.admission_refused("not a complete chunk of 64 runs"):
            self.admit_arm([good, bad])
        # Jobs in two lanes (one arm is one booking).
        with self.admission_refused("one lane"):
            self.admit_arm([self.arm_job(0, 128, lane="la")[0], self.arm_job(128, 128, lane="lb")[0]])
        # The whole panel in one lane is admitted.
        self.assertEqual(self.admit_arm(self.arm_jobs())["kind"], "arm")

    def test_admit_arm_binds_policy_panel_and_identity(self):
        for label, options, admit_options, pattern in (
                ("another policy", {"policy": ARM_POLICY}, {}, "parent"),
                ("expect another policy", {"expect": {"parent_sha256": ARM_POLICY}}, {}, "registered expecting"),
                ("final chunks as selection", {"panel": FINAL, "chunks": 4, "kind": "selection-chunk"}, {},
                 "panel"),
                ("selection kind for final", {"kind": "selection-chunk"}, {"panel": FINAL}, "not final-chunk"),
                ("search undeclared", {"identity": IDENTITY}, {}, "records search provenance"),
                ("search missing", {}, {"identity": IDENTITY}, "records no search provenance"),
                ("another learner", {"learner": OTHER_REVISION}, {}, "learner"),
                ("sampled play", {"edit": edit_summary(lambda p: p["stage2"].update(sample=True))}, {}, "sample"),
                ("another seed", {"edit": edit_summary(lambda p: p.update(seed=1))}, {}, "seed"),
                ("not the S1 checkpoint", {"edit": edit_summary(lambda p: p["checkpoint"].update(sha256="0" * 64))},
                 {}, "combat checkpoint"),
                ("mixed policy rounds", None, {}, "policy round")):
            with self.subTest(label):
                if options is None:
                    jobs = [self.arm_job(0, 128, lane="rounds", policy_round=8)[0],
                            self.arm_job(128, 128, lane="rounds", policy_round=9)[0]]
                else:
                    jobs = self.arm_jobs(**options)
                with self.admission_refused(pattern):
                    self.admit_arm(jobs, **admit_options)

    def test_qualification_arm_refused(self):
        # A qualification play job, a smoke-scope selection job and a rollout job are not production arm chunks.
        qual = self.arm_job(0, 256, lane="native-qual", kind="qual-play", scope="qualification",
                            args=lambda args: args)[0]
        with self.admission_refused("is a qual-play job, not selection-chunk"):
            self.admit_arm([qual])
        smoke = self.arm_jobs(scope="smoke")
        with self.admission_refused("scope"):
            self.admit_arm(smoke)
        rollout, _ = self.chunk_job(0, 4, lane="rollout-arm")
        with self.admission_refused("is a rollout-chunk job, not selection-chunk"):
            self.admit_arm([rollout])
        # An arm entry of qualification scope in the chain (the forger's relabel) is refused to a production
        # consumer, and its relabelled production twin fails the host recheck.
        seq = self.arm()
        self.rewrite_entry(seq, lambda entry: entry.update(scope="qualification"))
        with self.admission_refused("scope qualification"):
            nr.load_admitted_arm(seq, panel=SELECTION, policy_sha=PSHA)
        # Asked for by its own scope, it still fails the host recheck: its jobs are production jobs.
        with self.admission_refused("scope"):
            nr.load_admitted_arm(seq, panel=SELECTION, policy_sha=PSHA, scope="qualification")

    def test_fight_evidence_refusals(self):
        win = {"floors": 30, "act": 2, "fights": [(1, "boss", "victory"), (1, "boss", "death")]}

        def story(index):
            return win if index == 3 else default_story(index)

        def duplicate_victory(files):
            rows = [json.loads(line) for line in files["fights.jsonl"].splitlines()]
            first = next(row for row in rows if row["run"] == 3)
            rows.insert(rows.index(first), dict(first))
            files["fights.jsonl"] = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
            edit_jsonl("runs.jsonl", lambda row: row["index"] == 3,
                       lambda row: row.update(fights=3, fight_outcomes={"victory": 2, "death": 1}))(files)

        def missing_loss(files):
            edit = [json.loads(line) for line in files["fights.jsonl"].splitlines()]
            edit = [row for row in edit if not (row["run"] == 3 and row["outcome"] == "death")]
            files["fights.jsonl"] = b"".join(json.dumps(row).encode() + b"\n" for row in edit)

        def other_chunk(files):
            rows = [json.loads(line) for line in files["fights.jsonl"].splitlines()]
            rows.append({**rows[0], "run": 200, "run_id": full.run_id(200, panel=SELECTION),
                         "case_id": f"{full.run_id(200, panel=SELECTION)}/fight-001"})
            files["fights.jsonl"] = b"".join(json.dumps(row).encode() + b"\n" for row in rows)

        cases = (
            ("duplicate victory", duplicate_victory, "fight rows"),
            ("missing loss", missing_loss, "fight rows"),
            ("a fight of another chunk", other_chunk, "another chunk"),
            ("malformed case_id", edit_jsonl("fights.jsonl", lambda row: row["run"] == 3,
                                             lambda row: row.update(case_id=row["case_id"].replace("fight-", "f-"))),
             "fight rows"),
            ("histogram", edit_jsonl("runs.jsonl", lambda row: row["index"] == 3,
                                     lambda row: row.update(fight_outcomes={"victory": 2})), "fight_outcomes"),
            ("unknown outcome", edit_jsonl("fights.jsonl", lambda row: row["run"] == 3 and row["outcome"] == "death",
                                           lambda row: row.update(outcome="fled")), "outcome"),
            ("act_reached 0", edit_jsonl("runs.jsonl", lambda row: row["index"] == 3,
                                         lambda row: row.update(act_reached=0)), "act_reached"),
            ("act_reached 5", edit_jsonl("runs.jsonl", lambda row: row["index"] == 3,
                                         lambda row: row.update(act_reached=5)), "act_reached"),
            ("act_reached text", edit_jsonl("runs.jsonl", lambda row: row["index"] == 3,
                                            lambda row: row.update(act_reached="3")), "act_reached"),
            ("act_reached bool", edit_jsonl("runs.jsonl", lambda row: row["index"] == 3,
                                            lambda row: row.update(act_reached=True)), "act_reached"),
            ("aggregates", edit_summary(lambda p: None, aggregates={"runs": 127}), "complete chunk"),
        )
        for n, (label, edit, pattern) in enumerate(cases):
            with self.subTest(label):
                lane = f"fights{n}"
                jobs = [self.arm_job(0, 128, lane=lane, story=story, edit=edit)[0],
                        self.arm_job(128, 128, lane=lane)[0]]
                with self.admission_refused(pattern):
                    self.admit_arm(jobs)
                # An entry the host never admitted over the same jobs fails the gate's load the same way.
                entry = nr._append_entry(NEW, forged_arm_entry(self, jobs))
                with self.admission_refused(pattern):
                    nr.load_admitted_arm(entry["seq"], panel=SELECTION, policy_sha=PSHA)
        # The control: the same story without the defect is admitted.
        jobs = [self.arm_job(0, 128, lane="fights-ok", story=story)[0], self.arm_job(128, 128, lane="fights-ok")[0]]
        self.assertEqual(self.admit_arm(jobs)["policy_round"], 8)

    def refused_both_ways(self, edit, pattern, *, story=None, lane="defect"):
        """Jobs whose chunk 0:128 carries ``edit`` are refused by ``admit-arm``, and by the gate's reader when an
        entry the host never admitted cites them (the shared arm evidence check)."""
        jobs = [self.arm_job(0, 128, lane=lane, story=story, edit=edit)[0], self.arm_job(128, 128, lane=lane)[0]]
        with self.admission_refused(pattern):
            self.admit_arm(jobs)
        entry = nr._append_entry(NEW, forged_arm_entry(self, jobs))
        with self.admission_refused(pattern):
            nr.load_admitted_arm(entry["seq"], panel=SELECTION, policy_sha=PSHA)

    def test_fight_label_refusals(self):
        """Fix round 1 (I1): a fight's act and kind are the producer's labels; a damaged one is refused, never dropped
        from the Act 1 boss count."""
        self.assertEqual(set(nr.ARM_FIGHT_KINDS), {*full.FIGHT_KINDS.values(), "other"})
        boss = {"floors": 30, "act": 2, "fights": [(1, "hallway", "victory"), (1, "boss", "death")]}

        def story(index):
            return boss if index == 3 else default_story(index)

        def label(change):
            return edit_jsonl("fights.jsonl", lambda row: row["run"] == 3 and row["kind"] == "boss", change)

        cases = (("act '1'", label(lambda row: row.update(act="1")), "act '1' is not an integer"),
                 ("act true", label(lambda row: row.update(act=True)), "act True is not an integer"),
                 ("act 0", label(lambda row: row.update(act=0)), "act 0 is not an integer"),
                 ("act 5", label(lambda row: row.update(act=5)), "act 5 is not an integer"),
                 ("missing act", label(lambda row: row.pop("act")), "act None is not an integer"),
                 ("missing kind", label(lambda row: row.pop("kind")), "kind None is not one of"),
                 ("unknown kind", label(lambda row: row.update(kind="miniboss")), "kind 'miniboss' is not one of"),
                 ("kind not text", label(lambda row: row.update(kind=["boss"])), "is not one of"),
                 ("encounter not text", label(lambda row: row.update(encounter=["hexaghost"])),
                  "encounter .* is not text"))
        for n, (name, edit, pattern) in enumerate(cases):
            with self.subTest(name):
                self.refused_both_ways(edit, pattern, story=story, lane=f"label{n}")
        jobs = [self.arm_job(0, 128, lane="label-ok", story=story)[0], self.arm_job(128, 128, lane="label-ok")[0]]
        self.assertEqual(self.admit_arm(jobs)["kind"], "arm")

    def test_censor_consistency_refusals(self):
        """Fix round 1 (I2): a run's censored flag, its reason (and fault detail) and its fight outcomes agree."""
        fought = {"floors": 30, "act": 2, "fights": [(1, "hallway", "victory"), (1, "boss", "censored")]}
        quiet = {"floors": 30, "act": 2, "censored": True, "fights": [(1, "hallway", "victory")]}

        def story(play):
            return lambda index: play if index == 3 else default_story(index)

        def run(change):
            return edit_jsonl("runs.jsonl", lambda row: row["index"] == 3, change)

        def fight(change):
            return edit_jsonl("fights.jsonl", lambda row: row["run"] == 3 and row["case_id"].endswith("001"), change)

        def both(*edits):
            def edit(files):
                for one in edits:
                    one(files)
            return edit

        cases = (
            ("uncensored with a reason and a censored fight", fought, run(lambda row: row.update(censored=False)),
             "uncensored run records"),
            ("uncensored with a reason", default_story(3), run(lambda row: row.update(censor_reason="run_cap")),
             "uncensored run records"),
            ("censored flag not a boolean", quiet, run(lambda row: row.update(censored=1)), "is not a boolean"),
            ("censored without a reason", quiet, run(lambda row: row.update(censor_reason=None)),
             "no recognised censor_reason"),
            ("censored with an unknown reason", quiet, run(lambda row: row.update(censor_reason="timeout")),
             "no recognised censor_reason"),
            ("fault censor without detail", quiet, run(lambda row: row.update(censor_reason="capacity")),
             "no valid censor_detail"),
            ("fault censor with bad detail", quiet,
             run(lambda row: row.update(censor_reason="capacity", censor_detail={"group": "x", "required": 1,
                                                                                 "capacity": 2})),
             "no valid censor_detail"),
            ("censored fight of another reason", fought, fight(lambda row: row.update(censor_reason="fight_cap")),
             "not the run's"),
            ("censored outcome without a fight reason", fought, fight(lambda row: row.update(censor_reason=None)),
             "disagree"),
            ("turn cap outside a fight", quiet, run(lambda row: row.update(censor_reason="turn_cap")),
             "no fight of the run is censored"),
            ("censored fight not the last", {"floors": 30, "act": 2, "censored": True,
                                             "fights": [(1, "boss", "censored"), (1, "hallway", "victory")]},
             both(), "last and only"),
        )
        for n, (name, play, edit, pattern) in enumerate(cases):
            with self.subTest(name):
                self.refused_both_ways(edit, pattern, story=story(play), lane=f"censor{n}")
        # Consistent evidence is admitted: a run_cap outside combat, a censored fight, and a valid fault censor.
        for n, (play, edit) in enumerate((
                (quiet, None), (fought, None),
                (quiet, run(lambda row: row.update(censor_reason="capacity", censor_detail=CAPACITY_DETAIL))))):
            jobs = [self.arm_job(0, 128, lane=f"censor-ok{n}", story=story(play), edit=edit)[0],
                    self.arm_job(128, 128, lane=f"censor-ok{n}")[0]]
            self.assertEqual(self.admit_arm(jobs)["kind"], "arm")

    def test_malformed_shapes_exit_2(self):
        """Fix round 1 (I3): a non-object ``aggregates`` and a malformed Act 2 assignment are refusals (exit 2), never
        a traceback."""
        cases = (("aggregates list", edit_summary(lambda p: None, aggregates=[128]), "aggregates"),
                 ("aggregates text", edit_summary(lambda p: None, aggregates="128"), "aggregates"),
                 ("assignment list", edit_jsonl("runs.jsonl", lambda row: row["index"] == 3,
                                                lambda row: row.update(act_bosses={"2": ["champ"]})), "act_bosses"),
                 ("assignment int", edit_jsonl("runs.jsonl", lambda row: row["index"] == 3,
                                               lambda row: row.update(act_bosses={"2": 7})), "act_bosses"),
                 ("act_bosses list", edit_jsonl("runs.jsonl", lambda row: row["index"] == 3,
                                                lambda row: row.update(act_bosses=["champ"])), "act_bosses"))
        for n, (name, edit, pattern) in enumerate(cases):
            with self.subTest(name):
                lane = f"shape{n}"
                jobs = [self.arm_job(0, 128, lane=lane, edit=edit)[0], self.arm_job(128, 128, lane=lane)[0]]
                code, err = self.cli_admit_arm(jobs)
                self.assertEqual(code, 2, err)
                self.assertNotIn("Traceback", err)
                self.assertIn(pattern, err)

    def test_no_registry_flag_for_arms(self):
        self.assertFalse({"registry", "registry_path", "path_override"} & set(
            inspect.signature(nr.load_admitted_arm).parameters))
        self.assertFalse({"registry", "registry_path", "path_override"} & set(
            inspect.signature(nr.admit_arm).parameters))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            nr.main(["admit-arm", "--registry", "/x"])
        self.assertEqual(raised.exception.code, 2)


def edit_summary(change, **top):
    """An ``arm_job`` edit: ``change(provenance)`` on the chunk summary, and top-level fields replaced by ``top``."""
    def edit(files):
        summary = json.loads(files["summary.json"])
        change(summary["provenance"])
        summary.update(top)
        files["summary.json"] = json.dumps(summary).encode()
    return edit


def forged_arm_entry(case: _Registry, jobs, *, panel: str = SELECTION, policy: str = PSHA, policy_round: int = 8,
                     identity: dict | None = None) -> dict:
    """The arm entry ``admit-arm`` would write for ``jobs`` (their real records), appended without admission."""
    records = {jid: json.loads((case.state / cb.JOBS_SUBDIR / f"{jid}.json").read_text()) for jid in jobs}
    return {"kind": "arm", "scope": "production", "panel": panel, "policy_sha256": policy,
            "policy_round": policy_round, "search_identity": identity, "jobs": list(jobs),
            "digests": {jid: records[jid]["end"]["digests"] for jid in jobs},
            "job_record_sha256s": {jid: case.record_sha(jid) for jid in jobs}}


# -- DISTILL-10X M2 Task 2: the student evidence, its append-only uniqueness and its recheck -------------------------

# Task 6 adds the distill-train kind to cpu_budget.KINDS; until then the tests stand it up as the plan fixes it.
DISTILL_TRAIN_KIND = cb.KindSpec("distill/gym-1.2.9/distill-10x/train", "train", "--output", "24g",
                                 "distill_train_entry.py", ("production",), False)
DATASET_SHA = fake_sha("dataset manifest")


def train_summary(output: Path, *, chosen: str = "checkpoint-best", **changes) -> dict:
    """The trainer's summary of a warm-started S1b run in ``output`` (the fields admission reads)."""
    summary = {"schema": "spire-learn-distill-train-summary-v1", "status": "complete",
               "chosen": {"step": 250, "checkpoint": str(output / chosen)},
               "final": {"step": 2625, "checkpoint": str(output / "checkpoint-final")},
               "run_metadata": {"operation": "distill-train", "config_file_sha256": ei.S1B_CONFIG_SHA256,
                                "dataset_manifest_sha256": DATASET_SHA},
               "provenance": {"dataset_manifest_sha256": DATASET_SHA},
               "init_student": {"path": "/s1", "checkpoint_sha256": S1CK, "training_summary_sha256": fake_sha("s1")}}
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(summary.get(key), dict):
            summary[key] = {**summary[key], **value}
        else:
            summary[key] = value
    return summary


class StudentAdmissionTests(_Registry):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.dict(cb.KINDS, {"distill-train": DISTILL_TRAIN_KIND}))

    def train_job(self, *, kind: str = "distill-train", revision: str = G_RUN, summary=None,
                  lane: str = "dx2-train") -> tuple[str, dict, Path]:
        """A distill-train job whose output is a trainer's: the summary, the chosen and final checkpoints and the
        train log. ``summary(output)`` gives the summary document (default ``train_summary``)."""

        def build(output: Path) -> None:
            for name, weights in (("checkpoint-best", b"best"), ("checkpoint-final", b"final")):
                (output / name).mkdir(parents=True)
                (output / name / "metadata.json").write_text(json.dumps({"name": name}))
                (output / name / "model.pt").write_bytes(weights)
                (output / name / "training.pt").write_bytes(b"optimizer " + weights)
            (output / "train_log.jsonl").write_text("{}\n")
            (output / "summary.json").write_text(json.dumps((summary or train_summary)(output)))

        jid, record = self.job(kind, scope="production", lane=lane, build=build, revision=revision,
                               entry_args=["--config", str(self.root / "configs/neural/distill-gym-1.2.9/s1b.toml"),
                                           "--output", f"{cb.JOB_DIR_TOKEN}/{cb.KINDS[kind].output}"])
        return jid, record, Path(record["entry_output"])

    def evidence(self, jid: str, **changes) -> dict:
        arguments = {"job": jid, "g_run": G_RUN, "config_sha": ei.S1B_CONFIG_SHA256, "dataset_sha": DATASET_SHA,
                     **changes}
        return nr.student_evidence(**arguments)

    def test_student_evidence_checks(self):
        jid, record, output = self.train_job()
        fields = self.evidence(jid)
        chosen = {f"checkpoint-best/{name}": sha((output / "checkpoint-best" / name).read_bytes())
                  for name in ("metadata.json", "model.pt", "training.pt")}
        self.assertEqual(fields, {
            "kind": "student", "scope": "production", "job": jid,
            "path": output.relative_to(self.root).as_posix(),
            "digests": {"summary.json": sha((output / "summary.json").read_bytes()), **chosen},
            "job_record_sha256": self.record_sha(jid), "parent_sha256": S1CK,
            "inputs": {"config_sha256": ei.S1B_CONFIG_SHA256, "dataset_sha256": DATASET_SHA, "g_run": G_RUN}})
        self.assertEqual(ei.registry_entries(NEW), ())  # the evidence check writes nothing
        failed_jid, failed, _ = self.train_job(lane="dx2-failed")
        failed["end"].update(status="failed", runner_success=False, process_exit=1, final_exit_status=1)
        self.write_record(failed)
        pg_jid, _, _ = self.train_job(kind="pg-update", lane="pg-prod")
        changed_jid, _, changed_output = self.train_job(lane="dx2-changed")
        (changed_output / "checkpoint-best/model.pt").write_bytes(b"swapped")
        cases = [
            ("pg-update job", pg_jid, {}, "is a pg-update job, not distill-train"),
            ("failed", failed_jid, {}, "did not succeed"),
            ("another revision", jid, {"g_run": OTHER_REVISION}, "not clean at --g-run"),
            ("changed output", changed_jid, {}, "output changed after the job ended"),
            ("config not pinned", jid, {"config_sha": fake_sha("another config")},
             "not a pinned native student config"),
            ("dataset differing", jid, {"dataset_sha": fake_sha("another dataset")}, "dataset_manifest_sha256"),
        ]
        for case, summary, pattern in (
                ("config_file_sha256 not the pin", lambda out: train_summary(out, run_metadata={
                    "config_file_sha256": fake_sha("another config")}), "config_file_sha256"),
                ("init not S1CK", lambda out: train_summary(out, init_student={"checkpoint_sha256": fake_sha("x")}),
                 "init_student"),
                ("no init", lambda out: train_summary(out, init_student=None), "init_student"),
                ("summary not complete", lambda out: train_summary(out, status="failed"), "not a complete"),
                ("chosen files missing from digests",
                 lambda out: train_summary(out, chosen="checkpoint-missing"), "chosen checkpoint checkpoint-missing")):
            other, _, _ = self.train_job(summary=summary, lane=f"dx2-{len(cases)}")
            cases.append((case, other, {}, pattern))
        for case, job, changes, pattern in cases:
            with self.subTest(case=case), self.admission_refused(pattern):
                self.evidence(job, **changes)
        self.assertEqual(ei.registry_entries(NEW), ())

    def test_append_student_unique(self):
        jid, _, _ = self.train_job()
        fields = self.evidence(jid)
        self.assertEqual(nr.append_student(fields), 1)
        entries = ei.registry_entries(NEW)
        self.assertEqual(entries[0], {**fields, "seq": 1, "prev_sha256": ei.ZERO_SHA256})
        registry = ei.registry_path(NEW)
        before = registry.read_bytes()
        other = {"job": "dx2-train.other.a1", "job_record_sha256": fake_sha("another record"),
                 "path": "artifacts/development/neural-combat/elsewhere/train",
                 "digests": {**fields["digests"], "summary.json": fake_sha("another summary")}}
        for case, reused in (("everything", {}), ("job", {"job": jid}),
                             ("record", {"job_record_sha256": fields["job_record_sha256"]}),
                             ("path", {"path": fields["path"]}),
                             ("summary", {"digests": fields["digests"]})):
            with self.subTest(case=case), self.admission_refused("already admitted"):
                nr.append_student({**fields, **other, **reused} if reused else dict(fields))
            self.assertEqual(registry.read_bytes(), before)
        # Only student entries are appended here, and only in their exact shape.
        for case, bad in (("another kind", {**fields, **other, "kind": "run-policy"}),
                          ("a seq", {**fields, **other, "seq": 2}),
                          ("an unpinned config", {**fields, **other, "inputs": {**fields["inputs"],
                                                                               "config_sha256": fake_sha("c")}})):
            with self.subTest(case=case), self.admission_refused("student"):
                nr.append_student(bad)
            self.assertEqual(registry.read_bytes(), before)
        # The absence check and the append share the registry lock.
        held = []
        real_lock = nr.registry_lock

        @contextlib.contextmanager
        def spying(epoch):
            with real_lock(epoch):
                held.append(True)
                yield
                held.pop()

        def unadmitted(*args, **kwargs):
            self.assertEqual(held, [True])
            raise nr.AdmissionRefused("refused under the lock")

        with patch.object(nr, "registry_lock", spying), patch.object(nr, "require_unadmitted", unadmitted), \
                self.admission_refused("refused under the lock"):
            nr.append_student({**fields, **other})

    def test_recheck_student(self):
        jid, record, output = self.train_job()
        nr.append_student(self.evidence(jid))
        entry = ei.registry_entries(NEW)[0]
        nr.recheck_entry(entry, ei.registry_entries(NEW))  # an admitted entry rechecks cleanly (no uniqueness test)
        # A forged entry claiming other inputs fails, as does a changed record or digest.
        forged = {**entry, "inputs": {**entry["inputs"], "dataset_sha256": fake_sha("another dataset")}}
        with self.admission_refused("dataset_manifest_sha256"):
            nr.recheck_entry(forged, ())
        with self.admission_refused("job_record_sha256"):
            nr.recheck_entry({**entry, "job_record_sha256": fake_sha("another record")}, ())
        record["polls"] = [[111.0, 4.0]]
        self.write_record(record)
        with self.admission_refused("job_record_sha256"):
            nr.recheck_entry(entry, ())
        record["polls"] = [[110.0, 4.0]]
        self.write_record(record)
        nr.recheck_entry(entry, ())
        (output / "checkpoint-best/training.pt").write_bytes(b"changed")
        with self.admission_refused("output changed after the job ended"):
            nr.recheck_entry(entry, ())


if __name__ == "__main__":
    unittest.main()
