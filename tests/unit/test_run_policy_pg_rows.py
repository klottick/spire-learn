"""Synthetic rollout contract checks without Torch.

The chunk-list loader ``load_rollout_rows`` is the legacy route (gym-1.2.4): its fixtures are gym-1.2.4 chunks, and it
refuses a registry epoch. A gym-1.2.9 update reads only an admitted batch (``load_admitted_batch``; its admission
fixtures are ``test_native_registry``'s)."""

import contextlib
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from spire_learn.neural import epoch_import as ei
from spire_learn.neural import run_policy_pg
from spire_learn.neural.gym_contracts import LEGACY_RUN_POLICY_EPOCH, PINNED_CONTRACT, EpochMismatchError
from spire_learn.neural.run_policy import RunPolicyError, TrainingHoldError
from spire_learn.neural.run_policy_pg import (
    RolloutChunk, RolloutRows, load_pg_config, load_rollout_rows, parse_rollout_chunks,
)
from spire_learn.neural.run_record import Option, RunStateRecord
from tests.support import impose_training_holds, lift_training_holds
from tests.unit import test_native_registry as registry_tests


PARENT = "a" * 64
EPOCH = LEGACY_RUN_POLICY_EPOCH  # gym-1.2.4: the legacy chunks' recorded rules epoch, and the loads' expected one
COMBAT = "c0" * 32
DECISIONS = 600  # a run row's committed decision count (every fixture decision row is below it)
CAPACITY_DETAIL = {"group": "combat_cards", "required": 1025, "capacity": 1024}
ISSUED_DETAIL = {"counter": "issued_combat_cards", "limit": 32_767, "attempted": 32_768}
RECORD = RunStateRecord("ironclad", 20, 1, 5, 50, 80, 100, (), (), (), (False,) * 3, boss="slime_boss")
OPTIONS = (Option("key", "emerald_key"), Option("skip", "skip"))


def decision(run="r0", **changes):
    return {"run": run, "decision": 5, "type": "emerald_reward", "rule": "policy:emerald_reward",
            "record": RECORD.to_json(), "options": [option.to_json() for option in OPTIONS],
            "scores": [0.0, 0.0], "chosen": 1, "virtual": True, "return_before": 4.0,
            "partition": "train", "round": 1, "policy_summary_sha256": PARENT,
            "sampled": True, "logp": -0.6931471805599453, **changes}


def row_bytes(row):
    return ("  " + json.dumps(row) + "\r\n").encode()


def run_row(run_id, *, censored=False, reason=None, detail=None, decisions=DECISIONS, **changes):
    """A ``runs.jsonl`` row as the producer writes it; a censored row defaults to the turn cap (a fault censor adds
    its ``censor_detail``)."""
    if censored and reason is None:
        reason = "turn_cap"
    row = {"run_id": run_id, "censored": censored, "censor_reason": reason, "decisions": decisions,
           "episode_return": 10.0}
    if detail is not None:
        row.update(censor_detail=detail, censor_fight=f"{run_id}/fight-000")
    return {**row, **changes}


def chunk_bytes(runs, rows) -> tuple[bytes, bytes]:
    """``runs.jsonl`` and ``policy_decisions.jsonl`` bytes for run rows ``runs`` and decision rows ``rows``."""
    return ("".join(json.dumps(run) + "\n" for run in runs).encode(), b"".join(row_bytes(row) for row in rows))


def write_chunk(directory: Path, rows, *, runs=1, censored=0, drop_return=False, panel_changes=None,
                parent=PARENT, checkpoint=COMBAT, run_prefix="r", rules_epoch=EPOCH, run_changes=None) -> Path:
    """A completed stage2-train chunk played by combat checkpoint ``checkpoint`` (None records no checkpoint).

    The first ``censored`` runs are turn-capped; ``run_changes`` maps a run index to ``run_row`` keyword changes."""
    panel = {"name": "stage2-train", "partition": "train", "round": 1, "replica": 200}
    panel.update(panel_changes or {})
    summary = {"schema": "spire-learn-full-run-v1", "aggregates": {"runs": runs},
               "provenance": {"partition": "train", "panel": panel, "rules_epoch": rules_epoch, "stage2": {
                   "round": 1, "sample": True, "policy_summary_sha256": parent, "research_seed": 2026120201},
                   "checkpoint": None if checkpoint is None else {
                       "sha256": checkpoint, "files": {"model.pt": "d" * 64}}}}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(json.dumps(summary))
    run_rows = [run_row(f"{run_prefix}{i}", **{"censored": i < censored, **(run_changes or {}).get(i, {})})
                for i in range(runs)]
    for row in run_rows if drop_return else ():
        del row["episode_return"]
    (directory / "runs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in run_rows))
    (directory / "policy_decisions.jsonl").write_bytes(b"".join(row_bytes(row) for row in rows))
    return directory


class RolloutRowsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        # PG is held in gym-1.2.9 (test_training_holds); lift only its hold to reach the reader's checks.
        self.enterContext(lift_training_holds("pg"))

    def load(self, rows, *, pin=COMBAT, **chunk):
        write_chunk(self.root, rows, **chunk)
        return load_rollout_rows([self.root], round=1, parent_sha256=PARENT, combat_checkpoint_sha256=pin,
                                 expected_epoch=EPOCH)

    row_bytes = staticmethod(row_bytes)

    def test_pins_combat_checkpoint(self):
        rows = self.load([decision()])
        self.assertEqual(rows.combat_checkpoint_sha256, COMBAT)
        self.assertEqual(rows.chunks[0]["provenance"]["checkpoint"]["sha256"], COMBAT)
        for label, pin, checkpoint in (("other pin", "b" * 64, COMBAT), ("no checkpoint", COMBAT, None),
                                       ("malformed pin", "C0" * 32, COMBAT)):
            with self.subTest(label), self.assertRaisesRegex(RunPolicyError, "combat checkpoint"):
                self.load([decision()], pin=pin, checkpoint=checkpoint)
        mixed = (write_chunk(self.root / "first", [decision("a0")], run_prefix="a"),
                 write_chunk(self.root / "second", [decision("b0")], run_prefix="b", checkpoint="b" * 64))
        with self.assertRaisesRegex(RunPolicyError, "combat checkpoint"):
            load_rollout_rows(mixed, round=1, parent_sha256=PARENT, combat_checkpoint_sha256=COMBAT,
                              expected_epoch=EPOCH)
        with self.assertRaisesRegex(RunPolicyError, "combat checkpoint"):
            load_rollout_rows(mixed, round=1, parent_sha256=PARENT, combat_checkpoint_sha256="b" * 64,
                              expected_epoch=EPOCH)

    def test_refuses_non_train_rows(self):
        with self.assertRaisesRegex(RunPolicyError, "train partition"):
            self.load([decision(partition="selection")])
        with self.assertRaisesRegex(RunPolicyError, "stage2-train"):
            self.load([decision()], panel_changes={"partition": "final"})

    def test_refuses_wrong_parent(self):
        with self.assertRaisesRegex(RunPolicyError, "parent"):
            self.load([decision(policy_summary_sha256="b" * 64)])

    def test_refuses_unsampled_rows(self):
        with self.assertRaisesRegex(RunPolicyError, "sampled"):
            self.load([decision(sampled=False)])
        row = decision()
        del row["logp"]
        with self.assertRaisesRegex(RunPolicyError, "logp"):
            self.load([row])

    def test_refuses_wrong_round_and_missing_return(self):
        with self.assertRaisesRegex(RunPolicyError, "round"):
            self.load([decision(round=2)])
        with self.assertRaisesRegex(RunPolicyError, "episode_return"):
            self.load([decision()], drop_return=True)

    def test_censored_runs_dropped_and_capped(self):
        kept = decision("r3")
        rows = self.load([decision(), kept], runs=100, censored=1)
        self.assertEqual((rows.total_runs, rows.censored_runs, rows.censored_rows), (100, 1, 1))
        self.assertEqual([row.run for row in rows], ["r3"])
        self.assertEqual(rows.dataset_sha256, hashlib.sha256(self.row_bytes(kept)).hexdigest())
        self.assertEqual(self.load([kept], runs=100, censored=2).censored_runs, 2)
        with self.assertRaisesRegex(RunPolicyError, "censored"):
            self.load([kept], runs=100, censored=3)

    def test_virtual_and_physical_rows_can_share_decision_index(self):
        virtual = decision()
        physical = decision(type="potion_reward", rule="policy:potion_reward", virtual=False, chosen=0)
        rows = self.load([virtual, {"rule": "mechanical:proceed"}, physical])
        self.assertEqual([row.type for row in rows], ["emerald_reward", "potion_reward"])
        self.assertEqual(rows[0].options[1], Option("skip", "skip"))
        self.assertEqual([row.return_to_go for row in rows], [6.0, 6.0])
        self.assertEqual(rows.dataset_sha256,
                         hashlib.sha256(self.row_bytes(virtual) + self.row_bytes(physical)).hexdigest())
        with self.assertRaisesRegex(RunPolicyError, "duplicate"):
            self.load([virtual, virtual])

    def test_legacy_loader_refuses_gym_129_chunks(self):
        """The legacy loader keeps its epoch check and refuses every registry epoch: gym-1.2.9 chunks load only as an
        admitted batch."""
        new = PINNED_CONTRACT.rules_epoch
        self.assertIn(new, ei.REGISTRY_EPOCHS)
        write_chunk(self.root, [decision()], rules_epoch=new)
        with self.assertRaisesRegex(RunPolicyError, "gym-1.2.9 is a registry epoch.*admitted batch"):
            load_rollout_rows([self.root], round=1, parent_sha256=PARENT, combat_checkpoint_sha256=COMBAT,
                              expected_epoch=new)
        with self.assertRaisesRegex(EpochMismatchError, f"{new}, not {EPOCH}"):
            load_rollout_rows([self.root], round=1, parent_sha256=PARENT, combat_checkpoint_sha256=COMBAT,
                              expected_epoch=EPOCH)
        self.assertEqual(len(self.load([decision()])), 1)  # its gym-1.2.4 chunks load as before

    def test_pinned_config_and_unknown_key(self):
        config = load_pg_config(Path(__file__).resolve().parents[2] /
                                "configs/neural/run-decisions/run-policy-ironclad-s2-pg.toml")
        self.assertEqual((config.lr, config.epochs, config.minibatch, config.seed_base), (1e-4, 3, 2048, 20261202))
        self.assertEqual(config.rollout_runs, 16384)
        path = self.root / "config.toml"
        path.write_text("mystery = 1\n")
        with self.assertRaisesRegex(RunPolicyError, "unknown"):
            load_pg_config(path)
        # The qualification config: the stage-2 values with 8 rollout runs.
        qual = load_pg_config(Path(__file__).resolve().parents[2] / "configs/neural/run-decisions/run-search-qual.toml")
        self.assertEqual(qual, run_policy_pg.PgConfig(**{**config.__dict__, "rollout_runs": 8}))
        self.assertEqual(run_policy_pg.parse_pg_config(b"threads = 1\n"), run_policy_pg.PgConfig(threads=1))


def population(count, censors=None, *, prefix="r"):
    """``count`` run rows ``r0``..; ``censors`` maps a run index to its ``run_row`` keyword changes."""
    return [run_row(f"{prefix}{i}", **(censors or {}).get(i, {})) for i in range(count)]


def fault(reason="capacity", decisions=7, **changes):
    detail = CAPACITY_DETAIL if reason == "capacity" else ISSUED_DETAIL
    return {"censored": True, "reason": reason, "detail": detail, "decisions": decisions, **changes}


def truncation(run, reason, committed, masked):
    key = {"capacity": "capacity:combat_cards", "issued_combat_cards": "issued_combat_cards"}.get(reason)
    return {"run": run, "reason": reason, "detail_key": key, "committed_decisions": committed, "rows_masked": masked}


class TruncationContractTests(unittest.TestCase):
    """User Ruling 2 in PG training: a fault-censored run is a truncation (spec 5hx), checked at the shared parser."""

    def parse(self, runs, rows, *, scheduled=None, label="chunk"):
        runs_raw, rows_raw = chunk_bytes(runs, rows)
        return parse_rollout_chunks([RolloutChunk(label, runs_raw, rows_raw, len(runs))],
                                    scheduled=len(runs) if scheduled is None else scheduled,
                                    round=1, parent_sha256=PARENT)

    def test_two_run_boundary(self):
        complete = [decision("r1", decision=2, return_before=1.0), decision("r1", decision=5, return_before=4.0)]
        censored = [decision("r0", decision=index) for index in (0, 3, 6)]
        mixed = [complete[0], censored[0], censored[1], complete[1], censored[2]]
        parsed = self.parse(population(100, {0: fault(decisions=7)}), mixed)
        without = self.parse(population(100)[1:], complete)
        self.assertEqual(parsed.rows, without.rows)
        self.assertEqual([(row.run, row.decision, row.return_to_go) for row in parsed.rows],
                         [("r1", 2, 9.0), ("r1", 5, 6.0)])
        self.assertEqual(parsed.dataset_sha256, without.dataset_sha256)
        self.assertEqual(parsed.dataset_sha256,
                         hashlib.sha256(b"".join(map(row_bytes, complete))).hexdigest())
        self.assertEqual(parsed.truncations, (truncation("r0", "capacity", 7, 3),))
        self.assertEqual((parsed.total_runs, parsed.censored_runs, parsed.censored_rows), (100, 1, 3))
        self.assertEqual(without.truncations, ())

    def test_fault_on_first_decision(self):
        eligible = decision("r1")
        parsed = self.parse(population(100, {0: fault("issued_combat_cards", decisions=1)}),
                            [decision("r0", decision=0), eligible])
        self.assertEqual(parsed.truncations, (truncation("r0", "issued_combat_cards", 1, 1),))
        self.assertEqual([row.run for row in parsed.rows], ["r1"])
        for label, decisions in (("zero", 0), ("negative", -1), ("bool", True), ("float", 1.0), ("missing", None)):
            changes = fault("issued_combat_cards", decisions=decisions)
            if decisions is None:
                changes["decisions"] = 1
            runs = population(100, {0: changes})
            if decisions is None:
                del runs[0]["decisions"]
            with self.subTest(label), self.assertRaisesRegex(RunPolicyError, "decisions must be an integer >= 1"):
                self.parse(runs, [eligible])
        with self.assertRaisesRegex(RunPolicyError, "past"):
            self.parse(population(100, {0: fault("issued_combat_cards", decisions=1)}),
                       [decision("r0", decision=1), eligible])

    def test_fault_on_last_decision(self):
        virtual = decision("r0", decision=6)
        physical = decision("r0", decision=6, type="potion_reward", rule="policy:potion_reward", virtual=False,
                            chosen=0)
        parsed = self.parse(population(100, {0: fault(decisions=7), 1: fault("issued_combat_cards", decisions=3)}),
                            [virtual, physical, decision("r2")], scheduled=100)
        # r1 faulted before any policy decision: masked, with no rows to mask.
        self.assertEqual(parsed.truncations, (truncation("r0", "capacity", 7, 2),
                                              truncation("r1", "issued_combat_cards", 3, 0)))
        self.assertEqual(parsed.censored_rows, 2)
        self.assertEqual([row.run for row in parsed.rows], ["r2"])

    def test_row_past_boundary_refused(self):
        for reason in ("capacity", "issued_combat_cards", "turn_cap", "fight_cap", "run_cap"):
            changes = fault(reason) if reason in ("capacity", "issued_combat_cards") else {
                "censored": True, "reason": reason, "decisions": 7}
            for index in (7, 8):
                with self.subTest(reason=reason, decision=index), \
                        self.assertRaisesRegex(RunPolicyError, f"r0: decision row {index} .*past the censored run"):
                    self.parse(population(100, {0: changes}), [decision("r0", decision=index), decision("r1")])

    def test_non_policy_row_past_boundary_refused(self):
        """Every decision row of a censored run is inside its boundary, not only the policy rows (review r1)."""
        caps = {"censored": True, "reason": "turn_cap", "decisions": 7}
        for label, changes in (("capacity", fault()), ("issued", fault("issued_combat_cards")), ("turn_cap", caps)):
            for index in (7, 8):
                rows = [{"run": "r0", "decision": index, "rule": "key:emerald-reward"}, decision("r1")]
                with self.subTest(label, decision=index), \
                        self.assertRaisesRegex(RunPolicyError, f"r0: decision row {index} .*past the censored run"):
                    self.parse(population(100, {0: changes}), rows)
            for index in (-1, "6", None, True):
                rows = [{"run": "r0", "decision": index, "rule": "mechanical:proceed"}, decision("r1")]
                with self.subTest(label, invalid=index), self.assertRaisesRegex(RunPolicyError, "decision index"):
                    self.parse(population(100, {0: changes}), rows)
            # Inside the boundary, a non-policy row is read and never counted in the mask statistics.
            parsed = self.parse(population(100, {0: changes}),
                                [{"run": "r0", "decision": 6, "rule": "key:emerald-reward"},
                                 decision("r0", decision=6), decision("r1")])
            self.assertEqual(parsed.truncations[0]["rows_masked"], 1)
            self.assertEqual(parsed.censor_rates["rows_masked_share"], 0.5)

    def test_masked_rows_build_no_target(self):
        """A masked row's structure is checked, but no return-to-go is built: extreme finite rewards on a censored run
        cannot veto the batch (review r1)."""
        complete = [decision("r1", decision=2, return_before=1.0), decision("r1", decision=5, return_before=4.0)]
        for changes in (fault(episode_return=1e308), {"censored": True, "decisions": 7, "episode_return": 1e308}):
            masked = [decision("r0", decision=3, return_before=-1e308), decision("r0", decision=6, return_before=1e308)]
            with self.subTest(reason=changes.get("reason")):
                parsed = self.parse(population(100, {0: changes}), [masked[0], *complete, masked[1]])
                without = self.parse(population(100)[1:], complete)
                self.assertEqual(parsed.rows, without.rows)
                self.assertEqual(parsed.dataset_sha256, without.dataset_sha256)
                self.assertEqual(parsed.dataset_sha256, hashlib.sha256(b"".join(map(row_bytes, complete))).hexdigest())
                self.assertEqual(parsed.truncations[0]["rows_masked"], 2)
        # The masked row's own fields are still checked.
        for bad in ({"return_before": "x"}, {"logp": 0.5}, {"chosen": 9}, {"round": 2}):
            with self.subTest(bad=bad), self.assertRaises(RunPolicyError):
                self.parse(population(100, {0: fault()}), [decision("r0", decision=3, **bad), *complete])
        with self.assertRaisesRegex(RunPolicyError, "duplicate"):
            self.parse(population(100, {0: fault()}), [decision("r0", decision=3), decision("r0", decision=3),
                                                        *complete])

    def test_malformed_detail_refused(self):
        malformed = {
            "no detail": ("capacity", None),
            "required equals capacity": ("capacity", {**CAPACITY_DETAIL, "required": 1024}),
            "issued detail under capacity": ("capacity", ISSUED_DETAIL),
            "capacity detail under issued": ("issued_combat_cards", CAPACITY_DETAIL),
            "attempted below limit": ("issued_combat_cards", {**ISSUED_DETAIL, "attempted": 1}),
            "a list": ("capacity", [["group", "combat_cards"]]),
        }
        for label, (reason, detail) in malformed.items():
            runs = population(100, {0: fault(reason)})
            if detail is None:
                del runs[0]["censor_detail"]
            else:
                runs[0]["censor_detail"] = detail
            with self.subTest(label), self.assertRaisesRegex(RunPolicyError, "malformed detail"):
                self.parse(runs, [decision("r1")])

    def test_unknown_censor_reason_refused(self):
        for reason in ("mystery", None, "step_cap", "death", "Capacity", 3):
            runs = population(100, {0: {"censored": True}})
            runs[0]["censor_reason"] = reason
            with self.subTest(reason=reason), self.assertRaisesRegex(RunPolicyError, "censor reason"):
                self.parse(runs, [decision("r1")])
        for reason in ("capacity", "turn_cap", "mystery"):
            with self.subTest(uncensored=reason), self.assertRaisesRegex(RunPolicyError, "censor reason"):
                self.parse(population(100, {0: {"reason": reason}}), [decision("r1")])

    def test_all_censored_refused(self):
        runs = population(100, {0: fault(), 1: {"censored": True}})
        with self.assertRaisesRegex(RunPolicyError, "no eligible"):
            self.parse(runs, [decision("r0"), decision("r1")])
        with self.assertRaisesRegex(RunPolicyError, "no eligible"):
            self.parse(population(100), [])

    def test_cap_denominator(self):
        kinds = (fault(), {"censored": True}, fault("issued_combat_cards"), {"censored": True, "reason": "run_cap"})
        for scheduled, limit in ((100, 2), (16_384, 327), (8_192, 163)):
            for censored, admitted in ((limit, True), (limit + 1, False)):
                runs = population(scheduled, {i: kinds[i % len(kinds)] for i in range(censored)})
                with self.subTest(scheduled=scheduled, censored=censored):
                    if admitted:
                        parsed = self.parse(runs, [decision(f"r{scheduled - 1}")])
                        self.assertEqual((parsed.censor_rates["censored"], parsed.censor_rates["scheduled"]),
                                         (censored, scheduled))
                    else:
                        with self.assertRaisesRegex(RunPolicyError, f"{censored}/{scheduled} runs censored"):
                            self.parse(runs, [decision(f"r{scheduled - 1}")])
        # The denominator is the scheduled count, which must equal the runs the chunks hold.
        for scheduled in (99, 101, 0, True):
            with self.subTest(scheduled=scheduled), self.assertRaisesRegex(RunPolicyError, "scheduled"):
                self.parse(population(100), [decision("r1")], scheduled=scheduled)

    def test_rates_reported_by_reason(self):
        censors = {0: fault(decisions=9), 1: fault("issued_combat_cards", decisions=4),
                   2: {"censored": True, "reason": "run_cap", "decisions": 3000}}
        rows = [decision("r0", decision=0), decision("r0", decision=8), decision("r2", decision=2999),
                decision("r3")]
        expected_truncations = (truncation("r0", "capacity", 9, 2), truncation("r1", "issued_combat_cards", 4, 0),
                                truncation("r2", "run_cap", 3000, 1))
        expected_rates = {"scheduled": 200, "censored": 3, "fault": 2, "cap": 1, "rows_masked_share": 0.75}
        parsed = self.parse(population(200, censors), rows)
        self.assertEqual(parsed.truncations, expected_truncations)
        self.assertEqual(parsed.censor_rates, expected_rates)
        self.assertEqual(parsed.chunk_censored, (3,))
        # load_rollout_rows goes through the same parser, its own summary counts as the scheduled denominator.
        with tempfile.TemporaryDirectory() as directory, lift_training_holds("pg"):
            chunk = write_chunk(Path(directory), rows, runs=200, run_changes={
                index: {"censored": changes.pop("censored"), **changes} for index, changes in
                ((index, dict(changes)) for index, changes in censors.items())})
            loaded = load_rollout_rows([chunk], round=1, parent_sha256=PARENT, combat_checkpoint_sha256=COMBAT,
                                       expected_epoch=EPOCH)
        self.assertEqual(loaded.truncations, expected_truncations)
        self.assertEqual(loaded.censor_rates, expected_rates)
        self.assertEqual((loaded.total_runs, loaded.censored_runs, loaded.censored_rows), (200, 3, 3))
        self.assertEqual(loaded.chunks[0]["censored_runs"], 3)
        self.assertEqual(loaded.rows, parsed.rows)


class AdmittedBatchLoaderTests(registry_tests._Batches):
    """``load_admitted_batch``: the batch entry binds before any chunk file is read, and every file is read once and
    must have its admitted digest."""

    CHUNK_FILES = ("summary.json", "runs.jsonl", "fights.jsonl", "policy_decisions.jsonl")

    def opened_chunk_files(self, opened):
        return [name for name in opened if name in self.CHUNK_FILES]

    def test_load_binds_batch_before_reading(self):
        jobs = self.chunk_jobs(8, 4)
        seq = self.admit_batch(jobs)["seq"]
        requests = {
            "round": dict(round_index=10),
            "parent": dict(parent=registry_tests.fake_sha("other parent")),
            "search identity": dict(identity=registry_tests.IDENTITY),
            "checkpoint": dict(checkpoint=registry_tests.fake_sha("other s1")),
            "scope": dict(scope="smoke"),
        }
        for name, request in requests.items():
            with self.subTest(name), registry_tests.counting_opens() as opened, \
                    self.assertRaisesRegex(RunPolicyError, f"batch {seq}"):
                self.load(seq, **request)
            self.assertEqual(self.opened_chunk_files(opened), [])
        # A coherent entry recording another rules epoch (the chain rebuilt around it) is refused the same way.
        self.rewrite_entry(seq, lambda entry: entry.update(rules_epoch=LEGACY_RUN_POLICY_EPOCH))
        with registry_tests.counting_opens() as opened, self.assertRaisesRegex(RunPolicyError, "rules epoch"):
            self.load(seq)
        self.assertEqual(self.opened_chunk_files(opened), [])
        # Not a batch, not in the registry, not a registry epoch.
        for batch, pattern in ((99, "no entry 99"), (0, "positive"), ("1", "positive")):
            with self.subTest(batch=batch), self.assertRaisesRegex(RunPolicyError, pattern):
                self.load(batch)
        with self.assertRaisesRegex(RunPolicyError, "registry epoch"):
            self.load(seq, epoch=LEGACY_RUN_POLICY_EPOCH)

    def test_loader_reads_each_file_once(self):
        jobs = self.chunk_jobs(8, 4)
        seq = self.admit_batch(jobs)["seq"]
        with registry_tests.counting_opens() as opened:
            rows = self.load(seq)
        self.assertEqual(sorted(self.opened_chunk_files(opened)),
                         sorted(["summary.json", "runs.jsonl", "policy_decisions.jsonl"] * 2))
        self.assertEqual([chunk["job"] for chunk in rows.chunks], jobs)
        self.assertEqual(rows.censor_rates["scheduled"], 8)

    def test_loader_refuses_digest_change(self):
        jobs = self.chunk_jobs(8, 4)
        seq = self.admit_batch(jobs)["seq"]
        output = Path(registry_tests.nr.load_job(jobs[1])[0]["entry_output"])
        for name in ("runs.jsonl", "policy_decisions.jsonl", "summary.json"):
            original = (output / name).read_bytes()
            with self.subTest(name):
                (output / name).write_bytes(original.replace(b"5.0", b"6.0").replace(b"-0.5", b"-0.25") + b"\n")
                with self.assertRaisesRegex(RunPolicyError, f"{name} does not match the admitted digest"):
                    self.load(seq)
                (output / name).write_bytes(original)
        # A symlinked chunk file, or a missing one, is refused (never followed).
        original = output / "runs.jsonl"
        moved = output.parent / "runs-elsewhere.jsonl"
        os.replace(original, moved)
        original.symlink_to(moved)
        with self.assertRaisesRegex(ei.NativeTrustError, "symlink"):
            self.load(seq)
        original.unlink()
        with self.assertRaisesRegex(ei.NativeTrustError, "cannot be read"):
            self.load(seq)
        os.replace(moved, original)
        self.assertEqual(self.load(seq).total_runs, 8)

    def test_loader_checks_membership(self):
        """The admitted index set, not only its count: a coherent entry naming another index set is refused."""
        jobs = self.chunk_jobs(8, 4)
        seq = self.admit_batch(jobs)["seq"]
        self.rewrite_entry(seq, lambda entry: entry.update(index_set=[[4, 8]]))
        with self.assertRaisesRegex(RunPolicyError, "index set"):
            self.load(seq)

    def test_pg_update_requires_issued_rows(self):
        """Fix round 1 (I1): in a registry epoch ``pg_update`` takes only rows ``load_admitted_batch`` issued, and the
        qualification lift follows the verified entry's scope, never a caller-set field; legacy rows are unchanged.
        Each refusal comes before torch is imported."""
        NEW = registry_tests.NEW

        def update(rows, **options):
            with patch("builtins.__import__", side_effect=registry_tests._refuse_torch):
                run_policy_pg.pg_update(object(), object(), rows, run_policy_pg.PgConfig(), **options)

        def hand_built(epoch=NEW, **fields):
            return RolloutRows((), 9, 0, 0, 0, "0" * 64, (), registry_tests.S1CK, epoch, (), {}, **fields)

        forged = hand_built(batch_seq=1, scope="qualification")
        # Hand-built qualification rows: refused with the lift, with the hold in force (imposed again: RUN-SEARCH
        # lifted it in production) or lifted.
        with impose_training_holds("pg"), self.assertRaisesRegex(RunPolicyError, "hand-built"):
            update(forged, hold_override="qualification")
        with lift_training_holds("pg"), self.assertRaisesRegex(RunPolicyError, "hand-built"):
            update(forged, hold_override="qualification")
        # Without the lift: the hold first; once it is lifted, hand-built registry rows are still refused.
        with impose_training_holds("pg"), self.assertRaisesRegex(TrainingHoldError, "held"):
            update(forged)
        with lift_training_holds("pg"), self.assertRaisesRegex(RunPolicyError, "hand-built"):
            update(forged)
        # Issued rows: a production batch's never take the lift, nor does a copy or an edit relabelled qualification.
        production = self.load(self.admit_batch(self.chunk_jobs(8, 4))["seq"])
        relabelled = dataclasses.replace(production, scope="qualification")
        with self.assertRaisesRegex(RunPolicyError, "scope 'production'"):
            update(production, hold_override="qualification")
        with self.assertRaisesRegex(RunPolicyError, "hand-built"):
            update(relabelled, hold_override="qualification")
        edited = self.load(1)
        object.__setattr__(edited, "scope", "qualification")
        with self.assertRaisesRegex(RunPolicyError, "changed after issue: scope is 'qualification'"):
            update(edited, hold_override="qualification")
        with lift_training_holds("pg"), self.assertRaises(registry_tests.TorchReached):
            update(production)  # issued rows past the lifted hold reach the update
        # Issued qualification rows take the lift with the hold in force (imposed again: RUN-SEARCH lifted it).
        jobs = self.chunk_jobs(8, 4, scope="qualification", lane="native-qual")
        seq = self.admit_batch(jobs, scope="qualification")["seq"]
        qualification = run_policy_pg.load_admitted_batch(
            seq, round=9, parent_sha256=registry_tests.PSHA, search_identity=None, expected_epoch=NEW,
            combat_checkpoint_sha256=registry_tests.S1CK, scope="qualification", hold_override="qualification")
        with impose_training_holds("pg"):
            with self.assertRaises(registry_tests.TorchReached):
                update(qualification, hold_override="qualification")
            with self.assertRaisesRegex(TrainingHoldError, "held"):
                update(qualification)
        # Legacy rows stay hand-buildable (the gym-1.2.4 route never had a registry).
        with self.assertRaises(registry_tests.TorchReached):
            update(hand_built(LEGACY_RUN_POLICY_EPOCH))
        with self.assertRaisesRegex(RunPolicyError, "hand-built"):
            update(hand_built(LEGACY_RUN_POLICY_EPOCH, scope="qualification"), hold_override="qualification")

    def test_pg_update_trains_only_the_issued_payload(self):
        """Fix round 2 (I1): issued rows are found by identity and held to what the loader recorded. Editing the
        training payload after issue (a return-to-go, a row, a count) is refused, and flipping the epoch to gym-1.2.4
        never sends issued rows down the historical route; each refusal comes before torch is imported."""
        NEW = registry_tests.NEW

        def update(rows, **options):
            with patch("builtins.__import__", side_effect=registry_tests._refuse_torch):
                run_policy_pg.pg_update(object(), object(), rows, run_policy_pg.PgConfig(), **options)

        production = self.admit_batch(self.chunk_jobs(8, 4))["seq"]
        jobs = self.chunk_jobs(8, 4, scope="qualification", lane="native-qual")
        qualification = self.admit_batch(jobs, scope="qualification")["seq"]

        def load_qualification():
            return run_policy_pg.load_admitted_batch(
                qualification, round=9, parent_sha256=registry_tests.PSHA, search_identity=None, expected_epoch=NEW,
                combat_checkpoint_sha256=registry_tests.S1CK, scope="qualification", hold_override="qualification")

        edits = {
            "return-to-go": lambda rows: object.__setattr__(rows.rows[0], "return_to_go", 1e6),
            "chosen option": lambda rows: object.__setattr__(rows.rows[1], "chosen", 1),
            "dropped row": lambda rows: object.__setattr__(rows, "rows", rows.rows[1:]),
            "run count": lambda rows: object.__setattr__(rows, "total_runs", 7),
            "round": lambda rows: object.__setattr__(rows, "round", 10),
            "chunk provenance": lambda rows: rows.chunks[0].update(job="forged"),
        }
        for name, edit in edits.items():
            with self.subTest(name):
                rows = load_qualification()
                with self.assertRaises(registry_tests.TorchReached):
                    update(rows, hold_override="qualification")  # unchanged, it reaches the update
                edit(rows)
                with self.assertRaisesRegex(RunPolicyError, "training payload is not the one the loader verified"):
                    update(rows, hold_override="qualification")
        # The epoch flipped to gym-1.2.4 (where pg is not held): refused, with or without the hold, never historical.
        for hold in (False, True):
            rows = self.load(production)
            object.__setattr__(rows, "rules_epoch", LEGACY_RUN_POLICY_EPOCH)
            with self.subTest(hold_in_force=hold), contextlib.ExitStack() as stack:
                if not hold:
                    stack.enter_context(lift_training_holds("pg"))
                with self.assertRaisesRegex(RunPolicyError, "changed after issue: rules_epoch is 'gym-1.2.4'"):
                    update(rows)
        flipped = load_qualification()
        object.__setattr__(flipped, "rules_epoch", LEGACY_RUN_POLICY_EPOCH)
        with self.assertRaisesRegex(RunPolicyError, "changed after issue: rules_epoch"):
            update(flipped, hold_override="qualification")

    def test_pg_update_digest_reads_actual_values(self):
        """Fix round 3 (I1): the payload digest is built from the actual field values with exact types checked
        recursively, so a nested substitute that keeps the original text (its ``repr``) but gives ``encode`` other
        values or attributes is refused before torch is imported."""

        def update(rows):
            with patch("builtins.__import__", side_effect=registry_tests._refuse_torch):
                run_policy_pg.pg_update(object(), object(), rows, run_policy_pg.PgConfig(),
                                        hold_override="qualification")

        jobs = self.chunk_jobs(8, 4, scope="qualification", lane="native-qual")
        seq = self.admit_batch(jobs, scope="qualification")["seq"]

        def load():
            return run_policy_pg.load_admitted_batch(
                seq, round=9, parent_sha256=registry_tests.PSHA, search_identity=None,
                expected_epoch=registry_tests.NEW, combat_checkpoint_sha256=registry_tests.S1CK,
                scope="qualification", hold_override="qualification")

        def same_text(value, text):
            """A ``type(value)`` subclass instance equal to ``value`` whose ``repr`` is ``text``."""
            masked = type(f"Masked{type(value).__name__}", (type(value),), {"__repr__": lambda self: text})
            return masked(value)

        class RecordLike(RunStateRecord):
            """A record whose repr is the original's while encode reads another hp and deck."""

        class OptionLike:
            def __init__(self, original, ident):
                self.kind, self.ident, self.upgrades = original.kind, ident, original.upgrades
                self.extra, self.extra2, self.action, self._text = original.extra, original.extra2, None, repr(original)

            def __repr__(self):
                return self._text

        def masked_ident(rows):
            option = rows.rows[0].options[0]
            object.__setattr__(option, "ident", same_text("Forged Card", repr(option.ident)))

        def masked_record(rows):
            original = rows.rows[0].record
            text = repr(original)
            substitute = RecordLike(**{**{f.name: getattr(original, f.name) for f in dataclasses.fields(original)},
                                       "hp": 1, "deck": (("Forged", 0, 0),)})
            RecordLike.__repr__ = lambda self: text
            object.__setattr__(rows.rows[0], "record", substitute)

        def option_lookalike(rows):
            options = rows.rows[0].options
            object.__setattr__(rows.rows[0], "options", (OptionLike(options[0], "Forged Card"), *options[1:]))

        def masked_return(rows):
            value = rows.rows[0].return_to_go
            object.__setattr__(rows.rows[0], "return_to_go", same_text(value + 100.0, repr(value)))

        substitutions = {"option ident": masked_ident, "record": masked_record, "option": option_lookalike,
                         "return-to-go": masked_return}
        for name, substitute in substitutions.items():
            with self.subTest(name):
                rows = load()
                before = repr(rows.rows[0])
                substitute(rows)
                self.assertEqual(repr(rows.rows[0]), before)  # the text is unchanged
                with self.assertRaisesRegex(RunPolicyError, "not plain data|not RunStateRecord|not Option"):
                    update(rows)

    def _issued_qualification_rows(self):
        """A loader for one admitted qualification batch, and an update that fails the test if torch is reached."""
        seq = self.admit_batch(self.chunk_jobs(8, 4, scope="qualification", lane="native-qual"),
                               scope="qualification")["seq"]

        def load():
            return run_policy_pg.load_admitted_batch(
                seq, round=9, parent_sha256=registry_tests.PSHA, search_identity=None,
                expected_epoch=registry_tests.NEW, combat_checkpoint_sha256=registry_tests.S1CK,
                scope="qualification", hold_override="qualification")

        def update(rows):
            with patch("builtins.__import__", side_effect=registry_tests._refuse_torch):
                run_policy_pg.pg_update(object(), object(), rows, run_policy_pg.PgConfig(),
                                        hold_override="qualification")

        return load, update

    def test_pg_update_digest_compares_primitive_types_by_identity(self):
        """Fix round 4: a primitive subclass whose metaclass makes it compare equal to the built-in type (so
        ``kind in (str, int, float, bool)`` admits it) and whose canonical JSON is the original's is refused before
        torch, wherever it is substituted: a record field (where it changes the scalar feature ``encode`` reads), an
        option field and a header field."""
        from spire_learn.neural.rollout_batch import canonical_json
        from spire_learn.neural.run_policy_features import _scalars

        load, update = self._issued_qualification_rows()

        def lying(base, **methods):
            """A ``base`` subclass whose type compares equal to ``base``."""
            class Meta(type):
                def __eq__(cls, other):
                    return other is base or cls is other

                __hash__ = type.__hash__

            return Meta(f"Lying{base.__name__}", (base,), methods)

        LyingInt = lying(int, __truediv__=lambda self, other: 1.0)
        LyingStr = lying(str)
        for kind in (LyingInt, LyingStr):
            self.assertIn(kind, run_policy_pg._DIGEST_PRIMITIVES)  # membership calls the metaclass's __eq__

        def substitute(owner, name, kind):
            value = getattr(owner, name)
            object.__setattr__(owner, name, kind(value))
            self.assertEqual(canonical_json(getattr(owner, name)), canonical_json(value))  # the same bytes

        def record_hp(rows):
            record = rows.rows[0].record
            before = _scalars(record)
            substitute(record, "hp", LyingInt)
            self.assertNotEqual(_scalars(record), before)  # encode reads another hp fraction

        cases = {"record hp": record_hp,
                 "option ident": lambda rows: substitute(rows.rows[0].options[0], "ident", LyingStr),
                 "header total_runs": lambda rows: substitute(rows, "total_runs", LyingInt)}
        for name, case in cases.items():
            with self.subTest(name):
                rows = load()
                case(rows)
                with self.assertRaisesRegex(RunPolicyError, "not plain data"):
                    update(rows)

    def test_pg_update_refuses_issued_rows_of_another_class(self):
        """Fix round 4: issued rows are found by identity, so reassigning the object's ``__class__`` to a
        ``RolloutRows`` subclass keeps the issue record. A property on that subclass could serve the issued rows to
        the digest and other rows to training; the update refuses any type but exactly ``RolloutRows`` before
        torch, and before the property is read."""
        load, update = self._issued_qualification_rows()
        rows = load()
        forged = (dataclasses.replace(rows.rows[0], return_to_go=rows.rows[0].return_to_go + 100.0),
                  *rows.rows[1:])
        reads = []

        class Shifting(RolloutRows):
            @property
            def rows(self):
                reads.append(None)
                return self.__dict__["rows"] if len(reads) == 1 else forged

        object.__setattr__(rows, "__class__", Shifting)
        self.assertIsNotNone(run_policy_pg._issued_batch(rows))  # still the issued object
        with self.assertRaisesRegex(RunPolicyError, "not RolloutRows"):
            update(rows)
        self.assertEqual(reads, [])

    def test_issued_field_check_runs_no_substitute_code(self):
        """Fix round 4: the issued-field check compares each field's type by identity before its value, so a
        substituted field is refused without its comparison methods being called."""
        load, update = self._issued_qualification_rows()
        calls = []

        class Watched(str):
            def __eq__(self, other):
                calls.append("eq")
                return str.__eq__(self, other)

            def __ne__(self, other):
                calls.append("ne")
                return str.__ne__(self, other)

            __hash__ = str.__hash__

        rows = load()
        object.__setattr__(rows, "scope", Watched(rows.scope))
        with self.assertRaisesRegex(RunPolicyError, "changed after issue: scope"):
            update(rows)
        self.assertEqual(calls, [])

    def test_loader_compares_search_provenance_with_summary(self):
        """Fix round 1 (I3): the loader compares each chunk summary's search provenance (the bytes it already
        reads) with the entry's identity, so an entry claiming a search identity its chunks lack is refused."""
        seq = self.admit_batch(self.chunk_jobs(8, 4))["seq"]
        self.rewrite_entry(seq, lambda entry: entry.update(search_identity=registry_tests.IDENTITY))
        with self.assertRaisesRegex(RunPolicyError, "search provenance None is not batch"):
            self.load(seq, identity=registry_tests.IDENTITY)


# --- the floors+wins-v1 return and the win counters (RUN-SEARCH M1 Task 8, spec §3) ----------------------------------

WINS = "floors+wins-v1"


def jsonl(rows) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


def story_chunk(stories, *, edit=None, fights=True, strip=False) -> RolloutChunk:
    """A chunk of runs ``r0``.. each played as ``registry_tests.won_run`` (round 1, parent ``PARENT``); ``edit(runs,
    fights, rows)`` changes the rows before they are written, ``strip`` drops every counter field and ``fights=False``
    passes no fight rows."""
    runs, fight_rows, rows = [], [], []
    for index, story in enumerate(stories):
        run, run_fights, run_rows = registry_tests.won_run(f"r{index}", index, story, round_index=1, parent=PARENT)
        runs.append(run)
        fight_rows.extend(run_fights)
        rows.extend(run_rows)
    if edit is not None:
        edit(runs, fight_rows, rows)
    if strip:
        for row in (*runs, *rows):
            for field in ("elites_won", "bosses_won", "bonus_fights", "elites_won_before", "bosses_won_before"):
                row.pop(field, None)
    runs_raw, rows_raw = chunk_bytes(runs, rows)
    return RolloutChunk("chunk", runs_raw, rows_raw, len(runs), jsonl(fight_rows) if fights else None)


def parse_story(stories, *, reward=WINS, **options):
    chunk = story_chunk(stories, **options)
    return parse_rollout_chunks([chunk], scheduled=chunk.expected_runs, round=1, parent_sha256=PARENT, reward=reward)


def targets(parsed):
    return [row.return_to_go for row in parsed.rows]


def befores(parsed):
    return [(row.elites_won_before, row.bosses_won_before) for row in parsed.rows]


class WinsReturnTests(unittest.TestCase):
    """``G_t = (episode_return - return_before) + e (elites_won - elites_won_before) + b (bosses_won -
    bosses_won_before)``, ``(e, b) = REWARD_VARIANTS[reward]``; the counters are reconciled by the one shared check."""

    def test_reward_variants(self):
        self.assertEqual(dict(run_policy_pg.REWARD_VARIANTS), {"floors": (0.0, 0.0), "floors+wins-v1": (2.0, 10.0)})
        self.assertEqual(run_policy_pg.PgConfig().reward, "floors")
        self.assertEqual(run_policy_pg.parse_pg_config(b'reward = "floors+wins-v1"\n').reward, WINS)
        for bad in ("wins", "Floors", 1, None):
            with self.subTest(reward=bad), self.assertRaisesRegex(RunPolicyError, "reward"):
                run_policy_pg.PgConfig(reward=bad)
        with self.assertRaisesRegex(RunPolicyError, "reward"):
            parse_story([registry_tests.WINS_STORY], reward="wins")

    def test_wins_v1_return(self):
        parsed = parse_story([registry_tests.WINS_STORY])
        # episode_return 20, return_before [0, 10]; elites 2 with before [0, 1], bosses 1 with before [0, 1].
        self.assertEqual([row.decision for row in parsed.rows], [0, 3])
        self.assertEqual(befores(parsed), [(0, 0), (1, 1)])
        self.assertEqual(targets(parsed), [34.0, 12.0])

    def test_floors_targets_unchanged(self):
        """Under ``floors`` the counters are not read: the targets are the plain return-to-go, the same whether the
        rows carry counters (even broken ones, with no fight rows) or not."""
        floors = parse_story([registry_tests.WINS_STORY], reward="floors", fights=False)
        stripped = parse_story([registry_tests.WINS_STORY], reward="floors", fights=False, strip=True)

        def broken(runs, fights, rows):
            runs[0]["bosses_won"] = 9
            rows[0]["elites_won_before"] = "x"
            fights.clear()

        unread = parse_story([registry_tests.WINS_STORY], reward="floors", fights=False, edit=broken)
        self.assertEqual(targets(floors), [20.0, 10.0])
        for other in (stripped, unread):
            self.assertEqual(targets(other), targets(floors))
        self.assertEqual(floors.rows, stripped.rows)
        self.assertEqual(befores(floors), [(None, None), (None, None)])
        # The default reward is floors, and the historical parse (no fight rows at all) gives the same targets.
        default = story_chunk([registry_tests.WINS_STORY], fights=False)
        self.assertEqual(targets(parse_rollout_chunks([default], scheduled=1, round=1, parent_sha256=PARENT)),
                         targets(floors))

    def test_adjacent_act3_bosses_jump_two(self):
        parsed = parse_story([registry_tests.ACT3_STORY])
        self.assertEqual(befores(parsed), [(0, 0), (0, 2)])
        self.assertEqual(targets(parsed), [20.0 + 2 * 10.0, 15.0])

    def test_counters_required_under_wins(self):
        for label, options, pattern in (("no fight rows", dict(fights=False), "fights.jsonl"),
                                        ("no counters", dict(strip=True), "bonus_fights|elites_won")):
            with self.subTest(label), self.assertRaisesRegex(RunPolicyError, pattern):
                parse_story([registry_tests.WINS_STORY], **options)

    def test_counter_jump_without_settled_win_refused(self):
        def jump(runs, fights, rows):
            rows[0]["bosses_won_before"] = 1  # decision 0: no boss has settled

        with self.assertRaisesRegex(RunPolicyError, "jump without a settled win"):
            parse_story([registry_tests.WINS_STORY], edit=jump)

        def early(runs, fights, rows):
            runs[0]["bonus_fights"][1]["settled_before"] = 4  # the boss settles after the row at decision 3

        with self.assertRaisesRegex(RunPolicyError, "jump without a settled win"):
            parse_story([registry_tests.WINS_STORY], edit=early)

    def test_counter_decrease_refused(self):
        story = (("elite", "victory"), ("decision", 0.0), ("decision", 1.0))

        def decrease(runs, fights, rows):
            rows[1]["elites_won_before"] = 0

        self.assertEqual(befores(parse_story([story])), [(1, 0), (1, 0)])
        with self.assertRaisesRegex(RunPolicyError, "decrease"):
            parse_story([story], edit=decrease)

    def test_bonus_fights_mismatch_with_fights_refused(self):
        def outcome(runs, fights, rows):
            fights[0]["outcome"] = "escaped"  # the first elite was not won

        def kind(runs, fights, rows):
            fights[1]["kind"] = "elite"  # the boss node is recorded as an elite

        def extra(runs, fights, rows):
            fights.append({"run": 0, "run_id": "r0", "case_id": "r0/fight-003", "kind": "boss",
                           "outcome": "victory"})

        def total(runs, fights, rows):
            runs[0]["elites_won"] = 3

        def foreign(runs, fights, rows):
            fights[0]["run_id"] = "r9"

        for label, edit, pattern in (("escaped", outcome, "not its fight rows' elite and boss victories"),
                                     ("kind", kind, "not its fight rows' elite and boss victories"),
                                     ("unlisted win", extra, "not its fight rows' elite and boss victories"),
                                     ("total", total, "elites_won is 3"),
                                     ("foreign fight", foreign, "not a run of this chunk")):
            with self.subTest(label), self.assertRaisesRegex(RunPolicyError, pattern):
                parse_story([registry_tests.WINS_STORY], edit=edit)

    def test_missing_owned_row_refused(self):
        def drop(runs, fights, rows):
            del rows[1]  # the run's heuristic_rules still count it

        with self.assertRaisesRegex(RunPolicyError, "owned row is missing"):
            parse_story([registry_tests.WINS_STORY], edit=drop)
        # Under floors the counters (and this reconciliation) are not read.
        self.assertEqual(targets(parse_story([registry_tests.WINS_STORY], reward="floors", edit=drop)), [20.0])

    def test_censored_run_counters_checked_and_masked(self):
        """A censored run's rows are masked whatever the reward, but its counters are still reconciled."""
        stories = [registry_tests.WINS_STORY] * 100

        def censor(runs, fights, rows):
            runs[0].update(censored=True, censor_reason="turn_cap")

        parsed = parse_story(stories, edit=censor)
        self.assertEqual((parsed.censored_runs, parsed.censored_rows, len(parsed.rows)), (1, 2, 198))

        def censor_and_jump(runs, fights, rows):
            censor(runs, fights, rows)
            rows[0]["elites_won_before"] = 1

        with self.assertRaisesRegex(RunPolicyError, "jump without a settled win"):
            parse_story(stories, edit=censor_and_jump)


class VariantLineageTests(unittest.TestCase):
    """The variant is recorded in provenance; a parent's recorded variant must equal the config's, except for the
    base roles (``PSHA``, an admitted ``boss-init``), which carry none."""

    PSHA = run_policy_pg.PG_REFERENCES[PINNED_CONTRACT.rules_epoch]
    CHILD, BOSS_INIT = "c1" * 32, "b0" * 32

    def lineage(self, reward, *, parent_sha=None, recorded=None, epoch=PINNED_CONTRACT.rules_epoch):
        summary = {"parents": {"parent_summary_sha256": self.PSHA, "reference_summary_sha256": self.PSHA},
                   "provenance": {"round": 9, **({"reward": recorded} if recorded is not None else {})}}
        return run_policy_pg.check_lineage(
            epoch=epoch, round=10, parent_summary=summary, parent_sha=parent_sha or self.CHILD, parent_round=9,
            ref_sha=self.PSHA, ref_round=8, base_roles=frozenset({self.PSHA, self.BOSS_INIT}), reward=reward)

    def test_variant_lineage(self):
        # A1 on an A2 parent, and A2 on an A1 parent: refused.
        with self.assertRaisesRegex(RunPolicyError, "trained under reward 'floors\\+wins-v1', not 'floors'"):
            self.lineage("floors", recorded=WINS)
        with self.assertRaisesRegex(RunPolicyError, "trained under reward 'floors', not 'floors\\+wins-v1'"):
            self.lineage(WINS, recorded="floors")
        # The same variant: accepted.
        self.lineage("floors", recorded="floors")
        self.lineage(WINS, recorded=WINS)
        # A non-base parent that records no variant: refused.
        with self.assertRaisesRegex(RunPolicyError, "records no reward variant"):
            self.lineage(WINS)
        # The base roles carry none: accepted under either variant.
        for parent in (self.PSHA, self.BOSS_INIT):
            for reward in ("floors", WINS):
                with self.subTest(parent=parent, reward=reward):
                    self.lineage(reward, parent_sha=parent)
        # An unknown variant is refused; the legacy route trains floors only.
        with self.assertRaisesRegex(RunPolicyError, "reward"):
            self.lineage("wins", recorded="wins")
        legacy = dict(epoch=EPOCH, round=1, parent_summary={}, parent_sha="a" * 64, parent_round=0,
                      ref_sha="a" * 64, ref_round=0, base_roles=frozenset())
        run_policy_pg.check_lineage(**legacy, reward="floors")
        with self.assertRaisesRegex(RunPolicyError, "floors"):
            run_policy_pg.check_lineage(**legacy, reward=WINS)

    def test_pg_update_refuses_rows_of_another_variant(self):
        """Hand-built (legacy) rows carry their loader's variant; an update under another variant is refused before
        torch is imported."""
        def update(rows, config):
            with patch("builtins.__import__", side_effect=registry_tests._refuse_torch):
                run_policy_pg.pg_update(object(), object(), rows, config)

        rows = RolloutRows((), 1, 0, 0, 0, "0" * 64, (), COMBAT, EPOCH, (), {})
        self.assertEqual(rows.reward, "floors")
        with self.assertRaisesRegex(RunPolicyError, "reward"):
            update(rows, run_policy_pg.PgConfig(reward=WINS))
        with self.assertRaisesRegex(RunPolicyError, "PgConfig"):
            update(rows, object())
        with self.assertRaises(registry_tests.TorchReached):
            update(rows, run_policy_pg.PgConfig())


class WinsBatchLoaderTests(registry_tests._Batches):
    """``load_admitted_batch(..., reward=)``: under ``floors+wins-v1`` it also reads each chunk's admitted
    ``fights.jsonl`` once and reconciles the counters; under ``floors`` it reads what it always read."""

    def test_admitted_batch_wins_return(self):
        jobs = self.chunk_jobs(8, 4, stories=registry_tests.WINS_STORY, lane="wins")
        seq = self.admit_batch(jobs)["seq"]
        with registry_tests.counting_opens() as opened:
            wins = self.load(seq, reward=WINS)
        self.assertEqual(sorted(name for name in opened if name in AdmittedBatchLoaderTests.CHUNK_FILES),
                         sorted(["summary.json", "runs.jsonl", "fights.jsonl", "policy_decisions.jsonl"] * 2))
        self.assertEqual(wins.reward, WINS)
        self.assertEqual(targets(wins), [34.0, 12.0] * 8)
        with registry_tests.counting_opens() as opened:
            floors = self.load(seq)
        self.assertNotIn("fights.jsonl", opened)
        self.assertEqual((floors.reward, targets(floors)), ("floors", [20.0, 10.0] * 8))
        self.assertEqual(floors.dataset_sha256, wins.dataset_sha256)
        # The issued rows train only under their own variant; the reward is part of the verified payload.
        def update(rows, config):
            with patch("builtins.__import__", side_effect=registry_tests._refuse_torch), lift_training_holds("pg"):
                run_policy_pg.pg_update(object(), object(), rows, config)

        with self.assertRaisesRegex(RunPolicyError, "reward"):
            update(floors, run_policy_pg.PgConfig(reward=WINS))
        with self.assertRaisesRegex(RunPolicyError, "reward"):
            update(wins, run_policy_pg.PgConfig())
        with self.assertRaises(registry_tests.TorchReached):
            update(wins, run_policy_pg.PgConfig(reward=WINS))
        object.__setattr__(wins, "reward", "floors")
        with self.assertRaisesRegex(RunPolicyError, "changed after issue: reward"):
            update(wins, run_policy_pg.PgConfig())
        bumped = self.load(seq, reward=WINS)
        rows = list(bumped.rows)
        rows[0] = dataclasses.replace(rows[0], elites_won_before=0, bosses_won_before=1)
        object.__setattr__(bumped, "rows", tuple(rows))
        with self.assertRaisesRegex(RunPolicyError, "training payload is not the one the loader verified"):
            update(bumped, run_policy_pg.PgConfig(reward=WINS))

    def test_admitted_batch_without_counters_refused_under_wins(self):
        """A pre-Task-8 batch (no counters; only a legacy entry can be one) loads under floors only."""
        seq = self.legacy_batch()
        self.assertEqual(targets(self.load(seq)), [4.0] * 4)
        with self.assertRaisesRegex(RunPolicyError, "bonus_fights|elites_won"):
            self.load(seq, reward=WINS)
        with registry_tests.counting_opens() as opened, self.assertRaisesRegex(RunPolicyError, "reward"):
            self.load(seq, reward="wins")
        self.assertEqual([name for name in opened if name in AdmittedBatchLoaderTests.CHUNK_FILES], [])
