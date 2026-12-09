"""The PG entry: its two routes (N1), the gym-1.2.9 lineage and the combat-checkpoint pin, checked before any Torch work.

In a registry epoch (gym-1.2.9) an update reads only an admitted batch (``--batch-seq``) and refuses ``--rollouts``; in
any other epoch (gym-1.2.4) it keeps ``--rollouts``, the chunk-list loader and the round-0 lineage, and refuses
``--batch-seq``. Torch is never reached here: the model loads and the update are patched where a test goes past them.
"""

import contextlib
import dataclasses
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.neural import full_run_entry as full
from scripts.neural import run_policy_pg_entry as entry
from spire_learn.neural import epoch_import as ei
from spire_learn.neural.gym_contracts import GYM_V1_2_8_CONTRACT, LEGACY_RUN_POLICY_EPOCH, PINNED_CONTRACT
from spire_learn.neural.run_policy import ARCHITECTURE_V4, SUMMARY_SCHEMA_V4, RunPolicyError, sha256_file
from spire_learn.neural.run_policy_pg import PG_REFERENCES, PgReport, check_lineage, pg_base_roles
from tests.support import impose_training_holds, lift_training_holds
from tests.unit import test_native_registry as registry_tests
from tests.unit.test_run_policy_pg_rows import COMBAT, EPOCH, decision, write_chunk

NEW = PINNED_CONTRACT.rules_epoch
PSHA = PG_REFERENCES[NEW]
CHILD = "c1" * 32
BOSS_INIT = "b0" * 32


def _fail(name):
    def fail(*args, **kwargs):
        raise AssertionError(f"{name} was called")
    return fail


def legacy_policy(directory: Path, *, round_index: int = 0, epoch: str = EPOCH) -> str:
    directory.mkdir(parents=True)
    summary = {"architecture": ARCHITECTURE_V4, "provenance": {"round": round_index}, "rules_epoch": epoch}
    (directory / "summary.json").write_text(json.dumps(summary))
    return sha256_file(directory / "summary.json")


class PgEntryCombatPinTests(unittest.TestCase):
    def test_pg_entry_requires_combat_pin(self):
        # The legacy route (gym-1.2.4): --rollouts reaches the chunk loader's combat pin.
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(entry, "PINNED_CONTRACT", GYM_V1_2_8_CONTRACT):
            root = Path(directory).resolve()
            parent = root / "parent"
            parent_sha = legacy_policy(parent)
            chunks = [write_chunk(root / f"chunk-{i}", [decision(f"c{i}-r0", policy_summary_sha256=parent_sha)],
                                  run_prefix=f"c{i}-r", parent=parent_sha, checkpoint=sha)
                      for i, sha in enumerate((COMBAT, "c" * 64))]
            config = root / "pg.toml"
            config.write_text("threads = 1\n")
            output = root / "output"
            base = ["--parent", str(parent), "--reference", str(parent), "--config", str(config),
                    "--round", "1", "--output", str(output)]

            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exit:
                entry.main([*base, "--rollouts", str(chunks[0])])
            self.assertEqual(exit.exception.code, 2)
            self.assertIn("--combat-checkpoint", stderr.getvalue())

            for label, rollouts, pin in (("mismatch", chunks[:1], "c" * 64), ("mixed", chunks, COMBAT)):
                with self.subTest(label), contextlib.redirect_stderr(io.StringIO()) as stderr:
                    code = entry.main([*base, "--rollouts", *map(str, rollouts), "--combat-checkpoint", pin])
                    self.assertEqual(code, 1)
                    self.assertIn("RunPolicyError", stderr.getvalue())
                    self.assertIn("combat checkpoint", stderr.getvalue())
            self.assertFalse(output.exists())


class LineageTests(unittest.TestCase):
    """``check_lineage``: spec §1 "PG reference" in gym-1.2.9, the round-0 rule unchanged elsewhere."""

    def lineage(self, **changes):
        values = dict(epoch=NEW, round=9, parent_summary={"provenance": {"round": 8}}, parent_sha=PSHA,
                      parent_round=8, ref_sha=PSHA, ref_round=8, base_roles=frozenset({PSHA}))
        values.update(changes)
        return check_lineage(**values)

    def test_pg_lineage_gym_129(self):
        self.assertEqual(PSHA, ei.PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"])
        self.assertEqual(dict(PG_REFERENCES), {NEW: PSHA})
        # The child records its reward variant (Task 8: a later parent's lineage requires it; floors is the default).
        child = {"parents": {"parent_summary_sha256": PSHA, "reference_summary_sha256": PSHA},
                 "provenance": {"round": 9, "reward": "floors"}}
        # Accepted: the reference PSHA (recorded round 8, not 0) as the first parent at round 9, and an admitted
        # child of it (recording PSHA as its reference) as the parent at round 10.
        self.lineage()
        self.lineage(round=10, parent_summary=child, parent_sha=CHILD, parent_round=9)
        self.lineage(round=62)
        refusals = {
            "another reference": (dict(ref_sha=CHILD), "reference must be"),
            "another reference, round 0": (dict(ref_sha=CHILD, ref_round=0), "reference must be"),
            "another recorded reference": (dict(round=10, parent_sha=CHILD, parent_round=9, parent_summary={
                **child, "parents": {**child["parents"], "reference_summary_sha256": "d" * 64}}),
                "records reference"),
            "child without a reference": (dict(round=10, parent_sha=CHILD, parent_round=9,
                                               parent_summary={"provenance": {"round": 9}}), "records reference"),
            "parent round equal": (dict(round=8), "earlier round"),
            "parent round later": (dict(round=10, parent_sha=CHILD, parent_round=10, parent_summary=child),
                                   "earlier round"),
        }
        for name, (changes, pattern) in refusals.items():
            with self.subTest(name), self.assertRaisesRegex(RunPolicyError, pattern):
                self.lineage(**changes)

    def test_pg_lineage_boss_init_parent(self):
        # A base role (the admitted boss-init) is a first parent whatever it records; the same summary outside the
        # base roles is a later parent and must record the reference.
        bare = {"provenance": {"round": 8}}
        roles = frozenset({PSHA, BOSS_INIT})
        self.lineage(parent_sha=BOSS_INIT, parent_summary=bare, base_roles=roles)
        recorded = {"parents": {"parent_summary_sha256": PSHA, "reference_summary_sha256": PSHA}, **bare}
        self.lineage(parent_sha=BOSS_INIT, parent_summary=recorded, base_roles=roles)
        with self.assertRaisesRegex(RunPolicyError, "records reference"):
            self.lineage(parent_sha=BOSS_INIT, parent_summary=bare)
        with self.assertRaisesRegex(RunPolicyError, "earlier round"):
            self.lineage(parent_sha=BOSS_INIT, parent_summary=bare, base_roles=roles, round=8)
        with self.assertRaisesRegex(RunPolicyError, "base roles"):
            self.lineage(base_roles=frozenset({BOSS_INIT}))
        # pg_base_roles: PSHA and the production boss-init entries of the registry, never a smoke one.
        entries = ({"kind": "boss-init", "scope": "production", "digests": {"summary.json": BOSS_INIT}},
                   {"kind": "boss-init", "scope": "smoke", "digests": {"summary.json": "e" * 64}},
                   {"kind": "run-policy", "scope": "production", "digests": {"summary.json": CHILD}},
                   {"kind": "batch", "scope": "production"})
        self.assertEqual(pg_base_roles(NEW, entries), frozenset({PSHA, BOSS_INIT}))
        with self.assertRaisesRegex(RunPolicyError, "no PG reference"):
            pg_base_roles(LEGACY_RUN_POLICY_EPOCH, entries)

    def test_pg_lineage_gym_124_unchanged(self):
        old = LEGACY_RUN_POLICY_EPOCH
        self.assertNotIn(old, PG_REFERENCES)
        ref = "a" * 64
        root_round = dict(epoch=old, round=1, parent_summary={}, parent_sha=ref, parent_round=0, ref_sha=ref,
                          ref_round=0, base_roles=frozenset())
        self.lineage(**root_round)
        later = {"parents": {"reference_summary_sha256": ref}}
        self.lineage(**{**root_round, "round": 3, "parent_summary": later, "parent_sha": CHILD, "parent_round": 2})
        refusals = {
            "reference not round 0": ({"ref_round": 8}, "round-0 reference"),
            "parent not earlier": ({"round": 0}, "earlier round"),
            "round-0 parent is not the reference": ({"parent_sha": CHILD}, "same policy"),
            "later parent records another reference": (
                {"round": 3, "parent_sha": CHILD, "parent_round": 2,
                 "parent_summary": {"parents": {"reference_summary_sha256": CHILD}}}, "round-0 reference"),
            "PSHA is no reference in gym-1.2.4": ({"ref_sha": PSHA, "parent_sha": PSHA, "ref_round": 8,
                                                   "parent_round": 8, "round": 9}, "round-0 reference"),
        }
        for name, (changes, pattern) in refusals.items():
            with self.subTest(name), self.assertRaisesRegex(RunPolicyError, pattern):
                self.lineage(**{**root_round, **changes})


class EntryRouteTests(unittest.TestCase):
    """N1: the registry route needs --batch-seq and refuses --rollouts; the legacy route is the reverse."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.config = self.root / "pg.toml"
        self.config.write_text("threads = 1\n")

    def run_main(self, argv, **kwargs) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            try:
                code = entry.main(argv, **kwargs)
            except SystemExit as exit:
                code = exit.code
        return code, err.getvalue()

    def base(self, *extra):
        return ["--parent", str(self.root / "parent"), "--reference", str(self.root / "parent"), "--config",
                str(self.config), "--round", "9", "--combat-checkpoint", COMBAT, "--output",
                str(self.root / "output"), *extra]

    def test_entry_registry_epoch_requires_batch_seq_and_refuses_rollouts(self):
        self.assertIn(entry.PINNED_CONTRACT.rules_epoch, ei.REGISTRY_EPOCHS)
        cases = {
            "rollouts": (self.base("--rollouts", "/chunk", "--search-identity", "none"), "--rollouts"),
            "rollouts beside a batch": (self.base("--rollouts", "/chunk", "--batch-seq", "1", "--search-identity",
                                                  "none"), "--rollouts"),
            "no batch": (self.base("--search-identity", "none"), "--batch-seq"),
            "no search identity": (self.base("--batch-seq", "1"), "--search-identity"),
            "batch seq 0": (self.base("--batch-seq", "0", "--search-identity", "none"), "--batch-seq"),
            "hold lift off a qualification batch": (self.base("--batch-seq", "1", "--search-identity", "none"),
                                                    "qualification"),
        }
        for name, (argv, pattern) in cases.items():
            kwargs = {"hold_override": "qualification"} if name.startswith("hold lift") else {}
            with self.subTest(name), \
                    patch.object(entry, "load_admitted_batch", side_effect=_fail("load_admitted_batch")), \
                    patch.object(entry, "load_rollout_rows", side_effect=_fail("load_rollout_rows")), \
                    patch.object(entry, "read_verified_run_policy", side_effect=_fail("read_verified_run_policy")):
                code, errors = self.run_main(argv, **kwargs)
                self.assertEqual(code, 2, errors)
                self.assertIn(pattern, errors)
                self.assertNotIn("was called", errors)
        with self.assertRaisesRegex(ValueError, "hold_override"):
            entry.main(self.base("--batch-seq", "1", "--search-identity", "none"), hold_override="production")
        self.assertFalse((self.root / "output").exists())

    def test_entry_gym_124_keeps_rollouts(self):
        parent = self.root / "parent"
        parent_sha = legacy_policy(parent)
        chunk = write_chunk(self.root / "chunk", [decision(policy_summary_sha256=parent_sha)], parent=parent_sha)
        seen = {}

        def update(actor, reference, rows, config, **kwargs):
            seen.update(rows=rows, kwargs=kwargs)
            raise RuntimeError("stop after pg_update")

        with patch.object(entry, "PINNED_CONTRACT", GYM_V1_2_8_CONTRACT):
            for extra, pattern in ((("--batch-seq", "1"), "--batch-seq"),
                                   (("--search-identity", "none"), "--search-identity"),
                                   (("--batch-scope", "smoke"), "--batch-scope"), ((), "--rollouts")):
                with self.subTest(extra=extra):
                    rollouts = () if not extra else ("--rollouts", str(chunk))
                    code, errors = self.run_main(self.base(*rollouts, *extra))
                    self.assertEqual(code, 2, errors)
                    self.assertIn(pattern, errors)
            with patch.object(entry, "_load_run_policy", side_effect=lambda *a, **k: object()), \
                    patch.object(entry, "pg_update", side_effect=update):
                code, errors = self.run_main(["--parent", str(parent), "--reference", str(parent), "--rollouts",
                                              str(chunk), "--config", str(self.config), "--round", "1",
                                              "--combat-checkpoint", COMBAT, "--output", str(self.root / "out")])
        self.assertEqual(code, 1)
        self.assertIn("stop after pg_update", errors)
        rows = seen["rows"]
        self.assertEqual((rows.rules_epoch, rows.batch_seq, rows.search_identity, rows.scope, len(rows)),
                         (LEGACY_RUN_POLICY_EPOCH, None, None, None, 1))
        self.assertEqual(seen["kwargs"], {"hold_override": None})


class RegistryRouteTests(registry_tests._Batches):
    """The registry route on host fixtures: a receipted stand-in for the pinned import, admitted batches, and the
    model loads, update and save patched (no torch)."""

    def setUp(self):
        super().setUp()
        self.dest, self.psha = self.pinned_import()
        self.config = self.root / "configs/neural/run-decisions/smoke.toml"
        self.config.write_bytes(b"threads = 1\nrollout_runs = 8\n")

    def argv(self, seq: int, *extra, round_index: int = 62, output: Path | None = None) -> list[str]:
        output = output or self.root / "artifacts/development/neural-combat/run-decisions/smoke/policy"
        return ["--parent", str(self.dest), "--reference", str(self.dest), "--batch-seq", str(seq),
                "--search-identity", "none", "--config", str(self.config), "--round", str(round_index),
                "--combat-checkpoint", registry_tests.S1CK, "--output", str(output), *extra]

    def run_patched(self, argv, **kwargs) -> tuple[int, str, dict]:
        seen = {}

        def update(actor, reference, rows, config, **options):
            seen.update(rows=rows, config=config, options=options, models=(actor, reference))
            return PgReport(config.seed_base + rows.round, len(rows), ())

        def save(model, vocab, settings, output, **options):
            """The saver's shape (fake bytes): what the entry asks it to record is what admission reads."""
            seen["save"] = options
            output.mkdir(parents=True)
            files = {"config.toml": b"seed = 1\n", "vocab.json": b"{}", "checkpoint-best.pt": b"weights"}
            for name, data in files.items():
                (output / name).write_bytes(data)
            summary = {"schema": SUMMARY_SCHEMA_V4, "architecture": ARCHITECTURE_V4, "status": "complete",
                       "chosen": {"checkpoint": "checkpoint-best.pt"}, "rules_epoch": options["rules_epoch"],
                       "hashes": {f"{Path(name).stem.split('-')[0]}_sha256": hashlib.sha256(data).hexdigest()
                                  for name, data in files.items()},
                       "provenance": options["provenance"], "parents": options["parents"],
                       **({"native": options["native"]} if "native" in options else {})}
            (output / "summary.json").write_text(json.dumps(summary))
            return {"status": "complete"}

        class Model:
            def __init__(self):
                self.model, self.vocab = object(), object()

        err = io.StringIO()
        with patch.object(entry, "_load_run_policy_bytes", side_effect=lambda files, summary=None: Model()), \
                patch.object(entry, "pg_update", side_effect=update), \
                patch.object(entry, "save_run_policy_v4", side_effect=save), \
                patch.object(entry, "_learner_state", return_value={"revision": "test"}), \
                contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            try:
                code = entry.main(argv, **kwargs)
            except SystemExit as exit:
                code = exit.code
        return code, err.getvalue(), seen

    def test_smoke_update_positive(self):
        """A smoke-scope batch, update and admission succeed, and the smoke play loads the policy with
        ``--policy-scope smoke``."""
        jobs = self.chunk_jobs(8, 4, scope="smoke", lane="smoke-a", parent=self.psha, round_index=62)
        seq = self.admit_batch(jobs, scope="smoke", parent=self.psha, round_index=62)["seq"]
        with lift_training_holds("pg"):
            code, errors, seen = self.run_patched(self.argv(seq, "--batch-scope", "smoke"))
        self.assertEqual(code, 0, errors)
        rows = seen["rows"]
        self.assertEqual((rows.scope, rows.batch_seq, rows.search_identity, rows.total_runs, rows.rules_epoch),
                         ("smoke", seq, None, 8, NEW))
        self.assertIsNot(seen["models"][0], seen["models"][1])
        self.assertEqual(seen["options"], {"hold_override": None})
        saved = seen["save"]
        self.assertEqual(saved["parents"], {"parent_summary_sha256": self.psha,
                                            "reference_summary_sha256": self.psha})
        provenance = saved["provenance"]
        self.assertEqual((provenance["round"], provenance["batch_seq"], provenance["batch_scope"],
                          provenance["search_identity"], provenance["rollout_runs"]), (62, seq, "smoke", None, 8))
        self.assertEqual(provenance["input_config_sha256"], hashlib.sha256(self.config.read_bytes()).hexdigest())
        self.assertEqual([chunk["job"] for chunk in provenance["rollout_chunks"]], jobs)
        self.assertEqual(saved["native"]["batch_seq"], seq)
        self.assertEqual(saved["rules_epoch"], NEW)
        # Without the smoke scope the same batch is refused before any row is read.
        with lift_training_holds("pg"), registry_tests.counting_opens() as opened:
            code, errors, _ = self.run_patched(self.argv(seq, output=self.root / "unscoped"))
        self.assertEqual(code, 1)
        self.assertIn("scope smoke", errors)
        self.assertNotIn("runs.jsonl", opened)
        # The smoke update's output (a smoke PG job), admitted with scope smoke, loads in the smoke play only.
        jid, _, policy = self.pg_job(
            scope="smoke", batch_seq=seq, parent=self.psha, round_index=62, reference=self.psha,
            args=lambda args: [str(self.dest) if i and args[i - 1] == "--parent" else arg
                               for i, arg in enumerate(args)])
        sha = self.admit(jid, seq, scope="smoke")["digests"]["summary.json"]
        spec = full.parse_noncombat_player(f"stage2:{policy},sha={sha}")
        played = full._stage2_provenance(dataclasses.replace(spec, scope="smoke"), 0, 1, expected_epoch=NEW,
                                         scope="smoke")
        self.assertEqual(played["policy_summary_sha256"], sha)
        with self.refused("admitted with scope smoke"):
            full._stage2_provenance(spec, 0, 1, expected_epoch=NEW, scope="production")

    def test_entry_output_is_admissible(self):
        """What the registry route records (provenance.batch_seq and input_config_sha256 of the bytes it parsed,
        parents, rules epoch, native block) and how it is rendered (--expect, the bound flags) is what admit-policy
        requires: the update's output, run as a supervised job, is admitted and then loads."""
        jobs = self.chunk_jobs(8, 4, parent=self.psha)
        seq = self.admit_batch(jobs, parent=self.psha)["seq"]
        args = ["--parent", str(self.dest), "--reference", str(self.dest), "--batch-seq", str(seq),
                "--search-identity", "none", "--config", str(self.config), "--round", "9",
                "--combat-checkpoint", registry_tests.S1CK, "--output", "{job_dir}/policy"]
        config_sha = hashlib.sha256(self.config.read_bytes()).hexdigest()

        def update(output: Path) -> None:
            from scripts.neural import cpu_budget

            with lift_training_holds("pg"):
                code, errors, _ = self.run_patched(cpu_budget._substitute(args, output.parent))
            self.assertEqual(code, 0, errors)

        jid, _ = self.job("pg-update", lane="pg-prod", entry_args=args, build=update,
                          expect={"parent_sha256": self.psha, "batch_seq": seq, "config_sha256": config_sha,
                                  "round": 9, "search_identity": "none"})
        policy = Path(registry_tests.nr.load_job(jid)[0]["entry_output"])
        with self.refused("not a pinned Ruling-1 import and not admitted"):
            self.read(policy)
        entry_ = self.admit(jid, seq, config_sha=config_sha)
        self.assertEqual((entry_["parent_sha256"], entry_["depth"], entry_["round"], entry_["inputs"]["batch_seq"]),
                         (self.psha, 1, 9, seq))
        self.assertEqual(self.read(policy).route, "admitted")
        # Its child: the admitted policy as the parent of the next round's update (lineage: it records PSHA).
        child_jobs = self.chunk_jobs(8, 4, parent=entry_["digests"]["summary.json"], round_index=10, lane="a1-r10")
        child_seq = self.admit_batch(child_jobs, parent=entry_["digests"]["summary.json"], round_index=10)["seq"]
        child_args = [str(policy) if i and args[i - 1] == "--parent" else arg for i, arg in enumerate(args)]
        child_args = [str(child_seq) if i and child_args[i - 1] == "--batch-seq" else arg
                      for i, arg in enumerate(child_args)]
        child_args = ["10" if i and child_args[i - 1] == "--round" else arg for i, arg in enumerate(child_args)]
        with lift_training_holds("pg"):
            code, errors, seen = self.run_patched([*child_args[:-1], str(self.root / "child-out")])
        self.assertEqual(code, 0, errors)
        self.assertEqual((seen["rows"].round, seen["save"]["parents"]["parent_summary_sha256"]),
                         (10, entry_["digests"]["summary.json"]))

    def test_entry_trains_and_records_the_reward_variant(self):
        """Task 8: a ``floors+wins-v1`` config loads its batch under that variant (the counters reconciled, the bonus
        in the targets), records ``provenance.reward``; the admitted output then parents only a same-variant update,
        refused under the other variant before any rollout stream is read."""
        jobs = self.chunk_jobs(8, 4, parent=self.psha, stories=registry_tests.WINS_STORY, lane="a2-r9")
        seq = self.admit_batch(jobs, parent=self.psha)["seq"]
        wins = self.root / "configs/neural/run-decisions/a2.toml"
        wins.write_bytes(b'threads = 1\nrollout_runs = 8\nreward = "floors+wins-v1"\n')
        config_sha = hashlib.sha256(wins.read_bytes()).hexdigest()
        args = ["--parent", str(self.dest), "--reference", str(self.dest), "--batch-seq", str(seq),
                "--search-identity", "none", "--config", str(wins), "--round", "9",
                "--combat-checkpoint", registry_tests.S1CK, "--output", "{job_dir}/policy"]
        seen = {}

        def update(output: Path) -> None:
            from scripts.neural import cpu_budget

            with lift_training_holds("pg"):
                code, errors, seen["run"] = self.run_patched(cpu_budget._substitute(args, output.parent))
            self.assertEqual(code, 0, errors)

        jid, _ = self.job("pg-update", lane="pg-a2", entry_args=args, build=update,
                          expect={"parent_sha256": self.psha, "batch_seq": seq, "config_sha256": config_sha,
                                  "round": 9, "search_identity": "none"})
        rows, provenance = seen["run"]["rows"], seen["run"]["save"]["provenance"]
        self.assertEqual((rows.reward, seen["run"]["config"].reward), ("floors+wins-v1", "floors+wins-v1"))
        self.assertEqual([row.return_to_go for row in rows], [34.0, 12.0] * 8)
        self.assertEqual((provenance["reward"], provenance["pg_config"]["reward"]), ("floors+wins-v1",) * 2)
        admitted = self.admit(jid, seq, config_sha=config_sha)
        self.assertEqual(admitted["reward"], "floors+wins-v1")
        # The next round from the admitted A2 policy: a floors (A1) config is refused by the lineage, before the
        # batch is read; the A2 config is accepted.
        parent = admitted["digests"]["summary.json"]
        policy = Path(registry_tests.nr.load_job(jid)[0]["entry_output"])
        child_jobs = self.chunk_jobs(8, 4, parent=parent, round_index=10, stories=registry_tests.WINS_STORY,
                                     lane="a2-r10")
        child_seq = self.admit_batch(child_jobs, parent=parent, round_index=10)["seq"]

        def child(config: Path, output: str) -> list[str]:
            values = {"--parent": str(policy), "--batch-seq": str(child_seq), "--round": "10", "--config": str(config),
                      "--output": str(self.root / output)}
            return [values.get(args[i - 1], arg) if i else arg for i, arg in enumerate(args)]

        with lift_training_holds("pg"), registry_tests.counting_opens() as opened:
            code, errors, refused = self.run_patched(child(self.config, "a1-child"))
        self.assertEqual(code, 1)
        self.assertIn("was trained under reward 'floors+wins-v1', not 'floors'", errors)
        self.assertNotIn("runs.jsonl", opened)
        self.assertNotIn("rows", refused)
        with lift_training_holds("pg"):
            code, errors, accepted = self.run_patched(child(wins, "a2-child"))
        self.assertEqual(code, 0, errors)
        self.assertEqual((accepted["rows"].round, accepted["rows"].reward), (10, "floors+wins-v1"))

    def test_entry_binds_batch_before_reading(self):
        """The production entry refuses a qualification batch (and a wrong round or checkpoint) before any rollout
        stream is read; the lineage is checked before the batch."""
        jobs = self.chunk_jobs(8, 4, scope="qualification", lane="native-qual", parent=self.psha, round_index=62)
        seq = self.admit_batch(jobs, scope="qualification", parent=self.psha, round_index=62)["seq"]
        cases = {
            "production scope": (self.argv(seq), "scope qualification"),
            "round": (self.argv(seq, "--batch-scope", "qualification", round_index=61), "round 62"),
            "checkpoint": ([*self.argv(seq, "--batch-scope", "qualification"), "--combat-checkpoint", "f" * 64],
                           "checkpoint"),
            "lineage": (self.argv(seq, "--batch-scope", "qualification", round_index=8), "earlier round"),
        }
        for name, (argv, pattern) in cases.items():
            with self.subTest(name), lift_training_holds("pg"), registry_tests.counting_opens() as opened:
                code, errors, seen = self.run_patched(argv)
                self.assertEqual(code, 1, errors)
                self.assertIn(pattern, errors)
                self.assertNotIn("runs.jsonl", opened)
                self.assertNotIn("rows", seen)
        # The qualification lift: accepted with the qualification batch, and passed on to the update.
        code, errors, seen = self.run_patched(self.argv(seq, "--batch-scope", "qualification"),
                                              hold_override="qualification")
        self.assertEqual(code, 0, errors)
        self.assertEqual((seen["rows"].scope, seen["options"]), ("qualification", {"hold_override": "qualification"}))
        # Without it the hold (in force: imposed again, since RUN-SEARCH lifted it in production) refuses first,
        # before any policy or row is read.
        with impose_training_holds("pg"), registry_tests.counting_opens() as opened:
            code, errors, _ = self.run_patched(self.argv(seq, "--batch-scope", "qualification"))
        self.assertEqual(code, 1)
        self.assertIn("PG updates are held in gym-1.2.9", errors)
        self.assertEqual([name for name in opened if name in ("summary.json", "runs.jsonl")], [])


if __name__ == "__main__":
    unittest.main()
