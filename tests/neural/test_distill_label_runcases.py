"""Labelling run-sourced recipes on the pinned Gym (``--distill-runcases`` route; runtime container only).

Records ``RUNS`` stage2-train runs of cycle 1's collection round (``COLLECT_ROUND(1)`` = 33: the repaired stage-2
policy, sampled, with S1 and ``S2_TRAIN_SEED``) through ``full_run_entry --record-replay``, and builds cycle 1's train
shards with Task 4's own ``run_cases.build_train_shards``. Then, on the first train shard (several fights from at
least two runs' records):

- every case loads through ``load_shard``; the shard's whole multi-entry catalog with all its records is accepted by
  the Gym (standalone and vector), every entry resets at its pinned seed as a reachable recipe, and its first view is
  the one-entry load's (the labeller's per-fight load);
- 4 fights are labelled with ``current-v2`` and S1 as the mixed student (``--mixed-every 2``: 2 teacher, 2 mixed); the
  chunk verifies against its expectation (run-cases block, v1.2.8), its rows read back, the report carries per-fight
  load, reset and fight timings, and no written file holds record bytes, a reset seed or a run seed;
- S1's mixed-player adapter (a sampling ``CheckpointPlayer`` with the student identity) is deterministic per seed.

numpy, torch and the Gym are imported lazily, never at discovery. Outputs go under ``SPIRE_LEARN_RUNNER_OUTPUT``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from spire_learn.neural.epoch_import import PINNED_IMPORTS
from tests.integration.test_full_run_native import ROOT, S1_STUDENT, TEACHERS, _output_parent

REPAIRED_POLICY = "artifacts/development/neural-combat/run-decisions/s2-round8-emerald/train"
RUNS = 6
LABEL_SEED = 2026120601  # S3_LABEL_SEED(1)
LABEL_FIGHTS = 4


def _native_ready() -> bool:
    return os.environ.get("SPIRE_LEARN_RUN_NATIVE_INTEGRATION") == "1"


def _modules():
    try:
        import numpy
        import torch  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("numpy and torch are only importable in the runtime container")
    from scripts.neural import distill_label_entry as label
    from scripts.neural import full_run_entry as full

    return numpy, label, full


def require_inputs(case) -> None:
    """S1 and the repaired policy must be present inside the container (a failure, never a skip; Ruling 15)."""
    from spire_learn.neural import run_cases

    case.assertTrue((ROOT / S1_STUDENT / "summary.json").is_file(), f"missing native input {S1_STUDENT}")
    summary = ROOT / REPAIRED_POLICY / "summary.json"
    case.assertTrue(summary.is_file(), f"missing native input {REPAIRED_POLICY}")
    case.assertEqual(hashlib.sha256(summary.read_bytes()).hexdigest(), run_cases.REPAIRED_POLICY_SHA256)


def record_chunk(full, output: Path, *, panel: str, runs: int, seed: int, round_index: int | None = None,
                 sample: bool = True) -> Path:
    """A recording chunk of the repaired policy and S1 (``full_run_entry --record-replay``) under the runner output."""
    from spire_learn.neural import run_cases

    policy = f"stage2:{ROOT / REPAIRED_POLICY},sha={run_cases.REPAIRED_POLICY_SHA256}" + (",sample=on" if sample else "")
    argv = ["--combat-player", f"student:{ROOT / S1_STUDENT}", "--panel", panel, "--runs", f"0:{runs}",
            "--seed", str(seed), "--noncombat-player", policy, "--record-replay", "--parallel", "2",
            "--output", str(output)]
    if round_index is not None:
        argv += ["--round", str(round_index)]
    with patch.object(full, "OUTPUT_ROOT", _output_parent().resolve()):
        if full.main(argv) != 0:
            raise AssertionError("the recording chunk failed")
    return output


def plain_case(case) -> dict:
    """A ``NeuralCase`` as the plain case dict the labeller's envs take (its entry is a frozen mapping)."""
    from spire_learn.neural.scenario_support import json_value

    return {"case_id": case.case_id, "entry": json_value(case.entry), "environment_seed": case.environment_seed}


def json_ints(value):
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from json_ints(item)
    elif isinstance(value, list):
        for item in value:
            yield from json_ints(item)


def assert_no_privileged(case, np, root: Path, *, records, seeds) -> int:
    """No file under ``root`` holds record bytes; no JSON number or integer array element is one of ``seeds``."""
    seeds = sorted(seeds)
    checked = 0
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        data = path.read_bytes()
        for record in records:
            case.assertNotIn(record, data, f"{path} holds record bytes")
        if path.suffix == ".json":
            found = set(json_ints(json.loads(data))) & set(seeds)
            case.assertFalse(found, f"{path} holds a privileged seed")
        elif path.suffix == ".npy":
            array = np.load(path, allow_pickle=False)
            if array.dtype.kind in "iu" and array.size:
                case.assertFalse(np.isin(array.astype(np.uint64, copy=False),
                                         np.asarray(seeds, dtype=np.uint64)).any(), f"{path} holds a privileged seed")
        checked += 1
    return checked


@unittest.skipUnless(_native_ready(), "requires the pinned Gym native runtime")
class RunCasesLabelNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.np, cls.label, cls.full = _modules()
        from spire_learn.neural import run_cases

        cls.run_cases = run_cases
        cls.parent = Path(tempfile.mkdtemp(prefix="distill-runcases-", dir=_output_parent()))
        cls.chunk = cls.parent / "stage2-train-round33"
        cls.manifest = cls.parent / "cases" / "manifest.json"

    def setUp(self):
        require_inputs(self)
        if not self.manifest.is_file():
            record_chunk(self.full, self.chunk, panel="stage2-train", runs=RUNS, seed=self.full.S2_TRAIN_SEED,
                         round_index=self.run_cases.collect_round(1))
            self.run_cases.build_train_shards([self.chunk], cycle=1, out=self.manifest.parent)

    def first_train_shard(self):
        data = json.loads(self.manifest.read_text())
        block = next(shard for shard in data["shards"] if shard["split"] == "train")
        cases = self.run_cases.load_shard(self.manifest, block["name"], role="train",
                                          expected_epoch=self.run_cases.PINNED_CONTRACT.rules_epoch)
        self.assertGreaterEqual(len(cases), LABEL_FIGHTS, "too few selected fights in the first train shard")
        self.assertGreaterEqual(len(block["records"]), 2, "the first train shard holds fewer than two runs")
        return block, cases

    def run_seeds(self):
        summary = json.loads((self.chunk / "summary.json").read_text())
        rows = [json.loads(line) for line in (self.chunk / "runs.jsonl").read_text().splitlines()]
        return set(summary["provenance"]["run_seeds"]) | {row["seed"] for row in rows}

    def test_whole_shard_loads_in_the_gym(self):
        """Task 4's open item: a complete multi-entry shard (catalog and records) is accepted by the pinned Gym."""
        np = self.np
        from spire_lab.gymnasium import StandardCombatEnv, StandardCombatVectorEnv
        from spire_learn.neural import run_recipes
        from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET
        from spire_learn.neural.scenario_support import json_value

        block, cases = self.first_train_shard()
        catalog = run_recipes.recipe_catalog([json_value(case.entry) for case in cases])
        self.assertEqual(catalog, json.loads((self.manifest.parent / "shards" / block["name"] / "catalog.json")
                                             .read_text()))
        records = list(dict.fromkeys(case.record for case in cases))
        self.assertEqual(sorted(hashlib.sha256(record).hexdigest() for record in records), sorted(block["records"]))
        options = {"partition": "train", "observation": "compact", "capacity_preset": STANDARD_COMPACT_PRESET}
        whole = StandardCombatEnv(catalog, records=records, **options)
        vector = StandardCombatVectorEnv(catalog, 1, records=records, workers=1, autoreset_mode="disabled",
                                         fault_policy="freeze", **options)
        try:
            for case in cases:
                with self.subTest(case=case.case_id):
                    observation, info = whole.reset(seed=case.environment_seed, options={"entry_id": case.entry_id})
                    self.assertEqual(info.get("start_kind"), "reachable_recipe")
                    batch, _ = vector.reset(seed=[case.environment_seed], options={
                        "entry_ids": [case.entry_id], "reset_mask": np.ones(1, dtype=np.bool_)})
                    single = StandardCombatEnv(run_recipes.recipe_catalog([json_value(case.entry)]),
                                               records=[case.record], **options)
                    try:
                        alone, _ = single.reset(seed=case.environment_seed, options={"entry_id": case.entry_id})
                    finally:
                        single.close()
                    for name, values in observation.items():
                        self.assertTrue(np.array_equal(values, alone[name]), name)
                        self.assertTrue(np.array_equal(values, batch[name][0]), name)
        finally:
            whole.close()
            vector.close()
        print(json.dumps({"whole_shard": {"entries": len(cases), "records": len(records),
                                          "record_bytes": block["record_bytes"]}}, sort_keys=True))

    def test_label_four_fights_with_current_v2(self):
        np, label = self.np, self.label
        from spire_learn.neural import distill_data
        from spire_learn.neural.gym_contracts import contract_for_revision
        from spire_learn.neural.schema import parse_combat_descriptor
        from spire_lab import _native

        block, cases = self.first_train_shard()
        index = block["index"]
        output = self.parent / f"label-{index}"
        argv = ["--run-cases", str(self.manifest), "--teacher", "current-v2", "--teachers", str(TEACHERS),
                "--allow-uncalibrated", "--shards", f"{index}:1", "--seed", str(LABEL_SEED), "--mixed-every", "2",
                "--mixed-student", str(ROOT / S1_STUDENT), "--output", str(output), "--parallel", "2",
                "--roundtrip-every", "1", "--case-limit", str(LABEL_FIGHTS)]
        with patch.object(label, "OUTPUT_ROOT", _output_parent().resolve()):
            self.assertEqual(label.main(argv), 0)

        _, teacher_sha, _ = label.entry._teacher(TEACHERS, "current-v2", None)
        revision = _native.build_info()["revision"]
        expected = label.chunk_expectation(
            first_shard=index, shard_count=1, seed=LABEL_SEED, teacher="current-v2", config_sha256=teacher_sha,
            recipe_sha256=None, states_table_sha256=None,
            mixed_checkpoint_sha256=PINNED_IMPORTS["s1"]["target_checkpoint_sha256"], mixed_every=2, roundtrip_every=1,
            gym_revision=revision, rules_epoch=contract_for_revision(revision).rules_epoch, case_limit=LABEL_FIGHTS,
            **label.run_cases_expectation(self.manifest, index, 1, sha256=label._file_sha256(self.manifest),
                                          expected_epoch=self.run_cases.PINNED_CONTRACT.rules_epoch))
        manifest = label.verify_chunk(output, expected)
        self.assertEqual(manifest["observation"]["gym_revision"], self.run_cases.RECIPE_GYM_REVISIONS[0])
        counts = manifest["counts"]
        self.assertEqual(counts["fights_by_type"], {"teacher": 2, "mixed": 2})
        self.assertGreater(counts["player_moves"], 0)
        self.assertEqual(manifest["shards"]["validation"][label.shard_name(index)]["rows"], 0)
        self.assertEqual(manifest["provenance"]["mixed_player"]["training_summary_sha256"],
                         PINNED_IMPORTS["s1"]["target_summary_sha256"])  # S1_STUDENT is the import

        report = json.loads((output / label.REPORT).read_text())
        self.assertEqual([(row["shard"], row["local"]) for row in report["fight_timings"]],
                         [(index, local) for local in range(LABEL_FIGHTS)])
        for row in report["fight_timings"]:
            for name in ("load_cpu_seconds", "load_wall_seconds", "reset_cpu_seconds", "reset_wall_seconds",
                         "cpu_seconds", "wall_seconds"):
                self.assertIs(type(row[name]), float, name)
                self.assertGreaterEqual(row[name], 0.0)
            self.assertLessEqual(row["reset_wall_seconds"], row["wall_seconds"])

        descriptor = label.entry.preflight([plain_case(cases[0])], "train", records=[[cases[0].record]])
        schema = parse_combat_descriptor(descriptor, revision=revision)
        by_local = {local: case for local, case in enumerate(cases)}
        with distill_data.ShardReader(output / "train" / label.shard_name(index), schema) as reader:
            reader.verify()
            self.assertGreater(len(reader), 0)
            for row in range(len(reader)):
                labels = reader.labels(row)
                shard, local = labels.case
                self.assertEqual(shard, index)
                run_id = by_local[local].case_id.rsplit("/", 1)[0]
                self.assertEqual(labels.run_hash, distill_data.run_hash(run_id))
                fight_seed = label.research_seed(LABEL_SEED, index, local)
                self.assertIn((int(labels.research_seed) - fight_seed * label.FIGHT_CAP) % 2**64,
                              range(label.FIGHT_CAP))
                if label.is_mixed(index, local, 2):
                    self.assertFalse(labels.value_ok)

        checked = assert_no_privileged(self, np, output, records={case.record for case in cases},
                                       seeds={case.environment_seed for case in cases} | self.run_seeds())
        self.assertGreater(checked, 4)
        print(json.dumps({"runcases_label": {"rows": counts["rows"], "fights": counts["fights"],
                                             "fight_cpu_seconds": report["fight_cpu_seconds"],
                                             "load_cpu_seconds": report["total_load_cpu_seconds"],
                                             "reset_cpu_seconds": report["total_reset_cpu_seconds"]}},
                         sort_keys=True))

    def test_mixed_student_adapter_is_deterministic_per_seed(self):
        label = self.label
        from scripts.neural import full_run_entry as full
        from spire_learn.neural.schema import parse_combat_descriptor
        from spire_learn.neural.search_view import View
        from spire_learn.neural.snapshot import snapshot_common
        from spire_lab import _native

        _, cases = self.first_train_shard()
        revision = _native.build_info()["revision"]
        student = full.resolve_student(str(ROOT / S1_STUDENT))
        context = label.LabelContext(teacher=None, gym_revision=revision, schema_fingerprint=None,
                                     mixed_checkpoint=student["checkpoint"], mixed_mapping=None, mixed_kind="student",
                                     student_template=str(full.STUDENT_TEMPLATE))
        case = plain_case(cases[0])
        with label.entry._fight_env(case, "train", records=[cases[0].record]) as (env, descriptor):
            schema = parse_combat_descriptor(descriptor, revision=revision)
            player = label._player_for(context, schema)
            self.assertEqual(player.identity["objective_id"], full.student_model()[0].objective_id)
            self.assertFalse(player.deterministic)  # the mixed student samples, as the r1 mixed player does
            view = View(descriptor)
            observation, _ = env.reset(case)
            frame, legal = snapshot_common(observation, schema), view.legal(observation)
            draws = {}
            for seed in (5, 5, 6):
                player.reseed(seed)
                draws.setdefault(seed, []).append([player.act(frame, legal) for _ in range(16)])
            self.assertEqual(draws[5][0], draws[5][1])
            self.assertTrue(set(draws[6][0]) <= set(legal))


if __name__ == "__main__":
    unittest.main()
