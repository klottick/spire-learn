"""Labelling run-sourced recipe shards (stage 3, Task 5; host, stdlib only).

Shards are real Task 4 builds (``run_cases.build_train_shards``) over fake recording chunks with Task 2's layout
(``tests.unit.test_run_cases.write_chunk``; each fake record carries the marker ``"seed": 424242``). The Gym, numpy
and torch are faked: ``distill_data`` by a JSON shard writer with the same interface, the teacher's decision by a
script, and the fight by a scripted env over ``_search_fakes`` observations. ``label_fight``, ``run_chunk`` and
``verify_chunk`` themselves are the real code.
"""

from __future__ import annotations

from contextlib import contextmanager
import dataclasses
import io
import json
import pickle
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.neural import distill_label_entry as label
from scripts.neural import full_run_entry as full
from scripts.neural import search_teacher_entry as entry
from spire_learn.neural import run_cases
from spire_learn.neural.policy_player import standard_ff_identity
from spire_learn.neural.search_value import ValueRule
from spire_learn.neural.search_view import View
from spire_learn.neural.worker_faults import WorkerFault
from tests.unit import _search_fakes as fakes
from tests.unit.test_epoch_import import pin_fixture_import
from tests.unit.test_run_cases import scratch, sha, write_chunk
from tests.unit.test_search_teacher_entry import TURN, public

GYM = run_cases.RECIPE_GYM_REVISIONS[0]
EPOCH = run_cases.PINNED_CONTRACT.rules_epoch  # the pinned epoch: manifests' and the live Gym's
RECORD_MARK = b'"seed": 424242'
RUN_SEEDS = [10**12 + 77 + index for index in range(64)]  # write_chunk's per-run seeds
TEACHER = {"samples": 32, "playout_steps": 80, "value_rule": ValueRule("resource-v2"), "playout_policy": "no-potions-v2"}
TEACHERS = label._ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-v2.json"
SEED = 2026120601
SCHEMA = SimpleNamespace(schema_id="spire-gym-standard-combat-compact-v1", schema_fingerprint="f" * 64,
                         descriptor_digest="d" * 64, gym_revision=GYM)
LIVE = SimpleNamespace(rules_epoch=EPOCH)


def _descriptor():
    descriptor = fakes.descriptor()
    descriptor["tensors"][0]["columns"].append({"field": "turn"})  # the public turn follows the fakes' player columns
    return descriptor


VIEW = View(_descriptor())


# --- fakes -----------------------------------------------------------------------------------------------------

class Item:
    def __init__(self, data: bytes):
        self.dtype, self.shape, self.data = "int8", [len(data)], data


def frame_of(observation, schema=None):
    """A stand-in ``snapshot_common``: the frame's bytes are the public player row."""
    return SimpleNamespace(schema_fingerprint=SCHEMA.schema_fingerprint,
                           tensors={"player": Item(bytes(value % 256 for value in observation["player"].data))})


@dataclasses.dataclass(frozen=True)
class DecisionLabels:
    legal: object
    values: object
    samples: int
    choice: int
    played: int
    root: str
    outcome: str
    hp_kept: float
    realised_v2: float
    value_ok: bool
    policy_ok: bool
    research_seed: int
    case: tuple
    run_id: str
    turn: int


class ShardWriter:
    """``distill_data.ShardWriter``'s interface over one JSON file named like an array file (``labels.npy``)."""

    def __init__(self, path, schema, provenance):
        self.path, self.provenance, self.rows = Path(path), provenance, []
        self.path.mkdir(parents=True)

    def add(self, frame, labels):
        self.rows.append({"frame": frame.tensors["player"].data.hex(), "labels": dataclasses.asdict(labels)})

    def close(self):
        data = json.dumps(self.rows, sort_keys=True).encode()
        (self.path / "labels.npy").write_bytes(data)
        manifest = {"rows": len(self.rows), "provenance": self.provenance, "files": {"labels": {"sha256": sha(data)}}}
        (self.path / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
        return manifest


class ShardReader:
    def __init__(self, path, schema):
        self.path = Path(path)

    def __enter__(self):
        self.rows = json.loads((self.path / "labels.npy").read_text())
        return self

    def __exit__(self, *exc):
        return False

    def verify(self):
        pass

    def frame(self, row):
        return SimpleNamespace(schema_fingerprint=SCHEMA.schema_fingerprint,
                               tensors={"player": Item(bytes.fromhex(self.rows[row]["frame"]))})


def fake_distill_data():
    module = types.ModuleType("spire_learn.neural.distill_data")
    module.CHOICE_NONE = -1
    module.DecisionLabels = DecisionLabels
    module.ShardWriter, module.ShardReader = ShardWriter, ShardReader
    module.encode_decision = lambda frame, schema: {"frame": frame}
    module.decode_decision = lambda arrays, schema: arrays["frame"]
    module.validation_runs = lambda runs: frozenset()
    return module


class Fight:
    """A scripted fight: ``length`` decisions over two legal moves, then a victory (cleanup HP 30) or a death."""

    def __init__(self, length, outcome):
        self.length, self.outcome, self.actions = length, outcome, []

    def reset(self, case):
        return public(0, verbs=("play_card", "end_turn")), {"phase": "combat"}

    def step(self, action):
        self.actions.append(action)
        if len(self.actions) == self.length:
            info = {"phase": "terminal", "terminal_reason": self.outcome}
            if self.outcome == "victory":
                info["hp_after_cleanup"] = 30
            return (public(len(self.actions), hp=30 if self.outcome == "victory" else 0, cleanup=30),
                    1.0 if self.outcome == "victory" else -1.0, True, False, info)
        return public(len(self.actions), verbs=("play_card", "end_turn")), 0.0, False, False, {"phase": "combat"}


def scripted_decision(env, observation, legal, view, teacher, rng, seed):
    return entry.DecisionResult("searched", legal[-1],
                                {str(action): [0.1 * (index + 1), 32] for index, action in enumerate(legal)},
                                0.01, 0, 64)


class FakePlayer:
    """A stand-in mixed player: a seeded choice per move, so its moves depend on the per-fight reseed only."""

    reseeds: list = []

    def reseed(self, seed):
        FakePlayer.reseeds.append(seed)
        self.rng = random.Random(seed)

    def act(self, frame, legal):
        return self.rng.choice(legal)


def fake_label_job(item):
    """``_label_job`` without the Gym: the real ``label_fight`` on a scripted fight (length and outcome by local)."""
    job, context = item
    fight = Fight(2 + job.local % 3, "victory" if job.local % 2 == 0 else "death")
    return label.label_fight(fight, job, VIEW, SCHEMA, TURN, context.teacher,
                             player=FakePlayer() if job.mixed else None)


# --- fixtures --------------------------------------------------------------------------------------------------

def build_manifest(root: Path, *, runs=6, cycle=1) -> Path:
    """A real cycle-``cycle`` train manifest: ``runs`` runs of 3 fights; every fourth run is a validation run."""
    splits = lambda index: "validation" if index % 4 == 1 else "train"  # noqa: E731
    chunk = write_chunk(root, "source", first=0, count=runs, splits=splits, round_index=32 + cycle)
    run_cases.build_train_shards([chunk], cycle=cycle, out=root / "cases")
    return root / "cases" / "manifest.json"


def write_student(root: Path, test: unittest.TestCase) -> Path:
    """A finished distillation output that ``full_run_entry.resolve_student`` accepts: the template's identity, and
    (in gym-1.2.9) pinned as the Ruling-1 import for the rest of ``test``."""
    identity, _ = full.student_model()
    student = root / "student"
    (student / "checkpoint-best").mkdir(parents=True)
    (student / "checkpoint-best" / "model.pt").write_bytes(b"weights")
    (student / "summary.json").write_text(json.dumps({
        "schema": "spire-learn-distill-train-summary-v1", "status": "complete",
        "identity": {"model_id": identity.model_id, "features_id": identity.features_id,
                     "action_id": identity.action_id, "objective_id": identity.objective_id,
                     "config_hashes": dict(identity.config_hashes)},
        "chosen": {"checkpoint": "checkpoint-best", "step": 3}, "final": {"step": 3}}))
    pin_fixture_import(test, student)
    return student


def student_mapping() -> str:
    return dict(full.student_model()[0].accepted_raw_mode_mappings)["standard-standalone"]


def chunk_args(manifest, student, shards, **overrides):
    return SimpleNamespace(**{
        "teachers": TEACHERS, "teacher": "current-v2", "allow_uncalibrated": True, "shards": shards,
        "run_cases": manifest, "recipe": None, "seed": SEED, "mixed_every": 2, "mixed_checkpoint": None,
        "mixed_student": student, "parallel": 1, "roundtrip_every": 1, "case_limit": None, **overrides})


@contextmanager
def labelling(preflight=None):
    """The Gym, numpy and torch seams of ``run_chunk``, faked; yields the preflight calls."""
    calls = []

    def fake_preflight(cases, split, **kwargs):
        calls.append((cases, split, kwargs))
        if preflight is not None:
            preflight(cases, split, **kwargs)
        return {"profile_id": "standard-combat-v1"}

    FakePlayer.reseeds = []
    with patch.dict(sys.modules, {"spire_learn.neural.distill_data": fake_distill_data()}), \
            patch.object(entry, "_teacher", return_value=(TEACHER, "c" * 64, False)), \
            patch.object(label, "_live_contract", return_value=LIVE), \
            patch.object(label, "_check_gym", return_value=({"revision": GYM}, GYM, LIVE, student_mapping())), \
            patch.object(entry, "preflight", side_effect=fake_preflight), \
            patch("spire_learn.neural.schema.parse_combat_descriptor", return_value=SCHEMA), \
            patch("spire_learn.neural.snapshot.snapshot_common", side_effect=frame_of), \
            patch.object(entry, "_decision", side_effect=scripted_decision), \
            patch.object(label, "_label_job", side_effect=fake_label_job), \
            patch.object(label, "_learner_state", return_value={"revision": "a" * 40, "dirty": False,
                                                                 "dirty_paths": [], "source": "git"}):
        yield calls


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


# --- tests -----------------------------------------------------------------------------------------------------

class RunCaseJobTests(unittest.TestCase):
    def test_run_cases_jobs(self):
        with scratch() as directory:
            root = Path(directory)
            manifest_path = build_manifest(root)
            manifest = json.loads(manifest_path.read_text())
            names = [(shard["name"], shard["index"], shard["split"]) for shard in manifest["shards"]]
            self.assertEqual(names, [("shard-010000", 10000, "train"), ("shard-010001", 10001, "validation")])

            source = label.load_run_cases(manifest_path, 10000, 2, expected_epoch=EPOCH)
            self.assertEqual(source["sha256"], label._file_sha256(manifest_path))
            jobs = label.plan_run_case_jobs(source["shards"], seed=SEED, mixed_every=5)
            # Global indices, ordered by (shard, local); a validation shard labels into validation.
            self.assertEqual([(job.shard, job.local) for job in jobs], sorted((job.shard, job.local) for job in jobs))
            self.assertEqual({job.shard for job in jobs}, {10000, 10001})
            for job in jobs:
                self.assertEqual(job.series, "train" if job.shard == 10000 else "validation")
                self.assertRegex(job.run_id, r"^s3-c1/run-[0-9]{3}$")
                self.assertTrue(job.case["case_id"].startswith(job.run_id + "/fight-"))
                self.assertEqual(job.research_seed, label.research_seed(SEED, job.shard, job.local))
                self.assertEqual(job.mixed_seed, label.mixed_seed(SEED, job.shard, job.local))
                self.assertEqual(job.mixed, (job.shard * 256 + job.local) % 5 == 4)
                self.assertEqual(job.case["environment_seed"],
                                 run_cases.train_reset_seed(1, job.shard - 10000, job.local))
                self.assertIn(RECORD_MARK, job.record)
                self.assertEqual(sha(job.record), job.case["entry"]["recipe"]["record_sha256"])
                # Plain, picklable values; the record never reaches a repr.
                self.assertIs(type(job.case["entry"]), dict)
                self.assertEqual(pickle.loads(pickle.dumps(job)).record, job.record)
                self.assertNotIn("424242", repr(job))
            validation_runs = {job.run_id for job in jobs if job.series == "validation"}
            self.assertEqual(validation_runs, {"s3-c1/run-001", "s3-c1/run-005"})
            self.assertFalse(validation_runs & {job.run_id for job in jobs if job.series == "train"})
            # One shard of the range alone, and a case limit per shard.
            self.assertEqual({job.shard for job in label.plan_run_case_jobs(
                label.load_run_cases(manifest_path, 10001, 1, expected_epoch=EPOCH)["shards"], seed=SEED,
                mixed_every=5)}, {10001})
            limited = label.plan_run_case_jobs(source["shards"], seed=SEED, mixed_every=5, case_limit=2)
            self.assertEqual([(job.shard, job.local) for job in limited],
                             [(10000, 0), (10000, 1), (10001, 0), (10001, 1)])

            # A range outside the manifest, an rs-eval manifest and a moved reset seed are refused.
            with self.assertRaisesRegex(ValueError, "no shard-010002"):
                label.load_run_cases(manifest_path, 10001, 2, expected_epoch=EPOCH)
            with self.assertRaisesRegex(ValueError, "no shard-001000"):
                label.load_run_cases(manifest_path, 1000, 1, expected_epoch=EPOCH)
            forged = dict(manifest, role="rs-eval")
            (root / "rs.json").write_text(json.dumps(forged))
            with self.assertRaises(run_cases.RunCasesError):
                label.load_run_cases(root / "rs.json", 10000, 1, expected_epoch=EPOCH)
            block, cases = source["shards"][0]
            moved = [dataclasses.replace(cases[0], environment_seed=cases[0].environment_seed + 1), *cases[1:]]
            with self.assertRaisesRegex(ValueError, "pinned reset seed"):
                label.plan_run_case_jobs([(block, moved)], seed=SEED, mixed_every=5)

    def test_chunk_verification_checks_the_run_cases_block(self):
        with scratch() as directory:
            root = Path(directory)
            manifest_path = build_manifest(root)
            student = write_student(root, self)
            output = root / "chunk"
            with labelling():
                manifest = label.run_chunk(chunk_args(manifest_path, student, (10000, 2)), output)
            expected = label.chunk_expectation(
                first_shard=10000, shard_count=2, seed=SEED, teacher="current-v2", config_sha256="c" * 64,
                recipe_sha256=None, states_table_sha256=None,
                mixed_checkpoint_sha256=label.checkpoint_sha256(student / "checkpoint-best")["sha256"], mixed_every=2,
                roundtrip_every=1, gym_revision=GYM, rules_epoch=EPOCH,
                **label.run_cases_expectation(manifest_path, 10000, 2, expected_epoch=EPOCH))
            self.assertEqual(expected["run_cases_sha256"], label._file_sha256(manifest_path))
            self.assertEqual(label.verify_chunk(output, expected), manifest)
            self.assertEqual(manifest["schema"], label.CHUNK_SCHEMA)
            self.assertEqual(manifest["observation"]["gym_revision"], GYM)
            block = manifest["run_cases"]
            cases = json.loads(manifest_path.read_text())
            self.assertEqual(block["manifest_sha256"], label._file_sha256(manifest_path))
            self.assertEqual((block["role"], block["cycle"], block["round"]), ("train", 1, 33))
            for shard in cases["shards"]:
                self.assertEqual(block["shards"][shard["name"]]["block_sha256"], label.content_sha256(shard))
                self.assertEqual(block["shards"][shard["name"]]["split"], shard["split"])
            self.assertEqual(manifest["shards"]["train"]["shard-010001"]["rows"], 0)
            self.assertEqual(manifest["shards"]["validation"]["shard-010000"]["rows"], 0)
            self.assertGreater(manifest["shards"]["validation"]["shard-010001"]["rows"], 0)
            self.assertEqual(manifest["counts"]["roundtrips"], sum(manifest["counts"]["rows"].values()))

            refused = {
                "as a recipe chunk": {**expected, "run_cases_sha256": None, "run_cases_shards": None},
                "another run-cases manifest": {**expected, "run_cases_sha256": "0" * 64},
                "another Gym": {**expected, "gym_revision": "731fca0e0341d80e7cf08a8be7a03be1fa32c3f1"},
            }
            for what, wrong in refused.items():
                with self.subTest(what), self.assertRaises(label.ChunkError):
                    label.verify_chunk(output, wrong)
            # A run-sourced expectation must carry the trusted shard descriptors, from the pinned manifest's bytes.
            with self.assertRaisesRegex(ValueError, "shard descriptors"):
                label.verify_chunk(output, {**expected, "run_cases_shards": None})
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                label.run_cases_expectation(manifest_path, 10000, 2, sha256="0" * 64, expected_epoch=EPOCH)
            with self.assertRaisesRegex(ValueError, "no shard-010002"):
                label.run_cases_expectation(manifest_path, 10001, 2, expected_epoch=EPOCH)

            def tampered(name, edit):
                copy = root / name
                import shutil

                shutil.copytree(output, copy)
                chunk = json.loads((copy / label.CHUNK_MANIFEST).read_text())
                edit(chunk)
                (copy / label.CHUNK_MANIFEST).write_text(json.dumps(chunk))
                return copy

            def drop_shard(chunk):
                del chunk["run_cases"]["shards"]["shard-010001"]

            def swap_split(chunk):
                chunk["run_cases"]["shards"]["shard-010001"]["split"] = "train"

            def old_build(chunk):
                chunk["observation"]["gym_revision"] = "731fca0e0341d80e7cf08a8be7a03be1fa32c3f1"

            edits = [("shards", drop_shard), ("split", swap_split), ("build", old_build)]
            for shard in ("shard-010000", "shard-010001"):
                for key in ("cases_sha256", "block_sha256"):
                    def change(chunk, shard=shard, key=key):
                        chunk["run_cases"]["shards"][shard][key] = "0" * 64

                    def remove(chunk, shard=shard, key=key):
                        del chunk["run_cases"]["shards"][shard][key]

                    edits += [(f"{shard}-{key}-changed", change), (f"{shard}-{key}-removed", remove)]
            for name, edit in edits:
                with self.subTest(tamper=name), self.assertRaises(label.ChunkError):
                    label.verify_chunk(tampered(f"tampered-{name}", edit), expected)


class ValueBlendRefusalTests(unittest.TestCase):
    def test_labeller_refuses_value_blend(self):
        """Value-blend labelling is deferred to the round machinery: refused right after the teacher loads, before
        the run cases, the Gym or any output."""
        value_teachers = label._ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-value.json"
        args = chunk_args(Path("/nonexistent/manifest.json"), None, (10000, 1), teachers=value_teachers,
                          teacher="value-s1-l100")
        with patch.dict(sys.modules, {"spire_learn.neural.distill_data": fake_distill_data()}), \
                patch.object(label, "load_run_cases", side_effect=AssertionError("run cases loaded")), \
                patch.object(label, "_check_gym", side_effect=AssertionError("gym reached")), \
                self.assertRaisesRegex(ValueError, "value-blend"):
            label.run_chunk(args, Path("/nonexistent/never-created"))


class MixedStudentTests(unittest.TestCase):
    def setUp(self):
        label._PLAYERS.clear()
        self.addCleanup(label._PLAYERS.clear)

    def test_mixed_student_identity(self):
        identity, model_config = full.student_model()
        self.assertEqual(model_config.value_heads, 3)
        schema = SimpleNamespace(schema_fingerprint="f" * 64)
        built = Mock(side_effect=lambda *args, **kwargs: SimpleNamespace(args=args, kwargs=kwargs))
        with patch("spire_learn.neural.policy_player.CheckpointPlayer", built):
            student = label._player_for(label.LabelContext(
                teacher=TEACHER, gym_revision=GYM, schema_fingerprint=None, mixed_checkpoint="/s/checkpoint-best",
                mixed_mapping=student_mapping(), mixed_kind="student", student_template=str(full.STUDENT_TEMPLATE),
                mixed_checkpoint_sha256="c" * 64), schema)
            # The cycle's student samples (no deterministic flag) with the student-eval template's identity, and loads
            # only the bytes its parent verified.
            self.assertEqual(student.args, ("/s/checkpoint-best", schema))
            self.assertEqual(student.kwargs, {"seed": 0, "model_config": model_config, "expected_identity": identity,
                                              "expected_checkpoint_sha256": "c" * 64})
            # The PPO r1 path is unchanged: the r1 model config and the Standard FF identity of the live mapping.
            for kind in ("checkpoint", None):
                r1 = label._player_for(label.LabelContext(
                    teacher=TEACHER, gym_revision=GYM, schema_fingerprint=None, mixed_checkpoint="/r1",
                    mixed_mapping="mapping-a", mixed_kind=kind), schema)
                self.assertEqual(r1.args, ("/r1", schema))
                self.assertEqual(r1.kwargs, {"seed": 0, "model_config": label.MIXED_MODEL_CONFIG,
                                             "expected_identity": standard_ff_identity(label.MIXED_MODEL_CONFIG,
                                                                                       "mapping-a")})
            self.assertEqual(built.call_count, 3)  # one player per process, kind and checkpoint
            label._player_for(label.LabelContext(
                teacher=TEACHER, gym_revision=GYM, schema_fingerprint=None, mixed_checkpoint="/r1",
                mixed_mapping="mapping-a", mixed_kind="checkpoint"), schema)
            self.assertEqual(built.call_count, 3)  # cached

        with scratch() as directory:
            root = Path(directory)
            student_dir = write_student(root, self)
            args = SimpleNamespace(mixed_every=5, mixed_student=str(student_dir), mixed_checkpoint=None)
            with patch.object(label, "checkpoint_sha256", side_effect=AssertionError("hashed by path")):
                mixed = label.mixed_player(args, student_mapping())
            digest = label.checkpoint_sha256(student_dir / "checkpoint-best")
            self.assertEqual((mixed["kind"], mixed["path"], mixed["digest"], mixed["sha256"]),
                             ("student", str(student_dir / "checkpoint-best"), digest, digest["sha256"]))
            self.assertEqual(mixed["model_config"], model_config)
            block = mixed["provenance"]
            self.assertEqual(block["training_summary_sha256"], sha((student_dir / "summary.json").read_bytes()))
            self.assertEqual((block["action_selection"], block["chosen_name"], block["chosen_step"]),
                             ("sample", "checkpoint-best", 3))
            self.assertEqual(block["template_sha256"], sha(full.STUDENT_TEMPLATE.read_bytes()))
            with self.assertRaisesRegex(ValueError, "mapping"):
                label.mixed_player(args, "another-mapping")
            r1 = label.mixed_player(SimpleNamespace(mixed_every=5, mixed_student=None,
                                                    mixed_checkpoint=student_dir / "checkpoint-best"), "m")
            self.assertEqual((r1["kind"], r1["model_config"], r1["provenance"], r1["template"]),
                             ("checkpoint", label.MIXED_MODEL_CONFIG, None, None))
            self.assertIsNone(label.mixed_player(SimpleNamespace(mixed_every=0), "m"))

    def test_mixed_fights_are_deterministic_per_seed(self):
        with scratch() as directory:
            root = Path(directory)
            manifest_path = build_manifest(root)
            student = write_student(root, self)
            outputs, reseeds = [], []
            for name, seed in (("a", SEED), ("b", SEED), ("c", SEED + 1)):
                with labelling():
                    label.run_chunk(chunk_args(manifest_path, student, (10000, 2), seed=seed), root / name)
                outputs.append({path.relative_to(root / name): path.read_bytes()
                                for path in sorted((root / name).rglob("labels.npy"))})
                reseeds.append(list(FakePlayer.reseeds))
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(reseeds[0], reseeds[1])
            self.assertNotEqual(reseeds[0], reseeds[2])
            source = label.load_run_cases(manifest_path, 10000, 2, expected_epoch=EPOCH)
            jobs = label.plan_run_case_jobs(source["shards"], seed=SEED, mixed_every=2)
            # Each mixed fight reseeds the player once, from its own mixed stream, independent of scheduling.
            self.assertEqual(reseeds[0], [random.Random(job.mixed_seed).getrandbits(63) for job in jobs if job.mixed])
            manifest = json.loads((root / "a" / label.CHUNK_MANIFEST).read_text())
            self.assertGreater(manifest["counts"]["fights"]["mixed"], 0)
            self.assertGreater(manifest["counts"]["player_moves"], 0)
            self.assertEqual(manifest["provenance"]["mixed_player"]["kind"], "student")

    def test_mixed_student_receipt_reaches_the_worker(self):
        """The chunk records the verified digest and every worker's player gets it as its expected digest."""
        with scratch() as directory:
            root = Path(directory)
            manifest_path = build_manifest(root)
            student = write_student(root, self)
            contexts = []

            def job(item):
                contexts.append(item[1])
                return fake_label_job(item)

            with labelling(), patch.object(label, "_label_job", side_effect=job):
                label.run_chunk(chunk_args(manifest_path, str(student), (10000, 1)), root / "chunk")
            digest = label.checkpoint_sha256(student / "checkpoint-best")
            manifest = json.loads((root / "chunk" / label.CHUNK_MANIFEST).read_text())
            self.assertEqual(manifest["provenance"]["mixed_checkpoint_sha256"], digest["sha256"])
            self.assertEqual(manifest["provenance"]["mixed_checkpoint"], digest)
            self.assertEqual({(context.mixed_checkpoint, context.mixed_checkpoint_sha256) for context in contexts},
                             {(f"{student}/checkpoint-best", digest["sha256"])})

    def test_cli_paths_refuse_aliases(self):
        """``--mixed-student`` reaches the verified reader verbatim through the actual parser and ``main``."""
        from spire_learn.neural.epoch_import import NativeTrustError
        from tests.unit.test_student_eval import aliases, reader_spy

        with scratch() as directory:
            root = Path(directory)
            manifest_path = build_manifest(root)
            student = write_student(root, self)
            for index, (name, alias) in enumerate(aliases(student, root).items()):
                argv = ["--run-cases", str(manifest_path), "--teacher", "current-v2", "--teachers", str(TEACHERS),
                        "--allow-uncalibrated", "--seed", str(SEED), "--shards", "10000:1", "--mixed-student", alias,
                        "--output", str(root / "label-out" / f"alias-{index}")]
                with self.subTest(alias=name), labelling(), reader_spy() as seen, \
                        patch.object(label, "OUTPUT_ROOT", root / "label-out"), \
                        patch.dict("os.environ", {"SPIRE_LEARN_RUNNER_OUTPUT": ""}), \
                        self.assertRaises(NativeTrustError):
                    label.main(argv)
                self.assertEqual(seen, [alias])
                self.assertFalse((root / "label-out" / f"alias-{index}").exists())

    def test_historical_paths_unchanged(self):
        """A gym-1.2.8 student keeps today's resolution (relative to the repository root, resolved)."""
        identity, model_config = full.student_model()
        old = {mode: mapping.replace("+gym-1.2.9", "+gym-1.2.8")
               for mode, mapping in identity.accepted_raw_mode_mappings.items()}
        resolved = []

        def resolve(directory, *args, **kwargs):
            resolved.append(directory)
            return {"checkpoint": f"{directory}/checkpoint-best", "checkpoint_digest": {"sha256": "h" * 64},
                    "checkpoint_sha256": "h" * 64, "training_summary_sha256": "e" * 64, "chosen_step": 3,
                    "chosen_name": "checkpoint-best"}

        args = SimpleNamespace(mixed_every=5, mixed_student="students/../students/s", mixed_checkpoint=None)
        with patch.object(full, "student_model",
                          return_value=(dataclasses.replace(identity, accepted_raw_mode_mappings=old), model_config)), \
                patch.object(full, "resolve_student", side_effect=resolve):
            mixed = label.mixed_player(args, old["standard-standalone"])
        self.assertEqual(resolved, [str((label._ROOT / "students/../students/s").resolve())])
        self.assertEqual((mixed["path"], mixed["sha256"]), (f"{resolved[0]}/checkpoint-best", "h" * 64))

    def test_cli_pairs_sources_with_mixed_players(self):
        base = ["--teacher", "current-v2", "--teachers", str(TEACHERS), "--allow-uncalibrated", "--seed", "1",
                "--shards", "10000:1", "--output", "artifacts/development/neural-combat/distill/never"]
        recipe = ["--recipe", "configs/neural/baalorlord-standard-gym-1.2.4/recipe.json"]
        cases = ["--run-cases", "manifest.json"]
        for extra, message in (
                (recipe + cases, "not allowed with argument"),
                (cases + ["--mixed-checkpoint", "/r1", "--mixed-student", "/s"], "not allowed with argument"),
                (cases + ["--mixed-checkpoint", "/r1"], "not --mixed-checkpoint"),
                (recipe + ["--mixed-student", "/s"], "--mixed-student is for --run-cases"),
                (cases, "--mixed-student is required"),
                (cases + ["--mixed-every", "0", "--mixed-student", "/s"], "--mixed-student needs a positive"),
                (recipe, "--mixed-checkpoint is required")):
            with self.subTest(extra=extra), self.assertRaises(SystemExit), patch("sys.stderr", io.StringIO()) as err:
                label.main(base + extra)
            self.assertIn(message, err.getvalue())


class FakeEnv:
    """Records the keyword arguments each Gym env is built with."""

    built: list = []

    def __init__(self, catalog, *args, **kwargs):
        FakeEnv.built.append((type(self).__name__, catalog["entries"][0]["id"], kwargs))
        self.reset_calls = []

    def reset(self, **kwargs):
        return {"obs": [0]}, {"phase": ["combat"], "_phase": [True]}

    def observation_spec(self):
        return {"fingerprint": "fp"}

    def close(self):
        pass


class VectorEnv(FakeEnv):
    pass


class StandaloneEnv(FakeEnv):
    def reset(self, **kwargs):
        return {"obs": 0}, {"phase": "combat"}


class RecordsTests(unittest.TestCase):
    CASES = [{"case_id": f"c{index}", "entry": {"id": f"c{index}", "recipe": {}}, "environment_seed": 7}
             for index in range(2)]

    def setUp(self):
        FakeEnv.built = []
        gymnasium = SimpleNamespace(StandardCombatVectorEnv=VectorEnv, StandardCombatEnv=StandaloneEnv)
        numpy = SimpleNamespace(bool_=bool, ones=lambda size, **_: [True] * size)
        self.enterContext(patch.dict(sys.modules, {"spire_lab.gymnasium": gymnasium, "numpy": numpy}))

    def test_records_passed_to_vector_env(self):
        # Preflight: each case's env loads that case's records; the fight: vector and standalone both load them.
        entry.preflight(self.CASES, "train", records=[[b"record-0"], [b"record-1"]])
        with entry._fight_env(self.CASES[0], "train", records=[b"record-0"]):
            pass
        self.assertEqual(FakeEnv.built, [
            ("VectorEnv", "c0", {**self.gym_options(), "records": [b"record-0"]}),
            ("VectorEnv", "c1", {**self.gym_options(), "records": [b"record-1"]}),
            ("VectorEnv", "c0", {**self.gym_options(), "records": [b"record-0"]}),
            ("StandaloneEnv", "c0", {"partition": "train", "observation": "compact",
                                     "capacity_preset": "standard-combat-compact-v1", "records": [b"record-0"]})])
        # Without records nothing changes: no records option reaches the Gym.
        FakeEnv.built = []
        entry.preflight(self.CASES[:1], "train")
        with entry._fight_env(self.CASES[0], "train"):
            pass
        self.assertTrue(all("records" not in kwargs for _, _, kwargs in FakeEnv.built))
        with self.assertRaisesRegex(ValueError, "one records item per case"):
            entry.preflight(self.CASES, "train", records=[[b"record-0"]])

    @staticmethod
    def gym_options():
        return {"partition": "train", "workers": 1, "autoreset_mode": "disabled", "fault_policy": "freeze",
                "observation": "compact", "capacity_preset": "standard-combat-compact-v1"}

    def test_label_job_loads_the_record_and_withholds_load_errors(self):
        opened = []

        @contextmanager
        def fight_env(case, split, **kwargs):
            opened.append((case["case_id"], split, kwargs))
            yield SimpleNamespace(reset_timing={"cpu_seconds": 0.5, "wall_seconds": 0.75}), _descriptor()

        job = label.FightJob(case=self.CASES[0], run_id="s3-c1/run-000", shard=10000, local=0, series="train",
                             mixed=False, research_seed=1, mixed_seed=2, record=b'{"seed": 424242}')
        plain = dataclasses.replace(job, record=None)
        context = label.LabelContext(teacher=TEACHER, gym_revision=GYM, schema_fingerprint=None,
                                     mixed_checkpoint=None, mixed_mapping=None)
        with patch.object(entry, "_fight_env", fight_env), patch.object(label, "_schema_for", return_value=SCHEMA), \
                patch.object(label, "label_fight", return_value={"rows": []}):
            result = label._label_job((job, context))
            label._label_job((plain, context))
        self.assertEqual(opened, [("c0", "train", {"records": [b'{"seed": 424242}']}), ("c0", "train", {})])
        self.assertEqual((result["reset_cpu_seconds"], result["reset_wall_seconds"]), (0.5, 0.75))
        self.assertGreaterEqual(result["load_wall_seconds"], 0)

        def failing(case, split, **kwargs):
            raise RuntimeError('replay failed near {"seed": 424242}')

        with patch.object(entry, "_fight_env", failing), self.assertRaises(WorkerFault) as caught:
            label._guarded_label_job((job, context))
        fault = caught.exception
        self.assertNotIn("424242", str(fault))
        self.assertEqual((fault.case["operation"], fault.case["shard"]), ("load", 10000))
        self.assertTrue(fault.error_type.endswith("RuntimeError"))

    def test_record_backed_fight_errors_are_withheld(self):
        """Reset, step and close errors of a record-backed fight keep only their type and the safe case identity."""
        job = label.FightJob(case=self.CASES[1], run_id="s3-c1/run-004", shard=10001, local=1, series="validation",
                             mixed=False, research_seed=1, mixed_seed=2, record=b'{"seed": 424242}')
        context = label.LabelContext(teacher=TEACHER, gym_revision=GYM, schema_fingerprint=None,
                                     mixed_checkpoint=None, mixed_mapping=None)
        secret = 'diverged at record step {"seed": 424242, "steps": [3, 1]}'

        class Broken(Fight):
            def __init__(self, where):
                super().__init__(3, "victory")
                self.where = where

            def reset(self, case):
                if self.where == "reset":
                    raise RuntimeError(secret)
                return super().reset(case)

            def step(self, action):
                if self.where == "step":
                    raise RuntimeError(secret)
                return super().step(action)

        for where, operation in (("reset", "fight"), ("step", "fight"), ("close", "close")):
            @contextmanager
            def fight_env(case, split, **kwargs):
                yield Broken(where), _descriptor()
                if where == "close":
                    raise RuntimeError(secret)

            with self.subTest(where=where), patch.object(entry, "_fight_env", fight_env), \
                    patch.object(label, "_schema_for", return_value=SCHEMA), \
                    patch.object(entry, "_decision", side_effect=scripted_decision), \
                    patch("spire_learn.neural.snapshot.snapshot_common", side_effect=frame_of), \
                    patch.dict(sys.modules, {"spire_learn.neural.distill_data": fake_distill_data()}), \
                    self.assertRaises(WorkerFault) as caught:
                label._guarded_label_job((job, context))
            fault = caught.exception
            self.assertNotIn("424242", str(fault))
            self.assertNotIn("424242", fault.traceback_text)
            self.assertEqual(fault.case, {"shard": 10001, "local": 1, "run_id": "s3-c1/run-004",
                                          "case_id": "c1", "operation": operation})
            self.assertTrue(fault.error_type.endswith("RuntimeError"))
        # A recipe-mode (record-free) fight keeps its message, as before.
        plain = dataclasses.replace(job, record=None)

        @contextmanager
        def plain_env(case, split, **kwargs):
            yield Broken("step"), _descriptor()

        with patch.object(entry, "_fight_env", plain_env), patch.object(label, "_schema_for", return_value=SCHEMA), \
                patch.object(entry, "_decision", side_effect=scripted_decision), \
                patch("spire_learn.neural.snapshot.snapshot_common", side_effect=frame_of), \
                patch.dict(sys.modules, {"spire_learn.neural.distill_data": fake_distill_data()}), \
                self.assertRaises(WorkerFault) as caught:
            label._guarded_label_job((plain, context))
        self.assertIn("424242", caught.exception.error_message)

    def test_run_chunk_preflights_every_case_with_its_record(self):
        with scratch() as directory:
            root = Path(directory)
            manifest_path = build_manifest(root)
            student = write_student(root, self)
            with labelling() as calls:
                label.run_chunk(chunk_args(manifest_path, student, (10000, 2)), root / "chunk")
            source = label.load_run_cases(manifest_path, 10000, 2, expected_epoch=EPOCH)
            jobs = label.plan_run_case_jobs(source["shards"], seed=SEED, mixed_every=2)
            # One preflight per case, in job order, each with that case's record alone.
            self.assertEqual(calls, [([job.case], "train", {"records": [[job.record]]}) for job in jobs])

            def leak(cases, split, **kwargs):
                if cases[0]["case_id"] == second.case["case_id"]:
                    raise RuntimeError('capacity fault in {"seed": 424242}')

            second = next(job for job in jobs if job.shard == 10001)
            with labelling(preflight=leak), self.assertRaises(label.RecordFault) as caught:
                label.run_chunk(chunk_args(manifest_path, student, (10000, 2)), root / "never")
            fault = caught.exception
            # The fault names its global shard, local position and case (never the message), so the controller can
            # exclude that shard and relabel the rest.
            self.assertNotIn("424242", str(fault))
            self.assertEqual((fault.operation, fault.shard, fault.local, fault.case_id),
                             ("preflight", 10001, 0, second.case["case_id"]))
            self.assertIn("shard 10001 local 0", str(fault))
            self.assertTrue(fault.error_type.endswith("RuntimeError"))
            self.assertFalse((root / "never").exists())


def snapshot_reads(test, path: Path, replacement: bytes):
    """Count every open of ``path`` (``Path.read_bytes`` opens through ``Path.open``); after the first read, replace
    the file on disk with ``replacement`` (another valid manifest), so any second read would see other content."""
    reads = []
    original_open = Path.open
    target = path.resolve()

    def opened(self, *args, **kwargs):
        if Path(self).resolve() != target:
            return original_open(self, *args, **kwargs)
        reads.append(1)
        if len(reads) > 1:
            test.fail("the manifest was read twice")
        with original_open(self, *args, **kwargs) as handle:
            data = handle.read()
        with original_open(target, "wb") as handle:
            handle.write(replacement)
        return io.BytesIO(data) if isinstance(data, bytes) else io.StringIO(data)

    return patch.object(Path, "open", opened), reads


class SnapshotTests(unittest.TestCase):
    def test_run_cases_are_hashed_and_parsed_from_one_snapshot(self):
        with scratch() as directory:
            root = Path(directory)
            manifest_path = build_manifest(root)
            original = manifest_path.read_bytes()
            other = json.loads(original)
            other["identity"]["policy_sample"] = not other["identity"]["policy_sample"]
            patcher, reads = snapshot_reads(self, manifest_path, json.dumps(other).encode())
            with patcher:
                source = label.load_run_cases(manifest_path, 10000, 2, expected_epoch=EPOCH)
            self.assertEqual(len(reads), 1)
            self.assertEqual(source["sha256"], sha(original))
            self.assertEqual(source["data"], json.loads(original))
            self.assertEqual(len(source["shards"]), 2)
            # The trusted expectation is taken the same way.
            manifest_path.write_bytes(original)
            patcher, reads = snapshot_reads(self, manifest_path, json.dumps(other).encode())
            with patcher:
                expectation = label.run_cases_expectation(manifest_path, 10000, 2, expected_epoch=EPOCH)
            self.assertEqual((len(reads), expectation["run_cases_sha256"]), (1, sha(original)))

    def test_load_shard_accepts_verified_manifest_bytes(self):
        with scratch() as directory:
            root = Path(directory)
            manifest_path = build_manifest(root)
            raw = manifest_path.read_bytes()
            expected = run_cases.load_shard(manifest_path, "shard-010000", role="train", expected_epoch=EPOCH)
            manifest_path.unlink()  # the bytes are the manifest: the file is never read again
            given = run_cases.load_shard(manifest_path, "shard-010000",
                                         role="train", expected_epoch=EPOCH, manifest_bytes=raw)
            self.assertEqual([(case.case_id, case.record) for case in given],
                             [(case.case_id, case.record) for case in expected])
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.load_shard(manifest_path, "shard-010000",
                                     role="rs-eval", expected_epoch=EPOCH, manifest_bytes=raw)
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.load_shard(manifest_path, "shard-010000",
                                     role="train", expected_epoch=EPOCH, manifest_bytes=b"{not json")


EXTRA_SEED = 777_777_777_777


def add_extra_fields(manifest_path: Path) -> None:
    """Extra identity and rules fields carrying a seed, in an otherwise valid manifest."""
    data = json.loads(manifest_path.read_text())
    data["identity"]["run_seed"] = EXTRA_SEED
    data["identity"]["notes"] = {"reset_seed": EXTRA_SEED}
    data["rules"]["reset_seed_value"] = EXTRA_SEED
    manifest_path.write_text(json.dumps(data))


class PrivacyTests(unittest.TestCase):
    def test_manifest_extras_never_reach_outputs(self):
        with scratch() as directory:
            root = Path(directory)
            manifest_path = build_manifest(root)
            add_extra_fields(manifest_path)
            student = write_student(root, self)
            output = root / "chunk"
            with labelling():
                manifest = label.run_chunk(chunk_args(manifest_path, student, (10000, 2)), output)
            self.assertEqual(set(manifest["run_cases"]["identity"]), set(label.RUN_CASES_IDENTITY))
            for path in sorted(item for item in output.rglob("*") if item.is_file()):
                with self.subTest(file=str(path.relative_to(output))):
                    self.assertNotIn(str(EXTRA_SEED).encode(), path.read_bytes())
            # A malformed allowlisted field is refused, never copied.
            data = json.loads(manifest_path.read_text())
            data["identity"]["checkpoint_sha256"] = str(EXTRA_SEED)
            manifest_path.write_text(json.dumps(data))
            with labelling(), self.assertRaisesRegex(ValueError, "checkpoint_sha256") as caught:
                label.run_chunk(chunk_args(manifest_path, student, (10000, 2)), root / "never")
            self.assertNotIn(str(EXTRA_SEED), str(caught.exception))  # the refusal names the field, not its value
            self.assertFalse((root / "never").exists())

    def test_rows_hold_no_privileged_bytes(self):
        with scratch() as directory:
            root = Path(directory)
            manifest_path = build_manifest(root)
            student = write_student(root, self)
            output = root / "chunk"
            with labelling():
                label.run_chunk(chunk_args(manifest_path, student, (10000, 2)), output)
            loaded = label.load_run_cases(manifest_path, 10000, 2, expected_epoch=EPOCH)
            cases = [case for _, shard in loaded["shards"] for case in shard]
            records = {case.record for case in cases}
            reset_seeds = {case.environment_seed for case in cases}
            record_shas = {sha(record) for record in records}
            files = sorted(path for path in output.rglob("*") if path.is_file())
            self.assertTrue(any(path.name == "labels.npy" for path in files))
            rows = []
            for path in files:
                data = path.read_bytes()
                with self.subTest(file=str(path.relative_to(output))):
                    self.assertNotIn(RECORD_MARK, data)
                    self.assertNotIn(b"424242", data)
                    for record in records:
                        self.assertNotIn(record, data)
                    for digest in record_shas:
                        self.assertNotIn(digest.encode(), data)
                    document = json.loads(data)
                    numbers = set(json_ints(document))
                    self.assertFalse(numbers & reset_seeds, "a reset seed was written")
                    self.assertFalse(numbers & set(RUN_SEEDS), "a run seed was written")
                if path.name == "labels.npy":
                    rows.extend(document)
            self.assertTrue(rows)
            for row in rows:
                labels = row["labels"]
                shard, local = labels["case"]
                # labels.research_seed stays: the decision's own search seed, (fight seed * 1024 + step) mod 2**64.
                fight_seed = label.research_seed(SEED, shard, local)
                self.assertIn((labels["research_seed"] - fight_seed * label.FIGHT_CAP) % 2**64, range(label.FIGHT_CAP))
                self.assertRegex(labels["run_id"], r"^s3-c1/run-[0-9]{3}$")


if __name__ == "__main__":
    unittest.main()
