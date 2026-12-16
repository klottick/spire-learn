"""The dataset revision policy (epoch drop-ins) and the stage-3 student config (stdlib only).

The shard-level policy (``ShardSet``/``verify_dataset`` on real shard files) needs numpy and is in
``tests.neural.test_distill_train`` (``gated_tests_entry.py --distill-train``).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
import tempfile
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from spire_learn.neural import config as config_module
from spire_learn.neural.config import (
    DistillHyperparameters, distill_config_hash, load_distill_config, model_config_hash,
)
from spire_learn.neural.distill_train import (
    DistillError, build_dataset_manifest, discover_dataset, observation_matches, open_dataset,
)
from spire_learn.neural.gym_contracts import supported_contracts
from scripts.neural import distill_train_entry as entry

ROOT = Path(__file__).resolve().parents[2]
V125 = "731fca0e0341d80e7cf08a8be7a03be1fa32c3f1"
V128 = "6062571f6023f14ba64276776e4a65f5967a0189"
ACCEPTED = (V125, V128)
# Another registered gym-1.2.4 release (v1.2.4): in the epoch, but not listed.
V124 = "673eb8f220023b0c95401bbf96bec814a359457b"
COMPACT = "49cd162afb9710bc6a27ed78eb6ef6dd84af83ae20317e0fffb106b5963ec3e8"
SCHEMA_ID = "spire-gym-standard-combat-compact-v1"
DIGEST = "ab" * 32
S1 = ROOT / "configs/neural/distill-gym-1.2.5/s1-pilot.toml"
S3 = ROOT / "configs/neural/distill-gym-1.2.8/s3-c1.toml"
# Task 8's values: round(17120 * 2067151 / 1460864) and distill_config_hash with them.
S3_STEPS = 24225
S3_DISTILL_HASH = "07d9300fb03c6828a52a20a18bcc526481e05b9c8e985d5753d67b64a5b6ce85"


def observation(revision: str, **changes) -> dict[str, str]:
    return {"schema_id": SCHEMA_ID, "schema_fingerprint": COMPACT, "descriptor_digest": DIGEST,
            "gym_revision": revision, **changes}


def live_schema(revision: str = V128):
    return SimpleNamespace(schema_id=SCHEMA_ID, schema_fingerprint=COMPACT, descriptor_digest=DIGEST,
                           gym_revision=revision)


def write_chunk(root: Path, first: int, count: int, observed: dict, *, rows: int = 3,
                validation_rows: int = 1) -> Path:
    """A fake finished chunk recording ``observed``: manifests only (discovery never opens arrays)."""
    chunk = root / f"chunk-{first}"
    shards = {"train": {}, "validation": {}}
    for series, number in (("train", rows), ("validation", validation_rows)):
        for index in range(first, first + count):
            name = f"shard-{index:06d}"
            path = chunk / series / name
            path.mkdir(parents=True)
            (path / "manifest.json").write_text(json.dumps({"rows": number, "files": {},
                                                            "observation": observed}))
            digest = hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
            shards[series][name] = {"manifest_sha256": digest, "rows": number}
    (chunk / "chunk-manifest.json").write_text(json.dumps({
        "schema": "spire-learn-distill-label-chunk-v1", "first_shard": first, "shard_count": count,
        "observation": observed, "shards": shards}))
    return chunk


class ChunkReceiptTests(unittest.TestCase):
    """DISTILL-10X M2 Task 6 fix round 1: the trainer's receipt names exactly the chunk manifests it parsed, and those
    are the bytes the dataset manifest names."""

    def setUp(self):
        scratch = Path.home() / "scratch" / "spire-learn" / "tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch, prefix="distill-receipt-")
        self.folder = Path(self.temp.name).resolve()

    def tearDown(self):
        self.temp.cleanup()

    def test_discovery_parses_the_bytes_the_dataset_manifest_names(self):
        from spire_learn.neural import distill_train

        chunks = [write_chunk(self.folder, 1000, 1, observation(V128)),
                  write_chunk(self.folder, 1001, 1, observation(V128))]
        path = self.folder / "dataset.json"
        manifest = build_dataset_manifest(chunks, relative_to=self.folder)
        path.write_text(json.dumps(manifest))
        named = {str(chunk): item["chunk_manifest_sha256"] for chunk, item in zip(chunks, manifest["chunks"])}
        self.assertEqual(open_dataset(path).identity()["chunk_manifest_sha256"], named)
        # A valid replacement chunk manifest appearing after the dataset manifest's check is refused at discovery.
        target = chunks[0] / "chunk-manifest.json"
        original = target.read_bytes()
        replacement = json.dumps({**json.loads(original), "note": "a replacement"}).encode()
        real = distill_train._read_dataset_manifest

        def swapped(*args, **kwargs):
            result = real(*args, **kwargs)
            target.write_bytes(replacement)
            return result

        with patch.object(distill_train, "_read_dataset_manifest", swapped), \
                self.assertRaisesRegex(DistillError, "differs from the dataset manifest"):
            open_dataset(path)
        target.write_bytes(original)
        with self.assertRaisesRegex(DistillError, "differs from the dataset manifest"):
            discover_dataset(chunks, expected_chunk_sha256={**named, str(chunks[1]): "0" * 64})
        self.assertEqual(discover_dataset(chunks).chunk_manifest_sha256, named)  # no expectation: as before


class RevisionPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_read_dataset_revision_policy(self):
        old = write_chunk(self.folder, 1000, 2, observation(V125), rows=3, validation_rows=1)
        new = write_chunk(self.folder, 10000, 1, observation(V128), rows=5, validation_rows=2)
        path = self.folder / "dataset.json"
        path.write_text(json.dumps(build_dataset_manifest([old, new], relative_to=self.folder)))
        dataset = open_dataset(path, accepted_gym_revisions=ACCEPTED)
        self.assertEqual([(ref.index, ref.gym_revision) for ref in dataset.train],
                         [(1000, V125), (1001, V125), (10000, V128)])
        self.assertEqual([ref.gym_revision for ref in dataset.validation], [V125, V125, V128])
        identity = dataset.identity()
        # Sorted by revision string (6062571f... before 731fca0e...).
        self.assertEqual(identity["rows_by_gym_revision"], [
            {"gym_revision": V128, "train": 5, "validation": 2},
            {"gym_revision": V125, "train": 6, "validation": 2}])
        self.assertEqual((identity["train_rows"], identity["validation_rows"]), (11, 4))
        self.assertEqual(discover_dataset([old, new], accepted_gym_revisions=ACCEPTED).train, dataset.train)
        # The live (v1.2.8) schema accepts every chunk under the policy.
        entry.check_observation(dataset, live_schema(V128), ACCEPTED)
        self.assertTrue(observation_matches(observation(V125), live_schema(V128), ACCEPTED))

        # An unlisted revision, even one in the same rules epoch, is refused at discovery and live.
        unlisted = write_chunk(self.folder / "unlisted", 2000, 1, observation(V124))
        with self.assertRaisesRegex(DistillError, "not an accepted Gym revision"):
            discover_dataset([old, unlisted], accepted_gym_revisions=ACCEPTED)
        self.assertFalse(observation_matches(observation(V124), live_schema(V128), ACCEPTED))
        # A fingerprint, descriptor digest or schema ID mismatch is refused whatever the revision.
        for field, value in (("schema_fingerprint", "cd" * 32), ("descriptor_digest", "ef" * 32),
                             ("schema_id", "spire-gym-standard-combat-v1")):
            with self.subTest(field=field):
                odd = write_chunk(self.folder / field, 3000, 1, observation(V128, **{field: value}))
                with self.assertRaisesRegex(DistillError, "different observation schemas"):
                    discover_dataset([old, odd], accepted_gym_revisions=ACCEPTED)
                alone = discover_dataset([odd], accepted_gym_revisions=ACCEPTED)
                with self.assertRaisesRegex(ValueError, "different observation schema"):
                    entry.check_observation(alone, live_schema(V128), ACCEPTED)
                self.assertFalse(observation_matches(observation(V128, **{field: value}), live_schema(V128),
                                                     ACCEPTED))
        # An extra or missing observation key is refused.
        self.assertFalse(observation_matches({**observation(V125), "extra": "x"}, live_schema(V128), ACCEPTED))
        partial = observation(V125)
        del partial["descriptor_digest"]
        self.assertFalse(observation_matches(partial, live_schema(V128), ACCEPTED))
        self.assertFalse(observation_matches(None, live_schema(V128), ACCEPTED))
        # The live schema's own revision must be listed: a policy never excludes the build it runs on.
        with self.assertRaisesRegex(DistillError, "live Gym revision"):
            observation_matches(observation(V125), live_schema(V124), ACCEPTED)
        with self.assertRaisesRegex(DistillError, "live Gym revision"):
            entry.check_observation(dataset, live_schema(V124), ACCEPTED)
        # A malformed policy is refused.
        for bad in ((), [V125, V128], (V125, V125), (V125, 7)):
            with self.subTest(policy=bad), self.assertRaises(DistillError):
                discover_dataset([old], accepted_gym_revisions=bad)

    def test_default_is_exact(self):
        old = write_chunk(self.folder, 1000, 1, observation(V125))
        same = write_chunk(self.folder, 1001, 1, observation(V125))
        new = write_chunk(self.folder, 10000, 1, observation(V128))
        # Same-revision chunks load as before; mixed revisions are refused, as before.
        dataset = discover_dataset([old, same])
        self.assertEqual([ref.gym_revision for ref in dataset.train], [V125, V125])
        with self.assertRaisesRegex(DistillError, "different observation schemas"):
            discover_dataset([old, new])
        path = self.folder / "dataset.json"
        path.write_text(json.dumps(build_dataset_manifest([old, new], relative_to=self.folder)))
        with self.assertRaisesRegex(DistillError, "different observation schemas"):
            open_dataset(path)
        # The live schema must equal every chunk exactly, revision included.
        entry.check_observation(dataset, live_schema(V125))
        with self.assertRaisesRegex(ValueError, "different observation schema"):
            entry.check_observation(dataset, live_schema(V128))
        self.assertTrue(observation_matches(observation(V125), live_schema(V125)))
        self.assertFalse(observation_matches(observation(V125), live_schema(V128)))
        self.assertFalse(observation_matches(observation(V125), live_schema(V128), None))
        # A config without accepted_gym_revisions has no policy; its hashes are unchanged.
        config = load_distill_config(S1)
        self.assertIsNone(config.accepted_gym_revisions)
        self.assertEqual(config.config_sha256, "977cf084d4b79f5ddc08667e9cf0dc27f472fbe0710fcb7e60770f973bd55525")
        self.assertEqual(config.identity.config_hashes["distill"],
                         "38d0f40c84a3dcfb9a3bea2c4254ae25ccc697b5bb756561c3e76bd89798bee2")
        # Chunks that record no revision (older fixtures) still discover under the default.
        legacy = write_chunk(self.folder / "legacy", 4000, 1, {"schema_fingerprint": COMPACT})
        self.assertIsNone(discover_dataset([legacy]).train[0].gym_revision)
        self.assertEqual(discover_dataset([legacy]).identity()["rows_by_gym_revision"],
                         [{"gym_revision": None, "train": 3, "validation": 1}])


def s3_text(*, steps: int | None = None, digest: str | None = None, accepted: str | None = None) -> str:
    """s3-c1.toml in its pre-Task-8 placeholder state (steps 0, hash TASK-8-PLACEHOLDER), with the
    placeholders optionally filled; the output root made absolute for a copy."""
    text, count = re.subn(r"^gradient_steps = \d+", "gradient_steps = 0", S3.read_text(), count=1, flags=re.M)
    text, hashes = re.subn(r'^distill = "[0-9a-f]{64}"', 'distill = "TASK-8-PLACEHOLDER"', text, count=1,
                           flags=re.M)
    if (count, hashes) != (1, 1):
        raise AssertionError("s3-c1.toml no longer has one gradient_steps and one distill hash line")
    root = ROOT / "artifacts/development/neural-combat/distill/train/s3-c1"
    text = text.replace('output_root = "../../../artifacts/development/neural-combat/distill/train/s3-c1"',
                        f'output_root = "{root}"', 1)
    if steps is not None:
        text = text.replace("gradient_steps = 0 ", f"gradient_steps = {steps} ", 1)
    if digest is not None:
        text = text.replace('distill = "TASK-8-PLACEHOLDER"', f'distill = "{digest}"', 1)
    if accepted is not None:
        start = text.index("accepted_gym_revisions = ")
        end = text.index("]", start) + 1
        text = text[:start] + f"accepted_gym_revisions = {accepted}" + text[end:]
    return text


def hyper(steps: int) -> DistillHyperparameters:
    return DistillHyperparameters(tau=0.021474358974358898, learning_rate=0.0003, batch_rows=512,
                                  gradient_steps=steps, data_fraction=1.0)


class StageThreeConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def load(self, text: str):
        path = self.folder / "s3-c1.toml"
        path.write_text(text)
        return load_distill_config(path)

    def test_s3_config_refuses_placeholder(self):
        # A placeholder copy (both placeholders), only the steps, only the hash, or a mismatched pair refuses.
        steps, mismatch = "gradient_steps must be a positive integer", "hash disagrees with the authored"
        filled = distill_config_hash(hyper(17200))
        for name, text, reason in (("both", s3_text(), steps), ("steps only", s3_text(steps=17200), mismatch),
                                   ("hash only", s3_text(digest=filled), steps),
                                   ("disagree", s3_text(steps=17201, digest=filled), mismatch)):
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, reason):
                self.load(text)
        config = self.load(s3_text(steps=17200, digest=filled))
        self.assertEqual(config.environment_revision, V128)
        self.assertEqual(config.accepted_gym_revisions, ACCEPTED)
        self.assertEqual(config.distill, hyper(17200))
        self.assertEqual(config.seed, 1)
        self.assertEqual(config.output_root, (ROOT / "artifacts/development/neural-combat/distill/train/s3-c1"))
        s1 = load_distill_config(S1)
        self.assertEqual(config.model, s1.model)
        self.assertEqual(config.identity.config_hashes["model"], model_config_hash(s1.model))
        self.assertEqual((config.standard_view_preset, config.standard_view_fingerprint, config.device,
                          config.runtime_gpu_uuid, config.eval_every),
                         (s1.standard_view_preset, s1.standard_view_fingerprint, s1.device,
                          s1.runtime_gpu_uuid, s1.eval_every))

    def test_s3_config_differs_from_s1_only_where_the_brief_lists(self):
        s1 = tomllib.loads(S1.read_text())
        s3 = tomllib.loads(S3.read_text())
        self.assertEqual(s3["output_root"], "../../../artifacts/development/neural-combat/distill/train/s3-c1")
        self.assertEqual(s3["environment"]["gym_revision"], V128)
        self.assertEqual(s3["environment"]["accepted_gym_revisions"], list(ACCEPTED))
        self.assertEqual(s3["distill"]["gradient_steps"], S3_STEPS)
        self.assertEqual(s3["identity"]["config_hashes"]["distill"], S3_DISTILL_HASH)
        for table, key in (("", "output_root"), ("environment", "gym_revision"),
                           ("environment", "accepted_gym_revisions"), ("distill", "gradient_steps")):
            for document in (s1, s3):
                (document[table] if table else document).pop(key, None)
        for document in (s1, s3):
            document["identity"]["config_hashes"].pop("distill")
        self.assertEqual(s3, s1)

    def test_committed_s3_config_loads_with_task_8_values(self):
        config = load_distill_config(S3)
        self.assertEqual(config.distill.gradient_steps, S3_STEPS)
        self.assertEqual(S3_STEPS, round(17120 * 2_067_151 / 1_460_864))
        self.assertEqual(config.identity.config_hashes["distill"], distill_config_hash(config.distill))
        self.assertEqual(config.identity.config_hashes["distill"], S3_DISTILL_HASH)
        self.assertEqual(config.distill, hyper(S3_STEPS))
        self.assertEqual((config.environment_revision, config.accepted_gym_revisions, config.seed), (V128, ACCEPTED, 1))

    def test_accepted_gym_revisions_validation(self):
        filled = distill_config_hash(hyper(17200))
        epoch_120 = next(contract.source_revision for contract in supported_contracts()
                         if contract.rules_epoch == "gym-1.2.0")
        refusals = {
            "empty": ("[]", "non-empty list"),
            "not a list": (f'"{V128}"', "non-empty list"),
            "omits the configured revision": (f'["{V125}"]', "must include environment.gym_revision"),
            "duplicate": (f'["{V125}", "{V128}", "{V125}"]', "twice"),
            "unregistered": (f'["{V128}", "{"0" * 40}"]', "unsupported Gym revision"),
            "another rules epoch": (f'["{V128}", "{epoch_120}"]', "not in the rules epoch"),
            "not a string": (f'["{V128}", 7]', "non-empty list"),
        }
        for name, (accepted, reason) in refusals.items():
            with self.subTest(refusal=name), self.assertRaisesRegex(ValueError, reason):
                self.load(s3_text(steps=17200, digest=filled, accepted=accepted))
        # A listed release whose compact view fingerprint differs is refused (no such release is registered).
        real = config_module.contract_for_revision

        def contract(revision):
            found = real(revision)
            if revision != V125:
                return found
            fingerprints = {**found.standard_compact_fingerprints, "standard-combat-compact-v1": "0" * 64}
            return SimpleNamespace(standard_compact_fingerprints=fingerprints)

        with patch.object(config_module, "contract_for_revision", contract), \
                self.assertRaisesRegex(ValueError, "different compact view fingerprint"):
            self.load(s3_text(steps=17200, digest=filled))
        # Only the configured revision is the same as exact matching, and is kept as written.
        alone = self.load(s3_text(steps=17200, digest=filled, accepted=f'["{V128}"]'))
        self.assertEqual(alone.accepted_gym_revisions, (V128,))


if __name__ == "__main__":
    unittest.main()
