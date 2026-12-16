"""DISTILL-10X M2's native chain (``gated_tests_entry.py --distill-10x``; runtime container only).

The pinned S1 import and its receipt are copied into a temporary repository root (``epoch_import._TEST_ROOT``) with
its own registry and supervisor state (``tests.unit.test_native_registry._Registry``). On a tiny synthetic gym-1.2.9
dataset written under the live compact schema, with real torch and the pinned Gym:

1. S1 loads for warm start through ``distill_train_entry.warm_start``; resume of it is refused;
2. ``train_student(init=S1)`` runs 2 steps with ``eval_every`` 1 under ``s1b.toml``'s file pin: candidates are saved,
   then ``checkpoint-final`` (and ``checkpoint-best`` when another step is chosen) is published, each naming S1 as
   its warm-start parent;
3. before admission ``load_student`` and ``CheckpointPlayer`` refuse it;
4. its ``student`` entry is appended (``native_registry.student_evidence`` over a fixture host record of the training
   job, then ``append_student``). This exercises the loaders' admission route, not ``dx admit``'s job binding, which
   ``tests.unit.test_distill_10x`` covers;
5. after admission recipe evaluation's student mode (its real dependencies) and ``full_run_entry``'s combat student
   and search-student actors load it from the verified bytes, and every receipt equals the loaded checkpoint's
   ``checkpoint_sha256`` (and the chosen directory's digest, computed independently);
6. resume and warm start of it are refused, and a changed ``model.pt`` is refused, both by a fresh resolution and by an
   actor built from the receipt resolved before the change.

numpy, torch and the Gym are imported in ``setUp``, never at discovery. On the host the class skips; the gated runner
counts any skip as a failure, so the selector passes only where this test really runs.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from tests.unit import test_native_registry as registry_fixture

ROOT = Path(__file__).resolve().parents[2]
S1_RELATIVE = Path("artifacts/development/neural-combat/epoch-import/gym-1.2.9/s1")
S1B_CONFIG = Path("configs/neural/distill-gym-1.2.9/s1b.toml")
TRAIN_LANE = "dx2-train"
NAN = math.nan
# Per frame: (rows per group, label kind). A searched root (policy and value), a single legal action, an all-way tie,
# a refused root, a turn-cap prefix (policy only) and a searched root again. Groups the live schema lacks are ignored.
FRAMES = (
    ({"actions": [0, 1, 2, 3], "enemies": [0], "combat_cards": [0, 1]}, "searched"),
    ({"actions": [0], "enemies": [0], "relics": [0]}, "single"),
    ({"actions": [0, 1, 2], "enemies": [0], "combat_cards": [0]}, "tie"),
    ({"actions": [0, 1], "enemies": [0]}, "refused"),
    ({"actions": [0, 1, 2], "enemies": [0], "relics": [0, 1]}, "prefix"),
    ({"actions": [0, 1, 2, 3, 4], "enemies": [0], "combat_cards": [0, 1, 2]}, "searched"),
)


def _native_ready() -> bool:
    return os.environ.get("SPIRE_LEARN_RUN_NATIVE_INTEGRATION") == "1"


@unittest.skipUnless(_native_ready(), "requires the pinned Gym native runtime (gated_tests_entry.py --distill-10x)")
class Distill10xChainTests(registry_fixture._Registry):
    def setUp(self):
        try:
            import numpy
            import torch
        except ImportError:
            raise unittest.SkipTest("numpy and torch are only importable in the runtime container")
        source = ROOT / S1_RELATIVE
        # A missing input is a failure, never a skip.
        for name in ("summary.json", "epoch-import-receipt.json", "checkpoint-best/model.pt"):
            self.assertTrue((source / name).is_file(), f"missing native input {source / name}")
        super().setUp()  # the temporary root (_TEST_ROOT) and state, without the runner-output registry guard
        self.np, self.torch = numpy, torch
        from scripts.neural import cpu_budget as cb
        from scripts.neural import distill_train_entry as train_entry
        from scripts.neural import full_run_entry as full
        from scripts.neural import native_registry as nr
        from scripts.neural import recipe_eval_entry as recipe_eval
        from scripts.neural import student_eval_entry as student_eval
        from spire_learn.neural import checkpoint as checkpoint_module
        from spire_learn.neural import distill_data, distill_train
        from spire_learn.neural import epoch_import as ei
        from tests.neural import test_distill_data as shards

        shards._load_numpy_modules()
        self.cb, self.train_entry, self.full, self.nr = cb, train_entry, full, nr
        self.recipe_eval, self.student_eval, self.checkpoint_module = recipe_eval, student_eval, checkpoint_module
        self.data, self.train, self.ei, self.shards = distill_data, distill_train, ei, shards
        self.s1 = self.root / S1_RELATIVE
        self.s1.parent.mkdir(parents=True)
        shutil.copytree(source, self.s1)
        self.s1ck = ei.PINNED_IMPORTS["s1"]["target_checkpoint_sha256"]
        self.enterContext(patch.dict(full._CACHE))

    # -- fixtures --------------------------------------------------------------------------------------------------

    def config(self):
        """``s1b.toml`` as loaded (its file pin kept), at 2 steps of 8 rows, evaluated every step, with the identity's
        distill hash recomputed for those settings."""
        from spire_learn.neural.config import distill_config_hash, load_distill_config

        config = load_distill_config(ROOT / S1B_CONFIG)
        self.assertEqual(config.source_sha256, self.ei.S1B_CONFIG_SHA256)
        hyper = dataclasses.replace(config.distill, gradient_steps=2, batch_rows=8)
        identity = dataclasses.replace(config.identity, config_hashes={
            **dict(config.identity.config_hashes), "distill": distill_config_hash(hyper)})
        return dataclasses.replace(config, distill=hyper, identity=identity, eval_every=1)

    def decision_labels(self, frame, index: int, kind: str, *, shard: int, run: str):
        np = self.np
        legal = [int(action) for action in np.flatnonzero(np.frombuffer(frame.tensors["action_mask"].data, np.int8))]
        values = None
        choice, root, policy_ok = legal[0], "searched", False
        if kind in ("searched", "prefix"):
            values = [0.1 * ((action * 7 + index) % 5) - 0.2 for action in legal]
            if len(set(values)) == 1:
                values[-1] += 0.5
            choice, policy_ok = legal[int(np.argmax(values))], True
        elif kind == "tie":
            values = [0.25] * len(legal)
        elif kind == "single":
            root = "single_legal"
        elif kind == "refused":
            root, choice = "refused", -1
        value_ok = kind not in ("prefix", "refused")
        outcome = ("win", "death", "escaped")[index % 3] if value_ok else "none"
        return self.data.DecisionLabels(
            legal=legal, values=values, samples=32, choice=choice, played=legal[0], root=root, outcome=outcome,
            hp_kept=0.1 * index if value_ok else NAN, realised_v2=0.2 - 0.05 * index if value_ok else NAN,
            value_ok=value_ok, policy_ok=policy_ok, research_seed=index, case=(shard, index),
            run_id=f"{run}-{index % 2}", turn=index)

    def dataset(self, schema):
        """Two train shards and a validation shard of synthetic gym-1.2.9 frames (the live schema's)."""
        frames = [self.shards.build_frame(schema, index + 1, rows, {}) for index, (rows, _) in enumerate(FRAMES)]
        refs = {}
        for series, index, order, run in (("train", 20000, range(6), "run-a"), ("train", 20001, (5, 0, 2, 4), "run-b"),
                                          ("validation", 20036, (0, 2, 4, 5, 3), "run-v")):
            path = self.root / "shards" / f"{series}-{index}"
            path.parent.mkdir(exist_ok=True)
            writer = self.data.ShardWriter(path, schema, {"fixture": "distill-10x chain"})
            for frame in order:
                labels = self.decision_labels(frames[frame], frame, FRAMES[frame][1], shard=index, run=run)
                writer.add(frames[frame], labels)
            manifest = writer.close()
            refs.setdefault(series, []).append(self.train.ShardRef(series, index, path, manifest["rows"], "f" * 64))
        return self.train.Dataset(chunks=(), chunk_manifest_sha256={}, train=tuple(refs["train"]),
                                  validation=tuple(refs["validation"]))

    @contextlib.contextmanager
    def loads(self):
        """Every ``load_checkpoint`` call: (its ``expected_checkpoint_sha256``, the loaded ``checkpoint_sha256``)."""
        seen = []
        real = self.checkpoint_module.load_checkpoint

        def load(*args, **kwargs):
            loaded = real(*args, **kwargs)
            seen.append((kwargs.get("expected_checkpoint_sha256"), loaded.checkpoint_sha256))
            return loaded

        with patch.object(self.checkpoint_module, "load_checkpoint", load):
            yield seen

    def actor_schema(self):
        from spire_learn.neural.schema import parse_combat_descriptor

        return parse_combat_descriptor(self.full.compact_descriptor(), revision=self.full.GYM_REVISION)

    # -- the chain -------------------------------------------------------------------------------------------------

    def test_publication_admission_and_consumers(self):
        ei, full, nr, student_eval = self.ei, self.full, self.nr, self.student_eval
        from spire_learn.neural.checkpoint import identity_payload, load_checkpoint
        from spire_learn.neural.checkpoint_digest import checkpoint_sha256
        from spire_learn.neural.policy_player import CheckpointPlayer

        config = self.config()

        # 1. S1 loads for warm start (the pinned import's route); resume of it is refused.
        with self.loads() as loaded:
            init = self.train_entry.warm_start(str(self.s1), config)
        self.assertEqual((init.checkpoint_sha256, init.path), (self.s1ck, str(self.s1)))
        self.assertEqual(init.training_summary_sha256, ei.PINNED_IMPORTS["s1"]["target_summary_sha256"])
        self.assertEqual(loaded, [(self.s1ck, self.s1ck)])
        with self.assertRaises(ei.NativeTrustError):
            student_eval.load_student(str(self.s1), identity_payload(config.identity), purpose="resume")
        with self.assertRaises(ei.NativeTrustError):
            load_checkpoint(f"{self.s1}/checkpoint-best", config.identity, purpose="resume", device="cpu")

        # 2. Two steps from S1, evaluated every step: candidates, then the published checkpoints.
        schema = self.train_entry.load_schema(config, None)
        dataset = self.dataset(schema)
        saved, summaries = [], []
        real_save = self.train._save

        def save(path, **kwargs):
            saved.append((Path(path).relative_to(Path(path).parents[1]).as_posix(), kwargs["parent_checkpoint"]))
            return real_save(path, **kwargs)

        def build(output: Path) -> None:
            with patch.object(self.train, "_save", save):
                summary = self.train.train_student(
                    config, schema, dataset, output, device="cpu", log_every=1, init=init,
                    provenance={"dataset_manifest_sha256": registry_fixture.DATASET_SHA})
            self.train_entry._write_summary(output, summary)
            summaries.append(summary)

        jid, _ = self.job("distill-train", scope="production", lane=TRAIN_LANE, build=build, entry_args=[
            "--config", str(self.root / S1B_CONFIG), "--output", f"{self.cb.JOB_DIR_TOKEN}/train"])
        output = self.cb.entry_output_path(self.header, "distill-train", TRAIN_LANE, jid)
        (summary,) = summaries
        parent = {"sha256": self.s1ck, "purpose": "warm_start"}
        self.assertEqual(saved, [("candidates/step-00000001", parent), ("candidates/step-00000002", parent)])
        self.assertEqual(summary["status"], "complete")
        self.assertEqual([item["step"] for item in summary["evaluations"]], [1, 2])
        self.assertEqual(summary["init_student"], {"path": str(self.s1), "checkpoint_sha256": self.s1ck,
                                                   "training_summary_sha256": init.training_summary_sha256})
        self.assertEqual(summary["run_metadata"]["config_file_sha256"], ei.S1B_CONFIG_SHA256)
        chosen = Path(summary["chosen"]["checkpoint"]).name
        self.assertEqual(chosen, "checkpoint-final" if summary["chosen"]["step"] == 2 else "checkpoint-best")
        self.assertFalse((output / "candidates").exists())
        published = sorted(path.name for path in output.iterdir() if path.is_dir())
        self.assertEqual(published, sorted({"checkpoint-final", chosen}))
        for name in published:
            metadata = json.loads((output / name / "metadata.json").read_text())
            self.assertEqual(metadata["parent_checkpoint"], parent, name)
        digest = checkpoint_sha256(output / chosen)  # computed here, independently of every reader

        # 3. Before admission: the student loader and the actor refuse it.
        declared = student_eval.check_template(full.STUDENT_TEMPLATE, {"gym_revision": full.GYM_REVISION,
                                                                       "gpu_wait": {}})
        identity, model_config = full.student_model()
        actor_schema = self.actor_schema()
        with self.assertRaises(ei.NativeTrustError):
            student_eval.load_student(str(output), declared)
        with self.assertRaises(ei.NativeTrustError):
            CheckpointPlayer(f"{output}/{chosen}", actor_schema, seed=0, model_config=model_config,
                             expected_identity=identity, deterministic=True,
                             expected_checkpoint_sha256=digest["sha256"])
        self.assertEqual(ei.registry_entries("gym-1.2.9"), ())

        # 4. Its student entry: the evidence over the fixture host record, then the append.
        fields = nr.student_evidence(job=jid, g_run=registry_fixture.G_RUN, config_sha=ei.S1B_CONFIG_SHA256,
                                     dataset_sha=registry_fixture.DATASET_SHA)
        self.assertEqual(self.root / fields["path"], output)
        self.assertEqual(fields["parent_sha256"], self.s1ck)
        self.assertEqual(nr.append_student(fields), 1)

        # 5. After admission: every consumer loads the verified bytes, and its receipt is the loaded digest.
        admission = {"route": "admitted", "seq": 1, "scope": "production"}
        with self.loads() as loaded:
            deps = self.recipe_eval._default_dependencies()
            record = deps["resolve_student"](str(output))
            recipe_identity, recipe_model = deps["student_model"]()
            recipe_player = deps["make_player"](record["checkpoint"], actor_schema, recipe_identity, recipe_model,
                                                record["checkpoint_sha256"])
        self.assertEqual((record["checkpoint"], record["checkpoint_digest"], record["admission"]),
                         (f"{output}/{chosen}", digest, admission))
        self.assertEqual(self.recipe_eval._student_provenance(record)["checkpoint_sha256"], digest["sha256"])
        self.assertEqual(loaded, [(digest["sha256"], digest["sha256"])])

        with self.loads() as loaded:
            student = full.resolve_student(str(output))
            context = full.PlayContext(
                player_kind="student", teacher=None, checkpoint=student["checkpoint"], mapping=None,
                priority_path=str(full._ROOT / full.PRIORITY_PATH), gym_revision=full.GYM_REVISION,
                student_template=str(full.STUDENT_TEMPLATE), checkpoint_sha256=student["checkpoint_sha256"],
                search_player=f"student:{output}", search_kinds=("elite", "boss"),
                search_checkpoint=student["checkpoint"], search_checkpoint_sha256=student["checkpoint_sha256"])
            combat = full._checkpoint_actor("student", context.checkpoint, context.checkpoint_sha256, context,
                                            actor_schema)
            search = full._search_actor(context)
        self.assertEqual((student["checkpoint_digest"], student["admission"]), (digest, admission))
        self.assertEqual(loaded, [(digest["sha256"], digest["sha256"])] * 2)
        # The loaded weights play: each actor picks a legal action of a live-schema frame.
        frame = self.shards.build_frame(actor_schema, 99, FRAMES[0][0], {})
        legal = [int(action) for action in
                 self.np.flatnonzero(self.np.frombuffer(frame.tensors["action_mask"].data, self.np.int8))]
        for player in (recipe_player, combat, search):
            self.assertIn(player.act(frame, legal), legal)

        # 6. An admitted student is for evaluation only, and only with its admitted bytes.
        with self.assertRaises(ei.NativeTrustError):
            student_eval.load_student(str(output), declared, purpose="resume")
        with self.assertRaises(ei.NativeTrustError):
            load_checkpoint(f"{output}/{chosen}", config.identity, purpose="resume", device="cpu")
        with self.assertRaises(ei.NativeTrustError):
            self.train_entry.warm_start(str(output), config)
        resolved = full.resolve_student(str(output))  # the parent's receipt, taken before the change
        model = output / chosen / "model.pt"
        data = model.read_bytes()
        model.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaises(ei.NativeTrustError):
            full._checkpoint_actor("student", resolved["checkpoint"], resolved["checkpoint_sha256"], context,
                                   actor_schema)
        with self.assertRaises(ei.NativeTrustError):
            full.resolve_student(str(output))
        with self.assertRaises(ei.NativeTrustError):
            self.recipe_eval._default_dependencies()["resolve_student"](str(output))


if __name__ == "__main__":
    unittest.main()
