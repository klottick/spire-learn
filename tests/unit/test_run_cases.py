"""Run-sourced recipe manifests, training shards and the RS-256 panel (stage 3, Task 4).

Chunks are fakes with Task 2's published layout (``summary.json``, ``records/<run_id>.record``,
``fight_starts.jsonl``); nothing here imports the Gym.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest import mock

from spire_learn.neural import run_cases
from spire_learn.neural.cases import environment_seed_for
from spire_learn.neural.gym_contracts import GYM_V1_2_8_CONTRACT, PINNED_CONTRACT, EpochMismatchError
from spire_learn.neural.run_recipes import recipe_entry_id

# Recipe source chunks are recorded on the pinned Gym (gym_contracts.PINNED_CONTRACT).
GYM = PINNED_CONTRACT.source_revision
RULES_ID = PINNED_CONTRACT.standard_rules_id
EPOCH = PINNED_CONTRACT.rules_epoch  # the epoch manifests are built in and loaded under
MIB = 2**20
CHECKPOINT = "c" * 64
POLICY = "d" * 64
STUDENT = "e" * 64


def scratch():
    root = Path(os.environ.get("TMPDIR") or Path.home() / "scratch" / "spire-learn")
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=root)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_record(tag: str, *, split: str = "train", size: int = 0, rules_id: str = RULES_ID) -> bytes:
    """A fake record (``"seed": 424242`` marks privileged content) whose SHA puts its run in ``split``.

    Like a Gym run record it carries a top-level ``rules_id``, the pinned Standard rules unless given."""
    for salt in range(10_000):
        head = json.dumps({"rules_id": rules_id, "seed": 424242, "steps": [0, 1], "tag": tag,
                           "salt": salt}).encode()
        record = head + b" " * max(0, size - len(head))
        is_validation = hashlib.sha256(b"s3-val:" + sha(record).encode()).digest()[0] < 13
        if is_validation == (split == "validation"):
            return record
    raise AssertionError("no salt found")


def default_fights(index: int) -> list[dict]:
    return [{"kind": "hallway", "act": 2}, {"kind": "elite", "act": 1}, {"kind": "event", "act": 1}]


def write_chunk(root: Path, name: str, *, first: int, count: int, panel: str = "stage2-train",
                round_index: int | None = 33, seed: int | None = None, record_replay: bool = True,
                fights=default_fights, splits=None, record_size: int = 0, gym: str = GYM,
                policy: str = POLICY, student: str = STUDENT, checkpoint: str = CHECKPOINT,
                summary: bool = True, rules_id: str = RULES_ID, sample: bool = False, smoke: bool = False) -> Path:
    """One successful recording chunk (``summary=False``: a faulted one, which publishes no summary)."""
    chunk = root / name
    (chunk / "records").mkdir(parents=True)
    partition = "train" if panel == "stage2-train" else "selection"
    if seed is None:
        seed = run_cases.S2_TRAIN_SEED if panel == "stage2-train" else run_cases.R3_SEED
    records, rows, classes, sizes = {}, [], Counter(), []
    for index in range(first, first + count):
        run_id = f"run-{index:03d}"
        split = splits(index) if splits else "train"
        record = make_record(f"{name}:{run_id}", split=split, size=record_size, rules_id=rules_id)
        (chunk / "records" / f"{run_id}.record").write_bytes(record)
        records[run_id] = sha(record)
        sizes.append(len(record))
        for number, fight in enumerate(fights(index)):
            case_id = f"{run_id}/fight-{number:03d}"
            start_class = fight.get("start_class", "supported")
            classes[start_class] += 1
            rows.append({"case_id": case_id, "entry_id": recipe_entry_id(case_id), "run_id": run_id,
                         "record_sha256": sha(record), "steps": 10 * number + 3, "act": fight["act"],
                         "floor": 3 * number + 1, "boss": fight["kind"] == "boss", "kind": fight["kind"],
                         "encounter": None if start_class == "censored" else fight.get("encounter", "cultist"),
                         "partition": partition,
                         "start_class": start_class})
    (chunk / "fight_starts.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    panel_block = {"name": panel, "identity": "f" * 64, "size": 65536 if panel == "stage2-train" else 256}
    if panel == "stage2-train":
        panel_block.update(partition="train", round=round_index, replica=200)
    provenance = {
        "schema": "spire-learn-full-run-v1", "gym_revision": gym, "learner": {"revision": "a" * 40, "dirty": False},
        "combat_player": "student", "checkpoint": {"sha256": checkpoint, "files": {}},
        "student": {"training_summary_sha256": student}, "noncombat_player": {"kind": "stage2", "policy": "/p", "sample": sample},
        "stage2": {"policy_summary_sha256": policy}, "panel": panel_block, "smoke": smoke, "partition": partition,
        "runs": [first, count], "run_seeds": [10**12 + 77 + index for index in range(count)], "seed": seed,
        "character": "ironclad", "ascension": 20, "record_replay": record_replay,
        "records": dict(sorted(records.items())) if record_replay else None}
    aggregates = {"runs": count, "start_classes": {key: classes.get(key, 0) for key in
                                                    ("supported", "unsupported_boundary", "incompatible_replay",
                                                     "censored")},
                  "record_bytes": {"total": sum(sizes), "max": max(sizes), "records": count}}
    if summary:
        (chunk / "summary.json").write_text(json.dumps({"schema": "spire-learn-full-run-v1",
                                                        "aggregates": aggregates, "provenance": provenance}))
    return chunk


def manifest_of(out: Path) -> dict:
    return json.loads((out / "manifest.json").read_text())


def all_cases(out: Path, role: str = "train") -> list:
    return [case for shard in manifest_of(out)["shards"] for case in run_cases.load_shard(
        out / "manifest.json", shard["name"], role=role, expected_epoch=EPOCH)]


class SelectionTests(unittest.TestCase):
    def test_select_fights_rule(self):
        rows = []
        for index in range(800):
            for number, (kind, act, start_class) in enumerate([
                    ("hallway", 1, "supported"), ("hallway", 2, "supported"), ("elite", 1, "supported"),
                    ("event", 1, "supported"), ("boss", 1, "supported"), ("other", 1, "supported"),
                    ("hallway", 3, "unsupported_boundary"), ("elite", 2, "incompatible_replay"),
                    ("boss", 3, "censored")]):
                rows.append({"case_id": f"run-{index:03d}/fight-{number:03d}", "kind": kind, "act": act,
                             "start_class": start_class})
        chosen = run_cases.select_fights(rows)
        self.assertTrue(all(row["start_class"] == "supported" for row in chosen))
        ids = {row["case_id"] for row in chosen}
        act1_hallways = [row for row in rows if row["kind"] == "hallway" and row["act"] == 1]
        for row in rows:
            if row["start_class"] != "supported":
                self.assertNotIn(row["case_id"], ids)
            elif row["kind"] == "hallway" and row["act"] == 1:
                keep = hashlib.sha256(("s3-hallway:" + row["case_id"]).encode()).digest()[0] < 64
                self.assertEqual(row["case_id"] in ids, keep)
            else:
                self.assertIn(row["case_id"], ids)  # events, elites, bosses and later hallways are kept in full
        kept = sum(row["case_id"] in ids for row in act1_hallways)
        self.assertTrue(0.20 < kept / len(act1_hallways) < 0.30, kept)
        # Input order is kept and the rows are copies.
        self.assertEqual([row["case_id"] for row in chosen],
                         [row["case_id"] for row in rows if row["case_id"] in ids])
        chosen[0]["kind"] = "changed"
        self.assertNotEqual(rows[0]["kind"], "changed")

    def test_validation_split_by_record(self):
        with scratch() as directory:
            root = Path(directory)
            splits = lambda index: "validation" if index % 4 == 0 else "train"  # noqa: E731
            chunk = write_chunk(root, "c0", first=0, count=40, splits=splits)
            manifest = run_cases.build_train_shards([chunk], cycle=1, out=root / "out")
            records = json.loads((chunk / "summary.json").read_text())["provenance"]["records"]
            for run_id, digest in records.items():
                self.assertEqual(run_cases.validation_split(digest), splits(int(run_id[4:])))
            seen = {}
            shard_splits = [shard["split"] for shard in manifest["shards"]]
            self.assertEqual(shard_splits, sorted(shard_splits))  # train shards first, then validation shards
            for shard in manifest["shards"]:
                annotations = json.loads((root / "out" / "shards" / shard["name"] / "annotations.json").read_text())
                for entry_id, note in annotations.items():
                    expected = run_cases.validation_split(records[note["run_id"]])
                    self.assertEqual(shard["split"], expected)
                    seen.setdefault(note["run_id"], set()).add(shard["split"])
            self.assertEqual(len(seen), 40)
            self.assertTrue(all(len(value) == 1 for value in seen.values()))  # a run's fights stay in one split
            self.assertEqual(manifest["counts"]["runs"], {"train": 30, "validation": 10})
            self.assertEqual(manifest["counts"]["fights"]["by_split"], {"train": 90, "validation": 30})
            cohorts = {case.cohort for case in all_cases(root / "out")}
            self.assertEqual(cohorts, {"s3-train", "s3-validation"})


class TrainManifestTests(unittest.TestCase):
    def test_manifest_roles_and_binding(self):
        with scratch() as directory:
            root = Path(directory)
            good = write_chunk(root, "good", first=0, count=4)
            selection = write_chunk(root, "selection", first=0, count=4, panel="selection-256", round_index=None)
            wrong_round = write_chunk(root, "round34", first=4, count=4, round_index=34)
            overlap = write_chunk(root, "overlap", first=2, count=4)
            unrecorded = write_chunk(root, "unrecorded", first=8, count=4, record_replay=False)
            wrong_seed = write_chunk(root, "seed", first=8, count=4, seed=7)
            other_gym = write_chunk(root, "gym", first=8, count=4, gym="731fca0e0341d80e7cf08a8be7a03be1fa32c3f1")
            old_epoch = write_chunk(root, "gym-1.2.8", first=8, count=4, gym="6062571f6023f14ba64276776e4a65f5967a0189")
            other_student = write_chunk(root, "student", first=8, count=4, student="9" * 64)
            for name, chunks in (("selection chunk", [good, selection]), ("wrong round", [wrong_round]),
                                 ("duplicate run indices", [good, overlap]), ("not recorded", [unrecorded]),
                                 ("wrong research seed", [wrong_seed]), ("another Gym", [other_gym]),
                                 ("the gym-1.2.4 epoch", [old_epoch]),
                                 ("mixed players", [good, other_student]), ("same chunk twice", [good, good])):
                with self.subTest(name), self.assertRaises(run_cases.RunCasesError):
                    run_cases.build_train_shards(chunks, cycle=1, out=root / f"out-{name.replace(' ', '-')}")
                self.assertFalse((root / f"out-{name.replace(' ', '-')}").exists())
            self.assertFalse(any(path.name.endswith(".partial") for path in root.iterdir()))
            # Round 33 is cycle 1's collection round; the same chunk is refused for cycle 2 (round 34).
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.build_train_shards([good], cycle=2, out=root / "out-cycle2")
            for cycle in (0, 4, True):
                with self.assertRaises(run_cases.RunCasesError):
                    run_cases.build_train_shards([good], cycle=cycle, out=root / "out-bad-cycle")

            # A record that does not match its fight starts is refused at build.
            tampered = write_chunk(root, "tampered", first=20, count=2)
            (tampered / "records" / "run-020.record").write_bytes(b'{"seed": 1, "steps": []}')
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.build_train_shards([tampered], cycle=1, out=root / "out-tampered")

            out = root / "out"
            manifest = run_cases.build_train_shards([good], cycle=1, out=out)
            self.assertEqual(manifest, manifest_of(out))
            self.assertEqual((manifest["schema"], manifest["role"], manifest["cycle"], manifest["round"]),
                             ("spire-learn-run-cases-v1", "train", 1, 33))
            self.assertEqual(manifest["sources"][0]["summary_sha256"], sha((good / "summary.json").read_bytes()))
            with self.assertRaises(FileExistsError):
                run_cases.build_train_shards([good], cycle=1, out=out)
            (shard,) = manifest["shards"]
            self.assertEqual(shard["name"], "shard-010000")
            files = out / "shards" / shard["name"]
            self.assertEqual(shard["catalog_sha256"], sha((files / "catalog.json").read_bytes()))
            self.assertEqual(shard["cases_sha256"], sha((files / "cases.json").read_bytes()))
            self.assertEqual(sorted(shard["records"]), sorted(path.stem for path in (files / "records").iterdir()))
            cases = run_cases.load_shard(out / "manifest.json", shard["name"], role="train", expected_epoch=EPOCH)
            self.assertEqual(len(cases), 12)
            self.assertTrue(all(sha(case.record) == case.entry["recipe"]["record_sha256"] for case in cases))
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.load_shard(out / "manifest.json", shard["name"], role="rs-eval", expected_epoch=EPOCH)
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.load_shard(out / "manifest.json", "shard-010001", role="train", expected_epoch=EPOCH)
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.load_shard(out / "manifest.json", "../shard-010000", role="train", expected_epoch=EPOCH)

            def refused_after(edit):
                copy = root / "copy"
                shutil.rmtree(copy, ignore_errors=True)
                shutil.copytree(out, copy)
                edit(copy / "shards" / shard["name"], copy / "manifest.json")
                with self.assertRaises(run_cases.RunCasesError):
                    run_cases.load_shard(copy / "manifest.json", shard["name"], role="train", expected_epoch=EPOCH)

            first_record = shard["records"][0]
            # A substituted record: different bytes under the same name.
            refused_after(lambda files, _: (files / "records" / f"{first_record}.record").write_bytes(b"other"))
            # A missing record and an extra record.
            refused_after(lambda files, _: (files / "records" / f"{first_record}.record").unlink())
            refused_after(lambda files, _: (files / "records" / f"{'0' * 64}.record").write_bytes(b"extra"))
            # An edited cases.json (a reset seed moved by one), annotations or catalog.
            refused_after(lambda files, _: (files / "cases.json").write_text(
                (files / "cases.json").read_text().replace('"environment_seed": ', '"environment_seed": 1', 1)))
            refused_after(lambda files, _: (files / "annotations.json").write_text("{}"))
            refused_after(lambda files, _: (files / "catalog.json").write_text(
                (files / "catalog.json").read_text().replace('"steps": 3', '"steps": 4', 1)))

            # A manifest relabelled as an RS panel, and an edited manifest whose shard SHAs match a forged
            # cases.json: still refused, because the reset seeds and the catalog no longer agree.
            def relabel(files, manifest_path):
                data = json.loads(manifest_path.read_text())
                data["role"] = "rs-eval"
                manifest_path.write_text(json.dumps(data))
            copy = root / "copy"
            shutil.rmtree(copy, ignore_errors=True)
            shutil.copytree(out, copy)
            relabel(None, copy / "manifest.json")
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.load_shard(copy / "manifest.json", shard["name"], role="rs-eval", expected_epoch=EPOCH)
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.load_shard(copy / "manifest.json", shard["name"], role="train", expected_epoch=EPOCH)

            def forge(field):
                def edit(files, manifest_path):
                    # Swap two cases' in-domain values and re-pin the manifest: only the pinned identity catches it.
                    cases_path = files / "cases.json"
                    data = json.loads(cases_path.read_text())
                    first, second = data["cases"][0], data["cases"][1]
                    first[field], second[field] = second[field], first[field]
                    cases_path.write_text(json.dumps(data))
                    manifest = json.loads(manifest_path.read_text())
                    manifest["shards"][0]["cases_sha256"] = sha(cases_path.read_bytes())
                    manifest_path.write_text(json.dumps(manifest))
                return edit
            for field in ("environment_seed", "lineage_id", "case_id"):
                with self.subTest(forged=field):
                    refused_after(forge(field))

    def test_shards_respect_gym_caps(self):
        with scratch() as directory:
            root = Path(directory)
            # 300 entries: 20 runs of 15 fights (no act-1 hallway, so none is thinned).
            fights = lambda index: [{"kind": "elite", "act": 2}] * 15  # noqa: E731
            chunk = write_chunk(root, "many", first=0, count=20, fights=fights)
            manifest = run_cases.build_train_shards([chunk], cycle=1, out=root / "many-out")
            self.assertEqual([shard["entries"] for shard in manifest["shards"]], [256, 44])
            self.assertEqual([shard["index"] for shard in manifest["shards"]], [10000, 10001])
            cases = all_cases(root / "many-out")
            starts = [json.loads(line) for line in (chunk / "fight_starts.jsonl").read_text().splitlines()]
            self.assertEqual(sorted(case.case_id for case in cases),
                             sorted(f"s3-c1/{row['case_id']}" for row in starts))
            # A run split across two shards carries its record in both.
            straddling = {case.entry["recipe"]["record_sha256"] for case in cases[250:260]}
            self.assertTrue(all(any(digest in shard["records"] for digest in straddling)
                                for shard in manifest["shards"]))

            # 70 MiB of records: ten runs of one fight with 7 MiB records -> 63 MiB + 7 MiB.
            one = lambda index: [{"kind": "boss", "act": 1}]  # noqa: E731
            big = write_chunk(root, "big", first=0, count=10, fights=one, record_size=7 * MIB, round_index=34)
            manifest = run_cases.build_train_shards([big], cycle=2, out=root / "big-out")
            self.assertEqual([shard["entries"] for shard in manifest["shards"]], [9, 1])
            for shard in manifest["shards"]:
                self.assertLessEqual(shard["record_bytes"], 64 * MIB)
                self.assertEqual(shard["record_bytes"],
                                 sum(path.stat().st_size for path in
                                     (root / "big-out" / "shards" / shard["name"] / "records").iterdir()))
            self.assertEqual(len(all_cases(root / "big-out")), 10)
            self.assertEqual([shard["name"] for shard in manifest["shards"]], ["shard-020000", "shard-020001"])

            # A record over the Gym's 8 MiB cap is excluded with a counted reason, never truncated or loaded.
            huge = write_chunk(root, "huge", first=0, count=2, fights=one, record_size=8 * MIB + 1, round_index=35)
            small = write_chunk(root, "small", first=2, count=1, fights=one, round_index=35)
            manifest = run_cases.build_train_shards([huge, small], cycle=3, out=root / "huge-out")
            self.assertEqual(manifest["exclusions"]["record_over_cap"], 2)
            self.assertEqual(len(all_cases(root / "huge-out")), 1)

    def test_refused_recipe_excluded(self):
        with scratch() as directory:
            root = Path(directory)

            def fights(index):
                if index:
                    return default_fights(index)
                return [{"kind": "elite", "act": 1}, {"kind": "hallway", "act": 2, "start_class": "unsupported_boundary"},
                        {"kind": "boss", "act": 1, "start_class": "incompatible_replay"},
                        {"kind": "elite", "act": 2, "start_class": "censored"}, {"kind": "event", "act": 2}]
            chunk = write_chunk(root, "c", first=0, count=3, fights=fights)
            manifest = run_cases.build_train_shards([chunk], cycle=1, out=root / "out")
            self.assertEqual(manifest["exclusions"]["unsupported_boundary"], 1)
            self.assertEqual(manifest["exclusions"]["incompatible_replay"], 1)
            self.assertEqual(manifest["exclusions"]["censored"], 1)
            ids = {case.case_id for case in all_cases(root / "out")}
            # The run's other fights still load.
            self.assertTrue({"s3-c1/run-000/fight-000", "s3-c1/run-000/fight-004"} <= ids)
            self.assertFalse(ids & {"s3-c1/run-000/fight-001", "s3-c1/run-000/fight-002", "s3-c1/run-000/fight-003"})
            self.assertEqual(manifest["counts"]["starts"], 11)
            self.assertEqual(manifest["counts"]["fights"]["total"] + sum(manifest["exclusions"].values()), 11)

    def test_faulted_chunk_refused(self):
        with scratch() as directory:
            root = Path(directory)
            faulted = write_chunk(root, "faulted", first=0, count=2, summary=False)
            with self.assertRaisesRegex(run_cases.RunCasesError, "summary"):
                run_cases.build_train_shards([faulted], cycle=1, out=root / "out")
            staged = write_chunk(root, "staged", first=0, count=2)
            (staged / "records.partial").mkdir()
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.build_train_shards([staged], cycle=1, out=root / "out")
            short = write_chunk(root, "short", first=0, count=2)
            summary = json.loads((short / "summary.json").read_text())
            summary["aggregates"]["runs"] = 1
            (short / "summary.json").write_text(json.dumps(summary))
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.build_train_shards([short], cycle=1, out=root / "out")
            missing = write_chunk(root, "missing", first=0, count=2)
            (missing / "records" / "run-001.record").unlink()
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.build_train_shards([missing], cycle=1, out=root / "out")
            self.assertFalse((root / "out").exists())

    def test_shard_identity_ranges(self):
        indices = {cycle: {run_cases.shard_index(cycle, j) for j in range(4096)} for cycle in (1, 2, 3)}
        dataset_v1 = set(range(1000, 1264))
        for cycle, values in indices.items():
            self.assertFalse(values & dataset_v1)
            for other, others in indices.items():
                if other != cycle:
                    self.assertFalse(values & others)
        for bad in ((1, 4096), (1, -1), (0, 0), (4, 0)):
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.shard_index(*bad)

        def seed_range(cycle):
            return (run_cases.train_reset_seed(cycle, 0, 0), run_cases.train_reset_seed(cycle, 4095, 255))

        ranges = [seed_range(cycle) for cycle in (1, 2, 3)]
        for low, high in ranges:
            self.assertEqual(high - low, 4096 * 256 - 1)  # contiguous: j * 256 + local
        for (low, high), (other_low, other_high) in zip(ranges, ranges[1:]):
            self.assertLess(high, other_low)
        train_low, train_high = ranges[0][0], ranges[-1][1]
        # dataset-v1: replica 0, ordinals shard * 256 + local < 2**32; stage2-train runs: replica 200.
        self.assertGreater(train_low, environment_seed_for("train", replica=0, ordinal=2**32 - 1))
        self.assertGreater(train_low, environment_seed_for("train", replica=200, ordinal=2**32 - 1))
        self.assertLess(train_high, environment_seed_for("train", replica=202, ordinal=0))
        with self.assertRaises(run_cases.RunCasesError):
            run_cases.train_reset_seed(1, 0, 256)
        rs = [run_cases.rs_reset_seed(i) for i in range(256)]
        combat_panels = {environment_seed_for("selection", replica=0, ordinal=2**33 + i) for i in range(4096)}
        run_panels = {environment_seed_for("selection", replica=0, ordinal=2**34 + block * 2**22 + i)
                      for block in range(4) for i in range(256)}
        self.assertFalse(set(rs) & combat_panels)
        self.assertFalse(set(rs) & run_panels)
        self.assertEqual(len(set(rs)), 256)
        with self.assertRaises(run_cases.RunCasesError):
            run_cases.rs_reset_seed(256)


class RsPanelTests(unittest.TestCase):
    def rs_chunks(self, root: Path, fights, **options) -> list[Path]:
        return [write_chunk(root, f"rs-{first:03d}", first=first, count=8, panel="selection-256", round_index=None,
                            fights=fights, policy=run_cases.REPAIRED_POLICY_SHA256,
                            student=run_cases.S1_TRAINING_SUMMARY_SHA256,
                            checkpoint=run_cases.S1_CHECKPOINT_SHA256, **options)
                for first in range(0, 256, 8)]

    def test_rs_panel_one_per_run(self):
        def fights(index):
            if index % 3 == 0:  # no boss or elite: the smallest hash over all supported starts
                return [{"kind": "hallway", "act": 1}, {"kind": "event", "act": 2},
                        {"kind": "elite", "act": 2, "start_class": "censored"}]
            return [{"kind": "hallway", "act": 1}, {"kind": "elite", "act": 1}, {"kind": "boss", "act": 1},
                    {"kind": "elite", "act": 2}, {"kind": "boss", "act": 2, "start_class": "unsupported_boundary"}]

        with scratch() as directory:
            root = Path(directory)
            chunks = self.rs_chunks(root, fights)
            manifest = run_cases.build_rs_panel(chunks, out=root / "rs")
            self.assertEqual((manifest["schema"], manifest["role"]), ("spire-learn-run-cases-v1", "rs-eval"))
            cases = all_cases(root / "rs", role="rs-eval")
            self.assertEqual(len(cases), 256)
            starts = [json.loads(line) for chunk in chunks
                      for line in (chunk / "fight_starts.jsonl").read_text().splitlines()]
            by_run = {}
            for row in starts:
                by_run.setdefault(row["run_id"], []).append(row)
            for i, case in enumerate(sorted(cases, key=lambda case: case.case_id)):
                run_id = f"run-{i:03d}"
                rank = lambda row: hashlib.sha256(("rs256:" + row["case_id"]).encode()).hexdigest()  # noqa: E731
                supported = [row for row in by_run[run_id] if row["start_class"] == "supported"]
                preferred = [row for row in supported if row["kind"] in ("boss", "elite")]
                expected = min(preferred or supported, key=rank)
                self.assertEqual(case.case_id, f"rs256/{expected['case_id']}")
                self.assertEqual(case.environment_seed,
                                 environment_seed_for("selection", replica=0, ordinal=2**33 + 2**20 + i))
            self.assertEqual(len({case.case_id.split("/")[1] for case in cases}), 256)  # one per run
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.load_shard(root / "rs" / "manifest.json", manifest["shards"][0]["name"],
                                     role="train", expected_epoch=EPOCH)

    def test_rs_pins_s1_checkpoint(self):
        self.assertEqual(run_cases.S1_CHECKPOINT_SHA256,
                         "dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6")
        with scratch() as directory:
            root = Path(directory)
            chunks = self.rs_chunks(root / "good", default_fights)
            # Every chunk agrees on the wrong value, so only the pin (not the cross-chunk identity check) can refuse.
            for name, options, message in (("checkpoint", {"checkpoint": "0" * 64}, "S1's checkpoint"),
                                           ("student", {"student": "1" * 64}, "training summary"),
                                           ("policy", {"policy": "2" * 64}, "repaired policy")):
                with self.subTest(name):
                    wrong = [write_chunk(root / name, f"rs-{first:03d}", first=first, count=8, panel="selection-256",
                                         round_index=None, **{"policy": run_cases.REPAIRED_POLICY_SHA256,
                                                              "student": run_cases.S1_TRAINING_SUMMARY_SHA256,
                                                              "checkpoint": run_cases.S1_CHECKPOINT_SHA256,
                                                              **options})
                             for first in range(0, 256, 8)]
                    with self.assertRaisesRegex(run_cases.RunCasesError, message):
                        run_cases.build_rs_panel(wrong, out=root / "out")
                    self.assertFalse((root / "out").exists())
            manifest = run_cases.build_rs_panel(chunks, out=root / "rs")
            self.assertEqual(manifest["identity"]["checkpoint_sha256"], run_cases.S1_CHECKPOINT_SHA256)

    def test_rs_panel_refusals(self):
        with scratch() as directory:
            root = Path(directory)
            # A run with no supported start stops the build for a ruling.
            none = lambda index: ([{"kind": "elite", "act": 1, "start_class": "censored"}]  # noqa: E731
                                  if index == 17 else default_fights(index))
            with self.assertRaisesRegex(run_cases.RunCasesError, "run-017"):
                run_cases.build_rs_panel(self.rs_chunks(root / "none", none), out=root / "out")
            chunks = self.rs_chunks(root / "good", default_fights)
            with self.assertRaises(run_cases.RunCasesError):  # 248 runs, not 256
                run_cases.build_rs_panel(chunks[1:], out=root / "out")
            train = write_chunk(root, "train", first=0, count=8)
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.build_rs_panel([train, *chunks[1:]], out=root / "out")
            for name, options in (("seed", {"seed": run_cases.S2_TRAIN_SEED}), ("unrecorded", {"record_replay": False})):
                bad = write_chunk(root / name, "rs-000", first=0, count=8, panel="selection-256", round_index=None,
                                  policy=run_cases.REPAIRED_POLICY_SHA256,
                                  student=run_cases.S1_TRAINING_SUMMARY_SHA256,
                                  checkpoint=run_cases.S1_CHECKPOINT_SHA256, **options)
                with self.subTest(name), self.assertRaises(run_cases.RunCasesError):
                    run_cases.build_rs_panel([bad, *chunks[1:]], out=root / "out")
            # S1 is pinned by both its training summary and its checkpoint digest (provenance.checkpoint.sha256).
            for name, options in (("policy", {"policy": POLICY}), ("student", {"student": STUDENT}),
                                  ("checkpoint", {"checkpoint": CHECKPOINT})):
                bad = write_chunk(root / name, "rs-000", first=0, count=8, panel="selection-256", round_index=None,
                                  **{"policy": run_cases.REPAIRED_POLICY_SHA256,
                                     "student": run_cases.S1_TRAINING_SUMMARY_SHA256,
                                     "checkpoint": run_cases.S1_CHECKPOINT_SHA256, **options})
                with self.subTest(name), self.assertRaises(run_cases.RunCasesError):
                    run_cases.build_rs_panel([bad, *chunks[1:]], out=root / "out")
            self.assertFalse((root / "out").exists())


class PrivacyTests(unittest.TestCase):
    def test_outputs_hold_no_record_bytes_or_run_seeds(self):
        with scratch() as directory:
            root = Path(directory)
            chunk = write_chunk(root, "c", first=0, count=6)
            manifest = run_cases.build_train_shards([chunk], cycle=1, out=root / "out")
            run_seeds = json.loads((chunk / "summary.json").read_text())["provenance"]["run_seeds"]
            for path in (root / "out").rglob("*.json"):
                text = path.read_text()
                self.assertNotIn("424242", text, path)  # the fake record's seed
                self.assertNotIn('"tag"', text, path)
                self.assertNotIn(str(run_cases.S2_TRAIN_SEED), text, path)
                for run_seed in run_seeds:
                    self.assertNotIn(str(run_seed), text, path)
            self.assertNotIn("424242", json.dumps(manifest))
            for case in all_cases(root / "out"):
                self.assertNotIn("424242", repr(case))


SEED = 10**12 + 77  # a synthetic run seed (the fake chunk's first run_seeds value)
SEED_TEXT = str(SEED)


def edit_summary(chunk: Path, edit) -> None:
    summary = json.loads((chunk / "summary.json").read_text())
    edit(summary)
    (chunk / "summary.json").write_text(json.dumps(summary))


def edit_starts(chunk: Path, edit) -> None:
    rows = [json.loads(line) for line in (chunk / "fight_starts.jsonl").read_text().splitlines()]
    edit(rows)
    (chunk / "fight_starts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def _set(path, value):
    def edit(summary):
        target = summary
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return edit


def _row(key, value, index=0):
    def edit(rows):
        rows[index][key] = value
    return edit


def _fight_number(rows):
    rows[0]["case_id"] = f"run-000/fight-{SEED}"
    rows[0]["entry_id"] = f"run-000_fight-{SEED}"


class MetadataTests(unittest.TestCase):
    """Copied chunk metadata is checked against the producer's formats; refusals never echo field contents."""

    SUMMARY_EDITS = {
        "panel identity (int)": _set(("provenance", "panel", "identity"), SEED),
        "panel identity (text)": _set(("provenance", "panel", "identity"), SEED_TEXT),
        "aggregates.runs": _set(("aggregates", "runs"), SEED),
        "learner revision": _set(("provenance", "learner", "revision"), SEED_TEXT),
        "learner dirty": _set(("provenance", "learner", "dirty"), SEED),
        "checkpoint sha": _set(("provenance", "checkpoint", "sha256"), SEED_TEXT),
        "student sha": _set(("provenance", "student", "training_summary_sha256"), SEED),
        "policy sha": _set(("provenance", "stage2", "policy_summary_sha256"), SEED_TEXT),
        "policy sample": _set(("provenance", "noncombat_player", "sample"), SEED),
        "noncombat kind": _set(("provenance", "noncombat_player", "kind"), SEED_TEXT),
        "combat player": _set(("provenance", "combat_player"), SEED_TEXT),
        "gym revision": _set(("provenance", "gym_revision"), SEED_TEXT),
        "character": _set(("provenance", "character"), SEED_TEXT),
        "ascension": _set(("provenance", "ascension"), SEED),
        "runs": _set(("provenance", "runs"), [SEED, 2]),
        "panel round": _set(("provenance", "panel", "round"), SEED),
        "schema": _set(("schema",), SEED_TEXT),
    }
    START_EDITS = {
        "encounter": _row("encounter", SEED_TEXT),
        "encounter (digits inside)": _row("encounter", f"cultist_{SEED}"),
        "floor": _row("floor", SEED),
        "steps": _row("steps", SEED),
        "act": _row("act", SEED),
        "kind": _row("kind", SEED_TEXT),
        "boss": _row("boss", SEED),
        "start class": _row("start_class", SEED_TEXT),
        "extra field": _row("seed", SEED),
        "fight number": _fight_number,
    }

    def test_malformed_metadata_refused_without_echo(self):
        with scratch() as directory:
            root = Path(directory)
            for edits, editor in ((self.SUMMARY_EDITS, edit_summary), (self.START_EDITS, edit_starts)):
                for name, edit in edits.items():
                    with self.subTest(name):
                        chunk = write_chunk(root, name.replace(" ", "-"), first=0, count=2)
                        editor(chunk, edit)
                        with self.assertRaises(run_cases.RunCasesError) as caught:
                            run_cases.build_train_shards([chunk], cycle=1, out=root / "out")
                        self.assertNotIn(SEED_TEXT, str(caught.exception))
                        self.assertFalse((root / "out").exists())

    def test_entry_refusal_does_not_echo(self):
        from scripts.neural import run_cases_entry

        with scratch() as directory:
            root = Path(directory)
            chunk = write_chunk(root, "c", first=0, count=2)
            edit_summary(chunk, _set(("aggregates", "runs"), SEED))
            original = run_cases_entry.ARTIFACTS
            run_cases_entry.ARTIFACTS = root
            try:
                with contextlib.redirect_stderr(io.StringIO()) as stderr, \
                        contextlib.redirect_stdout(io.StringIO()) as stdout:
                    code = run_cases_entry.main(["train", "--cycle", "1", "--chunks", str(chunk),
                                                 "--out", str(root / "out")])
            finally:
                run_cases_entry.ARTIFACTS = original
            self.assertEqual(code, 2)
            self.assertIn("refused", stderr.getvalue())
            self.assertNotIn(SEED_TEXT, stderr.getvalue() + stdout.getvalue())

    def test_annotations_hold_only_the_public_schema(self):
        with scratch() as directory:
            root = Path(directory)
            chunk = write_chunk(root, "c", first=0, count=3)
            manifest = run_cases.build_train_shards([chunk], cycle=1, out=root / "out")
            for shard in manifest["shards"]:
                notes = json.loads((root / "out" / "shards" / shard["name"] / "annotations.json").read_text())
                for note in notes.values():
                    self.assertEqual(set(note), {"case_id", "run_id", "act", "floor", "kind", "boss", "encounter",
                                                 "steps", "source"})
            source = manifest["sources"][0]
            self.assertEqual(set(source), {"chunk", "summary_sha256", "panel_identity", "runs", "learner",
                                           "gym_revision"})
            self.assertEqual(set(source["learner"]), {"revision", "dirty"})


class ReadOnceTests(unittest.TestCase):
    """load_shard parses and returns exactly the bytes it verified, however the files change afterwards."""

    def test_files_replaced_after_reading_do_not_change_the_load(self):
        with scratch() as directory:
            root = Path(directory)
            chunk = write_chunk(root, "c", first=0, count=3)
            manifest = run_cases.build_train_shards([chunk], cycle=1, out=root / "out")
            (shard,) = manifest["shards"]
            files = root / "out" / "shards" / shard["name"]
            expected = run_cases.load_shard(root / "out" / "manifest.json", shard["name"],
                                            role="train", expected_epoch=EPOCH)
            originals = {path: path.read_bytes() for path in files.rglob("*") if path.is_file()}
            opened = Counter()
            real_open = Path.open

            def replacing_open(path, *args, **kwargs):
                handle = real_open(path, *args, **kwargs)
                resolved = Path(path).resolve()
                if resolved in originals:
                    opened[resolved] += 1
                    # Replace the file (a new inode) as soon as it is opened: a second read would see the forgery.
                    forged = resolved.with_name(resolved.name + ".forged")
                    data = originals[resolved]
                    if resolved.suffix == ".json":
                        data = data.replace(b'"steps": 3', b'"steps": 4').replace(b'"cohort": "s3-train"',
                                                                                  b'"cohort": "s3-forged"')
                    else:
                        data = b"forged record bytes"
                    with real_open(forged, "wb") as out:
                        out.write(data)
                    os.replace(forged, resolved)
                return handle

            with mock.patch.object(Path, "open", replacing_open):
                cases = run_cases.load_shard(root / "out" / "manifest.json", shard["name"],
                                             role="train", expected_epoch=EPOCH)
            self.assertEqual(cases, expected)
            self.assertTrue(all(sha(case.record) == case.entry["recipe"]["record_sha256"] for case in cases))
            # Every shard file is read exactly once.
            self.assertEqual(set(opened), set(originals))
            self.assertTrue(all(count == 1 for count in opened.values()), opened)


class EmptySelectionTests(unittest.TestCase):
    def test_empty_selection_refused_before_publishing(self):
        with scratch() as directory:
            root = Path(directory)
            only_refused = lambda index: [{"kind": "elite", "act": 2, "start_class": "censored"},  # noqa: E731
                                          {"kind": "hallway", "act": 2, "start_class": "unsupported_boundary"}]
            chunk = write_chunk(root, "refused", first=0, count=2, fights=only_refused)
            with self.assertRaisesRegex(run_cases.RunCasesError, "no fight") as caught:
                run_cases.build_train_shards([chunk], cycle=1, out=root / "out")
            self.assertIn("censored", str(caught.exception))
            self.assertIn("unsupported_boundary", str(caught.exception))
            no_starts = write_chunk(root, "empty", first=0, count=2, fights=lambda index: [])
            with self.assertRaises(run_cases.RunCasesError):
                run_cases.build_train_shards([no_starts], cycle=1, out=root / "out")
            self.assertFalse((root / "out").exists())
            self.assertFalse(any(path.name.endswith(".partial") for path in root.iterdir()))


class LoaderCapTests(unittest.TestCase):
    """The loader enforces the Gym's caps as it reads: it never holds more than the caps allow before refusing."""

    def test_caps_enforced_while_reading(self):
        with scratch() as directory:
            root = Path(directory)
            one = lambda index: [{"kind": "elite", "act": 2}]  # noqa: E731
            chunk = write_chunk(root, "c", first=0, count=6, fights=one, record_size=1000)
            manifest = run_cases.build_train_shards([chunk], cycle=1, out=root / "out")
            (shard,) = manifest["shards"]
            self.assertEqual((shard["entries"], shard["record_bytes"]), (6, 6000))
            real_open = Path.open
            opened = []

            def counting_open(path, *args, **kwargs):
                if Path(path).suffix == ".record":
                    opened.append(Path(path).name)
                return real_open(path, *args, **kwargs)

            def load(manifest_path):
                opened.clear()
                with mock.patch.object(Path, "open", counting_open), \
                        self.assertRaisesRegex(run_cases.RunCasesError, "cap|64 MiB|exceeds"):
                    run_cases.load_shard(manifest_path, shard["name"], role="train", expected_epoch=EPOCH)
                return list(opened)

            manifest_path = root / "out" / "manifest.json"
            with mock.patch.object(run_cases, "MAX_SHARD_RECORD_BYTES", 2500):
                # The manifest declares 6000 bytes: refused before any record is read.
                self.assertEqual(load(manifest_path), [])
                # A forged manifest declaring 2000 bytes: the third record would pass the cap, so the loader
                # refuses before opening it, holding at most the two records that fit.
                forged = root / "forged"
                shutil.copytree(root / "out", forged)
                data = json.loads((forged / "manifest.json").read_text())
                data["shards"][0]["record_bytes"] = 2000
                (forged / "manifest.json").write_text(json.dumps(data))
                self.assertEqual(len(load(forged / "manifest.json")), 2)
            # A record over the per-record cap is refused from its size, before it is read.
            with mock.patch.object(run_cases, "MAX_RECORD_BYTES", 999):
                self.assertEqual(load(manifest_path), [])
            # Within the caps the shard loads, every record read once.
            opened.clear()
            with mock.patch.object(Path, "open", counting_open):
                cases = run_cases.load_shard(manifest_path, shard["name"], role="train", expected_epoch=EPOCH)
            self.assertEqual(len(cases), 6)
            self.assertEqual(len(opened), 6)


class AnnotationOrderTests(unittest.TestCase):
    """Ruling AJ: annotations.json keys are written sorted as text; the loader matches them to the cases as a set."""

    def test_shard_spanning_run_999_to_1000_loads(self):
        with scratch() as directory:
            root = Path(directory)
            one = lambda index: [{"kind": "elite", "act": 2}]  # noqa: E731
            chunk = write_chunk(root, "c", first=995, count=10, fights=one)
            manifest = run_cases.build_train_shards([chunk], cycle=1, out=root / "out")
            (shard,) = manifest["shards"]
            files = root / "out" / "shards" / shard["name"]
            keys = list(json.loads((files / "annotations.json").read_text()))
            case_order = [row["entry"]["id"] for row in json.loads((files / "cases.json").read_text())["cases"]]
            self.assertEqual(case_order[:2], ["run-995_fight-000", "run-996_fight-000"])
            self.assertNotEqual(keys, case_order)  # text order puts run-1000.. before run-995..
            self.assertEqual(sorted(keys), sorted(case_order))
            cases = run_cases.load_shard(root / "out" / "manifest.json", shard["name"],
                                         role="train", expected_epoch=EPOCH)
            self.assertEqual([case.entry_id for case in cases], case_order)

            def refused_with(edit):
                copy = root / "copy"
                shutil.rmtree(copy, ignore_errors=True)
                shutil.copytree(root / "out", copy)
                path = copy / "shards" / shard["name"] / "annotations.json"
                notes = json.loads(path.read_text())
                edit(notes)
                path.write_text(json.dumps(notes, sort_keys=True))
                data = json.loads((copy / "manifest.json").read_text())
                data["shards"][0]["annotations_sha256"] = sha(path.read_bytes())  # re-pinned: only the key check
                (copy / "manifest.json").write_text(json.dumps(data))
                with self.assertRaisesRegex(run_cases.RunCasesError, "annotate exactly"):
                    run_cases.load_shard(copy / "manifest.json", shard["name"], role="train", expected_epoch=EPOCH)

            refused_with(lambda notes: notes.pop("run-1000_fight-000"))  # a missing key
            refused_with(lambda notes: notes.update({"run-2000_fight-000": dict(notes["run-995_fight-000"])}))
            refused_with(lambda notes: notes.update({  # same count, one key swapped for a foreign one
                "run-2000_fight-000": notes.pop("run-995_fight-000")}))


class EntryTests(unittest.TestCase):
    def test_entry_builds_under_artifacts_only(self):
        from scripts.neural import run_cases_entry

        with scratch() as directory:
            root = Path(directory)
            chunk = write_chunk(root, "c", first=0, count=2)
            args = ["train", "--cycle", "1", "--chunks", str(chunk), "--out", str(root / "out")]
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_cases_entry.main(args)  # --out outside artifacts/
            original = run_cases_entry.ARTIFACTS
            run_cases_entry.ARTIFACTS = root
            try:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(run_cases_entry.main(args), 0)
                with contextlib.redirect_stderr(io.StringIO()) as stderr:
                    self.assertEqual(run_cases_entry.main(["train", "--cycle", "2", "--chunks", str(chunk),
                                                           "--out", str(root / "out-2")]), 2)
            finally:
                run_cases_entry.ARTIFACTS = original
            self.assertIn("refused", stderr.getvalue())
            self.assertNotIn("424242", stdout.getvalue() + stderr.getvalue())
            manifest = manifest_of(root / "out")
            self.assertEqual(manifest["role"], "train")
            self.assertIn("revision", manifest["builder"]["learner"])



# --- RS-256 after the RS-129 change (Review Focus 3) -------------------------------------------------------------

# The archived RS-256 (artifacts/.../run-cases/rs-256) predates ``rules_epoch``: a gym-1.2.4 manifest naming Gym v1.2.8
# in its identity, no revision in its sources, and v9 records. ``archived_rs256`` is a synthetic manifest of exactly
# that shape, and ``current_rs256`` the same panel built in the pinned epoch (as the recipe-eval tests build it). Their
# parse, load and panel results were taken at eea6008, before RS-129: the goldens below.
ARCHIVED_GYM = GYM_V1_2_8_CONTRACT.source_revision
ARCHIVED_RULES_ID = GYM_V1_2_8_CONTRACT.standard_rules_id
ARCHIVED_EPOCH = GYM_V1_2_8_CONTRACT.rules_epoch
# parse_manifest and load_shard under gym-1.2.4:
RS256_ARCHIVED_GOLDEN = "ec2a5e795ef571eb72fcede87215b3b56b83ff5ed881318bb4c49183b819f3e7"
# parse_manifest, load_shard and recipe_eval.load_panel under the pinned epoch:
RS256_CURRENT_GOLDEN = "6e1460ef6aeac12b1280acd9f15d761e2412d23fc4377864032aecb91c8b2e0b"


def _rs256_fights(index):
    return [{"kind": "hallway", "act": 1}, {"kind": "elite", "act": 1},
            {"kind": "boss", "act": 1, "start_class": "censored" if index % 5 == 0 else "supported"},
            {"kind": "elite", "act": 2, "start_class": "unsupported_boundary" if index % 3 else "supported"}]


def current_rs256(root: Path, rules_id: str = RULES_ID) -> Path:
    chunks = RsPanelTests.rs_chunks(None, root / "chunks", _rs256_fights, rules_id=rules_id)
    run_cases.build_rs_panel(chunks, out=root / "rs")
    return root / "rs" / "manifest.json"


def archived_rs256(root: Path) -> Path:
    path = current_rs256(root, ARCHIVED_RULES_ID)
    data = json.loads(path.read_text())
    del data["rules_epoch"], data["gym_revision"]
    data["identity"]["gym_revision"] = ARCHIVED_GYM
    for source in data["sources"]:
        del source["gym_revision"]
    path.write_text(json.dumps(data, sort_keys=True, indent=1) + "\n")
    return path


def _golden(value, root: Path) -> str:
    text = json.dumps(value, sort_keys=True, default=lambda item: dict(item) if hasattr(item, "keys") else list(item))
    for prefix in sorted({str(root.resolve()), str(root)}, key=len, reverse=True):
        text = text.replace(prefix, "<root>")
    return sha(text.encode())


def _case_view(case) -> dict:
    return {**{name: getattr(case, name) for name in ("case_id", "lineage_id", "mode", "environment_seed", "cohort",
                                                      "entry_id", "entry", "profile_id", "character", "ascension",
                                                      "creation")},
            "record_sha256": sha(case.record)}


def rs256_view(path: Path, epoch: str, *, panel: bool) -> dict:
    """``parse_manifest`` and every ``load_shard`` result (records by SHA); with ``panel``, ``load_panel`` too."""
    parsed = run_cases.parse_manifest(path.read_bytes(), path, role="rs-eval", expected_epoch=epoch)
    view = {"parse": parsed,
            "load": [[_case_view(case) for case in run_cases.load_shard(path, shard["name"], role="rs-eval",
                                                                        expected_epoch=epoch)]
                     for shard in parsed["shards"]]}
    if panel:
        from scripts.neural import recipe_eval_entry as recipe_eval

        view["panels"] = []
        for kinds in (None, ("elite",)):
            loaded = recipe_eval.load_panel(path, kinds, expected_epoch=epoch)
            view["panels"].append({
                # The manifest's own SHA covers its source paths (per checkout), so only its binding is compared.
                "sha256_is_the_manifest's": loaded["sha256"] == sha(path.read_bytes()),
                "identity": loaded["identity"], "panel_cases": loaded["panel_cases"],
                "kinds": loaded["kinds"], "annotated": loaded["annotated"],
                "jobs": [{**{key: value for key, value in job.items() if key != "record"},
                          "record_sha256": sha(job["record"])} for job in loaded["jobs"]]})
    return view


class Rs256UnchangedTests(unittest.TestCase):
    def test_rs256_paths_unchanged(self):
        from scripts.neural import recipe_eval_entry as recipe_eval

        with scratch() as directory:
            root = Path(directory)
            current = current_rs256(root / "current")
            self.assertEqual(json.loads(current.read_text())["panel"], "RS-256")
            self.assertEqual(_golden(rs256_view(current, EPOCH, panel=True), root / "current"), RS256_CURRENT_GOLDEN)
            archived = archived_rs256(root / "archived")
            self.assertEqual(json.loads(archived.read_text())["panel"], "RS-256")
            self.assertEqual(_golden(rs256_view(archived, ARCHIVED_EPOCH, panel=False), root / "archived"),
                             RS256_ARCHIVED_GOLDEN)
            # As at eea6008, the recipe evaluator refuses the archived identity's revision under its own epoch ...
            with self.assertRaisesRegex(ValueError, "identity field gym_revision is missing or malformed"):
                recipe_eval.load_panel(archived, expected_epoch=ARCHIVED_EPOCH)
            # ... and every path refuses it under gym-1.2.9, naming both epochs.
            shard = json.loads(archived.read_text())["shards"][0]["name"]
            for name, thunk in (
                    ("parse_manifest", lambda: run_cases.parse_manifest(archived.read_bytes(), archived,
                                                                        role="rs-eval", expected_epoch=EPOCH)),
                    ("read_manifest", lambda: run_cases.read_manifest(archived, role="rs-eval", expected_epoch=EPOCH)),
                    ("load_shard", lambda: run_cases.load_shard(archived, shard, role="rs-eval",
                                                                expected_epoch=EPOCH)),
                    ("load_panel", lambda: recipe_eval.load_panel(archived, expected_epoch=EPOCH))):
                with self.subTest(name), self.assertRaisesRegex(EpochMismatchError,
                                                                f"{ARCHIVED_EPOCH}.*{EPOCH}|{EPOCH}.*{ARCHIVED_EPOCH}"):
                    thunk()


# --- RS-129 (DISTILL-10X Task 2) ----------------------------------------------------------------------------------

# The plan's pins, verbatim (the module's constants are checked against these literals).
POLICY28 = "605f53668a6e66aef9911d0fc7bc834e5984882d0c7255e93a9c900a2971e4bf"
S1CK = "b67d1cd76baf96cb2a1c5c448e4c9a8295c336f4e3b53d4dca96ec632bdb45da"
S1_SUMMARY = "d83917db5633260fa7cbfbc1301c0e9e5964334664ccbbc77f24cc7561aafa0e"
ACT2_BOSSES = ("bronze_automaton", "champ", "collector")
RS129_NOTE_KEYS = {"case_id", "run_id", "act", "floor", "kind", "boss", "encounter", "steps", "source", "panel_index"}


def rs129_chunk(root: Path, name: str, *, first: int, count: int, fights, round_index: int = 36,
                sample: bool = True, **options) -> Path:
    """A recording chunk as RS-129 requires it (stage2-train round 36, sampled, the round-28 policy and S1)."""
    pins = {"policy": POLICY28, "student": S1_SUMMARY, "checkpoint": S1CK, **options}
    return write_chunk(root, name, first=first, count=count, round_index=round_index, fights=fights, sample=sample,
                       **pins)


def production_fights(index: int) -> list[dict]:
    """Every run has Act 1 elite and boss starts; four in five reach Act 2 (an elite, and one boss by index). The
    others die in Act 1 after a second (and some a third) Act 1 elite, so one run can offer a stratum several starts."""
    act1 = [{"kind": "hallway", "act": 1}, {"kind": "elite", "act": 1}, {"kind": "boss", "act": 1}]
    if index % 5 == 0:
        return act1 + [{"kind": "elite", "act": 1}, {"kind": "elite", "act": 1},
                       {"kind": "elite", "act": 1, "start_class": "unsupported_boundary"}]
    return act1 + [{"kind": "elite", "act": 2},
                   {"kind": "boss", "act": 2, "encounter": ACT2_BOSSES[index % 3],
                    "start_class": "censored" if index % 7 == 0 else "supported"}]


def rs129_rank(case_id: str) -> str:
    return hashlib.sha256(("rs129:" + case_id).encode()).hexdigest()


def annotations(out: Path) -> list[dict]:
    return [note for shard in manifest_of(out)["shards"]
            for note in json.loads((out / "shards" / shard["name"] / "annotations.json").read_text()).values()]


def rs129_cases(out: Path) -> list:
    return all_cases(out, role="rs-eval")


def starts_of(chunks) -> list[dict]:
    return [json.loads(line) for chunk in chunks for line in (chunk / "fight_starts.jsonl").read_text().splitlines()]


@contextlib.contextmanager
def _patched_quotas(rows):
    """``RS129_QUOTAS`` and ``RS129_SIZE`` scaled for a test."""
    with mock.patch.object(run_cases, "RS129_QUOTAS", tuple(rows)), \
            mock.patch.object(run_cases, "RS129_SIZE", sum(row[3] for row in rows)):
        yield


class Rs129ProductionTests(unittest.TestCase):
    """The production quotas on a synthetic 4,096-run source (16 chunks of 256), built once."""

    @classmethod
    def setUpClass(cls):
        cls.directory = scratch()
        cls.root = Path(cls.directory.name)
        cls.chunks = [rs129_chunk(cls.root / "chunks", f"c-{first:04d}", first=first, count=256,
                                  fights=production_fights) for first in range(0, 4096, 256)]
        cls.out = cls.root / "rs129"
        cls.manifest = run_cases.build_rs129_panel(cls.chunks, out=cls.out, builder={"entry": "test"})

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_rs129_constants(self):
        self.assertEqual((run_cases.RS129_PANEL, run_cases.RS129_SMOKE_PANEL, run_cases.RS129_ROUND,
                          run_cases.RS129_SIZE), ("RS-129", "RS-129-smoke", 36, 1024))
        self.assertEqual((run_cases.RS129_SOURCE_INDICES, run_cases.RS129_SMOKE_INDICES),
                         (range(0, 4096), range(65280, 65312)))
        self.assertEqual((run_cases.RS129_ORDINAL_BASE, run_cases.RS129_SMOKE_ORDINAL_BASE),
                         (2**33 + 2**21, 2**33 + 2**22))
        self.assertEqual(run_cases.RS129_QUOTAS, (("boss", 2, "bronze_automaton", 54), ("boss", 2, "champ", 54),
                                                  ("boss", 2, "collector", 54), ("elite", 2, None, 162),
                                                  ("elite", 1, None, 300), ("boss", 1, None, 400)))
        self.assertEqual(run_cases.RS129_SMOKE_QUOTAS, (("boss", 2, "bronze_automaton", 0), ("boss", 2, "champ", 0),
                                                        ("boss", 2, "collector", 0), ("elite", 2, None, 1),
                                                        ("elite", 1, None, 2), ("boss", 1, None, 4)))
        self.assertEqual((run_cases.RS129_POLICY_SHA256, run_cases.RS129_S1_CHECKPOINT_SHA256,
                          run_cases.RS129_S1_SUMMARY_SHA256), (POLICY28, S1CK, S1_SUMMARY))
        # RS-256 keeps its gym-1.2.4 literals.
        self.assertEqual((run_cases.REPAIRED_POLICY_SHA256[:8], run_cases.S1_TRAINING_SUMMARY_SHA256[:8],
                          run_cases.S1_CHECKPOINT_SHA256[:8]), ("a0710439", "2140e04d", "dc05eaf0"))

    def test_rs129_quotas_and_one_case_per_run(self):
        m = self.manifest
        self.assertEqual((m["panel"], m["counts"]["fights"]["total"]), ("RS-129", 1024))
        self.assertEqual((m["role"], m["rules_epoch"], m["gym_revision"]), ("rs-eval", EPOCH, GYM))
        notes = annotations(self.out)
        by = Counter(run_cases.rs129_strata(a) for a in notes)
        self.assertEqual(by[(1, "boss", None)], 400)
        self.assertEqual(by[(1, "elite", None)], 300)
        for boss in ACT2_BOSSES:
            self.assertEqual(by[(2, "boss", boss)], 54)
        self.assertEqual(by[(2, "elite", None)], 162)
        self.assertEqual(sum(by.values()), 1024)
        self.assertEqual(len({a["run_id"] for a in notes}), 1024)
        self.assertEqual(sorted(a["panel_index"] for a in notes), list(range(1024)))
        self.assertEqual([shard["name"] for shard in m["shards"]], ["rs-000", "rs-001", "rs-002", "rs-003"])
        # Exclusions: every start is chosen, not chosen, or excluded by its start class.
        starts = starts_of(self.chunks)
        classes = Counter(row["start_class"] for row in starts)
        self.assertEqual(m["exclusions"], {"censored": classes["censored"],
                                           "incompatible_replay": classes["incompatible_replay"],
                                           "not_chosen": classes["supported"] - 1024,
                                           "unsupported_boundary": classes["unsupported_boundary"]})
        self.assertEqual(m["counts"]["starts"], len(starts))
        self.assertEqual(m["builder"], {"entry": "test"})
        self.assertEqual(set(m["rules"]), {"selection", "reset_seed"})

    def test_rs129_sources_bind_fight_starts(self):
        sources = self.manifest["sources"]
        self.assertEqual(len(sources), 16)
        for source, chunk in zip(sources, self.chunks):
            self.assertEqual(source["chunk"], str(chunk.resolve()))
            self.assertEqual(source["fight_starts_sha256"], sha((chunk / "fight_starts.jsonl").read_bytes()))
            self.assertEqual(source["summary_sha256"], sha((chunk / "summary.json").read_bytes()))
        with scratch() as directory:  # RS-256 sources have no such key
            rs256 = json.loads(current_rs256(Path(directory)).read_text())
            self.assertTrue(all("fight_starts_sha256" not in source for source in rs256["sources"]))
            self.assertEqual({key for source in sources for key in source} - {"fight_starts_sha256"},
                             {key for source in rs256["sources"] for key in source})

    def test_rs129_loads_with_its_reset_seeds(self):
        notes = {note["case_id"]: note for note in annotations(self.out)}
        cases = rs129_cases(self.out)
        self.assertEqual(len(cases), 1024)
        for case in cases:
            note = notes[case.case_id.split("/", 1)[1]]
            i = note["panel_index"]
            self.assertEqual(case.environment_seed, run_cases.rs129_reset_seed(i))
            self.assertEqual(case.environment_seed,
                             environment_seed_for("selection", replica=0, ordinal=2**33 + 2**21 + i))
            self.assertEqual((case.cohort, case.case_id), ("rs129", f"rs129/{note['case_id']}"))
            self.assertRegex(case.lineage_id, rf"^rs129:{note['case_id']}:[0-3]\.[0-9]+$")
        with self.assertRaises(run_cases.RunCasesError):
            run_cases.rs129_reset_seed(1024)
        # A case from outside the panel's source runs is refused at load.
        with mock.patch.object(run_cases, "RS129_SOURCE_INDICES", range(0, 4)), \
                self.assertRaisesRegex(run_cases.RunCasesError, "source runs"):
            run_cases.load_shard(self.out / "manifest.json", "rs-000", role="rs-eval", expected_epoch=EPOCH)
        # The train role refuses it.
        with self.assertRaises(run_cases.RunCasesError):
            run_cases.load_shard(self.out / "manifest.json", "rs-000", role="train", expected_epoch=EPOCH)

    def test_rs129_annotations_carry_no_seeds_or_records(self):
        cases = rs129_cases(self.out)
        resets = {case.environment_seed for case in cases}
        run_seeds = {seed for chunk in self.chunks
                     for seed in json.loads((chunk / "summary.json").read_text())["provenance"]["run_seeds"]}
        forbidden = {str(value) for value in resets | run_seeds | {run_cases.S2_TRAIN_SEED}}
        for shard in self.manifest["shards"]:
            files = self.out / "shards" / shard["name"]
            text = (files / "annotations.json").read_text()
            notes = json.loads(text)
            for entry_id, note in notes.items():
                self.assertEqual(set(note), RS129_NOTE_KEYS, entry_id)
                for value in note.values():
                    self.assertNotIn(str(value), forbidden, entry_id)
            self.assertFalse(set(re.findall(r"[0-9]+", text)) & forbidden)
            self.assertNotIn("424242", text)  # the fake records' content
            self.assertNotIn('"tag"', text)
            # Only the shard's own record SHAs may appear anywhere in the shard's public files (here none do).
            self.assertTrue(set(re.findall(r"[0-9a-f]{64}", text)) <= set(shard["records"]))
        # Reset seeds live only in the protected cases.json files.
        for path in self.out.rglob("*.json"):
            if path.name == "cases.json":
                continue
            text = path.read_text()
            self.assertFalse(set(re.findall(r"[0-9]+", text)) & forbidden, path)
            self.assertNotIn("424242", text, path)


class Rs129SelectionTests(unittest.TestCase):
    def setUp(self):
        directory = scratch()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_rs129_rank_and_fill_order(self):
        # Runs 0-7 hold a champ boss and an Act 1 elite; runs 8-15 two Act 1 elites. Champ (the rarer, earlier
        # stratum) takes 6 of 0-7 first, so the elite stratum can use only the 2 it left, against runs 8-15, and
        # still takes at most one start per run.
        def fights(index):
            elite = {"kind": "elite", "act": 1}
            return [elite, {"kind": "boss", "act": 2, "encounter": "champ"}] if index < 8 else [elite, elite]

        chunk = rs129_chunk(self.root, "c", first=0, count=16, fights=fights)
        with _patched_quotas([("boss", 2, "champ", 6), ("elite", 1, None, 4)]):
            run_cases.build_rs129_panel([chunk], out=self.root / "out")
        starts = starts_of([chunk])
        champ = sorted((row for row in starts if row["encounter"] == "champ" and row["kind"] == "boss"),
                       key=lambda row: rs129_rank(row["case_id"]))[:6]
        used = {row["run_id"] for row in champ}
        elite = []
        for row in sorted((row for row in starts if row["kind"] == "elite"), key=lambda row: rs129_rank(row["case_id"])):
            if len(elite) < 4 and row["run_id"] not in used:
                used.add(row["run_id"])
                elite.append(row)
        chosen = {note["case_id"] for note in annotations(self.root / "out")}
        self.assertEqual(chosen, {row["case_id"] for row in champ + elite})
        self.assertEqual(len({note["run_id"] for note in annotations(self.root / "out")}), 10)

    def test_rs129_short_stratum_stops(self):
        def fights(index):  # 53 runs reach a supported champ start; the rest meet the collector or are censored
            if index < 53:
                return [{"kind": "boss", "act": 2, "encounter": "champ"}]
            if index < 56:
                return [{"kind": "boss", "act": 2, "encounter": "champ", "start_class": "censored"}]
            return [{"kind": "boss", "act": 2, "encounter": "collector"}]

        chunk = rs129_chunk(self.root, "c", first=0, count=64, fights=fights)
        with _patched_quotas([("boss", 2, "champ", 54), ("boss", 2, "collector", 1)]), \
                self.assertRaisesRegex(run_cases.RunCasesError, r"champ.*54.*53"):
            run_cases.build_rs129_panel([chunk], out=self.root / "out")
        self.assertFalse((self.root / "out").exists())
        # With the production quotas the same shortfall stops at the first stratum.
        with self.assertRaisesRegex(run_cases.RunCasesError, "bronze_automaton"):
            run_cases.build_rs129_panel([chunk], out=self.root / "out")

    def test_rs129_source_pins(self):
        one = lambda index: [{"kind": "elite", "act": 1}]  # noqa: E731
        good = rs129_chunk(self.root / "good", "c", first=0, count=8, fights=one)
        refusals = {
            "round 35": [rs129_chunk(self.root / "r35", "c", first=0, count=8, fights=one, round_index=35)],
            "round 34": [rs129_chunk(self.root / "r34", "c", first=0, count=8, fights=one, round_index=34)],
            "sample off": [rs129_chunk(self.root / "argmax", "c", first=0, count=8, fights=one, sample=False)],
            "record_replay off": [rs129_chunk(self.root / "unrecorded", "c", first=0, count=8, fights=one,
                                              record_replay=False)],
            "smoke chunk": [rs129_chunk(self.root / "smoke", "c", first=0, count=8, fights=one, smoke=True)],
            "another policy": [rs129_chunk(self.root / "policy", "c", first=0, count=8, fights=one,
                                           policy="2" * 64)],
            "the RS-256 policy": [rs129_chunk(self.root / "policy256", "c", first=0, count=8, fights=one,
                                              policy=run_cases.REPAIRED_POLICY_SHA256)],
            "another S1 checkpoint": [rs129_chunk(self.root / "checkpoint", "c", first=0, count=8, fights=one,
                                                  checkpoint=run_cases.S1_CHECKPOINT_SHA256)],
            "another S1 summary": [rs129_chunk(self.root / "summary", "c", first=0, count=8, fights=one,
                                               student=run_cases.S1_TRAINING_SUMMARY_SHA256)],
            "another Gym": [rs129_chunk(self.root / "gym", "c", first=0, count=8, fights=one,
                                        gym="731fca0e0341d80e7cf08a8be7a03be1fa32c3f1")],
            "another research seed": [rs129_chunk(self.root / "seed", "c", first=0, count=8, fights=one, seed=7)],
            "a selection-256 chunk": [write_chunk(self.root / "selection", "c", first=0, count=8,
                                                  panel="selection-256", round_index=None, fights=one, sample=True,
                                                  policy=POLICY28, student=S1_SUMMARY, checkpoint=S1CK)],
            "a duplicated run index": [good, rs129_chunk(self.root / "overlap", "c", first=4, count=8, fights=one)],
            "an index outside the production range": [
                rs129_chunk(self.root / "outside", "c", first=4092, count=8, fights=one)],
        }
        with _patched_quotas([("elite", 1, None, 2)]):
            run_cases.build_rs129_panel([good], out=self.root / "fine")  # the good chunk alone builds
            for name, chunks in refusals.items():
                with self.subTest(name), self.assertRaises(run_cases.RunCasesError):
                    run_cases.build_rs129_panel(chunks, out=self.root / "out")
                self.assertFalse((self.root / "out").exists())
            # RS-129's own Gym and epoch pins hold even where the pinned contract would admit the chunk.
            for name, value in (("RS129_GYM_REVISION", "0" * 40), ("RS129_RULES_EPOCH", "gym-1.2.4")):
                with self.subTest(name), mock.patch.object(run_cases, name, value), \
                        self.assertRaisesRegex(run_cases.RunCasesError, value):
                    run_cases.build_rs129_panel([good], out=self.root / "out")
                self.assertFalse((self.root / "out").exists())

    def test_rs129_panel_index_is_not_the_run_number(self):
        one = lambda index: [{"kind": "hallway", "act": 1}, {"kind": "elite", "act": 1}]  # noqa: E731
        chunks = [rs129_chunk(self.root, "late", first=300, count=4, fights=one),
                  rs129_chunk(self.root, "early", first=10, count=4, fights=one)]
        with _patched_quotas([("elite", 1, None, 8)]):
            run_cases.build_rs129_panel(chunks, out=self.root / "out")
            cases = rs129_cases(self.root / "out")
        notes = {note["case_id"]: note for note in annotations(self.root / "out")}
        runs = [10, 11, 12, 13, 300, 301, 302, 303]
        for case in cases:
            note = notes[case.case_id.split("/", 1)[1]]
            self.assertEqual(note["panel_index"], runs.index(int(note["run_id"][4:])))
            self.assertEqual(case.environment_seed, run_cases.rs129_reset_seed(note["panel_index"]))
        self.assertEqual(sorted(note["panel_index"] for note in notes.values()), list(range(8)))

    def test_rs129_smoke_panel(self):
        def fights(index):
            return [{"kind": "elite", "act": 1}, {"kind": "boss", "act": 1}, {"kind": "elite", "act": 2}]

        smoke = rs129_chunk(self.root / "smoke", "c", first=65280, count=32, fights=fights)
        manifest = run_cases.build_rs129_panel([smoke], out=self.root / "out", smoke=True)
        self.assertEqual((manifest["panel"], manifest["counts"]["fights"]["total"]), ("RS-129-smoke", 7))
        notes = annotations(self.root / "out")
        by = Counter(run_cases.rs129_strata(note) for note in notes)
        self.assertEqual(by, Counter({(1, "boss", None): 4, (1, "elite", None): 2, (2, "elite", None): 1}))
        self.assertEqual(len({note["run_id"] for note in notes}), 7)
        index_of = {note["case_id"]: note["panel_index"] for note in notes}
        cases = rs129_cases(self.root / "out")
        for case in cases:
            source = case.case_id.split("/", 1)[1]
            self.assertEqual((case.case_id, case.cohort), (f"rs129s/{source}", "rs129s"))
            self.assertTrue(case.lineage_id.startswith(f"rs129s:{source}:"))
            i = index_of[source]
            self.assertEqual(case.environment_seed, run_cases.rs129_reset_seed(i, smoke=True))
            self.assertEqual(case.environment_seed,
                             environment_seed_for("selection", replica=0, ordinal=2**33 + 2**22 + i))
        self.assertEqual(sorted(index_of.values()), list(range(7)))
        with self.assertRaises(run_cases.RunCasesError):
            run_cases.rs129_reset_seed(7, smoke=True)
        # Production indices are refused for the smoke, and the smoke's for production.
        production = rs129_chunk(self.root / "production", "c", first=0, count=32, fights=fights)
        with self.assertRaisesRegex(run_cases.RunCasesError, "65280"):
            run_cases.build_rs129_panel([production], out=self.root / "refused", smoke=True)
        with _patched_quotas([("elite", 1, None, 2)]), self.assertRaisesRegex(run_cases.RunCasesError, "4095"):
            run_cases.build_rs129_panel([smoke], out=self.root / "refused")
        self.assertFalse((self.root / "refused").exists())
        # A smoke manifest relabelled as production (or the reverse) is refused when its shards load.
        for panel in ("RS-129", "RS-256"):
            copy = self.root / f"as-{panel}"
            shutil.copytree(self.root / "out", copy)
            data = manifest_of(copy)
            data["panel"] = panel
            (copy / "manifest.json").write_text(json.dumps(data))
            with self.subTest(panel=panel), self.assertRaises(run_cases.RunCasesError):
                run_cases.load_shard(copy / "manifest.json", "rs-000", role="rs-eval", expected_epoch=EPOCH)

    def test_rs129_unknown_panel_refused(self):
        one = lambda index: [{"kind": "elite", "act": 1}]  # noqa: E731
        chunk = rs129_chunk(self.root, "c", first=0, count=4, fights=one)
        with _patched_quotas([("elite", 1, None, 4)]):
            run_cases.build_rs129_panel([chunk], out=self.root / "out")
            for panel in ("RS-999", None):
                data = manifest_of(self.root / "out")
                if panel is None:
                    del data["panel"]
                else:
                    data["panel"] = panel
                raw = json.dumps(data).encode()
                with self.subTest(panel=panel), self.assertRaisesRegex(run_cases.RunCasesError, "panel"):
                    run_cases.parse_manifest(raw, self.root / "out" / "manifest.json", role="rs-eval",
                                             expected_epoch=EPOCH)
                with self.subTest(panel=panel), self.assertRaisesRegex(run_cases.RunCasesError, "panel"):
                    run_cases.load_shard(self.root / "out" / "manifest.json", "rs-000", role="rs-eval",
                                         expected_epoch=EPOCH, manifest_bytes=raw)

    def test_rs129_bound_to_its_gym_on_read(self):
        """RS-129 and its smoke relabelled into gym-1.2.4 with v9 records, so the caller's epoch, the manifest's and
        every record's agree: only the panels' own Gym and epoch pins can refuse them, and they do, on read."""
        def fights(index):
            return [{"kind": "elite", "act": 1}, {"kind": "boss", "act": 1}, {"kind": "elite", "act": 2}]

        def relabel(data):
            data["rules_epoch"], data["gym_revision"] = ARCHIVED_EPOCH, ARCHIVED_GYM
            data["identity"]["gym_revision"] = ARCHIVED_GYM
            for source in data["sources"]:
                source["gym_revision"] = ARCHIVED_GYM
            return json.dumps(data).encode()

        production = rs129_chunk(self.root / "production", "c", first=0, count=8, fights=fights,
                                 rules_id=ARCHIVED_RULES_ID)
        smoke = rs129_chunk(self.root / "smoke", "c", first=65280, count=8, fights=fights, rules_id=ARCHIVED_RULES_ID)
        with _patched_quotas([("elite", 1, None, 2)]):
            run_cases.build_rs129_panel([production], out=self.root / "rs129")
        run_cases.build_rs129_panel([smoke], out=self.root / "rs129-smoke", smoke=True)
        for name in ("rs129", "rs129-smoke"):
            path = self.root / name / "manifest.json"
            data = manifest_of(self.root / name)
            panel = data["panel"]
            raw = relabel(data)
            # The control: the same bytes named RS-256 parse under gym-1.2.4 (the caller's epoch and every revision
            # agree), so the refusals below are the RS-129 pins'.
            control = json.dumps({**json.loads(raw), "panel": "RS-256"}).encode()
            self.assertEqual(run_cases.parse_manifest(control, path, role="rs-eval", expected_epoch=ARCHIVED_EPOCH)
                             ["rules_epoch"], ARCHIVED_EPOCH)
            with self.subTest(panel=panel, path="parse_manifest"), \
                    self.assertRaisesRegex(EpochMismatchError, f"{panel} manifest.*{ARCHIVED_EPOCH}.*{EPOCH}"):
                run_cases.parse_manifest(raw, path, role="rs-eval", expected_epoch=ARCHIVED_EPOCH)
            with self.subTest(panel=panel, path="load_shard"), \
                    self.assertRaisesRegex(EpochMismatchError, f"{panel} manifest"):
                run_cases.load_shard(path, "rs-000", role="rs-eval", expected_epoch=ARCHIVED_EPOCH,
                                     manifest_bytes=raw)
            # In its own epoch, a revision other than the panel's pinned Gym is refused too.
            with self.subTest(panel=panel, path="revision"), \
                    mock.patch.object(run_cases, "RS129_GYM_REVISION", "1" * 40), \
                    self.assertRaisesRegex(run_cases.RunCasesError, "must be recorded on Gym 1111"):
                run_cases.parse_manifest(path.read_bytes(), path, role="rs-eval", expected_epoch=EPOCH)

    def test_rs129_disjoint_from_every_panel(self):
        from scripts.neural import full_run_entry as full

        # Resets: actual environment seeds, each from its own allocator in its own partition.
        seen = {}

        def add(seed, label):
            self.assertNotIn(seed, seen, f"{label} collides with {seen.get(seed)}")
            seen[seed] = label

        smoke_size = sum(row[3] for row in run_cases.RS129_SMOKE_QUOTAS)
        for i in range(smoke_size):
            add(run_cases.rs129_reset_seed(i, smoke=True), f"RS-129-smoke/{i}")
            self.assertEqual(run_cases.rs129_reset_seed(i, smoke=True),
                             environment_seed_for("selection", replica=0, ordinal=2**33 + 2**22 + i))
        for i in range(run_cases.RS129_SIZE):
            add(run_cases.rs129_reset_seed(i), f"RS-129/{i}")
            self.assertEqual(run_cases.rs129_reset_seed(i),
                             environment_seed_for("selection", replica=0, ordinal=2**33 + 2**21 + i))
        for i in range(256):
            add(run_cases.rs_reset_seed(i), f"RS-256/{i}")
            self.assertEqual(run_cases.rs_reset_seed(i),
                             environment_seed_for("selection", replica=0, ordinal=2**33 + 2**20 + i))
        # The result panels in every character block (r1-64 and the smoke panels overlap selection-256 by design and
        # are left out, as test_full_run_entry.test_panels_disjoint leaves them out).
        for panel in ("selection-256", "final-512"):
            for character in full.CHARACTERS:
                for index in range(full.panel_size(panel)):
                    add(full.run_seed(index, panel=panel, character=character), f"{panel}/{character}/{index}")
        self.assertEqual(len(seen), 7 + 1024 + 256 + 4 * (256 + 512))
        # Recordings: the smoke's stage2-train round-36 seeds against RS-129's source and the round-34 collection.
        smoke = {full.stage2_train_seed("ironclad", 36, index) for index in run_cases.RS129_SMOKE_INDICES}
        source = {full.stage2_train_seed("ironclad", 36, index) for index in run_cases.RS129_SOURCE_INDICES}
        collection = {full.stage2_train_seed("ironclad", 34, index) for index in range(16384)}
        self.assertEqual((len(smoke), len(source), len(collection)), (32, 4096, 16384))
        self.assertFalse(smoke & source)
        self.assertFalse(smoke & collection)
        self.assertFalse(source & collection)
        self.assertFalse((smoke | source | collection) & set(seen))


class Rs129ConsumerTests(unittest.TestCase):
    def setUp(self):
        directory = scratch()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_rs129_cli(self):
        from scripts.neural import run_cases_entry

        def fights(index):
            return [{"kind": "elite", "act": 1}, {"kind": "boss", "act": 1}, {"kind": "elite", "act": 2}]

        production = rs129_chunk(self.root, "production", first=0, count=8, fights=fights)
        smoke = rs129_chunk(self.root, "smoke", first=65280, count=32, fights=fights)
        original = run_cases_entry.ARTIFACTS
        run_cases_entry.ARTIFACTS = self.root
        try:
            with _patched_quotas([("elite", 2, None, 1), ("boss", 1, None, 2)]), \
                    contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(run_cases_entry.main(["rs129", "--chunks", str(production),
                                                       "--out", str(self.root / "rs129")]), 0)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_cases_entry.main(["rs129", "--smoke", "--chunks", str(smoke),
                                                       "--out", str(self.root / "rs129-smoke")]), 0)
            with contextlib.redirect_stderr(io.StringIO()) as stderr:  # production chunks are not the smoke's
                self.assertEqual(run_cases_entry.main(["rs129", "--smoke", "--chunks", str(production),
                                                       "--out", str(self.root / "refused")]), 2)
        finally:
            run_cases_entry.ARTIFACTS = original
        self.assertIn("refused", stderr.getvalue())
        self.assertEqual(json.loads(stdout.getvalue())["counts"]["fights"]["total"], 3)
        built = manifest_of(self.root / "rs129")
        self.assertEqual((built["panel"], built["counts"]["fights"]["total"]), ("RS-129", 3))
        self.assertEqual((built["builder"]["command"], built["builder"]["smoke"]), ("rs129", False))
        smoke_built = manifest_of(self.root / "rs129-smoke")
        self.assertEqual((smoke_built["panel"], smoke_built["counts"]["fights"]["total"]), ("RS-129-smoke", 7))
        self.assertEqual(smoke_built["builder"]["smoke"], True)
        self.assertFalse((self.root / "refused").exists())

    def test_labeller_refuses_rs129(self):
        from scripts.neural import distill_label_entry as label

        one = lambda index: [{"kind": "elite", "act": 1}]  # noqa: E731
        chunk = rs129_chunk(self.root, "c", first=0, count=4, fights=one)
        with _patched_quotas([("elite", 1, None, 4)]):
            run_cases.build_rs129_panel([chunk], out=self.root / "out")
        manifest = self.root / "out" / "manifest.json"
        for name, thunk in (("load_run_cases", lambda: label.load_run_cases(manifest, 0, 1, expected_epoch=EPOCH)),
                            ("run_cases_expectation",
                             lambda: label.run_cases_expectation(manifest, 0, 1, expected_epoch=EPOCH))):
            with self.subTest(name), self.assertRaisesRegex(run_cases.RunCasesError, "'train' manifest"):
                thunk()
        # Relabelled as a train manifest, it is still refused (it names no cycle, and its shards are no cycle's).
        data = manifest_of(self.root / "out")
        data["role"] = "train"
        with self.assertRaises(run_cases.RunCasesError):
            label.load_run_cases(manifest, 0, 1, expected_epoch=EPOCH, manifest_bytes=json.dumps(data).encode())


# --- elite-boss-v1 (DISTILL-10X M2 Task 4) ------------------------------------------------------------------------

# The s3 manifest of ``selection_chunks`` (manifest.json, chunk paths as <root>), built at 5e73a53 before the change.
S3_MANIFEST_GOLDEN = "239e17befa0ee38da4d5f3c8bb3934a1fea47067c78f16b6f4d7514d8060525b"
DX_RULE = "supported starts of kind elite or boss, kept iff sha256('dx-keep:' + case_id)[0] < 78"


def selection_fights(index: int) -> list[dict]:
    return [{"kind": "hallway", "act": 1}, {"kind": "elite", "act": 1}, {"kind": "event", "act": 1},
            {"kind": "boss", "act": 1, "start_class": "censored" if index % 5 == 0 else "supported"},
            {"kind": "hallway", "act": 2},
            {"kind": "elite", "act": 2, "start_class": "unsupported_boundary" if index % 3 else "supported"},
            {"kind": "boss", "act": 2, "encounter": "champ",
             "start_class": "incompatible_replay" if index % 4 == 1 else "supported"}]


def selection_chunks(root: Path) -> list[Path]:
    """Round-34 chunks: runs 0..89 (every sixth run validation) and run 91, whose record is over the Gym's cap (its
    supported boss start, fight 3, is dx-kept)."""
    splits = lambda index: "validation" if index % 6 == 0 else "train"  # noqa: E731
    over = write_chunk(root, "b", first=91, count=1, fights=selection_fights, record_size=8 * MIB + 1,
                       round_index=34)
    return [over, write_chunk(root, "a", first=0, count=90, fights=selection_fights, splits=splits, round_index=34)]


def golden_text(path: Path, root: Path) -> str:
    text = path.read_text()
    for prefix in sorted({str(root.resolve()), str(root)}, key=len, reverse=True):
        text = text.replace(prefix, "<root>")
    return sha(text.encode())


def plan_inputs(chunks) -> tuple[list[dict], dict]:
    """Every chunk's fight starts and its record sizes by SHA-256, read straight from the files."""
    starts, sizes = [], {}
    for chunk in chunks:
        starts += [json.loads(line) for line in (chunk / "fight_starts.jsonl").read_text().splitlines()]
        for record in (chunk / "records").iterdir():
            sizes[sha(record.read_bytes())] = record.stat().st_size
    return starts, sizes


def shard_case_ids(out: Path) -> list[tuple[str, list[str]]]:
    return [(shard["split"], [case.case_id.split("/", 1)[1] for case in run_cases.load_shard(
                out / "manifest.json", shard["name"], role="train", expected_epoch=EPOCH)])
            for shard in manifest_of(out)["shards"]]


class EliteBossSelectionTests(unittest.TestCase):
    def setUp(self):
        directory = scratch()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_dx_selected_rule(self):
        self.assertEqual(run_cases.SELECTIONS, ("s3", "elite-boss-v1"))
        self.assertEqual((run_cases.DX_KEEP_BELOW, run_cases.DX_UNSELECTED), (78, "dx_unselected"))
        # First bytes of sha256("dx-keep:" + id): 0, 77, 21 and 20 are kept; 78, 255, 242 and 87 are not.
        for case_id, keep in (("run-010/fight-001", True), ("run-039/fight-001", True), ("run-042/fight-007", True),
                              ("run-1234/fight-012", True), ("run-004/fight-001", False),
                              ("run-005/fight-005", False), ("run-000/fight-000", False),
                              ("run-007/fight-004", False)):
            with self.subTest(case_id):
                self.assertIs(run_cases.dx_selected(case_id), keep)
        ids = [f"run-{run:03d}/fight-{fight:03d}" for run in range(1000) for fight in range(4)]
        for case_id in ids:
            self.assertIs(run_cases.dx_selected(case_id),
                          hashlib.sha256(("dx-keep:" + case_id).encode()).digest()[0] < 78)
        kept = sum(map(run_cases.dx_selected, ids))
        self.assertTrue(0.28 < kept / len(ids) < 0.33, kept)  # 78/256, about 30%

    def test_elite_boss_selection(self):
        chunks = selection_chunks(self.root)
        manifest = run_cases.build_train_shards(chunks, cycle=2, out=self.root / "out", selection="elite-boss-v1")
        self.assertEqual((manifest["selection"], manifest["cycle"], manifest["round"]), ("elite-boss-v1", 2, 34))
        self.assertEqual(manifest["rules"], {"selection_elite_boss": DX_RULE,
                                             "validation": run_cases._RULES["validation"],
                                             "shard_identity": run_cases._RULES["shard_identity"],
                                             "reset_seed": run_cases._RULES["reset_seed"]})
        starts, _ = plan_inputs(chunks)
        expected, excluded = [], Counter()
        for start in starts:
            if start["start_class"] != "supported":
                excluded[start["start_class"]] += 1
            elif start["kind"] not in ("elite", "boss") or not run_cases.dx_selected(start["case_id"]):
                excluded["dx_unselected"] += 1
            elif start["run_id"] == "run-091":
                excluded["record_over_cap"] += 1
            else:
                expected.append(start)
        self.assertEqual(excluded["record_over_cap"], 1)
        self.assertEqual(manifest["exclusions"], {"unsupported_boundary": excluded["unsupported_boundary"],
                                                  "incompatible_replay": excluded["incompatible_replay"],
                                                  "censored": excluded["censored"],
                                                  "dx_unselected": excluded["dx_unselected"],
                                                  "record_over_cap": 1})
        self.assertEqual(sum(manifest["exclusions"].values()) + manifest["counts"]["fights"]["total"], len(starts))
        # Exactly the dx-kept supported elite and boss starts, in (run, fight) order within each split, train first.
        by_id = {start["case_id"]: start for start in starts}
        order = lambda start: (int(start["run_id"][4:]), int(start["case_id"][-3:]))  # noqa: E731
        split = lambda start: run_cases.validation_split(start["record_sha256"])  # noqa: E731
        layout = shard_case_ids(self.root / "out")
        self.assertEqual([case for _, cases in layout for case in cases],
                         [start["case_id"] for name in ("train", "validation")
                          for start in sorted(expected, key=order) if split(start) == name])
        self.assertTrue(all(split(by_id[case]) == name for name, cases in layout for case in cases))
        self.assertEqual(manifest["counts"]["fights"]["by_kind"],
                         dict(sorted(Counter(start["kind"] for start in expected).items())))
        self.assertEqual(set(manifest["counts"]["fights"]["by_split"]), {"train", "validation"})
        # The stage-3 rules are unchanged: shard identity, reset seeds, cohorts and case ids.
        for j, shard in enumerate(manifest["shards"]):
            self.assertEqual((shard["index"], shard["name"]), (20000 + j, f"shard-{20000 + j:06d}"))
            cases = run_cases.load_shard(self.root / "out" / "manifest.json", shard["name"], role="train",
                                         expected_epoch=EPOCH)
            for local, case in enumerate(cases):
                self.assertEqual(case.environment_seed, run_cases.train_reset_seed(2, j, local))
                self.assertEqual(case.cohort, f"s3-{shard['split']}")
                self.assertTrue(case.case_id.startswith("s3-c2/run-"))
        # The parse reads the selection back.
        parsed = run_cases.read_manifest(self.root / "out" / "manifest.json", role="train", expected_epoch=EPOCH)
        self.assertEqual(run_cases.manifest_selection(parsed), "elite-boss-v1")

    def test_plan_train_shards_matches_build(self):
        chunks = selection_chunks(self.root)
        starts, sizes = plan_inputs(chunks)
        for selection in run_cases.SELECTIONS:
            with self.subTest(selection):
                out = self.root / f"out-{selection}"
                manifest = run_cases.build_train_shards(chunks, cycle=2, out=out, selection=selection)
                frozen = json.dumps(starts, sort_keys=True)
                plan, excluded = run_cases.plan_train_shards(starts, sizes, selection=selection)
                self.assertEqual(json.dumps(starts, sort_keys=True), frozen)  # pure: the input is untouched
                self.assertIsInstance(excluded, Counter)
                self.assertEqual(dict(excluded), manifest["exclusions"])
                self.assertEqual([(split, [start["case_id"] for start in shard]) for split, shard in plan],
                                 shard_case_ids(out))
                self.assertEqual([split for split, _ in plan], [shard["split"] for shard in manifest["shards"]])
                for (split, shard), block in zip(plan, manifest["shards"], strict=True):
                    cases = run_cases.load_shard(out / "manifest.json", block["name"], role="train",
                                                 expected_epoch=EPOCH)
                    self.assertEqual([(start["entry_id"], start["record_sha256"], start["steps"]) for start in shard],
                                     [(case.entry_id, case.entry["recipe"]["record_sha256"],
                                       case.entry["recipe"]["steps"]) for case in cases])
                    self.assertEqual(sorted({start["record_sha256"] for start in shard}), block["records"])
                # The input order does not matter: the plan sorts by (run, fight).
                self.assertEqual(run_cases.plan_train_shards(list(reversed(starts)), sizes, selection=selection),
                                 (plan, excluded))
        # Packing is the stage-3 packing: 256 entries per shard, then the rest; a start with no record size is refused.
        plan, _ = run_cases.plan_train_shards(starts, sizes, selection="s3")
        self.assertEqual([len(shard) for _, shard in plan], [256, 115, 91])
        missing = {digest: size for digest, size in sizes.items() if digest != starts[1]["record_sha256"]}
        with self.assertRaises(run_cases.RunCasesError):
            run_cases.plan_train_shards(starts, missing, selection="s3")

    def test_s3_manifests_unchanged(self):
        chunks = selection_chunks(self.root)
        for name, options in (("default", {}), ("explicit", {"selection": "s3"})):
            with self.subTest(name):
                out = self.root / f"out-{name}"
                manifest = run_cases.build_train_shards(chunks, cycle=2, out=out, **options)
                self.assertEqual(golden_text(out / "manifest.json", self.root), S3_MANIFEST_GOLDEN)
                self.assertNotIn("selection", manifest)
                parsed = run_cases.read_manifest(out / "manifest.json", role="train", expected_epoch=EPOCH)
                self.assertEqual(run_cases.manifest_selection(parsed), "s3")

    def test_unknown_selection_refused(self):
        chunks = selection_chunks(self.root)
        for selection in ("s4", "S3", "elite-boss", None, 1):
            with self.subTest(selection=selection):
                with self.assertRaises(run_cases.RunCasesError):
                    run_cases.build_train_shards(chunks, cycle=2, out=self.root / "refused", selection=selection)
                self.assertFalse((self.root / "refused").exists())
                with self.assertRaises(run_cases.RunCasesError):
                    run_cases.plan_train_shards([], {}, selection=selection)
        run_cases.build_train_shards(chunks, cycle=2, out=self.root / "dx", selection="elite-boss-v1")
        run_cases.build_train_shards(chunks, cycle=2, out=self.root / "s3")
        path = self.root / "dx" / "manifest.json"
        dx, s3 = manifest_of(self.root / "dx"), manifest_of(self.root / "s3")

        def parse(data):
            return run_cases.parse_manifest(json.dumps(data).encode(), path, role="train", expected_epoch=EPOCH)

        self.assertEqual(run_cases.manifest_selection(parse(dx)), "elite-boss-v1")
        self.assertEqual(run_cases.manifest_selection(parse(s3)), "s3")  # absent reads as s3
        for name, data in (("unknown", {**dx, "selection": "s4"}), ("explicit s3", {**s3, "selection": "s3"}),
                           ("null", {**dx, "selection": None}), ("not text", {**dx, "selection": 1}),
                           ("s3 rules", {**dx, "rules": s3["rules"]}),
                           ("dx rules without the selection", {key: value for key, value in dx.items()
                                                               if key != "selection"})):
            with self.subTest(name), self.assertRaises(run_cases.RunCasesError):
                parse(data)
        # An rs-eval manifest names no selection.
        one = lambda index: [{"kind": "elite", "act": 1}]  # noqa: E731
        chunk = rs129_chunk(self.root, "rs", first=0, count=4, fights=one)
        with _patched_quotas([("elite", 1, None, 4)]):
            run_cases.build_rs129_panel([chunk], out=self.root / "rs129")
        rs = manifest_of(self.root / "rs129")
        run_cases.parse_manifest(json.dumps(rs).encode(), path, role="rs-eval", expected_epoch=EPOCH)
        with self.assertRaises(run_cases.RunCasesError):
            run_cases.parse_manifest(json.dumps({**rs, "selection": "elite-boss-v1"}).encode(), path,
                                     role="rs-eval", expected_epoch=EPOCH)

    def test_selection_cli(self):
        from scripts.neural import run_cases_entry

        chunks = [str(chunk) for chunk in selection_chunks(self.root)]
        original = run_cases_entry.ARTIFACTS
        run_cases_entry.ARTIFACTS = self.root
        try:
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(run_cases_entry.main(["train", "--cycle", "2", "--selection", "elite-boss-v1",
                                                       "--chunks", *chunks, "--out", str(self.root / "dx")]), 0)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_cases_entry.main(["train", "--cycle", "2", "--chunks", *chunks,
                                                       "--out", str(self.root / "s3")]), 0)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_cases_entry.main(["train", "--cycle", "2", "--selection", "s4", "--chunks", *chunks,
                                      "--out", str(self.root / "refused")])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):  # train only
                run_cases_entry.main(["rs129", "--selection", "elite-boss-v1", "--chunks", *chunks,
                                      "--out", str(self.root / "refused")])
        finally:
            run_cases_entry.ARTIFACTS = original
        self.assertFalse((self.root / "refused").exists())
        dx, s3 = manifest_of(self.root / "dx"), manifest_of(self.root / "s3")
        self.assertEqual(dx["selection"], "elite-boss-v1")
        self.assertEqual(json.loads(stdout.getvalue())["exclusions"], dx["exclusions"])
        self.assertNotIn("selection", s3)
        self.assertEqual(dx["builder"]["command"], "train")
        self.assertNotIn("selection", s3["builder"])


if __name__ == "__main__":
    unittest.main()
