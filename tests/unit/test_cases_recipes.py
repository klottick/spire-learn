"""Reachable-recipe neural cases (stage 3, Task 4): the recipe entry, the carried record and the case JSON."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from spire_learn.neural.cases import (
    NeuralCase,
    _validate_standard_entry,
    environment_seed_for,
    load_neural_cases,
)

RECORD = b'{"seed": 987654321, "steps": [1, 2, 3], "secret": "privileged record bytes"}'
RECORD_SHA = hashlib.sha256(RECORD).hexdigest()
SEED = environment_seed_for("train", replica=201, ordinal=2**20 + 5)


def recipe_entry(entry_id="run-012_fight-003", sha=RECORD_SHA, steps=41):
    return {"id": entry_id, "recipe": {"record_sha256": sha, "steps": steps}}


def recipe_case(**changes):
    case = {"case_id": "s3-c1/run-012/fight-003", "lineage_id": "s3-c1:run-012/fight-003:10000.5",
            "mode": "standard-standalone", "environment_seed": SEED, "cohort": "s3-train",
            "entry": recipe_entry(), "character": "ironclad", "ascension": 20}
    case.update(changes)
    return case


def scratch():
    root = Path(os.environ.get("TMPDIR") or Path.home() / "scratch" / "spire-learn")
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=root)


class RecipeEntryTests(unittest.TestCase):
    def test_recipe_entry_shape(self):
        self.assertEqual(_validate_standard_entry(recipe_entry()), recipe_entry())
        for bad in (
            {**recipe_entry(), "character": "ironclad"},  # a recipe entry holds only id and recipe
            {"id": "run-012_fight-003", "recipe": {"record_sha256": RECORD_SHA}},
            {"id": "run-012_fight-003", "recipe": {"record_sha256": RECORD_SHA, "steps": 1, "seed": 3}},
            recipe_entry(sha=RECORD_SHA.upper()),
            recipe_entry(sha="ab" * 31),
            recipe_entry(steps=-1),
            recipe_entry(steps=True),
            recipe_entry(steps=1.0),
            recipe_entry(entry_id="run-012/fight-003"),
            {"id": "x", "recipe": "not a mapping"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _validate_standard_entry(bad)


class RecipeCaseTests(unittest.TestCase):
    def write(self, root: Path, cases, split="train") -> Path:
        path = root / "cases.json"
        path.write_text(json.dumps({"schema": "spire-learn-neural-cases-v1", "split": split, "partition": split,
                                    "cases": cases}))
        return path

    def test_recipe_case_roundtrip(self):
        with scratch() as directory:
            path = self.write(Path(directory), [recipe_case()])
            text = path.read_bytes()
            # The case JSON names the record by SHA only: no record bytes and no record seed.
            self.assertNotIn(RECORD, text)
            self.assertNotIn(b"privileged", text)
            self.assertNotIn(b"987654321", text)
            loaded = load_neural_cases(path)
        (case,) = loaded.cases
        self.assertEqual((case.mode, case.entry_id, case.character, case.ascension),
                         ("standard-standalone", "run-012_fight-003", "ironclad", 20))
        self.assertEqual(dict(case.entry["recipe"]), recipe_entry()["recipe"])
        self.assertIsNone(case.record)
        carried = NeuralCase(case.case_id, case.lineage_id, case.mode, case.environment_seed, case.cohort,
                             case.entry_id, recipe_entry(), None, case.character, case.ascension, record=RECORD)
        self.assertIs(carried.record, RECORD)
        # The record is carried for the Gym, never shown: repr holds neither its bytes nor its secret.
        self.assertNotIn("privileged", repr(carried))
        self.assertNotIn("987654321", repr(carried))

    def test_recipe_case_fields(self):
        with scratch() as directory:
            root = Path(directory)
            for bad in (
                {key: value for key, value in recipe_case().items() if key != "character"},
                {key: value for key, value in recipe_case().items() if key != "ascension"},
                recipe_case(character="necromancer"),
                recipe_case(ascension=21),
                recipe_case(record=RECORD.decode()),
                recipe_case(entry={**recipe_entry(), "extra": 1}),
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    load_neural_cases(self.write(root, [bad]))
            # Literal Standard entries keep their own shape: character and ascension come from the entry.
            literal = {"case_id": "c", "lineage_id": "l", "mode": "standard-standalone", "environment_seed": 3,
                       "cohort": "k", "entry": {"id": "e", "character": "ironclad", "ascension": 20,
                                                "encounter": "cultist", "hp": 70, "max_hp": 80, "gold": 99,
                                                "deck": [{"card": "strike", "upgrades": 0}], "relics": [],
                                                "potions": [None]}}
            self.assertEqual(load_neural_cases(self.write(root, [literal])).cases[0].character, "ironclad")
            with self.assertRaises(ValueError):
                load_neural_cases(self.write(root, [{**literal, "character": "ironclad", "ascension": 20}]))

    def test_carried_record_is_bound_by_sha(self):
        def make(entry, record, mode="standard-standalone"):
            return NeuralCase("c", "l", mode, SEED, "k", entry["id"] if entry else None, entry, None,
                              "ironclad", 20, record=record)

        self.assertIs(make(recipe_entry(), RECORD).record, RECORD)
        self.assertIsNone(make(recipe_entry(), None).record)
        for record in (RECORD + b" ", b"", RECORD.decode(), bytearray(RECORD)):
            with self.subTest(record=type(record).__name__), self.assertRaises(ValueError):
                make(recipe_entry(), record)
        literal = {"id": "e", "character": "ironclad", "ascension": 20, "encounter": "cultist", "hp": 70,
                   "max_hp": 80, "gold": 99, "deck": [{"card": "strike", "upgrades": 0}], "relics": [],
                   "potions": [None]}
        self.assertIsNone(make(literal, None).record)
        with self.assertRaises(ValueError):
            make(literal, RECORD)  # only a recipe entry carries a record
        with self.assertRaises(ValueError):
            NeuralCase("c", "l", "standard-run", SEED, "k", None, None, None, "ironclad", 20, record=RECORD)
        with self.assertRaises(ValueError):
            make(recipe_entry(steps=-3), None)


if __name__ == "__main__":
    unittest.main()
