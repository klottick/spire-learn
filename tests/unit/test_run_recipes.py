"""The run-sourced Gym recipe contract (stage 3, Task 2): entry ids, the catalog envelope and start classes."""

from __future__ import annotations

import hashlib
import unittest
from unittest.mock import patch

from spire_learn.neural import run_recipes

RECORD = b'{"steps": [], "secret": "fake record bytes"}'


class FakeUnsupported(NotImplementedError):
    """Stands in for ``spire_lab._native.RunUnsupportedBoundaryError``."""


class FakeInput(ValueError):
    """Stands in for ``spire_lab._native.RunInputError``."""


class FakeCombatEnv:
    """Records its construction and raises the scripted error, if any."""

    error: BaseException | None = None
    made: list = []

    def __init__(self, catalog, *, records, partition):
        type(self).made.append({"catalog": catalog, "records": records, "partition": partition, "env": self})
        self.closed = False
        if type(self).error is not None:
            raise type(self).error

    def close(self):
        self.closed = True


class RecipeEntryIdTests(unittest.TestCase):
    def test_recipe_entry_id(self):
        self.assertEqual(run_recipes.recipe_entry_id("run-000/fight-003"), "run-000_fight-003")
        self.assertEqual(run_recipes.recipe_entry_id("run-65535/fight-120"), "run-65535_fight-120")
        for case_id in ("run-00/fight-000", "smoke-00/fight-000", "run-000/fight-00", "run-000_fight-000",
                        "run-000/fight-000/x", " run-000/fight-000", "run-000/fight-0a0", "run-" + "1" * 60 + "/fight-000",
                        "", None, 7):
            with self.subTest(case_id=case_id), self.assertRaises(ValueError):
                run_recipes.recipe_entry_id(case_id)

    def test_entry_ids_match_the_gym_pattern(self):
        entry_id = run_recipes.recipe_entry_id("run-012/fight-034")
        self.assertRegex(entry_id, r"\A[A-Za-z0-9_-]{1,64}\Z")


class RecipeCatalogTests(unittest.TestCase):
    def test_recipe_entry_and_catalog_envelope(self):
        sha = hashlib.sha256(RECORD).hexdigest()
        entry = run_recipes.recipe_entry("run-000_fight-001", sha, 17)
        self.assertEqual(entry, {"id": "run-000_fight-001", "recipe": {"record_sha256": sha, "steps": 17}})
        catalog = run_recipes.recipe_catalog([entry])
        self.assertEqual(catalog, {"catalog_schema_id": "spire-gym-standard-combat-catalog-v1",
                                   "profile_id": "standard-combat-v1", "entries": [entry]})
        self.assertIsNot(catalog["entries"][0], entry)

    def test_recipe_entry_refuses_bad_fields(self):
        sha = hashlib.sha256(RECORD).hexdigest()
        for entry_id, digest, steps in (("run-000/fight-001", sha, 1), ("x" * 65, sha, 1), ("ok", sha.upper(), 1),
                                        ("ok", sha[:-1], 1), ("ok", sha, -1), ("ok", sha, True), ("ok", sha, 1.0)):
            with self.subTest(entry_id=entry_id, steps=steps), self.assertRaises(ValueError):
                run_recipes.recipe_entry(entry_id, digest, steps)

    def test_recipe_catalog_respects_the_gym_entry_limits(self):
        sha = hashlib.sha256(RECORD).hexdigest()
        entries = [run_recipes.recipe_entry(f"e{i}", sha, i) for i in range(257)]
        self.assertEqual(len(run_recipes.recipe_catalog(entries[:256])["entries"]), 256)
        for bad in ([], entries, [entries[0], entries[0]]):
            with self.subTest(count=len(bad)), self.assertRaises(ValueError):
                run_recipes.recipe_catalog(bad)


class ClassifyStartTests(unittest.TestCase):
    def setUp(self):
        FakeCombatEnv.error = None
        FakeCombatEnv.made = []
        patcher = patch.object(run_recipes, "_gym", return_value=(FakeCombatEnv, FakeUnsupported, FakeInput))
        patcher.start()
        self.addCleanup(patcher.stop)

    def classify(self, error=None):
        FakeCombatEnv.error = error
        return run_recipes.classify_start(RECORD, 42, "run-003_fight-007", partition="train")

    def test_classify_start_mapping(self):
        self.assertEqual(self.classify(), "supported")
        made, = FakeCombatEnv.made
        sha = hashlib.sha256(RECORD).hexdigest()
        self.assertEqual(made["catalog"], run_recipes.recipe_catalog([run_recipes.recipe_entry("run-003_fight-007", sha, 42)]))
        self.assertEqual((made["records"], made["partition"]), ([RECORD], "train"))
        self.assertTrue(made["env"].closed)

        self.assertEqual(self.classify(FakeUnsupported("recipe: the prefix does not stop at a supported combat decision")),
                         "unsupported_boundary")
        for message in sorted(run_recipes.INCOMPATIBLE_REPLAY_MESSAGES):
            with self.subTest(message=message):
                self.assertEqual(self.classify(FakeInput(message)), "incompatible_replay")

        # Every other refusal or error is a fault: it propagates unchanged.
        for error in (FakeInput("recipe: record is not JSON"), FakeInput("recipe.record_sha256: record not supplied"),
                      FakeInput("records: a record exceeds 8 MiB"), FakeInput("Run identity mismatch (detail)"),
                      RuntimeError("native Run fault; inspect privileged reproduction"), KeyError("x")):
            with self.subTest(error=error), self.assertRaises(type(error)) as raised:
                self.classify(error)
            self.assertIs(raised.exception, error)

    def test_classify_start_validates_inputs_before_the_gym(self):
        for record, steps, entry_id in ((b"", 1, "e"), ("text", 1, "e"), (RECORD, -1, "e"), (RECORD, 1, "bad/id")):
            with self.subTest(steps=steps, entry_id=entry_id), self.assertRaises(ValueError):
                run_recipes.classify_start(record, steps, entry_id, partition="train")
        self.assertEqual(FakeCombatEnv.made, [])

    def test_start_classes(self):
        self.assertEqual(run_recipes.START_CLASSES,
                         ("supported", "unsupported_boundary", "incompatible_replay", "censored"))


if __name__ == "__main__":
    unittest.main()
