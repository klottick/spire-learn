"""Elite-readiness probe on the pinned Gym (``--elite-probe`` route; runtime container only, CPU).

Plays real probe fights with the S1 student on a standalone compact Standard combat env. numpy, torch and
the Gym are imported lazily, never at discovery. A missing S1 fails the route; it never skips it.
"""

from __future__ import annotations

import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
ELITES = ROOT / "configs/neural/run-decisions/act-elites.json"
# The receipted Ruling-1 import of S1 (epoch_import.PINNED_IMPORTS["s1"]): the only S1 loadable in gym-1.2.9.
S1 = ROOT / "artifacts/development/neural-combat/epoch-import/gym-1.2.9/s1"
STARTER = tuple(sorted([("bash", 0, 0)] + [("defend", 0, 0)] * 4 + [("strike", 0, 0)] * 5))
RESEARCH_SEED = 2026113002


def _modules():
    try:
        import numpy  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("numpy is only importable in the runtime container")
    from scripts.neural import full_run_entry
    return full_run_entry


def s1_directory() -> Path:
    """The S1 import holding ``summary.json`` (the import directory itself; ``run-1/train`` for an old layout)."""
    for candidate in (S1, S1 / "run-1" / "train"):
        if (candidate / "summary.json").is_file():
            return candidate
    raise AssertionError(f"S1 is missing: no summary.json under {S1} (hard-link it into the gated root first)")


def starter(**changes):
    from spire_learn.neural.run_record import RunStateRecord

    fields = dict(character="ironclad", ascension=20, act=1, floor=6, hp=68, max_hp=75, gold=99, deck=STARTER,
                  relics=("burning_blood",), potions=(None, None), keys=(False, False, False))
    fields.update(changes)
    return RunStateRecord(**fields)


class EliteProbeNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = _modules()

    def player_factory(self):
        full = self.full
        from spire_learn.neural.policy_player import CheckpointPlayer
        from spire_learn.neural.schema import parse_combat_descriptor

        student = full.resolve_student(str(s1_directory()))
        identity, model_config = full.student_model()
        _, revision, _, _ = full._check_gym(None)
        schema = parse_combat_descriptor(full.compact_descriptor(), revision=revision)
        player = CheckpointPlayer(student["checkpoint"], schema, seed=0, model_config=model_config,
                                  expected_identity=identity, deterministic=True)
        return lambda: player

    def probe(self):
        from spire_learn.neural.elite_probe import EliteProbe, load_act_elites

        acts, _ = load_act_elites(ELITES)
        return EliteProbe(self.player_factory(), acts, fights_per_elite=2, research_seed=RESEARCH_SEED)

    def check(self, result, fights):
        self.assertEqual(result.fights, fights)
        for value in (result.mean_hp_loss, result.cpu_seconds):
            self.assertTrue(math.isfinite(value))
        self.assertLessEqual(result.capped, result.deaths)
        self.assertLessEqual(result.deaths, fights)

    def test_probe_plays_act1_elites_with_s1(self):
        ready, result = self.probe().ready(starter(), burning=False, decision_seed=1)
        self.check(result, 6)
        self.assertIsInstance(ready, bool)

    def test_burning_probe_four_types(self):
        _, result = self.probe().ready(starter(), burning=True, decision_seed=1)
        self.check(result, 12)

    def test_act_elites_in_encounter_vocabulary(self):
        from spire_lab.gymnasium import RunEnv
        from spire_learn.neural.elite_probe import load_act_elites

        env = RunEnv("ironclad", 20, profile="standard", partition="selection")
        try:
            vocabulary = set(env.observation_spec()["vocabularies"]["encounter"])
        finally:
            env.close()
        acts, burning = load_act_elites(ELITES)
        for act, elites in acts.items():
            self.assertTrue(set(elites) <= vocabulary, (act, set(elites) - vocabulary))
        self.assertEqual(len(burning), 4)

    def test_constants_match_the_harness(self):
        from spire_learn.neural import elite_probe

        full = self.full
        self.assertEqual((elite_probe.TURN_CAP, elite_probe.FIGHT_CAP), (full.TURN_CAP, full.FIGHT_CAP))
        self.assertEqual(elite_probe.derive_seed(1, 2, "gremlin_nob", "-", 0),
                         full.label.derive_seed(1, 2, "gremlin_nob", "-", 0))

    def test_entry_with_bottle_and_neows_lament_accepted(self):
        from spire_lab.gymnasium import StandardCombatEnv
        from spire_learn.neural.elite_probe import catalog_entry
        from spire_learn.neural.entry_resources import CATALOG_SCHEMA_ID
        from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET

        held = starter(relics=("burning_blood", "bottled_flame", "neows_lament"),
                       relic_counters=(("neows_lament", 2),))
        entries, tags = [], set()
        for encounter, burning in (("lagavulin", None), ("gremlin_nob", "strength")):
            entry, entry_tags = catalog_entry(held, encounter, burning, None, {"bottled_flame": ("bash", 0, 0)})
            entries.append(entry)
            tags.update(entry_tags)
        self.assertEqual(tags, set())
        self.assertEqual(entries[0]["bottled_cards"]["bottled_flame"]["card"], "bash")
        catalog = {"catalog_schema_id": CATALOG_SCHEMA_ID, "profile_id": "standard-combat-v1", "entries": entries}
        env = StandardCombatEnv(catalog, partition="selection", observation="compact",
                                capacity_preset=STANDARD_COMPACT_PRESET)
        try:
            for entry in entries:
                _, info = env.reset(seed=3, options={"entry_id": entry["id"]})
                self.assertNotEqual(info.get("phase"), "terminal")
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
