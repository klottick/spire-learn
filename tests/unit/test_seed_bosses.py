"""Offline seed-derived act bosses (Task 2): seed parsing, the validation counts and pass rule, and the rule
that no play-time module reaches ``seed_bosses`` (Ruling P2). Synthetic seeds and runs only."""

from __future__ import annotations

import ast
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts.neural import seed_boss_validate_entry as entry
from spire_learn.neural import expert_decisions as ed
from spire_learn.neural import seed_bosses as sb

ROOT = Path(__file__).resolve().parents[2]
ENCOUNTERS = ed._encounter_map()
CHARACTERS = ("IRONCLAD", "THE_SILENT", "DEFECT", "WATCHER")
BOSS_FLOORS = {1: 16, 2: 33, 3: 50}


def _run(timestamp: int, seed: object, character: str = "IRONCLAD", bosses: dict[int, str] | None = None,
         **extra) -> dict:
    """A minimal A20 run log naming ``bosses`` (act -> logged encounter name) on the boss floors."""
    bosses = bosses or {}
    run = {"timestamp": timestamp, "ascension_level": 20, "floor_reached": 1 + max(BOSS_FLOORS[a] for a in bosses)
           if bosses else 5, "character_chosen": character, "seed_played": seed, "is_daily": False,
           "chose_seed": False, "damage_taken": [{"floor": BOSS_FLOORS[a], "enemies": name, "damage": 10, "turns": 5}
                                                 for a, name in sorted(bosses.items())]}
    run.update(extra)
    return run


def _write(directory: Path, run: dict) -> None:
    (directory / f"{run['timestamp']}.json").write_text(json.dumps(run))


class DerivationTest(unittest.TestCase):
    def test_java_random_reference_value(self):
        # java.util.Random(42).nextInt() is the widely published -1170105035.
        self.assertEqual(sb._JavaRandom(42).next_bits(32), -1170105035)

    def test_parse_seed(self):
        self.assertEqual(sb.parse_seed("123"), 123)
        self.assertEqual(sb.parse_seed("-9223372036854775808"), -(1 << 63))
        self.assertEqual(sb.parse_seed(77), 77)
        for bad in ("", "abc", "12x", "9223372036854775808", True, None, 1.5, " 12", "+5"):
            self.assertIsNone(sb.parse_seed(bad), bad)

    def test_derived_bosses_are_deterministic_pool_members(self):
        for seed in (0, 1, -1, 123456789, -(1 << 63), (1 << 63) - 1):
            bosses = sb.derived_bosses(seed)
            self.assertEqual(bosses, sb.derived_bosses(seed))
            for act, name in zip((1, 2, 3), bosses):
                self.assertIn(name, sb.BOSS_POOLS[act])
                self.assertIn(name, ENCOUNTERS)

    def test_boss_from_seed_maps_to_gym_ids_when_enabled(self):
        with mock.patch.object(sb, "DERIVATION_VALIDATED", True):
            names = sb.derived_bosses(4242)
            for act in (1, 2, 3):
                self.assertEqual(sb.boss_from_seed("4242", act, "ironclad"), ENCOUNTERS[names[act - 1]])
            self.assertIsNone(sb.boss_from_seed("4242", 4, "ironclad"))
            self.assertIsNone(sb.boss_from_seed("4242", 0, "ironclad"))
            self.assertIsNone(sb.boss_from_seed("4242", 1, "necromancer"))

    def test_boss_from_seed_abstains_unless_validated(self):
        with mock.patch.object(sb, "DERIVATION_VALIDATED", False):
            for act in (1, 2, 3, 4):
                self.assertIsNone(sb.boss_from_seed("4242", act, "ironclad"))

    def test_unparseable_seed_returns_none_and_is_counted(self):
        with mock.patch.object(sb, "DERIVATION_VALIDATED", True):
            self.assertIsNone(sb.boss_from_seed("not-a-seed", 1, "ironclad"))
            self.assertIsNone(sb.boss_from_seed(None, 1, "ironclad"))
        with tempfile.TemporaryDirectory() as tmp:
            _write(Path(tmp), _run(1, "not-a-seed", bosses={1: "Hexaghost", 2: "Champ"}))
            report = entry.validate([Path(tmp)], ENCOUNTERS)
        cell = report["characters"]["ironclad"]
        self.assertEqual(cell["1"], {"logged": 1, "derived_equal": 0, "derived_differ": 0, "unparseable": 1})
        self.assertEqual(cell["2"]["unparseable"], 1)
        self.assertEqual(cell["3"], {"logged": 0, "derived_equal": 0, "derived_differ": 0, "unparseable": 0})
        self.assertFalse(report["passed"])


class ValidateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _matching(self, timestamp: int, seed: int, character: str, acts: tuple[int, ...]) -> dict:
        names = sb.derived_bosses(seed)
        return _run(timestamp, str(seed), character, {act: names[act - 1] for act in acts})

    def _all_characters_matching(self) -> None:
        for i, character in enumerate(CHARACTERS):
            _write(self.dir, self._matching(100 + i, 1000 + i, character, (1, 2, 3)))

    def test_validate_counts_and_pass_rule(self):
        self._all_characters_matching()
        _write(self.dir, self._matching(200, 77, "IRONCLAD", (1,)))  # died in act 2: one logged act
        report = entry.validate([self.dir], ENCOUNTERS)
        self.assertTrue(report["passed"])
        self.assertEqual(report["characters"]["ironclad"]["1"],
                         {"logged": 2, "derived_equal": 2, "derived_differ": 0, "unparseable": 0})
        self.assertEqual(report["characters"]["ironclad"]["2"]["logged"], 1)
        self.assertEqual(report["characters"]["watcher"]["3"]["derived_equal"], 1)
        self.assertEqual(report["runs"], 5)

        wrong = self._matching(300, 4242, "DEFECT", (1, 2))
        act2 = sb.derived_bosses(4242)[1]
        wrong["damage_taken"][1]["enemies"] = next(b for b in sb.BOSS_POOLS[2] if b != act2)
        _write(self.dir, wrong)
        report = entry.validate([self.dir], ENCOUNTERS)
        self.assertFalse(report["passed"])
        self.assertEqual(report["characters"]["defect"]["2"],
                         {"logged": 2, "derived_equal": 1, "derived_differ": 1, "unparseable": 0})

    def test_pass_needs_all_four_characters(self):
        for i, character in enumerate(CHARACTERS[:3]):
            _write(self.dir, self._matching(100 + i, 1000 + i, character, (1, 2, 3)))
        self.assertFalse(entry.validate([self.dir], ENCOUNTERS)["passed"])

    def test_exclusions_are_counted_not_compared(self):
        self._all_characters_matching()
        bad = {1: next(b for b in sb.BOSS_POOLS[1] if b != sb.derived_bosses(9)[0])}
        _write(self.dir, _run(400, "9", bosses=bad, is_daily=True))
        _write(self.dir, _run(401, "9", bosses=bad, chose_seed=True))
        _write(self.dir, _run(402, "9", bosses=bad, ascension_level=19))
        (self.dir / "403.json").write_text("{not json")
        report = entry.validate([self.dir], ENCOUNTERS)
        self.assertTrue(report["passed"])
        self.assertEqual(report["exclusions"],
                         {"non_a20": 1, "daily": 1, "chosen_seed": 1, "trial": 0, "endless": 0, "malformed": 1})
        self.assertEqual(report["runs"], 4)

    def test_report_holds_aggregates_only(self):
        self._all_characters_matching()
        text = json.dumps(entry.validate([self.dir], ENCOUNTERS))
        for i in range(4):
            self.assertNotIn(str(1000 + i), text)  # no seeds
            self.assertNotIn(f"{100 + i}.json", text)  # no run files

    def test_main_writes_report_and_refuses_overwrite(self):
        self._all_characters_matching()
        out = self.dir / "out" / "validation.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(entry.main(["--raw", str(self.dir), "--output", str(out)]), 0)
        self.assertTrue(json.loads(out.read_text())["passed"])
        with self.assertRaises(SystemExit):
            entry.main(["--raw", str(self.dir), "--output", str(out)])


PLAY_TIME = ("spire_learn.neural.stage1_player", "spire_learn.neural.run_record", "spire_learn.neural.run_policy",
             "spire_learn.neural.run_policy_features", "spire_learn.neural.path_rules",
             "spire_learn.neural.elite_probe", "scripts.neural.full_run_entry")
SEED_BOSSES = "spire_learn.neural.seed_bosses"


def _module_file(name: str) -> Path | None:
    base = ROOT / "src" / Path(*name.split(".")) if name.startswith("spire_learn") else ROOT / Path(*name.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    return None


def _imports(name: str, path: Path) -> set[str]:
    """Every in-repo module ``path`` imports (any scope), with ``from X import y`` also naming ``X.y``."""
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[:len(parts) - node.level + 1] + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            found.add(base)
            found.update(f"{base}.{alias.name}" for alias in node.names)
    return {module for module in found if module.split(".")[0] in ("spire_learn", "scripts")}


def _closure(root: str) -> set[str]:
    seen: set[str] = set()
    todo = [root]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        parents = [".".join(name.split(".")[:i]) for i in range(1, name.count(".") + 1)]
        todo += [parent for parent in parents if parent not in seen]  # importing a.b runs a/__init__.py
        path = _module_file(name)
        if path is not None:
            todo += _imports(name, path) - seen
    return {name for name in seen if _module_file(name) is not None}


class ImportBoundaryTest(unittest.TestCase):
    def test_no_play_time_module_imports_seed_bosses(self):
        for root in PLAY_TIME:
            self.assertIsNotNone(_module_file(root), root)
            closure = _closure(root)
            self.assertGreater(len(closure), 1, root)
            self.assertNotIn(SEED_BOSSES, closure, root)

    def test_scanner_sees_offline_imports(self):
        self.assertIn(SEED_BOSSES, _closure("scripts.neural.seed_boss_validate_entry"))
