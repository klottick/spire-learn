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
         fights: dict[int, tuple[str, str]] | None = None, **extra) -> dict:
    """A minimal A20 run log: ``bosses`` (act -> logged name) on the boss floors and ``fights`` (floor -> (room,
    name)) elsewhere; other floors are rest sites, and each act's treasure floor is a boss chest (None)."""
    bosses, fights = bosses or {}, dict(fights or {})
    fights.update({BOSS_FLOORS[act]: ("B", name) for act, name in bosses.items()})
    reached = max([5, *fights]) + 1
    path = [None if floor in (17, 34) else fights.get(floor, ("R", ""))[0] for floor in range(1, reached + 1)]
    run = {"timestamp": timestamp, "ascension_level": 20, "floor_reached": reached, "character_chosen": character,
           "seed_played": seed, "is_daily": False, "chose_seed": False, "path_per_floor": path,
           "damage_taken": [{"floor": floor, "enemies": name, "damage": 10, "turns": 5}
                            for floor, (_room, name) in sorted(fights.items())]}
    run.update(extra)
    return run


def _act1_fights(seed: int, hallway: int = 3, elites: int = 2) -> dict[int, tuple[str, str]]:
    """Act 1 fights as ``seed`` derives them: ``hallway`` monster rooms, then ``elites`` elite rooms."""
    act1 = sb.derivation(seed)[0]
    rooms = [("M", name) for name in act1.hallway[:hallway]] + [("E", name) for name in act1.elites[:elites]]
    return {floor: room for floor, room in enumerate(rooms, start=1)}


def _verified(timestamp: int, seed: int, character: str = "IRONCLAD", acts: tuple[int, ...] = (1, 2, 3),
              **extra) -> dict:
    """A seed-verified run (five matching act 1 fights) logging the derived bosses of ``acts``."""
    names = sb.derived_bosses(seed)
    return _run(timestamp, str(seed), character, {act: names[act - 1] for act in acts}, _act1_fights(seed), **extra)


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

    def test_public_boss_entry_points(self):
        self.assertFalse(hasattr(sb, "boss_from_seed"))
        public = {name for name in dir(sb) if "boss" in name and not name.startswith("_") and callable(getattr(sb, name))}
        self.assertEqual(public, {"derived_bosses", "verified_boss", "boss_status"})  # derived_bosses: names, bare seed

    def test_roll_past_the_weights_raises(self):
        class Draw:
            def unit_float(self):
                return 0.75

        with self.assertRaises(sb.SeedDerivationError):
            sb._roll([("a", 0.25), ("b", 0.25)], Draw())
        self.assertTrue(issubclass(sb.SeedDerivationError, ValueError))

    def test_unparseable_seed_returns_none_and_is_counted(self):
        with mock.patch.object(sb, "DERIVATION_VALIDATED", True):
            self.assertIsNone(sb.verified_boss(_run(1, None, fights=_act1_fights(5)), 1))
            run = _run(1, "not-a-seed", bosses={1: "Hexaghost", 2: "Champ"}, fights=_act1_fights(5))
            self.assertFalse(sb.verify_run(run, "ironclad"))
            self.assertIsNone(sb.verified_boss(run, 3))
        with tempfile.TemporaryDirectory() as tmp:
            _write(Path(tmp), run)
            report = entry.validate([Path(tmp)], ENCOUNTERS)
        diagnostic = report["all_runs_diagnostic"]["characters"]["ironclad"]
        self.assertEqual(diagnostic["1"], {"logged": 1, "derived_equal": 0, "derived_differ": 0, "unparseable": 1})
        self.assertEqual(diagnostic["2"]["unparseable"], 1)
        self.assertEqual(diagnostic["3"], {"logged": 0, "derived_equal": 0, "derived_differ": 0, "unparseable": 0})
        self.assertEqual(report["verification"]["ironclad"], {"runs": 1, "verified": 0, "unverified": 1})
        self.assertEqual(report["characters"]["ironclad"]["1"]["logged"], 0)
        self.assertFalse(report["passed"])


class VerificationTest(unittest.TestCase):
    def test_verify_run_requires_all_fights_match_and_min_five(self):
        seed = 31337
        self.assertTrue(sb.verify_run(_run(1, str(seed), fights=_act1_fights(seed)), "ironclad"))
        self.assertEqual(sb.seed_check(_run(1, str(seed), fights=_act1_fights(seed))),
                         sb.SeedCheck(parseable=True, compared=5, mismatched=0))
        four = _run(1, str(seed), fights=_act1_fights(seed, elites=1))
        self.assertFalse(sb.verify_run(four, "ironclad"))  # every fight matches, but only four were compared
        fights = _act1_fights(seed)
        room, name = fights[2]
        fights[2] = (room, next(n for n, _ in sb._ENCOUNTERS[1][0] if n != name))
        self.assertFalse(sb.verify_run(_run(1, str(seed), fights=fights), "ironclad"))  # one mismatch
        fights = _act1_fights(seed)
        fights[6] = ("?", "Masked Bandits")  # an event fight is not drawn from the act's lists
        fights[16] = ("B", "Hexaghost")  # nor is a boss, whatever it is
        self.assertTrue(sb.verify_run(_run(1, str(seed), fights=fights), "ironclad"))
        self.assertFalse(sb.verify_run(_run(1, str(seed), fights=_act1_fights(seed)), "necromancer"))
        self.assertFalse(sb.verify_run(_run(1, "x", fights=_act1_fights(seed)), "ironclad"))

    def test_verify_run_reads_later_acts(self):
        seed = 2718
        second = sb.derivation(seed)[1]
        fights = _act1_fights(seed, hallway=2, elites=1)
        fights.update({18: ("M", second.hallway[0]), 19: ("E", second.elites[0])})
        run = _run(1, str(seed), fights=fights)
        self.assertEqual(sb.seed_check(run).compared, 5)
        self.assertTrue(sb.verify_run(run, "ironclad"))
        fights[20] = ("M", second.hallway[0])  # the second act 2 hallway fight is a different draw
        self.assertFalse(sb.verify_run(_run(1, str(seed), fights=fights), "ironclad"))

    def test_verified_boss_abstains_on_derivation_error(self):
        run = _run(1, "31337")
        with mock.patch.object(sb, "derivation", side_effect=sb.SeedDerivationError("unsupported draw")):
            self.assertIsNone(sb.verified_boss(run, 1))
            self.assertEqual(sb.boss_status(run, 1), "abstained")

    def test_verified_boss_none_when_unverified_or_disabled(self):
        seed = 31337
        verified = _run(1, str(seed), fights=_act1_fights(seed))
        unverified = _run(1, str(seed), fights=_act1_fights(seed, elites=1))
        names = sb.derived_bosses(seed)
        with mock.patch.object(sb, "DERIVATION_VALIDATED", True):
            for act in (1, 2, 3):
                self.assertEqual(sb.verified_boss(verified, act), ENCOUNTERS[names[act - 1]])
                self.assertIsNone(sb.verified_boss(unverified, act))
                self.assertEqual(sb.boss_status(verified, act), "verified")
                self.assertEqual(sb.boss_status(unverified, act), "unverified")
            self.assertIsNone(sb.verified_boss(verified, 4))
            with self.assertRaises(ValueError):  # as the record builder does for an unknown character
                sb.verified_boss(dict(verified, character_chosen="NECROMANCER"), 1)
        with mock.patch.object(sb, "DERIVATION_VALIDATED", False):
            for act in (1, 2, 3):
                self.assertIsNone(sb.verified_boss(verified, act))


class ValidateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _all_characters_verified(self) -> None:
        for i, character in enumerate(CHARACTERS):
            _write(self.dir, _verified(100 + i, 1000 + i, character))

    def test_validate_counts_and_pass_rule(self):
        self._all_characters_verified()
        _write(self.dir, _verified(200, 77, acts=(1,), floor_reached=20))  # died in act 2: its boss is unreached
        report = entry.validate([self.dir], ENCOUNTERS)
        self.assertTrue(report["passed"])
        self.assertEqual(report["characters"]["ironclad"]["1"],
                         {"logged": 2, "derived_equal": 2, "derived_differ": 0, "unparseable": 0})
        self.assertEqual(report["characters"]["ironclad"]["2"]["logged"], 1)
        self.assertEqual(report["characters"]["watcher"]["3"]["derived_equal"], 1)
        self.assertEqual(report["coverage"]["ironclad"], {"unreached_acts_derived": 1})
        self.assertEqual(report["runs"], 5)

        wrong = _verified(300, 4242, "DEFECT", acts=(1, 2))
        act2 = sb.derived_bosses(4242)[1]
        boss_row = next(row for row in wrong["damage_taken"] if row["floor"] == 33)
        boss_row["enemies"] = next(b for b in sb.BOSS_POOLS[2] if b != act2)
        _write(self.dir, wrong)
        report = entry.validate([self.dir], ENCOUNTERS)
        self.assertFalse(report["passed"])
        self.assertEqual(report["characters"]["defect"]["2"],
                         {"logged": 2, "derived_equal": 1, "derived_differ": 1, "unparseable": 0})

    def test_validate_gate_counts_only_verified_runs(self):
        self._all_characters_verified()
        seed = 555
        wrong_boss = next(b for b in sb.BOSS_POOLS[1] if b != sb.derived_bosses(seed)[0])
        # Too few fights to verify, and a boss the seed does not derive: diagnostic only.
        _write(self.dir, _run(500, str(seed), "WATCHER", {1: wrong_boss}, _act1_fights(seed, elites=1)))
        report = entry.validate([self.dir], ENCOUNTERS)
        self.assertTrue(report["passed"])
        self.assertEqual(report["verification"]["watcher"], {"runs": 2, "verified": 1, "unverified": 1})
        self.assertEqual(report["characters"]["watcher"]["1"],
                         {"logged": 1, "derived_equal": 1, "derived_differ": 0, "unparseable": 0})
        self.assertEqual(report["all_runs_diagnostic"]["characters"]["watcher"]["1"],
                         {"logged": 2, "derived_equal": 1, "derived_differ": 1, "unparseable": 0})
        self.assertEqual(report["coverage"]["watcher"], {"unreached_acts_derived": 0})
        year = next(iter(report["verified_share_by_year"].values()))
        self.assertEqual(year, {"runs": 5, "verified": 4, "verified_share": 0.8})

    def test_pass_needs_all_four_characters_verified(self):
        for i, character in enumerate(CHARACTERS[:3]):
            _write(self.dir, _verified(100 + i, 1000 + i, character))
        _write(self.dir, _run(103, "1003", "WATCHER", {1: sb.derived_bosses(1003)[0]}))  # no fights: unverified
        self.assertFalse(entry.validate([self.dir], ENCOUNTERS)["passed"])

    def test_exclusions_are_counted_not_compared(self):
        self._all_characters_verified()
        bad = {1: next(b for b in sb.BOSS_POOLS[1] if b != sb.derived_bosses(9)[0])}
        _write(self.dir, _run(400, "9", bosses=bad, fights=_act1_fights(9), is_daily=True))
        _write(self.dir, _run(401, "9", bosses=bad, fights=_act1_fights(9), chose_seed=True))
        _write(self.dir, _run(402, "9", bosses=bad, fights=_act1_fights(9), ascension_level=19))
        (self.dir / "403.json").write_text("{not json")
        report = entry.validate([self.dir], ENCOUNTERS)
        self.assertTrue(report["passed"])
        self.assertEqual(report["exclusions"],
                         {"non_a20": 1, "daily": 1, "chosen_seed": 1, "trial": 0, "endless": 0, "malformed": 1})
        self.assertEqual(report["runs"], 4)

    def test_report_holds_aggregates_only(self):
        self._all_characters_verified()
        text = json.dumps(entry.validate([self.dir], ENCOUNTERS))
        for i in range(4):
            self.assertNotIn(str(1000 + i), text)  # no seeds
            self.assertNotIn(f"{100 + i}.json", text)  # no run files

    def test_main_writes_report_and_refuses_overwrite(self):
        self._all_characters_verified()
        out = self.dir / "out" / "validation.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(entry.main(["--raw", str(self.dir), "--output", str(out)]), 0)
        self.assertTrue(json.loads(out.read_text())["passed"])
        with self.assertRaises(SystemExit):
            entry.main(["--raw", str(self.dir), "--output", str(out)])


class WiringTest(unittest.TestCase):
    def test_dataset_build_passes_verified_boss(self):
        from scripts.neural import expert_dataset_entry as dataset
        seen = []

        def fake_decisions(run, names, events, **kwargs):
            seen.append(kwargs.get("boss_source"))
            return [], [], []

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(dataset.ed, "decisions", fake_decisions), \
                contextlib.redirect_stderr(io.StringIO()):
            raw = Path(tmp) / "raw"
            raw.mkdir()
            _write(raw, _verified(1, 31337))
            dataset.build([raw], ROOT / "configs/neural/standard/name-aliases.json",
                          ROOT / "configs/neural/run-decisions/event-map.json", Path(tmp) / "out")
            coverage = json.loads((Path(tmp) / "out" / "coverage.json").read_text())
        self.assertEqual(seen, [sb.verified_boss])
        self.assertEqual(coverage["boss_source"]["name"], "seed_bosses.verified_boss")
        self.assertTrue(sb.DERIVATION_VALIDATED)


PLAY_TIME = ("spire_learn.neural.expert_decisions", "spire_learn.neural.stage1_player", "spire_learn.neural.run_record", "spire_learn.neural.run_policy",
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
