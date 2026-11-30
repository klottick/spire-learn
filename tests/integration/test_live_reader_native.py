"""Live reader check on real Gym Standard Runs (``--live-reader-check`` route; runtime container only).

Plays 3 A20 runs per character (combat by ``teacher:current-v2``, the non-combat heuristic) and, at every
non-combat boundary, checks ``RunObservationReader`` and the event map against the live public observation:

- the record is well formed (HP, deck, published potion slots, relic counters on held relics);
- ``decision_type``/``options`` do not raise, and strong-type and map options are legal, distinct and of a known kind;
- map nodes carry only the allow-listed columns (``resolved_room`` only where ``visited == 1``);
- every first-stage event option the Gym offers is in the event map's stage table (``requires`` and
  ``exclusive`` ignored); the requires-filtered difference is recorded, not asserted;
- the first boundary of a run (Neow) equals ``expert_decisions.record_at`` for a synthetic A20 starter run.

Evidence (public data only) goes to ``live-reader-check.json`` under ``SPIRE_LEARN_RUNNER_OUTPUT``.
numpy and the Gym are imported lazily, never at discovery.
"""

from __future__ import annotations

from collections import Counter
import copy
import json
import os
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
TEACHERS = ROOT / "configs/neural/search-teacher-gym-1.2.4/teachers-v2.json"
EVENT_MAP = ROOT / "configs/neural/run-decisions/event-map.json"
ALIASES = ROOT / "configs/neural/standard/name-aliases.json"
BASE_RUN = ROOT / "tests/fixtures/neural/runs/ironclad-base.json"
CHARACTERS = ("ironclad", "silent", "defect", "watcher")
CHAR_BLOCK = {"ironclad": 0, "silent": 1, "defect": 2, "watcher": 3}
RUNS_PER_CHARACTER = 3
RESEARCH_SEED = 2026113001
FLOOR0_FIELDS = ("character", "ascension", "act", "floor", "hp", "max_hp", "gold", "deck", "relics", "potions", "keys")
EVIDENCE = {"schema": "spire-learn-live-reader-check-v1", "characters": {}, "floor0": {}}


def _modules():
    try:
        import numpy
    except ImportError:
        raise unittest.SkipTest("numpy is only importable in the runtime container")
    from scripts.neural import full_run_entry
    return numpy, full_run_entry


def _output_parent():
    runner = os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT")
    if not runner:
        raise unittest.SkipTest("the live reader check writes under SPIRE_LEARN_RUNNER_OUTPUT (runtime container)")
    return Path(runner)


def _write_evidence(parent: Path) -> None:
    (parent / "live-reader-check.json").write_text(json.dumps(EVIDENCE, indent=1, sort_keys=True) + "\n",
                                                   encoding="utf-8")


def _seed(full, character: str, index: int) -> int:
    ordinal = 2 ** 35 + CHAR_BLOCK[character] * 2 ** 22 + index
    return full.environment_seed_for("selection", replica=0, ordinal=ordinal)


def _starter_run(character: str) -> dict:
    run = copy.deepcopy(json.loads(BASE_RUN.read_text(encoding="utf-8")))
    from spire_learn.neural.run_states import CHARACTERS as LOG_NAMES

    run["character_chosen"] = next(name for name, value in LOG_NAMES.items() if value == character)
    run["ascension_level"] = 20
    return run


def _expected_floor0(character: str):
    from spire_learn.neural import expert_decisions as ed
    from spire_learn.neural.run_states import Drop
    from spire_learn.neural.standard_names import load_aliases

    record = ed.record_at(_starter_run(character), 0, load_aliases(ALIASES), None, after_fight=False)
    if isinstance(record, Drop):
        raise AssertionError(f"the synthetic {character} starter run does not rebuild: {record}")
    return record


def _floor0_diff(live, expected) -> dict:
    return {name: {"live": getattr(live, name), "log": getattr(expected, name)}
            for name in FLOOR0_FIELDS if getattr(live, name) != getattr(expected, name)}


def _table(event_map, gym_event: str, stage: int):
    """The stage's every row as the Options ``EventMap.options`` builds (``requires``/``exclusive`` ignored)."""
    from spire_learn.neural.run_record import Option

    rows = event_map._stages.get(gym_event, {}).get(stage)
    if rows is None:
        return None
    return [Option("event_option", f"{gym_event}:{row['choice_kind']}", extra=(-1,)) if "choice_kind" in row
            else Option("event_option", gym_event, extra=(stage, row["option"])) for row in rows]


class Checker:
    """Runs the per-boundary checks and collects evidence; failures are listed, not raised mid-run."""

    def __init__(self, np, character, event_map):
        self.np, self.character, self.event_map = np, character, event_map
        self.boundaries = Counter()
        self.events_seen = Counter()
        self.failures, self.mismatches, self.requires_differences = [], [], []
        self.floor0 = []
        self.env = self.reader = self.job = None
        self.first = True

    def begin(self, env, job):
        from spire_learn.neural.run_record import RunObservationReader

        self.env, self.job, self.first = env, job, True
        self.reader = RunObservationReader(env.observation_spec())

    def _fail(self, text):
        self.failures.append(f"{self.job.run_id}: {text}")

    def boundary(self, observation, legal):
        from spire_learn.neural.run_record import MAP_COLUMNS, OPTION_KINDS, STRONG_TYPES

        reader, legal = self.reader, [int(i) for i in legal]
        try:
            record = reader.record(observation)
        except Exception as error:  # noqa: BLE001 - recorded as a finding
            self._fail(f"record raised {type(error).__name__}: {error}")
            return
        if self.first:
            self.first = False
            diff = _floor0_diff(record, _expected_floor0(self.character))
            self.floor0.append({"run_id": self.job.run_id, "diff": diff})
            if diff:
                self._fail(f"floor-0 record differs from the log path: {diff}")
        if not 0 < record.hp <= record.max_hp:
            self._fail(f"hp {record.hp} / max_hp {record.max_hp} at floor {record.floor}")
        if not record.deck:
            self._fail(f"empty deck at floor {record.floor}")
        slots = sum(1 for row in range(len(observation["potions_occupied"])) if observation["potions_known"][row][0] == 1)
        if len(record.potions) != slots:
            self._fail(f"{len(record.potions)} potions for {slots} published slots at floor {record.floor}")
        if not {relic for relic, _ in record.relic_counters} <= set(record.relics):
            self._fail(f"relic counters {record.relic_counters} outside relics {record.relics}")
        try:
            decision = reader.decision_type(observation, legal)
        except Exception as error:  # noqa: BLE001
            self._fail(f"decision_type raised {type(error).__name__}: {error} at floor {record.floor}")
            return
        self.boundaries[str(decision)] += 1
        if decision in STRONG_TYPES or decision == "map":
            try:
                options = reader.options(observation, legal)
            except Exception as error:  # noqa: BLE001
                self._fail(f"options raised {type(error).__name__}: {error} ({decision}, floor {record.floor})")
                return
            indices = [index for index, _ in options]
            if not options:
                self._fail(f"no options for {decision} at floor {record.floor}")
            if not set(indices) <= set(legal) or len(set(indices)) != len(indices):
                self._fail(f"{decision} option indices {indices} not distinct legal actions {legal}")
            bad = [option.kind for _, option in options if option.kind not in OPTION_KINDS]
            if bad:
                self._fail(f"{decision} option kinds {bad} outside OPTION_KINDS")
            if decision == "event":
                self._event(record, observation, [option for _, option in options])
        allowed = {"row", *MAP_COLUMNS}
        for node in reader.map_nodes(observation):
            extra = set(node) - allowed - ({"resolved_room"} if node["visited"] == 1 else set())
            if extra:
                self._fail(f"map node {node['row']} carries {sorted(extra)} (visited {node['visited']})")

    def _event(self, record, observation, live):
        event = self.reader._event(observation)
        self.events_seen[str(event)] += 1
        stages = set()
        for option in live:
            if option.kind == "event_option" and option.extra == (-1,):
                gym_event, stage = option.ident.split(":")[0], 0
            elif option.kind == "event_option":
                gym_event, stage = option.ident, option.extra[0]
            else:
                gym_event, stage = event, None
            stages.add((gym_event, stage))
            table = None if stage is None else _table(self.event_map, gym_event, stage)
            if table is None or option not in table:
                self.mismatches.append({"run_id": self.job.run_id, "floor": record.floor, "event": gym_event,
                                        "stage": stage, "live_option": option.to_json(),
                                        "map_table": None if table is None else [o.to_json() for o in table]})
        for gym_event, stage in sorted(stages, key=str):
            if stage is None:
                continue
            expected, _ = self.event_map.options(gym_event, stage, record)
            if sorted(map(repr, expected)) != sorted(repr(o) for o in live if o.kind == "event_option"):
                self.requires_differences.append({"run_id": self.job.run_id, "floor": record.floor,
                                                  "event": gym_event, "stage": stage,
                                                  "live": [o.to_json() for o in live],
                                                  "map": [o.to_json() for o in expected]})


class LiveReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.np, cls.full = _modules()
        cls.parent = _output_parent()

    def _play_character(self, character):
        from spire_lab.gymnasium import RunEnv
        from spire_learn.neural.event_map import EventMap

        full = self.full
        teacher, _, _ = full.entry._teacher(TEACHERS, "current-v2", None, allow_uncalibrated=True)
        _, revision, _, _ = full._check_gym(teacher)
        context = full.PlayContext(player_kind="teacher", teacher=teacher, checkpoint=None, mapping=None,
                                   priority_path=str(ROOT / full.PRIORITY_PATH), gym_revision=revision)
        checker = Checker(self.np, character, EventMap.load(EVENT_MAP))
        original = full.noncombat_move

        def checked(heuristic, observation, legal, flags, rules, fallbacks):
            checker.boundary(observation, legal)
            return original(heuristic, observation, legal, flags, rules, fallbacks)

        runs = []
        full.noncombat_move = checked
        try:
            for index in range(RUNS_PER_CHARACTER):
                job = full.RunJob(index=index, seed=_seed(full, character, index),
                                  run_id=f"live-{character}-{index}", research_seed=RESEARCH_SEED)
                env = RunEnv(character, 20, profile="standard", partition="selection")
                try:
                    checker.begin(env, job)
                    result = full.play_run(env, job, context)
                finally:
                    env.close()
                run = result["run"]
                runs.append({"run_id": job.run_id, "floors_reached": run["floors_reached"],
                             "act_reached": run["act_reached"], "terminal_reason": run["terminal_reason"],
                             "censored": run["censored"]})
        finally:
            full.noncombat_move = original
        EVIDENCE["characters"][character] = {
            "boundaries_by_decision_type": dict(checker.boundaries), "event_boundaries": dict(checker.events_seen),
            "event_mismatches": checker.mismatches, "requires_differences": checker.requires_differences,
            "failures": checker.failures, "runs": runs,
            "floors_reached": [run["floors_reached"] for run in runs], "floor0": checker.floor0}
        _write_evidence(self.parent)
        self.assertEqual(checker.failures, [], f"{len(checker.failures)} reader failures for {character}")
        self.assertEqual(checker.mismatches, [], f"{len(checker.mismatches)} event options missing from the map")
        self.assertGreater(sum(checker.boundaries.values()), 0)

    def test_ironclad(self):
        self._play_character("ironclad")

    def test_silent(self):
        self._play_character("silent")

    def test_defect(self):
        self._play_character("defect")

    def test_watcher(self):
        self._play_character("watcher")

    def test_floor0_parity_across_characters(self):
        """The first Run boundary (after reset) equals the log path's starter record for each character."""
        from spire_lab.gymnasium import RunEnv
        from spire_learn.neural.run_record import RunObservationReader

        full, diffs = self.full, {}
        for character in CHARACTERS:
            env = RunEnv(character, 20, profile="standard", partition="selection")
            try:
                observation, _ = env.reset(seed=_seed(full, character, 0))
                live = RunObservationReader(env.observation_spec()).record(observation)
            finally:
                env.close()
            expected = _expected_floor0(character)
            diffs[character] = _floor0_diff(live, expected)
            EVIDENCE["floor0"][character] = {"live": live.to_json(), "log": expected.to_json(), "diff": diffs[character]}
        _write_evidence(self.parent)
        self.assertEqual(diffs, {character: {} for character in CHARACTERS})


if __name__ == "__main__":
    unittest.main()
