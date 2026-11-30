"""Live reader check on real Gym Standard Runs (``--live-reader-check`` route; runtime container only).

Plays 3 A20 runs per character (combat by ``teacher:current-v2``, the non-combat heuristic) and, at every
non-combat boundary, checks ``RunObservationReader`` and the event map against the live public observation:

- the record is well formed (HP, deck, published potion slots, relic counters on held relics);
- ``decision_type``/``options`` do not raise, and strong-type and map options are legal, distinct and of a known kind;
- every strong-boundary option is one the log path can emit for that decision type (``log_emittable``: the option
  kinds ``expert_decisions`` builds per type, card and relic idents among the name-alias targets, rest actions among
  its campfire actions, keys by name, no extras); event options are checked against the stage table (next item);
- map nodes carry only the allow-listed columns (``resolved_room`` only where ``visited == 1``);
- every first-stage event option the Gym offers is in the event map's stage table (``requires`` and
  ``exclusive`` ignored); the requires-filtered difference is recorded, not asserted;
- the first boundary of a run (Neow) equals ``expert_decisions.record_at`` for a synthetic A20 starter run;
- state parity at ``card_reward`` and ``boss_relic`` against the log convention, built from the run's own public
  history (``ParityTrace``; relics at card rewards are not asserted here because the heuristic takes a floor's
  relic before its card reward by design; the stage-1 parity run in ``test_full_run_native`` asserts them);
- counter parity: every live relic counter other than Neow's Lament leaves the policy features unchanged.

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
FLOOR0_FIELDS = ("character", "ascension", "act", "floor", "hp", "max_hp", "gold", "deck", "relics", "potions", "keys",
                 "boss")
EVIDENCE = {"schema": "spire-learn-live-reader-check-v2", "characters": {}, "floor0": {}}
# State parity (``ParityTrace``). A chosen choice kind that changes no resource (a map move has none).
NEUTRAL_CHOICES = (None, "proceed", "skip", "open_chest", "leave", "card_reward", "potion")
RESOURCE_FIELDS = ("hp", "max_hp", "gold")
REWARD_ROOMS = ("rewards", "card_reward")
# What may change HP, max HP or gold between a card reward on floor F and the end of F, where the log convention
# reads them (documented residuals: the card pick itself with Ceramic Fish or Darkstone Periapt, Singing Bowl's
# +2 max HP, and a relic taken after the card reward whose pickup changes them, such as Strawberry or Old Coin).
AFTER_CARD_REWARD_SOURCES = frozenset({"card", "singing_bowl", "relic"})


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


def log_emittable_sets(character: str) -> dict:
    """Idents ``expert_decisions`` can emit: alias targets for cards and this character's relics, its campfire
    actions. (The alias targets are themselves checked against the live descriptor in ``test_full_run_native``.)"""
    from spire_learn.neural.expert_decisions import CAMPFIRE_ACTIONS
    from spire_learn.neural.standard_names import load_aliases

    raw = json.loads(ALIASES.read_text(encoding="utf-8"))
    tables = [raw["relics"][character]] if character in raw["relics"] else list(raw["relics"].values())
    return {"card": set(load_aliases(ALIASES).card_ids) | set(raw["cards"].values()),
            "relic": {target for table in tables for target in table.values()},
            "rest_action": set(CAMPFIRE_ACTIONS.values())}


# Option kinds per strong type, as ``expert_decisions.decisions`` builds them.
LOG_KINDS = {"card_reward": {"card", "skip", "singing_bowl"}, "boss_relic": {"relic", "skip"},
             "campfire": {"rest_action", "key"}, "smith_target": {"deck_card"}, "event": {"event_option"},
             "sapphire": {"key", "relic"}}
LOG_KEYS = {"campfire": {"ruby"}, "sapphire": {"sapphire"}}


def log_emittable(decision: str, option, sets: dict) -> str | None:
    """None if the log path can emit ``option`` at a ``decision`` boundary, else why not. Event idents and extras
    are checked against the event map's stage table separately."""
    if option.kind not in LOG_KINDS[decision]:
        return f"kind {option.kind!r} is never emitted for {decision}"
    if option.kind == "event_option":
        return None
    if option.extra:
        return f"{option.kind} {option.ident!r} carries extras {option.extra}"
    known = {"card": sets["card"], "deck_card": sets["card"], "relic": sets["relic"],
             "rest_action": sets["rest_action"], "skip": {"skip"}, "singing_bowl": {"singing_bowl"},
             "key": LOG_KEYS.get(decision, set())}[option.kind]
    return None if option.ident in known else f"{option.kind} ident {option.ident!r} is not one the log path emits"


class ParityTrace:
    """One run's non-combat boundaries and the log-convention state checks (``expert_decisions`` docstring).

    Built from the run's own public history, at each boundary: the reader's record and the choice kind of the move
    played. For a ``card_reward`` on floor F >= 1 the log reads relics and keys entering F (here: the record at the
    last boundary before F, a map move) and HP, max HP and gold at the end of F (here: the record at the last
    boundary on F, whose move must change nothing). So the live record must equal the entry relics and keys, and
    every HP, max-HP or gold change between the card reward and the end of F must come from an allowed source
    (``AFTER_CARD_REWARD_SOURCES``, counted as residuals); gold taken after the card reward fails. A relic
    difference is allowed (counted) only when the relic was already held when the floor's reward screen opened
    (gained earlier on F, e.g. in an event, which no reward order can undo). A ``boss_relic`` on floor F must equal
    the entry record exactly (relics, keys, HP, max HP, gold): the log reads it entering F. Floor 0 (Neow's card
    choice) uses the starter state in the log while live play has the Neow cost applied: recorded, not asserted.
    """

    def __init__(self, run_id: str, *, relics_at_card_reward: bool):
        self.run_id, self.relics_at_card_reward = run_id, relics_at_card_reward
        self.steps: list[dict] = []
        self.failures: list[str] = []
        self.checked, self.residuals = Counter(), Counter()
        self.counter_relics: Counter = Counter()
        self.floor0: list[dict] = []

    def add(self, reader, observation, legal, action) -> None:
        from spire_learn.neural.run_record import STRONG_TYPES

        legal = [int(i) for i in legal]
        record = reader.record(observation)
        decision = reader.decision_type(observation, legal)
        chosen = reader._actions(observation, [int(action)])[0]["choice"]
        self.steps.append({"record": record, "room": reader._room(observation), "decision": decision,
                           "choice": chosen})
        if decision in STRONG_TYPES:
            self._counter_parity(record, decision)

    def _fail(self, text: str) -> None:
        self.failures.append(f"{self.run_id}: {text}")

    def _counter_parity(self, record, decision) -> None:
        """Only Neow's Lament's counter reaches the policy; dropping any other live counter changes no feature."""
        from dataclasses import replace

        from spire_learn.neural.run_policy_features import COUNTER, FeatureVocab, encode

        vocab = FeatureVocab(())
        encoded = encode(vocab, record, [], decision)
        for relic, _ in record.relic_counters:
            self.counter_relics[relic] += 1
            stripped = replace(record, relic_counters=tuple(p for p in record.relic_counters if p[0] != relic))
            changed = encode(vocab, stripped, [], decision) != encoded
            if changed != (relic == COUNTER):
                self._fail(f"relic counter {relic} {'changes' if changed else 'does not change'} the policy "
                           f"features at {decision} floor {record.floor}")

    def check(self) -> None:
        for index, step in enumerate(self.steps):
            if step["decision"] == "card_reward":
                self._card_reward(index)
            elif step["decision"] == "boss_relic":
                self._boss_relic(index)

    def _span(self, index: int) -> tuple[int, int]:
        floor = self.steps[index]["record"].floor
        first = last = index
        while first > 0 and self.steps[first - 1]["record"].floor == floor:
            first -= 1
        while last + 1 < len(self.steps) and self.steps[last + 1]["record"].floor == floor:
            last += 1
        return first, last

    def _card_reward(self, index: int) -> None:
        live = self.steps[index]["record"]
        if live.floor == 0:
            self.floor0.append(_floor0_diff(live, _expected_floor0(live.character)))
            self.residuals["floor0_neow_cost"] += 1
            return
        first, last = self._span(index)
        # The end of F is seen when the floor's last boundary is a map move or a later floor's boundary follows.
        left = last + 1 < len(self.steps) or self.steps[last]["room"] == "map"
        if first == 0 or not left or self.steps[last]["choice"] not in NEUTRAL_CHOICES:
            self.residuals["card_reward_unbounded_floor"] += 1
            return
        self.checked["card_reward"] += 1
        for k in range(index, last):
            before, after = self.steps[k]["record"], self.steps[k + 1]["record"]
            changed = [name for name in RESOURCE_FIELDS if getattr(before, name) != getattr(after, name)]
            if not changed:
                continue
            source = self.steps[k]["choice"]
            if source in AFTER_CARD_REWARD_SOURCES:
                self.residuals[f"after_card_reward:{source}:{'+'.join(changed)}"] += 1
            else:
                self._fail(f"floor {live.floor}: {changed} changed by {source!r} after the card reward "
                           "(the log reads them at the end of the floor)")
        entry = self.steps[first - 1]["record"]
        if live.keys != entry.keys:
            self._fail(f"floor {live.floor}: keys {live.keys} at the card reward, {entry.keys} entering the floor")
        if not self.relics_at_card_reward or live.relics == entry.relics:
            return
        opening = index
        while (opening > first and self.steps[opening - 1]["room"] in REWARD_ROOMS):
            opening -= 1
        if self.steps[opening]["record"].relics == live.relics:
            self.residuals["relic_gained_on_floor_before_rewards"] += 1
        else:
            self._fail(f"floor {live.floor}: a relic was taken from the reward screen before the card reward "
                       f"({sorted(set(live.relics) - set(entry.relics))})")

    def _boss_relic(self, index: int) -> None:
        live = self.steps[index]["record"]
        first, _ = self._span(index)
        if first == 0:
            self.residuals["boss_relic_unbounded_floor"] += 1
            return
        # Entering F is the end of F - 1: the last boundary before F when its move changes nothing, else the
        # first boundary on F (after that move), when it precedes the boss relic choice.
        entry = self.steps[first - 1]["record"]
        if self.steps[first - 1]["choice"] not in NEUTRAL_CHOICES:
            if first == index:
                self.residuals["boss_relic_unbounded_floor"] += 1
                return
            entry = self.steps[first]["record"]
            self.residuals["boss_relic_entry_after_last_move"] += 1
        self.checked["boss_relic"] += 1
        for name in ("relics", "keys", *RESOURCE_FIELDS):
            if getattr(live, name) != getattr(entry, name):
                self._fail(f"boss relic floor {live.floor}: {name} {getattr(live, name)!r} live, "
                           f"{getattr(entry, name)!r} entering the floor")

    def evidence(self) -> dict:
        return {"checked": dict(self.checked), "residuals": dict(self.residuals),
                "counter_relics": dict(self.counter_relics), "floor0_diffs": self.floor0,
                "failures": self.failures}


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
        self.sets = log_emittable_sets(character)
        self.not_emittable = []
        self.traces: list[ParityTrace] = []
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
        self.traces.append(ParityTrace(job.run_id, relics_at_card_reward=False))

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
        if record.floor >= 1 and record.act == 1 and record.boss not in reader.vocab["encounter"][1:]:
            self._fail(f"act boss {record.boss!r} is not a known encounter id at floor {record.floor}")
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
            if decision in STRONG_TYPES:
                for _, option in options:
                    reason = log_emittable(decision, option, self.sets)
                    if reason is not None:
                        self.not_emittable.append({"run_id": self.job.run_id, "floor": record.floor,
                                                   "decision": decision, "option": option.to_json(),
                                                   "reason": reason})
            if decision == "event":
                self._event(record, observation, [option for _, option in options])
        allowed = {"row", *MAP_COLUMNS}
        for node in reader.map_nodes(observation):
            extra = set(node) - allowed - ({"resolved_room"} if node["visited"] == 1 else set())
            if extra:
                self._fail(f"map node {node['row']} carries {sorted(extra)} (visited {node['visited']})")

    def after(self, observation, legal, action):
        """The move played at this boundary, for the run's parity trace."""
        try:
            self.traces[-1].add(self.reader, observation, legal, action)
        except Exception as error:  # noqa: BLE001 - recorded as a finding
            self._fail(f"parity trace raised {type(error).__name__}: {error}")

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

        def checked(heuristic, observation, legal, flags, rules, fallbacks, *player):
            checker.boundary(observation, legal)
            action = original(heuristic, observation, legal, flags, rules, fallbacks, *player)
            checker.after(observation, legal, action)
            return action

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
        for trace in checker.traces:
            trace.check()
        parity_failures = [failure for trace in checker.traces for failure in trace.failures]
        EVIDENCE["characters"][character] = {
            "not_emittable": checker.not_emittable,
            "parity": {trace.run_id: trace.evidence() for trace in checker.traces},
            "boundaries_by_decision_type": dict(checker.boundaries), "event_boundaries": dict(checker.events_seen),
            "event_mismatches": checker.mismatches, "requires_differences": checker.requires_differences,
            "failures": checker.failures, "runs": runs,
            "floors_reached": [run["floors_reached"] for run in runs], "floor0": checker.floor0}
        _write_evidence(self.parent)
        self.assertEqual(checker.failures, [], f"{len(checker.failures)} reader failures for {character}")
        self.assertEqual(checker.mismatches, [], f"{len(checker.mismatches)} event options missing from the map")
        self.assertEqual(checker.not_emittable, [], f"{len(checker.not_emittable)} live options the log never emits")
        self.assertEqual(parity_failures, [], f"{len(parity_failures)} log-convention state parity failures")
        self.assertGreater(sum(checker.boundaries.values()), 0)
        self.assertGreater(sum(trace.checked["card_reward"] for trace in checker.traces), 0,
                           "no card reward was checked for state parity")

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
        from spire_learn.neural import expert_decisions as ed
        from spire_learn.neural.run_record import RunObservationReader

        full, diffs = self.full, {}
        for character in CHARACTERS:
            env = RunEnv(character, 20, profile="standard", partition="selection")
            try:
                observation, _ = env.reset(seed=_seed(full, character, 0))
                reader = RunObservationReader(env.observation_spec())
                live = reader.record(observation)
            finally:
                env.close()
            # The Neow screen has no map: the live boss is hidden, as on the log path's floor-0 record.
            self.assertIn(ed.ACT4_BOSS, reader.vocab["encounter"])
            self.assertEqual(live.boss, "boss_hidden")
            expected = _expected_floor0(character)
            diffs[character] = _floor0_diff(live, expected)
            EVIDENCE["floor0"][character] = {"live": live.to_json(), "log": expected.to_json(), "diff": diffs[character]}
        _write_evidence(self.parent)
        self.assertEqual(diffs, {character: {} for character in CHARACTERS})


if __name__ == "__main__":
    unittest.main()
