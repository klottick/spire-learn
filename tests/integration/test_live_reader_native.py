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
- counter parity: shared values follow the convention table and reach the policy features.

Evidence (public data only) goes to ``live-reader-check.json`` under ``SPIRE_LEARN_RUNNER_OUTPUT``.
numpy and the Gym are imported lazily, never at discovery.
"""

from __future__ import annotations

from collections import Counter
import copy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from spire_learn.neural.expert_decisions import BOSS_FLOORS
from spire_learn.neural.run_record import BOSS_HIDDEN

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
COUNTER_CONVENTIONS = json.loads((ROOT / "configs/neural/run-decisions/counter-conventions.json").read_text(
    encoding="utf-8"))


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


def _expected_floor0(character: str, boss: str):
    from spire_learn.neural import expert_decisions as ed
    from spire_learn.neural.run_states import Drop
    from spire_learn.neural.standard_names import load_aliases

    run = _starter_run(character)
    # Synthetic logs use the public Act 1 boss from the starting observation.
    log_bosses = {"guardian": "The Guardian", "hexaghost": "Hexaghost", "slime_boss": "Slime Boss"}
    if boss in log_bosses:
        run["damage_taken"] = [{"floor": 16, "enemies": log_bosses[boss]}]
    record = ed.record_at(run, 0, load_aliases(ALIASES), None, after_fight=False)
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
    last boundary before F, a map move) and resources at the end of F less fixed reward-relic pickup deltas.
    Unexpected fixed pickup deltas are counted separately from other relic effects. Gold left until after the
    card reward fails. Relics already held when rewards open are a counted same-floor event residual. A
    ``boss_relic`` on floor F must equal the entry record exactly (relics, keys, HP, max HP, gold). Floor 0 (Neow's card
    choice) uses the starter state in the log while live play has the Neow cost applied: recorded, not asserted.
    """

    def __init__(self, run_id: str, *, relics_at_card_reward: bool):
        self.run_id, self.relics_at_card_reward = run_id, relics_at_card_reward
        self.steps: list[dict] = []
        self.failures: list[str] = []
        self.checked, self.residuals = Counter(relic_pickup=0, shared_counter=0, boss=0), Counter()
        self.counter_relics: Counter = Counter()
        self.shared_counter_checks: Counter = Counter()
        self.floor0: list[dict] = []

    def add(self, reader, observation, legal, action, *, completed_fights=None) -> None:
        from spire_learn.neural.run_record import STRONG_TYPES

        legal = [int(i) for i in legal]
        record = reader.record(observation)
        decision = reader.decision_type(observation, legal)
        chosen = reader._actions(observation, [int(action)])[0]
        relic = None
        if chosen["choice"] == "relic":
            relic = reader._known_name("relic", reader._cell(observation, "offers", chosen["row"], "relic_kind"),
                                       "selected relic offer")
        self._shared_counter_values(record, completed_fights)
        self.steps.append({"record": record, "room": reader._room(observation), "decision": decision,
                           "choice": chosen["choice"], "relic": relic})
        if decision in STRONG_TYPES:
            self._counter_parity(record, decision)

    def _fail(self, text: str) -> None:
        self.failures.append(f"{self.run_id}: {text}")

    def _shared_counter_values(self, record, completed_fights) -> None:
        from spire_learn.neural.run_policy_features import SHARED_COUNTERS

        previous = self.steps[-1] if self.steps else None
        previous_values = dict(previous["record"].relic_counters) if previous else {}
        values = dict(record.relic_counters)
        for relic in SHARED_COUNTERS:
            if relic not in record.relics:
                continue
            self.checked["shared_counter"] += 1
            self.shared_counter_checks[relic] += 1
            convention = COUNTER_CONVENTIONS[relic]
            allowed = convention["gym_values"]
            value, prior = values.get(relic), previous_values.get(relic)
            expected = allowed
            if relic == "neows_lament" and completed_fights is not None:
                expected = [allowed[min(completed_fights, len(allowed) - 1)]]
            elif prior is None:
                expected = [convention["gym_initial"]]
            elif prior in allowed and relic == "girya":
                expected = [min(max(allowed), prior + (previous["choice"] == "lift"))]
            elif prior in allowed and relic == "omamori":
                # Public observations include successful obtains, not suppressed curse attempts.
                expected = [candidate for candidate in allowed if candidate <= prior]
            if value not in expected:
                self._fail(f"floor {record.floor}: {relic} counter {value!r}, expected one of {expected}")

    def _counter_parity(self, record, decision) -> None:
        """Only counters shared with the log path reach the policy."""
        from dataclasses import replace

        from spire_learn.neural.run_policy_features import SHARED_COUNTERS, FeatureVocab, encode

        vocab = FeatureVocab(())
        encoded = encode(vocab, record, [], decision)
        for relic, _ in record.relic_counters:
            self.counter_relics[relic] += 1
            stripped = replace(record, relic_counters=tuple(p for p in record.relic_counters if p[0] != relic))
            changed = encode(vocab, stripped, [], decision) != encoded
            if changed != (relic in SHARED_COUNTERS):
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
            initial_boss = self.steps[0]["record"].boss
            self.floor0.append(_floor0_diff(live, _expected_floor0(live.character, initial_boss)))
            self.residuals["floor0_neow_cost"] += 1
            return
        first, last = self._span(index)
        # The end of F is seen when the floor's last boundary is a map move or a later floor's boundary follows.
        left = last + 1 < len(self.steps) or self.steps[last]["room"] == "map"
        if first == 0 or not left or self.steps[last]["choice"] not in NEUTRAL_CHOICES:
            self.residuals["card_reward_unbounded_floor"] += 1
            return
        self.checked["card_reward"] += 1
        if any(step["decision"] == "card_reward" for step in self.steps[first:index]):
            self.residuals["after_card_reward:relic_other:additional_reward"] += 1
        else:
            # The first card reward already covers later actions on this floor.
            for k in range(index, last):
                self._reward_resources(self.steps[k], self.steps[k + 1]["record"])
        entry = self.steps[first - 1]["record"]
        if live.keys != entry.keys:
            self._fail(f"floor {live.floor}: keys {live.keys} at the card reward, {entry.keys} entering the floor")
        if not self.relics_at_card_reward or live.relics == entry.relics:
            return
        opening = index
        while (opening > first and self.steps[opening - 1]["room"] in REWARD_ROOMS):
            opening -= 1
        if self.steps[opening]["record"].relics == live.relics:
            self.residuals["after_card_reward:relic_other:gained_before_rewards"] += 1
        else:
            self._fail(f"floor {live.floor}: a relic was taken from the reward screen before the card reward "
                       f"({sorted(set(live.relics) - set(entry.relics))})")

    def _reward_resources(self, step, after) -> None:
        from spire_learn.neural.expert_decisions import (
            PICKUPS_BEFORE_CARD_REWARD, _pickup_delta_with_relics, _pickup_has_variable_hp, pickup_delta,
        )

        before, source, relic = step["record"], step["choice"], step["relic"]
        actual = {field: getattr(after, field) - getattr(before, field) for field in RESOURCE_FIELDS}
        changed = [field for field, value in actual.items() if value]
        if (source == "relic" and relic is not None and relic not in PICKUPS_BEFORE_CARD_REWARD
                and any(pickup_delta(relic).values())):
            self.checked["relic_pickup"] += 1
            expected = _pickup_delta_with_relics(relic, before.relics)
            variable_hp = _pickup_has_variable_hp(relic, before.relics)
            fixed = [field for field in RESOURCE_FIELDS if field != "hp" or not variable_hp]
            mismatches = [field for field in fixed if actual[field] != expected[field]]
            if mismatches:
                self.residuals[f"after_card_reward:relic_pickup:{'+'.join(mismatches)}"] += 1
            changed = [field for field in changed if field not in fixed]
        if not changed:
            return
        if source in {"relic", "card", "singing_bowl"}:
            self.residuals[f"after_card_reward:relic_other:{'+'.join(changed)}"] += 1
        else:
            self._fail(f"floor {before.floor}: {changed} changed by {source!r} after the card reward "
                       "(the log reads them at the end of the floor)")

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

    @staticmethod
    def warn_uncovered_boss(traces) -> None:
        if os.environ.get("SPIRE_LEARN_PARITY_RUNS") is not None and not any(trace.checked["boss"] for trace in traces):
            print("parity coverage: family boss has 0 checks", file=sys.stderr)

    def evidence(self) -> dict:
        return {"checked": dict(self.checked), "residuals": dict(self.residuals),
                "counter_relics": dict(self.counter_relics), "shared_counter_checks": dict(self.shared_counter_checks),
                "floor0_diffs": self.floor0,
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
        self.boss_encounters: dict[int, str] = {}
        self.previous_observation = None
        self.first = True

    def begin(self, env, job):
        from spire_learn.neural.run_record import RunObservationReader

        self.env, self.job, self.first = env, job, True
        self.boss_encounters.clear()
        self.previous_observation = None
        self.reader = RunObservationReader(env.observation_spec())
        self.traces.append(ParityTrace(job.run_id, relics_at_card_reward=False))

    def _fail(self, text):
        self.failures.append(f"{self.job.run_id}: {text}")

    def observe_step(self, observation):
        previous, self.previous_observation = self.previous_observation, observation
        if previous is None:
            return
        scalar = self.reader._scalar
        act = scalar(previous, "context", "act")
        if act not in BOSS_FLOORS or act in self.boss_encounters:
            return
        if scalar(previous, "context", "floor") != BOSS_FLOORS[act]:
            return
        if scalar(previous, "context", "combats_settled") == scalar(observation, "context", "combats_settled"):
            return
        # On A20 the map boss remains the first encounter even after the second boss.
        encounter = scalar(observation, "context", "last_encounter")
        self.boss_encounters[act] = self.reader._known_name("encounter", encounter, "last_encounter")

    def _check_boss(self, record):
        encounter = self.boss_encounters.get(record.act)
        if encounter is None or record.boss == BOSS_HIDDEN:
            return
        trace = self.traces[-1]
        trace.checked["boss"] += 1
        if record.boss != encounter:
            trace._fail(f"act {record.act} floor {record.floor}: boss {record.boss!r} differs from "
                        f"the fought encounter {encounter!r}")

    def boundary(self, observation, legal):
        from spire_learn.neural.run_record import MAP_COLUMNS, OPTION_KINDS, STRONG_TYPES

        reader, legal = self.reader, [int(i) for i in legal]
        try:
            record = reader.record(observation)
        except Exception as error:  # noqa: BLE001 - recorded as a finding
            self._fail(f"record raised {type(error).__name__}: {error}")
            return
        self._check_boss(record)
        if self.first:
            self.first = False
            diff = _floor0_diff(record, _expected_floor0(self.character, record.boss))
            self.floor0.append({"run_id": self.job.run_id, "diff": diff})
            if diff:
                self._fail(f"floor-0 record differs from the log path: {diff}")
        if record.act == 1 and record.boss not in reader.vocab["encounter"][1:]:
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
                    native_step = env.step

                    def step(action):
                        result = native_step(action)
                        checker.observe_step(result[0])
                        return result

                    with patch.object(env, "step", step):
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
        ParityTrace.warn_uncovered_boss(checker.traces)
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
            # Gym v1.2.7 hides the Neow boss and would fail this check by design.
            self.assertIn(ed.ACT4_BOSS, reader.vocab["encounter"])
            self.assertNotEqual(live.boss, "boss_hidden")
            self.assertIn(live.boss, reader.vocab["encounter"][1:])
            expected = _expected_floor0(character, live.boss)
            self.assertEqual(live.boss, expected.boss)
            diffs[character] = _floor0_diff(live, expected)
            EVIDENCE["floor0"][character] = {"live": live.to_json(), "log": expected.to_json(), "diff": diffs[character]}
        _write_evidence(self.parent)
        self.assertEqual(diffs, {character: {} for character in CHARACTERS})


if __name__ == "__main__":
    unittest.main()
