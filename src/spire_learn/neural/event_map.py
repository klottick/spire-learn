"""Maps expert-log event choices to Gym event options and lists each stage's option table (stdlib only).

The map is ``configs/neural/run-decisions/event-map.json`` (schema ``spire-learn-event-map-v1``). ``lookup``
translates a logged ``(event_name, player_choice)`` into the Gym's ``(event, stage, option)``; ``options`` returns
the options a stage offers as ``Option`` values built exactly as ``RunObservationReader`` builds them from a live
observation. Rows the Gym publishes as item rows (We Meet Again, N'loth) are ``choice_kind`` rows, as the live reader names
them. A ``requires`` entry limits a row to records
that satisfy it: ``gold``/``hp``/``max_hp`` are minimums, ``relic`` and ``card`` name an owned relic or deck card,
and a ``relic`` value starting with ``!`` requires the relic to be absent.

A stage is a list of rows, or an object ``{"options": [...], "exclusive": [[a, b], ...]}``. Each ``exclusive``
group lists rows (option index or choice kind) of which the Gym offers exactly one per run, the choice being hidden
in a capture (the Designer's two variants). A row may carry ``unstated_requires``, a reason string for a condition
the schema cannot state (an upgradable card, a held potion, several identical rows). An event may carry a ``note``.

``options`` returns ``(options, approximate)``. ``chosen`` (an option index or choice kind, as ``lookup`` returns
it) keeps that member of its exclusive group; any other group keeps only its first member. ``approximate`` is True
when a group was collapsed without ``chosen`` naming one of its members, or when a returned row has
``unstated_requires``, so callers can tag the dataset row.
"""

from __future__ import annotations

import json
from pathlib import Path

from spire_learn.neural.run_record import Option, RunStateRecord

SCHEMA = "spire-learn-event-map-v1"
REQUIRES_KEYS = frozenset({"gold", "hp", "max_hp", "relic", "card"})


class EventMapError(ValueError):
    """The event map file is malformed or has an unknown schema."""


def _satisfied(requires: dict, record: RunStateRecord) -> bool:
    for key, value in requires.items():
        if key == "gold" and record.gold < value:
            return False
        if key == "hp" and record.hp < value:
            return False
        if key == "max_hp" and record.max_hp < value:
            return False
        if key == "relic" and ((value[1:] in record.relics) if value.startswith("!") else (value not in record.relics)):
            return False
        if key == "card" and value not in {card for card, _, _ in record.deck}:
            return False
    return True


class EventMap:
    def __init__(self, events: dict):
        self._lookup: dict[tuple[str, str], tuple[str, int, int | str]] = {}
        self._stages: dict[str, dict[int, list[dict]]] = {}
        self._exclusive: dict[tuple[str, int], list[list]] = {}
        for event_name, entry in events.items():
            gym_event = entry["gym_event"]
            if gym_event in self._stages:
                raise EventMapError(f"two log events map to Gym event {gym_event!r}")
            stages = {}
            for stage, body in entry["stages"].items():
                if isinstance(body, dict):
                    stages[int(stage)] = list(body["options"])
                    groups = [list(group) for group in body.get("exclusive", ())]
                    self._exclusive[(gym_event, int(stage))] = groups
                    names = [row.get("option", row.get("choice_kind")) for row in stages[int(stage)]]
                    members = [member for group in groups for member in group]
                    if len(members) != len(set(members)) or any(member not in names for member in members):
                        raise EventMapError(f"{event_name} stage {stage}: exclusive groups must be disjoint rows of the stage")
                else:
                    stages[int(stage)] = list(body)
            for stage, rows in stages.items():
                for row in rows:
                    if ("option" in row) == ("choice_kind" in row):
                        raise EventMapError(f"{event_name} stage {stage}: a row needs exactly one of option, choice_kind")
                    unknown = set(row.get("requires", {})) - REQUIRES_KEYS
                    if unknown:
                        raise EventMapError(f"{event_name} stage {stage}: unknown requires {sorted(unknown)}")
            self._stages[gym_event] = stages
            for player_choice, target in entry["choices"].items():
                stage = int(target["stage"])
                key = "option" if "option" in target else "choice_kind"
                value = target[key]
                if not any(row.get(key) == value for row in stages.get(stage, ())):
                    raise EventMapError(f"{event_name}/{player_choice}: stage {stage} has no {key} {value!r}")
                self._lookup[(event_name, player_choice)] = (gym_event, stage, value)

    @classmethod
    def load(cls, path: str | Path) -> "EventMap":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise EventMapError(f"unsupported event map schema {data.get('schema')!r}; expected {SCHEMA!r}")
        return cls(data["events"])

    def lookup(self, event_name: str, player_choice: str) -> tuple[str, int, int | str] | None:
        return self._lookup.get((event_name, player_choice))

    def options(self, gym_event: str, stage: int, record: RunStateRecord,
                chosen: int | str | None = None) -> tuple[list[Option], bool]:
        rows = self._stages.get(gym_event, {}).get(stage, ())
        dropped, approximate = set(), False
        for group in self._exclusive.get((gym_event, stage), ()):
            keep = chosen if chosen in group else group[0]
            approximate = approximate or chosen not in group
            dropped.update(member for member in group if member != keep)
        result = []
        for row in rows:
            if row.get("option", row.get("choice_kind")) in dropped:
                continue
            if not _satisfied(row.get("requires", {}), record):
                continue
            approximate = approximate or "unstated_requires" in row
            if "choice_kind" in row:
                result.append(Option("event_option", f"{gym_event}:{row['choice_kind']}", extra=(-1,)))
            else:
                result.append(Option("event_option", gym_event, extra=(stage, row["option"])))
        return result, approximate


__all__ = ["EventMap", "EventMapError", "SCHEMA"]
