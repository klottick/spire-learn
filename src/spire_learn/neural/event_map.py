"""Maps expert-log event choices to Gym event options and lists each stage's option table (stdlib only).

The map is ``configs/neural/run-decisions/event-map.json`` (schema ``spire-learn-event-map-v1``). ``lookup``
translates a logged ``(event_name, player_choice)`` into the Gym's ``(event, stage, option)``; ``options`` returns
the options a stage offers as ``Option`` values built exactly as ``RunObservationReader`` builds them from a live
observation. Rows the Gym publishes as ``event_card``/``event_potion``/``event_relic`` (``published_as``) are not
``event_option`` rows and are skipped, as the live reader skips them. A ``requires`` entry limits a row to records
that satisfy it: ``gold``/``hp``/``max_hp`` are minimums, ``relic`` and ``card`` name an owned relic or deck card,
and a ``relic`` value starting with ``!`` requires the relic to be absent.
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
        for event_name, entry in events.items():
            gym_event = entry["gym_event"]
            if gym_event in self._stages:
                raise EventMapError(f"two log events map to Gym event {gym_event!r}")
            stages = {int(stage): list(rows) for stage, rows in entry["stages"].items()}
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

    def options(self, gym_event: str, stage: int, record: RunStateRecord) -> list[Option]:
        result = []
        for row in self._stages.get(gym_event, {}).get(stage, ()):
            if row.get("published_as", "event_option") != "event_option" or not _satisfied(row.get("requires", {}), record):
                continue
            if "choice_kind" in row:
                result.append(Option("event_option", f"{gym_event}:{row['choice_kind']}", extra=(-1,)))
            else:
                result.append(Option("event_option", gym_event, extra=(stage, row["option"])))
        return result


__all__ = ["EventMap", "EventMapError", "SCHEMA"]
