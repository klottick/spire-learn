"""Expert decision rows from public Slay the Spire run logs (stdlib only; no Gym import).

``decisions(run, names, event_map)`` turns one raw run file (the shape ``run_states`` documents) into
``DecisionRow`` values: the run-state record the player saw, the options in the shapes
``run_record.RunObservationReader`` builds for the same live decision, and the chosen option. Strong
types are ``run_record.STRONG_TYPES``; weak (positive-only) types are ``WEAK_TYPES``. A decision whose
state cannot be rebuilt, or whose logged choice cannot be mapped, is a ``DecisionDrop`` carrying the
``run_states`` reason (or one of the reasons below) with its type and floor.

State conventions (``record_at``; the deck, relics and their counters are always those entering the floor):

- ``card_reward`` on floor F >= 1: HP, max HP and gold at the end of F (per-floor entry F - 1),
  less fixed reward-relic pickup deltas. Rows with an unrecoverable pickup heal carry
  ``reward_pickup_hp_bounded``. The record uses the potions held after F's uses and discards,
  excluding those gained on F along with newly gained relics and keys. Floor 0 (Neow's card choice)
  and weak ``neow`` use the starter state.
- ``boss_relic`` i: entering boss chest floor i + 1 (17, 34). ``campfire``, ``smith_target``, ``event``,
  ``sapphire``, ``shop_buy`` and ``shop_purge``: entering the floor. Several decisions on one floor share
  its state.
- Keys held at F: ruby from an earlier RECALL, sapphire from an earlier ``blue_key_relic_skipped_log``
  floor, emerald from an earlier ``green_key_taken_log`` floor. Potion slots: 2 at A11+ (3 below), plus
  2 with Potion Belt held, padded with None.
- ``relic_counters``: run_states' reconstruction in the Gym's counter convention (entering F, or as left by F's
  fight for ``card_reward``). A counter the log does not pin is left out and the row is tagged
  ``relic_counter_unknown:<relic>`` (also for every held relic whose counter no run file records, such as Pen
  Nib); a bottle whose card the log does not pin is tagged ``bottle_card_unknown:<relic>``. Neither drops.

Options (chosen is an index into them):

- ``card_reward``: ``not_picked`` cards, the picked card, skip, then Singing Bowl when it is held entering F
  or in ``relics_obtained`` on F (a pure function of state and offer; a bowl pick without either drops
  ``card_reward_option_unavailable``). Tagged ``fit:out_of_pool`` when a card's Gym color is
  neither the character's nor colorless (curses and statuses exempt): kept, counted.
- ``boss_relic``: ``not_picked`` relics, the picked relic, skip.
- ``campfire``: ``campfire_options``. ``smith_target``: ``upgradable_cards``.
- ``event``: the event map's first-stage table, rows whose ``requires`` fails removed; tagged
  ``event_options_unconditioned`` when the map returns an approximate table.
- ``sapphire``: (Sapphire Key, the chest relic). Positive rows from ``blue_key_relic_skipped_log``; negative
  rows are treasure floors with a relic gained while the key was not held (the first relic gained there).
- Weak rows have the single logged option: ``neow`` ``Option("neow", "<bonus>:<cost>")``, ``shop_buy``
  ``shop_card``/``shop_relic``/``shop_potion``, ``shop_purge`` ``Option("purge", card, upgrades)``.

Drop reasons added here: ``card_reward_option_unavailable``, ``event_unmapped:<event>``, ``event_option_unavailable:<event>``,
``campfire_option_unavailable``, ``smith_target_unavailable``, ``unmapped_item:<name>`` and, for a boss
relic whose chest floor is missing from ``path_per_floor``, ``hp_unrecorded``, ``reward_pickup_resources_invalid``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import functools
import json
from pathlib import Path
from typing import Callable, Mapping

from spire_learn.neural import run_states as rs
from spire_learn.neural.entry_resources import load_entry_resources
from spire_learn.neural.event_map import EventMap
from spire_learn.neural.run_record import BOSS_HIDDEN, BOSS_UNKNOWN, STRONG_TYPES, Option, RunRecordError, RunStateRecord
from spire_learn.neural.run_states import Drop, RunHistory, as_int
from spire_learn.neural.standard_names import NameAliases, split_card
from spire_learn.neural.standard_stream import run_split

CARD_METADATA = Path(__file__).resolve().parents[3] / "configs/neural/standard/card-metadata-gym-1.2.4.json"
PICKUP_DELTAS = Path(__file__).resolve().parents[3] / "configs/neural/run-decisions/pickup-deltas.json"
RESOURCE_FIELDS = ("max_hp", "hp", "gold")
# Gym applies Tiny House's max-HP gain before opening its own child reward screen.
PICKUPS_BEFORE_CARD_REWARD = frozenset({"tiny_house"})
REWARD_PICKUP_HP_BOUNDED = "reward_pickup_hp_bounded"
WEAK_TYPES = ("neow", "shop_buy", "shop_purge")
CHARACTER_COLORS = {"ironclad": "red", "silent": "green", "defect": "blue", "watcher": "purple"}
POOL_EXEMPT = frozenset({"curse", "status"})
OUT_OF_POOL = "fit:out_of_pool"
UNCONDITIONED = "event_options_unconditioned"
# Logged campfire keys; RECALL is the ruby key option.
CAMPFIRE_ACTIONS = {"REST": "rest", "SMITH": "smith", "LIFT": "lift", "PURGE": "toke", "DIG": "dig"}
# run_states tags a record keeps (exact, or by prefix). relic_counter_defaulted is replaced by one
# relic_counter_unknown:<relic> tag per held relic whose counter no run file records.
RECORD_TAGS = ("misc_defaulted", "potions_assumed_empty")
RECORD_TAG_PREFIXES = ("relic_counter_unknown:", "bottle_card_unknown:")
ENCOUNTER_MAP = Path(__file__).resolve().parents[3] / "configs/neural/standard/encounter-map.json"
# Floor of each act's (first) boss fight; floor 51, the A20 second boss, is never used.
BOSS_FLOORS = {1: 16, 2: 33, 3: 50}
ACT4_BOSS = "corrupt_heart"  # the Gym encounter id of the Corrupt Heart (asserted against the live vocabulary)
BossSource = Callable[[dict, int], "str | None"]
SKIP = Option("skip", "skip")
SINGING_BOWL = Option("singing_bowl", "singing_bowl")
RUBY = Option("key", "ruby")
SAPPHIRE = Option("key", "sapphire")


@dataclass(frozen=True)
class DecisionRow:
    run_id: str
    character: str
    split: str
    type: str
    floor: int
    state: RunStateRecord
    options: tuple[Option, ...]
    chosen: int
    run_floor_reached: int
    run_victory: bool
    tags: tuple[str, ...]

    def to_json(self) -> dict:
        return {
            "run_id": self.run_id, "character": self.character, "split": self.split, "type": self.type,
            "floor": self.floor, "state": self.state.to_json(), "options": [o.to_json() for o in self.options],
            "chosen": self.chosen, "run_floor_reached": self.run_floor_reached, "run_victory": self.run_victory,
            "tags": list(self.tags),
        }

    @classmethod
    def from_json(cls, data: Mapping) -> "DecisionRow":
        return cls(
            run_id=str(data["run_id"]), character=str(data["character"]), split=str(data["split"]),
            type=str(data["type"]), floor=int(data["floor"]), state=RunStateRecord.from_json(data["state"]),
            options=tuple(Option.from_json(o) for o in data["options"]), chosen=int(data["chosen"]),
            run_floor_reached=int(data["run_floor_reached"]), run_victory=bool(data["run_victory"]),
            tags=tuple(str(t) for t in data["tags"]),
        )


@dataclass(frozen=True)
class DecisionDrop(Drop):
    """A ``run_states.Drop`` for one logged decision: its type and floor."""

    type: str = ""
    floor: int = -1


# ---------------------------------------------------------------- states

def keys_at(run: dict, floor: int) -> tuple[bool, bool, bool]:
    """(ruby, sapphire, emerald) held entering ``floor``: each taken on an earlier floor."""
    ruby = any(row.get("key") == "RECALL" and rs._floor(row) < floor for row in run.get("campfire_choices") or [])
    blue = run.get("blue_key_relic_skipped_log")
    sapphire = isinstance(blue, dict) and "floor" in blue and as_int(blue["floor"]) < floor
    green = run.get("green_key_taken_log")
    emerald = green is not None and as_int(green) < floor
    return ruby, sapphire, emerald


@functools.lru_cache(maxsize=1)
def unrecorded_counter_relics() -> frozenset[str]:
    """Relics with a Gym counter (entry-resource descriptor) that no run file records."""
    return frozenset(load_entry_resources().defaulted_counter_relics(rs.RECORDED_COUNTER_RELICS))


@functools.lru_cache(maxsize=1)
def _encounter_map() -> Mapping[str, str]:
    return json.loads(ENCOUNTER_MAP.read_text(encoding="utf-8"))["encounters"]


def act_boss(run: dict, act: int, encounter_map: Mapping[str, str]) -> str | None:
    """The map boss of ``act`` as a Gym encounter id: the logged fight on that act's boss floor (None if the run
    never reached it). Act 4 is the Heart. A logged boss name the map lacks raises ``RunRecordError``."""
    if act == 4:
        return ACT4_BOSS
    if act not in BOSS_FLOORS:
        raise RunRecordError(f"no boss floor for act {act}")
    floor = BOSS_FLOORS[act]
    for row in run.get("damage_taken") or []:
        if rs._floor(row) == floor:
            name = row.get("enemies")
            if name not in encounter_map:
                raise RunRecordError(f"act {act} boss {name!r} (floor {floor}) has no Gym encounter id")
            return encounter_map[name]
    return None


def _with_boss(run: dict, record: RunStateRecord, boss_source: BossSource | None) -> RunStateRecord:
    """``record`` with its act boss: logged, else from ``boss_source``, else ``boss_unknown``. Floor 0 is
    ``boss_hidden``: the live Neow screen has no map, so it never publishes the boss."""
    if record.floor == 0:
        return replace(record, boss=BOSS_HIDDEN)
    encounters = _encounter_map()
    boss = act_boss(run, record.act, encounters)
    if boss is None and boss_source is not None:
        boss = boss_source(run, record.act)
        if boss is not None and boss not in encounters.values():
            raise RunRecordError(f"boss_source named {boss!r} for act {record.act}, not a Gym encounter id")
    return replace(record, boss=BOSS_UNKNOWN if boss is None else boss)


def _slots(run: dict, relics: tuple[str, ...]) -> int:
    return (2 if as_int(run.get("ascension_level", 0)) >= 11 else 3) + 2 * ("potion_belt" in relics)


def _starter(run: dict, names: NameAliases) -> RunStateRecord | Drop:
    """The A20 starting state: starter deck (Ascender's Bane at A10+), starter relic, 99 gold, no potions."""
    character = rs._character(run)
    ascension = as_int(run.get("ascension_level", 0))
    if ascension != 20:
        return Drop("hp_unrecorded", "the starting HP is known for A20 only")
    cards = list(rs.STARTER_DECKS[character]) + (["AscendersBane"] if ascension >= 10 else [])
    deck = []
    for name in cards:
        card, upgrades = names.card(name)
        deck.append((card, upgrades, rs.MISC_DEFAULTS.get(card, 0)))
    relics = (names.relic(rs.STARTER_RELICS[character]),)
    max_hp = rs._A20_MAX_HP[character]
    return RunStateRecord(
        character=character, ascension=ascension, act=1, floor=0, hp=int(max_hp * 0.9 + 0.5), max_hp=max_hp,
        gold=rs._START_GOLD, deck=tuple(sorted(deck)), relics=relics, potions=(None,) * _slots(run, relics),
        keys=(False, False, False))


@functools.cache
def _pickup_deltas() -> dict:
    return json.loads(PICKUP_DELTAS.read_text(encoding="utf-8"))


def pickup_delta(relic: str) -> dict[str, int]:
    """Fixed, unmodified HP, max HP and gold added immediately on pickup."""
    row = _pickup_deltas().get(relic, {})
    return {field: row.get(field, 0) for field in RESOURCE_FIELDS}


def _pickup_delta_with_relics(relic: str, held: tuple[str, ...]) -> dict[str, int]:
    delta = pickup_delta(relic)
    if "mark_of_bloom" in held:
        delta["hp"] = 0
    if "ectoplasm" in held:
        delta["gold"] = 0
    return delta


def _pickup_has_variable_hp(relic: str, held: tuple[str, ...]) -> bool:
    return "mark_of_bloom" not in held and (
        relic == "lees_waffle"
        or (relic == "old_coin" and "bloody_idol" in held and "ectoplasm" not in held)
    )


def _undo_reward_pickups(
    record: RunStateRecord, run: dict, names: NameAliases,
) -> tuple[RunStateRecord, tuple[str, ...]] | Drop:
    earlier = {relic for row in run.get("event_choices") or [] if rs._floor(row) == record.floor
               for relic in row.get("relics_obtained") or []}
    earlier.update(name for name, floor in zip(run.get("items_purchased") or [], run.get("item_purchase_floors") or [])
                   if as_int(floor) == record.floor)
    earlier_ids = {names.relic(name) for name in earlier} - {None}
    rewards = {names.relic(row["key"]) for row in run.get("relics_obtained") or [] if rs._floor(row) == record.floor}
    # Tiny House opens its own reward screen after equip, even when listed in relics_obtained.
    rewards -= earlier_ids | PICKUPS_BEFORE_CARD_REWARD | {None}
    if not rewards:
        return record, ()
    held = record.relics + tuple(earlier_ids)
    resources = {field: getattr(record, field) for field in RESOURCE_FIELDS}
    bounded_hp = any(_pickup_has_variable_hp(relic, held) for relic in rewards)
    for relic in rewards:
        delta = _pickup_delta_with_relics(relic, held)
        for field, amount in delta.items():
            resources[field] -= amount
    if bounded_hp:
        # The floor-end HP can only give an upper bound before the variable heal.
        resources["hp"] = min(resources["hp"], resources["max_hp"])
    if not 0 < resources["hp"] <= resources["max_hp"] or resources["gold"] < 0:
        return Drop("reward_pickup_resources_invalid", f"floor {record.floor}: {resources}")
    tags = (REWARD_PICKUP_HP_BOUNDED,) if bounded_hp else ()
    return replace(record, **resources), tags


def _rebuild(run: dict, floor: int, names: NameAliases, history: RunHistory | None,
             after_fight: bool, boss_source: BossSource | None = None) -> tuple[RunStateRecord, tuple[str, ...], dict[str, int]] | Drop:
    """(record, record tags, relic counters entering ``floor``), or why the state cannot be rebuilt."""
    if floor == 0:
        record = _starter(run, names)
        return record if isinstance(record, Drop) else (_with_boss(run, record, boss_source), (), {})
    if history is None:
        floors = {rs._floor(row) for row in run.get("damage_taken") or []} | {floor}
        history = rs.run_history(run, names, floors=floors)
    state = rs._state_entering(run, floor, names, history, fight=None, after_fight=after_fight)
    if isinstance(state, Drop):
        return state
    relics = tuple(state.relics)
    slots = _slots(run, relics)
    potions = tuple(state.potions) + (None,) * max(0, slots - len(state.potions))
    record = RunStateRecord(
        character=state.character, ascension=as_int(run.get("ascension_level", 0)), act=state.act, floor=floor,
        hp=state.hp, max_hp=state.max_hp, gold=state.gold,
        deck=tuple(sorted((row["card"], row["upgrades"], row["misc"]) for row in state.deck)), relics=relics,
        potions=potions, keys=keys_at(run, floor), relic_counters=tuple(sorted(state.relic_counters.items())))
    pickup_tags = ()
    if after_fight:
        adjusted = _undo_reward_pickups(record, run, names)
        if isinstance(adjusted, Drop):
            return adjusted
        record, pickup_tags = adjusted
    record = _with_boss(run, record, boss_source)
    tags = [tag for tag in state.tags if tag in RECORD_TAGS or tag.startswith(RECORD_TAG_PREFIXES)]
    tags.extend(pickup_tags)
    tags += [f"relic_counter_unknown:{relic}" for relic in relics if relic in unrecorded_counter_relics()]
    return record, tuple(dict.fromkeys(tags)), dict(state.relic_counters)


def record_at(run: dict, floor: int, names: NameAliases, history: RunHistory | None, *,
              after_fight: bool, boss_source: BossSource | None = None) -> RunStateRecord | Drop:
    """The run-state record at a decision on ``floor``, or why it cannot be rebuilt (module docstring).

    ``after_fight``: HP, gold and potions as at a reward screen on ``floor`` (``card_reward``); otherwise
    everything is as entering ``floor``. Floor 0 is the starter state. ``history`` is
    ``run_states.run_history(run, names, floors=...)`` with ``floor`` among its floors; None builds one.
    ``boss`` is the logged act boss where the run reached it; otherwise ``boss_source(run, act)`` if given and
    it names one; otherwise ``boss_unknown``.
    """
    built = _rebuild(run, floor, names, history, after_fight, boss_source)
    return built if isinstance(built, Drop) else built[0]


# ---------------------------------------------------------------- options

@functools.lru_cache(maxsize=4)
def _card_table(path: Path) -> dict[str, tuple[str, str]]:
    """Gym card id -> (color, type) from the card metadata snapshot."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return {card["id"]: (card["color"], card["type"]) for card in document["cards"]}


def out_of_pool(card: str, character: str, table: Mapping[str, tuple[str, str]]) -> bool:
    """A card the Gym does not offer this character: neither its color nor colorless, not a curse or status."""
    if card not in table:
        return True
    color, kind = table[card]
    if color in POOL_EXEMPT or kind in POOL_EXEMPT:
        return False
    return color not in (CHARACTER_COLORS[character], "colorless")


def upgradable_cards(record: RunStateRecord, names: NameAliases) -> tuple[Option, ...]:
    """One ``deck_card`` option per upgradable (card, upgrades) in the deck, in deck order."""
    seen, options = set(), []
    for card, upgrades, _misc in record.deck:
        limit = names.max_upgrades(card)
        if (limit is None and card in names.card_ids) or (limit is not None and upgrades < limit):
            if (card, upgrades) not in seen:
                seen.add((card, upgrades))
                options.append(Option("deck_card", card, upgrades))
    return tuple(options)


def campfire_options(record: RunStateRecord, names: NameAliases, *, girya_lifts: int | None) -> tuple[Option, ...]:
    """Rest-site options from the relics and keys held. ``girya_lifts``: Girya's counter (lifts taken)."""
    relics = set(record.relics)
    options = []
    if "coffee_dripper" not in relics:
        options.append(Option("rest_action", "rest"))
    if "fusion_hammer" not in relics and upgradable_cards(record, names):
        options.append(Option("rest_action", "smith"))
    if "girya" in relics and (girya_lifts or 0) < 3:
        options.append(Option("rest_action", "lift"))
    if "peace_pipe" in relics:
        options.append(Option("rest_action", "toke"))
    if "shovel" in relics:
        options.append(Option("rest_action", "dig"))
    if not record.keys[0]:
        options.append(RUBY)
    return tuple(options)


def _card_option(names: NameAliases, name: object, kind: str = "card") -> Option | Drop:
    if not isinstance(name, str):
        raise ValueError(f"card names must be strings, got {name!r}")
    mapped = names.card(name)
    if mapped is None:
        return Drop(f"unmapped_card:{split_card(name)[0]}", name)
    return Option(kind, mapped[0], mapped[1])


def _relic_option(names: NameAliases, name: object, kind: str = "relic") -> Option | Drop:
    if not isinstance(name, str):
        raise ValueError(f"relic names must be strings, got {name!r}")
    relic = names.relic(name)
    return Drop(f"unmapped_relic:{name}", name) if relic is None else Option(kind, relic)


def _shop_option(names: NameAliases, name: object) -> Option | Drop:
    if not isinstance(name, str):
        raise ValueError(f"item names must be strings, got {name!r}")
    card = names.card(name)
    if card is not None:
        return Option("shop_card", card[0], card[1])
    relic = names.relic(name)
    if relic is not None:
        return Option("shop_relic", relic)
    potion = names.potion(name)
    if potion is not None:
        return Option("shop_potion", potion)
    return Drop(f"unmapped_item:{name}", name)


# ---------------------------------------------------------------- rows

def _decision_floors(run: dict) -> set[int]:
    floors = {rs._floor(row) for key in ("card_choices", "campfire_choices", "event_choices")
              for row in run.get(key) or []}
    floors |= set(rs._boss_relic_floors(run))
    floors |= {i + 1 for i, symbol in enumerate(run["path_per_floor"]) if symbol == "T"}
    blue = run.get("blue_key_relic_skipped_log")
    if isinstance(blue, dict) and "floor" in blue:
        floors.add(as_int(blue["floor"]))
    for key in ("item_purchase_floors", "items_purged_floors"):
        floors |= {as_int(at) for at in run.get(key) or []}
    return floors


def decisions(run: dict, names: NameAliases, event_map: EventMap, *,
              card_metadata: Path = CARD_METADATA, boss_source: BossSource | None = None) -> tuple[list[DecisionRow], list[DecisionRow], list[Drop]]:
    """(strong rows, weak rows, drops) for one run, each in floor order (log order within a floor)."""
    character = rs._character(run)
    run_id = str(as_int(run["timestamp"]))
    split = run_split(run_id)
    reached = as_int(run["floor_reached"])
    victory = bool(run.get("victory"))
    table = _card_table(Path(card_metadata))
    fights = {rs._floor(row) for row in run.get("damage_taken") or []}
    history = rs.run_history(run, names, floors=fights | (_decision_floors(run) - {0}))
    built: dict[tuple[int, bool], tuple | Drop] = {}
    strong: list[DecisionRow] = []
    weak: list[DecisionRow] = []
    drops: list[Drop] = []

    def state(floor: int, after_fight: bool):
        key = (floor, after_fight and floor > 0)
        if key not in built:
            built[key] = _rebuild(run, floor, names, history, key[1], boss_source)
        return built[key]

    def gained_relics(floor: int) -> set[str]:
        return {names.relic(row["key"]) for row in run.get("relics_obtained") or [] if rs._floor(row) == floor}

    def drop(kind: str, floor: int, reason: Drop) -> None:
        drops.append(DecisionDrop(reason.reason, reason.detail, kind, floor))

    def emit(kind: str, floor: int, record: RunStateRecord, tags: tuple[str, ...], options, chosen: int,
             extra_tags: tuple[str, ...] = ()) -> None:
        row = DecisionRow(
            run_id=run_id, character=character, split=split, type=kind, floor=floor, state=record,
            options=tuple(options), chosen=chosen, run_floor_reached=reached, run_victory=victory,
            tags=tuple(dict.fromkeys(tags + extra_tags)))
        (strong if kind in STRONG_TYPES else weak).append(row)

    # Card rewards.
    for row in run.get("card_choices") or []:
        floor = rs._floor(row)
        rebuilt = state(floor, True)
        if isinstance(rebuilt, Drop):
            drop("card_reward", floor, rebuilt)
            continue
        record, tags, _counters = rebuilt
        picked = row["picked"]
        offered = list(row.get("not_picked") or [])
        took_card = picked not in ("SKIP", "Singing Bowl")
        options = [_card_option(names, name) for name in offered + ([picked] if took_card else [])]
        failed = next((o for o in options if isinstance(o, Drop)), None)
        if failed is not None:
            drop("card_reward", floor, failed)
            continue
        chosen = len(offered) if took_card else len(options) if picked == "SKIP" else len(options) + 1
        options.append(SKIP)
        if "singing_bowl" in record.relics or "singing_bowl" in gained_relics(floor):
            options.append(SINGING_BOWL)
        elif picked == "Singing Bowl":
            drop("card_reward", floor, Drop("card_reward_option_unavailable", "Singing Bowl neither held nor gained here"))
            continue
        fit = (OUT_OF_POOL,) if any(o.kind == "card" and out_of_pool(o.ident, character, table) for o in options) else ()
        emit("card_reward", floor, record, tags, options, chosen, fit)

    # Boss relics.
    chests = rs._boss_relic_floors(run)
    for index, row in enumerate(run.get("boss_relics") or []):
        if index >= len(chests):
            drop("boss_relic", 17 * (index + 1), Drop("hp_unrecorded", "boss chest floor not in path_per_floor"))
            continue
        floor = chests[index]
        rebuilt = state(floor, False)
        if isinstance(rebuilt, Drop):
            drop("boss_relic", floor, rebuilt)
            continue
        record, tags, _counters = rebuilt
        picked = row.get("picked")
        skipped = picked in (None, "", "SKIP")
        names_offered = list(row.get("not_picked") or []) + ([] if skipped else [picked])
        options = [_relic_option(names, name) for name in names_offered]
        failed = next((o for o in options if isinstance(o, Drop)), None)
        if failed is not None:
            drop("boss_relic", floor, failed)
            continue
        options.append(SKIP)
        emit("boss_relic", floor, record, tags, options, len(options) - 1 if skipped else len(options) - 2)

    # Rest sites and smith targets.
    for row in run.get("campfire_choices") or []:
        floor = rs._floor(row)
        key = row.get("key")
        kinds = ("campfire", "smith_target") if key == "SMITH" else ("campfire",)
        rebuilt = state(floor, False)
        if isinstance(rebuilt, Drop):
            for kind in kinds:
                drop(kind, floor, rebuilt)
            continue
        record, tags, counters = rebuilt
        options = campfire_options(record, names, girya_lifts=counters.get("girya"))
        logged = RUBY if key == "RECALL" else Option("rest_action", CAMPFIRE_ACTIONS.get(key, str(key)))
        if logged not in options:
            reason = Drop("campfire_option_unavailable", f"{key} not among {[o.ident for o in options]}")
            for kind in kinds:
                drop(kind, floor, reason)
            continue
        emit("campfire", floor, record, tags, options, options.index(logged))
        if key != "SMITH":
            continue
        targets = upgradable_cards(record, names)
        target = _card_option(names, row.get("data"), "deck_card")
        if isinstance(target, Drop):
            drop("smith_target", floor, target)
        elif target not in targets:
            drop("smith_target", floor, Drop("smith_target_unavailable", str(row.get("data"))))
        else:
            emit("smith_target", floor, record, tags, targets, targets.index(target))

    # Events (first stage only; the map has no other).
    for row in run.get("event_choices") or []:
        floor = rs._floor(row)
        event, choice = row.get("event_name"), row.get("player_choice")
        target = event_map.lookup(event, choice) if isinstance(event, str) and isinstance(choice, str) else None
        if target is None:
            drop("event", floor, Drop(f"event_unmapped:{event}", str(choice)))
            continue
        rebuilt = state(floor, False)
        if isinstance(rebuilt, Drop):
            drop("event", floor, rebuilt)
            continue
        record, tags, _counters = rebuilt
        gym_event, stage, value = target
        options, approximate = event_map.options(gym_event, stage, record, chosen=value)
        wanted = (Option("event_option", f"{gym_event}:{value}", extra=(-1,)) if isinstance(value, str)
                  else Option("event_option", gym_event, extra=(stage, value)))
        if wanted not in options:
            drop("event", floor, Drop(f"event_option_unavailable:{event}", str(choice)))
            continue
        emit("event", floor, record, tags, options, options.index(wanted), (UNCONDITIONED,) if approximate else ())

    # Sapphire Key: the logged skip, and chest relics taken while the key was not held.
    blue = run.get("blue_key_relic_skipped_log")
    blue_floor = as_int(blue["floor"]) if isinstance(blue, dict) and "floor" in blue else None
    chest_relics: list[tuple[int, object, int]] = []
    if blue_floor is not None:
        chest_relics.append((blue_floor, blue.get("relicID"), 0))
    for index, symbol in enumerate(run["path_per_floor"]):
        floor = index + 1
        if symbol != "T" or (blue_floor is not None and floor >= blue_floor):
            continue
        gained = [row["key"] for row in run.get("relics_obtained") or [] if rs._floor(row) == floor]
        if gained:
            chest_relics.append((floor, gained[0], 1))
    for floor, name, chosen in sorted(chest_relics, key=lambda item: item[0]):
        rebuilt = state(floor, False)
        if isinstance(rebuilt, Drop):
            drop("sapphire", floor, rebuilt)
            continue
        record, tags, _counters = rebuilt
        relic = _relic_option(names, name)
        if isinstance(relic, Drop):
            drop("sapphire", floor, relic)
            continue
        emit("sapphire", floor, record, tags, (SAPPHIRE, relic), chosen)

    # Weak: Neow, shop purchases and purges (the single logged option each).
    bonus = run.get("neow_bonus")
    if isinstance(bonus, str):
        rebuilt = state(0, False)
        if isinstance(rebuilt, Drop):
            drop("neow", 0, rebuilt)
        else:
            emit("neow", 0, rebuilt[0], rebuilt[1], (Option("neow", f"{bonus}:{run.get('neow_cost') or 'NONE'}"),), 0)
    for kind, items, floors, make in (
            ("shop_buy", "items_purchased", "item_purchase_floors", lambda name: _shop_option(names, name)),
            ("shop_purge", "items_purged", "items_purged_floors", lambda name: _card_option(names, name, "purge"))):
        for name, at in zip(run.get(items) or [], run.get(floors) or [], strict=True):
            floor = as_int(at)
            rebuilt = state(floor, False)
            if isinstance(rebuilt, Drop):
                drop(kind, floor, rebuilt)
                continue
            option = make(name)
            if isinstance(option, Drop):
                drop(kind, floor, option)
                continue
            emit(kind, floor, rebuilt[0], rebuilt[1], (option,), 0)

    by_floor = lambda item: item.floor  # noqa: E731
    return sorted(strong, key=by_floor), sorted(weak, key=by_floor), sorted(drops, key=by_floor)


__all__ = [
    "ACT4_BOSS", "BOSS_FLOORS", "CARD_METADATA", "DecisionDrop", "DecisionRow", "WEAK_TYPES", "act_boss", "campfire_options", "decisions", "keys_at",
    "out_of_pool", "record_at", "upgradable_cards",
]
