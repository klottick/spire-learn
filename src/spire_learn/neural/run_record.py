"""Canonical run-state record and option list read from a public Run observation (stdlib only).

``RunObservationReader`` reads a live Gym Run observation the way ``NoncombatHeuristic`` does (descriptor
``tensors``/``fields``, ``vocabularies``, ``*_known`` masks), so tests can use nested lists. It reads public
fields and legal actions only. Map nodes expose the columns ``MAP_COLUMNS`` and ``resolved_room`` only for
visited nodes; the record never contains map content.

A strong-boundary option never carries an unknown name: an unpublished or ``padding`` card, relic or event ident,
or an unpublished event stage/option cell, raises ``RunRecordError`` (as does an unnamed held relic or deck card)
instead of reaching the scorer as an unknown id. At ``card_reward`` the Gym's ``leave`` (Neow's card choice offers
it in place of ``skip``) is ``Option("skip", "skip")``, the pass the log path emits (Ruling Y).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from spire_learn.neural.map_features import subtree_summary
from spire_learn.neural.noncombat_heuristic import POTION_VERBS

V3_OPTION_KINDS = (
    "card", "skip", "singing_bowl", "relic", "potion", "rest_action", "event_option", "neow", "shop_card",
    "shop_relic", "shop_potion", "purge", "leave", "key", "map_node", "deck_card",
)
V3_TYPES = ("card_reward", "boss_relic", "campfire", "smith_target", "event", "sapphire")
# Stage 1 callers still use the v3 type set for routing and dataset selection.
STRONG_TYPES = V3_TYPES
# Keep the cancel kind ID for existing v4 vocabularies and serialized rows.
OPTION_KINDS = V3_OPTION_KINDS + ("confirm", "cancel")
STAGE2_TYPES = ("map", "shop", "neow", "deck_select", "potion_reward", "emerald_reward")
CLONE_TYPES = STAGE2_TYPES + ("event", "campfire", "sapphire")
MECHANICAL = frozenset({
    "single", "gold", "open_card_reward", "card_before_relic", "relic", "open_chest", "proceed",
    "act4_continue", "confirm_boss_relic_skip",
})
# The log path's act boss when neither the log nor a boss source names it (never produced by live play).
BOSS_UNKNOWN = "boss_unknown"
# The live act boss while the Gym publishes no map (the Neow screen, act transitions): map_boss is not known.
BOSS_HIDDEN = "boss_hidden"
MAP_COLUMNS = ("floor", "x", "y", "kind", "burning", "visited", "revealed")
# Events whose handlers publish no event_stage/event_option; their options are named by choice kind.
ACCEPTED_HANDLER_EVENTS = frozenset(
    {"upgrade_shrine", "purifier", "ancient_writing", "joust", "falling", "tomb_of_lord_red_mask"})
# Events whose first stage publishes some rows as item rows (We Meet Again's potion and card, N'loth's relics).
# Those rows carry no stage/option the reader keeps, so they are named by choice kind, like the accepted handlers.
ITEM_ROW_EVENTS = frozenset({"we_meet_again", "nloth"})
ITEM_ROW_CHOICES = frozenset({"event_potion", "event_card", "event_relic"})
REST_ACTIONS = frozenset({"rest", "smith", "lift", "toke", "dig"})
# Choice kinds an accepted-handler event offers at its first decision (spire-lab m8_support/mod.rs:73-78
# prefers one of these and falls back to ``leave`` when none is offered) and those that only follow it.
FIRST_STAGE_CHOICES = frozenset({
    "shrine_upgrade", "shrine_remove", "ancient_elegance", "ancient_simplicity", "joust_murderer", "joust_owner",
    "falling_lose", "tomb_gold", "tomb_offer_gold"})
LATER_STAGE_CHOICES = frozenset({"joust_continue", "joust_result"})
CARD_REWARD_CHOICES = frozenset({"card", "skip", "singing_bowl"})
BOSS_RELIC_CHOICES = frozenset({"relic", "skip"})
CAMPFIRE_CHOICES = REST_ACTIONS | {"recall"}
KEY_CHOICES = {"recall": "ruby", "sapphire": "sapphire", "emerald": "emerald"}
SELECTION_VERBS = ("select", "confirm", "cancel")
REWARD_ROOMS = frozenset({"rewards", "treasure", "boss_treasure", "boss_relic_child"})
REWARD_CHOICES = frozenset({"gold", "card_reward", "relic", "sapphire", "emerald", "open_chest",
                            "potion", "proceed", "leave"})
SHOP_KINDS = {"card": "shop_card", "relic": "shop_relic", "potion": "shop_potion",
              "purge": "purge", "leave": "leave"}
SELECTION_FAMILIES = {
    **dict.fromkeys(("ancient_elegance", "campfire_toke", "empty_cage", "event_remove", "neow_remove",
                     "shop_purge", "shrine_remove"), "remove"),
    **dict.fromkeys(("event_upgrade", "neow_upgrade", "shrine_upgrade", "smith"), "upgrade"),
    **dict.fromkeys(("event_transform", "neow_transform"), "transform"),
    "event_duplicate": "duplicate",
}
OPERATIONS = ("remove", "upgrade", "transform", "duplicate", "other")
NEOW_BONUSES = {
    "three_cards": "THREE_CARDS", "random_rare": "ONE_RANDOM_RARE_CARD", "remove_one": "REMOVE_CARD",
    "upgrade_one": "UPGRADE_CARD", "transform_one": "TRANSFORM_CARD",
    "three_uncommon_colorless": "RANDOM_COLORLESS", "three_potions": "THREE_SMALL_POTIONS",
    "common_relic": "RANDOM_COMMON_RELIC", "max_hp": "TEN_PERCENT_HP_BONUS", "lament": "THREE_ENEMY_KILL",
    "gold": "HUNDRED_GOLD", "rare_colorless": "RANDOM_COLORLESS_2", "rare_relic": "ONE_RARE_RELIC",
    "three_rare_cards": "THREE_RARE_CARDS", "transform_two": "TRANSFORM_TWO_CARDS", "remove_two": "REMOVE_TWO",
    "gold250": "TWO_FIFTY_GOLD", "max_hp_twice": "TWENTY_PERCENT_HP_BONUS", "boss_swap": "BOSS_RELIC",
}
NEOW_COSTS = {"none": "NONE", "max_hp_loss": "TEN_PERCENT_HP_LOSS", "no_gold": "NO_GOLD",
              "random_curse": "CURSE", "current_hp_loss": "PERCENT_DAMAGE"}


class RunRecordError(ValueError):
    """The observation lacks a field the record requires."""


class Stage2Error(RunRecordError):
    """A noncombat boundary cannot be represented by the Stage 2 reader."""


@dataclass(frozen=True)
class Mechanical:
    name: str
    action: int | None = field(default=None, compare=False)

    def __post_init__(self):
        if self.name not in MECHANICAL:
            raise Stage2Error(f"unknown mechanical action {self.name!r}")


@dataclass(frozen=True)
class Option:
    kind: str
    ident: str
    upgrades: int = 0
    extra: tuple[int, ...] = ()
    extra2: tuple[float, ...] = ()
    # Decision-local index used only for live dispatch; it is not part of the option's identity.
    action: int | None = field(default=None, compare=False)

    def to_json(self) -> dict:
        data = {"kind": self.kind, "ident": self.ident, "upgrades": self.upgrades, "extra": list(self.extra)}
        if self.extra2:
            data["extra2"] = list(self.extra2)
        return data

    @classmethod
    def from_json(cls, data: Mapping) -> "Option":
        return cls(kind=data["kind"], ident=data["ident"], upgrades=int(data.get("upgrades", 0)),
                   extra=tuple(int(value) for value in data.get("extra", ())),
                   extra2=tuple(float(value) for value in data.get("extra2", ())))


@dataclass(frozen=True)
class RunStateRecord:
    character: str
    ascension: int
    act: int
    floor: int
    hp: int
    max_hp: int
    gold: int
    deck: tuple[tuple[str, int, int], ...]
    relics: tuple[str, ...]
    potions: tuple[str | None, ...]
    keys: tuple[bool, bool, bool]
    # Sorted (relic id, value) pairs, known values only (the Gym counter convention; live: visible_counter).
    relic_counters: tuple[tuple[str, int], ...] = ()
    # The act's boss as a Gym encounter id (live: context.map_boss), BOSS_HIDDEN (no map yet), or BOSS_UNKNOWN (log path only).
    boss: str = BOSS_UNKNOWN

    def to_json(self) -> dict:
        return {
            "character": self.character, "ascension": self.ascension, "act": self.act, "floor": self.floor,
            "hp": self.hp, "max_hp": self.max_hp, "gold": self.gold,
            "deck": [list(card) for card in self.deck], "relics": list(self.relics),
            "potions": list(self.potions), "keys": list(self.keys),
            "relic_counters": [list(pair) for pair in self.relic_counters],
            "boss": self.boss,
        }

    @classmethod
    def from_json(cls, data: Mapping) -> "RunStateRecord":
        return cls(
            character=data["character"], ascension=int(data["ascension"]), act=int(data["act"]),
            floor=int(data["floor"]), hp=int(data["hp"]), max_hp=int(data["max_hp"]), gold=int(data["gold"]),
            deck=tuple((str(card), int(upgrades), int(misc)) for card, upgrades, misc in data["deck"]),
            relics=tuple(data["relics"]), potions=tuple(data["potions"]),
            keys=tuple(bool(key) for key in data["keys"]),
            relic_counters=tuple((str(relic), int(value)) for relic, value in data.get("relic_counters", ())),
            boss=str(data.get("boss", BOSS_UNKNOWN)),
        )


@dataclass(frozen=True)
class Decision:
    type: str
    record: RunStateRecord
    options: tuple[Option, ...]


class RunObservationReader:
    """Reads the record, options and decision type of a Run boundary from its public observation."""

    def __init__(self, descriptor: Mapping):
        tensors = {tensor["key"]: tensor for tensor in descriptor["tensors"]}
        self._fields = {key: list(tensor.get("fields") or ()) for key, tensor in tensors.items()}
        self.vocab = {name: tuple(values) for name, values in descriptor["vocabularies"].items()}

    # --- observation access (same conventions as NoncombatHeuristic) ----------------------

    def _scalar(self, observation, key: str, field_name: str) -> int | None:
        column = self._fields[key].index(field_name)
        return int(observation[key][column]) if observation[f"{key}_known"][column] else None

    def _cell(self, observation, key: str, row: int, field_name: str) -> int | None:
        column = self._fields[key].index(field_name)
        return int(observation[key][row][column]) if observation[f"{key}_known"][row][column] else None

    def _name(self, vocabulary: str, value: int | None) -> str | None:
        return None if value is None else self.vocab[vocabulary][value]

    def _known_name(self, vocabulary: str, value: int | None, what: str) -> str:
        name = self._name(vocabulary, value)
        if name is None or name == "padding":
            raise RunRecordError(f"{what} has no published {vocabulary} name")
        return name

    def _required(self, observation, key: str, field_name: str) -> int:
        value = self._scalar(observation, key, field_name)
        if value is None:
            raise RunRecordError(f"the Run boundary does not publish {key}.{field_name}")
        return value

    # --- record ----------------------------------------------------------------------------

    def record(self, observation) -> RunStateRecord:
        occupied = observation["permanent_cards_occupied"]
        deck = []
        for row in range(len(occupied)):
            if occupied[row]:
                card = self._name("card", self._cell(observation, "permanent_cards", row, "card_kind"))
                if card is None:
                    raise RunRecordError(f"permanent card row {row} has no published card kind")
                deck.append((card, self._cell(observation, "permanent_cards", row, "upgrades") or 0,
                             self._cell(observation, "permanent_cards", row, "misc") or 0))
        occupied = observation["relics_occupied"]
        relics = tuple(
            self._known_name("relic", self._cell(observation, "relics", row, "relic_kind"), f"relic row {row}")
            for row in range(len(occupied)) if occupied[row])
        known, occupied = observation["potions_known"], observation["potions_occupied"]
        potions = tuple(
            self._name("potion", self._cell(observation, "potions", row, "potion_kind")) if occupied[row] else None
            for row in range(len(occupied)) if known[row][0] == 1)
        return RunStateRecord(
            character=self._name("character", self._required(observation, "context", "character")),
            ascension=self._required(observation, "context", "ascension"),
            act=self._required(observation, "context", "act"),
            floor=self._required(observation, "context", "floor"),
            hp=self._required(observation, "player", "hp"),
            max_hp=self._required(observation, "player", "max_hp"),
            gold=self._required(observation, "player", "gold"),
            deck=tuple(sorted(deck)), relics=relics, potions=potions,
            keys=tuple(bool(self._scalar(observation, "context", name)) for name in ("ruby", "sapphire", "emerald")),
            relic_counters=tuple(sorted(self.relic_counters(observation).items())),
            boss=self._boss(observation),
        )

    def _boss(self, observation) -> str:
        value = self._scalar(observation, "context", "map_boss")
        if value is None:
            return BOSS_HIDDEN
        return self._known_name("encounter", value, "context.map_boss")

    def public_boss(self, observation) -> str:
        """The act boss the public Run observation shows: ``context.map_boss`` as its Gym encounter id (for example
        ``champ``), or ``BOSS_HIDDEN`` while no map is published. An unnamed or ``padding`` id raises
        ``RunRecordError``. This is the record's ``boss`` field, read through the descriptor's vocabulary."""
        return self._boss(observation)

    def relic_counters(self, observation) -> dict[str, int]:
        occupied = observation["relics_occupied"]
        counters = {}
        for row in range(len(occupied)):
            if occupied[row]:
                value = self._cell(observation, "relics", row, "visible_counter")
                if value is not None:
                    relic = self._known_name("relic", self._cell(observation, "relics", row, "relic_kind"),
                                             f"relic row {row}")
                    counters[relic] = value
        return counters

    # --- map (public columns only) ----------------------------------------------------------

    def map_nodes(self, observation) -> list[dict]:
        """Occupied nodes as ``row`` plus ``MAP_COLUMNS``; ``resolved_room`` only where ``visited == 1``."""
        occupied = observation["map_nodes_occupied"]
        nodes = []
        for row in range(len(occupied)):
            if not occupied[row]:
                continue
            node: dict[str, Any] = {"row": row}
            for name in MAP_COLUMNS:
                value = self._cell(observation, "map_nodes", row, name)
                node[name] = self._name("map_kind", value) if name == "kind" else value
            if node["visited"] == 1:
                node["resolved_room"] = self._name(
                    "map_kind", self._cell(observation, "map_nodes", row, "resolved_room"))
            nodes.append(node)
        return nodes

    def map_edges(self, observation) -> list[tuple[int, int]]:
        occupied = observation["map_edges_occupied"]
        edges = []
        for row in range(len(occupied)):
            if occupied[row]:
                source = self._cell(observation, "map_edges", row, "source_row")
                target = self._cell(observation, "map_edges", row, "target_row")
                if source is not None and target is not None:
                    edges.append((source, target))
        return edges

    def current_node(self, observation) -> int | None:
        return self._scalar(observation, "current_node", "row")

    # --- actions, options and decision type -------------------------------------------------

    def _actions(self, observation, legal: Sequence[int]) -> list[dict]:
        actions = []
        for index in legal:
            verb = self._name("verb", self._cell(observation, "actions", index, "verb"))
            group = self._name("row_group", self._cell(observation, "actions", index, "source_group"))
            row = self._cell(observation, "actions", index, "source_row")
            row = -1 if row is None else row
            choice = None
            if verb == "choose" and group == "offers" and row >= 0:
                choice = self._name("choice", self._cell(observation, "offers", row, "choice_kind"))
            actions.append({"index": int(index), "verb": verb, "group": group, "row": row, "choice": choice})
        return actions

    def reward_choices(self, observation, legal: Sequence[int]) -> list[tuple[int, str]]:
        """``(action index, choice kind)`` for each legal offer choice of a ``rewards`` room, else []."""
        if self._room(observation) != "rewards":
            return []
        return [(item["index"], item["choice"]) for item in self._actions(observation, sorted(int(i) for i in legal))
                if item["choice"] is not None]

    def map_moves(self, observation, legal: Sequence[int]) -> list[tuple[int, int]]:
        """``(action index, target map row)`` for each legal map move, in action order."""
        moves = []
        for item in self._actions(observation, sorted(int(index) for index in legal)):
            if item["verb"] == "move" and item["group"] == "map_nodes" and item["row"] >= 0:
                moves.append((item["index"], item["row"]))
        return moves

    def _event(self, observation) -> str | None:
        return self._name("event", self._scalar(observation, "context", "event_kind"))

    def _room(self, observation) -> str:
        return self._name("room", self._scalar(observation, "context", "room_kind")) or "padding"

    def _event_is_first_stage(self, observation, event: str | None, actions) -> bool:
        if event in ACCEPTED_HANDLER_EVENTS:
            choices = {item["choice"] for item in actions}
            return bool(choices & FIRST_STAGE_CHOICES) and not choices & LATER_STAGE_CHOICES
        if event in ITEM_ROW_EVENTS and {item["choice"] for item in actions} & ITEM_ROW_CHOICES:
            return True
        stages = [self._cell(observation, "offers", item["row"], "event_stage")
                  for item in actions if item["choice"] == "event_option"]
        return bool(stages) and all(stage == 0 for stage in stages)

    def _deck_candidate(self, observation, item: dict) -> bool:
        """A legal ``select`` of an eligible, not yet selected permanent-card row."""
        row = item["row"]
        if item["verb"] != "select" or item["group"] != "selection" or row < 0:
            return False
        if self._cell(observation, "selection", row, "eligible") == 0:
            return False
        if self._cell(observation, "selection", row, "selected") == 1:
            return False
        if self._name("row_group", self._cell(observation, "selection", row, "source_group")) != "permanent_cards":
            return False
        card_row = self._cell(observation, "selection", row, "source_row")
        return card_row is not None and card_row >= 0

    def reward_screen(self, observation) -> tuple[int, int, str] | None:
        room = self._room(observation)
        if room in REWARD_ROOMS:
            return (self._required(observation, "context", "act"),
                    self._required(observation, "context", "floor"), room)
        return None

    def decision(self, observation, legal: Sequence[int], *, emerald_skipped: bool = False) -> Decision | Mechanical:
        """Classify a live noncombat boundary using the Gym's legal action indices."""
        indices = sorted(int(index) for index in legal)
        if len(indices) != len(set(indices)):
            raise Stage2Error("duplicate legal action index")
        actions = self._actions(observation, indices)
        ordinary = [item for item in actions if item["verb"] not in POTION_VERBS
                    and item["verb"] != "cancel" and item["choice"] != "cancel_skip"]
        room = self._room(observation)
        try:
            return self._decision(observation, room, ordinary, actions, emerald_skipped)
        except Stage2Error:
            raise
        except RunRecordError as error:
            raise Stage2Error(str(error)) from error

    def _decision(self, observation, room, ordinary, actions, emerald_skipped) -> Decision | Mechanical:
        choices = {}
        for item in ordinary:
            if item["choice"] is not None:
                choices.setdefault(item["choice"], item)
        if room in REWARD_ROOMS and ordinary and all(item["choice"] in REWARD_CHOICES for item in ordinary):
            if emerald_skipped:
                choices.pop("emerald", None)
                ordinary = [item for item in ordinary if item["choice"] != "emerald"]
            return self._reward_decision(observation, ordinary, actions, choices)
        if room == "proceed_without_relic" and "confirm_skip" in choices:
            return Mechanical("confirm_boss_relic_skip", choices["confirm_skip"]["index"])
        if room == "act3_ending" and "act3_continue" in choices:
            item = choices["act3_continue"]
            stage = self._cell(observation, "offers", item["row"], "amount")
            if stage == 4 and all(self._scalar(observation, "context", key) for key in ("ruby", "sapphire", "emerald")):
                return Mechanical("act4_continue", item["index"])

        if len(ordinary) == 1:
            return Mechanical("single", ordinary[0]["index"])
        if any(item["verb"] in SELECTION_VERBS for item in ordinary):
            return self._deck_selection(observation, room, ordinary)
        if room == "map" and any(item["verb"] == "move" for item in ordinary):
            return self._map_decision(observation, ordinary)
        if room == "shop" and choices.keys() & SHOP_KINDS.keys():
            return self._typed(observation, "shop", ordinary, self._shop_option)
        if room == "neow" and choices.keys() & {"neow_blessing", "neow_max_hp", "neow_lament"}:
            return self._typed(observation, "neow", ordinary, self._neow_option)
        if room == "event" and choices:
            event = self._known_name("event", self._scalar(observation, "context", "event_kind"), "event room")
            return self._typed(observation, "event", ordinary,
                               lambda obs, item: self._stage2_event_option(obs, item, event))
        if room == "campfire" and choices.keys() & CAMPFIRE_CHOICES:
            return self._stage2_existing(observation, "campfire", ordinary, CAMPFIRE_CHOICES)
        if room == "boss_relic_choice" and choices.keys() & BOSS_RELIC_CHOICES:
            return self._stage2_existing(observation, "boss_relic", ordinary, BOSS_RELIC_CHOICES)
        if room == "card_reward" and choices.keys() & (CARD_REWARD_CHOICES | {"leave"}):
            return self._stage2_existing(observation, "card_reward", ordinary, CARD_REWARD_CHOICES | {"leave"})
        raise Stage2Error(f"unclassified {room!r} boundary with legal actions {actions!r}")

    def _typed(self, observation, kind, actions, option_for) -> Decision:
        options = []
        for item in actions:
            option = option_for(observation, item)
            if option is None:
                raise Stage2Error(f"unclassified {kind} action {item!r}")
            options.append(replace(option, action=item["index"]))
        return Decision(kind, self.record(observation), tuple(options))

    def _stage2_existing(self, observation, decision, actions, allowed) -> Decision:
        return self._typed(observation, decision, actions,
                           lambda obs, item: self._option(obs, item, decision, None)
                           if item["choice"] in allowed else None)

    def _reward_decision(self, observation, ordinary, actions, choices) -> Decision | Mechanical:
        if "gold" in choices:
            return Mechanical("gold", choices["gold"]["index"])
        if "card_reward" in choices:
            name = ("card_before_relic" if choices.keys() & {"relic", "sapphire", "emerald"}
                    else "open_card_reward")
            return Mechanical(name, choices["card_reward"]["index"])

        # A lone reward claim is mandatory if there is no alternative. The named claims
        # and exits retain their specific routes, including exits that can offer discards.
        if len(ordinary) == 1 and ordinary[0]["choice"] in {"sapphire", "emerald", "potion"}:
            return Mechanical("single", ordinary[0]["index"])

        # Neow's potion child publishes Leave as the action that closes its reward screen.
        exit_action = choices.get("proceed") or choices.get("leave")
        if "sapphire" in choices:
            options = [item for item in ordinary if item["choice"] in {"relic", "sapphire"}]
            return self._stage2_existing(observation, "sapphire", options, {"relic", "sapphire"})
        if "relic" in choices:
            return Mechanical("relic", choices["relic"]["index"])
        if "emerald" in choices:
            if exit_action is None:
                raise Stage2Error("emerald reward has no legal exit")
            key = Option("key", "emerald", action=choices["emerald"]["index"])
            return Decision("emerald_reward", self.record(observation), (key, Option("skip", "skip")))
        if "open_chest" in choices:
            return Mechanical("open_chest", choices["open_chest"]["index"])

        free_slots = sum(bool(known[0]) and not occupied
                         for known, occupied in zip(observation["potions_known"], observation["potions_occupied"]))
        potions = [item for item in ordinary if item["choice"] == "potion"]
        discards = []
        if not free_slots and not potions:
            discards = [item for item in actions if item["verb"] == "discard_potion" and item["group"] == "potions"]
            if discards and not self._pending_potion(observation):
                discards = []
        if potions or discards:
            if exit_action is None:
                raise Stage2Error("potion reward has no legal exit")
            reward_actions = sorted([*potions, *discards, exit_action], key=lambda item: item["index"])
            return self._typed(observation, "potion_reward", reward_actions,
                               lambda obs, item: self._potion_reward_option(obs, item, exit_action, free_slots))
        if exit_action is not None:
            return Mechanical("proceed", exit_action["index"])
        raise Stage2Error(f"unclassified rewards boundary with legal actions {actions!r}")

    def _pending_potion(self, observation) -> bool:
        for row, occupied in enumerate(observation["offers_occupied"]):
            if not occupied:
                continue
            choice = self._name("choice", self._cell(observation, "offers", row, "choice_kind"))
            status = self._name("choice_status", self._cell(observation, "offers", row, "status"))
            if choice == "potion" and status == "disabled":
                return True
        return False

    def _potion_reward_option(self, observation, item, exit_action, free_slots) -> Option:
        extra = (free_slots / 5,)
        if item is exit_action:
            return Option("skip", "skip", extra2=extra)
        if item["verb"] == "discard_potion":
            potion = self._known_name("potion", self._cell(observation, "potions", item["row"], "potion_kind"),
                                      "discarded potion")
            return Option("potion", f"discard:{potion}", extra2=extra)
        return replace(self._offer_option(observation, item["row"], "potion", "potion"), extra2=extra)

    def _map_decision(self, observation, actions) -> Decision:
        nodes = self.map_nodes(observation)
        by_row = {node["row"]: node for node in nodes}
        edges = self.map_edges(observation)

        def option_for(_observation, item):
            if item["verb"] != "move" or item["group"] != "map_nodes":
                return None
            row = item["row"]
            node = by_row.get(row)
            if node is None or node["kind"] in (None, "padding") or node["x"] is None:
                raise Stage2Error(f"map action has no published target node at row {row}")
            return Option("map_node", node["kind"], extra2=(node["x"] / 6, *subtree_summary(nodes, edges, row)))

        return self._typed(observation, "map", actions, option_for)

    def _offer_option(self, observation, row, family, kind) -> Option:
        name = self._known_name(family, self._cell(observation, "offers", row, f"{family}_kind"), f"offer row {row}")
        upgrades = (self._cell(observation, "offers", row, "upgrades") or 0) if family == "card" else 0
        return Option(kind, name, upgrades)

    def _shop_option(self, observation, item) -> Option | None:
        choice = item["choice"]
        if choice not in SHOP_KINDS:
            return None
        if choice == "leave":
            return Option("leave", "leave")
        row = item["row"]
        price = self._cell(observation, "offers", row, "price")
        if price is None:
            raise Stage2Error(f"shop offer row {row} has no price")
        gold = self._required(observation, "player", "gold")
        extra = (price / 300, price / gold if gold else 0.0)
        option = Option("purge", "purge") if choice == "purge" else self._offer_option(
            observation, row, choice, SHOP_KINDS[choice])
        return replace(option, extra2=extra)

    def _neow_option(self, observation, item) -> Option | None:
        choice, row = item["choice"], item["row"]
        if choice == "neow_blessing":
            reward = self._name("neow_reward", self._cell(observation, "offers", row, "neow_reward"))
            drawback = self._name("neow_drawback", self._cell(observation, "offers", row, "neow_drawback"))
        elif choice in {"neow_lament", "neow_max_hp"}:
            reward, drawback = choice.removeprefix("neow_"), "none"
        else:
            return None
        if reward not in NEOW_BONUSES or drawback not in NEOW_COSTS:
            raise Stage2Error(f"unknown Neow blessing reward={reward!r} drawback={drawback!r}")
        return Option("neow", f"{NEOW_BONUSES[reward]}:{NEOW_COSTS[drawback]}")

    def _deck_selection(self, observation, room, actions) -> Decision:
        operation = self._known_name("selection_operation",
                                     self._scalar(observation, "selection_counts", "operation"), "deck selection")
        smith = room == "campfire" and operation == "smith"
        extra = ()
        if not smith:
            family = SELECTION_FAMILIES.get(operation, "other")
            required = self._required(observation, "selection_counts", "required")
            selected = self._required(observation, "selection_counts", "selected_count")
            extra = (*(float(family == name) for name in OPERATIONS), max(0, required - selected) / 3)

        def option_for(obs, item):
            verb = item["verb"]
            if verb == "confirm":
                return Option("confirm", "confirm", extra2=extra)
            if not self._deck_candidate(obs, item):
                return None
            card_row = self._cell(obs, "selection", item["row"], "source_row")
            card = self._known_name("card", self._cell(obs, "permanent_cards", card_row, "card_kind"), "deck target")
            upgrades = self._cell(obs, "permanent_cards", card_row, "upgrades") or 0
            return Option("deck_card", card, upgrades, extra2=extra)

        return self._typed(observation, "smith_target" if smith else "deck_select", actions, option_for)

    def _stage2_event_option(self, observation, item, event) -> Option | None:
        choice, row = item["choice"], item["row"]
        if choice is None:
            return None
        stage = self._cell(observation, "offers", row, "event_stage")
        index = self._cell(observation, "offers", row, "event_option")
        if choice == "event_option":
            if stage is None or index is None:
                raise Stage2Error(f"{event} event_option row {row} has no published stage or option")
            return Option("event_option", event if stage == 0 else f"{event}:{index}",
                          extra=(stage, index), extra2=(stage / 4,))
        # The Joust handler uses named screens rather than event_stage cells.
        stage = stage if stage is not None else {"joust_continue": 1, "joust_result": 2}.get(choice, 0)
        legacy = self._option(observation, item, "event", event)
        return Option("event_option", f"{event}:{choice}",
                      extra=legacy.extra if legacy is not None else (), extra2=(stage / 4,))

    def decision_type(self, observation, legal: Sequence[int]) -> str | None:
        actions = self._actions(observation, sorted(int(index) for index in legal))
        if any(item["verb"] in SELECTION_VERBS for item in actions):
            operation = self._name("selection_operation", self._scalar(observation, "selection_counts", "operation"))
            if operation != "smith":
                return None
            return "smith_target" if any(self._deck_candidate(observation, item) for item in actions) else None
        room = self._room(observation)
        choices = {item["choice"] for item in actions}
        if room == "map":
            return "map" if any(item["verb"] == "move" and item["group"] == "map_nodes" for item in actions) else None
        if room == "card_reward":
            return "card_reward" if choices & CARD_REWARD_CHOICES else None
        if room == "boss_relic_choice":
            return "boss_relic" if choices & BOSS_RELIC_CHOICES else None
        if room == "campfire":
            return "campfire" if choices & CAMPFIRE_CHOICES else None
        if "sapphire" in choices:
            return "sapphire"
        if room == "rewards" and "emerald" in choices:
            return "emerald_reward"
        if room == "event":
            return "event" if self._event_is_first_stage(observation, self._event(observation), actions) else None
        return None

    def options(self, observation, legal: Sequence[int]) -> list[tuple[int, Option]]:
        """(action index, option) for each legal action of a strong boundary, an emerald reward or a map."""
        legal = sorted(int(index) for index in legal)
        decision = self.decision_type(observation, legal)
        if decision is None:
            return []
        actions = self._actions(observation, legal)
        event = self._event(observation)
        result = []
        for item in actions:
            option = self._option(observation, item, decision, event)
            if option is not None:
                result.append((item["index"], option))
        return result

    def _option(self, observation, item: dict, decision: str, event: str | None) -> Option | None:
        row, choice = item["row"], item["choice"]
        if decision == "map":
            if item["verb"] != "move" or item["group"] != "map_nodes" or row < 0:
                return None
            cell = lambda name: self._cell(observation, "map_nodes", row, name)  # noqa: E731
            return Option("map_node", self._name("map_kind", cell("kind")), extra=(cell("x"), cell("y"), cell("burning")))
        if decision == "smith_target":
            if not self._deck_candidate(observation, item):
                return None
            card_row = self._cell(observation, "selection", row, "source_row")
            card = self._known_name("card", self._cell(observation, "permanent_cards", card_row, "card_kind"),
                                    f"smith target (permanent card row {card_row})")
            return Option("deck_card", card, self._cell(observation, "permanent_cards", card_row, "upgrades") or 0)
        if choice is None:
            return None
        if choice in KEY_CHOICES:
            return Option("key", KEY_CHOICES[choice])
        if decision == "emerald_reward":
            return None
        if decision == "event" and event in ACCEPTED_HANDLER_EVENTS:
            if choice not in FIRST_STAGE_CHOICES and choice != "leave":
                return None
            return Option("event_option", f"{event}:{choice}", extra=(-1,))
        if decision == "event" and event in ITEM_ROW_EVENTS and choice in ITEM_ROW_CHOICES:
            return Option("event_option", f"{event}:{choice}", extra=(-1,))
        if choice == "card":
            card = self._known_name("card", self._cell(observation, "offers", row, "card_kind"),
                                    f"{decision} card offer row {row}")
            return Option("card", card, self._cell(observation, "offers", row, "upgrades") or 0)
        if choice == "relic":
            return Option("relic", self._known_name("relic", self._cell(observation, "offers", row, "relic_kind"),
                                                    f"{decision} relic offer row {row}"))
        if choice == "leave" and decision == "card_reward":
            return Option("skip", "skip")  # Ruling Y: the same pass as skip, which the log path emits
        if choice in ("skip", "singing_bowl", "leave"):
            return Option(choice, choice)
        if choice in REST_ACTIONS:
            return Option("rest_action", choice)
        if decision == "event" and choice == "event_option":
            if event is None or event == "padding":
                raise RunRecordError(f"event option row {row} is offered in a room with no published event")
            extra = (self._cell(observation, "offers", row, "event_stage"),
                     self._cell(observation, "offers", row, "event_option"))
            if None in extra:
                raise RunRecordError(f"{event} event_option row {row} has an unpublished event_stage or event_option")
            return Option("event_option", event, extra=extra)
        return None


__all__ = [
    "ACCEPTED_HANDLER_EVENTS", "CLONE_TYPES", "Decision", "ITEM_ROW_CHOICES", "ITEM_ROW_EVENTS", "MAP_COLUMNS",
    "MECHANICAL", "Mechanical", "OPTION_KINDS", "Option", "RunObservationReader", "RunRecordError", "RunStateRecord",
    "STAGE2_TYPES", "STRONG_TYPES", "Stage2Error", "V3_OPTION_KINDS", "V3_TYPES",
]
