"""Elite-readiness probe: practice fights against an act's possible elites (stdlib at import).

Before a path is chosen, ``EliteProbe`` plays short fights against each elite the act may offer, with the
run's public deck, relics, potions and HP and the run's own combat player, and says whether the run is ready.
It reads only the public ``RunStateRecord``, game knowledge (the act's elite set) and what the harness
recorded from public choices (bottled cards, relic counters). Its fights use their own research seeds, never
the run's hidden RNG or the elite the run will actually meet.

Pinned rules: ``READY`` is no deaths and mean HP loss <= 0.40 x current HP over 6 fights (3 elites x 2);
``READY_BURNING`` is no deaths and mean HP loss <= 0.30 x current HP over 12 fights (3 elites x 4 burning
types, 1 each). ``HP_LOSS`` of a fight is ``hp_start - hp_end``; a death or a capped fight counts as
``hp_start`` and is not clamped when healing makes it negative. A capped fight (turn or fight cap) counts
as a death and is also counted in ``ProbeResult.capped``. Faults raise; nothing is retried.

The Gym, numpy and torch are imported lazily by the native fight runner only.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from time import process_time

from spire_learn.neural.entry_resources import CATALOG_SCHEMA_ID, EntryResources, load_entry_resources
from spire_learn.neural.run_record import RunStateRecord
from spire_learn.neural.scenario_support import content_sha256

READY_HP_SHARE = 0.40
READY_BURNING_HP_SHARE = 0.30
HP_BUCKET = 5
BURNING_TYPES = ("strength", "max_hp", "metallicize", "regeneration")
# The full-run harness caps (scripts/neural/full_run_entry.TURN_CAP and FIGHT_CAP; a native test checks equality).
TURN_CAP = 500
FIGHT_CAP = 1024
PROFILE_ID = "standard-combat-v1"
# The partition probe fights are drawn from. Fixed on purpose: the probe is part of the player, so a player
# evaluated on the final panel still plans with selection-partition practice fights (recorded in the stage-1
# provenance), never with the panel's own partition.
PROBE_PARTITION = "selection"
# The keys a standard-combat-v1 catalog entry admits for a fresh start (hidden state is never an input).
ENTRY_KEYS = frozenset({"id", "character", "ascension", "encounter", "burning", "hp", "max_hp", "gold", "deck",
                        "relics", "relic_counters", "potions", "bottled_cards"})


@dataclass(frozen=True)
class ProbeResult:
    fights: int
    deaths: int  # includes capped fights
    mean_hp_loss: float
    cpu_seconds: float
    capped: int = 0
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class FightResult:
    """One probe fight. ``outcome`` is ``victory``, ``escaped``, ``death`` or ``capped``."""

    outcome: str
    hp_start: int
    hp_after: int | None  # settled HP after combat-end hooks; None for a death or a capped fight

    @property
    def dead(self) -> bool:
        return self.outcome in ("death", "capped")

    @property
    def hp_loss(self) -> int:
        if self.dead:
            return self.hp_start
        if self.hp_after is None:
            raise ValueError("a finished probe fight must report its settled HP")
        return self.hp_start - self.hp_after


def derive_seed(*parts) -> int:
    """The labeller's ``derive_seed`` (``scripts/neural/distill_label_entry.derive_seed``): a uint64 of the parts' hash."""
    return int(content_sha256(list(parts))[:16], 16)


def load_act_elites(path) -> tuple[dict[int, tuple[str, ...]], tuple[str, ...]]:
    """``({act: elites}, burning_types)`` from ``configs/neural/run-decisions/act-elites.json``."""
    from pathlib import Path

    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != "spire-learn-act-elites-v1":
        raise ValueError("unexpected act-elites schema")
    acts = {int(key): tuple(value) for key, value in document.items() if key.isdigit()}
    return acts, tuple(document["burning_types"])


def _card_row(card) -> dict:
    if isinstance(card, Mapping):
        return {"card": str(card["card"]), "upgrades": int(card.get("upgrades", 0)), "misc": int(card.get("misc", 0))}
    name, upgrades, misc = card
    return {"card": str(name), "upgrades": int(upgrades), "misc": int(misc)}


def admitted_counters(record: RunStateRecord, counters: Mapping,
                      resources: EntryResources) -> tuple[dict[str, int], tuple[str, ...]]:
    """(the counters a catalog entry keeps, their ``counter_defaulted:<relic>`` tags) for the record's relics.

    A counter is kept only for a held relic the descriptor admits counters for, and only when its value is
    admitted; an admitted relic whose counter is present but not admitted is left to the Gym default and tagged.
    A required counter that is missing or not admitted raises ``ValueError``.
    """
    kept, tags = {}, []
    for relic in record.relics:
        rule = resources.counters.get(relic)
        if rule is None:
            continue
        if relic in counters and rule.admits(int(counters[relic])):
            kept[relic] = int(counters[relic])
        elif rule.rule == "required":
            raise ValueError(f"relic {relic!r} requires a counter in its admitted range; the record has "
                             f"{counters.get(relic)!r}")
        elif relic in counters:
            tags.append(f"counter_defaulted:{relic}")
    return dict(sorted(kept.items())), tuple(tags)


def catalog_entry(record: RunStateRecord, encounter: str, burning: str | None,
                  relic_counters: Mapping | None = None, bottled_cards: Mapping | None = None, *,
                  resources: EntryResources | None = None) -> tuple[dict, tuple[str, ...]]:
    """A ``spire-gym-standard-combat-catalog-v1`` entry from public state, and its tags (Rulings 12-13).

    Bottles: the Run does not publish a bottle's card, so ``bottled_cards`` maps a bottle relic to the card
    the player chose for it. A bottle with no recorded card, or whose card is no longer in the deck, stays in
    ``relics`` with ``bottled_cards[relic] = None`` (the Gym's form for a bottle linked to no card) and the
    result is tagged ``bottle_card_unknown:<relic>``. Counters are kept only for held relics the descriptor
    admits counters for and only when the value is admitted (otherwise the Gym default, tagged
    ``counter_defaulted:<relic>``); a required counter that is missing or not admitted raises.
    ``relic_counters`` defaults to the record's own.
    """
    resources = load_entry_resources() if resources is None else resources
    counters = dict(record.relic_counters) if relic_counters is None else dict(relic_counters)
    bottled = {} if bottled_cards is None else dict(bottled_cards)
    deck = [{"card": card, "upgrades": upgrades, "misc": misc} for card, upgrades, misc in record.deck]
    tags: list[str] = []
    bottles: dict[str, dict | None] = {}
    relics = list(record.relics)
    for relic in relics:
        if relic in resources.companions:
            row = _card_row(bottled[relic]) if bottled.get(relic) is not None else None
            if row is None or row not in deck:
                bottles[relic] = None  # explicit null: the Gym admits a bottle linked to no card
                tags.append(f"bottle_card_unknown:{relic}")
            else:
                bottles[relic] = row
    kept, counter_tags = admitted_counters(record, counters, resources)
    tags.extend(counter_tags)
    entry = {
        "id": f"probe-{encounter}-{burning or 'none'}", "character": record.character,
        "ascension": record.ascension, "encounter": encounter, "hp": record.hp, "max_hp": record.max_hp,
        "gold": record.gold, "deck": deck, "relics": list(record.relics), "relic_counters": kept,
        "potions": list(record.potions),
    }
    if burning is not None:
        entry["burning"] = burning
    if bottles:
        entry["bottled_cards"] = bottles
    return entry, tuple(tags)


def play_probe_fight(env, entry_id: str, seed: int, player, *, hp_start: int, view, to_frame, turn_of,
                     turn_cap: int = TURN_CAP, fight_cap: int = FIGHT_CAP) -> FightResult:
    """One fight on a standalone combat env. ``view`` gives ``legal``/``player_hp_now``; ``turn_of`` the public turn.

    The fight is capped at ``turn_cap`` actions in one public turn or ``fight_cap`` actions; a capped fight is
    returned as ``capped`` (the caller counts it as a death). A terminal other than victory, death or escaped
    raises, as does a truncation.
    """
    # ``hp_start`` is the entry's HP, taken before start-of-combat hooks (Blood Vial) can change it.
    observation, info = env.reset(seed=seed, options={"entry_id": entry_id})
    steps = turn_actions = 0
    turn = None
    while info.get("phase") != "terminal":
        if steps == fight_cap:
            return FightResult("capped", hp_start, None)
        legal = view.legal(observation)
        if not legal:
            raise RuntimeError(f"probe fight {entry_id} has no legal action at step {steps}")
        now = turn_of(observation)
        turn_actions = turn_actions + 1 if now == turn else 0
        turn = now
        if turn_actions == turn_cap:
            return FightResult("capped", hp_start, None)
        action = player.act(to_frame(observation), legal)
        if action not in legal:
            raise RuntimeError(f"probe player chose illegal action {action}")
        observation, _, done, truncated, info = env.step(action)
        steps += 1
        if truncated:
            raise RuntimeError("a probe fight reported truncation")
        if done:
            break
    outcome = info.get("terminal_reason")
    if outcome == "death":
        return FightResult("death", hp_start, None)
    if outcome not in ("victory", "escaped"):
        raise RuntimeError(f"probe fight ended with an unknown terminal reason {outcome!r}")
    hp_after = info.get("hp_after_cleanup")
    if hp_after is None:
        hp_after = view.cleanup_hp(observation)
    return FightResult(outcome, hp_start, int(hp_after))


def native_fight_runner(plans: Sequence[tuple[dict, int]], player) -> list[FightResult]:
    """Play ``(entry, seed)`` fights on one CPU standalone compact env (Gym, numpy; runtime container only)."""
    from spire_lab import _native
    from spire_lab.gymnasium import StandardCombatEnv
    from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET
    from spire_learn.neural.schema import parse_combat_descriptor
    from spire_learn.neural.search_view import View
    from spire_learn.neural.snapshot import snapshot_common

    entries = list({entry["id"]: entry for entry, _ in plans}.values())
    catalog = {"catalog_schema_id": CATALOG_SCHEMA_ID, "profile_id": PROFILE_ID, "entries": entries}
    env = StandardCombatEnv(catalog, partition=PROBE_PARTITION, observation="compact",
                            capacity_preset=STANDARD_COMPACT_PRESET)
    try:
        descriptor = env.observation_spec()
        schema = parse_combat_descriptor(descriptor, revision=dict(_native.build_info()).get("revision"))
        view = View(descriptor)
        turn_column = [tensor for tensor in descriptor["tensors"] if tensor["key"] == "player"][0]
        turn_column = [column["field"] for column in turn_column["columns"]].index("turn")

        def turn_of(observation) -> int:
            if observation["player_known"][turn_column] != 1:
                raise RuntimeError("a probe fight needs a known public player turn")
            return int(observation["player"][turn_column])

        return [play_probe_fight(env, entry["id"], seed, player, hp_start=entry["hp"], view=view,
                                 to_frame=lambda observation: snapshot_common(observation, schema),
                                 turn_of=turn_of) for entry, seed in plans]
    finally:
        env.close()


class EliteProbe:
    """Readiness against an act's elites; one instance per run (its cache lives as long as it does)."""

    def __init__(self, player_factory: Callable[[], object], act_elites: Mapping, *, fights_per_elite: int,
                 research_seed: int, burning_types: Sequence[str] = BURNING_TYPES,
                 fight_runner: Callable | None = None, resources: EntryResources | None = None):
        if fights_per_elite < 1:
            raise ValueError("fights_per_elite must be at least 1")
        self._player_factory = player_factory
        self._act_elites = {int(act): tuple(elites) for act, elites in act_elites.items() if str(act).isdigit()}
        self._fights_per_elite = fights_per_elite
        self._research_seed = research_seed
        self._burning_types = tuple(burning_types)
        self._runner = native_fight_runner if fight_runner is None else fight_runner
        self._resources = resources
        self._cache: dict = {}

    def ready(self, record: RunStateRecord, *, burning: bool, relic_counters: Mapping | None = None,
              bottled_cards: Mapping | None = None, decision_seed: int) -> tuple[bool, ProbeResult]:
        counters = dict(record.relic_counters) if relic_counters is None else dict(relic_counters)
        bottled = {} if bottled_cards is None else dict(bottled_cards)
        if record.act not in self._act_elites:
            raise ValueError(f"act {record.act} has no elite set to probe")
        if record.hp < 1:
            raise ValueError("the probe needs a living player")
        # Keyed on the counters the catalog entry actually uses (Minor 3): an unheld relic's counter, one with
        # no counter rule or a value the entry would default changes nothing the probe fights see. A hit keeps the
        # tags of the probe that filled it (a defaulted counter's ``counter_defaulted`` tag may be absent).
        if self._resources is None:
            self._resources = load_entry_resources()  # once per probe (per run), not per call
        kept, _ = admitted_counters(record, counters, self._resources)
        key = (record.deck, record.relics, record.potions, tuple(kept.items()),
               json.dumps(bottled, sort_keys=True, default=list), record.hp // HP_BUCKET, record.act, burning)
        result = self._cache.get(key)
        if result is None:
            result = self._cache[key] = self._probe(record, burning, counters, bottled, decision_seed)
        share = READY_BURNING_HP_SHARE if burning else READY_HP_SHARE
        return result.deaths == 0 and result.mean_hp_loss <= share * record.hp, result

    def _probe(self, record, burning, counters, bottled, decision_seed) -> ProbeResult:
        start = process_time()
        resources = self._resources
        plans, tags = [], ()
        for encounter in self._act_elites[record.act]:
            variants = ([(kind, 1) for kind in self._burning_types] if burning
                        else [(None, self._fights_per_elite)])
            for kind, count in variants:
                entry, entry_tags = catalog_entry(record, encounter, kind, counters, bottled, resources=resources)
                tags = tuple(dict.fromkeys((*tags, *entry_tags)))
                for k in range(count):
                    plans.append((entry, derive_seed(self._research_seed, decision_seed, encounter, kind or "-", k)))
        results = self._runner(plans, self._player_factory())
        if len(results) != len(plans):
            raise RuntimeError("the probe fight runner returned the wrong number of results")
        return ProbeResult(fights=len(results), deaths=sum(r.dead for r in results),
                           mean_hp_loss=sum(r.hp_loss for r in results) / len(results),
                           cpu_seconds=process_time() - start, capped=sum(r.outcome == "capped" for r in results),
                           tags=tags)
