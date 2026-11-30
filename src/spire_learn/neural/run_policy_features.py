"""Feature vocabulary, encoding and batching for the run-decision policy (stdlib only).

IDs: 0 is unknown and 1 is padding; known names start at 2. The name vocabulary (cards, relics, potions
and option idents share one table; the option kind tells them apart) is built from train rows only.
Decision kinds and types come from the fixed ``OPTION_KINDS`` and ``ALL_TYPES``. Encoding reads the
public run-state record and option list only. SHARED_COUNTERS identifies counters with matching
log and Gym conventions. Bosses use a separate vocabulary from train rows, with a reserved
boss_unknown entry that also represents a hidden live boss.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
from pathlib import Path
from typing import Any

from spire_learn.neural.expert_decisions import DecisionRow
from spire_learn.neural.run_record import (
    BOSS_HIDDEN, BOSS_UNKNOWN, OPTION_KINDS, STAGE2_TYPES, V3_OPTION_KINDS, V3_TYPES, Option, RunStateRecord,
)

UNKNOWN_ID = 0
PAD_ID = 1
FIRST_ID = 2
FLOOR_SCALE = 57
ACTS = 4
EXTRA_WIDTH = 3          # the log's widest extra tuple has 2 entries
V3_EXTRA_FEATURES = 6
STAGE2_EXTRA_WIDTH = 16
EXTRA_FEATURES = V3_EXTRA_FEATURES + STAGE2_EXTRA_WIDTH
ALL_TYPES = V3_TYPES + STAGE2_TYPES
UPGRADE_BUCKETS = 6
DECK_SCALE = 40
RELIC_SCALE = 30
POTION_SCALE = 5
V3_POLICY_VOCAB_SCHEMA = "spire-learn-run-policy-vocab-v2"
VOCAB_SCHEMA = "spire-learn-run-policy-vocab-v3"
SPLITS = ("train", "selection", "final")
# See configs/neural/run-decisions/counter-conventions.json.
_COUNTER_SCALES = {"neows_lament": 3, "omamori": 2, "girya": 3}
SHARED_COUNTERS = tuple(_COUNTER_SCALES)
SCALAR_WIDTH = ACTS + 4 + 3 + 2 * len(SHARED_COUNTERS) + 3  # act, resources, keys, counters, counts


class FeatureVocab:
    schema = VOCAB_SCHEMA
    kinds = OPTION_KINDS
    types = ALL_TYPES
    extra_features = EXTRA_FEATURES

    def __init__(self, names: Sequence[str], bosses: Sequence[str] = (BOSS_UNKNOWN,), *,
                 kinds: Sequence[str] | None = None, types: Sequence[str] | None = None):
        self.names = tuple(names)
        self.bosses = tuple(bosses)
        self.kinds = tuple(self.kinds if kinds is None else kinds)
        self.types = tuple(self.types if types is None else types)
        for entries in (self.names, self.bosses, self.kinds, self.types):
            if any(not isinstance(entry, str) for entry in entries) or len(set(entries)) != len(entries):
                raise ValueError("vocabulary tables must contain unique strings")
        for entries, prefix in ((self.kinds, V3_OPTION_KINDS), (self.types, V3_TYPES)):
            if entries[:len(prefix)] != prefix:
                raise ValueError("vocabulary kinds and types must preserve the v3 prefix")
            if self.schema == V3_POLICY_VOCAB_SCHEMA and entries != prefix:
                raise ValueError("vocabulary does not match the frozen v3 kinds or types")
        self._boss_ids = {boss: FIRST_ID + index for index, boss in enumerate(self.bosses)}
        self._name_ids = {name: FIRST_ID + index for index, name in enumerate(self.names)}
        self._kind_ids = {kind: FIRST_ID + index for index, kind in enumerate(self.kinds)}
        self._type_ids = {kind: FIRST_ID + index for index, kind in enumerate(self.types)}

    @classmethod
    def build(cls, rows: Iterable[DecisionRow]) -> "FeatureVocab":
        """Names seen in train rows only (sorted, so row order never changes an id)."""
        names: set[str] = set()
        bosses = {BOSS_UNKNOWN}
        for row in rows:
            if row.split != "train":
                continue
            bosses.add(BOSS_UNKNOWN if row.state.boss == BOSS_HIDDEN else row.state.boss)
            names.update(card for card, _, _ in row.state.deck)
            names.update(row.state.relics)
            names.update(potion for potion in row.state.potions if potion is not None)
            names.update(option.ident for option in row.options)
        return cls(sorted(names), sorted(bosses))

    @property
    def sizes(self) -> dict[str, int]:
        return {"names": FIRST_ID + len(self._name_ids), "kinds": FIRST_ID + len(self._kind_ids),
                "types": FIRST_ID + len(self._type_ids), "bosses": FIRST_ID + len(self._boss_ids)}

    def name_id(self, name: str) -> int:
        return self._name_ids.get(name, UNKNOWN_ID)

    def boss_id(self, boss: str) -> int:
        return self._boss_ids.get(BOSS_UNKNOWN if boss == BOSS_HIDDEN else boss, UNKNOWN_ID)

    def kind_id(self, kind: str) -> int:
        return self._kind_ids.get(kind, UNKNOWN_ID)

    def type_id(self, decision_type: str) -> int:
        return self._type_ids.get(decision_type, UNKNOWN_ID)

    def to_json(self) -> dict:
        return {"schema": self.schema, "names": list(self.names), "kinds": list(self.kinds),
                "types": list(self.types), "bosses": list(self.bosses)}

    @classmethod
    def from_json(cls, data: dict) -> "FeatureVocab":
        schema = data.get("schema")
        if schema == V3_POLICY_VOCAB_SCHEMA:
            vocab_class = V3FeatureVocab
        elif schema == VOCAB_SCHEMA:
            vocab_class = FeatureVocab
        else:
            raise ValueError("unrecognized run-policy vocabulary schema")
        kinds, types = data.get("kinds", ()), data.get("types", ())
        if not isinstance(kinds, list) or not isinstance(types, list):
            raise ValueError("vocabulary JSON requires kind and type lists")
        return vocab_class(data["names"], data["bosses"], kinds=kinds, types=types)


class V3FeatureVocab(FeatureVocab):
    """Vocabulary and feature shape for the existing Stage 1 model."""

    schema = V3_POLICY_VOCAB_SCHEMA
    kinds = V3_OPTION_KINDS
    types = V3_TYPES
    extra_features = V3_EXTRA_FEATURES


def extend_vocab(v3: FeatureVocab, names: Iterable[str], kinds: Iterable[str],
                 types: Iterable[str]) -> FeatureVocab:
    """Append new vocabulary entries, keeping all source IDs and the boss table."""
    if not isinstance(v3, V3FeatureVocab):
        raise ValueError("vocabulary extension requires a v3 policy vocabulary")
    return FeatureVocab(
        tuple(dict.fromkeys((*v3.names, *names))), v3.bosses,
        kinds=tuple(dict.fromkeys((*v3.kinds, *kinds))),
        types=tuple(dict.fromkeys((*v3.types, *types))),
    )


def _scalars(state: RunStateRecord) -> list[float]:
    act = [1.0 if state.act == index + 1 else 0.0 for index in range(ACTS)]
    counters = dict(state.relic_counters)
    counter_features = []
    for relic, scale in _COUNTER_SCALES.items():
        counter_features.extend((counters.get(relic, 0) / scale, float(relic in counters)))
    return [*act, state.floor / FLOOR_SCALE, state.hp / max(state.max_hp, 1), state.max_hp / 100,
            state.gold / 500, *(1.0 if key else 0.0 for key in state.keys), *counter_features,
            len(state.deck) / DECK_SCALE, len(state.relics) / RELIC_SCALE,
            sum(potion is not None for potion in state.potions) / POTION_SCALE]


def _extra(option: Option) -> list[float]:
    values = list(option.extra[:EXTRA_WIDTH])
    return [*(value / 4 for value in values), *([0.0] * (EXTRA_WIDTH - len(values))),
            *([1.0] * len(values)), *([0.0] * (EXTRA_WIDTH - len(values)))]


def _option_extra(option: Option, width: int) -> list[float]:
    stage2_width = width - V3_EXTRA_FEATURES
    stage2 = list(option.extra2[:stage2_width])
    return [*_extra(option), *stage2, *([0.0] * (stage2_width - len(stage2)))]


def encode(vocab: FeatureVocab, state: RunStateRecord, options: Sequence[Option], decision_type: str) -> dict:
    """One decision as lists of ints and floats; unknown names, kinds and types map to ``UNKNOWN_ID``."""
    return {
        "deck_ids": [vocab.name_id(card) for card, _, _ in state.deck],
        "deck_up": [min(max(upgrades, 0), UPGRADE_BUCKETS - 1) for _, upgrades, _ in state.deck],
        "relic_ids": [vocab.name_id(relic) for relic in state.relics],
        "potion_ids": [vocab.name_id(potion) for potion in state.potions if potion is not None],
        "scalars": _scalars(state),
        "boss_id": vocab.boss_id(state.boss),
        "type_id": vocab.type_id(decision_type),
        "option_kinds": [vocab.kind_id(option.kind) for option in options],
        "option_ids": [vocab.name_id(option.ident) for option in options],
        "option_up": [min(max(option.upgrades, 0), UPGRADE_BUCKETS - 1) for option in options],
        "option_extra": [_option_extra(option, vocab.extra_features) for option in options],
    }


def encode_row(vocab: FeatureVocab, row: DecisionRow) -> dict:
    encoded = encode(vocab, row.state, row.options, row.type)
    encoded.update(chosen=row.chosen, floors=min(row.run_floor_reached / FLOOR_SCALE, 1.0),
                   win=1.0 if row.run_victory else 0.0)
    return encoded


def _pad(sequences: list[list], width: int, fill: Any) -> list[list]:
    return [sequence + [fill] * (width - len(sequence)) for sequence in sequences]


def _masks(sequences: list[list], width: int) -> list[list[float]]:
    return [[1.0] * len(sequence) + [0.0] * (width - len(sequence)) for sequence in sequences]


def collate(encodings: Sequence[dict], *, extra_features: int = EXTRA_FEATURES) -> dict:
    """Pad to the batch maximum (at least one slot); padded options are masked with 0.0."""
    if not encodings:
        raise ValueError("cannot collate an empty batch")
    batch: dict[str, Any] = {}
    for name, mask_name, fill in (("deck_ids", "deck_mask", PAD_ID), ("relic_ids", "relic_mask", PAD_ID),
                                  ("potion_ids", "potion_mask", PAD_ID)):
        sequences = [list(e[name]) for e in encodings]
        width = max(1, *(len(s) for s in sequences))
        batch[name] = _pad(sequences, width, fill)
        batch[mask_name] = _masks(sequences, width)
    ups = [list(e["deck_up"]) for e in encodings]
    batch["deck_up"] = _pad(ups, len(batch["deck_ids"][0]), 0)
    options = max(1, *(len(e["option_ids"]) for e in encodings))
    for name, fill in (("option_kinds", PAD_ID), ("option_ids", PAD_ID), ("option_up", 0)):
        batch[name] = _pad([list(e[name]) for e in encodings], options, fill)
    batch["option_extra"] = _pad([list(e["option_extra"]) for e in encodings], options, [0.0] * extra_features)
    batch["option_mask"] = _masks([list(e["option_ids"]) for e in encodings], options)
    batch["scalars"] = [list(e["scalars"]) for e in encodings]
    batch["boss_ids"] = [e["boss_id"] for e in encodings]
    batch["type_ids"] = [e["type_id"] for e in encodings]
    for target in ("chosen", "floors", "win"):
        if all(target in e for e in encodings):
            batch[target] = [e[target] for e in encodings]
    return batch


def collate_v3(encodings: Sequence[dict]) -> dict:
    return collate(encodings, extra_features=V3_EXTRA_FEATURES)


def read_rows(path: Path) -> list[DecisionRow]:
    """Strong rows of the train and selection splits. Final-split rows are dropped before they are parsed."""
    rows: list[DecisionRow] = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            data = json.loads(line)
            split = data.get("split")
            if split not in SPLITS:
                raise ValueError(f"line {number}: unknown split {split!r}")
            if split == "final" or data.get("type") not in V3_TYPES:
                continue
            rows.append(DecisionRow.from_json(data))
    return rows
