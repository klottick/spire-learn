"""``path-rules-v1``: hand-written whole-path scoring for map choices, plus the Act 3 key rules.

The rules encode the user's pathing heuristics (design spec, ``path-rules-v1``). They read only the public
map (kind, burning, visited, revealed; ``resolved_room`` only for visited nodes) and the public run record.
Elite readiness comes from an injected ``readiness(burning) -> (ready, ProbeResult)`` callable (the elite
probe); this module never runs a fight. ``ProbeResult.mean_hp_loss`` is an absolute HP count (the mean of
``hp_start - hp_end`` over the probe fights), so it feeds the HP walk directly.

Keys: ``choose_map(..., keys=)`` says whether the player takes keys. With keys off there is no Emerald combo for
a burning elite and no Act 3 fire/chest constraint, and a fire is usable only when it is worth something. With
keys on and the Ruby key missing, any fire is usable for the elite/fire combo (Ruling P1: Recall), even when
Coffee Dripper and Fusion Hammer make its value 0.

Unknown map kinds and too many paths are faults (``PathRulesError``), never silent zeros.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from spire_learn.neural.elite_probe import ProbeResult
from spire_learn.neural.noncombat_heuristic import Choice
from spire_learn.neural.run_record import Option, RunStateRecord

SCHEMA = "spire-learn-path-rules-v1"
# sha256 of configs/neural/run-decisions/path-rules-v1.json (re-pinned by the controller after review).
PATH_RULES_SHA256 = "f6a3ca3650cd0aa59ea271c070d87986741f712337d76b2e3c4f39637015f18a"
RULE = "map:path-rules-v1"
RULE_KEY_DROPPED = "map:key-constraint-dropped"
ROOM_KINDS = frozenset({"monster", "elite", "shop", "rest", "question", "treasure", "event", "boss"})
Readiness = Callable[[bool], "tuple[bool, ProbeResult]"]


class PathRulesError(RuntimeError):
    """A fault: a refused config, an unknown map kind, an oversized map or an unusable move list."""


def enumerate_paths(nodes: list[dict], edges: list[tuple[int, int]], start_rows: list[int], boss_row: int,
                    *, max_paths: int) -> list[list[int]]:
    """Every path from each start row along ``edges`` to the top row; the boss node ends a path and is excluded."""
    known = {node["row"] for node in nodes}
    successors: dict[int, list[int]] = defaultdict(list)
    for source, target in edges:
        successors[source].append(target)
    paths: list[list[int]] = []

    def walk(path: list[int]) -> None:
        row = path[-1]
        ahead = sorted(successors.get(row, ()))
        if row == boss_row or not ahead:
            paths.append(list(path))
            if len(paths) > max_paths:
                raise PathRulesError(f"more than {max_paths} paths on the visible map")
            return
        for target in ahead:
            if target == boss_row:
                paths.append(list(path))
                if len(paths) > max_paths:
                    raise PathRulesError(f"more than {max_paths} paths on the visible map")
                continue
            walk(path + [target])

    for start in start_rows:
        if start not in known:
            raise PathRulesError(f"move target row {start} is not a map node")
        walk([start])
    return paths


@dataclass(frozen=True)
class PathScore:
    score: float
    hp_ok: bool
    has_fire: bool
    has_treasure: bool


class PathRules:
    def __init__(self, config: dict):
        self.config = config
        self.values = config["value"]

    @classmethod
    def load(cls, path, *, smoke: bool = False) -> "PathRules":
        raw = Path(path).read_bytes()
        if not smoke and hashlib.sha256(raw).hexdigest() != PATH_RULES_SHA256:
            raise PathRulesError("path-rules config sha256 does not match the pinned PATH_RULES_SHA256")
        config = json.loads(raw)
        if config.get("schema") != SCHEMA:
            raise PathRulesError(f"path-rules config schema is not {SCHEMA}")
        return cls(config)

    # --- keys ---------------------------------------------------------------------------------

    def key_override(self, record: RunStateRecord, decision_type: str, options: Sequence[Option]) -> int | None:
        """Index into ``options`` of Recall (campfire) or Sapphire (chest) in Act 3 or later, else None."""
        if record.act < self.config["keys"]["ruby_sapphire_act"]:
            return None
        if decision_type == "campfire" and not record.keys[0]:
            wanted = "ruby"
        elif decision_type == "sapphire" and not record.keys[1]:
            wanted = "sapphire"
        else:
            return None
        for index, option in enumerate(options):
            if option.kind == "key" and option.ident == wanted:
                return index
        return None

    # --- map choice ---------------------------------------------------------------------------

    def choose_map(self, record: RunStateRecord, nodes: list[dict], edges: list[tuple[int, int]],
                   moves: list[tuple[int, int]], readiness: Readiness, *, keys: bool) -> Choice:
        if not moves:
            raise PathRulesError("no legal map moves")
        if len(moves) == 1 or record.act >= 4:
            return Choice(min(action for action, _ in moves), RULE)
        by_row = {node["row"]: node for node in nodes}
        boss_row = next((node["row"] for node in nodes if node["kind"] == "boss"), -1)
        paths = enumerate_paths(nodes, edges, [row for _, row in moves], boss_row,
                                max_paths=self.config["max_paths"])
        probe = _Probe(readiness)
        context = self._context(record, nodes)
        scored = [(path, self.score_path(record, [self._room(by_row, row) for row in path], probe, context,
                                         keys=keys))
                  for path in paths]
        feasible = [item for item in scored if item[1].hp_ok] or scored
        eligible, dropped = self._key_eligible(record, feasible, keys=keys)
        best: dict[int, float] = {}
        for path, result in eligible:
            best[path[0]] = max(best.get(path[0], float("-inf")), round(result.score, 9))
        action, _ = max(((a, best[row]) for a, row in moves if row in best), key=lambda m: (m[1], -m[0]))
        return Choice(action, RULE_KEY_DROPPED if dropped else RULE)

    def _room(self, by_row: dict[int, dict], row: int) -> tuple[str, bool]:
        kind = by_row[row]["kind"]
        if kind not in ROOM_KINDS:
            raise PathRulesError(f"unknown map kind {kind!r} at row {row}")
        return ("event" if kind == "question" else kind), bool(by_row[row]["burning"])

    def _key_eligible(self, record: RunStateRecord, scored: list, *, keys: bool) -> tuple[list, bool]:
        if not keys or record.act < self.config["keys"]["ruby_sapphire_act"]:
            return scored, False
        need_fire, need_chest = not record.keys[0], not record.keys[1]
        if not (need_fire or need_chest):
            return scored, False
        ok = [item for item in scored
              if (item[1].has_fire or not need_fire) and (item[1].has_treasure or not need_chest)]
        return (ok, False) if ok else (scored, True)

    def _context(self, record: RunStateRecord, nodes: list[dict]) -> dict:
        history = [node.get("resolved_room") for node in nodes if node.get("visited") == 1]
        return {"visited_monsters": history.count("monster"), "visited_fire": "rest" in history}

    # --- scoring ------------------------------------------------------------------------------

    def fire_value(self, record: RunStateRecord) -> float:
        value = 0.0
        if "coffee_dripper" not in record.relics:
            value += self.values["fire_rest"]
        if "fusion_hammer" not in record.relics:
            value += self.values["fire_smith"]
        return value

    def score_path(self, record: RunStateRecord, rooms: list[tuple[str, bool]], probe: "_Probe",
                   context: dict, *, keys: bool) -> PathScore:
        fire = self.fire_value(record)
        score = sum(self._room_value(record, kind, fire) for kind, _ in rooms)
        fire_usable = fire > 0 or (keys and not record.keys[0])  # Ruling P1: any fire serves Recall
        score += self._elite_terms(record, rooms, probe, fire_usable, keys=keys)
        score += self._hard_pool_terms(record, rooms, context)
        return PathScore(score, self._hp_ok(record, rooms, probe),
                         any(kind == "rest" for kind, _ in rooms), any(kind == "treasure" for kind, _ in rooms))

    def _room_value(self, record: RunStateRecord, kind: str, fire: float) -> float:
        if kind == "event":
            full = bool(record.potions) and all(slot is not None for slot in record.potions)
            return self.values["event_full_potions" if full else "event"]
        if kind == "rest":
            return fire
        return 0.0 if kind in ("elite", "boss") else self.values[kind]

    def _elite_terms(self, record: RunStateRecord, rooms: list, probe: "_Probe", fire_usable: bool, *,
                     keys: bool) -> float:
        total = 0.0
        last = len(rooms)
        elites = [i for i, (kind, _) in enumerate(rooms) if kind == "elite"]
        for n, i in enumerate(elites):
            burning = rooms[i][1]
            ready, _ = probe.get(burning)
            if not ready:
                total += self.values["elite_unready"]
            elif keys and burning and not record.keys[2]:
                doubled = record.act >= self.config["keys"]["emerald_prefer_act"]
                total += self.values["elite_combo"] * (2 if doubled else 1)
            else:
                end = elites[n + 1] if n + 1 < len(elites) else last
                if fire_usable and any(rooms[j][0] == "rest" for j in range(i + 1, end)):
                    total += self.values["elite_combo"]
        return total

    def _hard_pool_terms(self, record: RunStateRecord, rooms: list, context: dict) -> float:
        if record.act != 1 or context["visited_fire"]:
            return 0.0
        easy = self.config["easy_pool"]["1"]
        seen, penalty = context["visited_monsters"], 0.0
        for kind, _ in rooms:
            if kind == "rest":
                break
            if kind == "monster":
                if seen >= easy:
                    penalty -= self.config["act1_hard_pool_penalty"]
                seen += 1
        return penalty

    def _hp_ok(self, record: RunStateRecord, rooms: list, probe: "_Probe") -> bool:
        hp, cap = float(record.hp), float(record.max_hp)
        floor = self.config["hp_floor"] * cap
        hallway = self.config["hallway_hp_cost"].get(str(record.act), 0.0) * cap
        for kind, burning in rooms:
            if kind == "monster":
                hp -= hallway
            elif kind == "elite":
                hp -= probe.get(burning)[1].mean_hp_loss
            elif (kind == "rest" and hp < self.config["rest_below"] * cap
                  and "coffee_dripper" not in record.relics):
                hp = min(cap, hp + self.config["rest_heal"] * cap)
            if hp < floor:
                return False
        return True


class _Probe:
    """Calls ``readiness`` at most once per burning flag, and only when an elite on a path asks."""

    def __init__(self, readiness: Readiness):
        self._readiness, self._cache = readiness, {}

    def get(self, burning: bool):
        if burning not in self._cache:
            self._cache[burning] = self._readiness(burning)
        return self._cache[burning]
