#!/usr/bin/env python3.12
"""Build the expert decision dataset from public run logs and report stage-0 acceptance (stdlib, host).

    expert_dataset_entry.py --raw DIR [--raw DIR ...] --aliases PATH --event-map PATH --output NEW_DIR

Writes ``<character>.jsonl`` (strong rows), ``<character>-weak.jsonl`` (weak rows) and ``coverage.json``
into ``--output``, which must not exist. Only A20 runs count, once per ``timestamp`` (a byte-identical copy
in another directory is kept once; two different files with one run id raise). Run files are untrusted JSON
parsed with ``json`` only. ``seed_played`` is read offline for one purpose: the boss of an act the run never
reached is derived from it (``seed_bosses.verified_boss``, Ruling AB) only when the seed reproduces every
logged act 1-3 hallway and elite fight; otherwise the record keeps ``boss_unknown``. No other seed or RNG field
is read, and no seed is written to the rows or the coverage.

Acceptance (Ruling K). Per (character, strong type), ``matching_share = rows / (rows + matching drops)``,
where the matching drops are the reasons about names and options (``MATCHING_REASONS``). Exit status 3 when
any cell is below ``ACCEPT_SHARE``; the files are still written. ``rebuild_share = rows / (rows + all
drops)`` is reported, not gated: the exact-deck rebuild losses are inherent to the logs. ``bias`` compares,
per cell, the kept rows with the decisions dropped for rebuild reasons: the share from winning runs, the
mean run floor reached and the act counts of the decision floors.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Iterable, Sequence

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from spire_learn.neural import expert_decisions as ed  # noqa: E402
from spire_learn.neural import run_states as rs  # noqa: E402
from spire_learn.neural import seed_bosses  # noqa: E402
from spire_learn.neural.event_map import EventMap  # noqa: E402
from spire_learn.neural.run_record import STRONG_TYPES  # noqa: E402
from spire_learn.neural.standard_names import load_aliases  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "spire-learn-expert-dataset-coverage-v1"
ACCEPT_SHARE = 0.95
ASCENSION = 20
EXIT_ACCEPTANCE = 3
# Drops about names and options: reasons that match a logged name or choice to the Gym's options. Exact
# reasons, and prefixes for the ``<reason>:<name>`` forms.
MATCHING_REASONS = ("campfire_option_unavailable", "smith_target_unavailable", "card_reward_option_unavailable")
MATCHING_PREFIXES = ("event_unmapped:", "event_option_unavailable:", "unmapped_card:", "unmapped_relic:",
                     "unmapped_potion:", "unmapped_item:")
ACTS = ("1", "2", "3", "4")


def is_matching_reason(reason: str) -> bool:
    return reason in MATCHING_REASONS or reason.startswith(MATCHING_PREFIXES)


def matching_share(rows: int, matching_drops: int) -> float | None:
    return rows / (rows + matching_drops) if rows + matching_drops else None


def share_failures(shares: dict[tuple[str, str], float | None]) -> list[tuple[str, str]]:
    return sorted(cell for cell, share in shares.items() if share is not None and share < ACCEPT_SHARE)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _code_revision() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout
    try:
        return {"head": git("rev-parse", "HEAD").strip(), "dirty": bool(git("status", "--porcelain").strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"head": None, "dirty": None}


def _malformed(path: object, stage: str, error: BaseException) -> dict:
    return {"path": str(path), "stage": stage, "error": type(error).__name__, "message": str(error)[:200]}


def collect(dirs: Iterable[Path]) -> tuple[list[tuple[int, Path, dict]], dict[str, str], int, list[dict]]:
    """(A20 runs as (run_id, path, run) in id order, {path: sha256} of every readable file, non-A20 run count,
    malformed records).

    Each file is read once. Files are grouped by run_id before the A20 filter: byte-identical copies count
    once; differing bytes for one run_id make a ``dedup`` conflict (all copies recorded, the run excluded)
    whatever their ascension or order.
    """
    groups: dict[int, list[tuple[str, Path, dict]]] = {}
    hashes: dict[str, str] = {}
    malformed: list[dict] = []
    for directory in dirs:
        for path in sorted(Path(directory).glob("*.json")):
            try:
                data = path.read_bytes()
                hashes[str(path)] = hashlib.sha256(data).hexdigest()
                run = json.loads(data)
                if not isinstance(run, dict):
                    raise TypeError("run root is not an object")
                run_id = rs.as_int(run["timestamp"])
                rs.as_int(run["ascension_level"])
                rs.as_int(run["floor_reached"])
            except (OSError, ValueError, KeyError, TypeError) as error:  # ValueError covers bad JSON and UTF-8
                malformed.append(_malformed(path, "parse", error))
                continue
            groups.setdefault(run_id, []).append((hashes[str(path)], path, run))
    runs: list[tuple[int, Path, dict]] = []
    skipped = 0
    for run_id, copies in sorted(groups.items()):
        if len({digest for digest, _, _ in copies}) > 1:
            malformed += [_malformed(path, "dedup", ValueError(f"run {run_id} has differing copies"))
                          for _, path, _ in copies]
        elif rs.as_int(copies[0][2]["ascension_level"]) != ASCENSION:
            skipped += 1
        else:
            runs.append((run_id, copies[0][1], copies[0][2]))
    return runs, hashes, skipped, malformed


class _Group:
    """Outcome statistics of the runs behind a set of decisions."""

    def __init__(self) -> None:
        self.n = 0
        self.wins = 0
        self.floors = 0
        self.acts: Counter = Counter()

    def add(self, victory: bool, floor_reached: int, act: int) -> None:
        self.n += 1
        self.wins += bool(victory)
        self.floors += floor_reached
        self.acts[str(min(max(act, 1), 4))] += 1

    def to_json(self) -> dict:
        return {"n": self.n, "victory_share": self.wins / self.n if self.n else None,
                "mean_floor_reached": self.floors / self.n if self.n else None,
                "acts": {act: self.acts[act] for act in ACTS}}


class _Cell:
    def __init__(self) -> None:
        self.rows = 0
        self.drops: Counter = Counter()
        self.fit: Counter = Counter()
        self.tags: Counter = Counter()
        self.kept = _Group()
        self.dropped = _Group()

    def matching_drops(self) -> int:
        return sum(n for reason, n in self.drops.items() if is_matching_reason(reason))

    def to_json(self, strong: bool) -> dict:
        total = self.rows + sum(self.drops.values())
        out = {"rows": self.rows, "drops": dict(sorted(self.drops.items())),
               "fit": dict(sorted(self.fit.items())), "tags": dict(sorted(self.tags.items()))}
        if strong:
            out.update(matching_drops=self.matching_drops(), matching_share=matching_share(self.rows, self.matching_drops()),
                       rebuild_share=self.rows / total if total else None,
                       bias={"kept": self.kept.to_json(), "dropped": self.dropped.to_json()})
        return out


def build(raw_dirs: Sequence[Path], aliases: Path, event_map: Path, output: Path) -> int:
    output = Path(output)
    if output.exists():
        raise SystemExit(f"refusing to write into existing output {output}")
    names = load_aliases(aliases)
    events = EventMap.load(event_map)
    cells: dict[str, dict[str, _Cell]] = {}
    state: dict = {"runs": [], "hashes": {}, "skipped": 0, "malformed": []}
    output.mkdir(parents=True)
    handles = {}

    def write(name: str, row: ed.DecisionRow) -> None:
        if name not in handles:
            handles[name] = (output / name).open("w", encoding="utf-8")
        handles[name].write(json.dumps(row.to_json(), sort_keys=True, separators=(",", ":")) + "\n")

    def emit(aborted: str | None) -> list[str]:
        shares = {(character, kind): cell.to_json(True)["matching_share"]
                  for character, by_type in cells.items() for kind, cell in by_type.items() if kind in STRONG_TYPES}
        failures = share_failures(shares)
        undefined = [[character, kind] for character in sorted(cells) for kind in STRONG_TYPES
                     if kind not in cells[character] or cells[character][kind].rows == 0]
        coverage = {
            "schema": SCHEMA, "accept_share": ACCEPT_SHARE, "runs": len(state["runs"]),
            "skipped_non_a20": state["skipped"],
            "matching_reasons": {"exact": list(MATCHING_REASONS), "prefixes": list(MATCHING_PREFIXES)},
            "failures": [list(cell) for cell in failures], "undefined_cells": undefined,
            "malformed": state["malformed"],
            "characters": {character: {kind: cell.to_json(kind in STRONG_TYPES) for kind, cell in sorted(by_type.items())}
                           for character, by_type in sorted(cells.items())},
            "inputs": dict(sorted(state["hashes"].items())),
            "aliases_sha256": _sha(aliases), "event_map_sha256": _sha(event_map),
            "pickup_deltas_sha256": _sha(ed.PICKUP_DELTAS),
            "counter_conventions_sha256": _sha(REPO / "configs/neural/run-decisions/counter-conventions.json"),
            "encounter_map_sha256": _sha(ed.ENCOUNTER_MAP),
            "card_metadata_sha256": _sha(ed.CARD_METADATA), "code": _code_revision(),
            "boss_source": {"name": "seed_bosses.verified_boss", "derivation_validated": seed_bosses.DERIVATION_VALIDATED,
                            "min_verified_fights": seed_bosses.MIN_VERIFIED_FIGHTS},
        }
        if aborted is not None:
            coverage["aborted"] = aborted
        (output / "coverage.json").write_text(json.dumps(coverage, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for character, kind in failures:
            print(f"stage-0 acceptance: {character} {kind} matching share {shares[(character, kind)]:.4f} < {ACCEPT_SHARE}",
                  file=sys.stderr)
        for character, kind in undefined:
            print(f"stage-0 acceptance: {character} {kind} has no rows (undefined)", file=sys.stderr)
        if state["malformed"]:
            print(f"stage-0 acceptance: {len(state['malformed'])} malformed input(s)", file=sys.stderr)
        return failures or undefined or state["malformed"]

    try:
        try:
            runs, state["hashes"], state["skipped"], state["malformed"] = collect(raw_dirs)
            state["runs"] = runs
            for _run_id, path, run in runs:
                try:
                    strong, weak, drops = ed.decisions(run, names, events, boss_source=seed_bosses.verified_boss)
                    character = rs._character(run)
                    victory, reached = bool(run.get("victory")), rs.as_int(run["floor_reached"])
                    acts = [rs._act(run, max(drop.floor, 1)) for drop in drops]
                except (ValueError, KeyError, TypeError, IndexError) as error:
                    state["malformed"].append(_malformed(path, "decisions", error))
                    continue
                by_type = cells.setdefault(character, {})
                for rows, suffix in ((strong, ""), (weak, "-weak")):
                    for row in rows:
                        cell = by_type.setdefault(row.type, _Cell())
                        cell.rows += 1
                        for tag in row.tags:
                            (cell.fit if tag.startswith("fit:") else cell.tags)[tag] += 1
                        if row.type in STRONG_TYPES:
                            cell.kept.add(row.run_victory, row.run_floor_reached, row.state.act)
                        write(f"{character}{suffix}.jsonl", row)
                for drop, act in zip(drops, acts):
                    cell = by_type.setdefault(drop.type, _Cell())
                    cell.drops[drop.reason] += 1
                    if drop.type in STRONG_TYPES and not is_matching_reason(drop.reason):
                        cell.dropped.add(victory, reached, act)
        except BaseException as error:
            for handle in handles.values():
                handle.close()
            emit(f"{type(error).__name__}: {str(error)[:200]}")
            raise
    finally:
        for handle in handles.values():
            handle.close()
    return EXIT_ACCEPTANCE if emit(None) else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw", type=Path, action="append", required=True)
    parser.add_argument("--aliases", type=Path, required=True)
    parser.add_argument("--event-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    return build(args.raw, args.aliases, args.event_map, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
