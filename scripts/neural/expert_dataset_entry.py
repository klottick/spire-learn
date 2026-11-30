#!/usr/bin/env python3.12
"""Build the expert decision dataset from public run logs and report stage-0 acceptance (stdlib, host).

    expert_dataset_entry.py --raw DIR [--raw DIR ...] --aliases PATH --event-map PATH --output NEW_DIR

Writes ``<character>.jsonl`` (strong rows), ``<character>-weak.jsonl`` (weak rows) and ``coverage.json``
into ``--output``, which must not exist. Only A20 runs count, once per ``timestamp`` (a byte-identical copy
in another directory is kept once; two different files with one run id raise). Run files are untrusted JSON
parsed with ``json`` only; ``seed_played`` and every other seed or RNG field are never read.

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
    return {"head": git("rev-parse", "HEAD").strip(), "dirty": bool(git("status", "--porcelain").strip())}


def collect(dirs: Iterable[Path]) -> tuple[list[tuple[int, Path]], dict[str, str], int]:
    """([(run_id, path)] of A20 runs in id order, {path: sha256} of every file read, non-A20 run count)."""
    seen: dict[int, tuple[str, Path]] = {}
    skipped: set[int] = set()
    hashes: dict[str, str] = {}
    for directory in dirs:
        for path in sorted(Path(directory).glob("*.json")):
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            hashes[str(path)] = digest
            run = json.loads(data)
            run_id = rs.as_int(run["timestamp"])
            if run_id in seen and seen[run_id][0] != digest:
                raise ValueError(f"run {run_id} differs between {seen[run_id][1]} and {path}")
            if rs.as_int(run.get("ascension_level", 0)) != ASCENSION:
                skipped.add(run_id)
                continue
            seen.setdefault(run_id, (digest, path))
    return [(run_id, item[1]) for run_id, item in sorted(seen.items())], hashes, len(skipped)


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
    runs, hashes, skipped = collect(raw_dirs)
    cells: dict[str, dict[str, _Cell]] = {}
    output.mkdir(parents=True)
    handles = {}

    def write(name: str, row: ed.DecisionRow) -> None:
        if name not in handles:
            handles[name] = (output / name).open("w", encoding="utf-8")
        handles[name].write(json.dumps(row.to_json(), sort_keys=True, separators=(",", ":")) + "\n")

    try:
        for _run_id, path in runs:
            run = json.loads(path.read_bytes())
            strong, weak, drops = ed.decisions(run, names, events)
            character = rs._character(run)
            by_type = cells.setdefault(character, {})
            victory, reached = bool(run.get("victory")), rs.as_int(run["floor_reached"])
            for rows, suffix in ((strong, ""), (weak, "-weak")):
                for row in rows:
                    cell = by_type.setdefault(row.type, _Cell())
                    cell.rows += 1
                    for tag in row.tags:
                        (cell.fit if tag.startswith("fit:") else cell.tags)[tag] += 1
                    if row.type in STRONG_TYPES:
                        cell.kept.add(row.run_victory, row.run_floor_reached, row.state.act)
                    write(f"{character}{suffix}.jsonl", row)
            for drop in drops:
                cell = by_type.setdefault(drop.type, _Cell())
                cell.drops[drop.reason] += 1
                if drop.type in STRONG_TYPES and not is_matching_reason(drop.reason):
                    cell.dropped.add(victory, reached, rs._act(run, max(drop.floor, 1)))
    finally:
        for handle in handles.values():
            handle.close()
    shares = {(character, kind): cell.to_json(True)["matching_share"]
              for character, by_type in cells.items() for kind, cell in by_type.items() if kind in STRONG_TYPES}
    failures = share_failures(shares)
    coverage = {
        "schema": SCHEMA, "accept_share": ACCEPT_SHARE, "runs": len(runs), "skipped_non_a20": skipped,
        "matching_reasons": {"exact": list(MATCHING_REASONS), "prefixes": list(MATCHING_PREFIXES)},
        "failures": [list(cell) for cell in failures],
        "characters": {character: {kind: cell.to_json(kind in STRONG_TYPES) for kind, cell in sorted(by_type.items())}
                       for character, by_type in sorted(cells.items())},
        "inputs": dict(sorted(hashes.items())),
        "aliases_sha256": _sha(aliases), "event_map_sha256": _sha(event_map), "card_metadata_sha256": _sha(ed.CARD_METADATA),
        "code": _code_revision(),
    }
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for character, kind in failures:
        print(f"stage-0 acceptance: {character} {kind} matching share {shares[(character, kind)]:.4f} < {ACCEPT_SHARE}",
              file=sys.stderr)
    return EXIT_ACCEPTANCE if failures else 0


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
