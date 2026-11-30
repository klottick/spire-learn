#!/usr/bin/env python3.12
"""Validate the seed-derived act bosses against every logged boss (stdlib, host, offline).

    seed_boss_validate_entry.py --raw DIR [--raw DIR ...] [--encounter-map PATH] --output NEW_FILE

Reads the A20 runs the expert dataset reads (``expert_dataset_entry.collect``: one copy per run id). Daily,
chosen-seed, trial and endless runs are excluded and counted. For every remaining run and act 1-3 whose boss
the log names (``expert_decisions.act_boss``), compares it with ``seed_bosses.derived_bosses`` of the run's
``seed_played``. Writes aggregates only (no seeds, run ids or file names).

``passed`` (``BOSS_MATCH_BAR`` = 1.0) holds when all four characters have compared acts, no derived boss
differs and every logged act was compared (no unparseable seed). Exit status 3 when it does not pass; the
report is still written.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Iterable, Mapping, Sequence

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from scripts.neural import expert_dataset_entry as dataset  # noqa: E402
from spire_learn.neural import expert_decisions as ed  # noqa: E402
from spire_learn.neural import run_states as rs  # noqa: E402
from spire_learn.neural import seed_bosses as sb  # noqa: E402

SCHEMA = "spire-learn-seed-boss-validation-v1"
BOSS_MATCH_BAR = 1.0
EXIT_FAILED = 3
CHARACTERS = tuple(rs.CHARACTERS.values())
# (exclusion, run flag): the first set flag excludes the run. The derivation assumes a plain seeded run.
EXCLUSION_FLAGS = (("daily", "is_daily"), ("chosen_seed", "chose_seed"), ("trial", "is_trial"),
                   ("endless", "is_endless"))


def _cell() -> dict:
    return {"logged": 0, "derived_equal": 0, "derived_differ": 0, "unparseable": 0}


def _passed(characters: Mapping[str, Mapping[str, dict]]) -> bool:
    cells = [cell for by_act in characters.values() for cell in by_act.values()]
    compared = {c: sum(cell["derived_equal"] + cell["derived_differ"] for cell in characters[c].values())
                for c in CHARACTERS}
    return (all(compared[c] > 0 for c in CHARACTERS)
            and all(cell["derived_differ"] == 0 and cell["unparseable"] == 0
                    and cell["logged"] == cell["derived_equal"] + cell["derived_differ"] for cell in cells)
            and all(cell["derived_equal"] >= BOSS_MATCH_BAR * cell["logged"] for cell in cells))


def validate(raw_dirs: Iterable[Path], encounter_map: Mapping[str, str]) -> dict:
    """Per character and act: ``{logged, derived_equal, derived_differ, unparseable}``, the exclusions, a
    per-year breakdown and ``passed``. Aggregates only."""
    runs, _hashes, non_a20, malformed = dataset.collect([Path(d) for d in raw_dirs])
    exclusions = Counter({name: 0 for name, _ in EXCLUSION_FLAGS})
    characters = {c: {str(act): _cell() for act in sb.ACTS} for c in CHARACTERS}
    by_year: dict[str, dict] = {}
    compared_runs = 0
    for _run_id, path, run in runs:
        reason = next((name for name, flag in EXCLUSION_FLAGS if run.get(flag)), None)
        if reason is not None:
            exclusions[reason] += 1
            continue
        try:
            character = rs._character(run)
        except ValueError as error:
            malformed.append(dataset._malformed(path, "character", error))
            continue
        compared_runs += 1
        seed = sb.parse_seed(run.get("seed_played"))
        derived = sb.derived_bosses(seed) if seed is not None else None
        year = str(datetime.datetime.fromtimestamp(rs.as_int(run["timestamp"]), datetime.timezone.utc).year)
        for act in sb.ACTS:
            logged = ed.act_boss(run, act, encounter_map)
            if logged is None:
                continue
            cells = (characters[character][str(act)], by_year.setdefault(year, _cell()))
            outcome = ("unparseable" if derived is None
                       else "derived_equal" if encounter_map[derived[act - 1]] == logged else "derived_differ")
            for cell in cells:
                cell["logged"] += 1
                cell[outcome] += 1
    return {
        "schema": SCHEMA, "boss_match_bar": BOSS_MATCH_BAR, "passed": _passed(characters),
        "boss_from_seed_enabled": sb.DERIVATION_VALIDATED, "runs": compared_runs, "characters": characters,
        "exclusions": {"non_a20": non_a20, **dict(exclusions), "malformed": len(malformed)},
        "by_year": dict(sorted(by_year.items())),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw", type=Path, action="append", required=True)
    parser.add_argument("--encounter-map", type=Path, default=ed.ENCOUNTER_MAP)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    encounter_map = json.loads(args.encounter_map.read_text(encoding="utf-8"))["encounters"]
    report = validate(args.raw, encounter_map)
    report.update(encounter_map_sha256=hashlib.sha256(args.encounter_map.read_bytes()).hexdigest(),
                  code=dataset._code_revision())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for character, by_act in report["characters"].items():
        for act, cell in by_act.items():
            print(f"{character} act {act}: {cell}")
    print(f"exclusions: {report['exclusions']}")
    print(f"passed: {report['passed']}")
    return 0 if report["passed"] else EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
