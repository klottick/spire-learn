#!/usr/bin/env python3.12
"""Count boss sources across the strong and weak rows emitted by the expert dataset build."""

from __future__ import annotations

import argparse
from functools import cache
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from spire_learn.neural import expert_decisions as ed  # noqa: E402
from spire_learn.neural import seed_bosses as sb  # noqa: E402
from spire_learn.neural.run_record import BOSS_UNKNOWN  # noqa: E402
from spire_learn.neural.run_states import as_int  # noqa: E402


def count_sources(dataset: Path) -> dict[str, dict[str, int]]:
    """Use the original logs listed in coverage.json to attribute each emitted boss."""
    coverage = json.loads((dataset / "coverage.json").read_text(encoding="utf-8"))
    runs = {}
    for name, digest in coverage["inputs"].items():
        data = Path(name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"expert dataset input has changed: {name}")
        run = json.loads(data)
        runs[str(as_int(run["timestamp"]))] = run

    encounters = ed._encounter_map()

    @cache
    def source(run_id: str, act: int, boss: str) -> str:
        run = runs[run_id]
        if ed.act_boss(run, act, encounters) is not None:
            return "logged"
        status = sb.boss_status(run, act)
        if status == "verified" and boss != BOSS_UNKNOWN:
            return "derived"
        if boss == BOSS_UNKNOWN:
            return "unknown"
        raise ValueError(f"cannot attribute the recorded boss for run {run_id}, act {act}: {status}")

    counts = {character: dict(logged=0, derived=0, unknown=0) for character in sb.CHARACTERS}
    for character, totals in counts.items():
        for suffix in ("", "-weak"):
            path = dataset / f"{character}{suffix}.jsonl"
            if not path.exists():
                continue  # The builder omits files with no rows.
            with path.open(encoding="utf-8") as rows:
                for line in rows:
                    row = json.loads(line)
                    state = row["state"]
                    totals[source(row["run_id"], state["act"], state["boss"])] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    counts = count_sources(args.dataset)
    args.out.write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
