"""Pre-registered gate R2: stage-1 non-combat player against the heuristic on the selection panel.

Paired by run index over the 256-run selection panel. Runs are ranked by
(floors reached, Heart victory); the exact two-sided McNemar test is applied to
the counts of runs the stage-1 arm ranks higher and lower (ties dropped). A
capped (censored) run keeps its floors and is flagged and counted per arm.

Stdlib only. Usage:
  PYTHONPATH=. python3 scripts/neural/run_gates.py r2 --stage1 DIR [DIR...] \
      --heuristic DIR [DIR...] [--arm name=DIR,DIR...]... --out r2.json

Each DIR is a chunk directory holding runs.jsonl and summary.json from
full_run_entry.py. Exit codes: 0 PASS (p < 0.05 and higher > lower), 5 FAIL,
6 STOP (stage-1 has at least 3 more capped runs than the heuristic; needs a user
ruling), 2 input error. ``--arm`` arms are report-only: they are compared with the
heuristic and checked like the others but never change the exit code.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from scripts.neural.standard_results import mcnemar_exact

R2_SEED = 2026112901
R2_ALPHA = 0.05
PANEL_RUNS = 256
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261129
CENSOR_STOP_MARGIN = 3
EXIT_PASS, EXIT_INPUT, EXIT_FAIL, EXIT_STOP = 0, 2, 5, 6


class GateInputError(ValueError):
    pass


def rank_key(row: dict) -> tuple[int, int]:
    """Floors reached, then Heart victory."""
    return (int(row["floors_reached"]), int(bool(row["heart_victory"])))


def compare(a_rows: list[dict], b_rows: list[dict]) -> dict:
    """Pair by ``index``; ``higher`` counts runs where side a ranks above side b."""
    a, b = _by_index(a_rows, "a"), _by_index(b_rows, "b")
    if set(a) != set(b):
        raise GateInputError("the two sides must cover the same run indices")
    for index in sorted(a):
        if a[index]["seed"] != b[index]["seed"]:
            raise GateInputError(f"run {index}: seeds differ between the two sides")
    higher = lower = ties = 0
    diffs: list[int] = []
    for index in sorted(a):
        ka, kb = rank_key(a[index]), rank_key(b[index])
        higher += ka > kb
        lower += ka < kb
        ties += ka == kb
        diffs.append(ka[0] - kb[0])
    mean, lo, hi = bootstrap_mean_ci(diffs)
    return {"higher": higher, "lower": lower, "ties": ties, "n": len(diffs),
            "p": mcnemar_exact(higher, lower),
            "mean_floor_diff": mean,
            "mean_floor_diff_ci95": [lo, hi],
            "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED}}


def _by_index(rows: list[dict], side: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for row in rows:
        if row["index"] in out:
            raise GateInputError(f"side {side}: duplicate run index {row['index']}")
        out[row["index"]] = row
    return out


def bootstrap_mean_ci(diffs: list[int]) -> tuple[float, float, float]:
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(BOOTSTRAP_RESAMPLES))
    lo = means[int(0.025 * BOOTSTRAP_RESAMPLES)]
    hi = means[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]
    return sum(diffs) / n, lo, hi


def censored_count(rows: list[dict]) -> dict:
    reasons: dict[str, int] = {}
    for row in rows:
        if row["censored"]:
            key = str(row["censor_reason"])
            reasons[key] = reasons.get(key, 0) + 1
    return {"total": sum(reasons.values()), "by_reason": dict(sorted(reasons.items()))}


def _identity(summary: dict) -> dict:
    p = summary["provenance"]
    panel = p.get("panel") or {}
    return {"panel_identity": panel.get("identity"), "panel_name": panel.get("name"),
            "character": p.get("character"), "combat_player": p.get("combat_player"),
            "checkpoint": p.get("checkpoint"),
            "checkpoint_model_config": p.get("checkpoint_model_config"),
            "research_seed": p.get("seed"), "gym_revision": p.get("gym_revision"),
            "partition": p.get("partition")}


def load_arm(dirs: list[str], name: str) -> dict:
    """Rows and provenance for one arm's chunk directories."""
    if not dirs:
        raise GateInputError(f"arm {name} has no chunk directories")
    rows: list[dict] = []
    identity = noncombat = None
    for d in dirs:
        root = Path(d)
        try:
            summary = json.loads((root / "summary.json").read_text())
        except OSError as exc:
            raise GateInputError(f"arm {name}: {d} has no readable summary.json ({exc.strerror})") from exc
        except ValueError as exc:
            raise GateInputError(f"arm {name}: {d}/summary.json is not valid JSON") from exc
        try:
            chunk_identity = _identity(summary)
            chunk_noncombat = summary["provenance"]["noncombat_player"]
            lines = (root / "runs.jsonl").read_text().splitlines()
            rows.extend(json.loads(line) for line in lines if line.strip())
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise GateInputError(f"arm {name}: {d} is malformed ({exc!r})") from exc
        if identity is None:
            identity, noncombat = chunk_identity, chunk_noncombat
        elif chunk_identity != identity or chunk_noncombat != noncombat:
            raise GateInputError(f"arm {name}: chunk {d} differs in provenance from the arm's first chunk")
    try:
        indices = sorted(row["index"] for row in rows)
    except KeyError as exc:
        raise GateInputError(f"arm {name}: a run row has no index") from exc
    if indices != list(range(PANEL_RUNS)):
        raise GateInputError(f"arm {name} must cover indices 0-{PANEL_RUNS - 1} exactly once "
                             f"(got {len(indices)} rows, {len(set(indices))} distinct)")
    for row in rows:
        for field in ("seed", "floors_reached", "heart_victory", "censored", "censor_reason"):
            if field not in row:
                raise GateInputError(f"arm {name}: run {row['index']} lacks {field!r}")
    return {"rows": rows, "identity": identity, "noncombat_player": noncombat}


def check_shared(arms: dict[str, dict]) -> dict:
    names = list(arms)
    first = arms[names[0]]["identity"]
    for name in names[1:]:
        other = arms[name]["identity"]
        if other != first:
            diff = sorted(k for k in first if first[k] != other[k])
            raise GateInputError(f"arm {name} differs from {names[0]} in {diff}")
    if first["panel_identity"] is None or first["research_seed"] is None:
        raise GateInputError("summaries lack panel identity or research seed")
    if first["research_seed"] != R2_SEED:
        raise GateInputError(f"research seed {first['research_seed']} is not the pre-registered {R2_SEED}")
    return first


def evaluate(stage1: dict, heuristic: dict, extra: dict[str, dict] | None = None) -> dict:
    """Each argument is a ``load_arm`` result. Returns the verdict document."""
    extra = extra or {}
    arms = {"stage1": stage1, "heuristic": heuristic, **extra}
    if len(arms) != 2 + len(extra):
        raise GateInputError("a --arm name collides with stage1 or heuristic")
    shared = check_shared(arms)
    cmp_main = compare(stage1["rows"], heuristic["rows"])
    censoring = {n: censored_count(a["rows"]) for n, a in arms.items()}
    margin = censoring["stage1"]["total"] - censoring["heuristic"]["total"]
    if margin >= CENSOR_STOP_MARGIN:
        verdict = "STOP"
    elif cmp_main["p"] < R2_ALPHA and cmp_main["higher"] > cmp_main["lower"]:
        verdict = "PASS"
    else:
        verdict = "FAIL"
    return {
        "gate": "R2", "verdict": verdict, "alpha": R2_ALPHA,
        "rank_key": ["floors_reached", "heart_victory"],
        "stage1_minus_heuristic_censored": margin, "censor_stop_margin": CENSOR_STOP_MARGIN,
        **cmp_main,
        "report_only": {n: compare(a["rows"], heuristic["rows"]) for n, a in extra.items()},
        "censoring": censoring,
        "provenance": {**shared,
                       "noncombat_player": {n: a["noncombat_player"] for n, a in arms.items()}},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="gate", required=True)
    r2 = sub.add_parser("r2")
    r2.add_argument("--stage1", nargs="+", required=True)
    r2.add_argument("--heuristic", nargs="+", required=True)
    r2.add_argument("--arm", action="append", default=[], metavar="NAME=DIR,DIR")
    r2.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        extra: dict[str, dict] = {}
        for spec in args.arm:
            name, _, dirs = spec.partition("=")
            if not name or not dirs or name in extra:
                raise GateInputError(f"bad or duplicate --arm {spec!r}")
            extra[name] = load_arm(dirs.split(","), name)
        result = evaluate(load_arm(args.stage1, "stage1"), load_arm(args.heuristic, "heuristic"), extra)
    except GateInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"R2 {result['verdict']}: higher={result['higher']} lower={result['lower']} "
          f"ties={result['ties']} p={result['p']:.4g}")
    return {"PASS": EXIT_PASS, "FAIL": EXIT_FAIL, "STOP": EXIT_STOP}[result["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
