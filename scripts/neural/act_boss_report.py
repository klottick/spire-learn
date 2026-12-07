#!/usr/bin/env python3
"""Act-boss report over finished ``full_run_entry`` arms (stdlib only; no Gym, no numpy).

``act_boss_report.py --arm NAME=DIR[,DIR...] [--arm ...] --indices FIRST:COUNT [--indices ...]
--act2-mode {presence,distribution} --min-n N --out FILE.json``

Each ``DIR`` is one chunk's output directory (``summary.json``, ``runs.jsonl``, ``fights.jsonl``), named explicitly;
a missing directory or file is an error. ``--indices`` gives the run indices the arm must cover exactly (one value
for every arm, or one per ``--arm`` in order): a training baseline is validated against its scheduled indices, not
its whole panel. Every arm is validated first, and any failure raises ``ArmError`` with no report written:

- one ``gym_revision``, ``rules_epoch``, learner revision and panel identity across the arm's chunks;
- each chunk's run rows are exactly its recorded ``runs`` range; chunks never overlap; together they cover the
  index range exactly (a gap or an index outside it is an error);
- no seed twice within the arm; every run row carries ``act_bosses`` (Task 5 of the Gym v1.2.9 re-pin);
- every arm shares one Gym revision and rules epoch, so ``cross_arm`` never pairs seeds across epochs (a two-epoch
  comparison is ``repin_determinism``'s job).

Then, per arm, act (1-3) and boss, a unit holds:

- ``assigned``: runs that reached the act, by their ``act_bosses[act]`` (``RunObservationReader.public_boss`` at the
  act's first boundary showing the map); a run that reached the act without one is counted under ``"unknown"``;
- ``fights``: first boss fights of the act entered (fight rows of ``kind`` ``boss``), attributed to
  ``act_bosses[act]``; a non-null ``encounter`` must equal it (an ``ArmError`` otherwise). A run that died in the
  act's hallways counts in ``assigned`` only;
- ``wins`` (``victory``), ``losses`` (``death``), ``censored`` and ``other`` (an escape or any other outcome);
- ``hp_first``: the mean HP share (``hp_start / max_hp_start``) at the fight's start, null with no fight;
- ``settled_share = wins / (wins + losses)`` and its exact two-sided 95% Clopper-Pearson interval
  (``settled_ci``); a zero denominator gives null for the share and both bounds.

Act 3's second boss fight (A20) is not in ``act_bosses``: it has its own ``second_boss`` units, attributed by the
fight's own ``encounter`` (``"unknown"`` when null), with ``assigned`` null, so ``wins <= fights`` holds in each
unit. A third boss fight in Act 3, or a second in Act 1 or 2, is an error. Act 4 is not reported.

``act2_mix`` (``act2_mix_verdict``) judges each arm's known Act 2 assignments: ``presence`` mode (``PRESENCE-PASS``
when ``n >= min_n`` and Champ, Bronze Automaton and Collector all appear) or ``distribution`` mode (``PASS`` when
``n >= min_n``, the chi-square goodness of fit against uniform thirds has p >= 0.001 and every share is in
[0.28, 0.39]); ``n < min_n`` is ``INSUFFICIENT``, never a pass; any other boss id is ``FAIL`` in either mode.

``cross_arm`` compares every pair of arms per act on the seeds both bring to that act: the share whose assigned boss
is the same (over pairs where both are known), with every disagreement listed by seed (reported, never raised); and,
descriptively, the paired first-boss-fight outcomes (both settled) with the exact McNemar p-value
(``standard_results.mcnemar_exact``). The arm comparison itself is the BOSS-SEARCH gate's job, not this report's.

Statistics are dependency-free: Clopper-Pearson endpoints by bisection on the binomial CDF (built from ``math.comb``,
in log space) to an absolute tolerance of 1e-10; chi-square with 2 degrees of freedom, ``p = exp(-x / 2)``.

The report (``--out``, created exclusively) lists every arm's seeds by act and boss. The exit status is 0 when every
arm's ``act2_mix`` verdict passes (``PRESENCE-PASS`` or ``PASS``), 1 when the report is written with a verdict that
does not, and 2 for an invalid arm.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations
import json
import math
from pathlib import Path
import sys
from typing import Literal

_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]

from scripts.neural.standard_results import mcnemar_exact  # noqa: E402

SCHEMA = "spire-learn-act-boss-report-v1"
ACTS = (1, 2, 3)
ACT2_BOSSES = ("champ", "bronze_automaton", "collector")
UNKNOWN = "unknown"
MODES = ("presence", "distribution")
PASSING = ("PRESENCE-PASS", "PASS")
CHI2_P_MIN = 0.001
SHARE_RANGE = (0.28, 0.39)
TOLERANCE = 1e-10
ALPHA = 0.05


class ArmError(ValueError):
    """An arm that cannot be reported: a missing chunk, mixed revisions, a coverage gap or overlap, a duplicate seed."""


# --- statistics ------------------------------------------------------------------------------------------------------

def _log_combs(n: int) -> list[float]:
    return [math.log(math.comb(n, i)) for i in range(n + 1)]


def _cdf(k: int, n: int, p: float, logc: Sequence[float]) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space so large n never overflows."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(logc[i] + i * log_p + (n - i) * log_q) for i in range(k + 1)))


def _bisect(target, low: float, high: float, increasing: bool) -> float:
    """The p in [low, high] where the monotone ``target(p)`` crosses zero, to ``TOLERANCE``."""
    while high - low > TOLERANCE:
        middle = (low + high) / 2
        above = target(middle) > 0
        if above == increasing:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def clopper_pearson(successes: int, trials: int, alpha: float = ALPHA) -> tuple[float | None, float | None,
                                                                                  float | None]:
    """``(share, lower, upper)``: the exact two-sided ``1 - alpha`` binomial interval; all None when ``trials == 0``."""
    if type(successes) is not int or type(trials) is not int or not 0 <= successes <= trials:
        raise ValueError("clopper_pearson needs integers 0 <= successes <= trials")
    if trials == 0:
        return None, None, None
    logc = _log_combs(trials)
    half = alpha / 2
    lower = 0.0 if successes == 0 else _bisect(
        lambda p: (1.0 - _cdf(successes - 1, trials, p, logc)) - half, 0.0, 1.0, increasing=True)
    upper = 1.0 if successes == trials else _bisect(
        lambda p: _cdf(successes, trials, p, logc) - half, 0.0, 1.0, increasing=False)
    return successes / trials, lower, upper


def chi2_uniform_p(counts: Sequence[int]) -> tuple[float, float]:
    """``(x, p)``: the chi-square statistic of ``counts`` against equal shares and its p-value with
    ``len(counts) - 1 == 2`` degrees of freedom (``p = exp(-x / 2)``)."""
    if len(counts) != 3:
        raise ValueError("the chi-square test here has exactly three categories (2 degrees of freedom)")
    n = sum(counts)
    if n <= 0:
        raise ValueError("the chi-square test needs at least one observation")
    expected = n / 3
    x = sum((count - expected) ** 2 / expected for count in counts)
    return x, math.exp(-x / 2)


def act2_mix_verdict(assigned: Mapping[str, int], *, mode: Literal["presence", "distribution"], min_n: int) -> dict:
    """The ACT2-MIX verdict of one arm's Act 2 assignment counts (``"unknown"`` is not a known assignment).

    ``n`` is the total of known assignments. Any id other than Champ, Bronze Automaton and Collector is ``FAIL`` in
    either mode, whatever ``n``. Otherwise ``n < min_n`` is ``INSUFFICIENT``; ``presence`` gives ``PRESENCE-PASS``
    when all three appear, else ``FAIL``; ``distribution`` gives ``PASS`` when the chi-square p is at least 0.001 and
    every share is in [0.28, 0.39], else ``FAIL``.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if type(min_n) is not int or min_n < 1:
        raise ValueError("min_n must be a positive integer")
    known = {boss: count for boss, count in assigned.items() if boss != UNKNOWN}
    if any(type(count) is not int or count < 0 for count in known.values()):
        raise ValueError("assignment counts must be nonnegative integers")
    n = sum(known.values())
    foreign = sorted(boss for boss, count in known.items() if boss not in ACT2_BOSSES and count)
    counts = {boss: known.get(boss, 0) for boss in ACT2_BOSSES}
    result = {"mode": mode, "min_n": min_n, "n": n, "counts": counts, "unknown": assigned.get(UNKNOWN, 0),
              "foreign": {boss: known[boss] for boss in foreign},
              "shares": {boss: count / n for boss, count in counts.items()} if n else None,
              "chi2": None, "chi2_p": None, "reasons": []}
    if foreign:
        result["reasons"].append(f"Act 2 boss ids outside {list(ACT2_BOSSES)}: {foreign}")
        result["verdict"] = "FAIL"
        return result
    if n < min_n:
        result["reasons"].append(f"{n} known Act 2 assignments, fewer than min_n {min_n}")
        result["verdict"] = "INSUFFICIENT"
        return result
    if mode == "presence":
        missing = [boss for boss in ACT2_BOSSES if not counts[boss]]
        if missing:
            result["reasons"].append(f"absent: {missing}")
        result["verdict"] = "FAIL" if missing else "PRESENCE-PASS"
        return result
    x, p = chi2_uniform_p([counts[boss] for boss in ACT2_BOSSES])
    result["chi2"], result["chi2_p"] = x, p
    if p < CHI2_P_MIN:
        result["reasons"].append(f"chi-square p {p:.3g} < {CHI2_P_MIN}")
    low, high = SHARE_RANGE
    outside = [boss for boss, share in result["shares"].items() if not low <= share <= high]
    if outside:
        result["reasons"].append(f"shares outside [{low}, {high}]: {outside}")
    result["verdict"] = "FAIL" if result["reasons"] else "PASS"
    return result


# --- loading and validation ------------------------------------------------------------------------------------------

def _jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise ArmError(f"{path} is missing")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _chunk(directory: Path) -> dict:
    if not directory.is_dir():
        raise ArmError(f"chunk directory {directory} does not exist")
    summary_path = directory / "summary.json"
    if not summary_path.is_file():
        raise ArmError(f"{directory} has no summary.json (an incomplete chunk)")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {"dir": str(directory), "summary": summary, "runs": _jsonl(directory / "runs.jsonl"),
            "fights": _jsonl(directory / "fights.jsonl")}


def _identity(chunk: dict) -> tuple:
    provenance = chunk["summary"].get("provenance") or {}
    panel = provenance.get("panel") or {}
    learner = provenance.get("learner") or {}
    return (provenance.get("gym_revision"), provenance.get("rules_epoch"), learner.get("revision"),
            panel.get("identity"))


def load_arm(name: str, directories: Sequence[Path], indices: tuple[int, int]) -> dict:
    """Load and validate one arm's chunks against its index range ``(first, count)``; ``ArmError`` on any defect."""
    if not directories:
        raise ArmError(f"arm {name} names no chunk directory")
    if len(set(map(str, directories))) != len(directories):
        raise ArmError(f"arm {name} names a chunk directory twice")
    chunks = [_chunk(Path(directory)) for directory in directories]
    identities = {_identity(chunk) for chunk in chunks}
    if len(identities) != 1:
        raise ArmError(f"arm {name} mixes Gym revisions, rules epochs, learner revisions or panels: "
                       f"{sorted(map(str, identities))}")
    gym_revision, rules_epoch, learner_revision, panel_identity = identities.pop()
    if not gym_revision or not rules_epoch or not learner_revision:
        raise ArmError(f"arm {name} does not record its Gym revision, rules epoch and learner revision")
    seen: dict[int, str] = {}
    runs, fights = [], defaultdict(list)
    for chunk in chunks:
        recorded = (chunk["summary"].get("provenance") or {}).get("runs")
        indices_here = [row.get("index") for row in chunk["runs"]]
        if (not isinstance(recorded, list) or len(recorded) != 2
                or indices_here != list(range(recorded[0], recorded[0] + recorded[1]))):
            raise ArmError(f"{chunk['dir']}: its run rows are not exactly its recorded runs {recorded}")
        for row in chunk["runs"]:
            index = row["index"]
            if index in seen:
                raise ArmError(f"arm {name}: run index {index} is in both {seen[index]} and {chunk['dir']} "
                               "(overlapping chunks)")
            seen[index] = chunk["dir"]
            if not isinstance(row.get("act_bosses"), dict):
                raise ArmError(f"arm {name}: run {index} has no act_bosses (not a Gym v1.2.9 re-pin run row)")
            runs.append(row)
        for row in chunk["fights"]:
            fights[row["run"]].append(row)
    first, count = indices
    expected = set(range(first, first + count))
    if set(seen) != expected:
        missing, extra = sorted(expected - set(seen)), sorted(set(seen) - expected)
        raise ArmError(f"arm {name} does not cover indices {first}:{count} exactly: "
                       f"missing {missing[:10]}{'...' if len(missing) > 10 else ''}, "
                       f"outside {extra[:10]}{'...' if len(extra) > 10 else ''}")
    seeds = Counter(row["seed"] for row in runs)
    duplicated = sorted(seed for seed, n in seeds.items() if n > 1)
    if duplicated:
        raise ArmError(f"arm {name} plays seed(s) {duplicated[:10]} more than once")
    unknown_fights = set(fights) - set(seen)
    if unknown_fights:
        raise ArmError(f"arm {name} has fight rows for runs it has no row for: {sorted(unknown_fights)[:10]}")
    runs.sort(key=lambda row: row["index"])
    return {"name": name, "dirs": [str(directory) for directory in directories], "gym_revision": gym_revision,
            "rules_epoch": rules_epoch, "learner_revision": learner_revision, "panel_identity": panel_identity,
            "indices": [first, count], "runs": runs, "fights": dict(fights)}


# --- the report ------------------------------------------------------------------------------------------------------

def _unit(assigned: int | None) -> dict:
    return {"assigned": assigned, "fights": 0, "wins": 0, "losses": 0, "censored": 0, "other": 0, "_hp": []}


def _settle(unit: dict) -> dict:
    hp = unit.pop("_hp")
    unit["hp_first"] = sum(hp) / len(hp) if hp else None
    share, low, high = clopper_pearson(unit["wins"], unit["wins"] + unit["losses"])
    unit["settled_share"], unit["settled_ci"] = share, [low, high]
    return unit


def _record_fight(unit: dict, fight: dict) -> None:
    unit["fights"] += 1
    outcome = fight.get("outcome")
    key = {"victory": "wins", "death": "losses", "censored": "censored"}.get(outcome, "other")
    unit[key] += 1
    hp, max_hp = fight.get("hp_start"), fight.get("max_hp_start")
    if type(hp) is int and type(max_hp) is int and max_hp > 0:
        unit["_hp"].append(hp / max_hp)


def assignment(run: dict, act: int) -> str | None:
    """The run's assigned boss for ``act``: None when the run never reached it, ``"unknown"`` when unrecorded."""
    if (run.get("act_reached") or 0) < act:
        return None
    return run["act_bosses"].get(str(act)) or UNKNOWN


def boss_fights(arm: dict, run: dict, act: int) -> list[dict]:
    rows = [row for row in arm["fights"].get(run["index"], ()) if row.get("act") == act and row.get("kind") == "boss"]
    limit = 2 if act == 3 else 1
    if len(rows) > limit:
        raise ArmError(f"arm {arm['name']}: run {run['index']} has {len(rows)} boss fights in Act {act}")
    return rows


def arm_report(arm: dict, *, mode: str, min_n: int) -> dict:
    acts = {}
    for act in ACTS:
        units: dict[str, dict] = {}
        second: dict[str, dict] = {}
        seeds = defaultdict(list)
        for run in arm["runs"]:
            boss = assignment(run, act)
            if boss is None:
                if boss_fights(arm, run, act):
                    raise ArmError(f"arm {arm['name']}: run {run['index']} fought an Act {act} boss beyond its "
                                   "act_reached")
                continue
            units.setdefault(boss, _unit(0))["assigned"] += 1
            seeds[boss].append(run["seed"])
            rows = boss_fights(arm, run, act)
            if rows:
                first = rows[0]
                if first.get("encounter") is not None and boss != UNKNOWN and first["encounter"] != boss:
                    raise ArmError(f"arm {arm['name']}: run {run['index']}'s first Act {act} boss fight is "
                                   f"{first['encounter']!r}, but act_bosses names {boss!r}")
                _record_fight(units[boss], first)
            if len(rows) == 2:
                _record_fight(second.setdefault(rows[1].get("encounter") or UNKNOWN, _unit(None)), rows[1])
        acts[str(act)] = {"bosses": {boss: _settle(unit) for boss, unit in sorted(units.items())},
                          "seeds": {boss: sorted(values) for boss, values in sorted(seeds.items())}}
        if act == 3:
            acts[str(act)]["second_boss"] = {boss: _settle(unit) for boss, unit in sorted(second.items())}
    act2 = {boss: unit["assigned"] for boss, unit in acts["2"]["bosses"].items()}
    return {"dirs": arm["dirs"], "gym_revision": arm["gym_revision"], "rules_epoch": arm["rules_epoch"],
            "learner_revision": arm["learner_revision"], "panel_identity": arm["panel_identity"],
            "indices": arm["indices"], "runs": len(arm["runs"]), "acts": acts,
            "act2_mix": act2_mix_verdict(act2, mode=mode, min_n=min_n)}


def _first_boss_outcome(arm: dict, run: dict, act: int) -> str | None:
    rows = boss_fights(arm, run, act)
    return rows[0].get("outcome") if rows else None


def cross_arm(arms: Sequence[dict]) -> list[dict]:
    """Per pair of arms and act: assignment agreement on shared seeds, and paired first-boss outcomes."""
    out = []
    for a, b in combinations(arms, 2):
        by_seed_b = {run["seed"]: run for run in b["runs"]}
        for act in ACTS:
            shared = known = same = 0
            disagreements, only_a, only_b = [], 0, 0
            paired = 0
            for run_a in a["runs"]:
                run_b = by_seed_b.get(run_a["seed"])
                if run_b is None:
                    continue
                boss_a, boss_b = assignment(run_a, act), assignment(run_b, act)
                if boss_a is None or boss_b is None:
                    continue
                shared += 1
                if UNKNOWN not in (boss_a, boss_b):
                    known += 1
                    same += boss_a == boss_b
                if boss_a != boss_b:
                    disagreements.append({"seed": run_a["seed"], "index_a": run_a["index"],
                                          "index_b": run_b["index"], a["name"]: boss_a, b["name"]: boss_b})
                outcome_a, outcome_b = _first_boss_outcome(a, run_a, act), _first_boss_outcome(b, run_b, act)
                if outcome_a in ("victory", "death") and outcome_b in ("victory", "death"):
                    paired += 1
                    only_a += outcome_a == "victory" and outcome_b == "death"
                    only_b += outcome_b == "victory" and outcome_a == "death"
            out.append({"arms": [a["name"], b["name"]], "act": act, "shared_seeds": shared,
                        "known_pairs": known, "same_boss": same, "same_share": same / known if known else None,
                        "disagreements": disagreements,
                        "paired_first_boss": {"descriptive": True, "pairs": paired, f"only_{a['name']}_won": only_a,
                                              f"only_{b['name']}_won": only_b,
                                              "mcnemar_p": mcnemar_exact(only_a, only_b)}})
    return out


def build_report(arms: Mapping[str, Sequence[Path]], indices: Mapping[str, tuple[int, int]], *, mode: str,
                 min_n: int) -> dict:
    """Validate every arm, then the report (a dict). ``ArmError`` before any report on an invalid arm."""
    if mode not in MODES:
        raise ValueError(f"--act2-mode must be one of {MODES}")
    loaded = [load_arm(name, directories, indices[name]) for name, directories in arms.items()]
    # Seeds are paired only within one Gym revision and rules epoch; two-epoch comparisons are repin_determinism's.
    builds = {(arm["gym_revision"], arm["rules_epoch"]) for arm in loaded}
    if len(builds) > 1:
        raise ArmError(f"the arms come from different Gym revisions or rules epochs ({sorted(builds)}); one report "
                       "covers one build (cross-epoch comparisons are repin_determinism's)")
    reports = {arm["name"]: arm_report(arm, mode=mode, min_n=min_n) for arm in loaded}
    return {"schema": SCHEMA, "act2_mode": mode, "min_n": min_n, "arms": reports, "cross_arm": cross_arm(loaded),
            "verdicts": {name: report["act2_mix"]["verdict"] for name, report in reports.items()}}


# --- command line ----------------------------------------------------------------------------------------------------

def _arm(text: str) -> tuple[str, list[Path]]:
    name, sep, dirs = text.partition("=")
    if not sep or not name or not dirs:
        raise argparse.ArgumentTypeError("--arm must be NAME=DIR[,DIR...]")
    paths = [Path(item) for item in dirs.split(",")]
    if any(not str(path) or "*" in str(path) for path in paths):
        raise argparse.ArgumentTypeError("--arm directories are explicit paths (no empty entries or globs)")
    return name, paths


def _indices(text: str) -> tuple[int, int]:
    first, sep, count = text.partition(":")
    if not sep or not first.isdigit() or not count.isdigit() or int(count) < 1:
        raise argparse.ArgumentTypeError("--indices must be FIRST:COUNT with COUNT >= 1")
    return int(first), int(count)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", type=_arm, action="append", required=True)
    parser.add_argument("--indices", type=_indices, action="append", required=True)
    parser.add_argument("--act2-mode", choices=MODES, required=True)
    parser.add_argument("--min-n", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    names = [name for name, _ in args.arm]
    if len(set(names)) != len(names):
        parser.error("arm names must be distinct")
    if len(args.indices) not in (1, len(args.arm)):
        parser.error("give --indices once (every arm) or once per --arm, in order")
    if args.min_n < 1:
        parser.error("--min-n must be at least 1")
    indices = {name: args.indices[0 if len(args.indices) == 1 else position] for position, name in enumerate(names)}
    try:
        report = build_report(dict(args.arm), indices, mode=args.act2_mode, min_n=args.min_n)
    except ArmError as error:
        print(f"act_boss_report: {error}", file=sys.stderr)
        return 2
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=1, sort_keys=True, allow_nan=False)
        stream.write("\n")
    for name, verdict in report["verdicts"].items():
        print(f"{name}: ACT2-MIX {verdict}")
    return 0 if all(verdict in PASSING for verdict in report["verdicts"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
