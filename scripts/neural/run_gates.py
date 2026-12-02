"""Pre-registered paired gates on the selection and final panels.

Paired by run index over the fixed panel. Runs are ranked by
(floors reached, Heart victory); the exact two-sided McNemar test is applied to
the counts of runs the stage-1 arm ranks higher and lower (ties dropped). A
capped (censored) run keeps its floors and is flagged and counted per arm.
Each arm must record one clean learner revision and a clean Gym build. All arms
share the Gym revision. R2 also requires one learner revision across arms.

Stdlib only. Usage:
  PYTHONPATH=. python3 scripts/neural/run_gates.py r2 --stage1 DIR [DIR...] \
      --heuristic DIR [DIR...] [--arm name=DIR,DIR...]... --out r2.json

  PYTHONPATH=.:src python3 scripts/neural/run_gates.py pair --a DIR [DIR...] \
      --b DIR [DIR...] [--gate GATE] [--b-sha SHA] --out r3.json

  PYTHONPATH=.:src python3 scripts/neural/run_gates.py stage2-round --candidate DIR [DIR...] \
      --previous DIR [DIR...] --previous-sha SHA --round0 DIR [DIR...] --round0-sha SHA --out round.json

Each DIR is a chunk directory holding runs.jsonl and summary.json from
full_run_entry.py. Exit codes are 0 PASS, 5 FAIL, 6 STOP, and 2 input error.
A candidate with at least 3 more capped runs than its baseline triggers STOP.
R2 passes for p < 0.05 and higher > lower. Its ``--arm`` entries are report-only.
R3 compares candidate --a with baseline --b, both full stage-1 players with keys
on. It refuses a significant loss (p < 0.05 and lower > higher), applies the
same censor stop, and requires a new output path.
R4 compares stage 2 with the stage-1 baseline on selection-256. S2-ROUND
compares two stage-2 policies on that same panel. S2-FINAL reports the
stage-2 vs stage-1 comparison on final-512 and applies the censor stop.
S2-FINAL requires ``--b-sha``, arm b's policy summary SHA-256; ``pair --gate
S2-ROUND`` checks it when given. The stage2-round command pins each baseline with
the required ``--previous-sha`` and ``--round0-sha``.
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
R3_SEED = 2026120101
R3_ALPHA = 0.05
S2_FINAL_SEED = 2026120301
PANEL_RUNS = 256
FINAL_PANEL_RUNS = 512
PAIR_GATES = ("R3", "R4", "S2-ROUND", "S2-FINAL")
# Gates whose baseline policy can be pinned by its summary SHA-256 (--b-sha), and those that require it.
PINNED_GATES = ("S2-ROUND", "S2-FINAL")
REQUIRED_PIN_GATES = ("S2-FINAL",)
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


PAIR_IDENTITY_FIELDS = ("turn_cap", "fight_cap", "run_cap", "rules_epoch", "config_sha256")


def _identity(summary: dict, *, pair: bool = False) -> dict:
    """Provenance fields compared within and across arms."""
    p = summary["provenance"]
    panel = p.get("panel") or {}
    learner = p.get("learner") or {}
    gym_build = p.get("gym_build") or {}
    try:
        pair_identity = {key: p[key] for key in PAIR_IDENTITY_FIELDS} if pair else {}
    except KeyError as exc:
        raise GateInputError(f"missing pair identity key {exc.args[0]}") from exc
    return {"panel_identity": panel.get("identity"), "panel_name": panel.get("name"),
            "character": p.get("character"), "combat_player": p.get("combat_player"),
            "checkpoint": p.get("checkpoint"),
            "checkpoint_model_config": p.get("checkpoint_model_config"),
            "research_seed": p.get("seed"), "gym_revision": p.get("gym_revision"),
            "partition": p.get("partition"),
            "learner_revision": learner.get("revision"), "learner_dirty": learner.get("dirty"),
            "gym_build_dirty": gym_build.get("dirty"),
            **pair_identity}


def _check_clean(identity: dict, name: str, chunk: str) -> None:
    """A gated result is played on a recorded, clean learner commit and a clean Gym build (unknown is refused)."""
    if not identity["learner_revision"]:
        raise GateInputError(f"arm {name}: {chunk} records no learner revision")
    if identity["learner_dirty"] is not False:
        raise GateInputError(f"arm {name}: {chunk} was played on a dirty or unrecorded learner tree "
                             f"(dirty={identity['learner_dirty']!r})")
    if identity["gym_build_dirty"] is not False:
        raise GateInputError(f"arm {name}: {chunk} was played on a dirty or unrecorded Gym build "
                             f"(dirty={identity['gym_build_dirty']!r})")


def load_arm(dirs: list[str], name: str, *, pair: bool = False, panel_runs: int = PANEL_RUNS) -> dict:
    """Rows and provenance for one arm's chunk directories."""
    if not dirs:
        raise GateInputError(f"arm {name} has no chunk directories")
    rows: list[dict] = []
    identity = noncombat = stage1 = stage2 = None
    for d in dirs:
        root = Path(d)
        try:
            summary = json.loads((root / "summary.json").read_text())
        except OSError as exc:
            raise GateInputError(f"arm {name}: {d} has no readable summary.json ({exc.strerror})") from exc
        except ValueError as exc:
            raise GateInputError(f"arm {name}: {d}/summary.json is not valid JSON") from exc
        try:
            chunk_identity = _identity(summary, pair=pair)
            chunk_noncombat = summary["provenance"]["noncombat_player"]
            chunk_stage1 = summary["provenance"].get("stage1")
            chunk_stage2 = summary["provenance"].get("stage2")
            lines = (root / "runs.jsonl").read_text().splitlines()
            rows.extend(json.loads(line) for line in lines if line.strip())
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            raise GateInputError(f"arm {name}: {d} is malformed ({exc!r})") from exc
        _check_clean(chunk_identity, name, d)
        if identity is None:
            identity, noncombat = chunk_identity, chunk_noncombat
            stage1, stage2 = chunk_stage1, chunk_stage2
        elif (chunk_identity, chunk_noncombat, chunk_stage1, chunk_stage2) != (
            identity, noncombat, stage1, stage2
        ):
            raise GateInputError(f"arm {name}: chunk {d} differs in provenance from the arm's first chunk")
    try:
        indices = sorted(row["index"] for row in rows)
    except KeyError as exc:
        raise GateInputError(f"arm {name}: a run row has no index") from exc
    if indices != list(range(panel_runs)):
        raise GateInputError(f"arm {name} must cover indices 0-{panel_runs - 1} exactly once "
                             f"(got {len(indices)} rows, {len(set(indices))} distinct)")
    for row in rows:
        for field in ("seed", "floors_reached", "heart_victory", "censored", "censor_reason"):
            if field not in row:
                raise GateInputError(f"arm {name}: run {row['index']} lacks {field!r}")
        if type(row["floors_reached"]) is not int:
            raise GateInputError(f"arm {name}: run {row['index']} floors_reached is not an integer")
        for field in ("heart_victory", "censored"):
            if type(row[field]) is not bool:
                raise GateInputError(f"arm {name}: run {row['index']} {field} is not a boolean")
    return {"rows": rows, "identity": identity, "noncombat_player": noncombat,
            "stage1": stage1, "stage2": stage2}


def check_shared(arms: dict[str, dict], *, seed: int = R2_SEED,
                 allow_learner_revision_difference: bool = False,
                 partition: str = "selection", panel_name: str = "selection-256") -> dict:
    names = list(arms)
    first = arms[names[0]]["identity"]
    if allow_learner_revision_difference:
        first = {k: v for k, v in first.items() if k != "learner_revision"}
    for name in names[1:]:
        other = arms[name]["identity"]
        diff = sorted(k for k in first if first[k] != other[k])
        if diff:
            raise GateInputError(f"arm {name} differs from {names[0]} in {diff}")
    if first["panel_identity"] is None or first["research_seed"] is None:
        raise GateInputError("summaries lack panel identity or research seed")
    if first["partition"] != partition or first["panel_name"] != panel_name:
        raise GateInputError(f"arms must be the {panel_name} panel on the {partition} partition "
                             f"(got {first['panel_name']!r}, {first['partition']!r})")
    if first["research_seed"] != seed:
        raise GateInputError(f"research seed {first['research_seed']} is not the pre-registered {seed}")
    return first


def _is_stage1(spec) -> bool:
    return isinstance(spec, dict) and spec.get("kind") == "stage1"


def check_roles(stage1: dict, heuristic: dict, extra: dict[str, dict]) -> None:
    """Arm roles are verified from the recorded non-combat player, not trusted from the flags."""
    if _is_stage1(heuristic["noncombat_player"]) or not isinstance(heuristic["noncombat_player"], str):
        raise GateInputError("--heuristic must record the heuristic non-combat player, not stage1")
    gated = stage1["noncombat_player"]
    if not (_is_stage1(gated) and gated.get("arm") == "full" and gated.get("keys") == "on"):
        raise GateInputError("--stage1 must record a stage1 player with arm=full, keys=on")
    specs = []
    for name, arm in extra.items():
        if not _is_stage1(arm["noncombat_player"]):
            raise GateInputError(f"--arm {name} must record a stage1 player")
        if arm["noncombat_player"] == gated:
            raise GateInputError(f"--arm {name} duplicates the gated stage1 spec")
        if arm["noncombat_player"] in specs:
            raise GateInputError(f"--arm {name} duplicates another report-only arm's spec")
        specs.append(arm["noncombat_player"])
    arms = [stage1, *extra.values()]
    if len({json.dumps(a["noncombat_player"].get("policy")) for a in arms}) != 1:
        raise GateInputError("stage1 arms must share the same policy")
    for key in ("policy_summary_sha256", "path_rules_sha256", "act_elites_sha256"):
        values = {json.dumps((a["stage1"] or {}).get(key)) for a in arms} - {"null"}
        if len(values) > 1:
            raise GateInputError(f"stage1 arms disagree on {key}")


def _verdict(censor_margin: int, passes: bool) -> str:
    if censor_margin >= CENSOR_STOP_MARGIN:
        return "STOP"
    return "PASS" if passes else "FAIL"


def evaluate(stage1: dict, heuristic: dict, extra: dict[str, dict] | None = None) -> dict:
    """Each argument is a ``load_arm`` result. Returns the verdict document."""
    extra = extra or {}
    arms = {"stage1": stage1, "heuristic": heuristic, **extra}
    if len(arms) != 2 + len(extra):
        raise GateInputError("a --arm name collides with stage1 or heuristic")
    check_roles(stage1, heuristic, extra)
    shared = check_shared(arms)
    cmp_main = compare(stage1["rows"], heuristic["rows"])
    censoring = {n: censored_count(a["rows"]) for n, a in arms.items()}
    margin = censoring["stage1"]["total"] - censoring["heuristic"]["total"]
    passes = cmp_main["p"] < R2_ALPHA and cmp_main["higher"] > cmp_main["lower"]
    return {
        "gate": "R2", "verdict": _verdict(margin, passes), "alpha": R2_ALPHA,
        "rank_key": ["floors_reached", "heart_victory"],
        "stage1_minus_heuristic_censored": margin, "censor_stop_margin": CENSOR_STOP_MARGIN,
        **cmp_main,
        "report_only": {n: compare(a["rows"], heuristic["rows"]) for n, a in extra.items()},
        "censoring": censoring,
        "provenance": {**shared,
                       "noncombat_player": {n: a["noncombat_player"] for n, a in arms.items()}},
    }


def _check_stage2(name: str, arm: dict, seed: int) -> None:
    spec, block = arm["noncombat_player"], arm.get("stage2")
    if not isinstance(spec, dict) or spec.get("kind") != "stage2":
        raise GateInputError(f"--{name} must record a stage2 player")
    required = {"policy_summary_sha256", "architecture", "round", "sample",
                "research_seed", "mechanical_set_sha256"}
    if not isinstance(block, dict) or not required <= block.keys() or arm["stage1"] is not None:
        raise GateInputError(f"arm {name} must record complete stage2 provenance")
    if spec.get("sample") is not False or block["sample"] is not False:
        raise GateInputError(f"arm {name} must record stage2 argmax play")
    if block["research_seed"] != seed:
        raise GateInputError(f"arm {name} stage2.research_seed must be {seed}")


def evaluate_pair(candidate: dict, baseline: dict, *, gate: str = "R3", b_sha: str | None = None) -> dict:
    """Evaluate a paired result under the selected gate.

    ``b_sha`` is the summary SHA-256 that arm b's stage-2 (S2-ROUND) or stage-1 (S2-FINAL) policy
    must record. S2-FINAL requires it, S2-ROUND checks it when given (the stage2-round command
    always passes it), and the other gates refuse it.
    """
    if gate not in PAIR_GATES:
        raise GateInputError(f"unknown pair gate {gate!r}")
    if b_sha is None and gate in REQUIRED_PIN_GATES:
        raise GateInputError(f"--b-sha is required for {' and '.join(REQUIRED_PIN_GATES)}")
    if b_sha is not None and gate not in PINNED_GATES:
        raise GateInputError(f"--b-sha applies only to {' and '.join(PINNED_GATES)}")
    arms = {"a": candidate, "b": baseline}
    stage1 = {name: arm["stage1"] for name, arm in arms.items()}
    stage2 = {name: arm.get("stage2") for name, arm in arms.items()}
    final = gate == "S2-FINAL"
    seed = S2_FINAL_SEED if final else R3_SEED
    for name, arm in arms.items():
        if gate == "S2-ROUND" or (gate != "R3" and name == "a"):
            _check_stage2(name, arm, seed)
        else:
            spec = arm["noncombat_player"]
            if not (_is_stage1(spec) and spec.get("arm") == "full" and spec.get("keys") == "on"):
                raise GateInputError(f"--{name} must record a stage1 player with arm=full, keys=on")
            if gate != "R3" and (not isinstance(stage1[name], dict) or stage2[name] is not None):
                raise GateInputError(f"arm {name} must record stage1 provenance")
    if b_sha is not None:
        block = "stage2" if gate == "S2-ROUND" else "stage1"
        recorded = (stage2 if gate == "S2-ROUND" else stage1)["b"].get("policy_summary_sha256")
        if recorded != b_sha:
            raise GateInputError(f"arm b {block}.policy_summary_sha256 {recorded!r} is not the pinned {b_sha!r}")
    if gate == "R3":
        for field in ("path_rules_sha256", "act_elites_sha256"):
            if (stage1["a"] or {}).get(field) != (stage1["b"] or {}).get(field):
                raise GateInputError(f"arm b differs from a in stage1.{field}")
    if gate == "S2-ROUND":
        # Policy summary and rounds identify the checkpoint being compared.
        fields = stage2["a"].keys() | stage2["b"].keys()
        for field in sorted(fields - {"policy_summary_sha256", "round", "policy_round"}):
            if stage2["a"].get(field) != stage2["b"].get(field):
                raise GateInputError(f"arm b differs from a in stage2.{field}")
    shared = check_shared(
        arms, seed=seed, allow_learner_revision_difference=gate in ("R3", "R4"),
        partition="final" if final else "selection",
        panel_name="final-512" if final else "selection-256",
    )
    paired = compare(candidate["rows"], baseline["rows"])
    censoring = {name: censored_count(arm["rows"]) for name, arm in arms.items()}
    margin = censoring["a"]["total"] - censoring["b"]["total"]
    significant_loss = paired["lower"] > paired["higher"] and paired["p"] < R3_ALPHA
    return {
        "gate": gate, "verdict": _verdict(margin, final or not significant_loss), "alpha": R3_ALPHA,
        **({"report_only": True} if final else {}),
        "rank_key": ["floors_reached", "heart_victory"],
        "a_minus_b_censored": margin, "censor_stop_margin": CENSOR_STOP_MARGIN,
        **paired,
        "censoring": censoring,
        "provenance": {
            **shared,
            "stage1": stage1,
            **({"stage2": stage2} if gate != "R3" else {}),
            "identities": {name: arm["identity"] for name, arm in arms.items()},
            "noncombat_player": {name: arm["noncombat_player"] for name, arm in arms.items()},
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r2 = sub.add_parser("r2")
    r2.add_argument("--stage1", nargs="+", required=True)
    r2.add_argument("--heuristic", nargs="+", required=True)
    r2.add_argument("--arm", action="append", default=[], metavar="NAME=DIR,DIR")
    r2.add_argument("--out", type=Path, required=True)
    pair = sub.add_parser("pair")
    pair.add_argument("--a", nargs="+", required=True, help="candidate chunk directories")
    pair.add_argument("--b", nargs="+", required=True, help="baseline chunk directories")
    pair.add_argument("--out", type=Path, required=True)
    pair.add_argument("--gate", choices=PAIR_GATES, default="R3")
    pair.add_argument("--b-sha", help=f"baseline policy summary SHA-256; required for {', '.join(REQUIRED_PIN_GATES)}, "
                                      f"optional for the other gates in {', '.join(PINNED_GATES)}")
    round_gate = sub.add_parser("stage2-round")
    round_gate.add_argument("--candidate", nargs="+", required=True)
    for name in ("previous", "round0"):
        round_gate.add_argument(f"--{name}", nargs="+", required=True)
        round_gate.add_argument(f"--{name}-sha", required=True, help=f"--{name} policy summary SHA-256")
    round_gate.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        if args.command == "pair":
            panel_runs = FINAL_PANEL_RUNS if args.gate == "S2-FINAL" else PANEL_RUNS
            a = load_arm(args.a, "a", pair=True, panel_runs=panel_runs)
            b = load_arm(args.b, "b", pair=True, panel_runs=panel_runs)
            result = evaluate_pair(a, b, gate=args.gate, b_sha=args.b_sha)
        elif args.command == "stage2-round":
            candidate = load_arm(args.candidate, "candidate", pair=True)
            pairs = {}
            for name, dirs, sha in (("previous", args.previous, args.previous_sha),
                                    ("round0", args.round0, args.round0_sha)):
                try:
                    pairs[name] = evaluate_pair(candidate, load_arm(dirs, name, pair=True), gate="S2-ROUND",
                                                b_sha=sha)
                except GateInputError as exc:
                    raise GateInputError(f"--{name}: {exc}") from exc
            verdicts = {pair["verdict"] for pair in pairs.values()}
            result = {"accepted": verdicts == {"PASS"}, "pairs": pairs}
        else:
            extra: dict[str, dict] = {}
            for spec in args.arm:
                name, _, dirs = spec.partition("=")
                if not name or not dirs or name in extra:
                    raise GateInputError(f"bad or duplicate --arm {spec!r}")
                extra[name] = load_arm(dirs.split(","), name)
            result = evaluate(load_arm(args.stage1, "stage1"), load_arm(args.heuristic, "heuristic"), extra)
        mode = "w" if args.command == "r2" else "x"
        with args.out.open(mode) as output:
            output.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    except (GateInputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INPUT
    if args.command == "stage2-round":
        if "STOP" in verdicts:
            return EXIT_STOP
        return EXIT_PASS if result["accepted"] else EXIT_FAIL
    print(f"{result['gate']} {result['verdict']}: higher={result['higher']} lower={result['lower']} "
          f"ties={result['ties']} p={result['p']:.4g}")
    return {"PASS": EXIT_PASS, "FAIL": EXIT_FAIL, "STOP": EXIT_STOP}[result["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
