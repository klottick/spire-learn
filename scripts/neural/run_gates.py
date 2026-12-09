"""Pre-registered paired gates on the selection and final panels.

Paired by run index over the fixed panel. Runs are ranked by
(floors reached, Heart victory); the exact two-sided McNemar test is applied to
the counts of runs the stage-1 arm ranks higher and lower (ties dropped). A
capped (censored) run keeps its floors and is flagged and counted per arm.
Censor reasons are the caps (turn_cap, fight_cap, run_cap) and, from rules epoch
gym-1.2.9 (user Ruling 2), a committed step's fault censors (capacity,
issued_combat_cards, with their detail); any other reason is refused. Every gate
labels its comparison "observed floors" (censored runs keep the floors reached
at the censor) and adds a settled-pair sensitivity that excludes runs censored
in either arm.
Each arm must record one clean learner revision and a clean Gym build. All arms
share the Gym revision. R2 also requires one learner revision across arms.
Every pair gate (``pair`` and ``stage2-round``) refuses arms not played on the
pinned Gym (``gym_contracts.PINNED_CONTRACT``) in its rules epoch (each arm's
``gym_revision`` and ``rules_epoch`` are read before any seed is joined; a
refusal names both epochs), and arms at two learner revisions (Gym v1.2.9
re-pin: every arm of the current epoch is played at one gated revision).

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

Stage 3 adds four ``pair`` modes. Both arms are stage-2 players (argmax) with a
student combat player, on the pinned Gym (``gym_contracts.PINNED_CONTRACT``),
sharing one clean learner revision; every mode keeps the censor stop and adds
``improves`` (higher > lower and p < 0.05).
Checkpoints are pinned by ``provenance.checkpoint.sha256`` and policies by
``stage2.policy_summary_sha256``. A pin flag a mode does not take is refused.
  S3-COMBAT  --a-checkpoint --b-checkpoint --policy-sha: only the checkpoint may
             differ; both arms play the pinned policy. FAIL on a significant loss.
  S3-RUN     --checkpoint --a-policy-sha --b-policy-sha: only the policy SHA and
             stage2.policy_round may differ. FAIL on a significant loss.
  S3-CYCLE   all four of --a/--b-checkpoint and --a/--b-policy-sha: both may
             differ. Report-only.
  S3-FINAL   as S3-CYCLE on final-512 (partition final, seed 2026120701, 512
             paired runs). Report-only.

BOSS-SEARCH (``pair --gate BOSS-SEARCH --checkpoint SHA --policy-sha SHA
--search-config-sha SHA``) compares a hybrid arm a, whose ``full_run_entry`` search
player plays the elite and boss fights, with the same player without search (arm b)
on selection-256. Every stage-3 precondition applies, with the checkpoint and policy
pinned alike for both arms. Every chunk of arm a records ``search_player``,
``search_kinds == ["elite", "boss"]`` and ``search_config_sha256`` equal to the pin;
no chunk of arm b records any ``search_*`` key; the ``search_*`` keys are the only
provenance the arms may differ in. Every run row of arm a carries the producer's
``search_fights`` count and no run row of arm b does. PASS needs a mean per-run floor gain (a - b) of
at least 1.0, higher > lower and p < 0.05; anything else is FAIL. The censor stop
applies. ``--search-config-sha`` is refused on every gate but BOSS-SEARCH, RUN-SEARCH and RUN-SEARCH-FINAL, and
the other gates' pins on BOSS-SEARCH. Every other gate (r2, stage2-round and every other pair
mode) refuses an arm with search-player provenance or ``search_fights`` run rows.

Admitted arms (RUN-SEARCH M1, spec §6). ``pair --a-arm SEQ --b-arm SEQ`` is the alternative to ``--a``/``--b``: each
SEQ names an ``arm`` entry of the canonical native registry (``native_registry.load_admitted_arm``; no command takes a
registry path), rechecked against its host job records, every chunk file read once and checked against its recorded
digest. With them any gate (S2-ROUND for ``boss-init`` included) reads only admitted arms; the two new modes require
them:

  RUN-SEARCH        --a-arm --b-arm --checkpoint --a-policy-sha --b-policy-sha --search-config-sha
                    --alpha {0.025,0.05}, on selection-256 (R3_SEED, 256 runs). Both arms play the pinned S1
                    checkpoint and the pinned search player on elite and boss fights (``_check_search_both``), with
                    every stage-3 precondition; only stage2.policy_summary_sha256 and policy_round differ. PASS needs
                    all of: mean paired floor difference >= 1.0; higher > lower and exact two-sided p < alpha on the
                    signs of the paired floor differences, ties dropped, never broken by a Heart victory
                    (``compare_floor_signs``); Act 3 reached by >= 13 candidate runs; the candidate's Act 1 boss
                    fights (every act-1 boss fight row, escapes and censors included) won at a rate >= 0.53, no
                    entrant failing. Anything else is FAIL. Every p-value and interval on selection-256 is "an
                    operational threshold on a reused panel, descriptive after selection" (#2c).
  RUN-SEARCH-FINAL  the same arms checks and report on final-512 (S2_FINAL_SEED, 512 runs) without --alpha:
                    report-only, PASS unless STOP; paired with --b-arm and --b-policy-sha, one arm with neither
                    (exactly one is an input error).

A censor margin (a minus b) of 3 or more is a STOP over either verdict (#2b); the report shows the observed-floors
and settled-pair results side by side, and per arm the raw counts behind every criterion and the Act 2 bosses
(``act2_bosses``). ``stage2-round`` also takes admitted arms: ``--candidate-arm SEQ --previous-arm SEQ
--round0-arm SEQ --candidate-sha SHA --candidate-round K`` (all five, with the usual ``--previous-sha`` and
``--round0-sha``, and no directories): each arm is loaded under its pin, the candidate arm is neither baseline arm, its
pin neither baseline's, and its admitted policy round is ``--candidate-round``. Without them it is unchanged.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
import random
import re
import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a script (python3.12 /path/to/run_gates.py) from any directory
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from scripts.neural.standard_results import mcnemar_exact  # noqa: E402

R2_SEED = 2026112901
R2_ALPHA = 0.05
R3_SEED = 2026120101
R3_ALPHA = 0.05
S2_FINAL_SEED = 2026120301
PANEL_RUNS = 256
FINAL_PANEL_RUNS = 512
S3_FINAL_SEED = 2026120701
S3_GATES = ("S3-COMBAT", "S3-RUN", "S3-CYCLE", "S3-FINAL")
BOSS_SEARCH = "BOSS-SEARCH"
RUN_SEARCH = "RUN-SEARCH"
RUN_SEARCH_FINAL = "RUN-SEARCH-FINAL"
RUN_SEARCH_GATES = (RUN_SEARCH, RUN_SEARCH_FINAL)
# The pair modes that read chunk directories (``--a``/``--b``, or admitted arms). The RUN-SEARCH modes read only
# admitted arms and are listed apart (``ALL_PAIR_GATES`` holds both).
PAIR_GATES = ("R3", "R4", "S2-ROUND", "S2-FINAL", *S3_GATES, BOSS_SEARCH)
ALL_PAIR_GATES = (*PAIR_GATES, *RUN_SEARCH_GATES)
# Gates whose baseline policy can be pinned by its summary SHA-256 (--b-sha), and those that require it.
PINNED_GATES = ("S2-ROUND", "S2-FINAL")
REQUIRED_PIN_GATES = ("S2-FINAL",)
# Stage-3 pins each mode requires (argparse dest names; the flags use dashes); any other S3 pin is refused.
S3_PINS: dict[str, tuple[str, ...]] = {
    "S3-COMBAT": ("a_checkpoint", "b_checkpoint", "policy_sha"),
    "S3-RUN": ("checkpoint", "a_policy_sha", "b_policy_sha"),
    "S3-CYCLE": ("a_checkpoint", "b_checkpoint", "a_policy_sha", "b_policy_sha"),
    "S3-FINAL": ("a_checkpoint", "b_checkpoint", "a_policy_sha", "b_policy_sha"),
}
S3_PIN_NAMES = ("a_checkpoint", "b_checkpoint", "checkpoint", "policy_sha", "a_policy_sha", "b_policy_sha")
# BOSS-SEARCH plays one checkpoint and one policy in both arms and pins arm a's search teacher config.
BOSS_SEARCH_PINS = ("checkpoint", "policy_sha", "search_config_sha")
BOSS_SEARCH_KINDS = ["elite", "boss"]
BOSS_SEARCH_MIN_MEAN = 1.0
# RUN-SEARCH (spec §6) compares two admitted arms that both play the pinned search player on elite and boss fights
# with different policies; RUN-SEARCH-FINAL reports the same on final-512 (paired, or one arm). Pre-registered.
RUN_SEARCH_PINS = ("checkpoint", "a_policy_sha", "b_policy_sha", "search_config_sha", "alpha")
RUN_SEARCH_FINAL_PINS = ("checkpoint", "a_policy_sha", "b_policy_sha", "search_config_sha")
RUN_SEARCH_ALPHAS = ("0.025", "0.05")
RUN_SEARCH_MIN_MEAN = 1.0
RUN_SEARCH_MIN_ACT3 = 13
RUN_SEARCH_MIN_ACT1_BOSS = 0.53
# The panel (name, research seed, runs) each new mode reads; consulted only for RUN-SEARCH and RUN-SEARCH-FINAL.
GATE_PANEL: dict[str, tuple[str, int, int]] = {RUN_SEARCH: ("selection-256", R3_SEED, 256),
                                                RUN_SEARCH_FINAL: ("final-512", S2_FINAL_SEED, 512)}
# Ruling #2c: how every p-value and interval on selection-256 is worded.
SELECTION_WORDING = "an operational threshold on a reused panel, descriptive after selection"
# The pins each pin-taking mode requires; every pin a mode does not list is refused.
GATE_PINS: dict[str, tuple[str, ...]] = {**S3_PINS, BOSS_SEARCH: BOSS_SEARCH_PINS, RUN_SEARCH: RUN_SEARCH_PINS,
                                         RUN_SEARCH_FINAL: RUN_SEARCH_FINAL_PINS}
PIN_NAMES = (*S3_PIN_NAMES, "search_config_sha", "alpha")
# The search-player provenance ``full_run_entry`` records with --search-player (and only then).
SEARCH_PROVENANCE = ("search_player", "search_kinds", "search_config_sha256", "search_teacher_config",
                     "search_teachers_sha256", "search_calibrated")
# The run-row marker ``full_run_entry`` writes on every run of a search-player chunk (zero included), and only then.
SEARCH_ROW_MARKER = "search_fights"
# Report-only stage-3 modes never FAIL (the censor stop still applies).
S3_REPORT_ONLY = ("S3-CYCLE", "S3-FINAL")
# The combat identity: the only provenance key a mode with a checkpoint difference may differ in.
S3_COMBAT_IDENTITY = ("checkpoint",)
# Stage-3 modes compare every ``full_run_entry`` provenance field that affects play. Left out: per-chunk bookkeeping
# (runs, run_seeds, records, gpu_seconds, parallel), the learner (its revision and dirty state are checked through the
# identity), and the policy (noncombat_player holds a path; the stage2 block is compared under the mode's own rule).
S3_NOT_PLAY = ("learner", "runs", "run_seeds", "records", "gpu_seconds", "parallel", "noncombat_player", "stage1",
               "stage2")
# Student fields that are file locations, not play; and those that identify the trained run (with the training
# config hash), which may differ only where the checkpoint may.
S3_STUDENT_PATHS = ("checkpoint", "training_output")
S3_STUDENT_RUN = ("training_summary_sha256", "chosen_name", "chosen_step", "final_step", "tied_steps")
S3_REQUIRED_PROVENANCE = ("schema", "capacity_preset", "compact_fingerprint", "combat_view_fingerprint", "gym_build",
                          "panel", "priority", "student", "thread_pin", "smoke")
FULL_RUN_SCHEMA = "spire-learn-full-run-v1"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261129
CENSOR_STOP_MARGIN = 3
EXIT_PASS, EXIT_INPUT, EXIT_FAIL, EXIT_STOP = 0, 2, 5, 6


class GateInputError(ValueError):
    pass


def rank_key(row: dict) -> tuple[int, int]:
    """Floors reached, then Heart victory."""
    return (int(row["floors_reached"]), int(bool(row["heart_victory"])))


def floor_key(row: dict) -> tuple[int]:
    """Floors reached alone: the RUN-SEARCH sign test (ruling #2a) never breaks a floor tie by a Heart victory."""
    return (int(row["floors_reached"]),)


def compare(a_rows: list[dict], b_rows: list[dict], *, key=rank_key) -> dict:
    """Pair by ``index``; ``higher`` counts runs where side a ranks above side b (by ``key``)."""
    a, b = _by_index(a_rows, "a"), _by_index(b_rows, "b")
    if set(a) != set(b):
        raise GateInputError("the two sides must cover the same run indices")
    for index in sorted(a):
        if a[index]["seed"] != b[index]["seed"]:
            raise GateInputError(f"run {index}: seeds differ between the two sides")
    higher = lower = ties = 0
    diffs: list[int] = []
    for index in sorted(a):
        ka, kb = key(a[index]), key(b[index])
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


def compare_floor_signs(a_rows: list[dict], b_rows: list[dict]) -> dict:
    """The RUN-SEARCH primary test (spec §6, ruling #2a): runs paired by index (and seed), the sign of each paired
    floor difference, ties dropped (a Heart victory never breaks one), and the exact two-sided sign test on the
    higher and lower counts. Adds ``floor_diff_sum``, so the mean criterion is decided exactly."""
    result = compare(a_rows, b_rows, key=floor_key)
    a, b = _by_index(a_rows, "a"), _by_index(b_rows, "b")
    result["floor_diff_sum"] = sum(int(a[index]["floors_reached"]) - int(b[index]["floors_reached"]) for index in a)
    return result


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


def cluster_bootstrap_ci(diffs: list[float], labels: list[str], *, resamples: int,
                         seed: int) -> tuple[float, float, float]:
    """(point, low, high) of a case-weighted mean, resampling clusters (``labels``, aligned with ``diffs``).

    The point is the mean over cases. The distinct labels, sorted lexicographically, are the clusters; one
    ``random.Random(seed)`` stream draws as many cluster ids as there are clusters per resample, uniformly with
    replacement. A resample's statistic is the drawn clusters' summed diffs over their summed case counts, counting
    multiplicity (cases are weighted, not clusters). The bounds are the sorted statistics at indices
    ``int(0.025 * resamples)`` and ``int(0.975 * resamples) - 1``, as in ``bootstrap_mean_ci``.
    """
    if len(diffs) != len(labels):
        raise ValueError("cluster_bootstrap_ci needs one label per diff")
    if not diffs:
        raise ValueError("cluster_bootstrap_ci needs at least one case")
    if type(resamples) is not int or resamples < 1:
        raise ValueError("cluster_bootstrap_ci needs a positive resample count")
    if not all(isinstance(label, str) for label in labels):
        raise ValueError("cluster labels must be strings (they are sorted lexicographically)")
    clusters = sorted(set(labels))
    sums = dict.fromkeys(clusters, 0)
    counts = dict.fromkeys(clusters, 0)
    for diff, label in zip(diffs, labels):
        sums[label] += diff
        counts[label] += 1
    cluster_sums = [sums[label] for label in clusters]
    cluster_counts = [counts[label] for label in clusters]
    k = len(clusters)
    rng = random.Random(seed)
    stats = []
    for _ in range(resamples):
        drawn = [rng.randrange(k) for _ in range(k)]
        stats.append(sum(cluster_sums[i] for i in drawn) / sum(cluster_counts[i] for i in drawn))
    stats.sort()
    return sum(diffs) / len(diffs), stats[int(0.025 * resamples)], stats[int(0.975 * resamples) - 1]


# Both reason sets: the harness caps, and (user Ruling 2, gym-1.2.9) a committed live step's fault censors. Stdlib
# copies of ``censor.CAP_CENSOR_REASONS`` and ``censor.FAULT_CENSOR_REASONS``: r2 runs with only the repo root
# on PYTHONPATH (no ``src``), so the paths it reads import nothing from ``spire_learn``; test_run_gates checks the
# copies stay equal.
CAP_CENSOR_REASONS = ("turn_cap", "fight_cap", "run_cap")
FAULT_CENSOR_REASONS = ("capacity", "issued_combat_cards")
OBSERVED_FLOORS = "observed floors"


_DETAIL_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z", re.ASCII)


def _detail_key(reason: str, detail: object) -> str:
    """``censor.detail_key`` (a stdlib copy with the same rejections; r2 reads it without ``src`` on the path, and
    only the pair gates import ``spire_learn``, lazily): ``capacity:<group>`` or ``issued_combat_cards`` for a
    well-formed fault-censor detail. A group must be an ASCII identifier of at most 64 characters, ``required`` must
    exceed ``capacity`` and ``attempted`` must exceed ``limit`` (exact non-negative ints)."""
    def count(value):
        return type(value) is int and value >= 0
    if isinstance(detail, dict):
        group, required, capacity = detail.get("group"), detail.get("required"), detail.get("capacity")
        if (reason == "capacity" and isinstance(group, str) and _DETAIL_IDENTIFIER.fullmatch(group) is not None
                and count(required) and count(capacity) and required > capacity):
            return f"capacity:{group}"
        limit, attempted = detail.get("limit"), detail.get("attempted")
        if (reason == "issued_combat_cards" and detail.get("counter") == reason and count(limit)
                and count(attempted) and attempted > limit):
            return reason
    raise ValueError(f"{reason} censor detail is malformed")


def censored_count(rows: list[dict]) -> dict:
    """Censored runs per reason; ``by_detail`` counts the fault censors by ``capacity:<group>`` or
    ``issued_combat_cards``. A reason outside both sets, or a fault censor without its detail, is refused."""
    reasons: dict[str, int] = {}
    details: dict[str, int] = {}
    for row in rows:
        if row["censored"]:
            key = str(row["censor_reason"])
            if key not in CAP_CENSOR_REASONS + FAULT_CENSOR_REASONS:
                raise GateInputError(f"run {row.get('index')}: unknown censor reason {key!r}")
            reasons[key] = reasons.get(key, 0) + 1
            if key in FAULT_CENSOR_REASONS:
                try:
                    detail = _detail_key(key, row.get("censor_detail"))
                except ValueError:
                    raise GateInputError(f"run {row.get('index')}: {key} censor without its detail") from None
                details[detail] = details.get(detail, 0) + 1
    return {"total": sum(reasons.values()), "by_reason": dict(sorted(reasons.items())),
            "cap_total": sum(reasons.get(key, 0) for key in CAP_CENSOR_REASONS),
            "fault_total": sum(reasons.get(key, 0) for key in FAULT_CENSOR_REASONS),
            "by_detail": dict(sorted(details.items()))}


def settled_sensitivity(a_rows: list[dict], b_rows: list[dict]) -> dict:
    """``compare`` over the settled pairs only: runs censored in either arm are excluded (counted in
    ``excluded_censored``). The main comparison keeps every run's observed floors."""
    a, b = _by_index(a_rows, "a"), _by_index(b_rows, "b")
    censored = {index for index in set(a) | set(b)
                if a.get(index, {}).get("censored") or b.get(index, {}).get("censored")}
    result = compare([row for index, row in a.items() if index not in censored],
                     [row for index, row in b.items() if index not in censored])
    return {**result, "excluded_censored": len(censored)}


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

    def chunks():
        for d in dirs:
            root = Path(d)
            try:
                summary = json.loads((root / "summary.json").read_text())
            except OSError as exc:
                raise GateInputError(f"arm {name}: {d} has no readable summary.json ({exc.strerror})") from exc
            except ValueError as exc:
                raise GateInputError(f"arm {name}: {d}/summary.json is not valid JSON") from exc
            yield d, summary, lambda root=root: [json.loads(line) for line in (root / "runs.jsonl").read_text()
                                                 .splitlines() if line.strip()]
    return _arm_from_chunks(chunks(), name, pair=pair, panel_runs=panel_runs)


def _arm_from_chunks(chunks, name: str, *, pair: bool, panel_runs: int) -> dict:
    """``load_arm``'s checks over ``(chunk name, summary, read_rows)`` triples, each chunk checked before the next is
    taken: the chunk directories read from disk, or an admitted arm's verified chunks (``load_admitted``)."""
    rows: list[dict] = []
    provenances: list[tuple[str, dict]] = []
    identity = noncombat = stage1 = stage2 = None
    for d, summary, read_rows in chunks:
        try:
            chunk_identity = _identity(summary, pair=pair)
            chunk_noncombat = summary["provenance"]["noncombat_player"]
            chunk_stage1 = summary["provenance"].get("stage1")
            chunk_stage2 = summary["provenance"].get("stage2")
            rows.extend(read_rows())
            provenances.append((d, dict(summary["provenance"])))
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
    for row in rows:
        if not isinstance(row, dict) or type(row.get("index")) is not int:
            raise GateInputError(f"arm {name}: a run row is not an object with an integer index")
    indices = sorted(row["index"] for row in rows)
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
            "stage1": stage1, "stage2": stage2, "provenances": provenances}


def load_admitted(seq: int, name: str, *, panel: str, policy_sha: str | None, panel_runs: int) -> dict:
    """One admitted arm (``native_registry.load_admitted_arm``: the canonical registry only, its chain verified, the
    entry rechecked against its host job records, each chunk file read once and checked against its digest, the
    spec §6 completeness rules), shaped as ``load_arm`` shapes chunk directories, plus its ``fights`` (by run index)
    and its ``admitted`` entry. ``policy_sha`` pins the arm's policy (None only where the mode pins none)."""
    from scripts.neural import native_registry

    try:
        evidence = native_registry.load_admitted_arm(seq, panel=panel, policy_sha=policy_sha)
    except native_registry.AdmissionRefused as error:
        raise GateInputError(f"arm {name} (registry seq {seq}): {error}") from None
    arm = _arm_from_chunks(((directory, summary, lambda rows=rows: [dict(row) for row in rows])
                            for directory, summary, rows in evidence.chunks), name, pair=True, panel_runs=panel_runs)
    by_index = {row["index"]: row for row in arm["rows"]}
    arm["fights"] = {index: [dict(row) for row in evidence.fights.get(index, ())] for index in by_index}
    arm["admitted"] = {"seq": evidence.seq, "panel": evidence.panel, "policy_sha256": evidence.policy_sha256,
                       "policy_round": evidence.policy_round, "search_identity": evidence.search_identity,
                       "revision": evidence.revision, "jobs": list(evidence.jobs)}
    return arm


def _refuse_search(arms: dict[str, dict], gate: str) -> None:
    """Only BOSS-SEARCH (and the RUN-SEARCH modes, through their own dispatch) compares a search player: every other
    gate refuses an arm whose chunks record one, in the summary's provenance or in the run rows."""
    for name, arm in arms.items():
        for directory, provenance in arm["provenances"]:
            keys = sorted(key for key in provenance if key.startswith("search_"))
            if keys:
                raise GateInputError(f"arm {name}: {directory} records search provenance {keys}; {gate} does not "
                                     f"compare a search player (only {BOSS_SEARCH} does)")
        marked = sorted(row["index"] for row in arm["rows"] if SEARCH_ROW_MARKER in row)
        if marked:
            raise GateInputError(f"arm {name}: {len(marked)} run rows (first index {marked[0]}) record "
                                 f"{SEARCH_ROW_MARKER!r}; {gate} does not compare a search player "
                                 f"(only {BOSS_SEARCH} does)")


def check_shared(arms: dict[str, dict], *, seed: int = R2_SEED,
                 partition: str = "selection", panel_name: str = "selection-256",
                 allow_differences: tuple[str, ...] = ()) -> dict:
    """The arms' shared identity (one learner revision included); keys allowed to differ are left out of the result."""
    names = list(arms)
    first = arms[names[0]]["identity"]
    if allow_differences:
        first = {k: v for k, v in first.items() if k not in allow_differences}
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
    _refuse_search(arms, "R2")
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
        **cmp_main, "floors": OBSERVED_FLOORS,
        "settled_sensitivity": settled_sensitivity(stage1["rows"], heuristic["rows"]),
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


def evaluate_pair(candidate: dict, baseline: dict, *, gate: str = "R3", b_sha: str | None = None,
                  pins: dict[str, str | None] | None = None) -> dict:
    """Evaluate a paired result under the selected gate.

    ``b_sha`` is the summary SHA-256 that arm b's stage-2 (S2-ROUND) or stage-1 (S2-FINAL) policy
    must record. S2-FINAL requires it, S2-ROUND checks it when given (the stage2-round command
    always passes it), and the other gates refuse it. ``pins`` holds the stage-3, BOSS-SEARCH and RUN-SEARCH pins
    (``GATE_PINS``); only those modes take them. ``baseline`` is None only for a one-arm RUN-SEARCH-FINAL.
    """
    if gate not in ALL_PAIR_GATES:
        raise GateInputError(f"unknown pair gate {gate!r}")
    if baseline is None and gate != RUN_SEARCH_FINAL:
        raise GateInputError(f"{gate} compares two arms: arm b is required")
    arms = {"a": candidate} if baseline is None else {"a": candidate, "b": baseline}
    _require_pinned_gym(arms)
    if gate not in (BOSS_SEARCH, *RUN_SEARCH_GATES):
        _refuse_search(arms, gate)
    given = {name: value for name, value in (pins or {}).items() if value is not None}
    unknown = sorted(set(given) - set(PIN_NAMES))
    if unknown:
        raise GateInputError(f"unknown pins {unknown}")
    if gate in GATE_PINS:
        if b_sha is not None:
            raise GateInputError(f"--b-sha applies only to {' and '.join(PINNED_GATES)}")
        if gate == BOSS_SEARCH:
            return _evaluate_boss_search(candidate, baseline, given)
        if gate in RUN_SEARCH_GATES:
            return _evaluate_run_search(candidate, baseline, gate, given)
        return _evaluate_s3(candidate, baseline, gate, given)
    if given:
        raise GateInputError(f"{', '.join(_flag(name) for name in sorted(given))} apply only to "
                             f"{', '.join(GATE_PINS)}")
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
        arms, seed=seed, partition="final" if final else "selection",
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
        **paired, "floors": OBSERVED_FLOORS,
        "settled_sensitivity": settled_sensitivity(candidate["rows"], baseline["rows"]),
        "censoring": censoring,
        "provenance": {
            **shared,
            "stage1": stage1,
            **({"stage2": stage2} if gate != "R3" else {}),
            "identities": {name: arm["identity"] for name, arm in arms.items()},
            "noncombat_player": {name: arm["noncombat_player"] for name, arm in arms.items()},
        },
    }


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def _gym_pinned() -> tuple[str, ...]:
    """The pinned Gym's revisions (gym_contracts' pin registry); arms played on any other build are refused."""
    from spire_learn.neural.gym_contracts import pinned_revisions

    return pinned_revisions()


def _require_pinned_gym(arms: dict[str, dict]) -> None:
    """Every pair gate compares arms played on the pinned Gym, in its rules epoch, only; an archived epoch's arms are
    refused, and the refusal names both epochs. Read from each arm's identity, before any seed is joined."""
    from spire_learn.neural.gym_contracts import PINNED_CONTRACT, EpochMismatchError, epoch_of_revision, require_epoch

    pinned_epoch = PINNED_CONTRACT.rules_epoch
    for name, arm in arms.items():
        revision = arm["identity"].get("gym_revision")
        if revision not in _gym_pinned():
            try:
                epoch = f"rules epoch {epoch_of_revision(revision)}"
            except ValueError:
                epoch = "an unregistered Gym"
            raise GateInputError(f"arm {name} was played on Gym {revision!r} ({epoch}), not the pinned Gym "
                                 f"({', '.join(_gym_pinned())}, rules epoch {pinned_epoch})")
        try:
            require_epoch(arm["identity"].get("rules_epoch"), pinned_epoch,
                          what=f"arm {name} (provenance.rules_epoch)")
        except EpochMismatchError as error:
            raise GateInputError(str(error)) from None


def _play_identity(provenance: dict, *, combat_may_differ: bool, search_may_differ: bool = False) -> dict:
    """The chunk's gameplay-relevant provenance, without the fields the mode may let differ."""
    skip = S3_NOT_PLAY + (SEARCH_PROVENANCE if search_may_differ else ())
    play = {key: value for key, value in provenance.items() if key not in skip}
    student = {key: value for key, value in (play.get("student") or {}).items() if key not in S3_STUDENT_PATHS}
    if combat_may_differ:
        play.pop("checkpoint", None)
        student = {key: value for key, value in student.items() if key not in S3_STUDENT_RUN}
        identity = dict(student.get("identity") or {})
        identity["config_hashes"] = {key: value for key, value in (identity.get("config_hashes") or {}).items()
                                     if key != "distill"}
        student["identity"] = identity
    play["student"] = student
    return play


def _validate_s3_provenance(name: str, directory: str, provenance: dict) -> None:
    """The shape of every provenance field the S3 checks read (a malformed chunk is an input error, exit 2)."""
    from scripts.neural import full_run_entry as full

    missing = [key for key in S3_REQUIRED_PROVENANCE if key not in provenance]
    if missing or provenance["schema"] != FULL_RUN_SCHEMA or provenance["smoke"] is not False:
        raise GateInputError(f"arm {name}: {directory} is not a full-run panel chunk "
                             f"(missing {missing}, schema {provenance.get('schema')!r}, "
                             f"smoke {provenance.get('smoke')!r})")
    student = provenance["student"]
    identity = student.get("identity") if isinstance(student, dict) else None
    if not isinstance(identity, dict) or not isinstance(identity.get("config_hashes"), dict):
        raise GateInputError(f"arm {name}: {directory} student provenance must be an object with an identity "
                             "object holding a config_hashes object")
    character = provenance.get("character")
    if not isinstance(character, str) or character not in full.CHARACTERS:
        raise GateInputError(f"arm {name}: {directory} records an unknown character {character!r}")


def _check_s3_play(arms: dict[str, dict], panel_name: str, *, combat_may_differ: bool,
                   search_may_differ: bool = False) -> None:
    """Every chunk of both arms: the producer's play provenance, the named panel's identity and per-index seeds.

    Within an arm every play field, the search-player keys included, must agree; ``search_may_differ`` lets
    only the across-arm comparison leave the search-player keys out.
    """
    from scripts.neural import full_run_entry as full

    reference = None
    for name, arm in arms.items():
        first = None
        for directory, provenance in arm["provenances"]:
            _validate_s3_provenance(name, directory, provenance)
            play = _play_identity(provenance, combat_may_differ=False)
            if first is None:
                first = play
            elif play != first:
                diff = sorted(key for key in first.keys() | play.keys() if first.get(key) != play.get(key))
                raise GateInputError(f"arm {name}: chunk {directory} differs from the arm's first chunk in {diff}")
        play = _play_identity(arm["provenances"][0][1], combat_may_differ=combat_may_differ,
                              search_may_differ=search_may_differ)
        if reference is None:
            reference = play
        elif play != reference:
            diff = sorted(key for key in reference.keys() | play.keys() if reference.get(key) != play.get(key))
            raise GateInputError(f"arm {name} differs from a in provenance {diff}")
        character = arm["identity"]["character"]
        try:  # the producer's own derivation; a lookup it refuses is an input error
            expected_panel = full.panel_identity(panel_name, character)
            expected = {row["index"]: full.run_seed(row["index"], panel=panel_name, character=character)
                        for row in arm["rows"]}
        except (ValueError, TypeError, KeyError) as exc:
            raise GateInputError(f"arm {name}: cannot derive {panel_name}'s identity and seeds ({exc})") from exc
        if arm["identity"]["panel_identity"] != expected_panel:
            raise GateInputError(f"arm {name}: panel identity {arm['identity']['panel_identity']!r} is not "
                                 f"{panel_name}'s {expected_panel}")
        for row in arm["rows"]:
            if row["seed"] != expected[row["index"]]:
                raise GateInputError(f"arm {name}: run {row['index']} seed is not {panel_name}'s seed for that index")


def _check_stage3_pair(candidate: dict, baseline: dict, gate: str, pins: dict[str, str], *,
                       search_may_differ: bool = False) -> tuple[dict, dict, dict]:
    """The stage-3 preconditions: both arms stage-2 (argmax) with a student, pinned, on the pinned Gym at one clean
    learner revision, with the same play provenance. Returns the shared identity, the stage2 blocks and the paired
    compare."""
    required = GATE_PINS[gate]
    extra = sorted(set(pins) - set(required))
    if extra:
        raise GateInputError(f"{gate} does not take {', '.join(_flag(name) for name in extra)}")
    missing = [name for name in required if name not in pins]
    if missing:
        raise GateInputError(f"{gate} requires {', '.join(_flag(name) for name in missing)}")
    final = gate == "S3-FINAL"
    seed = S3_FINAL_SEED if final else R3_SEED
    runs = FINAL_PANEL_RUNS if final else PANEL_RUNS
    arms = {"a": candidate, "b": baseline}
    for name, arm in arms.items():
        _check_stage2(name, arm, seed)
        identity = arm["identity"]
        if identity["combat_player"] != "student":
            raise GateInputError(f"arm {name} must record a student combat player "
                                 f"(got {identity['combat_player']!r})")
        if len(arm["rows"]) != runs:
            raise GateInputError(f"{gate} requires {runs} paired runs (arm {name} has {len(arm['rows'])})")
    checkpoint_pins = ({"a": pins["checkpoint"], "b": pins["checkpoint"]} if "checkpoint" in pins
                       else {"a": pins["a_checkpoint"], "b": pins["b_checkpoint"]})
    policy_pins = ({"a": pins["policy_sha"], "b": pins["policy_sha"]} if "policy_sha" in pins
                   else {"a": pins["a_policy_sha"], "b": pins["b_policy_sha"]})
    stage2 = {name: arm["stage2"] for name, arm in arms.items()}
    for name, arm in arms.items():
        recorded = arm["identity"]["checkpoint"]
        sha = recorded.get("sha256") if isinstance(recorded, dict) else None
        if sha != checkpoint_pins[name]:
            raise GateInputError(f"arm {name} checkpoint.sha256 {sha!r} is not the pinned {checkpoint_pins[name]!r}")
        recorded = stage2[name].get("policy_summary_sha256")
        if recorded != policy_pins[name]:
            raise GateInputError(f"arm {name} stage2.policy_summary_sha256 {recorded!r} is not the pinned "
                                 f"{policy_pins[name]!r}")
    # The policy identity (summary SHA and its training round) may differ only where the policy pins differ.
    policy_may_differ = "policy_sha" not in pins
    exempt = {"policy_summary_sha256", "policy_round"} if policy_may_differ else set()
    for field in sorted((stage2["a"].keys() | stage2["b"].keys()) - exempt):
        if stage2["a"].get(field) != stage2["b"].get(field):
            raise GateInputError(f"arm b differs from a in stage2.{field}")
    combat_may_differ = "checkpoint" not in pins
    panel_name = "final-512" if final else "selection-256"
    shared = check_shared(
        arms, seed=seed, partition="final" if final else "selection", panel_name=panel_name,
        allow_differences=S3_COMBAT_IDENTITY if combat_may_differ else (),
    )
    _check_s3_play(arms, panel_name, combat_may_differ=combat_may_differ, search_may_differ=search_may_differ)
    paired = compare(candidate["rows"], baseline["rows"])
    if paired["n"] != runs:
        raise GateInputError(f"{gate} requires {runs} paired runs (got {paired['n']})")
    return shared, stage2, paired


def _evaluate_s3(candidate: dict, baseline: dict, gate: str, pins: dict[str, str]) -> dict:
    """A stage-3 pair: both arms stage-2 (argmax) with a student, pinned, on the pinned Gym at one clean learner
    revision."""
    shared, stage2, paired = _check_stage3_pair(candidate, baseline, gate, pins)
    arms = {"a": candidate, "b": baseline}
    censoring = {name: censored_count(arm["rows"]) for name, arm in arms.items()}
    margin = censoring["a"]["total"] - censoring["b"]["total"]
    report_only = gate in S3_REPORT_ONLY
    significant_loss = paired["lower"] > paired["higher"] and paired["p"] < R3_ALPHA
    return {
        "gate": gate, "verdict": _verdict(margin, report_only or not significant_loss), "alpha": R3_ALPHA,
        **({"report_only": True} if report_only else {}),
        "improves": paired["higher"] > paired["lower"] and paired["p"] < R3_ALPHA,
        "pins": dict(sorted(pins.items())),
        "rank_key": ["floors_reached", "heart_victory"],
        "a_minus_b_censored": margin, "censor_stop_margin": CENSOR_STOP_MARGIN,
        **paired, "floors": OBSERVED_FLOORS,
        "settled_sensitivity": settled_sensitivity(candidate["rows"], baseline["rows"]),
        "censoring": censoring,
        "provenance": {
            **shared,
            "stage2": stage2,
            "identities": {name: arm["identity"] for name, arm in arms.items()},
            "noncombat_player": {name: arm["noncombat_player"] for name, arm in arms.items()},
        },
    }


def _check_search(arms: dict[str, dict], config_sha: str) -> dict:
    """Every chunk of arm a records the pinned search player on elite and boss fights; no chunk of b records one.
    Likewise every run row of a carries the producer's ``search_fights`` count and no run row of b does.

    Returns arm a's search provenance (the within-arm play check makes it the same in every chunk)."""
    for directory, provenance in arms["a"]["provenances"]:
        player = provenance.get("search_player")
        if not isinstance(player, str) or not player.startswith("teacher:"):
            raise GateInputError(f"arm a: {directory} records no teacher search_player (got {player!r})")
        if provenance.get("search_kinds") != BOSS_SEARCH_KINDS:
            raise GateInputError(f"arm a: {directory} search_kinds {provenance.get('search_kinds')!r} is not "
                                 f"{BOSS_SEARCH_KINDS!r}")
        if provenance.get("search_config_sha256") != config_sha:
            raise GateInputError(f"arm a: {directory} search_config_sha256 {provenance.get('search_config_sha256')!r} "
                                 f"is not the pinned {config_sha!r}")
    for directory, provenance in arms["b"]["provenances"]:
        keys = sorted(key for key in provenance if key.startswith("search_"))
        if keys:
            raise GateInputError(f"arm b: {directory} records search provenance {keys}; the baseline plays no search")
    # The rows must come from the player the summaries record: the producer marks every search-player run.
    for row in arms["a"]["rows"]:
        count = row.get(SEARCH_ROW_MARKER)
        if type(count) is not int or count < 0:
            raise GateInputError(f"arm a: run {row['index']} lacks a {SEARCH_ROW_MARKER!r} count (got {count!r}); "
                                 "its row was not played by the search player its summary records")
    for row in arms["b"]["rows"]:
        if SEARCH_ROW_MARKER in row:
            raise GateInputError(f"arm b: run {row['index']} records {SEARCH_ROW_MARKER!r}; the baseline plays "
                                 "no search")
    first = arms["a"]["provenances"][0][1]
    return {key: first.get(key) for key in SEARCH_PROVENANCE}


def _evaluate_boss_search(candidate: dict, baseline: dict, pins: dict[str, str]) -> dict:
    """BOSS-SEARCH: arm a's search player on elite and boss fights against the same S1 player without it."""
    arms = {"a": candidate, "b": baseline}
    shared, stage2, paired = _check_stage3_pair(candidate, baseline, BOSS_SEARCH, pins, search_may_differ=True)
    search = _check_search(arms, pins["search_config_sha"])
    censoring = {name: censored_count(arm["rows"]) for name, arm in arms.items()}
    margin = censoring["a"]["total"] - censoring["b"]["total"]
    material = (paired["mean_floor_diff"] >= BOSS_SEARCH_MIN_MEAN and paired["higher"] > paired["lower"]
                and paired["p"] < R3_ALPHA)
    return {
        "gate": BOSS_SEARCH, "verdict": _verdict(margin, material), "alpha": R3_ALPHA,
        "min_mean_floor_diff": BOSS_SEARCH_MIN_MEAN,
        "pins": dict(sorted(pins.items())),
        "rank_key": ["floors_reached", "heart_victory"],
        "a_minus_b_censored": margin, "censor_stop_margin": CENSOR_STOP_MARGIN,
        **paired, "floors": OBSERVED_FLOORS,
        "settled_sensitivity": settled_sensitivity(candidate["rows"], baseline["rows"]),
        "mean_floors": {name: sum(row["floors_reached"] for row in arm["rows"]) / len(arm["rows"])
                        for name, arm in arms.items()},
        "heart_victory": {name: sum(row["heart_victory"] for row in arm["rows"]) for name, arm in arms.items()},
        "censoring": censoring,
        "provenance": {
            **shared,
            "search": search,
            "stage2": stage2,
            "identities": {name: arm["identity"] for name, arm in arms.items()},
            "noncombat_player": {name: arm["noncombat_player"] for name, arm in arms.items()},
        },
    }


def _check_search_both(arms: dict[str, dict], config_sha: str) -> dict:
    """RUN-SEARCH and RUN-SEARCH-FINAL: every chunk of every arm records the teacher search player on elite and boss
    fights with the pinned search config, every run row carries the producer's ``search_fights`` count, and every arm
    records the same search provenance. Returns it."""
    reference = None
    for name, arm in arms.items():
        for directory, provenance in arm["provenances"]:
            player = provenance.get("search_player")
            if not isinstance(player, str) or not player.startswith("teacher:"):
                raise GateInputError(f"arm {name}: {directory} records no teacher search_player (got {player!r}); "
                                     "both arms of a RUN-SEARCH gate play the search player")
            if provenance.get("search_kinds") != BOSS_SEARCH_KINDS:
                raise GateInputError(f"arm {name}: {directory} search_kinds {provenance.get('search_kinds')!r} is not "
                                     f"{BOSS_SEARCH_KINDS!r}")
            if provenance.get("search_config_sha256") != config_sha:
                raise GateInputError(f"arm {name}: {directory} search_config_sha256 "
                                     f"{provenance.get('search_config_sha256')!r} is not the pinned {config_sha!r}")
            search = {key: provenance.get(key) for key in SEARCH_PROVENANCE}
            if reference is None:
                reference = search
            elif search != reference:
                diff = sorted(key for key in SEARCH_PROVENANCE if search[key] != reference[key])
                raise GateInputError(f"arm {name}: {directory} search provenance differs from arm a's in {diff}")
        for row in arm["rows"]:
            count = row.get(SEARCH_ROW_MARKER)
            if type(count) is not int or count < 0:
                raise GateInputError(f"arm {name}: run {row['index']} lacks a {SEARCH_ROW_MARKER!r} count (got "
                                     f"{count!r}); its row was not played by the search player its summary records")
    return reference


def _is_act(row: dict, act: int) -> bool:
    return type(row.get("act")) is int and row["act"] == act


def act1_boss(rows: list[dict], fights: dict) -> dict:
    """The Act 1 boss criterion's counts (spec §6): ``entered`` counts every ``act == 1``, ``kind == "boss"`` fight row,
    escapes and censors included; ``won`` those with outcome ``victory``. No entrant fails the criterion."""
    entered = won = 0
    for row in rows:
        for fight in fights.get(row["index"], ()):
            if _is_act(fight, 1) and fight.get("kind") == "boss":
                entered += 1
                won += fight.get("outcome") == "victory"
    return {"won": won, "entered": entered, "rate": won / entered if entered else None,
            "threshold": RUN_SEARCH_MIN_ACT1_BOSS,
            "pass": entered > 0 and Fraction(won, entered) >= Fraction(str(RUN_SEARCH_MIN_ACT1_BOSS))}


def act2_bosses(rows: list[dict], fights: dict) -> dict:
    """Act 2 bosses, reported for each arm (spec §6): ``assigned`` counts the runs that reached Act 2 by their public
    ``act_bosses["2"]`` (``"unknown"`` without one); each Act 2 boss fight that settled is attributed by its settled
    ``encounter`` (wins, losses and other outcomes; ``"unknown"`` when it records none), and counted ``unmatched``
    when it records none or not its run's assignment; a censored fight (``outcome == "censored"``) settles no
    encounter and is counted under ``censored``. A malformed assignment or encounter (not text) is an input error."""
    assigned: Counter = Counter()
    bosses: dict[str, dict] = {}
    censored = unmatched = 0
    for row in rows:
        bosses_seen = row.get("act_bosses")
        if bosses_seen is not None and not isinstance(bosses_seen, dict):
            raise GateInputError(f"run {row.get('index')}: act_bosses is not an object")
        assignment = (bosses_seen or {}).get("2")
        if assignment is not None and type(assignment) is not str:
            raise GateInputError(f"run {row.get('index')}: its Act 2 assignment {assignment!r} is not a boss id")
        assignment = assignment or "unknown"
        if type(row.get("act_reached")) is int and row["act_reached"] >= 2:
            assigned[assignment] += 1
        for fight in fights.get(row["index"], ()):
            if not (_is_act(fight, 2) and fight.get("kind") == "boss"):
                continue
            if fight.get("outcome") == "censored":
                censored += 1
                continue
            encounter = fight.get("encounter")
            if encounter is not None and type(encounter) is not str:
                raise GateInputError(f"run {row.get('index')}: an Act 2 boss encounter {encounter!r} is not text")
            missing = encounter is None  # unattributable: always unmatched, even against an unknown assignment
            encounter = "unknown" if missing else encounter
            unit = bosses.setdefault(encounter, {"fights": 0, "wins": 0, "losses": 0, "other": 0})
            unit["fights"] += 1
            unit[{"victory": "wins", "death": "losses"}.get(fight.get("outcome"), "other")] += 1
            unmatched += missing or encounter != assignment
    return {"assigned": dict(sorted(assigned.items())), "bosses": dict(sorted(bosses.items())),
            "censored": censored, "unmatched": unmatched}


def _run_search_arm_report(arm: dict) -> dict:
    """The raw counts behind every criterion, for one arm."""
    rows, fights = arm["rows"], arm["fights"]
    return {"runs": len(rows), "mean_floors": sum(row["floors_reached"] for row in rows) / len(rows),
            "heart_victory": sum(row["heart_victory"] for row in rows),
            "act_reached": {str(act): n for act, n in sorted(Counter(row["act_reached"] for row in rows).items())},
            "act3_reached": sum(row["act_reached"] >= 3 for row in rows),
            "act1_boss": act1_boss(rows, fights), "act2_bosses": act2_bosses(rows, fights),
            "censoring": censored_count(rows)}


def _floor_criteria(paired: dict, alpha: float | None) -> dict:
    """Criteria 1-3 (spec §6): the mean paired floor difference (exactly, as a fraction), the signs, and the p-value
    against ``alpha`` (None on the report-only final: reported, not judged)."""
    n = paired["n"]
    return {
        "mean_floor_diff": {"value": paired["mean_floor_diff"], "sum": paired["floor_diff_sum"], "n": n,
                            "threshold": RUN_SEARCH_MIN_MEAN,
                            "pass": n > 0 and Fraction(paired["floor_diff_sum"], n) >= Fraction(
                                str(RUN_SEARCH_MIN_MEAN))},
        "signs": {"higher": paired["higher"], "lower": paired["lower"], "pass": paired["higher"] > paired["lower"]},
        "p": {"value": paired["p"], "alpha": alpha, "pass": None if alpha is None else paired["p"] < alpha},
    }


def _evaluate_run_search(candidate: dict, baseline: dict | None, gate: str, pins: dict[str, str]) -> dict:
    """RUN-SEARCH and RUN-SEARCH-FINAL (spec §6) on admitted arms: both arms play the pinned S1 checkpoint and the
    pinned search player on elite and boss fights, at one clean learner revision on the pinned Gym, with the
    stage-3 preconditions; only ``stage2.policy_summary_sha256`` and ``policy_round`` differ. RUN-SEARCH passes when
    all five criteria hold (mean floor gain >= 1.0, higher > lower, p < alpha, Act 3 reached by >= 13 candidate runs,
    candidate Act 1 boss wins / entered >= 0.53); RUN-SEARCH-FINAL is report-only (PASS unless STOP), paired or one
    arm. A censor margin of 3 or more is a STOP either way (ruling #2b)."""
    arms = {"a": candidate} if baseline is None else {"a": candidate, "b": baseline}
    for name, arm in arms.items():
        if "admitted" not in arm or "fights" not in arm:
            raise GateInputError(f"{gate} reads only admitted arms (--a-arm/--b-arm from the canonical registry); "
                                 f"arm {name} was not loaded from it")
    required = GATE_PINS[gate] if baseline is not None else tuple(
        name for name in GATE_PINS[gate] if name != "b_policy_sha")
    extra = sorted(set(pins) - set(required))
    if extra:
        raise GateInputError(f"{gate}{'' if baseline is not None else ' (one arm)'} does not take "
                             f"{', '.join(_flag(name) for name in extra)}")
    missing = [name for name in required if name not in pins]
    if missing:
        raise GateInputError(f"{gate} requires {', '.join(_flag(name) for name in missing)}")
    alpha = None
    if gate == RUN_SEARCH:
        if pins["alpha"] not in RUN_SEARCH_ALPHAS:
            raise GateInputError(f"--alpha {pins['alpha']!r} is not one of the pre-registered "
                                 f"{', '.join(RUN_SEARCH_ALPHAS)}")
        alpha = float(pins["alpha"])
    panel_name, seed, runs = GATE_PANEL[gate]
    partition = "final" if gate == RUN_SEARCH_FINAL else "selection"
    policy_pins = {"a": pins["a_policy_sha"], "b": pins.get("b_policy_sha")}
    for name, arm in arms.items():
        admitted = arm["admitted"]
        if admitted["panel"] != panel_name:
            raise GateInputError(f"{gate} reads {panel_name} arms; arm {name} is a {admitted['panel']} arm")
        if admitted["policy_sha256"] != policy_pins[name]:
            raise GateInputError(f"arm {name} is the admitted arm of policy {admitted['policy_sha256']}, not the "
                                 f"pinned {policy_pins[name]}")
        _check_stage2(name, arm, seed)
        if arm["identity"]["combat_player"] != "student":
            raise GateInputError(f"arm {name} must record a student combat player "
                                 f"(got {arm['identity']['combat_player']!r})")
        if len(arm["rows"]) != runs:
            raise GateInputError(f"{gate} requires {runs} runs (arm {name} has {len(arm['rows'])})")
        recorded = arm["identity"]["checkpoint"]
        sha = recorded.get("sha256") if isinstance(recorded, dict) else None
        if sha != pins["checkpoint"]:
            raise GateInputError(f"arm {name} checkpoint.sha256 {sha!r} is not the pinned {pins['checkpoint']!r}")
        recorded = arm["stage2"].get("policy_summary_sha256")
        if recorded != policy_pins[name]:
            raise GateInputError(f"arm {name} stage2.policy_summary_sha256 {recorded!r} is not the pinned "
                                 f"{policy_pins[name]!r}")
    stage2 = {name: arm["stage2"] for name, arm in arms.items()}
    if baseline is not None:
        for field in sorted((stage2["a"].keys() | stage2["b"].keys()) - {"policy_summary_sha256", "policy_round"}):
            if stage2["a"].get(field) != stage2["b"].get(field):
                raise GateInputError(f"arm b differs from a in stage2.{field}")
    shared = check_shared(arms, seed=seed, partition=partition, panel_name=panel_name)
    search = _check_search_both(arms, pins["search_config_sha"])
    _check_s3_play(arms, panel_name, combat_may_differ=False)
    censoring = {name: censored_count(arm["rows"]) for name, arm in arms.items()}
    doc = {
        "gate": gate, "pins": dict(sorted(pins.items())), "paired": baseline is not None,
        "rank_key": ["floors_reached"], "heart_tiebreak": False, "censor_stop_margin": CENSOR_STOP_MARGIN,
        "arms": {name: _run_search_arm_report(arm) for name, arm in arms.items()},
        "censoring": censoring,
        "provenance": {
            **shared,
            "search": search,
            "stage2": stage2,
            "identities": {name: arm["identity"] for name, arm in arms.items()},
            "noncombat_player": {name: arm["noncombat_player"] for name, arm in arms.items()},
            "admitted": {name: arm["admitted"] for name, arm in arms.items()},
        },
    }
    if gate == RUN_SEARCH:
        doc["wording"] = SELECTION_WORDING
    else:
        doc["report_only"] = True
    if baseline is None:
        # One arm (#4c): nothing to pair, so no censor margin either.
        doc.update(verdict="PASS", a_minus_b_censored=None)
        return doc
    observed = compare_floor_signs(candidate["rows"], baseline["rows"])
    if observed["n"] != runs:
        raise GateInputError(f"{gate} requires {runs} paired runs (got {observed['n']})")
    a_rows, b_rows = _by_index(candidate["rows"], "a"), _by_index(baseline["rows"], "b")
    settled_out = {index for index in a_rows if a_rows[index]["censored"] or b_rows[index]["censored"]}
    settled = compare_floor_signs([row for index, row in a_rows.items() if index not in settled_out],
                                  [row for index, row in b_rows.items() if index not in settled_out])
    margin = censoring["a"]["total"] - censoring["b"]["total"]
    report = doc["arms"]["a"]
    criteria = {**_floor_criteria(observed, alpha),
                "act3": {"reached": report["act3_reached"], "runs": report["runs"], "threshold": RUN_SEARCH_MIN_ACT3,
                         "pass": report["act3_reached"] >= RUN_SEARCH_MIN_ACT3},
                "act1_boss": report["act1_boss"]}
    passes = all(criterion["pass"] for criterion in criteria.values())
    doc.update(
        verdict=_verdict(margin, passes if gate == RUN_SEARCH else True), alpha=alpha,
        a_minus_b_censored=margin, **observed, floors=OBSERVED_FLOORS, criteria=criteria,
        settled_sensitivity={**settled, "excluded_censored": len(settled_out),
                             "criteria": _floor_criteria(settled, alpha)})
    return doc


def _registry_seq(text: str) -> int:
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError("must be a positive registry sequence number")
    return int(text)


def _pair_arms(args, pins: dict) -> tuple[dict, dict | None]:
    """``pair``'s admitted arms (``--a-arm``/``--b-arm``, the canonical registry only). The new modes require them;
    with them any gate reads only admitted arms. RUN-SEARCH needs both; RUN-SEARCH-FINAL is paired with ``--b-arm``
    and ``--b-policy-sha`` and one-arm with neither. Each new-mode arm is loaded under its policy pin; S2-ROUND's arm b
    under ``--b-sha`` when given."""
    gate = args.gate
    if args.a is not None or args.b is not None:
        raise GateInputError(f"{gate} reads only admitted arms here: give --a-arm and --b-arm (canonical registry "
                             "sequence numbers), never chunk directories, and do not mix the two")
    if args.a_arm is None:
        raise GateInputError(f"{gate} needs --a-arm")
    if gate in RUN_SEARCH_GATES:
        if gate == RUN_SEARCH and args.b_arm is None:
            raise GateInputError(f"{RUN_SEARCH} needs --b-arm")
        if gate == RUN_SEARCH_FINAL and (args.b_arm is None) != (pins["b_policy_sha"] is None):
            raise GateInputError(f"{RUN_SEARCH_FINAL} is paired with both --b-arm and --b-policy-sha, or one-arm with "
                                 "neither; exactly one of them was given")
        for name in ("a_policy_sha", *(("b_policy_sha",) if args.b_arm is not None else ())):
            if pins[name] is None:
                raise GateInputError(f"{gate} requires {_flag(name)}")
        panel, _, runs = GATE_PANEL[gate]
        a_pin, b_pin = pins["a_policy_sha"], pins["b_policy_sha"]
    else:
        if args.b_arm is None:
            raise GateInputError(f"{gate} needs --b-arm with --a-arm")
        final = gate in ("S2-FINAL", "S3-FINAL")
        panel, runs = ("final-512", FINAL_PANEL_RUNS) if final else ("selection-256", PANEL_RUNS)
        a_pin, b_pin = None, args.b_sha if gate == "S2-ROUND" else None
    a = load_admitted(args.a_arm, "a", panel=panel, policy_sha=a_pin, panel_runs=runs)
    b = None if args.b_arm is None else load_admitted(args.b_arm, "b", panel=panel, policy_sha=b_pin, panel_runs=runs)
    return a, b


def _round_arms(args) -> dict | None:
    """``stage2-round``'s admitted arms (M1, spec §4): with any of ``--candidate-arm``, ``--previous-arm``,
    ``--round0-arm``, ``--candidate-sha`` and ``--candidate-round``, all five are required and no chunk directory
    is taken. Each arm is loaded from the canonical registry under its pin (``--candidate-sha``, ``--previous-sha``,
    ``--round0-sha``); the candidate arm is neither the previous nor the round-0 arm, its pin is neither baseline's,
    and its admitted ``policy_round`` is ``--candidate-round``. None: the historical directories, unchanged."""
    flags = {"--candidate-arm": args.candidate_arm, "--previous-arm": args.previous_arm,
             "--round0-arm": args.round0_arm, "--candidate-sha": args.candidate_sha,
             "--candidate-round": args.candidate_round}
    if all(value is None for value in flags.values()):
        return None
    missing = [flag for flag, value in flags.items() if value is None]
    if missing:
        raise GateInputError(f"the admitted-arm round acceptance takes all of {', '.join(flags)}, and no chunk "
                             f"directories; missing {', '.join(missing)}")
    if args.candidate_arm in (args.previous_arm, args.round0_arm):
        which = "previous" if args.candidate_arm == args.previous_arm else "round-0"
        raise GateInputError(f"the candidate arm (registry seq {args.candidate_arm}) is the {which} arm")
    if args.candidate_sha in (args.previous_sha, args.round0_sha):
        which = "previous" if args.candidate_sha == args.previous_sha else "round-0"
        raise GateInputError(f"--candidate-sha {args.candidate_sha} is the {which} policy's pin; the candidate is a "
                             "new policy")
    arms = {}
    for name, seq, sha in (("candidate", args.candidate_arm, args.candidate_sha),
                           ("previous", args.previous_arm, args.previous_sha),
                           ("round0", args.round0_arm, args.round0_sha)):
        reuse = next((arm for arm in arms.values() if arm["admitted"]["seq"] == seq), None)
        arms[name] = reuse if reuse is not None else load_admitted(seq, name, panel="selection-256",
                                                                     policy_sha=sha, panel_runs=PANEL_RUNS)
        if arms[name]["admitted"]["policy_sha256"] != sha:
            raise GateInputError(f"--{name}-arm {seq} is the admitted arm of policy "
                                 f"{arms[name]['admitted']['policy_sha256']}, not the pinned {sha}")
    if arms["candidate"]["admitted"]["policy_round"] != args.candidate_round:
        raise GateInputError(f"the candidate arm's policy round {arms['candidate']['admitted']['policy_round']} is "
                             f"not --candidate-round {args.candidate_round}")
    return arms


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r2 = sub.add_parser("r2")
    r2.add_argument("--stage1", nargs="+", required=True)
    r2.add_argument("--heuristic", nargs="+", required=True)
    r2.add_argument("--arm", action="append", default=[], metavar="NAME=DIR,DIR")
    r2.add_argument("--out", type=Path, required=True)
    pair = sub.add_parser("pair")
    side_a = pair.add_mutually_exclusive_group(required=True)
    side_a.add_argument("--a", nargs="+", help="candidate chunk directories")
    side_a.add_argument("--a-arm", type=_registry_seq, metavar="SEQ",
                        help="the candidate's admitted arm (canonical registry seq)")
    side_b = pair.add_mutually_exclusive_group()
    side_b.add_argument("--b", nargs="+", help="baseline chunk directories")
    side_b.add_argument("--b-arm", type=_registry_seq, metavar="SEQ",
                        help="the baseline's admitted arm (canonical registry seq)")
    pair.add_argument("--out", type=Path, required=True)
    pair.add_argument("--gate", choices=ALL_PAIR_GATES, default="R3")
    pair.add_argument("--b-sha", help=f"baseline policy summary SHA-256; required for {', '.join(REQUIRED_PIN_GATES)}, "
                                      f"optional for the other gates in {', '.join(PINNED_GATES)}")
    for name in PIN_NAMES:
        modes = [gate for gate, names in GATE_PINS.items() if name in names]
        pair.add_argument(_flag(name), dest=name, help=f"pin; required for {', '.join(modes)}")
    round_gate = sub.add_parser("stage2-round")
    for name in ("candidate", "previous", "round0"):
        side = round_gate.add_mutually_exclusive_group(required=True)
        side.add_argument(f"--{name}", nargs="+")
        side.add_argument(f"--{name}-arm", type=_registry_seq, metavar="SEQ",
                          help=f"the {name} policy's admitted selection arm (canonical registry seq)")
        if name != "candidate":
            round_gate.add_argument(f"--{name}-sha", required=True, help=f"--{name} policy summary SHA-256")
    round_gate.add_argument("--candidate-sha", help="with the arms: the candidate policy's summary SHA-256")
    round_gate.add_argument("--candidate-round", type=int, help="with the arms: the candidate policy's round")
    round_gate.add_argument("--out", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "pair":
            pins = {name: getattr(args, name) for name in PIN_NAMES}
            if args.a_arm is not None or args.b_arm is not None or args.gate in RUN_SEARCH_GATES:
                a, b = _pair_arms(args, pins)
            else:
                if args.b is None:
                    raise GateInputError(f"{args.gate} needs --b (or both --a-arm and --b-arm)")
                panel_runs = FINAL_PANEL_RUNS if args.gate in ("S2-FINAL", "S3-FINAL") else PANEL_RUNS
                a = load_arm(args.a, "a", pair=True, panel_runs=panel_runs)
                b = load_arm(args.b, "b", pair=True, panel_runs=panel_runs)
            result = evaluate_pair(a, b, gate=args.gate, b_sha=args.b_sha, pins=pins)
            if "admitted" in a and args.gate not in RUN_SEARCH_GATES:
                result["provenance"]["admitted"] = {name: arm["admitted"] for name, arm in (("a", a), ("b", b))}
        elif args.command == "stage2-round":
            admitted = _round_arms(args)
            if admitted is None:
                candidate = load_arm(args.candidate, "candidate", pair=True)
                baselines = {"previous": lambda: load_arm(args.previous, "previous", pair=True),
                             "round0": lambda: load_arm(args.round0, "round0", pair=True)}
            else:
                candidate = admitted["candidate"]
                baselines = {name: lambda name=name: admitted[name] for name in ("previous", "round0")}
            pairs = {}
            for name, sha in (("previous", args.previous_sha), ("round0", args.round0_sha)):
                try:
                    pairs[name] = evaluate_pair(candidate, baselines[name](), gate="S2-ROUND", b_sha=sha)
                except GateInputError as exc:
                    raise GateInputError(f"--{name}: {exc}") from exc
            verdicts = {pair["verdict"] for pair in pairs.values()}
            result = {"accepted": verdicts == {"PASS"}, "pairs": pairs}
            if admitted is not None:
                result.update(candidate_round=args.candidate_round,
                              admitted={name: arm["admitted"] for name, arm in admitted.items()})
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
    if result["gate"] in RUN_SEARCH_GATES:
        report = result["arms"]["a"]
        print(f"{result['gate']} {result['verdict']}: "
              + (f"higher={result['higher']} lower={result['lower']} ties={result['ties']} p={result['p']:.4g} "
                 f"mean_floor_diff={result['mean_floor_diff']:+.3f} " if result["paired"] else "one arm, ")
              + f"act3={report['act3_reached']} act1_boss={report['act1_boss']['won']}/"
                f"{report['act1_boss']['entered']}")
        return {"PASS": EXIT_PASS, "FAIL": EXIT_FAIL, "STOP": EXIT_STOP}[result["verdict"]]
    print(f"{result['gate']} {result['verdict']}: higher={result['higher']} lower={result['lower']} "
          f"ties={result['ties']} p={result['p']:.4g}"
          + (f" improves={result['improves']}" if "improves" in result else "")
          + (f" mean_floor_diff={result['mean_floor_diff']:+.3f}" if result["gate"] == BOSS_SEARCH else ""))
    return {"PASS": EXIT_PASS, "FAIL": EXIT_FAIL, "STOP": EXIT_STOP}[result["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
