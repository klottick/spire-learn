#!/usr/bin/env python3.12
"""Report aggregate Ironclad run-policy diagnostics on strong selection decisions."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from scripts.neural.run_policy_train_entry import _check_output, _learner_state
from spire_learn.neural.expert_decisions import BOSS_FLOORS, DecisionRow
from spire_learn.neural.run_record import STRONG_TYPES

HP_BANDS = ("<20%", "20–40%", "40–60%", "60–80%", "≥80%")


def hp_band(hp: int, max_hp: int) -> str:
    if max_hp <= 0 or not 0 <= hp <= max_hp:
        raise ValueError("invalid campfire HP")
    return HP_BANDS[min(4, 5 * hp // max_hp)]


def is_pre_boss(row: DecisionRow) -> bool:
    boss_floor = BOSS_FLOORS.get(row.state.act)
    return row.type == "campfire" and boss_floor is not None and row.floor == boss_floor - 1


def read_selection(path: Path) -> tuple[list[DecisionRow], str, str]:
    """Return strong selection rows and the selection and full-file SHA-256 hashes."""
    rows = []
    selection_digest = hashlib.sha256()
    file_digest = hashlib.sha256()
    with path.open("rb") as handle:
        for line in handle:
            file_digest.update(line)
            if not line.strip():
                continue
            raw = json.loads(line)
            if raw.get("split") == "selection" and raw.get("type") in STRONG_TYPES:
                rows.append(DecisionRow.from_json(raw))
                selection_digest.update(line)
    return rows, selection_digest.hexdigest(), file_digest.hexdigest()


def diagnose(model, rows) -> dict:
    """Use a run-policy player scorer on legal options to aggregate selection metrics."""
    gaps = {band: [] for band in HP_BANDS}
    pre_boss = defaultdict(lambda: defaultdict(list))
    metrics = defaultdict(list)
    for row in rows:
        if row.split != "selection":
            continue
        scores = model.scores(row.state, row.options, row.type)
        if len(scores) != len(row.options) or not 0 <= row.chosen < len(scores):
            raise ValueError("invalid selection scores or chosen index")
        if not all(map(math.isfinite, scores)):
            raise ValueError("selection scores must be finite")
        predicted = max(range(len(scores)), key=scores.__getitem__)
        best = scores[predicted]
        nll = (best - scores[row.chosen]) + math.log(math.fsum(math.exp(s - best) for s in scores))
        metrics[row.type].append((predicted == row.chosen, nll))

        if row.type == "campfire":
            band = hp_band(row.state.hp, row.state.max_hp)
            action_scores = {option.ident: score for option, score in zip(row.options, scores)
                             if option.kind == "rest_action"}
            if "rest" in action_scores and "smith" in action_scores:
                gaps[band].append(action_scores["rest"] - action_scores["smith"])
            if is_pre_boss(row):
                picked = row.options[predicted]
                logged = row.options[row.chosen]
                pre_boss[row.state.boss][band].append(
                    ((picked.kind, picked.ident) == ("rest_action", "rest"),
                     (logged.kind, logged.ident) == ("rest_action", "rest")))

    rest = {}
    for boss, bands in pre_boss.items():
        rest[boss] = {}
        for band, choices in bands.items():
            predicted, logged = map(sum, zip(*choices))
            count = len(choices)
            rest[boss][band] = {
                "rows": count, "predicted_rest_count": predicted, "logged_rest_count": logged,
                "predicted_rest_rate": predicted / count, "logged_rest_rate": logged / count,
            }
    return {
        "campfire_rest_smith_gap": {
            band: {"rows": len(values), "mean_gap": math.fsum(values) / len(values) if values else None}
            for band, values in gaps.items()
        },
        "pre_boss_campfire_rest": rest,
        "decision_types": {
            kind: {"rows": len(values), "top1": sum(match for match, _ in values) / len(values),
                   "nll": math.fsum(nll for _, nll in values) / len(values)}
            for kind, values in metrics.items()
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="JSONL file or directory containing ironclad.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        from spire_learn.neural.gym_contracts import PINNED_CONTRACT
        from spire_learn.neural.run_policy import SUMMARY, load_run_policy, sha256_file

        if args.output.exists() or args.output.is_symlink():
            raise ValueError("--output must be a new directory")
        _check_output(args.output)
        dataset = args.dataset / "ironclad.jsonl" if args.dataset.is_dir() else args.dataset
        rows, selection_hash, file_hash = read_selection(dataset)
        if not rows:
            raise ValueError("the dataset needs strong Ironclad selection rows")
        summary = args.policy / SUMMARY
        policy_hashes = json.loads(summary.read_text(encoding="utf-8"))["hashes"]
        training_hash = policy_hashes.get("dataset_sha256")
        if training_hash is not None and training_hash != file_hash:
            raise ValueError("dataset file SHA-256 does not match the policy training dataset SHA-256 "
                             f"(file {file_hash}, policy {training_hash})")
        # A host tool: the policy must be from the pinned contract's rules epoch.
        result = diagnose(load_run_policy(args.policy, expected_epoch=PINNED_CONTRACT.rules_epoch), rows)
        result.update(
            split="selection",
            hashes={
                "dataset_selection_sha256": selection_hash,
                "dataset_file_sha256": file_hash,
                "policy_training_dataset_sha256": training_hash,
                "policy_summary_sha256": sha256_file(summary),
                "policy_checkpoint_sha256": policy_hashes["checkpoint_sha256"],
                "policy_vocab_sha256": policy_hashes["vocab_sha256"],
                "policy_config_sha256": policy_hashes["config_sha256"],
            },
            learner=_learner_state(),
        )
        document = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
        args.output.mkdir(parents=True, exist_ok=False)
        with (args.output / "diagnostics.json").open("x", encoding="utf-8") as handle:
            handle.write(document)
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
