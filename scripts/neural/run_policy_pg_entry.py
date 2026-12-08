#!/usr/bin/env python3.12
"""Update a stage-2 parent policy on sampled train rollouts in the CPU runtime."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter, process_time
import traceback

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from scripts.neural.run_policy_train_entry import _check_output, _learner_state
from spire_learn.neural.gym_contracts import PINNED_CONTRACT, require_epoch
from spire_learn.neural.run_policy import (
    ARCHITECTURE_V4, SUMMARY, TRAINING_HOLDS, TrainingHoldError, _load_run_policy, run_policy_epoch,
    save_run_policy_v4, sha256_file,
)
from spire_learn.neural.run_policy_pg import (
    STALE_VALUE_HEADS, load_pg_config, load_rollout_rows, pg_update, rollout_epoch,
)

# Rules epochs in which PG updates are held (controller decision, 2026-12-04): an alias of PG's own run-policy training
# hold, which this preflight checks first and load_rollout_rows and pg_update check again. gym-1.2.9 has no
# current-epoch round-0 reference: the round-0 reference s2-round0 is a gym-1.2.4 policy and not a Ruling-1 import.
# The next training plan defines one and lifts the hold.
PG_HOLD_EPOCHS = TRAINING_HOLDS["pg"]


class PgHoldError(TrainingHoldError):
    """PG updates are held in the pinned rules epoch."""


def check_hold(epoch: str) -> None:
    """Refuse every PG update in a held epoch, before any model or rollout is read."""
    if epoch in PG_HOLD_EPOCHS:
        raise PgHoldError(f"PG updates are held in {epoch} until the training plan defines a reference")


def update_epoch(parent: Path, parent_summary: dict, reference: Path, ref_summary: dict,
                 rollouts: list[Path]) -> str:
    """The one rules epoch of an update: the parent's, which the reference and every rollout chunk must share
    (``EpochMismatchError`` names both epochs). The caller then requires it to be the pinned epoch."""
    epoch = run_policy_epoch(parent_summary)
    if not isinstance(epoch, str) or not epoch:
        require_epoch(epoch, PINNED_CONTRACT.rules_epoch, what=f"PG parent {parent}")
    require_epoch(run_policy_epoch(ref_summary), epoch, what=f"PG reference {reference} (beside parent {parent})")
    for chunk in rollouts:
        require_epoch(rollout_epoch(chunk), epoch, what=f"rollout chunk {chunk} (beside parent {parent})")
    return epoch


def _policy_identity(directory: Path) -> tuple[dict, str, int]:
    raw = (directory / SUMMARY).read_bytes()
    summary = json.loads(raw)
    round_index = (summary.get("provenance") or {}).get("round")
    if summary.get("architecture") != ARCHITECTURE_V4 or type(round_index) is not int or round_index < 0:
        raise ValueError(f"{directory}: expected a v4 policy with a recorded round")
    return summary, hashlib.sha256(raw).hexdigest(), round_index


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, nargs="+", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--combat-checkpoint", metavar="SHA", required=True,
                        help="checkpoint-directory SHA-256 of the combat player every rollout chunk must record")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        # A host tool: updates run in the pinned contract's rules epoch, unless that epoch is held.
        pinned_epoch = PINNED_CONTRACT.rules_epoch
        check_hold(pinned_epoch)
        config = load_pg_config(args.config)
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("--output must be a new directory")
        _check_output(args.output.resolve())
        parent_summary, parent_sha, parent_round = _policy_identity(args.parent)
        ref_summary, ref_sha, ref_round = _policy_identity(args.reference)
        epoch = update_epoch(args.parent, parent_summary, args.reference, ref_summary, args.rollouts)
        require_epoch(epoch, pinned_epoch, what=f"PG parent {args.parent}")
        if ref_round != 0 or parent_round >= args.round:
            raise ValueError("PG requires a round-0 reference and a parent from an earlier round")
        if parent_round == 0 and parent_sha != ref_sha:
            raise ValueError("round-0 parent and reference must be the same policy")
        if parent_round > 0 and (parent_summary.get("parents") or {}).get("reference_summary_sha256") != ref_sha:
            raise ValueError("reference must match the parent's round-0 reference")
        rows = load_rollout_rows(args.rollouts, round=args.round, parent_sha256=parent_sha,
                                 combat_checkpoint_sha256=args.combat_checkpoint, expected_epoch=epoch)
        actor = _load_run_policy(args.parent, parent_summary, expected_epoch=epoch)
        reference = _load_run_policy(args.reference, ref_summary, expected_epoch=epoch)
        cpu_start, wall_start = process_time(), perf_counter()
        report = pg_update(actor, reference, rows, config)
        summary = save_run_policy_v4(actor.model, actor.vocab, {
            "seed": report.seed, "lr": config.lr, "weight_decay": config.weight_decay, "batch": config.minibatch,
            "max_epochs": config.epochs, "value_weight": config.value_coef, "device": config.device,
            "threads": config.threads,
        }, args.output, rules_epoch=epoch, parents={
            "parent_summary_sha256": parent_sha, "reference_summary_sha256": ref_sha,
        }, provenance={
            "round": args.round, "dataset_sha256": rows.dataset_sha256, "rollout_chunks": rows.chunks,
            "rollout_runs": rows.total_runs, "censored_runs": rows.censored_runs, "censored_rows": rows.censored_rows,
            # User Ruling 2's truncations and the cap censors, each a boundary record, and the batch's censor rates.
            "truncations": list(rows.truncations), "censor_rates": rows.censor_rates,
            "combat_checkpoint_sha256": rows.combat_checkpoint_sha256, "stale_value_heads": list(STALE_VALUE_HEADS),
            "pg_report": asdict(report), "pg_config": asdict(config), "input_config_sha256": sha256_file(args.config),
            "learner": _learner_state(), "training_cpu_seconds": process_time() - cpu_start,
            "training_wall_seconds": perf_counter() - wall_start, "gpu_seconds": 0,
            "qualifications": ["RNG-001", "TIME-001", "simulator-only"],
        })
    except Exception:
        traceback.print_exc()
        return 1
    print(json.dumps({"status": summary["status"], "round": args.round, "pg_report": asdict(report)},
                     sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
