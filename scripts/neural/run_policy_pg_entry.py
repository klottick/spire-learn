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
from spire_learn.neural.run_policy import ARCHITECTURE_V4, SUMMARY, _load_run_policy, save_run_policy_v4, sha256_file
from spire_learn.neural.run_policy_pg import STALE_VALUE_HEADS, load_pg_config, load_rollout_rows, pg_update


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
        config = load_pg_config(args.config)
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("--output must be a new directory")
        _check_output(args.output.resolve())
        parent_summary, parent_sha, parent_round = _policy_identity(args.parent)
        ref_summary, ref_sha, ref_round = _policy_identity(args.reference)
        if ref_round != 0 or parent_round >= args.round:
            raise ValueError("PG requires a round-0 reference and a parent from an earlier round")
        if parent_round == 0 and parent_sha != ref_sha:
            raise ValueError("round-0 parent and reference must be the same policy")
        if parent_round > 0 and (parent_summary.get("parents") or {}).get("reference_summary_sha256") != ref_sha:
            raise ValueError("reference must match the parent's round-0 reference")
        rows = load_rollout_rows(args.rollouts, round=args.round, parent_sha256=parent_sha,
                                 combat_checkpoint_sha256=args.combat_checkpoint)
        actor = _load_run_policy(args.parent, parent_summary)
        reference = _load_run_policy(args.reference, ref_summary)
        cpu_start, wall_start = process_time(), perf_counter()
        report = pg_update(actor, reference, rows, config)
        summary = save_run_policy_v4(actor.model, actor.vocab, {
            "seed": report.seed, "lr": config.lr, "weight_decay": config.weight_decay, "batch": config.minibatch,
            "max_epochs": config.epochs, "value_weight": config.value_coef, "device": config.device,
            "threads": config.threads,
        }, args.output, parents={
            "parent_summary_sha256": parent_sha, "reference_summary_sha256": ref_sha,
        }, provenance={
            "round": args.round, "dataset_sha256": rows.dataset_sha256, "rollout_chunks": rows.chunks,
            "rollout_runs": rows.total_runs, "censored_runs": rows.censored_runs, "censored_rows": rows.censored_rows,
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
