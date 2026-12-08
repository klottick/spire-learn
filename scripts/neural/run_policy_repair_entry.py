#!/usr/bin/env python3.12
"""Repair the stage-2 emerald choice on sampled train rollouts in the CPU runtime."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter, process_time
import traceback

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from scripts.neural.run_policy_train_entry import _check_output, _learner_state
from spire_learn.neural.gym_contracts import PINNED_CONTRACT
from spire_learn.neural.run_policy import check_training_hold, save_run_policy_v4, sha256_file
from spire_learn.neural.run_policy_repair import load_emerald_rows, load_repair_config, read_repair_parent, repair_emerald


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--parent-sha", required=True)
    parser.add_argument("--rollouts", type=Path, nargs="+", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        # A host tool: the parent must be from the pinned contract's rules epoch, unless that epoch is held.
        epoch = PINNED_CONTRACT.rules_epoch
        check_training_hold(epoch, trainer="emerald_repair")
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("--output must be a new directory")
        _check_output(args.output.resolve())
        config = load_repair_config(args.config)
        parent = read_repair_parent(args.parent, args.parent_sha, expected_epoch=epoch)
        rows = load_emerald_rows(args.rollouts, expected_epoch=epoch)
        cpu_start, wall_start = process_time(), perf_counter()
        model, vocab, report = repair_emerald(args.parent, args.parent_sha, rows, config, expected_epoch=epoch)
        round_index = parent["provenance"]["round"]
        parents = {"parent_summary_sha256": args.parent_sha}
        reference_sha = (parent.get("parents") or {}).get("reference_summary_sha256")
        if reference_sha is not None:
            parents["reference_summary_sha256"] = reference_sha
        summary = save_run_policy_v4(model, vocab, {
            "seed": config.seed, "lr": config.lr, "weight_decay": 0, "batch": config.batch,
            "max_epochs": max(1, config.max_epochs), "threads": config.threads, "device": config.device,
        }, args.output, rules_epoch=epoch, parents=parents, provenance={
            "round": round_index, "repair": "emerald", "parent_summary_sha256": args.parent_sha,
            "dataset_sha256": rows.dataset_sha256, "rollout_chunks": rows.chunks,
            "rows": {"train": len(rows.train), "holdout": len(rows.holdout)},
            "repair_report": asdict(report), "repair_config": asdict(config),
            "input_config_sha256": sha256_file(args.config), "learner": _learner_state(),
            "training_cpu_seconds": process_time() - cpu_start, "training_wall_seconds": perf_counter() - wall_start,
            "gpu_seconds": 0, "qualifications": ["RNG-001", "TIME-001", "simulator-only"],
        })
    except Exception:
        traceback.print_exc()
        return 1
    print(json.dumps({"status": summary["status"], "round": round_index, "repair_report": asdict(report)},
                     sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
