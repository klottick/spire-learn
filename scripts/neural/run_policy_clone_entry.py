#!/usr/bin/env python3.12
"""Train the stage-2 round-0 policy on completed stage-1 train chunks (CPU runtime)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from scripts.neural.run_policy_train_entry import _check_output, _learner_state
from spire_learn.neural.gym_contracts import PINNED_CONTRACT
from spire_learn.neural.run_policy import (
    ADOPTED_V3_SHA, build_clone_rows, check_training_hold, load_round0_config, sha256_file, train_round0,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--clone-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--adopted", type=Path, required=True)
    parser.add_argument("--adopted-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        # A host tool: training runs in the pinned contract's rules epoch, unless that epoch is held.
        epoch = PINNED_CONTRACT.rules_epoch
        check_training_hold(epoch, what="round-0 clone training")
        config = load_round0_config(args.config)
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("--output must be a new directory")
        _check_output(args.output.resolve())
        if args.adopted_sha != ADOPTED_V3_SHA:
            raise ValueError("--adopted-sha must match the pinned stage-1 summary SHA-256")
        rows = build_clone_rows(args.clone_runs, expected_epoch=epoch)
        summary = train_round0(config, rows, args.expert, args.adopted, args.output, adopted_sha=args.adopted_sha,
                               provenance={"learner": _learner_state(), "config": str(args.config),
                                           "input_config_sha256": sha256_file(args.config)},
                               expected_epoch=epoch)
    except Exception:
        traceback.print_exc()
        return 1
    print(json.dumps({key: summary[key] for key in ("status", "chosen", "clone_counts", "clone_census")},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
