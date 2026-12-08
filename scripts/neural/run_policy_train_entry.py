#!/usr/bin/env python3.12
"""Train the Ironclad run-decision imitation scorer on CPU (runtime container; torch).

    run_policy_train_entry.py --config CONFIG.toml --dataset DATASET.jsonl --output OUTPUT

``DATASET`` is the strong-decision JSONL; final-split rows are dropped while reading and never used.
``OUTPUT`` must be absolute and fresh or empty (inside ``SPIRE_LEARN_RUNNER_OUTPUT`` when it is set). It
receives ``summary.json`` (selection agreement and NLL per type, hashes, and the pinned contract's
``rules_epoch``), ``vocab.json``, ``config.toml`` and ``checkpoint-best.pt``. A CUDA device in the config is
refused. Training is held in a held rules epoch (``run_policy.TRAINING_HOLDS["v3_imitation"]``; gym-1.2.9 until
the training plan), here and again in ``train_run_policy``. Faults exit 1; nothing is retried.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

_ROOT = Path(__file__).resolve().parents[2]


def _git_state() -> dict:
    try:
        head = subprocess.run(["git", "-C", str(_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=30, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(_ROOT), "status", "--porcelain"], capture_output=True,
                                    text=True, timeout=30, check=True).stdout.strip())
        return {"revision": head, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None, "note": "git unavailable in this process"}


def _learner_state() -> dict:
    """The repo convention (``distill_label_entry._learner_state``: the runner's manifest, else git), else
    this script's own git probe, which records an explicit null when git is unavailable."""
    try:
        from scripts.neural import distill_label_entry as label

        return label._learner_state()
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError):
        return _git_state()


def _check_output(output: Path) -> None:
    if not output.is_absolute():
        raise ValueError("--output must be an absolute path")
    runner = os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT")
    if runner is not None and not output.resolve().is_relative_to(Path(runner).resolve()):
        raise ValueError("--output must be inside SPIRE_LEARN_RUNNER_OUTPUT")
    if output.exists() and any(output.iterdir()):
        raise ValueError("--output must be a fresh or empty directory")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        from spire_learn.neural.gym_contracts import PINNED_CONTRACT
        from spire_learn.neural.run_policy import check_training_hold, load_run_policy_config, train_run_policy

        # A host tool: training runs in the pinned contract's rules epoch, unless that epoch is held.
        epoch = PINNED_CONTRACT.rules_epoch
        check_training_hold(epoch, trainer="v3_imitation")
        load_run_policy_config(args.config)  # refuses CUDA before anything is read
        _check_output(args.output)
        import torch

        summary = train_run_policy(args.config, args.dataset, args.output, rules_epoch=epoch, provenance={
            "learner": _learner_state(), "torch_version": torch.__version__, "config": str(args.config),
            "dataset": str(args.dataset),
            "note": "CPU supervised training is seeded; simulator results are not original-game transfer."})
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"status": summary["status"], "chosen": summary["chosen"],
                      "selection_top1": {k: v["top1"] for k, v in summary["selection"].items()}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
