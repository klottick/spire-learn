#!/usr/bin/env python3
"""Build run-sourced recipe case manifests (stage 3): a cycle's training shards or the RS-256 panel.

``train --cycle C --chunks DIR... --out DIR`` builds cycle C's training shards from successful ``stage2-train``
recording chunks of round ``COLLECT_ROUND(C)`` (``spire_learn.neural.run_cases.build_train_shards``).
``rs --chunks DIR... --out DIR`` builds RS-256 from the 256 recorded ``selection-256`` runs (``build_rs_panel``).

``--out`` must be a fresh directory under ``artifacts/`` (records and shards stay local and out of Git). The manifest
records this build's learner revision and dirty state. A refused source prints the reason (chunk, run, case or SHA;
never record content or seeds) and exits 2; a run with no supported start stops the RS-256 build for a ruling.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]

from spire_learn.neural import run_cases

ARTIFACTS = _ROOT / "artifacts"


def _path(text: str) -> Path:
    path = Path(text)
    return (path if path.is_absolute() else _ROOT / path).resolve()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="a cycle's training shards")
    train.add_argument("--cycle", type=int, required=True, help=f"1..{run_cases.C_MAX}")
    rs = commands.add_parser("rs", help="the RS-256 evaluation panel")
    for command in (train, rs):
        command.add_argument("--chunks", nargs="+", required=True, help="recording chunk directories")
        command.add_argument("--out", required=True, help="a fresh directory under artifacts/")
    args = parser.parse_args(argv)

    out = _path(args.out)
    if not out.is_relative_to(Path(ARTIFACTS).resolve()):
        parser.error("--out must resolve under artifacts/")
    if out.exists():
        parser.error("--out already exists; manifests are built into a fresh directory")
    chunks = [_path(chunk) for chunk in args.chunks]

    from scripts.neural.distill_label_entry import _learner_state

    builder = {"entry": "scripts/neural/run_cases_entry.py", "command": args.command, "learner": _learner_state()}
    try:
        if args.command == "train":
            manifest = run_cases.build_train_shards(chunks, cycle=args.cycle, out=out, builder=builder)
        else:
            manifest = run_cases.build_rs_panel(chunks, out=out, builder=builder)
    except (run_cases.RunCasesError, run_cases.EpochMismatchError) as error:
        print(f"run_cases_entry: refused: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"out": str(out), "role": manifest["role"], "counts": manifest["counts"],
                      "exclusions": manifest["exclusions"], "shards": len(manifest["shards"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
