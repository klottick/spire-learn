#!/usr/bin/env python3
"""Build run-sourced recipe case manifests (stage 3): a cycle's training shards, the RS-256 panel or RS-129.

``train --cycle C [--selection {s3,elite-boss-v1}] --chunks DIR... --out DIR`` builds cycle C's training shards from
successful ``stage2-train`` recording chunks of round ``COLLECT_ROUND(C)``
(``spire_learn.neural.run_cases.build_train_shards``), by the stage-3 selection (``s3``, the default) or DISTILL-10X's
``elite-boss-v1``.
``rs --chunks DIR... --out DIR`` builds RS-256 from the 256 recorded ``selection-256`` runs (``build_rs_panel``).
``rs129 [--smoke] --chunks DIR... --out DIR`` builds RS-129 (DISTILL-10X) from the 16 recorded ``stage2-train`` round-36
chunks of runs 0..4,095, or with ``--smoke`` RS-129-smoke from the one chunk of runs 65,280..65,311
(``build_rs129_panel``).

``--out`` must be a fresh directory under ``artifacts/`` (records and shards stay local and out of Git). The manifest
records this build's learner revision and dirty state. A refused source prints the reason (chunk, run, case or SHA;
never record content or seeds) and exits 2; a run with no supported start stops the RS-256 build, and a stratum that
cannot fill stops the RS-129 build, for a ruling.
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
    train.add_argument("--selection", choices=run_cases.SELECTIONS, default=run_cases.S3_SELECTION,
                       help="the fight selection (default s3)")
    rs = commands.add_parser("rs", help="the RS-256 evaluation panel")
    rs129 = commands.add_parser("rs129", help="the RS-129 evaluation panel (DISTILL-10X)")
    rs129.add_argument("--smoke", action="store_true", help="RS-129-smoke, from the smoke recording")
    for command in (train, rs, rs129):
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
    if args.command == "rs129":
        builder["smoke"] = args.smoke
    try:
        if args.command == "train":
            manifest = run_cases.build_train_shards(chunks, cycle=args.cycle, out=out, builder=builder,
                                                    selection=args.selection)
        elif args.command == "rs129":
            manifest = run_cases.build_rs129_panel(chunks, out=out, builder=builder, smoke=args.smoke)
        else:
            manifest = run_cases.build_rs_panel(chunks, out=out, builder=builder)
    except run_cases.RunCasesError as error:
        print(f"run_cases_entry: refused: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"out": str(out), "role": manifest["role"], "counts": manifest["counts"],
                      "exclusions": manifest["exclusions"], "shards": len(manifest["shards"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
