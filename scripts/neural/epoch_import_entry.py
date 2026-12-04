#!/usr/bin/env python3
"""Run one receipted Ruling-1 import (user Ruling 1, 2026-12-03): S1 or the repaired stage-2 policy into gym-1.2.9.

``--name s1|stage2-policy --source DIR --dest DIR`` verifies the source against the ruled SHAs
(``spire_learn.neural.epoch_import.RULED_IMPORTS``), builds the target beside ``--dest``, self-verifies it, writes the
detached ``epoch-import-receipt.json`` and publishes ``--dest`` with a no-replace rename. It prints the receipt path,
the receipt SHA-256 and the target digests, which the pins PR records in ``PINNED_IMPORTS``.

Refused, with exit 2 and the reason: a name outside ``RULED_IMPORTS``, a source whose SHAs are not the ruled ones,
and an existing ``--dest``. If the rename succeeded but the parent directory's fsync failed, the import is published
with its durability unconfirmed: exit 3, naming the published path and the receipt SHA-256. Verify it with
``--verify --name NAME --dest DIR --receipt-sha SHA`` (the reported receipt, then the kind's files against it)
before any recovery; never re-run the import over it. Host-only and stdlib-only: it loads no model and needs no Gym.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]

from spire_learn.neural import epoch_import  # noqa: E402  (after the sys.path set-up)
from spire_learn.neural.gym_contracts import supported_contracts  # noqa: E402


def target_contract(epoch: str):
    """The one registered Gym contract of ``epoch`` the importer maps a student onto (its compact mapping)."""
    mappings = {contract.raw_mode_mappings_for_view(contract.standard_compact_fingerprints[
        epoch_import.STANDARD_COMPACT_PRESET])[epoch_import.STUDENT_MODE]: contract
        for contract in supported_contracts()
        if contract.rules_epoch == epoch and epoch_import.STANDARD_COMPACT_PRESET in contract.standard_compact_fingerprints}
    if len(mappings) != 1:
        raise epoch_import.EpochImportError(f"rules epoch {epoch} has no single compact Standard mapping")
    return next(iter(mappings.values()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help=f"one of {', '.join(sorted(epoch_import.RULED_IMPORTS))}")
    parser.add_argument("--source", type=Path, help="the gym-1.2.4 source directory (not with --verify)")
    parser.add_argument("--dest", required=True, type=Path, help="a fresh destination directory, or the published one")
    parser.add_argument("--verify", action="store_true", help="verify a published import (needs --receipt-sha)")
    parser.add_argument("--receipt-sha", help="with --verify: the receipt SHA-256 reported when it was published")
    args = parser.parse_args(argv)
    if args.verify == (args.source is not None):
        parser.error("give --source to import, or --verify without --source")
    if args.verify != (args.receipt_sha is not None):
        parser.error("--verify needs --receipt-sha (the SHA reported at publication), and only --verify takes it")
    try:
        if args.verify:
            receipt = epoch_import.verify_published(args.name, args.dest.absolute(), receipt_sha256=args.receipt_sha)
            _print(args.name, receipt, verified=True)
            return 0
        ruled = epoch_import.ruled_import(args.name)
        source, dest = args.source.absolute(), args.dest.absolute()
        if ruled.kind == "student":
            receipt = epoch_import.import_student(args.name, source, dest, target_contract(ruled.target_epoch))
        else:
            receipt = epoch_import.import_run_policy(args.name, source, dest, ruled.target_epoch)
    except epoch_import.PublicationDurabilityError as error:
        print(f"epoch_import_entry: {error}", file=sys.stderr)
        print(json.dumps({"name": args.name, "published": str(error.path), "durability": "unconfirmed",
                          "receipt_sha256": error.receipt_sha256}, sort_keys=True))
        return 3
    except (ValueError, OSError) as error:
        print(f"epoch_import_entry: refused: {error}", file=sys.stderr)
        return 2
    _print(args.name, receipt, verified=False)
    return 0


def _print(name: str, receipt, *, verified: bool) -> None:
    document = receipt.document
    print(json.dumps({"name": name, "receipt": str(receipt.path), "receipt_sha256": receipt.sha256,
                      "target_epoch": document["target_epoch"], "verified_published": verified,
                      "target_summary_sha256": document["target_summary_sha256"],
                      "target_checkpoint_sha256": document["target_checkpoint_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
