#!/usr/bin/env python3.12
"""The native qualification's PG update (RUN-SEARCH M1 spec §1, "Lifting the hold"; job kind ``qual-pg``).

A narrowly scoped wrapper of ``run_policy_pg_entry.py``: it takes the same arguments and lifts the ``pg`` training hold
in process, through the PG entry's explicit ``hold_override="qualification"`` (never by patching a module global),
only when all of these hold; anything else exits 2 before anything is read:

- the pinned rules epoch is a registry epoch (the update reads an admitted batch, ``--batch-seq``);
- ``--batch-scope qualification`` (the loader then requires the batch to be a qualification batch, and the update
  rechecks the rows' scope);
- ``--config`` is this checkout's ``configs/neural/run-decisions/run-search-qual.toml`` (the stage-2 values with
  ``rollout_runs = 8``);
- ``--output`` is an absolute, plain path under ``artifacts/development/neural-combat/run-search-qual/``.

The output is a gym-1.2.9 policy that loads only once ``native_registry.py admit-policy --scope qualification`` admits
it; a qualification entry never feeds a production consumer.
"""

from __future__ import annotations

from pathlib import Path
import sys

if __package__ in (None, ""):
    _repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_repo / "src"), str(_repo)]

from scripts.neural import run_policy_pg_entry as pg_entry  # noqa: E402
from spire_learn.neural import epoch_import as ei  # noqa: E402

QUAL_CONFIG = Path("configs/neural/run-decisions/run-search-qual.toml")
QUAL_OUTPUT_ROOT = Path("artifacts/development/neural-combat/run-search-qual")
QUAL_SCOPE = "qualification"


def check_arguments(args) -> None:
    """The qualification's own bounds on the PG entry's parsed arguments (``ValueError`` on a refusal)."""
    root = ei.repository_root()
    epoch = pg_entry.PINNED_CONTRACT.rules_epoch
    if epoch not in ei.REGISTRY_EPOCHS:
        raise ValueError(f"the qualification update runs only in a registry epoch, not {epoch}")
    if args.rollouts is not None:
        raise ValueError("--rollouts is refused: the qualification update reads only its admitted batch")
    if args.batch_seq is None or args.batch_scope != QUAL_SCOPE:
        raise ValueError(f"the qualification update reads only a qualification batch (--batch-seq N --batch-scope "
                         f"{QUAL_SCOPE}), not --batch-scope {args.batch_scope or 'production'}")
    if Path(args.config) != root / QUAL_CONFIG:
        raise ValueError(f"--config must be {root / QUAL_CONFIG} (run-search-qual.toml), not {args.config}")
    output = Path(args.output)
    allowed = root / QUAL_OUTPUT_ROOT
    if (not output.is_absolute() or ".." in output.parts or not output.is_relative_to(allowed)
            or output == allowed or not output.resolve().is_relative_to(allowed.resolve())):
        raise ValueError(f"--output must be an absolute, plain path under {allowed}/ (run-search-qual), not {output}")


def main(argv=None) -> int:
    parser = pg_entry.build_parser()
    parser.prog = "run_search_qual_entry.py"
    args = parser.parse_args(argv)
    try:
        check_arguments(args)
    except ValueError as error:
        parser.error(str(error))
    return pg_entry.main(argv, hold_override=QUAL_SCOPE)


if __name__ == "__main__":
    raise SystemExit(main())
