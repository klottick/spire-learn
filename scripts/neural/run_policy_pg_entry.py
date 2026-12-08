#!/usr/bin/env python3.12
"""Update a stage-2 parent policy on sampled train rollouts in the CPU runtime.

The route is the pinned contract's rules epoch's (RUN-SEARCH M1 spec §1, N1):

- **A registry epoch** (``epoch_import.REGISTRY_EPOCHS``, gym-1.2.9): ``--batch-seq N`` names an admitted batch of the
  native registry, read only through ``run_policy_pg.load_admitted_batch`` (``--batch-scope``, default production;
  ``--search-identity FILE|none``, the batch's search identity); ``--rollouts`` is refused. The parent and reference
  are read once each, by their raw spelling, through the verified reader (the pinned import, or an admitted production
  entry) and the models are built from those bytes; the lineage (``run_policy_pg.check_lineage``, ``PG_REFERENCES``)
  is checked before the batch, which is bound before any rollout stream is read. The output records
  ``provenance.batch_seq``, ``provenance.input_config_sha256`` (the SHA-256 of the config bytes parsed) and a
  ``native`` block; it loads only once ``native_registry.py admit-policy`` admits it.
- **Any other epoch** (gym-1.2.4): ``--rollouts DIR ...``, the chunk-list loader ``load_rollout_rows`` and the round-0
  lineage, unchanged; ``--batch-seq``, ``--batch-scope`` and ``--search-identity`` are refused.

The config's ``reward`` (``run_policy_pg.REWARD_VARIANTS``: ``floors`` or ``floors+wins-v1``) is the return the update
trains: the lineage requires a non-base parent trained under the same variant, the batch is loaded under it (the win
counters reconciled for ``floors+wins-v1``), and the output records it as ``provenance.reward``. The legacy route
trains ``floors`` only.

PG is held in an epoch of ``TRAINING_HOLDS["pg"]`` (read at call time). The qualification entry
(``run_search_qual_entry.py``) lifts it in process through ``main(..., hold_override="qualification")``, accepted only
with ``--batch-scope qualification`` and passed on to the loader and the update, which recheck it.
"""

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
from spire_learn.neural import rollout_batch
from spire_learn.neural import run_policy as _run_policy
from spire_learn.neural.epoch_import import REGISTRY_EPOCHS, SCOPES, read_verified_run_policy, registry_entries
from spire_learn.neural.gym_contracts import PINNED_CONTRACT, require_epoch
from spire_learn.neural.run_policy import (
    ARCHITECTURE_V4, SUMMARY, TRAINING_HOLDS, TrainingHoldError, _load_run_policy, _load_run_policy_bytes,
    run_policy_epoch, save_run_policy_v4,
)
from spire_learn.neural.run_policy_pg import (
    HOLD_OVERRIDES, STALE_VALUE_HEADS, check_lineage, load_admitted_batch, load_rollout_rows, parse_pg_config,
    pg_base_roles, pg_update, rollout_epoch,
)

# Rules epochs in which PG updates are held (controller decision, 2026-12-04): an alias of PG's own run-policy training
# hold, kept for reference. ``check_hold`` reads ``run_policy.TRAINING_HOLDS["pg"]`` at call time, as
# ``load_rollout_rows``, ``load_admitted_batch`` and ``pg_update`` do.
PG_HOLD_EPOCHS = TRAINING_HOLDS["pg"]


class PgHoldError(TrainingHoldError):
    """PG updates are held in the pinned rules epoch."""


def check_hold(epoch: str, *, hold_override: str | None = None, scope: str = "production") -> None:
    """Refuse every PG update in a held epoch, before any model or rollout is read. The one explicit lift is a
    qualification batch's (``hold_override="qualification"`` with scope ``qualification``)."""
    if hold_override in HOLD_OVERRIDES and scope == "qualification":
        return
    if epoch in _run_policy.TRAINING_HOLDS["pg"]:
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


def _summary_identity(raw: bytes, what) -> tuple[dict, str, int]:
    summary = json.loads(raw)
    round_index = (summary.get("provenance") or {}).get("round")
    if summary.get("architecture") != ARCHITECTURE_V4 or type(round_index) is not int or round_index < 0:
        raise ValueError(f"{what}: expected a v4 policy with a recorded round")
    return summary, hashlib.sha256(raw).hexdigest(), round_index


def _policy_identity(directory: Path) -> tuple[dict, str, int]:
    return _summary_identity((Path(directory) / SUMMARY).read_bytes(), directory)


def _batch_seq(text: str) -> int:
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError("must be a positive registry sequence number")
    return int(text)


def build_parser() -> argparse.ArgumentParser:
    """The entry's argument parser (importable on the host: the supervisor's rehearsals parse renderings with it).
    ``--parent`` and ``--reference`` stay text: a registry epoch reads them by their raw spelling."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--parent", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--rollouts", type=Path, nargs="+",
                        help="the legacy route (a non-registry epoch): the rollout chunk directories")
    parser.add_argument("--batch-seq", type=_batch_seq, metavar="N",
                        help="a registry epoch: the admitted batch's registry seq")
    parser.add_argument("--batch-scope", choices=SCOPES,
                        help="a registry epoch: the scope the batch was admitted with (default production)")
    parser.add_argument("--search-identity", metavar="FILE|none",
                        help="a registry epoch: the batch's search identity (a JSON file of the six search provenance "
                             "values), or none for a batch played without search")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--combat-checkpoint", metavar="SHA", required=True,
                        help="checkpoint-directory SHA-256 of the combat player every rollout chunk must record")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def check_route(parser: argparse.ArgumentParser, args, epoch: str, hold_override: str | None) -> None:
    """N1: the registry route needs ``--batch-seq`` and ``--search-identity`` and refuses ``--rollouts``; the legacy
    route is the reverse. A usage error (exit 2) before anything is read."""
    if hold_override is not None and hold_override not in HOLD_OVERRIDES:
        raise ValueError(f"unknown hold_override {hold_override!r}; the only lift is 'qualification'")
    if epoch in REGISTRY_EPOCHS:
        if args.rollouts is not None:
            parser.error(f"--rollouts is refused in registry epoch {epoch}: an update reads only an admitted batch "
                         "(--batch-seq N)")
        if args.batch_seq is None:
            parser.error(f"--batch-seq is required in registry epoch {epoch}")
        if args.search_identity is None:
            parser.error(f"--search-identity FILE|none is required in registry epoch {epoch}")
        if hold_override is not None and args.batch_scope != "qualification":
            parser.error("the qualification hold lift needs --batch-scope qualification")
        return
    for flag, value in (("--batch-seq", args.batch_seq), ("--batch-scope", args.batch_scope),
                        ("--search-identity", args.search_identity)):
        if value is not None:
            parser.error(f"{flag} is only for a registry epoch; rules epoch {epoch} reads --rollouts")
    if not args.rollouts:
        parser.error(f"--rollouts is required in rules epoch {epoch}")
    if hold_override is not None:
        parser.error("the qualification hold lift applies only in a registry epoch")


def _search_identity(value: str) -> dict | None:
    """``none``, or the identity file read once and checked (six values, ``search_config_sha256 == SCFG``)."""
    if value == rollout_batch.NO_SEARCH:
        return None
    return rollout_batch.parse_search_identity(Path(value).read_bytes(), f"--search-identity {value}")


def _registry_update(args, epoch: str, hold_override: str | None, reward: str):
    """The registry route up to the update: the verified parent and reference, the lineage (under ``reward``), then
    the admitted batch (bound before any rollout stream is read, loaded under ``reward``), then the models from the
    bytes already read."""
    scope = args.batch_scope or "production"
    identity = _search_identity(args.search_identity)
    parent_files = read_verified_run_policy(args.parent, expected_epoch=epoch, purpose="warm_start")
    reference_files = read_verified_run_policy(args.reference, expected_epoch=epoch, purpose="evaluate")
    parent_summary, parent_sha, parent_round = _summary_identity(parent_files.summary, f"PG parent {args.parent}")
    ref_summary, ref_sha, ref_round = _summary_identity(reference_files.summary, f"PG reference {args.reference}")
    check_lineage(epoch=epoch, round=args.round, parent_summary=parent_summary, parent_sha=parent_sha,
                  parent_round=parent_round, ref_sha=ref_sha, ref_round=ref_round,
                  base_roles=pg_base_roles(epoch, registry_entries(epoch)), reward=reward)
    rows = load_admitted_batch(args.batch_seq, round=args.round, parent_sha256=parent_sha, search_identity=identity,
                               expected_epoch=epoch, combat_checkpoint_sha256=args.combat_checkpoint, scope=scope,
                               hold_override=hold_override, reward=reward)
    actor = _load_run_policy_bytes(parent_files, summary=parent_summary)
    reference = _load_run_policy_bytes(reference_files, summary=ref_summary)
    native = {"writer": "run_policy_pg_entry", "batch_seq": args.batch_seq, "batch_scope": scope,
              "search_identity": rollout_batch.search_identity_digest(identity)}
    extra = {"batch_seq": args.batch_seq, "batch_scope": scope, "search_identity": identity}
    return rows, actor, reference, parent_sha, ref_sha, native, extra


def _legacy_update(args, epoch: str, reward: str):
    """The legacy route, unchanged: ``--rollouts`` and the round-0 lineage (which trains ``floors`` only)."""
    parent, reference_dir = Path(args.parent), Path(args.reference)
    parent_summary, parent_sha, parent_round = _policy_identity(parent)
    ref_summary, ref_sha, ref_round = _policy_identity(reference_dir)
    require_epoch(update_epoch(parent, parent_summary, reference_dir, ref_summary, args.rollouts), epoch,
                  what=f"PG parent {parent}")
    check_lineage(epoch=epoch, round=args.round, parent_summary=parent_summary, parent_sha=parent_sha,
                  parent_round=parent_round, ref_sha=ref_sha, ref_round=ref_round, base_roles=frozenset(),
                  reward=reward)
    rows = load_rollout_rows(args.rollouts, round=args.round, parent_sha256=parent_sha,
                             combat_checkpoint_sha256=args.combat_checkpoint, expected_epoch=epoch)
    actor = _load_run_policy(parent, parent_summary, expected_epoch=epoch)
    reference = _load_run_policy(reference_dir, ref_summary, expected_epoch=epoch)
    return rows, actor, reference, parent_sha, ref_sha, None, {}


def main(argv=None, *, hold_override: str | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # A host tool: updates run in the pinned contract's rules epoch, whose route N1 fixes.
    pinned_epoch = PINNED_CONTRACT.rules_epoch
    check_route(parser, args, pinned_epoch, hold_override)

    try:
        check_hold(pinned_epoch, hold_override=hold_override, scope=args.batch_scope or "production")
        config_bytes = args.config.read_bytes()  # one snapshot, parsed and hashed
        config = parse_pg_config(config_bytes)
        config_sha = hashlib.sha256(config_bytes).hexdigest()
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("--output must be a new directory")
        _check_output(args.output.resolve())
        if pinned_epoch in REGISTRY_EPOCHS:
            rows, actor, reference, parent_sha, ref_sha, native, extra = _registry_update(args, pinned_epoch,
                                                                                          hold_override, config.reward)
        else:
            rows, actor, reference, parent_sha, ref_sha, native, extra = _legacy_update(args, pinned_epoch,
                                                                                        config.reward)
        cpu_start, wall_start = process_time(), perf_counter()
        report = pg_update(actor, reference, rows, config, hold_override=hold_override)
        summary = save_run_policy_v4(actor.model, actor.vocab, {
            "seed": report.seed, "lr": config.lr, "weight_decay": config.weight_decay, "batch": config.minibatch,
            "max_epochs": config.epochs, "value_weight": config.value_coef, "device": config.device,
            "threads": config.threads,
        }, args.output, rules_epoch=pinned_epoch, parents={
            "parent_summary_sha256": parent_sha, "reference_summary_sha256": ref_sha,
        }, provenance={
            "round": args.round, "dataset_sha256": rows.dataset_sha256, "rollout_chunks": rows.chunks,
            "rollout_runs": rows.total_runs, "censored_runs": rows.censored_runs, "censored_rows": rows.censored_rows,
            # User Ruling 2's truncations and the cap censors, each a boundary record, and the batch's censor rates.
            "truncations": list(rows.truncations), "censor_rates": rows.censor_rates,
            "combat_checkpoint_sha256": rows.combat_checkpoint_sha256, "stale_value_heads": list(STALE_VALUE_HEADS),
            "pg_report": asdict(report), "pg_config": asdict(config), "input_config_sha256": config_sha,
            # The return variant the targets were built under (spec §3); a later update's lineage requires it.
            "reward": config.reward,
            # The registry route binds the output to its admitted batch (admit-policy checks batch_seq).
            **extra,
            "learner": _learner_state(), "training_cpu_seconds": process_time() - cpu_start,
            "training_wall_seconds": perf_counter() - wall_start, "gpu_seconds": 0,
            "qualifications": ["RNG-001", "TIME-001", "simulator-only"],
        }, **({"native": native} if native is not None else {}))
    except Exception:
        traceback.print_exc()
        return 1
    print(json.dumps({"status": summary["status"], "round": args.round, "pg_report": asdict(report)},
                     sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
