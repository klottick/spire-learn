"""Stage-2 sampled rollout validation and CPU policy-gradient updates.

Two batch routes (RUN-SEARCH M1 spec §1, N1):

- **A registry epoch** (``epoch_import.REGISTRY_EPOCHS``, gym-1.2.9): an update reads only an admitted batch,
  ``load_admitted_batch``, which binds the registry's batch entry (round, parent, search identity, rules epoch, combat
  checkpoint, scope) before reading any chunk, then reads each chunk file once and checks its admitted digest. The
  lineage is ``check_lineage``'s ``PG_REFERENCES`` rule.
- **Any other epoch** (gym-1.2.4): the chunk-list loader ``load_rollout_rows`` and the round-0 lineage, unchanged; the
  loader refuses a registry epoch.

Both go through ``parse_rollout_chunks``, the one truncation parser.

**Reward variants** (spec §3, ``win_counters``): ``PgConfig.reward`` is ``floors`` (the plain floors return, today's
targets; the counters are never read) or ``floors+wins-v1``, which adds +2 per won elite and +10 per won boss settled
after the decision. Under ``floors+wins-v1`` the counters are required: an admitted batch's loader also reads each
chunk's admitted ``fights.jsonl`` once, and every run is reconciled by the one shared check
(``win_counters.check_win_counters``) before its rows are returned. The rows record their variant
(``RolloutRows.reward``, part of the verified payload), ``pg_update`` trains them only under that variant, and
``check_lineage`` refuses a parent trained under the other variant (the base roles carry none).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields as dataclass_fields
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tomllib
from types import MappingProxyType
import weakref

from spire_learn.neural import rollout_batch
from spire_learn.neural.censor import CAP_CENSOR_REASONS, FAULT_CENSOR_REASONS, detail_key
from spire_learn.neural.gym_contracts import require_epoch
from spire_learn.neural.run_policy import (
    RETURN_SCALE, SUMMARY, RunPolicyError, RunPolicyPlayerModel, _SHA256, _require_rules_epoch, _round0_batches,
    check_training_hold, collate, encode, sha256_file, to_tensors,
)
from spire_learn.neural.run_policy_features import ALL_TYPES
from spire_learn.neural.run_record import Option, RunStateRecord
from spire_learn.neural.win_counters import (
    FLOORS, REWARD_VARIANTS, WinCounterError, check_win_counters, require_reward,
)


MAX_CENSORED_SHARE = 0.02
_MAX_CENSORED = Fraction(1, 50)  # MAX_CENSORED_SHARE, exact: a batch is refused at censored > scheduled / 50
# PG trains only the return head, but the shared trunk still moves, so these heads go stale.
STALE_VALUE_HEADS = ("floor", "win")


@dataclass(frozen=True)
class PgConfig:
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 3
    minibatch: int = 2048
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    kl_coef: float = 0.05
    grad_clip: float = 1.0
    seed_base: int = 20261202
    rollout_runs: int = 0
    max_censored_share: float = MAX_CENSORED_SHARE
    threads: int = 8
    device: str = "cpu"
    # The return variant (spec §3, ``REWARD_VARIANTS``): ``floors`` (stage A arm A1) or ``floors+wins-v1`` (A2).
    reward: str = FLOORS

    def __post_init__(self):
        if type(self.reward) is not str or self.reward not in REWARD_VARIANTS:
            raise RunPolicyError(f"reward must be one of {sorted(REWARD_VARIANTS)}, not {self.reward!r}")
        for name in ("epochs", "minibatch", "threads", "seed_base", "rollout_runs"):
            value = getattr(self, name)
            minimum = 0 if name in ("seed_base", "rollout_runs") else 1
            if type(value) is not int or value < minimum:
                raise RunPolicyError(f"{name} must be an integer >= {minimum}")
        for name in ("lr", "weight_decay", "clip", "value_coef", "entropy_coef", "kl_coef",
                     "grad_clip", "max_censored_share"):
            if _number(getattr(self, name), name) < 0:
                raise RunPolicyError(f"{name} must be nonnegative")
        if self.lr == 0 or self.grad_clip == 0 or not 0 < self.clip < 1:
            raise RunPolicyError("lr and grad_clip must be positive, and clip must be between 0 and 1")
        if self.max_censored_share > MAX_CENSORED_SHARE:
            raise RunPolicyError(f"max_censored_share cannot exceed {MAX_CENSORED_SHARE}")
        if self.device != "cpu":
            raise RunPolicyError("PG requires device = 'cpu'")


def parse_pg_config(data: bytes) -> PgConfig:
    """A PG config from its bytes (the entry parses and hashes one snapshot)."""
    parsed = tomllib.loads(data.decode("utf-8"))
    unknown = sorted(set(parsed) - PgConfig.__dataclass_fields__.keys())
    if unknown:
        raise RunPolicyError(f"unknown PG config keys: {unknown}")
    return PgConfig(**parsed)


def load_pg_config(path: Path) -> PgConfig:
    return parse_pg_config(Path(path).read_bytes())


# The PG reference of each epoch that has one (spec §1 "PG reference"): gym-1.2.9's is the imported emerald-repaired
# policy ``PSHA`` (``epoch_import.PINNED_IMPORTS["stage2-policy"]``), whatever its recorded round. An epoch without an
# entry keeps the historical round-0 rule.
PG_REFERENCES: Mapping[str, str] = MappingProxyType({
    "gym-1.2.9": "fa3ba7845d94b1e9e594e57dc64b10350090f677afde49e3044b57c5d74b4f39",
})


def pg_base_roles(epoch: str, entries: Sequence[Mapping]) -> frozenset[str]:
    """The base roles a first parent may be in ``epoch`` (spec §1): its PG reference and every production
    ``boss-init`` entry of the registry ``entries`` (by summary SHA-256)."""
    if epoch not in PG_REFERENCES:
        raise RunPolicyError(f"rules epoch {epoch} has no PG reference")
    roles = {PG_REFERENCES[epoch]}
    roles.update(entry["digests"][SUMMARY] for entry in entries
                 if entry.get("kind") == "boss-init" and entry.get("scope") == "production")
    return frozenset(roles)


def check_lineage(*, epoch: str, round: int, parent_summary: Mapping, parent_sha: str, parent_round: int,
                  ref_sha: str, ref_round: int, base_roles, reward: str = FLOORS) -> None:
    """The update's parent and reference (``RunPolicyError`` on a refusal), under the update's ``reward`` variant.

    - An epoch with a ``PG_REFERENCES`` entry (gym-1.2.9): the reference is that policy, whatever its recorded round;
      the parent is from an earlier round; a parent among ``base_roles`` (the reference, an admitted ``boss-init``) is
      a first parent and carries no variant, and any other parent records the reference as its
      ``parents.reference_summary_sha256`` and was trained under this very variant (its ``provenance.reward``; spec §3
      "Lineage"). That a parent is admitted is the verified reader's to decide.
    - Any other epoch: the historical round-0 rule, unchanged (a round-0 reference; a round-0 parent is the reference;
      a later parent records it); it trains ``floors`` only (its chunks carry no win counters)."""
    if type(reward) is not str or reward not in REWARD_VARIANTS:
        raise RunPolicyError(f"reward must be one of {sorted(REWARD_VARIANTS)}, not {reward!r}")
    if epoch in PG_REFERENCES:
        reference = PG_REFERENCES[epoch]
        if ref_sha != reference:
            raise RunPolicyError(f"the PG reference must be {reference} in {epoch}, not {ref_sha}")
        if reference not in base_roles:
            raise RunPolicyError(f"the base roles {sorted(base_roles)} do not include the PG reference {reference}")
        if type(parent_round) is not int or type(round) is not int or parent_round >= round:
            raise RunPolicyError(f"PG requires a parent from an earlier round (parent round {parent_round}, "
                                 f"round {round})")
        if parent_sha in base_roles:
            return
        parents = parent_summary.get("parents") if isinstance(parent_summary, Mapping) else None
        recorded = parents.get("reference_summary_sha256") if isinstance(parents, Mapping) else None
        if recorded != reference:
            raise RunPolicyError(f"a parent that is not a base role records reference {reference}; parent "
                                 f"{parent_sha} records {recorded!r}")
        provenance = parent_summary.get("provenance") if isinstance(parent_summary, Mapping) else None
        trained = provenance.get("reward") if isinstance(provenance, Mapping) else None
        if trained is None:
            raise RunPolicyError(f"parent {parent_sha} is not a base role and records no reward variant; a later "
                                 f"parent must have been trained under {reward!r}")
        if type(trained) is not str or trained != reward:
            raise RunPolicyError(f"parent {parent_sha} was trained under reward {trained!r}, not {reward!r}: a variant "
                                 "continues only its own lineage")
        return
    if reward != FLOORS:
        raise RunPolicyError(f"rules epoch {epoch} trains only the {FLOORS!r} return (its rollouts carry no win "
                             f"counters), not {reward!r}")
    if ref_round != 0:
        raise RunPolicyError("PG requires a round-0 reference and a parent from an earlier round")
    if parent_round >= round:
        raise RunPolicyError("PG requires a round-0 reference and a parent from an earlier round")
    if parent_round == 0 and parent_sha != ref_sha:
        raise RunPolicyError("round-0 parent and reference must be the same policy")
    parents = parent_summary.get("parents") if isinstance(parent_summary, Mapping) else None
    if parent_round > 0 and (parents or {}).get("reference_summary_sha256") != ref_sha:
        raise RunPolicyError("reference must match the parent's round-0 reference")


@dataclass(frozen=True)
class RolloutRow:
    run: str
    decision: int
    type: str
    record: RunStateRecord
    options: tuple[Option, ...]
    chosen: int
    logp: float
    return_to_go: float
    # The win counters settled before the decision (``floors+wins-v1``; None under ``floors``, which never reads them).
    elites_won_before: int | None = None
    bosses_won_before: int | None = None


@dataclass(frozen=True)
class RolloutRows(Sequence[RolloutRow]):
    rows: tuple[RolloutRow, ...]
    round: int
    total_runs: int
    censored_runs: int
    censored_rows: int
    dataset_sha256: str
    chunks: tuple[dict, ...]
    combat_checkpoint_sha256: str
    rules_epoch: str  # the epoch every chunk was checked against (load_rollout_rows's expected_epoch)
    # Every censored run's boundary record (user Ruling 2's truncation and the caps): ``{run, reason, detail_key,
    # committed_decisions, rows_masked}``, in chunk and runs.jsonl order; ``detail_key`` is None for a cap censor.
    truncations: tuple[dict, ...]
    # ``{scheduled, censored, fault, cap, rows_masked_share}``: run counts over the scheduled denominator, and the
    # share of the batch's policy rows that the censored runs masked.
    censor_rates: dict
    # An admitted batch's registry seq, search identity (None: played without search) and scope; None on the legacy
    # chunk-list route.
    batch_seq: int | None = None
    search_identity: dict | None = None
    scope: str | None = None
    # The return variant the targets were built under (``REWARD_VARIANTS``); ``pg_update`` trains only under it.
    reward: str = FLOORS

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def _number(value, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise RunPolicyError(f"{label} must be a finite number")
    return float(value)


def _jsonl_records(lines: Iterable[bytes], label: object) -> Iterator[tuple[bytes, dict]]:
    """Each nonblank JSON-object line of ``lines`` with its raw bytes; ``label`` names the source in errors."""
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        data = json.loads(line)
        if not isinstance(data, dict):
            raise RunPolicyError(f"{label}:{number}: expected a JSON object")
        yield line, data


def _jsonl_bytes(path: Path) -> Iterator[tuple[bytes, dict]]:
    with path.open("rb") as handle:
        yield from _jsonl_records(handle, path)


def rollout_epoch(directory: Path) -> object:
    """A rollout chunk's recorded rules epoch (``provenance.rules_epoch``; None when the summary records none)."""
    path = Path(directory) / SUMMARY
    if not path.is_file():
        raise RunPolicyError(f"{directory}: missing summary.json for completed rollout chunk")
    summary = json.loads(path.read_bytes())
    provenance = summary.get("provenance") if isinstance(summary, dict) else None
    return provenance.get("rules_epoch") if isinstance(provenance, dict) else None


def _read_chunk(directory: Path, round_index: int, parent_sha256: str,
                combat_checkpoint_sha256: str, expected_epoch: str) -> tuple[bytes, dict, int]:
    path = directory / SUMMARY
    if not path.is_file():
        raise RunPolicyError(f"{directory}: missing summary.json for completed rollout chunk")
    raw = path.read_bytes()
    provenance, count = _check_chunk_summary(directory, raw, round_index, parent_sha256, combat_checkpoint_sha256,
                                             expected_epoch)
    return raw, provenance, count


def _check_chunk_summary(directory, raw: bytes, round_index: int, parent_sha256: str, combat_checkpoint_sha256: str,
                         expected_epoch: str) -> tuple[dict, int]:
    """A completed sampled ``stage2-train`` chunk summary (its bytes) of ``round_index``, played by the parent and the
    pinned combat checkpoint in ``expected_epoch``; returns its provenance and completed run count."""
    summary = json.loads(raw)
    provenance = summary.get("provenance") or {}
    require_epoch(provenance.get("rules_epoch"), expected_epoch, what=f"rollout chunk {directory}")
    panel = provenance.get("panel") or {}
    stage2 = provenance.get("stage2") or {}
    if (summary.get("schema") != "spire-learn-full-run-v1" or summary.get("status", "complete") != "complete"
            or provenance.get("partition") != "train" or panel.get("name") != "stage2-train"
            or panel.get("partition") != "train" or panel.get("replica") != 200):
        raise RunPolicyError(f"{directory}: expected a completed stage2-train chunk on replica 200")
    if any(type(value) is not int or value != round_index for value in (panel.get("round"), stage2.get("round"))):
        raise RunPolicyError(f"{directory}: rollout chunk has the wrong round")
    if stage2.get("policy_summary_sha256") != parent_sha256:
        raise RunPolicyError(f"{directory}: rollout chunk has the wrong parent policy")
    if stage2.get("sample") is not True:
        raise RunPolicyError(f"{directory}: rollout chunk must be sampled")
    if (provenance.get("checkpoint") or {}).get("sha256") != combat_checkpoint_sha256:
        raise RunPolicyError(f"{directory}: rollout chunk was not played with the pinned combat checkpoint")
    count = (summary.get("aggregates") or {}).get("runs")
    if type(count) is not int or count < 1:
        raise RunPolicyError(f"{directory}: expected a positive completed run count")
    return provenance, count


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _policy_row(data: dict, returns: dict, round_index: int, parent_sha256: str, *, masked: bool = False,
                totals: Mapping | None = None, weights: tuple[float, float] | None = None) -> RolloutRow | None:
    """A validated policy decision row with its return-to-go; for a ``masked`` row (a censored run), every field is
    validated but no target is built (its run's return is partial), and None is returned.

    ``weights`` (a ``REWARD_VARIANTS`` value other than ``floors``) adds ``e * (elites_won - elites_won_before) + b *
    (bosses_won - bosses_won_before)`` from the run's ``totals`` and the row's counters (which the caller reconciles
    with ``check_win_counters``); without it the counters are not read."""
    run = data.get("run")
    if not isinstance(run, str) or run not in returns:
        raise RunPolicyError(f"{run!r}: policy decision has no matching run in this chunk")
    if data.get("partition") != "train":
        raise RunPolicyError(f"{run}: policy decision must use the train partition")
    if type(data.get("round")) is not int or data["round"] != round_index:
        raise RunPolicyError(f"{run}: policy decision has the wrong round")
    if data.get("policy_summary_sha256") != parent_sha256:
        raise RunPolicyError(f"{run}: policy decision has the wrong parent policy")
    if data.get("sampled") is not True:
        raise RunPolicyError(f"{run}: policy decision must be sampled")
    logp = _number(data.get("logp"), f"{run}: logp")
    if logp > 0:
        raise RunPolicyError(f"{run}: logp must be nonpositive")
    index, kind, chosen = data.get("decision"), data.get("type"), data.get("chosen")
    if type(index) is not int or index < 0 or kind not in ALL_TYPES or data["rule"] != f"policy:{kind}":
        raise RunPolicyError(f"{run}: invalid policy decision index or type")
    options = tuple(Option.from_json(option) for option in data["options"])
    if type(chosen) is not int or not 0 <= chosen < len(options):
        raise RunPolicyError(f"{run}: chosen must index a recorded option")
    virtual = data.get("virtual", False)
    if type(virtual) is not bool or (virtual and (kind != "emerald_reward" or options[chosen].kind != "skip")):
        raise RunPolicyError(f"{run}: invalid virtual policy decision")
    before = _number(data.get("return_before"), f"{run}: return_before")
    record = RunStateRecord.from_json(data["record"])
    if masked:
        return None
    target = _number(returns[run] - before, f"{run}: return-to-go")
    if weights is None:
        return RolloutRow(run, index, kind, record, options, chosen, logp, target)
    elites, bosses = data.get("elites_won_before"), data.get("bosses_won_before")
    if not (_count(elites) and _count(bosses)):
        raise RunPolicyError(f"{run}: decision {index} records no win counters (elites_won_before {elites!r}, "
                             f"bosses_won_before {bosses!r})")
    won_elites, won_bosses = totals[run]
    bonus = weights[0] * (won_elites - elites) + weights[1] * (won_bosses - bosses)
    target = _number(target + bonus, f"{run}: return-to-go")
    return RolloutRow(run, index, kind, record, options, chosen, logp, target, elites, bosses)


@dataclass(frozen=True)
class RolloutChunk:
    """One rollout chunk's bytes, as its loader read them (once): the parser never opens a file."""

    label: str  # names the chunk in errors (its directory)
    runs: bytes  # runs.jsonl
    decisions: bytes  # policy_decisions.jsonl
    expected_runs: int  # the chunk summary's completed run count
    fights: bytes | None = None  # fights.jsonl: read (and required) only under a reward that reads the win counters


@dataclass(frozen=True)
class ParsedRollouts:
    """``parse_rollout_chunks``'s result: the eligible rows and the batch's truncation record."""

    rows: tuple[RolloutRow, ...]
    dataset_sha256: str  # SHA-256 of the eligible rows' raw lines, in chunk and source-line order
    total_runs: int
    censored_runs: int
    censored_rows: int  # policy rows of censored runs, masked
    chunk_censored: tuple[int, ...]  # censored runs per chunk, in chunk order
    truncations: tuple[dict, ...]  # RolloutRows.truncations
    censor_rates: dict  # RolloutRows.censor_rates


def _censor_boundary(run: str, data: dict) -> dict | None:
    """A ``runs.jsonl`` row's truncation boundary (``rows_masked`` still 0), or None for an uncensored run.

    A fault censor (user Ruling 2) needs a ``censor_detail`` that passes ``censor.detail_key``; a cap censor has no
    detail key. Either needs ``decisions``, the committed count (the faulting action included), an integer >= 1. Any
    other ``censor_reason`` on a censored run, and any reason on an uncensored one, is refused."""
    censored, reason = data.get("censored"), data.get("censor_reason")
    if type(censored) is not bool:
        raise RunPolicyError(f"{run}: censored must be a boolean")
    if not censored:
        if reason is not None:
            raise RunPolicyError(f"{run}: an uncensored run records censor reason {reason!r}")
        return None
    if reason in FAULT_CENSOR_REASONS:
        try:
            key = detail_key(reason, data.get("censor_detail"))
        except ValueError:
            raise RunPolicyError(f"{run}: fault censor {reason} has malformed detail") from None
    elif reason in CAP_CENSOR_REASONS:
        key = None
    else:
        raise RunPolicyError(f"{run}: unknown censor reason {reason!r} (expected one of "
                             f"{', '.join(CAP_CENSOR_REASONS + FAULT_CENSOR_REASONS)})")
    decisions = data.get("decisions")
    if type(decisions) is not int or decisions < 1:
        raise RunPolicyError(f"{run}: a censored run's decisions must be an integer >= 1")
    return {"run": run, "reason": reason, "detail_key": key, "committed_decisions": decisions, "rows_masked": 0}


def parse_rollout_chunks(chunks: Iterable[RolloutChunk], *, scheduled: int, round: int,
                         parent_sha256: str, reward: str = FLOORS) -> ParsedRollouts:
    """Join sampled train decisions to their runs' returns, masking every censored run whole (spec 5hx).

    The one truncation parser for every PG batch loader. User Ruling 2 makes a fault censor (``capacity`` or
    ``issued_combat_cards``) a training truncation; its run row is the trusted boundary record, and each of its
    decision rows must lie below ``decisions``. No row of a censored run (a fault or a cap) enters either loss: the
    Monte Carlo targets need the whole trajectory. ``scheduled`` is the batch's unique scheduled run count, which the
    chunks' runs must equal; the batch is refused when more than 2% of it is censored, or when no row is eligible.
    ``chunks`` is consumed in order, once, so a loader may yield each chunk's bytes as it reads them.

    ``reward`` (spec §3): under ``floors`` the targets are ``episode_return - return_before`` and no counter, and no
    fight row, is read. Under ``floors+wins-v1`` each chunk's ``fights`` bytes and every counter are required, every
    decision and fight row must be owned by a run of its chunk, each run (censored ones included) must pass
    ``win_counters.check_win_counters``, and each eligible row's target adds its run's bonus for the wins settled
    after it.
    """
    try:
        weights = REWARD_VARIANTS[require_reward(reward)]
    except WinCounterError as error:
        raise RunPolicyError(str(error)) from None
    counted = reward != FLOORS
    if type(scheduled) is not int or scheduled < 1:
        raise RunPolicyError("the scheduled run count must be a positive integer")
    rows, truncations, chunk_censored = [], [], []
    run_ids: set[str] = set()
    policy_rows = censored_rows = 0
    digest = hashlib.sha256()
    for chunk in chunks:
        returns, boundaries, seen = {}, {}, set()
        # Under a counted reward: each run's row, its won totals, and its decision and fight rows, for the check.
        run_rows, totals, owned_rows, owned_fights = {}, {}, {}, {}
        for _, data in _jsonl_records(io.BytesIO(chunk.runs), f"{chunk.label}/runs.jsonl"):
            run = data.get("run_id")
            if not isinstance(run, str) or not run or run in run_ids:
                raise RunPolicyError(f"{chunk.label}: invalid or duplicate rollout run ID {run!r}")
            run_ids.add(run)
            returns[run] = _number(data.get("episode_return"), f"{run}: episode_return")
            boundary = _censor_boundary(run, data)
            if boundary is not None:
                boundaries[run] = boundary
            if counted:
                elites, bosses = data.get("elites_won"), data.get("bosses_won")
                if not (_count(elites) and _count(bosses)):
                    raise RunPolicyError(f"{run}: {reward} needs the run's win counters (elites_won {elites!r}, "
                                         f"bosses_won {bosses!r})")
                run_rows[run], totals[run], owned_rows[run], owned_fights[run] = data, (elites, bosses), [], []
        if len(returns) != chunk.expected_runs:
            raise RunPolicyError(f"{chunk.label}: completed run count disagrees with runs.jsonl")
        if counted and chunk.fights is None:
            raise RunPolicyError(f"{chunk.label}: {reward} needs the chunk's fights.jsonl to reconcile its win "
                                 "counters")

        for raw_line, data in _jsonl_records(io.BytesIO(chunk.decisions), f"{chunk.label}/policy_decisions.jsonl"):
            rule = data.get("rule")
            if not isinstance(rule, str):
                raise RunPolicyError(f"{chunk.label}: decision rule must be a string")
            # Every decision row of a censored run, whatever its rule, lies inside the run's boundary.
            run = data.get("run")
            boundary = boundaries.get(run) if isinstance(run, str) else None
            if boundary is not None:
                index = data.get("decision")
                if type(index) is not int or index < 0:
                    raise RunPolicyError(f"{run}: censored run's {rule} row has an invalid decision index")
                if index >= boundary["committed_decisions"]:
                    raise RunPolicyError(f"{run}: decision row {index} ({rule}) is past the censored run's "
                                         f"boundary ({boundary['committed_decisions']} committed decisions)")
            if counted:
                if not isinstance(run, str) or run not in owned_rows:
                    raise RunPolicyError(f"{chunk.label}: decision row of {run!r}, not a run of this chunk")
                owned_rows[run].append(data)
            if not rule.startswith("policy:"):
                continue
            row = _policy_row(data, returns, round, parent_sha256, masked=boundary is not None,
                              totals=totals, weights=weights if counted else None)
            key = (run, data["decision"], data.get("virtual", False))
            if key in seen:
                raise RunPolicyError(f"{chunk.label}: duplicate policy decision {key!r}")
            seen.add(key)
            policy_rows += 1
            if boundary is not None:
                # Masked: its fields are validated, its target never built (the run's return is partial).
                boundary["rows_masked"] += 1
                censored_rows += 1
                continue
            digest.update(raw_line)
            rows.append(row)
        if counted:
            for _, fight in _jsonl_records(io.BytesIO(chunk.fights), f"{chunk.label}/fights.jsonl"):
                owner = fight.get("run_id")
                if not isinstance(owner, str) or owner not in owned_fights:
                    raise RunPolicyError(f"{chunk.label}: fight row {fight.get('case_id')!r} of {owner!r}, not a run "
                                         "of this chunk")
                owned_fights[owner].append(fight)
            for run, data in run_rows.items():
                try:
                    check_win_counters(data, owned_rows[run], owned_fights[run])
                except WinCounterError as error:
                    raise RunPolicyError(f"{chunk.label}: {error}") from None
        truncations.extend(boundaries.values())
        chunk_censored.append(len(boundaries))

    if len(run_ids) != scheduled:
        raise RunPolicyError(f"the chunks hold {len(run_ids)} runs, not the {scheduled} scheduled")
    if not rows:
        raise RunPolicyError("no eligible sampled rollout decisions")
    censored = len(truncations)
    if censored > _MAX_CENSORED * scheduled:
        raise RunPolicyError(f"{censored}/{scheduled} runs censored (limit {MAX_CENSORED_SHARE:.0%} of the "
                             f"scheduled runs)")
    fault = sum(item["reason"] in FAULT_CENSOR_REASONS for item in truncations)
    rates = {"scheduled": scheduled, "censored": censored, "fault": fault, "cap": censored - fault,
             "rows_masked_share": censored_rows / policy_rows}
    return ParsedRollouts(tuple(rows), digest.hexdigest(), len(run_ids), censored, censored_rows,
                          tuple(chunk_censored), tuple(truncations), rates)


def load_rollout_rows(chunk_dirs: Sequence[Path], *, round: int, parent_sha256: str,
                      combat_checkpoint_sha256: str, expected_epoch: str) -> RolloutRows:
    """Join sampled train decisions to completed run returns in sorted chunk and source-line order.

    Every chunk must have been played by the combat checkpoint ``combat_checkpoint_sha256``, in the rules epoch
    ``expected_epoch`` (its ``provenance.rules_epoch``), which the rows carry. Refused in an epoch where ``pg`` is held.
    The rows go through ``parse_rollout_chunks``, with the chunk summaries' run counts as the scheduled denominator.

    The legacy route only: a registry epoch (``epoch_import.REGISTRY_EPOCHS``) is refused, so gym-1.2.9 chunks load
    only as an admitted batch (``load_admitted_batch``).
    """
    check_training_hold(expected_epoch, trainer="pg")
    from spire_learn.neural.epoch_import import REGISTRY_EPOCHS

    if expected_epoch in REGISTRY_EPOCHS:
        raise RunPolicyError(f"rules epoch {expected_epoch} is a registry epoch: its rollouts load only as an admitted "
                             "batch (load_admitted_batch), never as a list of chunk directories")
    if type(round) is not int or not 0 <= round < 64:
        raise RunPolicyError("rollout round must be an integer in [0, 64)")
    if not isinstance(parent_sha256, str) or not _SHA256.fullmatch(parent_sha256):
        raise RunPolicyError("parent policy SHA-256 must be 64 lowercase hex characters")
    if not isinstance(combat_checkpoint_sha256, str) or not _SHA256.fullmatch(combat_checkpoint_sha256):
        raise RunPolicyError("combat checkpoint SHA-256 must be 64 lowercase hex characters")

    sources = []
    for directory in sorted(map(Path, chunk_dirs)):
        sources.append((directory, *_read_chunk(directory, round, parent_sha256, combat_checkpoint_sha256,
                                                 expected_epoch)))
    chunks = []

    def read() -> Iterator[RolloutChunk]:
        for directory, summary_raw, provenance, expected_count in sources:
            runs_raw = (directory / "runs.jsonl").read_bytes()
            chunks.append({"path": str(directory), "summary_sha256": hashlib.sha256(summary_raw).hexdigest(),
                           "runs_sha256": hashlib.sha256(runs_raw).hexdigest(),
                           "provenance": provenance, "runs": expected_count})
            yield RolloutChunk(str(directory), runs_raw, (directory / "policy_decisions.jsonl").read_bytes(),
                               expected_count)

    parsed = parse_rollout_chunks(read(), scheduled=sum(source[3] for source in sources), round=round,
                                  parent_sha256=parent_sha256)
    for chunk, censored in zip(chunks, parsed.chunk_censored, strict=True):
        chunk["censored_runs"] = censored
    return RolloutRows(parsed.rows, round, parsed.total_runs, parsed.censored_runs, parsed.censored_rows,
                       parsed.dataset_sha256, tuple(chunks), combat_checkpoint_sha256, expected_epoch,
                       parsed.truncations, parsed.censor_rates)


HOLD_OVERRIDES = ("qualification",)

# The rows ``load_admitted_batch`` issued (fix rounds 1 and 2, I1): ``id(rows) -> _Issued``, recorded from the
# verified registry entry and the rows themselves when the loader builds them. ``RolloutRows`` is public, and its
# frozen fields (and its rows') can still be changed with ``object.__setattr__``; anyone can also construct one, or
# ``dataclasses.replace`` one. Only this module's loader adds to the table, an entry vanishes with its rows (a weak
# reference, so a recycled ``id`` never inherits it), and rows are looked up by identity alone: an issued object is
# held to the epoch, scope and batch recorded at issue (any changed field is refused, never re-read) and to the
# digest of its complete training payload, rechecked before torch is imported.
_ISSUED_BATCHES: dict[int, "_Issued"] = {}
# The fields whose values pg_update (or its caller's provenance) reads, besides the rows themselves.
_PAYLOAD_FIELDS = ("round", "total_runs", "censored_runs", "censored_rows", "dataset_sha256", "chunks",
                   "combat_checkpoint_sha256", "rules_epoch", "truncations", "censor_rates", "batch_seq",
                   "search_identity", "scope", "reward")


@dataclass(frozen=True)
class _Issued:
    reference: object  # weakref.ref to the issued rows
    batch_seq: int
    scope: str
    rules_epoch: str
    payload_sha256: str
    reward: str  # the variant the loader built the targets under (Task 8)


_DIGEST_PRIMITIVES = (str, int, float, bool)


def _digest_value(value, what: str):
    """``value`` as plain JSON data, checking exact types all the way down: exactly ``str``, ``int``, ``float``
    (finite), ``bool`` or ``None``; exactly a ``tuple`` or ``list`` of such values; exactly a ``dict`` with exactly
    ``str`` keys. Anything else (a subclass, a substitute with the same text, another container) is refused, so what
    is hashed is what the update reads. Every type test is by identity: ``kind in (...)`` or ``kind == t`` would let a
    metaclass's ``__eq__`` admit a subclass as a built-in type (fix round 4)."""
    kind = type(value)
    if value is None or any(kind is primitive for primitive in _DIGEST_PRIMITIVES):
        if kind is float and not math.isfinite(value):
            raise RunPolicyError(f"the rollout rows' {what} is not finite")
        return value
    if kind is tuple or kind is list:
        return [_digest_value(item, f"{what}[{index}]") for index, item in enumerate(value)]
    if kind is dict:
        out = {}
        for key, item in value.items():
            if type(key) is not str:
                raise RunPolicyError(f"the rollout rows' {what} has a {type(key).__name__} key, not str")
            out[key] = _digest_value(item, f"{what}.{key}")
        return out
    raise RunPolicyError(f"the rollout rows' {what} is a {kind.__module__}.{kind.__qualname__}, not plain data")


def _digest_dataclass(value, expected: type, what: str) -> dict:
    """An exact ``expected`` dataclass instance as ``{field: value}``, read field by field (each value as
    ``_digest_value`` checks it)."""
    if type(value) is not expected:
        raise RunPolicyError(f"the rollout rows' {what} is a {type(value).__module__}.{type(value).__qualname__}, not "
                             f"{expected.__qualname__}")
    return {item.name: _digest_value(getattr(value, item.name), f"{what}.{item.name}")
            for item in dataclass_fields(expected)}


def _digest_row(row, index: int) -> dict:
    """One row's training values as plain data: the exact ``RolloutRow``'s fields, its record an exact
    ``RunStateRecord`` and its options an exact tuple of exact ``Option`` values, each field read and checked."""
    what = f"row {index}"
    if type(row) is not RolloutRow:
        raise RunPolicyError(f"the rollout rows hold a {type(row).__name__}, not a RolloutRow")
    out = {}
    for item in dataclass_fields(RolloutRow):
        value = getattr(row, item.name)
        if item.name == "record":
            out["record"] = _digest_dataclass(value, RunStateRecord, f"{what}.record")
        elif item.name == "options":
            if type(value) is not tuple:
                raise RunPolicyError(f"the rollout rows' {what}.options is a {type(value).__name__}, not a tuple")
            out["options"] = [_digest_dataclass(option, Option, f"{what}.options[{number}]")
                              for number, option in enumerate(value)]
        else:
            out[item.name] = _digest_value(value, f"{what}.{item.name}")
    return out


def _payload_sha256(rows: object) -> str:
    """The SHA-256 of everything an update trains on or records, streamed row by row: every ``_PAYLOAD_FIELDS`` value
    and every row in order (its run, decision, type, record, options, chosen option, behaviour log-probability and
    return-to-go), each built from the actual field values with exact types checked recursively (``_digest_row``,
    ``_digest_value``) and hashed as canonical JSON. ``rows`` must be exactly a ``RolloutRows``: a subclass (or an
    issued object whose ``__class__`` was reassigned) could serve one value to the digest and another to training
    through a property or ``__getattribute__`` (fix round 4)."""
    if type(rows) is not RolloutRows:
        raise RunPolicyError(f"the rollout rows are a {type(rows).__module__}.{type(rows).__qualname__}, not "
                             "RolloutRows")
    try:
        header = {name: getattr(rows, name) for name in _PAYLOAD_FIELDS}
        payload = getattr(rows, "rows")
    except AttributeError as error:
        raise RunPolicyError(f"the rollout rows' training payload cannot be digested ({error})") from None
    if type(payload) is not tuple:
        raise RunPolicyError(f"the rollout rows' rows is a {type(payload).__name__}, not a tuple")
    digest = hashlib.sha256(rollout_batch.canonical_json(_digest_value(header, "header")))
    digest.update(len(payload).to_bytes(8, "big"))
    for index, row in enumerate(payload):
        digest.update(b"\n" + rollout_batch.canonical_json(_digest_row(row, index)))
    return digest.hexdigest()


def _issue_batch_rows(rows: "RolloutRows", entry: Mapping) -> "RolloutRows":
    key = id(rows)

    def forget(_reference, key=key) -> None:
        _ISSUED_BATCHES.pop(key, None)

    _ISSUED_BATCHES[key] = _Issued(weakref.ref(rows, forget), entry["seq"], entry["scope"], entry["rules_epoch"],
                                   _payload_sha256(rows), rows.reward)
    return rows


def _issued_batch(rows: object) -> _Issued | None:
    """What ``load_admitted_batch`` recorded when it issued these very rows (looked up by identity alone), or None
    if it did not issue them. The caller must hold issued rows to the record, never to their current fields."""
    issued = _ISSUED_BATCHES.get(id(rows))
    if issued is None or issued.reference() is not rows:
        return None
    return issued


def _check_issued_fields(rows: object, issued: _Issued) -> None:
    """Issued rows still carry the epoch, scope, batch and reward recorded at issue (a changed field is refused, never
    followed: an issued object never takes the historical route). Its type must still be exactly ``RolloutRows``,
    and each field's type is compared by identity before its value, so no substitute's code runs here (fix round
    4)."""
    if type(rows) is not RolloutRows:
        raise RunPolicyError(f"the rollout rows load_admitted_batch issued (batch {issued.batch_seq}) were changed "
                             f"after issue: they are a {type(rows).__module__}.{type(rows).__qualname__}, not "
                             "RolloutRows")
    recorded = {"batch_seq": issued.batch_seq, "scope": issued.scope, "rules_epoch": issued.rules_epoch,
                "reward": issued.reward}
    for name, value in recorded.items():
        current = getattr(rows, name, None)
        if type(current) is not type(value) or current != value:
            raise RunPolicyError(f"the rollout rows load_admitted_batch issued (batch {issued.batch_seq}) were changed "
                                 f"after issue: {name} is {current!r}, not the issued {value!r}")


def _check_issued_payload(rows: object, issued: _Issued) -> None:
    """Issued rows' complete training payload still has the digest recorded at issue."""
    if _payload_sha256(rows) != issued.payload_sha256:
        raise RunPolicyError(f"the rollout rows load_admitted_batch issued (batch {issued.batch_seq}) were changed "
                             "after issue: their training payload is not the one the loader verified")


def _check_pg_hold(epoch: str, *, scope: str, hold_override: str | None) -> None:
    """The PG hold, or its one explicit lift (C19): ``hold_override="qualification"`` is accepted only for a
    qualification-scope batch, which then skips the hold; anything else checks the hold as usual."""
    if hold_override is None:
        check_training_hold(epoch, trainer="pg")
        return
    if hold_override not in HOLD_OVERRIDES:
        raise RunPolicyError(f"unknown PG hold override {hold_override!r}; the only lift is 'qualification'")
    if scope != "qualification":
        raise RunPolicyError(f"the qualification hold lift applies only to a qualification-scope batch, not "
                             f"scope {scope!r}")


def _admitted_batch_entry(batch: int, *, round: int, parent_sha256: str, search_identity, expected_epoch: str,
                          combat_checkpoint_sha256: str, scope: str) -> dict:
    """The registry's batch entry ``batch``, required to be exactly the requested batch: nothing is read beyond the
    registry until this holds."""
    from spire_learn.neural.epoch_import import REGISTRY_EPOCHS, registry_entries

    if type(batch) is not int or batch < 1:
        raise RunPolicyError(f"the batch must be a positive registry sequence number, not {batch!r}")
    if expected_epoch not in REGISTRY_EPOCHS:
        raise RunPolicyError(f"rules epoch {expected_epoch} is not a registry epoch; its rollouts load as a chunk "
                             "list (load_rollout_rows)")
    entries = registry_entries(expected_epoch)
    if batch > len(entries):
        raise RunPolicyError(f"the {expected_epoch} native registry has no entry {batch}")
    entry = entries[batch - 1]
    if entry["kind"] != "batch":
        raise RunPolicyError(f"registry entry {batch} is a {entry['kind']} entry, not a batch")
    requested = {"scope": scope, "round": round, "parent": parent_sha256, "rules epoch": expected_epoch,
                 "combat checkpoint": combat_checkpoint_sha256,
                 "search identity": None if search_identity is None else dict(search_identity)}
    recorded = {"scope": entry["scope"], "round": entry["round"], "parent": entry["parent_sha256"],
                "rules epoch": entry["rules_epoch"], "combat checkpoint": entry["combat_checkpoint_sha256"],
                "search identity": entry["search_identity"]}
    for name, value in requested.items():
        if recorded[name] != value or type(recorded[name]) is not type(value):
            raise RunPolicyError(f"batch {batch} has {name} {recorded[name]!r}, not the requested {name} {value!r}; "
                                 f"an update reads only the batch it was asked for (e.g. scope {entry['scope']}, "
                                 f"round {entry['round']})")
    return entry


def load_admitted_batch(batch: int, *, round: int, parent_sha256: str, search_identity, expected_epoch: str,
                        combat_checkpoint_sha256: str, scope: str = "production",
                        hold_override: str | None = None, reward: str = FLOORS) -> RolloutRows:
    """The rows of admitted batch ``batch`` (its registry seq) of ``expected_epoch``'s native registry (spec §3).

    The batch entry's round, parent, search identity (None: no search), recorded rules epoch, recorded combat
    checkpoint and scope must equal the requested values before any chunk file is opened. Each job's chunk is then
    found under this checkout's root from its job ID (``rollout_batch.rollout_job_directory``) and reached with
    no-follow opens; ``summary.json``, ``runs.jsonl`` and ``policy_decisions.jsonl`` are each read once, their bytes
    must have the digests the batch admitted, and those same bytes are parsed. The chunks' recorded ranges must tile
    the admitted index set, and each chunk's run rows must be exactly its range; the rows then go through
    ``parse_rollout_chunks`` with the index set's cardinality (spares included, replaced chunks excluded) as the
    scheduled denominator. Refused, before anything is read, where ``pg`` is held, unless the one explicit lift
    (``hold_override="qualification"``, a qualification batch) applies.

    ``reward`` (spec §3) is the variant the targets are built under, recorded on the rows: under ``floors+wins-v1``
    each chunk's admitted ``fights.jsonl`` is read once too (digest-checked like the rest) and the parser reconciles
    every run's win counters; under ``floors`` no fight row or counter is read."""
    from spire_learn.neural import epoch_import as ei

    try:
        require_reward(reward)
    except WinCounterError as error:
        raise RunPolicyError(str(error)) from None
    names = (SUMMARY, "runs.jsonl", "policy_decisions.jsonl", *(("fights.jsonl",) if reward != FLOORS else ()))
    if not isinstance(scope, str) or scope not in ei.SCOPES:
        raise RunPolicyError(f"scope must be one of {ei.SCOPES}, not {scope!r}")
    _check_pg_hold(expected_epoch, scope=scope, hold_override=hold_override)
    if type(round) is not int or not 0 <= round < 64:
        raise RunPolicyError("rollout round must be an integer in [0, 64)")
    for name, value in (("parent policy", parent_sha256), ("combat checkpoint", combat_checkpoint_sha256)):
        if not isinstance(value, str) or not _SHA256.fullmatch(value):
            raise RunPolicyError(f"{name} SHA-256 must be 64 lowercase hex characters")
    if search_identity is not None:
        try:
            search_identity = rollout_batch.parse_search_identity(rollout_batch.canonical_json(dict(search_identity)),
                                                                  "the requested search identity")
        except (TypeError, ValueError) as error:
            raise RunPolicyError(str(error)) from None
    entry = _admitted_batch_entry(batch, round=round, parent_sha256=parent_sha256, search_identity=search_identity,
                                  expected_epoch=expected_epoch, combat_checkpoint_sha256=combat_checkpoint_sha256,
                                  scope=scope)
    root = ei.repository_root()
    scheduled = rollout_batch.span_cardinality(entry["index_set"])
    chunks, ranges = [], []

    def read() -> Iterator[RolloutChunk]:
        for job in entry["jobs"]:
            job_dir = rollout_batch.rollout_job_directory(root, job, scope)
            output = job_dir / rollout_batch.CHUNK_OUTPUT
            what = f"batch {batch} job {job} chunk {output}"
            admitted = entry["digests"][job]
            fd, relative = ei._open_policy_directory(output, what)
            data, digests = {}, {}
            try:
                for name in names:
                    key = f"{rollout_batch.CHUNK_OUTPUT}/{name}"
                    if key not in admitted:
                        raise RunPolicyError(f"{what}: the batch admitted no {key}")
                    data[name] = ei._read_leaf(fd, name, what)
                    digests[name] = hashlib.sha256(data[name]).hexdigest()
                    if digests[name] != admitted[key]:
                        raise RunPolicyError(f"{what}: {name} does not match the admitted digest (batch {batch})")
            finally:
                os.close(fd)
            provenance, count = _check_chunk_summary(output, data[SUMMARY], round, parent_sha256,
                                                     combat_checkpoint_sha256, expected_epoch)
            try:
                played = rollout_batch.chunk_search_identity(provenance)
            except ValueError as error:
                raise RunPolicyError(f"{what}: {error}") from None
            if played != entry["search_identity"]:
                raise RunPolicyError(f"{what}: its summary's search provenance {played!r} is not batch {batch}'s "
                                     f"search identity {entry['search_identity']!r}")
            recorded = provenance.get("runs")
            if (not isinstance(recorded, list) or len(recorded) != 2 or any(type(v) is not int for v in recorded)
                    or recorded[1] != count):
                raise RunPolicyError(f"{what}: its summary does not record its runs range")
            indices = [row.get("index") for _, row in _jsonl_records(io.BytesIO(data["runs.jsonl"]), what)]
            if indices != list(range(recorded[0], recorded[0] + recorded[1])):
                raise RunPolicyError(f"{what}: its run rows are not exactly its recorded runs {recorded}")
            ranges.append(tuple(recorded))
            chunks.append({"job": job, "path": relative, "summary_sha256": digests[SUMMARY],
                           "runs_sha256": digests["runs.jsonl"], "decisions_sha256": digests["policy_decisions.jsonl"],
                           **({"fights_sha256": digests["fights.jsonl"]} if "fights.jsonl" in digests else {}),
                           "provenance": provenance, "runs": count})
            yield RolloutChunk(what, data["runs.jsonl"], data["policy_decisions.jsonl"], count,
                               data.get("fights.jsonl"))

    parsed = parse_rollout_chunks(read(), scheduled=scheduled, round=round, parent_sha256=parent_sha256,
                                  reward=reward)
    if not rollout_batch.tiles(ranges, entry["index_set"]):
        raise RunPolicyError(f"batch {batch}: its chunks' ranges {sorted(ranges)} do not tile its admitted index set "
                             f"{entry['index_set']}")
    for chunk, censored in zip(chunks, parsed.chunk_censored, strict=True):
        chunk["censored_runs"] = censored
    return _issue_batch_rows(RolloutRows(
        parsed.rows, round, parsed.total_runs, parsed.censored_runs, parsed.censored_rows, parsed.dataset_sha256,
        tuple(chunks), combat_checkpoint_sha256, expected_epoch, parsed.truncations, parsed.censor_rates,
        batch_seq=batch, search_identity=entry["search_identity"], scope=entry["scope"], reward=reward), entry)


@dataclass(frozen=True)
class PgEpoch:
    epoch: int
    optimizer_steps: int
    loss: float
    policy_loss: float
    value_loss: float
    entropy: float
    mean_kl: float
    clip_fraction: float
    explained_variance: float | None


@dataclass(frozen=True)
class PgReport:
    seed: int
    decisions: int
    epochs: tuple[PgEpoch, ...]


def mc_advantages(returns, parent_values):
    """Targets in head units, raw advantages in reward units, and normalized advantages."""
    raw = returns - RETURN_SCALE * parent_values
    centered = raw - raw.mean()
    return returns / RETURN_SCALE, raw, centered / raw.std(unbiased=False).clamp_min(1e-8)


def clipped_policy_loss(ratio, advantage, clip: float):
    import torch

    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()


def exact_kl(logp, reference_logp, mask):
    """Per-decision KL(current || reference), summing across only recorded options."""
    current = logp.masked_fill(~mask, 0)
    reference = reference_logp.masked_fill(~mask, 0)
    return (current.exp() * (current - reference)).sum(dim=-1)


def pg_update(model: RunPolicyPlayerModel, reference: RunPolicyPlayerModel,
              rows: RolloutRows, config: PgConfig, *, hold_override: str | None = None) -> PgReport:
    """Update the parent scorer in place, holding the rollout advantages and reference fixed.

    Refused, before torch or either model is touched, when ``pg`` is held in the rows' epoch or the rows record no
    registered epoch. In a registry epoch the rows must be ones ``load_admitted_batch`` issued (a hand-built
    ``RolloutRows`` is refused whatever its fields say). Issued rows are found by identity and held to what the loader
    recorded: the hold, the lift and the epoch check use the recorded epoch and scope, any changed epoch, scope or
    batch field is refused (an issued object never takes the historical route), and the complete training payload
    must still have the digest recorded at issue. ``hold_override="qualification"`` (C19) lifts the hold only for
    rows that loader issued from a qualification-scope batch entry. ``config`` must be a ``PgConfig`` whose ``reward``
    is the variant the rows' targets were built under (the issued record's, for issued rows)."""
    from spire_learn.neural.epoch_import import REGISTRY_EPOCHS

    issued = _issued_batch(rows)
    if issued is not None:
        # Issued rows: the epoch, scope and batch recorded at issue, a refusal for any change, and the payload digest.
        _check_issued_fields(rows, issued)
        _check_pg_hold(issued.rules_epoch, scope=issued.scope, hold_override=hold_override)
        _require_rules_epoch(issued.rules_epoch)
        _check_issued_payload(rows, issued)
        built_under = issued.reward
    else:
        if hold_override is not None:
            raise RunPolicyError("the qualification hold lift applies only to rows load_admitted_batch issued from "
                                 "an admitted qualification batch, not to hand-built rollout rows")
        _check_pg_hold(rows.rules_epoch, scope=rows.scope, hold_override=None)
        _require_rules_epoch(rows.rules_epoch)
        if rows.rules_epoch in REGISTRY_EPOCHS:
            raise RunPolicyError(f"rules epoch {rows.rules_epoch} is a registry epoch: PG updates only from rows "
                                 "load_admitted_batch issued, not hand-built rollout rows")
        built_under = rows.reward
    if type(config) is not PgConfig:
        raise RunPolicyError(f"PG requires a PgConfig, not a {type(config).__name__}")
    if type(built_under) is not str or type(config.reward) is not str or built_under != config.reward:
        raise RunPolicyError(f"the rollout rows' targets were built under reward {built_under!r}; the config trains "
                             f"reward {config.reward!r}")
    import torch
    import torch.nn.functional as F

    if not rows or model.model is reference.model:
        raise RunPolicyError("PG requires rollout decisions and a separate frozen reference model")
    if any(scorer.model.value_outputs != 3 for scorer in (model, reference)):
        raise RunPolicyError("PG requires v4 parent and reference policies")
    if config.rollout_runs and rows.total_runs != config.rollout_runs:
        raise RunPolicyError(f"expected {config.rollout_runs} rollout runs, got {rows.total_runs}")
    if rows.censored_runs / rows.total_runs > config.max_censored_share:
        raise RunPolicyError("rollout exceeds configured censored run share")

    torch.set_num_threads(config.threads)
    seed = config.seed_base + rows.round
    shuffler = torch.Generator(device="cpu").manual_seed(seed)
    actor = model.model.cpu()
    ref = reference.model.cpu().eval()
    actor.eval()
    encoded = [{**encode(model.vocab, row.record, row.options, row.type), "chosen": row.chosen} for row in rows]
    ref_encoded = encoded if model.vocab.to_json() == reference.vocab.to_json() else [
        encode(reference.vocab, row.record, row.options, row.type) for row in rows
    ]

    def batch(indices, encodings=encoded):
        return to_tensors(collate([encodings[i] for i in indices]))

    ordered = [range(start, min(start + config.minibatch, len(rows)))
               for start in range(0, len(rows), config.minibatch)]
    returns = torch.tensor([row.return_to_go for row in rows], dtype=torch.float32)
    old_logp = torch.tensor([row.logp for row in rows], dtype=torch.float32)
    with torch.no_grad():
        parent_values = torch.cat([actor(batch(indices))[1][:, 2] for indices in ordered])
        targets, _, advantages = mc_advantages(returns, parent_values)
        if any(not torch.isfinite(tensor).all() for tensor in (targets, advantages, old_logp)):
            raise RunPolicyError("non-finite PG rollout targets, advantages or behavior log-probabilities")
        ref_logp = []
        for indices in ordered:
            logits, _ = ref(batch(indices, ref_encoded))
            logs = logits.log_softmax(-1)
            ref_logp.extend(logs[j, :len(rows[i].options)].clone() for j, i in enumerate(indices))

    optimizer = torch.optim.AdamW(actor.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    # The last linear layer shares parameter tensors across heads. Undo decoupled
    # weight decay on the two unused rows so PG changes only the return head here.
    unused_head = [parameter[:2].detach().clone() for parameter in actor.value[-1].parameters()]
    target_variance = targets.var(unbiased=False)
    history = []
    for epoch in range(1, config.epochs + 1):
        actor.train()
        batches = _round0_batches(len(rows), config.minibatch, shuffler)
        totals = [0.0] * 6
        for indices in batches:
            tensors = batch(indices)
            logits, values = actor(tensors)
            mask = tensors["option_mask"].bool()
            logp = logits.log_softmax(-1)
            ref_batch = torch.nn.utils.rnn.pad_sequence(
                [ref_logp[i] for i in indices], batch_first=True, padding_value=-math.inf)
            chosen = logp.gather(1, tensors["chosen"][:, None]).squeeze(1)
            ratio = (chosen - old_logp[indices]).exp()
            policy_loss = clipped_policy_loss(ratio, advantages[indices], config.clip)
            value_loss = F.mse_loss(values[:, 2], targets[indices])
            entropy = -(logp.exp() * logp.masked_fill(~mask, 0)).sum(-1).mean()
            kl = exact_kl(logp, ref_batch, mask).mean()
            clip_fraction = ((ratio - 1).abs() > config.clip).float().mean()
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy + config.kl_coef * kl
            if not torch.isfinite(loss):
                raise RunPolicyError(f"non-finite PG loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), config.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            for position, metric in enumerate((loss, policy_loss, value_loss, entropy, kl, clip_fraction)):
                totals[position] += metric.item() * len(indices)

        actor.eval()
        with torch.no_grad():
            prediction = torch.cat([actor(batch(indices))[1][:, 2] for indices in ordered])
            if not torch.isfinite(prediction).all():
                raise RunPolicyError(f"non-finite PG return prediction at epoch {epoch}")
            explained = (1 - (targets - prediction).var(unbiased=False) / target_variance).item() \
                if target_variance > 0 else None
        history.append(PgEpoch(epoch, len(batches), *(total / len(rows) for total in totals), explained))

    with torch.no_grad():
        for parameter, original in zip(actor.value[-1].parameters(), unused_head, strict=True):
            parameter[:2].copy_(original)
    return PgReport(seed, len(rows), tuple(history))
