"""Stage-2 sampled rollout validation and CPU policy-gradient updates."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
import tomllib

from spire_learn.neural.censor import CAP_CENSOR_REASONS, FAULT_CENSOR_REASONS, detail_key
from spire_learn.neural.gym_contracts import require_epoch
from spire_learn.neural.run_policy import (
    RETURN_SCALE, SUMMARY, RunPolicyError, RunPolicyPlayerModel, _SHA256, _require_rules_epoch, _round0_batches,
    check_training_hold, collate, encode, sha256_file, to_tensors,
)
from spire_learn.neural.run_policy_features import ALL_TYPES
from spire_learn.neural.run_record import Option, RunStateRecord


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

    def __post_init__(self):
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


def load_pg_config(path: Path) -> PgConfig:
    with Path(path).open("rb") as handle:
        data = tomllib.load(handle)
    unknown = sorted(set(data) - PgConfig.__dataclass_fields__.keys())
    if unknown:
        raise RunPolicyError(f"unknown PG config keys: {unknown}")
    return PgConfig(**data)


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
    return raw, provenance, count


def _policy_row(data: dict, returns: dict, round_index: int, parent_sha256: str, *,
                masked: bool = False) -> RolloutRow | None:
    """A validated policy decision row with its return-to-go; for a ``masked`` row (a censored run), every field is
    validated but no target is built (its run's return is partial), and None is returned."""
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
    return RolloutRow(run, index, kind, record, options, chosen, logp, target)


@dataclass(frozen=True)
class RolloutChunk:
    """One rollout chunk's bytes, as its loader read them (once): the parser never opens a file."""

    label: str  # names the chunk in errors (its directory)
    runs: bytes  # runs.jsonl
    decisions: bytes  # policy_decisions.jsonl
    expected_runs: int  # the chunk summary's completed run count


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
                         parent_sha256: str) -> ParsedRollouts:
    """Join sampled train decisions to their runs' returns, masking every censored run whole (spec 5hx).

    The one truncation parser for every PG batch loader. User Ruling 2 makes a fault censor (``capacity`` or
    ``issued_combat_cards``) a training truncation; its run row is the trusted boundary record, and each of its
    decision rows must lie below ``decisions``. No row of a censored run (a fault or a cap) enters either loss: the
    Monte Carlo targets need the whole trajectory. ``scheduled`` is the batch's unique scheduled run count, which the
    chunks' runs must equal; the batch is refused when more than 2% of it is censored, or when no row is eligible.
    ``chunks`` is consumed in order, once, so a loader may yield each chunk's bytes as it reads them.
    """
    if type(scheduled) is not int or scheduled < 1:
        raise RunPolicyError("the scheduled run count must be a positive integer")
    rows, truncations, chunk_censored = [], [], []
    run_ids: set[str] = set()
    policy_rows = censored_rows = 0
    digest = hashlib.sha256()
    for chunk in chunks:
        returns, boundaries, seen = {}, {}, set()
        for _, data in _jsonl_records(io.BytesIO(chunk.runs), f"{chunk.label}/runs.jsonl"):
            run = data.get("run_id")
            if not isinstance(run, str) or not run or run in run_ids:
                raise RunPolicyError(f"{chunk.label}: invalid or duplicate rollout run ID {run!r}")
            run_ids.add(run)
            returns[run] = _number(data.get("episode_return"), f"{run}: episode_return")
            boundary = _censor_boundary(run, data)
            if boundary is not None:
                boundaries[run] = boundary
        if len(returns) != chunk.expected_runs:
            raise RunPolicyError(f"{chunk.label}: completed run count disagrees with runs.jsonl")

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
            if not rule.startswith("policy:"):
                continue
            row = _policy_row(data, returns, round, parent_sha256, masked=boundary is not None)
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
    """
    check_training_hold(expected_epoch, trainer="pg")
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
              rows: RolloutRows, config: PgConfig) -> PgReport:
    """Update the parent scorer in place, holding the rollout advantages and reference fixed.

    Refused, before torch or either model is touched, when ``pg`` is held in the rows' epoch or the rows record no
    registered epoch."""
    check_training_hold(rows.rules_epoch, trainer="pg")
    _require_rules_epoch(rows.rules_epoch)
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
