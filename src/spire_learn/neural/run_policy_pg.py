"""Stage-2 sampled rollout validation and CPU policy-gradient updates."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import tomllib

from spire_learn.neural.censor import FAULT_CENSOR_REASONS
from spire_learn.neural.gym_contracts import require_epoch
from spire_learn.neural.run_policy import (
    RETURN_SCALE, SUMMARY, RunPolicyError, RunPolicyPlayerModel, _SHA256, _require_rules_epoch, _round0_batches,
    check_training_hold, collate, encode, sha256_file, to_tensors,
)
from spire_learn.neural.run_policy_features import ALL_TYPES
from spire_learn.neural.run_record import Option, RunStateRecord


MAX_CENSORED_SHARE = 0.02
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

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def _number(value, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise RunPolicyError(f"{label} must be a finite number")
    return float(value)


def _jsonl_bytes(path: Path) -> Iterator[tuple[bytes, dict]]:
    with path.open("rb") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            data = json.loads(line)
            if not isinstance(data, dict):
                raise RunPolicyError(f"{path}:{number}: expected a JSON object")
            yield line, data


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


def _policy_row(data: dict, returns: dict, round_index: int, parent_sha256: str) -> RolloutRow:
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
    target = _number(returns[run] - _number(data.get("return_before"), f"{run}: return_before"),
                     f"{run}: return-to-go")
    return RolloutRow(run, index, kind, RunStateRecord.from_json(data["record"]), options, chosen, logp, target)


def load_rollout_rows(chunk_dirs: Sequence[Path], *, round: int, parent_sha256: str,
                      combat_checkpoint_sha256: str, expected_epoch: str) -> RolloutRows:
    """Join sampled train decisions to completed run returns in sorted chunk and source-line order.

    Every chunk must have been played by the combat checkpoint ``combat_checkpoint_sha256``, in the rules epoch
    ``expected_epoch`` (its ``provenance.rules_epoch``), which the rows carry. Refused in an epoch where ``pg`` is held.
    """
    check_training_hold(expected_epoch, trainer="pg")
    if type(round) is not int or not 0 <= round < 64:
        raise RunPolicyError("rollout round must be an integer in [0, 64)")
    if not isinstance(parent_sha256, str) or not _SHA256.fullmatch(parent_sha256):
        raise RunPolicyError("parent policy SHA-256 must be 64 lowercase hex characters")
    if not isinstance(combat_checkpoint_sha256, str) or not _SHA256.fullmatch(combat_checkpoint_sha256):
        raise RunPolicyError("combat checkpoint SHA-256 must be 64 lowercase hex characters")

    rows, chunks = [], []
    run_ids: set[str] = set()
    censored_runs = censored_rows = 0
    digest = hashlib.sha256()
    for directory in sorted(map(Path, chunk_dirs)):
        summary_raw, provenance, expected_count = _read_chunk(directory, round, parent_sha256,
                                                              combat_checkpoint_sha256, expected_epoch)
        run_path = directory / "runs.jsonl"
        returns, censored, seen = {}, set(), set()
        for _, data in _jsonl_bytes(run_path):
            run = data.get("run_id")
            if not isinstance(run, str) or not run or run in run_ids:
                raise RunPolicyError(f"{directory}: invalid or duplicate rollout run ID {run!r}")
            run_ids.add(run)
            returns[run] = _number(data.get("episode_return"), f"{run}: episode_return")
            if type(data.get("censored")) is not bool:
                raise RunPolicyError(f"{run}: censored must be a boolean")
            if data["censored"] and data.get("censor_reason") in FAULT_CENSOR_REASONS:
                # User Ruling 2 makes these a training truncation; no update reads them until a plan implements it.
                raise RunPolicyError(f"{run}: fault-censored runs need the training plan's truncation rule")
            if data["censored"]:
                censored.add(run)
        if len(returns) != expected_count:
            raise RunPolicyError(f"{directory}: completed run count disagrees with runs.jsonl")
        censored_runs += len(censored)

        decision_path = directory / "policy_decisions.jsonl"
        for raw_line, data in _jsonl_bytes(decision_path):
            rule = data.get("rule")
            if not isinstance(rule, str):
                raise RunPolicyError(f"{directory}: decision rule must be a string")
            if not rule.startswith("policy:"):
                continue
            row = _policy_row(data, returns, round, parent_sha256)
            key = (row.run, row.decision, data.get("virtual", False))
            if key in seen:
                raise RunPolicyError(f"{directory}: duplicate policy decision {key!r}")
            seen.add(key)
            if row.run in censored:
                censored_rows += 1
                continue
            digest.update(raw_line)
            rows.append(row)
        chunks.append({"path": str(directory), "summary_sha256": hashlib.sha256(summary_raw).hexdigest(),
                       "runs_sha256": sha256_file(run_path),
                       "provenance": provenance, "runs": len(returns), "censored_runs": len(censored)})

    if run_ids and censored_runs / len(run_ids) > MAX_CENSORED_SHARE:
        raise RunPolicyError(f"{censored_runs}/{len(run_ids)} runs censored (limit {MAX_CENSORED_SHARE:.0%})")
    if not rows:
        raise RunPolicyError("no eligible sampled rollout decisions")
    return RolloutRows(tuple(rows), round, len(run_ids), censored_runs, censored_rows, digest.hexdigest(),
                       tuple(chunks), combat_checkpoint_sha256, expected_epoch)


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
