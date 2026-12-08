"""Repair the emerald choice with sampled stage-2 train observations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import tomllib

from spire_learn.neural.gym_contracts import require_epoch
from spire_learn.neural.run_policy import (
    ARCHITECTURE_V4, SUMMARY, RunPolicy, RunPolicyError, _SHA256, _load_run_policy, check_training_hold,
    refuse_fault_censored_run, require_run_policy_epoch, to_tensors,
)
from spire_learn.neural.run_policy_features import FeatureVocab, UNKNOWN_ID, collate, encode
from spire_learn.neural.run_policy_pg import _jsonl_bytes
from spire_learn.neural.run_record import Option, RunStateRecord
from spire_learn.neural.stage1_player import RULE_EMERALD

EMERALD_TYPE = "emerald_reward"


@dataclass(frozen=True)
class RepairConfig:
    lr: float = 0.05
    max_epochs: int = 200
    batch: int = 256
    seed: int = 20261204
    target_holdout_p: float = 0.95
    threads: int = 8
    device: str = "cpu"

    def __post_init__(self):
        if self.device != "cpu":
            raise RunPolicyError("emerald repair requires device = 'cpu'")
        if any(type(value) is not int for value in (self.batch, self.threads, self.seed, self.max_epochs)):
            raise RunPolicyError("batch, threads, seed and max_epochs must be integers")
        if min(self.batch, self.threads) < 1 or self.max_epochs < 0:
            raise RunPolicyError("batch and threads must be positive and max_epochs must be nonnegative")
        if type(self.lr) not in (int, float) or not math.isfinite(self.lr) or self.lr < 0:
            raise RunPolicyError("lr must be finite and nonnegative")
        if type(self.target_holdout_p) not in (int, float) or not 0 < self.target_holdout_p <= 1:
            raise RunPolicyError("target_holdout_p must be in (0, 1]")


def load_repair_config(path: Path) -> RepairConfig:
    with path.open("rb") as handle:
        settings = tomllib.load(handle)
    unknown = sorted(set(settings) - RepairConfig.__dataclass_fields__.keys())
    if unknown:
        raise RunPolicyError(f"unknown emerald repair config keys: {unknown}")
    return RepairConfig(**settings)


@dataclass(frozen=True)
class EmeraldRow:
    run: str
    record: RunStateRecord
    options: tuple[Option, ...]
    chosen: int
    rule: str = RULE_EMERALD


@dataclass(frozen=True)
class EmeraldRows:
    train: tuple[EmeraldRow, ...]
    holdout: tuple[EmeraldRow, ...]
    dataset_sha256: str
    chunks: tuple[str, ...]


@dataclass(frozen=True)
class RepairReport:
    initial_holdout_p: float
    holdout_p: float
    epochs: int
    added_embeddings: tuple[str, ...]


def _canonical(data) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def load_emerald_rows(chunks: Sequence[Path], *, expected_epoch: str) -> EmeraldRows:
    """Relabel emerald decisions and reserve a deterministic 10% run-level hash split.

    Every chunk must be from rules epoch ``expected_epoch`` (its summary's ``provenance.rules_epoch``, read from the
    same bytes that admit the chunk), and its ``runs.jsonl`` must hold no fault-censored run (user Ruling 2: a
    training truncation, which no trainer implements yet). As the PG reader does, decisions are admitted only from
    complete, matching run evidence: ``runs.jsonl`` must hold exactly the summary's completed run count of distinct
    run IDs, and every decision row, of any type, must join to one of them. A run ID is unique across the chunks of
    one recorded panel (its ``panel.identity`` and ``panel.round``, which ``stage2.round`` must repeat), so overlapping
    chunks cannot put a run in both splits; the same ordinal in another round or panel is another run. Missing or
    ambiguous panel metadata, and any shortfall, is refused, never skipped. Refused in an epoch where
    ``emerald_repair`` is held."""
    check_training_hold(expected_epoch, trainer="emerald_repair")
    train, holdout = [], []
    digest = hashlib.sha256()
    panel_runs: dict[tuple[str, int], set[str]] = {}
    directories = sorted(map(Path, chunks))
    if len({directory.resolve() for directory in directories}) != len(directories):
        raise RunPolicyError("duplicate emerald rollout chunk")
    for directory in directories:
        path = directory / SUMMARY
        if not path.is_file():
            raise RunPolicyError(f"{directory}: missing summary.json for completed rollout chunk")
        summary = json.loads(path.read_bytes())
        provenance = (summary.get("provenance") if isinstance(summary, dict) else None) or {}
        require_epoch(provenance.get("rules_epoch") if isinstance(provenance, dict) else None, expected_epoch,
                      what=f"emerald rollout chunk {directory}")
        panel = provenance.get("panel") or {}
        stage2 = provenance.get("stage2") or {}
        if (summary.get("status", "complete") != "complete" or provenance.get("partition") != "train"
                or panel.get("name") != "stage2-train" or panel.get("partition", "train") != "train"
                or stage2.get("sample") is not True):
            raise RunPolicyError(f"{directory}: expected a completed sampled stage2-train chunk")
        identity, panel_round = panel.get("identity"), panel.get("round")
        if (not isinstance(identity, str) or not _SHA256.fullmatch(identity)
                or type(panel_round) is not int or panel_round < 0
                or type(stage2.get("round")) is not int or stage2["round"] != panel_round):
            raise RunPolicyError(f"{directory}: expected the recorded panel identity and round (a SHA-256 "
                                 "panel.identity and a nonnegative integer panel.round that stage2.round repeats)")
        seen_in_panel = panel_runs.setdefault((identity, panel_round), set())
        expected_count = (summary.get("aggregates") or {}).get("runs")
        if type(expected_count) is not int or expected_count < 1:
            raise RunPolicyError(f"{directory}: expected a positive completed run count")
        runs = directory / "runs.jsonl"
        if not runs.is_file():
            raise RunPolicyError(f"{directory}: missing runs.jsonl for completed rollout chunk")
        run_ids: set[str] = set()
        for _, run in _jsonl_bytes(runs):
            run_id = run.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                raise RunPolicyError(f"{directory}: invalid rollout run ID {run_id!r}")
            if run_id in run_ids:
                raise RunPolicyError(f"{directory}: duplicate rollout run ID {run_id!r}")
            if run_id in seen_in_panel:
                raise RunPolicyError(f"{directory}: rollout run {run_id!r} is already in another chunk of panel "
                                     f"{identity} round {panel_round}")
            run_ids.add(run_id)
            seen_in_panel.add(run_id)
            refuse_fault_censored_run(run, f"{directory}: rollout run {run_id!r}")
        if len(run_ids) != expected_count:
            raise RunPolicyError(f"{directory}: completed run count disagrees with runs.jsonl "
                                 f"({expected_count} in the summary, {len(run_ids)} rows)")
        resolved = directory.resolve()
        train_root = next((parent for parent in resolved.parents if parent.name == "train"), None)
        chunk_id = resolved.relative_to(train_root).as_posix() if train_root is not None else resolved.as_posix()
        for _, data in _jsonl_bytes(directory / "policy_decisions.jsonl"):
            run = data.get("run")
            if not isinstance(run, str) or run not in run_ids:  # every row joins its chunk's runs, whatever its type
                raise RunPolicyError(f"{directory}: {data.get('type')!r} decision for {run!r} has no matching run in "
                                     "runs.jsonl")
            if data.get("type") != EMERALD_TYPE:
                continue
            if data.get("partition", "train") != "train":
                raise RunPolicyError(f"{directory}: expected an emerald decision with a train run ID")
            try:
                record = RunStateRecord.from_json(data["record"])
                options = tuple(Option.from_json(option) for option in data["options"])
            except (KeyError, TypeError, ValueError) as error:
                raise RunPolicyError(f"{directory}: invalid public emerald decision for {run!r}") from error
            targets = [index for index, option in enumerate(options)
                       if (option.kind, option.ident) == ("key", "emerald")]
            if len(targets) != 1:
                raise RunPolicyError(f"{directory}: expected exactly one emerald key option for {run!r}")
            row = EmeraldRow(run, record, options, targets[0])
            identity = chunk_id, run
            group = int.from_bytes(hashlib.sha256(_canonical(identity)).digest(), "big")
            split = holdout if group < (1 << 256) // 10 else train
            split.append(row)
            digest.update(_canonical({
                "chunk": chunk_id, "run": run, "decision": data.get("decision"),
                "type": EMERALD_TYPE, "record": record.to_json(), "options": [option.to_json() for option in options],
                "chosen": row.chosen, "rule": row.rule,
            }) + b"\n")
    if not train and not holdout:
        raise RunPolicyError("zero emerald decisions in the rollout chunks")
    return EmeraldRows(tuple(train), tuple(holdout), digest.hexdigest(), tuple(map(str, directories)))


def read_repair_parent(parent_dir: Path, parent_sha256: str, *, expected_epoch: str) -> dict:
    """The pinned v4 parent summary, whose rules epoch must be ``expected_epoch``."""
    raw = (parent_dir / SUMMARY).read_bytes()
    if hashlib.sha256(raw).hexdigest() != parent_sha256:
        raise RunPolicyError("parent summary SHA-256 does not match")
    summary = json.loads(raw)
    round_index = (summary.get("provenance") or {}).get("round")
    if summary.get("architecture") != ARCHITECTURE_V4 or type(round_index) is not int or round_index < 0:
        raise RunPolicyError("emerald repair requires a v4 parent with a recorded round")
    require_run_policy_epoch(summary, expected_epoch, what=f"repair parent {parent_dir}")
    return summary


def repair_emerald(parent_dir: Path, parent_sha256: str, rows: EmeraldRows, config: RepairConfig, *,
                   expected_epoch: str):
    """Train only newly appended embedding rows and return a policy only after passing holdout.

    The parent must be from ``expected_epoch``; that is checked before torch loads. Refused first, before the rows or
    parent are read, in an epoch where ``emerald_repair`` is held."""
    check_training_hold(expected_epoch, trainer="emerald_repair")
    if not rows.train or not rows.holdout:
        raise RunPolicyError("emerald repair needs both train and holdout rows")
    parent = _load_run_policy(parent_dir, read_repair_parent(parent_dir, parent_sha256, expected_epoch=expected_epoch),
                              expected_epoch=expected_epoch)
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(config.threads)
    shuffler = torch.Generator().manual_seed(config.seed)

    source = parent.vocab
    vocab = FeatureVocab(tuple(dict.fromkeys((*source.names, "emerald"))), source.bosses, kinds=source.kinds,
                         types=tuple(dict.fromkeys((*source.types, EMERALD_TYPE))))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        model = RunPolicy(vocab.sizes, **parent.model.settings)
    model.requires_grad_(False)
    expanded = model.state_dict()
    trainable, added = [], []
    with torch.no_grad():
        for name, original in parent.model.state_dict().items():
            target = expanded[name]
            if target.shape == original.shape:
                target.copy_(original)
            else:
                if (original.ndim == 0 or target.ndim != original.ndim or
                        target.shape[0] != original.shape[0] + 1 or target.shape[1:] != original.shape[1:]):
                    raise RunPolicyError(f"unexpected shape change for {name}: {tuple(original.shape)} to "
                                         f"{tuple(target.shape)}; expected exactly one additional row")
                target[:-1].copy_(original)
                target[-1].copy_(original[UNKNOWN_ID])
                parameter = model.get_parameter(name)
                parameter.requires_grad_(True)
                mask = torch.zeros_like(parameter)
                mask[-1] = 1
                parameter.register_hook(lambda grad, mask=mask: grad * mask)
                trainable.append(parameter)
                added.append(name)

    def encoded(row):
        return encode(vocab, row.record, row.options, EMERALD_TYPE) | {"chosen": row.chosen}

    def batch(encodings):
        return to_tensors(collate(encodings, extra_features=vocab.extra_features))

    train = [encoded(row) for row in rows.train]
    holdout = [batch([encoded(row) for row in rows.holdout[start:start + config.batch]])
               for start in range(0, len(rows.holdout), config.batch)]

    def holdout_p():
        model.eval()
        with torch.no_grad():
            total = 0.0
            for data in holdout:
                logits, _ = model(data)
                key_probabilities = logits.softmax(dim=1).gather(1, data["chosen"].unsqueeze(1))
                total += key_probabilities.sum(dtype=torch.float64).item()
        return total / len(rows.holdout)

    initial = probability = holdout_p()
    epochs = 0
    if trainable:
        optimizer = torch.optim.Adam(trainable, lr=config.lr)
        for epoch in range(1, config.max_epochs + 1):
            model.train()
            order = torch.randperm(len(train), generator=shuffler).tolist()
            for start in range(0, len(order), config.batch):
                data = batch([train[index] for index in order[start:start + config.batch]])
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(data)
                loss = F.cross_entropy(logits, data["chosen"])
                if not torch.isfinite(loss):
                    raise RunPolicyError("non-finite emerald repair loss")
                loss.backward()
                optimizer.step()
            epochs = epoch
            probability = holdout_p()
            if probability >= config.target_holdout_p:
                break
    if not math.isfinite(probability) or probability < config.target_holdout_p:
        raise RunPolicyError(f"emerald holdout P(key) {probability:.6f} missed target {config.target_holdout_p:.6f} "
                             f"after {epochs} epochs")
    return model, vocab, RepairReport(initial, probability, epochs, tuple(added))
