"""Run-decision imitation scorer, trainer and play-time loader (torch; imported lazily, runtime container).

``RunPolicy`` ranks the legal options of one strong non-combat decision. Importing this module needs
neither torch nor numpy: torch is imported inside the functions that use it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import re
from pathlib import Path
import shutil
import tomllib
from typing import Any

from spire_learn.neural.run_policy_features import (
    SCALAR_WIDTH, UPGRADE_BUCKETS, V3_EXTRA_FEATURES as EXTRA_FEATURES,
    V3FeatureVocab as FeatureVocab, collate_v3 as collate, encode, encode_row, read_rows,
)
from spire_learn.neural.run_record import BOSS_UNKNOWN, STRONG_TYPES, Option, RunStateRecord

_SHA256 = re.compile(r"[0-9a-f]{64}")
SUMMARY_SCHEMA = "spire-learn-run-policy-summary-v3"
CHECKPOINT_SCHEMA = "spire-learn-run-policy-checkpoint-v3"
# Retain per-part normalization and the independent scalar projection introduced in v2.
ARCHITECTURE = "run-policy-arch-v3"
_RETIRED_SCHEMAS = {
    "spire-learn-run-policy-summary-v1", "spire-learn-run-policy-checkpoint-v1",
    "spire-learn-run-policy-summary-v2", "spire-learn-run-policy-checkpoint-v2",
}
SUMMARY, VOCAB, CONFIG, CHECKPOINT = "summary.json", "vocab.json", "config.toml", "checkpoint-best.pt"


class RunPolicyError(ValueError):
    """A run-policy config, output or artifact is refused."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class RunPolicyConfig:
    seed: int = 20261129
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 256
    max_epochs: int = 40
    patience: int = 4
    value_weight: float = 0.1
    embed: int = 64
    hidden: int = 256
    layers: int = 2
    device: str = "cpu"
    threads: int = 8


def load_run_policy_config(path: Path) -> RunPolicyConfig:
    with Path(path).open("rb") as handle:
        data = tomllib.load(handle)
    fields = RunPolicyConfig.__dataclass_fields__
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise RunPolicyError(f"unknown config keys: {unknown}")
    config = RunPolicyConfig(**data)
    if config.device != "cpu":
        raise RunPolicyError(f"device must be 'cpu' (CUDA is refused), got {config.device!r}")
    if min(config.batch, config.max_epochs, config.patience, config.threads, config.embed, config.hidden) < 1 \
            or config.layers < 1:
        raise RunPolicyError("batch, epochs, patience, threads and widths must be positive")
    return config


def to_tensors(batch: Mapping[str, Any]) -> dict:
    """A collated batch (nested lists) as tensors."""
    import torch

    longs = ("deck_ids", "deck_up", "relic_ids", "potion_ids", "boss_ids", "type_ids", "option_kinds", "option_ids",
             "option_up", "chosen")
    floats = ("deck_mask", "relic_mask", "potion_mask", "scalars", "option_extra", "option_mask", "floors", "win")
    tensors = {name: torch.tensor(batch[name], dtype=torch.long) for name in longs if name in batch}
    tensors.update({name: torch.tensor(batch[name], dtype=torch.float32) for name in floats if name in batch})
    return tensors


def _module_class():
    import torch
    from torch import nn

    class RunPolicy(nn.Module):
        def __init__(self, vocab_sizes: Mapping[str, int], *, embed: int = 64, hidden: int = 256, layers: int = 2):
            super().__init__()
            self.settings = {"embed": embed, "hidden": hidden, "layers": layers}
            self.vocab_sizes = dict(vocab_sizes)
            self.names = nn.Embedding(vocab_sizes["names"], embed, padding_idx=1)
            self.upgrades = nn.Embedding(UPGRADE_BUCKETS, embed)
            self.kinds = nn.Embedding(vocab_sizes["kinds"], embed, padding_idx=1)
            self.types = nn.Embedding(vocab_sizes["types"], embed)
            self.bosses = nn.Embedding(vocab_sizes["bosses"], embed, padding_idx=1)
            self.extras = nn.Linear(EXTRA_FEATURES, embed)
            state_width = 5 * embed
            self.deck_norm, self.relic_norm, self.potion_norm, self.boss_norm = (
                nn.LayerNorm(embed) for _ in range(4)
            )
            self.scalar_proj = nn.Sequential(nn.Linear(SCALAR_WIDTH, embed), nn.ReLU())
            blocks: list[nn.Module] = []
            width = state_width + 2 * embed
            for _ in range(layers):
                blocks += [nn.Linear(width, hidden), nn.ReLU()]
                width = hidden
            self.score = nn.Sequential(*blocks, nn.Linear(width, 1))
            self.value = nn.Sequential(nn.Linear(state_width, hidden), nn.ReLU(), nn.Linear(hidden, 2))

        def _pool(self, ids, mask, upgrades=None, *, mean: bool):
            vectors = self.names(ids)
            if upgrades is not None:
                vectors = vectors + self.upgrades(upgrades)
            total = (vectors * mask.unsqueeze(-1)).sum(dim=1)
            return total / mask.sum(dim=1, keepdim=True).clamp(min=1.0) if mean else total

        def encode_state(self, batch):
            deck = self.deck_norm(self._pool(batch["deck_ids"], batch["deck_mask"], batch["deck_up"], mean=True))
            relics = self.relic_norm(self._pool(batch["relic_ids"], batch["relic_mask"], mean=True))
            potions = self.potion_norm(self._pool(batch["potion_ids"], batch["potion_mask"], mean=True))
            boss = self.boss_norm(self.bosses(batch["boss_ids"]))
            return torch.cat([deck, relics, potions, boss, self.scalar_proj(batch["scalars"])], dim=-1)

        def forward(self, batch):
            """(option logits [B, max_options] with padded options at -inf, value [B, 2] = floors/57, P(win))."""
            state = self.encode_state(batch)
            option = (self.kinds(batch["option_kinds"]) + self.names(batch["option_ids"])
                      + self.upgrades(batch["option_up"]) + self.extras(batch["option_extra"]))
            count = option.shape[1]
            context = torch.cat([state, self.types(batch["type_ids"])], dim=-1)
            joined = torch.cat([context.unsqueeze(1).expand(-1, count, -1), option], dim=-1)
            logits = self.score(joined).squeeze(-1).masked_fill(batch["option_mask"] <= 0, float("-inf"))
            return logits, torch.sigmoid(self.value(state))

    return RunPolicy


def RunPolicy(vocab_sizes: Mapping[str, int], *, embed: int = 64, hidden: int = 256, layers: int = 2):
    """Build the scorer (the class is created on first use so that importing needs no torch)."""
    return _module_class()(vocab_sizes, embed=embed, hidden=hidden, layers=layers)


def losses(model, batch: Mapping[str, Any], *, value_weight: float):
    """(total, policy cross-entropy, value loss) for a tensor batch carrying ``chosen``, ``floors``, ``win``."""
    import torch.nn.functional as F

    logits, value = model(batch)
    policy = F.cross_entropy(logits, batch["chosen"])
    value_loss = F.mse_loss(value[:, 0], batch["floors"]) + F.binary_cross_entropy(value[:, 1], batch["win"])
    return policy + value_weight * value_loss, policy, value_loss


def prepare_eval(encodings: Sequence[dict], types: Sequence[str], *, batch_size: int = 512) -> list:
    """Collate an evaluation set into tensor batches once: a list of (tensors, decision types)."""
    return [(to_tensors(collate(encodings[start:start + batch_size])), list(types[start:start + batch_size]))
            for start in range(0, len(encodings), batch_size)]


def evaluate(model, batches: Sequence) -> dict:
    """Top-1 agreement and NLL per decision type and overall, over ``prepare_eval`` batches."""
    import torch

    model.eval()
    totals = {name: [0, 0.0, 0] for name in (*STRONG_TYPES, "all")}
    with torch.no_grad():
        for part, kinds in batches:
            logits, _ = model(part)
            nll = -torch.log_softmax(logits, dim=-1).gather(1, part["chosen"].unsqueeze(1)).squeeze(1)
            hit = (logits.argmax(dim=-1) == part["chosen"]).tolist()
            for kind, loss, correct in zip(kinds, nll.tolist(), hit):
                for key in (kind, "all"):
                    totals[key][0] += 1
                    totals[key][1] += loss
                    totals[key][2] += int(correct)
    return {name: {"rows": n, "nll": (nll / n if n else None), "top1": (hits / n if n else None)}
            for name, (n, nll, hits) in totals.items()}


def _write_json_new(path: Path, document: Mapping) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(document, handle, sort_keys=True, indent=1, allow_nan=False)
        handle.write("\n")


def train_run_policy(config_path: Path, dataset_path: Path, output: Path, *, provenance: Mapping | None = None) -> dict:
    """Train on the train split, early-stop on selection NLL, write the best checkpoint and ``summary.json``.

    The final split is dropped while reading. ``output`` must be absent or empty.
    """
    config = load_run_policy_config(config_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise RunPolicyError("output must be a fresh or empty directory")
    rows = read_rows(dataset_path)
    train = [row for row in rows if row.split == "train"]
    selection = [row for row in rows if row.split == "selection"]
    vocab = FeatureVocab.build(train)
    if not set(vocab.bosses) - {BOSS_UNKNOWN}:
        raise RunPolicyError("the dataset looks pre-v2: train rows have no boss field with a named boss")
    if not selection:
        raise RunPolicyError("the dataset needs selection rows")

    import torch

    train_enc = [encode_row(vocab, row) for row in train]
    sel_batches = prepare_eval([encode_row(vocab, row) for row in selection], [row.type for row in selection])

    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    model = RunPolicy(vocab.sizes, embed=config.embed, hidden=config.hidden, layers=config.layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    shuffler = torch.Generator().manual_seed(config.seed)
    best: dict[str, Any] = {"nll": math.inf}
    best_state = None
    history = []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        order = torch.randperm(len(train_enc), generator=shuffler).tolist()
        running = 0.0
        for start in range(0, len(order), config.batch):
            part = to_tensors(collate([train_enc[i] for i in order[start:start + config.batch]]))
            total, _, _ = losses(model, part, value_weight=config.value_weight)
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
            running += total.item() * len(order[start:start + config.batch])
        metrics = evaluate(model, sel_batches)
        if not math.isfinite(metrics["all"]["nll"]):
            raise RunPolicyError(f"selection NLL is not finite at epoch {epoch}")
        history.append({"epoch": epoch, "train_loss": running / len(order), "selection_nll": metrics["all"]["nll"],
                        "selection_top1": metrics["all"]["top1"]})
        if metrics["all"]["nll"] < best["nll"]:
            best = {"nll": metrics["all"]["nll"], "epoch": epoch, "metrics": metrics}
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best["epoch"] >= config.patience:
            break

    output.mkdir(parents=True, exist_ok=True)
    (output / VOCAB).write_text(json.dumps(vocab.to_json(), sort_keys=True, separators=(",", ":")) + "\n",
                                encoding="utf-8")
    shutil.copyfile(config_path, output / CONFIG)
    torch.save({"schema": CHECKPOINT_SCHEMA, "architecture": ARCHITECTURE, "vocab_sizes": vocab.sizes, "settings": model.settings,
                "state_dict": best_state}, output / CHECKPOINT)
    summary = {
        "schema": SUMMARY_SCHEMA, "architecture": ARCHITECTURE, "status": "complete", "seed": config.seed,
        "rows": {"train": len(train), "selection": len(selection), "final": "never read"},
        "epochs_run": len(history), "history": history,
        "chosen": {"checkpoint": CHECKPOINT, "epoch": best["epoch"], "selection_nll": best["nll"]},
        "selection": best["metrics"],
        "hashes": {"dataset_sha256": sha256_file(dataset_path), "config_sha256": sha256_file(output / CONFIG),
                   "vocab_sha256": sha256_file(output / VOCAB), "checkpoint_sha256": sha256_file(output / CHECKPOINT)},
        "vocab_sizes": vocab.sizes, "device": config.device, "threads": config.threads,
        "torch_version": torch.__version__, "provenance": dict(provenance or {}),
    }
    _write_json_new(output / SUMMARY, summary)
    return summary


class RunPolicyPlayerModel:
    """A loaded scorer: ``scores`` returns one finite float per option (higher is preferred)."""

    def __init__(self, model, vocab: FeatureVocab):
        self.model = model.eval()
        self.vocab = vocab

    def scores(self, record: RunStateRecord, options: Sequence[Option], decision_type: str) -> list[float]:
        import torch

        if not options:
            return []
        with torch.no_grad():
            logits, _ = self.model(to_tensors(collate([encode(self.vocab, record, options, decision_type)])))
        scores = [float(value) for value in logits[0, :len(options)].tolist()]
        if not all(math.isfinite(score) for score in scores):
            raise RunPolicyError("the scorer produced a non-finite score")
        return scores


def load_run_policy(directory: Path) -> RunPolicyPlayerModel:
    """Load the chosen checkpoint after checking the config, vocab and checkpoint hashes against ``summary.json``."""
    import torch

    directory = Path(directory)
    summary = json.loads((directory / SUMMARY).read_text(encoding="utf-8"))
    if summary.get("schema") in _RETIRED_SCHEMAS or (
            "architecture" in summary and summary["architecture"] != ARCHITECTURE):
        raise RunPolicyError(f"summary.json is from a retired run-policy architecture ({summary.get('schema')}); "
                             f"this code needs {ARCHITECTURE}: retrain")
    if summary.get("schema") != SUMMARY_SCHEMA or summary.get("architecture") != ARCHITECTURE or summary.get("status") != "complete":
        raise RunPolicyError("summary.json is not a complete run-policy summary")
    hashes, chosen = summary.get("hashes"), summary.get("chosen")
    if not isinstance(hashes, dict) or not isinstance(chosen, dict):
        raise RunPolicyError("summary.json lacks hashes or chosen")
    name = chosen.get("checkpoint")
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise RunPolicyError("chosen checkpoint must be a file name inside the directory")
    for key in ("dataset_sha256", "config_sha256", "vocab_sha256", "checkpoint_sha256"):
        if not (isinstance(hashes.get(key), str) and _SHA256.fullmatch(hashes[key])):
            raise RunPolicyError(f"summary.json {key} must be a 64-hex sha256")
    for label, file, key in (("config", CONFIG, "config_sha256"), ("vocab", VOCAB, "vocab_sha256"),
                             ("checkpoint", name, "checkpoint_sha256")):
        if sha256_file(directory / file) != hashes[key]:
            raise RunPolicyError(f"{label} hash does not match summary.json")
    load_run_policy_config(directory / CONFIG)  # the recorded config must still be a CPU config
    torch.set_num_threads(1)
    vocab = FeatureVocab.from_json(json.loads((directory / VOCAB).read_text(encoding="utf-8")))
    payload = torch.load(directory / name, map_location="cpu", weights_only=True)
    if payload.get("schema") in _RETIRED_SCHEMAS or payload.get("architecture") != ARCHITECTURE:
        raise RunPolicyError(f"checkpoint is from a retired run-policy architecture; this code needs {ARCHITECTURE}: retrain")
    if payload.get("schema") != CHECKPOINT_SCHEMA or payload["vocab_sizes"] != vocab.sizes:
        raise RunPolicyError("checkpoint schema or vocabulary sizes disagree")
    model = RunPolicy(payload["vocab_sizes"], **payload["settings"])
    model.load_state_dict(payload["state_dict"])
    return RunPolicyPlayerModel(model, vocab)
