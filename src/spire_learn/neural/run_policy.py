"""Run-decision imitation scorer, trainer and play-time loader (torch; imported lazily, runtime container).

``RunPolicy`` ranks the legal options of one strong non-combat decision. Importing this module needs
neither torch nor numpy: torch is imported inside the functions that use it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import errno
import hashlib
import json
import math
import re
from pathlib import Path
import shutil
from time import perf_counter, process_time
import tomllib
from types import MappingProxyType
from typing import Any

from spire_learn.neural.censor import FAULT_CENSOR_REASONS
from spire_learn.neural.gym_contracts import (
    LEGACY_RUN_POLICY_EPOCH, EpochMismatchError, require_epoch, supported_contracts,
)
from spire_learn.neural.run_policy_features import (
    ALL_TYPES, EXTRA_FEATURES, SCALAR_WIDTH, UPGRADE_BUCKETS, V3_EXTRA_FEATURES,
    FeatureVocab, V3FeatureVocab,
    collate, collate_v3, encode, encode_row, extend_vocab, read_rows,
)
from spire_learn.neural.run_record import BOSS_UNKNOWN, CLONE_TYPES, STRONG_TYPES, Option, RunStateRecord

_SHA256 = re.compile(r"[0-9a-f]{64}")
SUMMARY_SCHEMA = "spire-learn-run-policy-summary-v3"
CHECKPOINT_SCHEMA = "spire-learn-run-policy-checkpoint-v3"
# Retain per-part normalization and the independent scalar projection introduced in v2.
ARCHITECTURE = "run-policy-arch-v3"
ARCHITECTURE_V4 = "run-policy-arch-v4"
SUMMARY_SCHEMA_V4 = "spire-learn-run-policy-summary-v4"
CHECKPOINT_SCHEMA_V4 = "spire-learn-run-policy-checkpoint-v4"
RETURN_SCALE = 50
ADOPTED_V3_SHA = "3dd4092381b464baba43f8e08c29333419d91d57233999ff8252bf99a4c8bede"
_POLICY_SCHEMAS = {
    ARCHITECTURE: (SUMMARY_SCHEMA, CHECKPOINT_SCHEMA, 2),
    ARCHITECTURE_V4: (SUMMARY_SCHEMA_V4, CHECKPOINT_SCHEMA_V4, 3),
}
_RETIRED_SCHEMAS = {
    "spire-learn-run-policy-summary-v1", "spire-learn-run-policy-checkpoint-v1",
    "spire-learn-run-policy-summary-v2", "spire-learn-run-policy-checkpoint-v2",
}
SUMMARY, VOCAB, CONFIG, CHECKPOINT = "summary.json", "vocab.json", "config.toml", "checkpoint-best.pt"


class RunPolicyError(ValueError):
    """A run-policy config, output or artifact is refused."""


# The run-policy trainers, each with its own hold, and the label its hold message names.
TRAINERS = MappingProxyType({
    "pg": "PG updates",
    "emerald_repair": "emerald repair",
    "round0_clone": "round-0 clone training",
    "v3_imitation": "run-policy imitation training",
})
# Rules epochs in which each run-policy trainer is held. PG updates were held in gym-1.2.9 (controller decision,
# 2026-12-04) until RUN-SEARCH M1 (Task 10) lifted them: that plan defines the current-epoch reference
# (``run_policy_pg.PG_REFERENCES``), Ruling 2's training truncation (``parse_rollout_chunks``) and native admission
# (``native_registry.py``), and passed its qualification. Emerald repair, round-0 clone and v3 imitation training stay
# held in gym-1.2.9 (controller ruling FR-1, 2026-12-07) until a training plan defines theirs. Holds are per trainer so
# a plan lifts one and leaves the others held. The mapping is read-only, and ``check_training_hold`` reads it at call
# time.
TRAINING_HOLDS: Mapping[str, frozenset[str]] = MappingProxyType({
    "pg": frozenset(),
    "emerald_repair": frozenset({"gym-1.2.9"}),
    "round0_clone": frozenset({"gym-1.2.9"}),
    "v3_imitation": frozenset({"gym-1.2.9"}),
})
# Every epoch in which some trainer is held (informational; the checks read ``TRAINING_HOLDS``).
TRAINING_HOLD_EPOCHS = frozenset().union(*TRAINING_HOLDS.values())
TRAINING_PLAN = "docs/neural-gym-1.2.9-rebaseline.md, caveat 'Training holds'"


class TrainingHoldError(RuntimeError):
    """Run-policy training is held in the pinned rules epoch."""


def check_training_hold(epoch: str, *, trainer: str) -> None:
    """Refuse ``trainer`` (a ``TRAINING_HOLDS`` key) in an epoch it is held in, before any model or rollout is read.

    It is the first statement of every public run-policy reader and trainer, and of each trainer's CLI. An unknown
    trainer raises ``ValueError``, whatever the epoch."""
    holds = TRAINING_HOLDS
    if not isinstance(trainer, str) or trainer not in holds or trainer not in TRAINERS:
        raise ValueError(f"unknown run-policy trainer {trainer!r}; expected one of {sorted(TRAINERS)}")
    if epoch in holds[trainer]:
        raise TrainingHoldError(f"{TRAINERS[trainer]} is held in rules epoch {epoch} until the training plan lifts "
                                f"the hold (TRAINING_HOLDS[{trainer!r}]; it defines current-epoch references and "
                                f"Ruling 2's truncation; {TRAINING_PLAN})")


def refuse_fault_censored_run(run: Mapping, what: str) -> bool:
    """Whether a ``runs.jsonl`` row is censored; a fault-censored run (user Ruling 2) is refused.

    Ruling 2 makes a fault censor a truncation in training; a trainer that reads this refuses one until a training
    plan implements it for that trainer (PG's reader does: ``run_policy_pg.parse_rollout_chunks``).
    """
    censored = run.get("censored")
    if type(censored) is not bool:
        raise RunPolicyError(f"{what}: censored must be a boolean")
    if censored and run.get("censor_reason") in FAULT_CENSOR_REASONS:
        raise RunPolicyError(f"{what}: fault-censored runs need the training plan's truncation rule")
    return censored


def _require_rules_epoch(rules_epoch: object) -> str:
    """A writer's ``rules_epoch``: a registered rules epoch (the trainer's, recorded in the summary)."""
    if not isinstance(rules_epoch, str) or rules_epoch not in {c.rules_epoch for c in supported_contracts()}:
        raise RunPolicyError(f"rules_epoch must be a registered rules epoch, not {rules_epoch!r}")
    return rules_epoch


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


@dataclass(frozen=True)
class Round0Config(RunPolicyConfig):
    seed: int = 20261202
    clone_weight: float = 1.0
    expert_weight: float = 1.0
    return_weight: float = 0.5
    clone_holdout_share: float = 0.1
    waive_zero_types: tuple[str, ...] = ()


def load_round0_config(path: Path) -> Round0Config:
    with Path(path).open("rb") as handle:
        return _run_policy_config(tomllib.load(handle), Round0Config)


def load_run_policy_config(path: Path) -> RunPolicyConfig:
    with Path(path).open("rb") as handle:
        data = tomllib.load(handle)
    return _run_policy_config(data)


def _run_policy_config(data: Mapping, config_class=RunPolicyConfig) -> RunPolicyConfig:
    fields = config_class.__dataclass_fields__
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise RunPolicyError(f"unknown config keys: {unknown}")
    config = config_class(**data)
    if config.device != "cpu":
        raise RunPolicyError(f"device must be 'cpu' (CUDA is refused), got {config.device!r}")
    if min(config.batch, config.max_epochs, config.patience, config.threads, config.embed, config.hidden) < 1 \
            or config.layers < 1:
        raise RunPolicyError("batch, epochs, patience, threads and widths must be positive")
    if isinstance(config, Round0Config):
        waived = config.waive_zero_types
        if not isinstance(waived, (list, tuple)) or any(kind not in CLONE_TYPES for kind in waived):
            raise RunPolicyError("waive_zero_types must be an array of CLONE_TYPES names")
        config = replace(config, waive_zero_types=tuple(waived))
        if not 0 < config.clone_holdout_share < 1:
            raise RunPolicyError("clone_holdout_share must be between 0 and 1")
        for name in ("clone_weight", "expert_weight", "return_weight", "value_weight"):
            weight = getattr(config, name)
            if not math.isfinite(weight) or weight < 0:
                raise RunPolicyError(f"{name} must be finite and nonnegative")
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
        def __init__(self, vocab_sizes: Mapping[str, int], *, embed: int, hidden: int, layers: int,
                     value_outputs: int):
            super().__init__()
            if value_outputs not in (2, 3):
                raise RunPolicyError("value_outputs must be 2 (v3) or 3 (v4)")
            self.value_outputs = value_outputs
            self.settings = {"embed": embed, "hidden": hidden, "layers": layers}
            if value_outputs == 3:
                self.settings["value_outputs"] = value_outputs
            self.vocab_sizes = dict(vocab_sizes)
            self.names = nn.Embedding(vocab_sizes["names"], embed, padding_idx=1)
            self.upgrades = nn.Embedding(UPGRADE_BUCKETS, embed)
            self.kinds = nn.Embedding(vocab_sizes["kinds"], embed, padding_idx=1)
            self.types = nn.Embedding(vocab_sizes["types"], embed)
            self.bosses = nn.Embedding(vocab_sizes["bosses"], embed, padding_idx=1)
            extra_features = V3_EXTRA_FEATURES if value_outputs == 2 else EXTRA_FEATURES
            self.extras = nn.Linear(extra_features, embed)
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
            self.value = nn.Sequential(nn.Linear(state_width, hidden), nn.ReLU(), nn.Linear(hidden, value_outputs))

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
            """Masked option logits and floor/57, P(win), and (v4) return-to-go / RETURN_SCALE."""
            state = self.encode_state(batch)
            option = (self.kinds(batch["option_kinds"]) + self.names(batch["option_ids"])
                      + self.upgrades(batch["option_up"]) + self.extras(batch["option_extra"]))
            count = option.shape[1]
            context = torch.cat([state, self.types(batch["type_ids"])], dim=-1)
            joined = torch.cat([context.unsqueeze(1).expand(-1, count, -1), option], dim=-1)
            logits = self.score(joined).squeeze(-1).masked_fill(batch["option_mask"] <= 0, float("-inf"))
            value = self.value(state)
            if self.value_outputs == 2:
                return logits, torch.sigmoid(value)
            return logits, torch.cat((torch.sigmoid(value[:, :2]), value[:, 2:]), dim=-1)

    return RunPolicy


def RunPolicy(vocab_sizes: Mapping[str, int], *, embed: int = 64, hidden: int = 256, layers: int = 2,
              value_outputs: int = 2):
    """Build the scorer (the class is created on first use so that importing needs no torch)."""
    return _module_class()(vocab_sizes, embed=embed, hidden=hidden, layers=layers, value_outputs=value_outputs)


def losses(model, batch: Mapping[str, Any], *, value_weight: float):
    """(total, policy cross-entropy, value loss) for a tensor batch carrying ``chosen``, ``floors``, ``win``."""
    import torch.nn.functional as F

    logits, value = model(batch)
    policy = F.cross_entropy(logits, batch["chosen"])
    value_loss = F.mse_loss(value[:, 0], batch["floors"]) + F.binary_cross_entropy(value[:, 1], batch["win"])
    return policy + value_weight * value_loss, policy, value_loss


def prepare_eval(encodings: Sequence[dict], types: Sequence[str], *, batch_size: int = 512, v4: bool = False) -> list:
    """Collate an evaluation set into tensor batches once: a list of (tensors, decision types)."""
    batch_rows = collate if v4 else collate_v3
    return [(to_tensors(batch_rows(encodings[start:start + batch_size])), list(types[start:start + batch_size]))
            for start in range(0, len(encodings), batch_size)]


def evaluate(model, batches: Sequence) -> dict:
    """Top-1 agreement and NLL per decision type and overall, over ``prepare_eval`` batches."""
    import torch

    model.eval()
    types = ALL_TYPES if model.value_outputs == 3 else STRONG_TYPES
    totals = {name: [0, 0.0, 0] for name in (*types, "all")}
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


def train_run_policy(config_path: Path, dataset_path: Path, output: Path, *, rules_epoch: str,
                     provenance: Mapping | None = None) -> dict:
    """Train on the train split, early-stop on selection NLL, write the best checkpoint and ``summary.json``.

    The final split is dropped while reading. ``output`` must be absent or empty. ``rules_epoch`` (the trainer's) is
    recorded in the summary; training is refused in an epoch where ``v3_imitation`` is held.
    """
    check_training_hold(rules_epoch, trainer="v3_imitation")
    rules_epoch = _require_rules_epoch(rules_epoch)
    config = load_run_policy_config(config_path)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise RunPolicyError("output must be a fresh or empty directory")
    rows = read_rows(dataset_path)
    train = [row for row in rows if row.split == "train"]
    selection = [row for row in rows if row.split == "selection"]
    vocab = V3FeatureVocab.build(train)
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
            part = to_tensors(collate_v3([train_enc[i] for i in order[start:start + config.batch]]))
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
        "torch_version": torch.__version__, "rules_epoch": rules_epoch, "provenance": dict(provenance or {}),
    }
    _write_json_new(output / SUMMARY, summary)
    return summary


def save_run_policy_v4(model, vocab, settings, output: Path, *, rules_epoch: str, provenance: Mapping,
                       parents: Mapping, training: Mapping | None = None, native: Mapping | None = None) -> dict:
    """Publish a new v4 policy directory at ``output`` (``epoch_import.publish_directory``: a partial directory, fsync,
    a no-replace rename, a parent fsync), with the complete summary written last.

    ``rules_epoch`` is the trainer's rules epoch (a historical gym-1.2.4 write passes ``"gym-1.2.4"``); the summary
    records it, so ``run_policy_epoch`` never reads a new policy as a legacy one. In a registry epoch
    (``epoch_import.REGISTRY_EPOCHS``) a ``native`` block is required; it is recorded in the summary as ``native`` and
    is descriptive only: what makes the policy loadable there is its admission to the registry, never this block."""
    from spire_learn.neural.epoch_import import REGISTRY_EPOCHS, publish_directory

    rules_epoch = _require_rules_epoch(rules_epoch)
    if native is None and rules_epoch in REGISTRY_EPOCHS:
        raise RunPolicyError(f"a run policy written in registry epoch {rules_epoch} needs a native block (it then "
                             "loads only once admitted to the native registry)")
    if native is not None and (not isinstance(native, Mapping) or not native
                               or not all(isinstance(key, str) for key in native)):
        raise RunPolicyError("native must be a non-empty mapping with text keys")
    import torch

    if (model.value_outputs != 3 or vocab.extra_features != EXTRA_FEATURES
            or model.vocab_sizes != vocab.sizes):
        raise RunPolicyError("model and vocabulary must agree on the v4 architecture")
    config_settings = dict(settings)
    if config_settings.pop("value_outputs", 3) != 3:
        raise RunPolicyError("v4 config requires three value outputs")
    dimensions = {key: model.settings[key] for key in ("embed", "hidden", "layers")}
    config_class = Round0Config if training is not None else RunPolicyConfig
    config = _run_policy_config(dimensions | config_settings, config_class)
    if any(getattr(config, key) != value for key, value in dimensions.items()):
        raise RunPolicyError("config dimensions do not match the model settings")
    dataset_sha256 = provenance.get("dataset_sha256")
    if dataset_sha256 is not None and (
            not isinstance(dataset_sha256, str) or not _SHA256.fullmatch(dataset_sha256)):
        raise RunPolicyError("dataset_sha256 must be a 64-hex sha256")

    written: dict = {}

    def build(directory: Path) -> None:
        _write_json_new(directory / VOCAB, vocab.to_json())
        with (directory / CONFIG).open("x", encoding="utf-8") as handle:
            for key, value in asdict(config).items():
                handle.write(f"{key} = {json.dumps(value, allow_nan=False)}\n")
        torch.save({"schema": CHECKPOINT_SCHEMA_V4, "architecture": ARCHITECTURE_V4,
                    "vocab_sizes": vocab.sizes, "settings": model.settings, "state_dict": model.state_dict()},
                   directory / CHECKPOINT)
        hashes = {"config_sha256": sha256_file(directory / CONFIG), "vocab_sha256": sha256_file(directory / VOCAB),
                  "checkpoint_sha256": sha256_file(directory / CHECKPOINT)}
        if dataset_sha256 is not None:
            hashes["dataset_sha256"] = dataset_sha256
        summary = {"schema": SUMMARY_SCHEMA_V4, "architecture": ARCHITECTURE_V4, "status": "complete",
                   "seed": config.seed, "chosen": {"checkpoint": CHECKPOINT}, "hashes": hashes,
                   "vocab_sizes": vocab.sizes, "device": config.device, "threads": config.threads,
                   "torch_version": torch.__version__, "rules_epoch": rules_epoch, "provenance": dict(provenance),
                   "parents": dict(parents)}
        if native is not None:
            summary["native"] = dict(native)
        if training is not None:
            summary = {**training, **summary,
                       "chosen": {**training["chosen"], **summary["chosen"]},
                       "hashes": {**training["hashes"], **hashes}}
        _write_json_new(directory / SUMMARY, summary)
        written.update(summary)

    publish_directory(Path(output), build)
    return written


class RunPolicyPlayerModel:
    """A loaded scorer: ``scores`` returns one finite float per option (higher is preferred)."""

    def __init__(self, model, vocab: FeatureVocab):
        self.model = model.eval()
        self.vocab = vocab

    def scores(self, record: RunStateRecord, options: Sequence[Option], decision_type: str) -> list[float]:
        if not options:
            return []
        logits, _ = self._predict(record, options, decision_type)
        return logits

    def scores_and_value(self, record: RunStateRecord, options: Sequence[Option],
                         decision_type: str) -> tuple[list[float], list[float]]:
        """Return one logit per option and the state value outputs in head order."""
        logits, value = self._predict(record, options, decision_type)
        if not all(map(math.isfinite, value)):
            raise RunPolicyError("the scorer produced a non-finite value")
        return logits, value

    def _predict(self, record: RunStateRecord, options: Sequence[Option],
                 decision_type: str) -> tuple[list[float], list[float]]:
        import torch

        batch = collate([encode(self.vocab, record, options, decision_type)],
                               extra_features=self.vocab.extra_features)
        with torch.no_grad():
            logits, value = self.model(to_tensors(batch))
        scores = logits[0, :len(options)].tolist()
        if not all(map(math.isfinite, scores)):
            raise RunPolicyError("the scorer produced a non-finite score")
        return scores, value[0].tolist()


def run_policy_epoch(summary: Mapping) -> object:
    """A run-policy summary's rules epoch: its ``rules_epoch``, or gym-1.2.4 for a summary that predates the field."""
    return summary.get("rules_epoch", LEGACY_RUN_POLICY_EPOCH) if isinstance(summary, Mapping) else None


def require_run_policy_epoch(summary: Mapping, expected_epoch: str, *, what: str) -> None:
    """Refuse a run-policy summary from another rules epoch (``EpochMismatchError``, naming both)."""
    require_epoch(run_policy_epoch(summary), expected_epoch, what=what)


def load_run_policy(directory: Path, *, expected_epoch: str, scope: str = "production") -> RunPolicyPlayerModel:
    """Load the chosen checkpoint after checking the config, vocab and checkpoint hashes against the summary."""
    from spire_learn.neural.epoch_import import read_verified_run_policy

    files = read_verified_run_policy(directory, expected_epoch=expected_epoch, purpose="evaluate", scope=scope)
    summary = json.loads(files.summary)
    require_run_policy_epoch(summary, expected_epoch, what=f"run policy {directory}")
    return _load_run_policy_bytes(files, summary=summary)


def _load_run_policy(directory: Path, summary: dict, *, expected_epoch: str,
                     scope: str = "production") -> RunPolicyPlayerModel:
    """Every run-policy load: the summary's rules epoch must be ``expected_epoch``, and the directory must be loadable
    in it (``epoch_import.read_verified_run_policy``: in gym-1.2.9 the pinned import or an admitted entry of
    ``scope``); both before torch loads. The model is built from the bytes that reader read, never from a reopen.

    In a receipt-only or registry epoch ``summary`` must be the directory's own ``summary.json`` (the verified one)."""
    from spire_learn.neural.epoch_import import RECEIPT_ONLY_EPOCHS, REGISTRY_EPOCHS, read_verified_run_policy

    # The raw spelling reaches the reader: in a registry epoch an aliased path is refused, never normalised.
    require_run_policy_epoch(summary, expected_epoch, what=f"run policy {directory}")
    files = read_verified_run_policy(directory, expected_epoch=expected_epoch, purpose="evaluate", scope=scope)
    if (expected_epoch in RECEIPT_ONLY_EPOCHS | REGISTRY_EPOCHS) and json.loads(files.summary) != summary:
        raise EpochMismatchError(f"run policy {directory}: the summary offered is not the directory's summary.json, "
                                 f"which is the verified policy loadable in rules epoch {expected_epoch}")
    return _load_run_policy_bytes(files, summary=summary)


def _load_run_policy_bytes(files, *, summary: Mapping | None = None) -> RunPolicyPlayerModel:
    """Build the scorer from one verified snapshot (``epoch_import.VerifiedPolicyFiles``): the summary, the TOML config
    and the vocab JSON are parsed from its bytes and the checkpoint is ``torch.load(io.BytesIO(...))`` of its bytes.
    ``summary`` (default: the snapshot's) supplies the hashes the bytes must match. Nothing reopens the directory."""
    import io

    if summary is None:
        summary = json.loads(files.summary)
    import torch

    architecture = summary.get("architecture")
    if summary.get("schema") in _RETIRED_SCHEMAS or (
            "architecture" in summary and architecture not in _POLICY_SCHEMAS):
        raise RunPolicyError(f"summary.json is from a retired run-policy architecture ({summary.get('schema')}); "
                             f"this code needs {ARCHITECTURE} or {ARCHITECTURE_V4}: retrain")
    if architecture not in _POLICY_SCHEMAS:
        raise RunPolicyError("summary.json lacks a supported run-policy architecture")
    summary_schema, checkpoint_schema, value_outputs = _POLICY_SCHEMAS[architecture]
    if summary.get("schema") != summary_schema or summary.get("status") != "complete":
        raise RunPolicyError("summary.json is not a complete run-policy summary")
    hashes, chosen = summary.get("hashes"), summary.get("chosen")
    if not isinstance(hashes, dict) or not isinstance(chosen, dict):
        raise RunPolicyError("summary.json lacks hashes or chosen")
    name = chosen.get("checkpoint")
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise RunPolicyError("chosen checkpoint must be a file name inside the directory")
    if name != files.checkpoint_name:
        raise RunPolicyError(f"chosen checkpoint {name} is not the checkpoint that was read and verified")
    for file, data in ((CONFIG, files.config), (VOCAB, files.vocab), (name, files.checkpoint)):
        if data is None:
            raise FileNotFoundError(errno.ENOENT, "run-policy file is missing", str(Path(files.path) / file))
    required_hashes = ("config_sha256", "vocab_sha256", "checkpoint_sha256")
    if architecture == ARCHITECTURE or "dataset_sha256" in hashes:
        required_hashes += ("dataset_sha256",)
    for key in required_hashes:
        if not (isinstance(hashes.get(key), str) and _SHA256.fullmatch(hashes[key])):
            raise RunPolicyError(f"summary.json {key} must be a 64-hex sha256")
    for label, data, key in (("config", files.config, "config_sha256"), ("vocab", files.vocab, "vocab_sha256"),
                             ("checkpoint", files.checkpoint, "checkpoint_sha256")):
        if hashlib.sha256(data).hexdigest() != hashes[key]:
            raise RunPolicyError(f"{label} hash does not match summary.json")
    config_data = tomllib.loads(files.config.decode("utf-8"))
    if architecture == ARCHITECTURE_V4 and "clone_counts" in summary:
        _run_policy_config(config_data, Round0Config)
    else:
        _run_policy_config(config_data)
    torch.set_num_threads(1)
    vocab = FeatureVocab.from_json(json.loads(files.vocab.decode("utf-8")))
    if isinstance(vocab, V3FeatureVocab) != (architecture == ARCHITECTURE):
        raise RunPolicyError("vocabulary schema disagrees with the run-policy architecture")
    payload = torch.load(io.BytesIO(files.checkpoint), map_location="cpu", weights_only=True)
    if payload.get("schema") in _RETIRED_SCHEMAS or payload.get("architecture") not in _POLICY_SCHEMAS:
        raise RunPolicyError(f"checkpoint is from a retired run-policy architecture; "
                             f"this code needs {ARCHITECTURE} or {ARCHITECTURE_V4}: retrain")
    if (payload["architecture"] != architecture or payload.get("schema") != checkpoint_schema
            or payload.get("vocab_sizes") != vocab.sizes):
        raise RunPolicyError("checkpoint schema, architecture or vocabulary sizes disagree")
    settings = dict(payload["settings"])
    if settings.pop("value_outputs", value_outputs) != value_outputs:
        raise RunPolicyError("checkpoint value outputs disagree with its architecture")
    model = RunPolicy(vocab.sizes, **settings, value_outputs=value_outputs)
    model.load_state_dict(payload["state_dict"])
    return RunPolicyPlayerModel(model, vocab)


@dataclass(frozen=True)
class TransferReport:
    source_summary_sha256: str
    copied: tuple[str, ...]
    expanded: tuple[str, ...]


def transfer_from_v3(v3_dir: Path, expected_summary_sha256: str, vocab: FeatureVocab,
                     settings: Mapping[str, Any], *, expected_epoch: str) -> tuple[Any, TransferReport]:
    """Copy a pinned v3 checkpoint into v4, zeroing the added parameter regions."""
    directory = Path(v3_dir)
    summary_bytes = (directory / SUMMARY).read_bytes()
    summary_hash = hashlib.sha256(summary_bytes).hexdigest()
    if summary_hash != expected_summary_sha256:
        raise RunPolicyError("v3 summary.json SHA-256 does not match the expected SHA-256")
    summary = json.loads(summary_bytes)
    if summary.get("architecture") != ARCHITECTURE:
        raise RunPolicyError("transfer requires an arch-v3 source summary")
    source = _load_run_policy(directory, summary, expected_epoch=expected_epoch)

    if vocab.extra_features != EXTRA_FEATURES:
        raise RunPolicyError("transfer requires a v4 policy vocabulary")
    for table in ("names", "kinds", "types", "bosses"):
        old_entries, new_entries = getattr(source.vocab, table), getattr(vocab, table)
        if new_entries[:len(old_entries)] != old_entries:
            raise RunPolicyError(f"transfer vocabulary must preserve v3 {table} IDs")

    model_settings = dict(settings)
    if model_settings.pop("value_outputs", 3) != 3:
        raise RunPolicyError("transfer requires three value outputs")
    model = RunPolicy(vocab.sizes, **model_settings, value_outputs=3)
    if any(model.settings[key] != value for key, value in source.model.settings.items()):
        raise RunPolicyError("transfer must preserve the v3 embedding width, hidden width and layer count")

    old_state = source.model.state_dict()
    new_state = model.state_dict()
    if old_state.keys() != new_state.keys():
        raise RunPolicyError("transfer parameter names disagree")
    growth_axes = {
        "names.weight": 0, "kinds.weight": 0, "types.weight": 0, "bosses.weight": 0,
        "extras.weight": 1, "value.2.weight": 0, "value.2.bias": 0,
    }
    copied, expanded = [], []
    for name, target in new_state.items():
        original = old_state[name]
        if original.shape == target.shape:
            target.copy_(original)
            copied.append(name)
            continue
        axis = growth_axes.get(name)
        if (axis is None or original.ndim != target.ndim or original.shape[axis] >= target.shape[axis]
                or any(a != b for i, (a, b) in enumerate(zip(original.shape, target.shape)) if i != axis)):
            raise RunPolicyError(f"unexpected parameter shape change during transfer: {name}")
        target.zero_()
        target.narrow(axis, 0, original.shape[axis]).copy_(original)
        expanded.append(name)
    return model, TransferReport(summary_hash, tuple(copied), tuple(expanded))


@dataclass(frozen=True)
class CloneRow:
    run: str
    decision: int
    type: str
    record: RunStateRecord
    options: tuple[Option, ...]
    chosen: int
    rule: str
    return_to_go: float


@dataclass(frozen=True)
class ReturnRow:
    run: str
    decision: int
    record: RunStateRecord
    return_to_go: float


class CloneRows(list[CloneRow]):
    """Rule labels plus the joined, deduplicated value dataset and input provenance.

    ``rules_epoch`` is the epoch every chunk was checked against (``build_clone_rows``'s ``expected_epoch``);
    ``train_round0`` refuses rows from any other epoch."""

    def __init__(self, *, rules_epoch: str | None):
        super().__init__()
        self.rules_epoch = rules_epoch
        self.value_rows: list[ReturnRow] = []
        self.return_censored_rows = 0
        self.clone_unrouted = 0
        self.clone_divergent: Counter[str] = Counter()
        self.dropped_single_option: Counter[str] = Counter()
        self.chunks: list[dict] = []
        self.parent_shas: set[str] = set()

    def return_training_rows(self, config: Round0Config) -> list[ReturnRow]:
        return [row for row in self.value_rows if not round0_holdout(row.run, config)]

    @property
    def return_censored_runs(self) -> int:
        return sum(chunk["censored_runs"] for chunk in self.chunks)

    @property
    def dataset_sha256(self) -> str:
        manifest = [chunk["hashes"] for chunk in self.chunks]
        return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def build_clone_rows(chunk_dirs: Sequence[Path], *, expected_epoch: str) -> CloneRows:
    """Load train round-0 rule labels and join both decision streams to their run returns.

    Every chunk must be from rules epoch ``expected_epoch`` (its summary's ``provenance.rules_epoch``, read from the
    same bytes that admit the chunk), and no run may be fault-censored (user Ruling 2: a training truncation, which
    no trainer implements yet). The rows carry ``expected_epoch`` as their ``rules_epoch``. Refused in an epoch where
    ``round0_clone`` is held."""
    check_training_hold(expected_epoch, trainer="round0_clone")
    rows = CloneRows(rules_epoch=expected_epoch)
    run_ids: set[str] = set()
    for directory in sorted(map(Path, chunk_dirs)):
        summary_path = directory / SUMMARY
        try:
            summary_bytes = summary_path.read_bytes()
        except FileNotFoundError as error:
            raise RunPolicyError(f"{directory}: missing summary.json for completed clone chunk") from error
        summary = json.loads(summary_bytes)
        provenance = summary.get("provenance") or {}
        require_epoch(provenance.get("rules_epoch") if isinstance(provenance, dict) else None, expected_epoch,
                      what=f"clone chunk {directory}")
        panel = provenance.get("panel") or {}
        player = provenance.get("noncombat_player")
        parent_sha = (provenance.get("stage1") or {}).get("policy_summary_sha256")
        if (summary.get("schema") != "spire-learn-full-run-v1"
                or summary.get("status", "complete") != "complete"
                or provenance.get("partition") != "train" or panel.get("name") != "stage2-train"
                or panel.get("round") != 0 or provenance.get("character") != "ironclad"
                or not isinstance(player, dict) or player.get("kind") != "stage1"
                or player.get("arm") != "full" or player.get("keys") != "on"
                or not isinstance(parent_sha, str) or not _SHA256.fullmatch(parent_sha)):
            raise RunPolicyError(f"{directory}: expected a completed round-0 stage-1 train chunk")

        paths = {name: directory / f"{name}.jsonl" for name in ("runs", "clone_decisions", "policy_decisions")}
        chunk = {"path": str(directory), "hashes": {name: sha256_file(path) for name, path in paths.items()},
                 "summary_sha256": hashlib.sha256(summary_bytes).hexdigest(), "provenance": provenance}
        rows.parent_shas.add(parent_sha)
        returns = {}
        censored = set()
        for run in _jsonl(paths["runs"]):
            rows.clone_unrouted += run.get("clone_unrouted", 0)
            rows.clone_divergent.update(run.get("clone_divergent", {}))
            run_id = run["run_id"]
            if run_id in run_ids:
                raise RunPolicyError(f"duplicate clone run {run_id!r}")
            run_ids.add(run_id)
            episode_return = float(run["episode_return"])
            if not math.isfinite(episode_return):
                raise RunPolicyError(f"non-finite episode return for clone run {run_id!r}")
            if refuse_fault_censored_run(run, f"clone run {run_id!r}"):
                censored.add(run_id)
            returns[run_id] = episode_return
            if "stage1" in run:
                rows.parent_shas.add(run["stage1"]["policy_summary_sha256"])
        if not returns or (summary.get("aggregates") or {}).get("runs") != len(returns):
            raise RunPolicyError(f"{directory}: completed chunk run count disagrees with runs.jsonl")
        chunk["runs"] = len(returns)
        chunk["censored_runs"] = len(censored)
        rows.chunks.append(chunk)

        seen = {}
        for stream in ("clone_decisions", "policy_decisions"):
            is_clone = stream == "clone_decisions"
            for data in _jsonl(paths[stream]):
                run_id, decision = data.get("run"), data.get("decision")
                if data.get("partition") != "train":
                    raise RunPolicyError(f"{run_id}: clone runs must use the train partition")
                round_index = data.get("round")
                if (type(round_index) is not int or round_index != 0
                        or not isinstance(run_id, str) or run_id not in returns):
                    raise RunPolicyError(f"{run_id}: decision must belong to a round-0 run in this chunk")
                if type(decision) is not int or decision < 0:
                    raise RunPolicyError(f"{run_id}: invalid decision index in {stream}")
                if data.get("policy_summary_sha256") != parent_sha:
                    raise RunPolicyError(f"{run_id}: wrong policy summary SHA-256 in {stream}")
                return_before = data.get("return_before")
                if type(return_before) not in (int, float):
                    raise RunPolicyError(f"{run_id}: invalid return_before in {stream}")
                try:
                    target = returns[run_id] - return_before
                    record = RunStateRecord.from_json(data["record"])
                except (KeyError, TypeError, ValueError, OverflowError) as error:
                    raise RunPolicyError(f"{run_id}: invalid record or return_before in {stream}") from error
                if not math.isfinite(target):
                    raise RunPolicyError(f"{run_id}: non-finite return target")
                key = (run_id, decision)
                if key in seen:
                    origin, old_record, old_target = seen[key]
                    if origin == stream or (old_record, old_target) != (record, target):
                        raise RunPolicyError(f"conflicting decision {key!r} in {stream}")
                    seen[key] = (stream, old_record, old_target)
                    continue
                seen[key] = (stream, record, target)
                if run_id in censored:
                    rows.return_censored_rows += 1
                else:
                    rows.value_rows.append(ReturnRow(run_id, decision, record, target))
                if not is_clone:
                    continue
                kind, rule, chosen = data.get("type"), data.get("rule"), data.get("chosen")
                if (data.get("clone") is not True or kind not in CLONE_TYPES
                        or not isinstance(rule, str) or rule.startswith("policy:")):
                    raise RunPolicyError(f"{run_id}: invalid {stream} row for {kind!r}")
                try:
                    options = tuple(Option.from_json(option) for option in data["options"])
                except (KeyError, TypeError, ValueError, OverflowError) as error:
                    raise RunPolicyError(f"{run_id}: invalid {stream} option data") from error
                if type(chosen) is not int or not 0 <= chosen < len(options):
                    raise RunPolicyError(f"{run_id}: chosen must index a recorded option")
                if len(options) == 1:
                    rows.dropped_single_option[kind] += 1
                else:
                    rows.append(CloneRow(run_id, decision, kind, record, options, chosen, rule, target))
    return rows


def round0_holdout(run: str, config: Round0Config) -> bool:
    digest = hashlib.sha256(f"{config.seed}:{run}".encode()).digest()
    return int.from_bytes(digest, "big") < int(config.clone_holdout_share * (1 << 256))


def _clone_census(counts: Mapping[str, int]) -> dict:
    # The 256-run census reports multi-option counts for map and raw counts elsewhere.
    census = {"map": 1628, "shop": 520, "neow": 256, "event": 744,
              "deck_select": 457, "potion_reward": 783, "emerald_reward": 2}
    comparison = {}
    for kind, count in census.items():
        expected = count * (4096 // 256)
        actual = counts[kind]
        comparison[kind] = {"actual": actual, "expected": expected,
                            "within_tolerance": abs(actual - expected) <= 0.1 * expected}
    return comparison


def train_round0(config: Round0Config | Path, clone_rows: CloneRows, expert_dir: Path, adopted_dir: Path,
                 output: Path, *, adopted_sha: str = ADOPTED_V3_SHA, provenance: Mapping | None = None,
                 expected_epoch: str) -> dict:
    """Transfer the pinned v3 policy and train the clone, expert anchor and return objectives on CPU.

    Refused in an epoch where ``round0_clone`` is held, and for clone rows read for another epoch, before anything is
    read or written."""
    check_training_hold(expected_epoch, trainer="round0_clone")
    require_epoch(getattr(clone_rows, "rules_epoch", None), expected_epoch, what="the round-0 clone dataset")
    if isinstance(config, Round0Config):
        config = _run_policy_config(asdict(config), Round0Config)
    else:
        config = load_round0_config(config)
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise RunPolicyError("output must be a new directory")
    if clone_rows.parent_shas != {adopted_sha}:
        raise RunPolicyError("clone decisions must come from the adopted v3 summary SHA-256")

    clone_train, clone_holdout = [], []
    for row in clone_rows:
        split = clone_holdout if round0_holdout(row.run, config) else clone_train
        split.append(row)
    required_types = set(CLONE_TYPES) - set(config.waive_zero_types)
    missing_rows = required_types - {row.type for row in clone_train}
    if missing_rows:
        raise RunPolicyError(f"zero clone-train rows for types: {', '.join(sorted(missing_rows))}")
    return_train = clone_rows.return_training_rows(config)
    expert_path = Path(expert_dir) / "ironclad.jsonl"
    expert = read_rows(expert_path)
    expert_train = [row for row in expert if row.split == "train"]
    expert_selection = [row for row in expert if row.split == "selection"]
    if not all((clone_train, clone_holdout, expert_train, expert_selection, return_train)):
        raise RunPolicyError("round 0 needs clone train/holdout, expert train/selection and return targets")

    adopted_dir = Path(adopted_dir)
    summary = json.loads((adopted_dir / SUMMARY).read_bytes())
    if sha256_file(adopted_dir / SUMMARY) != adopted_sha or summary.get("architecture") != ARCHITECTURE:
        raise RunPolicyError("adopted policy must have the pinned v3 summary SHA-256")
    require_run_policy_epoch(summary, expected_epoch, what=f"adopted policy {adopted_dir}")
    v3 = FeatureVocab.from_json(json.loads((adopted_dir / VOCAB).read_bytes()))
    # Reuse the record-name collection used by the expert trainer. Keep the v3 boss table.
    names = FeatureVocab.build(_CloneVocabRow(row.record, row.options) for row in clone_train).names
    vocab = extend_vocab(v3, names, sorted({option.kind for row in clone_train for option in row.options}),
                         sorted({row.type for row in clone_train}))
    missing_vocab = required_types - set(vocab.types)
    if missing_vocab:
        raise RunPolicyError(f"clone types missing from the vocabulary: {', '.join(sorted(missing_vocab))}")

    import torch
    import torch.nn.functional as F

    settings = {name: getattr(config, name) for name in ("embed", "hidden", "layers")}
    torch.manual_seed(config.seed)
    model, transfer = transfer_from_v3(adopted_dir, adopted_sha, vocab, settings, expected_epoch=expected_epoch)
    torch.set_num_threads(config.threads)  # transfer's loader pins one thread
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    shuffler = torch.Generator().manual_seed(config.seed)

    def encode_clone(row):
        return {**encode(vocab, row.record, row.options, row.type), "chosen": row.chosen}

    clone_enc = [encode_clone(row) for row in clone_train]
    expert_enc = [encode_row(vocab, row) for row in expert_train]
    # The return head consumes state alone, so no options are needed for this stream.
    return_enc = [encode(vocab, row.record, (), "") for row in return_train]
    targets = [row.return_to_go / RETURN_SCALE for row in return_train]
    clone_eval = prepare_eval([encode_clone(row) for row in clone_holdout], [row.type for row in clone_holdout], v4=True)
    expert_eval = prepare_eval([encode_row(vocab, row) for row in expert_selection],
                               [row.type for row in expert_selection], v4=True)

    best_nll = math.inf
    best_epoch = 0
    best_state = None
    history = []
    cpu_start, wall_start = process_time(), perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        # Each optimizer step sees all three objectives. Cycle the shorter shuffled batch streams.
        batches = [_round0_batches(len(data), config.batch, shuffler)
                   for data in (clone_enc, expert_enc, return_enc)]
        steps = max(map(len, batches))
        running = 0.0
        for step in range(steps):
            clone_ids, expert_ids, return_ids = (indices[step % len(indices)] for indices in batches)
            clone_batch = to_tensors(collate([clone_enc[i] for i in clone_ids]))
            expert_batch = to_tensors(collate([expert_enc[i] for i in expert_ids]))
            return_batch = to_tensors(collate([return_enc[i] for i in return_ids]))
            logits, _ = model(clone_batch)
            clone_nll = F.cross_entropy(logits, clone_batch["chosen"])
            _, expert_nll, expert_value = losses(model, expert_batch, value_weight=config.value_weight)
            prediction = model.value(model.encode_state(return_batch))[:, 2]
            return_mse = F.mse_loss(prediction, torch.tensor([targets[i] for i in return_ids], dtype=prediction.dtype))
            loss = (config.clone_weight * clone_nll + config.expert_weight * expert_nll
                    + config.value_weight * expert_value + config.return_weight * return_mse)
            if not torch.isfinite(loss):
                raise RunPolicyError(f"non-finite round-0 training loss at epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()

        clone_metrics, expert_metrics = evaluate(model, clone_eval), evaluate(model, expert_eval)
        clone_nll, expert_nll = clone_metrics["all"]["nll"], expert_metrics["all"]["nll"]
        nll = config.clone_weight * clone_nll + config.expert_weight * expert_nll
        if not math.isfinite(nll):
            raise RunPolicyError(f"non-finite round-0 selection NLL at epoch {epoch}")
        history.append({"epoch": epoch, "optimizer_steps": steps, "train_loss": running / steps,
                        "selection_nll": nll, "clone_holdout_nll": clone_nll, "expert_selection_nll": expert_nll})
        if nll < best_nll:
            best_nll, best_epoch = nll, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best_metrics = {"clone_holdout": clone_metrics, "expert_selection": expert_metrics}
        elif epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(best_state)
    counts = Counter({kind: 0 for kind in CLONE_TYPES})
    counts.update(row.type for row in clone_rows)
    return save_run_policy_v4(model, vocab, asdict(config), output, rules_epoch=expected_epoch, parents={
        "v3_summary_sha256": transfer.source_summary_sha256,
    }, provenance={
        **(provenance or {}), "round": 0, "clone_chunks": clone_rows.chunks,
        "expert": str(expert_path), "adopted": str(adopted_dir), "return_scale": RETURN_SCALE,
        "training_cpu_seconds": process_time() - cpu_start, "training_wall_seconds": perf_counter() - wall_start,
        "gpu_seconds": 0, "qualifications": ["RNG-001", "TIME-001", "simulator-only"],
    }, training={
        "rows": {"clone_train": len(clone_train), "clone_holdout": len(clone_holdout),
                 "return_train": len(return_enc), "expert_train": len(expert_train),
                 "expert_selection": len(expert_selection), "expert_final": "excluded",
                 "clone_runs": sum(chunk["runs"] for chunk in clone_rows.chunks),
                 "censored_clone_runs": clone_rows.return_censored_runs},
        "return_censored_runs": clone_rows.return_censored_runs,
        "return_censored_rows": clone_rows.return_censored_rows,
        "clone_counts": dict(counts), "clone_dropped_single_option": dict(clone_rows.dropped_single_option),
        "clone_census": _clone_census(counts) | {"clone_unrouted": clone_rows.clone_unrouted,
                                                "clone_divergent": dict(clone_rows.clone_divergent)}, "history": history, "epochs_run": len(history),
        "chosen": {"epoch": best_epoch, "selection_nll": best_nll}, "selection": best_metrics,
        "hashes": {"clone_dataset_sha256": clone_rows.dataset_sha256, "expert_dataset_sha256": sha256_file(expert_path)},
    })


@dataclass(frozen=True)
class _CloneVocabRow:
    state: RunStateRecord
    options: tuple[Option, ...]
    split: str = "train"


def _round0_batches(size: int, batch_size: int, shuffler) -> list[list[int]]:
    import torch

    order = torch.randperm(size, generator=shuffler).tolist()
    return [order[start:start + batch_size] for start in range(0, size, batch_size)]
