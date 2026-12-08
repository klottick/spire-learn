#!/usr/bin/env python3
"""Act-boss row check: were the stage-2 policy's Champ and Collector boss rows trained? (RUN-SEARCH spec §2)

``boss_rows_check.py --policy DIR --policy-sha SHA --round0-summary FILE --rollouts DIR [DIR ...] --out FILE``

The verdict is TRAINED, UNTRAINED or STOP, from recorded public fields only (each decision's public ``record.boss``
and each run's public ``act_bosses`` assignment); no seed or hidden state is read.

- **(a) Provenance** (``expert_rows``). The round-0 summary's file SHA-256 must be ``R0SHA``. The expert dataset it
  names (``provenance.expert``, an absolute path) must hash to its ``hashes.expert_dataset_sha256``, before and after
  it is read. Its rows are read by the trainer's own reader (``run_policy_features.read_rows``), and the rows with
  ``split == "train"`` and ``state.act == 2`` are counted by ``state.boss``.
- **(b) Live mapping** (``live_mapping``). The rollout chunks are read by the shared chunk reader
  (``repin_determinism.load_arm``: ownership, uniqueness and completeness of run and policy rows). Every Act 2
  ``policy_decisions`` row's ``record.boss`` must equal its run's public assignment (``act_boss_report.assignment``,
  ``act_bosses["2"]``), and its ``boss_id`` is taken from the real encoder, ``encode(vocab, record, options, type)``.
  In the CLI every chunk must be from the pinned rules epoch and every row played by ``--policy-sha``.
- **(c) Verdict** (``verdict``). Each named boss (Champ, Collector) needs at least one live row, and every live Act 2
  row's encoded id must be its boss's own vocab id: never another id, ``UNKNOWN_ID`` or the ``boss_unknown`` id. Then
  TRAINED when each named boss has at least ``min_rows`` (100) Act 2 train rows in (a), otherwise UNTRAINED, naming
  the rows below it (``rows``: the rows a ``boss-init`` may change).
- **(d) Diagnostic only** (``boss_distances``). The L2 distance of each named row of ``bosses.weight`` to the
  ``UNKNOWN_ID``, ``boss_unknown`` and ``bronze_automaton`` rows. It never changes the verdict.

The policy is loaded by the stage-2 loader (``stage2_player.load_stage2_policy``): the summary must hash to
``--policy-sha``, be from the pinned rules epoch and be loadable in it, and its config, vocab and checkpoint must match
the summary's hashes. That load is the only torch use (to read ``bosses.weight``); importing this module needs neither
torch nor numpy.

Exit status: 0 with a completed verdict (TRAINED or UNTRAINED) written to ``--out`` (``check.json``, created
exclusively); 6 on a STOP (any missing or unverifiable input, a mapping defect or a boss without live rows), with
nothing written; 2 on an input error (malformed arguments, an existing ``--out`` or a missing parent directory).
Callers branch on the attested ``check.json``, never on the exit status alone.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
import re
import sys

_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]

from scripts.neural.act_boss_report import assignment  # noqa: E402
from scripts.neural.repin_determinism import load_arm  # noqa: E402
from spire_learn.neural.gym_contracts import PINNED_CONTRACT, require_epoch  # noqa: E402
from spire_learn.neural.run_policy import _write_json_new, sha256_file  # noqa: E402
from spire_learn.neural.run_policy_features import UNKNOWN_ID, FeatureVocab, encode, read_rows  # noqa: E402
from spire_learn.neural.run_record import BOSS_UNKNOWN, Option, RunStateRecord  # noqa: E402

SCHEMA = "spire-learn-boss-rows-check-v1"
# The round-0 summary that anchors the training record (plan: R0SHA).
R0SHA = "dbb87369bcf2c99e94a548f36989454330a5102c107cac69039bf3cf999c269e"
# The imported stage-2 policy (plan: PSHA); production passes it as --policy-sha.
PSHA = "fa3ba7845d94b1e9e594e57dc64b10350090f677afde49e3044b57c5d74b4f39"
ACT = 2
BOSSES = ("champ", "collector")
MIN_ROWS = 100
REFERENCE_BOSS = "bronze_automaton"
TRAINED, UNTRAINED = "TRAINED", "UNTRAINED"
EXIT_STOP, EXIT_INPUT = 6, 2
_SHA256 = re.compile(r"[0-9a-f]{64}")


class CheckStop(Exception):
    """A STOP: ``reason`` is ``provenance``, ``policy``, ``rollouts``, ``mapping`` or ``coverage``."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


# --- (a) provenance --------------------------------------------------------------------------------------------------

def _round0_expert(round0_summary: Path, expected_summary_sha256: str) -> tuple[Path, str, dict[str, int]]:
    """The verified expert dataset path, its SHA-256 and its Act 2 train-row counts by boss."""
    path = Path(round0_summary)
    try:
        data = path.read_bytes()
    except OSError as error:
        raise CheckStop("provenance", f"round-0 summary {path} is unreadable ({error})") from error
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_summary_sha256:
        raise CheckStop("provenance", f"round-0 summary {path} has SHA-256 {digest}, not {expected_summary_sha256}")
    try:
        summary = json.loads(data)
    except ValueError as error:
        raise CheckStop("provenance", f"round-0 summary {path} is not JSON") from error
    provenance = summary.get("provenance") if isinstance(summary, dict) else None
    hashes = summary.get("hashes") if isinstance(summary, dict) else None
    expert = provenance.get("expert") if isinstance(provenance, dict) else None
    recorded = hashes.get("expert_dataset_sha256") if isinstance(hashes, dict) else None
    if not isinstance(expert, str) or not Path(expert).is_absolute():
        raise CheckStop("provenance", f"round-0 summary {path} does not name an absolute provenance.expert")
    if not isinstance(recorded, str) or not _SHA256.fullmatch(recorded):
        raise CheckStop("provenance", f"round-0 summary {path} does not record hashes.expert_dataset_sha256")
    expert_path = Path(expert)
    try:
        before = sha256_file(expert_path)
        if before != recorded:
            raise CheckStop("provenance", f"expert dataset {expert_path} has SHA-256 {before}, not the recorded "
                                          f"{recorded}")
        rows = read_rows(expert_path)
        after = sha256_file(expert_path)
    except OSError as error:
        raise CheckStop("provenance", f"expert dataset {expert_path} is unreadable ({error})") from error
    except (ValueError, KeyError, TypeError) as error:
        raise CheckStop("provenance", f"expert dataset {expert_path} has an unreadable row ({error})") from error
    if after != recorded:
        raise CheckStop("provenance", f"expert dataset {expert_path} changed while it was read")
    counts: dict[str, int] = {}
    for row in rows:
        if row.split == "train" and row.state.act == ACT:
            counts[row.state.boss] = counts.get(row.state.boss, 0) + 1
    return expert_path, recorded, counts


def expert_rows(round0_summary: Path, expected_summary_sha256: str = R0SHA) -> dict[str, int]:
    """Act 2 train-split expert rows by ``state.boss``, from the dataset the round-0 summary records (a STOP on any
    hash mismatch or missing file)."""
    return _round0_expert(round0_summary, expected_summary_sha256)[2]


# --- (b) live mapping ------------------------------------------------------------------------------------------------

def live_mapping(chunk_dirs: Sequence[Path], vocab: FeatureVocab, *, policy_sha256: str | None = None,
                 expected_epoch: str | None = None) -> dict[str, dict]:
    """Per Act 2 boss: ``{"rows": n, "ids": {encoded boss_id, ...}}`` over every Act 2 policy row of the chunks.

    A row's ``record.boss`` must equal its run's public ``act_bosses["2"]`` (``CheckStop("mapping")``). With
    ``policy_sha256``, every chunk and row must be that policy's; with ``expected_epoch``, every chunk that epoch's."""
    try:
        arm = load_arm("rollout", [Path(directory) for directory in chunk_dirs])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CheckStop("rollouts", f"the rollout chunks are unreadable or incomplete ({error})") from error
    for directory, summary in arm["summaries"]:
        provenance = summary.get("provenance") if isinstance(summary, dict) else None
        provenance = provenance if isinstance(provenance, dict) else {}
        if expected_epoch is not None:
            try:
                require_epoch(provenance.get("rules_epoch"), expected_epoch, what=f"rollout chunk {directory}")
            except ValueError as error:
                raise CheckStop("rollouts", str(error)) from error
        if policy_sha256 is not None and (provenance.get("stage2") or {}).get("policy_summary_sha256") != policy_sha256:
            raise CheckStop("rollouts", f"rollout chunk {directory} was not played by policy {policy_sha256}")
    live: dict[str, dict] = {}
    for run in arm["runs"]:
        run_id = run["run_id"]
        for row in arm["decisions"].get(run_id, ()):
            where = f"run {run_id} decision {row.get('decision')}"
            if policy_sha256 is not None and row.get("policy_summary_sha256") != policy_sha256:
                raise CheckStop("rollouts", f"{where} was not played by policy {policy_sha256}")
            try:
                record = RunStateRecord.from_json(row["record"])
                if record.act != ACT:
                    continue
                options = tuple(Option.from_json(option) for option in row["options"])
                kind = row["type"]
            except (KeyError, TypeError, ValueError) as error:
                raise CheckStop("rollouts", f"{where} has no readable record, options or type ({error})") from error
            act_bosses = run.get("act_bosses")
            public = assignment(run, ACT) if isinstance(act_bosses, dict) else None
            if public != record.boss:
                raise CheckStop("mapping", f"{where}: record.boss {record.boss!r} is not the run's public Act 2 "
                                           f"assignment {public!r}")
            unit = live.setdefault(record.boss, {"rows": 0, "ids": set()})
            unit["rows"] += 1
            unit["ids"].add(encode(vocab, record, options, kind)["boss_id"])
    return live


# --- (c) verdict -----------------------------------------------------------------------------------------------------

def verdict(expert: Mapping[str, int], live: Mapping[str, Mapping], vocab: FeatureVocab,
            bosses: Sequence[str] = BOSSES, min_rows: int = MIN_ROWS) -> dict:
    """TRAINED or UNTRAINED (``rows`` names the untrained ones); a ``CheckStop`` on a mapping defect or no coverage."""
    if type(min_rows) is not int or min_rows < 1:
        raise ValueError("min_rows must be a positive integer")
    unknown = vocab.boss_id(BOSS_UNKNOWN)
    for boss, unit in live.items():
        own = vocab.boss_id(boss)
        for encoded in sorted(unit["ids"]):
            if encoded in (UNKNOWN_ID, unknown) or encoded != own:
                raise CheckStop("mapping", f"Act 2 rows of {boss!r} encode to boss id {encoded} (its own vocab id "
                                           f"is {own}; UNKNOWN_ID is {UNKNOWN_ID}, boss_unknown is {unknown})")
    checked, rows = {}, []
    for boss in bosses:
        unit = live.get(boss)
        if not unit or unit["rows"] < 1:
            raise CheckStop("coverage", f"no live Act 2 policy row has boss {boss!r}")
        own = vocab.boss_id(boss)
        if own in (UNKNOWN_ID, unknown):
            raise CheckStop("mapping", f"{boss!r} has no vocab row of its own")
        count = int(expert.get(boss, 0))
        checked[boss] = {"id": own, "expert_train_rows": count, "live_rows": unit["rows"]}
        if count < min_rows:
            rows.append({"boss": boss, "id": own})
    return {"verdict": UNTRAINED if rows else TRAINED, "rows": rows, "min_rows": min_rows, "bosses": list(bosses),
            "checked": checked}


# --- (d) diagnostic --------------------------------------------------------------------------------------------------

def boss_distances(table: Sequence[Sequence[float]], vocab: FeatureVocab,
                   bosses: Sequence[str] = BOSSES) -> dict[str, dict]:
    """L2 distances of each named row of ``bosses.weight`` to the ``UNKNOWN_ID``, ``boss_unknown`` and
    ``bronze_automaton`` rows (null when the vocabulary has no such boss)."""
    if len(table) != vocab.sizes["bosses"] or not all(isinstance(row, Sequence) for row in table):
        raise CheckStop("policy", f"bosses.weight has {len(table)} rows, not the vocabulary's "
                                  f"{vocab.sizes['bosses']}")
    width = len(table[0]) if table else 0
    if any(len(row) != width or not all(math.isfinite(value) for value in row) for row in table):
        raise CheckStop("policy", "bosses.weight is ragged or not finite")

    def row(boss: str) -> Sequence[float] | None:
        index = vocab.boss_id(boss)
        return None if index == UNKNOWN_ID else table[index]

    references = {"unknown_id": table[UNKNOWN_ID], "boss_unknown": row(BOSS_UNKNOWN),
                  REFERENCE_BOSS: row(REFERENCE_BOSS)}
    distances = {}
    for boss in bosses:
        own = row(boss)
        distances[boss] = {name: (None if own is None or reference is None else math.dist(own, reference))
                           for name, reference in references.items()}
    return distances


# --- the policy ------------------------------------------------------------------------------------------------------

def bosses_weight(model) -> list[list[float]]:
    """The model's ``bosses`` embedding table as float64 lists (the only torch use in this check)."""
    import torch

    with torch.no_grad():
        return model.bosses.weight.detach().to(torch.float64).tolist()


def read_policy(policy_dir: Path, policy_sha256: str, *, expected_epoch: str) -> tuple[FeatureVocab, list]:
    """The verified stage-2 policy's vocabulary and ``bosses.weight`` (``stage2_player.load_stage2_policy``)."""
    from spire_learn.neural.stage2_player import load_stage2_policy

    player = load_stage2_policy(Path(policy_dir), policy_sha256, expected_epoch=expected_epoch)
    return player.vocab, bosses_weight(player.model)


PolicyReader = Callable[..., tuple[FeatureVocab, list]]


# --- the CLI ---------------------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """The entry's parser (host-importable; no abbreviations, so ``--policy`` never stands for another flag)."""
    parser = argparse.ArgumentParser(prog="boss_rows_check.py", description=__doc__.splitlines()[0],
                                     allow_abbrev=False)
    parser.add_argument("--policy", type=Path, required=True, help="the stage-2 policy directory")
    parser.add_argument("--policy-sha", required=True, help="its summary.json SHA-256 (PSHA)")
    parser.add_argument("--round0-summary", type=Path, required=True, help="the round-0 summary.json (R0SHA)")
    parser.add_argument("--rollouts", type=Path, nargs="+", required=True, help="the stage2-r40 chunk directories")
    parser.add_argument("--out", type=Path, required=True, help="check.json, created exclusively")
    return parser


def _rollout_hashes(chunk_dirs: Iterable[Path]) -> list[dict]:
    hashes = []
    for directory in chunk_dirs:
        try:
            hashes.append({"path": str(directory), **{f"{name}_sha256": sha256_file(Path(directory) / f"{name}{ext}")
                                                      for name, ext in (("summary", ".json"), ("runs", ".jsonl"),
                                                                        ("policy_decisions", ".jsonl"))}})
        except OSError as error:
            raise CheckStop("rollouts", f"rollout chunk {directory} is unreadable ({error})") from error
    return hashes


def run_check(args: argparse.Namespace, *, policy_reader: PolicyReader, round0_sha256: str) -> dict:
    """Every step of the check; returns the ``check.json`` document or raises ``CheckStop``."""
    epoch = PINNED_CONTRACT.rules_epoch
    expert_path, expert_sha, expert = _round0_expert(args.round0_summary, round0_sha256)
    try:
        vocab, table = policy_reader(args.policy, args.policy_sha, expected_epoch=epoch)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        raise CheckStop("policy", f"policy {args.policy} is refused ({type(error).__name__}: {error})") from error
    rollouts = _rollout_hashes(args.rollouts)
    live = live_mapping(args.rollouts, vocab, policy_sha256=args.policy_sha, expected_epoch=epoch)
    result = verdict(expert, live, vocab)
    distances = boss_distances(table, vocab)
    return {
        "schema": SCHEMA, **result, "rules_epoch": epoch,
        "policy": {"path": str(args.policy), "summary_sha256": args.policy_sha,
                   "bosses": list(vocab.bosses), "boss_ids": {boss: vocab.boss_id(boss) for boss in vocab.bosses}},
        "round0": {"summary": str(args.round0_summary), "summary_sha256": round0_sha256,
                   "expert_dataset": str(expert_path), "expert_dataset_sha256": expert_sha,
                   "act2_train_rows": dict(sorted(expert.items()))},
        "rollouts": rollouts,
        "live": {boss: {"rows": unit["rows"], "ids": sorted(unit["ids"])} for boss, unit in sorted(live.items())},
        "diagnostics": {"l2_distances": distances},
    }


def main(argv: Sequence[str] | None = None, *, policy_reader: PolicyReader = read_policy,
         round0_sha256: str = R0SHA) -> int:
    args = build_parser().parse_args(argv)
    if not _SHA256.fullmatch(args.policy_sha):
        print("boss_rows_check: --policy-sha must be 64 lowercase hex characters", file=sys.stderr)
        return EXIT_INPUT
    if args.out.exists() or args.out.is_symlink() or not args.out.parent.is_dir():
        print(f"boss_rows_check: --out {args.out} must be a new file in an existing directory", file=sys.stderr)
        return EXIT_INPUT
    try:
        document = run_check(args, policy_reader=policy_reader, round0_sha256=round0_sha256)
    except CheckStop as stop:
        print(f"boss_rows_check: STOP ({stop})", file=sys.stderr)
        return EXIT_STOP
    _write_json_new(args.out, document)
    rows = ", ".join(row["boss"] for row in document["rows"]) or "none"
    print(f"boss_rows_check: {document['verdict']} (untrained rows: {rows})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
