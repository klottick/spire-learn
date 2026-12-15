#!/usr/bin/env python3
"""Play whole Ironclad A20 Standard runs with separate combat and non-combat players.

The run panel is ``RUN_PANEL_SIZE`` selection-partition runs with environment seeds
``environment_seed_for("selection", replica=0, ordinal=RUN_PANEL_SEED_OFFSET + i)``, experienced
creation and a full Neow; its identity is the sha256 of the seed list, the partition and the
settings. One call plays ``--runs FIRST:COUNT`` into a fresh
``--output`` under ``artifacts/development/neural-combat/full-run/``. ``--smoke`` plays the same
indices on ordinals past the panel (never a panel run) for harness checks.

``--panel`` picks ``r1-64`` (default), ``selection-256``, ``final-512``, ``smoke`` or ``stage2-train``.
``smoke`` and ``stage2-train`` support all four characters. The train panel requires ``--round 0..63``
and uses up to
``TRAIN_CHUNK_RUNS`` runs per call. Other panels use up to ``CHUNK_RUNS``.
``--noncombat-player heuristic|stage1:<abs dir>[,arm=..][,keys=..]`` picks the non-combat
player. Stage 1 requires a fast combat player and a panel other than r1-64.
Stage 2 uses stage2:<abs dir>,sha=<summary sha>[,sample=on]; in a registry epoch the policy is the pinned
import or a native-registry entry admitted with ``--policy-scope`` (production, the default; smoke and
qualification only for their dedicated jobs). New panels set ``victory`` to
``heart_victory``; every run row also has ``heart_victory``, ``act3_cleared`` and ``keys``.

Every boundary is routed by ``parse_lifecycle(combat_view()["info"]).active``: combat boundaries
(events' combats too) go to ``--combat-player``, the rest to the selected non-combat player.

- ``teacher:<name>`` loads ``<name>`` from ``--teachers`` with ``allow_uncalibrated=True`` (recorded)
  and plays each move through ``search_teacher_entry._decision``, the search being
  ``RunEnv.public_search(..., observation="compact", capacity_preset=...)`` on the bridged compact
  frame. A root refused with a ``RunUnsupportedBoundaryError`` whose class is in
  ``ROOT_REFUSAL_CLASSES`` plays the teacher's ``playout_choice`` and is counted; any other refusal
  class, and every ``RunStateError`` at a live root, is a fault and raises.
- ``checkpoint:<path>`` plays ``CheckpointPlayer(deterministic=True)`` on the bridged ``CombatFrame``
  (the PPO r1 checkpoint: ``label.MIXED_MODEL_CONFIG``, one value head, the win/loss objective). The text is
  forwarded as given and dispatched once, in ``run_chunk`` after ``_check_gym``, on the rules epoch of the live
  mapping its actor's identity uses: in a registry epoch ``epoch_import.read_verified_checkpoint`` reads the raw
  text before any hash or open (an alias is refused), ``provenance.checkpoint`` is the digest of the bytes read and
  the worker's actor loads the raw text with that digest as ``expected_checkpoint_sha256``; in a historical epoch
  the path is resolved against the repository root and hashed as before.
- ``student:<absolute distill_train output dir>`` plays a distilled student the same way (reflex argmax,
  same bridged frame, policy built through the model-family registry). The checkpoint is resolved as
  ``student_eval_entry.load_student`` does (``summary.json``'s ``chosen.checkpoint``, delta 12), against the
  identity and model config (three value heads) of ``STUDENT_TEMPLATE``, the student-eval template; any
  difference, a missing summary, an unknown family or a non-finite legal logit raises. ``--teachers`` is
  refused without ``--search-player``. ``summary.json`` records the resolved checkpoint, its file hashes and the
  training summary sha256: in a registry epoch the digests of the bytes ``load_student`` verified (the raw text,
  never normalised), which the worker's actor must read (``expected_checkpoint_sha256``). ``provenance.student``
  keeps its pre-M2 fields (the digests are ``provenance.checkpoint``; ``STUDENT_RECEIPT_FIELDS``).

``--search-player student:<absolute dir> --search-kinds K[,K...]`` hands the listed kinds' fights of a ``checkpoint:``
or ``student:`` run to a second student (S1b at elites and bosses), resolved and verified as ``student:`` is: every
decision of such a fight is ``player2.act(frame, legal)`` on the same bridged public frame, root ``policy``; no search
runs, so there is no branch refusal or fallback. It takes no ``--teachers``; ``teacher:`` combat players, ``stage1``
and ``--record-replay`` are refused as below. Provenance adds ``search_player`` (``student:<dir>``),
``search_kinds`` and ``search_student`` (its ``training_summary_sha256``, ``checkpoint_sha256``, ``chosen_step``,
``chosen_name`` and ``admission``), with no teacher fields; fight rows add ``player`` and run rows
``search_fights``, as with a teacher.

``--search-player teacher:<name> --search-kinds K[,K...]`` (K from ``SEARCH_KINDS``: hallway, elite, boss, event;
distinct, at least one) hands whole fights of a ``checkpoint:`` or ``student:`` run to a search teacher, loaded from
``--teachers`` with ``allow_uncalibrated=True``. A fight whose ``kind`` (read from the public map node at its first
combat decision, as in ``fight_starts.jsonl``) is listed is played, every decision, through the ``teacher:`` branch
above with the search teacher: the same refusal counting, faults, research seeds and run Random. Every other fight is
the combat player's; a fight that directly follows another is routed by its own kind. In such a mixed arm a root
refused because a search branch hit a Capacity fault or an ``issued_combat_cards`` bound (root ``branch_capacity`` or
``branch_issued_combat_cards``, ``search_teacher_entry.DecisionResult.refusal_detail``) plays the loaded combat
player's move (``player.act``, provenance ``branch_refusal_fallback: "combat_player"``); every other refused root (the
Gym's ``ROOT_REFUSAL_CLASSES``) keeps ``_decision``'s public fallback move, as on Gym v1.2.8. A ``teacher:`` combat
player (teacher-only) plays the public fallback for both. A branch refusal never censors the live fight; a Capacity
fault from the next live step still does (below). Refused: either flag without the other, a search player that is
not ``teacher:`` or ``student:``, no ``--teachers`` (with ``teacher:``), a ``teacher:`` combat player, a ``stage1``
non-combat player and ``--record-replay``. The Gym check reads the search teacher. With a search teacher the summary
provenance adds ``search_player``, ``search_kinds`` (in ``SEARCH_KINDS`` order), ``search_config_sha256``,
``search_teacher_config``, ``search_teachers_sha256`` and ``search_calibrated``; each fight row adds ``player``
(``search`` or ``combat``) and each run row ``search_fights``. Without it the outputs are unchanged except that every
fight row carries the fight's ``kind`` (``hallway``, ``elite``, ``boss``, ``event`` or ``other``).

Caps: ``TURN_CAP`` actions in one public turn and ``FIGHT_CAP`` actions in one fight, ``RUN_CAP``
decisions in one run. A cap censors the run (its floors and the reason are kept). Gym faults,
bridge overflows and heuristic errors are errors, never losses: a failed call leaves no
``summary.json``; rerun the chunk into a fresh directory.

One scoped exception (user Ruling 2, 2026-12-03, rules epoch ``gym-1.2.9``): a ``RunFaultError`` from ``env.step``
whose ``fault_cause()`` is a typed ``capacity`` cause, or whose public ``bound`` is ``issued_combat_cards`` with the
run record's ``fault.committed`` true (recording on; without a record the bound is an error, Gym issue
``spire-mda``), censors the run (``censor.fault_censor``; the scalar commit rule and its v1.2.9 source lines are in
``spire_learn.neural.censor``). The faulting action is accepted: ``decisions`` counts it and ``episode_return`` and
``reward_events`` are unchanged. An open fight is finished ``censored`` with its end resources from the last
published observation; its row and the run row carry ``censor_reason`` (``capacity`` or ``issued_combat_cards``) and
``censor_detail`` (``group``/``required``/``capacity``, or ``counter``/``limit``/``attempted``). The run row adds
``censor_fight``: the censored fight's case id, or null when no fight was open (a step entering combat that failed
to publish). The frozen env is closed and never reset or stepped again; the next job opens a new env. A
``combat_view()`` fault after a delivered step is a read fault and stays an error. The summary aggregates add
``censored_by_reason`` (every censor reason) and ``censored_by_detail`` (``capacity:<group>`` or
``issued_combat_cards``).

Every run row (and the summary's aggregates, summed) also carries ``branch_censor_refusals`` (branch-refused roots by
``capacity:<group>`` or ``issued_combat_cards``, counted apart from ``refusal_classes``; their roots are counted under
their own names in ``roots``, never as ``refused``) and ``fallbacks_by_kind`` (``s1_branch_refusal``: branch-refused
roots the combat player played; ``public_root_refusal``: refused roots, of either kind, that played ``_decision``'s
public fallback). ``act_bosses`` maps each act reached (``"1"``, ``"2"``, ...) to the public act boss
(``RunObservationReader.public_boss``) at the first boundary of that act whose map shows it (never ``boss_hidden``);
an A20 Act 3 second boss is not in it, only in its own fight row's ``encounter``.

Decision ``d`` of run ``i`` searches with research seed ``H(seed, i, d)`` and the run's teacher
Random is seeded ``H(seed, "run", i)``, where ``H(*parts)`` is the first 16 hex digits of
``content_sha256(list(parts))``: results do not depend on chunking or scheduling.

Outputs: ``runs.jsonl`` (one deterministic row per run), ``fights.jsonl`` (the teacher entry's fight
rows plus the run, act, floor, kind and root counts), ``report.json`` (CPU and wall time per run, host) and
``summary.json`` (aggregates and provenance; written last). Stage 1, Stage 2 and train chunks also write
``policy_decisions.jsonl`` with the public state record and cumulative Gym reward before the decision.
Stage 1 also writes ``clone_decisions.jsonl`` for rule-played decisions.

Public win counters (RUN-SEARCH M1 spec §3, ``win_counters``): a fight that exits in ``victory`` on an elite or boss
map node (its ``kind``) is an eligible win. Each run row records ``elites_won``, ``bosses_won`` and ``bonus_fights``
(``{case_id, kind, settled_before}`` per eligible win, ``settled_before`` being ``decisions`` when the fight was
finished; a terminal win's equals the final ``decisions``); every decision row, virtual rows included, records the
``elites_won_before`` and ``bosses_won_before`` settled so far. Escapes and censored fights earn nothing; only public
fight outcomes and map kinds are read.

``--record-replay`` (stage 3; ``stage2-train`` and ``selection-256`` only) plays every run with
``RunEnv(..., record_replay=True)``. Each worker checks that the finished run's record holds exactly its accepted actions
and loads each fight start as a one-entry Gym reachable recipe (``run_recipes.classify_start``): ``supported``,
``unsupported_boundary`` or ``incompatible_replay``; any other error is a fault. A fight capped before it settled is
``censored`` and never loaded. A run censored by a fault (Ruling 2) keeps its record intact: a Capacity fault's
record holds ``decisions`` steps (``fault.committed`` and ``gameplay_recorded`` true); an ``issued_combat_cards``
bound's holds ``decisions - 1`` (``committed`` true, ``gameplay_recorded`` false); only those two flags and the step
count are read, never ``fault.action``. A successful chunk publishes, before ``report.json`` and ``summary.json``,
``records/<run_id>.record`` (the raw record: privileged, holding the seed and action trace; a Gym input only) and
``fight_starts.jsonl``: ``case_id``, ``entry_id``, ``run_id``, ``record_sha256``, ``steps`` (accepted actions before
the fight's first combat decision), ``act``, ``floor``, ``boss``, ``kind`` (``hallway``, ``elite``, ``boss``, ``event``
or ``other``, from the public map node), ``encounter`` (from ``last_exit``; None when censored), ``partition`` and
``start_class``. The summary records ``provenance.record_replay``, ``provenance.records`` (run id -> record SHA-256) and
``aggregates.start_classes`` and ``aggregates.record_bytes``. Records are staged in ``records.partial/``; a chunk that fails
before ``summary.json`` is written removes them, and ``records/`` too if it was already published. Record bytes never
enter a jsonl, the summary, the report, stderr or a fault payload: an unexpected error while a record is held (reading
it, classifying a start) becomes a ``WorkerFault`` naming the run, case, operation and error type, with its message and
traceback withheld (``RecordFault``).
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
import contextlib
import dataclasses
from dataclasses import dataclass
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import random
import re
import shutil
import sys
from typing import Protocol
from time import perf_counter, process_time

_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]

from scripts.neural import distill_label_entry as label
from scripts.neural import search_teacher_entry as entry
from spire_learn.neural.cases import environment_seed_for
from spire_learn.neural.config import model_config_hash_payload
from spire_learn.neural.worker_faults import WorkerFault, fault_from  # noqa: F401
from spire_learn.neural.noncombat_heuristic import HEURISTIC_ID, CardPriority, Choice, NoncombatHeuristic, RoomFlags
from spire_learn.neural import run_recipes
from spire_learn.neural import censor as fault_censors
from spire_learn.neural import epoch_import as ei
from spire_learn.neural import search_view
from spire_learn.neural import win_counters
from spire_learn.neural.scenario_support import content_sha256
from spire_learn.neural.gym_contracts import PINNED_CONTRACT, PINNED_STUDENT_TEMPLATE

# Pinned plan constants.
GYM_REVISION = PINNED_CONTRACT.source_revision  # the pin registry (gym_contracts), the one runtime pin
RUN_PANEL_SIZE = 64
RUN_PANEL_SEED_OFFSET = 2 ** 34
TURN_CAP = 500
FIGHT_CAP = 1024
RUN_CAP = 10_000
CHUNK_RUNS = 8
TRAIN_CHUNK_RUNS = 256
STAGE2_TRAIN_REPLICA = 200
S2_TRAIN_SEED = 2026120201
STAGE2_TRAIN_PANEL = "stage2-train"
# ``--policy-scope`` values (``epoch_import.SCOPES``, kept literal so the parser needs no package import).
POLICY_SCOPES = ("production", "smoke", "qualification")
STAGE2_TRAIN_ROUNDS = 64
STAGE2_TRAIN_ROUND_SIZE = 2 ** 16
# --record-replay (stage 3): the panels whose runs may be recorded as Gym recipe sources (train and RS-256 chunks).
RECORD_REPLAY_PANELS = (STAGE2_TRAIN_PANEL, "selection-256")
# The public map node kind of a fight's room (the resolved room of a "?" node) -> the fight start's ``kind``.
FIGHT_KINDS = {"monster": "hallway", "elite": "elite", "boss": "boss", "question": "event", "event": "event"}
# --search-kinds: the fight kinds a --search-player may be given, in their recorded order.
SEARCH_KINDS = ("hallway", "elite", "boss", "event")
_TEST_DECISION_CAP: int | None = None  # test-only (Ruling T3): a lower decision cap, censored as run_cap; never set by the CLI
# Test-only (Task 4 probe (e), precedent ``_TEST_DECISION_CAP``): RunEnv ``capacities`` for the gated dense-Run censor
# tests; never set by the CLI.
_TEST_RUN_CAPACITIES: dict | None = None

SCHEMA = "spire-learn-full-run-v1"
PARTITION = "selection"
STUDENT_TEMPLATE = _ROOT / PINNED_STUDENT_TEMPLATE
# resolve_student's receipt fields (DISTILL-10X M2), kept out of ``provenance.student``: the digests are recorded as
# ``provenance.checkpoint`` and handed to the actor.
STUDENT_RECEIPT_FIELDS = ("checkpoint_digest", "checkpoint_sha256", "admission")
CHARACTER = "ironclad"
ASCENSION = 20
OUTPUT_ROOT = Path("artifacts/development/neural-combat/full-run")
PRIORITY_PATH = Path("configs/neural/full-run/ironclad-priority-v1.json")
PATH_RULES_PATH = Path("configs/neural/run-decisions/path-rules-v1.json")
ACT_ELITES_PATH = Path("configs/neural/run-decisions/act-elites.json")
# Stage-1 elite probe: fights per elite (non-burning) and the research seed its fights derive from (Ruling S3).
PROBE_FIGHTS = 2
PROBE_RESEARCH_SEED = 2026113010
# The pre-registered priority list for gate R1; any other file is refused unless --smoke.
PRIORITY_SHA256 = "9dd28b208c16e6fb05daced54ca264d287c9437c95d8aad4500e861448f36548"
VICTORY_TERMINALS = ("act3_no_keys", "heart_victory")
CAP_CENSOR_REASONS = fault_censors.CAP_CENSOR_REASONS  # turn, fight and run caps (defined beside the fault censors)
# User Ruling 2 (gym-1.2.9): a committed live step's Capacity or issued_combat_cards bound fault also censors.
CENSOR_REASONS = (*CAP_CENSOR_REASONS, *fault_censors.FAULT_CENSOR_REASONS)
# How a refused combat root was played (controller ruling, 2026-12-04): the loaded combat player's move for a branch
# refusal in a mixed arm, else _decision's public fallback.
S1_BRANCH_FALLBACK, PUBLIC_ROOT_FALLBACK = "s1_branch_refusal", "public_root_refusal"
FALLBACK_KINDS = (S1_BRANCH_FALLBACK, PUBLIC_ROOT_FALLBACK)
CHARACTERS = ("ironclad", "silent", "defect", "watcher")
LEGACY_PANEL = "r1-64"
# r1-64 records keys "skipped" and counts act3_no_keys as a victory; a stage-1 player takes keys (Minor 6).
STAGE1_LEGACY_REFUSAL = ("--noncombat-player stage1 is not on the legacy r1-64 panel (its settings record keys "
                         "skipped and count act3_no_keys as a victory); use --panel selection-256, final-512 or smoke")
# name -> (partition, ordinal base, size). ``r1-64`` is the legacy gate-R1 panel and is unchanged; the others add
# CHAR_BLOCK(character) = index(character) * 2**22 to their base. The legacy ``--smoke`` ordinals
# (2**34 + 64 + i) overlap Ironclad ``selection-256`` indices 64-127; that is harmless because legacy smoke runs are
# never results, and the disjointness test leaves them out for that reason.
PANELS = {
    "r1-64": ("selection", 2 ** 34, 64),
    "selection-256": ("selection", 2 ** 34, 256),
    "final-512": ("final", 2 ** 34, 512),
    "smoke": ("selection", 2 ** 35, 64),
    STAGE2_TRAIN_PANEL: ("train", 0, STAGE2_TRAIN_ROUND_SIZE),
}
CHAR_BLOCK_SIZE = 2 ** 22
HEART_FIELDS = ("ruby", "sapphire", "emerald")
PANEL_SETTINGS = {
    "character": CHARACTER, "ascension": ASCENSION, "profile": "standard", "creation": "experienced",
    "neow": "full", "keys": "skipped", "turn_cap": TURN_CAP, "fight_cap": FIGHT_CAP, "run_cap": RUN_CAP,
    "panel_size": RUN_PANEL_SIZE, "seed_offset": RUN_PANEL_SEED_OFFSET,
    "seed_rule": "environment_seed_for('selection', replica=0, ordinal=seed_offset + index)",
}
_COMPACT_PROBE_ENTRY = {
    "id": "full-run-compact-descriptor", "character": CHARACTER, "ascension": ASCENSION, "encounter": "cultist",
    "hp": 75, "max_hp": 75, "gold": 99, "relics": ["burning_blood"], "relic_counters": {}, "potions": [None, None],
    "deck": [{"card": card, "upgrades": 0, "misc": 0} for card in ["bash"] + ["defend"] * 4 + ["strike"] * 5],
}


class RunFault(RuntimeError):
    """A combat boundary the harness cannot play faithfully (a state error at a live root, an unknown refusal)."""


class RecordFault(RuntimeError):
    """An unexpected error while a run's record was held (reading it, or classifying a fight start from it).

    The original error's text and traceback may carry record content (the seed or the action trace), so they are
    withheld: only the operation, the failing case and the error's type survive. ``_guarded_play_job`` turns it into a
    ``WorkerFault`` with these fields alone.
    """

    def __init__(self, operation: str, error: BaseException, case_id: str | None = None):
        self.operation, self.case_id = operation, case_id
        self.error_type = f"{type(error).__module__}.{type(error).__qualname__}"
        super().__init__(f"{operation} failed with {self.error_type}"
                         + (f" at {case_id}" if case_id else "") + " (message withheld: a run record was held)")


def char_block(character: str) -> int:
    if character not in CHARACTERS:
        raise ValueError(f"unknown character {character!r}")
    return CHARACTERS.index(character) * CHAR_BLOCK_SIZE


def panel_size(panel: str) -> int:
    return PANELS[panel][2]


def panel_partition(panel: str) -> str:
    return PANELS[panel][0]


def run_ordinal(index: int, *, smoke: bool = False, panel: str = LEGACY_PANEL, character: str = CHARACTER,
                round_index: int | None = None) -> int:
    """``smoke`` is the legacy ``--smoke`` (r1-64 only); new panels are named by ``panel``."""
    if panel == STAGE2_TRAIN_PANEL:
        if smoke or type(round_index) is not int or not 0 <= round_index < STAGE2_TRAIN_ROUNDS:
            raise ValueError("stage2-train requires --round in 0..63 and does not support --smoke")
        if type(index) is not int or not 0 <= index < STAGE2_TRAIN_ROUND_SIZE:
            raise ValueError(f"index {index} is outside the {panel} panel")
        return char_block(character) + round_index * STAGE2_TRAIN_ROUND_SIZE + index
    if round_index is not None:
        raise ValueError("--round is only valid on stage2-train")
    if panel == LEGACY_PANEL:
        if character != CHARACTER:
            raise ValueError("the legacy r1-64 panel is Ironclad only")
        return RUN_PANEL_SEED_OFFSET + (RUN_PANEL_SIZE if smoke else 0) + index
    if smoke:
        raise ValueError("the legacy --smoke applies to r1-64 only")
    _, base, size = PANELS[panel]
    if not 0 <= index < size:
        raise ValueError(f"index {index} is outside the {panel} panel")
    return base + char_block(character) + index


def run_seed(index: int, *, smoke: bool = False, panel: str = LEGACY_PANEL, character: str = CHARACTER,
             round_index: int | None = None) -> int:
    replica = STAGE2_TRAIN_REPLICA if panel == STAGE2_TRAIN_PANEL else 0
    return environment_seed_for(panel_partition(panel), replica=replica,
                                ordinal=run_ordinal(index, smoke=smoke, panel=panel, character=character, round_index=round_index))


def stage2_train_seed(character: str, round_index: int, index: int) -> int:
    return run_seed(index, panel=STAGE2_TRAIN_PANEL, character=character, round_index=round_index)


def panel_seeds(panel: str = LEGACY_PANEL, character: str = CHARACTER, *, round_index: int | None = None) -> list[int]:
    return [run_seed(index, panel=panel, character=character, round_index=round_index) for index in range(panel_size(panel))]


def panel_settings(panel: str = LEGACY_PANEL, character: str = CHARACTER, *, round_index: int | None = None) -> dict:
    if panel == LEGACY_PANEL and round_index is None:
        return PANEL_SETTINGS
    offset = run_ordinal(0, panel=panel, character=character, round_index=round_index)
    replica = STAGE2_TRAIN_REPLICA if panel == STAGE2_TRAIN_PANEL else 0
    return {**{k: v for k, v in PANEL_SETTINGS.items() if k not in ("keys", "panel_size", "seed_offset", "seed_rule")},
            "character": character, "panel": panel, "panel_size": panel_size(panel), "seed_offset": offset,
            "seed_rule": f"environment_seed_for('{panel_partition(panel)}', replica={replica}, ordinal=seed_offset + index)"}


def panel_identity(panel: str = LEGACY_PANEL, character: str = CHARACTER, *, round_index: int | None = None) -> str:
    """sha256 of the run panel's seed list, partition and settings (character included)."""
    return content_sha256({"seeds": panel_seeds(panel, character, round_index=round_index), "partition": panel_partition(panel),
                           "settings": panel_settings(panel, character, round_index=round_index)})


def run_id(index: int, *, smoke: bool = False, panel: str = LEGACY_PANEL) -> str:
    if panel != LEGACY_PANEL:
        return f"run-{index:03d}"
    return f"{'smoke' if smoke else 'run'}-{index:02d}"


@dataclass(frozen=True)
class NoncombatSpec:
    """The non-combat player: ``heuristic`` or ``stage1`` (policy directory, arm, keys on or off)."""

    kind: str = "heuristic"
    policy: str | None = None
    arm: str = "full"
    keys: bool = True
    summary_sha256: str | None = None
    sample: bool = False
    # The native-registry scope a stage-2 policy must be admitted with (``--policy-scope``; RUN-SEARCH M1).
    scope: str = "production"

    def describe(self) -> dict | str:
        if self.kind == "heuristic":
            return HEURISTIC_ID
        if self.kind == "stage2":
            return {"kind": "stage2", "policy": self.policy, "sample": self.sample}
        return {"kind": "stage1", "policy": self.policy, "arm": self.arm, "keys": "on" if self.keys else "off"}


def parse_noncombat_player(text: str) -> NoncombatSpec:
    if text == "heuristic":
        return NoncombatSpec()
    kind, sep, rest = text.partition(":")
    if kind == "stage2" and sep:
        directory, *options = rest.split(",")
        if (not Path(directory).is_absolute() or len(options) not in (1, 2)
                or not re.fullmatch(r"sha=[0-9a-f]{64}", options[0])
                or (len(options) == 2 and options[1] != "sample=on")):
            raise argparse.ArgumentTypeError("use stage2:<absolute policy dir>,sha=<summary sha>[,sample=on]")
        return NoncombatSpec("stage2", directory, summary_sha256=options[0][4:], sample=len(options) == 2)
    if kind != "stage1" or not sep:
        raise argparse.ArgumentTypeError(
            "must be heuristic, stage1:<absolute policy dir> or stage2:<absolute policy dir>,sha=<summary sha>")
    directory, *options = rest.split(",")
    if not directory or not Path(directory).is_absolute():
        raise argparse.ArgumentTypeError("stage1:<dir> needs an absolute policy directory")
    values = {"arm": "full", "keys": "on"}
    allowed = {"arm": ("full", "card-only"), "keys": ("on", "off")}
    seen: set[str] = set()
    for option in options:
        name, eq, value = option.partition("=")
        if not eq or name not in allowed or value not in allowed[name]:
            raise argparse.ArgumentTypeError(f"bad stage1 option {option!r}: arm=full|card-only, keys=on|off")
        if name in seen:
            raise argparse.ArgumentTypeError(f"repeated stage1 option {name!r}")
        seen.add(name)
        values[name] = value
    return NoncombatSpec("stage1", directory, values["arm"], values["keys"] == "on")


class NoncombatPlayer(Protocol):
    """``NoncombatHeuristic`` already fits this; Task 9's stage-1 player implements it too."""

    def choose(self, observation, legal, flags) -> Choice: ...


def victory_terminals(panel: str) -> list[str]:
    """The terminals that count as ``victory``: the legacy pair on r1-64, only the Heart elsewhere."""
    return list(VICTORY_TERMINALS) if panel == LEGACY_PANEL else ["heart_victory"]


def noncombat_player(context, heuristic, *, env=None, combat_player=None, ordinal: int = 0,
                     research_seed: int = 0, run_index: int = 0):
    """Build the non-combat player. The stage-1 elite probe plays its fights with ``combat_player``, the run's own (deterministic) combat player.
    """
    spec = context.noncombat
    if spec.kind == "heuristic":
        return heuristic
    if spec.kind == "stage2":
        from spire_learn.neural.run_record import RunObservationReader
        from spire_learn.neural.stage2_player import Stage2Player

        # spec.policy keeps the argument's raw spelling: the verified reader refuses an alias, never normalises it.
        player = Stage2Player(spec.policy, expected_summary_sha256=spec.summary_sha256, sample=spec.sample,
                              research_seed=research_seed, round=context.round_index or 0, run_index=run_index,
                              expected_epoch=context.rules_epoch, scope=spec.scope)
        player.reader = RunObservationReader(env.observation_spec())
        return player
    if combat_player is None:
        raise ValueError("stage1 needs a fast combat player (checkpoint: or student:), not teacher:")
    from spire_learn.neural.elite_probe import EliteProbe
    from spire_learn.neural.stage1_player import Stage1Player

    reader, scorer, rules, act_elites, burning_types = _stage1_resources(context, env)
    probe = None
    if spec.arm == "full":
        probe = EliteProbe(lambda: combat_player, act_elites, fights_per_elite=PROBE_FIGHTS,
                           research_seed=PROBE_RESEARCH_SEED, burning_types=burning_types)
    return Stage1Player(reader, heuristic, scorer, rules, probe, arm=spec.arm, keys=spec.keys, run_ordinal=ordinal)


def parse_player(text: str) -> tuple[str, str]:
    kind, sep, value = text.partition(":")
    if not sep or not value or kind not in ("teacher", "checkpoint", "student"):
        raise argparse.ArgumentTypeError("must be teacher:<name> or checkpoint:<path> or student:<absolute path>")
    if kind == "student" and not Path(value).is_absolute():
        raise argparse.ArgumentTypeError("student:<path> must be an absolute path (a distill_train output directory)")
    return kind, value


def parse_search_kinds(text: str) -> tuple[str, ...]:
    """``K[,K...]`` with each K in ``SEARCH_KINDS``, distinct and at least one; returned in ``SEARCH_KINDS`` order."""
    kinds = text.split(",") if text else []
    if not kinds or "" in kinds:
        raise argparse.ArgumentTypeError(
            f"list at least one fight kind, comma-separated, from {', '.join(SEARCH_KINDS)}")
    for kind in kinds:
        if kind not in SEARCH_KINDS:
            raise argparse.ArgumentTypeError(f"unknown fight kind {kind!r}; use {', '.join(SEARCH_KINDS)}")
        if kinds.count(kind) > 1:
            raise argparse.ArgumentTypeError(f"repeated fight kind {kind!r}")
    return tuple(kind for kind in SEARCH_KINDS if kind in kinds)


def search_request_error(combat_kind: str, search_player, search_kinds, teachers, noncombat: NoncombatSpec,
                         record_replay: bool) -> str | None:
    """Why a ``--search-player``/``--search-kinds`` request is refused, or None when it is valid (or absent)."""
    if search_player is None:
        return "--search-kinds needs --search-player" if search_kinds is not None else None
    if search_kinds is None:
        return "--search-player needs --search-kinds"
    if search_player[0] not in ("teacher", "student"):
        return "--search-player must be teacher:<name> or student:<absolute directory>"
    if combat_kind == "teacher":
        return "--search-player is for a checkpoint: or student: combat player, not teacher:"
    if search_player[0] == "teacher" and teachers is None:
        return "--search-player needs --teachers"
    if search_player[0] == "student" and teachers is not None:
        return "--search-player student: takes no --teachers (it plays its fights by reflex, never a search)"
    if noncombat.kind == "stage1":
        return "--search-player is not for a stage1 non-combat player (its elite probe plays the combat player)"
    if record_replay:
        return "--search-player is not for --record-replay"
    return None


def student_model(template: Path = STUDENT_TEMPLATE):
    """``(NeuralIdentity, ModelConfig)`` a student must declare: the student-eval template's own."""
    import tomllib

    from scripts.neural import student_eval_entry as student_eval
    from spire_learn.neural.contracts import ModelConfig, NeuralIdentity

    # The template is a CUDA config; this harness plays on CPU and uses no GPU, so its gpu_wait rule is moot.
    declared = student_eval.check_template(template, {"gym_revision": GYM_REVISION, "gpu_wait": {}})
    fields = tomllib.loads(Path(template).read_text())["model"]
    model_config = ModelConfig(fields["embedding_width"], fields["hidden_width"], fields["max_parameters"],
                               fields["value_heads"])
    identity = NeuralIdentity(
        model_id=declared["model_id"], features_id=declared["features_id"], action_id=declared["action_id"],
        objective_id=declared["objective_id"],
        accepted_raw_mode_mappings=dict(declared["accepted_raw_mode_mappings"]),
        config_hashes=dict(declared["config_hashes"]))
    return identity, model_config


def resolve_student(directory: str, template: Path = STUDENT_TEMPLATE, *, purpose: str = "evaluate") -> dict:
    """The finished distillation output's chosen checkpoint record, checked against the template identity
    (``student_eval_entry.load_student``: in a registry epoch the raw text ``directory`` is read once by the verified
    reader, never normalised, and the record's ``checkpoint_sha256`` and ``checkpoint_digest`` are those bytes')."""
    from scripts.neural import student_eval_entry as student_eval

    declared = student_eval.check_template(template, {"gym_revision": GYM_REVISION, "gpu_wait": {}})
    if student_model(template)[1].value_heads != 3:
        raise ValueError("the student template must declare three value heads")
    return student_eval.load_student(directory, declared, purpose=purpose)


def _runs(text: str) -> tuple[int, int]:
    first, sep, count = text.partition(":")
    if not sep or not first.isdigit() or not count.isdigit() or not 1 <= int(count) <= TRAIN_CHUNK_RUNS:
        raise argparse.ArgumentTypeError(f"must be FIRST:COUNT with 1 <= COUNT <= {TRAIN_CHUNK_RUNS}")
    return int(first), int(count)


@dataclass(frozen=True)
class RunJob:
    index: int
    seed: int
    run_id: str
    research_seed: int  # the call's --seed
    ordinal: int | None = None  # the run's panel ordinal (an experiment index, not a game seed); stage-1 probe seeds


@dataclass(frozen=True)
class PlayContext:
    """What every worker needs (plain, picklable values)."""

    player_kind: str
    teacher: object
    checkpoint: str | None
    mapping: str | None
    priority_path: str
    gym_revision: str
    student_template: str | None = None  # student (combat or search): the template whose identity and model config
    # the policy uses
    character: str = CHARACTER
    noncombat: NoncombatSpec = NoncombatSpec()
    panel: str = LEGACY_PANEL
    round_index: int | None = None
    policy_summary_sha256: str | None = None
    record_replay: bool = False  # --record-replay: the RunEnv records and the result carries fight starts
    search_teacher: object = None  # --search-player teacher:: the teacher that plays fights of the kinds below
    search_kinds: tuple[str, ...] = ()  # --search-kinds, in SEARCH_KINDS order
    rules_epoch: str | None = None  # the live contract's epoch (after _check_gym); run policies must be from it
    # The digest string the parent verified for ``checkpoint`` (a registry-epoch checkpoint:, or a student:); the
    # worker's actor refuses any other bytes (``CheckpointPlayer(expected_checkpoint_sha256=)``). None: a historical
    # checkpoint:, loaded by path as before.
    checkpoint_sha256: str | None = None
    search_player: str | None = None  # --search-player as recorded (teacher:<name> or student:<dir>); None without
    search_checkpoint: str | None = None  # --search-player student:: its chosen checkpoint (the raw text's)
    search_checkpoint_sha256: str | None = None  # and the digest string its parent verified


# --- per-process resources ------------------------------------------------------------------

_CACHE: dict = {}


def compact_descriptor() -> dict:
    """The live compact Standard combat descriptor at the pinned preset (from a throwaway standalone env)."""
    if "compact" not in _CACHE:
        from spire_lab.gymnasium import StandardCombatEnv
        from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET

        catalog = {"catalog_schema_id": "spire-gym-standard-combat-catalog-v1", "profile_id": "standard-combat-v1",
                   "entries": [_COMPACT_PROBE_ENTRY]}
        probe = StandardCombatEnv(catalog, partition=PARTITION, observation="compact",
                                  capacity_preset=STANDARD_COMPACT_PRESET)
        try:
            _CACHE["compact"] = probe.observation_spec()
        finally:
            probe.close()
    return _CACHE["compact"]


def _resources(context: PlayContext, env):
    """(bridge, compact View, heuristic, player, turn column), built once per process."""
    key = ("resources", context.player_kind, context.checkpoint, context.checkpoint_sha256, context.mapping,
           context.priority_path, context.gym_revision, context.student_template, context.character,
           context.noncombat)
    if key not in _CACHE:
        from spire_learn.neural.compact_bridge import CompactBridge
        from spire_learn.neural.schema import parse_combat_descriptor
        from spire_learn.neural.search_view import View

        compact = compact_descriptor()
        schema = parse_combat_descriptor(compact, revision=context.gym_revision)
        bridge = CompactBridge(env.combat_observation_spec(), compact, schema)
        heuristic = NoncombatHeuristic(env.observation_spec(), CardPriority.load(context.priority_path))
        player = None
        if context.player_kind in ("student", "checkpoint"):
            player = _checkpoint_actor(context.player_kind, context.checkpoint, context.checkpoint_sha256, context,
                                       schema)
        _CACHE[key] = (bridge, View(compact), heuristic, player, label._turn_column(compact))
    return _CACHE[key]


def _checkpoint_actor(kind: str, checkpoint: str, checkpoint_sha256: str | None, context: PlayContext, schema):
    """A deterministic ``CheckpointPlayer`` over ``checkpoint`` (the text as the parent verified it), refusing any
    bytes but ``checkpoint_sha256``'s: a ``student`` with the template's identity and model config, or the PPO r1
    ``checkpoint`` with the Standard FF identity of the live mapping."""
    from spire_learn.neural.policy_player import CheckpointPlayer, standard_ff_identity

    if kind == "student":
        identity, model_config = student_model(Path(context.student_template))
    else:
        model_config = label.MIXED_MODEL_CONFIG
        identity = standard_ff_identity(model_config, context.mapping)
    return CheckpointPlayer(checkpoint, schema, seed=0, model_config=model_config, expected_identity=identity,
                            deterministic=True, expected_checkpoint_sha256=checkpoint_sha256)


def _search_actor(context: PlayContext):
    """The ``--search-player student:`` actor, built once per process from the parent's verified checkpoint and
    digest (``context.search_checkpoint`` and ``search_checkpoint_sha256``)."""
    key = ("search-actor", context.search_checkpoint, context.search_checkpoint_sha256, context.gym_revision,
           context.student_template)
    if key not in _CACHE:
        from spire_learn.neural.schema import parse_combat_descriptor

        schema = parse_combat_descriptor(compact_descriptor(), revision=context.gym_revision)
        _CACHE[key] = _checkpoint_actor("student", context.search_checkpoint, context.search_checkpoint_sha256,
                                        context, schema)
    return _CACHE[key]


def _stage1_resources(context: PlayContext, env):
    """(reader, scorer, path rules or None, act elites, burning types), built once per process; torch loads here.

    The policy loads first, under the live contract's epoch (``context.rules_epoch``)."""
    spec = context.noncombat
    key = ("stage1", spec.policy, spec.arm, context.panel == "smoke", context.rules_epoch)
    if key not in _CACHE:
        from spire_learn.neural.elite_probe import load_act_elites
        from spire_learn.neural.path_rules import PathRules
        from spire_learn.neural.run_policy import load_run_policy
        from spire_learn.neural.run_record import RunObservationReader

        scorer = load_run_policy(spec.policy, expected_epoch=context.rules_epoch)
        act_elites, burning_types = load_act_elites(_ROOT / ACT_ELITES_PATH)
        rules = (PathRules.load(_ROOT / PATH_RULES_PATH, smoke=context.panel == "smoke")
                 if spec.arm == "full" else None)
        _CACHE[key] = (RunObservationReader(env.observation_spec()), scorer, rules, act_elites, burning_types)
    return _CACHE[key]


class RunSearchRoot:
    """``public_search`` on the live Run, with Ruling J: only documented root refusals stay refusals.

    ``_decision`` treats a ``RunUnsupportedBoundaryError`` or ``RunStateError`` as a refused root. Here a
    ``RunStateError`` (terminal, not reset, closed, busy, stale, budget) is a caller or state bug and an
    unsupported boundary outside ``ROOT_REFUSAL_CLASSES`` is unknown; both raise ``RunFault`` instead.
    """

    def __init__(self, env):
        self.env = env

    def public_search(self, research_seed, **options):
        from spire_learn.neural import search_view

        unsupported, state_error, _ = search_view._native_errors()
        try:
            return self.env.public_search(research_seed, **options)
        except state_error as error:
            raise RunFault(f"RunStateError at a live combat root: {type(error).__name__}: {str(error)[:120]}") from error
        except unsupported as error:
            refusal = root_refusal(error)
            if refusal not in search_view.ROOT_REFUSAL_CLASSES:
                raise RunFault(f"undocumented root refusal class: {refusal!r}") from error
            raise


def root_refusal(error: BaseException) -> str:
    """The class of a Run root refusal: the error text exactly, the one place it is normalised.

    Gym v1.2.5 through v1.2.9 raise ``RunUnsupportedBoundaryError(u.reason())`` (crates/spire-python/src/run_env.rs:39
    in v1.2.5, :54 from v1.2.6) with ``u.reason()`` a static class string (crates/spire-core/src/combat/belief.rs:61-75
    in v1.2.5, :66-81 from v1.2.6; mapped at crates/spire-env/src/public_search.rs:32 and :34): no prefix, no detail
    and under 80 characters, so the text is the class and ``search_view.refusal_class`` (which keeps the first 80
    characters) returns the same string.
    """
    return str(error)


# --- one run --------------------------------------------------------------------------------

def _context_value(heuristic, observation, field_name):
    return heuristic._scalar(observation, "context", field_name)


def _boss_node(heuristic, observation) -> bool:
    """Whether the Run's current map node is a boss node (read from the public map)."""
    row = heuristic._scalar(observation, "current_node", "row")
    if row is None or row < 0:
        return False
    return heuristic._name("map_kind", heuristic._cell(observation, "map_nodes", row, "kind")) == "boss"


def _fight_kind(heuristic, observation) -> str:
    """The fight start's kind from the public map: the current node's resolved room, else its kind (``FIGHT_KINDS``;
    ``other`` when neither names a fight room). ``last_exit`` holds only visit, encounter, outcome and HP."""
    row = heuristic._scalar(observation, "current_node", "row")
    if row is None or row < 0:
        return "other"
    for field in ("resolved_room", "kind"):
        room = heuristic._name("map_kind", heuristic._cell(observation, "map_nodes", row, field))
        if room in FIGHT_KINDS:
            return FIGHT_KINDS[room]
    return "other"


def fight_resource_fields(view, start, end) -> dict:
    """The teacher entry's resource fields of one fight, and ``end_state``.

    ``end`` is the settled state read at the first boundary after the fight (``entry._resources``); None when
    the next boundary is already another combat, where no boundary shows the settled state: then the end fields
    are None and ``end_state`` is ``"unavailable"``, never read from the next combat.
    """
    if end is not None:
        return {**entry._resource_fields(view, start, end), "end_state": "settled"}
    hp_start, max_hp_start, held = start
    return {"hp_start": int(hp_start), "max_hp_start": int(max_hp_start), "max_hp_end": None,
            "potions_start": sum(held.values()), "potions_end": None, "potion_hp_spent": None,
            "end_state": "unavailable"}


def noncombat_move(heuristic, observation, legal, flags: RoomFlags, rules: Counter, fallbacks: Counter,
                   player=None) -> int:
    """The non-combat player's move (``player``, default the heuristic, which also reads the room key);
    every rule is tallied and every fallback counted."""
    choice = (heuristic if player is None else player).choose(observation, legal, flags)
    _count_noncombat_choice(heuristic, observation, flags, rules, fallbacks, choice)
    return choice.action


def _count_noncombat_choice(heuristic, observation, flags, rules, fallbacks, choice):
    flags.record(heuristic.room_key(observation), choice)
    rules[choice.rule] += 1
    if choice.fallback:
        fallbacks[choice.rule] += 1


def play_run(env, job: RunJob, context: PlayContext) -> dict:
    """Play one whole run; returns ``{"run", "fights", "timing"}``. Faults raise."""
    from spire_learn.neural.schema import parse_lifecycle
    from spire_learn.neural.views import STANDARD_COMBAT_V1

    wall_start, cpu_start = perf_counter(), process_time()
    bridge, view, heuristic, player, turn_column = _resources(context, env)
    noncombat = noncombat_player(context, heuristic, env=env, combat_player=player,
                                 ordinal=job.index if job.ordinal is None else job.ordinal,
                                 research_seed=job.research_seed, run_index=job.index)
    stage1 = noncombat if context.noncombat.kind == "stage1" else None
    stage2 = noncombat if context.noncombat.kind == "stage2" else None
    searched_run = context.search_player is not None
    # --search-player student:: player 2 plays the searched kinds' fights by reflex.
    search_actor = _search_actor(context) if context.search_checkpoint is not None else None
    from spire_learn.neural.run_record import BOSS_HIDDEN, RunObservationReader

    run_reader = RunObservationReader(env.observation_spec())
    heuristic_reader = None
    if context.panel == STAGE2_TRAIN_PANEL and context.noncombat.kind == "heuristic":
        heuristic_reader = run_reader
    policy_rows, clone_rows = [], []
    episode_return = 0.0
    reward_events = Counter()
    search = RunSearchRoot(env)
    rng = random.Random(label.derive_seed(job.research_seed, "run", job.index))
    flags = RoomFlags()
    observation, info = env.reset(seed=job.seed)
    creation = info.get("creation") or {}
    if creation.get("neow") != "full" or any(len(act) != 3 for act in creation.get("seen_bosses", ())):
        raise RunFault(f"run {job.run_id} did not start with experienced creation and a full Neow")

    roots, refusals, rules, fallbacks = Counter(), Counter(), Counter(), Counter()
    branch_censors = Counter()
    fallbacks_by_kind = Counter(dict.fromkeys(FALLBACK_KINDS, 0))
    act_bosses: dict[str, str] = {}
    fights, boss_entries, starts = [], [], []
    # Public win counters (RUN-SEARCH M1 spec §3): each eligible won fight, with the decisions count when it was
    # finished (the first decision row that can see the win).
    bonus_fights = []
    potions_used = potions_discarded = branch_refusals = 0
    decisions = combat_decisions = 0
    floor_max = act_max = 0
    fight = None
    censor = None
    fault = None  # Ruling 2: the step's FaultCensor, when a committed step's fault censored the run
    fault_record = None  # the record read (bytes, document) that showed a recorded censor's commit flags
    censor_fight = None
    terminal_reason = None

    def start_fight(lifecycle, compact):
        nonlocal fight
        act, floor = _context_value(heuristic, observation, "act"), _context_value(heuristic, observation, "floor")
        hp, max_hp = view.player_hp_now(compact), view.player_max_hp(compact)
        boss = _boss_node(heuristic, observation)
        if boss:
            boss_entries.append({"act": act, "floor": floor, "hp": hp, "max_hp": max_hp})
        fight = {"visit": lifecycle.active_visit, "act": act, "floor": floor, "boss": boss, "steps": 0,
                 "turn": None, "turn_actions": 0, "start": entry._resources(view, compact),
                 "roots": Counter(), "cpu": process_time(), "wall": perf_counter(),
                 # Accepted actions before the fight's first combat decision: the recipe prefix length.
                 "start_steps": decisions, "kind": _fight_kind(heuristic, observation)}

    def finish_fight(lifecycle, end_view, censor_reason=None, censor_detail=None):
        """Close the fight; ``end_view`` None when no boundary shows its settled state (a combat follows directly).

        ``censor_detail`` (a fault censor's allow-listed detail) is added to the row only for a fault censor."""
        nonlocal fight
        last_exit = lifecycle.last_exit
        if censor_reason is None:
            if not isinstance(last_exit, Mapping) or last_exit.get("visit") != fight["visit"]:
                raise RunFault(f"fight {fight['visit']} of {job.run_id} ended without its settled exit")
            outcome, hp = last_exit["outcome"], last_exit.get("hp_after_cleanup")
        else:
            outcome, hp = "censored", None
        end = None if end_view is None else entry._resources(view, bridge.arrays(end_view))
        case_id = f"{job.run_id}/fight-{len(fights):03d}"
        starts.append({"case_id": case_id, "run_id": job.run_id, "steps": fight["start_steps"], "act": fight["act"],
                       "floor": fight["floor"], "boss": fight["boss"], "kind": fight["kind"],
                       "encounter": None if censor_reason else last_exit.get("encounter"),
                       "censored": censor_reason is not None})
        fights.append({
            "case_id": case_id, "run": job.index, "run_id": job.run_id,
            "act": fight["act"], "floor": fight["floor"], "boss": fight["boss"], "kind": fight["kind"],
            **({"player": "search" if fight["kind"] in context.search_kinds else "combat"} if searched_run else {}),
            "encounter": None if censor_reason else last_exit.get("encounter"),
            "outcome": outcome, "censor_reason": censor_reason,
            **({"censor_detail": censor_detail} if censor_detail is not None else {}), "steps": fight["steps"],
            "hp_after_cleanup": None if hp is None else int(hp),
            **fight_resource_fields(view, fight["start"], end),
            "roots": dict(fight["roots"]),
            "cpu_seconds": process_time() - fight["cpu"], "wall_seconds": perf_counter() - fight["wall"],
        })
        if censor_reason is None and outcome == "victory" and fight["kind"] in win_counters.BONUS_KINDS:
            bonus_fights.append({"case_id": case_id, "kind": fight["kind"], "settled_before": decisions})
        fight = None

    def won_before() -> dict:
        """The elite and boss wins settled before the decision about to be made (every one finished so far)."""
        won = Counter(item["kind"] for item in bonus_fights)
        return {"elites_won_before": won["elite"], "bosses_won_before": won["boss"]}

    while True:
        act = _context_value(heuristic, observation, "act") or 0
        floor = _context_value(heuristic, observation, "floor") or 0
        act_max, floor_max = max(act_max, act), max(floor_max, floor)
        if act and str(act) not in act_bosses:
            boss_id = run_reader.public_boss(observation)
            if boss_id != BOSS_HIDDEN:
                act_bosses[str(act)] = boss_id
        combat = env.combat_view()
        lifecycle = parse_lifecycle(combat["info"], view=STANDARD_COMBAT_V1)
        legal = [index for index, flag in enumerate(observation["action_mask"]) if flag]
        if not legal:
            raise RunFault(f"{job.run_id} has a live boundary without a legal action at decision {decisions}")
        if decisions == (RUN_CAP if _TEST_DECISION_CAP is None else _TEST_DECISION_CAP):
            censor = "run_cap"
            if fight is not None:
                finish_fight(lifecycle, combat["obs"], "run_cap")
            break
        if lifecycle.active:
            compact, frame = bridge(combat["obs"]) if player is not None else (bridge.arrays(combat["obs"]), None)
            if view.legal(compact) != legal:
                raise RunFault(f"{job.run_id}: the bridged combat legal set differs from the Run's legal indices")
            if fight is not None and fight["visit"] != lifecycle.active_visit:
                # A combat that follows another with no boundary between: the next combat's first view is not
                # the previous fight's settled state, so its end resources are recorded as unavailable.
                finish_fight(lifecycle, None)
            if fight is None:
                start_fight(lifecycle, compact)
            turn = entry._public_turn(compact, turn_column)
            if fight["turn"] is not None:
                fight["turn_actions"] = fight["turn_actions"] + 1 if turn == fight["turn"] else 0
            fight["turn"] = turn
            if fight["turn_actions"] == TURN_CAP or fight["steps"] == FIGHT_CAP:
                censor = "turn_cap" if fight["turn_actions"] == TURN_CAP else "fight_cap"
                finish_fight(lifecycle, combat["obs"], censor)
                break
            searched = fight["kind"] in context.search_kinds
            if searched and search_actor is not None:
                action, root = search_actor.act(frame, legal), "policy"
            elif player is not None and not searched:
                action, root = player.act(frame, legal), "policy"
            else:
                seed = label.derive_seed(job.research_seed, job.index, decisions)
                teacher = context.search_teacher if searched else context.teacher
                result = entry._decision(search, compact, legal, view, teacher, rng, seed)
                root, action = result.root, result.choice
                branch_refusals += result.refusals
                if root in search_view.BRANCH_REFUSAL_ROOTS:
                    # A branch Capacity or issued_combat_cards fault refused the root; the live fight goes on.
                    branch_censors[result.refusal_detail.key] += 1
                    if player is not None:
                        action = player.act(frame, legal)
                        fallbacks_by_kind[S1_BRANCH_FALLBACK] += 1
                    else:
                        fallbacks_by_kind[PUBLIC_ROOT_FALLBACK] += 1
                elif root not in ("searched", "single_legal"):
                    refusals[root] += 1
                    root = "refused"
                    fallbacks_by_kind[PUBLIC_ROOT_FALLBACK] += 1
            if action not in legal:
                raise RunFault(f"{job.run_id}: the combat player chose illegal action {action}")
            roots[root] += 1
            fight["roots"][root] += 1
            fight["steps"] += 1
            verb = int(compact["actions"][action][view.verb])
            potions_used += verb == view.use_potion
            potions_discarded += verb == view.discard
            combat_decisions += 1
        else:
            if fight is not None:
                finish_fight(lifecycle, combat["obs"])
            row = None
            if heuristic_reader is None:
                action = noncombat_move(heuristic, observation, legal, flags, rules, fallbacks, noncombat)
                if stage1 is not None or stage2 is not None:
                    row = noncombat.last
            else:
                choice = heuristic.choose(observation, legal, flags)
                _count_noncombat_choice(heuristic, observation, flags, rules, fallbacks, choice)
                action = choice.action
                pairs = heuristic_reader.options(observation, legal)
                actions = [index for index, _ in pairs]
                if action in actions:
                    row = {"type": heuristic_reader.decision_type(observation, legal),
                           "options": [option.to_json() for _, option in pairs],
                           "scores": None, "chosen": actions.index(action), "rule": choice.rule,
                           "record": heuristic_reader.record(observation).to_json()}
            metadata = {"run": job.run_id, "decision": decisions, "return_before": episode_return,
                        "partition": panel_partition(context.panel), "round": context.round_index,
                        "policy_summary_sha256": context.policy_summary_sha256, "logp": None, "sampled": False,
                        **won_before()}
            if stage2 is not None and stage2.last_virtual is not None:
                policy_rows.append({**metadata, **stage2.last_virtual})
                rules[stage2.last_virtual['rule']] += 1
            if row is not None:
                policy_rows.append({**metadata, **row})
            if stage1 is not None and (clone := getattr(stage1, "last_clone", None)) is not None:
                clone_rows.append({**metadata, **clone})
        try:
            observation, reward, terminated, truncated, info = env.step(action)
        except Exception as error:
            fault, fault_record = _step_fault_censor(env, error, job, context)
            if fault is None:
                raise
            # The faulting action committed (positive evidence): it is accepted, and no reward was delivered.
            decisions += 1
            censor = fault.reason
            if fight is not None:
                censor_fight = f"{job.run_id}/fight-{len(fights):03d}"
                finish_fight(lifecycle, combat["obs"], fault.reason, fault.detail_dict())
            break
        episode_return += float(reward)
        events = info.get("reward_events")
        if events is None:
            raise RunFault(f"{job.run_id}: missing reward_events at decision {decisions}")
        for event in events:
            try:
                reward_events[event["kind"]] += float(event["amount"])
            except KeyError as error:
                raise RunFault(
                    f"{job.run_id}: reward_events item missing kind or amount at decision {decisions}"
                ) from error
        decisions += 1
        if truncated:
            raise RunFault(f"{job.run_id}: a Standard Run step reported truncation")
        if terminated:
            terminal_reason = info.get("terminal_reason")
            act_max = max(act_max, _context_value(heuristic, observation, "act") or 0)
            floor_max = max(floor_max, _context_value(heuristic, observation, "floor") or 0)
            if fight is not None:
                combat = env.combat_view()
                finish_fight(parse_lifecycle(combat["info"], view=STANDARD_COMBAT_V1), combat["obs"])
            break
    event_total = sum(reward_events.values())
    if not abs(event_total - episode_return) <= 1e-9:
        raise RunFault(f"{job.run_id}: reward_events total {event_total} differs from episode_return {episode_return}")
    if terminal_reason is not None and terminal_reason not in ("death", "empty_deck", *VICTORY_TERMINALS):
        raise RunFault(f"{job.run_id} ended with an unknown terminal reason {terminal_reason!r}")
    died = terminal_reason == "death"
    keys = [bool(_context_value(heuristic, observation, name)) for name in HEART_FIELDS]
    heart_victory = terminal_reason == "heart_victory" or heuristic._name(
        "terminal", _context_value(heuristic, observation, "terminal_kind")) == "heart_victory"
    act3_cleared = terminal_reason == "act3_no_keys" or act_max >= 4
    victory = terminal_reason in VICTORY_TERMINALS if context.panel == LEGACY_PANEL else heart_victory
    run = {
        "index": job.index, "run_id": job.run_id, "seed": job.seed,
        "floors_reached": floor_max, "act_reached": act_max,
        "terminal_reason": terminal_reason, "victory": victory,
        "heart_victory": heart_victory, "act3_cleared": act3_cleared, "keys": keys,
        "death": {"act": _context_value(heuristic, observation, "act"),
                  "floor": _context_value(heuristic, observation, "floor")} if died else None,
        "censored": censor is not None, "censor_reason": censor,
        **({"censor_detail": fault.detail_dict(), "censor_fight": censor_fight} if fault is not None else {}),
        "censor_at": {"act": _context_value(heuristic, observation, "act"),
                      "floor": _context_value(heuristic, observation, "floor")} if censor else None,
        "boss_entries": boss_entries, "potions_used": potions_used, "potions_discarded": potions_discarded,
        "decisions": decisions, "combat_decisions": combat_decisions, "noncombat_decisions": decisions - combat_decisions,
        "fights": len(fights), "fight_outcomes": dict(Counter(row["outcome"] for row in fights)),
        "roots": dict(roots), "refused_roots": roots["refused"], "refusal_classes": dict(refusals),
        "branch_refusals": branch_refusals, "fallbacks": dict(fallbacks), "fallback_total": sum(fallbacks.values()),
        "heuristic_rules": dict(rules), "episode_return": episode_return, "reward_events": dict(reward_events),
        "branch_censor_refusals": dict(sorted(branch_censors.items())), "fallbacks_by_kind": dict(fallbacks_by_kind),
        "act_bosses": act_bosses,
        "elites_won": sum(item["kind"] == "elite" for item in bonus_fights),
        "bosses_won": sum(item["kind"] == "boss" for item in bonus_fights), "bonus_fights": bonus_fights,
    }
    timing = {"index": job.index, "run_id": job.run_id, "cpu_seconds": process_time() - cpu_start,
              "wall_seconds": perf_counter() - wall_start, "decisions": decisions}
    result = {"run": run, "fights": fights, "timing": timing}
    if searched_run:
        run["search_fights"] = sum(row["player"] == "search" for row in fights)
    if stage1 is not None:
        run["stage1"] = {**stage1.summary(), "rule_counts": dict(rules)}
        run["stage1"]["policy_summary_sha256"] = context.policy_summary_sha256
        run["clone_unrouted"] = getattr(stage1, "clone_unrouted", 0)
        run["clone_divergent"] = dict(getattr(stage1, "clone_divergent", {}))
        result["clone_decisions"] = clone_rows
    if stage2 is not None:
        run["mechanical"] = sum(count for rule, count in rules.items() if rule.startswith("mechanical:"))
        run["rule_played"] = sum(count for rule, count in rules.items()
                                 if not rule.startswith(("policy:", "mechanical:")))
    if stage1 is not None or stage2 is not None or heuristic_reader is not None:
        result["policy_decisions"] = policy_rows
    if context.record_replay:
        result["fight_starts"] = starts
    if fault_record is not None:
        result["fault_record"] = fault_record  # privileged; _play_job pops it before anything is published
    return result


def _open_run_env(context: PlayContext):
    from spire_lab.gymnasium import RunEnv

    capacities = {} if _TEST_RUN_CAPACITIES is None else {"capacities": dict(_TEST_RUN_CAPACITIES)}
    return RunEnv(context.character, ASCENSION, profile="standard", partition=panel_partition(context.panel),
                  record_replay=context.record_replay, **capacities)


def _read_record(env, job: RunJob) -> tuple[bytes, dict]:
    """The run's record bytes and parsed document; errors name the run only, never record content."""
    try:
        record = env.record()
    except Exception as error:
        raise RecordFault("record", error) from None
    if not isinstance(record, bytes) or not record:
        raise RunFault(f"{job.run_id}: recording was on but the Gym returned no run record")
    try:
        document = json.loads(record)
        if not isinstance(document, dict) or not isinstance(document["steps"], list):
            raise TypeError
    except (ValueError, KeyError, TypeError):
        raise RunFault(f"{job.run_id}: the run record is not a JSON record with steps") from None
    return record, document


def _fault_flags(document: dict) -> tuple[bool | None, bool | None]:
    """The record's ``fault.committed`` and ``fault.gameplay_recorded`` (exact bools, else None); never ``action``."""
    fault = document.get("fault")
    if not isinstance(fault, dict):
        return None, None
    committed, recorded = fault.get("committed"), fault.get("gameplay_recorded")
    return (committed if type(committed) is bool else None, recorded if type(recorded) is bool else None)


def _step_fault_censor(env, error: Exception, job: RunJob, context: PlayContext):
    """Ruling 2: ``(censor, record read)`` for the exception ``env.step`` just raised; ``(None, None)`` lets the error
    stand.

    The retained cause (``fault_cause()``) is read first. Only a supported shape (a Gym ``RunFaultError`` whose cause
    or bound ``censor.fault_censor`` would censor given commit evidence) is a candidate; anything else returns before
    the record is touched, so a record export or parse error never replaces an unrelated fault. For a candidate with
    recording on, the record is read once: its ``fault.committed`` and ``gameplay_recorded`` are the commit evidence,
    and the same read is returned for ``_record_of`` to validate. Unrecorded, an ``issued_combat_cards`` bound fails
    closed; the scalar Capacity rule is ``censor.fault_censor``'s (T1-P1).
    """
    if not fault_censors.is_native_run_fault(error):
        return None, None
    cause = fault_censors.read_fault_cause(env)
    step = fault_censors.STEP_PHASE
    if fault_censors.fault_censor(error, cause, phase=step, committed=True) is None:
        return None, None
    if not context.record_replay:
        return fault_censors.fault_censor(error, cause, phase=step), None
    read = _read_record(env, job)
    committed, recorded = _fault_flags(read[1])
    found = fault_censors.fault_censor(error, cause, phase=step, committed=committed, gameplay_recorded=recorded)
    return found, (read if found is not None else None)


def _record_of(env, job: RunJob, decisions: int, fault_reason: str | None = None,
               read: tuple[bytes, dict] | None = None) -> bytes:
    """The finished run's record (privileged bytes): present, and holding exactly the run's accepted actions.

    A run censored by a fault (``fault_reason`` in ``FAULT_CENSOR_REASONS``) reads the record's ``fault.committed``
    and ``fault.gameplay_recorded`` too: a Capacity fault needs both true and ``decisions`` steps; an
    ``issued_combat_cards`` bound needs ``committed`` true, ``gameplay_recorded`` false and ``decisions - 1`` steps.
    Anything else raises ``RunFault``. Healthy and capped runs keep ``len(steps) == decisions`` and never read the
    flags. ``read`` is the record the censor already read (``_step_fault_censor``), validated here without a second
    export. Error messages name the run and counts only, never record content.
    """
    record, document = _read_record(env, job) if read is None else read
    recorded = len(document["steps"])
    if fault_reason is None or fault_reason in CAP_CENSOR_REASONS:
        if recorded != decisions:
            raise RunFault(f"{job.run_id}: the run record holds {recorded} steps, the run accepted {decisions}")
        return record
    committed, gameplay = _fault_flags(document)
    expected = {fault_censors.CAPACITY: (True, True, decisions),
                fault_censors.ISSUED_CARDS: (True, False, decisions - 1)}.get(fault_reason)
    if expected is None or (committed, gameplay, recorded) != expected:
        raise RunFault(f"{job.run_id}: the {fault_reason} censor's record shows committed={committed}, "
                       f"gameplay_recorded={gameplay} and {recorded} steps for {decisions} accepted actions")
    return record


def classify_fight_starts(starts: list[dict], record: bytes, partition: str) -> list[dict]:
    """The published ``fight_starts.jsonl`` rows of one run: each uncensored start is loaded as a one-entry Gym recipe
    and classified (``run_recipes.classify_start``; any other error raises); a capped fight's start is ``censored``."""
    digest = run_recipes.record_sha256(record)
    rows = []
    for start in starts:
        entry_id = run_recipes.recipe_entry_id(start["case_id"])
        if start["censored"]:
            start_class = run_recipes.CENSORED
        else:
            try:
                start_class = run_recipes.classify_start(record, start["steps"], entry_id, partition=partition)
            except Exception as error:
                # classify_start propagates unexpected errors as they are; this boundary withholds their text.
                raise RecordFault("classify_start", error, start["case_id"]) from None
        if start_class not in run_recipes.START_CLASSES:
            raise RunFault(f"{start['case_id']}: unknown start class")
        rows.append({"case_id": start["case_id"], "entry_id": entry_id, "run_id": start["run_id"],
                     "record_sha256": digest, "steps": start["steps"], "act": start["act"], "floor": start["floor"],
                     "boss": start["boss"], "kind": start["kind"], "encounter": start["encounter"],
                     "partition": partition, "start_class": start_class})
    return rows


def _play_job(item):
    job, context = item
    env = _open_run_env(context)
    try:
        result = play_run(env, job, context)
        read = result.pop("fault_record", None)
        run = result["run"]
        fault_reason = run["censor_reason"] if run["censor_reason"] in fault_censors.FAULT_CENSOR_REASONS else None
        if read is not None and fault_reason is None:
            raise RunFault(f"{job.run_id}: a fault-censor record read without a fault censor")
        record = _record_of(env, job, run["decisions"], fault_reason, read) if context.record_replay else None
    finally:
        # The only call after a censoring fault: the frozen session is closed, never reset or stepped again.
        env.close()
    if record is not None:
        cpu, wall = process_time(), perf_counter()
        result["fight_starts"] = classify_fight_starts(result["fight_starts"], record, panel_partition(context.panel))
        result["timing"].update(classify_cpu_seconds=process_time() - cpu, classify_wall_seconds=perf_counter() - wall)
        result["record"] = record
    return result


def _guarded_play_job(item):
    """Run the job; re-raise any exception as a picklable WorkerFault naming the case."""
    try:
        return _play_job(item)
    except RecordFault as error:
        job = item[0]
        case = {"index": job.index, "run_id": job.run_id, "operation": error.operation,
                **({"case_id": error.case_id} if error.case_id else {})}
        raise WorkerFault("run", case, error.error_type, str(error),
                          "withheld: the failing operation held the run record") from None
    except Exception as error:
        job = item[0]
        raise fault_from(error, "run", {"index": job.index, "run_id": job.run_id}) from None


def _results(items, parallel):
    # pool.map surfaces the first failing case in submission order.
    if parallel == 1:
        yield from map(_guarded_play_job, items)
        return
    pool = ProcessPoolExecutor(max_workers=parallel, mp_context=multiprocessing.get_context("spawn"))
    try:
        yield from pool.map(_guarded_play_job, items)
    finally:
        pool.shutdown(cancel_futures=True)


# --- chunk ----------------------------------------------------------------------------------

def _check_gym(teacher):
    """The live Gym build, revision, contract and compact view (the labeller's checks, recipe-free)."""
    from spire_lab import _native
    from spire_learn.neural.gym_contracts import STANDARD_COMPACT_PRESET, accepts_recorded_revision, contract_for_revision
    from spire_learn.neural.search_one_move import require_tiered_playouts

    gym_build = dict(_native.build_info())
    live_revision = gym_build.get("revision")
    if not accepts_recorded_revision(live_revision, GYM_REVISION):
        raise ValueError(f"the full-run harness requires Gym revision {GYM_REVISION} or one in its rules epoch")
    live = contract_for_revision(live_revision)
    if STANDARD_COMPACT_PRESET not in live.standard_compact_fingerprints:
        raise ValueError("the full-run harness requires a Gym with compact Standard views")
    if teacher is not None:
        _, playout_policy = entry._value_options(teacher)
        if entry._native_backend(teacher) and playout_policy != "uniform-v1":
            require_tiered_playouts(live)
    compact = compact_descriptor()
    if compact["fingerprint"] != live.standard_compact_fingerprints[STANDARD_COMPACT_PRESET]:
        raise ValueError("the live compact combat descriptor is not the contract's preset view")
    mapping = live.raw_mode_mappings_for_view(compact["fingerprint"])["standard-standalone"]
    return gym_build, live_revision, live, mapping


def _aggregate(runs: list[dict]) -> dict:
    floors = sorted(run["floors_reached"] for run in runs)
    count = len(runs)
    middle = count // 2
    total = Counter()
    for run in runs:
        total.update({"decisions": run["decisions"], "combat_decisions": run["combat_decisions"],
                      "fights": run["fights"], "refused_roots": run["refused_roots"],
                      "branch_refusals": run["branch_refusals"], "fallbacks": run["fallback_total"],
                      "potions_used": run["potions_used"]})
    aggregates = {
        "runs": count, "victories": sum(run["victory"] for run in runs),
        "deaths": sum(run["terminal_reason"] == "death" for run in runs),
        "censored": dict(Counter(run["censor_reason"] for run in runs if run["censored"])),
        **fault_censors.tallies(run for run in runs if run["censored"]),
        "terminal_reasons": dict(Counter(str(run["terminal_reason"]) for run in runs)),
        "floors_mean": sum(floors) / count if count else None,
        "floors_median": (None if not count else floors[middle] if count % 2 else (floors[middle - 1] + floors[middle]) / 2),
        "floors_min": floors[0] if floors else None, "floors_max": floors[-1] if floors else None,
        "death_acts": dict(Counter(str(run["death"]["act"]) for run in runs if run["death"])),
        "totals": dict(total),
        "refusal_classes": dict(sum((Counter(run["refusal_classes"]) for run in runs), Counter())),
        "fallback_rules": dict(sum((Counter(run["fallbacks"]) for run in runs), Counter())),
        "branch_censor_refusals": dict(sorted(sum((Counter(run.get("branch_censor_refusals", {})) for run in runs),
                                                  Counter()).items())),
        "fallbacks_by_kind": {kind: sum(run.get("fallbacks_by_kind", {}).get(kind, 0) for run in runs)
                              for kind in FALLBACK_KINDS},
    }
    stage1 = [run["stage1"] for run in runs if "stage1" in run]
    if stage1:
        aggregates["stage1"] = {
            **{name: sum(row[name] for row in stage1) for name in
               ("key_decisions", "key_disagreements", "keys_off_forced", "keys_off_only_option",
                "card_reward_first", "probe_calls", "probe_cpu_seconds")},
            **{name: dict(sum((Counter(row[name]) for row in stage1), Counter()))
               for name in ("delegated", "key_overrides")}}
        aggregates["clone_unrouted"] = sum(run.get("clone_unrouted", 0) for run in runs)
        aggregates["clone_divergent"] = dict(sum((Counter(run.get("clone_divergent", {})) for run in runs), Counter()))
    if any("rule_played" in run for run in runs):
        aggregates["heuristic_rules"] = dict(sum((Counter(run["heuristic_rules"]) for run in runs), Counter()))
    return aggregates


def _stage1_provenance(spec: NoncombatSpec, panel: str, *, expected_epoch: str) -> dict:
    """The stage-1 inputs a result depends on: the policy summary, the path rules, the act elites, the probe.

    The policy summary is read once: its rules epoch must be ``expected_epoch`` (the live contract's) and its bytes
    are the recorded SHA. In a registry epoch it is read by the verified reader (the raw path spelling; the pinned
    import or an admitted production entry) before anything else opens the policy, and its summary bytes are used."""
    from spire_learn.neural.elite_probe import PROBE_PARTITION
    from spire_learn.neural.epoch_import import REGISTRY_EPOCHS, read_verified_run_policy
    from spire_learn.neural.run_policy import require_run_policy_epoch

    if expected_epoch in REGISTRY_EPOCHS:
        data = read_verified_run_policy(spec.policy, expected_epoch=expected_epoch, purpose="evaluate",
                                        scope=spec.scope).summary
    else:
        data = (Path(spec.policy) / "summary.json").read_bytes()
    require_run_policy_epoch(json.loads(data), expected_epoch, what=f"stage1 policy {spec.policy}")
    full_arm = spec.arm == "full"
    return {
        "policy_summary_sha256": hashlib.sha256(data).hexdigest(),
        "path_rules_sha256": label._file_sha256(_ROOT / PATH_RULES_PATH) if full_arm else None,
        "path_rules_smoke": panel == "smoke" if full_arm else None,
        "act_elites_sha256": label._file_sha256(_ROOT / ACT_ELITES_PATH) if full_arm else None,
        "probe": ({"fights_per_elite": PROBE_FIGHTS, "research_seed": PROBE_RESEARCH_SEED,
                   "partition": PROBE_PARTITION} if full_arm else None),
        "probe_player": "the run's own combat player",
        "bottled_cards": "not published live; probe entries leave bottles unlinked (Ruling S2)",
    }


def _stage2_provenance(spec: NoncombatSpec, round_index: int | None, research_seed: int, *,
                       expected_epoch: str, scope: str = "production") -> dict:
    """``round`` is the panel round (0 off stage2-train); ``policy_round`` is the policy's own training round.

    The policy summary's rules epoch must be ``expected_epoch`` (the live contract's), and in a registry epoch the
    policy must be the pinned import or admitted with ``scope`` (``--policy-scope``)."""
    from spire_learn.neural.run_record import MECHANICAL, Stage2Error
    from spire_learn.neural.stage2_player import stage2_summary

    summary = stage2_summary(spec.policy, spec.summary_sha256, expected_epoch=expected_epoch, scope=scope)
    policy_round = (summary.get("provenance") or {}).get("round")
    if type(policy_round) is not int or policy_round < 0:
        raise Stage2Error("stage2 policy summary must record a nonnegative integer provenance.round")
    mechanical = json.dumps(sorted(MECHANICAL), separators=(",", ":")).encode()
    return {"policy_summary_sha256": spec.summary_sha256, "architecture": summary["architecture"],
            "round": round_index or 0, "policy_round": policy_round, "sample": spec.sample,
            "research_seed": research_seed, "mechanical_set_sha256": hashlib.sha256(mechanical).hexdigest()}


def _validate_panel_request(panel, character, round_index, smoke, runs, seed):
    first, count = runs
    limit = TRAIN_CHUNK_RUNS if panel == STAGE2_TRAIN_PANEL else CHUNK_RUNS
    if not 1 <= count <= limit:
        raise ValueError(f"--runs must be FIRST:COUNT with 1 <= COUNT <= {limit}")
    if character != CHARACTER and panel not in ("smoke", STAGE2_TRAIN_PANEL):
        raise ValueError("characters other than ironclad run only on --panel smoke or stage2-train")
    size = panel_size(panel)
    if first < 0 or (not smoke and first + count > size):
        raise ValueError(f"--runs must lie inside the {size}-run panel (indices 0..{size - 1}) unless --smoke")
    run_ordinal(first, smoke=smoke, panel=panel, character=character, round_index=round_index)
    if panel == STAGE2_TRAIN_PANEL and seed != S2_TRAIN_SEED:
        raise ValueError(f"stage2-train requires --seed {S2_TRAIN_SEED}")


def run_chunk(args, output: Path) -> dict:
    wall_start = perf_counter()
    if _TEST_DECISION_CAP is not None and args.parallel > 1:
        raise ValueError("the test-only decision cap needs --parallel 1 (spawned workers would ignore it)")
    if _TEST_RUN_CAPACITIES is not None and args.parallel > 1:
        raise ValueError("the test-only run capacities need --parallel 1 (spawned workers would ignore them)")
    kind, value = args.combat_player
    panel, character, noncombat = args.panel, args.character, args.noncombat_player
    record_replay = bool(getattr(args, "record_replay", False))
    if record_replay and panel not in RECORD_REPLAY_PANELS:
        raise ValueError(f"--record-replay is only for --panel {' or '.join(RECORD_REPLAY_PANELS)}")
    search_player, search_kinds = getattr(args, "search_player", None), getattr(args, "search_kinds", None)
    refusal = search_request_error(kind, search_player, search_kinds, getattr(args, "teachers", None), noncombat,
                                   record_replay)
    if refusal:
        raise ValueError(refusal)
    relaxed = args.smoke or panel == "smoke"  # smoke runs admit another priority list and any character
    if noncombat.kind == "stage1" and kind == "teacher":
        raise ValueError("stage1 needs a fast combat player (checkpoint: or student:), not teacher:")
    if noncombat.kind == "stage1" and panel == LEGACY_PANEL:
        raise ValueError(STAGE1_LEGACY_REFUSAL)
    round_index = getattr(args, "round", None)
    _validate_panel_request(panel, character, round_index, args.smoke, args.runs, getattr(args, "seed", None))
    teacher = teacher_sha = calibrated = None
    checkpoint = student = None
    model_config = label.MIXED_MODEL_CONFIG
    if kind == "teacher":
        if args.teachers is None:
            raise ValueError("teacher:<name> needs --teachers")
        teacher, teacher_sha, calibrated = entry._teacher(args.teachers, value, None, allow_uncalibrated=True)
        entry.refuse_value_blend(teacher, "full runs (teacher:<name>)")
    search_teacher = search_student = None
    search_provenance = {}
    if search_player is not None and search_player[0] == "teacher":
        search_teacher, search_sha, search_calibrated = entry._teacher(args.teachers, search_player[1], None,
                                                                       allow_uncalibrated=True)
        entry.refuse_value_blend(search_teacher, "full runs (--search-player)")
        search_provenance = {
            "search_player": f"teacher:{search_player[1]}", "search_kinds": list(search_kinds),
            "search_config_sha256": search_sha, "search_teacher_config": entry._teacher_config(search_teacher),
            "search_teachers_sha256": label._file_sha256(args.teachers), "search_calibrated": search_calibrated,
            "branch_refusal_fallback": "combat_player"}
    # A teacher combat player and a search player are never both set (search_request_error).
    gym_build, live_revision, live, mapping = _check_gym(teacher if search_teacher is None else search_teacher)
    checkpoint_sha256 = None  # the digest string the worker's actor must read (None: a historical checkpoint:)
    if kind == "checkpoint":
        # The one dispatch point of checkpoint:, on the epoch of the identity its actor loads with
        # (standard_ff_identity of this mapping). A registry epoch reads the raw text once, verified, before any
        # hash or open: an alias is refused, never normalised, and the receipt is the bytes read.
        epoch = ei.mapping_epoch(mapping)
        if epoch in ei.REGISTRY_EPOCHS:
            files = ei.read_verified_checkpoint(value, expected_epoch=epoch, purpose="evaluate")
            checkpoint, checkpoint_sha256 = files.checkpoint_digest, files.checkpoint_sha256
        else:  # historical: today's resolution, hash and actor path
            value = str((_ROOT / value).resolve())
            checkpoint = label.checkpoint_sha256(Path(value))
    if kind == "student":
        # After _check_gym (the plan's order): the student loads in its template's rules epoch (the template is
        # checked against GYM_REVISION), and _check_gym has just required the live Gym to be in that epoch. The
        # receipts are the digests of the bytes load_student verified, never a second read.
        student = resolve_student(value)
        model_config = student_model()[1]
        checkpoint, checkpoint_sha256 = student["checkpoint_digest"], student["checkpoint_sha256"]
    if search_player is not None and search_player[0] == "student":
        search_student = resolve_student(search_player[1])
        search_provenance = {
            "search_player": f"student:{search_player[1]}", "search_kinds": list(search_kinds),
            "search_student": {key: search_student[key] for key in (
                "training_summary_sha256", "checkpoint_sha256", "chosen_step", "chosen_name", "admission")}}
    priority = CardPriority.load(args.priority)
    if not relaxed and priority.sha256 != PRIORITY_SHA256:
        raise ValueError("--priority is not the pre-registered priority list (only --smoke may use another)")

    first, count = args.runs
    jobs = [RunJob(index=index, seed=run_seed(index, smoke=args.smoke, panel=panel, character=character, round_index=round_index),
                   run_id=run_id(index, smoke=args.smoke, panel=panel), research_seed=args.seed,
                   ordinal=run_ordinal(index, smoke=args.smoke, panel=panel, character=character, round_index=round_index))
            for index in range(first, first + count)]
    # Run policies must be from the live contract's rules epoch (refused here, before any worker starts).
    stage1_provenance = (_stage1_provenance(noncombat, panel, expected_epoch=live.rules_epoch)
                         if noncombat.kind == "stage1" else None)
    stage2_provenance = (_stage2_provenance(noncombat, round_index, args.seed, expected_epoch=live.rules_epoch,
                                            scope=noncombat.scope)
                         if noncombat.kind == "stage2" else None)
    policy_provenance = stage1_provenance or stage2_provenance
    context = PlayContext(player_kind=kind, teacher=teacher, checkpoint=(None if checkpoint is None else
                                                                  student["checkpoint"] if student else str(value)),
                          mapping=mapping if kind == "checkpoint" else None,
                          priority_path=str(args.priority), gym_revision=live_revision,
                          student_template=str(STUDENT_TEMPLATE) if student or search_student else None,
                          character=character, noncombat=noncombat, panel=panel,
                          round_index=stage2_provenance["round"] if stage2_provenance else round_index,
                          policy_summary_sha256=policy_provenance["policy_summary_sha256"] if policy_provenance else None,
                          record_replay=record_replay, search_teacher=search_teacher,
                          search_kinds=tuple(search_kinds or ()), rules_epoch=live.rules_epoch,
                          checkpoint_sha256=checkpoint_sha256,
                          search_player=None if search_player is None else search_provenance["search_player"],
                          search_checkpoint=None if search_student is None else search_student["checkpoint"],
                          search_checkpoint_sha256=None if search_student is None else search_student[
                              "checkpoint_sha256"])
    panel_provenance = None
    if not args.smoke:
        settings = panel_settings(panel, character, round_index=round_index)
        panel_provenance = {"identity": panel_identity(panel, character, round_index=round_index), "size": panel_size(panel),
                            "seed_offset": settings["seed_offset"], "settings": settings, "name": panel}
        if panel == STAGE2_TRAIN_PANEL:
            panel_provenance.update(partition="train", round=round_index, replica=STAGE2_TRAIN_REPLICA)
    compact = compact_descriptor()
    provenance = {
        "schema": SCHEMA, "gym_revision": live_revision, "gym_build": gym_build, "rules_epoch": live.rules_epoch,
        "learner": label._learner_state(), "combat_player": f"{kind}:{value}" if kind == "teacher" else kind,
        "teacher": value if kind == "teacher" else None, "config_sha256": teacher_sha,
        "teacher_config": None if teacher is None else entry._teacher_config(teacher),
        "teachers_sha256": None if args.teachers is None or kind != "teacher" else label._file_sha256(args.teachers),
        "calibrated": calibrated, "uncalibrated_allowed": True if kind == "teacher" else None,
        "checkpoint": checkpoint, "checkpoint_model_config": model_config_hash_payload(model_config) if checkpoint else None,
        # The pre-M2 projection: the verified digests are provenance.checkpoint (and the actor's), and the admission
        # is not a play field, so the S3 gates' across-arm comparison is unchanged.
        "student": None if student is None else {
            **{key: value for key, value in student.items() if key not in STUDENT_RECEIPT_FIELDS},
            "template": str(STUDENT_TEMPLATE.relative_to(_ROOT)),
            "template_sha256": label._file_sha256(STUDENT_TEMPLATE)},
        "checkpoint_deterministic": True if checkpoint else None,
        "noncombat_player": noncombat.describe(),
        **search_provenance,
        **({"stage1": stage1_provenance} if stage1_provenance else {}),
        **({"stage2": stage2_provenance} if stage2_provenance else {}),
        "priority": {"id": priority.id, "path": str(args.priority.relative_to(_ROOT)) if args.priority.is_relative_to(_ROOT)
                     else str(args.priority), "sha256": priority.sha256},
        "panel": panel_provenance,
        "smoke": args.smoke, "partition": panel_partition(panel), "runs": [first, count],
        "run_seeds": [job.seed for job in jobs], "seed": args.seed,
        "research_seed_rule": "decision d of run i: H(seed, i, d); teacher Random: H(seed, 'run', i)",
        "seed_hash": "first 16 hex digits of content_sha256",
        "turn_cap": TURN_CAP, "fight_cap": FIGHT_CAP, "run_cap": RUN_CAP,
        "character": character, "ascension": ASCENSION, "creation": "experienced", "neow": "full",
        "capacity_preset": compact["semantics"]["capacity_preset"], "compact_fingerprint": compact["fingerprint"],
        "combat_view_fingerprint": live.standard_combat_fingerprint,
        "victory_terminals": victory_terminals(panel), "gpu_seconds": 0, "parallel": args.parallel,
        "priority_preregistered": priority.sha256 == PRIORITY_SHA256,
        "thread_pin": {**{name: os.environ.get(name) for name in label._THREAD_VARIABLES},
                       "torch_threads": 1 if checkpoint else None},
        "record_replay": record_replay,
    }

    output.mkdir(parents=True)
    runs, timings = [], []
    # Records are written to a staging directory and published as records/ only once every run has succeeded; a
    # failed chunk removes it, so it never leaves a record behind.
    staging, records = output / "records.partial", {}
    published = output / "records"
    start_classes = Counter(dict.fromkeys(run_recipes.START_CLASSES, 0))
    record_sizes = []
    renamed = False
    try:
        with contextlib.ExitStack() as stack:
            run_stream = stack.enter_context((output / "runs.jsonl").open("x", encoding="utf-8"))
            fight_stream = stack.enter_context((output / "fights.jsonl").open("x", encoding="utf-8"))
            policy_stream = (stack.enter_context((output / "policy_decisions.jsonl").open("x", encoding="utf-8"))
                             if noncombat.kind in ("stage1", "stage2") or panel == STAGE2_TRAIN_PANEL else None)
            clone_stream = (stack.enter_context((output / "clone_decisions.jsonl").open("x", encoding="utf-8"))
                            if noncombat.kind == "stage1" else None)
            start_stream = None
            if record_replay:
                start_stream = stack.enter_context((output / "fight_starts.jsonl").open("x", encoding="utf-8"))
                staging.mkdir()
            for result in _results([(job, context) for job in jobs], args.parallel):
                runs.append(result["run"])
                timings.append(result["timing"])
                run_stream.write(json.dumps(result["run"], sort_keys=True, allow_nan=False) + "\n")
                for row in result["fights"]:
                    fight_stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                for row in result.get("policy_decisions", ()) if policy_stream else ():
                    policy_stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                for row in result.get("clone_decisions", ()) if clone_stream else ():
                    clone_stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                if start_stream is not None:
                    _write_record(staging, result, records, record_sizes)
                    for row in result["fight_starts"]:
                        start_classes[row["start_class"]] += 1
                        start_stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        if record_replay:
            os.rename(staging, published)
            renamed = True
        # Publication stays under rollback: until summary.json exists, a failure removes the records this call
        # published, so no chunk without a summary keeps a record.
        provenance["records"] = dict(sorted(records.items())) if record_replay else None
        report = {
            "schema": "spire-learn-full-run-report-v1", "parallel": args.parallel, "host": platform.node(),
            "cpu_count": os.cpu_count(), "run_wall_seconds": perf_counter() - wall_start,
            "run_cpu_seconds": sum(row["cpu_seconds"] for row in timings), "gpu_seconds": 0, "timings": timings}
        aggregates = _aggregate(runs)
        if record_replay:
            report["classify_cpu_seconds"] = sum(row["classify_cpu_seconds"] for row in timings)
            aggregates["start_classes"] = dict(start_classes)
            aggregates["record_bytes"] = {"total": sum(record_sizes), "max": max(record_sizes, default=0),
                                          "records": len(record_sizes)}
        label._write_json_atomic(output / "report.json", report)
        summary = {"schema": SCHEMA, "aggregates": aggregates, "provenance": provenance}
        label._write_json_atomic(output / "summary.json", summary)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if renamed:
            shutil.rmtree(published, ignore_errors=True)
        raise
    return summary


def _write_record(staging: Path, result: dict, records: dict, sizes: list) -> None:
    """Stage one run's record as ``<run_id>.record`` and check that its fight starts name it by SHA-256."""
    run_id, record = result["run"]["run_id"], result.pop("record")
    digest = run_recipes.record_sha256(record)
    if run_id in records or any(row["record_sha256"] != digest or row["run_id"] != run_id
                                for row in result["fight_starts"]):
        raise RunFault(f"{run_id}: the fight starts do not name this run's record")
    with (staging / f"{run_id}.record").open("xb") as handle:
        handle.write(record)
        handle.flush()
        os.fsync(handle.fileno())
    records[run_id] = digest
    sizes.append(len(record))


def build_parser() -> argparse.ArgumentParser:
    """The entry's argument parser (importable on the host: the supervisor's rehearsals parse renderings with it)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--combat-player", type=parse_player, required=True,
                        help="teacher:<name> (from --teachers), checkpoint:<directory> or student:<absolute distill_train output directory>")
    parser.add_argument("--teachers", type=Path, help="teacher configs for teacher:<name> and --search-player")
    parser.add_argument("--search-player", type=parse_player, metavar="teacher:<name>|student:<dir>",
                        help="a teacher from --teachers, or an absolute distill_train output played by reflex, that "
                             "plays the --search-kinds fights of a checkpoint: or student: combat player")
    parser.add_argument("--search-kinds", type=parse_search_kinds, metavar="K[,K...]",
                        help=f"the fight kinds --search-player plays: distinct, from {', '.join(SEARCH_KINDS)}")
    parser.add_argument("--runs", type=_runs, required=True, metavar="FIRST:COUNT",
                        help=f"panel indices to play (up to {TRAIN_CHUNK_RUNS} for stage2-train, {CHUNK_RUNS} otherwise)")
    parser.add_argument("--smoke", action="store_true", help="play the indices on ordinals past the panel")
    parser.add_argument("--character", choices=CHARACTERS, default=CHARACTER,
                        help="ironclad only, except on smoke and stage2-train (Ironclad priority list)")
    parser.add_argument("--panel", choices=tuple(PANELS), default=LEGACY_PANEL,
                        help="r1-64 (legacy, default), selection-256, final-512, smoke or stage2-train")
    parser.add_argument("--round", type=int, help="training round (0..63, required for stage2-train)")
    parser.add_argument("--noncombat-player", type=parse_noncombat_player, default=NoncombatSpec(),
                        help="heuristic (default), stage1:<abs dir>[,arm=..][,keys=..], "
                             "or stage2:<abs dir>,sha=<summary sha>[,sample=on]")
    parser.add_argument("--policy-scope", choices=POLICY_SCOPES, default="production",
                        help="the native-registry scope the stage2: policy must be admitted with (default production; "
                             "smoke and qualification only for their dedicated jobs)")
    parser.add_argument("--seed", type=int, required=True, help="research seed base")
    parser.add_argument("--priority", type=Path, default=PRIORITY_PATH)
    parser.add_argument("--output", type=Path, required=True, help=f"a fresh directory under {OUTPUT_ROOT}/")
    parser.add_argument("--parallel", type=entry._positive, default=1)
    parser.add_argument("--record-replay", action="store_true",
                        help="record every run (records/<run_id>.record, privileged) and classify each fight start as "
                             f"a Gym reachable recipe (fight_starts.jsonl); only on {' and '.join(RECORD_REPLAY_PANELS)}")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    given = _ROOT / args.output
    if given.exists() or given.is_symlink():
        parser.error("--output already exists; each chunk is written to a fresh directory")
    output = given.resolve()
    if not output.is_relative_to((_ROOT / OUTPUT_ROOT).resolve()):
        parser.error(f"--output must resolve under {OUTPUT_ROOT}/")
    expected = os.environ.get("SPIRE_LEARN_RUNNER_OUTPUT")
    if expected and not output.is_relative_to(Path(expected).resolve()):
        parser.error("--output must be inside SPIRE_LEARN_RUNNER_OUTPUT")
    if output.exists():
        parser.error("--output already exists; each chunk is written to a fresh directory")
    if not 0 <= args.seed < 1 << 64:
        parser.error("--seed must be an unsigned 64-bit integer")
    kind, value = args.combat_player
    if kind == "teacher" and args.teachers is None:
        parser.error("teacher:<name> needs --teachers")
    if kind in ("checkpoint", "student") and args.teachers is not None and args.search_player is None:
        parser.error("--teachers is only for teacher:<name> or --search-player")
    refusal = search_request_error(kind, args.search_player, args.search_kinds, args.teachers, args.noncombat_player,
                                   args.record_replay)
    if refusal:
        parser.error(refusal)
    if args.parallel > CHUNK_RUNS:
        parser.error(f"--parallel must be at most {CHUNK_RUNS}")
    if args.smoke and args.panel != LEGACY_PANEL:
        parser.error("--smoke is the legacy r1-64 smoke; use --panel smoke alone")
    if args.record_replay and args.panel not in RECORD_REPLAY_PANELS:
        parser.error(f"--record-replay is only for --panel {' or '.join(RECORD_REPLAY_PANELS)}")
    if args.noncombat_player.kind == "stage1" and kind == "teacher":
        parser.error("stage1 needs a fast combat player (checkpoint: or student:), not teacher:")
    if args.noncombat_player.kind == "stage1" and args.panel == LEGACY_PANEL:
        parser.error(STAGE1_LEGACY_REFUSAL)
    if args.policy_scope != "production" and args.noncombat_player.kind != "stage2":
        parser.error("--policy-scope applies only to a stage2: non-combat player")
    args.noncombat_player = dataclasses.replace(args.noncombat_player, scope=args.policy_scope)
    relaxed = args.smoke or args.panel == "smoke"
    try:
        _validate_panel_request(args.panel, args.character, args.round, args.smoke, args.runs, args.seed)
    except ValueError as error:
        parser.error(str(error))
    args.priority = (_ROOT / args.priority).resolve()
    try:
        priority_sha256 = label._file_sha256(args.priority)
    except OSError as error:
        parser.error(f"--priority cannot be read: {error}")
    if not relaxed and priority_sha256 != PRIORITY_SHA256:
        parser.error(f"--priority sha256 {priority_sha256} is not the pre-registered {PRIORITY_SHA256}; "
                     "only a smoke may play another list")
    if args.teachers is not None:
        args.teachers = (_ROOT / args.teachers).resolve()
    # checkpoint: is forwarded as given: run_chunk dispatches on its actor's rules epoch (a registry epoch refuses an
    # alias; a historical one resolves it as before).
    # Spawned workers inherit these before any numeric library starts its thread pools.
    os.environ.update(dict.fromkeys(label._THREAD_VARIABLES, "1"))
    summary = run_chunk(args, output)
    print(json.dumps({"output": str(output), "aggregates": summary["aggregates"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
