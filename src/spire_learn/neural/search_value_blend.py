"""The ``value-blend`` search teacher: one-move play-outs blended with a frozen student's learned value.

``score(a) = lam * V(a) + (1 - lam) * P(a)``. ``P`` is ``one_move_values`` unchanged, in its own arena. ``V`` steps
``value_samples`` fresh branches per action once, in a second arena opened (after the play-out arena closes) on the
same public root with a domain-separated seed, and scores each successor row:

- a terminal row (victory, death or escape) with the exact ``resource-v2`` terminal value against the decision root;
- a live row with the student's ``realised_v2`` prediction plus the root's resource bonus, clamped to [-1, 1]. This is
  a heuristic: the re-reference is exact only when the move leaves potions and max HP unchanged (an *approximated*
  row is one whose potions or max HP differ from the root's);
- a no-effect preflight refusal with -1, counted in the action's denominator and in ``value_refused``.

Anything else (an unexpected truncation, a non-terminal row with no legal action, any batch fault) raises before any
score is returned. The network sees only the public compact observations ``step_branches(view="full")`` returns;
within one value group, byte-identical observations are scored once and share the value (``ValueFn``).

Importing this module imports neither torch nor numpy.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, fields
from hashlib import sha256
from itertools import batched
import json
import math
import re
from typing import NamedTuple

from . import search_view
from .gym_contracts import STANDARD_COMPACT_PRESET
from .search_one_move import ActionStat, _close_branch, check_value_options, one_move_values, step_branches, \
    terminal_score
from .search_value import REFUSED_VALUE, RootContext, ValueRule, _charge_bonus, terminal_value
from .search_view import View

# The Gym's per-arena hard caps (spire_lab/gymnasium/public_search.py ``_HARD_CAPS``; crates/spire-env/src/
# public_search.rs ``SEARCH_HARD_CAPS``). ``search_teacher_entry`` reads them from here.
GYM_HARD_CAPS = {"max_live_branches": 4096, "max_branches": 1 << 20, "max_steps_per_branch": 100_000,
                 "max_total_steps": 100_000_000}
# The calibrated one-move teacher's action batch at 32 samples; one action's samples must fit one arena beside an
# 8-branch margin.
_CURRENT_ACTION_BATCH = 127
_MAX_ONE_MOVE_SAMPLES = GYM_HARD_CAPS["max_live_branches"] - 8

VALUE_GROUP_ROWS = 256  # live successors per value group, and the value arena's live-branch cap
VALUE_STEP_LIMIT = 2  # a limit of 1 would truncate a live first successor
VALUE_HEAD = "realised_v2"
MAX_PLAYOUT_SAMPLES = 1024  # the scaled one-move cap (search_teacher_entry._MAX_SCALED_SAMPLES)
MAX_VALUE_SAMPLES = 64
PLAYOUT_STEPS = 80
# The S1 label rule: current-v2's whole value-rule identity, pinned literally rather than through the defaults.
S1_LABEL_RULE = ValueRule("resource-v2", potion_hp=12.0, potion_overrides=(("fairy_potion", 30.0),
                                                                             ("fruit_juice", 7.5)), hp_curve="linear")
# Re-reference diagnostic categories of terminal value rows (see ``_rereference``).
GAP_CATEGORIES = ("death", "escape", "victory_max_hp", "saturation")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_JSON_KEYS = ("kind", "calibrated", "student", "checkpoint_sha256", "training_summary_sha256", "lambda", "samples",
              "value_samples", "playout_steps", "playout_backend", "value_rule", "playout_policy", "value_head")


def playout_action_batch(samples: int) -> int:
    """Actions searched per one-move arena: 127 at 32 samples, fewer for larger sample counts so that
    ``samples * batch + 8`` stays within the Gym's live-branch cap."""
    return max(1, min(_CURRENT_ACTION_BATCH, _MAX_ONE_MOVE_SAMPLES // samples))


def playout_arena_options(samples: int, playout_steps: int, legal_count: int) -> dict:
    """``public_search`` options of the one-move teacher's arena for one decision."""
    width = samples * legal_count
    depth = playout_steps + 2
    batch = playout_action_batch(samples)
    return {
        "observation": "compact", "capacity_preset": STANDARD_COMPACT_PRESET, "workers": 1,
        "limits": {"max_live_branches": min(width, samples * batch) + 8, "max_branches": width + 8,
                   "max_steps_per_branch": depth, "max_total_steps": width * depth},
    }


def value_arena_options(value_samples: int, legal_count: int) -> dict:
    """``public_search`` options of the value arena, each limit checked against the Gym's hard caps."""
    lifetime = value_samples * legal_count + 8
    limits = {"max_live_branches": VALUE_GROUP_ROWS, "max_branches": lifetime,
              "max_steps_per_branch": VALUE_STEP_LIMIT, "max_total_steps": VALUE_STEP_LIMIT * lifetime}
    for key, value in limits.items():
        if value > GYM_HARD_CAPS[key]:
            raise ValueError(f"the value arena's {key} {value} exceeds the Gym cap {GYM_HARD_CAPS[key]}")
    return {"observation": "compact", "capacity_preset": STANDARD_COMPACT_PRESET, "workers": 1, "limits": limits}


def value_seed(research_seed: int) -> int:
    """The value arena's research seed: a u64 domain-separated from the play-out arena's ``research_seed``."""
    digest = sha256(f"spire-learn-value-arena-v1:{research_seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _is_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


@dataclass(frozen=True)
class ValueBlendConfig:
    """A ``value-blend`` teacher (picklable; model state never enters it). Its JSON form names ``lam`` ``lambda``."""

    student: str
    checkpoint_sha256: str
    training_summary_sha256: str
    lam: float
    samples: int
    value_samples: int
    playout_steps: int
    playout_backend: str
    value_rule: ValueRule
    playout_policy: str
    value_head: str
    calibrated: bool

    def __post_init__(self):
        if not isinstance(self.student, str) or not self.student:
            raise ValueError("student must be a non-empty path")
        for name in ("checkpoint_sha256", "training_summary_sha256"):
            if not isinstance(getattr(self, name), str) or not _SHA256.fullmatch(getattr(self, name)):
                raise ValueError(f"{name} must be a lowercase sha256 hex digest")
        if not _is_number(self.lam) or not math.isfinite(self.lam) or not 0 <= self.lam <= 1:
            raise ValueError("lambda must be a finite number in [0, 1]")
        object.__setattr__(self, "lam", float(self.lam))
        if type(self.samples) is not int or (self.samples != 0 if self.lam == 1
                                             else not 1 <= self.samples <= MAX_PLAYOUT_SAMPLES):
            raise ValueError(f"samples must be 1..{MAX_PLAYOUT_SAMPLES} when lambda < 1 and exactly 0 when lambda = 1")
        if type(self.value_samples) is not int or not 1 <= self.value_samples <= MAX_VALUE_SAMPLES:
            raise ValueError(f"value_samples must be 1..{MAX_VALUE_SAMPLES}")
        if type(self.playout_steps) is not int or self.playout_steps != PLAYOUT_STEPS:
            raise ValueError(f"playout_steps must be {PLAYOUT_STEPS}")
        if self.playout_backend not in ("python", "native"):
            raise ValueError("playout_backend must be python or native")
        if self.value_rule != S1_LABEL_RULE:
            raise ValueError("value_rule must be current-v2's whole value rule identity (the S1 label rule)")
        check_value_options(self.value_rule, self.playout_policy, self.playout_backend)
        if self.value_head != VALUE_HEAD:
            raise ValueError(f"value_head must be {VALUE_HEAD}")
        if self.calibrated is not False:
            raise ValueError("a value-blend teacher is uncalibrated: calibrated must be false")

    @classmethod
    def from_json(cls, row: Mapping) -> ValueBlendConfig:
        if not isinstance(row, Mapping) or set(row) != set(_JSON_KEYS) or row["kind"] != "value-blend":
            raise ValueError(f"a value-blend teacher has exactly the fields {', '.join(_JSON_KEYS)}")
        if not isinstance(row["value_rule"], Mapping):
            raise ValueError("value_rule must be a value rule identity object")
        return cls(row["student"], row["checkpoint_sha256"], row["training_summary_sha256"], row["lambda"],
                   row["samples"], row["value_samples"], row["playout_steps"], row["playout_backend"],
                   ValueRule.from_identity(row["value_rule"]), row["playout_policy"], row["value_head"],
                   row["calibrated"])

    def as_json(self) -> dict:
        """The JSON form, which is also the identity its sha covers: every field, ``lam`` as ``lambda``."""
        return {"kind": "value-blend", "calibrated": self.calibrated, "student": self.student,
                "checkpoint_sha256": self.checkpoint_sha256, "training_summary_sha256": self.training_summary_sha256,
                "lambda": self.lam, "samples": self.samples, "value_samples": self.value_samples,
                "playout_steps": self.playout_steps, "playout_backend": self.playout_backend,
                "value_rule": self.value_rule.as_identity(), "playout_policy": self.playout_policy,
                "value_head": self.value_head}

    def one_move_fields(self) -> dict:
        """The one-move teacher this config's play-out term is (``search_teacher_entry._teacher``'s one-move form)."""
        teacher = {"samples": self.samples, "playout_steps": self.playout_steps}
        if self.playout_backend == "native":
            teacher["playout_backend"] = "native"
        return {**teacher, "value_rule": self.value_rule, "playout_policy": self.playout_policy}


@dataclass(frozen=True)
class ValueTelemetry:
    """Per-decision value-pass counts; they add across decisions, cases and workers.

    ``created`` value rows split into ``scored_by_net`` (live), ``terminal`` and ``value_refused``; ``approximated``
    counts the live rows whose potions or max HP differ from the root's. ``playout_simulations`` and ``value_rows``
    are the two passes' simulation counts. ``gap_sums``/``gap_counts`` hold the immediate-terminal re-reference
    diagnostic per ``GAP_CATEGORIES``. ``unique_scored`` counts the distinct live rows the network actually scored
    (byte-identical rows of one value group count once); it is last so positional construction keeps its meaning.
    """

    created: int = 0
    scored_by_net: int = 0
    terminal: int = 0
    approximated: int = 0
    value_refused: int = 0
    playout_simulations: int = 0
    value_rows: int = 0
    gap_sums: tuple[float, ...] = (0.0,) * len(GAP_CATEGORIES)
    gap_counts: tuple[int, ...] = (0,) * len(GAP_CATEGORIES)
    unique_scored: int = 0

    def __add__(self, other: ValueTelemetry) -> ValueTelemetry:
        if not isinstance(other, ValueTelemetry):
            return NotImplemented
        values = {}
        for item in fields(self):
            mine, theirs = getattr(self, item.name), getattr(other, item.name)
            values[item.name] = (tuple(a + b for a, b in zip(mine, theirs, strict=True))
                                 if isinstance(mine, tuple) else mine + theirs)
        return ValueTelemetry(**values)

    def as_dict(self) -> dict:
        counts = {item.name: getattr(self, item.name) for item in fields(self) if not item.name.startswith("gap_")}
        return {**counts, "rereference": {name: {"gap_sum": total, "count": count} for name, total, count
                                          in zip(GAP_CATEGORIES, self.gap_sums, self.gap_counts, strict=True)}}


class SearchRecord(NamedTuple):
    """One searched decision's canonical payload and, for a value-blend teacher, its telemetry."""

    payload: bytes
    telemetry: ValueTelemetry | None


def search_payload_sha256(records: Iterable[SearchRecord]) -> str:
    """The digest of the searched decisions' canonical payloads, each newline-terminated, in the order given (an
    entry's deterministic case, then decision, order); the empty digest when there are none."""
    digest = sha256()
    for record in records:
        if not isinstance(record.payload, bytes):
            raise ValueError("a search record's payload must be bytes")
        digest.update(record.payload + b"\n")
    return digest.hexdigest()


def sum_telemetry(records: Iterable[SearchRecord]) -> ValueTelemetry | None:
    """The telemetry of ``records`` (in order) summed, or None when no record carries any."""
    total = None
    for record in records:
        if record.telemetry is not None:
            total = record.telemetry if total is None else total + record.telemetry
    return total


def canonical_payload(choice: int, stats: Mapping[int, ActionStat], legal: Sequence[int], simulations) -> bytes:
    """The searched decision at the stats boundary: the choice, each action's score, visits and refusals in legal
    order, then the simulation counts (one int, or a tuple of play-out and value counts)."""
    if len(set(legal)) != len(legal) or set(stats) != set(legal):
        raise ValueError("search stats must cover exactly the legal actions")
    counts = [simulations] if type(simulations) is int else list(simulations)
    if any(type(count) is not int for count in counts):
        raise ValueError("simulation counts must be integers")
    rows = [[int(action), float(stats[action].mean), int(stats[action].visits), int(stats[action].refused)]
            for action in legal]
    return json.dumps([int(choice), rows, counts], separators=(",", ":"), allow_nan=False).encode()


class RootRefused(Exception):
    """The decision root refused its first arena: a documented root refusal (``error``), never a fault."""

    def __init__(self, error: BaseException):
        super().__init__(str(error))
        self.error = error


def _clamp(value: float) -> float:
    return min(max(value, -1.0), 1.0)


@dataclass
class _Tally:
    counts: dict = field(default_factory=lambda: dict.fromkeys(
        ("created", "scored_by_net", "terminal", "approximated", "value_refused", "unique_scored"), 0))
    gap_sums: list = field(default_factory=lambda: [0.0] * len(GAP_CATEGORIES))
    gap_counts: list = field(default_factory=lambda: [0] * len(GAP_CATEGORIES))

    def gap(self, category: str, value: float) -> None:
        index = GAP_CATEGORIES.index(category)
        self.gap_sums[index] += value
        self.gap_counts[index] += 1


def _rereference(rule: ValueRule, root: RootContext, view, observation, reward, info, exact: float, tally: _Tally):
    """The live-row heuristic applied to a terminal row, against its exact root-referenced value.

    The heuristic is the successor-referenced exact value plus ``bonus_r(s)``, clamped. Categories: ``death``,
    ``escape``, ``victory_max_hp`` (a victory whose max HP changed) and ``saturation`` (a victory with unchanged max
    HP whose victory band clamps the value; any other such victory has a gap of exactly 0 and is not tallied). This
    checks the arithmetic for moves that end combat immediately; it says nothing about live successors.
    """
    reason = info["terminal_reason"]
    max_hp, potions = view.player_max_hp(observation), tuple(sorted(view.potion_kinds(observation)))
    bonus = _charge_bonus(rule, root, max_hp, potions)
    if reason == "death":
        own = -1.0
    else:
        if max_hp <= 0:
            raise ValueError("a terminal successor's max HP must be positive")
        own = terminal_value(rule, RootContext(max_hp, potions, root.prices), view, observation, reward, reason)
    gap = _clamp(own + bonus) - exact
    if reason == "death":
        tally.gap("death", gap)
    elif reason == "escaped":
        tally.gap("escape", gap)
    elif max_hp != root.max_hp:
        tally.gap("victory_max_hp", gap)
    elif own + bonus != exact:
        tally.gap("saturation", gap)


def _value_group(arena, group, view, *, cfg: ValueBlendConfig, value_fn, root: RootContext, tally: _Tally,
                 totals: dict) -> None:
    """Step, encode, score and close one group's value branches; adds each action's row values to ``totals``."""
    rule = cfg.value_rule
    with ExitStack() as handles:
        branches, actions = [], []
        for action in group:
            for sample in range(cfg.value_samples):
                branch = arena.branch(sample)
                handles.callback(_close_branch, branch)
                branches.append(branch)
                actions.append(action)
        tally.counts["created"] += len(branches)
        outcomes = step_branches(arena, branches, actions, view="full")
        # Classify every row before scoring any: a fault anywhere raises with no score.
        live, terminal, refused = [], [], set()
        for index, outcome in enumerate(outcomes):
            if outcome.refused:
                refused.add(index)
            elif outcome.terminated:
                terminal.append(index)
            elif outcome.truncated:
                raise RuntimeError(f"value branch {index} was truncated after one step")
            elif not view.legal(outcome.observation):
                raise RuntimeError(f"value branch {index} is live with no legal action")
            else:
                live.append(index)
        values = [0.0] * len(outcomes)
        for index in refused:
            values[index] = REFUSED_VALUE
        for index in terminal:
            outcome = outcomes[index]
            exact = terminal_score(rule, root, view, outcome.observation, outcome.reward, outcome.info)
            _rereference(rule, root, view, outcome.observation, outcome.reward, outcome.info, exact, tally)
            values[index] = exact
        predictions, unique = [], 0
        if live:
            predictions = value_fn([outcomes[index].observation for index in live])
            unique = value_fn.last_unique_scored
        if len(predictions) != len(live) or not all(math.isfinite(value) for value in predictions):
            raise RuntimeError("the value function must return one finite value per live row")
        if live and (type(unique) is not int or not 0 < unique <= len(live)):
            raise RuntimeError("the value function must report between one and every live row as distinct")
        for index, predicted in zip(live, predictions, strict=True):
            observation = outcomes[index].observation
            max_hp, potions = view.player_max_hp(observation), tuple(sorted(view.potion_kinds(observation)))
            if max_hp == root.max_hp and potions == root.potions:
                values[index] = _clamp(predicted)
            else:
                tally.counts["approximated"] += 1
                values[index] = _clamp(predicted + _charge_bonus(rule, root, max_hp, potions))
        tally.counts["scored_by_net"] += len(live)
        tally.counts["unique_scored"] += unique
        tally.counts["terminal"] += len(terminal)
        tally.counts["value_refused"] += len(refused)
        outcomes = None  # row views retain the stacked arrays
        for index, action in enumerate(actions):
            row = totals[action]
            row[0] += values[index]
            row[1] += index in refused


def _value_term(open_arena, legal, *, cfg, value_fn, research_seed, root, options) -> tuple[dict, _Tally]:
    """``{action: (V(a), refused branches)}`` from one value arena, in groups of at most ``VALUE_GROUP_ROWS``. The
    rows are read with the arena's own view (the descriptor ``check_arena`` authenticated)."""
    totals = {action: [0.0, 0] for action in legal}
    tally = _Tally()
    arena = open_arena(value_seed(research_seed), options)
    try:
        descriptor = arena.observation_spec()
        value_fn.check_arena(descriptor)
        view = View(descriptor)
        for group in batched(legal, VALUE_GROUP_ROWS // cfg.value_samples):
            _value_group(arena, group, view, cfg=cfg, value_fn=value_fn, root=root, tally=tally, totals=totals)
    finally:
        arena.close()
    terms = {action: (total / cfg.value_samples, refused) for action, (total, refused) in totals.items()}
    return terms, tally


def _playout_term(arena, legal, *, cfg, research_seed, root) -> dict[int, ActionStat]:
    """``one_move_values`` over the one-move teacher's action batches, as ``search_teacher_entry._decision`` runs it."""
    branch_view = View(arena.observation_spec())
    stats = {}
    for group in batched(legal, playout_action_batch(cfg.samples)):
        stats.update(one_move_values(arena, group, branch_view, **cfg.one_move_fields(), research_seed=research_seed,
                                     root=root))
    return stats


def value_blend_values(search_root_factory: Callable, legal: Sequence[int], *, cfg: ValueBlendConfig, value_fn,
                       research_seed: int, root: RootContext) -> tuple[dict[int, ActionStat], ValueTelemetry]:
    """Score every legal action of one decision; ``(stats, telemetry)``.

    ``search_root_factory(research_seed, **options)`` opens a public search arena on the decision root (the fight env's
    ``public_search``). A refusal of the first arena raises ``RootRefused``; a refusal of the value arena after the
    play-out arena opened raises the Gym's own error (a fault: the root was already accepted). ``root`` is the
    decision's root context; each arena's rows are read with that arena's own ``View`` (never the decision's).
    ``value_fn`` checks each value arena's descriptor (``check_arena``) and maps public observations to
    ``realised_v2`` predictions. ``stats`` follow ``legal`` order.
    """
    legal = list(legal)
    unsupported, state_error, _ = search_view._native_errors()
    opened = []

    def open_arena(seed, options):
        try:
            arena = search_root_factory(seed, **options)
        except (unsupported, state_error) as error:
            if opened:
                raise
            raise RootRefused(error) from error
        opened.append(arena)
        return arena

    value_options = value_arena_options(cfg.value_samples, len(legal)) if cfg.lam > 0 else None
    playout = None
    if cfg.lam < 1:
        arena = open_arena(research_seed, playout_arena_options(cfg.samples, cfg.playout_steps, len(legal)))
        try:
            playout = _playout_term(arena, legal, cfg=cfg, research_seed=research_seed, root=root)
        finally:
            arena.close()
    playout_simulations = cfg.samples * len(legal) if playout is not None else 0
    if value_options is None:
        return playout, ValueTelemetry(playout_simulations=playout_simulations)

    terms, tally = _value_term(open_arena, legal, cfg=cfg, value_fn=value_fn, research_seed=research_seed,
                               root=root, options=value_options)
    stats = {}
    for action in legal:
        value, refused = terms[action]
        if playout is None:
            stats[action] = ActionStat(value, cfg.value_samples, refused)
        else:
            term = playout[action]
            stats[action] = ActionStat(cfg.lam * value + (1 - cfg.lam) * term.mean, term.visits,
                                       term.refused + refused)
    rows = cfg.value_samples * len(legal)
    telemetry = ValueTelemetry(**tally.counts, playout_simulations=playout_simulations, value_rows=rows,
                               gap_sums=tuple(tally.gap_sums), gap_counts=tuple(tally.gap_counts))
    return stats, telemetry


def frame_key(tensors: Mapping) -> bytes:
    """The dedupe key of one public compact frame: a SHA-256 over every field, in sorted name order, of its name,
    dtype, shape and bytes (``BufferArray``'s ``dtype``, ``shape`` and ``data``).

    Each field is framed as a length-prefixed JSON header ``[name, dtype, shape, byte length]`` followed by its bytes,
    so the encoding is prefix-free: two frames share it only if they have the same fields with the same dtypes, shapes
    and bytes.
    """
    digest = sha256()
    for name in sorted(tensors):
        array = tensors[name]
        header = json.dumps([name, array.dtype, list(array.shape), len(array.data)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        digest.update(array.data)
    return digest.digest()


def _same_tensors(one: Mapping, other: Mapping) -> bool:
    """Whether two frames have the same fields with the same dtype, shape and bytes (``frame_key``'s content)."""
    return one.keys() == other.keys() and all(
        (one[name].dtype, tuple(one[name].shape), one[name].data)
        == (other[name].dtype, tuple(other[name].shape), other[name].data) for name in one)


class ValueFn:
    """A loaded student's ``realised_v2`` value over public compact observations (see ``load_value_fn``).

    ``player`` has ``realised_v2_values(frames)`` (``policy_player.CheckpointPlayer``); ``schema`` is the schema it was
    built for; ``fingerprint`` the student's training view (its summary's ``run_metadata.standard_view_fingerprint``);
    ``mapping`` the chosen checkpoint's ``standard-standalone`` raw-mode mapping; ``contract`` the live Gym's.
    ``load_timing`` (set by the loader) is the load's CPU and wall seconds, never charged to a decision.
    ``last_unique_scored`` is the number of distinct frames the latest call sent to the player.
    """

    def __init__(self, player, *, schema, fingerprint: str, mapping: str, contract):
        # A missing mapping would let check_arena's comparison pass vacuously (None == None) against a contract that
        # has no standard-standalone mapping for the view either.
        if not isinstance(mapping, str) or not mapping:
            raise ValueError("the student checkpoint records no standard-standalone raw-mode mapping")
        self._player = player
        self.schema = schema
        self.fingerprint = fingerprint
        self.mapping = mapping
        self.contract = contract
        self.load_timing: dict | None = None
        self.last_unique_scored = 0

    def check_arena(self, descriptor: Mapping):
        """Authenticate a value arena's compact descriptor; refuse any view the student was not trained for."""
        from .schema import parse_combat_descriptor

        try:
            schema = parse_combat_descriptor(descriptor, revision=self.contract.source_revision)
        except ValueError as error:  # ContractError included
            raise ValueError(f"the value arena's descriptor is not authenticated for the live Gym: {error}") from None
        fingerprint = schema.schema_fingerprint
        if fingerprint != self.fingerprint or fingerprint != self.schema.schema_fingerprint:
            raise ValueError("the value arena's compact view is not the student's training view")
        if self.contract.standard_compact_fingerprints.get(STANDARD_COMPACT_PRESET) != fingerprint:
            raise ValueError(f"the value arena's compact view is not the live contract's {STANDARD_COMPACT_PRESET}")
        if self.contract.raw_mode_mappings_for_view(fingerprint).get("standard-standalone") != self.mapping:
            raise ValueError("the live Gym's compact view mapping is not the student checkpoint's")
        return schema

    def __call__(self, frames: Sequence[Mapping]) -> list[float]:
        """One value per frame, in order. Every frame is snapshotted (and so validated) against the student's
        schema; the player scores each distinct snapshot once, first occurrences in order, and a duplicate (equal
        field names, dtypes, shapes and bytes; ``frame_key`` buckets the comparison) gets its first occurrence's
        value."""
        from .snapshot import snapshot_common

        self.last_unique_scored = 0
        if not frames:
            return []
        # The key is over the owned snapshot, i.e. exactly the tensors the encoder reads. It only buckets: a value is
        # reused only for a snapshot whose tensors equal the first occurrence's, so even a digest collision is exact.
        snapshots = [snapshot_common(raw, self.schema) for raw in frames]
        buckets, unique, slots = {}, [], []
        for snapshot in snapshots:
            bucket = buckets.setdefault(frame_key(snapshot.tensors), [])
            slot = next((slot for slot in bucket if _same_tensors(unique[slot].tensors, snapshot.tensors)), None)
            if slot is None:
                slot = len(unique)
                unique.append(snapshot)
                bucket.append(slot)
            slots.append(slot)
        values = list(self._player.realised_v2_values(unique))
        if len(values) != len(unique) or not all(math.isfinite(value) for value in values):
            raise RuntimeError("the student returned no finite realised_v2 value for some frame")
        self.last_unique_scored = len(unique)
        return [float(values[slot]) for slot in slots]


__all__ = [
    "GAP_CATEGORIES", "GYM_HARD_CAPS", "MAX_PLAYOUT_SAMPLES", "MAX_VALUE_SAMPLES", "S1_LABEL_RULE", "VALUE_GROUP_ROWS",
    "RootRefused", "SearchRecord", "ValueBlendConfig", "ValueFn", "ValueTelemetry", "canonical_payload", "frame_key",
    "playout_action_batch", "playout_arena_options", "search_payload_sha256", "sum_telemetry", "value_arena_options",
    "value_blend_values", "value_seed",
]
