"""The fault censor for committed live steps (user Ruling 2, 2026-12-03; rules epoch ``gym-1.2.9``).

A typed Gym ``Capacity`` fault, or an engine ``issued_combat_cards`` bound fault, raised by a committed live step
censors the fight like the 500-action turn cap: neither a win nor a loss in evaluation, always counted and reported
with its group or counter. Commitment is shown positively, never assumed:

- **Batch statuses.** A ``BatchFaultError`` slot record with ``committed: true`` at the ``encode`` or ``step`` stage
  (``envs.NativeSlotStatus``), read with ``fault_cause(slot)`` before the env is closed.
- **Scalar steps** (controller ruling T1-P1). A ``Capacity`` cause read right after this ``step()`` call raised. The
  exception text is never used: the dense standalone step text equals the reset-overflow text. Gym v1.2.9 encodes the
  published observation only after the action committed, on every scalar step path:

  - ``crates/spire-env/src/run_session.rs`` ``step_with_status_into`` (lines 1356-1390): ``step_offered`` applies the
    action (1366); a core error there is recorded as a ``Core`` cause (1367-1371), never ``Capacity``; the step is
    then pushed to the record (1375-1376), and the only route to a ``Capacity`` cause is the publication failure
    (``publish_current_into``, 1382), frozen with ``committed=true, gameplay_recorded=true`` (1385-1387). ``freeze``
    (1288-1290) keeps the first cause, which ``fault_cause`` (1266-1268) returns. ``combat_view`` (1061-1062), a read,
    freezes with ``committed=false``; ``fail_delivery`` (1474-1478) records a ``DeliveryFault`` cause.
  - ``crates/spire-env/src/combat_training.rs`` ``step_with_status_into`` (355-380): ``run.step`` applies the action
    (360); publication follows (372) and a failure there freezes with ``committed=true`` (377), keeping a compact
    ``Capacity`` as ``encoding_cause`` (374-375); ``fault_cause`` (172-174) returns it, or the dense ``Capacity`` fault.
  - ``crates/spire-env/src/run_observation.rs`` line 452: the Run observation checks ``combat_cards`` against the
    session capacities, so a Run step publication fails before any later ``combat_view`` read.

  The facades (``crates/spire-python/src/run_env.rs`` ``step_transport``, 443-447) call the session's ``step``; their
  ``fault_cause`` (183-192, through ``stacking::fault_cause_record``) returns that cause with ``kind`` in lowercase.
- **Engine bounds.** v1.2.9 exposes no public commit flag for an ``issued_combat_cards`` bound on a scalar step: the
  exception, its ``bound`` and ``fault_cause()`` are the same whether the bound committed or not (Gym issue
  ``spire-mda``). Only a run record's ``fault.committed`` or a batch slot status shows it; without one the bound is
  an error.

Reset, autoreset and read phases never censor. No native message is ever copied: only allow-listed scalar values.
Stdlib only; importing this module has no side effects.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import re

CAPACITY = "capacity"
ISSUED_CARDS = "issued_combat_cards"
FAULT_CENSOR_REASONS = (CAPACITY, ISSUED_CARDS)
# The full-run producer's action-cap censors (``full_run_entry``): a run censored at its turn, fight or run cap.
CAP_CENSOR_REASONS = ("turn_cap", "fight_cap", "run_cap")
# The batch slot stages at which a committed slot failed after the engine applied its action.
COMMIT_STAGES = frozenset({"encode", "step"})
STEP_PHASE = "step"
_NATIVE_FAULT = "RunFaultError"
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z", re.ASCII)
# ``envs._bound_from_mapping``'s allow-list: the Gym's public engine bound, values only.
_BOUND_KEYS = ("counter", "limit", "attempted", "power_id")
_BOUND_TEXT = re.compile(r"[A-Za-z0-9_.:-]{1,64}\Z", re.ASCII)
_CAPACITY_KEYS = ("group", "required", "capacity")


def bound_fields(value: object) -> tuple[tuple[str, int | str], ...]:
    """Copy allow-listed scalar bound fields (exact ints, short identifier strings); never native text."""
    if type(value) is not dict:
        return ()
    fields: dict[str, int | str] = {}
    for key in _BOUND_KEYS:
        item = dict.get(value, key)
        if type(item) is int or (type(item) is str and _BOUND_TEXT.fullmatch(item) is not None):
            fields[key] = item
    return tuple(fields.items())


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


def _capacity_detail(value: object) -> tuple[tuple[str, int | str], ...] | None:
    if not isinstance(value, Mapping):
        return None
    group, required, capacity = (value.get(key) for key in _CAPACITY_KEYS)
    if (type(group) is not str or _IDENTIFIER.fullmatch(group) is None or not _count(required)
            or not _count(capacity) or required <= capacity):
        return None
    return (("group", group), ("required", required), ("capacity", capacity))


def _issued_detail(bound: tuple[tuple[str, int | str], ...]) -> tuple[tuple[str, int | str], ...] | None:
    fields = dict(bound)
    limit, attempted = fields.get("limit"), fields.get("attempted")
    if fields.get("counter") != ISSUED_CARDS or not _count(limit) or not _count(attempted) or attempted <= limit:
        return None
    return (("counter", ISSUED_CARDS), ("limit", limit), ("attempted", attempted))


def _valid_detail(reason: object, detail: object) -> bool:
    if type(detail) is not tuple:
        return False
    if reason == CAPACITY:
        return _capacity_detail(dict(detail)) == detail if all(
            type(item) is tuple and len(item) == 2 for item in detail) else False
    if reason == ISSUED_CARDS:
        return all(type(item) is tuple and len(item) == 2 for item in detail) and _issued_detail(detail) == detail
    return False


@dataclass(frozen=True)
class FaultCensor:
    """A censoring fault: its reason, its allow-listed detail and, when a record shows it, ``gameplay_recorded``.

    ``capacity`` detail is ``(("group", str), ("required", int), ("capacity", int))``; ``issued_combat_cards`` detail
    is ``(("counter", "issued_combat_cards"), ("limit", int), ("attempted", int))``.
    """

    reason: str
    detail: tuple[tuple[str, int | str], ...]
    gameplay_recorded: bool | None = None

    def __post_init__(self) -> None:
        if not _valid_detail(self.reason, self.detail):
            raise ValueError("FaultCensor needs a censor reason and its exact allow-listed detail")
        if self.gameplay_recorded is not None and type(self.gameplay_recorded) is not bool:
            raise ValueError("FaultCensor gameplay_recorded must be a bool or None")

    def detail_dict(self) -> dict[str, int | str]:
        return dict(self.detail)

    @property
    def key(self) -> str:
        """The aggregation key: ``capacity:<group>`` or ``issued_combat_cards``."""
        return detail_key(self.reason, self.detail_dict())

    def to_json(self) -> dict[str, object]:
        return {"reason": self.reason, "detail": self.detail_dict(), "gameplay_recorded": self.gameplay_recorded}


def censor_from_json(value: object) -> FaultCensor | None:
    """A ``FaultCensor`` from its ``to_json`` form, or None when malformed (never raises)."""
    if not isinstance(value, Mapping) or set(value) != {"reason", "detail", "gameplay_recorded"}:
        return None
    detail = value.get("detail")
    if not isinstance(detail, Mapping):
        return None
    order = _CAPACITY_KEYS if value.get("reason") == CAPACITY else ("counter", "limit", "attempted")
    if set(detail) != set(order):
        return None
    try:
        return FaultCensor(value["reason"], tuple((key, detail[key]) for key in order), value["gameplay_recorded"])
    except (ValueError, TypeError):
        return None


def detail_key(reason: object, detail: object) -> str:
    """``capacity:<group>`` or ``issued_combat_cards`` for a valid fault-censor detail; ValueError otherwise."""
    if not isinstance(detail, Mapping):
        raise ValueError(f"fault censor {reason!r} has no detail")
    if reason == CAPACITY and _capacity_detail(detail) is not None:
        return f"{CAPACITY}:{detail['group']}"
    if reason == ISSUED_CARDS and _issued_detail(tuple((key, detail.get(key)) for key in _BOUND_KEYS[:3])):
        return ISSUED_CARDS
    raise ValueError(f"fault censor {reason!r} has malformed detail")


def _cause_fields(value: object) -> dict[str, object] | None:
    """The allow-listed fields of a ``fault_cause()`` mapping: ``kind``, ``capacity`` and ``bound``; never text."""
    if not isinstance(value, Mapping):
        return None
    try:
        kind = value.get("kind")
        capacity = value.get("capacity")
        bound = value.get("bound")
    except Exception:
        return None
    result: dict[str, object] = {}
    if type(kind) is str and _IDENTIFIER.fullmatch(kind) is not None:
        result["kind"] = kind
    if isinstance(capacity, Mapping):
        fields = {}
        for key in _CAPACITY_KEYS:
            item = capacity.get(key)
            if type(item) is int or (type(item) is str and _IDENTIFIER.fullmatch(item) is not None):
                fields[key] = item
        result["capacity"] = fields
    fields = bound_fields(dict(bound) if isinstance(bound, Mapping) else bound)
    if fields:
        result["bound"] = dict(fields)
    return result


def read_fault_cause(env: object, slot: int | None = None) -> Mapping[str, object] | None:
    """``env.fault_cause()`` (or ``fault_cause(slot)``) as allow-listed fields; None when absent. Never raises."""
    try:
        reader = getattr(env, "fault_cause", None)
        if not callable(reader):
            return None
        value = reader() if slot is None else reader(slot)
        return _cause_fields(value)
    except Exception:
        return None


def is_native_run_fault(error: object) -> bool:
    """A Gym ``RunFaultError`` (``BatchFaultError`` is one), recognised by class name along the MRO."""
    try:
        return any(cls.__name__ == _NATIVE_FAULT for cls in type(error).__mro__)
    except Exception:
        return False


def _error_bound(error: object) -> tuple[tuple[str, int | str], ...]:
    try:
        value = getattr(error, "bound", None)
    except Exception:
        return ()
    return bound_fields(dict(value) if isinstance(value, Mapping) else value)


def fault_censor(error: object, cause: object, *, phase: str, committed: bool | None = None,
                 gameplay_recorded: bool | None = None) -> FaultCensor | None:
    """The censor for a fault raised by a live step, or None (an error).

    ``error`` is the exception this ``step()`` call raised (a Gym ``RunFaultError``), or None when the evidence is a
    batch slot status, which must then give ``committed=True``. ``cause`` is ``fault_cause()`` read right afterwards.
    ``committed`` is positive commit evidence from a run record's ``fault.committed`` or a slot status; False always
    refuses. A ``capacity`` cause censors a step (rule T1-P1, see the module docstring). An ``issued_combat_cards``
    bound censors only with ``committed=True``. Phases other than ``step`` (``reset``, ``autoreset``, ``read``) and
    every other fault give None.
    """
    if phase != STEP_PHASE or (committed is not None and type(committed) is not bool) or committed is False:
        return None
    if error is None:
        if committed is not True:
            return None
    elif not is_native_run_fault(error):
        return None
    fields = _cause_fields(cause)
    if fields is None:
        return None
    bound = (_error_bound(error) if error is not None else ()) or tuple(dict(fields.get("bound", {})).items())
    try:
        if fields.get("kind") == CAPACITY:
            detail = None if bound else _capacity_detail(fields.get("capacity"))
            return None if detail is None else FaultCensor(CAPACITY, detail, gameplay_recorded)
        detail = _issued_detail(bound) if bound else None
        if detail is not None and committed is True:
            return FaultCensor(ISSUED_CARDS, detail, gameplay_recorded)
    except ValueError:
        return None
    return None


# The keys a Gym v1.2.9 ``step_many``/``playout_many`` branch fault dict carries (``crates/spire-python/src/batch.rs``
# ``branch_fault``, lines 861-883): ``stage``, a class-only ``message`` and ``committed`` always; ``bound`` for an engine
# bound; ``fault_class`` for a redacted search core fault; ``capacity`` (compact searches only) for a Capacity error.
# ``kind`` is not emitted there; a row that carries one must name its own cause.
_BRANCH_FAULT_KEYS = frozenset({"stage", "message", "committed", "bound", "fault_class", "capacity", "kind"})
_BRANCH_ENVELOPE = ("stage", "message", "committed")


def _branch_envelope(detail: dict) -> bool:
    """The tagged envelope every Gym branch fault row carries: ``stage`` (an identifier), ``message`` (a string) and
    ``committed`` (either bool). A row missing one, or with another type, is malformed."""
    if any(key not in detail for key in _BRANCH_ENVELOPE):
        return False
    stage, message, committed = (detail[key] for key in _BRANCH_ENVELOPE)
    return (type(stage) is str and _IDENTIFIER.fullmatch(stage) is not None and type(message) is str
            and type(committed) is bool)


def branch_fault_censor(detail: object) -> FaultCensor | None:
    """The search-branch refusal one ``step_many``/``playout_many`` fault row names, or None (the fault is an error).

    Controller ruling (2026-12-04): a Capacity fault, or an ``issued_combat_cards`` engine bound, inside a search branch
    refuses that root; it never censors the live fight. An eligible row carries the tagged envelope (``stage`` an
    identifier, ``message`` a string, ``committed`` a bool, all present) and exactly one of ``capacity`` (a compact
    search's ``{group, required, capacity}``, validated by ``_capacity_detail``) or ``bound`` with counter
    ``issued_combat_cards`` (``bound_fields`` then ``_issued_detail``). A core fault (``fault_class``), any other bound
    counter, both causes or neither, an unknown key, a ``kind`` that does not name the row's cause, or malformed values
    give None, as does a missing or mistyped envelope field. The branch is discarded, so the value of ``committed`` is no
    evidence either way (both bools are accepted). Never raises; never copies ``message``.
    """
    if type(detail) is not dict:
        return None
    if not set(detail) <= _BRANCH_FAULT_KEYS or "fault_class" in detail or not _branch_envelope(detail):
        return None
    has_capacity, has_bound = "capacity" in detail, "bound" in detail
    if has_capacity == has_bound:
        return None
    try:
        if has_capacity:
            capacity = detail["capacity"]
            if detail.get("kind", CAPACITY) != CAPACITY or type(capacity) is not dict:
                return None
            if set(capacity) != set(_CAPACITY_KEYS):
                return None
            found = _capacity_detail(capacity)
            return None if found is None else FaultCensor(CAPACITY, found)
        bound = detail["bound"]
        if "kind" in detail or type(bound) is not dict or not set(bound) <= set(_BOUND_KEYS):
            return None
        if bound.get("power_id") is not None:
            return None
        found = _issued_detail(bound_fields(bound))
        return None if found is None else FaultCensor(ISSUED_CARDS, found)
    except (ValueError, TypeError):
        return None


def slot_status(record: object) -> tuple[str | None, bool | None, str | None]:
    """``(status, committed, stage)`` of one ``BatchFaultError`` slot record: exact strings and bools only."""
    if not isinstance(record, Mapping):
        return None, None, None
    try:
        status, committed, stage = record.get("status"), record.get("committed"), record.get("stage")
    except Exception:
        return None, None, None
    return (status if type(status) is str and _IDENTIFIER.fullmatch(status) else None,
            committed if type(committed) is bool else None,
            stage if type(stage) is str and _IDENTIFIER.fullmatch(stage) else None)


def single_slot_censor(error: object, env: object) -> FaultCensor | None:
    """The censor for a one-slot ``StandardCombatVectorEnv(fault_policy="freeze")`` step fault, or None.

    The batch fault must carry exactly one slot record, ``faulted``, ``committed: true`` at a commit stage; the cause is
    ``env.fault_cause(0)``, read before close.
    """
    if not is_native_run_fault(error):
        return None
    try:
        records = getattr(error, "slots", None)
    except Exception:
        return None
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)) or len(records) != 1:
        return None
    status, committed, stage = slot_status(records[0])
    if status != "faulted" or committed is not True or stage not in COMMIT_STAGES:
        return None
    return fault_censor(None, read_fault_cause(env, 0), phase=STEP_PHASE, committed=True)


def scalar_step_censor(env: object, error: BaseException, *, committed: bool | None = None,
                       gameplay_recorded: bool | None = None) -> FaultCensor | None:
    """The censor for an exception this scalar ``env.step()`` call raised: ``fault_censor`` with its cause."""
    return fault_censor(error, read_fault_cause(env), phase=STEP_PHASE, committed=committed,
                        gameplay_recorded=gameplay_recorded)


def tallies(rows: Iterable[Mapping[str, object]]) -> dict[str, dict[str, int]]:
    """``censored_by_reason`` (every censor reason) and ``censored_by_detail`` (fault censors, by ``detail_key``)."""
    reasons: Counter = Counter()
    details: Counter = Counter()
    for row in rows:
        reason = row.get("censor_reason")
        if reason is None:
            continue
        reasons[str(reason)] += 1
        if reason in FAULT_CENSOR_REASONS:
            details[detail_key(reason, row.get("censor_detail"))] += 1
    return {"censored_by_reason": dict(sorted(reasons.items())),
            "censored_by_detail": dict(sorted(details.items()))}


__all__ = [
    "CAPACITY", "CAP_CENSOR_REASONS", "COMMIT_STAGES", "FAULT_CENSOR_REASONS", "FaultCensor", "ISSUED_CARDS",
    "bound_fields", "branch_fault_censor", "censor_from_json", "detail_key", "fault_censor", "is_native_run_fault",
    "read_fault_cause", "scalar_step_censor", "single_slot_censor", "slot_status", "tallies",
]
