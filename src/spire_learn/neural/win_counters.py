"""Public win counters and the PG reward variants (RUN-SEARCH M1 spec §3; stdlib only, no import side effects).

**Eligibility** (Ruled, #3; frozen as ``floors+wins-v1``). A fight counts only when its outcome is ``victory`` and
its public map node, recorded in the fight row's ``kind`` (``full_run_entry._fight_kind``, at the first combat
decision), is an elite node (``elite``: burning elites, Shield and Spear) or a boss node (``boss``: act bosses, both
Act 3 boss fights, the Heart). An escape, a censored fight or any other node earns nothing.

**Counters.** Gameplay writes, on every run row, ``elites_won`` and ``bosses_won`` and ``bonus_fights``, a list of
``{case_id, kind, settled_before}`` for every eligible won fight, where ``settled_before`` is the run's ``decisions``
count when the fight was finished: the index of the first decision row that can see the win (a terminal win's equals
the run's final ``decisions``). Every decision row, virtual rows included, carries ``elites_won_before`` and
``bosses_won_before``.

**The one reconciliation** (C19): ``check_win_counters`` is the only implementation of the counter checks. The PG
loader (``run_policy_pg.parse_rollout_chunks`` under ``floors+wins-v1``) and ``native_registry.py admit-batch``
(whenever the counters are present) both call it. Any mismatch, unexplained jump, decrease or missing owned row is a
``WinCounterError``, never skipped.

**The return.** ``G_t = (episode_return - return_before) + e * (elites_won - elites_won_before)
+ b * (bosses_won - bosses_won_before)`` with ``(e, b) = REWARD_VARIANTS[reward]``. Under ``floors`` the counters are
not read, and the target is the plain floors return-to-go.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from types import MappingProxyType

# The PG reward variants and their (elite, boss) bonus weights (spec §3).
REWARD_VARIANTS: Mapping[str, tuple[float, float]] = MappingProxyType({
    "floors": (0.0, 0.0),
    "floors+wins-v1": (2.0, 10.0),
})
FLOORS = "floors"
WINS_V1 = "floors+wins-v1"
BONUS_KINDS = ("elite", "boss")
RUN_COUNTER_FIELDS = ("elites_won", "bosses_won", "bonus_fights")
ROW_COUNTER_FIELDS = ("elites_won_before", "bosses_won_before")
BONUS_FIGHT_FIELDS = frozenset({"case_id", "kind", "settled_before"})
_TOTAL = {"elite": "elites_won", "boss": "bosses_won"}
_BEFORE = {"elite": "elites_won_before", "boss": "bosses_won_before"}


class WinCounterError(ValueError):
    """Win counters that do not reconcile with their run's fights and decisions."""


def require_reward(reward: object) -> str:
    """``reward`` itself, if it is exactly a ``str`` naming a ``REWARD_VARIANTS`` key."""
    if type(reward) is not str or reward not in REWARD_VARIANTS:
        raise WinCounterError(f"reward must be one of {sorted(REWARD_VARIANTS)}, not {reward!r}")
    return reward


def counters_present(run_row: Mapping, decision_rows: Sequence[Mapping]) -> bool:
    """Whether the run row or any of its decision rows carries any counter field."""
    return (any(field in run_row for field in RUN_COUNTER_FIELDS)
            or any(field in row for row in decision_rows for field in ROW_COUNTER_FIELDS))


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


def bonus_counts(bonus_fights: Sequence[Mapping], decision: int) -> tuple[int, int]:
    """The (elite, boss) wins of ``bonus_fights`` settled before decision ``decision`` (``settled_before <=
    decision``)."""
    settled = Counter(fight["kind"] for fight in bonus_fights if fight["settled_before"] <= decision)
    return settled["elite"], settled["boss"]


def _bonus_fights(where: str, run_row: Mapping, decisions: int) -> list[dict]:
    bonus = run_row.get("bonus_fights")
    if type(bonus) is not list:
        raise WinCounterError(f"{where} records no bonus_fights list")
    seen, previous = set(), 0
    for number, fight in enumerate(bonus):
        if type(fight) is not dict or set(fight) != BONUS_FIGHT_FIELDS:
            raise WinCounterError(f"{where}'s bonus_fights[{number}] is not exactly {{case_id, kind, settled_before}}")
        case_id, kind, settled = fight["case_id"], fight["kind"], fight["settled_before"]
        if type(case_id) is not str or not case_id or case_id in seen:
            raise WinCounterError(f"{where}'s bonus_fights[{number}] has a missing or repeated case_id {case_id!r}")
        if type(kind) is not str or kind not in BONUS_KINDS:
            raise WinCounterError(f"{where}'s bonus_fights[{number}] ({case_id}) has kind {kind!r}, not one of "
                                  f"{BONUS_KINDS}")
        if not _count(settled) or settled > decisions:
            raise WinCounterError(f"{where}'s bonus fight {case_id} settled before decision {settled!r}, outside the "
                                  f"run's {decisions} decisions")
        if settled < previous:
            raise WinCounterError(f"{where}'s bonus fight {case_id} settled before decision {settled}, earlier than "
                                  f"the win before it ({previous})")
        seen.add(case_id)
        previous = settled
    return bonus


def check_win_counters(run_row: Mapping, decision_rows: Sequence[Mapping],
                       fight_rows: Sequence[Mapping]) -> tuple[int, int]:
    """Reconcile one run's counters (spec §3 "Loader and admission checks"); returns ``(elites_won, bosses_won)``.

    ``decision_rows`` are every ``policy_decisions.jsonl`` row of the run (any rule, virtual rows included) in file
    order, and ``fight_rows`` every ``fights.jsonl`` row of the run. The checks:

    - the run row's ``elites_won`` and ``bosses_won`` are integers equal to its ``bonus_fights`` by kind, and each
      ``settled_before`` lies within its ``decisions`` (non-decreasing, in list order);
    - ``bonus_fights`` equals the run's fight rows with outcome ``victory`` and kind ``elite`` or ``boss``, matched by
      ``case_id`` and ``kind``, in order;
    - every decision row is the run's, below its ``decisions``, and counts exactly the ``bonus_fights`` with
      ``settled_before <= row.decision``, by kind (so a jump with no settled win, a decrease or a miscount is
      refused, and adjacent wins, such as the two Act 3 bosses, are a legitimate jump of 2);
    - no owned row is missing: the rows' ``policy:*`` rules equal the run's ``heuristic_rules`` ``policy:*`` counts.
    """
    run_id = run_row.get("run_id")
    where = f"run {run_id!r}"
    if type(run_id) is not str or not run_id:
        raise WinCounterError(f"{where}: a run row without a run_id")
    decisions = run_row.get("decisions")
    if not _count(decisions):
        raise WinCounterError(f"{where} records no decisions count")
    for field in ("elites_won", "bosses_won"):
        if not _count(run_row.get(field)):
            raise WinCounterError(f"{where}'s {field} is {run_row.get(field)!r}, not a nonnegative integer")
    bonus = _bonus_fights(where, run_row, decisions)
    kinds = Counter(fight["kind"] for fight in bonus)
    for kind in BONUS_KINDS:
        if run_row[_TOTAL[kind]] != kinds[kind]:
            raise WinCounterError(f"{where}'s {_TOTAL[kind]} is {run_row[_TOTAL[kind]]}, but its bonus_fights hold "
                                  f"{kinds[kind]} {kind} wins")

    won, case_ids = [], set()
    for fight in fight_rows:
        case_id, kind, outcome = fight.get("case_id"), fight.get("kind"), fight.get("outcome")
        if fight.get("run_id") != run_id:
            raise WinCounterError(f"{where}: fight row {case_id!r} belongs to run {fight.get('run_id')!r}")
        if type(case_id) is not str or case_id in case_ids or type(kind) is not str or type(outcome) is not str:
            raise WinCounterError(f"{where}: fight row {case_id!r} has no unique case_id, kind or outcome")
        case_ids.add(case_id)
        if outcome == "victory" and kind in BONUS_KINDS:
            won.append((case_id, kind))
    recorded = [(fight["case_id"], fight["kind"]) for fight in bonus]
    if recorded != won:
        raise WinCounterError(f"{where}'s bonus_fights {recorded} are not its fight rows' elite and boss victories "
                              f"{won}")

    previous = None
    for row in decision_rows:
        number = row.get("decision")
        if row.get("run") != run_id:
            raise WinCounterError(f"{where}: decision row {number!r} belongs to run {row.get('run')!r}")
        if not _count(number) or number >= decisions:
            raise WinCounterError(f"{where}: decision row {number!r} is not a decision below its {decisions}")
        counts = tuple(row.get(_BEFORE[kind]) for kind in BONUS_KINDS)
        if not all(map(_count, counts)):
            raise WinCounterError(f"{where}: decision row {number} records elites_won_before/bosses_won_before "
                                  f"{counts!r}, not nonnegative integers")
        if previous is not None and any(now < before for now, before in zip(counts, previous)):
            raise WinCounterError(f"{where}: the win counters decrease at decision row {number} ({previous} to "
                                  f"{counts})")
        expected = bonus_counts(bonus, number)
        if counts != expected:
            unexplained = any(now > settled for now, settled in zip(counts, expected))
            raise WinCounterError(
                f"{where}: decision row {number} counts (elites, bosses) {counts}, but {expected} wins had settled "
                f"before it" + (" (a jump without a settled win)" if unexplained else ""))
        previous = counts

    rules = run_row.get("heuristic_rules")
    if type(rules) is not dict or not all(type(rule) is str and _count(n) for rule, n in rules.items()):
        raise WinCounterError(f"{where} records no heuristic_rules counts")
    owned = Counter({rule: n for rule, n in rules.items() if rule.startswith("policy:") and n})
    rows = Counter(row.get("rule") for row in decision_rows
                   if type(row.get("rule")) is str and row["rule"].startswith("policy:"))
    if rows != owned:
        raise WinCounterError(f"{where}'s policy rows {dict(rows)} are not the policy choices its heuristic_rules "
                              f"record {dict(owned)}: an owned row is missing or extra")
    return kinds["elite"], kinds["boss"]
