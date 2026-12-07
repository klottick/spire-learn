"""Batched one-move public search with common random numbers."""

from collections.abc import Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import random

from . import search_view
from .censor import FaultCensor, branch_fault_censor
from .search_value import (
    REFUSED_VALUE, RootContext, ValueRule, cutoff_value, summary_cutoff_value, summary_terminal_value,
    terminal_value,
)
from .search_view import PLAYOUT_POLICIES, View, summary_balance

PLAYOUT_BACKENDS = ("python", "native")
# Gym's declared public rule: Learn's View.heuristic_choice excludes these Standard verbs.
PLAYOUT_RULE_ID = "spire-gym-public-playout-v1"
PLAYOUT_EXCLUDE_VERBS = ("end_turn", "discard_potion")
# Gym v1.2.5's tiered rule, which no-potions-v2 maps to with these explicit (default) sets.
TIERED_PLAYOUT_RULE_ID = "spire-gym-public-playout-tiered-v1"
PLAYOUT_NEVER_VERBS = ("use_potion", "discard_potion")
PLAYOUT_LAST_RESORT_VERBS = ("end_turn",)
_FLAT = ValueRule("flat-v1")


def check_value_options(value_rule: ValueRule, playout_policy: str, playout_backend: str,
                        branch_view: str = "full") -> None:
    """Guards shared by both teachers for the value rule and playout policy. Pure and offline.

    The native backend's tiered rule is a live Gym capability, checked by ``require_tiered_playouts``
    where a live Gym exists.
    """
    if not isinstance(value_rule, ValueRule):
        raise ValueError("value_rule must be a ValueRule")
    if playout_policy not in PLAYOUT_POLICIES:
        raise ValueError(f"playout_policy must be one of {PLAYOUT_POLICIES}")
    if playout_backend == "python" and playout_policy != "uniform-v1" and branch_view != "full":
        raise ValueError(f"playout_policy {playout_policy} requires the full branch view")
    if value_rule.name == "resource-v2" and branch_view != "full":
        raise ValueError("value rule resource-v2 requires the full branch view")
    if value_rule.name == "resource-v2" and playout_policy != "no-potions-v2":
        raise ValueError("value rule resource-v2 requires playout_policy no-potions-v2")


def playout_rule_id(policy: str) -> str:
    """The Gym playout rule id a native playout under ``policy`` declares."""
    if policy == "uniform-v1":
        return PLAYOUT_RULE_ID
    if policy == "no-potions-v2":
        return TIERED_PLAYOUT_RULE_ID
    raise ValueError(f"playout_policy must be one of {PLAYOUT_POLICIES}")


def require_tiered_playouts(contract) -> None:
    """Refuse a Gym contract that does not declare the tiered playout rule (before Gym v1.2.5)."""
    if not contract.tiered_playouts:
        raise ValueError(f"Native playout policy no-potions-v2 needs Gym's {TIERED_PLAYOUT_RULE_ID} rule "
                         f"(Gym v1.2.5 or later); Gym {contract.source_revision} does not declare it")


def terminal_score(rule: ValueRule, root: RootContext, view: View, observation, reward, info) -> float:
    """resource-v2 value of a terminal step; the reason comes from the step's info."""
    reason = info.get("terminal_reason")
    if reason is None:
        raise ValueError("A terminal step under resource-v2 has no terminal_reason")
    return terminal_value(rule, root, view, observation, reward, reason)


@dataclass(frozen=True)
class ActionStat:
    mean: float
    visits: int
    refused: int


class BranchCensorRefusal(Exception):
    """A search branch hit a Capacity fault or an ``issued_combat_cards`` engine bound: the root is refused.

    Raised only when every faulted row of one ``step_many``/``playout_many`` batch is eligible
    (``censor.branch_fault_censor``); ``censor`` is the first such row's, ``index`` its row. The live fight is never
    censored by it (controller ruling, 2026-12-04). The message carries no native text.
    """

    def __init__(self, censor: FaultCensor, index: int):
        super().__init__(f"public search branch {index} refused the root: {censor.key}")
        self.censor, self.index = censor, index


def raise_branch_faults(faults, what: str) -> None:
    """Scan a whole returned fault batch, then raise; return when no row faulted.

    Any unrelated or malformed fault row wins over an eligible one, in either row order: ``fault_error`` is raised for
    the first such row, as before. Only when every faulted row is eligible is ``BranchCensorRefusal`` raised, for the
    first one. Closing branch and arena handles stays with the caller (its ``ExitStack``/``finally``), so either raise
    reaches the decision after every handle is closed.
    """
    _, _, fault_error = search_view._native_errors()
    refusal = None
    for index, detail in enumerate(faults):
        if detail is None:
            continue
        censor = branch_fault_censor(detail)
        if censor is None:
            error = fault_error(f"{what} {index}: {detail}")
            error.detail = detail
            raise error
        if refusal is None:
            refusal = BranchCensorRefusal(censor, index)
    if refusal is not None:
        raise refusal


@dataclass(frozen=True)
class StepOutcome:
    observation: Mapping | None
    reward: float
    terminated: bool
    truncated: bool
    info: Mapping
    refused: bool = False


def step_branches(search, branches, actions, *, view: str) -> list[StepOutcome]:
    """Step public branches in request order with the arena's configured worker count.

    Gym v1.2.0 sets workers when opening the arena. Branch and arena
    ownership stay with the caller. A faulted batch raises after the whole
    batch is scanned (``raise_branch_faults``): ``BranchCensorRefusal`` when
    every faulted row is a Capacity or ``issued_combat_cards`` refusal, else
    the Gym's fault error.
    """
    unsupported, _, _ = search_view._native_errors()
    try:
        observations, rewards, terminated, truncated, info = search.step_many(branches, actions, view=view)
    except unsupported:
        # A whole-call preflight refusal leaves all requests untouched and
        # gives no index. Scalar stepping attributes the refusal to its branch.
        outcomes = []
        for branch, action in zip(branches, actions, strict=True):
            try:
                row, reward, done, cut, detail = branch.step(action, view=view)
                if view == "mask":
                    row = {"action_mask": row}
                outcomes.append(StepOutcome(row, float(reward), bool(done), bool(cut), detail))
            except unsupported:
                outcomes.append(StepOutcome(None, -1.0, False, False, {}, refused=True))
        return outcomes

    # Gym returns zero-filled observations on faulted rows. The whole batch is scanned before anything raises.
    raise_branch_faults(info["fault"], "public search branch")

    fields = [(key, values, info["_" + key]) for key, values in info.items()
              if key != "fault" and not key.startswith("_")]
    return [
        StepOutcome(
            {key: values[i] for key, values in observations.items()},
            float(rewards[i]), bool(terminated[i]), bool(truncated[i]),
            {key: values[i] for key, values, present in fields if present[i]},
        )
        for i in range(len(branches))
    ]


def playout_seed(research_seed: int, world: int, n: int) -> int:
    """Native playout seed for the n-th playout in a world.

    The arena's sample key already binds research_seed and world, so the first
    visit uses the reference stream (seed 0), as the Python path's first visit
    uses its base stream. Later visits get an independent nonzero u64.
    """
    if n == 0:
        return 0
    digest = sha256(f"spire-learn-playout-v1:{research_seed}:{world}:{n}".encode()).digest()
    return int.from_bytes(digest[:8], "big") or 1


@dataclass(frozen=True)
class PlayoutOutcome:
    value: float
    refused: bool = False


def playout_branches(search, branches, *, max_steps: int, stream: int = 0, value_rule: ValueRule = _FLAT,
                     playout_policy: str = "uniform-v1", root: RootContext | None = None) -> list[PlayoutOutcome]:
    """Native playouts of distinct live branches.

    ``uniform-v1`` plays out under Gym's v1 rule; ``no-potions-v2`` under its tiered rule, which the
    live Gym must declare. ``flat-v1`` scores the terminal reward, else half the HP balance;
    ``resource-v2`` scores the summary rows against ``root``. A refused playout scores -1 and is
    flagged. A faulted branch raises after the caller's handles close (``raise_branch_faults``:
    ``BranchCensorRefusal`` refuses the root, any other fault is an error). Branch and arena
    ownership stay with the caller.
    """
    unsupported, _, _ = search_view._native_errors()
    if playout_policy == "uniform-v1":
        options = {"rule": "uniform_exclude_verbs", "exclude_verbs": PLAYOUT_EXCLUDE_VERBS,
                   "max_steps": max_steps, "playout_seed": stream}
    elif playout_policy == "no-potions-v2":
        require_tiered_playouts(search_view._native_contract())
        options = {"rule": "tiered_verbs", "never_verbs": PLAYOUT_NEVER_VERBS,
                   "last_resort_verbs": PLAYOUT_LAST_RESORT_VERBS, "max_steps": max_steps, "playout_seed": stream}
    else:
        raise ValueError(f"playout_policy must be one of {PLAYOUT_POLICIES}")
    if value_rule.name == "flat-v1":
        score = _score_playout
    elif root is None:
        raise ValueError("resource-v2 needs the root context of the decision")
    else:
        score = partial(_score_summary, value_rule, root)
    rule_id = playout_rule_id(playout_policy)
    try:
        return _playout_call(search, list(branches), options, score, rule_id)
    except unsupported:
        # A whole-call preflight refusal leaves all branches untouched without an
        # index. Single-branch calls attribute the refusal.
        outcomes = []
        for branch in branches:
            try:
                outcomes.extend(_playout_call(search, [branch], options, score, rule_id))
            except unsupported:
                outcomes.append(PlayoutOutcome(-1.0, True))
        return outcomes


def _playout_call(search, branches, options, score, rule_id) -> list[PlayoutOutcome]:
    result = search.playout_many(branches, **options)
    raise_branch_faults(result["fault"], "public search playout branch")
    # v1 results keep today's unchecked path; a tiered call must come back under the tiered rule.
    if rule_id != PLAYOUT_RULE_ID and result["rule_id"] != rule_id:
        raise RuntimeError(f"playout_many returned rule {result['rule_id']!r}, expected {rule_id}")
    return [score(result, index) for index in range(len(branches))]


def _score_playout(result, index: int) -> PlayoutOutcome:
    if result["end_reason"][index] == "refused":
        return PlayoutOutcome(-1.0, True)
    if result["terminated"][index]:
        return PlayoutOutcome(float(result["rewards"][index]))
    # step_limit and max_steps leave the branch live: score the summary.
    return PlayoutOutcome(0.5 * summary_balance(result, index))


def _score_summary(rule: ValueRule, root: RootContext, result, index: int) -> PlayoutOutcome:
    """resource-v2 value of one summary row: terminal from its end reason, else the cut-off."""
    if result["end_reason"][index] == "refused":
        return PlayoutOutcome(REFUSED_VALUE, True)
    if result["terminated"][index]:
        return PlayoutOutcome(summary_terminal_value(rule, root, result, index))
    return PlayoutOutcome(summary_cutoff_value(rule, root, result, index))


@dataclass
class _Playout:
    branch: object
    action: int
    rng: random.Random
    value: float = 0.0
    refused: bool = False


def _close_branch(branch) -> None:
    # Preserve the search result or the original fault if cleanup fails.
    with suppress(Exception):
        branch.close()


def one_move_values(search, legal: Sequence[int], view: View, *, samples: int,
                    playout_steps: int, research_seed: int,
                    branch_view: str = "full", playout_backend: str = "python",
                    value_rule: ValueRule = _FLAT, playout_policy: str = "uniform-v1",
                    root: RootContext | None = None) -> dict[int, ActionStat]:
    """Evaluate each action over paired worlds. The caller owns the search root.

    The native backend takes the root action with ``step_many`` and plays every
    live branch out in one ``playout_many`` call under the Gym's public rule.
    ``resource-v2`` needs ``root``, the context of the decision being searched.
    """
    if playout_backend not in PLAYOUT_BACKENDS:
        raise ValueError(f"playout_backend must be one of {PLAYOUT_BACKENDS}")
    check_value_options(value_rule, playout_policy, playout_backend, branch_view)
    v2 = value_rule.name == "resource-v2"
    if v2 and root is None:
        raise ValueError("resource-v2 needs the root context of the decision")
    with ExitStack() as handles:
        by_action = {}
        active = []
        for action in legal:
            group = []
            for sample in range(samples):
                branch = search.branch(sample)
                handles.callback(_close_branch, branch)
                playout = _Playout(branch, action, random.Random(research_seed * 1_000_003 + sample))
                group.append(playout)
                active.append(playout)
            by_action[action] = group

        if playout_backend == "native":
            active = _native_playouts(search, active, view, playout_steps, research_seed, branch_view,
                                      value_rule=value_rule, playout_policy=playout_policy, root=root)
        for depth in range(playout_steps + 1):
            if not active:
                break
            branches = [item.branch for item in active]
            actions = [item.action for item in active]
            continuing = []
            for item, result in zip(active, step_branches(search, branches, actions, view=branch_view), strict=True):
                if result.refused or result.terminated:
                    if v2 and not result.refused:
                        item.value = terminal_score(value_rule, root, view, result.observation,
                                                    result.reward, result.info)
                    else:
                        item.value = result.reward
                    item.refused = result.refused
                elif result.truncated or depth == playout_steps:
                    if v2:
                        item.value = cutoff_value(value_rule, root, view, result.observation)
                    else:
                        item.value = 0.5 * view.balance(result.observation)
                else:
                    if playout_policy == "uniform-v1":
                        item.action = view.heuristic_choice(result.observation, item.rng)
                    else:
                        item.action = view.playout_choice(result.observation, item.rng, playout_policy)
                    continuing.append(item)
            active = continuing
            # Row views retain the stacked arrays. Release them before the next dispatch.
            result = None

        values = {}
        for action, group in by_action.items():
            # Accumulate in sample order with the original float additions.
            total = 0.0
            for item in group:
                total += item.value
            values[action] = ActionStat(total / samples, samples, sum(item.refused for item in group))
        return values


def _native_playouts(search, active, view, playout_steps, research_seed, branch_view, *,
                     value_rule, playout_policy, root):
    """Take the root action, then score live branches natively. Returns no branches to continue.

    Root-step ends are scored as the Python loop scores them; live branches play out under the Gym
    rule for ``playout_policy`` and are scored from the summary.
    """
    v2 = value_rule.name == "resource-v2"
    results = step_branches(search, [item.branch for item in active],
                            [item.action for item in active], view=branch_view)
    live = []
    for item, result in zip(active, results, strict=True):
        if result.refused or result.terminated:
            if v2 and not result.refused:
                item.value = terminal_score(value_rule, root, view, result.observation, result.reward, result.info)
            else:
                item.value = result.reward
            item.refused = result.refused
        elif result.truncated or not playout_steps:
            if v2:
                item.value = cutoff_value(value_rule, root, view, result.observation)
            else:
                item.value = 0.5 * view.balance(result.observation)
        else:
            live.append(item)
    results = None
    if live:
        outcomes = playout_branches(search, [item.branch for item in live], max_steps=playout_steps,
                                    stream=playout_seed(research_seed, 0, 0), value_rule=value_rule,
                                    playout_policy=playout_policy, root=root)
        for item, outcome in zip(live, outcomes, strict=True):
            item.value, item.refused = outcome.value, outcome.refused
    return []
