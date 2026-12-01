"""Stage-1 non-combat player: a learned scorer for strong decisions, path rules for the map, the heuristic for the rest.

Reward screens first (Ruling X, both arms): when a ``rewards`` room offers a card reward together with a reward
the log convention leaves out of the card-reward state (``LOG_EXCLUDED_REWARDS``: a relic or a key), the gold is
taken first (the heuristic's rule, ``REWARD_ORDER`` starts with gold) and then the card reward is opened
(``reward:card-before-relic``) before the relic or key. The card head then sees what ``expert_decisions``' training
rows see on floor F: the floor's gold in, its relics and keys out (potions already come after the card reward).

Then routing of one boundary, by ``RunObservationReader.decision_type``:

- a strong type (``STRONG_TYPES``): the scorer's argmax over the reader's options, or, with ``keys`` on, the path
  rules' key override (Recall at a fire, Sapphire at a chest, Act 3 onward). With ``keys`` off the key options are
  removed before scoring and are taken only when nothing else is legal (``keys-off-forced``); when exactly one
  option is left it is taken unscored (``keys-off-only-option``), not counted as a policy decision;
- ``"emerald_reward"``: the Emerald key when ``keys`` is on;
- ``"map"``: the path rules (``arm == "full"``), told whether keys are taken;
- anything else: ``NoncombatHeuristic``, tallied as a delegation (``delegated:<rule>``) unless it is the heuristic's
  own fallback. ``arm == "card-only"`` scores ``card_reward`` only and delegates everything else.

Prefixes: a delegated ``Choice.rule`` is ``heuristic:<rule>`` (so the harness's ``fallback_rules`` keys carry
``heuristic:`` too and must be stripped before comparing with heuristic-mode keys); ``summary()["delegated"]`` keys
are ``delegated:<rule>`` with the bare heuristic rule (Ruling 8).

Option positions are mapped to legal action indices through the reader's ``(action, option)`` pairs. Everything
here is stdlib: the scorer, path rules and probe are injected. Nothing it logs is a seed.
"""

from __future__ import annotations

from collections import Counter
import math
from collections.abc import Sequence

from spire_learn.neural.elite_probe import derive_seed
from spire_learn.neural.noncombat_heuristic import Choice
from spire_learn.neural.run_record import BOSS_HIDDEN, CLONE_TYPES, STRONG_TYPES, Decision, Mechanical, Option, RunRecordError

ARMS = ("full", "card-only")
KEY_DECISIONS = ("campfire", "sapphire")
RULE_EMERALD = "key:emerald-reward"
RULE_FORCED = "keys-off-forced"
RULE_ONLY_OPTION = "keys-off-only-option"
RULE_CARD_FIRST = "reward:card-before-relic"
# Rewards that ``expert_decisions`` leaves out of the card-reward state of their floor (relics and keys gained on F).
LOG_EXCLUDED_REWARDS = frozenset({"relic", "emerald", "sapphire"})
PROBE_SEED_LABEL = "stage1-probe"


class Stage1Error(RuntimeError):
    """A misconfigured player, or a scorer/reader result the player cannot use."""


class Stage1Player:
    def __init__(self, reader, heuristic, scorer, path_rules, probe, *, arm: str, keys: bool, run_ordinal: int = 0):
        if arm not in ARMS:
            raise Stage1Error(f"arm must be one of {ARMS}")
        if arm == "full" and (path_rules is None or probe is None):
            raise Stage1Error("the full arm needs path rules and an elite probe")
        self.reader, self.heuristic, self.scorer = reader, heuristic, scorer
        self.path_rules, self.probe = (path_rules, probe) if arm == "full" else (None, None)
        self.arm, self.keys, self.run_ordinal = arm, keys, run_ordinal
        self.delegated, self.key_overrides = Counter(), Counter()
        self.key_decisions = self.key_disagreements = self.keys_off_forced = self.probe_calls = 0
        self.keys_off_only_option = self.card_reward_first = 0
        self.probe_cpu_seconds = 0.0
        self.clone_unrouted = 0
        self.clone_divergent: Counter[str] = Counter()
        self._probe_results: list = []  # identity-distinct results: a cached probe is not charged twice
        # Keep the legacy stage-1 row independent of clone capture.
        self.last: dict | None = None
        self.last_clone: dict | None = None

    def summary(self) -> dict:
        return {"delegated": dict(self.delegated), "key_overrides": dict(self.key_overrides),
                "key_decisions": self.key_decisions, "key_disagreements": self.key_disagreements,
                "keys_off_forced": self.keys_off_forced, "keys_off_only_option": self.keys_off_only_option,
                "card_reward_first": self.card_reward_first, "probe_calls": self.probe_calls,
                "probe_cpu_seconds": self.probe_cpu_seconds}

    def choose(self, observation, legal: Sequence[int], flags) -> Choice:
        legal = sorted(int(index) for index in legal)
        self.last = self.last_clone = None
        choice = self._choose(observation, legal, flags)
        if not choice.rule.startswith("policy:"):
            self._record_clone(observation, legal, choice)
        return choice

    def _record_clone(self, observation, legal, choice):
        action = choice.action
        try:
            decision = self.reader.decision(observation, legal)
            if isinstance(decision, Mechanical) and choice.rule == RULE_EMERALD:
                decision = Decision("emerald_reward", self.reader.record(observation),
                                    (Option("key", "emerald", action=action), Option("skip", "skip")))
        except RunRecordError:
            self.clone_unrouted += 1
            return
        if isinstance(decision, Mechanical):
            # A mechanical boundary agrees when stage 1 takes the router's exact action.
            if action != decision.action:
                self.clone_divergent[decision.name] += 1
            return
        if decision.type == "emerald_reward" and dict(self.reader.reward_choices(observation, legal)).get(action) in (
                "proceed", "leave"):
            action = None
        actions = [option.action for option in decision.options]
        if action not in actions:
            self.clone_divergent[decision.type] += 1
        elif decision.type in CLONE_TYPES:
            self.last_clone = {"type": decision.type, "record": decision.record.to_json(),
                               "options": [option.to_json() for option in decision.options],
                               "scores": None, "chosen": actions.index(action), "rule": choice.rule, "clone": True}

    def _choose(self, observation, legal, flags) -> Choice:
        ordered = self._reward_order(observation, legal, flags)
        if ordered is not None:
            return ordered
        decision = self.reader.decision_type(observation, legal)
        if decision is None or (self.arm == "card-only" and decision != "card_reward"):
            return self._delegate(observation, legal, flags)
        if decision == "map":
            return self._map(observation, legal)
        if decision == "emerald_reward":
            return self._emerald(observation, legal, flags)
        return self._strong(observation, legal, decision)

    # --- routes -----------------------------------------------------------------------------

    def _reward_order(self, observation, legal, flags) -> Choice | None:
        """Gold, then the card reward, before a relic or key on a reward screen (Ruling X); None otherwise."""
        choices = self.reader.reward_choices(observation, legal)
        kinds = {choice for _, choice in choices}
        if "card_reward" not in kinds or not kinds & LOG_EXCLUDED_REWARDS:
            return None
        if "gold" in kinds:
            return self._delegate(observation, legal, flags)  # the heuristic takes the gold first
        self.card_reward_first += 1
        return Choice(min(action for action, choice in choices if choice == "card_reward"), RULE_CARD_FIRST)

    def _delegate(self, observation, legal, flags) -> Choice:
        choice = self.heuristic.choose(observation, legal, flags)
        if not choice.fallback:
            self.delegated[f"delegated:{choice.rule}"] += 1
        return Choice(choice.action, f"heuristic:{choice.rule}", choice.fallback, choice.scores)

    def _emerald(self, observation, legal, flags) -> Choice:
        if self.keys:
            for action, option in self.reader.options(observation, legal):
                if option.kind == "key" and option.ident == "emerald":
                    self.key_overrides["emerald"] += 1
                    record = self.reader.record(observation)
                    return self._done(record, "emerald_reward", [option], None, 0, RULE_EMERALD, [action])
        return self._delegate(observation, legal, flags)

    def _map(self, observation, legal) -> Choice:
        record = self.reader.record(observation)
        moves = self.reader.map_moves(observation, legal)
        seed = derive_seed(PROBE_SEED_LABEL, self.run_ordinal, record.act, record.floor)
        counters = self.reader.relic_counters(observation)

        def readiness(burning: bool):
            ready, result = self.probe.ready(record, burning=burning, relic_counters=counters, decision_seed=seed)
            self.probe_calls += 1
            if not any(result is seen for seen in self._probe_results):
                self._probe_results.append(result)
                self.probe_cpu_seconds += result.cpu_seconds
            return ready, result

        choice = self.path_rules.choose_map(record, self.reader.map_nodes(observation),
                                            self.reader.map_edges(observation), moves, readiness, keys=self.keys)
        pairs = self.reader.options(observation, legal)
        actions = [action for action, _ in pairs]
        if choice.action not in actions:
            raise Stage1Error(f"path rules chose illegal map move {choice.action}; legal map moves {actions}")
        return self._done(record, "map", [option for _, option in pairs], None, actions.index(choice.action), choice.rule,
                          actions)

    def _strong(self, observation, legal, decision) -> Choice:
        pairs = self.reader.options(observation, legal)
        if not pairs:
            raise Stage1Error(f"strong decision {decision!r} has no options")
        record = self.reader.record(observation)
        if not self.keys:
            kept = [pair for pair in pairs if pair[1].kind != "key"]
            if not kept:  # only keys are legal: take the lowest one and say so
                action, option = min(pairs, key=lambda pair: pair[0])
                self.keys_off_forced += 1
                return self._done(record, decision, [option for _, option in pairs], None,
                                  [a for a, _ in pairs].index(action), RULE_FORCED, [a for a, _ in pairs])
            if len(kept) == 1 and len(kept) < len(pairs):  # only the key options were alternatives
                self.keys_off_only_option += 1
                return self._done(record, decision, [kept[0][1]], None, 0, RULE_ONLY_OPTION, [kept[0][0]])
            pairs = kept
        actions, options = [a for a, _ in pairs], [option for _, option in pairs]
        scores = self._scores(record, options, decision)
        best = max(range(len(options)), key=lambda i: (scores[i], -actions[i]))
        override = None
        if self.keys and self.path_rules is not None and decision in KEY_DECISIONS:
            override = self.path_rules.key_override(record, decision, options)
        if override is None:
            return self._done(record, decision, options, scores, best, f"policy:{decision}", actions)
        self.key_decisions += 1
        self.key_disagreements += best != override
        self.key_overrides[options[override].ident] += 1
        return self._done(record, decision, options, scores, override, f"key-override:{decision}", actions)

    # --- helpers ----------------------------------------------------------------------------

    def _scores(self, record, options: list[Option], decision: str) -> tuple[float, ...]:
        if record.boss == BOSS_HIDDEN or record.boss not in self.scorer.vocab.bosses:
            raise Stage1Error(f"cannot score boss {record.boss!r} at {decision!r}")
        scores = tuple(float(score) for score in self.scorer.scores(record, options, decision))
        if not all(math.isfinite(score) for score in scores):
            raise Stage1Error("the scorer returned a non-finite score")
        if len(scores) != len(options):
            raise Stage1Error(f"the scorer returned {len(scores)} scores for {len(options)} options")
        return scores

    def _done(self, record, decision, options, scores, position, rule, actions) -> Choice:
        self.last = {"type": decision, "record": record.to_json(), "options": [option.to_json() for option in options],
                     "scores": None if scores is None else list(scores), "chosen": position, "rule": rule}
        return Choice(actions[position], rule, scores=scores)


__all__ = ["ARMS", "Stage1Error", "Stage1Player", "STRONG_TYPES"]
