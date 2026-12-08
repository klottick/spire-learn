"""Arch-v4 non-combat policy with a private, per-run sampling stream."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random

from spire_learn.neural.epoch_import import VerifiedPolicyFiles, expected_import_context, read_verified_run_policy
from spire_learn.neural.noncombat_heuristic import Choice
from spire_learn.neural.gym_contracts import require_epoch
from spire_learn.neural.run_policy import (
    ARCHITECTURE_V4, _load_run_policy_bytes, require_run_policy_epoch, run_policy_epoch,
)
from spire_learn.neural.run_record import BOSS_HIDDEN, Mechanical, Stage2Error


def stage2_files(policy_dir: str | Path, expected_summary_sha256: str, *, expected_epoch: str,
                 scope: str = "production") -> tuple[VerifiedPolicyFiles, dict]:
    """The verified snapshot of a pinned v4 policy and its parsed summary.

    The directory is read once by ``epoch_import.read_verified_run_policy`` (in gym-1.2.9: the pinned import, or an
    admitted entry of ``scope``); the caller's pin is checked against those summary bytes, whose rules epoch must be
    ``expected_epoch`` (the live contract's)."""
    files = read_verified_run_policy(policy_dir, expected_epoch=expected_epoch, purpose="evaluate", scope=scope)
    data = files.summary
    if hashlib.sha256(data).hexdigest() != expected_summary_sha256:
        # Name the epochs: an archived summary offered under a current pin is a cross-epoch refusal.
        try:
            found = run_policy_epoch(json.loads(data))
        except ValueError:
            found = None
        if isinstance(found, str):
            require_epoch(found, expected_epoch,
                          what=f"stage2 policy {policy_dir} (summary SHA-256 does not match the expected SHA-256)")
        raise Stage2Error(f"stage2 policy summary SHA-256 does not match the expected SHA-256 (summary rules epoch "
                          f"{found if isinstance(found, str) else 'unreadable'}; expected {expected_epoch}"
                          f"{expected_import_context(expected_epoch, summary_sha256=expected_summary_sha256)})")
    summary = json.loads(data)
    if summary.get("architecture") != ARCHITECTURE_V4:
        raise Stage2Error(f"stage2 requires {ARCHITECTURE_V4}")
    require_run_policy_epoch(summary, expected_epoch, what=f"stage2 policy {policy_dir}")
    return files, summary


def stage2_summary(policy_dir: str | Path, expected_summary_sha256: str, *, expected_epoch: str,
                   scope: str = "production") -> dict:
    """The pinned v4 summary (``stage2_files``): the caller's pin is checked against the verified summary bytes."""
    return stage2_files(policy_dir, expected_summary_sha256, expected_epoch=expected_epoch, scope=scope)[1]


@lru_cache(maxsize=4)
def load_stage2_policy(policy_dir: str | Path, expected_summary_sha256: str, *, expected_epoch: str,
                       scope: str = "production"):
    """The scorer built from the same verified snapshot the pin was checked against (nothing reopens the directory)."""
    files, summary = stage2_files(policy_dir, expected_summary_sha256, expected_epoch=expected_epoch, scope=scope)
    return _load_run_policy_bytes(files, summary=summary)


class Stage2Player:
    """Choose using a pinned v4 policy and a reader bound to the live public descriptor."""

    def __init__(self, policy_dir: str | Path, *, expected_summary_sha256: str, sample: bool,
                 research_seed: int, round: int, run_index: int, expected_epoch: str, scope: str = "production"):
        # The raw spelling (a str stays a str) reaches the verified reader, which refuses an aliased path.
        self.scorer = load_stage2_policy(policy_dir, expected_summary_sha256, expected_epoch=expected_epoch,
                                         scope=scope)
        self.reader = None
        self.sample = sample
        digest = hashlib.sha256(f"{research_seed}:{round}:{run_index}".encode()).digest()
        self._rng = random.Random(int.from_bytes(digest[:8], "big"))
        self.last: dict | None = None
        self.last_virtual: dict | None = None
        self._previous_boundary: tuple | None = None
        self._boundary_count = 0
        self._emerald_skip_screen: tuple[int, int, str] | None = None

    def choose(self, observation, legal, flags) -> Choice:
        self.last = self.last_virtual = None
        if self.reader is None:
            raise Stage2Error("stage2 needs a reader for the live observation descriptor")
        if (self._emerald_skip_screen is not None
                and self.reader.reward_screen(observation) != self._emerald_skip_screen):
            self._emerald_skip_screen = None
        decision = self.reader.decision(observation, legal, emerald_skipped=self._emerald_skip_screen is not None)
        self._check_progress(decision)
        action = self._choose_decision(decision, legal)
        if action is None:
            self.last_virtual = {**self.last, "virtual": True}
            self.last = None
            self._emerald_skip_screen = self.reader.reward_screen(observation)
            decision = self.reader.decision(observation, legal, emerald_skipped=True)
            action = self._choose_decision(decision, legal)
            if action is None:
                raise Stage2Error("emerald skip did not advance reward routing")
        if self._emerald_skip_screen is not None:
            if isinstance(decision, Mechanical):
                exits = decision.name == "proceed"
            else:
                exits = decision.type == "potion_reward" and decision.options[self.last["chosen"]].kind == "skip"
            if exits:
                self._emerald_skip_screen = None
        return action

    def _check_progress(self, decision) -> None:
        if isinstance(decision, Mechanical):
            self._previous_boundary = None
            self._boundary_count = 0
            return

        # Compare public options without their decision-local action indices.
        boundary = (decision.type, decision.record, [option.to_json() for option in decision.options])
        self._boundary_count = self._boundary_count + 1 if boundary == self._previous_boundary else 1
        self._previous_boundary = boundary
        if self._boundary_count > 50:
            raise Stage2Error(f"non-progress at {decision.type!r}: more than 50 identical consecutive boundaries")

    def _choose_decision(self, decision, legal) -> Choice | None:
        if isinstance(decision, Mechanical):
            if decision.action not in legal:
                raise Stage2Error(f"mechanical route {decision.name!r} produced an illegal action")
            return Choice(decision.action, f"mechanical:{decision.name}")

        record, options, kind = decision.record, decision.options, decision.type
        actions = [option.action for option in options]
        if (not actions or len(set(actions)) != len(actions)
                or any(option.action not in legal and
                       not (kind == "emerald_reward" and option.action is None and option.kind == "skip")
                       for option in options)):
            raise Stage2Error(f"invalid action indices for {kind!r}")
        if record.boss == BOSS_HIDDEN or record.boss not in self.scorer.vocab.bosses:
            raise Stage2Error(f"cannot score boss {record.boss!r} at {kind!r}")
        logits, _ = self.scorer.scores_and_value(record, options, kind)
        scores = tuple(float(score) for score in logits)
        if len(scores) != len(options) or not all(map(math.isfinite, scores)):
            raise Stage2Error(f"invalid scores for {kind!r}")

        logp = None
        if self.sample:
            peak = max(scores)
            shifted = [score - peak for score in scores]
            weights = [math.exp(score) for score in shifted]
            position = self._rng.choices(range(len(options)), weights=weights)[0]
            logp = shifted[position] - math.log(sum(weights))
        else:
            position = max(range(len(options)),
                           key=lambda i: (scores[i], -actions[i] if actions[i] is not None else -math.inf))

        rule = f"policy:{kind}"
        self.last = {"type": kind, "record": record.to_json(), "options": [option.to_json() for option in options],
                     "scores": list(scores), "chosen": position, "rule": rule, "logp": logp, "sampled": self.sample}
        return None if actions[position] is None else Choice(actions[position], rule, scores=scores)
