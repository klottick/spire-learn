"""Public columns and heuristic policy for Standard combat search."""

from collections.abc import Mapping
from functools import cache
import random

PLAYOUT_POLICIES = ('uniform-v1', 'no-potions-v2')


class View:
    """Column lookups in the Standard combat view, resolved once from the descriptor."""

    def __init__(self, descriptor: Mapping):
        tensors = {tensor['key']: tensor for tensor in descriptor['tensors']}
        def column(key, field):
            return [c['field'] for c in tensors[key]['columns']].index(field)
        self.player_hp, self.player_max = column('player', 'hp'), column('player', 'max_hp')
        self.enemy_hp, self.enemy_max = column('enemies', 'hp'), column('enemies', 'max_hp')
        self.verb = column('actions', 'verb')
        verbs = descriptor['vocabularies']['verb']
        self.end_turn, self.discard = verbs.index('end_turn'), verbs.index('discard_potion')
        self.use_potion = verbs.index('use_potion')
        # Columns read only by the resource value rule; resolved lazily so descriptors without them still load.
        self._cleanup_hp_column = self._optional_column(tensors, 'player', 'hp_after_cleanup')
        self._potion_kind_column = self._optional_column(tensors, 'potions', 'potion_kind')
        self._potion_vocabulary = tuple(descriptor['vocabularies'].get('potion', ()))

    @staticmethod
    def _optional_column(tensors, key, field):
        if key not in tensors:
            return None
        fields = [c['field'] for c in tensors[key]['columns']]
        return fields.index(field) if field in fields else None

    def _known_player(self, observation, column: int, name: str) -> int:
        if not observation['player_known'][column]:
            raise ValueError(f'player {name} is not known')
        return int(observation['player'][column])

    def player_hp_now(self, observation) -> int:
        """Live player HP; raises when unknown."""
        return self._known_player(observation, self.player_hp, 'hp')

    def player_max_hp(self, observation) -> int:
        """Player max HP; raises when unknown."""
        return self._known_player(observation, self.player_max, 'max_hp')

    def cleanup_hp(self, observation) -> int:
        """Player HP after combat-end hooks; raises when unknown (never falls back to ``hp``)."""
        if self._cleanup_hp_column is None:
            raise ValueError('descriptor has no player hp_after_cleanup column')
        return self._known_player(observation, self._cleanup_hp_column, 'hp_after_cleanup')

    def potion_kinds(self, observation) -> tuple[int, ...]:
        """Sorted potion-kind ids of the occupied potion rows."""
        if self._potion_kind_column is None:
            raise ValueError('descriptor has no potions potion_kind column')
        occupied = observation['potions_occupied']
        slots, known, column = observation['potions'], observation['potions_known'], self._potion_kind_column
        rows = [row for row in range(len(occupied)) if occupied[row]]
        if not all(known[row][column] for row in rows):
            raise ValueError('an occupied potion row has an unknown potion_kind')
        return tuple(sorted(int(slots[row][column]) for row in rows))

    def potion_price_table(self, rule) -> dict[int, float]:
        """HP price per potion-kind id for ``rule``; raises ``ValueError`` on an unknown override id."""
        vocabulary = self._potion_vocabulary
        overrides = dict(rule.potion_overrides)
        unknown = sorted(set(overrides) - set(vocabulary))
        if unknown:
            raise ValueError(f'unknown potion ids in price overrides: {unknown}')
        return {index: float(overrides.get(name, rule.potion_hp))
                for index, name in enumerate(vocabulary) if name != 'padding'}

    def enemy_share(self, observation) -> float:
        """Remaining enemy HP share, the enemy term of ``balance``."""
        enemies = observation['enemies']
        alive = enemies[:, self.enemy_max] > 0
        enemy_hp = float(enemies[alive, self.enemy_hp].clip(min=0).sum())
        return enemy_hp / (float(enemies[alive, self.enemy_max].sum()) or 1.0)

    def playout_choice(self, observation, rng: random.Random, policy: str) -> int:
        """One playout move under ``policy`` (see ``PLAYOUT_POLICIES``)."""
        if policy == 'uniform-v1':
            return self.heuristic_choice(observation, rng)
        if policy != 'no-potions-v2':
            raise ValueError(f'unknown playout policy: {policy!r}')
        legal = self.legal(observation)
        verbs = [observation['actions'][i][self.verb] for i in legal]
        barred = (self.use_potion, self.discard, self.end_turn)
        preferred = [i for i, v in zip(legal, verbs) if v not in barred]
        if preferred:
            return rng.choice(preferred)
        for i, v in zip(legal, verbs):
            if v == self.end_turn:
                return i
        return rng.choice(legal)

    def legal(self, observation) -> list[int]:
        return [int(i) for i in observation['action_mask'].nonzero()[0]]

    def heuristic_choice(self, observation, rng: random.Random) -> int:
        legal = self.legal(observation)
        verbs = observation['actions'][legal, self.verb]
        preferred = [i for i, v in zip(legal, verbs) if v not in (self.end_turn, self.discard)]
        return rng.choice(preferred or legal)

    def balance(self, observation) -> float:
        """HP balance in [-1, 1]: player HP fraction minus remaining enemy HP fraction."""
        player = observation['player']
        enemies = observation['enemies']
        alive = enemies[:, self.enemy_max] > 0
        enemy_hp = float(enemies[alive, self.enemy_hp].clip(min=0).sum())
        enemy_max = float(enemies[alive, self.enemy_max].sum()) or 1.0
        mine = float(max(player[self.player_hp], 0)) / float(max(player[self.player_max], 1))
        return mine - enemy_hp / enemy_max


def summary_enemy_share(result, index: int) -> float:
    """``View.enemy_share`` evaluated on one row of a native playout summary.

    Alive enemies are the rows ``enemy_present`` marks; enemy HP is clipped at zero.
    """
    present = result['enemy_present'][index]
    hp, maximum = result['enemy_hp'][index], result['enemy_max_hp'][index]
    rows = [column for column in range(len(present)) if present[column]]
    enemy_hp = float(sum(max(int(hp[column]), 0) for column in rows))
    enemy_max = float(sum(int(maximum[column]) for column in rows)) or 1.0
    return enemy_hp / enemy_max


def summary_balance(result, index: int) -> float:
    """``View.balance`` evaluated on one row of a native playout HP summary."""
    enemies = summary_enemy_share(result, index)
    mine = float(max(int(result['player_hp'][index]), 0)) / float(max(int(result['player_max_hp'][index]), 1))
    return mine - enemies


def _native_errors():
    """Gym's typed errors: (unsupported boundary, state, fault)."""
    from spire_lab import _native
    return _native.RunUnsupportedBoundaryError, _native.RunStateError, _native.RunFaultError


@cache
def _native_contract():
    """The live Gym's contract, from its build revision (read once per process)."""
    from spire_lab import _native
    from .gym_contracts import contract_for_revision
    return contract_for_revision(_native.build_info().get('revision'))


def native_contract():
    """The live Gym's registered contract (its build revision, read once per process); an unregistered revision
    raises. The public route to ``_native_contract``, which tests patch."""
    return _native_contract()


# Every root refusal class ``refusal_class`` can return for a Gym v1.2.5 through v1.2.8 (rules epoch gym-1.2.4) or
# v1.2.9 (gym-1.2.9; belief.rs is unchanged from v1.2.8, and all 25 texts occur in its belief.rs or public_search.rs)
# ``UnsupportedBoundary`` at a public search root: the reasons of spire-core ``combat::belief::Unsupported``
# (``reason()``) and its ``DisallowedContinuation`` labels, all under 80 characters. A ``state: `` class or
# any other text is outside this set.
ROOT_REFUSAL_CLASSES = frozenset({
    # Unsupported::reason()
    'the combat does not maintain public knowledge', 'the combat has ended', 'the combat is faulted',
    'the combat is not at a published decision', 'hidden intents are not modelled', 'a card read a hidden intent',
    'an executed enemy move was not identifiable', 'a hidden pre-rolled value was shown by damage',
    'draw knowledge exceeds the exact model', 'a pre-rolled value has no consistent set',
    # Added in Gym v1.2.6 (belief.rs ``HiddenWorldInvalid``, a backstop)
    'a redrawn hidden-move world is not a valid combat state',
    # Unsupported::DisallowedContinuation labels
    'a nested card play holds an enemy target', 'enemy spawn or replacement in progress',
    'a rolled enemy branch awaits its move', 'a queued repeat holds a randomly chosen target',
    'a queued Distilled Chaos play holds a random target', 'a queued Havoc play holds a random target',
    'a queued Mayhem play holds a random target', 'a Flask of Poison bounce holds a randomly chosen target',
    'an Alchemize proposal is held', 'Defect Chaos holds sampled orb rolls', 'generated cards are held unoffered',
    'stream identity outside the gameplay derivation', 'actor stream without a slot', 'entry stream owner missing',
})

# Learn's own root labels for a root refused because a search branch hit a Capacity fault or an
# ``issued_combat_cards`` engine bound (controller ruling, 2026-12-04; ``censor.branch_fault_censor``). They are their
# own category, counted apart from the Gym's ``ROOT_REFUSAL_CLASSES`` and never one of them.
BRANCH_CAPACITY_ROOT = 'branch_capacity'
BRANCH_ISSUED_CARDS_ROOT = 'branch_issued_combat_cards'
BRANCH_REFUSAL_ROOTS = frozenset({BRANCH_CAPACITY_ROOT, BRANCH_ISSUED_CARDS_ROOT})


def branch_refusal_root(reason: str) -> str:
    """The root label of a branch refusal with censor ``reason`` (``capacity`` or ``issued_combat_cards``)."""
    root = f'branch_{reason}'
    if root not in BRANCH_REFUSAL_ROOTS:
        raise ValueError(f'{reason!r} is not a branch refusal reason')
    return root


def refusal_class(error: BaseException) -> str:
    """The class of a root refusal: the Gym's reason text (it names a class of reason, never a value).

    A refusal that is not an ``UnsupportedBoundary`` (a state error) is prefixed ``state: ``.
    """
    unsupported, _, _ = _native_errors()
    text = str(error)[:80]
    return text if isinstance(error, unsupported) else f'state: {text}'
