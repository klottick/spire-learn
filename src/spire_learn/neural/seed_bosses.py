"""Act bosses derived offline from a logged run seed (stdlib only; offline entries only, Ruling P2).

A run log names an act boss only when the player reached it. The original game picks every act's boss from
the run seed when the act is generated, so an unreached act's boss can in principle be recomputed from the
logged ``seed_played``. This module is an independent stdlib re-implementation of that selection, written
from public descriptions of the game's seeded generation; ``scripts/neural/seed_boss_validate_entry.py``
checks it against every logged boss.

How the selection works (as reconstructed and validated here):

* The seed is the signed 64-bit integer logged as ``seed_played`` (decimal text).
* One "monster" stream (libGDX's xorshift128+ generator, seeded through MurmurHash3's 64-bit finaliser) runs
  across acts 1-3 without reseeding. Each act first draws its encounter lists from it (weak hallway fights,
  then the first strong fight, the remaining strong fights and the elites; rejected rolls draw again), then
  draws one signed 64-bit value that seeds a ``java.util.Random`` which shuffles the act's three bosses. The
  boss is the first entry after the shuffle. All four characters share the pools.
* Weighted rolls normalise single-precision weights after a stable ascending sort and pick the first entry
  whose running sum exceeds a uniform float draw.
* Assumed: every boss has been seen on the profile (otherwise the game forces the unseen one) and the run is
  neither a daily nor endless. Act 4 always ends at the Corrupt Heart; the A20 second act-3 boss is not
  derived.

``boss_from_seed`` is the ``boss_source`` adapter's target. It abstains (returns None) unless
``DERIVATION_VALIDATED`` records that the validation passed: see that constant.
"""
from __future__ import annotations

import re
import struct
from typing import Mapping

from spire_learn.neural import expert_decisions as ed

# The validation (artifacts/development/neural-combat/run-decisions/seed-bosses/validation.json) did not pass:
# every logged boss up to October 2023 reproduces, but in later logs the logged seed no longer reproduces any
# seeded choice (bosses, hallway fights or Neow's options), so the logged seed is not the seed played. Until a
# ruling restricts the derivation to verifiable runs, ``boss_from_seed`` abstains.
DERIVATION_VALIDATED = False

CHARACTERS = ("ironclad", "silent", "defect", "watcher")
ACTS = (1, 2, 3)
BOSS_POOLS: Mapping[int, tuple[str, ...]] = {
    1: ("The Guardian", "Hexaghost", "Slime Boss"),
    2: ("Automaton", "Collector", "Champ"),
    3: ("Awakened One", "Time Eater", "Donu and Deca"),
}

_M64 = (1 << 64) - 1
_M48 = (1 << 48) - 1
_LONG_MIN, _LONG_MAX = -(1 << 63), (1 << 63) - 1
_DECIMAL = re.compile(r"-?[0-9]+")


def parse_seed(value: object) -> int | None:
    """The signed 64-bit seed of a logged ``seed_played`` (an int or plain decimal text), else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        seed = value
    elif isinstance(value, str) and _DECIMAL.fullmatch(value):
        seed = int(value)
    else:
        return None
    return seed if _LONG_MIN <= seed <= _LONG_MAX else None


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _murmur_mix(x: int) -> int:
    x &= _M64
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & _M64
    x ^= x >> 33
    x = (x * 0xC4CEB9FE1A85EC53) & _M64
    return x ^ (x >> 33)


class _XorShift128Plus:
    """libGDX's RandomXS128 as the game's seeded streams use it (state from the 64-bit seed)."""

    def __init__(self, seed: int) -> None:
        seed &= _M64
        self._s0 = _murmur_mix(seed if seed else 1 << 63)
        self._s1 = _murmur_mix(self._s0)

    def _next(self) -> int:
        s1, s0 = self._s0, self._s1
        self._s0 = s0
        s1 ^= (s1 << 23) & _M64
        self._s1 = s1 ^ s0 ^ (s1 >> 17) ^ (s0 >> 26)
        return (self._s1 + s0) & _M64

    def signed_long(self) -> int:
        value = self._next()
        return value - (1 << 64) if value >> 63 else value

    def unit_float(self) -> float:
        """A uniform float in [0, 1) from the top 24 bits."""
        return (self._next() >> 40) / (1 << 24)


class _JavaRandom:
    """``java.util.Random``'s 48-bit linear congruential generator."""

    def __init__(self, seed: int) -> None:
        self._seed = (seed ^ 0x5DEECE66D) & _M48

    def next_bits(self, bits: int) -> int:
        self._seed = (self._seed * 0x5DEECE66D + 0xB) & _M48
        value = self._seed >> (48 - bits)
        return value - (1 << bits) if bits == 32 and value >> 31 else value

    def below(self, bound: int) -> int:
        """A uniform int in [0, bound), rejecting the biased top range like ``nextInt(bound)``."""
        if bound & -bound == bound:
            return (bound * self.next_bits(31)) >> 31
        while True:
            bits = self.next_bits(31)
            value = bits % bound
            if bits - value + bound - 1 < 1 << 31:
                return value


def _shuffled(items: tuple[str, ...], rng: _JavaRandom) -> list[str]:
    """The Fisher-Yates order ``Collections.shuffle`` gives a short list (swap each slot from the end)."""
    out = list(items)
    for i in range(len(out), 1, -1):
        j = rng.below(i)
        out[i - 1], out[j] = out[j], out[i - 1]
    return out


# Per act: (weak pool, weak fight count, strong pool, elite pool, first-strong exclusions by last weak fight).
# Pools are (encounter name, weight) in the order the game lists them; ties keep that order after sorting.
_ENCOUNTERS: Mapping[int, tuple] = {
    1: ((("Cultist", 2.0), ("Jaw Worm", 2.0), ("2 Louse", 2.0), ("Small Slimes", 2.0)), 3,
        (("Blue Slaver", 2.0), ("Gremlin Gang", 1.0), ("Looter", 2.0), ("Large Slime", 2.0),
         ("Lots of Slimes", 1.0), ("Exordium Thugs", 1.5), ("Exordium Wildlife", 1.5), ("Red Slaver", 1.0),
         ("3 Louse", 2.0), ("2 Fungi Beasts", 2.0)),
        (("Gremlin Nob", 1.0), ("Lagavulin", 1.0), ("3 Sentries", 1.0)),
        {"Looter": ("Exordium Thugs",), "Blue Slaver": ("Red Slaver", "Exordium Thugs"), "2 Louse": ("3 Louse",),
         "Small Slimes": ("Large Slime", "Lots of Slimes")}),
    2: ((("Spheric Guardian", 2.0), ("Chosen", 2.0), ("Shell Parasite", 2.0), ("3 Byrds", 2.0),
         ("2 Thieves", 2.0)), 2,
        (("Chosen and Byrds", 2.0), ("Sentry and Sphere", 2.0), ("Snake Plant", 6.0), ("Snecko", 4.0),
         ("Centurion and Healer", 6.0), ("Cultist and Chosen", 3.0), ("3 Cultists", 3.0),
         ("Shelled Parasite and Fungi", 3.0)),
        (("Gremlin Leader", 1.0), ("Slavers", 1.0), ("Book of Stabbing", 1.0)),
        {"Spheric Guardian": ("Sentry and Sphere",), "3 Byrds": ("Chosen and Byrds",),
         "Chosen": ("Chosen and Byrds", "Cultist and Chosen")}),
    3: ((("3 Darklings", 2.0), ("Orb Walker", 2.0), ("3 Shapes", 2.0)), 2,
        (("Spire Growth", 1.0), ("Transient", 1.0), ("4 Shapes", 1.0), ("Maw", 1.0), ("Sphere and 2 Shapes", 1.0),
         ("Jaw Worm Horde", 1.0), ("3 Darklings", 1.0), ("Writhing Mass", 1.0)),
        (("Giant Head", 2.0), ("Nemesis", 2.0), ("Reptomancer", 2.0)),
        {"3 Darklings": ("3 Darklings",), "3 Shapes": ("4 Shapes",)}),
}
_STRONG_COUNT = 12
_ELITE_COUNT = 10


def _normalised(pool: tuple[tuple[str, float], ...]) -> list[tuple[str, float]]:
    ordered = sorted(((name, _f32(weight)) for name, weight in pool), key=lambda entry: entry[1])
    total = _f32(0.0)
    for _, weight in ordered:
        total = _f32(total + weight)
    return [(name, _f32(weight / total)) for name, weight in ordered]


def _roll(pool: list[tuple[str, float]], rng: _XorShift128Plus) -> str:
    draw = rng.unit_float()
    running = _f32(0.0)
    for name, weight in pool:
        running = _f32(running + weight)
        if draw < running:
            return name
    raise AssertionError("weights do not sum past the draw")  # unreachable: the draw is below 1


def _fill(out: list[str], pool: list[tuple[str, float]], count: int, rng: _XorShift128Plus, elites: bool) -> None:
    """Append ``count`` rolls, redrawing a repeat of the last entry (and, outside elites, of the one before)."""
    added = 0
    while added < count:
        name = _roll(pool, rng)
        if out and (name == out[-1] or (not elites and len(out) > 1 and name == out[-2])):
            continue
        out.append(name)
        added += 1


def _draw_encounters(act: int, rng: _XorShift128Plus) -> None:
    """Advance the monster stream past ``act``'s encounter lists (the lists themselves are not needed)."""
    weak, weak_count, strong, elites, exclusions = _ENCOUNTERS[act]
    hallway: list[str] = []
    _fill(hallway, _normalised(weak), weak_count, rng, elites=False)
    strong_pool = _normalised(strong)
    excluded = exclusions.get(hallway[-1], ())
    while (first := _roll(strong_pool, rng)) in excluded:
        pass
    hallway.append(first)
    _fill(hallway, strong_pool, _STRONG_COUNT, rng, elites=False)
    _fill([], _normalised(elites), _ELITE_COUNT, rng, elites=True)


def derived_bosses(seed: int) -> tuple[str, str, str]:
    """The logged encounter names of the act 1-3 bosses the game derives from ``seed``."""
    rng = _XorShift128Plus(seed)
    bosses = []
    for act in ACTS:
        _draw_encounters(act, rng)
        bosses.append(_shuffled(BOSS_POOLS[act], _JavaRandom(rng.signed_long()))[0])
    return bosses[0], bosses[1], bosses[2]


def boss_from_seed(seed_played: int | str, act: int, character: str) -> str | None:
    """The Gym encounter id of ``act``'s boss derived from ``seed_played``; None for an unparseable seed, an act
    other than 1-3, an unknown character, or while the derivation is not validated (``DERIVATION_VALIDATED``).
    ``character`` is one of ``CHARACTERS``; the boss pools are shared, so it does not change the result."""
    if not DERIVATION_VALIDATED or act not in ACTS or character not in CHARACTERS:
        return None
    seed = parse_seed(seed_played)
    if seed is None:
        return None
    return ed._encounter_map()[derived_bosses(seed)[act - 1]]
