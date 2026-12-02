# Boss-wall probe and search at boss time (2026-12-02)

After stage 3 closed, a pre-registered probe asked why runs die at the Act 1 boss. The probe found that a larger one-move search budget wins far more boss fights than the S1 student. It wins them from the very states our runs reach. Search at boss time then put that teacher into whole runs: S1 plays hallway and event fights, and the 10× teacher plays elite and boss fights.

On `selection-256` that hybrid passed the pre-registered `BOSS-SEARCH` gate:
- **Floors:** +2.07 mean floors (bootstrap 95% CI +1.26 to +2.89).
- **Paired runs:** 84 higher, 23 lower and 149 tied; exact McNemar p = 2.4 × 10⁻⁹.
- **Bosses:** Act 1 boss wins rose from 44% to 58%.
- **Runs:** no run cleared Act 3, and none won the Heart.
- **The new wall:** Act 2.

## Setup and provenance

- **Simulator.** Ironclad A20 in Spire Gym v1.2.8, revision `6062571f6023f14ba64276776e4a65f5967a0189`, a clean build in rules epoch `gym-1.2.4`. The runtime profile is `configs/neural/gym-1.2.8/runtime.json`. All runs are CPU only.
- **Run policy.** The emerald-repaired stage-2 policy, summary `a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc`.
- **Combat student S1.** Checkpoint `dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6`, training summary `2140e04d…`.
- **Search teachers.**
  - `current-v2` is the dataset teacher (32 samples per legal action).
  - The uncalibrated probe teachers are in `configs/neural/search-teacher-gym-1.2.4/teachers-probe.json`:
    - `onemove-10x-v2`: 320 samples, config sha `afd465f4…`;
    - `onemove-32x-v2`: 1,024 samples;
    - `tree-10x-v2`: 220 simulations per action.
  - Every teacher uses `resource-v2` scoring and native playouts of 80 steps.
  - Search starts from the Gym's public search root, which redraws hidden cards and enemy moves from public information. No teacher sees seeds, hidden RNG or draw order.
- **Code.**
  - Teacher mode for `recipe_eval_entry.py`: PR #162.
  - The hybrid combat player (`full_run_entry.py --search-player`, `--search-kinds`) and the `BOSS-SEARCH` gate: PR #163.
  - Design: `docs/superpowers/specs/2026-12-02-boss-time-search-design.md`.
  - Plan: `docs/superpowers/plans/2026-12-02-boss-time-search.md`.
- **Revisions.** Learner revisions, all clean:
  - `3cbdc9c`: the 1× and 10× probe arms;
  - `85ef1e8`: the `onemove-32x-v2` scaling point and both full-run arms;
  - `37659bc`: the reused S1 RS-256 baseline (`s1-rs256`, from stage 3).

## Probe: search headroom on boss states

**Cases.** The 251 boss and elite cases of the run-sourced panel RS-256 (manifest `0d421a32…`): 151 Act 1 bosses, 19 Act 2 bosses and 81 elites. They are states reached by the repaired policy with S1. Each case is played once from its pinned reset.

**Rule A (pre-registered).** Search headroom is MATERIAL if the best 10× teacher beats `current-v2` on boss cases by at least 10 points with paired p < 0.05.

| Player | Boss /170 | Act 1 boss /151 | Act 2 boss /19 | Elite /81 | CPU s per searched decision |
|---|---|---|---|---|---|
| S1 | 67 | 65 | 2 | 58 | — |
| `current-v2` (1×) | 55 | 54 | 1 | 52 | 0.17 |
| `onemove-10x-v2` | 85 | 84 | 1 | 63 | 1.75 |
| `onemove-10x-v2`, second seed | 92 | 91 | 1 | 64 | 1.73 |
| `onemove-32x-v2` | 92 | 90 | 2 | 62 | 5.6 |
| `tree-10x-v2` | 64 | 63 | 1 | 59 | 1.5 |

Paired exact McNemar tests on the boss cases:

| Comparison | Effect | Discordant cases | p |
|---|---|---|---|
| `onemove-10x-v2` against `current-v2` | +17.6 points | 31 and 1 | < 10⁻⁴ |
| Same, second seed | +21.8 points | 37 and 0 | < 10⁻⁴ |
| `onemove-10x-v2` against S1 | | 30 and 12 | 0.008 |
| Same, second seed | | 31 and 6 | < 10⁻⁴ |
| `current-v2` against S1 | | 11 and 23 | 0.058 |
| `tree-10x-v2` against `current-v2` | | 17 and 8 | 0.11 |

Rule A is MATERIAL, and the pre-registered replication with a second seed confirmed it.

**Readings:**
- On its own runs' states, S1 already matched or beat the teacher it was distilled from. That explains why more labels from the same teacher did not help in stage 3.
- The tree teacher at 10× did not significantly improve on `current-v2` (+5.3 points, p = 0.11) and stayed below S1 (64 against 67).
- The one-move gain levels off near 320 samples. At 1,024 samples it cost 3.3× as much and won the same number of boss cases (92) as the second 320-sample seed.

**Exhaust split (descriptive).** On boss cases whose deck holds an exhaust-engine card (81 cases), the 10× one-move lift over S1 was somewhat larger: +12 and +17 points, against +9 and +12 elsewhere. This fits random playouts under-crediting set-up cards that only pay off with more samples. The groups are small.

## Search at boss time: full runs

**Arms.** Both arms play `selection-256` (256 paired runs, research seed `2026120101`, 32 chunks of 8) with the pinned policy and S1. The hybrid arm adds:

```
--search-player teacher:onemove-10x-v2 --teachers configs/neural/search-teacher-gym-1.2.4/teachers-probe.json --search-kinds elite,boss
```

The S1-only arm reproduced the stage-3 replay of the same agent run for run (mean 19.41, all 256 floors equal). So without the new flags, play is unchanged.

**Gate `BOSS-SEARCH` (pre-registered).**
- **Pass rule.** PASS needs all three:
  - a mean paired floor difference of at least 1.0;
  - more runs higher than lower;
  - exact two-sided McNemar p < 0.05.
- **Ranking.** Runs are ranked by floors reached, then Heart victory.
- **Pins.**
  - The search config sha is pinned from the probe's recorded value, not from the arm under test.
  - Arm a (the hybrid) must carry the search marker on every chunk and every run row, and arm b (S1 only) on none.

| | S1 only | S1 + `onemove-10x-v2` on elites and bosses |
|---|---|---|
| Mean floors | 19.41 | **21.48** |
| Paired | | 84 higher, 23 lower, 149 tied; p = 2.4 × 10⁻⁹; +2.07 (CI +1.26 to +2.89) |
| Verdict | | **PASS** |
| Act 1 boss won | 97/221 (44%) | 135/233 (58%) |
| Act 1 elite won | 110/132 (83%) | 122/131 (93%) |
| Act 2 boss won | 2/31 (6%) | 6/49 (12%) |
| Act 2 elite won | 21/38 (55%) | 31/55 (56%) |
| Act 2 hallway won | 342/391 (87%) | 493/558 (88%) |
| Deaths in Act 1 (boss / elite / hallway) | 124 / 22 / 12 | 98 / 9 / 13 |
| Deaths in Act 2 (boss / elite / hallway) | 29 / 17 / 48 | 43 / 24 / 62 |
| Act 3 clears, Heart wins | 0, 0 | 0, 0 |
| Censored runs | 0 | 0 |
| CPU per run | 3 s | 71 s |

**Search volume.** The search teacher played 469 fights and searched 10,029 roots. There were 1,756 single-legal roots and 26 roots refused by the Gym's public search with documented classes, which played the fallback: 25 times "draw knowledge exceeds the exact model" and once "a nested card play holds an enemy target". Every move in the 282 boss and 187 elite fights was the teacher's: those fights hold no S1 (`policy`) roots, and all 2,114 hallway and 4 event fights were S1's.

**Readings:**
- The Act 1 gain in full runs (44% to 58% of boss fights) matches the probe's prediction from run-sourced states (56% and 60%).
- Elite losses in Act 1 fell from 22 to 9.
- More runs now reach Act 2, and Act 2 is where they die: 129 deaths, against 95 for S1 only. The S1-only Act 2 total includes one death outside a fight, which the table omits; each arm also has one such death in Act 1.
- The largest single killer in Act 2 is now hallway fights, which S1 still plays.
- The Act 2 boss is won only 12% of the time even with search.

## Caveats

- **Previously examined panels.** `selection-256` and RS-256 have been used many times. These comparisons are paired on fixed seeds, but neither is a fresh panel, and `final-512` was not played.
- **Single plays.** The probe played each case once per teacher. The second seed bounds the noise, but per-case outcomes are single samples.
- **Simulator only.** These are simulator results. RNG-001: the Gym owns its randomness, and its mapping from seeds to outcomes differs from the original game's. TIME-001: the Secret Portal's playtime requirement is assumed to be satisfied. Transfer to the original game was not evaluated.
- **Cost.** The hybrid costs about 24× the CPU of S1-only play per run. At about 71 CPU-seconds per run it is affordable for evaluation, but it is too slow to use as the combat player inside policy-gradient run training at stage-2 volumes.
