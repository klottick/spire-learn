# Gym v1.2.9 re-baseline (rules epoch `gym-1.2.9`)

These are the results of Task 6 of `docs/superpowers/plans/2026-12-04-gym-1.2.9-repin.md`. Task 7 (the stage-2 rollout and `final-512`) is reported separately. All results come from the simulator; none is an original-game transfer claim. RNG-001 and TIME-001 qualifications apply as in earlier baselines.

## Identity

- **Gym.** v1.2.9, commit `7130cd19d52d5af6d19c87ed84bf268258029173`. Wheel `5e2f9d76…`, `.so` `0fb0e359…`, `dirty=false`. Rules: Standard v10, M10/Gym66 v7.
- **Learner.** `G_RUN` = `0fc27ef2f8505b84cc54e1f75fb00ed5e4b430ff` (the merge of PR #180), clean detached gated checkout, for every chunk.
- **Imported artifacts (Ruling 1).**
  - S1: `epoch-import/gym-1.2.9/s1`, checkpoint `b67d1cd7…`.
  - Stage-2 policy: `epoch-import/gym-1.2.9/stage2-policy`, summary `fa3ba784…` (`PSHA`). Its `summary.json` SHA was checked against `PSHA` before each arm.
- **Panel.** `selection-256` (panel identity `9b3679cf…`), seed `2026120101`, indices 0–255. Ironclad A20, experienced creation, full Neow. Compact view `standard-combat-compact-v1`, turn cap 500.
- **Gated reruns at `G_RUN`.**
  - `--repin-129-gym` passed: 3 tests, 390 s, no skips.
  - `--repin-129-censor` passed: 6 tests, no skips.
  - The dense-Run selector was not rerun. The compact bridge refuses a narrower dense view, so the user ruling accepts simulated tests plus probe (d) instead (Task 4).

## Arms

There are two arms of 32 chunks × 8 runs, run serially at 8 CPUs and 24 GB, without `--record-replay`.

| | `s1` | `s1-search` |
| --- | --- | --- |
| Combat | S1 | S1, with `onemove-10x-v2` search at elites and bosses |
| Mean floors (median) | **19.21** (16) | **21.32** (20) |
| Runs reaching Act 2 / Act 3 | 97 / 0 | 135 / 5 |
| Wins | 0 | 0 |
| Act 1 elites won | 110 / 132 | 122 / 131 |
| Act 2 elites won | 17 / 36 | 31 / 54 |
| Act 1 bosses won | 97 / 221 (44%) | 135 / 233 (58%) |
| Act 2 bosses won | 0 / 29 | 5 / 46 (11%) |
| Deaths by act (1 / 2 / 3) | 159 / 97 / 0 | 121 / 130 / 5 |
| Censored runs | 0 | 0 |
| Entry CPU per run | 2.9 s | 68.7 s |
| Counted container CPU | 0.35 core-h | 5.07 core-h |
| Summed chunk wall time | 0.05 h | 1.34 h |

**Deaths by act and kind.**
- `s1`: Act 1: 124 boss, 22 elite, 12 hallway. Act 2: 45 hallway, 29 boss, 19 elite, 3 event.
- `s1-search`: Act 1: 98 boss, 9 elite, 13 hallway. Act 2: 63 hallway, 41 boss, 23 elite, 3 event. Act 3: 4 hallway, 1 elite.
- Deaths with no matching fight record: two in `s1` (one in Act 1, one in Act 2) and one in `s1-search` (Act 1).

**Censors and refusals.**
- **Censors:** none. No fight in either arm hit a Capacity or `issued_combat_cards` censor.
- **`s1-search` root refusals:** 26, all played by the v1.2.8 public fallback (`public_root_refusal`). The Gym refusal classes are "draw knowledge exceeds the exact model" (25) and "a nested card play holds an enemy target" (1).
- **Branch Capacity/bound refusals** (`s1_branch_refusal`): 0, so no root fell back to S1.
- **Searched fights:** 466.

**v1.2.8 orientation only (not paired, different epoch):**
- Floors were 19.41 (`s1`) and 21.48 (`s1-search`).
- Act 2 boss wins were 6% and 12%, all against Bronze Automaton.

The new floors are within about 0.2 of those.

## Determinism (Act 1)

`repin_determinism.py` compared the v1.2.8 `s1` arm (`full-run/boss-search/s1`) with the v1.2.9 `s1` arm.

The verdict is **PASS**:
- 256 runs compared, 0 mismatches.
- No old runs excluded.
- No new censors.
- The join is complete: 256 scheduled, 256 pairs on each side, nothing missing or extra.

Under the imported weights, Act 1 play is identical across the pin. The schedule, seeds, fight sequences and policy decision streams all match, and Act 1 boss assignment matches too.

## Act bosses

`act_boss_report.py`, `--act2-mode presence --min-n 30`, over the explicit chunk lists of both arms. Both arms record one Gym revision (`7130cd19…`) and one rules epoch (`gym-1.2.9`).

**ACT2-MIX.** Both arms are **PRESENCE-PASS**: all three Act 2 bosses appear, so the always-Automaton bug (Gym `spire-dww`) is gone.

| Act 2 boss | `s1` assigned (share) | `s1-search` assigned (share) |
| --- | --- | --- |
| Bronze Automaton | 40 (41%) | 54 (40%) |
| The Champ | 35 (36%) | 50 (37%) |
| The Collector | 22 (23%) | 31 (23%) |
| Runs reaching Act 2 | 97 | 135 |

These shares are survivor-conditioned: a run only reaches Act 2 by surviving Act 1. They are not evidence of a Gym skew, and nothing was filed. The distribution test belongs to the 4,096-run rollout (Task 7).

**Per-boss results.** Each cell is fights / losses / settled win share (95% CI); "assigned" counts runs whose act boss was that boss.

| Act | Boss | Assigned | `s1` | `s1-search` |
| --- | --- | --- | --- | --- |
| 1 | Guardian | 77 | 65 / 40 / 0.38 (0.27–0.51) | 72 / 32 / 0.56 (0.43–0.67) |
| 1 | Hexaghost | 104 | 91 / 51 / 0.44 (0.34–0.55) | 97 / 42 / 0.57 (0.46–0.67) |
| 1 | Slime Boss | 75 | 65 / 33 / 0.49 (0.37–0.62) | 64 / 24 / 0.63 (0.50–0.74) |
| 2 | Bronze Automaton | 40 / 54 | 16 / 16 / 0.00 (0.00–0.21) | 24 / 21 / 0.13 (0.03–0.32) |
| 2 | The Champ | 35 / 50 | 8 / 8 / 0.00 (0.00–0.37) | 15 / 14 / 0.07 (0.00–0.32) |
| 2 | The Collector | 22 / 31 | 5 / 5 / 0.00 (0.00–0.52) | 7 / 6 / 0.14 (0.00–0.58) |
| 3 | Time Eater | — / 5 | — | assigned 5, no fights reached |

**Cross-arm comparison (descriptive).**
- Boss assignment agrees on every shared seed: 256 / 256 in Act 1, 83 / 83 in Act 2.
- On the paired Act 1 first-boss fight (219 pairs), only `s1-search` won 47 and only `s1` won 13; McNemar p = 1.2e-5.

This comparison is descriptive. The paired BOSS-SEARCH gate stays deferred.

## Artifacts (local, not committed)

Under `artifacts/development/neural-combat/full-run/gym-1.2.9/`:
- `s1/chunk-{0..31}/run` and `s1-search/chunk-{0..31}/run`;
- `determinism.json`;
- `act-boss-report.json`.

The controller logs, CPU ledger and the descriptive stats script are in `~/scratch/spire-learn/repin-129/`.

**Budget notes.**
- **Accounting rule.** CPU was counted by the plan's host poller at 5 s intervals. Controller ruling T6-C1: a finished container is charged its last poll plus the unobserved tail × quota.
- **Paused arm.** The `s1` arm was paused once by the controller after chunk 5, because chunks finished in about 4 s. That speed was verified as genuine, and the arm resumed at chunk 6 on the same revision; no chunk was killed.
