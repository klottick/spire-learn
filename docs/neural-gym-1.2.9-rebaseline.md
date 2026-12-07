# Gym v1.2.9 re-baseline (rules epoch `gym-1.2.9`)

These are the results of Tasks 6 and 7 of `docs/superpowers/plans/2026-12-04-gym-1.2.9-repin.md`: the `selection-256` arms, and the stage-2 policy on its training distribution and on `final-512` (see "Stage-2 policy" below). All results come from the simulator; none is an original-game transfer claim. Two qualifications apply as in earlier baselines:
- **RNG-001.** Gym seeds map to outcomes differently from original-game seeds.
- **TIME-001.** The simulator assumes the Secret Portal time requirement is met.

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
| Fights won / entered, Act 1 hallway | 1502 / 1516 | 1522 / 1537 |
| Act 1 event | 1 / 1 | 1 / 1 |
| Act 1 elite | 110 / 132 | 122 / 131 |
| Act 1 boss | 97 / 221 (44%) | 135 / 233 (58%) |
| Act 2 hallway | 335 / 381 | 480 / 546 |
| Act 2 event | 2 / 5 | 4 / 7 |
| Act 2 elite | 17 / 36 | 31 / 54 |
| Act 2 boss | 0 / 29 | 5 / 46 (11%) |
| Act 3 hallway | none entered | 12 / 16 |
| Act 3 elite | none entered | 1 / 2 |
| Deaths by act (1 / 2 / 3) | 159 / 97 / 0 | 121 / 130 / 5 |
| Censored runs | 0 | 0 |
| Entry CPU per run | 2.9 s | 68.7 s |
| Counted container CPU (saved poller charge) | 0.35 core-h | 5.07 core-h |
| Summed chunk wall time | 0.05 h | 1.34 h |

Fight rows count victories per fight entered. An escaped fight counts as entered and not won.

**Deaths by act and kind.**
- `s1`: Act 1: 124 boss, 22 elite, 12 hallway. Act 2: 45 hallway, 29 boss, 19 elite, 3 event.
- `s1-search`: Act 1: 98 boss, 9 elite, 13 hallway. Act 2: 63 hallway, 41 boss, 23 elite, 3 event. Act 3: 4 hallway, 1 elite.
- Deaths with no matching fight record: two in `s1` (one in Act 1, one in Act 2) and one in `s1-search` (Act 1).

**Censors and refusals.**
- **Censors:** none. No fight in either arm hit a Capacity or `issued_combat_cards` censor.
- **`s1-search` root refusals:** 26, all played by the v1.2.8 public fallback (`public_root_refusal`). The Gym refusal classes are "draw knowledge exceeds the exact model" (25) and "a nested card play holds an enemy target" (1).
- **Ordinary branch refusals** (`branch_refusals`, refused search branches inside an otherwise searched root): 0 in `s1` and 20 in `s1-search`.
- **Branch Capacity/bound refusals** (`s1_branch_refusal`, a branch fault that refuses the whole root): 0, so no root fell back to S1.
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

What matched, for the `s1` arm only:
- the seed join;
- the shared-field projections of every Act 1 fight row (encounter, kind, floor, outcome and resource fields);
- the Act 1 policy decision prefixes;
- the projected run rows for runs that died in Act 1 on v1.2.8.

The fight projection carries no combat action trace, so this shows matching Act 1 outcomes and non-combat decisions, not action-by-action equivalence in combat. `s1-search` was not compared.

The Act 1 boss assignment was checked separately. The old public Act 1 policy `record.boss` matches the new `act_bosses["1"]` on 256 / 256 runs.

## Act bosses

`act_boss_report.py`, `--act2-mode presence --min-n 30`, over the explicit chunk lists of both arms. Both arms record one Gym revision (`7130cd19…`) and one rules epoch (`gym-1.2.9`).

**ACT2-MIX.** Both arms are **PRESENCE-PASS**: all three Act 2 bosses appear among each arm's Act 2 survivors. This rules out Automaton-only assignment in these samples, which is the `spire-dww` symptom. It does not measure the assignment distribution.

| Act 2 boss | `s1` assigned (share) | `s1-search` assigned (share) |
| --- | --- | --- |
| Bronze Automaton | 40 (41%) | 54 (40%) |
| The Champ | 35 (36%) | 50 (37%) |
| The Collector | 22 (23%) | 31 (23%) |
| Runs reaching Act 2 | 97 | 135 |

These shares are survivor-conditioned: a run only reaches Act 2 by surviving Act 1. On their own they can establish neither an assignment skew nor the underlying distribution, and nothing was filed. The distribution test belongs to the 4,096-run rollout (Task 7).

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
- Boss assignment agrees on every shared seed: 256 / 256 in Act 1, and 83 / 83 on the Act 2 seeds both arms reached. That shows consistent assignment on those subsets only.
- On the paired Act 1 first-boss fight (219 pairs), only `s1-search` won 47 and only `s1` won 13; McNemar p = 1.2e-5.

This comparison is descriptive. The paired BOSS-SEARCH gate stays deferred.

## Stage-2 policy (Task 7)

Both lanes ran at the same `G_RUN`, with the same imported S1 and stage-2 policy (`PSHA` checked), at 8 CPUs, without `--record-replay` and with no PG update.

- **Rollout `stage2-r40`.**
  - Panel `stage2-train`, round 40 (panel identity `fb6130d8…`), seed `2026120201`. Round 40 is an unused seed-ordinal round.
  - 16 chunks × 256 runs, indices 0–4095, with sampled non-combat play (`sample=on`).
- **`final512-repaired`.**
  - Panel `final-512` (panel identity `945005dc…`), seed `2026120301`.
  - 64 chunks × 8 runs, with argmax play.
  - This is the repaired policy's first play on `final-512`. It is played once and is **report-only**.

| | `stage2-r40` (sampled) | `final512-repaired` (argmax, report-only) |
| --- | --- | --- |
| Runs | 4,096 | 512 |
| Mean floors (median) | **17.81** (16) | **19.07** (16) |
| Act 1 boss cleared (reached Act 2) | 1,323 (32.3%) | 191 (37.3%) |
| Act 2 boss cleared (reached Act 3) | 25 (0.6%) | 4 (0.8%) |
| Wins | 0 | 0 |
| Act 1 boss fights won / entered | 1,323 / 3,291 | 191 / 435 |
| Act 1 elite | 1,938 / 2,400 | 222 / 268 |
| Act 1 hallway | 23,746 / 24,144 | 2,997 / 3,040 |
| Act 1 event | 165 / 192 | 2 / 2 |
| Act 2 boss | 25 / 267 (9.4%) | 4 / 60 (6.7%) |
| Act 2 elite | 182 / 436 | 28 / 60 |
| Act 2 hallway | 4,184 / 4,987 | 665 / 770 |
| Act 2 event | 56 / 81 | 5 / 10 |
| Act 3 boss; elite; hallway; event | 0 / 1; 1 / 8; 60 / 75; 4 / 6 | none; 0 / 1; 5 / 8; none |
| Censored runs | 5 (0.12%), all `fight_cap` | 0 |
| Capacity / `issued_combat_cards` censors | 0 | 0 |
| Entry CPU per run | 2.1 s | 2.9 s |
| Counted container CPU (saved poller charge) | 2.48 core-h | 0.66 core-h |
| Summed chunk wall time | 0.31 h | 0.09 h |

Fight rows count victories per fight entered. Escapes and censored fights count as entered and not won.

**Censors and PG.**
- The rollout's 5 censored runs are all the existing per-fight `fight_cap` censor (4 Act 1 hallway fights, 1 Act 2 hallway fight). That is 0.12% of runs, well under PG's 2% cap.
- No run was fault-censored, so no trajectory would be refused for Ruling 2. For comparison, v1.2.8 saw 3 `issued_combat_cards` faults in about 136k runs.
- PG updates stay held in `gym-1.2.9` until the training plan.

**ACT2-MIX, distribution mode on the rollout: PASS.**
- Command: `act_boss_report.py --act2-mode distribution --min-n 1000` over the 16 explicit chunks.
- 1,323 runs reached Act 2: Bronze Automaton 423 (32.0%), The Champ 442 (33.4%), The Collector 458 (34.6%). χ² = 1.39, p = 0.50 against uniform.
- Among the 1,323 rollout survivors, the three shares passed the pre-specified distribution gate. That is distribution-level evidence on survivors, not on the assignment process for every seed.
- The counts are still conditioned on clearing Act 1.

`final-512` is **PRESENCE-PASS** (`--act2-mode presence --min-n 30`; n = 191: 67 / 61 / 63).

**Per-boss results.** Each cell is fights / losses / settled win share (95% CI); "assigned" counts runs whose act boss was that boss.

| Act | Boss | `stage2-r40` assigned | `stage2-r40` | `final-512` assigned | `final-512` |
| --- | --- | --- | --- | --- | --- |
| 1 | Guardian | 1,379 | 1,137 / 720 / 0.37 (0.34–0.40) | 167 | 141 / 85 / 0.40 (0.32–0.48) |
| 1 | Hexaghost | 1,394 | 1,088 / 651 / 0.40 (0.37–0.43) | 176 | 152 / 79 / 0.48 (0.40–0.56) |
| 1 | Slime Boss | 1,323 | 1,066 / 597 / 0.44 (0.41–0.47) | 169 | 142 / 80 / 0.44 (0.35–0.52) |
| 2 | Bronze Automaton | 423 | 87 / 82 / 0.06 (0.02–0.13) | 67 | 23 / 22 / 0.04 (0.00–0.22) |
| 2 | The Champ | 442 | 94 / 85 / 0.10 (0.04–0.17) | 61 | 13 / 12 / 0.08 (0.00–0.36) |
| 2 | The Collector | 458 | 86 / 75 / 0.13 (0.07–0.22) | 63 | 24 / 22 / 0.08 (0.01–0.27) |
| 3 | Awakened One | 9 | no fights | 3 | no fights |
| 3 | Donu and Deca | 12 | 1 / 1 / 0.00 (0.00–0.98) | — | — |
| 3 | Time Eater | 4 | no fights | 1 | no fights |

**Orientation only.** The nearest historical `final-512` figure is 19.09 floors. That was round 8 (`edd65bf5…`, the *unrepaired* parent policy) at `da20c55` on v1.2.8, epoch `gym-1.2.4`. It is a different policy in a different epoch and is not paired.

## Artifacts (local, not committed)

Under `artifacts/development/neural-combat/full-run/gym-1.2.9/`:
- `s1/chunk-{0..31}/run` and `s1-search/chunk-{0..31}/run`;
- `determinism.json`;
- `act-boss-report.json`. The per-boss seed lists are under `arms.<arm>.acts.<act>.seeds`.
- `stage2-r40/chunk-{0..15}/run`, `final512-repaired/chunk-{0..63}/run`, `stage2-r40-act-boss.json` and `final512-act-boss.json`.

The controller logs, CPU ledger and the descriptive stats script are in `~/scratch/spire-learn/repin-129/`.

**Budget notes.**
- **Accounting rule.** CPU was counted by the plan's host poller at 5 s intervals. The "counted container CPU" figures are the poller's saved charges (`spend.json`). Controller ruling T6-C1 sets the charges:
  - a finished, polled container: its last poll plus the unobserved tail × quota;
  - an unpolled container: elapsed × quota;
  - a running container: its last poll plus 60 s × quota.
- **Earlier lanes.** Ruling T6-C2 charges the earlier lanes (Task 1 and Task 4, including the `G_RUN` reruns) at their combined 2 core-h reservation.
- **The `s1` charge.** The saved `s1` charge is 1,251 CPU-s. The arm log's last line printed a snapshot of 1,707 CPU-s (0.47 core-h), taken while the last chunk was still charged at the running rule. Both are below the 2 core-h reservation.
- **Paused arm.** The `s1` arm was paused once by the controller after chunk 5, because chunks finished in about 4 s. That speed was verified as genuine, and the arm resumed at chunk 6 on the same revision; no chunk was killed.
