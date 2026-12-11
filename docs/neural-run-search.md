# RUN-SEARCH M1: run-policy PG with an elite/boss bonus, and search in the loop (rules epoch `gym-1.2.9`)

These are the results of RUN-SEARCH M1. The spec is `docs/superpowers/specs/2026-12-07-run-search-design.md` and the plan is `docs/superpowers/plans/2026-12-07-run-search.md`. The run ledger is `.superpowers/sdd/2026-12-07-run-search/progress.md` in the main checkout (local, not committed). The supervisor ledger and job records are in `~/scratch/spire-learn/run-search/`. Aggregates only.

All results come from the simulator. None is an original-game transfer claim.
- **RNG-001.** Gym seeds map to outcomes differently from original-game seeds.
- **TIME-001.** The simulator assumes the Secret Portal time requirement is met.

Every p-value on `selection-256` is "an operational threshold on a reused panel, descriptive after selection" (#2c). There is no overall error-rate claim.

## Summary

**M1 ended by the user's decision (2026-12-11) on a stage-B hold.** No candidate passed a gate, `final-512` was not played, and nothing deployed changes.

- **Stage A** (two run-policy PG arms, S1 combat, 4 rounds of 16,384 runs each):
  - Every round was accepted in both arms. On `selection-256` without search, A1 (floors) reached 19.87 mean floors and A2 (floors plus an elite/boss bonus) 20.48, against 19.21 for the round-0 import.
  - **Both arms FAILED the pre-registered RUN-SEARCH gate.** It is played with search against the search baseline (21.32).
    - A2: +1.30 floors (threshold met), p = 0.073 (needed < 0.025), Act 3 in 11/256 (needed 13).
    - A1: +0.73 floors, p = 0.27, Act 3 in 9/256.
  - Both arms passed the Act 1 boss criterion (0.61 and 0.63 against a 0.53 threshold). Both beat the baseline on every measure, but not by the pre-registered margin.
- **Stage B** (search in the loop, the `b-wins` reward, 3 rounds of 8,192 runs planned):
  - Round 1 completed. Its diagnostic selection gave 19.37 mean floors (+0.16 over round 0).
  - Round 2 stopped after 15 of 32 chunks: two chunks exceeded the 4,200 s timeout `T_B`, and a second failure halts a round.
  - The user closed M1 rather than raise `T_B` and replay the round. There is no B gate.
- **The recurring operational failure: chunk timeouts sized on the untrained policy.**
  - Twice, an improving policy played longer runs under search than the policy the timeouts were sized on: the A1 gate arm (780 s, then raised to 3,600 s by ruling) and stage-B round 2 (4,200 s).
  - Rollout costs also rose with policy strength: stage B's smoke measured 62.7 CPU-s per run, its round 1 cost 68.5, and that exhausted its lane reservation. The round was extended by ruling.
  - Future designs should size per-run limits, or rescale timeouts from the current policy's measured walls each round.
- **Spend.** 351.2 core-h reconciled, against a cap of 700 that was raised once to 750 (C1, stage B round 2's funding check).

## Identity

- **Simulator.** Spire Gym v1.2.9, commit `7130cd19d52d5af6d19c87ed84bf268258029173`, clean, rules epoch `gym-1.2.9`.
- **Learner.** Every container job ran at `G_RUN` = `3319f3d52e72fe22d3188bb190afeba5327778a5` (PR #197) in the clean detached checkout `spire-learn-gated`. After PR #198 and PR #199, the host step generator ran from a separate detached checkout. Container and admission commands kept calling `G_RUN`'s scripts, and every job's learner revision is `G_RUN`.
- **Pins.**
  - The round-0 policy is the imported stage-2 policy `PSHA` = `fa3ba784…4f39`.
  - Combat is the S1 student `S1CK` = `b67d1cd7…45da`, frozen.
  - The search teacher is `teacher:onemove-10x-v2` with `SCFG` = `afd465f4c5b70b0e40eb0d334b5f12d0a320ff5eed46d07315303843058f6039` (teachers `68443fc4…f75`), on elite and boss fights.
- **Configs.** `configs/neural/run-decisions/run-search-{a1,a2,b-floors,b-wins,smoke}.toml`. They are the stage-2 PG config with only `reward` and `rollout_runs` changed: lr 1e-4, 3 epochs, clip 0.2, KL 0.05, seed base 20261202.
- **Seeds.** Rollouts 2026120201; `selection-256` 2026120101; `final-512` 2026120301 (not played).

## Prerequisites

| Item | PR |
| --- | --- |
| CPU supervisor and ledger (`cpu_budget.py`) | #187, #188, #189 |
| Boss-row check (`boss_rows_check.py`) | #190 |
| Training holds | #191 |
| Rollout truncation | #192 |
| Native registry and verified run policies | #193 |
| `admit-batch` and native qualification | #194 |
| Public win counters, `floors+wins-v1` reward | #195 |
| Admitted arms, RUN-SEARCH gates, pinned round acceptance | #196 |
| PG hold lift, configs, step generator, P11 replay | #197 |
| Search-chunk timeout ruling, resumable reopen | #198 |
| Exhausted B round extension, rounds 2–3 at 1.15 × measured cost | #199 |

- **Native qualification.** PASS at `0125d75`.
- **Boss-row verdict.** TRAINED: there are no untrained act-boss rows. Live coverage is Automaton 6,014, Champ 6,705 and Collector 6,381. `boss-init` was skipped.

## Smoke and determinism

- **Gated selectors at `G_RUN`.** All five pass: pg 8, v4 7, repair 5, repin-129-gym 3, repin-129-censor 6.
- **P11 replay.** PASS. `r0-sel` and `base-search` played at `G_RUN` equal the archived re-baseline arms `s1` and `s1-search` on 256 of 256 (index, seed) pairs each. The compared fields are floors, terminal reason and censor fields. Both archives' provenance was checked: learner `0fc27ef`, Gym `7130cd1`, `PSHA`, `S1CK`, and search role.
- **Smoke A.**
  - Rollout: c_A = 2.18 CPU-s/run over 256 runs. 1 run was censored (`fight_cap`, 0.26% of rows masked).
  - Update: `floors+wins-v1`, 8,871 decisions; KL 0.002–0.003, clip 0.024–0.038, explained variance 0.25 → 0.29.
  - The 8-run play exited 0.
- **Smoke B.** c_B = 62.65 CPU-s/run, w_B = 2,055 s, T_B = 4,200 s, 0 censored.

## Stage A rounds

Each round, the arm played its rollout batch, then a PG update and a 256-run argmax selection without search. Round acceptance (S2-ROUND) compared each selection against the previous accepted round and against round 0. Round 9's rollouts were shared.

| Round | A1 rollout mean | A1 selection | A1 vs round 0 | A2 rollout mean | A2 selection | A2 vs round 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 (shared rollouts) | 17.92 | 19.63 | +0.42 | 17.92 | 19.65 | +0.43 |
| 10 | 18.03 | 19.91 | +0.70 | 18.09 | 20.19 | +0.98 |
| 11 | 18.29 | 19.61 | +0.39 | 18.28 | 20.32 | +1.10 |
| 12 | 18.59 | 19.87 | +0.66 | 18.63 | 20.48 | +1.27 |

- **Acceptance.** Every round was accepted in both arms, with 0 censored selection runs.
- **A1 round 11** was accepted at −0.30 against round 10. That is within the S2-ROUND tolerance, and the round-0 comparison held at +0.39.
- **Rollout censors** (all `fight_cap`): r9 7; A1 5, 5, 9; A2 7, 9, 10. All are well under the 328 stop.
- **Rollout cost.** Round 9: 2.45 CPU-s/run, 11.1 core-h.

## Stage-A gates (RUN-SEARCH, alpha 0.025)

Each candidate (round 12) played `selection-256` with search on elites and bosses. It was paired against `base-search`, the imported policy with the same search: 21.32 mean floors, Act 3 in 5/256, Act 1 boss 135/233 = 0.579.

| Criterion | A1 | A2 | Threshold |
| --- | --- | --- | --- |
| Mean floors (candidate / baseline) | 22.05 / 21.32 | 22.62 / 21.32 | — |
| Mean floor difference | +0.73 (sum 188) | +1.30 | ≥ +1.0 |
| Signs (higher / lower / ties) | 76 / 62 / 118 | 80 / 58 / 118 | — |
| Exact sign test p | 0.268 | 0.0735 | < 0.025 |
| Act 3 reached | 9 / 256 | 11 / 256 | ≥ 13 |
| Act 1 boss won / entered | 144 / 237 = 0.608 | 149 / 237 = 0.629 | ≥ 0.53 |
| Censored (candidate − baseline) | 0 | 0 | STOP at ≥ 3 |
| **Verdict** | **FAIL** | **FAIL** | |

**Act 2 boss wins** (won / fought; descriptive):

| Act 2 boss | A1 gate | A2 gate | Baseline (`base-search`) |
| --- | --- | --- | --- |
| Bronze Automaton | 5 / 26 | 3 / 25 | 3 / 24 |
| The Champ | 2 / 10 | 7 / 21 | 1 / 15 |
| The Collector | 2 / 9 | 1 / 7 | 1 / 7 |

**The A1 gate arm needed two attempts.**
- In the first attempt (`a1-gate`), chunk `c-007` timed out at the 780 s search-chunk timeout. It was not a hang: one run was still playing Act 2 under search.
- By the user's ruling of 2026-12-10 (PR #198), the search selection and final chunk timeout became 3,600 s, and the arm was replayed in full as `a1-gate-2`. Its slowest chunk took 806 s.
- Gate statistics were unchanged and had not been played before the ruling.

Both arms failed, so the plan routed to stage B. Its reward follows the higher gate mean, A2's, so stage B used `b-wins` (`floors+wins-v1`).

## Stage B (search in the loop)

- **Funding.**
  - Round 1 passed at 700: 633.1 core-h needed, at c_B = 62.65.
  - Round 2 used `c = 1.15 × c_meas` (PR #199): c_meas = 68.13, c = 78.35, R_B = 196.1. It needed 702.6, so it took C1's one-time raise to 750.
- **Round 1 (k = 9).**
  - Lane `b-r9` exhausted its reservation, 158.1 core-h sized at c_B, after 31 of 32 chunks. The real rate was 68.49 CPU-s/run.
  - By the user's ruling of 2026-12-11 (PR #199), the lane was extended to 170.99 core-h, and only the missing chunk was played.
  - Rollouts: 8,192 runs, 19.29 mean floors, 0 censored.
  - The update `b-u9` and its diagnostic selection gave 19.37 mean floors, +0.16 over round 0's 19.21.
- **Round 2 (k = 10).**
  - Lane `b-r10` stopped with exit 1. Chunks `c-009` and `c-013` both timed out at T_B = 4,200 s. That is a second failure; the spare covers one.
  - Completed chunks took 1,947–3,008 s; round 1's slowest was 2,716 s.
  - 15 chunks succeeded, with a partial rollout mean of 19.73. 16 were not started.
  - The user closed M1 here (2026-12-11), with no B gate and no `final-512`.

This is reported as "this search-in-the-loop configuration did not complete". It is not an isolated effect of search-played fights. B also differed in rounds, sample size and return.

## `final-512`

Not played. M1 ended on a hold before Task 16.

## `selection-256` queries in M1

The panel has been used before: stage 1, stage 2 (round selection), stage 3, boss-time search, and the gym-1.2.9 re-baseline arms `s1` and `s1-search`. `final-512` was last played report-only in the re-baseline (19.07). M1 queried `selection-256` with these arms:

| Arm | Use | Mean floors |
| --- | --- | ---: |
| `r0-sel` | Round-0 baseline (P11 replay) | 19.21 |
| `base-search` | Search baseline (P11 replay) | 21.32 |
| `a1-s9` … `a1-s12` | A1 round acceptance | 19.63 / 19.91 / 19.61 / 19.87 |
| `a2-s9` … `a2-s12` | A2 round acceptance | 19.65 / 20.19 / 20.32 / 20.48 |
| `a1-gate` | A1 gate arm, attempt 1; timed out after 11 chunks, not admitted | — |
| `a1-gate-2` | A1 gate arm | 22.05 |
| `a2-gate` | A2 gate arm | 22.62 |
| `b-s9` | B round-1 diagnostic | 19.37 |

## Budget (core-h)

Reservations come from spec §8, with the rulings of 2026-12-10 and 2026-12-11. The expected bases were 3.75 CPU-s per S1 rollout run and 69 per search run. Measured: 2.2–2.45 and 62.7–73.

| Lane(s) | Reserved | Reconciled |
| --- | ---: | ---: |
| Prerequisite lanes (boss-check, native-qual, pre-gated, gated-t8) | — | 0.05 |
| `checks` | 6 | 0.46 |
| `r0-sel` | 1.5 | 0.31 |
| `base-search` | 7.5 | 5.20 |
| `smoke-a` + `smoke-a-play` | 4 + 0.93 | 0.17 |
| `r9` (shared rollouts) | 24 | 11.13 |
| A1 rollouts r10–r12 | 3 × 24 | 33.17 |
| A2 rollouts r10–r12 | 3 × 24 | 33.42 |
| A1 + A2 updates (8) | 8 × 4 | 3.92 |
| A1 + A2 selections (8) | 8 × 1.5 | 2.58 |
| `a1-gate` (timed out, then closed) | 7.5 | 2.16 |
| `a1-gate-2`, `a2-gate` | 16 + 16 | 11.72 |
| `smoke-b` | 11 | 4.46 |
| `b-r9` | 158.12 → 170.99 | 155.04 |
| `b-u9`, `b-s9` | 2.5 + 1.5 | 0.60 |
| `b-r10` | 196.13 | 86.77 |
| `b-gate`, `final-cand` (ring-fenced, unused) | 16 + 22 | 0 |
| **Total** | | **351.2** |

The cap was 700, raised once to 750. No RS-C2 overrun occurred. Timed-out jobs were charged their measured CPU.

## Caveats

- Simulator only; RNG-001 and TIME-001 apply.
- The #2c wording applies to every `selection-256` statistic above.
- Rule D is UNCONFIRMED (M0).
- The floor and win heads are stale, and the Champ and Collector rows are PG-stale.
- "0 fault censors" refers to the lanes above. No Capacity or `issued_combat_cards` censor occurred.
