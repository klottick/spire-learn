# RUN-SEARCH M1: run-policy PG with an elite/boss bonus, and search in the loop (rules epoch `gym-1.2.9`)

These are the results of RUN-SEARCH M1. The spec is `docs/superpowers/specs/2026-12-07-run-search-design.md` and the plan is `docs/superpowers/plans/2026-12-07-run-search.md`. The run ledger is `.superpowers/sdd/2026-12-07-run-search/progress.md` in the main checkout (local, not committed). The supervisor ledger and job records are in `~/scratch/spire-learn/run-search/`. Aggregates only.

All results come from the simulator. None is an original-game transfer claim.
- **RNG-001.** Gym seeds map to outcomes differently from original-game seeds.
- **TIME-001.** The simulator assumes the Secret Portal time requirement is met.

Every p-value on `selection-256` is "an operational threshold on a reused panel, descriptive after selection" (#2c). There is no overall error-rate claim.

## Summary

**M1 ended by the user's decision (2026-12-11) on a stage-B hold.** No candidate passed the RUN-SEARCH gate (every S2-ROUND round acceptance passed), `final-512` was not played, and nothing deployed changes.

- **Stage A** (two run-policy PG arms, S1 combat, 4 rounds of 16,384 runs each):
  - Every round was accepted in both arms. On `selection-256` without search, A1 (floors) reached 19.87 mean floors and A2 (floors plus an elite/boss bonus) 20.48, against 19.21 for the round-0 import.
  - **Neither candidate passed the pre-registered RUN-SEARCH gate.** It is played with search against the search baseline (21.32).
    - A2: +1.30 floors (threshold met), p = 0.073 (needed < 0.025), Act 3 in 11/256 (needed 13).
    - A1: +0.73 floors, p = 0.27, Act 3 in 9/256.
  - Both arms passed the Act 1 boss criterion (0.61 and 0.63 against a 0.53 threshold). Both were ahead of the baseline in mean floors, Act 3 reach and Act 1 boss win rate. Censors and Heart wins were tied, at zero. Neither was ahead by the pre-registered margin.
- **Stage B** (search in the loop, the `b-wins` reward, 3 rounds of 8,192 runs planned):
  - Round 1 completed. Its diagnostic selection (S1 only, no search) gave 19.37 mean floors (+0.16 over round 0).
  - Round 2 stopped after 15 of 32 chunks: two chunks exceeded the 4,200 s timeout `T_B`, and a second failure halts a round.
  - The user closed M1 rather than raise `T_B` and replay the round. There is no B gate.
- **The recurring operational failure: limits sized on earlier policies' measurements.**
  - **The A1 gate arm.** Its 780 s search-chunk timeout was sized on the round-0 import's re-baseline walls (max 301 s). A1's round-12 policy had a chunk still playing Act 2 under search at 780 s. The timeout was raised to 3,600 s by ruling.
  - **Stage-B round 2.** Its chunk timeout `T_B` = 4,200 s was derived from the B smoke, played by the round-0 policy. Two chunks under the round-1 policy exceeded it.
  - **Stage-B round 1's reservation.** It was sized at the smoke's 62.65 CPU-s per run, but its first 31 chunks cost 68.49 (the completed round: 68.13). That exhausted the lane at its last chunk, and the round was extended by ruling.
  - These limits failed on later policies' runs. Whether policy strength caused the longer, costlier runs is not separately established.
  - Future designs should use per-run limits, or rescale timeouts and reservations each round from the current policy's measured walls and rates.
- **Spend.** 351.2 core-h reconciled, against a cap of 700 that was raised once to 750 (C1, stage B round 2's funding check).

## Identity

- **Simulator.** Spire Gym v1.2.9, commit `7130cd19d52d5af6d19c87ed84bf268258029173`, clean, rules epoch `gym-1.2.9`.
- **Learner.**
  - **M1 execution (Task 11 onward).** Every container job ran at `G_RUN` = `3319f3d52e72fe22d3188bb190afeba5327778a5` (PR #197) in the clean detached checkout `spire-learn-gated`. This covers the selectors, arms, rollouts, updates, gates and stage B. After PR #198 and PR #199, the host step generator ran from a separate detached checkout. Container and admission commands kept calling `G_RUN`'s scripts, and every M1 job's learner revision is `G_RUN`.
  - **Prerequisite jobs ran at earlier revisions.**
    - The boss-row check ran at `cd2e78a`.
    - The native qualification ran at `G_Q` = `0125d75`.
    - The per-task gated selectors (lanes `pre-gated` and `gated-t8`) ran at their tasks' branch heads.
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

- **Sources.** Rollout and selection means and the censor counts are aggregated from each lane's `runs.jsonl`. Acceptance deltas come from `$FR/gates/<arm>-r<k>-acceptance.json`.
- **Acceptance.** Every round was accepted in both arms, with 0 censored selection runs.
- **A1 round 11** was accepted at −0.30 against round 10. That is within the S2-ROUND tolerance, and the round-0 comparison held at +0.39.
- **Rollout censors** (all `fight_cap`): r9 7; A1 5, 5, 9; A2 7, 9, 10. All are well under the 328 stop.
- **Rollout cost.** Round 9: 2.45 CPU-s/run, 11.1 core-h.

## Stage-A gates (RUN-SEARCH, alpha 0.025)

Each candidate (round 12) played `selection-256` with search on elites and bosses. It was paired against `base-search`, the imported policy with the same search: 21.32 mean floors, Act 3 in 5/256, Act 1 boss 135/233 = 0.579.

| Criterion | A1 | A2 | Threshold |
| --- | --- | --- | --- |
| Mean floors (candidate / baseline) | 22.05 / 21.32 | 22.62 / 21.32 | — |
| Mean floor difference (sum / pairs) | +0.73 (188 / 256) | +1.30 (333 / 256) | ≥ +1.0 |
| Signs (higher / lower / ties) | 76 / 62 / 118 | 80 / 58 / 118 | — |
| Exact sign test p | 0.268 | 0.0735 | < 0.025 |
| Act 3 reached | 9 / 256 | 11 / 256 | ≥ 13 |
| Act 1 boss won / entered | 144 / 237 = 0.608 | 149 / 237 = 0.629 | ≥ 0.53 |
| Censored: candidate, baseline, margin | 0, 0, 0 | 0, 0, 0 | STOP at margin ≥ 3 |
| **Verdict** | **FAIL** | **FAIL** | |

The full reports are `$FR/gates/a1.json` and `a2.json`, with `FR=$A/full-run/gym-1.2.9/run-search`. They include the bootstrap interval, the settled-pair sensitivity (identical here: no censors) and the Act 2 assignment and unmatched counts. Their p-values and intervals are "an operational threshold on a reused panel, descriptive after selection" (#2c).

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
  - Lane `b-r9` exhausted its reservation, 158.1 core-h sized at c_B, after 31 of 32 chunks. Those 31 chunks cost 68.49 CPU-s/run; the completed round (32 chunks) cost 68.13.
  - By the user's ruling of 2026-12-11 (PR #199), the lane was extended to 170.99 core-h, and only the missing chunk was played.
  - Rollouts: 8,192 runs, 19.29 mean floors, 0 censored.
  - The update `b-u9` and its diagnostic selection gave 19.37 mean floors, +0.16 over round 0's 19.21.
- **Round 2 (k = 10).**
  - Lane `b-r10` stopped with exit 1. Chunks `c-009` and `c-013` both timed out at T_B = 4,200 s. That is a second failure; the spare covers one.
  - Completed chunks took 1,947–3,008 s; round 1's slowest was 2,716 s.
  - 15 chunks succeeded and 16 were not started. The partial rollout mean is 19.75 over the 3,840 runs of the 15 successful chunks, aggregated from their `runs.jsonl` after the lane drained. Including the 124 rows the two timed-out chunks wrote gives 19.73 over 3,964. The ledger's in-flight 19.76 over 3,756 was an earlier snapshot.
  - The user closed M1 here (2026-12-11), with no B gate and no `final-512`.

This is reported as "this search-in-the-loop configuration did not complete". It is not an isolated effect of search-played fights. B also differed in rounds, sample size and return.

## `final-512`

Not played. M1 ended on a hold before Task 16.

## `selection-256` queries in M1

`selection-256` has been used before: stage 1, stage 2 (round selection), stage 3, boss-time search, and the gym-1.2.9 re-baseline arms `s1` and `s1-search`. `final-512` was played report-only twice before, in different epochs that are not pooled:
- the gym-1.2.4 stage-2 round 8 vs stage-1 comparison ([stage 2](neural-run-decisions-stage2.md));
- the gym-1.2.9 re-baseline's stage-2 policy (19.07).

M1 did not play `final-512`. It queried `selection-256` with these arms:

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

One row per ledger lane. Source: the supervisor ledger's `status`, saved after closure as `~/scratch/spire-learn/run-search/final-status.json` and archived with the ledger. "Expected" is spec §8's per-lane figure on the decision's bases: 3.75 CPU-s per S1 rollout run, 69 per search run and ≤ 6.9 per S1 selection run. Measured rates, per completed run from reconciled lane charges: S1 rollouts 2.18 (smoke A) to 2.49 (`a2-r12`); search rollouts 62.65 (smoke B) to 68.13 (`b-r9`); search selection arms 73.1 (`base-search`), 81.9 (`a1-gate-2`) and 83.0 (`a2-gate`). "Reserved" is the admitted reservation, with the rulings of 2026-12-10 and 2026-12-11. The 2026-12-10 ruling applies 3,600 s and 16 / 22 core-h to the search gate and final lanes.

| Lane | Expected | Reserved | Reconciled | Note |
| --- | ---: | ---: | ---: | --- |
| `boss-check` | 0.2 | 2.5 | 0.00 |  |
| `pre-gated` | 0.6 | 6 | 0.02 |  |
| `pre-gated-2` | — | 2 | 0.00 | admitted at 2, below one selector bound; closed unused (C-T8) |
| `native-qual` | 0.3 | 4 | 0.02 |  |
| `gated-t8` | — | 6 | 0.01 | C-T8 contingency for Tasks 8–10 gated runs |
| `checks` | 1.5 | 6 | 0.46 |  |
| `r0-sel` | 0.4 | 1.5 | 0.31 |  |
| `base-search` | 5.1 | 7.5 | 5.20 |  |
| `smoke-a` | 0.6 | 4 | 0.16 | smoke rollout and update; 4 core-h envelope |
| `smoke-a-play` | — | 0.933334 | 0.01 | booked after smoke-a closed, inside the 4 core-h envelope (0.16 + 0.93 ≤ 4) |
| `r9` | 17.1 | 24 | 11.13 |  |
| `a1-u9` | 0.5 | 4 | 0.49 |  |
| `a1-s9` | 0.5 | 1.5 | 0.31 |  |
| `a2-u9` | 0.5 | 4 | 0.49 |  |
| `a2-s9` | 0.5 | 1.5 | 0.33 |  |
| `a1-r10` | 17.1 | 24 | 10.92 |  |
| `a1-u10` | 0.5 | 4 | 0.48 |  |
| `a1-s10` | 0.5 | 1.5 | 0.31 |  |
| `a2-r10` | 17.1 | 24 | 10.99 |  |
| `a2-u10` | 0.5 | 4 | 0.49 |  |
| `a2-s10` | 0.5 | 1.5 | 0.32 |  |
| `a1-r11` | 17.1 | 24 | 11.06 |  |
| `a1-u11` | 0.5 | 4 | 0.49 |  |
| `a1-s11` | 0.5 | 1.5 | 0.32 |  |
| `a2-r11` | 17.1 | 24 | 11.11 |  |
| `a2-u11` | 0.5 | 4 | 0.50 |  |
| `a2-s11` | 0.5 | 1.5 | 0.33 |  |
| `a1-r12` | 17.1 | 24 | 11.19 |  |
| `a1-u12` | 0.5 | 4 | 0.48 |  |
| `a1-s12` | 0.5 | 1.5 | 0.34 |  |
| `a2-r12` | 17.1 | 24 | 11.32 |  |
| `a2-u12` | 0.5 | 4 | 0.50 |  |
| `a2-s12` | 0.5 | 1.5 | 0.32 |  |
| `a1-gate` | 5.1 | 7.5 | 2.16 | timed out at 780 s; closed by the 2026-12-10 ruling |
| `a1-gate-2` | (retry) | 16 | 5.82 |  |
| `a2-gate` | 5.1 | 16 | 5.90 |  |
| `smoke-b` | 4.9 | 11 | 4.46 |  |
| `b-r9` | 157 | 170.99 | 155.04 | extended 158.115307 → 170.990285 by the 2026-12-11 ruling |
| `b-u9` | 0.8 | 2.5 | 0.27 | expected 0.8 covers update and diagnostic |
| `b-s9` | (in b-u9) | 1.5 | 0.33 |  |
| `b-r10` | 157 | 196.129 | 86.77 | halted: second failure (two 4,200 s timeouts) |
| `b-gate` | 5.1 | 16 | 0.00 | ring-fenced, unused |
| `final-cand` | 9.8 | 22 | 0.00 | ring-fenced, unused |
| **Total** | | | **351.2** | |

The cap was 700, raised once to 750. The ledger status after closure shows no out-of-range totals, no record mismatches and `cap_reached` unset, so there was no RS-C2 overrun. Jobs were charged under RS-C3: with reliable poll evidence, the measured cgroup CPU at the last poll plus the unobserved tail at (end − last poll) × cpus; with unreliable evidence, elapsed × cpus as the fallback. The status snapshot records total charges, not which method each timed-out job used.

## Caveats

- Simulator only; RNG-001 and TIME-001 apply.
- The #2c wording applies to every `selection-256` statistic above.
- Rule D is UNCONFIRMED (M0).
- The floor and win heads are stale, and the Champ and Collector rows are PG-stale.
- The re-baseline's "0 fault censors in 4,096" refers to `stage2-r40` only. In M1, from the lanes' `runs.jsonl`, every censored run was a `fight_cap` censor. There were 54 in rollouts: smoke-a 1, r9 7, A1 5/5/9, A2 7/9/10, b-r10 1. Selection and gate arms had none. There were 0 fault, Capacity or `issued_combat_cards` censors.
