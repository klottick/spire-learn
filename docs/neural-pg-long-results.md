# PG-LONG: plain S1 run-policy PG in gated blocks (rules epoch `gym-1.2.9`)

These are the results of PG-LONG. The decision is `~/scratch/spire-learn/decisions/2026-12-11-next-steps-fable.md` (approved by the user on 2026-12-11) and the runbook is [`docs/neural-pg-long.md`](neural-pg-long.md). The run ledger is `.superpowers/sdd/pg-long/progress.md` in the main checkout (local, not committed). The CPU ledger is `~/scratch/spire-learn/run-search/budget.json` and the controller state is `~/scratch/spire-learn/run-search/state/pg-long.json`. The beads epic is `spire_learn-wib`. Aggregates only.

All results come from the simulator. None is an original-game transfer claim.
- **RNG-001.** Gym seeds map to outcomes differently from original-game seeds.
- **TIME-001.** The simulator assumes the Secret Portal time requirement is met.

Every p-value on `selection-256` is "an operational threshold on a reused panel, descriptive after selection" (#2c). There is no overall error-rate claim.

## Summary

**PG-LONG is closed: block 1 PASSED its gate and block 2 FAILED.** Under the decision's FAIL rule, run-policy PG with frozen S1 is closed, with no retuning and no appeal.

- **What ran.** 16 PG rounds (13–28) from the A2 round-12 policy, with S1 combat and no search. There were 17 distinct rollout batches of 16,384 sampled runs, `pl-r13`…`pl-r29`:
  - the 16 batches `pl-r13`…`pl-r28` trained rounds 13–28;
  - `pl-r21` was also block 1's B8 and block 2's B0;
  - `pl-r29` was block 2's B8, an evaluation-only batch that no update trained on.

  Every one of the 16 round acceptances exited 0. No lane failed, timed out or was replayed.
- **The gate reads training-distribution rollouts.** All three gate batches (`pl-r13`, `pl-r21`, `pl-r29`) are sampled rollouts from the training distribution, on fresh per-round seeds. They are separate from the held-out `final-512` panel, which PG-LONG did not play.
- **Block 1 (rounds 13–20; B8 `pl-r21` against B0 `pl-r13`): PASS.**
  - Act 3 reached in 208 runs, against 100 (needed 160).
  - Mean floors 20.19, against 18.84: +1.36 (needed +1.2).
  - Act 1 boss win rate 0.518, against 0.456.
  - 7 and 7 censored runs.
- **Block 2 (rounds 21–28; B8 `pl-r29` against B0 `pl-r21`): FAIL** on two criteria.
  - Act 3 reached in 231 runs, against 208. That is below the 332.8 it needed.
  - Mean floors 20.97, against 20.19: +0.77, below the +1.2 it needed.
  - The Act 1 boss criterion passed (0.574 against 0.518), and so did censoring (4 against 7). One of the 4 is a Ruling-2 `capacity` censor.
- **Act 2 boss wins per entry stayed low** (descriptive). Across the 17 rollout batches the rate was between 7.0% and 10.2%, and 9.0% at round 29.
  - The Act 1 boss win rate went from 45.6% at round 13 to 57.4% at round 29.
  - Act 2 boss entries went from 1,436 to 2,558. Per Act 1 boss win, that is 22.8% at round 13 and 30.5% at round 29.
  - In block 2, entries rose from 2,188 to 2,558 while the rate per entry fell from 9.5% to 9.0%, so the higher count of Act 3 runs (208 to 231) goes with more entries.
  - These comparisons do not isolate what caused the changes.
- **Spend.** 111.77 core-h in block 1 (cap 160) and 103.76 in block 2 (cap 110), so 215.53 in total. The shared ledger stands at 566.69 core-h against its cap of 750.
- **The last accepted policy** is round 28 (`605f5366…`, selection arm seq 83). It was not played with search or on `final-512`, and this document makes no adoption claim for it.
- **Next.** The self-play track. It waits on the Gym bead `spire-5ir` (P2, OPEN on 2026-12-14).

## Setup and provenance

- **Simulator.** Spire Gym v1.2.9, commit `7130cd19d52d5af6d19c87ed84bf268258029173`, `gym_build_dirty=false`, rules epoch `gym-1.2.9`.
- **Content.** Standard profile (`profile: standard`), Ironclad, ascension 20, `experienced` creation and full Neow. Caps: fight 1,024, turn 500, run 10,000. These are the same in the provenance of all 1,600 PG-LONG chunk summaries: 1,088 rollout and 512 selection.
- **Representations.** The run policy is `run-policy-arch-v4`, with priority `ironclad-priority-v1`. S1's combat view is capacity preset `standard-combat-compact-v1`, features `spire-learn-combat-features-standard-v1`.
- **Runtime profile.** `configs/neural/gym-1.2.9/runtime.json`, schema `spire-learn-gym-runtime-profile-v2`, sha256 `f20f56957d5075a222c9ced1f588e98fcb5a664d831cf944ad8e8ee26b9db592`. All 1,616 job manifests record it as verified, with wheel `5e2f9d76…`, native `0fb0e359…` and dependency lock `92022c4b…`, which are the profile's values. Updates ran on CPU (8 threads).
- **Schemas.**
  - Chunk summaries: `spire-learn-full-run-v1`.
  - Job manifests: `spire-learn-runtime-container-final-v1`.
  - Policy summaries (`pl-u13`…`pl-u28`): `spire-learn-run-policy-summary-v4`.
  - CPU ledger: `spire-learn-run-search-budget-v2`.
  - Controller state: `spire-learn-pg-long-v1`.
- **Learner.** Every container job ran at `G_RUN` = `3319f3d52e72fe22d3188bb190afeba5327778a5` in the clean detached checkout `spire-learn-gated`. All 1,616 PG-LONG job manifests (`manifest-final.json`) record learner head `G_RUN`, no dirty paths, `learner_changed=false`, exit 0 and `timed_out=false`. The host controller `scripts/neural/pg_long.py` (PR #201, merge `f8eecdb`) ran from the detached worktree `spire-learn-steps`.
- **Start.** The A2 round-12 run policy, `e3574946b8123df5f893bc4f1461524aa402027924191e159105ddfc24fbb345` ([RUN-SEARCH M1](neural-run-search.md), stage A). It played round 13's rollouts, which are block 1's B0.
- **Config.** `configs/neural/run-decisions/run-search-a2.toml`, unchanged (sha256 `4825edbd…08c8`, as recorded by every `pl-u` registry entry): reward `floors+wins-v1`, lr 1e-4, 3 epochs, clip 0.2, KL 0.05 anchored on the import, seed base 20261202.
- **Combat.** The S1 student `S1CK` = `b67d1cd7…45da`, frozen. It is the `combat_checkpoint_sha256` of every PG-LONG batch.
- **Search.** None, in the loop or in the gate. Every batch's `search_identity` is null.
- **Rollouts.** Lane `pl-r<K>`: 64 chunks of 256 runs (`--panel stage2-train --round K --seed 2026120201`, `sample=on`), 8 CPUs per chunk. Each round therefore gets its own seeds. Round K's rollouts are played by round K−1's policy, and, for training rounds 13–28, the update `pl-u<K>` trains on them (`pl-r29` is evaluation-only). Every batch is registry scope `production`, schedule `0:16384`, with nothing replaced.
- **Selection.** Lane `pl-s<K>`: `selection-256` (seed 2026120101), argmax, 32 chunks of 8 runs.
- **Acceptance.** `run_gates.py stage2-round` (S2-ROUND, ruling 1a). It compares the candidate's selection arm with the last accepted arm and with `r0-sel` (arm seq 3, the imported policy `PSHA` = `fa3ba784…4f39`). It FAILs a round only on a significant loss (p < 0.05 with lower > higher) and STOPs at a censor margin of 3 or more.
- **Registry.** `artifacts/development/run-search-registry/gym-1.2.9.jsonl` in `spire-learn-gated`: batches seq 36–84, every third entry.
- **Wall time.** Block 1 ran from 2026-12-12 00:41:44Z to 10:18:46Z, and block 2 from 10:20:03Z to 20:13:41Z (first lane admitted to last lane closed, from the CPU ledger). A training round, from its rollout lane's admission to its selection lane's close, took 62.5 minutes (round 13) to 77.9 minutes (round 28). The exception is round 21 in block 2: it took 23.6 minutes (update and selection only), because its rollout lane had already run as block 1's B8 (46.8 minutes).

## Rollout rounds

| Round | Lane | Played by (policy round) | Mean floors | Act 3 reached | Act 1 boss won / entered | Act 2 boss won / entered | Censored | CPU-s / run |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| 13 (B0, block 1) | `pl-r13` | 12 (`e3574946`) | 18.84 | 100 | 6308 / 13848 = 0.456 | 100 / 1436 = 0.070 | fight_cap 7 | 2.49 |
| 14 | `pl-r14` | 13 (`2e7870be`) | 18.95 | 145 | 6360 / 13882 = 0.458 | 145 / 1503 = 0.096 | fight_cap 13 | 2.52 |
| 15 | `pl-r15` | 14 (`4e03b0b6`) | 19.22 | 125 | 6624 / 14005 = 0.473 | 125 / 1645 = 0.076 | fight_cap 4 | 2.54 |
| 16 | `pl-r16` | 15 (`e1385bd8`) | 19.20 | 164 | 6552 / 13950 = 0.470 | 164 / 1673 = 0.098 | fight_cap 6 | 2.54 |
| 17 | `pl-r17` | 16 (`b51ba004`) | 19.47 | 159 | 6798 / 14138 = 0.481 | 159 / 1807 = 0.088 | fight_cap 7 | 2.56 |
| 18 | `pl-r18` | 17 (`4ea97747`) | 19.60 | 189 | 6949 / 14202 = 0.489 | 189 / 1854 = 0.102 | fight_cap 6 | 2.56 |
| 19 | `pl-r19` | 18 (`649175be`) | 19.87 | 177 | 7287 / 14228 = 0.512 | 177 / 2008 = 0.088 | fight_cap 10 | 2.60 |
| 20 | `pl-r20` | 19 (`3a8dfc91`) | 20.14 | 181 | 7413 / 14354 = 0.516 | 181 / 2142 = 0.085 | fight_cap 3 | 2.62 |
| 21 (B8 block 1; B0 block 2) | `pl-r21` | 20 (`4b695a65`) | 20.19 | 208 | 7456 / 14391 = 0.518 | 208 / 2188 = 0.095 | fight_cap 7 | 2.63 |
| 22 | `pl-r22` | 21 (`488f5aab`) | 20.09 | 170 | 7458 / 14368 = 0.519 | 170 / 2064 = 0.082 | fight_cap 7 | 2.61 |
| 23 | `pl-r23` | 22 (`45d3a90c`) | 20.10 | 182 | 7521 / 14379 = 0.523 | 182 / 2017 = 0.090 | 0 | 2.61 |
| 24 | `pl-r24` | 23 (`8a20efb6`) | 20.37 | 210 | 7713 / 14392 = 0.536 | 210 / 2247 = 0.093 | fight_cap 6 | 2.63 |
| 25 | `pl-r25` | 24 (`d4ce288d`) | 20.61 | 192 | 7939 / 14587 = 0.544 | 192 / 2377 = 0.081 | fight_cap 5 | 2.66 |
| 26 | `pl-r26` | 25 (`6febb61b`) | 20.42 | 220 | 7701 / 14480 = 0.532 | 220 / 2281 = 0.096 | fight_cap 4 | 2.64 |
| 27 | `pl-r27` | 26 (`17e917db`) | 20.66 | 213 | 7918 / 14538 = 0.545 | 213 / 2465 = 0.086 | fight_cap 3 | 2.67 |
| 28 | `pl-r28` | 27 (`ac48ccdf`) | 20.75 | 228 | 8089 / 14565 = 0.555 | 228 / 2516 = 0.091 | fight_cap 6 | 2.70 |
| 29 (B8 block 2) | `pl-r29` | 28 (`605f5366`) | 20.97 | 231 | 8378 / 14590 = 0.574 | 231 / 2558 = 0.090 | capacity 1, fight_cap 3 | 2.72 |

- **How the table was computed.** For each lane, the jobs are those of its registry batch entry. Every batch has the 64 jobs `c-000`…`c-063`, the spare unused. Each job's `run/runs.jsonl` and `run/fights.jsonl` was checked against the digest the batch entry holds, then aggregated (read-only `python3 -I`):
  - n = 16,384 run rows in every batch;
  - mean floors = sum of `floors_reached` / n;
  - Act 3 reached = rows with `act_reached >= 3`;
  - boss entries = fight rows with `kind == "boss"` and `act` 1 or 2, escapes and censors included, and a win is `outcome == "victory"`. That is `run_gates`'s `act1_boss` rule, applied to Act 2 as well;
  - censored = rows with `censored`, by `censor_reason`;
  - CPU-s per run = the lane's reconciled charge in `budget.json` / 16,384.
- **Checks.** The rows for rounds 13, 21 and 29 equal the gate reports' raw counts exactly. The same method on M1's lanes reproduces the decision's figures: `a2-r12` 18.63, Act 3 123, Act 1 boss 44.0%, Act 2 boss 9.4%.
- **Act 3 reached equals Act 2 boss wins** in every batch.
- **No Heart wins** in any batch. Act 3 was cleared in 13 of the 278,528 runs and Act 4 reached in 4. The runs that cleared Act 3 without all three keys ended `act3_no_keys`.
- **Limits.** Every rollout lane ran with the 600 s chunk timeout. That is the floor, since 3 × the previous round's slowest chunk was under 600. The slowest chunk wall in `manifest-final.json` was 85.7–103.0 s. Rollout cost rose from 2.49 to 2.72 CPU-s per run, under the decision's 5 CPU-s stop in every round.

**Act 2 boss wins by boss** (won / entered; descriptive):

| Batch | Bronze Automaton | The Champ | The Collector |
| --- | --- | --- | --- |
| `pl-r13` (block 1 B0) | 27 / 545 | 37 / 437 | 36 / 454 |
| `pl-r21` (block 1 B8, block 2 B0) | 61 / 797 | 80 / 677 | 67 / 714 |
| `pl-r29` (block 2 B8) | 65 / 869 | 107 / 845 | 59 / 844 |

## Round acceptances (S2-ROUND)

Each round's update was followed by a 256-run argmax selection without search. The selection mean below is aggregated from the admitted arm's `runs.jsonl`. Deltas and the higher / lower / ties signs come from `$FR/gates/pl-r<K>-acceptance.json`, with `FR=spire-learn-gated/artifacts/development/neural-combat/full-run/gym-1.2.9/run-search`. Each document's sha256 equals the `document_sha256` recorded in `state/pg-long.json`. Round 13's previous arm is `a2-s12` (arm seq 29, 20.48); every later round's is the round before. `r0-sel` has 19.21 mean floors.

| Round | Policy | Arm seq | Selection mean | vs previous (higher / lower / ties) | vs round 0 (higher / lower / ties) | Act 3 (of 256) | Verdicts | Exit |
| --- | --- | ---: | ---: | --- | --- | ---: | --- | ---: |
| 13 | `2e7870be` | 38 | 20.39 | −0.09 (33 / 29 / 194) | +1.18 (88 / 44 / 124) | 2 | PASS, PASS | 0 |
| 14 | `4e03b0b6` | 41 | 20.23 | −0.16 (29 / 37 / 190) | +1.02 (81 / 46 / 129) | 2 | PASS, PASS | 0 |
| 15 | `e1385bd8` | 44 | 20.46 | +0.23 (36 / 24 / 196) | +1.24 (91 / 48 / 117) | 3 | PASS, PASS | 0 |
| 16 | `b51ba004` | 47 | 20.64 | +0.18 (31 / 32 / 193) | +1.43 (89 / 46 / 121) | 4 | PASS, PASS | 0 |
| 17 | `4ea97747` | 50 | 20.77 | +0.13 (41 / 25 / 190) | +1.55 (92 / 41 / 123) | 6 | PASS, PASS | 0 |
| 18 | `649175be` | 53 | 20.59 | −0.18 (26 / 35 / 195) | +1.38 (92 / 50 / 114) | 4 | PASS, PASS | 0 |
| 19 | `3a8dfc91` | 56 | 20.36 | −0.23 (25 / 31 / 200) | +1.14 (92 / 50 / 114) | 4 | PASS, PASS | 0 |
| 20 | `4b695a65` | 59 | 20.93 | +0.57 (40 / 36 / 180) | +1.71 (97 / 49 / 110) | 8 | PASS, PASS | 0 |
| 21 | `488f5aab` | 62 | 20.83 | −0.10 (37 / 30 / 189) | +1.61 (99 / 47 / 110) | 4 | PASS, PASS | 0 |
| 22 | `45d3a90c` | 65 | 20.90 | +0.07 (42 / 34 / 180) | +1.68 (104 / 55 / 97) | 5 | PASS, PASS | 0 |
| 23 | `8a20efb6` | 68 | 21.10 | +0.20 (34 / 27 / 195) | +1.89 (108 / 52 / 96) | 4 | PASS, PASS | 0 |
| 24 | `d4ce288d` | 71 | 21.19 | +0.09 (38 / 30 / 188) | +1.97 (108 / 50 / 98) | 4 | PASS, PASS | 0 |
| 25 | `6febb61b` | 74 | 21.14 | −0.05 (31 / 39 / 186) | +1.92 (103 / 55 / 98) | 4 | PASS, PASS | 0 |
| 26 | `17e917db` | 77 | 21.48 | +0.34 (39 / 32 / 185) | +2.26 (105 / 49 / 102) | 3 | PASS, PASS | 0 |
| 27 | `ac48ccdf` | 80 | 21.48 | +0.00 (37 / 39 / 180) | +2.26 (104 / 53 / 99) | 5 | PASS, PASS | 0 |
| 28 | `605f5366` | 83 | 22.14 | +0.66 (47 / 30 / 179) | +2.93 (114 / 53 / 89) | 5 | PASS, PASS | 0 |

- Every selection arm had 0 censored runs, so no censor margin arose.
- Six rounds were accepted below the previous arm (13, 14, 18, 19, 21 and 25), and round 27 tied it at +0.00. None was a significant loss. The smallest p against the previous arm was 0.064 (round 17, a gain).
- These 16 arms are PG-LONG's only `selection-256` queries. They are descriptive under #2c, and they did not enter either gate.

## Gate PG-LONG

The gate is pre-registered (decision §1; runbook "The gate and the next block"). PASS needs all four criteria, computed in exact fractions. Each batch is the whole 16,384-run rollout batch of its round, read through the registry with its digests verified. `pl-r13` and `pl-r21` were also training batches (rounds 13 and 21), and `pl-r29` was evaluation-only. **All gate batches are sampled rollouts from the training distribution, not a held-out panel and not `final-512`.** They are played with S1 combat and no search, on that round's fresh seeds.

**Block 1** (`$FR/gates/pg-long-block1.json`; B0 `pl-r13`, batch seq 36, played by `e3574946…`; B8 `pl-r21`, batch seq 60, played by `4b695a65…`):

| Criterion | B0 | B8 | Threshold | Result |
| --- | ---: | ---: | --- | --- |
| n | 16,384 | 16,384 | | |
| Floors sum / mean | 308,610 / 18.836 | 330,858 / 20.194 | B8 ≥ B0 + 1.2 = 20.036 | pass (+1.358) |
| Act 3 reached | 100 | 208 | B8 ≥ 1.6 × 100 = 160 | pass |
| Act 1 boss won / entered | 6308 / 13848 = 0.4555 | 7456 / 14391 = 0.5181 | B8 ≥ B0 | pass |
| Censored | 7 (fight_cap 7) | 7 (fight_cap 7) | ≤ 2% (327.68) each | pass |
| **Verdict** | | | | **PASS** (exit 0) |

`next-block --cap 110` reran the gate (PASS) and started block 2 at round 21, with B0 = `pl-r21` and parent pin `4b695a65…`.

**Block 2** (`$FR/gates/pg-long-block2.json`; B0 `pl-r21`, batch seq 60; B8 `pl-r29`, batch seq 84, played by `605f5366…`):

| Criterion | B0 | B8 | Threshold | Result |
| --- | ---: | ---: | --- | --- |
| n | 16,384 | 16,384 | | |
| Floors sum / mean | 330,858 / 20.194 | 343,539 / 20.968 | B8 ≥ B0 + 1.2 = 21.394 | **fail** (+0.774) |
| Act 3 reached | 208 | 231 | B8 ≥ 1.6 × 208 = 332.8 | **fail** |
| Act 1 boss won / entered | 7456 / 14391 = 0.5181 | 8378 / 14590 = 0.5742 | B8 ≥ B0 | pass |
| Censored | 7 (fight_cap 7) | 4 (fight_cap 3, capacity 1) | ≤ 2% (327.68) each | pass |
| **Verdict** | | | | **FAIL** (exit 5) |

`next-block` then exited 5 and marked the state held: "gate PG-LONG FAIL in block 2: run-policy PG with frozen S1 is closed (decision 2026-12-11)".

- **The Ruling-2 censor.** `pl-r29` run 3320 (chunk `c-012`) was censored in an Act 3 hallway fight on floor 38. The typed Gym `Capacity` fault was group `combat_cards`, with 1,026 required against a capacity of 1,024. It is counted and reported as a censor, neither a win nor a loss, as Ruling 2 directs. `pl-r29` was an evaluation-only batch, and no update trained on it. Every censor in training batches 13–28 was a `fight_cap` censor.
- **No other faults.** No lane failed, timed out, tripped C11 or was replayed (`replays` is empty in the state). The CPU ledger logged no HALT between the clearing of M1's last HALT (2026-12-12 00:41:26Z) and PG-LONG's end.

## Budget (core-h)

Reconciled from `budget.json`: the sum of `charge_cpu_s` over each lane's jobs, / 3,600. Every PG-LONG lane is `closed`, and every job is `reconciled` with `end_status` `success`. Block 1 holds `pl-r13`…`pl-r21` and `pl-u`/`pl-s` 13–20; block 2 holds `pl-r22`…`pl-r29` and `pl-u`/`pl-s` 21–28.

| Block | Group | Lanes | Jobs | Reserved | Reconciled | Per lane |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | Rollouts (`pl-r13`…`pl-r21`) | 9 | 576 | 156.44 | 104.93 | 11.33–11.95 |
| 1 | Updates (`pl-u13`…`pl-u20`) | 8 | 8 | 32.00 | 4.20 | 0.51–0.54 |
| 1 | Selections (`pl-s13`…`pl-s20`) | 8 | 256 | 12.00 | 2.65 | 0.32–0.34 |
| **1** | **Total (cap 160)** | | | | **111.77** | |
| 2 | Rollouts (`pl-r22`…`pl-r29`) | 8 | 512 | 144.31 | 96.62 | 11.87–12.36 |
| 2 | Updates (`pl-u21`…`pl-u28`) | 8 | 8 | 32.00 | 4.52 | 0.53–0.58 |
| 2 | Selections (`pl-s21`…`pl-s28`) | 8 | 256 | 12.00 | 2.62 | 0.32–0.33 |
| **2** | **Total (cap 110)** | | | | **103.76** | |
| | **PG-LONG total** | 49 | 1,616 | | **215.53** | |

- **Reservations.** Rollout reservations followed the runbook rule, from the previous round, and ran from 16.98 (`pl-r13`) to 18.40 (`pl-r29`). Updates were reserved at 4 core-h with a 1,200 s timeout, and selections at 1.5 core-h with a 120 s chunk timeout.
- **Block 2's cap was nearly reached.** When `pl-r29` was booked, block 2's committed spend was 109.81 of 110: 91.40 reconciled plus that lane's reservation of 18.40. The lane then reconciled at 12.36.
- **Against the decision's estimates.** The decision costed 8 rounds at 97 core-h and B8 at 11.5 (§3). Block 1 spent 99.82 on rounds 13–20 and 11.95 on B8. Block 2 spent 91.40 and 12.36. The decision's 25 core-h for the search report pair was not spent.
- **The shared ledger.** M1's lanes account for 351.15 core-h, so the ledger's total is 566.69, against the 750 cap (raised once from 700 in M1). `cap_reached` is unset.

## Caveats

- **Simulator only.** RNG-001 and TIME-001 apply to every figure. Nothing here is an original-game transfer claim.
- **The gate batches are training-distribution rollouts.** `pl-r13` and `pl-r21` were also training batches. `pl-r29` was evaluation-only, and no update trained on it. All three are played with sampled non-combat decisions on per-round seeds from the training seed base (`stage2-train`, 2026120201). They are separate from the held-out `final-512` panel, and they do not measure argmax play.
- **Sampled play.** Rollouts sample the run policy (`sample=on`), while selections are argmax play on `selection-256`. The two differ in panel, seeds and action mode, so a gap between their means does not measure the effect of sampling. For example, round 28's policy gave 20.97 in `pl-r29` and 22.14 on `selection-256`.
- **`selection-256` is reused.** Before PG-LONG it was used in stages 1–3, boss-time search, the gym-1.2.9 re-baseline and M1. PG-LONG queried it 16 more times. Its acceptance statistics are descriptive (#2c).
- **The criteria rest on counts that vary across batches.** Neighbouring batches differ in both policy and seeds, and their Act 3 counts differed by up to 45 (100 at round 13, 145 at round 14). Block 1's B0 count of 100 was lower than `a2-r12`'s 123 and `pl-r14`'s 145, and the ratio criterion scales with it: block 1's threshold was 160. Block 1's B8 count of 208 then set block 2's 332.8. Both verdicts stand as pre-registered.
- **Frozen combat.** S1 is frozen throughout. Nothing here separates run-policy choices from combat strength at the Act 2 bosses.
- **One seed base and one configuration.** There is no replicate, and the rounds share the KL anchor on the import.

## What closes and what's next

- **Closed.** PG-LONG, by the decision's FAIL rule ("run-policy PG with frozen S1 is closed, with no retuning and no appeal"). Block 3 was not run. The report-only search pair (2 × 512 runs with elite/boss search) and `final-512` were not played.
- **What remains.** Round 28's policy, `605f5366…` (`pl-u28.update.a1/policy`, arm seq 83), is the last accepted PG-LONG policy. Its only evidence is the evaluation-only, training-distribution batch `pl-r29` and the reused `selection-256`.
- **Next.** The self-play track, as the decision routes a FAIL. It waits on the Gym bead `spire-5ir` (public search at non-combat decisions; P2, OPEN on 2026-12-14). The Gym owns that work. The user has asked for a separate decision on an interim Learn project that does not need `spire-5ir`.
