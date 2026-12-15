# DISTILL-10X M1: headroom rule H (rules epoch `gym-1.2.9`)

These are the results of DISTILL-10X milestone M1. The decision is `~/scratch/spire-learn/decisions/2026-12-14-interim-fable.md` (approved by the user on 2026-12-14), the design is [`docs/superpowers/specs/2026-12-14-distill-10x-design.md`](superpowers/specs/2026-12-14-distill-10x-design.md) (revision 4) and the runbook is [`docs/neural-distill-10x.md`](neural-distill-10x.md). The run ledger is `.superpowers/sdd/distill-10x/progress.md` in the main checkout (local, not committed). The CPU ledger is `~/scratch/spire-learn/run-search/budget.json` and the controller outputs are in `~/scratch/spire-learn/distill-10x/`. The beads epic is `spire_learn-stp`. Aggregates only.

All results come from the simulator. None is an original-game transfer claim.
- **RNG-001.** Gym seeds map to outcomes differently from original-game seeds.
- **TIME-001.** The simulator assumes the Secret Portal time requirement is met.

## Summary

**H PASSED.** On RS-129, 1,024 fresh elite and boss fight starts from the round-28 policy's own sampled runs, the 10× search teacher won 647 cases and S1 won 573: +74, against the 62 needed (6% of 1,024 is 61.44). Exact McNemar on the discordant cases (a = 116 won only by 10×, b = 42 won only by S1) gives p = 3.29 × 10⁻⁹, against the 0.01 needed. No case was censored in either arm.

- **By stratum** (10× against S1; descriptive):
  - Act 1 boss: 259 against 227 of 400.
  - Act 1 elite: 270 against 259 of 300.
  - Act 2 boss: 23 against 13 of 162.
  - Act 2 elite: 95 against 74 of 162.

  10× won more cases than S1 in every stratum. On the 324 Act 2 cases it won 118 against 87.
- **What ran.** Seven lanes at one clean revision `G_1` = `cada1af0`. They were the gated selectors, a smoke, the 4,096-run RS-129 source recording, the S1 and 10× arms, and, after the PASS, the 16,384-run training collection `dx-col`. Every lane exited 0, and all 91 jobs succeeded at attempt 1. No job timed out, no C11 limit tripped, nothing was replayed and the CPU ledger logged no HALT.
- **The collection.** `dx-col` recorded 16,384 round-34 runs. They hold **31,577 supported elite and boss fight starts**: 25,312 in Act 1, 6,121 in Act 2 and 144 in Acts 3 and 4. This is the pool available for M2 to sample and label; the plan targets about 9,700 of them. The plan expected about 31,670, the elite and boss fight count of `pl-r29`. The collection cost 2.872 CPU-s per run.
- **Spend.** 28.71 core-h reconciled, against 110.12 reserved and the decision's 35 for these items. The 10× arm cost 11.76 core-h against its 49.4 reservation. The ledger stands at 595.40 of 800 core-h, and the project at 28.71 of 205.
- **Next.** M2's plan, under the spec's "M2 outline". The measured costs it should use are under "What's next".

## Setup and provenance

- **Simulator.** Spire Gym v1.2.9, commit `7130cd19d52d5af6d19c87ed84bf268258029173`, `gym_build_dirty=false`, rules epoch `gym-1.2.9`. Every chunk summary and both arms' evaluation summaries record this revision.
- **Content.** Standard profile, Ironclad, ascension 20, `experienced` creation and full Neow. Caps: fight 1,024, turn 500, run 10,000.
- **Runtime profile.** `configs/neural/gym-1.2.9/runtime.json`, sha256 `f20f56957d5075a222c9ced1f588e98fcb5a664d831cf944ad8e8ee26b9db592`. All 91 job manifests (`manifest-final.json`) record it as verified, with wheel `5e2f9d76…`, native `0fb0e359…` and dependency lock `92022c4b…`. All ran on CPU.
- **Learner.** `G_1` = `cada1af05b54a4eeca0e3527c47164f4f2988e24`, the merge of PR #204 (DISTILL-10X M1), in the detached checkout `spire-learn-gated`. It is clean: all 91 job records and manifests record learner head `G_1`, no dirty paths, `learner_changed=false`, exit 0 and `timed_out=false`. The host controller `scripts/neural/distill_10x.py` ran from the detached checkout `spire-learn-steps`, also clean at `G_1`. `G_1` is stored at `~/scratch/spire-learn/distill-10x/G_1`.
- **Players.**
  - Run policy: PG-LONG round 28, `605f53668a6e66aef9911d0fc7bc834e5984882d0c7255e93a9c900a2971e4bf` (`pl-u28.update.a1/policy`), `run-policy-arch-v4`, priority `ironclad-priority-v1`. It played every recorded run, sampled (`sample=on`).
  - S1: `epoch-import/gym-1.2.9/s1`, checkpoint `S1CK` = `b67d1cd76baf96cb2a1c5c448e4c9a8295c336f4e3b53d4dca96ec632bdb45da`, training summary `d83917db…fa0e`, capacity preset `standard-combat-compact-v1`. It played every recorded fight, and the S1 arm, argmax.
  - The 10× teacher: `onemove-10x-v2`, config `SCFG` = `afd465f4c5b70b0e40eb0d334b5f12d0a320ff5eed46d07315303843058f6039`, teachers file `configs/neural/search-teacher-gym-1.2.4/teachers-probe.json` (sha256 `68443fc4…f75`), `--allow-uncalibrated`, research seed 2026121402.
- **Seeds and panels.** All recordings are `stage2-train` (partition `train`, replica 200, research seed 2026120201), with `--record-replay`:

  | Lane | Round | Indices | Use |
  | --- | ---: | --- | --- |
  | `dx-smoke-rec` | 36 | 65,280–65,311 | smoke panel source |
  | `dx-rss` | 36 | 0–4,095 | RS-129 source |
  | `dx-col` | 34 | 0–16,383 | M2's training collection |

  Neither round had been played before, at any index (spec, "Seeds and panels"). RS-129's reset seeds are `environment_seed_for("selection", replica=0, ordinal=2**33 + 2**21 + i)`, and the smoke panel's use ordinal `2**33 + 2**22 + i`.
- **Rewards.** Three distinct reward uses appear in M1's evidence. H scores none of them directly: it counts wins.
  - **The H arms.** Both arms' summaries (all four jobs) record `provenance.reward` as `{victory: 1, death: -1, escaped: 0}`, the recipe evaluator's terminal fight reward. H itself counts only `win` outcomes; `loss`, `escaped` and censored cases are non-wins.
  - **The recordings.** `dx-smoke-rec`, `dx-rss` and `dx-col` record the Gym's Standard Run step rewards, per run, in `episode_return` and `reward_events`. The event kinds present are `new_floor`, `first_key`, `death` and, in `dx-col`, `new_act4_floor` (2 runs). Every run's `episode_return` equals the sum of its `reward_events`. Nothing in M1 trained on them.
  - **The round-28 policy's training reward.** The frozen policy `605f5366…` was trained in PG-LONG with reward `floors+wins-v1`, under `configs/neural/run-decisions/run-search-a2.toml`. Its pinned summary records `provenance.reward` and `pg_config.reward` `floors+wins-v1` and `input_config_sha256` `4825edbd8973432752df8ddae51ce75215308180dc47bb3f23412d54c12f08c8`, which is the sha256 of that file at `G_1`. See the [PG-LONG setup](neural-pg-long-results.md#setup-and-provenance) for the inherited config.
- **Schemas.** Chunk summaries `spire-learn-full-run-v1`; panels `spire-learn-run-cases-v1` (role `rs-eval`); arm summaries `spire-learn-recipe-eval-v2`; H documents `spire-learn-distill-10x-headroom-v1`; job manifests `spire-learn-runtime-container-final-v1`; job records `spire-learn-run-search-job-v1`; CPU ledger `spire-learn-run-search-budget-v2`.
- **Paths.** With `A = spire-learn-gated/artifacts/development/neural-combat`:
  - the gate documents are `$A/distill/gym-1.2.9/distill-10x/gates/headroom.json` (sha256 `397d64ef549c799c70a8806e109d846c3034ab0bae9ff3f62b69802f6ac27397`) and `headroom-smoke.json` (`f3a274e0…f4f`);
  - the panels are `$A/distill/gym-1.2.9/distill-10x/panels/rs129` and `rs129-smoke`;
  - the recordings are `$A/full-run/gym-1.2.9/run-search/<lane>/<lane>.c-NNN.a1/run`;
  - the arm outputs are `$A/runs/gym-1.2.9/recipe-eval/distill-10x/<lane>/<job>/eval/summary.json`.

## Run log (R0–R6)

All times are 2026-12-15, UTC. Before every step the operator read `spire-5ir` in `~/repos/spire-lab`. It was OPEN (P2) each time, before `dx-col` included.

| Step | What | Admitted → closed | Wall | Result |
| --- | --- | --- | ---: | --- |
| R0 | Merge #202, #203, #204 (`cada1af`); `r0_move` run interactively; `set-cap` 750 → 800 | cap raised 14:42:03 | | Both checkouts detached and clean at `G_1`; ledger idle; no container mounted `$G`; `cap_raise_2` recorded |
| R1 | `dx-gated`: `--repin-129-gym`, `--repin-129-censor` | 14:42:20 → 14:49:00 | 6.7 min | Both selectors exit 0 (PASS) |
| R2 | `dx-smoke-rec`, then sources, the smoke build and its check | 14:49:23 → 14:49:38 | 16 s | All exit 0; `RS-129-smoke`, 7 cases, panel `40760bc7…` |
| R2 | `dx-smoke-eval`, then `headroom --smoke` | 14:49:39 → 14:50:32 | 53 s | Verdict **SMOKE** (W₁ 4, W₁₀ 5 of 7) |
| R3 | `dx-rss`, then sources, the RS-129 build and its check | 14:51:02 → 15:03:53 | 12.8 min | All exit 0; RS-129 panel `25c08353…` |
| R4 | `dx-rs-s1` | 15:03:56 → 15:07:41 | 3.8 min | Exit 0 |
| R4 | `dx-rs-10x` (`spire-5ir` re-checked first) | 15:07:43 → 16:13:05 | 65.4 min | Exit 0 |
| R5 | `headroom` | 16:13:07 | | Exit 0, **PASS** |
| R6 | `dx-col` (its `spec` re-derived H and accepted the PASS), then sources | 16:13:30 → 17:04:50 | 51.3 min | Lane and sources exit 0 |

From the cap raise to `dx-col`'s close took 2 h 23 min. Lanes ran one after another; within a lane at most two jobs ran at once.

The ledger holds the 750 → 800 raise as `cap_raise_2` (`at` 2026-12-15T14:42:03Z, reason "DISTILL-10X: user approval 2026-12-14 (Q1)"), with the first raise (700 → 750, 2026-12-11) unchanged. `cap_reached` is unset.

## Gate H

The rule is pre-registered (decision, "First measurable step"; spec §6, ruling R-C). PASS needs both: `Fraction(W₁₀ − W₁, 1024) >= Fraction(6, 100)`, so W₁₀ − W₁ ≥ 62, and the two-sided exact McNemar `p(a, b) < 0.01`. A case is won when its outcome is `win`; `loss`, `escaped` and `incomplete` (censored) are non-wins. H has no censor ceiling.

The document is `$DX/gates/headroom.json` (`DX = $A/distill/gym-1.2.9/distill-10x`). It is byte-for-byte the controller's printed output (`~/scratch/spire-learn/distill-10x/r5.headroom.json`), and it cites panel `25c08353…` and the job-record SHAs of `dx-rs-s1.boss.a1`, `dx-rs-s1.elite.a1`, `dx-rs-10x.boss.a1` and `dx-rs-10x.elite.a1`. I checked those four SHAs against the job records, and each arm summary against the digest in its job record.

| Criterion | Value | Threshold | Result |
| --- | ---: | --- | --- |
| Cases | 1,024 | | |
| W₁₀ (10× wins) | 647 (63.2%) | | |
| W₁ (S1 wins) | 573 (56.0%) | | |
| W₁₀ − W₁ | +74 (7.2 points) | ≥ 62 | pass |
| a (only 10× wins) / b (only S1 wins) | 116 / 42 | | |
| Exact McNemar p | 3.29 × 10⁻⁹ | < 0.01 | pass |
| Censored | 0 and 0 | (reported only) | |
| **Verdict** | | | **PASS** (exit 0) |

**By stratum.** The pairs below are recomputed from the four arm summaries, joined by case id. Their totals equal the H document's exactly. The per-stratum p-values are descriptive; H is pooled.

| Stratum | Cases | 10× wins | S1 wins | Δ | a / b | Both / neither won | p (descriptive) |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Act 1 boss | 400 | 259 (64.8%) | 227 (56.8%) | +32 | 59 / 27 | 200 / 114 | 7.3 × 10⁻⁴ |
| Act 1 elite | 300 | 270 (90.0%) | 259 (86.3%) | +11 | 18 / 7 | 252 / 23 | 0.043 |
| Act 2 boss | 162 | 23 (14.2%) | 13 (8.0%) | +10 | 12 / 2 | 11 / 137 | 0.013 |
| Act 2 elite | 162 | 95 (58.6%) | 74 (45.7%) | +21 | 27 / 6 | 68 / 61 | 3.2 × 10⁻⁴ |
| **All** | 1,024 | 647 | 573 | +74 | 116 / 42 | 531 / 335 | 3.29 × 10⁻⁹ |

**By boss** (won / cases; descriptive):

| Boss | 10× | S1 |
| --- | ---: | ---: |
| The Guardian (Act 1) | 107 / 145 | 80 / 145 |
| Hexaghost (Act 1) | 79 / 134 | 72 / 134 |
| Slime Boss (Act 1) | 73 / 121 | 75 / 121 |
| Bronze Automaton (Act 2) | 6 / 54 | 2 / 54 |
| The Champ (Act 2) | 7 / 54 | 5 / 54 |
| The Collector (Act 2) | 10 / 54 | 6 / 54 |

**Outcomes.**

| Arm | Win | Loss | Escaped | Incomplete (censored) |
| --- | ---: | ---: | ---: | ---: |
| 10× | 647 | 372 | 5 | 0 |
| S1 | 573 | 446 | 5 | 0 |

- **The escapes** are the same five Act 1 elite cases in both arms. Each ended `escaped` after one step, with one potion spent, so both arms counted them as non-wins, and they contributed no discordant pairs (neither a nor b). I did not investigate them further.
- **Censors.** Both arms report empty `censored_by_reason` and `censored_by_detail`. No Ruling-2 fault, turn cap or fight cap arose in either arm, and no other fault.

**The smoke** (`headroom-smoke.json`, verdict `SMOKE`): 7 cases (4 Act 1 boss, 2 Act 1 elite, 1 Act 2 elite), W₁ 4, W₁₀ 5, a 1, b 0. It ran every §5 evidence check on the four production job shapes. It is not evidence for H.

## Panel construction

- **Source.** `dx-rss`: 16 chunks of 256 runs, `stage2-train` round 36, indices 0–4,095. Every chunk's `run/summary.json` and `run/fight_starts.jsonl` equals the digest in its job record and in the manifest's `sources`. 3 runs were censored: 2 `fight_cap`, and 1 Ruling-2 `capacity` (run 1208, an Act 3 hallway fight on floor 38, group `combat_cards`, 1,025 required against a capacity of 1,024). The C11 limit was 82 censored runs. Descriptive: mean floors 20.89, Act 3 reached in 62 runs.
- **Supply.** 39,124 fight starts, of which 39,121 `supported` and 3 `censored` (the censored runs' last fights, which the builder excluded). Among the supported starts were 7,925 elite and boss starts:

  | | Act 1 | Act 2 | Act 3 |
  | --- | ---: | ---: | ---: |
  | Boss | 3,638 | 655 (Automaton 221, Champ 215, Collector 219) | 9 |
  | Elite | 2,662 | 927 | 34 |

  The spec projected about 210 starts per Act 2 boss; the smallest was 215, against 54 needed. No stratum was short.
- **Build** (`run_cases_entry.py rs129`, exit 0). The builder took at most one case per run, in fill order (Bronze Automaton, The Champ and The Collector at 54 each, Act 2 elite 162, Act 1 elite 300, Act 1 boss 400). Within each stratum it ranked the supported starts of unused runs by `sha256("rs129:" + case_id)`. 1,024 starts were chosen and 38,097 not chosen.
- **The panel.** `RS-129`, manifest sha256 `25c08353713c90101a18dac2769c4dde72d495d0d2dd78ec2d4d51a60496e94d` (the panel SHA). It has 4 shards of 256 cases, 24,173,919 record bytes, 1,024 distinct runs and panel indices 0–1,023. By act there are 700 Act 1 and 324 Act 2 cases; by kind, 562 boss and 462 elite. The Act 1 bosses were not quota'd: they fell as 145 Guardian, 134 Hexaghost and 121 Slime Boss. The builder recorded a clean learner at `G_1`. The annotations hold no seeds or record bytes; reset seeds live only in each shard's `cases.json`.
- **The arms.** Each arm was two jobs, `--kinds boss` (562 cases) and `--kinds elite` (462). S1 used 2 CPUs and a 3,600 s timeout per job. 10× used 8 CPUs and `--parallel 8`, with a 14,400 s timeout for boss and 7,200 s for elite. In the 10× arm, 14,231 boss decisions were searched, at 2.09 CPU-s each, and 7,424 elite decisions, at 1.68 CPU-s each.

## Collection supply and cost

`dx-col`: 64 chunks of 256 runs, `stage2-train` round 34, indices 0–16,383, played by the round-28 policy (sampled) with S1. `dx sources dx-col` exited 0. Its output, `~/scratch/spire-learn/distill-10x/r6.sources.json`, lists the 64 jobs, tiling 0–16,383 exactly once, with each job's `summary_sha256` and `fight_starts_sha256`.

**Supply.** I read the 64 attested `run/fight_starts.jsonl` files (read-only `python3 -I`). Each file's sha256 equals both the `fight_starts_sha256` that `dx sources dx-col` printed and the digest in its job record. I counted rows with `start_class == "supported"` and `kind` `elite` or `boss`, by `act` and `kind`:

| | Act 1 | Act 2 | Act 3 | Act 4 | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boss | 14,561 | 2,499 | 48 | 2 | 17,110 |
| Elite | 10,751 | 3,622 | 92 | 2 | 14,467 |
| **Total** | 25,312 | 6,121 | 140 | 4 | **31,577** |

- **Bosses by encounter.** Act 1: Guardian 4,859, Hexaghost 4,832, Slime Boss 4,870. Act 2: Bronze Automaton 891, The Champ 788, The Collector 820. Act 3: Awakened One 20, Donu and Deca 18, Time Eater 10. Act 4: the Corrupt Heart 2.
- **The whole file set.** 156,584 fight starts: 156,575 `supported` and 9 `censored`. The 9 censored starts are the last fights of the 9 censored runs, all `fight_cap`; one of them is an Act 1 elite. There were no Ruling-2 censors, and the C11 limit was 328 censored runs.
- **Against the plan.** The plan's 31,670 is the number of elite and boss rows in `pl-r29`'s `fights.jsonl` (16,384 unrecorded runs of round 29, played by the same policy): Act 1 14,590 boss and 10,660 elite, Act 2 2,558 and 3,728, Act 3 50 and 84. `dx-col` has 93 fewer supported starts (−0.3%). Its `fights.jsonl` has 31,578 elite and boss rows; the difference of one is the censored Act 1 elite start.
- **The thinning.** At 78/256 (30.5%), 31,577 starts thin to about 9,621. The spec's rule, `sha256("dx-keep:" + case_id)[0] < 78`, keeps 9,714 if the `case_id` is the fight-start file's own form, `run-NNNN/fight-NNN`. M2's plan must fix the exact case-id string. The decision's "about 9,700" holds either way.
- **Descriptive outcomes.** Mean floors 20.80, and Act 3 reached in 216 runs (`pl-r29`: 20.97 and 231, on other seeds).

**Cost.** `dx-col` reconciled 47,051.81 CPU-s (`lanes."dx-col".reconciled_cpu_s` in the close-lane log; also the sum of its 64 jobs' `charge_cpu_s`). Over its 16,384 completed runs that is **c = 2.872 CPU-s per run**, or 13.07 core-h. Chunks charged 682.8–784.5 CPU-s each.
- The lane was reserved at 19.55 core-h, from `dx-rss`'s c = 2.864 (11,732.16 CPU-s / 4,096 runs) with no factor; the spend at that c would have been 13.04 core-h.
- Observed per-run cost ratio: c is 1.057 × `pl-r29`'s 2.716 CPU-s per run. The two batches differ in round, seeds and the fights reached as well as in recording (`pl-r29` was unrecorded), so this ratio is not a measurement of recording overhead alone. The separate 1.06 planning factor is stage 3's measured recording overhead, which the spec applied once, to `dx-rss`'s reservation.
- The C11 abandon limit was 5 CPU-s per completed run.

## Budget (core-h)

Reconciled from `budget.json`: the sum of `charge_cpu_s` over each lane's jobs, divided by 3,600. Every DISTILL-10X lane is `closed`, and every job is `reconciled` with `end_status` `success`. Bound = cpus × (timeout + 300) / 3,600. Job walls are `charge_end_t − charge_start_t` from the job records, to 0.1 s. The "Spec" column is the spec's expected spend (M1 budget).

| Lane | Jobs | CPUs | Timeout (s) | Reserved | Reconciled | Spec | Lane wall | Job walls (s) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `dx-gated` | 2 | 4 | 3,600 | 6.00 | 0.43 | 0.05 | 6.7 min | 391.1 (`gym`), 1.0 (`censor`) |
| `dx-smoke-rec` | 1 | 8 | 600 | 2.00 | 0.03 | 0.03 | 16 s | 14.8 |
| `dx-smoke-eval` | 4 | 2, 8 | 3,600 | 21.70 | 0.07 | 0.3 | 53 s | 2.6, 2.1 (S1); 42.8, 35.0 (10×) |
| `dx-rss` | 16 | 8 | 600 | 7.07 | 3.26 | 3.3 | 12.8 min | 88.0–104.4 |
| `dx-rs-s1` | 2 | 2 | 3,600 | 4.40 | 0.09 | 0.3 | 3.8 min | 222.1 (boss), 109.9 (elite) |
| `dx-rs-10x` | 2 | 8 | 14,400 / 7,200 | 49.40 | 11.76 | 12–15 | 65.4 min | 3,920.1 (boss), 1,605.5 (elite) |
| `dx-col` | 64 | 8 | 600 | 19.55 | 13.07 | 13.2 | 51.3 min | 85.8–100.6 |
| **M1 total** | 91 | | | **110.12** | **28.71** | about 30 | | |

The smoke lanes together cost 0.10. Reconciled CPU-s: `dx-gated` 1,554.02, `dx-smoke-rec` 115.39, `dx-smoke-eval` 255.61, `dx-rss` 11,732.16, `dx-rs-s1` 336.32, `dx-rs-10x` 42,319.87, `dx-col` 47,051.81.

- **Per case, by kind** (each job's charge divided by its cases):

  | Arm | Boss (562 cases) | Elite (462 cases) | All 1,024 |
  | --- | ---: | ---: | ---: |
  | 10× | 29,819.61 CPU-s: **53.06 per case** | 12,500.26: **27.06** | 41.33 |
  | S1 | 224.31: **0.399** | 112.00: **0.242** | 0.328 |

  The 10× fight CPU per case, by stratum, from the arm summaries' `timings`, was: Act 1 boss 47.85 (largest 264.9), Act 1 elite 26.44, Act 2 boss 65.59 (largest 601.7), Act 2 elite 27.94. The 10× boss job used 7.6 cores on average over its 3,920.1 s wall.
- **Against the decision's §3.** The collection and smoke were costed at 23 core-h and spent 13.17 (`dx-col` plus both smoke lanes). The 10× arm was costed at 12 and spent 11.76.
- **Reservations.** The ratio of reconciled spend to reservation was 0.24 for the 10× arm and 0.67 for `dx-col`. Recipe-evaluation reservations are bounds at the full timeout: `dx-rs-10x`'s was 8 × 14,700 / 3,600 + 8 × 7,500 / 3,600 = 49.33, booked as 49.4.
- **The project.** 28.71 of the 205 core-h cap, leaving 176.29 for M2, which includes M2's 53.8 replay reserve. At booking, `dx-col`'s `spec` printed a commitment of 15.64 and room of 169.80.
- **The shared ledger.** 566.69 core-h before M1 (every lane closed, no HALT) plus 28.71 makes 595.40, against the 800 cap. The spec expected about 597.

## Caveats

- **Simulator only.** RNG-001 and TIME-001 apply to every figure. Nothing here is an original-game transfer claim.
- **One 10× sample per case.** The teacher is stochastic. Each case was played once, at research seed 2026121402, and S1 played each case once, argmax. A second teacher seed would give somewhat different per-case outcomes. H, as pre-registered, reads one paired play per case.
- **H is not a full-run outcome.** RS-129 is a panel of fight starts from the round-28 policy's own sampled runs (round 36, the training distribution). H says that, from those states, the 10× teacher wins more of the fight than S1. It does not measure floors, Act 3 rates or run wins, nor what happens after the fight, and it does not cover argmax run play. M2's report panel covers argmax full runs.
- **The strata are quotas, not the supply mix.** Act 2 makes up 31.6% of RS-129's cases (324 of 1,024) but 19.4% of `dx-col`'s elite and boss starts (6,121 of 31,577). The pooled win rates are panel rates, not per-run or per-fight rates.
- **Other limits.**
  - The per-stratum and per-boss figures, and their p-values, are descriptive. Only the pooled rule was pre-registered.
  - The five shared escapes are unexplained. Both arms counted them as non-wins, so they contributed no discordant pairs.
  - The teacher config comes from the gym-1.2.4 config directory, is uncalibrated in gym-1.2.9 (`--allow-uncalibrated`), and is pinned by SHA.
- **Ruling V.** M1's H arms are evidence for H only. M2 replays the S1 and 10× RS-129 arms at its own revision, so every arm its gate compares shares one revision.

## What's next

- **M2's plan,** written next under the spec's "M2 outline" (binding requirements 1–10), with one code PR as its design target. M2 labels `dx-col`'s elite and boss starts with `onemove-10x-v2`, fine-tunes S1b on CPU, gates DISTILL-10X on RS-129 (panel `25c08353…`) and then plays the three-arm report panel. Its gate is verbatim from the decision.
- **Measured inputs M2's plan should use:**
  - **Labelling supply.** 31,577 supported elite and boss starts, of which 31,433 are in Acts 1–2 (table above). At 78/256 that is about 9,621 fights, and 9,714 under the `dx-keep` rule with run-local case ids. Whether to thin uniformly or keep every Act 2 start is the user's question.
  - **Labelling cost.**
    - The 10× teacher's measured playing cost is 53.06 CPU-s per boss fight and 27.06 per elite fight (on RS-129's mix).
    - Weighted by `dx-col`'s supply, by stratum, it is about 39.65 CPU-s per fight. That is about 107 core-h for 9,700 fights, against the decision's 115. The weighting uses RS-129's per-stratum means (fight CPU from `timings`) and assumes the Act 2 means for the 144 Act 3 and Act 4 starts, which RS-129 does not cover.
    - This is the play-through cost only. The labeller's row-writing overhead was not measured. M2's requirement 2 sets c₁ from the first label chunk's reconciled CPU-s per attempted fight, and the decision's 170 core-h abandon rule applies to that projection.
  - **The RS-129 replays.**
    - S1 charged 0.09 core-h (job walls 222.1 s and 109.9 s), and 10× charged 11.76 (3,920.1 s and 1,605.5 s). An S1b arm should cost about what S1 did, since it has the same architecture.
    - Under the current timeouts the exact bounds are 4.33 and 49.33 core-h, 53.67 together. The 53.8 reserve, the sum of the rounded bookings 4.4 and 49.4, is about 4.5× the 11.85 spent, and it covers the current bounds. Shrinking it needs shorter timeouts, derived from these walls in M2's plan.
  - **Recording.** c = 2.872 CPU-s per recorded run (`dx-col`) and 2.864 (`dx-rss`), with chunk walls of 85.8–104.4 s at 8 CPUs.
  - **Room.** 176.29 core-h under the project cap, and 204.60 under the ledger's 800. At booking the 10× report arm alone needs at least 35.04 (spec, requirement 2).
- **Beads.** R7 also updates `spire_learn-stp`, `-dj9` and `-dlm`. That is left to the coordinator, with this document as the reference.
