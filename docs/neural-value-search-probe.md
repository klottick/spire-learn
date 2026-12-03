# Value-scored search probe (2026-12-03)

The expert-iteration loop the user chose would distil a search teacher into a student, put the student's value back into the search, and repeat. Before building that machinery, a pre-registered probe asked whether the search can already use a learned value usefully.

**The question.** A frozen one-move search can score each move with S1's learned value, either alone or blended with random play-outs. Does it play boss fights about as well as `onemove-10x-v2`, at no more search CPU per decision?

**Verdict: INCONCLUSIVE** under the pre-registered rule P.
- **Arm.** The frozen arm, `value-s1-l050` (half S1 value, half 32 play-outs), won 109 of 160 expert-panel boss cases. `onemove-10x-v2` won 120.
- **Estimate.** The paired difference is −6.9 points. Its 95% cluster-bootstrap interval is −14.1 to 0.0, which contains the −5-point margin.
- **Cost.** The arm used 1.16 s of search CPU per searched boss decision; the 10× teacher used 4.79 s. The cost condition holds.
- **Value alone.** The value-only arm played poorly in this setup: 22 of 170 development boss cases, against 67 for S1's own policy and 55 for 1× play-outs. A bounded check found no discrepancy in the checks it ran; its diagnostics suggest the value has difficulty ranking sibling moves.

**Scope.** Simulator results only (Spire Gym). RNG-001: Gym seeds are project seeds with no correspondence to original-game seeds or RNG. TIME-001: the Secret Portal's elapsed-time requirement is treated as met. These results are not evidence about the original game.

## Setup and provenance

- **Design and plan.** `docs/superpowers/specs/2026-12-03-value-search-probe-design.md` and `docs/superpowers/plans/2026-12-03-value-search-probe.md`, approved by the user after six Codex review rounds. Amendment 1 (below) was added after the native smoke-test and training-profile costs were seen, and before any development or confirmation result.
- **Code.**
  - PR #165: the `value-blend` teacher, its entry wiring, the cluster bootstrap and the confirmation validator, `scripts/neural/value_probe_confirm.py`.
  - PR #166: Amendment 1's speedups.
- **Learner revisions.** The four new runs (both development value arms and both confirmation arms) used `3739bb6965d2d4005db3d3f8d6556362fd2a20f1`, clean; the validator checked this in both confirmation arms' final launcher manifests. The archived development comparators used earlier clean heads (table below).
- **Simulator.** Ironclad A20 in Spire Gym v1.2.8, revision `6062571f6023f14ba64276776e4a65f5967a0189`, a clean release build, rules epoch `gym-1.2.4`, runtime profile `configs/neural/gym-1.2.8/runtime.json`. All runs are CPU only.
- **Observation.** Gym profile `StandardCombat`; schema `spire-gym-standard-combat-view-compact-v1` (fingerprint `49cd162a…`); capacity preset `standard-combat-compact-v1`. S1's checkpoint accepts the `standard-standalone` raw mode through the map `spire-learn-standard-combat-compact-v1@49cd162a…+gym-1.2.4`.
- **S1.** Checkpoint `dc05eaf0…`, training summary `2140e04d…`. The value is the `realised_v2` auxiliary head, which had validation MSE 0.150.
  - **Input.** Each successor's public compact observation, through `snapshot_common` and S1's own encoder.
  - **Check.** Every value arena's descriptor was checked against S1's view fingerprint and raw mapping.
- **Scoring.**
  - **Formula.** `score(a) = λ·V(a) + (1 − λ)·P(a)`.
  - **Resource rule.** `resource-v2`: a linear HP curve with potions priced in HP (12 HP by default, Fairy Potion 30, Fruit Juice 7.5).
  - **P(a).** The unchanged one-move play-out term: `resource-v2`, `no-potions-v2`, native play-outs of 80 steps.
  - **V(a).** The mean over 32 public successors of S1's value plus the `resource-v2` potion and max-HP bonus, clamped to [−1, 1]. Terminal successors get the exact `resource-v2` value. Refused branches score −1.
- **Arms.** Both use seed `2026120203` and are in `configs/neural/search-teacher-gym-1.2.4/teachers-value.json`.
  - `value-s1-l100`: λ = 1, no play-outs.
  - `value-s1-l050`: λ = 0.5, 32 play-outs.
- **Seeds.**
  - Confirmation decision seeds: `((seed + case_index) * max_steps + step) mod 2**64`, with `max_steps` 1,024.
  - Development decision seeds: `recipe_eval_entry`'s shard/local fight seed, then `(fight seed * fight_cap + k) mod 2**64` for decision k.
  - The value arena opens from a seed domain-separated from the play-out seed: the first 8 bytes of `sha256("spire-learn-value-arena-v1:<research seed>")`, read as an unsigned big-endian integer.
- **Outcome scoring.** Win-by-cap: victory = 1; death, escape and censored fights = 0. A missing row or a simulator fault invalidates the evidence rather than counting as a loss; none occurred.

**Resources.** All four new runs used 8 workers in one container with 12 CPUs and 24 GB, CPU only, one container at a time. No run had an out-of-memory kill.

| New run | Container peak memory | Wall time (development: `timing.wall_seconds`, including preflight; confirmation: `fight_run_wall_seconds`, after panel build and preflight) |
|---|---|---|
| Development `value-s1-l100` | 7.64 GB | 764 s |
| Development `value-s1-l050` | 7.66 GB | 1,295 s |
| Confirmation `value-s1-l050` | 8.92 GB | 1,820 s |
| Confirmation `onemove-10x-v2` | 22.81 GB | 4,398 s |

## Amendment 1: inference speedups, after profiling and before development

**Sequence.** The native smoke tests (two recorded fixture cases) showed the value arms costing about 2.2 s per searched decision (2.15 s for `value-s1-l050`, 2.24 s for `value-s1-l100`), above the 1.75 s eligibility threshold. A training-sample profile then found the cause. Amendment 1 was written after seeing those two costs and before any development or confirmation run, so no development or confirmation result had been seen.

**What the profile found.** 6 training-sample fights (not probe cases), seed `2026112500`, 1 worker in a 4-CPU container:
- **Cost.** Search CPU per searched decision was 2.38 s for `value-s1-l100`, 2.50 s for `value-s1-l050` and 1.57 s for `onemove-10x-v2` on the same fights. S1's forward pass was 92% of the value arm's CPU.
- **Duplicates.** Only 9,463 of 27,488 network-scored successor rows (34%) were distinct within the forward calls.
- **Unused work.** The auxiliary value depends only on the shared global context, not on the per-move policy path.

**The change.** Two score-preserving changes, up to floating-point differences from batch composition:
- byte-identical successors are scored once;
- a value-only forward pass skips the policy path.

**Checks.**
- **Same batch.** On real Gym frames, the value-only path is bit-exact against `forward` for the same batch.
- **Profile rows.** Rerun on the same 6 fights, cost fell to 0.50 s (`value-s1-l100`) and 0.64 s (`value-s1-l050`). Choices, fight outcomes and searched-decision counts (216 and 234) were identical. Exported scores were not bit-identical: 6 decisions per arm differed, by at most 4.17 × 10⁻⁷ (`value-s1-l100`) and 5.96 × 10⁻⁸ (`value-s1-l050`), consistent with batch-composition floating-point differences.
- **Native fixture.** Cost fell to 0.41 s (`value-s1-l100`) and 0.55 s (`value-s1-l050`), with unchanged outcomes and decision counts.

**What did not change.** The arms, seeds, threshold, selection rule and rule P.

## Development: RS-256 boss and elite cases

The 251 boss and elite cases of RS-256 (manifest `0d421a32…`): 170 bosses and 81 elites, states reached by our own runs. RS-256 has prior use: it served stage 3's G5 gate and the boss-wall probe. Every arm has a row for all 251 cases (251/251 matched pairs, none missing); the one capped fight is kept as a non-win. Comparator summaries are archived runs; their hashes were checked before use.

| Teacher | Boss wins (of 170) | Elite wins (of 81) | Search CPU per searched decision | Workers (CPUs, memory limit) | Learner |
|---|---|---|---|---|---|
| `value-s1-l100` (value only) | 22 (12.9%) | 36 | 0.88 s | 8 (12, 24 GB) | `3739bb6` |
| **`value-s1-l050` (frozen)** | **66 (38.8%)** | **59** | **0.95 s** | 8 (12, 24 GB) | `3739bb6` |
| S1 policy, no search | 67 | 58 | — | standalone policy eval (8 CPUs) | `37659bc` |
| `current-v2` (1× play-outs) | 55 | 52 | 0.17 s | 12 (12, 48 GB) | `3cbdc9c` |
| `onemove-10x-v2`, seed 203 | 85 | 63 | 1.75 s (1.745766) | 10 (10, 48 GB) | `3cbdc9c` |
| `onemove-10x-v2`, seed 204 | 92 | 64 | 1.73 s | 10 (10, 48 GB) | `3cbdc9c` |
| `onemove-32x-v2` | 92 | 62 | 5.61 s | 5 (5, 24 GB) | `85ef1e8` |

All learner heads were clean. CPU per decision depends on worker count and contention, so the rows are comparable only roughly.

**Selection (pre-registered).** An arm was eligible at ≤ 1.75 s per searched decision, the pre-registered rounding of the seed-203 10× cost (1.745766 s). Both arms qualified. The eligible arm with the most boss wins is frozen; exact ties would go to the lower cost, then to `value-s1-l050`. `value-s1-l050` (66 against 22) was frozen and recorded before confirmation.

**Boss discordance against `onemove-10x-v2` seed 203 (170 bosses).**

| Arm | Arm-only wins | 10×-only wins | Difference |
|---|---|---|---|
| `value-s1-l050` | 3 | 22 | −11.2 points |
| `value-s1-l100` | 0 | 63 | −37.1 points |

`value-s1-l050` reached the 1,024-step fight cap on one boss case, which counts as a non-win.

**New-run diagnostics.** The archived development summaries have no per-decision rows, so CPU by legal width is not available for development (confirmation below has it).

| | `value-s1-l100` | `value-s1-l050` |
|---|---|---|
| Search / fight CPU per case | 23.91 s / 24.08 s | 27.49 s / 27.61 s |
| Searched decisions | 6,795 | 7,255 |
| Root refusals | 14 | 10 |
| `value_refused` | 0 | 0 |
| Distinct network rows (after Amendment 1) | 251,531 of 1,190,547 (21.1%) | 264,899 of 1,173,588 (22.6%) |

## Correctness check of the value-only arm

Before confirmation, a bounded check looked for an implementation bug. S1's own policy played 6 training-sample fights (all 6 ended in victory) while the value-only teacher scored each of its 88 searched decisions. It found no discrepancy in the checks it ran:
- **Arena successors match real play.** For 61 chosen S1 moves whose 32 sampled scores were identical and whose successor kept the root's potions and max HP, the arena value matches the value of the real next position to within 2.7 × 10⁻⁷. Per-sample values reconstruct the reported means exactly.
- **Root value tracks the realised target.** Along S1's trajectory, root values correlate 0.53 with the realised `resource-v2` target, with mean absolute error 0.067. This measures root values, not errors in the differences between sibling moves.
- **Sibling gaps are small.** The median gap between the best and second-best move is 0.014; the mean Monte Carlo standard error per move is about 0.001, and 76% of moves had identical sampled scores.
- **It often disagrees with S1's policy.** The value's choice matches S1's on 39% of decisions (20% by chance). It picks ending the turn and using potions more often than S1.

Together these suggest the value has difficulty ranking sibling moves; the check does not show why. Blending with play-outs (λ = 0.5) recovered most of the loss on development.

## Confirmation: the expert boss panel

**The set.** The 256-case expert boss panel, rebuilt from the pinned recipe: 160 bosses and 96 elites from 61 source runs, at fuzz levels 0, 1, 2 and 4, each with 40 bosses and 24 elites.
- **No overlap.** Its manifest shares no case ID, environment reset seed or lineage ID with RS-256.
- **Prior use.** It is the historical S1/G5 expert panel. It also shifts the state source, from states S1 reached in our runs to fuzzed states from an expert's runs. Nothing in this probe was chosen on it.
- **Pairing.** 256/256 matched cases (160 bosses, 96 elites), none missing; censored fights are kept as non-wins.

**Validation.** Both arms played once at seed `2026120203`, 8 workers, step cap 1,024 and turn cap 500. `value_probe_confirm.py` validated both runs before scoring. The checks covered:
- launcher success and a clean learner at `3739bb6`;
- exclusive launch records with the pinned argv;
- the ordered manifest and per-decision research seeds;
- step coverage and decision-root classes;
- the pinned annotations (canonical digest `f2a44782…`).

**Rule P (160 boss cases).** The case-weighted estimate is −6.875 points. The cluster bootstrap resampled the 56 source runs, 10,000 times with seed `2026120301`, giving a 95% interval of −14.1 to 0.0.
- **Cost condition.** On each arm's own boss trajectories: the sum of `cpu_seconds` over validated `searched` rows, divided by the number of those rows. Arm 10,430 s / 8,957 = 1.164 s; 10× 27,801 s / 5,803 = 4.791 s. It holds.
- **GO** needed the cost condition AND a lower bound above −5.
- **NO-GO** needed a failed cost condition OR an upper bound below −5.
- The cost condition holds and the interval contains −5, so the verdict is **INCONCLUSIVE**.

The elite and all-case intervals and the case-level McNemar test below are descriptive.

| | `value-s1-l050` | `onemove-10x-v2` |
|---|---|---|
| Boss wins (of 160) | 109 | 120 |
| Boss outcomes | 109 won, 47 died, 4 censored at the turn cap | 120 won, 40 died |
| Boss cases won by only this teacher | 7 | 18 (exact McNemar p = 0.043) |
| Elite outcomes (of 96) | 85 won, 10 died, 1 escaped | 90 won, 4 died, 2 escaped |
| Elite difference | −5.2 points, interval −12.6 to +1.1 (46 runs) | |
| All cases (of 256) | 194 won | 210 won |
| All-case difference | −6.3 points, interval −11.2 to −1.5 (61 runs) | |

The 4 censored boss fights each hit the turn cap (500 actions in one turn) at 522 to 612 total steps; none reached the 1,024-step fight cap.

**Wins by act (arm / 10×).**

| Act | Boss | Elite | All |
|---|---|---|---|
| 1 | 26 / 30 (of 40) | 32 / 33 (of 36) | 58 / 63 (of 76) |
| 2 | 23 / 23 (of 32) | 20 / 23 (of 24) | 43 / 46 (of 56) |
| 3 | 48 / 54 (of 60) | 24 / 23 (of 24) | 72 / 77 (of 84) |
| 4 | 12 / 13 (of 28) | 9 / 11 (of 12) | 21 / 24 (of 40) |

**Wins by fuzz level (arm / 10×).**

| Level | Boss (of 40) | Elite (of 24) | All (of 64) |
|---|---|---|---|
| 0 | 25 / 32 | 23 / 24 | 48 / 56 |
| 1 | 29 / 30 | 22 / 24 | 51 / 54 |
| 2 | 30 / 32 | 19 / 23 | 49 / 55 |
| 4 | 25 / 26 | 21 / 19 | 46 / 45 |

**Costs and telemetry (all 256 cases).**

| | `value-s1-l050` | `onemove-10x-v2` |
|---|---|---|
| Search CPU per searched decision: boss (gated), elite, all | 1.16 s, 1.15 s, 1.16 s | 4.79 s, 3.01 s, 4.32 s |
| Search / fight CPU per case | 54.79 s / 54.97 s | 133.32 s / 133.35 s |
| Total search CPU | 14,026 s | 34,130 s |
| Searched decisions: boss, elite, all | 8,957, 3,123, 12,080 | 5,803, 2,102, 7,905 |
| All decision rows (per fight) | 12,933 (50.5) | 8,570 (33.5) |
| Root refusals | 17 | 11 |
| `value_refused` | 0 | — |
| Distinct network rows | 479,050 of 2,175,983 (22.0%) | — |

The arm makes more decisions per fight and its fights run longer, yet it uses about 41% of the 10× teacher's total search CPU.

**Search CPU by legal width (all 256 cases).** Decision rows have no separate width field. Width is the number of scored actions in a searched row's `values` map, which equals `simulations / samples` on every searched row of both arms.

| Legal width | Arm: decisions | Arm: CPU per decision | 10×: decisions | 10×: CPU per decision | Arm / 10× |
|---|---|---|---|---|---|
| 2–3 | 2,570 | 0.61 s | 1,574 | 1.42 s | 0.43 |
| 4–5 | 4,248 | 0.77 s | 2,126 | 2.60 s | 0.30 |
| 6–8 | 3,101 | 1.45 s | 2,494 | 4.47 s | 0.32 |
| 9–12 | 1,528 | 1.98 s | 1,316 | 7.70 s | 0.26 |
| 13–16 | 459 | 2.45 s | 316 | 12.22 s | 0.20 |
| 17–32 | 174 | 3.13 s | 79 | 15.51 s | 0.20 |

## Also reported

**Exhaust split (development boss cases).** E is true_grit, dark_embrace, feel_no_pain, second_wind, fiend_fire, burning_pact, corruption and sever_soul. All 170 boss cases joined to their deck flags: 81 decks hold a card in E and 89 do not.

| Teacher | With E (of 81) | Without E (of 89) |
|---|---|---|
| `value-s1-l100` | 13 (16.0%) | 9 (10.1%) |
| `value-s1-l050` | 28 (34.6%) | 38 (42.7%) |
| S1 policy | 27 (33.3%) | 40 (44.9%) |
| `onemove-10x-v2`, seed 203 | 37 (45.7%) | 48 (53.9%) |

The blend shows no apparent exhaust-specific advantage over the 10× teacher. The value-only arm had a higher rate in the exhaust stratum while performing poorly overall. These raw stratified rates are descriptive associations only.

**Approximation.** The potion and max-HP bonus is approximate when a successor changes potions or max HP. That affected 12.8% (development `value-s1-l100`), 11.0% (development `value-s1-l050`) and 9.63% (confirmation `value-s1-l050`: 209,599 of 2,175,983) of live network-scored rows. The terminal re-reference diagnostic covers immediate-terminal arithmetic only. It found zero gap except on victory rows with a max-HP change:
- 96 rows in development `value-s1-l100`, mean gap −0.0030;
- 262 rows in confirmation `value-s1-l050`, mean gap −0.0082.

**Caveats.**
- The thread environment differs between `recipe_eval_entry` (development) and `search_teacher_entry` (confirmation). Both confirmation arms shared one environment.
- The λ = 1 arm records play-out provenance fields although it ran no play-outs; `samples = 0` is authoritative.
- Development comparators are archived runs at other worker counts and learner heads (table above).

## Recommendation

What the probe shows:
- **Value alone.** In this setup, S1's value used alone at one-move depth played poorly (22 of 170 development bosses). The bounded check found no discrepancy in the checks it ran; its diagnostics suggest difficulty ranking sibling moves.
- **The blend.** Blended equally with 32 play-outs, on development bosses it won 66 against S1's 67 (17 blend-only, 18 S1-only), and 66 against 55 for 1× play-outs (20 blend-only, 9 1×-only; +6.5 points, exact McNemar p ≈ 0.061, descriptive). On expert bosses it was 6.9 points below the 10× teacher, at about a quarter of the search CPU per searched decision.
- **The rule.** The pre-registered rule cannot say whether that shortfall is within 5 points.

**Next decision.** Under rule P, the user decides whether to run a second seed.

**Untested options** for the round machinery (`spire_learn-sil.5`). The probe does not test either, and does not show that either is needed or better:
- training the value to rank sibling successors (for example on search-labelled siblings), not only to regress state outcomes;
- using the value as a prior or a play-out cutoff inside the 10× teacher, rather than replacing play-outs.

## Records

- **Pins (confirmation).** Recipe `5d53d065…`, panel `5f9a0f41…`, manifest `124f202e…`, ordered case list `17af9b30…`, annotation file `fe78e3d8…` (canonical annotations `f2a44782…`), arm configs `67bd37af…` (`value-s1-l050`) and `afd465f4…` (`onemove-10x-v2`). Per-case annotations and rows stay local.
- **Ledger.** `~/scratch/spire-learn/ledgers/2026-12-03-value-search-probe/progress.md`, which records every ruling.
- **Profile and check.** `~/scratch/spire-learn/value-probe/`.
- **Runs.** Gated root `artifacts/development/neural-combat/runs/gym-1.2.8/`:
  - `recipe-eval/value-s1-{l100,l050}-rs256-p8`; summary sha256 `4d78de96…` and `9753df8a…`.
  - `value-probe/confirm-a1-{value-s1-l050,onemove-10x-v2}`; summary sha256 `83464eb0…` and `5a3cfac1…`.
  - `value-probe/check-1` and `value-probe/profile-{1,2,3}`.
- **Confirmation report.** `~/scratch/spire-learn/value-probe/confirm/confirm-report-a1.json`.
- **Beads.** `spire_learn-sil.1` to `.4`.
