# Value-scored search probe (2026-12-03)

The expert-iteration loop the user chose would distil a search teacher into a student, put the student's value back into the search, and repeat. Before building that machinery, a pre-registered probe asked whether the search can already use a learned value usefully.

**The question.** A frozen one-move search can score each move with S1's learned value, either alone or blended with random play-outs. Does it play boss fights about as well as `onemove-10x-v2`, at no more search CPU per decision?

**Verdict: INCONCLUSIVE** under the pre-registered rule P.
- **Arm.** The frozen arm, `value-s1-l050` (half S1 value, half 32 play-outs), won 109 of 160 expert-panel boss cases. `onemove-10x-v2` won 120.
- **Estimate.** The paired difference is −6.9 points. Its 95% cluster-bootstrap interval is −14.1 to 0.0, which contains the −5-point margin.
- **Cost.** The arm used 1.16 s of search CPU per searched boss decision; the 10× teacher used 4.79 s. The cost condition holds.
- **Value alone.** Used without play-outs, S1's value ranks positions sensibly but cannot separate sibling moves. On development boss cases it won 22 of 170, against 67 for S1's own policy and 55 for 1× play-outs.

Simulator results only (Spire Gym), under RNG-001 and TIME-001. They are not evidence about the original game.

## Setup and provenance

- **Design and plan.** `docs/superpowers/specs/2026-12-03-value-search-probe-design.md` and `docs/superpowers/plans/2026-12-03-value-search-probe.md`, approved by the user after six Codex review rounds. Amendment 1 (below) was added before any development run.
- **Code.**
  - PR #165: the `value-blend` teacher, its entry wiring, the cluster bootstrap and the confirmation validator, `scripts/neural/value_probe_confirm.py`.
  - PR #166: Amendment 1's speedups.
- **Learner.** All development and confirmation runs used `3739bb6965d2d4005db3d3f8d6556362fd2a20f1`, clean. The validator checked the launcher's final manifests for both confirmation arms.
- **Simulator.** Ironclad A20 in Spire Gym v1.2.8, revision `6062571f6023f14ba64276776e4a65f5967a0189`, a clean release build, rules epoch `gym-1.2.4`, profile `configs/neural/gym-1.2.8/runtime.json`. All runs are CPU only.
- **S1.** Checkpoint `dc05eaf0…`, training summary `2140e04d…`. The value is the `realised_v2` auxiliary head, which had validation MSE 0.150.
  - **Input.** Each successor's public compact observation, through `snapshot_common` and S1's own encoder.
  - **Check.** Every value arena's descriptor was checked against S1's view fingerprint `49cd162a…` and raw mappings.
- **Scoring.**
  - **Formula.** `score(a) = λ·V(a) + (1 − λ)·P(a)`.
  - **P(a).** The unchanged one-move play-out term: `resource-v2`, `no-potions-v2`, native play-outs of 80 steps.
  - **V(a).** The mean over 32 public successors of S1's value plus the `resource-v2` potion and max-HP bonus, clamped to [−1, 1]. Terminal successors get the exact `resource-v2` value. Refused branches score −1.
  - **Arms.**
    - `value-s1-l100`: λ = 1, no play-outs.
    - `value-s1-l050`: λ = 0.5, 32 play-outs.
    - Both use seed `2026120203` and are in `configs/neural/search-teacher-gym-1.2.4/teachers-value.json`.
- **Resources.** 8 workers in one container with 12 CPUs and 24 GB, during the Petranaki GPU window. Container peak memory was 7.6–7.7 GB, with no out-of-memory kills.

## Amendment 1: inference speedups before development

**What the profile found.** Native tests showed the value arms costing about 2.2 s per searched decision, above the 1.75 s eligibility threshold. A profile on 6 training-sample fights, which are not probe cases, found the cause:
- **Cost.** S1's forward pass was 92% of the value arm's CPU. On the same fights, `value-s1-l100` cost 2.38 s per decision and `onemove-10x-v2` cost 1.57 s.
- **Duplicates.** Only 34% of the network-scored successors were distinct.
- **Unused work.** The auxiliary value depends only on the shared global context, not on the per-move policy path.

**The change.** Amendment 1 made two changes that leave every score unchanged:
- byte-identical successors are scored once;
- a value-only forward pass skips the policy path.

**Checks.**
- On real Gym frames, the value-only path is bit-exact against `forward`.
- On the same 6 fights, cost fell to 0.50 and 0.64 s per decision, with identical decision counts.
- On the native fixture, outcomes and decision counts were unchanged.

**What did not change.** The arms, seeds, threshold, selection rule and rule P. No development or confirmation result had been seen when the amendment was made.

## Development: RS-256 boss and elite cases

The 251 boss and elite cases of RS-256 (manifest `0d421a32…`): 170 bosses and 81 elites, states reached by our own runs. Comparator summaries are the archived probe runs; their hashes were checked before use.

| Teacher | Boss wins (of 170) | Elite wins (of 81) | Search CPU per searched decision |
|---|---|---|---|
| `value-s1-l100` (value only) | 22 (12.9%) | 36 | 0.88 s |
| **`value-s1-l050` (frozen)** | **66 (38.8%)** | **59** | **0.95 s** |
| S1 policy, no search | 67 | 58 | — |
| `current-v2` (1× play-outs) | 55 | 52 | 0.17 s |
| `onemove-10x-v2`, seed 203 | 85 | 63 | 1.75 s |
| `onemove-10x-v2`, seed 204 | 92 | 64 | 1.73 s |
| `onemove-32x-v2` | 92 | 62 | 5.61 s |

**Selection (pre-registered).** Both arms were eligible (≤ 1.75 s). The arm with the most boss wins, `value-s1-l050`, was frozen and recorded before confirmation.

**Development discordance against the 10× teacher (seed 203).** The arm won 3 boss cases that the 10× teacher lost, and lost 22 that it won: −11.2 points.

`value-s1-l050` hit the 1,024-step fight cap on one boss case, which counts as a non-win.

## Correctness check: why the value alone plays badly

Before confirmation, a bounded check looked for a bug. It played 6 training-sample fights with S1's own policy and recorded the value teacher's view of every decision. It found no bug:
- **Arena positions match real play.** Where a move is deterministic, the value of its arena successor matches the value of the real next position to within 2.7 × 10⁻⁷ (61 checked). Per-sample values reconstruct the reported means exactly.
- **The value points the right way.** Root values correlate 0.53 with the realised `resource-v2` target, with mean absolute error 0.067.
- **It cannot separate sibling moves.** The median gap between the best and second-best move is 0.014. That is far below the value's own error, while sampling noise is negligible: 76% of moves are deterministic.
- **It disagrees with S1's policy.** The value's choice agrees with S1's policy on 39% of decisions (20% by chance). It over-prefers ending the turn and using potions.

So with λ = 1, choices are decided by the value model's error. Blending with play-outs (λ = 0.5) recovers most of the loss, but on development boss cases it only matches S1's own policy (66 against 67).

## Confirmation: the expert boss panel

The 256-case expert boss panel rebuilt from the pinned recipe has 160 bosses and 96 elites from 61 source runs, at fuzz levels 0, 1, 2 and 4. It shares no case with RS-256. It is a historical S1 and G5 panel; nothing in this probe was chosen on it.

Both arms were played once at seed `2026120203`, 8 workers, step cap 1,024 and turn cap 500. `value_probe_confirm.py` validated both runs before scoring. The checks covered:
- launcher success and a clean learner at `3739bb6`;
- exclusive launch records with the pinned argv;
- the ordered manifest and per-decision research seeds;
- step coverage and decision-root classes;
- the pinned annotations (canonical digest `f2a44782…`).

**Rule P (160 boss cases).** The case-weighted estimate is −6.9 points. The cluster bootstrap resampled the 56 source runs, 10,000 times with seed `2026120301`, giving a 95% interval of −14.1 to 0.0.
- **GO** needed a lower bound above −5.
- **NO-GO** needed an upper bound below −5, or a failed cost condition.
- The interval contains −5, so the verdict is **INCONCLUSIVE**.

| | `value-s1-l050` | `onemove-10x-v2` |
|---|---|---|
| Boss wins (of 160) | 109 | 120 |
| Boss outcomes | 109 won, 47 died, 4 hit the step cap | 120 won, 40 died |
| Boss cases won by only this teacher | 7 | 18 (exact McNemar p = 0.043, descriptive) |
| Elite wins (of 96) | 85 | 90 (−5.2 points, interval −12.6 to +1.1) |
| All cases (of 256) | 194 | 210 (−6.3 points, interval −11.2 to −1.5) |
| Search CPU per searched decision: boss (gated), all | 1.16 s, 1.16 s | 4.79 s, 4.32 s |
| Total search CPU, all 256 cases | 14,026 s | 34,130 s |

**By act (boss wins, arm against 10×).**
- Act 1: 26 against 30 (of 40).
- Act 2: 23 against 23 (of 32).
- Act 3: 48 against 54 (of 60).
- Act 4: 12 against 13 (of 28).

**By fuzz level (boss wins).**
- Level 0: 25 against 32.
- Level 1: 29 against 30.
- Level 2: 30 against 32.
- Level 4: 25 against 26.

The arm makes more decisions per fight (12,080 against 7,905 in total), and its fights run longer. It still uses about 41% of the 10× teacher's total search CPU.

## Also reported

- **Exhaust split (development boss cases).** E is true_grit, dark_embrace, feel_no_pain, second_wind, fiend_fire, burning_pact, corruption and sever_soul.
  - The strata hold 81 decks with an exhaust card and 89 without.
  - Every teacher wins less often with exhaust in the deck:
    - `value-s1-l050`: 34.6% with, 42.7% without;
    - `onemove-10x-v2`: 45.7% with, 53.9% without;
    - S1: 33.3% with, 44.9% without.
  - Value-scored search shows no special strength on exhaust decks. This is an association only.
- **Approximation.** On development, potions or max HP changed for 12.8% (`value-s1-l100`) and 11.0% (`value-s1-l050`) of the network-scored successors, so the bonus was approximate there. The terminal re-reference diagnostic, which covers immediate-terminal arithmetic only, found zero gap except on 96 `value-s1-l100` victory rows with a max-HP change (mean gap −0.003).
- **Caveats.**
  - The thread environment differs between `recipe_eval_entry` (development) and `search_teacher_entry` (confirmation). Both confirmation arms shared one environment.
  - The λ = 1 arm records play-out provenance fields although it ran no play-outs; `samples = 0` is authoritative.
  - Development comparators ran at `--parallel 10` on earlier learner heads.

## Recommendation

What the probe shows:
- **Value alone.** S1's value, used alone at one-move depth, is not a usable move evaluator. Its error is larger than the differences between sibling moves.
- **The blend.** Blended equally with 32 play-outs, it plays at roughly S1's own level. That is clearly better than 1× play-outs on development (66 against 55 boss wins), but about 7 points below the 10× teacher on expert bosses, at about a quarter of the CPU per decision.
- **The rule.** The pre-registered rule cannot say whether that shortfall is within 5 points. Under rule P, the user decides whether a second seed is worth running.

Two things this suggests for the round machinery (`spire_learn-sil.5`), not shown by this probe:
- **Training target.** A value trained for move ranking would need training that targets differences between sibling successors (for example on search-labelled siblings), not only state outcome regression.
- **Use of the value.** Using the value as a prior or a play-out cutoff inside the 10× teacher may be a better first step than replacing play-outs.

## Records

- **Ledger.** `~/scratch/spire-learn/ledgers/2026-12-03-value-search-probe/progress.md`, which records every ruling.
- **Profile and check.** `~/scratch/spire-learn/value-probe/`.
- **Runs.** Gated root `artifacts/development/neural-combat/runs/gym-1.2.8/`:
  - `recipe-eval/value-s1-{l100,l050}-rs256-p8`; summary sha256 `4d78de96…` and `9753df8a…`.
  - `value-probe/confirm-a1-{value-s1-l050,onemove-10x-v2}`; summary sha256 `83464eb0…` and `5a3cfac1…`.
  - `value-probe/check-1` and `value-probe/profile-{1,2,3}`.
- **Confirmation report.** `~/scratch/spire-learn/value-probe/confirm/confirm-report-a1.json`.
- **Beads.** `spire_learn-sil.1` to `.4`.
