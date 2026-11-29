# Search distillation on Gym v1.2.5

This document reports Task 15 of the distillation parts 3–5 plan (`docs/superpowers/plans/2026-11-27-distillation-parts-3-5.md`) against the design spec `docs/superpowers/specs/2026-11-21-search-distillation-design.md`. The project distils the one-move search teacher `current-v2` (`docs/neural-teacher-value-v2.md`) into reflex students: a labelled dataset of 1.53 million teacher rows, the existing feed-forward network S1 and an entity transformer S2, then PPO started from distilled weights and verdicts on gates G2–G4. It also reports gate R1 and the run panel (`docs/neural-full-run-panel.md`) and the bounded PPO decline diagnostic (plan delta 17).

**This is a cut-down run, and the cuts matter for every verdict.** User rulings of 2026-11-29 shortened the transformer stage, so S3 (the transformer with card metadata) was never trained, only one transformer size and one learning rate were run, and the data curve has one seed. Section "What was run, and what was not" lists every cut. All results are simulator results on reconstructed public-run states, under RNG-001 and TIME-001. No original-game transfer is claimed, and only aggregates are published.

## Provenance

- **Gym.** Labelling, training, evaluation and the PPO arms ran on release v1.2.5, revision `731fca0e0341d80e7cf08a8be7a03be1fa32c3f1`, a clean release build, inside rules epoch `gym-1.2.4`. Profile `configs/neural/gym-1.2.5/runtime.json`. The PPO controls r1 and r2 ran earlier on v1.2.4, revision `673eb8f220023b0c95401bbf96bec814a359457b`, in the same epoch (`docs/neural-standard-baseline-gym-1.2.4.md`). Both are drop-ins, and v1.2.5 reproduced v1.2.4 on the 200-fight determinism check, so the PPO controls are paired with the v1.2.5 results on the same cases.
- **Gym v1.2.6.** v1.2.6 (revision `c5b79b9e60c41283760b7418ed26cc6b8edb2dd1`) fixes the Gym fault `spire-3zm` that cost one label chunk (see "The dataset"). It was adopted as a further drop-in on 2026-11-29 (`docs/neural-gym-v1-migration.md`), after every result here was produced. `current-v2` on the selection and boss panels (233 and 180 wins) and the 200-fight `current` check are row-for-row identical on v1.2.6. The dataset stays as labelled on v1.2.5 (ruling Z2), and no result below was rerun on v1.2.6.
- **Learner.** Every run used a clean tracked tree (the runner manifests record the revision, and no run had dirty paths). Training summaries themselves record "git unavailable", so the revisions below come from the runner manifests.

  | Work | Learner revision |
  | --- | --- |
  | Labelling | `6c66859` (first pilot), `2ee5d77` (chunks 1008 and later), `8589f5b` (chunks resumed after a restart) |
  | S1 pilot (seed 1) | `befac26` |
  | S1 learning-rate runs | `c100490` |
  | S1 τ runs | `e8c89cf` |
  | S1 seed 2, and both S1 panel evaluations | `a2518b1` |
  | S2 Medium runs and evaluations | `a28b4ac` |
  | S1 run panel | `870dce8` |
  | PPO pilots | `2212edb` |
  | Distilled PPO arms and decline branches | `e858fc0` |
  | Teacher panel runs (`current-v2`) | `b612e35` |

- **Recipe and panels.** Recipe `configs/neural/baalorlord-standard-gym-1.2.4/recipe.json` (SHA-256 `5d53d065…`), state table `3121570f…`. Selection panel SHA-256 `338fcbef…` (manifest `95727539…`) and boss panel `5f9a0f41…` (manifest `124f202e…`), 256 cases each, as described in `docs/neural-standard-baseline-gym-1.2.4.md`. Run panel identity `098eb73c…` (`docs/neural-full-run-panel.md`).
- **Dataset.** Manifest `distill/dataset-v1/dataset.json`, SHA-256 `f1af38cba5d096660e99521362384f5986ac77772bd39073a4341e4452afc8d7` (relative paths). Labelling seed 2026112702, teacher `current-v2` (teacher config `df81b2d7…`, teachers file `c270eb24…`).
- **Seeds.** The training seeds are 1 and 2 (`run_metadata.seed`). The panel evaluations are deterministic argmax. PPO seeds are those of the baseline plans (r1, r2) and, for decline arms, 5101 or 9101 (below). GPU nondeterminism is not claimed away.
- **Budgets.** The labelling used 189.3 core-hours of fight CPU. Supervised training and validation used 6.0 GPU-hours of wall time over the eight runs reported here, plus 1.25 hours spent waiting on the shared GPU (`gpu_wait`). Details are in "Budgets".
- **Scope.** Simulator results only. RNG-001: project-owned reproducible randomness is not seed-for-seed or bit-for-bit original-game RNG parity. TIME-001: the full-run Secret Portal elapsed-time assumption is retained and not validated here (it touches only the run panel). The Standard panels start from recorded states of one expert player's runs, so they measure combat with that player's decks. No original-game transfer is claimed.

## Results in short

- **Distillation worked.** The S1 students win 233 and 225 of 256 selection-panel cases, against 233 for the `current-v2` teacher and 179 and 166 for the PPO controls. On the boss panel S1 wins 172 and 156, the teacher 180 and PPO 102 and 89. A reflex student with 356,324 parameters, playing one forward pass per move, matches the one-move search on the selection panel (seed 1) or comes within 8 wins of it (seed 2), and trails it by 5 to 24 wins on the boss panel.
- **G2 passes, on S1 and S2 only.** S1 beats PPO (113 wins to 5 on the discordant selection cases, exact p 1.1 × 10⁻²⁷, +21.6 percentage points) and so does S2 Medium (109 to 5, p 1.5 × 10⁻²⁶, +20.7). S3 was not trained, so the gate ran on the two available arms with its pre-registered α of 0.0167 per test.
- **G3 fails, for S2 Medium only.** The transformer does not beat S1 on identical data: 15 wins to 20 on the pooled discordant cases (p 0.50, −1.0 points), with selection wins 231 and 223 against 233 and 225. S2 has lower validation regret (0.0387 and 0.0386 against 0.0397 and 0.0403) and runs 2.3 times faster on one CPU thread on the selection frame (5.1 ms against 11.7 ms; 1.7 times on the boss frame). Only one transformer size and one learning rate were run, and S3 was not, so this verdict does not cover the transformer family. On the boss panel S2 leads in both seed pairs (175 and 171 wins against 172 and 156); the pooled test is not significant (56 to 39, p 0.10), and the boss panel is not gated.
- **G4 passes, but PPO makes the student worse.** The distilled-start PPO arm beats the from-scratch baselines (69 to 32 pooled, p 3.0 × 10⁻⁴, +7.3 points, and 202 and 185 wins against 179 and 166). It does so by starting far ahead: the distilled student before any PPO wins 233 and 225, and every PPO checkpoint of both arms is lower, with finals at 202 and 185 (75 to 4 against the start, p 5.2 × 10⁻¹⁸). On the boss panel the arms fall from 172 and 156 to 121 and 108. PPO's win/loss objective undoes part of what distillation taught. "Distillation alone is the result" (the spec's fallback for a failed G4) is the better description, although the gate itself passes.
- **The decline diagnostic is inconclusive by its pre-registered reading.** Both arm-A branches score 170 and 171 against the 186 they start from, so the decline reproduced after branching. The no-level-4 branches score 166 and 184: B1 does not beat its paired A run, B2 does, and only B1 falls below the band. Reading line 4 holds. The boss panel is reported alongside: all four branches fall there (A 76 and 104, B 91 and 93, from 108), so dropping level 4 does not prevent the boss-panel decline.

- **Student agreement is near the teacher's own ceiling.** On the validation set the students agree with the labelled choice 0.41 to 0.42 of the time (strict) and 0.50 to 0.52 (tie-aware). The teacher's own rerun agrees with its recorded choice 0.4315 and 0.593 on sampled selection decisions. Weak labels, not network capacity, are therefore the likelier limit of agreement. On the panels, the students agree with the teacher's recorded first decision in 0.38 to 0.44 of 256 cases (selection) and PPO in 0.22 to 0.24.
- **HP kept.** On the selection panel the students keep 0.54 to 0.57 of max HP (teacher 0.623, PPO 0.35 to 0.39). On the boss panel they keep 0.31 to 0.34 (teacher 0.391, PPO 0.16 to 0.18).
- **Run panel (reported only).** Played over 64 full Ironclad A20 runs, S1 seed 1 reaches 12.17 floors on average and S1 seed 2 11.31, against 11.91 for `current-v2`, 7.81 for `current` and 7.23 for PPO r1. Neither student differs from `current-v2` (sign test p 0.71 and 0.20). No run of any player wins.
- **Size and data trends.** One transformer size (5.45M parameters) against S1 (0.36M) is a two-point size trend. On the data curve (25%, 50% and 100% of the training shards, one seed), selection wins go 222, 227 and 233, boss wins 159, 161 and 172, and validation regret 0.0411, 0.0401 and 0.0397. More labels from the same teacher help a little, with diminishing returns in regret. The panel steps are within the two S1 seeds' spread (8 selection and 16 boss wins), so this is a trend, not a measured gain.


## What was run, and what was not

The plan asked for more than was run. User rulings cut the transformer stage, and one earlier ruling changed what counts as the final S1 seed 1.

| Plan item | What happened |
| --- | --- |
| Gym pin | The plan pinned v1.2.5 and every result here is on it. Z1: v1.2.6 was adopted afterwards as a drop-in, with identical determinism checks; nothing was rerun. |
| Dataset | Z2: `dataset-v1` stays frozen, with label chunk 1168 (shards 1168–1175) excluded, so every student trains on S1's data. |
| Final S1, seed 1 | Y: the S1 pilot is the final S1 seed 1. Its settings (learning rate 3e-4, the middle τ) were fixed by the plan before the pilot and confirmed on validation by the searches. Only seed 2 was trained as a separate final run. |
| S1 searches | Done on validation, one seed: learning rate (1e-4, 3e-4, 1e-3) and τ (p25, p50, p75). |
| M3 transformer stage | Z3 cut it down: one transformer profile, then S2 Medium at 3e-4 with the shared middle τ and `bucket` number encoding, two seeds, on both panels. **Not run:** the Small and Large sizes, a learning-rate search for S2, the number-encoding search, the size selection by validation, S3 and the full Task 12 grid. The ruling says to expand to the grid only if S2 clearly beats S1 on the boss panel; it did not (S2 leads in both boss seed pairs, but the pooled test is not significant), so the plan went on to M4. |
| G2 and G3 | Z4: S3 was not trained, so G2 ran on S1 and S2 and G3 on S2 against S1. The α values are the pre-registered ones for three and two tests, kept although fewer tests ran. |
| Data curve | One seed (S1 at 25% and 50% of the training shards, 17,120 steps each), by ruling. The transformer data curve was not run. |
| PPO arm | Two full runs from S1 seeds 1 and 2 (exported, critic rescaled), PPO learning rate 1e-4 chosen by the pilot. |
| Decline diagnostic | Four quarter-length branches from r2's 75% checkpoint (delta 17). |

## The dataset

The labeller played train-split Ironclad A20 fights from shards 1000 to 1263 with `current-v2` (32 native tiered playouts per legal action, `resource-v2` values, 80 playout steps). One fight in five was a mixed fight: PPO r1's final checkpoint made some of the moves, so the dataset also holds states the student itself can reach. Fuzz levels 0, 1, 2 and 4 follow the recipe's final-quarter mix. Twenty-five of the 505 Ironclad train runs (5%, chosen by hash) were held out and their fights labelled into the validation set only.

The dataset is 32 chunks: the pilot (shards 1000–1007) and 31 label chunks of 8 shards (1008–1263 without chunk 1168).

- **Chunk 1168 is excluded.** A worker faulted on a search branch (`spire-3zm`: a public search branch faulted on its first step in a fuzzed level-4 state, while the live environment stepped the same action without a fault). The rerun, with the worker-fault message fixed to carry the case, reproduced it deterministically. A Gym fault is an error, not a loss and not a censor, so the chunk was set aside and the user ruled to drop it (shards 1168–1175) with a record. The Gym fixed the fault in v1.2.6; by ruling Z2 the chunk stays out.
- **Labelling is reproducible.** The pilot was relabelled and all 1,216 shard files were byte-identical.

| Quantity | Value |
| --- | ---: |
| Fights | 65,536 (52,430 teacher, 13,106 mixed) |
| Fights by series | 62,442 train, 3,094 validation |
| Decisions | 1,538,090 (1,214,527 teacher, 323,563 mixed) |
| Rows stored | 1,534,066 (train 1,460,864, validation 73,202) |
| Rows with a teacher value target | 1,211,396 (teacher fights only) |
| Roots searched / single legal action / refused | 1,397,436 / 127,794 / 8,836 |
| All-tie share of searched decisions | 0.0958 (133,825 rows) |
| Fight outcomes (teacher fights) | 46,133 victories, 6,057 deaths, 235 escapes, 5 censored |
| Fight outcomes (mixed fights) | 10,845 victories, 2,153 deaths, 106 escapes, 2 censored |
| Censored fights | 7 of 65,536 (0.011%): 1 fight cap, 6 turn cap |
| Rows kept from turn-capped fights | 196 (policy only); 3,000 dropped; the fight-capped fight kept none (1,024 dropped) |
| Observation round trips verified | 30,929 |
| Size on disk | 10.2 GB (6.6 KB per row) |
| Fight CPU | 189.3 core-hours |

The 8,836 refused roots are decisions where Gym declined to build a public search root (0.63% of attempts). The teacher played them with the declared heuristic and they carry no policy label. The classes were: a hidden pre-rolled value shown by damage (3,456), a card read a hidden intent (2,224), draw knowledge exceeding the exact model (1,078), an executed enemy move not identifiable (1,033), a nested card play holding an enemy target (777), queued random-target plays (Distilled Chaos 226, Mayhem 34, Havoc 5, repeat 1) and generated cards held unoffered (2).

The dataset gives the S1 pilot 6.0 passes over its 1,460,864 training rows (17,120 steps of 512 rows). The settings were fixed once, from the pilot: `gradient_steps` 17,120, and τ candidates of 0.01 (p25, at the floor), 0.021474 (p50, the middle) and 0.065575 (p75), computed on the pilot's 46,150 training rows (41,827 searched, 37,469 with a positive gap).

Labels are search labels allowed under the spec's "A rule that changes"; the labeller's seeds and search statistics are provenance, never network inputs. Networks received public observations and legal masks only.

## R1 and the run panel

Gate R1 passed before labelling started: `current-v2` reached more floors than `current` in 42 of 64 paired runs and fewer in 2 (sign test p 1.1 × 10⁻¹⁰), with no capped run, and the dataset teacher was kept (`docs/neural-full-run-panel.md`).

After training, both S1 seeds played the same 64 runs (same seeds, same non-combat heuristic `noncombat-heuristic-v1`) as a `student:` combat player, using each student's chosen checkpoint with deterministic argmax. This is reported only, not gated.

| Player | Mean floors | Median | Min–max | Deaths, act 1 / 2 | Act 1 boss entries | Act 1 boss clears | HP at Act 1 boss entry | Potions per run | Act 1 HP lost per non-boss fight | Wins |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `current` | 7.81 | 7 | 4–20 | 63 / 1 | 8 | 1 | 0.485 | 1.30 | 16.2 | 0 |
| `current-v2` | 11.91 | 10 | 6–28 | 59 / 5 | 28 | 5 | 0.720 | 2.36 | 8.3 | 0 |
| PPO r1 (reference) | 7.23 | 6 | 3–16 | 64 / 0 | 4 | 0 | 0.530 | 1.78 | 15.1 | 0 |
| S1 seed 1 | 12.17 | 10 | 5–33 | 55 / 9 | 23 | 9 | 0.697 | 2.84 | 9.5 | 0 |
| S1 seed 2 | 11.31 | 10 | 4–21 | 60 / 4 | 24 | 4 | 0.701 | 2.69 | 9.9 | 0 |

The `current`, `current-v2` and PPO r1 rows repeat the R1 document. All five players had no censored run, no refused search root and no heuristic fallback. Seed 1 also entered one Act 2 boss fight and died there. "Act 1 HP lost per non-boss fight" is `hp_start − hp_after_cleanup` over Act 1 fights other than the boss, a death counting 0 HP after.

Paired against the same 64 run seeds (rank key: floors reached, then victory):

| Comparison | Higher | Lower | Ties | Sign test p | Mean floor difference (95% bootstrap CI) |
| --- | ---: | ---: | ---: | ---: | --- |
| S1 seed 1 vs `current-v2` | 13 | 16 | 35 | 0.71 | +0.27 (−1.19 to 1.77) |
| S1 seed 2 vs `current-v2` | 11 | 19 | 34 | 0.20 | −0.59 (−1.89 to 0.67) |
| S1 seed 1 vs PPO r1 | 45 | 1 | 18 | 1.3 × 10⁻¹² | +4.94 (3.56 to 6.41) |
| S1 seed 2 vs PPO r1 | 43 | 2 | 19 | 5.9 × 10⁻¹¹ | +4.08 (3.05 to 5.12) |
| S1 seed 1 vs `current` | 40 | 4 | 20 | 1.7 × 10⁻⁸ | +4.36 (2.94 to 5.86) |
| S1 seed 2 vs `current` | 38 | 3 | 23 | 1.1 × 10⁻⁸ | +3.50 (2.42 to 4.62) |
| S1 seed 1 vs S1 seed 2 | 21 | 11 | 32 | 0.11 | +0.86 (−0.25 to 2.11) |

Bootstrap: 10,000 resamples, seed 20261127, as in R1. The students are about as good over whole runs as the teacher that labelled them, and clearly better than PPO. Like R1, this panel mostly tests Act 1: 55 and 60 of the 64 runs still end there. The limits of R1's reading (the heuristic and decks limit these runs as much as combat) apply here unchanged.

## The searches

All choices were made on validation with one seed, never on a panel (plan delta 12). The regret is the mean teacher-value regret `max v − v(student argmax)` over validation searched decisions that are not all-way ties (62,046 rows). "Chosen" is the checkpoint the trainer kept: the lowest-regret evaluation, with near-ties within one run-level standard error resolved to the lowest value loss. Evaluations ran every 1,000 steps and at the last step (18 per run).

| Run | Parameters | Chosen step | Regret at chosen | Lowest regret seen | Value loss at chosen | Strict agreement | Tie-aware agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1, lr 3e-4, middle τ (seed 1; the pilot) | 356,324 | 15000 | 0.0397 | 0.0396 | 0.1278 | 0.410 | 0.504 |
| S1, lr 1e-4 | 356,324 | 14000 | 0.0429 | 0.0427 | 0.1236 | 0.395 | 0.490 |
| S1, lr 1e-3 | 356,324 | 17120 | 0.0401 | 0.0398 | 0.1249 | 0.413 | 0.508 |
| S1, τ = 0.01 (p25, floored) | 356,324 | 16000 | 0.0398 | 0.0396 | 0.1248 | 0.419 | 0.513 |
| S1, τ = 0.0656 (p75) | 356,324 | 17000 | 0.0406 | 0.0404 | 0.1180 | 0.405 | 0.500 |
| S1 seed 2 (final) | 356,324 | 16000 | 0.0403 | 0.0402 | 0.1368 | 0.413 | 0.508 |
| S2 Medium seed 1 | 5,448,612 | 17000 | 0.0387 | 0.0387 | 0.1301 | 0.423 | 0.516 |
| S2 Medium seed 2 | 5,448,612 | 17120 | 0.0386 | 0.0386 | 0.1458 | 0.421 | 0.515 |

**Learning rate (S1).** 3e-4 has the lowest regret, 0.0397 against 0.0401 at 1e-3 and 0.0429 at 1e-4. The plan sends candidates within one run-level SE of the best to 3e-4 if it is among them, and 3e-4 is the best, so both rules give 3e-4. The 1e-4 curve starts higher (0.0514 at step 1,000) and flattens at about 0.0427. The 1e-3 curve is noisier (it jumps to 0.0418 at step 10,000 before settling near 0.040).

**τ (S1, at 3e-4).** The middle τ, 0.021474, has the lowest regret (0.0397; τ 0.01 gives 0.0398 and τ 0.0656 gives 0.0406). The tie rule also picks the middle (nearest to τ_mid). All students share it. The sharper τ gives slightly higher strict agreement (0.419 against 0.410), and the softest τ the lowest value loss (0.118 against 0.128); neither was the criterion.

**Not searched** because of ruling Z3: S2's learning rate (it used S1's 3e-4), S2's number encoding (`bucket` was used, so it was neither compared nor chosen against), and S2's size (Medium only).

**Selection pressure.** The plan expects S2 to be selected harder than S1 on the same 25 validation runs, because it has more searches. With the searches cut, S2 got only the checkpoint choice that S1 got, so the pressure is similar here. All students' validation figures, and S1's search figures especially, are optimistic to the extent that choices were made on those 25 runs (the validation set is 25 runs and 73,202 rows).

## Strength on the two panels

Wins out of 256 on the selection panel, final evaluations (the students' chosen checkpoints; the PPO and distilled arms' last checkpoints), deterministic argmax, 1,024 actions per fight and a 500-action turn cap. Win share counts all 256 cases; escapes and censors are neither wins nor losses. HP kept is `hp_after_cleanup` over the case's starting max HP, over completed fights (wins, deaths and escapes), as `scripts/neural/teacher_audit.py` defines it.

HP kept is recomputed per case from each run's case records (teacher_audit's definition), so it can differ from the evaluation summaries' `mean_hp_retention` by 0.001 to 0.002.

| Player | Wins | Deaths | Escapes | Censored | Win share of 256 | HP kept, completed | HP kept, wins only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Search teacher `current` (v1) | 233 | 23 | 0 | 0 | 0.910 | 0.380 | 0.417 |
| Search teacher `current-v2` | 233 | 22 | 0 | 1 | 0.910 | 0.623 | 0.681 |
| S1 seed 1 | 233 | 21 | 0 | 2 | 0.910 | 0.555 | 0.605 |
| S1 seed 2 | 225 | 27 | 1 | 3 | 0.879 | 0.541 | 0.604 |
| S2 Medium seed 1 | 231 | 23 | 1 | 1 | 0.902 | 0.574 | 0.629 |
| S2 Medium seed 2 | 223 | 31 | 0 | 2 | 0.871 | 0.549 | 0.626 |
| PPO r1 final | 179 | 72 | 1 | 4 | 0.699 | 0.387 | 0.539 |
| PPO r2 final | 166 | 88 | 1 | 1 | 0.648 | 0.349 | 0.530 |
| Distilled PPO r1 final | 202 | 53 | 0 | 1 | 0.789 | 0.390 | 0.492 |
| Distilled PPO r2 final | 185 | 69 | 1 | 1 | 0.723 | 0.421 | 0.575 |

The PPO rows are the v1.2.4 baselines r1 and r2, seed-paired with S1 seeds 1 and 2 in the gates. Baalorlord's recorded outcomes win 63 of the 64 level-0 entries on this panel; the level-0 column below gives each player's wins there.

Wins by fuzz level (64 cases each) and room kind:

| Player | L0 | L1 | L2 | L4 | Monster | Elite | Boss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Search teacher `current` (v1) | 58 | 60 | 58 | 57 | 139 | 67 | 27 |
| Search teacher `current-v2` | 57 | 61 | 56 | 59 | 139 | 69 | 25 |
| S1 seed 1 | 59 | 60 | 59 | 55 | 134 | 71 | 28 |
| S1 seed 2 | 57 | 61 | 55 | 52 | 135 | 66 | 24 |
| S2 Medium seed 1 | 61 | 59 | 56 | 55 | 136 | 68 | 27 |
| S2 Medium seed 2 | 57 | 59 | 58 | 49 | 137 | 62 | 24 |
| PPO r1 final | 45 | 47 | 47 | 40 | 129 | 38 | 12 |
| PPO r2 final | 45 | 39 | 42 | 40 | 119 | 34 | 13 |
| Distilled PPO r1 final | 49 | 55 | 53 | 45 | 125 | 57 | 20 |
| Distilled PPO r2 final | 48 | 48 | 44 | 45 | 123 | 48 | 14 |

The selection panel has 140 monster, 76 elite and 40 boss cases.

**Boss panel.** 96 elite and 160 boss cases, 64 per fuzz level. Baalorlord's recorded outcomes win 63 of the 64 level-0 entries here too.

| Player | Wins | Deaths | Escapes | Censored | Win share of 256 | HP kept, completed | HP kept, wins only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Search teacher `current` (v1) | 176 | 78 | 2 | 0 | 0.688 | 0.253 | 0.362 |
| Search teacher `current-v2` | 180 | 74 | 2 | 0 | 0.703 | 0.391 | 0.550 |
| S1 seed 1 | 172 | 81 | 2 | 1 | 0.672 | 0.344 | 0.504 |
| S1 seed 2 | 156 | 98 | 2 | 0 | 0.609 | 0.314 | 0.508 |
| S2 Medium seed 1 | 175 | 80 | 1 | 0 | 0.684 | 0.332 | 0.484 |
| S2 Medium seed 2 | 171 | 83 | 2 | 0 | 0.668 | 0.333 | 0.493 |
| PPO r1 final | 102 | 148 | 2 | 4 | 0.398 | 0.180 | 0.434 |
| PPO r2 final | 89 | 165 | 2 | 0 | 0.348 | 0.156 | 0.438 |
| Distilled PPO r1 final | 121 | 127 | 1 | 7 | 0.473 | 0.220 | 0.450 |
| Distilled PPO r2 final | 108 | 142 | 2 | 4 | 0.422 | 0.204 | 0.466 |

| Player | L0 | L1 | L2 | L4 | Elite | Boss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Search teacher `current` (v1) | 45 | 49 | 43 | 39 | 84 | 92 |
| Search teacher `current-v2` | 47 | 47 | 44 | 42 | 83 | 97 |
| S1 seed 1 | 50 | 44 | 41 | 37 | 76 | 96 |
| S1 seed 2 | 43 | 42 | 36 | 35 | 74 | 82 |
| S2 Medium seed 1 | 47 | 49 | 44 | 35 | 82 | 93 |
| S2 Medium seed 2 | 49 | 47 | 40 | 35 | 77 | 94 |
| PPO r1 final | 30 | 28 | 28 | 16 | 59 | 43 |
| PPO r2 final | 23 | 28 | 23 | 15 | 46 | 43 |
| Distilled PPO r1 final | 29 | 33 | 32 | 27 | 65 | 56 |
| Distilled PPO r2 final | 34 | 29 | 23 | 22 | 59 | 49 |

- **Selection.** Seed 1 of S1 matches the teacher exactly (233). S1 seed 2 is 8 wins lower, S2 seed 1 is 2 lower and S2 seed 2 is 10 lower. The two seeds of each student differ by 8 wins on S1 and S2 alike, so a gap of that size is within seed noise.
- **Boss.** Students are 5 to 24 wins below the teacher (172, 156, 175, 171 against 180). S1 seed 2 (156) is the low outlier, and it is what separates S2 from S1 in the seed-2 pair.
- **Where the students lose.** On the selection panel the students win 49 to 55 of 64 at level 4 (teacher 59) and 55 to 61 at levels 0 to 2 (teacher 56 to 61). They win 62 to 71 of the 76 elites (teacher 69). On the boss panel they trail the teacher mostly at levels 2 and 4 and at elites.
- **PPO.** The finals of r1 and r2 win 179 and 166 on the selection panel and 102 and 89 on the boss panel. At level 0 on the boss panel PPO wins 30 and 23 of 64 against the students' 43 to 50.
- **Search v1 for reference.** `current` wins 233 and 176; the teacher's choice of `current-v2` over it came from resource use, not wins (`docs/neural-teacher-value-v2.md`).

## HP kept

HP kept is in the strength tables above. The distillation target included an HP-kept head, and the labels came from a teacher that values HP.

- **Selection panel.** The teacher keeps 0.623 of max HP (0.681 on wins). S1 keeps 0.555 and 0.541, and S2 0.574 and 0.549; on wins, 0.60 to 0.63. PPO keeps 0.387 and 0.349 (0.53 to 0.54 on wins). The students therefore recover most of v2's HP discipline: they are 0.05 to 0.08 below the teacher and 0.15 to 0.23 above PPO.
- **Boss panel.** Teacher 0.391, students 0.314 to 0.344, PPO 0.180 and 0.156. On wins only the students (0.48 to 0.51) are close to the teacher's 0.550.
- **The distilled PPO arms lose HP discipline.** Their finals keep 0.390 and 0.421 on the selection panel (against 0.555 and 0.541 before PPO) and 0.220 and 0.204 on the boss panel.
- **Value-head fit.** Validation value MSE at the chosen checkpoints (the three heads each carry one third of the value weight):

| Student | Chosen step | Outcome MSE | HP-kept MSE | Realised-v2 MSE | Regret | Strict | Tie-aware | Regret, last step | Strict, last | Tie-aware, last |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1, lr 3e-4, middle τ (seed 1; the pilot) | 15000 | 0.2077 | 0.0258 | 0.1499 | 0.0397 | 0.410 | 0.504 | 0.0397 | 0.412 | 0.507 |
| S1 seed 2 (final) | 16000 | 0.2219 | 0.0263 | 0.1623 | 0.0403 | 0.413 | 0.508 | 0.0402 | 0.415 | 0.510 |
| S2 Medium seed 1 | 17000 | 0.2075 | 0.0313 | 0.1514 | 0.0387 | 0.423 | 0.516 | 0.0392 | 0.421 | 0.515 |
| S2 Medium seed 2 | 17120 | 0.2313 | 0.0353 | 0.1707 | 0.0386 | 0.421 | 0.515 | 0.0386 | 0.421 | 0.515 |

The outcome head's MSE (0.21 to 0.23) is high against its range because the target is ±1 on a binary outcome that the state often does not settle; the HP-kept head fits well (0.026 to 0.035). The S2 HP-kept MSEs are slightly higher than S1's (0.031 and 0.035 against 0.026), although S2's policy regret is lower.

## Agreement against the reference

The reference is the teacher's recorded choice, with the Task 3 self-agreement ceiling beside it. The ceiling came from rerunning `current-v2` with a different research seed on 2,000 sampled selection-panel decisions (seed 2026112701): strict agreement with its own recorded choice 0.4315, tie-aware 0.593 and 0.516 over the 1,397 decisions with a single best action. It is a reference point, not a strict bound: two search samples disagree on more than half the decisions, and a predictor that always picks the likeliest label could still agree more often than two samples do.

**Validation agreement** (from the training summaries, over the 62,046 searched, non-all-tie validation rows; students at their chosen checkpoint):

| Student | Strict | Tie-aware | Strict, share of the ceiling |
| --- | ---: | ---: | ---: |
| S1 seed 1 | 0.410 | 0.504 | 95% |
| S1 seed 2 | 0.413 | 0.508 | 96% |
| S2 Medium seed 1 | 0.423 | 0.516 | 98% |
| S2 Medium seed 2 | 0.421 | 0.515 | 98% |

The ceiling and validation sets differ (selection-panel decisions against held-out training-series fights), so the shares are indicative, not exact. Strict agreement of 0.41 to 0.42 against a ceiling of 0.43 says that the students match the teacher about as well as the teacher matches itself. The remaining disagreement is consistent with label noise (low-gap, partly tied decisions) and not with missing capacity, which is the distinction plan delta 14 asks the readout to make. S2, with 15 times the parameters, gains only about 1 point. Validation regret flattens after about 8,000 steps in S1 (0.0412 at 8,000, 0.0397 at 17,120).

**Panel agreement** was computed, from artifacts that already exist, without running anything. The student panel runs record every accepted action index, and the teacher's panel run (`current-v2`, seed 20261117) records each decision's choice and per-action values. The action index spaces match: a student's action was always among the teacher's searched legal actions (0 mismatches in all 16 evaluations). While a player's actions equal the teacher's recorded choices, both faced the same state, because a case's environment seed is fixed and Gym is deterministic. The player is compared with the teacher at each such state. The first state is the panel case's own start (256 states, the same for every player). Past the first disagreement the two games differ, so it cannot be compared further. Two readings follow.

- **First decision.** Agreement with the teacher's recorded choice at each case's start: 256 states per player and panel, each a searched decision.
- **Shared prefix.** Agreement over every decision up to and including each case's first disagreement, pooled. This stops at the first strict disagreement, so it is a hazard-style estimate that is biased towards low agreement per state and is not the same quantity as validation agreement. Tie-aware here means the player's action is among the teacher's exactly tied top actions.

| Player | Selection: first decision, strict | tie-aware | Selection: along the shared prefix, strict / tie-aware (decisions) | Boss: first decision, strict | tie-aware | Boss: along the shared prefix, strict / tie-aware (decisions) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 seed 1 | 0.430 | 0.500 | 0.437 / 0.499 (451) | 0.281 | 0.465 | 0.306 / 0.464 (366) |
| S1 seed 2 | 0.383 | 0.445 | 0.417 / 0.479 (434) | 0.293 | 0.469 | 0.294 / 0.450 (360) |
| S2 Medium seed 1 | 0.430 | 0.500 | 0.421 / 0.494 (439) | 0.285 | 0.469 | 0.307 / 0.467 (368) |
| S2 Medium seed 2 | 0.441 | 0.516 | 0.481 / 0.549 (486) | 0.293 | 0.473 | 0.294 / 0.447 (360) |
| PPO r1 final | 0.219 | 0.273 | 0.205 / 0.261 (322) | 0.207 | 0.379 | 0.220 / 0.378 (328) |
| PPO r2 final | 0.238 | 0.293 | 0.259 / 0.323 (344) | 0.215 | 0.379 | 0.242 / 0.409 (335) |
| Distilled PPO r1 final | 0.309 | 0.375 | 0.309 / 0.369 (366) | 0.207 | 0.391 | 0.215 / 0.374 (326) |
| Distilled PPO r2 final | 0.285 | 0.348 | 0.288 / 0.346 (358) | 0.227 | 0.383 | 0.227 / 0.384 (331) |

Reading it:

- **Students agree like the teacher's ceiling.** On the selection panel, the first-decision strict agreement is 0.38 to 0.44 and tie-aware 0.45 to 0.52, about the ceiling's 0.43 and 0.59. Each rate rests on 256 states, so its standard error is about 0.03, and S1 seed 2's 0.383 against S2 seed 2's 0.441 is inside that noise.
- **Boss panel.** First-decision strict agreement falls to 0.28 to 0.29 (tie-aware 0.47) because more first decisions have tied tops there (192 of 256 have a single best action, against 219 on the selection panel).
- **PPO agrees about half as often as the students**: 0.22 and 0.24 (selection first decision), against 0.38 to 0.44.
- **PPO fine-tuning lowers agreement.** The distilled PPO finals fall to 0.31 and 0.29 on the selection panel. As a check on the method, the distilled arms' starting checkpoints (exported S1) reproduce S1's numbers exactly (110 and 98 of 256 on the selection panel), as the export preserves the logits.
- **Only a few decisions are compared past the first.** Players leave the teacher's line after 1.3 to 1.9 searched decisions on average, so the shared-prefix columns add little beyond the first-decision columns.

## Gates G2–G4

Gates are exact two-sided McNemar tests on paired selection-panel cases, final against final, seed 1 paired with seed 1 (PPO r1 counts as seed 1, r2 as seed 2). "Beats" requires both seed pairs to favour the challenger on paired wins and the pooled test to be significant. A case that is not a win or a loss on either side (escaped or censored) is dropped from that pair. The "Dropped cases" column counts those cases, and in brackets the escaped and censored sides (a case with both sides dropped counts two sides). The two seeds share the same 256 cases, so the pooled cases are not independent. The both-pairs condition is the guard. The table gives, per test, the discordant counts (wins only for the challenger, wins only for the baseline) and the paired win-rate difference in percentage points. With 256 paired cases per seed, differences below about 4–5 points read as no difference.

| Test (challenger vs baseline) | α per test | Seed pair 1: only challenger / only baseline | Seed pair 2 | Pooled | Pooled exact p | Paired win-rate difference (pp) | Dropped cases (escaped sides / censored sides) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| G2: S1 vs PPO | 0.0167 | 54 / 4 (p 3.2 × 10⁻¹²) | 59 / 1 (p 1.1 × 10⁻¹⁶) | 113 / 5 | 1.1 × 10⁻²⁷ | +21.6 | 11 (3 / 10) | **beats** |
| G2: S2 vs PPO | 0.0167 | 50 / 1 (p 4.6 × 10⁻¹⁴) | 59 / 4 (p 1.4 × 10⁻¹³) | 109 / 5 | 1.5 × 10⁻²⁶ | +20.7 | 9 (3 / 8) | **beats** |
| G3: S2 vs S1 | 0.025 | 9 / 10 (p 1.00) | 6 / 10 (p 0.45) | 15 / 20 | 0.50 | −1.0 | 7 (2 / 8) | does not beat |
| G4: distilled PPO vs PPO | 0.05 | 32 / 14 (p 0.011) | 37 / 18 (p 0.014) | 69 / 32 | 3.0 × 10⁻⁴ | +7.3 | 8 (3 / 7) | **beats** |

The gate script's output (`distill/gates/gates-selection.json` and `gates-g2-g3-available-arms.json`) was recomputed independently from the evaluation summaries and matches exactly.

- **G2 PASSES.** Both S1 and S2 beat PPO in both seed pairs, far past α = 0.0167. Verdict by the spec's rule (at least one student architecture beats PPO): pass. S3 was not trained, so "at least one of three" was evaluated over two.
- **G3 FAILS.** S2 Medium does not beat S1: neither seed pair favours it (9 to 10 and 6 to 10), and the pooled test is far from α = 0.025. The effect is −1.0 points, and with the 4–5 point resolution the test cannot tell the two apart. The spec's consequence of a failed G3 is to keep the current network, which it calls cheaper. In this run S2 was not dearer: it trained slightly faster and ran faster on one CPU thread, so the cost reason does not apply and the choice rests on strength alone. Because the transformer stage was cut (Medium only, S1's learning rate, no S3), the failure applies to S2 Medium as run, not to the transformer family.
- **G4 PASSES.** Each pair favours the distilled PPO arm (32 to 14 and 37 to 18, p 0.011 and 0.014) and the pooled test is significant against α = 0.05 (69 to 32, p 3.0 × 10⁻⁴, +7.3 points). The gap to PPO is much smaller than S1's own gap to PPO (+21.6 points), because of the fine-tuning loss described below.

**Boss panel, reported and not gated** (the same tests, same pairing):

| Test (challenger vs baseline) | α per test | Seed pair 1: only challenger / only baseline | Seed pair 2 | Pooled | Pooled exact p | Paired win-rate difference (pp) | Dropped cases (escaped sides / censored sides) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S1 vs PPO | (report) | 72 / 5 (p 2.8 × 10⁻¹⁶) | 74 / 7 (p 3.2 × 10⁻¹⁵) | 146 / 12 | 2.0 × 10⁻³⁰ | +26.6 | 9 (8 / 5) | both pairs favour the challenger |
| S2 vs PPO | (report) | 75 / 5 (p 4.3 × 10⁻¹⁷) | 87 / 5 (p 2.1 × 10⁻²⁰) | 162 / 10 | 1.7 × 10⁻³⁶ | +30.2 | 8 (7 / 4) | both pairs favour the challenger |
| S2 vs S1 | (report) | 25 / 23 (p 0.89) | 31 / 16 (p 0.040) | 56 / 39 | 0.10 | +3.4 | 5 (7 / 1) | both pairs favour the challenger |
| Distilled PPO vs PPO | (report) | 43 / 23 (p 0.019) | 38 / 18 (p 0.010) | 81 / 41 | 3.7 × 10⁻⁴ | +8.0 | 15 (7 / 15) | both pairs favour the challenger |

- On the boss panel S1 and S2 each beat PPO by about 27 and 30 points, and the distilled PPO arm beats PPO by 8 points.
- **S2 against S1 on the boss panel** favours S2 in both pairs, but only the seed-2 pair is below 0.05 on its own (p 0.040, not below the G3 α of 0.025), and that pair compares S2 with S1's weakest boss result (156). The pooled test is not significant. Seed 1 pairs 25 to 23. The reading "S2 clearly beats S1 on the boss panel", which would have triggered the full transformer grid, is not supported.
- Dropped cases are escapes and turn-cap censors (`incomplete`).

**What PPO does to the distilled start** (reported, not a gate): the S1 student before PPO against the same arm after PPO.

| Test (challenger vs baseline) | α per test | Seed pair 1: only challenger / only baseline | Seed pair 2 | Pooled | Pooled exact p | Paired win-rate difference (pp) | Dropped cases (escaped sides / censored sides) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S1 (= the distilled start) vs distilled PPO final, selection | - | 34 / 3 (p 1.2 × 10⁻⁷) | 41 / 1 (p 2.0 × 10⁻¹¹) | 75 / 4 | 5.2 × 10⁻¹⁸ | +14.1 | 8 (2 / 7) | both pairs favour the challenger |
| same, boss | - | 57 / 9 (p 1.2 × 10⁻⁹) | 57 / 10 (p 4.0 × 10⁻⁹) | 114 / 19 | 1.1 × 10⁻¹⁷ | +19.2 | 16 (7 / 12) | both pairs favour the challenger |

## PPO from distilled weights

**Setup.** The distilled arm exports S1 (seed 1 for the r1 arm, seed 2 for the r2 arm) to a PPO checkpoint: the logits are unchanged and the outcome head's weight and bias are scaled by the critic constant `c` = 0.85784 (the mean of γ^remaining over the 1,153,959 teacher-play value rows of the training shards, 49,941 fights, γ 0.99; plan delta 18). Training then follows the baseline plans (1,622,016 learned decisions, same curriculum) with the baseline seeds, except for the learning rate.

**Pilot.** About 98,304 decisions from exported S1 seed 1, with panels off, at two learning rates. The choice used the settled training win rate over the second half of the pilot:

| PPO learning rate | Settled fights | Wins | Settled win rate |
| --- | ---: | ---: | ---: |
| 3e-4 | 1,943 | 1,301 | 0.670 |
| 1e-4 | 1,915 | 1,488 | 0.777 |

1e-4 was used for both arms. The criterion favours the smaller rate, because a small rate changes the policy less and the training win rate then stays close to the distilled student's. It measures how fast a rate damages the start, not how good the final policy is. No panel was used for the choice.

**Five checkpoints on both panels** (wins out of 256, with escaped / censored in brackets), checkpoint 0 being the exported S1:

| Learned decisions | Selection, arm 1 (r1 seeds; S1 seed 1) | Selection, arm 2 (r2 seeds; S1 seed 2) | Boss, arm 1 | Boss, arm 2 |
| --- | ---: | ---: | ---: | ---: |
| 0 (exported S1) | 233 (0 / 2) | 225 (1 / 3) | 172 (2 / 1) | 156 (2 / 0) |
| 405,504 (25%) | 202 (1 / 2) | 208 (1 / 5) | 115 (2 / 5) | 132 (1 / 5) |
| 811,008 (50%) | 204 (0 / 1) | 202 (1 / 2) | 123 (1 / 5) | 131 (2 / 3) |
| 1,216,512 (75%) | 207 (0 / 3) | 202 (0 / 3) | 127 (2 / 6) | 129 (2 / 8) |
| 1,622,016 (final) | 202 (0 / 1) | 185 (1 / 1) | 121 (1 / 7) | 108 (2 / 4) |

For comparison, the from-scratch PPO controls at the same checkpoints (from `docs/neural-standard-baseline-gym-1.2.4.md`):

| Learned decisions | Selection, r1 | Selection, r2 | Boss, r1 | Boss, r2 |
| --- | ---: | ---: | ---: | ---: |
| 0 (fresh initial weights) | 19 (0 / 0) | 141 (0 / 6) | 4 (0 / 0) | 62 (0 / 6) |
| 405,504 (25%) | 178 (1 / 3) | 147 (0 / 4) | 82 (2 / 3) | 68 (2 / 5) |
| 811,008 (50%) | 179 (1 / 0) | 172 (1 / 5) | 88 (2 / 0) | 85 (2 / 6) |
| 1,216,512 (75%) | 176 (1 / 3) | 186 (1 / 3) | 107 (1 / 7) | 108 (2 / 6) |
| 1,622,016 (final) | 179 (1 / 4) | 166 (1 / 1) | 102 (2 / 4) | 89 (2 / 0) |

- **PPO fine-tuning lowers the student immediately and does not recover.** Arm 1 drops from 233 to 202 in the first quarter and stays between 202 and 207; arm 2 drops from 225 to 208, then 202, 202 and 185. The boss panel shows the same pattern (arm 1: 172, then 115 to 127; arm 2: 156, then 132, 131, 129 and 108).
- **Each distilled checkpoint stays above its from-scratch control** at the same checkpoint on both panels (for example 202 and 185 against 179 and 166 at the end on the selection panel, and 121 and 108 against 102 and 89 on the boss panel). The distilled arms start far ahead of the controls. PPO lowers them while the controls rise, so the gap narrows (arm 1 against r1: 214 wins ahead at the start, 23 at the end) but does not close.
- **Training win rate.** Over eighths of training the distilled arms start at 0.775 and 0.764 and end at 0.744 and 0.730, against 0.650 and 0.643 rising to 0.666 and 0.676 for the controls. The settled win rate over the second half is 0.744 (23,274 of 31,301) and 0.750 (23,913 of 31,875). The training win rate uses sampled actions on the training distribution and is not comparable with panel wins. It shows PPO starting from a much stronger policy than the controls and giving some of it back.
- **Early value-loss transient.** There is no large early transient. The mean value loss over the first ten segments (4,096 decisions each) is 0.030 (arm 1) and 0.034 (arm 2), against 0.040 and 0.039 for the controls over the same segments. Single segments are noisy (0.017 to 0.065 over the first eight in both arms); arm 2's first two are the highest of its first eight (0.056 and 0.065). Value loss then rises through training in both arms (eighth 1 to eighth 8: 0.033 to 0.055 and 0.031 to 0.049), as in the controls (0.036 to 0.050, 0.039 to 0.053). The head was fit on teacher play, not student play (plan delta 18), and the export constant corrects only its scale. Entropy starts at about 1.3 and falls to about 1.0 within five segments, from a lower start than the controls (1.4 to 1.5).
- **HP kept** of the distilled arms by checkpoint:

| Learned decisions | Selection, arm 1 | Selection, arm 2 | Boss, arm 1 | Boss, arm 2 |
| --- | ---: | ---: | ---: | ---: |
| 0 (exported S1) | 0.555 | 0.541 | 0.344 | 0.314 |
| 405,504 (25%) | 0.450 | 0.452 | 0.228 | 0.237 |
| 811,008 (50%) | 0.407 | 0.437 | 0.220 | 0.245 |
| 1,216,512 (75%) | 0.463 | 0.402 | 0.242 | 0.224 |
| 1,622,016 (final) | 0.390 | 0.421 | 0.220 | 0.204 |

These are single runs per seed. Between neighbouring checkpoints of a PPO run, 30 to 68 cases change outcome (`docs/neural-standard-baseline-gym-1.2.4.md`), so only the first-quarter drop and the final-versus-start gap are clearly beyond noise.

## The PPO decline diagnostic

In the from-scratch baselines r2 fell from 186 selection wins at 75% of training to 166 at the end, in the quarter in which fuzz level 4 joins the curriculum (`docs/neural-standard-baseline-gym-1.2.4.md`, "Change after the 75% checkpoint"). That analysis was post hoc and could not separate a level-4 effect from drift or a lucky 75% checkpoint. Delta 17 added a bounded, pre-registered test: four quarter-length runs (405,504 further decisions, from shard 297 with a decision offset of 1,216,512), all branched from r2's own 75% checkpoint, all warm-started with fresh Adam and RNG, at PPO learning rate 3e-4 (r2's settings).

- **Arm A** keeps the recipe (level 4 joins). **Arm B** uses a recipe copy that never adds level 4 (a unit test pins that the copies differ only in the fuzz schedule and share the panel identity).
- Each arm has two seeds: r2's own (A1, B1) and new seeds 9101, 9203, 9307 and 9419 (A2, B2). Seed-paired means A1 with B1 and A2 with B2.

**Reading,** applied top to bottom with `DECLINE_BAND` = 6 wins, so the line 1 threshold is 186 − 6 = 180. The first line that holds decides:

1. Both A runs score at least 180. The decline did not reproduce after branching. Inconclusive.
2. Both B runs beat their seed-paired A runs, and the pooled exact McNemar test of B against A gives p < 0.05. Level 4 is implicated ("suggestive").
3. Both B runs fall more than 6 wins below 186 (below 180). Level 4 is not implicated.
4. Anything else. Inconclusive.

Selection-panel wins and the boss panel alongside (wins out of 256; escaped / censored in brackets):

| Branch | Selection, start (r2 at 75%) | Selection, branch final | Boss, start | Boss, branch final |
| --- | ---: | ---: | ---: | ---: |
| A1: recipe, r2's seeds | 186 (1 / 3) | 170 (1 / 5) | 108 (2 / 6) | 76 (2 / 3) |
| A2: recipe, new seeds | 186 (1 / 3) | 171 (0 / 1) | 108 (2 / 6) | 104 (0 / 3) |
| B1: no level 4, r2's seeds | 186 (1 / 3) | 166 (1 / 1) | 108 (2 / 6) | 91 (2 / 6) |
| B2: no level 4, new seeds | 186 (1 / 3) | 184 (1 / 3) | 108 (2 / 6) | 93 (2 / 7) |


**Reading applied.**

1. A1 scores 170 and A2 171. Neither reaches 180, so line 1 does not hold. The decline did reproduce after branching: both A runs fall about 15 wins from their shared start (186), by 16 and 15.
2. B1 (166) does not beat A1 (170), so line 2 does not hold.
3. B1 (166) falls below 180, but B2 (184) does not, so line 3 does not hold.
4. **Line 4 holds: inconclusive.** Level 4 is neither implicated nor excluded.

The pairwise tests (exact McNemar on selection cases, dropping escaped and censored cases) give the same picture:

| Comparison | Only first wins | Only second wins | Paired | Exact p |
| --- | ---: | ---: | ---: | ---: |
| A1 (170) vs start (186) | 18 | 32 | 249 | 0.065 |
| A2 (171) vs start | 19 | 34 | 251 | 0.053 |
| B1 (166) vs start | 15 | 34 | 251 | 0.0094 |
| B2 (184) vs start | 22 | 23 | 251 | 1.00 |
| B1 vs A1 | 22 | 28 | 249 | 0.48 |
| B2 vs A2 | 36 | 22 | 252 | 0.087 |
| B vs A, pooled over both seed pairs | 58 | 50 | | 0.50 |
| A1 vs A2 | 25 | 25 | 249 | 1.00 |

(The first column counts wins for the first-named run, so for "vs start" it counts wins of the branch.) Read together:

- **A reproduces the decline, B only half does.** Both A branches lose about 15 wins. B2 loses 2, but B1 loses 20 (p 0.0094 against the start). The two B runs differ by 18 wins with the same recipe, while the two A runs are level (170 and 171). With two seeds per arm, that spread cannot be assigned to the recipe or to the seed. The pooled B-against-A comparison is flat (58 to 50, p 0.50).
- **The boss panel disagrees with the selection panel at A1.** A1 falls from 108 to 76 boss wins, A2 only to 104, and the two A runs differ in 17 cases won only by A1 against 45 won only by A2 (p 5 × 10⁻⁴). The decline at A1 is larger on the boss panel than on the selection panel, and at A2 it is nearly absent there. On the boss panel both B branches also fall, to 91 and 93: B2, which held its selection wins (184), still loses 15 boss wins. So without level 4 the boss panel declines too, which does not support level 4 as the sole cause (an observation, not part of the reading). The reading uses selection wins only, so it is unchanged.
- **Training win rate** over the second half of each branch (the final 202,752 decisions): A1 0.674, A2 0.690, B1 0.654 and B2 0.678, so the two arms are not separated by it.
- **What this does and does not say.** The one consistent finding is that both A branches end about 15 wins below their start. That is also near r1's plateau (176 to 179), and 186 is the highest selection result of any PPO checkpoint, so some regression from that start is expected even without any decline. The branches cannot separate a real late-training decline from that regression. Whether level 4 matters is untested at this size: B's case draws differ from A's, so even a significant B-against-A result would have been "suggestive", and the one seed that held up (B2) cannot be told from seed noise. Curriculum tuning is a spec non-goal, so the diagnostic stops here.

## Size and data trends

**Size.** Only two sizes exist: S1 (356,324 parameters) and S2 Medium (4 layers, width 256, 8 heads, 5,448,612 parameters), so this is a two-point trend. The Small and Large transformers were not run (ruling Z3).

| Quantity | S1 | S2 Medium |
| --- | ---: | ---: |
| Parameters | 356,324 | 5,448,612 |
| Validation regret (seed 1 / seed 2) | 0.0397 / 0.0403 | 0.0387 / 0.0386 |
| Validation strict / tie-aware agreement | 0.410–0.413 / 0.504–0.508 | 0.421–0.423 / 0.515–0.516 |
| Selection wins (seed 1 / seed 2) | 233 / 225 | 231 / 223 |
| Boss wins | 172 / 156 | 175 / 171 |
| Train wall time per run | 41.5–43.0 min | 39.1–40.0 min |

The transformer has about 15 times the parameters. It lowers validation regret by 0.001 and raises agreement by about 1 point, but not panel strength: its selection wins are 2 lower in each seed, within what the gate cannot resolve. It steadies the seeds on the boss panel (175 and 171, against 172 and 156). Training throughput is no worse (3,650 to 3,740 rows per second at microbatch 256, against 3,400 to 3,560 at 512 for S1). The S2 throughput profile found that microbatch 512 did not fit the 8 GiB allocator cap, so the S2 runs used 256 (the microbatch is outside the config hash, so the objective is unchanged).

**Data.** S1 was also trained on 25% and 50% of the training shards (one seed, seed 1, the same 17,120 steps, so more passes over less data: about 24, 12 and 6 passes), to show whether the students are limited by data.

Validation regret falls with more data (0.0411, 0.0401, 0.0397), but by less each time the data doubles. Agreement barely moves. Panel wins rise with data on both panels (selection 222 to 233, boss 159 to 172), but each step is within one seed's noise.

| Training data | Train rows | Chosen step | Regret | Strict / tie-aware agreement | Selection wins | Boss wins |
| --- | ---: | --- | ---: | --- | --- | --- |
| 25% (64 shards) | 364,180 | 16000 | 0.0411 | 0.405 / 0.501 | 222 | 159 |
| 50% (128 shards) | 731,419 | 17000 | 0.0401 | 0.412 / 0.506 | 227 | 161 |
| 100% (256 shards; the S1 pilot) | 1,460,864 | 15000 | 0.0397 | 0.410 / 0.504 | 233 | 172 |

The 100% row is S1 seed 1 (the pilot). With one seed, differences of a few wins are within seed noise (the two S1 seeds differ by 8 selection wins and 16 boss wins). The data curve is not a gate.

**Inference time** per observation, from the evaluation summaries (batch of one on the first panel case, 1,000 passes after 50 warm-up passes, median; the CPU figure uses one thread; the models run on the padded observation, `trim_padding` false):

| Player | GPU (RTX 5090) | CPU, one thread |
| --- | ---: | ---: |
| S1 (feed-forward, 356k parameters) | 8.0–8.1 ms | 11.7 ms |
| S2 Medium (transformer, 5.4M parameters) | 7.6 ms (selection frame), 8.3–8.4 ms (boss frame) | 5.1 ms (selection frame), 6.9 ms (boss frame) |
| PPO r1, r2 (the same feed-forward network as S1; not timed separately) | as S1 | as S1 |
| Teacher `current-v2` (search, one worker) | – | 848 ms (selection), 470 ms (boss) per searched decision |

On one CPU thread a forward pass is 40 to 70 times cheaper than one search decision for S1, and about 70 to 165 times for S2. S2's cost follows the number of occupied tokens, so it differs between frames. The next project puts the network inside the search, so these are the figures it will pay.

## Budgets

| Item | Amount |
| --- | --- |
| Labelling | 189.3 core-hours of fight CPU for 65,536 fights, in two or three concurrent chains of 28 to 30 workers in total. At 16 workers a chunk took 1,006 to 1,137 s. A 28-worker trial gave about 7.5% more searched decisions per second, with CPU per searched decision rising from 0.36 to 0.56 s because SMT siblings share cores. |
| Supervised training (eight runs here) | 6.0 hours of train plus validation wall time, 39 to 43 minutes of training each and 3 to 4 minutes of validation, plus 1.25 hours of waiting on the shared GPU. S1: 3,400–3,560 rows per second; peak 6.89 GiB allocated and 3.4 GiB resident. |
| Throughput profile (S1) | 0.12 s of a 0.14 s step is in the model, which restores full 1,024-row capacity before computing. No change that keeps results identical could reach the 1.5× the plan required, so training ran unchanged. |

| Run | Train wall (min) | Validation wall (min) | GPU wait (min) | Rows/s | Model-only rows/s | Peak VRAM allocated (GiB) | Peak RSS (GiB) | Microbatch rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1, lr 3e-4, middle τ (seed 1; the pilot) | 43.0 | 4.0 | 16.0 | 3,399 | 4,133 | 6.89 | 3.39 | 512 |
| S1, lr 1e-4 | 42.3 | 3.9 | 16.0 | 3,455 | 4,162 | 6.89 | 3.32 | 512 |
| S1, lr 1e-3 | 41.5 | 3.8 | 17.0 | 3,524 | 4,164 | 6.89 | 3.39 | 512 |
| S1, τ = 0.01 (p25, floored) | 41.6 | 3.8 | 5.5 | 3,508 | 4,153 | 6.89 | 3.39 | 512 |
| S1, τ = 0.0656 (p75) | 41.1 | 3.8 | 0.0 | 3,559 | 4,184 | 6.89 | 3.38 | 512 |
| S1 seed 2 (final) | 41.5 | 3.9 | 8.5 | 3,521 | 4,162 | 6.89 | 3.41 | 512 |
| S2 Medium seed 1 | 40.0 | 3.0 | 6.5 | 3,652 | 4,479 | 6.53 | 3.47 | 256 |
| S2 Medium seed 2 | 39.1 | 3.0 | 5.5 | 3,740 | 4,546 | 6.53 | 3.51 | 256 |

Four S1 attempts ended in errors that were set aside, not results. Three were pilot starts: two refused at start-up (a relative config path; the runner's output directory) and one failed with EMFILE (too many open shard files) at step 150, each fixed before the next start. The fourth was the 1e-3 run, which failed with a CUDA out-of-memory error at step 9,050 after another process loaded a large model onto the shared GPU, and was rerun from scratch. None of these is counted above.

## What this does and does not show

- **Search distillation transfers the teacher's play to a reflex network.** Over 256 panel cases per seed, S1 matches the teacher on the selection panel (233, or 225 for seed 2, against 233) and trails it on the boss panel. Two teacher samples agree on only 43% of decisions, so the students agree with the teacher about as well as the teacher agrees with itself.
- **A bigger network did not help here.** At about 15 times the parameters, S2 Medium lowers validation regret slightly and does not win more panel cases. This is one transformer, one learning rate and no S3, so it does not decide whether a better transformer or card metadata would help.
- **PPO from distilled weights is a weak follow-up.** It beats from-scratch PPO but loses to its own start. One reading, not tested here, is that PPO's win/loss signal is coarser than the teacher's resource-aware labels and moves the policy away from them. Whether a smaller step, a distillation penalty or a different critic would keep the start's strength was not tried.
- **The students keep most of the teacher's HP discipline,** which the PPO controls lack.
- **Limits.**
  - Cases come from one expert player's runs and the panels start from recorded states, so the results measure combat with those decks. The simulator is not the original game (RNG-001, TIME-001).
  - The two seeds of each arm share the same 256 cases, so pooled tests are not independent. The both-pairs condition is the guard.
  - The gates cannot resolve differences below about 4 to 5 points, so the G3 result says S2 is not shown to be better than S1, not that the two are equal.
  - S1's seed 1 is the pilot, so its settings were chosen on validation with the same run that is reported.
  - Panel agreement is computed from first decisions and shared prefixes only (256 states per player and panel) and is noisier than validation agreement.
  - The decline diagnostic has two seeds per arm.
  - The run panel is reported only, mostly Act 1, with a heuristic non-combat player.
- **Follow-up decisions** left to the user (plan Task 15, step 4): whether to run the transformer PPO arm (delta 16; G3 did not pass, so the spec defers it) and whether to build run-sourced combat scenarios.
