# RUN-SEARCH M1: run-policy PG arms, design (2026-12-07)

## Authority

- **The decision.** `~/scratch/spire-learn/decisions/2026-12-07-next-steps-fable.md`, including "Addendum 1". The user delegated the decision to Fable and approved the 700 core-h cap. Where the two differ, Addendum 1 wins.
- **Fixed requirements.** The following are taken from the decision as written. This design does not re-decide them:
  - the arms, numbers and gate thresholds;
  - the budget and abandon rules;
  - the tables of "decisions made on your behalf".
- **Controller calls.** Where the decision leaves a choice open, this design makes it and marks it **Proposed (controller call)**, with the cost if it is wrong. All of them are collected in "Proposed (controller calls)" at the end.
- **Beads.** Epic `spire_learn-xxc`, tasks .2–.7. Prerequisites `spire_learn-1wl`, `spire_learn-5hx` and `spire_learn-mcl`. `spire_learn-dj9` is the RS-256 re-pin, which M1 does not use, and it stays open.

## Fixed requirements (from the decision)

| Item | Value |
|---|---|
| Starting policy, every arm | The imported emerald-repaired stage-2 policy, `epoch-import/gym-1.2.9/stage2-policy`, summary `fa3ba7845d94b1e9e594e57dc64b10350090f677afde49e3044b57c5d74b4f39` (`PSHA`) |
| KL anchor (PG reference) | The same imported policy (`PSHA`) |
| Combat | S1 (the imported checkpoint) frozen everywhere. The teacher is frozen. `sil.5` stays parked |
| Reward and model | Architecture unchanged. A1 keeps the floors return unchanged. A2 adds +2 per elite won and +10 per act boss won |
| Stage A | A1 and A2: 4 rounds × 16,384 sampled runs each, S1 combat in rollouts, the existing stage-2 round acceptance. A smoke chunk comes first |
| Stage B (only if both A arms fail) | `onemove-10x-v2` at elites and bosses in rollouts. 3 rounds × 8,192 runs. Its return is the return of the stage-A arm with the higher gate-selection mean floors; ties go to floors (A1) |
| Stage-B abandon | Stop and report if measured cost passes 90 CPU-s per run, or the censor rate passes PG's 2% cap |
| Gate RUN-SEARCH | Panel `selection-256`, paired by seed. Both arms at one learner revision, both evaluated with elite/boss search. The candidate is the arm's round 4 (stage B: round 3). The baseline is the imported policy. All three must hold: (1) mean floors up by at least 1.0, with an exact sign test at p < 0.025 for each stage-A arm or p < 0.05 for stage B; (2) at least 13 of 256 runs reach Act 3; (3) Act 1 boss wins per fight entered at least 53% |
| After the gate | A stage-A pass continues for 4 more rounds under the same gate, against its own round 4; if both A arms pass, the one with the higher mean floors continues. A fail means stop, with no retuning. `final-512` is played once and is report-only |
| Budget | Cap of 700 core-h. Planned spend is about 250 core-h if an A arm passes and about 650 if stage B runs |
| Resources | At most two containers, each with 12 CPUs and 24 GB. The GPU is used only for PG updates, through `gpu_wait`, with CPU fallback |

## Where the code stands (main `b1312a8`)

M1 cannot train today. Each blocker below is resolved in this design.

1. **One shared hold.** `run_policy.TRAINING_HOLD_EPOCHS = {"gym-1.2.9"}` is one frozenset shared by PG (`run_policy_pg_entry.PG_HOLD_EPOCHS`), emerald repair, round-0 clone training and v3 imitation. "Lift for exactly the paths M1 uses" needs a per-trainer hold. The hold is also checked only at the CLI entries (`spire_learn-1wl`).
2. **Fault-censored runs are refused.** `run_policy_pg.load_rollout_rows` raises on any fault-censored run (`spire_learn-5hx`).
3. **No current-epoch reference.** `run_policy_pg_entry` requires a round-0 reference, and a round-0 parent equal to it. The imported policy records `provenance.round = 8`, and its `parents.reference_summary_sha256` is the gym-1.2.4 `s2-round0` (`dbb87369…`), which is archived and refused. The decision's anchor therefore cannot be passed as `--reference` (`spire_learn-mcl`).
4. **Native artifacts cannot load.** In `gym-1.2.9`, `epoch_import.RECEIPT_ONLY_EPOCHS` loads only the two pinned imports. Every PG output would be written and then refused by the next round's rollouts, by `selection-256` play and by the next update (`spire_learn-mcl`).
5. **The return cannot see fight wins in order.** The return the PG uses is `episode_return − return_before`. Its Gym `reward_events` are `new_floor` (+1 per floor) and `death` (−1). `fights.jsonl` rows carry `kind` and `outcome` but no decision index, so A2's per-decision bonus-to-go cannot be computed from existing outputs.
6. **No gate fits RUN-SEARCH.** Every gate except BOSS-SEARCH refuses search provenance. BOSS-SEARCH requires arm b to play no search and both arms to share one policy. No mode compares two policies that both play with search.
7. **PG is CPU-only.** `PgConfig.__post_init__` refuses any `device` other than `"cpu"`.
8. **Already in place.** Every run-policy writer records `rules_epoch` (`save_run_policy_v4`, `train_run_policy`; `test_training_holds.test_writers_require_rules_epoch`). mcl's "rules_epoch on outputs" item needs only a regression test on the PG output.

## Design

### 1. Prerequisites (before any hold lifts)

**1wl: hold at the public functions, repair completeness, clone epoch binding.**
- **Per-trainer holds.** `run_policy.TRAINING_HOLDS: Mapping[str, frozenset[str]]` has the keys `pg`, `emerald_repair`, `round0_clone` and `v3_imitation`, all `{"gym-1.2.9"}` until Task 8.
  - The call is `check_training_hold(epoch, *, trainer: str)`. An unknown trainer key raises `ValueError`.
  - Kept as aliases: `TRAINING_HOLD_EPOCHS` (the union) and `PG_HOLD_EPOCHS = TRAINING_HOLDS["pg"]`.
- **Where the hold is checked.** Every public reader and trainer checks it first, before any file is read:
  - `load_rollout_rows` and `pg_update` (`pg`);
  - `load_emerald_rows` and `repair_emerald` (`emerald_repair`);
  - `build_clone_rows` and `train_round0` (`round0_clone`);
  - `train_run_policy` (`v3_imitation`).
- **Repair reader completeness.** `load_emerald_rows` requires the same completeness as the PG loader:
  - the summary's `aggregates.runs` equals the number of `runs.jsonl` rows;
  - every decision row's `run` has a run row.

  Otherwise a missing run row could hide a fault censor.
- **Clone epoch binding.** `CloneRows` records its `rules_epoch`, set from `build_clone_rows(expected_epoch=…)`. `train_round0` refuses `clone_rows.rules_epoch != expected_epoch` before it writes anything.

**5hx: Ruling 2 truncation in PG.**
- **The rule.** A fault-censored run (`censor_reason` in `FAULT_CENSOR_REASONS`) is a truncated trajectory: it ends at the censor, and nothing bootstraps from the missing successor. MC returns (γ = λ = 1) give no unbiased target for any of its decisions. So, exactly as for the turn, fight and run caps today:
  - all of its rows are excluded from both the policy loss and the value loss;
  - it counts in `censored_runs`, and in a new `censored_by_reason`;
  - it counts against the 2% cap.
- **Boundary.** The censor ends that run's trajectory and no other's. Rows of the other runs in the chunk are unchanged.
- **Scope.** Emerald repair and round-0 clone readers keep refusing fault censors, and stay held.
- **Proposed (controller call):** exclusion, not partial returns. Keeping the rows with their partial return-to-go would score a fault censor like a death at that floor, which Ruling 2 forbids ("neither a win nor a loss"). Cost if wrong: training is biased slightly against runs that reach the Gym's capacity limits in long fights, bounded by the 2% cap. On v1.2.8 there were 3 such faults in about 136k runs; on v1.2.9 there were 0 in 4,096.

**mcl: the gym-1.2.9 PG reference and native acceptance.**
- **The PG reference pin.** `run_policy_pg_entry.PG_REFERENCES: Mapping[str, str] = {"gym-1.2.9": PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]}`. In an epoch with an entry:
  - `--reference` must have that summary SHA, whatever its recorded round;
  - the first update's parent is either the reference itself, or a native child whose `parents.reference_summary_sha256` is the reference;
  - each later parent must record that reference;
  - `parent_round < --round` still holds.

  Epochs without an entry keep the round-0 rule unchanged, so the gym-1.2.4 behaviour is preserved.
- **Native run-policy acceptance with durable provenance.** In a receipt-only epoch, `require_loadable("run-policy", …)` accepts a pinned import as before, or a native policy whose summary carries a `native` block:
  - **The block.** `{"schema": "spire-learn-native-v1", "rules_epoch", "writer", "learner": {"revision", "dirty"}, "parent": {"path", "summary_sha256"}, "lineage_root", "depth"}`.
  - **Writer and learner.** `writer` is one of `NATIVE_WRITERS = ("run_policy_pg_entry", "boss_row_init")`. `learner.dirty` must be false and `learner.revision` a 40-hex SHA.
  - **Parent.** `parent.path` is repository-relative, with no `..` and not absolute. The parent's `summary.json` must hash to `parent.summary_sha256`, and the parent must itself be loadable (checked recursively), with `depth` equal to the parent's depth + 1 and at most `NATIVE_MAX_DEPTH = 32`.
  - **Root.** The chain must end at the pinned import that `lineage_root` names (`stage2-policy`, whose depth is 0).
  - **Other refusals.** The directory must have no `epoch_import` key, and its `rules_epoch` must be the expected epoch. Resume is refused; evaluate and warm start are allowed. Every refusal is an `EpochMismatchError` naming both epochs, or an `EpochImportError` for a bad chain.
- **Durable publication.** Native writes publish through `epoch_import.publish_directory(dest, build)`. It builds in `<dest>.partial-<pid>`, fsyncs every file and directory, makes a no-replace rename and fsyncs the parent. This is the importer's `_build` without the receipt, so a crash leaves no loadable partial. In a receipt-only epoch, `save_run_policy_v4` refuses to write without a `native` block.
- **Proposed (controller call):** native acceptance covers run policies only. Combat checkpoints (`checkpoint.preflight_checkpoint`) stay receipt-only, because S1 is frozen in M1. Cost if wrong: a later combat-training plan adds it; it is filed as a new tech-debt bead.
- **`rules_epoch` on outputs.** This is already implemented. A regression test pins it on the PG output, and on `native.rules_epoch`.

**Lifting the hold.** After 1wl, 5hx and mcl have merged, `TRAINING_HOLDS["pg"]` becomes empty. The other three keys stay `{"gym-1.2.9"}`. No other path M1 runs is a trainer: the boss-row initialisation, if it runs, trains nothing (§2). A test pins the state: `pg` lifted, the others held.

### 2. Champ and Collector act-boss rows

**The feature.**
- **Where the boss comes from.** `RunObservationReader._boss` reads `context.map_boss` as a Gym encounter id. The id becomes `RunStateRecord.boss`, then `FeatureVocab.boss_id`, then `batch["boss_ids"]`, then the embedding `RunPolicy.bosses` (`nn.Embedding(vocab_sizes["bosses"], 64)`), followed by `boss_norm`, concatenated into the state encoding.
- **The boss table.** The imported vocab's boss table is `awakened_one, boss_unknown, bronze_automaton, champ, collector, corrupt_heart, donu_and_deca, guardian, hexaghost, slime_boss, time_eater`. It was built from the expert-v2 train rows (`FeatureVocab.build`). `extend_vocab` kept it into arch-v4, and `transfer_from_v3` copied it.

**Preliminary read-only finding (this design, 2026-12-07).** The stage-1 v3 policy (`3dd40923…`) and the round-0 expert anchor both trained on `run-decisions/expert-v2/ironclad.jsonl`, SHA-256 `50a4515bb04b9b9088bb50686725fb0a60e1d02771f5f5e1b62f7c0942fb516f`.
- **Train-split Act 2 rows in that file:** `bronze_automaton` 2,433, `champ` 2,266, `collector` 2,499.
- **So the rows are trained, by imitation.** They are not like the emerald defect, which had 0 rows.
- **What is true** is that PG rounds 1–8 sent gradient only to the Automaton row (the gym-1.2.4 boss bug), so the Champ and Collector rows hold their round-0 values while the trunk moved for 8 rounds.
- **Expected outcome:** TRAINED, with no initialisation.

**The pre-registered check** (Task 1, before round 1). Verdict TRAINED if, for each of `champ` and `collector`, all three hold:
- **(a) Live mapping.** In the gym-1.2.9 `stage2-r40` rollout (`policy_decisions.jsonl`, 16 chunks), every Act 2 row whose record names that boss encodes to that boss's own vocab id, never `UNKNOWN_ID` and never `boss_unknown`.
- **(b) Training rows.** The dataset whose SHA the round-0 summary records as `hashes.expert_dataset_sha256` (`50a4515b…`) holds at least 100 Act 2 train-split rows with that boss.
- **(c) A distinct embedding row.** The import's `bosses.weight` row differs from the `UNKNOWN_ID` row and from the `boss_unknown` row (L2 > 1e-6).

Otherwise the verdict is UNTRAINED. The check also reports descriptive figures: per-boss row counts, the three embedding-row L2 distances, and Act 2 row counts by boss in `stage2-r40`.

**If UNTRAINED (conditional Task 1b).**
- **Method.** Following the emerald repair (Ruling U), only the failing boss rows change, and every other parameter and vocab entry stays bit-identical.
- **Initial value.** There is no label source here (emerald had the stage-1 key rule). Each failing row is therefore set to a copy of the `bronze_automaton` row: the only Act 2 boss row the PG-trained trunk has seen. PG round 1 then trains the rows on the real three-boss mix.
- **The output.** A native policy `boss-init` (writer `boss_row_init`, parent `PSHA`, `parents.reference_summary_sha256 = PSHA`, `provenance.round = 8`). It becomes round 9's parent in every arm. The KL anchor stays `PSHA`.
- **Proposed (controller call):** copy the Automaton row, not the UNKNOWN row. Cost if wrong: one more round's worth of drift on Champ and Collector states. It is moot if the check says TRAINED, as expected.

### 3. Reward variants (arm A2)

**Play-time counters.** Every `full_run_entry` run row gains `elites_won` and `bosses_won`. Every `policy_decisions.jsonl` row gains `elites_won_before` and `bosses_won_before`.
- **What counts.** A fight counts when its row has `outcome == "victory"` and `kind` is `elite` or `boss`; `kind` is read from the public map node at the fight's first combat decision. Escapes and censored fights never count.
- **Act 3 and Act 4.** The A20 Act 3 second boss is its own fight row with `kind` `boss`, so it counts. The Heart counts as a boss, and Shield and Spear as an elite.
- **Ordering.** A fight's counter is incremented in `finish_fight`, which runs before the next non-combat row is written. A decision right after a won elite therefore already includes that elite.
- **Scope.** These fields are additive and recorded on every panel. They change no play.

**The variant.** `PgConfig.reward` is either `"floors"` (the default; A1) or `"floors+wins-v1"` (A2). The bonuses are fixed in code by name: `REWARD_VARIANTS = {"floors": (0.0, 0.0), "floors+wins-v1": (2.0, 10.0)}`.
- **The return.** Each row's return-to-go is `(episode_return − return_before) + e × (elites_won − elites_won_before) + b × (bosses_won − bosses_won_before)`, with (e, b) the variant's bonuses. Under `floors`, every target is byte-identical to today's.
- **Provenance.** The output summary records `provenance.reward = {"variant", "elite_win_bonus", "boss_win_bonus"}`.
- **Lineage.** A parent that records a variant must have the config's variant. The import records none, so either variant may start from it.
- **Value head.** `RETURN_SCALE` stays 50, and the value head is unchanged. Under A2 the parent's value head first predicts the floors-only return. PG's value loss adapts from round 1. Advantages are normalized per update, so the first-round baseline is only a weaker variance reducer.

**Proposed (controller call): bonuses are computed in the loader from play-time counters,** not paid into the rollout's `episode_return`. Round 1 of A1 and A2 starts from one parent on the same ordinals and sampling seeds, so its rollouts are byte-identical between the two arms. M1 plays them once and both arms update from them. That saves about 17 core-h, with no statistical difference: it is the same data either arm would generate. Cost if wrong: none to the estimate. If the user prefers fully separate arm rollouts, add one round of 16,384 runs.

### 4. Stage A

- **The arms.** A1 (`floors`) and A2 (`floors+wins-v1`), each with 4 PG rounds of 16,384 sampled runs.
- **PG settings.** The stage-2 settings are unchanged: lr 1e-4, AdamW weight decay 1e-4, 3 epochs, minibatch 2,048, clip 0.2, value 0.5, entropy 0, KL 0.05 toward `PSHA`, gradient clip 1.0, update seed `20261202 + round`, 8 threads, CPU.
- **Rollouts.** S1 combat, `stage2:<parent>,sha=…,sample=on`, panel `stage2-train` (replica 200), research seed `S2_TRAIN_SEED = 2026120201`.
- **Ordinal rounds.** These are the panel round and also the policy round.
  - **Used so far:** 0–8 (gym-1.2.4 training), 33 (stage-3 collection), 40 (gym-1.2.9 re-baseline) and 63 (gym-1.2.4 cost measurement). The rest are unused.
  - **M1 uses:**
    - stage A rounds 9–12 (round 9 shared by A1 and A2);
    - continuation rounds 13–16;
    - stage B rounds 9–11, the same ordinals in a separate arm;
    - smoke rounds 62 (stage A) and 61 (stage B).
- **Smoke first.** One 256-run chunk at round 62, from the round-9 parent, at the gameplay revision `G_RUN`. It confirms:
  - the cost per run;
  - the new record fields, and that they agree with `fights.jsonl`;
  - the loader's censor accounting.

  A smoke PG update follows (`rollout_runs = 0`, written to a smoke directory that is never used). Its native output then plays 8 `--smoke` runs, which proves native acceptance in the runtime.
- **Round acceptance.** This is the existing `run_gates.py stage2-round` rule, on `selection-256`, S1 only, argmax, `R3_SEED`:
  - the candidate is refused on a significant loss (p < 0.05) against the last accepted policy, or against the import (`--round0` and `--round0-sha PSHA`);
  - a censor margin of 3 or more is a STOP.
  - A rejected round is discarded. The next round trains from the last accepted policy on its own fresh ordinal.
  - **Proposed (controller call):** after 2 consecutive rejections the arm's rounds stop, and its last accepted policy is its gate candidate. If no round was accepted, the arm fails the gate without play. Stage 2's "stop and ask the user" would leave the pre-registered gate undecided. Cost if wrong: one gate evaluation (about 4.9 core-h) spent on a stalled arm.
- **Fault handling.** As Ruling T: a chunk that fails with a non-censor fault is replaced once, by the next unused chunk index on the same round. A second fault in the same round is a STOP for the user. A round whose censored share exceeds 2% is refused by the loader, and that is a STOP for the user.

### 5. Stage B (only if both A arms fail)

- **Rollouts.** As stage A, plus `--search-player teacher:onemove-10x-v2 --teachers configs/neural/search-teacher-gym-1.2.4/teachers-probe.json --search-kinds elite,boss`. The search config SHA is `afd465f4c5b70b0e40eb0d334b5f12d0a320ff5eed46d07315303843058f6039`. 3 rounds × 8,192 runs (32 chunks of 256), rounds 9–11, starting from the import (or `boss-init`).
- **Return.** That of the stage-A arm with the higher gate mean floors with search on `selection-256`; a tie goes to A1. The config is pre-committed in both versions (`run-search-b-floors.toml`, `run-search-b-wins.toml`), so choosing one does not change the revision.
- **Loader binding.** `load_rollout_rows` gains `search_config_sha256: str | None`. With None, a chunk recording any `search_*` provenance is refused. With a SHA, every chunk must record `search_player == "teacher:onemove-10x-v2"`, `search_kinds == ["elite", "boss"]` and that config SHA. The output summary records `provenance.rollout_search`.
- **Smoke.** One 256-run chunk at round 61, from the round-9 parent. It measures `c_B`, the counted CPU-s per run.
- **Abandon rules.** These come from the decision. Either one stops stage B and goes to the report:
  - `c_B` > 90, or the cumulative counted CPU ÷ completed runs passes 90 at any chunk boundary of a stage-B round;
  - a stage-B round's censored runs (any reason, as PG counts them) pass 2% of the round's runs (164 of 8,192) at any chunk boundary, or the loader refuses the round.
- **Cap projection.** Before round 1, compute: spend so far + 3 × 8,192 × `c_B` + the gate arm (256 × `c_B`) + the updates and round acceptances (6 core-h) + `final-512` (2 × 512 × `c_B`). If that exceeds 700, STOP and ask the user. At `c_B` = 69 the projection is about 645.
- **After the gate.** A stage-B fail ends M1 with no retuning; the next project is the self-play track, which waits on `spire-5ir`. **Proposed (controller call):** a stage-B pass gets no continuation inside M1, because 4 more search rounds (about 630 core-h) cannot fit the cap; it is reported, and the user decides. Cost if wrong: none inside the cap.

### 6. Gate RUN-SEARCH (pre-registered)

**The mode.** A new `run_gates.py pair --gate RUN-SEARCH`, with pins:
- `--checkpoint` (the S1 import checkpoint);
- `--a-policy-sha`, the candidate;
- `--b-policy-sha`, the baseline;
- `--search-config-sha`;
- `--alpha`, which accepts only `0.025` or `0.05`.

**Preconditions.** Every stage-3 precondition (`_check_stage3_pair`) applies:
- one clean learner revision across arms, the pinned Gym and epoch;
- `selection-256` with `R3_SEED`, argmax;
- every play field identical except `stage2.policy_summary_sha256` and `stage2.policy_round`.

Both arms must also record identical search provenance, with the pinned config SHA and `search_kinds == ["elite", "boss"]`, and every run row must carry `search_fights`.

**PASS needs all five of these.** Anything else is FAIL. The censor stop (a margin of 3 or more) is STOP.
1. `mean_floor_diff` (candidate − baseline) ≥ 1.0.
2. `higher > lower`.
3. The exact two-sided sign test (`mcnemar_exact` on higher and lower, ties dropped, ranked by floors then Heart victory, as in BOSS-SEARCH) gives p < alpha.
4. Candidate runs with `act_reached ≥ 3` ≥ 13 (of 256).
5. Candidate Act 1 boss wins ÷ Act 1 boss fights entered ≥ 0.53. This reads every chunk's `fights.jsonl`, joined to `runs.jsonl` by `run_id`. Entered means every row with `act == 1` and `kind == "boss"`; won means those with `outcome == "victory"`. Escapes and censored fights count as entered and not won, as in the re-baseline's arm table.

**Reported.** For both arms: mean floors, Act 3 reached, Act 1 boss rate, Act 2 boss wins per fight by boss, and censors. Also reported: the settled-pair sensitivity and the bootstrap CI.

**Uses.**

| Test | Candidate | Baseline | alpha |
|---|---|---|---|
| A1 | A1 round 12 (or its last accepted) | import | 0.025 |
| A2 | A2 round 12 (or its last accepted) | import | 0.025 |
| Continuation | round 16 (or its last accepted) | its own round 12 | 0.05 |
| B | B round 11 (or its last accepted) | import | 0.05 |

The baseline gate arm (import with search) and every gate candidate are played at `G_RUN`.
- **Proposed (controller call):** the continuation is tested at p < 0.05 with the same absolute thresholds (Act 3 ≥ 13 and Act 1 boss ≥ 53% for the candidate), because it is one test and not two. If it fails, the adopted policy is the round-12 arm that passed. Cost if wrong: the continuation reading is slightly more liberal than the stage-A one.
- **Determinism check, free (Proposed, controller call).** The baseline arms at `G_RUN` replay the re-baseline arms at `0fc27ef` (`s1`, `s1-search`) run for run. M1's code adds fields only and should not change play.
  - S1-only arm (`r0-sel`): any `floors_reached` mismatch is a STOP to investigate.
  - Search arm (`base-search`): mismatches are reported, not a stop.
  - Cost if wrong: a spurious stop, if S1-only play is not reproducible across revisions. The re-pin showed 256/256 across Gym builds.

**`final-512`.** Played once and report-only (`S2_FINAL_SEED = 2026120301`), with search on both arms. A companion mode, `RUN-SEARCH-FINAL`, applies the same checks and reports the same criteria on `final-512` (512 runs), and returns PASS unless the censor stop applies. It is played:
- if any gate passed: the adopted policy (the last policy to pass) against the import;
- if no gate passed: `final-512` is not played.

**Proposed (controller call):** both arms play it, about 19.6 core-h, against the decision's 10 core-h line for one arm. A paired report needs the baseline with search on this panel too, and the extra 10 core-h comes from the reserve. Not playing it after an all-fail M1 saves 20 core-h. Cost if wrong: there is no unbiased final-panel figure for a failed arm; it can be played later for about 20 core-h.

### 7. GPU

**Proposed (controller call): PG updates run on CPU, and the GPU path is not built.**
- **Measured cost.** Stage-2 updates (rounds 1–8, 8 threads) cost 1,385–1,723 CPU-s and 337–411 s wall each.
- **Payoff of a GPU path.** M1 has at most 15 updates. A GPU path would save about 1.5 h of wall time and about 7 core-h, both inside the cap.
- **What it would cost.**
  - A change to a training path: the `PgConfig` device check, the reuse of `distill_train_entry.GpuGate`, and the runner's `--gpu`.
  - Device-dependent numerics between arms.
  - The known `gpu_wait` gap: it does not protect llama-server.
- **Why this complies.** The decision allows the GPU for PG updates only, and falls back to CPU when the GPU is busy. Always taking the CPU fallback satisfies that.
- **Cost if wrong:** about 1.5 wall-hours over the project. The override is one small code task.

### 8. Budget enforcement (700 core-h)

**Tool.** `scripts/neural/cpu_budget.py` (stdlib, host-tested) promotes the re-pin poller (`~/scratch/spire-learn/repin-129/scripts/cpu_poll.py`) into the repo.
- **Charges (T6-C1).** These are unchanged:
  - running, polled: the last poll + 60 s × cpus;
  - running, unpolled: elapsed × cpus;
  - finished, polled: the last poll + the unobserved tail × cpus;
  - finished, unpolled: elapsed × cpus.
- **Binding and stopping.** The tool tracks only containers named in its lane's `chunk-*/manifest.json`, polled every 5 s from the cgroup `cpu.stat`. At the lane's reservation it kills them and writes `STOPPED`.
- **New: a global cap ledger** (`~/scratch/spire-learn/run-search/budget.json`, written under `flock` with an atomic replace). `committed = Σ finished counted + Σ live max(counted, reservation)`. A lane is admitted only if `committed + its reservation ≤ 700`.
- **Proposed (controller call):** promote the poller into the repo, rather than keep a scratch copy, because M1 runs about 40 lanes over about 2 days against a hard cap. Cost if wrong: one small reviewed PR.

**Lanes and resources.**
- At most two containers run at once, each `--cpus 8 --memory 24g` with `--parallel 8`, so 16 workers in all. PG updates use `--cpus 8 --memory 24g`.
- Gameplay chunks run serially within a lane. A1 and A2 run as two parallel lanes.
- A stopped lane is a STOP for the user. Its completed chunks are kept and labelled "stopped at CPU cap", and the killed chunk is never used.

**Reservations** (core-h).

| Lane | Basis | Central | Reservation |
|---|---|---:|---:|
| Boss-row check and gated selectors | — | < 1 | 2 |
| Stage-A smoke (256 runs), smoke update, 8-run load check | 3.75 s/run; update ≤ 0.5 | 0.8 | 2 |
| `r0-sel`: import, S1, selection | ≤ 6.9 s/run | 0.5 | 1 |
| `base-search`: import, search, selection | 69 s/run | 4.9 | 7 |
| Stage-A rollout round (7 lanes: round 9 shared, then 10–12 for each arm) | 16,384 × 3.75 s | 17.1 | 20 each |
| PG update (8) | ≤ 1,723 CPU-s | 0.5 | 1 each |
| Candidate selection, S1 (8) | ≤ 6.9 s/run | 0.5 | 1 each |
| Gate arm with search (2) | 69 s/run | 4.9 | 7 each |
| **Stage A subtotal** | | **≈ 144** | **182** |
| Continuation: 4 rollouts, 4 updates, 4 selections, 1 gate arm | as above | ≈ 77 | 95 |
| `final-512`, 2 arms with search | 512 × 69 s | 19.6 | 12 each |
| **Path "an A arm passes"** | | **≈ 240** | **301** |
| Stage-B smoke | 256 × 69 s | 4.9 | 7 |
| Stage-B rollout round (3) | 8,192 × `c_B` | 157 at 69 s | ⌈8,192 × `c_B` × 1.1 / 3600⌉ each |
| Stage-B updates, selections, gate arm | | ≈ 8 | 13 |
| **Path "stage B runs and passes"** | | **≈ 647** | admitted by the ledger |

- **Stage-A stop.** The stage-A smoke is a STOP if `c_A`, its counted CPU-s per run, exceeds 4.4 s. That is the basis of the 20 core-h round reservation (16,384 × 4.4 s ≈ 20 core-h).
- **Updates.** A round-9 PG update for each arm reads the shared rollouts. There are 8 updates in stage A (4 per arm).

### 9. Results and beads

- **The results doc.** `docs/neural-run-search.md`, with aggregates only. It covers:
  - the prerequisites, with PRs;
  - the boss-row verdict;
  - the stage-A round table per arm: PgReport summary, censored runs by reason, rollout mean floors, Act 1 and Act 2 boss clears and Act 3 reached, selection mean floors, verdict, CPU;
  - each gate JSON's figures, and the `selection-256` reuse count;
  - stage B or its absence;
  - `final-512`, report-only;
  - the budget table, measured against reserved;
  - caveats: RNG-001 and TIME-001, simulator only, the reused selection panel (mildly optimistic), rule D UNCONFIRMED, and the stale floor and win value heads.

  A README line is added.
- **Beads.**
  - Close 1wl, 5hx and mcl with their PRs.
  - Close xxc.2 with this spec and plan, xxc.3 with the prerequisite PRs, xxc.4 with the check JSON (and the init PR if one was needed), xxc.5 with the smoke ledger lines, xxc.6 with the round tables, and xxc.7 with the doc. Then close the epic with the doc and the ledger path `~/scratch/spire-learn/ledgers/2026-12-07-run-search/`.
  - File a tech-debt bead for native combat-checkpoint acceptance.
  - `dj9` stays open.

## Contradictions between the decision and the code

All of these are resolved above. None blocks M1.

1. **The anchor.** The decision's anchor is the import, but the PG entry requires a round-0 reference, and the import is round 8 with a gym-1.2.4 reference. Resolved by `PG_REFERENCES` (§1, mcl).
2. **Holds.** "Lift the hold for the paths M1 uses" is not expressible, because the hold is one shared frozenset. Resolved by per-trainer holds (§1, 1wl).
3. **Native outputs.** Every PG output would be unloadable in gym-1.2.9 (receipt-only). Resolved by native acceptance (§1, mcl).
4. **A2's bonus.** It cannot be computed from existing outputs, because fight rows carry no decision index. Resolved by play-time counters (§3).
5. **The gate.** No existing gate pairs two search arms with different policies. Resolved by the new RUN-SEARCH mode (§6).
6. **The GPU.** The GPU is allowed for PG, but `PgConfig` refuses non-CPU devices. Resolved by CPU only (§7, Proposed).
7. **The "emerald-shaped" premise.** The decision says Champ and Collector "only ever saw Automaton", like the emerald defect. That holds for PG, but not for imitation: 2,266 and 2,499 expert Act 2 train rows trained them. Handled by the pre-registered check (§2); no init is expected.
8. **`final-512`.** The decision's 10 core-h line covers one arm with search, but a paired report needs two. Handled by playing both arms from the reserve (§6, Proposed).

## Risks

- **Stale heads.** The Champ and Collector rows are PG-stale (§2), and the floor and win value heads are stale after PG (parked, as in stage 2). Neither is fixed here.
- **A2 and elites.** A2 could chase elites that S1 then loses. The gate's Act 1 boss and floors thresholds catch that; Fable costed it at 68 core-h.
- **Reused panel.** `selection-256` has been used for selection many times, so the gate is mildly optimistic. `final-512` is the check.
- **Round acceptance under stage B.** It uses S1-only selection, as the decision says ("existing round acceptance"). A stage-B round that only helps under search could be rejected.

## Out of scope

- Rebuilding RS-256 or the Baalorlord panels (`dlm`, `dj9`), and M0 step 2.
- Combat training, and a GPU path.
- Search at non-combat decisions (`spire-5ir`).
- Any change to AGENTS.md or README rules text.

## Proposed (controller calls)

| # | Call | Cost if wrong |
|---|---|---|
| P1 | Fault-censored runs are truncated by excluding every row, like the caps (§1) | A slight bias against runs that hit Gym capacity limits, bounded by 2% |
| P2 | Native acceptance covers run policies only; combat checkpoints stay receipt-only (§1) | A later combat plan adds it (new bead) |
| P3 | The native provenance rule: a recursive parent chain to the pinned import, a clean learner, durable publication (§1) | A moved parent directory makes children refuse to load (fail closed) |
| P4 | If boss rows are untrained, copy the Automaton row (§2) | One round's drift; moot if TRAINED |
| P5 | A2's bonus is computed in the loader from play-time counters; A1 and A2 share round-9 rollouts (§3) | None to the estimate; separate rollouts cost +17 core-h |
| P6 | After 2 consecutive rejections, the last accepted policy goes to the gate (§4) | One gate arm (≈ 4.9 core-h) spent on a stalled arm |
| P7 | Ordinal rounds: 9–12 (A), 13–16 (continuation), 9–11 (B), smoke 62 and 61 (§4) | None found; all are unused in both epochs |
| P8 | The continuation is gated at p < 0.05 with the same absolute thresholds; on a fail, round 12 is adopted (§6) | A slightly more liberal continuation reading |
| P9 | A stage-B pass gets no continuation inside M1 (§5) | None inside the cap |
| P10 | `final-512` plays both arms with search, and only if a gate passed (§6) | +10 core-h from the reserve; no final-panel figure after an all-fail |
| P11 | Determinism replay of the baseline arms: STOP on an S1-only mismatch (§6) | A spurious stop |
| P12 | CPU-only PG updates; no GPU path (§7) | About 1.5 wall-hours |
| P13 | The poller and global cap ledger are promoted into the repo (§8) | One small PR |
| P14 | Stage-A smoke STOP at `c_A` > 4.4 s/run; stage-B pre-round-1 cap projection STOP (§5, §8) | An early stop that the user lifts |
