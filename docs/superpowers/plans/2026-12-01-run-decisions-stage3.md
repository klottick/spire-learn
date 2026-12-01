# Run Decisions: Stage 3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Retrain the Ironclad combat student on fights that come from our own runs, labelled by `current-v2`. Re-measure whole runs with it, then alternate run-policy learning and combat retraining while both improve.

**Architecture:**
- **Recording.** Stage-2 style train runs are played with Gym recording on. Each fight start becomes a Gym *reachable recipe*: a record SHA plus a step count. The Gym replays the public prefix and re-samples hidden state on every reset, so the record is a Gym input only.
- **Labelling and training.** The existing distillation pipeline labels those fights with `current-v2` and trains a new student from scratch, with S1's architecture, on dataset-v1 plus the new fights.
- **Gates.** New gates check that the student does not lose to S1 on the existing combat panels and on a run-sourced panel. A new run gate allows a combat-checkpoint change, so that whole runs can be compared with only the combat student differing.
- **Run policy.** PPO rounds then adapt the run policy to the new combat student.

**Tech Stack:**
- Python 3.12: stdlib on the host; torch and numpy in the runtime container only.
- Spire Gym v1.2.8 (`6062571`, epoch `gym-1.2.4`, profile `configs/neural/gym-1.2.8/runtime.json`).
- The runtime container. CPU for runs and labelling; GPU for student training only, through `gpu_wait`.

**Spec:** `docs/superpowers/specs/2026-11-29-run-decisions-design.md`, section "Stage 3: run-sourced combat states", together with "Panels and measurement" and the standing constraints.
- It builds on `docs/neural-run-decisions-stage2.md`, including the emerald repair, and on `docs/neural-distillation-gym-1.2.4.md`.
- The probe that sized it is in `~/scratch/spire-learn/stage3-probe/findings.md`. With teacher combat instead of S1, on the same seeds and run policy: +1.50 floors [+0.66, +2.35] on selection-256, and Act 1 boss clears rise from 97 to 110. The teacher still loses 53% of Act 1 bosses.
- The facts behind the tasks are in `~/scratch/spire-learn/stage3/survey.md`.

## Global Constraints

**Authority.** The spec is the authority. User decisions since the spec:
- 2026-12-01: proceed with stage 3 after the probe;
- 2026-12-01: implementers are Opus (Sol low for simple work), and reviewers are Codex plus Neon;
- all stage-2 rulings stand.

**Starting points**, each pinned by SHA-256 and checked by every loader:
- Run policy: `artifacts/development/neural-combat/run-decisions/s2-round8-emerald/train`, summary `a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc`.
- Round-0 KL reference: `s2-round0/train`, summary `dbb87369bcf2c99e94a548f36989454330a5102c107cac69039bf3cf999c269e`.
- S1: `artifacts/development/neural-combat/distill/train/s1-pilot/run-1/train`, training summary `2140e04d32967c831b066d964835d52186faf300b78100f8864f876ecfe10c1c`, checkpoint `dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6`.
- dataset-v1: manifest SHA `f1af38cba5d096660e99521362384f5986ac77772bd39073a4341e4452afc8d7`.

**Public observations only.** Run records hold the seed, ordinal and full action trace. They are privileged Gym inputs:
- they are never features;
- they are never in shard rows;
- they are never printed in docs.

Only their SHA-256 appears in provenance. Recipe resets re-sample hidden state from the public root. `diagnostic()`, exact checkpoints and `combat_view` `info` tokens never reach actor features.

**Partitions.** Recipes for training come only from `stage2-train` runs (the `train` partition, replica 200). Selection and final runs feed evaluation panels only. A test enforces this in Task 4.

**Faults.** Faults are errors, never losses, and are never retried.
- A faulted run's fights are excluded together with its chunk. As in Ruling T, a replacement chunk keeps counts exact.
- A recipe that the Gym refuses at load (`UnsupportedBoundary`, `IncompatibleReplay`) is excluded with a counted reason, never labelled as a loss.

**Gates.**
- No tuning after a failed gate: stop and ask the user.
- Every constant in "Pinned constants" is committed before any run uses it.
- All arms of a gate must share a learner revision. Replay an arm at the shared revision rather than relaxing the gate (Ruling V).

**Same build.** Every comparison is made on Gym v1.2.8. S1's v1.2.5 panel results are not reused: Task 9 re-evaluates S1 on v1.2.8 beside the new student.

**Records and data.**
- Record the learner and Gym revisions, the dirty state, panel identities and seeds, the config, dataset, checkpoint and policy hashes, and the record SHAs.
- Rollouts, records, shards and checkpoints stay local under `artifacts/`. Docs carry aggregates only.

**Environment.**
- Install nothing; ask before any dependency.
- The GPU is shared. Hermes has priority, through `gpu_wait` (13 GiB free, 30 s poll, 6 h maximum).
- Never edit or commit a tree mounted by a running container.

**Disclosure.** RNG-001 and TIME-001 apply. These are simulator results.

## Review Focus

1. **A fight start the Gym will not load as a recipe**, for example a combat that opens on a `combat_selection` boundary such as Toolbox or Gambling Chip, or a combat that follows another combat. Expected behaviour: excluded with a named, counted reason, and the rest of the run's fights still load. Tests: Task 2 `test_unsupported_fight_start_counted` and Task 4 `test_refused_recipe_excluded`.
2. **Selection or final runs reaching the labeller.** Expected behaviour: refused. Test: Task 4 `test_only_train_partition_recipes`.
3. **A shard over the Gym caps** (256 entries, 64 MiB of records, 8 MiB per record). Expected behaviour: split across shards, never truncated. Test: Task 4 `test_shards_respect_gym_caps`.
4. **Dataset chunks from a Gym revision outside the epoch allowlist**, or with a different observation fingerprint. Expected behaviour: refused. Test: Task 6 `test_mixed_revisions_allowlist`.
5. **Run-gate arms whose combat checkpoints differ** outside S3-COMBAT or S3-CYCLE, or inside them with an unpinned checkpoint. Expected behaviour: refused. Test: Task 7 `test_s3_combat_pins_checkpoints`.

## Pinned constants

| Name | Value |
|---|---|
| Cycle | One combat retrain (collect, label, train, gate) followed by up to `PG_ROUNDS_PER_CYCLE` run-policy rounds. Cycles are `c = 1, 2, 3` |
| `C_MAX` | 3 cycles |
| `COLLECT_ROUND(c)` | `32 + c`: the stage2-train round index of cycle c's recorded collection (rounds 33–35; replica 200, the stage-2 ordinal rule) |
| `COLLECT_RUNS` | 8,192 sampled runs per cycle (32 chunks × 256). Run policy: the policy at cycle start. Combat: the cycle's current student. Seed `S2_TRAIN_SEED = 2026120201` |
| `PG_ROUND(c, k)` | `8 + 4(c−1) + k` for k = 1…4 (cycle 1: rounds 9–12; cycle 2: 13–16; cycle 3: 17–20) |
| `PG_ROUNDS_PER_CYCLE` | 4. `ROUND_RUNS` is 16,384 and the PPO settings are stage 2's, unchanged, with KL toward round 0 (`dbb87369…`) |
| Fight selection | Every recorded fight except Act 1 hallway fights, plus Act 1 hallway fights whose `sha256("s3-hallway:" + case_id)` first byte is < 64 (25%) |
| Validation split | A run goes to validation if `sha256("s3-val:" + record_sha256)` first byte is < 13 (about 5%), with all of its fights |
| `S3_LABEL_SEED(c)` | `2026120600 + c` |
| Mixed fights | Every 5th fight, with the cycle's current student as the mixed player (S1 in cycle 1), a coin per move, as in dataset-v1 |
| Student config | S1's architecture and distill settings (`s1-pilot.toml`: embedding 16, hidden 64, value heads 3, tau 0.021474…, lr 3e-4, batch 512), trained from scratch. `gradient_steps = 1000 × round(17.12 × total_rows / 1,534,066)`, which keeps S1's number of passes over the data. Seed 1 |
| Dataset | dataset-v1 plus every run-sourced chunk from cycles 1…c |
| `ACCEPTED_GYM_REVISIONS` | `731fca0e…` (v1.2.5, dataset-v1), `c5b79b9e…` (v1.2.6), the v1.2.7 revision and `6062571f…` (v1.2.8): epoch gym-1.2.4 drop-ins. The observation schema fingerprint and descriptor digest must still match exactly |
| G5 (combat non-inferiority) | New student vs S1, both evaluated on v1.2.8 on the selection panel (`338fcbef…`) and the boss panel (`5f9a0f41…`), with paired exact McNemar per panel. FAIL if either panel shows a significant loss (`lower > higher`, p < 0.05). Gains are reported |
| RS-256 | A run-sourced evaluation panel of 256 fights, built once in Task 8 from recorded `selection-256` runs (repaired policy, S1 combat, seed `R3_SEED`). Stratified by `sha256("rs256:" + case_id)` rank within strata: 64 Act 1 boss, 64 elites, 64 Act 2+ non-boss, 64 Act 1 hallway. Evaluation only. G5 applies to it too |
| S3-COMBAT gate | `selection-256`, `R3_SEED`: the same run policy with the new student vs with the cycle's previous student. Both checkpoint SHAs are pinned by arguments. Non-inferiority as in `pair`. "Improves" means `higher > lower` with p < 0.05 |
| Round acceptance | As in stage 2, with every arm using the cycle's student: round k is accepted if it loses to neither the last accepted round nor the cycle-start arm (the cycle-start run policy with the new student). Two consecutive rejections: stop and ask |
| S3-CYCLE gate | Cycle c's end arm (last accepted policy plus the new student) vs cycle c−1's end arm. For c = 1, cycle 0 is the repaired policy with S1, `round8e-da20` replayed at the shared revision. Both checkpoint and policy SHAs are pinned |
| Cycle continuation | Go to cycle c+1 only if G5 passed and S3-CYCLE "improves". Otherwise stop the alternation and go to the final panel |
| Final | `final-512`, seed `S3_FINAL_SEED = 2026120701`, report-only, played once: the stage-3 end arm vs the stage-2 end arm (repaired policy with S1). This is the same environment panel as stage 2's final, which was looked at once and used for no selection. This is disclosed |
| Gate research seed | `R3_SEED = 2026120101` for every selection-256 gate |

---

### Task 1: Parked stage-2 fixes and the PG combat pin

**Files:**
- Modify: `scripts/neural/full_run_entry.py` (`_stage2_provenance` around 874-883)
- Modify: `scripts/neural/run_gates.py` (`evaluate_pair` around 307-325, `stage2-round` around 365-401)
- Modify: `src/spire_learn/neural/run_policy.py:22-26` and its uses
- Modify: `src/spire_learn/neural/run_record.py:106-113`
- Modify: `src/spire_learn/neural/run_policy_pg.py` (`_read_chunk`, summary)
- Tests: `tests/unit/test_stage2_player.py`, `tests/unit/test_run_gates.py`, `tests/unit/test_run_policy_pg_rows.py`, `tests/neural/test_run_policy.py`, `tests/neural/test_run_policy_pg.py`, `tests/integration/test_stage2_native.py`

**Interfaces:**
- Produces:
  - `stage2` provenance gains `policy_round: int`, read from the loaded policy summary's `provenance.round`. `round` keeps its panel meaning.
  - `run_gates pair --gate S2-FINAL` gains `--b-sha SHA`. `stage2-round` gains `--round0-sha SHA` and `--previous-sha SHA`.
  - `load_rollout_rows(..., combat_checkpoint_sha256: str)`.

- [ ] **Step 1: Write the failing tests:**
  - `test_stage2_provenance_policy_round`: selection-panel provenance records `round == 0` and `policy_round == 8` for a round-8 policy.
  - `test_s2_final_pins_baseline_sha`: a wrong `--b-sha` exits 2.
  - `test_stage2_round_pins_reference_shas`: a wrong `--round0-sha` or `--previous-sha` exits 2; the existing reject cases pass the right SHAs.
  - `test_option_equality_ignores_action`: `Option("card","bash",action=3) == Option("card","bash",action=5)`.
  - `test_pg_refuses_mixed_combat`: rollout chunks with two different `checkpoint.sha256` values raise `RunPolicyError`, and so does a sha that differs from the argument.
  - `test_pg_summary_marks_stale_heads`: the PG summary has `stale_value_heads == ["floor", "win"]`.
  - Update the fixtures the survey lists (survey section 6) so that existing tests keep their meaning.
- [ ] **Step 2: Run them.** Run `PYTHONPATH=src:. python3 -m unittest` on the touched unit modules; torch modules go through the container routes `--run-policy` and `--run-policy-pg`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - `run_policy.py` imports `FeatureVocab, V3FeatureVocab, collate, collate_v3, EXTRA_FEATURES, V3_EXTRA_FEATURES` unaliased, and each use names the class it means.
  - `Option.action` becomes `field(default=None, compare=False)`.
  - S2-ROUND ignores `policy_round` as it ignores `round`.
- [ ] **Step 4: Run the unit tests and the container routes** `--run-policy`, `--run-policy-v4`, `--run-policy-pg`, `--stage2-native` and `--full-run-native`. Expected: PASS.
- [ ] **Step 5: Commit:** `fix: stage-2 items parked for stage 3 (policy round, gate pins, vocab names, option equality, PG combat pin)`.

### Task 2: Run recording and fight starts

**Files:**
- Modify: `scripts/neural/full_run_entry.py` (`RunEnv` construction around 765, `start_fight`, the chunk writer)
- Test: `tests/unit/test_full_run_recording.py`, `tests/integration/test_full_run_native.py`

**Interfaces:**
- Produces:
  - `--record-replay`, allowed only on `stage2-train`, `selection-256` and `final-512`.
  - Per chunk: `records/<run_id>.record` (raw bytes from `env.record()`) and `fight_starts.jsonl`. Each row has `case_id`, `run_id`, `record_sha256`, `steps` (accepted actions before the fight's first combat decision), `act`, `floor`, `boss`, `encounter`, `kind` (`hallway`, `elite` or `boss`, by the stage-2 elite set), `partition` and `boundary` (`supported` or the Gym's refusal class).
  - Summary provenance gains `record_replay: true`.

- [ ] **Step 1: Write the failing tests:**
  - `test_record_flag_writes_fight_starts`: unit, with a fake env.
  - `test_unsupported_fight_start_counted`: a fake start that the validator refuses is written with its `boundary` reason and counted in the summary as `fight_starts_unsupported`. Other fights are unaffected.
  - The native test `test_recorded_fight_loads_as_recipe`: play 2 stage2-train runs (round 63) with recording on. Load every supported fight start as `{"id", "recipe": {"record_sha256", "steps"}}` in `StandardCombatEnv(records=[record], partition="train")`. Assert that the first view's public HP, max HP, encounter and hand size equal the run's view at that fight start.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Build `RunEnv(..., record_replay=True)` when the flag is set.
  - Capture `steps = decisions` at `start_fight`.
  - Write the record at run end, and for a faulted run too, since the fault is in the record. The chunk still fails as a whole.
  - Classify each start by loading it through the Gym catalog validator. This is cheap: one load per fight.
  - The record bytes are never written into `fights.jsonl`, `policy_decisions.jsonl` or `runs.jsonl`.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit:** `feat: record runs and their fight starts as Gym recipes`.

### Task 3: Recording probe (controller, measure first)

- [ ] **Step 1:** Play 256 stage2-train runs, round 63 chunk 1, with recording on: the repaired policy, sampled, with S1. Record:
  - CPU-s per run, with recording on and off (round 63 chunk 0 exists without recording);
  - record bytes per run (mean and max);
  - the share of fight starts by `boundary` class.
- [ ] **Step 2:** Load every supported start as a recipe in `StandardCombatEnv`, and time load and reset.
- [ ] **Step 3: Stop rule.** If more than 2% of fight starts are unsupported, or any record exceeds 8 MiB, stop and ask the user. Otherwise write the numbers to the ledger and to "Pinned constants" as a dated amendment, and go on.

### Task 4: Run-sourced cases, shards and RS-256

**Files:**
- Create: `src/spire_learn/neural/run_cases.py`
- Create: `scripts/neural/run_cases_entry.py`
- Modify: `src/spire_learn/neural/cases.py` (`_validate_standard_entry`, `NeuralCase` record support)
- Test: `tests/unit/test_run_cases.py`, `tests/unit/test_cases_recipes.py`

**Interfaces:**
- Produces:
  - `select_fights(fight_starts: Iterable[dict]) -> list[dict]`, the pinned selection rule.
  - `build_shards(chunks: Sequence[Path], *, split: str, out: Path) -> RunCasesManifest`. Shards hold ≤256 entries and ≤64 MiB of records. Each shard directory holds `catalog.json` and the `records/` it needs. The manifest has schema `spire-learn-run-cases-v1`, with per-shard SHAs, counts by kind and act, and exclusions by reason.
  - `build_rs_panel(chunks, *, out) -> RunCasesManifest`, the pinned RS-256 rule.
  - `cases.py` accepts a recipe entry `{"id", "recipe": {"record_sha256", "steps"}}` and carries the record bytes with the case, never in its JSON.

- [ ] **Step 1: Write the failing tests:**
  - `test_select_fights_rule`: the pinned hash rule; all non-Act 1 hallway fights are kept.
  - `test_validation_split_by_record`: every fight of a run lands in one split.
  - `test_only_train_partition_recipes`: `build_shards` refuses chunks whose panel is not `stage2-train` or whose partition is not `train`. `build_rs_panel` accepts only `selection-256`.
  - `test_shards_respect_gym_caps`: 300 entries, or 70 MiB of records, become 2 shards with no entry lost.
  - `test_refused_recipe_excluded`: unsupported starts are excluded and counted.
  - `test_faulted_chunk_refused`: a chunk without `summary.json` is refused.
  - `test_recipe_case_roundtrip`: a `NeuralCase` holding a recipe entry validates, and its JSON has no record bytes.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Reset seeds for a shard's cases are `environment_seed_for("train", replica=201, ordinal=c·2**20 + shard·256 + local)` for labelling, and `environment_seed_for("selection", replica=0, ordinal=2**33 + 2**20 + i)` for RS-256. Replica 201 and that selection offset are reserved for stage 3; a test asserts they are disjoint from existing panels.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit:** `feat: run-sourced recipe cases, shards and the RS-256 panel`.

### Task 5: The labeller takes run-sourced shards

**Files:**
- Modify: `scripts/neural/distill_label_entry.py` (`_check_gym`, `plan_jobs`, `run_chunk`, the mixed player, the CLI)
- Modify: `scripts/neural/search_teacher_entry.py` (`_fight_env` and `preflight` pass `records=`)
- Modify: `scripts/neural/student_eval_entry.py` (evaluates RS-256 recipe cases)
- Test: `tests/unit/test_distill_label_runcases.py`, `tests/neural/test_distill_label_runcases.py` (container)

**Interfaces:**
- Consumes: Task 4's manifest and `NeuralCase` recipe support.
- Produces:
  - `distill_label_entry --run-cases MANIFEST --shards FIRST:COUNT --mixed-student DIR ...`. `--recipe` stays as it is, and the two options are mutually exclusive.
  - Chunk manifests are unchanged in schema, with `observation.gym_revision = 6062571f…` and a `run_cases` provenance block (manifest SHA and record SHAs).

- [ ] **Step 1: Write the failing tests:**
  - `test_run_cases_jobs`: jobs come from the manifest's train shards; validation shards are labelled into `validation/`.
  - `test_mixed_student_identity`: the mixed player is loaded by `student_eval.load_student` and recorded by checkpoint SHA, and the PPO r1 path is unchanged.
  - `test_records_passed_to_env`: a fake env receives `records=`.
  - `test_rows_hold_no_record_bytes`: no shard row contains record bytes or seeds.
  - Container test: label 4 recipe fights from the Task 2 native fixture with `current-v2`, and check that rows exist and the observation fingerprint is v1.2.8.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit:** `feat: label run-sourced recipe fights with a student as the mixed player`.

### Task 6: The trainer accepts epoch drop-in revisions; the stage-3 student config

**Files:**
- Modify: `scripts/neural/distill_train_entry.py` (`check_observation`)
- Modify: `src/spire_learn/neural/config.py` (`load_distill_config`: an optional `[environment] accepted_gym_revisions`)
- Create: `configs/neural/distill-gym-1.2.8/s3-c1.toml` (gradient steps filled in at Task 8 by the pinned formula, in its own commit)
- Test: `tests/unit/test_distill_revisions.py`

**Interfaces:**
- Produces: a dataset may mix chunks whose `gym_revision` is in `accepted_gym_revisions`, while `schema_id`, `schema_fingerprint` and `descriptor_digest` still match exactly. The training summary records the per-revision row counts.

- [ ] **Step 1: Write the failing tests:**
  - `test_mixed_revisions_allowlist`: allowed revisions pass. An unlisted revision, or a fingerprint mismatch, raises.
  - `test_default_is_exact`: without the key, behaviour is unchanged.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Copy `s1-pilot.toml` into `s3-c1.toml`, changing only the identity name, the `gym_revision` (v1.2.8), `accepted_gym_revisions` and `gradient_steps` (a placeholder that Task 8 fills; the config refuses to load until it is filled).
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit:** `feat: train students on epoch drop-in revisions; stage-3 student config`.

### Task 7: Gates G5, S3-COMBAT and S3-CYCLE

**Files:**
- Modify: `scripts/neural/distill_gates.py` (a `g5` subcommand)
- Modify: `scripts/neural/run_gates.py` (`pair --gate S3-COMBAT|S3-CYCLE` with `--a-checkpoint`, `--b-checkpoint`, `--a-policy-sha`, `--b-policy-sha`)
- Test: `tests/unit/test_distill_gates_g5.py`, `tests/unit/test_run_gates.py`

**Interfaces:**
- Produces:
  - `distill_gates.py g5 --candidate SUMMARY... --s1 SUMMARY... --out FILE`, with exactly one summary per panel per arm and the panel identities checked equal. It exits 0 on PASS and 5 on FAIL, and the JSON holds per-panel higher, lower, ties and p.
  - S3-COMBAT allows `combat_player`, `checkpoint` and `checkpoint_model_config` to differ and requires every other identity field to match. S3-CYCLE also allows the stage-2 policy SHA to differ. Each arm's checkpoint SHA (and, for S3-CYCLE, policy SHA) must equal its argument.

- [ ] **Step 1: Write the failing tests:**
  - `test_g5_fails_on_significant_loss`, `test_g5_passes_on_tie`, `test_g5_refuses_panel_mismatch`.
  - `test_s3_combat_pins_checkpoints`: a wrong pin exits 2, and a different learner revision exits 2.
  - `test_s3_combat_refuses_policy_difference`.
  - `test_s3_cycle_allows_policy_and_checkpoint`.
  - `test_existing_gates_unchanged`: R3, R4, S2-ROUND and S2-FINAL still refuse a checkpoint difference.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit:** `feat: stage-3 gates (combat non-inferiority, combat and cycle run gates)`.

### Task 8: Cycle-1 collection and labelling (controller)

- [ ] **Step 1:** Record the RS-256 source: `selection-256` with the repaired policy and S1, `R3_SEED`, recording on. Build RS-256 and write its manifest SHA to the ledger.
- [ ] **Step 2:** Play `COLLECT_RUNS` at `COLLECT_ROUND(1) = 33`, recording on: the repaired policy, sampled, with S1. Faulted chunks are replaced as in Ruling T.
- [ ] **Step 3:** Build the train and validation shards. Write the ledger: fights by kind and act, exclusions by reason, and record bytes.
- [ ] **Step 4:** Label with `current-v2`, `S3_LABEL_SEED(1)` and S1 as the mixed player, in chunks of 8 shards on CPU. Write the dataset manifest (dataset-v1 plus the cycle-1 chunks), compute `gradient_steps` by the pinned formula, and commit it to `s3-c1.toml` before training.

### Task 9: Train S3-C1 and gate it (controller)

- [ ] **Step 1:** Train `s3-c1` with `distill_train_entry --gpu-wait 13958643712:30:21600`.
- [ ] **Step 2:** Evaluate S1 and S3-C1 on v1.2.8 on the selection panel, the boss panel and RS-256, with `student_eval_entry`. Run G5. **If G5 fails, stop and ask the user.**
- [ ] **Step 3:** Play `selection-256` with the repaired policy and S3-C1. Run S3-COMBAT against `round8e-da20`, replayed at the shared learner revision if the revision differs. If it refuses (a significant loss), stop and ask the user. Record whether it "improves".

### Task 10: PG rounds with the new student (controller)

- [ ] **Step 1:** For k = 1…4, run `PG_ROUND(1, k)` as in stage 2, with `--combat-player student:<S3-C1>`, parent the last accepted policy and KL toward round 0. Acceptance is against the last accepted round and the cycle-start arm, which is Task 9 Step 3's arm. Use one ledger line per round. Two consecutive rejections: stop and ask the user.
  - The gate is `run_gates stage2-round` with the cycle-start arm in the `--round0` slot and `--round0-sha` set to the cycle-start policy SHA (`a0710439…` in cycle 1). Every arm plays S3-C1, so no checkpoint difference arises.
  - `run_policy_pg_entry` gets `--reference` = round 0 (`dbb87369…`) for the KL, as in stage 2, and the combat checkpoint SHA from Task 1.
- [ ] **Step 2:** Run S3-CYCLE: the cycle-1 end arm against cycle 0 (`round8e-da20`, S1). Apply "Cycle continuation".

### Task 11: Further cycles, final panel and results (controller and docs)

- [ ] **Step 1:** While cycle continuation holds and c < `C_MAX`, repeat Tasks 8–10 for cycle c+1:
  - collect with the cycle-c end policy and student;
  - label with that student as the mixed player;
  - train `s3-c{c+1}` on dataset-v1 plus all run-sourced chunks;
  - G5 against S1 and against the previous student; S3-COMBAT; PG rounds; S3-CYCLE.

  No RS-256 rebuild.
- [ ] **Step 2:** Play `final-512` once: the stage-3 end arm against the stage-2 end arm (repaired policy with S1) with `S3_FINAL_SEED`. Report the paired result; it is report-only.
- [ ] **Step 3:** Write `docs/neural-run-decisions-stage3.md`, aggregates only. Cover:
  - the probe and the ceiling;
  - recording costs and exclusions;
  - the dataset sizes;
  - G5 per panel per cycle;
  - S3-COMBAT and S3-CYCLE;
  - the PG round table;
  - the final panel with Heart and key counts;
  - deaths by act and kind against stage 2;
  - CPU and GPU hours;
  - the gate multiplicity on selection-256;
  - the reuse of the final environment panel;
  - RNG-001 and TIME-001.

  Pin the stage-4 starting policy and student by SHA. Add a README line.
