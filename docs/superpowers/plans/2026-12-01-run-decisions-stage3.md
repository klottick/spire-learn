# Run Decisions: Stage 3 Implementation Plan

**Status (2026-12-02):** closed after cycle 1. S3-C1 failed G5 (selection regression), and by user decision Tasks 10–11's cycle steps, S3-FINAL and the cross-build check were not run. Results: [docs/neural-run-decisions-stage3.md](../../neural-run-decisions-stage3.md).

**Budget amendment (2026-12-02, Ruling AF):** measured per cycle at about 36.6k fights, 5.1 core-hours of collection, 31 core-hours of labelling (3.05 CPU-s per fight including recipe load and reset, 3.005 of fight time only; 18.3 rows per fight), about 672k rows and about 3.5 GB of disk; GO for cycle 1.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Retrain the Ironclad combat student on fights that come from our own runs, labelled by `current-v2`. Re-measure whole runs with it, then alternate run-policy learning and combat retraining while both improve.

**Architecture:**
- **Recording.** Stage-2 style train runs are played with Gym recording on. Each fight start becomes a Gym *reachable recipe*: a record SHA plus a step count. The Gym replays the public prefix and re-samples hidden state on every reset, so the record is a Gym input only.
- **Labelling and training.** The distillation pipeline labels those fights with `current-v2` and trains a new student from scratch, with S1's architecture, on dataset-v1 plus the new fights.
- **Gates.**
  - Regression screens on the existing combat panels and on a run-sourced panel check that the new student shows no detected loss to S1.
  - Run gates allow a combat-checkpoint change, so whole runs can be compared with only the student differing (combat step), or with only the run policy differing (run step).
- **Run policy.** PPO rounds adapt the run policy to the new student.

**Tech Stack:**
- Python 3.12: stdlib on the host; torch and numpy in the runtime container only.
- Spire Gym v1.2.8 (`6062571`, epoch `gym-1.2.4`, profile `configs/neural/gym-1.2.8/runtime.json`).
- The runtime container. CPU for runs and labelling; GPU only for student training, through `gpu_wait`.

**Spec:** `docs/superpowers/specs/2026-11-29-run-decisions-design.md`, section "Stage 3: run-sourced combat states", together with "Panels and measurement" and the standing constraints.
- It builds on `docs/neural-run-decisions-stage2.md`, including the emerald repair, and on `docs/neural-distillation-gym-1.2.4.md`.
- **The probe that sized it:** `~/scratch/spire-learn/stage3-probe/findings.md`. With teacher combat instead of S1, on the same seeds and run policy, selection-256 gains +1.50 floors [+0.66, +2.35] and Act 1 boss clears rise from 97 to 110. The teacher still loses 53% of Act 1 bosses.
- **Facts:** `~/scratch/spire-learn/stage3/survey.md`.
- **Plan review:** Codex, `~/scratch/spire-learn/stage3/plan-review-codex.md`, all findings addressed in this revision.

## Global Constraints

**Authority.** The spec is the authority. User decisions since the spec:
- proceed with stage 3 after the probe (2026-12-01);
- implementers are Opus, with Sol low for simple work; reviewers are Codex plus Neon (2026-12-01);
- all stage-2 rulings stand.
- the user accepted the plan's three recommended calls (2026-12-01):
  1. cycle continuation needs both the combat step (S3-COMBAT) and the run step (S3-RUN) to improve, with S3-CYCLE report-only;
  2. G5 and the run gates are regression screens, not margin-based non-inferiority tests;
  3. the final panel reuses `final-512` with the stage-2 end arm played on it, reported as a comparison on a previously examined panel.

**Starting points.** Each is pinned by SHA-256 and checked by every loader:
- Run policy: `artifacts/development/neural-combat/run-decisions/s2-round8-emerald/train`, summary `a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc`.
- Round-0 KL reference: `s2-round0/train`, summary `dbb87369bcf2c99e94a548f36989454330a5102c107cac69039bf3cf999c269e`.
- S1: `artifacts/development/neural-combat/distill/train/s1-pilot/run-1/train`.
  - training summary `2140e04d32967c831b066d964835d52186faf300b78100f8864f876ecfe10c1c`;
  - checkpoint `dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6`.
- dataset-v1: manifest `f1af38cba5d096660e99521362384f5986ac77772bd39073a4341e4452afc8d7`, with 1,460,864 training rows.

**Privileged data.**
- **Run records.** Records hold the seed, ordinal and full action trace.
  - They are Gym inputs only. They never appear in features, shard rows, labels, reports, stderr or docs.
  - Only their SHA-256 appears in provenance.
  - Recipe resets re-sample hidden state from the public root.
- **Reset seeds and record seeds** follow the same rules.
- **The labeller's own per-decision `labels.research_seed`** is an independent search seed kept for audit. It may stay in rows. It is never a model input or target.
- **Other privileged Gym outputs.** `diagnostic()`, exact checkpoints and `combat_view` `info` tokens never reach features.

**Partitions and roles.**
- Training recipes come only from successful `stage2-train` chunks: partition `train`, replica 200, rounds in `COLLECT_ROUND`.
- Evaluation recipes (RS-256) come only from `selection-256` chunks.
- Manifests carry a role, `train` or `rs-eval`. The labeller accepts only `train`; the recipe evaluator accepts only `rs-eval`.
- Record bytes are bound to their chunk by SHA at every boundary.

**Faults.** Faults are errors. They are never losses and never retried.
- **Rollout or collection chunk faults.** The chunk is excluded. Replacement chunks 64, 65 and 66 keep counts exact (Ruling T). More than 3 in a round: stop and ask.
- **Selection or final runs** are never replaced. A fault there: stop and ask.
- **Recipe refusals at load:**
  - `RunUnsupportedBoundaryError`, and `RunInputError` from an incompatible replay, are excluded with a counted reason;
  - any other error propagates as a fault.
- **Labelling faults.** The fight's shard is excluded with its fights counted. More than 1% of shards faulted in a cycle: stop and ask.

**Gates.**
- No tuning after a failed gate: stop and ask the user.
- Every constant in "Pinned constants" is committed before any run uses it.
- All arms of a gate share a clean learner revision. Replay an arm at the shared revision rather than relax the gate (Ruling V).
- Every censor STOP (exit 6), on any gate, stops the plan for the user. It is never a rejection.

**Same build.** Every comparison is made on Gym v1.2.8. S1's v1.2.5 panel results are not reused; Task 9 re-evaluates S1 on v1.2.8.

**Records and budgets.**
- Record:
  - the learner and Gym revisions and dirty state;
  - the profile, schema and reward identity;
  - panel identities and seeds;
  - the config, dataset, checkpoint and policy hashes;
  - record SHAs;
  - CPU, GPU and disk use per step.
- Rollouts, records, shards and checkpoints stay local under `artifacts/`. Docs carry aggregates only.

**Environment.**
- Install nothing; ask before any dependency.
- The GPU is shared, and Hermes has priority. `gpu_wait` (13 GiB free, 30 s poll, 6 h maximum) yields by free memory only, so the controller also checks that no other session has announced a GPU hold. The petranaki pilot released its hold at 2026-12-01 13:54Z.
- Never edit or commit a tree mounted by a running container.

**Disclosure.** RNG-001 and TIME-001 apply. These are simulator results.

## Review Focus

1. **A fight start the Gym will not load as a recipe:**
   - one opening on a `combat_selection` boundary;
   - adjacent combats;
   - a capped fight.

   Expected: excluded with a named, counted reason. The run's other fights still load. Tests: Task 2 `test_fight_start_classes` and Task 4 `test_refused_recipe_excluded`.
2. **A selection manifest, or a relabelled or substituted record, reaching the labeller.** Expected: refused. Test: Task 4 `test_manifest_roles_and_binding`.
3. **A shard over the Gym caps** (256 entries, 64 MiB of records, 8 MiB per record). Expected: split, never truncated. Test: Task 4 `test_shards_respect_gym_caps`.
4. **Dataset chunks from a revision outside the allowlist, or with a different observation fingerprint**, at dataset read time. Expected: refused. Test: Task 6 `test_read_dataset_revision_policy`.
5. **Screen or gate inputs that are incomplete or mismatched:**
   - the wrong panel;
   - duplicate or missing cases;
   - a wrong checkpoint or policy pin;
   - a faulted summary.

   Expected: exit 2, never a passing tie. Tests: Task 7 `test_g5_refuses_bad_inputs` and `test_s3_gates_pin_identities`.

## Pinned constants

| Name | Value |
|---|---|
| Cycle | One combat step (collect, label, train, screen, S3-COMBAT) followed by one run step (up to `PG_ROUNDS_PER_CYCLE` rounds, then S3-RUN). Cycles are `c = 1, 2, 3` |
| `C_MAX` | 3 cycles |
| `COLLECT_ROUND(c)` | `32 + c`, a stage2-train round index (rounds 33–35, replica 200, the stage-2 ordinal rule) |
| `COLLECT_RUNS` | 8,192 sampled runs per cycle (32 chunks × 256). Run policy: the cycle-start policy. Combat: the cycle's current student. Seed `S2_TRAIN_SEED = 2026120201` |
| `PG_ROUND(c, k)` | `8 + 4(c−1) + k` for k = 1…4 (cycle 1: rounds 9–12; cycle 2: 13–16; cycle 3: 17–20) |
| `PG_ROUNDS_PER_CYCLE` | 4. `ROUND_RUNS` is 16,384. The PPO settings are stage 2's, unchanged. KL is toward round 0 (`dbb87369…`), a fixed anchor separate from the acceptance anchor |
| Fight selection | All supported fight starts except Act 1 hallway fights. Act 1 hallway fights are kept when `sha256("s3-hallway:" + case_id)` first byte is < 64 (25%) |
| Validation split | A run goes to validation, with all its fights, if `sha256("s3-val:" + record_sha256)` first byte is < 13 (about 5%) |
| Shard identity | Cycle c's shards have global indices `10000·c + j`, with j < 4,096. Reset seeds are `environment_seed_for("train", replica=201, ordinal=c·2**20 + j·256 + local)` |
| `S3_LABEL_SEED(c)` | `2026120600 + c` |
| Mixed fights | Every 5th fight uses the cycle's current student as the mixed player (S1 in cycle 1), with a coin per move, as in dataset-v1 |
| Student config | `configs/neural/distill-gym-1.2.8/s3-c{c}.toml`: S1's architecture and distill settings (embedding 16, hidden 64, value heads 3, tau 0.021474…, lr 3e-4, batch 512), trained from scratch with seed 1. `gradient_steps = round(17120 × train_rows / 1,460,864)`. Output root `artifacts/development/neural-combat/distill/train/s3-c{c}/` |
| Dataset | dataset-v1 plus every run-sourced chunk from cycles 1…c. Per-source revision, row and split counts are recorded |
| `ACCEPTED_GYM_REVISIONS` | `731fca0e…` (v1.2.5, dataset-v1) and `6062571f…` (v1.2.8). The observation schema ID, fingerprint and descriptor digest must match exactly |
| RS-256 | A run-sourced evaluation panel: one fight per run from the 256 runs of `selection-256`, recorded with the repaired policy, S1 and `R3_SEED`. From each run, take the supported boss or elite start with the smallest `sha256("rs256:" + case_id)`; if there is none, the smallest over all its supported starts. Reset seed `environment_seed_for("selection", replica=0, ordinal=2**33 + 2**20 + i)`. Built once, in Task 8. A run with no supported start stops the build for a ruling |
| Screen G5 | A regression screen, not a non-inferiority test. New student vs S1, both on v1.2.8, on the selection panel (`338fcbef…`), the boss panel (`5f9a0f41…`) and RS-256 (its manifest SHA), with paired exact McNemar per panel. **FAIL** if any panel has `lower > higher` and p < 0.05. It reports discordant pairs and the paired 95% interval of the win-rate difference |
| S3-COMBAT | Combat step on `selection-256`, `R3_SEED`: the cycle-start policy with the new student vs the same policy with the previous student. Both checkpoint and policy SHAs are pinned. **FAIL** on a significant loss. **Improves** if `higher > lower` and p < 0.05 |
| Round acceptance | As in stage 2, with every arm on the new student. Round k is accepted if it loses to neither the last accepted round nor the cycle-start arm (the S3-COMBAT candidate arm). Two consecutive rejections: stop and ask |
| S3-RUN | Run step: the last accepted policy vs the cycle-start policy, both with the new student. Pinned. **Improves** as above. If no round was accepted, S3-RUN does not improve |
| Cycle continuation | Go to cycle c+1 only if G5 passed, S3-COMBAT improves and S3-RUN improves. Otherwise end the alternation and go to the final panel. S3-CYCLE (cycle end vs the previous cycle's end, both components changing) is reported and never decides |
| Final | `final-512`. Environment seeds come from partition `final`, ordinal `2**34 + i`. Research seed `S3_FINAL_SEED = 2026120701`. Played once, at stage end, and report-only (S3-FINAL). The stage-3 end arm plays against the stage-2 end arm, the repaired policy with S1, which was never played on final and is played here. The panel was examined once, in stage 2, and was used for no selection. The doc calls this a report-only comparison on a previously examined panel |
| Gate research seed | `R3_SEED = 2026120101` for every selection-256 gate |
| Budgets (go/no-go) | Set after Task 3. A cycle proceeds if its projected labelling is ≤ 250 core-hours and its disk use is ≤ 200 GiB. Otherwise stop and ask |

---

### Task 1: Stage-3 blockers in the stage-2 code, then parked refactors

**Files:**
- Modify:
  - `scripts/neural/full_run_entry.py` (`_stage2_provenance`, about lines 874-883);
  - `scripts/neural/run_gates.py` (`evaluate_pair`, about 307-325; `stage2-round`, about 365-401);
  - `scripts/neural/run_policy_pg_entry.py` (parser, `load_rollout_rows` call at :55, summary);
  - `src/spire_learn/neural/run_policy_pg.py` (`_read_chunk`, `load_rollout_rows`, summary);
  - `src/spire_learn/neural/run_policy.py:22-26` and its uses;
  - `src/spire_learn/neural/run_record.py:106-113`.
- Tests:
  - `tests/unit/test_stage2_player.py`
  - `tests/unit/test_run_gates.py`
  - `tests/unit/test_run_policy_pg_rows.py`
  - `tests/unit/test_run_policy_pg_entry.py`
  - `tests/neural/test_run_policy.py`
  - `tests/neural/test_run_policy_pg.py`
  - `tests/integration/test_stage2_native.py`

**Interfaces (produces):**
- `stage2` provenance gains `policy_round: int`, read from the loaded policy summary's `provenance.round`. `round` keeps its panel meaning.
- `run_gates`:
  - `pair --gate S2-FINAL` gains a required `--b-sha`;
  - `stage2-round` gains required `--round0-sha` and `--previous-sha`;
  - S2-ROUND ignores `policy_round`.
- PG checkpoint pin:
  - `load_rollout_rows(..., combat_checkpoint_sha256: str)`;
  - `run_policy_pg_entry --combat-checkpoint SHA`, required;
  - the PG summary records `combat_checkpoint_sha256` and `stale_value_heads: ["floor", "win"]`.

- [ ] **Step 1: Write the failing tests.**
  - `test_stage2_provenance_policy_round`: a selection panel records `round == 0` and `policy_round == 8`.
  - `test_s2_final_pins_baseline_sha` and `test_stage2_round_pins_reference_shas`: a wrong SHA exits 2. Existing cases pass the right SHAs.
  - `test_pg_entry_requires_combat_pin`: the CLI without `--combat-checkpoint` exits 2. With a SHA that differs from any chunk's `provenance.checkpoint.sha256`, or with chunks that mix SHAs, it raises `RunPolicyError`. The pin is persisted in the summary.
  - `test_pg_summary_marks_stale_heads`.
  - Update the fixtures named in survey section 6 so existing tests keep their meaning.
- [ ] **Step 2: Run them** (unit modules on the host; torch modules via the routes `--run-policy-pg` and `--stage2-native`). Expected: FAIL.
- [ ] **Step 3: Implement.** Commit as `fix: stage-3 blockers (policy round, gate pins, PG combat pin)`.
- [ ] **Step 4: Parked refactors**, in a separate commit (`refactor: unaliased policy vocab names; Option equality ignores action`):
  - `run_policy.py` imports `FeatureVocab, V3FeatureVocab, collate, collate_v3, EXTRA_FEATURES, V3_EXTRA_FEATURES` unaliased, and each use names the class it means.
  - `Option.action` becomes `field(default=None, compare=False)`.
  - Test: `test_option_equality_ignores_action`.
- [ ] **Step 5: Run** the unit tests and the routes `--run-policy`, `--run-policy-v4`, `--run-policy-pg`, `--stage2-native` and `--full-run-native`. Expected: PASS.

### Task 2: Run recording and classified fight starts

**Files:**
- Create: `src/spire_learn/neural/run_recipes.py`, a recipe contract shared with Tasks 4, 5 and 8.
- Modify: `scripts/neural/full_run_entry.py` (`RunEnv` construction around :765, `start_fight` and `finish_fight`, the chunk writer).
- Tests: `tests/unit/test_full_run_recording.py`, `tests/unit/test_run_recipes.py`, `tests/integration/test_full_run_native.py`.

**Interfaces (produces):**
- `run_recipes.py`:
  - `recipe_entry_id(case_id: str) -> str` maps `run-NNN/fight-NNN` to `run-NNN_fight-NNN`, which must match `[A-Za-z0-9_-]{1,64}`.
  - `recipe_catalog(entries: Sequence[dict]) -> dict` builds the envelope `{"catalog_schema_id": "spire-gym-standard-combat-catalog-v1", "profile_id": "standard-combat-v1", "entries": [...]}`.
  - `classify_start(record: bytes, steps: int, entry_id: str, *, partition: str) -> str` returns `supported`, `unsupported_boundary` or `incompatible_replay`. It constructs `StandardCombatEnv(recipe_catalog([...]), records=[record], partition=partition)` and closes it. `RunUnsupportedBoundaryError` maps to `unsupported_boundary`; `RunInputError` naming an incompatible replay maps to `incompatible_replay`; anything else propagates.
- `full_run_entry --record-replay` is allowed only on `stage2-train` and `selection-256`. A successful chunk publishes, before `summary.json`:
  - `records/<run_id>.record` (raw bytes);
  - `fight_starts.jsonl`, with rows `case_id`, `entry_id`, `run_id`, `record_sha256`, `steps`, `act`, `floor`, `boss`, `kind`, `encounter`, `partition` and `start_class`.

  `steps` is the number of accepted actions before the fight's first combat decision, captured at `start_fight`. `encounter` and `kind` are written at `finish_fight` from `last_exit`. A capped fight's start has `start_class = "censored"` and is excluded downstream.
- The summary gains `record_replay: true`, the counts of `start_class`, and record bytes (total and max).
- A faulted run fails its chunk as before. No record is published for a failed chunk, and record bytes never enter fault payloads or stderr.

- [ ] **Step 1: Write the failing tests:**
  - `test_recipe_entry_id`;
  - `test_classify_start_mapping`: fake Gym errors map to the three classes, and an unexpected error propagates;
  - `test_record_flag_writes_fight_starts`: a fake env covers a normal start, adjacent combats, a capped fight and a fault; offsets, publication order and the absence of a record on fault are checked;
  - `test_fight_start_classes`: counts land in the summary;
  - the native test `test_recorded_fight_loads_as_recipe`, which creates its own fixture in the test:
    1. play 2 stage2-train runs (round 63) with recording on;
    2. load every supported start through `classify_start` and a `StandardCombatEnv` reset;
    3. assert that HP, max HP, encounter, hand size and the deck multiset in the first view equal the run's view at that fight start.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit:** `feat: record runs and classify their fight starts as Gym recipes`.

### Task 3: Recording and labelling probe (controller, measure first)

- [ ] **Step 1: Paired cost.** Replay stage2-train round 63 chunk 0, which exists without recording, with recording on: the same seeds, the repaired policy (sampled) and S1. Report:
  - CPU-s per run with recording on and off;
  - record bytes per run, mean and max;
  - the `start_class` shares by act and kind.
- [ ] **Step 2: Recipe timing.** Time recipe admission, prefix replay and reset for all supported starts, loading one-entry catalogs.
- [ ] **Step 3: Micro-label.** Label 64 supported starts (stratified by kind, hash-chosen) with `current-v2` and S1 as the mixed player, through Task 5's path once it is merged. Measure CPU-s per fight and rows per fight.
- [ ] **Step 4: Budget and stop rules.**
  - Compute the projected cycle budget: collection, labelling for the selected fights, disk use and training rows.
  - Stop and ask if:
    - more than 2% of all starts, or more than 5% of boss or elite starts, are not `supported`;
    - any record exceeds 8 MiB;
    - the budget fails the go/no-go.
  - Otherwise, write the numbers to the ledger and to "Pinned constants" as a dated amendment.

### Task 4: Run-sourced case manifests, shards and RS-256

**Files:**
- Create: `src/spire_learn/neural/run_cases.py`, `scripts/neural/run_cases_entry.py`.
- Modify: `src/spire_learn/neural/cases.py` (recipe entries in `_validate_standard_entry` and `NeuralCase`; record bytes are carried, never serialized).
- Tests: `tests/unit/test_run_cases.py`, `tests/unit/test_cases_recipes.py`.

**Interfaces:**
- Consumes: Task 2's `run_recipes` and chunk layout.
- Produces:
  - `select_fights(starts: Iterable[dict]) -> list[dict]`, the pinned rule over `start_class == "supported"`.
  - `build_train_shards(chunks: Sequence[Path], *, cycle: int, out: Path) -> dict`, which validates each chunk:
    - a successful summary;
    - panel `stage2-train`, partition `train`, replica 200;
    - round == `COLLECT_ROUND(cycle)`;
    - unique run indices;
    - each record's SHA equal to its `fight_starts` rows;
    - `record_replay: true`.

    It writes shards of ≤256 entries and ≤64 MiB of records. Each shard has `catalog.json`, `records/` and `cases.json`, with the pinned shard identity and reset seeds. The manifest has schema `spire-learn-run-cases-v1`, `role: "train"`, the source chunk summary SHAs, per-shard SHAs (catalog, cases and every record), counts by kind, act and split, and exclusions by reason.
  - `build_rs_panel(chunks: Sequence[Path], *, out: Path) -> dict`, which accepts only `selection-256` chunks with `R3_SEED` and recording, applies the pinned RS-256 rule, and writes `role: "rs-eval"`.
  - `load_shard(manifest: Path, shard: str, *, role: str) -> list[NeuralCase]`, which verifies every SHA before returning cases and refuses a role mismatch.

- [ ] **Step 1: Write the failing tests:**
  - `test_select_fights_rule`.
  - `test_validation_split_by_record`.
  - `test_manifest_roles_and_binding`: a train manifest refuses selection chunks, wrong rounds and duplicate run indices. `load_shard` refuses a substituted record, a role mismatch and an edited `cases.json`.
  - `test_shards_respect_gym_caps`: 300 entries, or 70 MiB of records, become 2 shards with no entry lost.
  - `test_refused_recipe_excluded` and `test_faulted_chunk_refused`.
  - `test_shard_identity_ranges`: global indices for cycles 1–3, with j < 4,096, are disjoint from 1000–1263 and from each other. Reset seeds are disjoint from the existing panels and dataset-v1.
  - `test_rs_panel_one_per_run`: 256 cases, one per run; boss or elite is preferred; a run with no supported start raises.
  - `test_recipe_case_roundtrip`: case JSON holds no record bytes.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit:** `feat: run-sourced recipe manifests, shards and the RS-256 panel`.

### Task 5: The labeller and a recipe evaluator

**Files:**
- Modify:
  - `scripts/neural/distill_label_entry.py` (`_check_gym`, `plan_jobs`, `run_chunk`, the mixed player, the CLI, chunk verification);
  - `scripts/neural/search_teacher_entry.py` (`_vector_env` takes `records=`; it is used by both `preflight` and `_fight_env`).
- Create: `scripts/neural/recipe_eval_entry.py`.
- Tests:
  - `tests/unit/test_distill_label_runcases.py`
  - `tests/unit/test_recipe_eval.py`
  - `tests/neural/test_distill_label_runcases.py` (container)
  - `tests/neural/test_recipe_eval.py` (container)

**Interfaces:**
- Consumes: Task 4's `load_shard`.
- Produces:
  - `distill_label_entry --run-cases MANIFEST --shards FIRST:COUNT --mixed-student DIR --seed N --teacher current-v2 --teachers configs/neural/search-teacher-gym-1.2.4/teachers-v2.json --allow-uncalibrated ...`.
    - `--run-cases` excludes `--recipe`, and `--mixed-student` excludes `--mixed-checkpoint`.
    - `FIRST` is a global shard index (the pinned shard identity).
    - Jobs are ordered by (shard, local). Validation shards label into `validation/`.
    - The mixed player is loaded by `student_eval.load_student`, wrapped in an adapter with `reseed(seed)` and `act(...)`, and recorded by checkpoint SHA.
    - Chunk manifests keep their schema. They gain a `run_cases` block (manifest SHA and shard SHAs). Chunk verification checks the block, and `observation.gym_revision` is `6062571f…`.
  - `recipe_eval_entry.py --manifest RS_MANIFEST --student DIR --out DIR`. It plays every RS-256 case once with the student (argmax) on v1.2.8 at the case's reset seed, recording outcome, HP and steps per case. The summary has schema `spire-learn-recipe-eval-v1`: the panel manifest SHA, checkpoint SHA, learner and Gym revisions, and the dirty flag. G5 accepts this summary for RS-256.

- [ ] **Step 1: Write the failing tests:**
  - `test_run_cases_jobs`: global indices, ordering and the validation split.
  - `test_mixed_student_identity`: the adapter is deterministic per seed, and the PPO r1 path is unchanged.
  - `test_records_passed_to_vector_env`: the records reach both `preflight` and the fight.
  - `test_rows_hold_no_privileged_bytes`: shard rows contain no record bytes, reset seed or record seed. `labels.research_seed` stays.
  - `test_recipe_eval_summary`.
  - Container tests: label 4 fights from Task 2's in-test fixture with `current-v2`, then evaluate them with S1 through `recipe_eval_entry`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit:** `feat: label run-sourced recipes; recipe evaluator for RS-256`.

### Task 6: Dataset revision policy and the stage-3 student config

**Files:**
- Modify:
  - `src/spire_learn/neural/distill_train.py` (`read_dataset` and its callers take a revision policy);
  - `scripts/neural/distill_train_entry.py` (`check_observation`);
  - `src/spire_learn/neural/config.py` (`load_distill_config` gains the optional `[environment] accepted_gym_revisions`).
- Create: `configs/neural/distill-gym-1.2.8/s3-c1.toml`. Its `gradient_steps` and `identity.config_hashes.distill` are authored together in Task 8.
- Test: `tests/unit/test_distill_revisions.py`.

**Interfaces (produces):** a dataset may mix chunks whose `gym_revision` is in `accepted_gym_revisions`, while the schema ID, fingerprint and descriptor digest match the live schema exactly. The default is exact matching. The training summary records rows by revision and split.

- [ ] **Step 1: Write the failing tests:**
  - `test_read_dataset_revision_policy`: a dataset with a v1.2.5 and a v1.2.8 chunk loads under the policy. An unlisted revision, or a fingerprint mismatch, raises.
  - `test_default_is_exact`.
  - `test_s3_config_refuses_placeholder`: the config refuses to load until `gradient_steps` and the distill hash are filled and agree.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** `s3-c1.toml` is `s1-pilot.toml` with these changes only:
  - the identity name;
  - `gym_revision` 6062571f;
  - `accepted_gym_revisions`;
  - the output root;
  - the placeholder steps.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit:** `feat: train students across epoch drop-in revisions; stage-3 student config`.

### Task 7: Screen G5 and the gates S3-COMBAT, S3-RUN, S3-CYCLE and S3-FINAL

**Files:**
- Modify: `scripts/neural/distill_gates.py` (a `g5` subcommand) and `scripts/neural/run_gates.py` (new `pair --gate` modes).
- Tests: `tests/unit/test_distill_gates_g5.py`, `tests/unit/test_run_gates.py`.

**Interfaces (produces):**
- **`distill_gates.py g5`.**
  - Usage: `--candidate-checkpoint SHA --s1-checkpoint SHA --selection A B --boss A B --rs A B --rs-manifest SHA --out FILE`, where A is the candidate's summary and B is S1's.
  - It requires:
    - the pinned panel identities and full one-to-one case and seed coverage, with no duplicates;
    - completed, unfaulted summaries;
    - v1.2.8 on both sides;
    - the same clean learner revision;
    - checkpoint SHAs equal to the pins.
  - Exit 0 on PASS, 5 on FAIL, 2 on invalid input.
  - The JSON holds, per panel: higher, lower, ties, p, and the paired 95% interval of the win-rate difference.
- **`run_gates pair` modes:**
  - `--gate S3-COMBAT`: allows the combat identity to differ. It needs `--a-checkpoint`, `--b-checkpoint` and `--policy-sha`, and both arms must have that stage-2 policy SHA.
  - `--gate S3-RUN`: allows the stage-2 policy SHA and `policy_round` to differ. It needs `--checkpoint`, `--a-policy-sha` and `--b-policy-sha`.
  - `--gate S3-CYCLE`: allows both. It needs all four pins and is report-only.
  - `--gate S3-FINAL`: the same as S3-CYCLE, but on `final-512` with seed 2026120701. It requires 512 paired runs and is report-only.
  - Every mode keeps the censor STOP (exit 6) and the shared clean learner revision. Each JSON adds an `improves` boolean (`higher > lower` and p < 0.05).

- [ ] **Step 1: Write the failing tests:**
  - `test_g5_fails_on_significant_loss`, `test_g5_passes_on_tie`;
  - `test_g5_refuses_bad_inputs`: identical but wrong panels, duplicate or missing cases, a wrong checkpoint, mixed builds, a faulted summary;
  - `test_s3_gates_pin_identities`: each mode refuses a wrong pin and an unallowed difference;
  - `test_s3_improves_flag`, `test_s3_final_requires_512`, `test_s3_censor_stop`;
  - `test_existing_gates_unchanged`: R3, R4, S2-ROUND and S2-FINAL still refuse a checkpoint difference.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit:** `feat: stage-3 screen G5 and gates S3-COMBAT, S3-RUN, S3-CYCLE, S3-FINAL`.

### Task 8: Cycle-1 collection and labelling (controller)

- [ ] **Step 1: RS-256.** Record its source:
  - play `selection-256` with the repaired policy and S1, `R3_SEED`, recording on;
  - build RS-256;
  - write its manifest SHA, the source-run count and the exclusions to the ledger.
- [ ] **Step 2: Collection.**
  - Play `COLLECT_RUNS` at round 33 with recording on: the repaired policy, sampled, with S1.
  - Replacement chunks follow the fault rule.
  - Build the train shards.
  - Write to the ledger: fights selected by kind and act, exclusions by reason, record bytes and disk use.
  - Re-check the budget against the Task 3 projection before labelling.
- [ ] **Step 3: Labelling.**
  - Label with `current-v2`, `S3_LABEL_SEED(1)` and S1 as the mixed player, in chunks of 8 shards on CPU.
  - Write the dataset manifest (dataset-v1 plus the cycle-1 chunks).
  - Compute `gradient_steps` from the training rows, and commit it with the matching distill hash to `s3-c1.toml`.
  - Check that the finalized config loads, before training.
- [ ] **Step 4: Cross-build check** (report-only). Over a stratified sample of 256 dataset-v1 fights whose state holds a relic with a counter, compare each first observation under v1.2.5 (stored) and v1.2.8 (rebuilt). Report the share of fights with any differing feature. It is disclosed as a limitation of mixing builds, not gated.

### Task 9: Train S3-C1; G5 and S3-COMBAT (controller)

- [ ] **Step 1: Train.** Run `distill_train_entry` on `s3-c1.toml` with `--gpu-wait 13958643712:30:21600`, after checking that no session has announced a GPU hold.
- [ ] **Step 2: G5.**
  - Evaluate S1 and S3-C1 on v1.2.8 at the same learner revision: the selection and boss panels with `student_eval_entry`, RS-256 with `recipe_eval_entry`.
  - Run G5. **On FAIL, stop and ask the user.**
- [ ] **Step 3: S3-COMBAT.**
  - Play `selection-256` with the repaired policy and S3-C1.
  - Run S3-COMBAT against `round8e-da20`, replayed at the shared revision if it differs.
  - **FAIL or STOP: stop and ask the user.** Record `improves`.

### Task 10: The run step with the new student (controller)

- [ ] **Step 1: PG rounds.** For k = 1…4, run `PG_ROUND(1, k)` as in stage 2:
  - `--combat-player student:<S3-C1>`;
  - `run_policy_pg_entry --combat-checkpoint <S3-C1 SHA> --reference <round 0>`;
  - the parent is the last accepted policy.

  Acceptance uses `run_gates stage2-round` with `--previous` and `--previous-sha` for the last accepted round, and the S3-COMBAT candidate arm in the `--round0` slot with `--round0-sha` = the cycle-start policy SHA. Every arm plays S3-C1. Write one ledger line per round. Two consecutive rejections, or any STOP: stop and ask.
- [ ] **Step 2: S3-RUN and S3-CYCLE.** Run S3-RUN (the last accepted policy vs the cycle-start policy, both with S3-C1) and S3-CYCLE (report-only, against `round8e-da20`). Apply "Cycle continuation".

### Task 11: Further cycles, final panel and results (controller and docs)

- [ ] **Step 1: Further cycles.** While continuation holds and c < `C_MAX`, repeat Tasks 8–10 for cycle c+1. RS-256 is not rebuilt. Each cycle:
  - collects with the cycle-c end policy and student;
  - uses that student as the mixed player;
  - trains `s3-c{c+1}` on dataset-v1 plus all run-sourced chunks;
  - runs G5 against S1, and against the previous student as a second G5;
  - runs S3-COMBAT against the previous student, then the PG rounds, S3-RUN and S3-CYCLE.

  Before each cycle's gates, replay the prior arms at the shared learner revision where needed.
- [ ] **Step 2: Final.** Play `final-512` once with `S3_FINAL_SEED`, for the stage-3 end arm and the stage-2 end arm. Run S3-FINAL.
- [ ] **Step 3: Write `docs/neural-run-decisions-stage3.md`**, aggregates only. Cover:
  - the probe and the teacher ceiling;
  - recording cost and start classes;
  - dataset sizes by source and build, and the cross-build check;
  - G5 per panel per cycle, with intervals;
  - S3-COMBAT, S3-RUN and S3-CYCLE per cycle;
  - the PG round table;
  - the final panel:
    - mean floors and act-boss clears;
    - boss-entry HP;
    - key counts;
    - Heart reaches and wins, with exact binomial 95% intervals, the denominator and the censor treatment;
    - caps and faults per arm;
    - deaths by act and kind against stage 2;
  - the exit check: rule plays and fallbacks 0, or each explained;
  - CPU, GPU and disk hours;
  - the gate multiplicity on selection-256 (gates are regression screens, not non-inferiority);
  - the reuse of the final panel;
  - the identities (environment, profile, schema, reward, learner, configs, checkpoints and policies);
  - RNG-001 and TIME-001.

  Pin the stage-4 starting policy and student by SHA, and add a README line.
- [ ] **Step 4: Close.** Run the final whole-branch review (Opus) with one fix wave, and record the rulings summary.
