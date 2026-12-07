# RUN-SEARCH M1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make run-policy PG trainable in rules epoch `gym-1.2.9`. Then run Fable's M1: stage A (arms A1 and A2), stage B if both A arms fail, gate RUN-SEARCH, and a report-only `final-512`. All of it stays inside the 700 core-h cap.

**Architecture:**
- **Code first.** Code tasks 1–8 merge first:
  - the act-boss row check;
  - per-trainer holds;
  - Ruling 2 truncation in the PG loader;
  - native gym-1.2.9 run-policy acceptance and a pinned PG reference;
  - play-time win counters and the A2 reward variant;
  - the RUN-SEARCH gate;
  - a CPU-budget tool;
  - lifting the PG hold.
- **Then runs.** All gameplay and updates then run at one gated revision, `G_RUN`, with lanes admitted against a global cap ledger.
- **Round shape.** Each round:
  1. plays sampled `stage2-train` rollouts from the last accepted policy;
  2. updates with the existing stage-2 PPO-clip trainer, with KL toward the imported policy;
  3. passes the existing `stage2-round` acceptance on `selection-256`.

**Tech Stack:**
- Python 3.12: stdlib on the host; torch and numpy in the runtime container only.
- Spire Gym v1.2.9 (`7130cd19`), epoch `gym-1.2.9`, profile `configs/neural/gym-1.2.9/runtime.json`.
- `scripts/neural/runtime_container.py`.
- CPU only.

**Spec:** `docs/superpowers/specs/2026-12-07-run-search-design.md`. Its authority is `~/scratch/spire-learn/decisions/2026-12-07-next-steps-fable.md`, including Addendum 1.

## Global Constraints

**Decision values (fixed).**

| Item | Value |
|---|---|
| Stage-A arms | A1 `floors` and A2 `floors+wins-v1` (+2 per elite won, +10 per act boss won). 4 rounds × 16,384 runs each, from `PSHA` (or `boss-init`, Task 1b). S1 combat in rollouts |
| Stage B | Only if both A arms fail. `onemove-10x-v2` at elites and bosses in rollouts. 3 rounds × 8,192 runs. Its return is that of the A arm with the higher gate mean floors; a tie goes to `floors` |
| Stage-B abandon | Counted CPU-s per run above 90, or censored runs above 2% of a round |
| Gate RUN-SEARCH | `selection-256`, paired, one learner revision, both arms with elite/boss search. Mean floors +1.0 or more; exact sign test p < 0.025 (each A arm) or p < 0.05 (stage B and the continuation); Act 3 reached ≥ 13/256; Act 1 boss wins per fight entered ≥ 0.53 |
| After the gate | A stage-A pass continues for 4 rounds against its own round 12. A fail means stop, with no retuning. `final-512` is played once, report-only |
| Cap | 700 core-h measured (the user approved it) |
| Containers | At most two at once, each `--cpus 8 --memory 24g` (the limit is 12 CPUs and 24 GB). `--parallel 8` |
| GPU | None (spec §7, P12) |

**Pinned constants.**

| Name | Value |
|---|---|
| `PSHA` | `fa3ba7845d94b1e9e594e57dc64b10350090f677afde49e3044b57c5d74b4f39`: the imported policy, the KL anchor and the gate baseline |
| `S1CK` | `PINNED_IMPORTS["s1"]["target_checkpoint_sha256"]` (`b67d1cd7…`). Task 9 checks it against the smoke chunk's `provenance.checkpoint.sha256` |
| `SCFG` | `afd465f4c5b70b0e40eb0d334b5f12d0a320ff5eed46d07315303843058f6039` (`onemove-10x-v2` in `configs/neural/search-teacher-gym-1.2.4/teachers-probe.json`) |
| Seeds | Rollouts `S2_TRAIN_SEED = 2026120201`; selection `R3_SEED = 2026120101`; final `S2_FINAL_SEED = 2026120301` |
| Ordinal (and policy) rounds | A: 9–12 (round 9 rollouts shared by A1 and A2). Continuation: 13–16. B: 9–11. Smokes: 62 (A) and 61 (B) |
| Chunks | Rollouts: 256 runs per chunk (A: chunks 0–63; B: 0–31), plus one replacement chunk 64 per round (Ruling T precedent). Selection: 32 × 8. Final: 64 × 8 |
| PG settings | The stage-2 values, unchanged (`run-policy-ironclad-s2-pg.toml`): lr 1e-4, weight decay 1e-4, epochs 3, minibatch 2,048, clip 0.2, value 0.5, entropy 0, KL 0.05, gradient clip 1.0, `seed_base` 20261202, threads 8, CPU, `max_censored_share` 0.02 |
| `REWARD_VARIANTS` | `{"floors": (0.0, 0.0), "floors+wins-v1": (2.0, 10.0)}` (elite, boss) |
| `NATIVE_MAX_DEPTH` | 32 |
| Stage-A smoke STOP | `c_A` > 4.4 counted CPU-s per run |
| Reservations | Spec §8 table. The stage-B round reservation is `ceil(8192 × c_B × 1.1 / 3600)` core-h |

**Roots and commands** (as in the re-pin plan).
- `G=/home/klottick/repos/spire-learn-gated`, a detached, clean `G_RUN`. `A=$G/artifacts/development/neural-combat`.
- `FR=$A/full-run/gym-1.2.9/run-search` holds gameplay. `POL=$A/run-decisions/gym-1.2.9/run-search` holds policies.
- `RC() { python3.12 "$G/scripts/neural/runtime_container.py" --profile "$G/configs/neural/gym-1.2.9/runtime.json" --root "$G" --authority "$AUTHORITY" "$@"; }`. `AUTHORITY` cites the user's 700 core-h approval and this plan.
- `S1=$A/epoch-import/gym-1.2.9/s1`. `P=$A/epoch-import/gym-1.2.9/stage2-policy`. `P0` is `$P`, or `$POL/boss-init/policy` if Task 1b ran; `P0SHA` is its summary SHA.
- Explicit chunk lists use `join() { local IFS=,; echo "$*"; }` with brace expansion, never a glob.
- Logs, lane scripts and the ledger go in `~/scratch/spire-learn/run-search/`. Launch with `setsid nohup`. Nothing is committed in `$G` during a run.

**Revision sequence.** Each code task goes: PR → review → merge. Gameplay runs only at `G_RUN`, the merge of Task 8 (or of Task 1b, if it comes later). A code change after `G_RUN` makes every arm that is later compared be replayed at the new revision (Ruling V). Rollouts already consumed by an accepted update stay valid. One round's rollouts are all played at one revision.

**Delivery.**
- **Implementers.** Opus subagents. Sol 6.2 low is allowed for Tasks 7–8.
- **Review.**
  - Tasks 1–6 change training, evaluation or identity code. Each gets two reviewers: Sol 6.2 high and Neon low, or Sol alone while Neon is out of quota.
  - Tasks 7–8 and the docs PRs get one reviewer (Sol).
  - The final whole-branch review is on Opus.
- **Merges.** Merge under the user's standing PR authorization; confirm it covers this plan before Task 1. Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Runs.** Gameplay and training runs (Tasks 1 Step 6, and 9–14) need the user's go-ahead on this plan.

**Tests.**
- Host: `PYTHONPATH=src:. python3.12 -B -m unittest <modules> -v`.
- Before Task 1, record the failing-ID baseline of `unittest discover -s tests/unit` on `main` to `~/scratch/spire-learn/run-search/host-baseline.txt`. Later full runs may add no failing ID.
- Container tests run through `gated_tests_entry.py` selectors. A skip fails.

**Data.** Rollouts, policies and gate outputs stay under `artifacts/`. Docs carry aggregates only. Disclose RNG-001 and TIME-001.

## Review Focus

1. **A fault-censored run's rows reaching an update, or shifting another run's rows.** Expected: they are excluded, counted by reason and under the 2% cap, and the update is bit-identical to one over the chunk without that run. The tests are Task 3 `test_fault_censored_run_is_truncated` and `test_truncated_update_equals_update_without_run`.
2. **A native policy loading without a verified chain to the pinned import:** an edited parent, a dirty learner, a moved directory, a partial directory. Expected: an `EpochMismatchError` or `EpochImportError`. The tests are in Task 4.
3. **A2's bonus off by one fight:** a win credited to the decision before it, or an escape or censored fight credited. Expected: the counters at a decision include exactly the elite and boss victories settled before it. The tests are Task 5 `test_counters_follow_settled_wins` and `test_wins_v1_return`.
4. **An update reading the wrong rollouts:** search chunks in a stage-A update, non-search chunks in stage B, or an A1 config on an A2 lineage. Expected: refused. The tests are Task 5 `test_search_binding` and `test_variant_lineage`.
5. **The gate measuring the wrong population, or a lane admitted over the cap.** Expected: the Act 1 boss rate comes from `fights.jsonl`, with escapes and censors counted as entered; arms that differ in search, revision or S1 are refused; the cap ledger refuses `committed + reservation > 700`. The tests are Task 6 `test_act1_boss_rate_counts_escape_and_censor_as_entered` and `test_run_search_refuses_mismatched_search`, and Task 7 `test_admit_refuses_over_cap`.

---

### Task 1: Act-boss row check (`spire_learn-xxc.4`)

**Files:**
- Create: `scripts/neural/boss_rows_check.py`
- Test: `tests/unit/test_boss_rows_check.py`

**Interfaces:**
- Produces:
  - `count_expert_rows(path: Path, expected_sha256: str) -> dict[str, int]`: train-split rows with `state.act == 2`, by `state.boss`. A file SHA mismatch raises `ValueError`.
  - `live_boss_ids(chunk_dirs: Sequence[Path], vocab: FeatureVocab) -> dict[str, dict[int, int]]`: for Act 2 `policy_decisions.jsonl` rows, `record.boss` → the encoded `vocab.boss_id` → count.
  - `boss_rows_verdict(vocab, expert_counts, live_ids, distances, bosses=("champ", "collector"), min_rows=100) -> dict`: `{"verdict": "TRAINED" | "UNTRAINED", "bosses": {boss: {"rows", "live_ids", "l2_unknown", "l2_boss_unknown", "pass", "reasons"}}}`. `distances[boss]` is `(l2 to the UNKNOWN_ID row, l2 to the boss_unknown row)`; the threshold is 1e-6.
  - CLI (container, torch): `boss_rows_check.py --policy DIR --policy-sha SHA --round0-summary FILE --expert FILE --rollouts DIR... --out FILE`. It loads the policy with `load_run_policy(expected_epoch="gym-1.2.9")` after checking the summary SHA. The expected expert SHA is read from `--round0-summary` `hashes.expert_dataset_sha256`. Exit codes: 0 TRAINED, 5 UNTRAINED, 2 input error.

- [ ] **Step 1: Write the failing tests.**
  - `test_verdict_trained`: rows 2266 and 2499, the live ids equal each boss's own id, distances (0.5, 0.4) → `TRAINED`.
  - `test_untrained_on_unknown_live_id`: champ live ids `{0: 3}` → `UNTRAINED`, with the reason `live_id`.
  - `test_untrained_below_min_rows`: collector 99 rows → `UNTRAINED`.
  - `test_untrained_on_identical_row`: champ `l2_unknown` 0.0 → `UNTRAINED`.
  - `test_expert_sha_mismatch_refused`.
  - `test_only_act2_train_rows_counted`: selection rows, final rows and Act 1 rows are ignored.
- [ ] **Step 2:** Run `PYTHONPATH=src:. python3.12 -B -m unittest tests.unit.test_boss_rows_check -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the three functions (stdlib) and the CLI. Only the CLI imports torch, to read `model.bosses.weight`.
- [ ] **Step 4:** Rerun Step 2. Expected: PASS. Then run full host discovery against the baseline.
- [ ] **Step 5:** Commit `feat: act-boss embedding row check for Champ and Collector`.
- [ ] **Step 6 (controller, at this merge):** Run the check on the gated root at this merge, with `$RC --entry boss_rows_check.py --output $A/run-search/boss-rows --cpus 2 --memory 8g --timeout 3600 -- --policy $P --policy-sha $PSHA --round0-summary $A/run-decisions/s2-round0/train/summary.json --expert $A/run-decisions/expert-v2/ironclad.jsonl --rollouts $(echo $A/full-run/gym-1.2.9/stage2-r40/chunk-{0..15}/run) --out $A/run-search/boss-rows/check.json`.
  - Record the verdict in the ledger. The expected result is TRAINED (spec §2: 2,266 and 2,499 rows).
  - TRAINED: Task 1b is skipped.
  - UNTRAINED: Task 1b runs after Task 4.

### Task 1b (conditional, only on UNTRAINED): boss-row initialisation

**Files:**
- Create: `scripts/neural/boss_row_init_entry.py`
- Modify: `src/spire_learn/neural/run_policy_repair.py` (add `init_boss_rows`)
- Test: `tests/neural/test_run_policy_repair.py` (gated `--run-policy-repair`)

**Interfaces:**
- Consumes: Task 4 `native_block` and `publish_directory`.
- Produces: `init_boss_rows(parent_dir: Path, parent_sha256: str, bosses: Sequence[str], *, source: str = "bronze_automaton", expected_epoch: str) -> tuple[model, FeatureVocab]`. The entry writes `$POL/boss-init/policy` with native writer `boss_row_init`, `provenance.round = 8`, and `parents = {parent_summary_sha256: PSHA, reference_summary_sha256: PSHA}`.

- [ ] **Step 1: Failing tests.**
  - `test_init_copies_source_row`: each named row equals the Automaton row.
  - `test_init_scores_identical_elsewhere`: on 50 random records whose boss is not an initialised boss, the logits are bit-identical to the parent's.
  - `test_init_refuses_unknown_boss_name`.
- [ ] **Step 2:** Run via `gated_tests_entry.py --run-policy-repair`. Expected: FAIL.
- [ ] **Step 3:** Implement. Copy the vocab unchanged and the state dict unchanged, except the named `bosses.weight` rows.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit `feat: initialise untrained act-boss rows from the Automaton row`. The controller writes `boss-init` at the merge and records `P0SHA`.

### Task 2: Per-trainer holds, repair completeness, clone epoch binding (`spire_learn-1wl`)

**Files:**
- Modify:
  - `src/spire_learn/neural/run_policy.py`;
  - `src/spire_learn/neural/run_policy_pg.py`;
  - `src/spire_learn/neural/run_policy_repair.py`;
  - `scripts/neural/run_policy_pg_entry.py`, `run_policy_repair_entry.py`, `run_policy_clone_entry.py` and `run_policy_train_entry.py`.
- Test: `tests/unit/test_training_holds.py`

**Interfaces:**
- Produces:
  - `TRAINING_HOLDS: Mapping[str, frozenset[str]]`, with the keys `"pg"`, `"emerald_repair"`, `"round0_clone"` and `"v3_imitation"`, each `frozenset({"gym-1.2.9"})`.
  - `TRAINING_HOLD_EPOCHS` becomes their union. `run_policy_pg_entry.PG_HOLD_EPOCHS` is `TRAINING_HOLDS["pg"]`.
  - `check_training_hold(epoch: str, *, trainer: str) -> None`. An unknown trainer raises `ValueError`.
  - The first statement of each of these is the hold check:
    - `load_rollout_rows` and `pg_update` (`pg`);
    - `load_emerald_rows` and `repair_emerald` (`emerald_repair`);
    - `build_clone_rows` and `train_round0` (`round0_clone`);
    - `train_run_policy` (`v3_imitation`).
  - `pg_update` reads the epoch from `RolloutRows.rules_epoch`, a new field set by the loader from `expected_epoch`.
  - `CloneRows.rules_epoch: str`, set by `build_clone_rows`. `train_round0` raises `RunPolicyError` when it differs from `expected_epoch`, before writing.
  - `load_emerald_rows` raises `RunPolicyError` when a chunk's `aggregates.runs` differs from its `runs.jsonl` row count, or when a decision row's `run` has no run row.

- [ ] **Step 1: Failing tests.**
  - `test_public_trainers_hold_before_reading`: for each of the 7 functions above, called in `gym-1.2.9` with a nonexistent path → `TrainingHoldError`, never `FileNotFoundError` or `RunPolicyError`.
  - `test_unknown_trainer_refused`.
  - `test_hold_aliases`.
  - `test_emerald_rows_refuse_missing_run_row`.
  - `test_emerald_rows_refuse_run_count_mismatch`.
  - `test_round0_refuses_clone_rows_from_another_epoch`.
  - Existing tests that lift the hold by patching `TRAINING_HOLD_EPOCHS` are moved to patch `TRAINING_HOLDS`.
- [ ] **Step 2:** Run `tests.unit.test_training_holds tests.unit.test_run_policy_repair tests.unit.test_run_policy_clone tests.unit.test_run_policy_pg_rows tests.unit.test_run_policy_pg_entry`. Expected: the new tests FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then full host discovery. Expected: PASS, with no new failing IDs.
- [ ] **Step 5:** Commit `fix: hold run-policy trainers at their public functions; complete repair rows; bind clone epoch`.

### Task 3: Ruling 2 truncation in the PG loader (`spire_learn-5hx`)

**Files:**
- Modify: `src/spire_learn/neural/run_policy_pg.py`, `scripts/neural/run_policy_pg_entry.py`
- Test: `tests/unit/test_run_policy_pg_rows.py`, `tests/neural/test_run_policy_pg.py` (gated `--run-policy-pg`)

**Interfaces:**
- Consumes: Task 2 `RolloutRows.rules_epoch`.
- Produces:
  - In `load_rollout_rows`, a run with `censored: true` and `censor_reason` in `FAULT_CENSOR_REASONS` is no longer refused. It is treated exactly like a cap censor: every one of its decision rows is excluded (counted in `censored_rows`), and the run counts in `censored_runs` and against `MAX_CENSORED_SHARE`.
  - Its `censor_detail` must pass `censor.detail_key`; otherwise `RunPolicyError`.
  - `RolloutRows.censored_by_reason: Mapping[str, int]`, which the PG output provenance records.
  - Rows of other runs, and the dataset digest over kept lines, are unchanged.

- [ ] **Step 1: Failing tests.**
  - `test_fault_censored_run_is_truncated`: 100 runs, one `capacity`-censored run with a valid detail. Its rows are absent; `censored_runs == 1`; `censored_by_reason == {"capacity": 1}`; `dataset_sha256` equals that of the same chunk with that run's decision lines removed.
  - `test_fault_and_cap_censors_share_the_cap`: `capacity` + `issued_combat_cards` + `turn_cap` in 100 runs → refused (3% > 2%). Any 2 of them in 100 → accepted.
  - `test_fault_censor_without_detail_refused`.
  - `test_truncated_update_equals_update_without_run` (container): `pg_update` on a toy rollout with a fault-censored run gives final weights bit-identical to the update over the same rollout with that run removed, at the same seed.
- [ ] **Step 2:** Run the host module, then `gated_tests_entry.py --run-policy-pg` (container). Expected: FAIL.
- [ ] **Step 3:** Implement. Remove the fault-censor `raise`, and route those runs through the existing `censored` set.
- [ ] **Step 4:** Rerun both. Expected: PASS.
- [ ] **Step 5:** Commit `feat: Ruling 2 truncation for fault-censored PG rollouts`.

### Task 4: Native gym-1.2.9 run-policy acceptance and the pinned PG reference (`spire_learn-mcl`)

**Files:**
- Modify:
  - `src/spire_learn/neural/epoch_import.py`;
  - `src/spire_learn/neural/run_policy.py` (`save_run_policy_v4`);
  - `scripts/neural/run_policy_pg_entry.py`.
- Test: `tests/unit/test_epoch_import.py`, `tests/unit/test_run_policy_pg_entry.py`, `tests/unit/test_training_holds.py`

**Interfaces:**
- Produces:
  - **Constants in `epoch_import`.** `NATIVE_SCHEMA = "spire-learn-native-v1"`; `NATIVE_WRITERS = ("run_policy_pg_entry", "boss_row_init")`; `NATIVE_MAX_DEPTH = 32`.
  - **`native_block(parent_dir: Path, *, writer: str, learner: Mapping, expected_epoch: str, root: Path = _ROOT) -> dict`.** It returns `{"schema", "rules_epoch", "writer", "learner": {"revision", "dirty"}, "parent": {"path", "summary_sha256"}, "lineage_root": "stage2-policy", "depth"}`. It raises `EpochImportError` when:
    - the parent is not loadable;
    - the learner is dirty or its revision is not 40-hex;
    - the writer is unknown;
    - the path is outside `root`.
  - **`publish_directory(dest: Path, build: Callable[[Path], None]) -> None`.** It builds in `<dest>.partial-<pid>`, fsyncs files and directories, makes a no-replace rename and fsyncs the parent. On failure before the rename it removes the partial. `_build` reuses it and keeps its receipt return.
  - **`require_loadable("run-policy", path, expected_epoch=E, purpose=…)`** in a receipt-only `E` accepts a pinned import, or a native policy that passes every native-block check in spec §1:
    - a clean learner and a known writer;
    - the parent path is repository-relative and resolvable;
    - the parent summary SHA matches;
    - the parent is loadable (recursive) and `depth` equals the parent's depth + 1, at most `NATIVE_MAX_DEPTH`;
    - the chain ends at `PINNED_IMPORTS[lineage_root]`;
    - `rules_epoch == E`, and there is no `epoch_import` key;
    - the purpose is not `resume`.

    Combat checkpoints are unchanged (receipt-only).
  - **`save_run_policy_v4(..., native: Mapping | None = None)`.** It raises `RunPolicyError` when `rules_epoch in RECEIPT_ONLY_EPOCHS` and `native is None`. With `native`, it writes the summary key `native` and publishes through `publish_directory`.
  - **`run_policy_pg_entry.PG_REFERENCES: Mapping[str, str] = {"gym-1.2.9": PINNED_IMPORTS["stage2-policy"]["target_summary_sha256"]}`.**
  - **`check_lineage(*, epoch, round, parent_summary, parent_sha, parent_round, ref_sha, ref_round) -> None`** raises `ValueError`. For an epoch in `PG_REFERENCES`:
    - `ref_sha` must be the pinned SHA;
    - the parent is either the reference, or records `parents.reference_summary_sha256 == ref_sha`;
    - `parent_round < round`.

    Otherwise the existing round-0 rule applies, unchanged.
  - The PG output passes `native=native_block(args.parent, writer="run_policy_pg_entry", learner=_learner_state(), expected_epoch=epoch)`.

- [ ] **Step 1: Failing tests.**
  - `test_native_policy_loads_with_chain_to_import`, at depth 1 and depth 3.
  - `test_native_refuses_dirty_learner`.
  - `test_native_refuses_unknown_writer`.
  - `test_native_refuses_parent_sha_mismatch` (the parent is edited after the child was written).
  - `test_native_refuses_bad_parent_path` (absolute, `..`, or missing).
  - `test_native_refuses_chain_to_historical_policy`.
  - `test_native_refuses_depth_mismatch_and_over_depth`.
  - `test_native_refuses_epoch_import_key`.
  - `test_native_refuses_resume`.
  - `test_partial_directory_never_loadable`.
  - `test_publish_directory_removes_partial_on_failure`.
  - `test_save_refuses_receipt_only_epoch_without_native`.
  - `test_pg_lineage_gym_129`:
    - accepted: the reference `PSHA` at round 8, a parent equal to it at round 9, a native child of it at round 10;
    - refused: another reference SHA; a parent recording another reference; `parent_round >= round`.
  - `test_pg_lineage_gym_124_unchanged`.
  - `test_pg_output_records_rules_epoch_and_native`.
- [ ] **Step 2:** Run the three modules. Expected: FAIL.
- [ ] **Step 3:** Implement. Fixtures build fake pinned imports by patching `PINNED_IMPORTS`, as the existing epoch-import tests do.
- [ ] **Step 4:** Rerun, then full host discovery. Expected: PASS.
- [ ] **Step 5:** Commit `feat: native gym-1.2.9 run-policy acceptance and pinned PG reference`.

### Task 5: Win counters, the A2 reward variant and search binding

**Files:**
- Modify:
  - `scripts/neural/full_run_entry.py` (`play_run`);
  - `src/spire_learn/neural/run_policy_pg.py`;
  - `scripts/neural/run_policy_pg_entry.py`.
- Test: `tests/unit/test_full_run_returns.py`, `tests/unit/test_run_policy_pg_rows.py`, `tests/unit/test_run_policy_pg_entry.py`

**Interfaces:**
- Consumes: Task 3 loader, Task 4 lineage.
- Produces:
  - **Run rows.** `elites_won: int` and `bosses_won: int`. They count fight rows with `outcome == "victory"` and `kind` `elite` or `boss` respectively, incremented in `finish_fight`.
  - **Decision rows.** Every `policy_decisions.jsonl` row (its `metadata` dict) gains `elites_won_before: int` and `bosses_won_before: int`.
  - **`REWARD_VARIANTS`** (as pinned), and `PgConfig.reward: str = "floors"`. An unknown name raises `RunPolicyError`.
  - **`load_rollout_rows(..., reward: str = "floors", search_config_sha256: str | None = None)`.**
    - `return_to_go = (episode_return − return_before) + e·(elites_won − elites_won_before) + b·(bosses_won − bosses_won_before)`.
    - Under `floors` the counters are not read, so targets are byte-identical to today's. Under `floors+wins-v1` the counters are required, as non-negative ints with `before ≤ total`.
    - Search binding: with `None`, any chunk recording a `search_*` provenance key is refused. With a SHA, every chunk must record `search_player == "teacher:onemove-10x-v2"`, `search_kinds == ["elite", "boss"]` and `search_config_sha256 ==` that SHA.
  - **`RolloutRows.reward`** and **`RolloutRows.search_config_sha256`**.
  - **Entry flag** `--search-config-sha SHA`.
  - **Output provenance.** `reward = {"variant", "elite_win_bonus", "boss_win_bonus"}` and `rollout_search`.
  - **Variant lineage.** A parent whose `provenance.reward.variant` differs from the config's is refused. A parent with no recorded variant (the import, or `boss-init`) is accepted.

- [ ] **Step 1: Failing tests.**
  - `test_counters_follow_settled_wins`: a fake run going hallway win, decision, elite win, decision, elite escape, decision, boss win, decision → `(elites_won_before, bosses_won_before)` of `(0,0)`, `(1,0)`, `(1,0)`, `(1,1)`, and run totals `(1, 1)`.
  - `test_censored_fight_not_counted`.
  - `test_act3_second_boss_counts`: two consecutive boss fights won → `bosses_won == 2`.
  - `test_floors_return_unchanged`: the existing fixture under `floors` gives the same `return_to_go` values and `dataset_sha256` as the pre-change loader, with no counter fields present.
  - `test_wins_v1_return`: `episode_return` 20, `return_before` [0, 10], `elites_won` 2 with before [0, 1], `bosses_won` 1 with before [0, 1] → targets [34, 12].
  - `test_wins_v1_refuses_missing_or_inconsistent_counters`.
  - `test_search_binding`, refusing each of: a search chunk with `None`; a no-search chunk with a pin; another config SHA; kinds `["boss"]`.
  - `test_variant_lineage`.
  - `test_pg_output_records_reward_and_search`.
- [ ] **Step 2:** Run the three modules. Expected: FAIL.
- [ ] **Step 3:** Implement. The counters come from the same `fights` list `finish_fight` appends to.
- [ ] **Step 4:** Rerun, then full host discovery. Expected: PASS.
- [ ] **Step 5:** Commit `feat: win counters, the floors+wins-v1 PG return and rollout search binding`.

### Task 6: Gate RUN-SEARCH

**Files:**
- Modify: `scripts/neural/run_gates.py`
- Test: `tests/unit/test_run_gates.py`

**Interfaces:**
- Produces:
  - **Constants.** `RUN_SEARCH = "RUN-SEARCH"` is added to `PAIR_GATES`. `RUN_SEARCH_PINS = ("checkpoint", "a_policy_sha", "b_policy_sha", "search_config_sha", "alpha")` goes in `GATE_PINS`. `"alpha"` joins `PIN_NAMES`, with values restricted to `RUN_SEARCH_ALPHAS = ("0.025", "0.05")`.
  - **Thresholds.** `RUN_SEARCH_MIN_MEAN = 1.0`, `RUN_SEARCH_MIN_ACT3 = 13`, `RUN_SEARCH_MIN_ACT1_BOSS = 0.53`.
  - **`act1_boss_rate(chunk_dirs: Sequence[str]) -> tuple[int, int]`.** It returns (won, entered) over `fights.jsonl` rows with `act == 1` and `kind == "boss"`. Won means `outcome == "victory"`; every other outcome counts as entered. A fight row whose `run_id` is not in that chunk's `runs.jsonl` raises `GateInputError`.
  - **`_evaluate_run_search(candidate, baseline, pins) -> dict`.**
    - It uses `_check_stage3_pair(..., RUN_SEARCH, pins)`, under which only `stage2.policy_summary_sha256` and `policy_round` may differ.
    - Both arms must pass the BOSS-SEARCH `_check_search` conditions (the pinned SHA, kinds `["elite", "boss"]`, `search_fights` on every run row), and their search provenance must be equal.
    - **Verdict.** PASS iff `mean_floor_diff >= 1.0`, `higher > lower`, `p < alpha`, `act3_reached(a) >= 13` and `won/entered(a) >= 0.53`. Otherwise FAIL. The censor stop (margin ≥ 3) gives STOP.
    - **Output.** `criteria` (each with value, threshold and pass), per-arm `mean_floors`, `act3_reached`, `act1_boss` (won, entered, rate) and `act2_boss_by_encounter`, the settled sensitivity and the provenance.
  - **`RUN_SEARCH_FINAL = "RUN-SEARCH-FINAL"`.** It has the same checks and output as RUN-SEARCH, but on `final-512`, with `S2_FINAL_SEED`, 512 runs (`FINAL_PANEL_RUNS`) and no `alpha` pin. It is report-only, like S3-FINAL: PASS unless the censor stop applies. Its criteria are reported, not applied.
  - Every other gate's behaviour is unchanged.

- [ ] **Step 1: Failing tests** (fixture arms of 256 runs, with `fights.jsonl`).
  - `test_run_search_pass`: mean +1.2, higher 60 / lower 20, Act 3 13, Act 1 boss 53/100 → PASS at alpha 0.025.
  - `test_run_search_each_criterion_fails`: in turn, mean 0.99, Act 3 12, Act 1 boss 52/100, and higher 40 / lower 22 (p = 0.030) at alpha 0.025 → FAIL. The last one PASSes at alpha 0.05.
  - `test_run_search_refuses_mismatched_search`: config SHAs differ; one arm without search; kinds differ.
  - `test_run_search_refuses_other_difference`: the checkpoint or the learner revision differs.
  - `test_run_search_alpha_restricted`: `0.01` is refused.
  - `test_act1_boss_rate_counts_escape_and_censor_as_entered`.
  - `test_act1_boss_rate_refuses_unjoined_fight_row`.
  - `test_run_search_censor_stop`.
  - `test_run_search_final_report_only`: two 512-run `final-512` arms at `S2_FINAL_SEED` → `report_only: true`; the verdict is PASS unless the censor stop applies. A `selection-256` arm is refused.
- [ ] **Step 2:** Run `tests.unit.test_run_gates`. Expected: FAIL.
- [ ] **Step 3:** Implement. Reuse `compare`, `_check_stage3_pair`, `_check_search` (generalised to both arms) and `censored_count`.
- [ ] **Step 4:** Rerun, then full host discovery. Expected: PASS, with all existing gate tests unchanged.
- [ ] **Step 5:** Commit `feat: RUN-SEARCH pair gate`.

### Task 7: CPU budget tool

**Files:**
- Create: `scripts/neural/cpu_budget.py`
- Test: `tests/unit/test_cpu_budget.py`

**Interfaces:**
- Produces (stdlib):
  - **`charge(cpus: float, started: float, ended: float | None, last: tuple[float, float] | None, now: float) -> float`**: the T6-C1 rule, copied from `~/scratch/spire-learn/repin-129/scripts/cpu_poll.py`.
  - **`committed(ledger: Mapping) -> float`** (CPU-s): `Σ counted` over lanes with status `finished` or `stopped`, plus `Σ max(counted, reservation)` over `live` lanes.
  - **`admit(ledger_path: Path, lane: str, reservation_core_h: float, cap_core_h: float = 700.0) -> bool`.** It records the lane as `live` only if `committed + reservation ≤ cap`. A duplicate lane name raises `ValueError`.
  - **`finish(ledger_path, lane, counted_cpu_s, *, stopped: bool) -> None`.**
  - **`poll(lane, lane_dir, ledger_path, *, inspect, read_usage, kill, clock, sleep, interval=5) -> float`**, with the I/O injected:
    - it polls the containers named in `lane_dir/chunk-*/manifest.json`;
    - it writes `lane_dir/spend.json` and updates the lane's counted spend in the ledger;
    - at the reservation it kills the live containers and writes `STOPPED`;
    - it returns once `lane.done` exists and nothing is running, after calling `finish`.
  - The ledger is JSON, rewritten under `fcntl.flock` through a temporary file and `os.replace`.
  - **CLI.** `cpu_budget.py admit|poll|status --ledger FILE ...`. `admit` exits 0 when admitted and 3 when refused.

- [ ] **Step 1: Failing tests.**
  - `test_charge_finished_polled`: (8, 0, 100, (98, 400), 200) → 416.
  - `test_charge_unpolled`: finished (8, 10, 40, None) → 240; running (4, 0, None, None, 30) → 120.
  - `test_charge_running_polled`: → 340.
  - `test_admit_refuses_over_cap`: the cap is 700; a finished lane counted 600 core-h, then a reservation of 101 → refused, and one of 100 → admitted.
  - `test_finished_lane_releases_unused_reservation`.
  - `test_poll_kills_at_reservation_and_marks_stopped`.
  - `test_poll_charges_killed_unpolled_container_elapsed_times_cpus`.
- [ ] **Step 2:** Run `tests.unit.test_cpu_budget`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit `feat: CPU budget poller with a global cap ledger`.

### Task 8: Lift the PG hold and pin the arm configs

**Files:**
- Modify: `src/spire_learn/neural/run_policy.py` (`TRAINING_HOLDS["pg"] = frozenset()`), `docs/neural-gym-1.2.9-rebaseline.md` ("Training holds" caveat: add a pointer to this plan), `docs/gym-repin.md` (the inventory row for run policies)
- Create: `configs/neural/run-decisions/run-search-a1.toml`, `run-search-a2.toml`, `run-search-b-floors.toml`, `run-search-b-wins.toml` and `run-search-smoke.toml`
- Test: `tests/unit/test_training_holds.py`, `tests/unit/test_run_policy_pg_entry.py`

**Interfaces:**
- Consumes: Tasks 2–5 merged.
- Produces: the configs, each the pinned PG settings plus:

| File | `reward` | `rollout_runs` |
|---|---|---:|
| a1 | `floors` | 16384 |
| a2 | `floors+wins-v1` | 16384 |
| b-floors | `floors` | 8192 |
| b-wins | `floors+wins-v1` | 8192 |
| smoke | `floors+wins-v1` | 0 |

- [ ] **Step 1: Failing tests.**
  - `test_only_pg_is_lifted`: `TRAINING_HOLDS["pg"]` is empty and the other three equal `{"gym-1.2.9"}`; `check_training_hold("gym-1.2.9", trainer="pg")` passes; the other three trainers still raise.
  - `test_run_search_configs`: each file loads through `load_pg_config`. Every key except `reward` and `rollout_runs` equals `run-policy-ironclad-s2-pg.toml`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. This is a one-line hold change plus the five TOML files and the doc pointers.
- [ ] **Step 4:** Rerun, then full host discovery. Expected: PASS.
- [ ] **Step 5:** Commit `feat: lift the PG hold in gym-1.2.9 for RUN-SEARCH; pin arm configs`.
- [ ] **Step 6 (beads):** Close `spire_learn-1wl`, `5hx` and `mcl` with the Task 2–4 and 8 PRs. Close `xxc.3`. File a P3 `tech-debt` bead, "native gym-1.2.9 combat-checkpoint acceptance".

### Task 9 (controller): `G_RUN`, baseline arms and the stage-A smoke (`xxc.5`)

- [ ] **Step 1: Set the gated revision.**
  - `git -C $G checkout --detach <Task 8 merge>` (or the Task 1b merge, if it is later). This is `G_RUN`.
  - Copy and adapt `run_lane.sh` and `rc6.sh` from `~/scratch/spire-learn/repin-129/scripts/` into `~/scratch/spire-learn/run-search/scripts/`, so that each lane runs `cpu_budget.py admit` and then `cpu_budget.py poll` from `$G`. The ledger is `~/scratch/spire-learn/run-search/budget.json`, `cap_core_h` 700.
  - Admit this task's lanes: `checks` 2, `smoke-a` 2, `r0-sel` 1, `base-search` 7.
- [ ] **Step 2: Gated selectors at `G_RUN`** (lane `checks`): `--run-policy-pg`, `--run-policy-v4`, `--repin-129-gym` and `--repin-129-censor`. Any failure is a STOP.
- [ ] **Step 3: Baseline arms at `G_RUN`.** Each is 32 chunks; chunk `i` is `$RC --entry full_run_entry.py --output $FR/sel/<arm>/chunk-$i --cpus 8 --memory 24g --timeout 21600 -- --panel selection-256 --runs $((8*i)):8 --seed 2026120101 --combat-player student:$S1 --noncombat-player stage2:$P,sha=$PSHA --output $FR/sel/<arm>/chunk-$i/run --parallel 8 [flags]`.
  - `r0-sel`: no flags.
  - `base-search`: `--search-player teacher:onemove-10x-v2 --teachers $G/configs/neural/search-teacher-gym-1.2.4/teachers-probe.json --search-kinds elite,boss`. Project after chunk 0: stop above 7 core-h.
  - **Determinism (P11).** Compare `floors_reached` by index:
    - `r0-sel` against `$A/full-run/gym-1.2.9/s1/chunk-{0..31}/run`: any mismatch is a STOP.
    - `base-search` against `.../s1-search/chunk-{0..31}/run`: report the mismatches only.
- [ ] **Step 4: Smoke A** (lane `smoke-a`). One chunk: `--panel stage2-train --round 62 --runs 0:256 --seed 2026120201 --combat-player student:$S1 --noncombat-player stage2:$P0,sha=$P0SHA,sample=on --output $FR/smoke-a/chunk-0/run --parallel 8`. Then check:
  - `c_A` = counted CPU-s ÷ 256. STOP if `c_A` > 4.4.
  - `provenance.checkpoint.sha256 == S1CK`. STOP otherwise.
  - Field check: a scratch script `check_counters.py` confirms that every run's `elites_won` and `bosses_won` equal its `fights.jsonl` victory counts by kind, and that each decision row's `*_before` values are non-decreasing and never above the totals.
  - The smoke PG update: `$RC --entry run_policy_pg_entry.py --output $POL/smoke-a --cpus 8 --memory 24g --timeout 7200 -- --parent $P0 --reference $P --rollouts $FR/smoke-a/chunk-0/run --config $G/configs/neural/run-decisions/run-search-smoke.toml --round 62 --combat-checkpoint $S1CK --output $POL/smoke-a/policy`. Record the PgReport and `censored_by_reason`.
  - Native load in the runtime: `--panel selection-256 --smoke --runs 0:8 --seed 2026120101 --noncombat-player stage2:$POL/smoke-a/policy,sha=<its sha>` must exit 0.
- [ ] **Step 5:** Ledger lines: `c_A`, the counted spend per lane, the determinism result, and the smoke PgReport. Close `xxc.5`.

### Task 10 (controller): stage-A rounds (`xxc.6`)

**Arms.** A1 uses config `run-search-a1.toml`; A2 uses `run-search-a2.toml`. Each starts from `PREV = P0`, `PREV_SHA = P0SHA`.

- [ ] **Step 1: Round 9 rollouts, shared.** Two lanes, `rollout-r9-even` and `rollout-r9-odd`, reservation 10 each. They play chunks `i` 0–63, split by even and odd `i`, with `--cpus 8` each. Each chunk is `$RC --entry full_run_entry.py --output $FR/rollouts/r9/chunk-$i --cpus 8 --memory 24g --timeout 21600 -- --panel stage2-train --round 9 --runs $((256*i)):256 --seed 2026120201 --combat-player student:$S1 --noncombat-player stage2:$P0,sha=$P0SHA,sample=on --output $FR/rollouts/r9/chunk-$i/run --parallel 8`.
- [ ] **Step 2: The round loop.** For each arm, and k = 9, 10, 11, 12. The two arms run as parallel lanes from k = 10.
  1. **Rollouts.** k > 9 only: lane `<arm>-rollout-r$k`, reservation 20, 64 chunks as in Step 1, from `PREV`, to `$FR/rollouts/<arm>-r$k/chunk-$i/run`. Project after chunk 0, and stop above 20 core-h.
  2. **Update.** Lane `<arm>-update-r$k`, reservation 1: `$RC --entry run_policy_pg_entry.py --output $POL/<arm>-r$k --cpus 8 --memory 24g --timeout 14400 -- --parent $PREV --reference $P --rollouts <the 64 run dirs> --config <arm config> --round $k --combat-checkpoint $S1CK --output $POL/<arm>-r$k/policy`. Exit 1 is a STOP; a refusal from the 2% cap is also a STOP.
  3. **Selection.** Lane `<arm>-sel-r$k`, reservation 1: 32 chunks as Task 9 Step 3 with no flags, with policy `$POL/<arm>-r$k/policy`, to `$FR/sel/<arm>-r$k`.
  4. **Round acceptance.** `PYTHONPATH=$G:$G/src python3.12 $G/scripts/neural/run_gates.py stage2-round --candidate <sel dirs> --previous <PREV sel dirs> --previous-sha $PREV_SHA --round0 $(echo $FR/sel/r0-sel/chunk-{0..31}/run) --round0-sha $PSHA --out $FR/gates/<arm>-r$k-round.json`. For k = 9, `PREV`'s selection arm is `r0-sel`, unless `P0` is `boss-init`, which then needs its own selection arm, played once.
     - Exit 0: accept, and set `PREV` to the new policy.
     - Exit 5: reject (the next round trains from `PREV`); after 2 consecutive rejections, stop the arm (P6).
     - Exit 6 or 2: STOP.
  5. **Ledger line:** the PgReport (final KL, clip fraction, explained variance); censored runs by reason; rollout mean floors, Act 1 and Act 2 boss clears and Act 3 reached; selection mean floors; the verdict; counted CPU.
  - A chunk that faults with a non-censor fault is replaced once, by chunk 64 of that round. A second fault in the round is a STOP.
- [ ] **Step 3:** Record each arm's gate candidate: its last accepted policy and SHA.

### Task 11 (controller): Gate RUN-SEARCH for A1 and A2

- [ ] **Step 1:** For each arm with a candidate, admit lane `<arm>-gate` (reservation 7). Play 32 chunks as `base-search` (Task 9 Step 3), with `stage2:<candidate>,sha=<sha>`, to `$FR/gate/<arm>`.
- [ ] **Step 2:** For each arm, run `run_gates.py pair --gate RUN-SEARCH --a <gate dirs> --b <base-search dirs> --checkpoint $S1CK --a-policy-sha <sha> --b-policy-sha $PSHA --search-config-sha $SCFG --alpha 0.025 --out $FR/gates/run-search-<arm>.json`. An arm with no accepted round is FAIL without play. Exit 6 or 2 is a STOP.
- [ ] **Step 3: Branch.**
  - One PASS: go to Task 12 with that arm.
  - Two PASSes: go to Task 12 with the higher candidate mean floors in its gate JSON; a tie goes to A1.
  - No PASS: go to Task 13. B's config is `b-floors` if A1's gate-arm mean floors are ≥ A2's, else `b-wins`. An arm with no gate arm (no accepted round) loses this comparison; if neither has one, use `b-floors`.

### Task 12 (controller, conditional): continuation of the passing arm

- [ ] **Step 1:** Run Task 10 Step 2 for k = 13…16 for the passing arm, from its accepted round-12 policy (or its last accepted). Use the same config and lane reservations.
- [ ] **Step 2:** Play the gate arm for the continuation's last accepted policy (Task 11 Step 1). Then run `pair --gate RUN-SEARCH --a <it> --b $FR/gate/<arm> chunks --b-policy-sha <round-12 sha> ... --alpha 0.05` (P8).
- [ ] **Step 3:** The adopted policy is the continuation's candidate if it passes; otherwise the arm's round-12 candidate. Go to Task 14.

### Task 13 (controller, conditional): stage B

- [ ] **Step 1: Smoke B.** Lane `smoke-b`, reservation 7. One chunk at `--round 61 --runs 0:256`, as Task 9 Step 4 plus the search flags, to `$FR/smoke-b`.
  - `c_B` = counted CPU-s ÷ 256. If `c_B` > 90: abandon, and go to Task 14.
  - **Cap projection.** Spend so far, plus `3 × 8192 × c_B + 256 × c_B + 6 × 3600 + 2 × 512 × c_B` (in CPU-s, converted to core-h), must be ≤ 700. Otherwise STOP and ask the user.
- [ ] **Step 2: Rounds k = 9, 10, 11.**
  - Rollouts: lane `b-rollout-r$k`, reservation `ceil(8192 × c_B × 1.1 / 3600)`, 32 chunks with the search flags, to `$FR/rollouts/b-r$k`.
  - After each chunk, check the two abandon rules. If cumulative counted CPU-s ÷ completed runs exceeds 90, or the round's censored runs reach 164, abandon and go to Task 14.
  - Update with `--config run-search-b-<variant>.toml --search-config-sha $SCFG`.
  - Selection and round acceptance as in Task 10 Step 2.
- [ ] **Step 3: The gate.** As Task 11, with `--alpha 0.05`. A PASS adopts B's candidate, with no continuation (P9). A FAIL ends M1 with no retuning.

### Task 14: `final-512`, the results doc and beads (`xxc.7`)

- [ ] **Step 1: `final-512`** (only if a gate passed; P10). Lanes `final-adopted` and `final-base`, reservation 12 each. 64 chunks × 8 per arm: `--panel final-512 --runs $((8*i)):8 --seed 2026120301` with the search flags, the adopted policy and `$P`, to `$FR/final/<arm>`. Played once. Then run `pair --gate RUN-SEARCH-FINAL --a <adopted dirs> --b <base dirs> --checkpoint $S1CK --a-policy-sha <sha> --b-policy-sha $PSHA --search-config-sha $SCFG --out $FR/gates/final.json`. It is report-only.
- [ ] **Step 2: `docs/neural-run-search.md`**, with aggregates only. It covers, in order:
  - the authority;
  - the prerequisites and their PRs;
  - the boss-row verdict;
  - the smoke and determinism results;
  - the per-arm round tables (Task 10 ledger lines);
  - each gate's criteria table;
  - stage B, or its absence;
  - `final-512`;
  - the budget: measured against reserved, per lane, and the total against 700;
  - the caveats:
    - RNG-001 and TIME-001;
    - simulator only;
    - `selection-256` reuse, with the count of gate evaluations and pair tests;
    - rule D UNCONFIRMED;
    - stale floor and win heads;
    - Champ and Collector rows PG-stale before round 9.

  Add a README results-table row, and update the README "Where it stands" row if a policy was adopted. One reviewer (Sol).
- [ ] **Step 3: Beads.** Close `xxc.6` (with the round tables) and `xxc.7` (with the doc). Close `xxc.2` with the merged spec and plan PR. Close `spire_learn-xxc`, citing the doc and the ledger `~/scratch/spire-learn/ledgers/2026-12-07-run-search/`; archive the scratch ledger there first. `dj9` stays open.

## Order

1. The host baseline.
2. Task 1, with its Step 6 run.
3. Tasks 2, 6 and 7 in parallel; they touch disjoint files.
4. Task 3, after Task 2.
5. Task 4.
6. Task 5, after Tasks 3 and 4.
7. Task 1b, if needed.
8. Task 8.
9. `G_RUN`.
10. Tasks 9 → 10 → 11 → (12 or 13) → 14.

There are 8 code PRs (9 with Task 1b), plus the docs PR in Task 14.
