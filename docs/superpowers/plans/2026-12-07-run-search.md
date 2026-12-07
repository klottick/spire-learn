# RUN-SEARCH M1 Implementation Plan (revision 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make run-policy PG trainable in rules epoch `gym-1.2.9`, then run Fable's M1 under a hard 700 core-h cap:
- stage A (arms A1 and A2);
- the continuation of a passing A arm, or stage B if both A arms fail;
- gate RUN-SEARCH;
- a report-only `final-512`.

**Architecture:**
- **Launch authority.** A supervisor and ledger decide every container launch, from Task 1 onward. Each job is bounded in advance by `cpus × (timeout + 120 s)`.
- **Trust in new policies.** Native gym-1.2.9 policies, and the rollout batches they train on, load only after a host-side controller step has admitted them to a hash-chained registry that the runtime can only read.
- **Round shape.** Each round: sampled `stage2-train` rollouts from the last accepted policy, then batch admission, then the existing stage-2 PPO-clip update with KL toward the import, then policy admission, then the existing `stage2-round` acceptance on `selection-256`.
- **One revision.** All gameplay runs at one gated revision, `G_RUN`.

**Tech Stack:**
- Python 3.12: stdlib on the host; torch and numpy only in the runtime container.
- Spire Gym v1.2.9 (`7130cd19`), epoch `gym-1.2.9`, profile `configs/neural/gym-1.2.9/runtime.json`.
- `scripts/neural/runtime_container.py`.
- CPU only.

**Spec:** `docs/superpowers/specs/2026-12-07-run-search-design.md`, revision 2. Its authority is `~/scratch/spire-learn/decisions/2026-12-07-next-steps-fable.md` with Addenda 1 and 2. The review it answers is `~/scratch/spire-learn/reviews/run-search-plan-codex.md`.

## Global Constraints

**Decision values.** These are fixed; see the spec's "Fixed requirements".

| Item | Value |
|---|---|
| Arms | A1 `floors`, A2 `floors+wins-v1`; 4 rounds × 16,384 runs each. Every round is played, and the candidate is the last accepted policy; "FAIL, no candidate" if none (#1a) |
| Stage B | Only after two A FAILs (#1d). 3 × 8,192 runs with search at elites and bosses, all or nothing under the funded-path check (#4a). No round rejection; round 3 is the candidate (#1b). Its return follows #1e |
| Gate | `selection-256`, floor-sign exact two-sided test with ties dropped (#2a). Mean floors +1.0 or more; p < 0.025 (A1, A2 and the continuation, #1c) or p < 0.05 (B); Act 3 ≥ 13/256; Act 1 boss ≥ 0.53. A censor margin of 3 or more is a STOP (#2b) |
| `final-512` | Once per policy, report-only, on every non-STOP ending (#4b). The candidate is reserved; the baseline is played only if the ledger admits it (#4c) |
| Censors | Counted once each, any reason, over the batch's scheduled runs. STOP at the 164th in a B round and at the 6th in a smoke (#5c); the 328th in an A round (P15) |
| Cap | 700 core-h, hard |
| Containers | At most 2 running at once, each `--cpus 8 --memory 24g --parallel 8` |
| GPU | None (#5b) |

**Pinned constants.**

| Name | Value |
|---|---|
| `PSHA` | `fa3ba7845d94b1e9e594e57dc64b10350090f677afde49e3044b57c5d74b4f39` |
| `S1CK` | `PINNED_IMPORTS["s1"]["target_checkpoint_sha256"]` (`b67d1cd7…`) |
| `SCFG` | `afd465f4c5b70b0e40eb0d334b5f12d0a320ff5eed46d07315303843058f6039` |
| `R0SHA` | `dbb87369bcf2c99e94a548f36989454330a5102c107cac69039bf3cf999c269e` (the round-0 summary that the boss check uses as its training-record anchor) |
| Seeds | Rollouts `2026120201`; selection `2026120101`; final `2026120301` |
| Rounds | A 9–12. Continuation 13–16. B 9–11. Smokes 62 (A) and 61 (B) |
| Chunks | Rollouts: 256 runs per chunk (A: 0–63; B: 0–31), plus one replacement chunk, 64. Selection: 32 × 8. Final: 64 × 8 |
| PG settings | `run-policy-ironclad-s2-pg.toml` values, unchanged |
| `REWARD_VARIANTS` | `{"floors": (0.0, 0.0), "floors+wins-v1": (2.0, 10.0)}` |
| Registry | `$A/native-registry/gym-1.2.9.jsonl`, with the lock `$A/native-registry/gym-1.2.9.lock` |
| Ledger | `~/scratch/spire-learn/run-search/budget.json`, with the lock `budget.lock` beside it |
| Job timeouts and lane reservations | Spec §8 tables |

**Roots.**
- `G=/home/klottick/repos/spire-learn-gated`, a detached clean `G_RUN`.
- `A=$G/artifacts/development/neural-combat`.
- `FR=$A/full-run/gym-1.2.9/run-search` holds gameplay; `POL=$A/run-decisions/gym-1.2.9/run-search` holds policies.
- `S1=$A/epoch-import/gym-1.2.9/s1`; `P=$A/epoch-import/gym-1.2.9/stage2-policy`.
- `P0` and `P0SHA` are the start policy: `$P` and `PSHA`, or the admitted `boss-init`.
- Every container is launched as `python3.12 $G/scripts/neural/cpu_budget.py run --ledger L --lane NAME --job ID --cpus C --timeout T -- <runtime_container args>`. The supervisor supplies `--output <lane dir>/<job id>`, `--cpus` and `--timeout`. It refuses an existing job directory.
- Entry outputs are `<job dir>/run` (gameplay) or `<job dir>/policy` (updates).
- Gated selectors run one per call, with `--env SPIRE_LEARN_RUN_NATIVE_INTEGRATION=1`.
- Chunk lists are explicit: brace expansion over job directories, never globs.

**Revision sequence.**
- Each code task goes: PR → review → merge.
- `G_RUN` is the merge of Task 10 (or of Task 3b, if it comes later).
- A code change after `G_RUN` forces a replay, at the new revision, of every arm that is later compared (Ruling V). One batch has one revision.

**Delivery.**
- **Implementers.** Opus subagents.
- **Review.** Tasks 1–9 are training, evaluation, identity or budget code: two reviewers each, Sol 6.2 high plus Neon low, or Sol alone while Neon is out of quota. Task 10 and the docs get one reviewer. The final whole-branch review is on Opus.
- **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Runs.** Gameplay and training (Task 3 Step 6, Tasks 11–16) need the user's go-ahead on this plan.

**Tests.**
- Host: `PYTHONPATH=src:. python3.12 -B -m unittest <modules> -v`.
- Record the failing-ID baseline of `discover -s tests/unit` on `main` to `~/scratch/spire-learn/run-search/host-baseline.txt` first.
- Container suites run through registered `gated_tests_entry.py` selectors. A skip fails.

**Data.** Everything stays under `artifacts/`, and docs carry aggregates only. Every p-value and interval on `selection-256` is worded per #2c. RNG-001 and TIME-001 apply.

## Review Focus

Passing unit suites alone do not release the hold or authorize runs. That needs Task 7's native integration selector, Task 2's supervisor rehearsal and Task 10's controller rehearsal.

1. **A self-authorized or swapped policy loading in gym-1.2.9.** Examples: a fabricated child of the import; payload files changed and their hashes recomputed in the summary; a symlinked, escaped or partial path; a registry entry made inside a container. Expected: refused before torch opens any bytes. Tests: Task 6.
2. **The cap exceeded or under-counted.** Examples: simultaneous admissions; a missing or late manifest; a failed kill; a monitor restart; parity and replacement jobs. Expected: the hard invariant holds, and every failure path charges the bound or halts. Tests: Tasks 1–2.
3. **A fault-censored run, or a wrong batch, shaping an update.** Examples: rows of a truncated run; another revision's chunks; another teacher's chunks; missing or swapped rows; counters that jump or fail to reconcile. Expected: masked or refused. Tests: Tasks 5, 7 and 8.
4. **The gate passing on incomplete or misowned data.** Examples: a duplicate victory; a missing loss; a fight of another chunk; no Act 1 boss entrants; the previous policy's chunks presented as the candidate. Expected: refused, or FAIL. Tests: Task 9.
5. **A misread boss row edited instead of stopped.** Examples: a mapping defect, or an unverifiable provenance. Expected: STOP and no initialisation. Tests: Task 3.

---

### Task 1: Budget ledger and admission invariants

**Files:**
- Create: `scripts/neural/cpu_budget.py` (the ledger part)
- Test: `tests/unit/test_cpu_budget.py`

**Interfaces** (stdlib):
- **`Ledger.open(path: Path, *, cap_core_h: float = 700.0) -> Ledger`.**
  - It is a context manager holding `fcntl.flock` on the stable `<path>.lock` (never on the replaced file).
  - It reads `budget.json` (schema `spire-learn-run-search-budget-v1`).
  - `commit()` writes a temporary file, fsyncs it, calls `os.replace`, then fsyncs the directory.
- **`job_bound(cpus: float, timeout_s: float, headroom_s: float = 120.0) -> float`** returns CPU-s.
- **`charge(cpus, started, ended, last, now, bound) -> float`** is the T6-C1 rule from `~/scratch/spire-learn/repin-129/scripts/cpu_poll.py`, capped at `bound`. With no final manifest, it charges `bound`.
- **Lane methods** (each raises `BudgetRefused` on a refusal, and saves on success):
  - `Ledger.admit_lane(name, reservation_core_h)`;
  - `Ledger.start_job(lane, job_id, cpus, timeout_s, output)`;
  - `Ledger.end_job(lane, job_id, charge_cpu_s, status)`;
  - `Ledger.close_lane(name)`.
- **The invariants:**
  - (i) `Σ reconciled + Σ running bounds + new bound ≤ cap`;
  - (ii) at most 2 running jobs;
  - (iii) `lane reconciled + lane running bounds + new bound ≤ lane reservation`;
  - (iv) admission: `committed + reservation ≤ cap`, where `committed` is as in spec §8;
  - (v) a lane closes only when no job is `running` or `unreconciled`;
  - (vi) a `HALT` file refuses every start and admission.

- [ ] **Step 1: Failing tests.**
  - `test_charge_rules`:
    - finished and polled, (8, 0, 100, (98, 400), 200) → 416;
    - finished and unpolled → elapsed × cpus;
    - no final manifest → the bound;
    - every charge is ≤ the bound.
  - `test_admit_refuses_over_cap`, with cap 700: a closed lane of 600, then 101 → refused and 100 → admitted.
  - `test_start_refuses_global_and_lane_bounds`.
  - `test_two_slot_limit`.
  - `test_lane_throttles_to_one_near_reservation`.
  - `test_reservation_held_until_reconciled`.
  - `test_halt_refuses_everything`.
  - `test_simultaneous_admissions`: two processes race through `multiprocessing` on one ledger with room for one → exactly one is admitted.
  - `test_atomic_replace_keeps_lock_inode`: the lock file's inode is unchanged across commits.
- [ ] **Step 2:** Run `tests.unit.test_cpu_budget`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit `feat: run-search budget ledger with hard-cap admission`.

### Task 2: Runner supervisor and rehearsal

**Files:**
- Modify: `scripts/neural/cpu_budget.py` (the `run`, `monitor`, `recover`, `status` and `lane` commands)
- Create: `tests/fixtures/run-search/fake_runner.py` (a stand-in for `runtime_container.py`: it writes `manifest.json`, sleeps or fails on demand, and writes `manifest-final.json`)
- Test: `tests/unit/test_cpu_budget_supervisor.py`

**Interfaces:**
- Consumes: Task 1 `Ledger`.
- Produces:
  - **`run`.** Registers the job (Task 1 `start_job`) before launching. Execs the runner with the supervisor's `--output`, `--cpus` and `--timeout`. Reads the container name from `<output>/manifest.json`, which must name the job's directory and appear within 60 s, or the full bound is charged. Polls the cgroup `cpu.stat` every 5 s, persisting each poll. On exit, reconciles from `manifest-final.json` and calls `end_job`. Exits with the runner's status.
  - **Kill and halt.** At the lane reservation the supervisor runs `docker kill`. A failed kill, or a failed read of a running owned container, writes `HALT`.
  - **`recover`.** Re-adopts running owned containers. Reconciles finished ones. Charges the bound to anything unreconcilable.
  - **`lane --spec FILE`.** Runs a JSON list of jobs (id, command) serially, or two at a time where the invariants allow. Applies the replacement rule: one replacement job named in the spec per round lane; a second failure writes `HALT`.
  - The I/O (`docker`, cgroup root, clock, sleep) is injectable.

- [ ] **Step 1: Failing tests** (fake runner, injected docker and cgroup).
  - `test_job_registered_before_launch`.
  - `test_missing_manifest_charges_bound`.
  - `test_delayed_manifest_within_window`.
  - `test_wrong_container_name_charges_bound_and_halts`.
  - `test_failed_kill_halts`.
  - `test_monitor_restart_readopts_and_reconciles`.
  - `test_parity_and_replacement_jobs_owned_separately`: jobs `c-000` … `c-063` and `c-064` each have their own directory, and no job's containers are counted under another.
  - `test_failed_job_charged`.
  - `test_rehearsal_small_cap`: through the real `run` command path with the fake runner, a 1 core-h cap, and 4 lanes of short jobs. It asserts the ledger never exceeds the cap, the fifth lane is refused, and `status` reconciles to the sum of the charges.
- [ ] **Step 2:** Run the module. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then full host discovery. Expected: PASS.
- [ ] **Step 5:** Commit `feat: run-search supervisor as the launch authority`.

### Task 3: Act-boss row check (`spire_learn-xxc.4`)

**Files:**
- Create: `scripts/neural/boss_rows_check.py`
- Test: `tests/unit/test_boss_rows_check.py`

**Interfaces:**
- **`expert_rows(round0_summary: Path, expected_summary_sha256: str = R0SHA) -> dict[str, int]`.** It verifies the summary file's SHA. It reads `provenance.expert` and `hashes.expert_dataset_sha256`, verifies the expert file against that hash, and counts the rows with `split == "train"` and `state.act == 2`, by `state.boss`. Any mismatch or missing file raises `CheckStop`.
- **`live_mapping(chunk_dirs, vocab) -> dict[str, dict]`.** For each Act 2 `policy_decisions` row:
  - its `record.boss` must equal its run's `act_bosses["2"]` (any other value raises `CheckStop("mapping")`);
  - it records `encode(vocab, record, options, type)["boss_id"]`.

  It returns, per boss, the row count and the set of encoded IDs.
- **`verdict(expert, live, vocab, bosses=("champ", "collector"), min_rows=100) -> dict`.** It raises `CheckStop` if a boss has no live rows, or if any encoded ID differs from `vocab.boss_id(boss)`, is `UNKNOWN_ID`, or is the `boss_unknown` ID. Otherwise it returns `TRAINED` or `UNTRAINED` by `min_rows`. Distances are added by the CLI as a diagnostic only.
- **CLI.** `--policy DIR --policy-sha SHA --round0-summary FILE --rollouts DIR... --out FILE`. Exit codes: 0 TRAINED, 5 UNTRAINED, 6 STOP, 2 input error. Torch is imported only to read `bosses.weight`, for the diagnostic distances.

- [ ] **Step 1: Failing tests.**
  - `test_trained`, with counts 2266 and 2499 and correct IDs.
  - `test_untrained_below_min_rows`.
  - `test_stop_on_unknown_encoded_id`.
  - `test_stop_on_boss_unknown_id`.
  - `test_stop_on_record_vs_public_assignment_mismatch`.
  - `test_stop_on_zero_coverage`.
  - `test_stop_on_round0_sha_mismatch`.
  - `test_stop_on_expert_sha_mismatch`.
  - `test_only_act2_train_rows_counted`.
- [ ] **Step 2:** Run the module. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit `feat: act-boss row check with provenance and live-mapping stops`.
- [ ] **Step 6 (controller, at this merge, through the supervisor).** Admit lane `boss-check` (2.5). Run `cpu_budget.py run --ledger L --lane boss-check --job check --cpus 2 --timeout 3600 -- --entry boss_rows_check.py -- --policy $P --policy-sha $PSHA --round0-summary $A/run-decisions/s2-round0/train/summary.json --rollouts $(echo $A/full-run/gym-1.2.9/stage2-r40/chunk-{0..15}/run) --out <job dir>/check.json`.
  - TRAINED, as expected: Task 3b is skipped.
  - UNTRAINED: do Task 3b after Task 6.
  - STOP: hold for the user.

### Task 3b (conditional: UNTRAINED only; Ruled, #5a): `boss-init`

**Files:**
- Create: `scripts/neural/boss_row_init_entry.py`
- Modify: `src/spire_learn/neural/run_policy_repair.py`
- Test: `tests/neural/test_run_policy_repair.py` (`--run-policy-repair`)

**Interfaces:**
- **`init_boss_rows(parent_dir, parent_sha256, bosses, *, source="bronze_automaton", expected_epoch) -> tuple[model, FeatureVocab]`.** Only the named rows change.
- **The entry.** It writes `$POL/boss-init/policy` with writer `boss_row_init`, `round = 8`, and parent and reference `PSHA`. The controller then admits it (Task 6) and plays one S1 `selection-256` arm. The pair `pair --gate S2-ROUND --b-sha $PSHA` against `r0-sel` must PASS, or it is a STOP (P16).

- [ ] **Step 1: Failing tests.**
  - `test_init_copies_source_row`.
  - `test_init_scores_identical_elsewhere`: 50 records with other bosses give bit-identical logits.
  - `test_init_refuses_unknown_boss_name`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit `feat: initialise a confirmed-untrained act-boss row from the Automaton row`.

### Task 4: Per-trainer holds, repair completeness, clone epoch (`spire_learn-1wl`)

**Files:**
- Modify:
  - `src/spire_learn/neural/run_policy.py`;
  - `src/spire_learn/neural/run_policy_pg.py`;
  - `src/spire_learn/neural/run_policy_repair.py`;
  - the four `run_policy_*_entry.py` scripts.
- Test: `tests/unit/test_training_holds.py`

**Interfaces:**
- **`TRAINING_HOLDS: Mapping[str, frozenset[str]]`**, keys `pg`, `emerald_repair`, `round0_clone` and `v3_imitation`, each `{"gym-1.2.9"}`.
  - `TRAINING_HOLD_EPOCHS` is their union.
  - `PG_HOLD_EPOCHS is TRAINING_HOLDS["pg"]`.
- **`check_training_hold(epoch, *, trainer)`.** An unknown key raises `ValueError`. It is the first statement of the 7 public functions in spec §1. `pg_update` reads the new `RolloutRows.rules_epoch`. The CLI preflights stay.
- **`load_emerald_rows`** refuses a count mismatch, a duplicate run ID and an orphan decision row.
- **`CloneRows.rules_epoch`.** `train_round0` refuses a mismatch before writing.

- [ ] **Step 1: Failing tests.**
  - `test_public_trainers_hold_before_reading`: all 7 functions with nonexistent paths → `TrainingHoldError`.
  - `test_unknown_trainer_refused`.
  - `test_hold_aliases`.
  - `test_emerald_rows_refuse_missing_duplicate_and_orphan`.
  - `test_round0_refuses_clone_rows_from_another_epoch`.
  - `test_direct_callers_still_held_after_pg_release`: patch only `TRAINING_HOLDS["pg"]` to empty; repair, clone and imitation still raise.
  - Move the existing tests that patch `TRAINING_HOLD_EPOCHS` over to `TRAINING_HOLDS`.
- [ ] **Step 2:** Run `test_training_holds`, `test_run_policy_repair`, `test_run_policy_clone`, `test_run_policy_pg_rows` and `test_run_policy_pg_entry`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then discovery. Expected: PASS.
- [ ] **Step 5:** Commit `fix: hold run-policy trainers at public functions; complete repair rows; bind clone epoch`.

### Task 5: The truncation contract (`spire_learn-5hx`)

**Files:**
- Modify: `src/spire_learn/neural/run_policy_pg.py`, `scripts/neural/run_policy_pg_entry.py`
- Test: `tests/unit/test_run_policy_pg_rows.py`, `tests/neural/test_run_policy_pg.py`

**Interfaces:**
- **Fault-censored runs** are validated as a boundary record: `decisions` is an int ≥ 1; `censor_detail` passes `censor.detail_key`; every decision row has `decision < decisions`. Every row of the run is masked. A cap censor is masked the same way. Any other `censor_reason` is refused.
- **`RolloutRows.truncations: tuple[dict, ...]`**: `{run, reason, detail_key | None, committed_decisions, rows_masked}`.
- **`RolloutRows.censor_rates`**: `{scheduled, censored, fault, cap, rows_masked_share}`.
- **The limit.** Refused when `censored > 0.02 × scheduled` (so 2/100 is accepted and 3/100 refused). A batch with no eligible rows is refused.
- **Output provenance** records both fields.

- [ ] **Step 1: Failing tests.**
  - `test_two_run_boundary`: a fault-censored run beside a complete run in the same chunk. The complete run's targets are unchanged; the censored run contributes 0 rows.
  - `test_fault_on_first_decision` (`decisions == 1`) and `test_fault_on_last_decision`.
  - `test_row_past_boundary_refused`.
  - `test_malformed_detail_refused`.
  - `test_unknown_censor_reason_refused`.
  - `test_all_censored_refused`.
  - `test_cap_denominator`: 2/100 accepted, 3/100 refused; 327/16,384 accepted, 328 refused; 163/8,192 accepted, 164 refused.
  - `test_rates_reported_by_reason`.
  - `test_truncated_update_equals_update_without_run` (container): the final weights are bit-identical.
- [ ] **Step 2:** Run the host module and `--run-policy-pg`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit `feat: Ruling 2 truncation contract for PG rollouts`.

### Task 6: Native admission registry and verified-byte loading (`spire_learn-mcl`, part 1)

**Files:**
- Create: `scripts/neural/native_registry.py` (host CLI)
- Modify:
  - `src/spire_learn/neural/epoch_import.py`;
  - `src/spire_learn/neural/run_policy.py` (`save_run_policy_v4`, `_load_run_policy`);
  - `src/spire_learn/neural/stage2_player.py` (`stage2_summary`).
- Test: `tests/unit/test_native_registry.py`, `tests/unit/test_epoch_import.py`

**Interfaces:**
- **Registry format.** JSON lines `{"seq", "prev_sha256", "kind", ...}`. `prev_sha256` of line 1 is 64 zeros. The fields are as in spec §1.
- **`epoch_import.registry_entries(epoch) -> tuple[dict, ...]`.** It verifies the chain. Inside a runner (`SPIRE_LEARN_RUNNER_OUTPUT` set), it refuses a registry file that is writable (`os.access`), under the runner output, a symlink or not a regular file.
- **`epoch_import.read_verified_run_policy(path, *, expected_epoch) -> VerifiedPolicyFiles`** (summary, config, vocab and checkpoint bytes).
  - **Pinned import:** the receipt rules, as today.
  - **Receipt-only epoch otherwise:** an admitted `run-policy` entry whose `path` equals `path` relative to the repository root. The path has no symlink component, no `..` and no `.partial-`; each file is regular; each SHA of the bytes read equals the entry's. The parent chain runs through admitted entries to `PINNED_IMPORTS["stage2-policy"]`, at depth ≤ 32 and with no cycle.
  - It refuses `resume`.
  - `require_loadable` delegates to it. `_load_run_policy` and `stage2_summary` parse only the returned bytes, with `torch.load(io.BytesIO(...))`.
- **`epoch_import.publish_directory(dest, build) -> None`**: partial, fsync, no-replace rename, parent fsync. `_build` reuses it.
- **`save_run_policy_v4(..., native: Mapping | None = None)`** publishes through it, and refuses when the epoch is receipt-only and `native is None`.
- **`native_registry.py admit-policy --registry R --policy DIR --runner-dir JOBDIR --batch-seq N --config FILE --g-run SHA`.** On the host, under the lock, it:
  - recomputes the hashes;
  - checks the runner manifests (exit 0, `learner_changed: false`, learner revision = `--g-run`, clean);
  - checks the summary's parents and reference (`PSHA`), and that its `inputs` match batch `N` and the config SHA;
  - computes `depth`;
  - appends.
- **`verify --registry R`** checks the chain.

- [ ] **Step 1: Failing tests.**
  - `test_fabricated_child_of_import_refused`: a native block pointing at the real import, with no entry.
  - `test_payload_changed_with_recomputed_summary_hashes_refused`.
  - `test_symlinked_component_or_file_refused`.
  - `test_escaped_path_refused`.
  - `test_partial_directory_refused`.
  - `test_registry_chain_tamper_refused`.
  - `test_registry_cycle_and_over_depth_refused`.
  - `test_registry_writable_in_runner_refused`.
  - `test_loads_only_verified_bytes`: the checkpoint is swapped after verification; the load still uses the verified bytes.
  - `test_resume_refused`.
  - `test_admit_refuses_dirty_or_foreign_runner`.
  - `test_admit_refuses_unadmitted_parent`.
  - `test_publish_directory_removes_partial_on_failure`.
  - `test_save_refuses_receipt_only_without_native`.
  - `test_combat_checkpoints_stay_receipt_only`.
- [ ] **Step 2:** Run the modules. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then discovery. Expected: PASS.
- [ ] **Step 5:** Commit `feat: controller-owned native admission registry and verified-byte run-policy loading`.

### Task 7: Rollout batches, PG lineage and the native runtime path (`spire_learn-mcl`, part 2)

**Files:**
- Modify:
  - `scripts/neural/native_registry.py` (`admit-batch`);
  - `src/spire_learn/neural/run_policy_pg.py`;
  - `scripts/neural/run_policy_pg_entry.py`;
  - `scripts/neural/gated_tests_entry.py` (adds `--run-search-native`).
- Create: `tests/integration/test_run_search_native.py`
- Test: `tests/unit/test_native_registry.py`, `tests/unit/test_run_policy_pg_entry.py`

**Interfaces:**
- **`admit-batch --registry R --round K --parent-sha S --g-run SHA --chunks DIR... --scheduled FIRST:COUNT [--replaced JOBDIR] [--search-identity FILE]`.** It runs the spec §3 checks except the counters, which Task 8 adds, and records the per-chunk digests.
  - `--search-identity` is a JSON file holding all six `SEARCH_PROVENANCE` values. The controller writes it from the B smoke and checks it against `SCFG`.
- **`load_rollout_rows(batch: dict, *, expected_epoch, combat_checkpoint_sha256)`.** It replaces the chunk-list parameter. It rereads each file, and refuses a digest change, a second learner revision, or a seed outside the schedule. `RolloutRows` gains `batch_seq` and `search_identity`.
- **`PG_REFERENCES = {"gym-1.2.9": PSHA}`.**
- **`check_lineage(*, epoch, round, parent_summary, parent_sha, parent_round, ref_sha, ref_round, base_roles)`.** Per spec §1. `base_roles` is `{PSHA, admitted boss-init SHA}`. The historical round-0 branch is unchanged.
- **Entry.** `run_policy_pg_entry.py --batch-seq N` replaces `--rollouts`. Its output summary's `native` block names `inputs.batch_seq` and `batch_sha256`.
- **`--run-search-native`** (gated). Under a test-scoped `TRAINING_HOLDS["pg"]` override and a temporary registry, it:
  1. plays 8 sampled runs from the import on `--panel stage2-train --round 62 --runs 0:8` (batch admission accepts only `stage2-train`);
  2. admits the batch;
  3. runs `pg_update` on it;
  4. admits the policy;
  5. plays 8 `--panel smoke` runs with `stage2:<new>,sha=…`.

  It asserts each step's refusals and successes, and that a non-admitted output is refused by `stage2_summary`.

- [ ] **Step 1: Failing tests.**
  - `test_batch_refuses_mixed_revision`.
  - `test_batch_refuses_dirty_or_failed_runner`.
  - `test_batch_refuses_unscheduled_seed`.
  - `test_batch_refuses_missing_or_swapped_rows`.
  - `test_batch_refuses_teacher_mismatch`.
  - `test_batch_refuses_search_in_stage_a`.
  - `test_batch_replacement_accounting`.
  - `test_loader_refuses_digest_change`.
  - `test_pg_lineage_gym_129`: accepted cases are the reference `PSHA` at round 8, the parent being the reference at round 9, and an admitted child at round 10. Refused cases are another reference, another recorded reference, and `parent_round ≥ round`.
  - `test_pg_lineage_boss_init_parent`.
  - `test_pg_lineage_gym_124_unchanged`.
  - The native selector.
- [ ] **Step 2:** Run the host modules and `--run-search-native`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit `feat: admitted rollout batches, gym-1.2.9 PG lineage, native runtime path`.

### Task 8: Win counters and the A2 reward

**Files:**
- Modify:
  - `scripts/neural/full_run_entry.py`;
  - `scripts/neural/native_registry.py` (counter reconciliation in `admit-batch`);
  - `src/spire_learn/neural/run_policy_pg.py`;
  - `scripts/neural/run_policy_pg_entry.py`.
- Test: `tests/unit/test_full_run_returns.py`, `tests/unit/test_run_policy_pg_rows.py`, `tests/unit/test_native_registry.py`

**Interfaces:**
- **Run rows** gain `elites_won` and `bosses_won`, as ints. A fight counts on `victory` with `kind` `elite` or `boss` (Ruled, #3).
- **Decision rows**, virtual rows included, gain `elites_won_before` and `bosses_won_before`. They are incremented in `finish_fight`, including the terminal finish.
- **`PgConfig.reward: str = "floors"`** and `REWARD_VARIANTS`.
- **The loader's targets** follow spec §3. Under `floors+wins-v1`, the counters are required: ints, non-decreasing in decision order, the last value ≤ the total, and the totals equal to that run's `fights.jsonl` victories by kind. The same reconciliation runs in `admit-batch`.
- **Output provenance** records `reward`. The variant lineage waives only the base roles.

- [ ] **Step 1: Failing tests.**
  - `test_counters_follow_settled_wins`: hallway win, decision, elite win, decision, elite escape, decision, boss win, decision → `(0,0)`, `(1,0)`, `(1,0)`, `(1,1)`, with totals `(1,1)`.
  - `test_adjacent_act3_bosses_count_two`.
  - `test_heart_and_shield_spear`: the Heart node counts +boss; the Shield and Spear elite node counts +elite.
  - `test_terminal_win_counted`.
  - `test_virtual_rows_carry_counters`.
  - `test_escaped_and_censored_not_counted`.
  - `test_floors_targets_unchanged`: compares targets, not file digests.
  - `test_wins_v1_return`: `episode_return` 20, `return_before` [0, 10], elites 2 with before [0, 1], bosses 1 with before [0, 1] → targets [34, 12].
  - `test_counter_jump_or_decrease_refused`.
  - `test_counter_reconciliation_with_fights_refused_on_mismatch`.
  - `test_variant_lineage`: A1 config on an A2 parent → refused; base roles accepted.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then discovery. Expected: PASS.
- [ ] **Step 5:** Commit `feat: public-node win counters and the floors+wins-v1 PG return`.

### Task 9: Gates RUN-SEARCH and RUN-SEARCH-FINAL; pinned round acceptance

**Files:**
- Modify: `scripts/neural/run_gates.py`
- Test: `tests/unit/test_run_gates.py`

**Interfaces:**
- **Constants.**
  - `RUN_SEARCH`, `RUN_SEARCH_FINAL`;
  - `RUN_SEARCH_PINS = ("checkpoint", "a_policy_sha", "b_policy_sha", "search_config_sha", "alpha")`, with `"alpha"` limited to `("0.025", "0.05")`;
  - `RUN_SEARCH_FINAL_PINS` is the same without `alpha`;
  - thresholds 1.0, 13 and 0.53.
- **A dedicated branch in `evaluate_pair` and `main()`.**
  - `_refuse_search` is skipped only for these two modes.
  - A new `_check_search_both(arms, sha)` requires equal search provenance in both arms. BOSS-SEARCH's `_check_search` is untouched.
  - The panel comes from a new map, `GATE_PANEL = {RUN_SEARCH: ("selection-256", R3_SEED, 256), RUN_SEARCH_FINAL: ("final-512", S2_FINAL_SEED, 512)}`, consulted only for these modes.
- **`load_chunk_evidence(dir) -> dict`.** It checks the parent `manifest-final.json` (exit 0, `learner_changed: false`) and records the digests. It also applies the spec §6 completeness rules: counts, unique run IDs, the schedule (indices and seeds), `case_id` form and uniqueness, ownership, fight counts and outcome histograms against the run rows, `act_reached` range and outcome set.
- **`compare_floor_signs(a_rows, b_rows) -> dict`.** It returns higher, lower and ties on floor differences, `mcnemar_exact`, the mean and the bootstrap CI.
- **`act1_boss(rows, fights) -> (won, entered)`.** Entered = 0 makes the criterion FAIL.
- **`act2_bosses(...)`.** It returns assignments from `act_bosses["2"]`, fights by `encounter`, and the unmatched and censored counts.
- **The verdict.**
  - PASS only if all five criteria hold; otherwise FAIL.
  - A censor margin of 3 or more is STOP, with the observed and settled results both reported (#2b).
  - `RUN-SEARCH-FINAL` is report-only. With `--b` omitted it writes a one-arm report (#4c).
- **`stage2-round`** gains optional `--candidate-sha` and `--candidate-round`. With them, the candidate's `stage2.policy_summary_sha256` and `policy_round` must match, and the candidate's chunk directories must differ from `--previous`'s. Without them, the behaviour is unchanged.

- [ ] **Step 1: Failing tests** (256- and 512-run fixture arms, run through the `main()` CLI).
  - `test_run_search_pass`: +1.2, 60/20, Act 3 13, Act 1 boss 53/100 → exit 0.
  - `test_run_search_each_criterion_fails`: 0.99; Act 3 12; 52/100; 40/22 (p = 0.030) at 0.025 → exit 5. The last one gives exit 0 at 0.05.
  - `test_heart_does_not_break_floor_ties`.
  - `test_run_search_censor_stop_reports_both` → exit 6.
  - `test_input_errors` → exit 2. Cases:
    - a mismatched search config, or one arm without search;
    - a checkpoint or learner-revision difference;
    - `--alpha 0.01`.
  - `test_fight_evidence_refusals`. Cases:
    - a duplicate victory;
    - a missing loss (histogram mismatch);
    - a fight of another chunk;
    - a malformed `case_id`;
    - a bad `act_reached`;
    - a failed runner.
  - `test_no_act1_entrants_fails`.
  - `test_run_search_final_paired_and_one_arm`.
  - `test_stage2_round_candidate_pins`: the previous chunks offered as the candidate are refused.
  - `test_historical_gates_unchanged`: the existing suite passes untouched.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then discovery. Expected: PASS.
- [ ] **Step 5:** Commit `feat: RUN-SEARCH gates and pinned M1 round acceptance`.

### Task 10: Lift the PG hold, pin the configs, rehearse the controller

**Files:**
- Modify:
  - `src/spire_learn/neural/run_policy.py` (`TRAINING_HOLDS["pg"] = frozenset()`);
  - the "Training holds" caveat in `docs/neural-gym-1.2.9-rebaseline.md`;
  - the run-policy row in `docs/gym-repin.md`.
- Create:
  - `configs/neural/run-decisions/run-search-{a1,a2,b-floors,b-wins,smoke}.toml`, carrying the pinned PG settings plus `reward` and `rollout_runs`, as in the table below;
  - `scripts/neural/run_search_steps.py`: it emits every lane spec, the admission commands and the gate commands for Tasks 11–16 from the pinned constants, as JSON for `cpu_budget.py lane`.
- Test: `tests/unit/test_training_holds.py`, `tests/unit/test_run_search_steps.py`

| Config | `reward` | `rollout_runs` |
|---|---|---:|
| a1 | `floors` | 16384 |
| a2 | `floors+wins-v1` | 16384 |
| b-floors | `floors` | 8192 |
| b-wins | `floors+wins-v1` | 8192 |
| smoke | `floors+wins-v1` | 0 |

**Preconditions.** Tasks 1–9 have merged, and `--run-search-native` has passed at the Task 7 merge.

- [ ] **Step 1: Failing tests.**
  - `test_only_pg_is_lifted`.
  - `test_run_search_configs`: every key except `reward` and `rollout_runs` equals the stage-2 config.
  - `test_steps_cover_every_branch`: the emitted specs reach every branch, in order (A-pass with continuation; two A FAILs leading to B; B unfunded; short B; final paired; final one-arm), with explicit job lists, fresh job directories, replacement IDs and the timeouts in spec §8.
  - `test_controller_rehearsal`: executes the emitted A-FAIL→B and A-pass sequences against the fake runner and fixture outputs at a 1 core-h synthetic cap. It reaches the gate and `final-512` commands, and the ledger stays within the cap.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then discovery. Expected: PASS.
- [ ] **Step 5:** Commit `feat: lift the gym-1.2.9 PG hold for RUN-SEARCH; arm configs and step generator`.
- [ ] **Step 6 (beads):** Close `1wl`, `5hx`, `mcl` and `xxc.3`. File a P3 bead, "native gym-1.2.9 combat-checkpoint acceptance".

### Task 11 (controller): `G_RUN`, baseline arms and the stage-A smoke (`xxc.5`)

- [ ] **Step 1: Set the revision.** `git -C $G checkout --detach <Task 10 merge>`; this is `G_RUN`. Every lane is launched with `cpu_budget.py lane --spec <run_search_steps.py output>`.
- [ ] **Step 2: Gated selectors** (lane `checks`, 5.5). Run `--run-policy-pg`, `--run-policy-v4`, `--run-search-native`, `--repin-129-gym` and `--repin-129-censor`, one per call. Any failure is a STOP.
- [ ] **Step 3: Baseline arms.**
  - `r0-sel` (1.5): S1, argmax, `selection-256`, 32 × 8, `stage2:$P,sha=$PSHA`.
  - `base-search` (7.5): the same, plus `--search-player teacher:onemove-10x-v2 --teachers $G/configs/neural/search-teacher-gym-1.2.4/teachers-probe.json --search-kinds elite,boss`.
  - **Replay (P11).** Join both arms to `$A/full-run/gym-1.2.9/{s1,s1-search}/chunk-{0..31}/run` on the complete (index, seed) set. Compare `floors_reached`, `terminal_reason` and the censor fields. An `r0-sel` difference is a STOP; `base-search` differences are reported only.
- [ ] **Step 4: Smoke A** (`smoke-a`, 4).
  1. One chunk: `--panel stage2-train --round 62 --runs 0:256 --seed 2026120201 --combat-player student:$S1 --noncombat-player stage2:$P0,sha=$P0SHA,sample=on --parallel 8`.
  2. STOP if `c_A` > 4.4, or at 6 of 256 censored runs, or if `provenance.checkpoint.sha256 ≠ S1CK`.
  3. `admit-batch --round 62 --scheduled 0:256`, which includes the counter reconciliation.
  4. Smoke update: `--config run-search-smoke.toml --round 62 --batch-seq <seq>`.
  5. `admit-policy`.
  6. Play 8 runs with `--panel smoke --runs 0:8` and `stage2:<smoke policy>,sha=…`; it must exit 0.
- [ ] **Step 5: Ledger lines.** Record `c_A`, the censor rates, the replay result and the smoke PgReport. Close `xxc.5`.

### Task 12 (controller): stage A (`xxc.6`)

- [ ] **Step 1: Round 9, shared** (#5b). Lane `r9` (19), chunks `c-000`…`c-063`, at most 2 concurrent. Each is `--panel stage2-train --round 9 --runs $((256*i)):256 … stage2:$P0,sha=$P0SHA,sample=on`.
  - Censored runs are checked at every chunk boundary; the 328th is a STOP (P15).
  - The replacement is `c-064` (`--runs 16384:256`).
  - Then `admit-batch --round 9 --parent-sha $P0SHA`.
- [ ] **Step 2: For each arm (A1, A2), for k = 9…12.** The two arms run as parallel lanes from k = 10. `PREV`, `PREV_SHA` and `PREV_SEL` start as `P0`, `P0SHA` and `r0-sel`.
  1. **Rollouts.** k > 9 only: lane `<arm>-r$k` (19), as Step 1 from `PREV`, then `admit-batch`.
  2. **Update.** Lane `<arm>-u$k` (3.5): `run_policy_pg_entry.py --parent $PREV --reference $P --batch-seq <seq> --config run-search-<arm>.toml --round $k --combat-checkpoint $S1CK --output <job>/policy`, then `admit-policy`. Exit 1 is a STOP.
  3. **Selection.** Lane `<arm>-s$k` (1.5): 32 × 8 S1, argmax.
  4. **Acceptance.** `run_gates.py stage2-round --candidate <sel> --candidate-sha <sha> --candidate-round $k --previous $PREV_SEL --previous-sha $PREV_SHA --round0 <r0-sel> --round0-sha $PSHA --out …`.
     - Exit 0: accept; `PREV` becomes this policy.
     - Exit 5: discard the round and continue (#1a).
     - Exit 6 or 2: STOP.
  5. **Ledger line.** The PgReport, censor rates, truncations, rollout floors, boss clears, Act 3, selection floors, the verdict and the reconciled CPU.
- [ ] **Step 3:** Each arm's candidate is its `PREV` after k = 12, by path and SHA. If none was accepted, it is "FAIL, no candidate".

### Task 13 (controller): stage-A gates

- [ ] **Step 1:** For each arm with a candidate: lane `<arm>-gate` (7.5), 32 × 8 with the search flags and the candidate.
- [ ] **Step 2:** `run_gates.py pair --gate RUN-SEARCH --a <gate> --b <base-search> --checkpoint $S1CK --a-policy-sha <sha> --b-policy-sha $PSHA --search-config-sha $SCFG --alpha 0.025 --out $FR/gates/<arm>.json`. Exit 6 or 2 is a STOP.
- [ ] **Step 3: Branch.**
  - Any STOP: hold, with no B and no final (#1d).
  - One PASS: Task 14 with that arm.
  - Two PASSes: Task 14 with the higher gate mean floors; a tie goes to A1.
  - Two FAILs: Task 15. B's return is the higher gate mean floors, a no-candidate arm counting the baseline's mean (#1e); a tie goes to `b-floors`.

### Task 14 (controller, conditional): continuation (#1c)

- [ ] **Step 1:** Run Task 12 Step 2 for k = 13…16 from the passing candidate, with the arm's config and 4 rounds always played.
- [ ] **Step 2:** If it has a candidate, play its gate arm. Then `pair --gate RUN-SEARCH --a <it> --b <the stage-A candidate's gate dirs> --b-policy-sha <stage-A candidate sha> … --alpha 0.025`.
- [ ] **Step 3:** The M1 result is the continuation's candidate if it passes; otherwise the stage-A candidate. It is a recommendation (#1f). Go to Task 16.

### Task 15 (controller, conditional): stage B

- [ ] **Step 1: Smoke B** (`smoke-b`, 10.5, timeout 4,500 s). One chunk at `--round 61 --runs 0:256`, with the search flags, from `P0`.
  - Write `search-identity.json` from its six `search_*` provenance values; check `search_config_sha256 == SCFG`.
  - Run `admit-batch` as a check.
  - Abandon if `c_B` > 90. STOP at 6 censored runs.
  - Set the B chunk timeout to `ceil(2 × w_B / 300) × 300`, and the round reservation to `max(8192 × c_B × 1.1, 8192 × c_B + bound)/3600`.
- [ ] **Step 2: Funded-path check** (#4a, with spec §8's figures). Require: reconciled + 3 × round reservation + 19.5 + 12.5 ≤ 700. Otherwise STOP: report stage A and ask the user (a budget STOP, so no final).
- [ ] **Step 3: For k = 9, 10, 11.**
  - Repeat the check (for rounds 2 and 3, at the measured rate). If it fails, go to Step 4 with "short B".
  - Run the rollout lane `b-r$k`, with the search flags. At every chunk boundary, abandon on cumulative CPU-s per run > 90 or on the 164th censored run.
  - `admit-batch --search-identity search-identity.json`.
  - Update with `run-search-b-<variant>.toml`, then `admit-policy`.
  - Play the diagnostic S1 selection, flagged, with no acceptance (#1b). The next round's parent is this round's policy.
- [ ] **Step 4: Gate.** As Task 13, with `--alpha 0.05`, on round 3 (or the short-B round). A pass is a recommendation, with no continuation (#1f). Then Task 16.

### Task 16: `final-512`, the results doc and beads (`xxc.7`)

- [ ] **Step 1: `final-512`** (#4b, #4c), unless M1 ended in a budget, abandon or fault STOP.
  - **The candidate:** the M1 result; or, if every gate failed, the gated candidate with the highest gate mean floors (a tie goes to the later stage, then to A1 (P18)); none if nothing was gated.
  - **Lanes.** `final-cand` (12.5) is admitted up front, and plays 64 × 8 with `--panel final-512 --seed 2026120301 --runs $((8*i)):8` and the search flags. Then try to admit `final-base` (12.5) for `$P`, and play it if admitted.
  - **The report.** `run_gates.py pair --gate RUN-SEARCH-FINAL --a <cand> [--b <base>] --checkpoint $S1CK --a-policy-sha <sha> [--b-policy-sha $PSHA] --search-config-sha $SCFG --out $FR/gates/final.json`.
- [ ] **Step 2: `docs/neural-run-search.md`** (spec §9), with the #2c wording. It includes:
  - every `selection-256` query, listed;
  - the prior uses of `selection-256` and `final-512`;
  - the budget: expected, reserved and reconciled per lane, against 700.

  Add a README row, with no change to what is deployed (#1f). One reviewer.
- [ ] **Step 3: Beads.** Close `xxc.6`, `xxc.7` and `xxc.2`. Then close `spire_learn-xxc`, citing the doc and `~/scratch/spire-learn/ledgers/2026-12-07-run-search/` (archive the ledger first). `dj9` stays open.

## Order

1. The host baseline.
2. Tasks 1 → 2.
3. Task 3, then its Step 6 run.
4. Tasks 4 and 9 in parallel.
5. Task 5.
6. Task 6.
7. Task 7, then `--run-search-native` at its merge.
8. Task 8.
9. Task 3b, if needed.
10. Task 10.
11. `G_RUN`.
12. Tasks 11 → 12 → 13 → (14 or 15) → 16.

That is 10 code PRs (11 with Task 3b) and one docs PR.
