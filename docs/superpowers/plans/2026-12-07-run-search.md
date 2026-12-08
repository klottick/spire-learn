# RUN-SEARCH M1 Implementation Plan (revision 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make run-policy PG trainable in rules epoch `gym-1.2.9`, then run Fable's M1 under a hard 700 core-h cap:
- stage A (arms A1 and A2);
- the continuation of a passing A arm, or stage B if both A arms fail;
- gate RUN-SEARCH;
- a report-only `final-512`.

**Architecture:**
- **Launch authority.** The supervisor `cpu_budget.py` is the only launch path, from the first run onward. It writes a host job record and books the job's bound `cpus × (timeout + 300 s)` before spawning, owns the container by ID with a deadline, and charges as measured (RS-C2).
- **Trust in new artifacts.** Native gym-1.2.9 policies, rollout batches and gate arms are trusted only through host admissions that bind a supervisor job record (exact rendered argv, designated output, runner success, output digests taken from the job's own directory). Admissions go to a hash-chained registry that sits outside every writable mount.
- **Round shape.** Sampled `stage2-train` rollouts from the last accepted policy, then batch admission, then the existing stage-2 PPO-clip update with KL toward the import, then policy admission, then a selection arm and its admission, then the existing `stage2-round` acceptance on admitted arms.
- **One revision.** All gameplay runs at one gated revision, `G_RUN`.

**Tech Stack:**
- Python 3.12: stdlib on the host; torch and numpy only in the runtime container.
- Spire Gym v1.2.9 (`7130cd19`), epoch `gym-1.2.9`, profile `configs/neural/gym-1.2.9/runtime.json`.
- `scripts/neural/runtime_container.py`.
- CPU only.

**Spec:** `docs/superpowers/specs/2026-12-07-run-search-design.md`, revision 3. Its authority is `~/scratch/spire-learn/decisions/2026-12-07-next-steps-fable.md` with Addenda 1 and 2, plus the controller rulings RS-C1 and RS-C2 in `~/scratch/spire-learn/run-search/rulings.md`. The reviews it answers are `~/scratch/spire-learn/reviews/run-search-plan-codex.md` and `run-search-plan-codex-r1.md`.

## Global Constraints

**Decision values.** These are fixed; see the spec's "Fixed requirements".

| Item | Value |
|---|---|
| Arms | A1 `floors`, A2 `floors+wins-v1`; 4 rounds × 16,384 runs each. Every round is played, and the candidate is the last accepted policy; "FAIL, no candidate" if none (#1a) |
| Stage B | Only after two A FAILs (#1d). 3 × 8,192 runs with search at elites and bosses, all or nothing under the funded-path check (#4a, RS-C1). No round rejection; round 3 is the candidate (#1b). Its return follows #1e |
| Gate | `selection-256`, floor-sign exact two-sided test with ties dropped (#2a). Mean floors +1.0 or more; p < 0.025 (A1, A2 and the continuation, #1c) or p < 0.05 (B); Act 3 ≥ 13/256; Act 1 boss ≥ 0.53. A censor margin of 3 or more is a STOP (#2b) |
| `final-512` | Once per policy, report-only, on every non-STOP ending (#4b). The candidate is reserved; the baseline is played only if the ledger admits it (#4c) |
| Censors | Counted once each, any reason, over the batch's scheduled runs. STOP at the 164th in a B round and at the 6th in a smoke (#5c); the 328th in an A round (P15) |
| Cap | 700 core-h, hard, under RS-C2's conditional accounting bound |
| Containers | At most 2 running at once (orphans included), gameplay and updates `--cpus 8 --memory 24g --parallel 8` |
| GPU | None (#5b) |

**Pinned constants.**

| Name | Value |
|---|---|
| `PSHA` | `fa3ba7845d94b1e9e594e57dc64b10350090f677afde49e3044b57c5d74b4f39` |
| `S1CK` | `PINNED_IMPORTS["s1"]["target_checkpoint_sha256"]` (`b67d1cd7…`) |
| `SCFG` | `afd465f4c5b70b0e40eb0d334b5f12d0a320ff5eed46d07315303843058f6039` |
| `R0SHA` | `dbb87369bcf2c99e94a548f36989454330a5102c107cac69039bf3cf999c269e` (the round-0 summary that the boss check uses as its training-record anchor) |
| Seeds | Rollouts `2026120201`; selection `2026120101`; final `2026120301` |
| Rounds | A 9–12. Continuation 13–16. B 9–11. Smokes 62 (A) and 61 (B). Qualification 62, purpose `qualification` |
| Chunks | Rollouts: 256 runs per chunk (A: 0–63; B: 0–31), plus one replacement chunk, 64. Selection: 32 × 8. Final: 64 × 8 |
| PG settings | `run-policy-ironclad-s2-pg.toml` values, unchanged |
| `REWARD_VARIANTS` | `{"floors": (0.0, 0.0), "floors+wins-v1": (2.0, 10.0)}` |
| Registry | `$G/artifacts/development/run-search-registry/gym-1.2.9.jsonl`, lock `gym-1.2.9.lock` beside it. Never under `neural-combat` |
| Host state | `~/scratch/spire-learn/run-search/`: `budget.json` and `budget.lock`, `HALT`, `state/jobs/<job_id>.json`, `state/<arm>.json`. Never mounted |
| Job timeouts and lane reservations | Spec §8 tables |

**Roots.**
- `G=/home/klottick/repos/spire-learn-gated`, a detached clean `G_RUN`.
- `A=$G/artifacts/development/neural-combat`.
- `FR=$A/full-run/gym-1.2.9/run-search` holds gameplay; `POL=$A/run-decisions/gym-1.2.9/run-search` holds policies; `$A/run-search-qual/` holds the qualification.
- `S1=$A/epoch-import/gym-1.2.9/s1`; `P=$A/epoch-import/gym-1.2.9/stage2-policy`.
- `P0` and `P0SHA` are the start policy: `$P` and `PSHA`, or the admitted `boss-init`.
- **Every container** is launched as `python3.12 $G/scripts/neural/cpu_budget.py run --lane NAME --job ID --kind KIND --cpus C --timeout T [--expect K=V ...] -- --entry E [--env ...] -- <entry args>`. The supervisor renders the rest of the runner argv (`--profile`, `--root`, `--authority`, `--output <lane dir>/<job id>`, `--memory`, and the selector arguments) from the ledger header. It refuses an existing job directory.
- Entry outputs are `<job dir>/run` (gameplay), `<job dir>/policy` (updates) or `<job dir>/check.json`.
- Admissions and gates name job IDs and registry sequence numbers, never directories.

**Revision sequence.**
- Each code task goes: PR → review → merge.
- `G_Q` is the Task 7 merge; it runs the native qualification. `G_RUN` is the Task 10 merge.
- A code change after `G_RUN` forces a replay, at the new revision, of every arm that is later compared (Ruling V). One batch has one revision.

**Delivery.**
- **Implementers.** Opus subagents.
- **Review.** Tasks 1–9 are training, evaluation, identity or budget code: two reviewers each, Sol 6.2 high plus Neon low, or Sol alone while Neon is out of quota. Task 10 and the docs get one reviewer. The final whole-branch review is on Opus.
- **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Runs.** Every container run (Task 3 Step 6, the booked gated runs, the qualification, Tasks 11–16) needs the user's go-ahead on this plan.

**Tests.**
- Host: `PYTHONPATH=src:. python3.12 -B -m unittest <modules> -v`.
- Record the failing-ID baseline of `discover -s tests/unit` on `main` to `~/scratch/spire-learn/run-search/host-baseline.txt` first.
- Container suites run through registered `gated_tests_entry.py` selectors, launched through the supervisor (kind `gated-selector`). A skip fails.

**Data.** Everything stays under `artifacts/` or `~/scratch`, and docs carry aggregates only. Every p-value and interval on `selection-256` is worded per #2c. RNG-001 and TIME-001 apply.

## Review Focus

Passing unit suites alone do not release the hold or authorize runs. That needs Task 2's supervisor rehearsal, the qualification at `G_Q` and Task 10's controller rehearsal.

1. **A self-authorized or substituted artifact used in gym-1.2.9.** Examples: a fabricated child of the import; payload files changed after the job with digests recomputed; a final manifest replaced or a `manifest-post.json` present; a symlinked, aliased, escaped or partial path; a registry made or edited inside a container; a smoke or qualification entry offered as a production input. Expected: refused before torch opens any bytes. Tests: Tasks 6, 7 and 9.
2. **The cap exceeded or under-counted.** Examples: simultaneous admissions; a missing or late manifest; a failed kill or removal; an orphan; a restart between registration and spawn; a final manifest with the container still present; parity and replacement jobs. Expected: the launch invariants hold, an orphan keeps its exposure, an overrun is charged as measured and sets `cap_reached`. Tests: Tasks 1–2.
3. **A fault-censored run, or a wrong batch, shaping an update.** Examples: rows of a truncated run; another revision's, round's or parent's chunks; a missing owned row; counters that jump without a settled win. Expected: masked or refused. Tests: Tasks 5, 7 and 8.
4. **The gate passing on incomplete or misowned data.** Examples: a duplicate victory; a missing loss; a fight of another chunk; no Act 1 boss entrants; the previous policy's arm presented as the candidate. Expected: refused, or FAIL. Tests: Task 9.
5. **A misread boss row edited instead of stopped.** Expected: STOP and no initialisation. Tests: Task 3.
6. **The historical gym-1.2.4 PG route broken.** Expected: `--rollouts` still works there. Tests: Task 7.

---

### Task 1: Budget ledger and admission invariants

**Files:**
- Create: `scripts/neural/cpu_budget.py` (the ledger part)
- Test: `tests/unit/test_cpu_budget.py`

**Interfaces** (stdlib):
- **`Ledger.open(path: Path, *, cap_core_h: float = 700.0) -> Ledger`.**
  - It is a context manager holding `fcntl.flock` on the stable `<dir>/budget.lock` (never on the replaced file).
  - It reads `budget.json` (schema `spire-learn-run-search-budget-v2`). The header pins the profile path, root and authority text for argv rendering.
  - `commit()` writes a temporary file, fsyncs it, calls `os.replace`, then fsyncs the directory.
- **`job_bound(cpus: float, timeout_s: float) -> float`** returns `cpus × (timeout_s + 300)` CPU-s (RS-C2).
- **`measured_charge(cpus, started, ended, last_poll, absent_at) -> float | None`**: the last persisted cgroup poll plus the unobserved tail × cpus; or elapsed × cpus from the runner manifests; `None` when neither is available (the caller then charges `bound`). Never clamped.
- **Ledger methods** (each raises `BudgetRefused` on a refusal and commits on success):
  - `admit_lane(name, reservation_core_h)`;
  - `start_job(lane, job_id, cpus, timeout_s)`: books `running` with exposure `bound`;
  - `end_job(lane, job_id, charge_cpu_s, status)`: called only after absence is proven; a charge above the job's bound sets `cap_reached`;
  - `close_lane(name)`;
  - `clear_halt(reason)`: removes `HALT` and logs the reason with a timestamp.
- **The invariants** (spec §8):
  - (i) `Σ reconciled + Σ running exposures + new bound ≤ cap`;
  - (ii) at most 2 jobs that are running or orphaned;
  - (iii) `lane reconciled + lane running exposures + new bound ≤ lane reservation`;
  - (iv) admission: `committed + reservation ≤ cap`;
  - (v) a lane closes only when none of its jobs is running, orphaned or unreconciled;
  - (vi) `HALT` or `cap_reached` refuses every start and admission.

- [ ] **Step 1: Failing tests.**
  - `test_job_bound_uses_300s_tail`: (8, 600) → 7,200 CPU-s.
  - `test_measured_charge_rules`: polled, unpolled and neither (→ `None`).
  - `test_overrun_charged_unclamped_sets_cap_reached`: a charge of bound + 50 is stored as is, and the next `admit_lane` and `start_job` are refused.
  - `test_admit_refuses_over_cap`, with cap 700: a closed lane of 600, then 101 → refused and 100 → admitted.
  - `test_start_refuses_global_and_lane_bounds`.
  - `test_two_slot_limit_counts_orphans`.
  - `test_lane_throttles_to_one_near_reservation`.
  - `test_reservation_held_until_reconciled`.
  - `test_halt_refuses_everything_until_clear_halt`: `clear_halt` without a reason is refused; with one it is logged.
  - `test_simultaneous_admissions`: two processes race through `multiprocessing` on one ledger with room for one → exactly one is admitted.
  - `test_atomic_replace_keeps_lock_inode`.
- [ ] **Step 2:** Run `tests.unit.test_cpu_budget`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit `feat: run-search budget ledger with RS-C2 bounds and hard-cap admission`.

### Task 2: Runner supervisor, job records and rehearsal

**Files:**
- Modify: `scripts/neural/cpu_budget.py` (the `run`, `recover`, `status`, `lane`, `clear-halt` commands; host job records)
- Create: `tests/fixtures/run-search/fake_runner.py` (a stand-in for `runtime_container.py`: it writes `manifest.json`, sleeps, fails, leaves a container, writes `manifest-post.json` or `manifest-final.json` on demand)
- Test: `tests/unit/test_cpu_budget_supervisor.py`

**Interfaces:**
- Consumes: Task 1 `Ledger`.
- Produces:
  - **Job records.** `state/jobs/<job_id>.json` (schema `spire-learn-run-search-job-v1`), written atomically per spec §1: `job_id`, `lane`, `kind`, the entry, the rendered runner argv and entry argv, the job directory and entry output path, `expect` (parent SHA, batch seq, config SHA, round, purpose), and the revision. The end block adds the process exit, the `manifest-final.json` SHA and `exit_status`, whether `manifest-post.json` exists, the start and end learner identity, `container_removed`, absence proof time, the charge, and a digest of every file under the entry output path read from the job directory.
  - **`render_argv(header, kind, lane, job_id, cpus, timeout, entry, env, entry_args) -> list[str]`.** The full wrapper argv: `--profile`, `--root`, `--authority`, `--entry`, `--output`, `--cpus`, `--memory` (24g for gameplay, updates, init and checks; 8g for `gated-selector`), `--timeout`, `--env`, then `--` and the entry args. A `gated-selector` also gets `--env SPIRE_LEARN_RUN_NATIVE_INTEGRATION=1` and `--run-id <job_id> --ledger <canonical sample ledger> --evidence <job dir>/evidence`. Callers cannot pass any of the rendered flags.
  - **`run`.** Registers the job (record, then `start_job`) before spawning. Reads `container_name` from `<job dir>/manifest.json` (it must name this job's directory) within 60 s, resolves it to an ID with `docker inspect`, and persists the ID and the deadline `start + timeout + 300`. Polls `cpu.stat` every 5 s, persisting each poll. Past the deadline: `docker kill <id>`, then `docker rm -f <id>`. Ends only when `docker inspect <id>` reports absence; then writes the end block and calls `end_job`. Exits 0 only on the full success contract (process exit 0, final `exit_status` 0, no `manifest-post.json`, learner clean with `learner_changed: false`).
  - **HALT** on: a failed cgroup read of a running owned job; a failed kill or removal; a manifest naming another job; no manifest after 60 s; an unowned `spire-learn-runtime-*` container; a lane at its reservation. Live jobs continue to their deadlines and are reconciled.
  - **`recover`.** Re-adopts running owned containers with their deadlines. Reconciles finished ones once absent. Closes at 0 a job registered but never spawned (no manifest and no unowned runtime container). HALTs on anything ambiguous.
  - **`lane --spec FILE`.** Runs a JSON list of jobs (id, kind, cpus, timeout, entry, args, expect) serially, or two at a time where the invariants allow. One replacement job named in the spec per round lane; a second failure writes `HALT`.
  - **`clear-halt --reason TEXT`.**
  - The I/O (`docker`, the cgroup root, the clock, sleep, process spawn) is injectable.

- [ ] **Step 1: Failing tests** (fake runner, injected docker and cgroup).
  - `test_job_record_written_and_booked_before_spawn`.
  - `test_render_argv_full_wrapper`: every kind renders `--profile`, `--root`, `--authority`, `--memory` and its fixed flags; a gated selector gets `--run-id`, `--ledger`, `--evidence` and the integration env; a caller-supplied `--output` or `--cpus` is refused.
  - `test_missing_manifest_halts_and_holds_exposure`.
  - `test_delayed_start_within_window`.
  - `test_wrong_container_name_halts`.
  - `test_deadline_kill_by_id`: a container that outlives its deadline is killed and removed by ID, and its slot is released only after `inspect` reports absence.
  - `test_orphan_keeps_slot_and_exposure`: `docker rm` fails and the container stays present → HALT; the slot and the full bound stay booked; a third job is refused even after HALT is cleared, until absence is proven.
  - `test_failed_kill_or_removal_halts`.
  - `test_final_manifest_with_container_present_stays_unreconciled`: `container_removed: false` → no charge, no slot release.
  - `test_manifest_post_present_is_failure`: process exit 0 and final `exit_status` 0 with `manifest-post.json` → the job is recorded as failed.
  - `test_overrun_charged_as_measured`: polls exceed the bound → the charge exceeds the bound and `cap_reached` is set.
  - `test_restart_between_registration_and_spawn`: `recover` closes the never-spawned job at 0; with an unowned runtime container present it HALTs instead.
  - `test_halt_with_live_job`: HALT is written while a job runs; the job reaches its deadline and is reconciled; new launches stay refused until `clear-halt --reason`.
  - `test_monitor_restart_readopts_and_reconciles`.
  - `test_parity_and_replacement_jobs_owned_separately`: jobs `c-000` … `c-063` and `c-064` each have their own directory and record.
  - `test_output_digests_from_job_dir`: the end block digests every file under the entry output path.
  - `test_rehearsal_small_cap`: through the real `run` path with the fake runner, a 1 core-h cap and 4 lanes of short jobs. The ledger never exceeds the cap, the fifth lane is refused, and `status` reconciles to the sum of the charges.
- [ ] **Step 2:** Run the module. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then full host discovery. Expected: PASS.
- [ ] **Step 5:** Commit `feat: run-search supervisor as the launch authority, with host job records`.

### Task 3: Act-boss row check (`spire_learn-xxc.4`)

**Files:**
- Create: `scripts/neural/boss_rows_check.py`
- Test: `tests/unit/test_boss_rows_check.py`

**Interfaces:**
- **`expert_rows(round0_summary: Path, expected_summary_sha256: str = R0SHA) -> dict[str, int]`.** It verifies the summary file's SHA. It reads `provenance.expert` and `hashes.expert_dataset_sha256`, verifies the expert file against that hash, and counts the rows with `split == "train"` and `state.act == 2`, by `state.boss`. Any mismatch or missing file raises `CheckStop`.
- **`live_mapping(chunk_dirs, vocab) -> dict[str, dict]`.** For each Act 2 `policy_decisions` row: its `record.boss` must equal its run's `act_bosses["2"]` (otherwise `CheckStop("mapping")`), and it records `encode(vocab, record, options, type)["boss_id"]`. It returns, per boss, the row count and the set of encoded IDs.
- **`verdict(expert, live, vocab, bosses=("champ", "collector"), min_rows=100) -> dict`.** It raises `CheckStop` if a boss has no live rows, or if any encoded ID differs from `vocab.boss_id(boss)`, is `UNKNOWN_ID`, or is the `boss_unknown` ID. Otherwise it returns `TRAINED` or `UNTRAINED` by `min_rows`, naming the rows. Distances are a CLI diagnostic only.
- **CLI.** `--policy DIR --policy-sha SHA --round0-summary FILE --rollouts DIR... --out FILE`. Exit codes: 0 TRAINED, 5 UNTRAINED, 6 STOP, 2 input error. Torch is imported only to read `bosses.weight`.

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
- [ ] **Step 6 (controller, at this merge, booked).** Admit lane `boss-check` (2.5). `cpu_budget.py run --lane boss-check --job check --kind check --cpus 2 --timeout 3600 -- --entry boss_rows_check.py -- --policy $P --policy-sha $PSHA --round0-summary $A/run-decisions/s2-round0/train/summary.json --rollouts $(echo $A/full-run/gym-1.2.9/stage2-r40/chunk-{0..15}/run) --out <job dir>/check.json`. The job record is kept; `admit-init` binds it later.
  - TRAINED, as expected: Task 3b is skipped.
  - UNTRAINED: do Task 3b before Task 10; its run is in Task 11.
  - STOP: hold for the user.

### Task 3b (conditional: UNTRAINED only; Ruled, #5a): `boss-init` code

**Files:**
- Create: `scripts/neural/boss_row_init_entry.py`
- Modify: `src/spire_learn/neural/run_policy_repair.py`, `scripts/neural/native_registry.py` (`admit-init`, after Task 6)
- Test: `tests/neural/test_run_policy_repair.py` (`--run-policy-repair`), `tests/unit/test_native_registry.py`

**Interfaces:**
- **`init_boss_rows(parent_dir, parent_sha256, bosses, *, source="bronze_automaton", expected_epoch) -> tuple[model, FeatureVocab]`.** Only the named rows change.
- **The entry** writes `<job dir>/policy` with writer `boss_row_init`, `round = 8`, parent and reference `PSHA`, through `publish_directory` with a `native` block.
- **`admit-init --job J --boss-check-job C`** (spec §2). It requires: job `J` of kind `boss-init` at `G_RUN` with runner success and digests; job `C` of kind `check` with runner success, its `check.json` digest, verdict UNTRAINED, and the rows named equal to the rows `J` changed; parent `PSHA`.

- [ ] **Step 1: Failing tests.**
  - `test_init_copies_source_row`.
  - `test_init_scores_identical_elsewhere`: 50 records with other bosses give bit-identical logits.
  - `test_init_refuses_unknown_boss_name`.
  - `test_admit_init_refuses_trained_or_stop_check`, `test_admit_init_refuses_row_mismatch`, `test_admit_init_refuses_failed_job`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun; the gated `--run-policy-repair` run is booked in lane `t3b-tests` (5). Expected: PASS.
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
- **`TRAINING_HOLDS: Mapping[str, frozenset[str]]`**, keys `pg`, `emerald_repair`, `round0_clone` and `v3_imitation`, each `{"gym-1.2.9"}`. `TRAINING_HOLD_EPOCHS` is their union. `PG_HOLD_EPOCHS is TRAINING_HOLDS["pg"]`.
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
- **The limit.** Refused when `censored > 0.02 × scheduled`. A batch with no eligible rows is refused.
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
- [ ] **Step 2:** Run the host module. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun the host module; then the booked gated `--run-policy-pg` run in lane `pre-gated` (admitted once, 6 core-h, shared with Tasks 6 and 7). Expected: PASS.
- [ ] **Step 5:** Commit `feat: Ruling 2 truncation contract for PG rollouts`.

### Task 6: Native registry, job-bound admission and verified-byte loading (`spire_learn-mcl`, part 1)

**Files:**
- Create: `scripts/neural/native_registry.py` (host CLI)
- Modify:
  - `src/spire_learn/neural/epoch_import.py`;
  - `src/spire_learn/neural/run_policy.py` (`save_run_policy_v4`, `_load_run_policy`, new `_load_run_policy_bytes`);
  - `src/spire_learn/neural/stage2_player.py` (`stage2_summary`).
- Test: `tests/unit/test_native_registry.py`, `tests/unit/test_epoch_import.py`, `tests/neural/test_run_policy_v4.py`

**Interfaces:**
- **Registry.** JSON lines `{seq, prev_sha256, kind, purpose, path, digests, job_record_sha256, inputs, ...}` at the path in the constants; line 1's `prev_sha256` is 64 zeros. `native_registry.py` is the only writer: under the lock, by atomic replace.
- **`epoch_import.registry_entries(epoch) -> tuple[dict, ...]`.** It verifies the chain. It refuses a symlink at any component from the repository root to the registry file. Inside a runner (`SPIRE_LEARN_RUNNER_OUTPUT` set), it also refuses a registry file that is writable, or one under the runner output.
- **`epoch_import.read_verified_run_policy(path, *, expected_epoch, purpose) -> VerifiedPolicyFiles`** (summary, config, vocab and checkpoint bytes, each read once).
  - **Path.** Repository-relative after resolution; no `..`, no symlink component, no `.partial-` component; each file regular.
  - **Accepted.** A pinned import (receipt rules, as today); or an admitted `run-policy` or `boss-init` entry whose `path` and digests equal the bytes read, with a parent chain through admitted entries to `PINNED_IMPORTS["stage2-policy"]`, at depth ≤ 32 and no cycle.
  - `purpose="resume"` is refused, as in `require_loadable`, which delegates to it.
- **One snapshot.** `stage2_summary(spec)` checks the caller's `sha=` pin against `files.summary`. The player builds its model with `_load_run_policy_bytes(files)` (`torch.load(io.BytesIO(...))`). Nothing reopens the directory.
- **`epoch_import.publish_directory(dest, build) -> None`**: partial, fsync, no-replace rename, parent fsync. `_build` reuses it.
- **`save_run_policy_v4(..., native: Mapping | None = None)`** publishes through it, and refuses when the epoch is in `REGISTRY_EPOCHS` and `native is None`.
- **`native_registry.py admit-policy --job J --batch-seq N --config-sha SHA --purpose P --g-run SHA`.** On the host, under the lock, it loads job record `J` and requires (spec §1):
  - kind `pg-update` (or `qual-pg` for purpose `qualification`) and the expected entry;
  - argv equal to `render_argv` of the recorded inputs;
  - runner success (process exit 0, final `exit_status` 0, no `manifest-post.json`, learner clean and unchanged, revision = `--g-run`);
  - the policy path equal to the job's designated output;
  - current bytes equal to the job record's digests;
  - the summary's parent admitted (or a base role), reference `PSHA`, inputs naming batch `N` and the config SHA; batch `N`'s purpose equal to `P`.

  It appends `{kind: "run-policy", purpose, path, digests, job_record_sha256, parent_sha256, depth, round, reward}`.
- **`verify --registry R`** checks the chain.

- [ ] **Step 1: Failing tests.**
  - `test_fabricated_child_of_import_refused`: a native block pointing at the real import, with no entry.
  - `test_payload_changed_with_recomputed_summary_hashes_refused`.
  - `test_admit_refuses_substituted_output`: bytes changed after the job ended → refused.
  - `test_admit_refuses_replaced_final_manifest_or_manifest_post`: a final manifest whose SHA differs from the record, or a present `manifest-post.json` → refused.
  - `test_admit_refuses_failed_dirty_or_foreign_runner`: process exit 1; `learner_changed: true`; another revision.
  - `test_admit_refuses_argv_or_output_mismatch`: an output path other than the job's designated one; argv not equal to the rendering.
  - `test_admit_refuses_missing_job_record`.
  - `test_admit_refuses_unadmitted_parent`.
  - `test_symlinked_component_or_file_refused`, including a symlinked ancestor of the registry.
  - `test_path_alias_refused`: `a/./b`, `a/../a/b` and a trailing-slash alias.
  - `test_escaped_path_refused`.
  - `test_partial_directory_refused`.
  - `test_registry_chain_tamper_refused`.
  - `test_registry_cycle_and_over_depth_refused`.
  - `test_registry_writable_in_runner_refused`.
  - `test_registry_outside_writable_tree`: the registry path is not under `artifacts/development/neural-combat`, and `runtime_container._output_path` refuses it and every ancestor.
  - `test_qualification_or_smoke_entry_not_a_production_parent`.
  - `test_resume_refused`.
  - `test_publish_directory_removes_partial_on_failure`.
  - `test_save_refuses_registry_epoch_without_native`.
  - `test_combat_checkpoints_stay_receipt_only`.
  - Container (`--run-policy-v4`): `test_caller_pin_and_torch_use_one_snapshot`: the directory is swapped after verification; the pin check and the loaded weights both use the verified bytes.
- [ ] **Step 2:** Run the host modules. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then discovery; then the booked gated `--run-policy-v4` run in lane `pre-gated`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: job-bound native admission registry and verified-byte run-policy loading`.

### Task 7: Admitted batches, PG lineage, the legacy route and the qualification (`spire_learn-mcl`, part 2)

**Files:**
- Modify:
  - `scripts/neural/native_registry.py` (`admit-batch`);
  - `src/spire_learn/neural/run_policy_pg.py`;
  - `scripts/neural/run_policy_pg_entry.py`.
- Create: `scripts/neural/run_search_qual_entry.py`; `scripts/neural/run_search_qual.py` (the host orchestration of the four qualification jobs).
- Test: `tests/unit/test_native_registry.py`, `tests/unit/test_run_policy_pg_entry.py`, `tests/unit/test_run_policy_pg_rows.py`, `tests/unit/test_run_search_qual.py`

**Interfaces:**
- **`admit-batch --purpose P --round K --parent-sha S --scheduled FIRST:COUNT --search-identity FILE|none --jobs J... [--replaces J_OLD=J_NEW] --g-run SHA`.** It runs the spec §3 checks except the counters (Task 8):
  - each job is a `rollout-chunk` (or `qual-rollout`) with runner success at `--g-run`, argv equal to the rendering, and the designated output;
  - the jobs' `--runs` ranges tile `FIRST:COUNT` exactly, with `J_OLD` excluded and `J_NEW` covering its range;
  - per chunk and completeness checks as in spec §3;
  - `--search-identity` is a JSON file of the six `SEARCH_PROVENANCE` values, checked against `SCFG`.

  It appends `{kind: "batch", purpose, round, parent_sha256, search_identity, scheduled, jobs, digests, job_record_sha256s}`.
- **`load_admitted_batch(batch, *, round, parent_sha256, search_identity, expected_epoch, combat_checkpoint_sha256) -> RolloutRows`.** It compares the batch entry's round, parent, search identity, epoch and checkpoint with the requested values before reading. It then reads each file once, hashes those bytes, refuses a mismatch with the admitted digest, and parses the same bytes. `RolloutRows` gains `batch_seq` and `search_identity`.
- **`REGISTRY_EPOCHS = frozenset({"gym-1.2.9"})`; `PG_REFERENCES = {"gym-1.2.9": PSHA}`.**
- **`check_lineage(*, epoch, round, parent_summary, parent_sha, parent_round, ref_sha, ref_round, base_roles)`.** Per spec §1. `base_roles` is `{PSHA, admitted boss-init SHA}`. The historical round-0 branch is unchanged.
- **The entry (N1).** In a `REGISTRY_EPOCHS` epoch, `run_policy_pg_entry.py` requires `--batch-seq N` and refuses `--rollouts`. In any other epoch it keeps `--rollouts`, `load_rollout_rows` and the round-0 lineage unchanged, and refuses `--batch-seq`. The legacy loader keeps its epoch check.
- **`run_search_qual_entry.py`.** It wraps the PG entry, lifting the `pg` hold in-process only when the batch's purpose is `qualification` and the output is under `$A/run-search-qual/`. Anything else exits 2.
- **`run_search_qual.py --g-q SHA`** (host). It runs the spec §1 qualification as four booked jobs in lane `native-qual`, with `admit-batch` and `admit-policy` (purpose `qualification`) between them, and checks each step's expected exit and refusal. It writes `$A/run-search-qual/report.json`.

- [ ] **Step 1: Failing tests.**
  - `test_batch_refuses_mixed_revision`.
  - `test_batch_refuses_failed_runner_or_manifest_post`.
  - `test_batch_refuses_unscheduled_seed_or_gap_or_overlap`.
  - `test_batch_refuses_missing_or_swapped_rows`.
  - `test_batch_refuses_teacher_mismatch`.
  - `test_batch_refuses_search_in_stage_a`.
  - `test_batch_replacement_accounting`.
  - `test_load_binds_batch_before_reading`: a coherent batch of the wrong round, the wrong parent or the wrong search identity is refused before any file is opened.
  - `test_loader_refuses_digest_change`.
  - `test_pg_lineage_gym_129`: accepted are the reference `PSHA` at round 8, the parent being the reference at round 9, and an admitted child at round 10. Refused are another reference, another recorded reference, and `parent_round ≥ round`.
  - `test_pg_lineage_boss_init_parent`.
  - `test_pg_lineage_gym_124_unchanged`.
  - `test_entry_registry_epoch_requires_batch_seq_and_refuses_rollouts`.
  - `test_entry_gym_124_keeps_rollouts`: the CLI with `--rollouts` on gym-1.2.4 fixtures reaches `pg_update` with the legacy rows; `--batch-seq` there exits 2.
  - `test_legacy_loader_refuses_gym_129_chunks`.
  - `test_qual_entry_scope`: a production batch, or an output outside `$A/run-search-qual/`, exits 2.
  - `test_qual_orchestration_with_fake_runner`: the four jobs, the two admissions in order, the pre-admission refusal expected, a failure at any step reported as STOP.
- [ ] **Step 2:** Run the host modules. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then discovery; then the booked gated `--run-policy-pg` run in lane `pre-gated` (the existing test, on the legacy route). Expected: PASS.
- [ ] **Step 5:** Commit `feat: job-bound rollout batches, gym-1.2.9 PG lineage, legacy route kept, native qualification`.
- [ ] **Step 6 (controller, at `G_Q` = this merge).** Admit lane `native-qual` (4). `python3.12 $G/scripts/neural/run_search_qual.py --g-q <merge sha>`. Any failure is a STOP before Task 10.

### Task 8: Win counters and the A2 reward

**Files:**
- Modify:
  - `scripts/neural/full_run_entry.py`;
  - `scripts/neural/native_registry.py` (counter reconciliation in `admit-batch`);
  - `src/spire_learn/neural/run_policy_pg.py`;
  - `scripts/neural/run_policy_pg_entry.py`.
- Test: `tests/unit/test_full_run_returns.py`, `tests/unit/test_run_policy_pg_rows.py`, `tests/unit/test_native_registry.py`

**Interfaces:**
- **Run rows** gain `elites_won`, `bosses_won` and `bonus_fights: [{case_id, kind, settled_before}]` (spec §3). A fight counts on `victory` with `kind` `elite` or `boss` (Ruled, #3). `settled_before` is the `decisions` count when `finish_fight` ran, including the terminal finish.
- **Decision rows**, virtual rows included, gain `elites_won_before` and `bosses_won_before`.
- **`PgConfig.reward: str = "floors"`** and `REWARD_VARIANTS`.
- **The checks** (loader and `admit-batch`): each row's counts equal the `bonus_fights` with `settled_before ≤ row.decision`, by kind; `bonus_fights` equals the run's `fights.jsonl` victories of kind elite or boss by `case_id` and `kind`; totals equal `len(bonus_fights)` by kind. Under `floors+wins-v1` the counters are required; under `floors` they are not read.
- **Output provenance** records `reward`. The variant lineage waives only the base roles.

- [ ] **Step 1: Failing tests.**
  - `test_counters_follow_settled_wins`: hallway win, decision, elite win, decision, elite escape, decision, boss win, decision → `(0,0)`, `(1,0)`, `(1,0)`, `(1,1)`, with totals `(1,1)`.
  - `test_adjacent_act3_bosses_jump_two`: two boss wins with no decision between them → a valid jump of 2, accepted by the loader and `admit-batch`.
  - `test_heart_and_shield_spear`.
  - `test_terminal_win_counted`: `settled_before` equals the final `decisions`.
  - `test_virtual_rows_carry_counters`.
  - `test_escaped_and_censored_not_counted`.
  - `test_floors_targets_unchanged`: compares targets, not file digests.
  - `test_wins_v1_return`: `episode_return` 20, `return_before` [0, 10], elites 2 with before [0, 1], bosses 1 with before [0, 1] → targets [34, 12].
  - `test_counter_jump_without_settled_win_refused`, `test_counter_decrease_refused`.
  - `test_bonus_fights_mismatch_with_fights_refused`.
  - `test_missing_owned_row_refused`: a run whose policy-row count is short of its `policy:*` rule counts.
  - `test_variant_lineage`: A1 config on an A2 parent → refused; base roles accepted.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then discovery. Expected: PASS.
- [ ] **Step 5:** Commit `feat: public-node win counters with settled boundaries and the floors+wins-v1 PG return`.

### Task 9: Admitted arms, gates RUN-SEARCH and RUN-SEARCH-FINAL, pinned round acceptance

**Files:**
- Modify: `scripts/neural/run_gates.py`, `scripts/neural/native_registry.py` (`admit-arm`)
- Test: `tests/unit/test_run_gates.py`, `tests/unit/test_native_registry.py`

**Interfaces:**
- **`admit-arm --panel P --policy-sha S --search-identity FILE|none --jobs J... --g-run SHA`** (spec §6): `selection-chunk` or `final-chunk` jobs with runner success at `--g-run`, argv equal to the rendering, designated outputs, digests from the records, jobs covering exactly the panel's scheduled indices, and each chunk's `stage2.policy_summary_sha256 == S`. It appends `{kind: "arm", purpose: "production", panel, policy_sha256, policy_round, search_identity, jobs, digests}`.
- **`load_admitted_arm(registry, seq, *, panel, policy_sha) -> ArmEvidence`.** It verifies the chain, rereads each chunk's `summary.json`, `runs.jsonl` and `fights.jsonl` once, refuses a digest mismatch, and applies the spec §6 completeness rules.
- **`pair`** gains `--registry R --a-arm SEQ --b-arm SEQ` as the alternative to `--a/--b`. They are required for the new modes; with them, any gate (S2-ROUND for `boss-init` included) reads only admitted arms.
- **Constants.** `RUN_SEARCH`, `RUN_SEARCH_FINAL`; `RUN_SEARCH_PINS = ("checkpoint", "a_policy_sha", "b_policy_sha", "search_config_sha", "alpha")`, `alpha` in `("0.025", "0.05")`; `RUN_SEARCH_FINAL_PINS` without `alpha`; thresholds 1.0, 13 and 0.53; `GATE_PANEL = {RUN_SEARCH: ("selection-256", R3_SEED, 256), RUN_SEARCH_FINAL: ("final-512", S2_FINAL_SEED, 512)}`, consulted only for these modes.
- **Dispatch.** `_refuse_search` is skipped for BOSS-SEARCH (as today) and the two new modes. BOSS-SEARCH keeps `_check_search`; the new modes use `_check_search_both(arms, sha)`.
- **Final mode.** Paired with `--b-arm` and `--b-policy-sha`; one-arm with neither; exactly one is exit 2.
- **`compare_floor_signs`, `act1_boss`, `act2_bosses`** and the verdict as in spec §6, with the #2b STOP.
- **`stage2-round`** gains `--registry`, `--candidate-arm`, `--previous-arm`, `--round0-arm`, `--candidate-sha` and `--candidate-round`. With them, each arm is an admitted arm whose policy SHA equals its pin, the candidate's `policy_round` matches, and the candidate arm differs from the previous arm. Without them, the behaviour is unchanged.

- [ ] **Step 1: Failing tests** (256- and 512-run fixture arms, admitted into a temporary registry, run through the `main()` CLI).
  - `test_run_search_pass`: +1.2, 60/20, Act 3 13, Act 1 boss 53/100 → exit 0.
  - `test_run_search_each_criterion_fails`: 0.99; Act 3 12; 52/100; 40/22 (p = 0.030) at 0.025 → exit 5. The last gives exit 0 at 0.05.
  - `test_heart_does_not_break_floor_ties`.
  - `test_run_search_censor_stop_reports_both` → exit 6.
  - `test_input_errors` → exit 2: a mismatched search config, or one arm without search; a checkpoint or learner-revision difference; `--alpha 0.01`.
  - `test_final_mode_pins`: paired and one-arm pass; `--b-arm` without `--b-policy-sha`, and the reverse → exit 2.
  - `test_boss_search_unchanged`: the BOSS-SEARCH fixtures give the same verdicts, and `_check_search` still refuses search in arm b.
  - `test_arm_coherent_substitution_refused`: an arm entry for policy X offered with pin Y; chunk bytes swapped for another arm's coherent chunks; a forged entry outside the chain.
  - `test_admit_arm_refuses_manifest_post_or_failed_job`.
  - `test_admit_arm_refuses_incomplete_panel`.
  - `test_qualification_arm_refused`.
  - `test_fight_evidence_refusals`: a duplicate victory; a missing loss; a fight of another chunk; a malformed `case_id`; a bad `act_reached`.
  - `test_no_act1_entrants_fails`.
  - `test_stage2_round_admitted_pins`: the previous arm offered as the candidate, and a candidate arm whose policy SHA is not the pin, are refused.
  - `test_historical_gates_unchanged`: the existing suite passes untouched.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then discovery. Expected: PASS.
- [ ] **Step 5:** Commit `feat: admitted arms, RUN-SEARCH gates and pinned M1 round acceptance`.

### Task 10: Lift the PG hold, pin the configs, rehearse the controller

**Files:**
- Modify:
  - `src/spire_learn/neural/run_policy.py` (`TRAINING_HOLDS["pg"] = frozenset()`);
  - the "Training holds" caveat in `docs/neural-gym-1.2.9-rebaseline.md`;
  - the run-policy row in `docs/gym-repin.md`.
- Create:
  - `configs/neural/run-decisions/run-search-{a1,a2,b-floors,b-wins,smoke}.toml` (pinned PG settings plus `reward` and `rollout_runs`, below);
  - `scripts/neural/run_search_steps.py`: from the pinned constants and the persisted arm state, it emits each lane spec (job IDs, kinds, cpus, timeouts, entry args, `expect`), the admission and gate commands, and the transition for each exit code, per spec §6b.
- Test: `tests/unit/test_training_holds.py`, `tests/unit/test_run_search_steps.py`

| Config | `reward` | `rollout_runs` |
|---|---|---:|
| a1 | `floors` | 16384 |
| a2 | `floors+wins-v1` | 16384 |
| b-floors | `floors` | 8192 |
| b-wins | `floors+wins-v1` | 8192 |
| smoke | `floors+wins-v1` | 0 |

**Preconditions.** Tasks 1–9 (and 3b, if needed) have merged; the qualification at `G_Q` has passed.

- [ ] **Step 1: Failing tests.**
  - `test_only_pg_is_lifted`.
  - `test_run_search_configs`: every key except `reward` and `rollout_runs` equals the stage-2 config.
  - `test_steps_cover_every_branch`: the emitted specs reach every spec §6b branch in order (A pass with continuation PASS, FAIL and no candidate; one A arm with no candidate; two A FAILs leading to B; B unfunded; short B after round 1 and 2; final paired; final one-arm; each STOP), with fresh job IDs, replacement IDs, the spec §8 timeouts, and the arm-state tuple after each step.
  - `test_b_funding_formulas`: `R_B`, the round-1 check and the round-j check, at `T_B` 4,500 and reconciled 152: `c_B` 68.7 passes and 68.9 STOPs, and short B at round 2 and 3.
  - `test_controller_rehearsal`: executes the emitted A-FAIL→B and A-pass sequences against the fake runner and fixture outputs at a 1 core-h synthetic cap, with real admissions into a temporary registry. It reaches the gate and `final-512` commands, and the ledger stays within the cap.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rerun, then discovery. Expected: PASS.
- [ ] **Step 5:** Commit `feat: lift the gym-1.2.9 PG hold for RUN-SEARCH; arm configs and step generator`.
- [ ] **Step 6 (beads):** Close `1wl`, `5hx`, `mcl` and `xxc.3`. File a P3 bead, "native gym-1.2.9 combat-checkpoint acceptance".

### Task 11 (controller): `G_RUN`, checks, baseline arms, `boss-init` and the stage-A smoke (`xxc.5`)

- [ ] **Step 1: Set the revision.** `git -C $G checkout --detach <Task 10 merge>`; this is `G_RUN`. Every lane runs through `cpu_budget.py lane --spec <run_search_steps.py output>`; every admission passes `--g-run G_RUN`.
- [ ] **Step 2: Gated selectors** (lane `checks`, 6). `--run-policy-pg`, `--run-policy-v4`, `--run-policy-repair`, `--repin-129-gym` and `--repin-129-censor`, one job each, serial. Any failure is a STOP.
- [ ] **Step 3: Baseline arms.**
  - `r0-sel` (1.5): S1, argmax, `selection-256`, 32 × 8, `stage2:$P,sha=$PSHA`; then `admit-arm --panel selection-256 --policy-sha $PSHA --search-identity none`.
  - `base-search` (7.5): the same, plus `--search-player teacher:onemove-10x-v2 --teachers $G/configs/neural/search-teacher-gym-1.2.4/teachers-probe.json --search-kinds elite,boss`; then `admit-arm` with the search identity.
  - **Replay (P11).** Join both arms to `$A/full-run/gym-1.2.9/{s1,s1-search}/chunk-{0..31}/run` on the complete (index, seed) set. An `r0-sel` difference is a STOP; `base-search` differences are reported only.
- [ ] **Step 4 (UNTRAINED only): `boss-init`** (lane `boss-init`, 2.5), spec §2 steps 2–5: the write job; `admit-init --job <write> --boss-check-job check`; its 32 × 8 S1 selection and `admit-arm`; `pair --gate S2-ROUND --registry R --a-arm <its arm> --b-arm <r0-sel> --b-sha $PSHA`. PASS sets `P0`, `P0SHA` and the initial selection arm; anything else is a STOP (P16).
- [ ] **Step 5: Smoke A** (`smoke-a`, 4).
  1. One chunk: `--panel stage2-train --round 62 --runs 0:256 --seed 2026120201 --combat-player student:$S1 --noncombat-player stage2:$P0,sha=$P0SHA,sample=on --parallel 8`.
  2. STOP if `c_A` (reconciled CPU-s per run) > 4.4, at 6 of 256 censored runs, or if `provenance.checkpoint.sha256 ≠ S1CK`.
  3. `admit-batch --purpose smoke --round 62 --scheduled 0:256`, with its counter reconciliation.
  4. Smoke update: `--config run-search-smoke.toml --round 62 --batch-seq <seq>`; `admit-policy --purpose smoke`.
  5. Play 8 runs with `--panel smoke --runs 0:8` and `stage2:<smoke policy>,sha=…`; it must exit 0.
- [ ] **Step 6: Ledger lines.** Record `c_A`, the censor rates, the replay result and the smoke PgReport. Close `xxc.5` (and `xxc.4` with the verdict).

### Task 12 (controller): stage A (`xxc.6`)

The arm state is `state/<arm>.json` = `{policy_path, policy_sha, policy_round, sel_arm_seq, accepted_in_stage}`, replaced whole on each change (spec §6b). Both arms start at `(P0, P0SHA, 8, <r0-sel or boss-init arm>, false)`.

- [ ] **Step 1: Round 9, shared** (#5b). Lane `r9` (23), jobs `c-000`…`c-063`, at most 2 concurrent, each `--panel stage2-train --round 9 --runs $((256*i)):256 … stage2:$P0,sha=$P0SHA,sample=on`. Censored runs are checked at every chunk boundary; the 328th is a STOP (P15). The replacement is `c-064` (`--runs 16384:256`, named in the lane spec). Then `admit-batch --purpose production --round 9 --parent-sha $P0SHA --scheduled 0:16384 --search-identity none`.
- [ ] **Step 2: For each arm (A1, A2), for k = 9…12.** The two arms run as parallel lanes from k = 10.
  1. **Rollouts.** k > 9 only: lane `<arm>-r$k` (23), as Step 1 from the arm state's policy, then `admit-batch`.
  2. **Update.** Lane `<arm>-u$k` (4), kind `pg-update`, timeout 1,200: `run_policy_pg_entry.py --parent <state policy> --reference $P --batch-seq <seq> --config run-search-<arm>.toml --round $k --combat-checkpoint $S1CK --output <job dir>/policy`; then `admit-policy`. Exit 1 is a STOP.
  3. **Selection.** Lane `<arm>-s$k` (1.5): 32 × 8 S1, argmax; then `admit-arm`.
  4. **Acceptance.** `run_gates.py stage2-round --registry R --candidate-arm <seq> --candidate-sha <sha> --candidate-round $k --previous-arm <state sel_arm_seq> --previous-sha <state sha> --round0-arm <r0-sel seq> --round0-sha $PSHA --out …`. Exit 0 replaces the state with this round's tuple and `accepted_in_stage = true`; exit 5 discards the round; exit 6 or 2 is a STOP.
  5. **Ledger line.** The PgReport, censor rates, truncations, rollout floors, boss clears, Act 3, selection floors, the verdict and the reconciled CPU.
- [ ] **Step 3:** After k = 12, an arm with `accepted_in_stage == false` is "FAIL, no candidate" (its #1e mean is the baseline's); otherwise its state is the candidate.

### Task 13 (controller): stage-A gates

- [ ] **Step 1:** For each arm with a candidate: lane `<arm>-gate` (7.5), 32 × 8 with the search flags; then `admit-arm` with the search identity.
- [ ] **Step 2:** `run_gates.py pair --gate RUN-SEARCH --registry R --a-arm <gate seq> --b-arm <base-search seq> --checkpoint $S1CK --a-policy-sha <sha> --b-policy-sha $PSHA --search-config-sha $SCFG --alpha 0.025 --out $FR/gates/<arm>.json`.
- [ ] **Step 3: Branch** (spec §6b).
  - Any STOP or exit 2: hold, with no B and no final (#1d).
  - One PASS: Task 14 with that arm. Two PASSes: the higher gate mean floors; a tie goes to A1.
  - Two FAILs (either may be "no candidate"): Task 15. B's return follows the higher gate mean floors, a no-candidate arm counting the baseline's mean (#1e); a tie goes to `b-floors`.

### Task 14 (controller, conditional): continuation (#1c)

- [ ] **Step 1:** Start from the passing candidate's state, whose `sel_arm_seq` is the selection arm of its accepted round, with `accepted_in_stage = false`. Run Task 12 Step 2 for k = 13…16 with the arm's config; all 4 rounds are played.
- [ ] **Step 2:** No accepted round: the M1 result is the stage-A candidate. Otherwise play its gate arm, `admit-arm`, then `pair --gate RUN-SEARCH --registry R --a-arm <it> --b-arm <the stage-A candidate's gate arm> --b-policy-sha <stage-A candidate sha> … --alpha 0.025`. PASS: the result is the continuation candidate. FAIL: the stage-A candidate. STOP or exit 2: hold, with no final.
- [ ] **Step 3:** Any result is a recommendation (#1f). Go to Task 16.

### Task 15 (controller, conditional): stage B

- [ ] **Step 1: Smoke B** (`smoke-b`, 11; timeout 4,500 s). One chunk at `--round 61 --runs 0:256`, with the search flags, from `P0`.
  - Write `search-identity.json` from its six `search_*` provenance values; check `search_config_sha256 == SCFG`.
  - `admit-batch --purpose smoke --round 61 --scheduled 0:256 --search-identity search-identity.json` as a check.
  - Abandon if `c_B` > 90. STOP at 6 censored runs.
  - Fix `T_B = ceil(2 × w_B / 300) × 300`, `bound_B = 8 × (T_B + 300) / 3600`, and `R_B(c) = max(1.1 × 8192 × c, 8448 × c + 3600 × bound_B) / 3600` (spec §5).
- [ ] **Step 2: Funded-path check, round 1** (#4a, RS-C1). With `U = 4` and `F = 20`: require `reconciled + 3 × (R_B(c_B) + U) + F ≤ 700`. Otherwise STOP: report stage A and ask the user (a budget STOP, so no final).
- [ ] **Step 3: For k = 9, 10, 11** (rounds j = 1, 2, 3).
  - For j ≥ 2: require `reconciled + (4 − j) × (R_B(c_meas) + U) + F ≤ 700`, with `c_meas` the reconciled B rollout CPU ÷ completed B rollout runs. If it fails, go to Step 4 with "short B" on round j − 1.
  - Admit lane `b-r$k` with reservation `R_B(c)` and run it with the search flags, timeout `T_B`. At every chunk boundary, abandon on cumulative CPU-s per completed run > 90, and STOP at the 164th censored run.
  - `admit-batch --purpose production --round $k --parent-sha <state sha> --scheduled 0:8192 --search-identity search-identity.json`.
  - Update (lane `b-u$k`, 2.5; timeout 600) with `run-search-b-<variant>.toml`, then `admit-policy`. The state becomes this round's policy (#1b).
  - Play and admit the diagnostic S1 selection (lane `b-s$k`, 1.5), flagged, with no acceptance.
- [ ] **Step 4: Gate.** As Task 13, with `--alpha 0.05`, on round 3 or the short-B round. PASS: the result is the B candidate, a recommendation with no continuation (#1f). FAIL: M1 closes; the next project is self-play, waiting on `spire-5ir`. STOP or exit 2: hold. Then Task 16 unless held.

### Task 16: `final-512`, the results doc and beads (`xxc.7`)

- [ ] **Step 1: `final-512`** (#4b, #4c), unless M1 ended in a budget, abandon or fault STOP.
  - **The candidate:** the M1 result; or, if every gate failed, the gated candidate with the highest gate mean floors (a tie goes to the later stage, then to A1, P18); none if nothing was gated.
  - **Lanes.** `final-cand` (12.5) is admitted up front and plays 64 × 8 with `--panel final-512 --seed 2026120301 --runs $((8*i)):8` and the search flags; `admit-arm --panel final-512`. Then try to admit `final-base` (12.5) for `$P`, and play and admit it if admitted.
  - **The report.** `run_gates.py pair --gate RUN-SEARCH-FINAL --registry R --a-arm <cand> [--b-arm <base> --b-policy-sha $PSHA] --checkpoint $S1CK --a-policy-sha <sha> --search-config-sha $SCFG --out $FR/gates/final.json`.
- [ ] **Step 2: `docs/neural-run-search.md`** (spec §9), with the #2c wording: every `selection-256` query; the prior uses of `selection-256` and `final-512`; the budget, expected / reserved / reconciled per lane, against 700, with any RS-C2 overrun. Add a README row, with no change to what is deployed (#1f). One reviewer.
- [ ] **Step 3: Beads.** Close `xxc.6`, `xxc.7` and `xxc.2`. Then close `spire_learn-xxc`, citing the doc and `~/scratch/spire-learn/ledgers/2026-12-07-run-search/` (archive the ledger, job records and registry copy first). `dj9` stays open.

## Order

1. The host baseline.
2. Tasks 1 → 2.
3. Task 3, then its Step 6 run (the first booked launch).
4. Tasks 4 and 9's gate-only parts can start in parallel; Task 9's `admit-arm` needs Task 6.
5. Task 5 (and its booked gated run).
6. Task 6 (and its booked gated run).
7. Task 7 (its booked gated run), then the qualification at `G_Q`.
8. Task 8.
9. Task 9.
10. Task 3b, if UNTRAINED.
11. Task 10, then `G_RUN`.
12. Tasks 11 → 12 → 13 → (14 or 15) → 16.

That is 10 code PRs (11 with Task 3b) and one docs PR.
