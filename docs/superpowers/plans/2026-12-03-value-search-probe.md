# Value-Scored Search Probe Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `value-blend` search teacher, then run the pre-registered probe. The question: is a frozen S1-value scoring arm at least about as good as `onemove-10x-v2`, at no more search CPU per decision?

**Architecture:**
- A new module holds the value pass, with its own arena, budgets and microbatches. The play-out term calls the unchanged `one_move_values`.
- `search_teacher_entry` gains a distinct config type with explicit dispatch, used by `recipe_eval_entry --teacher` and `search_teacher_entry --panel`.
- The controller runs development selection, then confirmation under rule P.

**Tech Stack:** Python 3.12, stdlib `unittest`, CPU torch inside the runtime container, Spire Gym v1.2.8.

**Spec:** `docs/superpowers/specs/2026-12-03-value-search-probe-design.md`. Beads: `spire_learn-sil.2` (Task 1), `.3` (Task 2) and `.4` (Task 3).

## Global Constraints

- **Public information only.**
  - Value inputs are the full public compact observation from `step_branches(…, view="full")` on an arena opened with `observation="compact"` at the pinned preset.
  - They are encoded through `snapshot_common` and the student's own frame encoding.
  - Step info, records, tokens and branch internals never reach the network.
- **Faults are errors.** Batch faults (committed or not), unexpected truncations and non-terminal rows with no legal action raise before any scoring. Nothing is retried, and a fault is never counted as a loss. A no-effect branch refusal (`StepOutcome.refused`) is not a fault: it scores −1 and counts in the denominator, as in `one_move_values`.
- **Unchanged behaviour.** Existing teacher kinds, config hashes, dispatch, six-item return shapes and outputs are unchanged.
- **Resource caps.** One runtime container, `--cpus` ≤ 12, `--memory` ≤ 24g, no `--gpu`.
- **Pins:**
  - **S1:** directory `artifacts/development/neural-combat/distill/train/s1-pilot/run-1/train`, checkpoint `dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6`, training summary `2140e04d32967c831b066d964835d52186faf300b78100f8864f876ecfe10c1c`.
  - **`onemove-10x-v2`:** `teachers-probe.json`, config sha `afd465f4c5b70b0e40eb0d334b5f12d0a320ff5eed46d07315303843058f6039`.
  - **Recipe:** `configs/neural/baalorlord-standard-gym-1.2.4/recipe.json`, sha `5d53d06566ae8de898de78140d10aaffe6ac39204b1d245ec98747ed09403fb5`.
  - **Boss panel:** manifest `124f202e9c1f134498be71c775ca268b71bdafe5eff131a4e0fdc905700bdf57`, panel `5f9a0f41f77cb892c6913a105132846284e3fda8ae7276dcb50d7d0c231e4b7e`.
  - **RS-256:** manifest `0d421a32…`, as pinned in `distill_gates.G5_RS_MANIFEST`.
  - **Seeds:** probe `2026120203`; bootstrap `2026120301`, 10,000 resamples.
- **Development comparator summaries,** under `…/runs/gym-1.2.8/recipe-eval/<name>/eval/summary.json`, with their sha256:

  | Summary | sha256 |
  |---|---|
  | `s1-rs256` | `0f7b97b3…` |
  | `probe-current-v2-rs256` | `4ce38b08…` |
  | `probe-onemove-10x-v2-rs256` | `19ab656a…` |
  | `probe-onemove-10x-v2-s2026120204-rs256` | `185203af…` |
  | `probe-onemove-32x-v2-rs256` | `2978a73c…` |

  The full hashes are in `~/scratch/spire-learn/value-probe/comparator-hashes.txt`; the gated artifact root is `~/repos/spire-learn-gated/artifacts/development/neural-combat`.
- **Boss-panel annotations:** `…/runs/gym-1.2.8/student-eval/s1-boss/boss-panel.json`, file sha `fe78e3d8a4f886d999e35ddbae51a2e4fd165048fdedd60a58f39bbbc570e0b9`; canonical `annotations` digest `f2a44782384c77e907d61920ff0a1715c6429a0aec79b5138fdd31c5c17001de` (sha256 of `json.dumps(annotations, sort_keys=True, separators=(",", ":"))`).
- **S1 compatibility pin:** `run_metadata.standard_view_fingerprint` = `49cd162afb9710bc6a27ed78eb6ef6dd84af83ae20317e0fffb106b5963ec3e8`.
- **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Install nothing. Never edit or commit a tree that a running container mounts. Commits, PRs, merges and runs follow the user's existing authorisations for this effort.
- **Host tests:** `PYTHONPATH=.:src python3.12 -B -m unittest <modules>`. Native tests run in the container. They need the gated root's artifacts (the S1 output, the state table and RS-256), which this worktree lacks, so the controller runs them.

## Review Focus

1. **λ = 0 parity.** With λ = 0, the canonical search payload, computed at the stats boundary, must be byte-identical to the one-move teacher's at the same seed: choice, per-action scores, visits and refusals in legal order, and simulation counts. No model is loaded. Tests: `test_lambda_zero_is_one_move` (host) and `test_lambda_zero_native_parity` (native, at n320 across several action batches).
2. **Terminal, live and invalid rows.** Each successor row is classified correctly:
   - a terminal row is scored exactly, without the network;
   - a live row gets the value plus the bonus, clamped to [−1, 1], and is counted when approximated;
   - a refused branch scores −1, counts in the denominator and in `value_refused`;
   - an invalid row (unexpected truncation, non-terminal with no legal action, or any batch fault, committed or not) raises.

   Tests: `test_terminal_successor_uses_exact_value`, `test_live_value_and_bonus`, `test_refused_value_branch`, `test_invalid_rows_raise` and `test_mixed_batch`.
3. **Arena budgets and microbatches.** The play-out arena is closed before the value arena opens. The value arena's arguments are explicit and checked against the Gym caps: lifetime branches `value_samples × legal + 8`, per-branch step limit 2, `max_total_steps` = 2 × lifetime, live cap 256. A group never exceeds `VALUE_GROUP_ROWS = 256` live successors, and each group is closed before the next opens. Tests: `test_value_arena_budget` and `test_group_bound_and_release`, at a legal width above 12.
4. **Loading guards.** The student is refused on a checkpoint digest mismatch, a summary sha mismatch, or a value arena whose authenticated descriptor differs from the pinned fingerprint, the checkpoint's accepted raw mappings or the live contract; every newly opened arena is checked, even with a cached model. The real S1 summary (null `provenance.descriptor`, training revision `731fca0e…`) must be accepted. Tests: `test_checkpoint_digest_checked`, `test_summary_sha_checked`, `test_descriptor_mismatch_refused` and `test_s1_without_recorded_descriptor_accepted`.
5. **Confirmation validity.** A missing summary, missing or duplicate case ids, unannotated ids, the wrong Gym build, seed, case seeds, config or caps, a non-fresh output, or a fault invalidate the evidence; none counts as a loss. Tests: `tests/unit/test_value_probe_confirm.py` (Task 2).

---

### Task 1: the `value-blend` teacher

**Files:**
- Create: `src/spire_learn/neural/search_value_blend.py`.
- Modify: `scripts/neural/search_teacher_entry.py`. Add the new config type, its loading, and explicit dispatch in `_teacher`, `_decision`, `_value_options`, `_teacher_config` and `_native_backend`.
- Modify: the student-loading code it reuses (`policy_player.py` or `model.py`), adding a supported auxiliary-value inference method that returns `PolicyOutput.aux_values[:, 1]` for a batch of frames.
- Create: `configs/neural/search-teacher-gym-1.2.4/teachers-value.json`.
- Test: `tests/unit/test_search_value_blend.py` and `tests/unit/test_search_teacher_entry.py`.

**Interfaces:**
- **`ValueBlendConfig`**, a frozen, picklable dataclass. Fields:
  - `student`, `checkpoint_sha256`, `training_summary_sha256`;
  - `lam`, `samples` (0 exactly when `lam == 1`), `value_samples`;
  - `playout_steps`, `playout_backend`, `value_rule`, `playout_policy`;
  - `value_head`, `calibrated`.

  Its JSON form uses the key `lambda`, and its identity and sha cover every field.
- **Loading a teacher.** `search_teacher_entry._teacher` keeps its existing signature, including the byte-snapshot `data` keyword that `recipe_eval_entry` passes, and its existing return triple `(config, config_sha, calibrated)`. For kind `"value-blend"` the first element is a `ValueBlendConfig`.
- **Value pass.** `value_blend_values(search_root_factory, legal, view, *, cfg, value_fn, research_seed, root) -> tuple[dict[int, ActionStat], ValueTelemetry]`.
  - `ValueTelemetry` has `created`, `scored_by_net`, `terminal`, `approximated`, `value_refused`, `playout_simulations`, `value_rows`, and the re-reference gap sums and counts per category (death, escape, victory with max-HP change, saturation).
  - `_decision` keeps its six-item return for existing kinds; for value-blend, the per-decision telemetry and canonical payload travel back inside the worker's per-case result. There is no process-global accumulator.
- **Value function.** `load_value_fn(student_dir_abs, checkpoint_sha256, training_summary_sha256) -> ValueFn`, called eagerly in the worker initializer, with load time recorded separately. `ValueFn.check_arena(descriptor)` authenticates each newly opened arena's descriptor with `parse_combat_descriptor` against the pinned fingerprint, the checkpoint's `identity.accepted_raw_mode_mappings` and the live contract; `ValueFn.__call__(frames: list[dict]) -> list[float]` returns `realised_v2`.
- **Canonical payload.** `canonical_payload(choice, stats: dict[int, ActionStat], legal, simulations) -> bytes`, computed at the stats boundary for every teacher kind.

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_search_value_blend.py`. Use fake arenas, branches and value functions, with the real `ValueRule`, `RootContext` and `terminal_value`.
  - `test_lambda_zero_is_one_move`: the canonical payload (choice, ordered scores, visits, refusals, simulations) equals `one_move_values`'s. No value arena is opened and `value_fn` is not called.
  - `test_lambda_one_runs_no_playouts`.
  - `test_blend_is_weighted`: exactly `λ·V + (1 − λ)·P` per action.
  - `test_terminal_successor_uses_exact_value`, covering victory, death and escape.
  - `test_live_value_and_bonus`:
    - with unchanged potions and max HP, `v == clamp(V_s, −1, 1)`, `approximated` is unchanged, and a prediction of exactly −1 stays −1;
    - with one potion fewer, or max HP + 5, `v == clamp(V_s + _charge_bonus(rule, root, max_hp_s, potions_s), −1, 1)` and `approximated` goes up by one;
    - saturation at both bounds.
  - `test_refused_value_branch`: a branch whose step returns `StepOutcome(refused=True, observation=None)` scores −1, counts in the action's denominator and in `value_refused`, and is never passed to `value_fn` or the observation checks.
  - `test_rereference_diagnostic`: terminal rows record the gap between the heuristic and the exact value in the right category (immediate-terminal arithmetic only).
  - `test_invalid_rows_raise`: a truncated row, a non-terminal row with no legal action, or a batch fault with `committed` true and with `committed` false each raise before any score is returned.
  - `test_mixed_batch`: one group holding live, terminal, refused-branch and refused-root actions is scored correctly.
  - `test_value_arena_budget`: the value arena opens only after the play-out arena closes, with lifetime branches `value_samples × legal + 8`, per-branch step limit 2, `max_total_steps` twice the lifetime, and live cap 256. It is refused beyond the Gym caps.
  - `test_group_bound_and_release`: at a width of 30 legal actions with 32 value samples, groups hold at most 256 live successors, and every branch of a group is closed before the next group opens.
  - `test_value_seed_domain_separated`: the value arena's seed differs from the play-out seed for the same research seed, and it is deterministic.
  - `test_value_input_is_public_compact`: `value_fn` receives only the tensor dicts returned by `step_branches(view="full")`.
  - `test_value_pass_faults_propagate`: a step fault, a `value_fn` error or a play-out fault each propagate with no result.

  In `tests/unit/test_search_teacher_entry.py`:
  - `test_value_blend_config_loads_and_hashes`. It loads through the existing triple and the `data` byte snapshot. Refuse each of these: λ non-finite or outside [0, 1]; `samples` outside 1 to 1024 when λ < 1, or non-zero when λ = 1; `value_samples` outside 1 to 64; any other value head; a value rule whose full identity differs from `current-v2`'s, including a single changed potion price; `calibrated` true. Existing teacher hashes and dispatch are unchanged.
  - `test_checkpoint_digest_checked`, `test_summary_sha_checked`, `test_descriptor_mismatch_refused` (each of fingerprint, mapping and contract) and `test_s1_without_recorded_descriptor_accepted` (a summary shaped like S1's, with null `provenance.descriptor` and a different training revision, is accepted when the fingerprint and mappings match).
  - `test_per_case_telemetry_aggregates_across_workers`: telemetry returned through two fake worker results sums correctly in the parent.
  - `test_realised_v2_head_index`: the auxiliary index matches `distill_train.VALUE_HEADS` and the model's auxiliary layout.

- [ ] **Step 2: Run the tests and confirm they fail.**
  Command: `PYTHONPATH=.:src python3.12 -B -m unittest tests.unit.test_search_value_blend tests.unit.test_search_teacher_entry -v`

- [ ] **Step 3: Implement** per the spec's "The `value-blend` score" section, including the group-wise step, encode, score and close loop, and the domain-separated value seed. The value arena is opened on the same public root as the play-out arena.

  The play-out arena is closed before the value arena opens. Search CPU timing for a decision covers both arenas' creation, descriptor checks, stepping, encoding, inference and cleanup, and never the model load.

- [ ] **Step 4: Add `teachers-value.json`** with the two arms from the spec: `value-s1-l100` (λ 1.0, samples 0, value_samples 32) and `value-s1-l050` (λ 0.5, samples 32, value_samples 32). Use the S1 pins above; `value_rule`, `playout_steps`, `playout_backend` and `playout_policy` are copied from `current-v2` (identical to `onemove-10x-v2`'s).

- [ ] **Step 5: Run the host tests and commit.**
  Command: `PYTHONPATH=.:src python3.12 -B -m unittest tests.unit.test_search_value_blend tests.unit.test_search_teacher_entry tests.unit.test_recipe_eval tests.unit.test_full_run_entry`
  Commit message: `feat: value-blend search teacher`

### Task 2: entry support, a payload digest and native coverage

**Files:**
- Modify: `scripts/neural/recipe_eval_entry.py` and `scripts/neural/search_teacher_entry.py`, adding per-worker value-function loading, summary fields and a canonical payload digest.
- Modify: `scripts/neural/run_gates.py`, adding `cluster_bootstrap_ci(diffs, clusters, *, resamples, seed)`. `bootstrap_mean_ci` is unchanged.
- Create: `scripts/neural/value_probe_confirm.py`, the confirmation validator and rule-P scorer.
- Test: `tests/unit/test_recipe_eval.py`, `tests/unit/test_run_gates.py`, `tests/unit/test_value_probe_confirm.py`, `tests/neural/test_recipe_eval.py` and `tests/integration/test_search_teacher_entry_native.py`.

**Interfaces:**
- **Value-blend summaries** record:
  - the student checkpoint and summary shas, `lam`, `samples` and `value_samples`;
  - the summed `ValueTelemetry`;
  - search CPU per searched decision (total search CPU over searched decisions, excluding model load), model load time per worker, and the worker count.
- **Payload digest.** Every teacher summary gains `search_payload_sha256`, a digest over each searched decision's `canonical_payload` in deterministic case and decision order, carried back in worker results. This is an additive field; existing summaries keep every other field unchanged.
- **`cluster_bootstrap_ci(diffs, labels, *, resamples, seed) -> tuple[float, float, float]`** takes one difference per case and an aligned list of cluster labels, and returns (point, low, high). The point is the case-weighted mean. The distinct labels are sorted lexicographically; one `random.Random(seed)` draws as many cluster ids as there are distinct labels (56 for the pinned boss cases, not 160), uniformly with replacement, per resample; the statistic is the sum of the drawn clusters' diffs over the sum of their case counts, with multiplicity; the bounds are the sorted statistics at indices `int(0.025 × resamples)` and `int(0.975 × resamples) − 1` (250 and 9749 at 10,000), as in `bootstrap_mean_ci`.
- **`value_probe_confirm.py --arm <dir> --reference <dir> --annotations <boss-panel.json> --expect <json of pins> --out <report.json>`.** `--arm` and `--reference` name the outer launcher directories. It reads each one's `manifest-final.json`, the controller's `<outer>.exit.json`, and the nested inner directory's summary, fight rows, `decisions.jsonl` and `launch.json`, validates both, then applies rule P (spec, "Rule P") on the 160 boss cases, with cost from the boss cases' validated decision rows, and writes the verdict and descriptive tables. Validation fails, and no verdict is written, if any of these holds for either arm: no completion summary; not exactly one fight row per annotated case id; an id outside the annotation map; the annotation digest, panel sha or manifest sha differ from the pins; the ordered case id and environment seed list differs from the manifest; a decision row's research seed differs from the derivation for its case's manifest index and step; a case's decision-row steps are not exactly the unique sequence `0 … steps−1`; a `searched` row's `cpu_seconds` is missing, null, non-finite or negative, or an arm has no searched boss rows (null `cpu_seconds` on single-legal and root-refused rows is valid); the outer launcher output lacks `manifest-final.json` with `exit_status` 0, `timed_out` false and `learner_changed` false, or has a `manifest-post.json`, or `<outer>.exit.json` is missing or records a non-zero launcher exit; the Gym build, recipe, config sha, seed or caps differ from `--expect`; the inner `launch.json` is missing, its argv differs from the pins or lacks `--exclusive-output`, its inode differs from the directory's, or the summary predates it.
- **Boss-panel rows.** `play_fight` already writes the case id on each per-case row; the test pins this, and the validator joins rows to the pinned annotation map by that id.
- **Exclusive output.** Both entries gain an opt-in `--exclusive-output` flag: create `--output` with an exclusive `mkdir` (its parent must exist), then write `launch.json` (argv, inode, start time) before any result. Without the flag, behaviour is unchanged.
- **Memory evidence.** `MemoryEvidence.start() -> MemoryEvidence` resolves the entry's cgroup from `/proc/self/cgroup` (as `sustained_profile.py` does) and records the `oom_kill` baseline; `.snapshot() -> {"cgroup": str, "memory_peak_bytes": int | None, "oom_kill_increase": int | None}` reads that group's `memory.peak` and `memory.events`. Summaries record the snapshot; on `BrokenProcessPool` the entry writes `resource-failure.json` (evidence plus the exception text) and exits non-zero.

- [ ] **Step 1: Write the failing host tests:**
  - `test_value_blend_summary_fields`;
  - `test_payload_digest_present_and_additive`;
  - `test_panel_rows_carry_case_id`;
  - `test_cluster_bootstrap_ci_seeded`: deterministic for a seed; resamples clusters, not rows; matches a hand-computed small example; with unequal cluster sizes it gives the case-weighted (not run-mean) statistic; repeated calls agree.
  - `test_cluster_bootstrap_draw_count_is_distinct_labels`: with 6 cases in 3 clusters, each resample draws exactly 3 cluster ids (checked through a seeded reference computation).
  - In `tests/unit/test_value_probe_confirm.py`: `test_valid_pair_scores_rule_p`; one failing test for each validation condition above, including `test_partial_jsonl_without_summary_fails`; `test_rule_p_table` covering GO, NO-GO and INCONCLUSIVE at bounds −5 and 0 (an interval of [−4, −1] is GO; [−9, −6] is NO-GO; [−7, 1] is INCONCLUSIVE; a failing cost is NO-GO); `test_rule_p_uses_boss_cases_only`; `test_rule_p_cost_is_boss_cohort` (100 boss and 100 elite decisions per arm, arm 1.10 s and 0.20 s, reference 1.00 s and 0.80 s: pooled cost passes, boss cost fails, verdict NO-GO); and `test_cost_from_decision_rows` (summary totals that disagree with the rows are ignored; null-cost single-legal and root-refused rows are accepted and excluded); `test_duplicated_step_fails` (step 4 duplicated in place of step 5 with a valid seed and an unchanged count); and `test_failed_launcher_fails` (a valid inner output under a non-zero `manifest-final.json`, and separately under a zero `manifest-final.json` with a non-zero `<outer>.exit.json`).
  - `test_memory_evidence_and_resource_failure`: with a fake `/proc/self/cgroup` and cgroup tree, the group is resolved, a pre-existing positive `oom_kill` gives an increase of 0, summaries carry the snapshot, and a broken pool writes `resource-failure.json` and exits non-zero.
  - `test_exclusive_output`: the flag refuses an existing directory and writes `launch.json` first; without it, behaviour is unchanged.
- [ ] **Step 2: Implement.**
- [ ] **Step 3: Add the native tests:**
  - **`test_value_blend_native`,** in `tests/neural/test_recipe_eval.py`. Play the module's 2 recorded fixture cases with both arms under `--parallel 1` and `--parallel 2`. Assert:
    - identical outcomes and `search_payload_sha256`;
    - at least one searched decision;
    - finite values on every live row.

    Print the CPU per decision, the peak RSS and the telemetry.
  - **`test_lambda_zero_native_parity`.** A temporary λ = 0 twin of `current-v2` must give the same `search_payload_sha256` as `current-v2` on the same cases, and a λ = 0 twin of `onemove-10x-v2` the same as `onemove-10x-v2` on one recorded fixture case whose legal width exceeds 12 (several action batches).
  - **A boss-panel case,** in `tests/integration/test_search_teacher_entry_native.py`: play one case through `--panel boss --limit 1` with the existing `current-v2` teacher (not a candidate), and assert that the case id is present. No candidate arm plays a confirmation case before the freeze. Also play `value-s1-l100` through `search_teacher_entry.py --train-sample`, as the module's existing tests do, which uses no confirmation case.
- [ ] **Step 4: Run the host tests and commit.** Commit message: `feat: value-blend teacher in recipe_eval and search_teacher_entry`

### Task 2c (Amendment 1): score-preserving inference speedups

**Files:**
- Modify: `src/spire_learn/neural/model.py` (a value-only auxiliary path used by `realised_v2_values`; `forward` keeps identical operations, outputs and validation order).
- Modify: `src/spire_learn/neural/search_value_blend.py` (`ValueFn.__call__` deduplicates byte-identical frames; telemetry gains `unique_scored`).
- Test: `tests/neural/test_model.py` (container), `tests/unit/test_search_value_blend.py`.

**Interfaces:**
- `realised_v2_values(frames)` keeps its signature and return type. It now runs the shared trunk to the global context and the auxiliary head only.
- `ValueTelemetry` gains `unique_scored` (int, additive in `as_dict`, summed like the others). `ValueFn.__call__` keeps its signature.
- Dedupe key: a digest over every field of the public compact frame dict, in sorted key order, of field name, dtype, shape and bytes. Identical keys must imply identical encoder input.

- [ ] **Step 1: Write the failing tests.**
  - `test_value_only_path_matches_forward` (container, in `DistillValueHeadTests`): on a batch of real frames, the value-only result equals `forward(batch).aux_values[:, 1]` exactly (same batch, same ops), and with `value_heads < 3` it still refuses.
  - `test_value_fn_dedupes_identical_frames` (host, fake player): a call with frames `[a, b, a, a, c, b]` sends exactly `[a, b, c]` to the player once, returns values in the original order with duplicates copied, and records `unique_scored == 3`.
  - `test_dedupe_key_distinguishes_dtype_shape_and_field` (host): frames that differ only in one field's bytes, dtype or shape get different keys.
  - `test_telemetry_unique_scored_sums` (host).
- [ ] **Step 2: Run the tests and confirm the host ones fail.**
- [ ] **Step 3: Implement.** Factor the shared trunk into helpers that both paths call (extracting shared helpers out of `forward` is allowed); `forward` must keep identical operations, outputs and validation order.
- [ ] **Step 4: Run host tests** (`tests.unit.test_search_value_blend`, `tests.unit.test_search_teacher_entry`, `tests.unit.test_recipe_eval`) **and commit:** `perf: dedupe and value-only inference for the value-blend teacher`.

The controller then runs the `--model` and `--recipe-eval` native routes and repeats the profile before Task 3 Step 2.

### Task 3 (controller): run the probe and report

- [ ] **Step 1: Merge and run native routes.**
  - Merge the Task 1–2 PR after review.
  - Move the gated checkout to the merge; it must be clean.
  - Run the native routes `recipe-eval`, `search-teacher-entry`, `distill-runcases` and `full-run-native`. All must pass.
- [ ] **Step 2: Resources** (spec, "Resources"). First confirm, in one short runtime container, that `MemoryEvidence.start()` resolves the entry's own cgroup and reads `memory.peak` and `memory.events`; if not, stop and report. Development runs each value arm at `--parallel 8` with `--cpus 12 --memory 24g`. Only a `resource-failure.json` with a positive `oom_kill_increase` triggers the whole-run rerun at `--parallel 6`; any other failure stops the probe. Record the worker counts and `memory.peak` values in the ledger.
- [ ] **Step 3: Development.**
  - Run both arms on RS-256: `recipe_eval_entry.py --manifest <RS-256> --teacher <arm> --teachers configs/neural/search-teacher-gym-1.2.4/teachers-value.json --allow-uncalibrated --seed 2026120203 --kinds boss,elite --parallel <n> --out <fresh>`.
  - Validate the comparator summary hashes against `~/scratch/spire-learn/value-probe/comparator-hashes.txt`.
  - Apply the selection rule and record the frozen arm, with the development discordance against `onemove-10x-v2`, in the ledger and on bead `spire_learn-sil.4`. This happens before Step 4.
- [ ] **Step 4: Confirmation.** Run both commands with the same `--parallel`, a fresh `--output` each, `--max-steps 1024 --max-turn-actions 500` and one container at a time:

  ```
  search_teacher_entry.py --recipe configs/neural/baalorlord-standard-gym-1.2.4/recipe.json --panel boss --teacher <frozen arm> --teachers configs/neural/search-teacher-gym-1.2.4/teachers-value.json --seed 2026120203 --allow-uncalibrated --parallel <n> --max-steps 1024 --max-turn-actions 500 --exclusive-output --output "$outer/eval"
  search_teacher_entry.py --recipe configs/neural/baalorlord-standard-gym-1.2.4/recipe.json --panel boss --teacher onemove-10x-v2 --teachers configs/neural/search-teacher-gym-1.2.4/teachers-probe.json --seed 2026120203 --allow-uncalibrated --parallel <n> --max-steps 1024 --max-turn-actions 500 --exclusive-output --output "$outer/eval"
  ```

  Use the smallest worker count any development run needed, `c`. Launch each through the runtime container with the inner entry output nested in a fresh outer launcher directory. For each arm, set `outer` to the fully resolved absolute path of that arm's launcher output directory (the launcher's own `--output`: `outer=$(realpath -m <fresh launcher output directory>)`), and pass the entry `--exclusive-output --output "$outer/eval"`, an absolute path. Do not copy the repo-relative inner-path convention from `boss-probe/parta.sh`: inside the container a relative confirmation path resolves under the container's `/tmp` and the entry exits 2 before writing `launch.json` (reproduced by the final Codex review). The pinned argv (`--expect`, below) must contain exactly that absolute `--output` path, as the arguments are passed after `--` to the launcher. The outer launcher directory must not exist; the launcher creates it. When the launcher returns, write its process exit status to `<outer>.exit.json`. On a memory failure in either arm (spec, "Resources"), rerun both once at `max(c − 2, 4)` with new directories; a second memory failure makes the confirmation INVALID.
- [ ] **Step 5: Validate and apply rule P** with `scripts/neural/value_probe_confirm.py`, passing the pinned annotation file and the pins (`--expect`: the annotation file sha and canonical digest, the panel and manifest shas, the Gym build, the recipe sha, the seed, `max_steps`, `max_turn_actions`, `parallel`, `learner_head` (the Task 3 merge commit, which both launchers' `manifest-final.json` must record with a clean `learner.dirty`) and, per arm, the teacher, its config sha and the exact argv). A validation failure invalidates the evidence; it is reported, never scored. On success the script scores win-by-cap on the 160 boss cases (victory 1; death, escaped and censored 0), computes the interval with `cluster_bootstrap_ci` by source `run_id` (10,000 resamples, seed `2026120301`), checks the cost condition, and writes the verdict. Add the descriptive tables: case-level McNemar on bosses, elites and all 256 cases, by act and fuzz level, development tables, costs, telemetry, `value_refused`, the re-reference diagnostic and the exhaust split.
- [ ] **Step 6: Report.** Write `docs/neural-value-search-probe.md` and a README results row, with the AGENTS.md beads line included. Get a Codex review, then open the PR and merge it. Close beads `spire_learn-sil.2` to `.4` with references, and report the verdict to the user. Round-machinery design (`spire_learn-sil.5`) starts only on the user's decision.
