# Value-scored search probe: design

**Date:** 2026-12-03. **Status:** sixth revision plus Amendment 1 (inference speedups, before development), approved by Codex (gpt-6.2-sol, high) after five re-reviews (`~/scratch/spire-learn/probe-plan-review-codex.md`, `probe-plan-rereview{,2,3,4,5}-codex.md`); awaiting the user's approval. Tracked as beads `spire_learn-sil.1` to `.4`.

## Why

The user chose to formalise an expert-iteration loop: a student and a search teacher improve each other, with one gated command per round. A first combined design was split, by the user's decision, into two parts:

1. **This probe, now.**
2. **The round machinery, designed after the probe.** It must address the deferred findings of `~/scratch/spire-learn/ei-plan-review-codex.md`.

**Motivation.** These observations come from `docs/neural-boss-time-search.md`. None of them identifies the binding limit on the teacher:
- the 10× one-move teacher (`onemove-10x-v2`) beat the 1× teacher by about 20 points on boss cases;
- 1,024 samples won no more boss cases than the better of the two 10× runs;
- the 10× tree teacher did not significantly beat the 1× teacher;
- S1 matched or beat the 1× teacher it was distilled from on our own boss states.

They suggest, but do not show, that the random-play-out evaluation limits the teacher.

**The question.** Does a frozen one-move search that scores moves with S1's learned value, alone or blended with play-outs, play at least about as well as `onemove-10x-v2` at no more search CPU per decision?

**What a GO would warrant.** Designing the round machinery. It would not show that repeated distillation strengthens the teacher. The scoring is a heuristic: a learned continuation estimate, independent successor worlds and an approximate resource adjustment.

## Goals

- **A new teacher kind, `value-blend`,** supported by `recipe_eval_entry.py --teacher` and `search_teacher_entry.py --panel`. Support in the labeller and in `full_run_entry.py --search-player` is deferred to the round machinery.
- **A pre-registered probe.** A development set chooses one cost-eligible arm, an independent confirmation set judges it, and the outcomes are GO, INCONCLUSIVE or NO-GO.
- **A results doc and a recommendation.**

## Non-goals

- No distillation, collection, round driver or retraining.
- No value-blend support in the labeller or in full runs.

## Anti-goals

- **Public information only.** The value input is the public compact observation of the position after the move, encoded exactly as the student encodes positions at play time. Step info, records, tokens and branch internals never reach the network.
- **Faults are errors, never losses.** Nothing is retried. An unexpected truncation, or a non-terminal publication with no legal action, is a fault.
- **Existing behaviour is unchanged.** Every existing teacher kind, config hash, dispatch path and output is untouched.
- **No tuning after selection or after the verdict.**

## Constraints

- **Resources during the Petranaki window:** one runtime container, at most 12 CPUs and 24 GB, no GPU. Inference runs on the CPU.
- **Pins.**
  - Gym v1.2.8, revision `6062571f…`, profile `configs/neural/gym-1.2.8/runtime.json`.
  - S1: `artifacts/development/neural-combat/distill/train/s1-pilot/run-1/train`, checkpoint `dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6`, training summary `2140e04d…`.
  - `onemove-10x-v2` in `teachers-probe.json`, config sha `afd465f4c5b70b0e40eb0d334b5f12d0a320ff5eed46d07315303843058f6039`.
  - RS-256 manifest `0d421a32…`.
  - The recipe `configs/neural/baalorlord-standard-gym-1.2.4/recipe.json` and its boss panel. Hashes are taken from the archived `student-eval/s1-boss` panel and pinned in the plan.
- **Data.** Baalorlord-derived cases and outputs stay local.

## Approaches considered

1. **A separate value pass, with the play-out pass unchanged (chosen).** The play-out term is exactly `one_move_values`. The value term steps its own branches once, in its own arena with its own budget. λ = 0 delegates entirely to the one-move path.
2. **Scoring the play-out branches before continuing them.** Rejected: it changes code that every one-move teacher and the labeller depend on.
3. **Leaf evaluation after short play-outs.** Rejected: native play-outs return only a summary, so this would need Gym changes.

## Design

### The `value-blend` score (a heuristic)

The teacher works at decision root `r`. A single legal action and documented root refusals behave exactly as in the one-move teacher. With λ = 0 the teacher delegates to the one-move path before loading any model.

**Play-out term `P(a)`, when λ < 1.** `one_move_values(...)` with this teacher's `samples` and the one-move fields, unchanged.

**Value term `V(a)`, when λ > 0.**
- **Arena and seeds.** The term uses its own public search arena on the root (`observation="compact"` at the pinned preset), opened from a research seed domain-separated from the play-out seed. The play-out arena is closed before the value arena opens; the Gym allows several arenas on one Standard root, so there is no shared-arena fallback. The value arena is opened with explicit arguments, each checked against the Gym caps before opening:
  - lifetime branches `value_samples × legal + 8`;
  - per-branch step limit 2 (a limit of 1 would truncate a live first successor);
  - `max_total_steps` = 2 × lifetime branches;
  - live-branch cap `VALUE_GROUP_ROWS = 256`.
- **Branches.** For each action, `value_samples` branches with sample indices `0…value_samples−1`. Each is stepped once with `step_branches(…, view="full")`, which returns the full public compact observation.
- **Batching.** Actions are processed in groups of at most `VALUE_GROUP_ROWS = 256` successors. Each group's branches are stepped, encoded, scored and closed before the next group opens, so no decision-wide batch is ever held.
- **Scoring each stepped row.**
  - **Terminal** (victory, death or escape, by the public terminal reason): the exact `resource-v2` terminal value against `r`. No network call.
  - **Live:** `v = V_s + bonus_r(s)`, then clamped to [−1, 1].
    - `V_s` is S1's `realised_v2` auxiliary output (`PolicyOutput.aux_values[:, 1]`).
    - The input is the successor's public tensors, encoded through `snapshot_common` and the student's own frame encoding.
    - `bonus_r(s) = _charge_bonus(rule, root_r, max_hp_s, potions_s)`.
    - **This is a heuristic.** Re-referencing is exact only when the move leaves potions and max HP unchanged, because resource-v2 divides end HP by the root's max HP and clamps by outcome. Even then, `V_s` is a prediction, not a value: spending a 12-HP potion at 80 max HP shifts a live estimate by −0.06 even if the continuation dies, where the exact terminal value stays −1. A live row is *approximated* when its potions or max HP differ from the root's. Each decision reports approximated live rows / all live rows scored by the network.
    - **Immediate-terminal re-reference diagnostic.** For every terminal value row, the teacher also computes the heuristic applied to that row (the successor-referenced exact value plus `bonus_r(s)`, clamped) and records its gap from the exact root-referenced value, split by death, escape, victory with max-HP change, and saturation. It checks only the arithmetic for moves that end combat immediately. It cannot show the correction's error on live successors, whose continuations may spend more potions or end at a different HP fraction, and it does not measure prediction accuracy. The report labels it that way.
  - **Refused branch** (a no-effect preflight refusal, `StepOutcome.refused`, for example a legal hidden-order pick): handled before any observation check. It scores −1 and counts in the action's denominator, exactly as a refused play-out does in `one_move_values`. It is counted as `value_refused`, separately from root refusals.
  - **Anything else is a fault and raises,** before any scoring: an unexpected truncation, a non-terminal row with no legal action, or any batch fault, whether or not it was committed. Stepping goes through the existing `search_one_move.step_branches` helper, which already separates handled preflight refusals from faults.
- `V(a)` is the mean of `v` over the action's value samples.

**Score:** `score(a) = λ·V(a) + (1 − λ)·P(a)`. The highest score wins, with the one-move tie rule.

**Per-action statistics.**
- `mean` is the blended score.
- `visits` is the play-out sample count when λ < 1, otherwise the value sample count.
- `refused` is the play-out term's refusal count plus `value_refused`.
- **Telemetry.** Per-pass counts (value rows created, scored by the network, terminal, approximated, `value_refused`, and the re-reference gaps) and the play-out and value simulation counts are returned per case inside the worker's result, not through a process-global accumulator, so `ProcessPoolExecutor` workers aggregate correctly. `simulations` is set explicitly: play-out simulations and value rows are reported as separate fields.
- **Canonical payload.** At the stats boundary, before export, each searched decision yields a canonical payload: the choice, then per action in legal order its score, visits and refusals, then the simulation counts. It is carried through both evaluation routes in deterministic case and decision order, and digested as `search_payload_sha256`.

**Network loading.**
- The configured student directory is resolved to an absolute path.
- The checkpoint directory is verified with the existing digest algorithm against `checkpoint_sha256`, and the training summary against `training_summary_sha256`.
- The model loads eagerly in the worker initializer, once per worker process, on CPU in inference mode with torch threads set to 1, through the existing student resolution and identity checks. Load time is measured and reported separately and is never charged to a decision.
- **Compatibility.** The pinned S1 summary has no recorded descriptor (`provenance.descriptor` is null), and its training Gym revision (`731fca0e…`) differs from v1.2.8, so neither a descriptor lookup nor a revision equality check is used. Instead, every newly opened value arena's compact descriptor is authenticated with `parse_combat_descriptor` and must match:
  - the pinned summary's `run_metadata.standard_view_fingerprint`, `49cd162afb9710bc6a27ed78eb6ef6dd84af83ae20317e0fffb106b5963ec3e8`;
  - the chosen checkpoint's `identity.accepted_raw_mode_mappings`, through `student_model` and the named preset;
  - the pinned live contract.

  A mismatch refuses before any score, as the full-run player does (`full_run_entry.py`, worker model checks).
- Model state never enters the serialised config.

**Config.** `value-blend` is a distinct, picklable config type with explicit dispatch in `_decision`, `_value_options`, `_teacher_config` and `_native_backend`. It never passes through `**teacher` to the one-move or tree paths. The loader keeps its existing triple, `(config, config_sha, calibrated)`, with the new type as the first element, and hashes and parses the same byte snapshot it is given, so a summary can never record one file's digest while running another. It has these fields:
- `student` and `checkpoint_sha256`;
- `training_summary_sha256`;
- `lambda`, a finite value in [0, 1];
- `samples`, from 1 to 1024, and exactly 0 when λ = 1 (no play-outs; reported as zero play-out simulations);
- `value_samples`, from 1 to 64;
- the one-move fields: `playout_steps`, `playout_backend`, `value_rule` and `playout_policy`. The whole `value_rule` identity (kind, curve, HP per potion, and every default and override price) must equal `current-v2`'s, the S1 label rule; a name-and-curve check alone is not enough;
- `value_head`, which must be `realised_v2`;
- `calibrated`, which must be `false`.

### Arms

All arms use seed `2026120203`, `resource-v2` (linear, potion 12 HP, overrides as in `current-v2`), `no-potions-v2`, native play-outs of 80 steps and S1's value. They live in `configs/neural/search-teacher-gym-1.2.4/teachers-value.json`.

| Arm | λ | samples (play-out) | value_samples |
|---|---|---|---|
| `value-s1-l100` | 1.0 | 0 (no play-outs) | 32 |
| `value-s1-l050` | 0.5 | 32 | 32 |

A 320-sample blend is dropped. It cannot meet the CPU condition, because it is the 10× teacher plus value work, and it strains memory.

### Development: RS-256 boss and elite cases (251)

- **Runs.** Play each arm with `recipe_eval_entry.py --teacher … --kinds boss,elite`. The comparators are the recorded S1, `current-v2`, `onemove-10x-v2` (seeds `…203` and `…204`) and `onemove-32x-v2` summaries; the plan pins their paths and hashes.
- **Cost.** An arm's cost is total search CPU divided by searched decisions on its own trajectories. Search CPU includes play-out and value arena creation, descriptor checks, stepping, encoding, inference and cleanup; it excludes the once-per-worker model load. A missing cost invalidates the arm's evidence.
- **The 1.75 s threshold** is a pre-registered, rounded development threshold. The seed-`…203` 10× run measured 1.745766 s per searched decision at `--parallel 10`; the arms run at the worker count fixed under "Resources" below, which is reported with every timing. An arm at, say, 1.748 s is eligible under the written threshold.
- **Selection (pre-registered).**
  1. An arm is eligible if its development cost is at most 1.75 s per searched decision.
  2. Among eligible arms, the one with the most RS-256 boss wins is frozen.
  3. Exact ties go to the lower cost, then to `value-s1-l050`.
  4. If no arm is eligible, the result is NO-GO without confirmation.

  There is no fallback to another arm after confirmation.
- **Precision.** Before confirmation, the development discordance against `onemove-10x-v2` is reported, as an estimate of how precise the confirmation will be.

### Confirmation: the boss panel (all 256 cases)

**The set.** The boss panel is rebuilt by `search_teacher_entry.py` from the pinned recipe:
- 256 cases: 160 bosses and 96 elites, from 61 expert source runs;
- fuzz levels 0, 1, 2 and 4, each with 40 bosses and 24 elites;
- bosses from Acts 1 to 4 (40, 32, 60 and 28 cases). The boss filter uses `room_kind` alone.

It shares no case, reset seed or lineage with RS-256. It is a historical S1 and G5 panel: that prior use, and the shift from S1-sourced states to fuzzed expert states, are reported. Nothing in this probe is chosen on it.

**Arms.** The frozen arm, and `onemove-10x-v2` at seed `2026120203`, played once each on all 256 cases. Both use the same worker count, fight cap and turn cap, and fresh output directories. The plan gives the complete commands.

**Annotations.** Run ids, room kinds and fuzz levels come from the pinned archived panel `student-eval/s1-boss/boss-panel.json` (file sha `fe78e3d8a4f886d999e35ddbae51a2e4fd165048fdedd60a58f39bbbc570e0b9`). Its `annotations` map's canonical digest, sha256 of `json.dumps(annotations, sort_keys=True, separators=(",", ":"))`, must equal `f2a44782384c77e907d61920ff0a1715c6429a0aec79b5138fdd31c5c17001de`, and its `panel_sha256` and `manifest_sha256` must equal the pins. The panel and manifest hashes alone do not authenticate the annotations.

**Validity.** A tested validator (plan, Task 2) runs before rule P. It consumes each arm's summary, fight rows, `decisions.jsonl`, launch record, launcher manifests and the controller's exit record. Each arm must:
- have its completion summary (partial JSONL without a summary fails);
- have exactly one fight row per expected case id, every id covered by the annotation map;
- have, for each case, decision rows whose steps are exactly the unique sequence `0 … steps−1`;
- match the ordered manifest: each case id with its environment seed at its manifest index;
- have, on every decision row, the research seed the deterministic derivation gives for that case's manifest index and step;
- record the pinned Gym build, recipe, panel and manifest, config sha, seed and caps;
- have a launch record bound to that invocation. The unchanged runtime launcher creates the outer directory, which must not exist beforehand. Inside the container, the entry, run with a new opt-in `--exclusive-output` flag, creates its inner `--output` directory (nested in the outer one, as in `boss-probe/parta.sh`) with an exclusive `mkdir` and writes `launch.json` in it, holding its exact argv, the directory's inode and the start time, before writing any result. The validator checks that the argv matches the pins, the inode matches, and the summary was written after the start time;
- have a successful launcher completion, per the launcher's whole success contract: the outer output holds `manifest-final.json` with `exit_status` 0, `timed_out` false and `learner_changed` false, and no `manifest-post.json`; and the launcher process's own exit status, which the controller records in `<outer>.exit.json` beside the outer directory when the launcher returns, is 0. A zero final manifest with a non-zero process exit (for example 75 after a failed post-manifest write) fails.

Every gated cost is derived from the validated decision rows, never from summary totals: the sum of `cpu_seconds` over rows whose `root` is `searched`, each finite and non-negative, over the count of those rows, which must be positive. Single-legal and root-refused rows carry a null `cpu_seconds`; they count for step coverage and are not a missing cost.

A missing row or a fault invalidates the evidence; it does not count as a loss. Outcomes map as victory = 1, and death, escaped or censored = 0. Escapes and censors are reported.

**The estimate.** Rule P judges the boss-wall question, so both its quality test and its cost condition use the 160 boss cases only; the 96 elites and all-case figures are reported separately and descriptively. The estimate is the arm's boss win rate minus the 10× teacher's, case-weighted. Its 95% interval comes from a new seeded cluster bootstrap over source `run_id`s; the existing `bootstrap_mean_ci` is unchanged.
- The input is one paired difference per boss case, (arm win) − (10× win), with that case's source `run_id` as an aligned label.
- Clusters are the distinct `run_id`s among those labels, sorted lexicographically: 56 for the pinned boss cases, not 160.
- Each of 10,000 draws uses one `random.Random(2026120301)` stream and picks as many run ids as there are distinct clusters, uniformly with replacement. The draw's statistic is the sum of the sampled clusters' differences divided by the sum of their case counts, both counting multiplicity. This weights cases, not runs.
- The interval is the sorted statistics at indices 250 and 9749, the same percentile convention as `bootstrap_mean_ci`.

**Rule P (pre-registered, mutually exclusive, a non-inferiority test with a 5-point margin).** Cost condition: the arm's search CPU per searched decision over the boss cases' validated decision rows is at most the 10× teacher's over its own boss decision rows. All-case cost is reported, not gated.
- **NO-GO:** the cost condition fails, OR the interval's upper bound is below −5 points.
- **GO:** the cost condition holds AND the interval's lower bound is above −5 points.
- **INCONCLUSIVE:** anything else, that is, the cost condition holds and the interval contains −5. It is reported, and the user decides whether to add a second seed.
- **Margin.** −5 points means 8 of 160 boss cases. It is the largest boss shortfall that would still make a learned-value teacher worth building on, given that a distilled student's value should improve on S1's. A credible shortfall inside the margin (an interval such as [−4, −1]) is a GO, and it is reported as a measured shortfall.
- **Also reported, descriptively:**
  - a case-level exact McNemar on bosses (`standard_results.mcnemar_exact`);
  - the elites, and all 256 cases, with the same bootstrap;
  - results by act and fuzz level.

### Also reported (descriptive)

- Every arm against `onemove-10x-v2` on RS-256.
- Costs, plus search and fight CPU per case, root refusals, decision counts and CPU by legal width.
- The approximated-row fraction, `value_refused` counts and the re-reference diagnostic.
- **Exhaust split.** On RS-256 boss cases joined by case id to `deck_cards`, with E = {`true_grit`, `dark_embrace`, `feel_no_pain`, `second_wind`, `fiend_fire`, `burning_pact`, `corruption`, `sever_soul`}. A missing join is an error. It reports win rates and counts per stratum for each arm. It is an association only.

### Report

`docs/neural-value-search-probe.md` holds:
- the question;
- the arms, the selection, the confirmation and rule P's verdict;
- costs, as measured CPU against allocated CPU;
- the caveats:
  - simulator only, under RNG-001 and TIME-001;
  - the learner and Gym revisions, dirty state and profile;
  - the compact schema and mapping;
  - the scoring rules and seeds;
  - pair coverage;
  - the prior use of both panels;
- a recommendation limited to what the probe shows.

Commits, PRs, merges and runs follow the user's existing authorisations for this effort. This project is CPU only.

## Amendment 1 (2026-12-03): score-preserving inference speedups, before development

**Why.** Before any development or confirmation run, a profile on 6 training-sample fights (not RS-256 or confirmation cases; 1 worker, 4 CPUs) measured search CPU per searched decision of 2.38 s for `value-s1-l100`, 2.50 s for `value-s1-l050` and 1.57 s for `onemove-10x-v2` on the same fights. S1's forward pass was 92% of the value arm's time. Only 9,463 of 27,488 network-scored successor rows (34%) were distinct public observations, and `aux_values` depends only on the shared global context, not on the per-candidate action path. Records: `~/scratch/spire-learn/value-probe/profile/` and `runs/gym-1.2.8/value-probe/profile-{1,2}`.

**Change.** Two implementation changes that leave every score unchanged (up to floating-point differences from batch composition):
1. **Deduplicate network rows.** Within each value group, successor frames that are byte-identical public observations are scored once and the value is reused for every duplicate. Terminal, refused and fault handling are unchanged; deduplication applies only to live rows sent to the network.
2. **Value-only forward.** The auxiliary-value inference computes the base embeddings, reference and power-owner enrichment and the global context, then the auxiliary value head, and skips the candidate references, candidate MLP, logits and the critic. `forward` itself is unchanged.

**Unchanged.** Arms, seeds, the 1.75 s eligibility threshold, selection, confirmation, rule P and every other pre-registered constant. Cost is still measured as defined; the amendment changes only how much work the implementation does.

**Reported.** Telemetry adds the number of distinct network rows. The report states this amendment, its motivation and the profile figures.

## Budget (forecast)

Both arms on RS-256: well under 2 CPU-hours each. Confirmation: the 10× teacher on 256 expert cases is about 3 to 6 CPU-hours, plus the frozen arm.

**Resources.** No candidate arm plays an expert-panel case before the freeze; native smoke tests that play a candidate use the non-confirmation recorded fixtures.
- **Evidence.** Both entries record their own cgroup's memory evidence, while it is still observable. At start-up the entry resolves its cgroup from `/proc/self/cgroup`, as the existing collector in `sustained_profile.py` does, and records the `oom_kill` baseline from that group's `memory.events`. On success, the summary holds that group's `memory.peak` and the `oom_kill` increase since start-up; if the worker pool breaks, the entry writes `resource-failure.json` with the same fields and the exception, then exits non-zero. The launcher is unchanged.
- **Trigger.** Only a `resource-failure.json` whose `oom_kill` increase is positive counts as a memory failure. Any other failure, including exit 137 with no such file, is an invalid run: stop and report, with no fallback.
- **Development.** Each value arm runs at 8 workers in a container with 12 CPUs and 24 GB. On a memory failure it is rerun whole, with fresh output, at 6 workers; a second memory failure stops the probe. The 10× comparator is qualified for RS-256 by its archived runs at 10 workers under 24 GB.
- **Confirmation.** Both arms run at the smallest worker count any development run needed, `c`. On a memory failure in either arm, both arms are rerun once at `max(c − 2, 4)` with new directories; a second memory failure stops, with the confirmation INVALID and reported.

## Left to the builder

- Module layout. A new module is expected; `search_value.py` keeps its contents.
- Exact helper names, within the interfaces fixed in the plan.
