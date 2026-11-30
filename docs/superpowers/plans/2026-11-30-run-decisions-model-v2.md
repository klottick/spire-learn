# Run Decisions: Model v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the Ironclad run-decision model the act boss and the relic counters that both the logs and the live
Gym provide. Retrain it, then gate the new stage-1 player against the current one.

**Architecture:**
- The canonical `RunStateRecord` gains the act's map boss.
  - The log path takes the logged boss.
  - For acts the player never reached, the boss is derived offline from the logged seed, but only if that
    derivation reproduces every logged boss.
  - Live play reads the public `context.map_boss`.
- The record also gains a verified set of relic counters that both paths share, plus pickup corrections on the log
  path.
- The expert dataset is rebuilt, and the existing CPU trainer retrains the model. Gate R3 then compares the new
  player against the stage-1 player at `c76aa34`.

**Tech Stack:** Python 3.12 (stdlib, plus torch and numpy in the runtime container only), Spire Gym v1.2.7 (`07445ce`,
epoch `gym-1.2.4`), and the runtime container (`scripts/neural/runtime_container.py`). Training is CPU only.

**Amendment (2026-11-30, Tech Stack and R3 baseline).** Ruling AE adopted Gym v1.2.8 as Task 3b.
The R3 baseline was replayed at learner `3d7d5e3` on gym-1.2.8, replacing `c76aa34` on gym-1.2.7.

**Spec:** `docs/superpowers/specs/2026-11-29-run-decisions-design.md` (stage 1, "Shared state features", "Panels and
measurement"). This plan builds on the stage 0–1 results in `docs/neural-run-decisions-stage1.md`. Stage 2 gets its
own plan, as the spec requires ("Each stage is its own implementation plan"). That plan is written after this one;
see "Carried to the stage-2 plan" at the end.

## Global Constraints

- The spec is the authority. User rulings since the spec:
  - **Act boss (2026-11-30):** the act boss is a feature for every decision in the act.
  - **Seeds (2026-11-30):** deriving information offline from a logged seed is allowed. It is not copying game
    information.
  - **Combat counters (2026-11-30):** the combat student S1 plays with the v1.2.7 counters.
  - **Ruling K:** the stage-0 95% bar applies to the matching share. The rebuild share is reported only.
- **Public observations only at play time.**
  - The act boss input is `context.map_boss`.
  - The second A20 Act 3 boss is not named before its room, so it is never an input.
  - Seeds, `seed_played`, RNG state, draw order and unvisited `resolved_room` never reach a play-time module. A
    test enforces this (Task 2).
- **Faults are errors.** A fault never counts as a loss and is never retried. A failed chunk writes no
  `summary.json`.
- **Partitions.** Train, selection and final stay separate. This plan never plays `final-512`.
- **Baalorlord data stays local.** Fixtures are synthetic, and docs carry aggregates only.
- **Install nothing; no GPU.** Ask the user before adding any dependency.
- **No tuning after a gate fails.** On a failed gate, stop and ask the user.
- **Pin before playing.** Pre-registered constants are committed before any panel run uses them.
- **Record every experiment:** the learner revision and dirty state (via the runner manifest), the Gym build, the
  panel identity and seeds, and the config hashes.
- **Qualifications.** Disclose RNG-001 and TIME-001. These are simulator results, not original-game results.

## Pinned constants

| Name | Value |
|---|---|
| `BOSS_FLOORS` (log path, map boss per act) | act 1 → 16, act 2 → 33, act 3 → 50. Floor 51, the second A20 boss, is never used. |
| `ACT4_BOSS` | the Gym descriptor's id for the Corrupt Heart. Task 1 reads it from the descriptor vocabulary and asserts that it exists. |
| `BOSS_MATCH_BAR` | 1.0: the seed derivation must reproduce every logged map boss, for all four characters |
| `SHARED_COUNTERS` candidates | `neows_lament`, `omamori`, `girya`, `ancient_tea_set`, `maw_bank`, `nloths_hungry_face`. Task 3 settles the final list. |
| `R3_SEED`, panel | research seed 2026120101; `selection-256`; Ironclad; combat `student:` S1 (`distill/train/s1-pilot/run-1/train`) |
| `R3_ACCEPT` | v2 is adopted unless it loses: refuse only when `lower > higher` and the sign test gives `p < 0.05`. The censor stop (`CENSOR_STOP_MARGIN`, exit 6) applies as in R2. |

## Rulings

1. **The boss is restored to the record.** This reverses Ruling 16 of the stage 0–1 plan.
   - The log path uses the logged boss where the act's boss was reached.
   - Where it was not reached, the log path uses the seed derivation (Task 2) if it passed `BOSS_MATCH_BAR`.
     Otherwise it uses the explicit token `boss_unknown`.
   - Live play never produces `boss_unknown`.
   - *Cost if wrong:* if the derivation fails, `boss_unknown` rows tell the model the player died before the boss,
     so the unknown embedding is biased. Live play never feeds it, and the expert-v2 report counts those rows.
2. **A counter enters the encoder only after convention parity.** A relic joins `SHARED_COUNTERS` only if both
   checks pass:
   - Task 3's table test: the log reconstruction (`run_states`) and the Gym convention give the same value at the
     same public state;
   - the native check sees live values that follow the same rule.

   *Cost if wrong:* a counter is left out of the model.
3. **The log path models the pickup effects of relics taken after a card reward.**
   - At a card reward, the log state subtracts the known pickup deltas (max HP, HP, gold) of relics gained on the
     same floor.
   - This closes the "pickup" part of Ruling Z item 2.
   - The other relic residuals stay counted, not bounded. These are an earlier event relic on the same floor, the
     Singing Bowl, the card pick's own effects, and Prayer Wheel (`docs/neural-run-decisions-stage1.md`).
4. **R3 compares two learner revisions.** Policy v2 needs the v3 encoder, and the code at `c76aa34` cannot load it,
   so v1 cannot be replayed on the new main. The comparison is therefore between two released players:
   - **Baseline:** v1 played at `c76aa34`.
   - **Candidate:** v2 played at the Task 7 commit.
   - Each arm must be clean and recorded. Gym build, panel, research seed and combat checkpoint must be identical.

   Any non-model difference between the two commits is part of what is tested, and the results doc says so. Old
   architectures stay refused, so there is no legacy loader to maintain. *Cost if wrong:* we cannot say how much of
   a gain comes from the new model and how much from the new code. Tasks 1–6 change no player routing, which keeps
   that gap small.
5. **"Does not lose" is the acceptance rule.** The spec says a round is "accepted only if it does not lose to the
   previous one". Improvement is reported but not required.
6. **The relic-count and potion-count scalars join this schema change.** The stage-1 results batched them with the
   next schema change, and this is that change.

## Review Focus

1. **A boss name missing from the encounter map or the Gym vocabulary** (for example Act 4).
   - The log path must raise a loud error.
   - Live play must use a known token.
   - Play time must never see a silent `boss_unknown`.
   - Test: Task 1's `test_live_boss_never_unknown_and_unmapped_log_boss_raises`.
2. **A seed in an unexpected format** (a string seed, or a negative long). The derivation returns `None` rather
   than a wrong boss, and validation counts those runs. Test: Task 2's
   `test_unparseable_seed_returns_none_and_is_counted`.
3. **A play-time module importing the seed derivation.** This is refused by the import scan in Task 2's
   `test_no_play_time_module_imports_seed_bosses`.
4. **A counter whose live value follows a different convention from the log.** Such a counter must not enter the
   encoder. Test: Task 3's `test_shared_counters_are_exactly_the_matching_candidates`, plus the native live check.
5. **R3 arms that differ in anything other than learner revision and run-decision policy.** These are refused.
   Test: Task 7's `test_pair_refuses_mixed_provenance`.

---

### Task 1: Act boss in the record (both paths)

**Files:**
- Modify:
  - `src/spire_learn/neural/run_record.py`: `RunStateRecord.boss: str` and the reader.
  - `src/spire_learn/neural/expert_decisions.py`: `record_at` and `_state_entering`.
- Test: `tests/unit/test_run_record.py`, `tests/unit/test_expert_decisions.py`, and an extension to
  `tests/integration/test_live_reader_native.py`

**Interfaces:**
- **Produces:**
  - `RunStateRecord.boss: str`.
    - It holds a Gym encounter id or `"boss_unknown"`.
    - It round-trips through JSON.
    - Old JSON without `boss` loads as `"boss_unknown"`.
  - `RunObservationReader.record(obs).boss`, read from `context.map_boss` and named through the descriptor
    vocabulary.
  - `expert_decisions.act_boss(run, act, encounter_map) -> str | None`.
    - It returns the logged map boss of `act`: the `damage_taken` entry at `BOSS_FLOORS[act]`, mapped through
      `configs/neural/standard/encounter-map.json`.
    - Act 4 gives `ACT4_BOSS`.
  - `record_at(..., boss_source=None)`. The optional
    `boss_source: Callable[[dict, int], str | None]` is called only when `act_boss` returns `None`.
- **Consumes:** the stage 0–1 interfaces, unchanged.

- [ ] **Step 1: Write failing tests:**
  - `test_record_boss_roundtrip_and_legacy_json`;
  - `test_reader_boss_from_map_boss`;
  - `test_act_boss_from_logged_boss_floor` (floor 50, not 51);
  - `test_live_boss_never_unknown_and_unmapped_log_boss_raises`;
  - `test_card_reward_row_carries_act_boss`;
  - `test_boss_source_used_only_when_unlogged`.
- [ ] **Step 2: Run** `PYTHONPATH=src:. python3 -m unittest tests.unit.test_run_record tests.unit.test_expert_decisions`.
  Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Fill `boss` in `record_at` per Ruling 1.
  - Extend the native floor-0 parity test so that the live boss is a known encounter id.
- [ ] **Step 4: Run.** Expected: PASS. The controller then runs `--live-reader-check`.
- [ ] **Step 5: Commit** with `feat: act boss in the run-state record`. Two reviewers.

### Task 2: Seed-derived bosses (offline, validated)

**Files:**
- Create: `src/spire_learn/neural/seed_bosses.py` (stdlib, offline only)
- Create: `scripts/neural/seed_boss_validate_entry.py`
- Test: `tests/unit/test_seed_bosses.py`

**Interfaces:**
- **Produces:**
  - `verified_boss(run: dict, act: int) -> str | None` (Ruling AB): the only public boss entry point. It returns the
    derived boss's Gym encounter id only when the run's logged seed reproduces every logged act 1-3 hallway and elite
    fight (at least five); otherwise `None`. It replaces the planned `boss_from_seed(seed_played, act, character)`,
    which could not tell a logged seed from the seed played.
  - `validate(raw_dirs, encounter_map) -> dict`.
    - Per character and act it reports `{logged, derived_equal, derived_differ, unparseable}`.
    - `passed` holds when `derived_differ == 0` and every logged act was compared.
  - The validation file: `artifacts/development/neural-combat/run-decisions/seed-bosses/validation.json`. It holds
    aggregates only.
- **Consumes:** Task 1's `act_boss` and the encounter map.

**Approach:**
- Implement the original game's act-boss selection from the run seed independently, from public descriptions of
  the algorithm. Never copy decompiled game source into the repo.
- **Time box:** one implementer session plus one fix round.
- If `passed` is false when the time box ends:
  - ship the boss entry point returning `None` for everything;
  - record the validation table;
  - do not wire the derivation in (Ruling 1).

- [ ] **Step 1: Write failing tests:**
  - `test_unparseable_seed_returns_none_and_is_counted`;
  - `test_validate_counts_and_pass_rule` (synthetic logs);
  - `test_no_play_time_module_imports_seed_bosses`. It scans the transitive imports of `stage1_player`,
    `run_record`, `run_policy`, `run_policy_features`, `path_rules`, `elite_probe` and
    `scripts/neural/full_run_entry.py`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement**, then run the validation entry on the host. It uses only the stdlib and reads the local
  logs.
- [ ] **Step 4: Run.** Expected: PASS. The controller records the validation table in the ledger.
  - If `passed`, `expert_dataset_entry.py` passes `verified_boss` as `boss_source`.
  - If not, it is left unwired.
- [ ] **Step 5: Commit** with `feat: offline seed-derived act bosses with validation`. Two reviewers.

### Task 3: Counter conventions and pickup deltas

**Files:**
- Create: `configs/neural/run-decisions/counter-conventions.json`. For each candidate relic it gives:
  - the Gym convention;
  - the log reconstruction rule;
  - citations into spire-lab (read-only) and `run_states.py`;
  - `"shared": true|false`, with a reason.
- Create: `configs/neural/run-decisions/pickup-deltas.json`. For each relic it gives the immediate
  `{max_hp, hp, gold}` pickup effect, cited to Gym source.
- Modify:
  - `src/spire_learn/neural/expert_decisions.py`: apply the pickup deltas at card-reward rows (Ruling 3).
  - `src/spire_learn/neural/run_policy_features.py`: add `SHARED_COUNTERS`.
  - `tests/integration/test_full_run_native.py`:
    - The parity test splits the `relic` residual class into `relic_pickup` (must be 0) and `relic_other`
      (counted).
    - It checks the live `SHARED_COUNTERS` values against the convention table.
- Test: `tests/unit/test_counter_conventions.py`, `tests/unit/test_expert_decisions.py`

**Interfaces:**
- **Produces:**
  - `SHARED_COUNTERS: tuple[str, ...]`, the candidates with `"shared": true`.
  - `pickup_delta(relic: str) -> dict[str, int]`.
- **Consumes:** stage 0–1 Ruling J and the stage 0–1 Task 2 report, for the meanings of the logged counters.

- [ ] **Step 1: Write failing tests:**
  - `test_each_candidate_convention_matches_log_rule` (table-driven, with synthetic histories);
  - `test_pickup_deltas_applied_only_for_same_floor_relics_at_card_reward`;
  - `test_shared_counters_are_exactly_the_matching_candidates`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS. The controller then runs `--full-run-native`, where `relic_pickup` must
  be 0.
- [ ] **Step 5: Commit** with `feat: shared relic counters and pickup deltas`. Two reviewers.

### Task 4: Features and model v3

**Files:**
- Modify: `src/spire_learn/neural/run_policy_features.py`, `src/spire_learn/neural/run_policy.py`
- Test: `tests/unit/test_run_policy_features.py`, `tests/neural/test_run_policy.py`

**Interfaces:**
- **Produces:**
  - **Boss:** the state gains a boss embedding. Its vocabulary is built from train rows, and `boss_unknown` gets
    its own trained id.
  - **Counters:** each `SHARED_COUNTERS` entry becomes a scaled value plus a known flag. Together they replace the
    single Neow's Lament scalar.
  - **Count scalars (Ruling 6):** relic count / 30 and potion count / 5.
  - **Architecture and schema id:** `run-policy-arch-v3`. `load_run_policy` refuses arch-v2 artifacts as retired,
    with the same error shape as arch-1.
- **Consumes:** Tasks 1 and 3.

- [ ] **Step 1: Write failing tests:**
  - `test_boss_feature_encoded_and_unknown_distinct`;
  - `test_shared_counter_and_count_scalar_layout`;
  - `test_load_refuses_arch_v2`;
  - `test_boss_signal_survives_state_encoding`. This is a gated torch test: a synthetic label that depends only on
    the boss reaches top-1 ≥ 0.9, as the stage 0–1 scalar test did.
- [ ] **Step 2: Run the host tests.** Expected: FAIL. The controller runs the torch route `--run-policy`, and the
  new torch test must fail there too.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS on the host and in the container.
- [ ] **Step 5: Commit** with `feat: run policy v3 features (boss, shared counters)`. Two reviewers.

### Task 5: Expert dataset v2 (controller run)

- [ ] Build `artifacts/development/neural-combat/run-decisions/expert-v2/` with `expert_dataset_entry.py`:
  - all four characters;
  - the seed boss source only if Task 2 passed;
  - the pickup deltas applied.
- [ ] Check that the matching share stays ≥ 0.95 (Ruling K), and report:
  - the boss source counts per character (logged, derived, unknown);
  - the shared-counter coverage;
  - the bias between kept and dropped rows.
- [ ] Record in the ledger the code revision, the input hashes and the coverage. Commit nothing Baalorlord-derived.

### Task 6: Train policy v2 and diagnostics

**Files:**
- Create: `scripts/neural/run_policy_diagnostics_entry.py`, a committed version of the stage 0–1 throwaway
  diagnostic.
- Create: `configs/neural/run-decisions/run-policy-ironclad-v2.toml`, with the v1 hyperparameters unchanged.
- Test: `tests/unit/test_run_policy_diagnostics.py`

**Interfaces:**
- **Produces:** `diagnose(model, rows) -> dict`, with:
  - the campfire rest−smith gap per HP band;
  - the pre-boss campfire rest rate per (boss, HP band) on selection rows, beside the logged rate;
  - top-1 agreement per decision type.
- **Training output:** `artifacts/development/neural-combat/run-decisions/policy-ironclad-v2/train/`.

- [ ] **Step 1:** Write the failing diagnostics tests (synthetic model and rows), implement until they pass, and
  commit. One reviewer.
- [ ] **Step 2:** The controller trains on a pinned clean root with the gym-1.2.7 profile, then runs the
  diagnostics.
- [ ] **Step 3:** Record in the ledger the per-type agreement against v1 and the pre-boss rest table.

### Task 7: Gate R3: stage-1 with policy v2 against stage-1 at `c76aa34`

- [ ] **Step 1: Add the `run_gates.py pair` subcommand.**
  - Usage: `run_gates.py pair --a <dirs> --b <dirs> --out`, with `--a` the candidate and `--b` the baseline. Ruling
    4 is the accept rule.
  - Reuse `compare`, the dirty checks, the censor stop and the panel pins.
  - Shared identity: every `_identity` field must match except `learner_revision`.
  - Each arm's revision must be clean and recorded.
  - Both arms must be `stage1:` players with `arm=full,keys=on`.
  - The research seed must be `R3_SEED`.
  - Exit codes: 0 accept, 5 refuse, 6 stop, 2 input error.
  - Tests: `test_pair_accept_rule`, `test_pair_refuses_mixed_provenance`, `test_pair_allows_only_revision_to_differ`
    and `test_pair_requires_r3_seed`.
  - Commit. One reviewer.
- [ ] **Step 2: Play the baseline** on the gated root checked out at `c76aa34`:
  `stage1:<policy-ironclad-v1>,arm=full,keys=on`, selection-256, `R3_SEED`, S1, the gym-1.2.7 profile.
  - Chunks of 8, with 8 CPUs each and at most two chains.
  - This arm can be played as soon as this plan is committed and the gated root is free.
- [ ] **Step 3: Play the candidate** on the gated root at the Step 1 commit:
  `stage1:<policy-ironclad-v2>,arm=full,keys=on`, with the same settings otherwise.
- [ ] **Step 4: Gate.** On refuse or stop, stop and ask the user. On accept, v2 becomes the stage-1 baseline.
- [ ] **Step 5: Append an R3 section to `docs/neural-run-decisions-stage1.md`.**
  - Report depth, act-boss clears, HP entering bosses, live pre-boss rest by boss, keys and CPU.
  - Disclose Ruling 4: the arms differ by commit, not only by model.
  - One reviewer.

---

## Carried to the stage-2 plan

These Neon findings from the plan review (2026-11-30) bind the stage-2 plan. They are not tasks here.

- **Stochastic rollouts.** Train rollouts must sample from the policy so that `behaviour_logp` is a real
  probability. Argmax is for selection and final panels only.
- **Value baseline.** It needs a head on the Gym return scale, or normalized returns. The current two-sigmoid value
  head (`floors/57`, `P(win)`) cannot be a GAE baseline for `reward_events`, whose returns range from −1 to about
  195.
- **Neow.** The weak `neow` rows have one option, so cross-entropy on them gives no gradient. Neow round-0 labels
  must come from the heuristic's train-run choices, or from a different objective.
- **Train ordinals.** These must not collide with `CHAR_BLOCK_SIZE = 2**22`. Place the round above the character
  block, or use a stride of `2**16` or less, and add a disjointness test.
- **Weight transfer.** Moving from arch-v3 to the next architecture, with new families, extras and vocabulary, needs
  a specified partial load. Otherwise round 0 trains the new heads from scratch.
- **Option families.** The emerald-key reward screen must be a learned family or listed as mechanical. Multi-select
  screens (`select`/`confirm`/`cancel`) need a one-step-per-option encoding.
- **Ratchet risk.** "Does not lose to the previous round" lets accepted rounds drift down. Also gate each round
  against round 0, or the best round so far. Acknowledge that up to 10 gates reuse `selection-256`.
- **Cost.** Without the probe, measured run CPU is about 2.9 s, not 25 s. Size the rounds from the Task 8 style
  measurement.
- **Ruling 4 makes the elite probe optional in stage 2.** Its CPU is 87%, which makes dropping it attractive. The
  stage-2 plan decides, with the gate measuring the effect.
