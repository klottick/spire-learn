# Gym re-pins and drop-ins

This page explains how Spire Learn moves to a new Spire Gym release. It describes the code, configs and checks that exist today. The worked records are:
- the release sections of [`docs/neural-gym-v1-migration.md`](neural-gym-v1-migration.md): the drop-ins v1.2.5 to v1.2.8 and the v1.2.9 re-pin;
- two plans: `docs/superpowers/plans/2026-11-25-gym-1.2.3-repin.md` (rules epoch `gym-1.2.4`) and `docs/superpowers/plans/2026-12-04-gym-1.2.9-repin.md` (rules epoch `gym-1.2.9`);
- the v1.2.9 results, in [`docs/neural-gym-1.2.9-rebaseline.md`](neural-gym-1.2.9-rebaseline.md).

Each re-pin still gets its own plan. Runs, installs, commits and publication need the user's authority (`AGENTS.md`). Never modify a Gym checkout.

## Drop-in or new epoch

Learn's rules epoch (`GymContract.rules_epoch`) decides what may cross between releases. Checkpoint mode mappings end in `+<epoch>`. `same_rules_epoch` and `accepts_recorded_revision` let tables, recipes, records and checkpoints cross only inside one epoch.

- **Drop-in (same epoch).** No rules ID, descriptor fingerprint or replay digest changes. Precedents are v1.2.5 to v1.2.8.
  - The new contract is the previous one, built with `replace(...)`. Only the revision, the build identity and the smoke tests change.
  - Existing checkpoints, tables, recipes and panels stay valid.
  - A determinism check against the previous release is required. Any expected observation change gets a named ruling that lists what may differ: Ruling W for v1.2.7, Ruling AE for v1.2.8.
- **New epoch.** Any rules ID change opens a new epoch, even when every fingerprint is unchanged. In v1.2.9 the Standard rules went from v9 to v10, the M10/Gym66 rules from v6 to v7 and the M9 rules from v7 to v8, and Act 2 bosses changed.
  - Every epoch-bound artifact must then be rebuilt, archived and refused, or imported by receipt under a user ruling (see "Artifact inventory" below).
  - The results that matter are re-baselined.

Record the decision as the "Epoch decision" of the release's migration-doc section.

## Contract and pin registry

All of these are in `src/spire_learn/neural/gym_contracts.py`.
- **The contract.** Add `GYM_V<x>_CONTRACT` to `CONTRACTS_BY_REVISION`. It holds:
  - the source and runtime revisions;
  - the `BuildIdentity` (revision, `source_digest`, `file_digest`, profile, features);
  - the descriptor fingerprints (common, run, card metadata, Standard combat and run, both compact presets, entry resources);
  - `rules_epoch`, `m10_rules_id` and `standard_rules_id`;
  - the run-states table schemas, `tiered_playouts` and the gated smoke tests.
- **The pin registry.** `PINNED_CONTRACT`, `PINNED_STUDENT_TEMPLATE` and `pinned_revisions()`. A re-pin changes these three names in one place.

These values are derived from `PINNED_CONTRACT`:
- `scripts/neural/full_run_entry.py`: `GYM_REVISION` and `STUDENT_TEMPLATE`.
- `src/spire_learn/neural/run_cases.py`: `RECIPE_GYM_REVISIONS` and the manifest epoch checks.
- `scripts/neural/run_gates.py`: `_gym_pinned()`, and the pinned epoch of every pair gate.
- `scripts/neural/repin_determinism.py`: the new-arm `NEW_GYM` and `NEW_EPOCH`.
- The `expected_epoch` of the host tools: `run_policy_pg_entry.py`, `run_policy_repair_entry.py`, `run_policy_clone_entry.py`, `run_policy_fixture_entry.py` and `run_policy_diagnostics_entry.py`.

These files carry explicit pins, and tests check them against the contract:
- `configs/neural/gym-<x>/`: `runtime.json` and the templates (`run.toml`, `standalone.toml`, `standard-run.toml`, `standard-standalone.toml`, `standard-stream.toml` and `student-eval-template.toml`).
- Each template copies its predecessor and changes only the revision, `output_root` and, for a new epoch, the mapping suffix.
- The student template's `[environment] gym_revision` must equal `PINNED_CONTRACT.source_revision` (`test_template_revision_is_the_pin`).

For v1.2.9 the tests are in `tests/unit/test_neural_gym_1_2_9.py`. They cover contract identities, epochs not crossing, profile loading, the runtime pin sites, historical gates and the refusal classes.

## Runtime profile fields

`configs/neural/gym-<x>/runtime.json` has the same keys as the previous profile. `scripts/neural/runtime_container.py` (`load_profile`, `verify_profile`) checks it before every container run.

| Field | How it is computed |
| --- | --- |
| `gym_revision` | The release commit (the tag's `rev-parse HEAD`) |
| `wheel_sha256` | SHA-256 of the staged wheel; must match its `MANIFEST.sha256` line. `verify_profile` rehashes it |
| `wheel_path` | Root-relative `artifacts/development/neural-combat/gym-<x>/inputs/<wheel>` |
| `package_overlay` | Root-relative `artifacts/development/neural-combat/gym-<x>/site` |
| `native_sha256` | SHA-256 of the overlay's single `spire_lab/_native*.so`; must equal the packet's. `verify_profile` rehashes it |
| `delivery_manifest_sha256` | SHA-256 of the packet's `DELIVERY.md` |
| `dependency_venv`, `dependency_lock_sha256` | Unchanged from the previous profile. Never the Gym's own environment or lockfile. `verify_profile` hashes the sibling `resolve-work/requirements-cuda.lock` |
| `build_identity` | The release's `build_info()` values (revision, `dirty`, profile, features, `source_digest`, `file_digest`, Rust version), as in the packet. Every live capture's `build_info()` must equal it |
| `common_view_fingerprint`, `run_observation_fingerprint`, `card_metadata_fingerprint`, `standard_fingerprints` | The descriptor fingerprints. They must equal the contract's, and they are confirmed by the live captures |
| `checkpoint_policy` | Text. "fresh weights required" in a new epoch, naming any ruled imports by source SHA |
| `schema`, `historical_controls`, `qualification_*` | Carried unchanged |

## Staging, overlay and `source-ref`

Inputs come only from the local delivery packet, `~/.local/share/spire-gym/evidence/builds/<build>/packet/`. Never use the network. Plan Task 1 Step 6 (v1.2.9) has the exact commands.
- **Check the packet.** Run `sha256sum -c MANIFEST.sha256` on the whole packet in place.
- **Copy the inputs.** Copy `DELIVERY.md`, `delivery.json`, `MANIFEST.sha256` and the wheel with `cp -p` into `$A/gym-<x>/inputs/`, then check each copy against its manifest line.
- **Build the overlay.**
  - Extract the wheel with `python3.12 -I -m zipfile -e` into `site.partial`.
  - Check every hashed `RECORD` row, and that no extracted file is missing from `RECORD`.
  - Check the extracted `_native` SHA and that there are no symlinks.
  - Rename `site.partial` to `site`, then `chmod -R a-w`. `verify_profile` refuses a writable overlay or a symlink in it.
  - Write `inputs/overlay-files.json` (path to SHA-256 for every file) and record its SHA in the migration doc.
- **`source-ref`.** Read the Gym source only from a fresh clone: `git clone --branch v<x> --depth 1 <local spire-lab checkout> $A/gym-<x>/source-ref`. Expect `rev-parse HEAD` to be the release commit.

## Gated verification

The command shapes are in the migration doc's v1.2.9 "Gated verification" block and its v1.2.7 drop-in section. Every run goes through `runtime_container.py --profile configs/neural/gym-<x>/runtime.json`. Every run must exit 0 with `learner_changed` false.
- **Descriptors.** Run `capture_gym_descriptors.py --revision <sha> --compact`, then compare each capture with the previous release's.
  - In a drop-in the captures are byte-identical.
  - In a new epoch, compare the payloads with the `revision` and `rules_id` wrapper fields removed. The payloads must be byte-identical, and the rules IDs are recorded. The M9 rules ID comes from the M9 capture.
- **Qualification.** Run `qualify_gym_v1.py --profile-dir configs/neural/gym-<x>`. Expect `qualified_one_reset_per_mode` in all four modes. `qualify_gym_release.py` and `probe_gym_release.py` are one-use 1.0.0 tools, not per-release checks.
- **Card metadata.** Run `standard_names_probe.py`; the fingerprint must match the contract.
- **Smokes.** Run `soak_gym_v1.py --profile-dir configs/neural/gym-<x>`.
- **Gated tests.** Run `gated_tests_entry.py -- --<selector>` with `SPIRE_LEARN_RUN_NATIVE_INTEGRATION=1`, one selector per call. A skip fails the run. Each release registers its selector in `scripts/neural/gated_tests_entry.py`; for v1.2.9 that is `--repin-129-gym`, the contract's stream smoke and the two compact gated tests.
- **Rerun.** The selectors run again at the fixed gated revision (`G_RUN`) before any gameplay.

## Source checks

These checks run against `source-ref`. The tests pin the strings.
- **Root refusal classes.** Every `search_view.ROOT_REFUSAL_CLASSES` text must occur in `crates/spire-core/src/combat/belief.rs` or `crates/spire-env/src/public_search.rs`. Run `git diff <previous tag> <new tag> -- crates/spire-core/src/combat/belief.rs` to look for new classes. In v1.2.9 there were 25 classes and no change (`test_root_refusal_classes_unchanged_in_v1_2_9`).
- **`IncompatibleReplay`.** Every `run_recipes.INCOMPATIBLE_REPLAY_MESSAGES` text must occur in `crates/spire-env/src/run_replay.rs` or `run_session.rs`.
- **Comments.** Update the comments on both constants to name the new release.

## Artifact inventory

In a new epoch, each epoch-bound artifact is rebuilt, imported or archived.
- **Archived** means the artifact stays where it is under `artifacts/`, unchanged, and its consumer guard refuses it under the new epoch. Errors name both epochs (`EpochMismatchError`).
- **Rebuilding** is the job of the plan that first needs the artifact. The "Rebuilt by" column points to the precedent for the gym-1.2.4 build.

This is the state after the v1.2.9 re-pin:

| Artifact | Status in `gym-1.2.9` | Consumer guard | Rebuilt by (precedent) |
| --- | --- | --- | --- |
| Run-states table `run-states-gym-1.2.4.json` and the Baalorlord recipe | Archived, refused; deferred | `accepts_recorded_revision`, `require_recipe_revision` | Task 2 of the gym-1.2.3 re-pin plan |
| Baalorlord selection, boss and final panels; the `current-v2` search reference; the S1 and 10× panel evaluations | Archived, refused; deferred | The panel seed hashes the table SHA; the recipe guard | Task 3 of the gym-1.2.3 re-pin plan; `docs/neural-standard-baseline-gym-1.2.4.md` |
| `selection-256` run records | Archived, refused. Not re-recorded: no arm used `--record-replay` | `RECIPE_GYM_REVISIONS`, the manifest epoch, the record `rules_id` | `full_run_entry.py --record-replay` |
| RS-256 (`rs-eval` manifest and shards) and its evaluations | Archived, refused; deferred. The RS constants in `run_cases.py` still hold gym-1.2.4 source values (Ruling F3) | Manifest `rules_epoch` and `gym_revision`; the Gym's `IncompatibleReplay` | `docs/neural-run-decisions-stage3.md` |
| BOSS-SEARCH and the other pair-gate outputs | Archived; BOSS-SEARCH deferred | `run_gates._gym_pinned()` | `docs/neural-boss-time-search.md` |
| S1 and the repaired stage-2 policy | Imported by receipt (Ruling 1) | `epoch_import.require_loadable` | — |
| Train and validation case shards, label chunks, `dataset-v1`, `dataset-s3-c1` | Archived, refused | Manifest or chunk revision against the pinned epoch | — |
| PPO checkpoints, S3-C1, `s2-round0` and other run policies | Archived, refused | Mapping suffix, or the run-policy epoch | — |
| Value teachers in `teachers-value.json` (they load the source S1) | Archived, refused | Checkpoint mapping | — |
| Card metadata `card-metadata-gym-1.2.4.json` | Reused after the live fingerprint check | Fingerprint | — |
| Teacher configs (for example `teachers-probe.json`) | Reused; pinned by config SHA | Config SHA | — |

## Receipted imports

A cross-epoch checkpoint or run policy is only usable through a receipted import, and every import needs an explicit user ruling. The code is `src/spire_learn/neural/epoch_import.py` (stdlib only) and `scripts/neural/epoch_import_entry.py`.
- **`RULED_IMPORTS`.** Lists the ruled sources by SHA. Today it holds Ruling 1's S1 and stage-2 policy.
- **The import.** `epoch_import_entry.py --name NAME --source DIR --dest DIR` verifies the source, builds the target, self-verifies it, writes the detached `epoch-import-receipt.json` and publishes with a no-replace rename. `--verify --name NAME --dest DIR --receipt-sha SHA` re-checks a published import.
- **Pins.** A pins PR records each receipt SHA and its target digests in `PINNED_IMPORTS`. `test_pins_match_receipts` (`tests/unit/test_epoch_import.py`) checks them against the tree when `artifacts/` is present.
- **The loading boundary.** `require_loadable` runs inside `checkpoint.preflight_checkpoint` for every purpose, and inside `run_policy._load_run_policy`.
  - In a `RECEIPT_ONLY_EPOCHS` epoch, only the pinned imports load.
  - Warm start from a pinned import is allowed; resume is refused.
  - A relabelled, stripped or edited artifact is refused.
- **Changing the rules.** A new import or a new receipt-only epoch is a code change to these constants, reviewed as identity code.

## Historical gates keep their pins

Historical gates and gate outputs keep the pin sets they were run with. They are never moved to the new release.
- **Distillation gates.** `scripts/neural/distill_gates.py` G5 still requires v1.2.8 (`_gym_v1_2_8`) and refuses a v1.2.9 summary (`test_historical_gate_keeps_its_pins`).
- **Historical gated suites.** Some suites read the pinned revision and template: `--distill-runcases`, `--recipe-eval` and `--full-run-native`. On the new runtime they refuse their old-epoch inputs, which is expected (v1.2.9 ledger Rulings T1-C4 to T1-C6). Rerun them only with current-epoch inputs.

## Re-baseline checks

**ACT2-MIX** (`scripts/neural/act_boss_report.py`) checks Act 2 boss assignment. It was added for the v1.2.9 Act 2 boss fix (`spire-dww`).
- It reads explicit chunk lists, never globs. It refuses an arm with:
  - more than one Gym revision, epoch or learner revision;
  - a coverage gap or overlap against `--indices`;
  - a duplicate seed.
- `--act2-mode presence --min-n 30` gives `PRESENCE-PASS` when all three Act 2 bosses appear. This mode is for `selection-256`-sized arms.
- `--act2-mode distribution --min-n 1000` gives `PASS` when χ² p ≥ 0.001 against uniform thirds and every share is in [0.28, 0.39].
- `n < min_n` is `INSUFFICIENT`, never a pass.
- Counts are conditioned on surviving Act 1, so a skew alone is not evidence of a Gym bug.

**The determinism projection** (`scripts/neural/repin_determinism.py`) compares an old-epoch arm with a new-epoch arm of the same agent.
- **Identities.** It first checks both arms' identities. The old arm's are hard-coded to the v1.2.8 `s1` arm; the new arm's come from `PINNED_CONTRACT` and `PINNED_IMPORTS`. A later re-pin must change these in code.
- **The join.** It joins on (run index, seed) over the full scheduled panel. A dropped, extra or re-seeded run fails.
- **The projection.** It compares the shared-field projection of:
  - every Act 1 fight row;
  - the Act 1 policy-decision prefix (a row without an act inherits the previous row's);
  - for runs that died in Act 1 on the old side, the whole run row.

  Timing, `act_bosses`, `censor_*`, the branch-refusal fields and any new-only field are dropped. Policy SHAs are validated, then normalised.
- **Limits.** The projection carries no combat action trace, so a PASS shows matching Act 1 outcomes and non-combat decisions, not action-by-action equivalence.

Drop-ins instead compare teacher decision rows and full-run rows between releases, under the ruling for that release (see the migration doc).
