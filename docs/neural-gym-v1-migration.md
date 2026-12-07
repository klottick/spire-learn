# Spire Gym 1.0.0 and Standard adoption

Updated **2026-12-07** (current release `v1.2.9`, build `7130cd1`, in its own rules epoch `gym-1.2.9`; `v1.2.8`, build `6062571`, `v1.2.7`, build `07445ce`, and `v1.2.6`, build `c5b79b9`, and `v1.2.5`, build `731fca0`, all drop-ins in the `gym-1.2.4` rules epoch; `v1.2.4`, build `673eb8f`, and `v1.2.0`, build `4d19806`, stay valid; see the re-pin sections). Originally written 2026-11-12 for build `1929e18b`. Spire Learn now selects Gym by the configured revision
and supports the Gym 1.0.0 common, Standard combat and Standard Run contracts.
The native extension revision is
`1929e18b9f44372e020877bd62f2a5c9dee3e64e` (tag `v1.0.0` is `fc3c0118`,
documentation/data only). The release build identity is `release`, clean, with
feature `spire-python/extension`, source digest
`d4b3121226cfbb030b89731ed7ea3773f5c2b44988c9ec01c2355d53f2dfa9b2` and file
digest `dce682976f221f5686d16beda7ced03f0221624da0a9b83e8b5969f7300f60ce`.

## Re-pin to release v1.2.9 (2026-12-04)

Learn's newest templates are `configs/neural/gym-1.2.9/`. They pin Gym release
`v1.2.9`, revision `7130cd19d52d5af6d19c87ed84bf268258029173` (PRs 141 to 143),
under a new rules epoch `gym-1.2.9`. The named Python entry points under
**Learn changes** read the pinned revision from one registry,
`gym_contracts.PINNED_CONTRACT`; the runtime profile and the templates in
`configs/neural/gym-1.2.9/` carry explicit pins, and historical gates keep their
own pin sets. At `d8047e8` the recipe-revision check
(`recipes.require_recipe_revision`) and the checkpoint mode-mapping check
already refuse cross-epoch inputs between `gym-1.2.4` and `gym-1.2.9` in both
directions. Still pending: epoch enforcement on shards and manifests, and the
other consumer guards, are Task 2 work; admitting the two receipted imports of
the user's Ruling 1 (2026-12-03) is Task 3 work. Both tasks are in the re-pin
plan (`docs/superpowers/plans/2026-12-04-gym-1.2.9-repin.md`).

| Item | Value |
| --- | --- |
| Packet | `~/.local/share/spire-gym/evidence/builds/7130cd1/packet/` (read-only; never the network). `sha256sum -c MANIFEST.sha256` in place: 53 OK, 0 failures |
| Wheel SHA-256 | `5e2f9d76626e3ad0b37c32231397baba03d38fdc96c6dfe0aa72b285a6f8ada2` |
| `_native` SHA-256 | `0fb0e359e556fdc3927b91a21a7032adb8c3830619277f531c38c7cc69a5964b` |
| `delivery_manifest_sha256` (SHA-256 of `DELIVERY.md`) | `747c25a602ed4c7d953fae9d387e4b894fc297344ea240939d19a51f1f01875a` |
| Package version | `1.2.9` (wheel `METADATA` and the packet's `package_version`; `build_info()` has no version field) |
| `build_info()` | revision `7130cd19…`, `dirty=false`, `release`, feature `spire-python/extension`, Rust `1.99.0` |
| `source_digest` / `file_digest` | `4a76cd42f6fd7012830cd839b4254c0bf46cbe56632d20bd9657bed3af6813d1` / `fa4e752296898880e17c159965c2e87f5d95967c10297949ce76b15e0e1807cb` |
| Overlay file list | `gym-1.2.9/inputs/overlay-files.json`, SHA-256 `62b8c6a01ed8c76ff5729d6539e3deeff8d8e289613a8ebede438377043f4fd0`: 35 files, 34 hashed `RECORD` rows all verified, no symlinks, read-only |
| Rules IDs | Standard `spire-gym-native-standard-rules-v10` (was v9); M10/Gym66 `spire-gym-native-m10-rules-v7` (was v6; from the packet's `delivery.json`, controller ruling T1-C6); M9 `spire-gym-native-m9-rules-v8` (was v7; live M9 capture) |
| Fingerprints | The packet's `delivery.json` compares all 14 descriptor fingerprints with the intermediate build `3755c18`, and all match. The direct comparison with v1.2.8 covers only the captured descriptors listed under **Descriptors** below, and they agree |
| `rules_epoch` | `gym-1.2.9`; compact mapping `spire-learn-standard-combat-compact-v1@49cd162a…+gym-1.2.9` |

**Learn changes** (PR #171, merge `d8047e8`):
- `GYM_V1_2_9_CONTRACT` with the identities above, and the registry
  `PINNED_CONTRACT`, `pinned_revisions()` and `PINNED_STUDENT_TEMPLATE`.
  `full_run_entry`, `run_cases.RECIPE_GYM_REVISIONS` and every pair gate
  (`run_gates.evaluate_pair`, all nine `PAIR_GATES`) read the registry.
- The seven `configs/neural/gym-1.2.9/` files (runtime profile, five templates
  and the student evaluation template).
- `scripts/neural/capture_gym_descriptors.py` also captures the M9 Run
  environment and returns its rules ID.
- `scripts/neural/capacity_probe_entry.py`: probe cases (a) to (c) of Task 4 on
  a standalone fixture (998 `strike` plus `transmutation`, energy 26,
  `jaw_worm`, HP 999, A20, two potion slots). Each case takes one live step,
  reads `fault_cause`, then closes.
- Gated selector `gated_tests_entry.py --repin-129-gym`: the v1.2.9 stream
  smoke and the two gated compact tests.

**Source checks** (tag `v1.2.9`, staged `source-ref` at `7130cd1`):
- All 25 `search_view.ROOT_REFUSAL_CLASSES` texts occur in
  `crates/spire-core/src/combat/belief.rs` or
  `crates/spire-env/src/public_search.rs`, and
  `git diff v1.2.8 v1.2.9 -- crates/spire-core/src/combat/belief.rs` is empty.
  There is no new root refusal class.
- All 10 `run_recipes.INCOMPATIBLE_REPLAY_MESSAGES` texts occur in
  `crates/spire-env/src/run_replay.rs` or `run_session.rs`. The cited
  `run_session.rs` lines moved to 1465-1468.
- The comments on both constants now name v1.2.9.

**Gated verification** (controller, runtime container, 2026-12-04; learner
`d8047e8`, clean, on the gated root; CPU only). Every run exited 0 with
`learner_changed` false. `R` is the learner root, `A` is
`$R/artifacts/development/neural-combat/gym-1.2.9` and `RC` is
`python3.12 $R/scripts/neural/runtime_container.py --profile $R/configs/neural/gym-1.2.9/runtime.json --root $R --authority "<user authority>"`.

```
RC --entry capture_gym_descriptors.py --output $A/descriptors --cpus 2 --memory 4g --timeout 1800 -- \
   $A/descriptors --revision 7130cd19d52d5af6d19c87ed84bf268258029173 --compact
RC --entry qualify_gym_v1.py --output $A/qualification --cpus 2 --memory 4g --timeout 1800 -- \
   --output $A/qualification --profile-dir $R/configs/neural/gym-1.2.9
RC --entry standard_names_probe.py --output $A/card-metadata --cpus 2 --memory 4g --timeout 1800 -- \
   $R/configs/neural/standard/name-aliases.json
RC --entry soak_gym_v1.py --output $A/soak --cpus 2 --memory 4g --timeout 3600 -- \
   --steps 3000 --output $A/soak --profile-dir $R/configs/neural/gym-1.2.9 --characters
RC --entry gated_tests_entry.py --output $A/gated-repin-129-gym --cpus 4 --memory 8g --timeout 3600 \
   --env SPIRE_LEARN_RUN_NATIVE_INTEGRATION=1 -- --repin-129-gym
RC --entry capacity_probe_entry.py --output $A/capacity-probe --cpus 2 --memory 4g --timeout 1800
```

- **Identity.** `verify_profile` passed on the wheel, `_native` and overlay in
  every run, and every capture's `build_info()` equals the profile's
  `build_identity`. `probe_gym_release.py` was not run: it is a one-use script
  pinned to the 1.0.0 contract and release layout.
- **Descriptors.** Common, Standard combat, catalog, compact Bounds, compact
  Play and Standard Run are byte-identical to `gym-1.2.8/descriptors`. The four
  environment descriptors (Standard combat, compact, compact Play and Standard
  Run) differ only in `rules_id` (Standard v9 to v10); with the wrapper fields
  removed their payloads are byte-identical. The new M9 capture reports
  `spire-gym-native-m9-rules-v8`.
- **Act 2 bosses.** The Standard combat environment's `support.encounters`
  include `champ`, `collector` and `bronze_automaton`, as expected.
- **Qualification.** `qualified_one_reset_per_mode` in all four modes: 4 reset
  calls, 0 step calls.
- **Card metadata.** Fingerprint `effbb810…`, 0 alias rejections.
- **Soak** (3,000 uniformly random legal steps per mode and per Standard Run
  character and ascension). Every entry has status `ok`. Terminals: 755
  standalone, 41 run, 635 Standard standalone and 43 Standard Run; the eight
  character runs (A0 and A20) ended 41 to 92 Runs each.
- **Gated selector `--repin-129-gym`.** 3 tests, OK, no skips (393 s): the
  v1.2.9 stream smoke (2 shards, 0 skipped), compact and dense byte-identical
  policy outputs (Bounds: all four characters, 2,400 decisions; Play: Ironclad
  only, 480 decisions), and the 120-card reset overflow as a driver fault.
- **Capacity probe** (`probe.json` SHA-256
  `cf9092f4618d74de2f4ae03d77bdecebbb70a96744630cb1147a9d36da9b4488`). Each
  case reset with 999 `combat_cards` rows and played action 0 once. The step
  that creates the 1,025th card raised; `close()` then succeeded.

| Case | Exception and text | `fault_cause()` | Batch slot record |
| --- | --- | --- | --- |
| (a) standalone, dense | `RunFaultError` "Run capacity combat_cards: 1025 > 1024" | `{"kind": "capacity", "message": "Run capacity exceeded", "capacity": {"group": "combat_cards", "required": 1025, "capacity": 1024}}` | none |
| (a) standalone, compact Bounds | `RunFaultError` "post-step combat encoding failed" | the same | none |
| (b) vector `freeze`, dense | `BatchFaultError` "native combat fault: batch step failed" (operation `step`, policy `freeze`) | `fault_cause(0)`: the same | `status` `faulted`, `stage` `encode`, `committed` true, `recoverable` false, message "Run capacity combat_cards: 1025 > 1024" |
| (b) vector `freeze`, compact Bounds | as dense | the same | as dense, message "post-step combat encoding failed" |

The cause's `kind` is lowercase `capacity`. The dense scalar text is the same
format the Gym documents for reset and autoreset overflow, so the text alone
does not show the step committed; the vector slot does (`committed` true, stage
`encode`). Task 4 decides how the scalar commit rule reads these shapes.

**Verdict.** Gym v1.2.9 is pinned in rules epoch `gym-1.2.9`. This pass
qualifies the pin only; the selector runs again against the final code.

**Re-pin closed (2026-12-07).** The pending work above has landed:
- the epoch guards on the named consumers (PR #173). `distill_export.critic_scale_record` was guarded in the final-review follow-up (see `docs/gym-repin.md`);
- the receipted Ruling-1 imports and their pins (PRs #174 and #175);
- the Capacity censor (PRs #176 to #179);
- the branch refusals and the comparison tools (PR #180).

Results, receipts, censor counts, the budget and the caveats are in
[the v1.2.9 re-baseline](neural-gym-1.2.9-rebaseline.md). The procedure for
later releases is [`docs/gym-repin.md`](gym-repin.md).

Two notes:
- **Dense Run censor path.** It was not tested natively; the user's ruling of
  2026-12-07 accepts simulated tests plus probe (d) (see the re-baseline).
- **Historical gated suites.** On the v1.2.9 runtime, `--distill-runcases`,
  `--recipe-eval` and `--full-run-native` refuse their gym-1.2.4 inputs. This
  is expected.

## Drop-in v1.2.7 (2026-11-30)

Learn's newest templates are `configs/neural/gym-1.2.7/`. They pin Gym release
`v1.2.7`, revision `07445ce7173f1367cf0d292540870e2f0ff33c67`, as a third drop-in
inside the rules epoch `gym-1.2.4`, on the v1.2.6 precedent below. The `v1.2.6`,
`v1.2.5` and `v1.2.4` contracts, profiles and templates stay byte-identical and
valid, and in-flight or finished work on them still validates. Checkpoints,
run-states tables, recipes and panels cross between all four releases.

| Item | Value |
| --- | --- |
| Packet | `~/.local/share/spire-gym/evidence/builds/07445ce/packet/` (read-only; never the network) |
| Wheel SHA-256 | `292e30f48375b51874ef6a1f57cf3708293155f701075736790c85a65b3a9571` |
| `_native` SHA-256 | `d677bd7749debcea25d2824e59014ca94e8adadabd7dd6d534272fbd61285adb` |
| `delivery_manifest_sha256` (SHA-256 of `DELIVERY.md`) | `c7505b27988c3e36299dc5d25655a55d2e7db3fc67894a48c982ea20a91592cd` |
| `build_info()` | version `1.2.7`, `dirty=false`, `release`, feature `spire-python/extension`, Rust `1.99.0` |
| `source_digest` / `file_digest` | `0b47ff923697281fecab84764d9cc59f638234b68a2c173a596ae22cfcbadebf` / `7e061f23e965e7e1f9be1c0c25b3b723fbdeeb579520ac539cd2ad6e159726d7` |
| Rules IDs | Unchanged: Standard `spire-gym-native-standard-rules-v9`; M10/Gym66 `spire-gym-native-m10-rules-v6`; M9 `spire-gym-native-m9-rules-v7` |
| Fingerprints | All 14 descriptor fingerprints and all 36 frozen replay digests unchanged (packet `delivery.json`: all match the `7e1617e` build) |
| Search and belief contracts | Unchanged: `spire-gym-public-search-v1`, `spire-gym-public-belief-v1` |
| `rules_epoch` | `gym-1.2.4` (shared with `v1.2.4`, `v1.2.5` and `v1.2.6`) |

**Gym changes** (`docs/releases/v1.2.7.md` and `CHANGES.md` at the tag; PR #136, `spire-dtm`; the packet's `delivery.json` lists PR 137 for the merge):
1. Standard Run observations and Standard combat views, dense and compact, fill the
   existing `relics.visible_counter` column (`known = 1` while the relic is owned)
   for 18 persistent relics, following the combat catalog's `relic_counters`
   convention. A relic with no stored counter shows its starting value.
   - Numeric (Neow's Lament and Inserter were already published): Neow's Lament, Inserter, Pen Nib, Nunchaku, Ink Bottle, Happy Flower,
     Incense Burner, Sundial, Girya, Tiny Chest, Omamori, Matryoshka, Wing Boots and
     Circlet.
   - Used or armed: Lizard Tail, Maw Bank and N'loth's Hungry Face (0 unused, 1
     used), and Ancient Tea Set (0 unarmed, 1 armed).
   - Previously only Neow's Lament and Inserter were published, so 16 of the 18 are
     new to the observation. Du-Vu Doll, combat-only counters and hidden latches
     stay unknown (`0`, `known = 0`).
2. No layout, dtype, bound, vocabulary, fingerprint or gameplay change. No frozen
   replay digest changed. Six of the eight Standard Heart pins were re-pinned with
   identical steps, terminal and return (`Ironclad-A20` and `Silent-A0` unchanged).
3. A `PublicSearch` or `PublicRoot` root that owns one of these relics gets a new
   root digest, because the digest hashes the Standard combat view. It draws
   different sampled worlds and `reachable_recipe` starts for the same seed, so
   cross-build comparisons on those roots differ by design.

Checked against the Gym source at the tag: `belief.rs` and `public_search.rs` are
unchanged between `v1.2.6` and `v1.2.7`, so there is **no new root refusal class and
no new fault kind**.

**Epoch decision.** As for v1.2.6: no rules ID, fingerprint or replay digest
changes, so the release stays in `gym-1.2.4`. The observation changes (more
values known in an existing column), so the determinism check below applies
Ruling W rather than demanding byte-identical decisions.

**Student S1.** The combat student S1 now sees these counters at play time; it was
trained when they were unknown. This is the user's decision of 2026-11-30.

**Learn changes.**
- `GYM_V1_2_7_CONTRACT` is `GYM_V1_2_6_CONTRACT` with v1.2.7's revision, build
  identity and smoke tests (`tiered_playouts` stays true). The registry, the
  accepted runtime revisions and every epoch-based revision guard accept it with
  no further code change; resume stays strict.
- `search_view.ROOT_REFUSAL_CLASSES` is unchanged (25 classes). `worker_faults` is unchanged.
- Added the six `configs/neural/gym-1.2.7/` files: the v1.2.6 ones with the
  revision, paths and run output directories changed. The package overlay is the
  wheel extracted unchanged; the dependency venv is v1.2.6's (v1.2.4's).
- `scripts/neural/full_run_entry.py`: only the `root_refusal` docstring now names
  v1.2.7 beside v1.2.5 and v1.2.6, as 0dfd5af did for v1.2.6. The harness has no
  default Gym profile or revision (its student template is distillation-owned), so
  nothing else moved.
- Tests: `tests/unit/test_neural_gym_1_2_7.py`; gated smoke
  `test_standard_stream_smoke_gym_1_2_7` (a gym-1.2.4 table on v1.2.7); the gated
  compact tests also run on v1.2.7.

**Determinism check** (controller, runtime container, 2026-11-30; learner `0024a8c`, clean, on the
gated root). Passed under Ruling W. Every run exited 0 with `learner_changed` false (profile
`configs/neural/gym-1.2.7/runtime.json`; CPU only). Same checks
as v1.2.6, in `artifacts/development/neural-combat/gym-1.2.7/`. Each run goes through
`scripts/neural/runtime_container.py`; `R` is the learner root, `A` is
`$R/artifacts/development/neural-combat/gym-1.2.7` and `RC` is
`python3.12 $R/scripts/neural/runtime_container.py --profile $R/configs/neural/gym-1.2.7/runtime.json --root $R --authority "<user authority>"`.

```
RC --entry search_teacher_entry.py --output $A/entry-smoke --cpus 2 --memory 4g --timeout 1800 -- \
   --recipe $R/configs/neural/baalorlord-standard-gym-1.2.4/recipe.json --train-sample 4 --seed 2026112501 \
   --teacher current --teachers $R/configs/neural/search-teacher-gym-1.2.4/teachers.json --output $A/entry-smoke --workers 1 --parallel 1
RC --entry capture_gym_descriptors.py --output $A/descriptors --cpus 2 --memory 4g -- \
   $A/descriptors --revision 07445ce7173f1367cf0d292540870e2f0ff33c67 --compact
RC --entry qualify_gym_v1.py --output $A/qualification --cpus 2 --memory 4g -- \
   --output $A/qualification --profile-dir $R/configs/neural/gym-1.2.7
RC --entry standard_names_probe.py --output $A/card-metadata --cpus 2 --memory 4g -- \
   $R/configs/neural/standard/name-aliases.json
RC --entry search_teacher_entry.py --output $A/cost-current --cpus 12 --memory 16g --timeout 14400 -- \
   --recipe $R/configs/neural/baalorlord-standard-gym-1.2.4/recipe.json --train-sample 200 --seed 2026112501 \
   --teacher current --teachers $R/configs/neural/search-teacher-gym-1.2.4/teachers.json --output $A/cost-current --workers 1 --parallel 12
```

**Criterion (Ruling W).** Descriptors, qualification and card metadata must be
identical to v1.2.6's. Teacher decision rows and fight rows must be identical to
v1.2.6's (`gym-1.2.6/cost-current`, `runs/gym-1.2.6/value-v2/current-v2-{selection,boss}`)
except on roots that own one of the 16 relics new to the observation (`pen_nib`, `nunchaku`, `ink_bottle`, `happy_flower`, `incense_burner`, `sundial`, `girya`, `tiny_chest`, `omamori`, `matryoshka`, `wing_boots`, `circlet`, `lizard_tail`, `maw_bank`, `nloths_hungry_face` and `ancient_tea_set`),
which are listed and counted. Roots that own only Neow's Lament or Inserter, which
were already published, keep their digests and must match exactly. Any other difference fails the check. The comparison is every shared
key of every decision row except `cpu_seconds`, and `case_id`, `outcome`,
`censor_reason`, `steps` and `hp_after_cleanup` of every fight row.

- **Setup.** The package overlay must be read-only (`chmod -R a-w <site>`, here `gym-1.2.7/site`), otherwise
  `verify_profile` refuses it ("runtime overlay is writable"). The first launch failed that way; clearing the
  write bits changed no content and the failed attempts wrote no output.
- **Entry smoke** (`--train-sample 4`). Passed, 2 victories and 2 deaths, the same shape as v1.2.6.
- **Descriptors.** All ten captures are byte-identical to v1.2.6's (compared by `cmp`; file names carry the revision).
- **Qualification.** Passed (one reset per mode, 4 reset calls, 0 step calls); stdout differs only in the build identity lines.
- **Card metadata.** Fingerprint `effbb810d345e906f6e20b47bd972e35d72ef48141378d54bd28b54afac5f406`, 0 alias rejections.
- **v1 `current` on `--train-sample 200`, seed 2026112501,** compared with `gym-1.2.6/cost-current`.
  **Ruling W holds.** 109 of 200 cases own one of the 16 relics:
  - 99 cases differ (3,298 decision rows, 90 fight rows), all on relic roots; 0 differ on the 91 other cases;
  - decision rows 5,217 to 5,280; 174 victories and 26 deaths on both sides; branch refusals 36 to 37.
- **Panels.** `current-v2` on the selection and boss panels, seed 20261117, compared with
  `gym-1.2.6/current-v2-{selection,boss}`. **Ruling W holds** on both:
  - selection: 128 of 256 cases own one of the 16; 124 differ (3,832 decision rows, 118 fight rows), 0 on the other 128;
    decision rows 6,625 to 6,835; v1.2.6 233 victories, 22 deaths and 1 censored, v1.2.7 235, 20 and 1; refusals 11 to 4;
  - boss: 170 of 256 own one of the 16; 163 differ (6,297 decision rows, 156 fight rows), 0 on the other 86;
    decision rows 8,167 to 8,264; v1.2.6 180 victories, 74 deaths and 2 escaped, v1.2.7 181, 73 and 2; refusals 223 to 195.
    One refusal, "a queued repeat holds a randomly chosen target", is already in `ROOT_REFUSAL_CLASSES`.
  Differing fields were `choice`, `values`, `simulations`, `root`, `branch_refusals` and rows present on one side only.
  The differing cases span 15 of the 16 relics (none own Circlet). Outcome shifts sit entirely on relic roots.
- **Relic-root classification.** Rows carry no relic data, so ownership comes from the run state behind each case
  (`entry.relics` in the `run-states-gym-1.2.4` table for the cost run; for the panels, stored panel files whose
  `content_sha256(manifest.cases)` equals this run's `case_manifest_sha256`, not a rebuild). Caveat: ownership is the
  relic set at the start of the fight, so relics gained in-fight are not tracked; every differing case already owns at
  least one of the 16 at entry. A differing row is attributed to its case, and a fight that diverges counts whole.
  Per-row detail is in `A/ruling-w-{cost-current,current-v2-selection,current-v2-boss}.json`.
- **Gated native tests** on v1.2.7. `--search-value-native` passed (1 test, OK); `--full-run-native` passed (9 tests, 0 skips).
- **Teacher cost unit.** `cpu_seconds_per_searched_decision` was 0.2940, against 0.2916 on v1.2.6 (+0.8%). Panel cost
  for `current-v2` is 0.8467 against 0.8408 on selection (+0.7%) and 0.5075 against 0.4783 on boss (+6.1%, the largest move;
  the boss run ran alone). All are inside plus or minus 15%, so the tree budgets were not re-verified and `teachers.json` is unchanged.
- **Verdict.** v1.2.7 joins epoch `gym-1.2.4` as a drop-in. The combat student S1 plays with the new counters by the
  user's 2026-11-30 decision.

## Drop-in v1.2.6 (2026-11-29)

Learn's newest templates are `configs/neural/gym-1.2.6/`. They pin Gym release
`v1.2.6`, revision `c5b79b9e60c41283760b7418ed26cc6b8edb2dd1`, as a second drop-in
inside the rules epoch `gym-1.2.4`, on the v1.2.5 precedent below. The `v1.2.5` and
`v1.2.4` contracts, profiles and templates stay byte-identical and valid, and
in-flight or finished work on them still validates. Checkpoints, run-states tables,
recipes and panels cross between all three releases.

| Item | Value |
| --- | --- |
| Packet | `~/.local/share/spire-gym/evidence/builds/c5b79b9/packet/` (read-only; never the network) |
| Wheel SHA-256 | `1b5bccdb63745d0c2b82a5b6babc91397e9040b340d98b686ed11f1365728474` |
| `_native` SHA-256 | `6d0744bb2e570dc27d3dbad4672cf6a57ef41a421a3efb750e79792e1e49a77f` |
| `delivery_manifest_sha256` (SHA-256 of `DELIVERY.md`) | `82899b413cf3feb6754a54c219aed6ddb2655db25603b18cac925563e1917841` |
| `build_info()` | version `1.2.6`, `dirty=false`, `release`, feature `spire-python/extension`, Rust `1.99.0` |
| `source_digest` / `file_digest` | `609269a548d4468230c5011faf19e4f5e0f4ce4ef652c73547f93070417ff23c` / `58ce24b6a4a8ddac3254f7a85d8b8ee78a008cc8ac57e945b9959ac8205a130a` |
| Rules IDs | Unchanged: Standard `spire-gym-native-standard-rules-v9`; M10/Gym66 `spire-gym-native-m10-rules-v6`; M9 `spire-gym-native-m9-rules-v7` |
| Fingerprints | All 14 descriptor fingerprints, replay digests and Heart pins unchanged (packet `delivery.json`: all match the `6a05ad3` build) |
| Search and belief contracts | Unchanged: `spire-gym-public-search-v1`, `spire-gym-public-belief-v1` |
| `rules_epoch` | `gym-1.2.4` (shared with `v1.2.4` and `v1.2.5`) |

**Gym changes** (`docs/releases/v1.2.6.md` at the tag; PR #134, `spire-3zm`):
1. A fix for Runic Dome stand-in moves. When an enemy dropped to 0 HP during its
   own move, the public stand-in for that move was the species' first attack,
   whatever its place in the move cycle (a Spire Spear killed in Skewer, a Spire
   Shield killed in Smash). The redrawn worlds then held a history the game cannot
   produce, and the next branch step that stopped at a selection faulted. The
   stand-in is now the first attack the cycle allows. Only those roots get new
   root digests or worlds; they faulted before. Gameplay and every other root are
   unchanged.
2. A new backstop root refusal, `HiddenWorldInvalid`, with the reason "a redrawn
   hidden-move world is not a valid combat state". No supported content is known
   to reach it.
3. Redacted search core faults carry `fault_class`: `kind` from a closed
   vocabulary (`CORE_FAULT_KINDS`) and a static `checkpoint` (or `None`). It is
   an attribute of the scalar `RunFaultError` and a key of the `step_many` and
   `playout_many` fault records. The message (`search core fault (redacted)`) and
   the existing keys are unchanged.

All three were checked against the packet and the wheel's `_native.pyi` and
extension strings, and against the Gym source at `c5b79b9`.

**Epoch decision.** As for v1.2.5: no rules ID, fingerprint or replay digest
changes, so the release stays in `gym-1.2.4`. The one behavioural difference,
the Runic Dome fix, changes search results only on roots that faulted before, so
the determinism check below must reproduce v1.2.5's decisions exactly or report
every differing root for review.

**Learn changes.**
- `GYM_V1_2_6_CONTRACT` is `GYM_V1_2_5_CONTRACT` with v1.2.6's revision, build
  identity and smoke tests (`tiered_playouts` stays true). The registry, the
  accepted runtime revisions and every epoch-based revision guard (the ones
  added for v1.2.5) accept it with no further code change; resume stays strict.
- `search_view.ROOT_REFUSAL_CLASSES` gains "a redrawn hidden-move world is not a
  valid combat state" (25 classes; the other 24 are unchanged at v1.2.6, checked
  against `belief.rs` at `c5b79b9`). The distillation labeller and the full-run
  harness read that set, so they accept the new class and still abort on any
  other unknown text.
- `worker_faults.fault_class_text` appends ` [fault_class kind=K checkpoint=C]`
  to a worker fault's message when the Gym error carries `fault_class`. On v1.2.5
  the attribute is absent and the message is unchanged. The `step_many` and
  `playout_many` fault details are formatted as dicts into the error text, so
  their `fault_class` key already appears there.
- Added the six `configs/neural/gym-1.2.6/` files: the v1.2.5 ones with the
  revision and run output directories changed. The package overlay is the wheel
  extracted unchanged; the dependency venv is v1.2.4's.
- Tests: `tests/unit/test_neural_gym_1_2_6.py`; gated smoke
  `test_standard_stream_smoke_gym_1_2_6` (a gym-1.2.4 table on v1.2.6); the
  gated compact tests also run on v1.2.6.

**Determinism check** (controller, runtime container, 2026-11-29; learner
`0dfd5af`, clean, in an isolated worktree root). Passed. Every run exited 0 with
`learner_changed` false (worktree root, profile `configs/neural/gym-1.2.6/runtime.json`). Same checks as
v1.2.5, in `artifacts/development/neural-combat/gym-1.2.6/`. Each run goes through
`scripts/neural/runtime_container.py`; `R` is the learner root, `A` is
`$R/artifacts/development/neural-combat/gym-1.2.6` and `RC` is
`python3.12 $R/scripts/neural/runtime_container.py --profile $R/configs/neural/gym-1.2.6/runtime.json --root $R --authority "<user authority>"`.

```
RC --entry search_teacher_entry.py --output $A/entry-smoke --cpus 2 --memory 4g --timeout 1800 -- \
   --recipe $R/configs/neural/baalorlord-standard-gym-1.2.4/recipe.json --train-sample 4 --seed 2026112501 \
   --teacher current --teachers $R/configs/neural/search-teacher-gym-1.2.4/teachers.json --output $A/entry-smoke --workers 1 --parallel 1
RC --entry capture_gym_descriptors.py --output $A/descriptors --cpus 2 --memory 4g -- \
   $A/descriptors --revision c5b79b9e60c41283760b7418ed26cc6b8edb2dd1 --compact
RC --entry qualify_gym_v1.py --output $A/qualification --cpus 2 --memory 4g -- \
   --output $A/qualification --profile-dir $R/configs/neural/gym-1.2.6
RC --entry standard_names_probe.py --output $A/card-metadata --cpus 2 --memory 4g -- \
   $R/configs/neural/standard/name-aliases.json
RC --entry search_teacher_entry.py --output $A/cost-current --cpus 12 --memory 16g --timeout 14400 -- \
   --recipe $R/configs/neural/baalorlord-standard-gym-1.2.4/recipe.json --train-sample 200 --seed 2026112501 \
   --teacher current --teachers $R/configs/neural/search-teacher-gym-1.2.4/teachers.json --output $A/cost-current --workers 1 --parallel 12
```

The comparison is every shared key of every decision row except `cpu_seconds`, and
`case_id`, `outcome`, `censor_reason`, `steps` and `hp_after_cleanup` of every fight row.
- **Entry smoke** (`--train-sample 4`). Passed, 2 victories and 2 deaths. Provenance records the live
  `gym_revision` `c5b79b9…`, `source_digest` `609269a5…`, `rules_epoch` `gym-1.2.4`
  and the unchanged recipe SHA-256 `5d53d065…`.
- **Descriptors.** All ten captures are byte-identical to v1.2.5's.
- **Qualification.** Passed (one reset per mode).
- **Card metadata.** Fingerprint `effbb810…`, 0 alias rejections.
- **v1 `current` on `--train-sample 200`, seed 2026112501,** compared with
  `gym-1.2.4/t3/cost-current` and `gym-1.2.5/cost-current`. **Identical** to both:
  - all 5,217 decision rows and all 200 fight rows match;
  - 174 victories and 26 deaths, with 36 branch refusals on each side.
- **Panels.** `current-v2` (the labelling teacher) on the selection and boss panels, seed 20261117, compared
  with `runs/gym-1.2.5/value-v2/current-v2-{selection,boss}`. **Identical** on both:
  - selection: 6,625 decision rows; 233 victories, 22 deaths and 1 censored; 11 branch refusals;
  - boss: 8,167 decision rows; 180 victories, 74 deaths and 2 escaped; 223 branch refusals.
  Every row equals v1.2.5's, so no sampled root was one the fix changes. Those roots faulted on v1.2.5,
  so the fix itself is not exercised here.
- **Gated native tests** on v1.2.6. `--search-value-native` passed (1 test, OK).
- **Teacher cost unit.** `cpu_seconds_per_searched_decision` was 0.2916, against 0.2815 on v1.2.4 (+3.6%) and
  0.2836 on v1.2.5. That is inside plus or minus 15%, so the tree budgets were not re-verified and `teachers.json` is unchanged.
  Panel cost for `current-v2` is 0.841 against 0.848 on selection and 0.478 against 0.470 on boss.
- **Verdict.** v1.2.6 joins epoch `gym-1.2.4` as a drop-in. The distillation dataset (`dataset-v1`) stays as labelled on
  v1.2.5. Chunk 1168, excluded after the `spire-3zm` fault, stays out of it by the user's 2026-11-29 ruling.

## Drop-in v1.2.5 (2026-11-26)

Learn's newest templates are `configs/neural/gym-1.2.5/`. They pin Gym release
`v1.2.5`, revision `731fca0e0341d80e7cf08a8be7a03be1fa32c3f1`, as a drop-in
inside the existing rules epoch `gym-1.2.4`. Unlike the earlier re-pins, this
one opens no new epoch: v1.2.4 checkpoints, run-states tables, recipes and
panels are used unchanged on v1.2.5, and the reverse. The `v1.2.4` contract,
profile and templates stay byte-identical and valid.

| Item | Value |
| --- | --- |
| Packet | `~/.local/share/spire-gym/evidence/builds/731fca0/packet/` (read-only; never the network) |
| Wheel SHA-256 | `02346039385b2135f5e7809b3af98315dca89e07cfd855de59eedfeeaad177cf` |
| `_native` SHA-256 | `67819e119354e3a48e42102d66260055bcde7bed0f22b9e1eb7a84059580cdf2` |
| `delivery_manifest_sha256` (SHA-256 of `DELIVERY.md`) | `c973774e2bc7af2399fe2332c48a5610c5160ad333c6037ae3d78903ccc8836b` |
| `build_info()` | version `1.2.5`, `dirty=false`, `release`, feature `spire-python/extension`, Rust `1.99.0` |
| `source_digest` / `file_digest` | `19854fcccf6bd09ceef036297d4a6ecf9d068d9bbc37968a38de07482f2ce117` / `63533371d420314d41b6307169156e5fe715c41920052f4117d225cf758d6a63` |
| Rules IDs | Unchanged: Standard `spire-gym-native-standard-rules-v9`; M10/Gym66 `spire-gym-native-m10-rules-v6`; M9 `spire-gym-native-m9-rules-v7` |
| Fingerprints | All 14 descriptor fingerprints, replay digests and Heart pins unchanged (packet `summary.txt`: 14 checked, none changed) |
| `rules_epoch` | `gym-1.2.4` (shared with `v1.2.4`) |

**Gym changes** (`docs/releases/v1.2.5.md` in the `source-ref` clone of the
tag): a second native playout rule, `tiered_verbs`
(`spire-gym-public-playout-tiered-v1`), on `playout_many` and
`playout_action`, with `never_verbs` (default `use_potion`, `discard_potion`)
and `last_resort_verbs` (default `end_turn`); it cannot be combined with
`exclude_verbs`. Playout summaries gain `player_gold`, per-slot `potion_kind`
and `potion_present`, and a terminal branch's `player_hp` is documented as HP
after combat cleanup. The existing rule `spire-gym-public-playout-v1`, its
defaults and its results are unchanged.

**Epoch decision.** Learn's rules epochs exist so that weights, tables and
recipes never cross a change in game rules. v1.2.5 changes no rules ID,
fingerprint or replay digest, so it stays in `gym-1.2.4`. The registry gains
`same_rules_epoch(a, b)`: true only when both revisions are registered and
share an epoch that is not `None`. `accepts_recorded_revision(live, recorded)`
is the same revision or `same_rules_epoch`; it replaces the strict
recorded-versus-live revision checks. Records from any other epoch still fail
closed.

**Learn changes.**
- `GYM_V1_2_5_CONTRACT` is `GYM_V1_2_4_CONTRACT` with v1.2.5's revision, build
  identity and smoke tests, and the new capability flag `tiered_playouts=True`
  (False for every earlier contract). Its mode mappings equal v1.2.4's (they
  end `+gym-1.2.4`), so checkpoints load across the two releases in both
  directions; `gym-1.2.0` checkpoints are still refused.
- Epoch checks replace strict revision checks in `recipes.gym_validator`,
  `recipes.require_recipe_revision` (so `stream_runner` and `stream_resume`),
  `search_teacher_entry.py`, `teacher_audit.py`, `baseline_entry.py` (panel
  recipe against the plan) and `boss_winnability._check_live_revision` (so the
  descent-cost entry).
- `search_teacher_entry.py` reads the compact-view capability from the live
  Gym's contract and records the live `gym_revision` and `gym_build`;
  `recipe_sha256` and `states_table_sha256` still name the `gym-1.2.4` recipe
  and table.
- `teacher_audit.py` keeps `rules_epoch` shared across runs, checks each run's
  `gym_revision` against that epoch and records `gym_revision` and `gym_build`
  per run under `provenance.runs` (no longer one shared build at the top).
  Runs of one revision must still agree on `gym_build`. `consistency` keeps
  exact build parity with the run it replays.
- Added the six `configs/neural/gym-1.2.5/` files: the v1.2.4 ones with the
  revision and run output directories changed. The package overlay is the
  wheel extracted unchanged; the dependency venv is v1.2.4's.
- Tests: `tests/unit/test_neural_gym_1_2_5.py`; gated smoke
  `test_standard_stream_smoke_gym_1_2_5` (a gym-1.2.4 table on v1.2.5); the
  gated compact tests also run on v1.2.5.
- Native use of `tiered_verbs` for `no-potions-v2` and `resource-v2` came with teacher value v2 Task 10: `playout_rule_id` records `spire-gym-public-playout-tiered-v1`, and the live capability check refuses Gyms without `tiered_playouts`.

**Determinism check** (Step 3, controller, runtime container, 2026-11-26, learner
`290e6db`, profile `configs/neural/gym-1.2.5/runtime.json`). Every run exited 0 with
`learner_changed` false. **Passed.**

- **Entry smoke** (`--train-sample 4`). Provenance records the live
  `gym_revision` `731fca0…`, `source_digest` `19854fcc…`, `rules_epoch`
  `gym-1.2.4` and the unchanged recipe SHA-256 `5d53d065…`.
- **Descriptors.** All ten captured descriptors (`common`, `standard-combat`,
  its catalog, compact, compact-play and environment variants, `standard-run`
  and its environment) are byte-identical to the v1.2.4 captures.
- **Qualification.** One reset per mode passed.
- **Card metadata.** The fingerprint is `effbb810…`, unchanged, with 0 alias
  rejections. The probe needs the absolute alias path
  `configs/neural/standard/name-aliases.json` as its argument.
- **v1 `current` on `--train-sample 200`, seed 2026112501,** compared with
  `gym-1.2.4/t3/cost-current`:
  - Decision rows (5,217) are equal on every shared key, excluding
    `cpu_seconds`. The only extra key on v1.2.5 is `simulations`, which Learn
    added after the v1.2.4 run.
  - Fight rows (200) are equal on `case_id`, `outcome`, `censor_reason`,
    `steps` and `hp_after_cleanup`.

The Gym's `delivery.json` compares v1.2.5 with its predecessor build
`673887a` (PR #132), not with `673eb8f` (v1.2.4). This check is what bridges
`673eb8f` to `731fca0` for Learn. Audit reports built after this change carry
`gym_revision` and `gym_build` per run under `provenance.runs`, not at the top
level.

## Re-pin to release v1.2.4 (2026-11-25)

Learn's newest templates are `configs/neural/gym-1.2.4/`. They pin Gym release
`v1.2.4`, revision `673eb8f220023b0c95401bbf96bec814a359457b`, under its own
rules epoch `gym-1.2.4`. The `v1.2.0` and earlier contracts and templates stay
byte-identical and valid for those revisions. Nothing crosses between the
`gym-1.2.0` and `gym-1.2.4` epochs: checkpoints, run-states tables, recipes and
panels are regenerated, and each is refused under the other.

| Item | Value |
| --- | --- |
| Packet | `~/.local/share/spire-gym/evidence/builds/673eb8f/packet/` (never the network) |
| Wheel SHA-256 | `5726443b35543f378fdaa6857d6d518132ab460157c1d98e2b0ee3b2a41ce317` |
| `_native` SHA-256 | `c2b1d5352b95a95c246d5992850300b06bb520e858db9b335d640668f3c6e828` |
| `build_info()` | version `1.2.4`, `dirty=false`, `release`, feature `spire-python/extension` |
| `source_digest` / `file_digest` | `194a901c8bff91a5176eb994f5e1b52c70473c3af74ea0cf1c2672cd679f3757` / `934fcd6a297196d493e63ea8ae0bf5f0e5f021de877e9ee646cc5e181a611dfb` |
| Rules IDs | Standard `spire-gym-native-standard-rules-v9`; M10/Gym66 `spire-gym-native-m10-rules-v6`; M9 `spire-gym-native-m9-rules-v7` |
| Fingerprints | Dense, both compact presets, entry-resource descriptor, card metadata and PublicRoot digests are all unchanged from `v1.2.0` (the contract reuses the `v1.2.0` values; the container check verifies them) |
| `rules_epoch` | `gym-1.2.4` |

**Gym changes** (`docs/releases/v1.2.4.md` and the earlier 1.2.x notes): the
rules IDs moved from `v1.2.0` (Standard v7 to v9, M10 v4 to v6); typed engine
`bound` faults (v1.2.2); wider search-root coverage (v1.2.3); and native batched
playouts on `PublicSearch` (v1.2.4: `playout_many`, `playout_action`, rule
`spire-gym-public-playout-v1`). The playout API is used by Task 1c, not this
re-pin.

**Learn changes.**
- Added `GYM_V1_2_4_CONTRACT` to `CONTRACTS_BY_REVISION` (the registry from PR
  #54): the identities above, the entry-resource fingerprint and the v1.2.4
  smoke tests. Its mode mappings end `+gym-1.2.4`; the compact mapping is
  `spire-learn-standard-combat-compact-v1@<preset fingerprint>+gym-1.2.4`.
- The run-states table schema is still `spire-learn-run-states-v1`. A table's
  generation is its recorded Gym revision, as for `v1.2.0`, so a `v1.2.0` table
  and its recipe are refused under `v1.2.4`, and the reverse.
- Added the six `configs/neural/gym-1.2.4/` files (runtime profile and five
  templates), the `v1.2.0` ones with only the revision and epoch changed;
  Standard standalone and the stream use the compact view
  `standard-combat-compact-v1`. The package overlay is the wheel extracted
  unchanged; the dependency venv is `v1.2.0`'s.
- **Typed `bound` faults** (controller ruling C). Native fault text stays
  redacted. When a `RunFaultError` (or a batch fault record) carries the public,
  values-only `bound` dict, Learn copies `counter`, `limit`, `attempted` and
  `power_id` (only those keys, only exact ints or short identifier strings) into
  `DriverFaultEvidence.bound`, the collection `CollectionFault.bound` and the
  runner's `fault` record. A bound fault is still an error: the driver freezes,
  and it is never a loss or a successful truncation.
- Qualification, soak and `validation_profile.py` keep their `v1.2.0` defaults;
  pass `--profile-dir configs/neural/gym-1.2.4` explicitly.
- Tests: contract identities, checkpoints refused across `gym-1.2.0` and
  `gym-1.2.4` in both directions, profile loading, table refusal both ways, the
  bound-field record, and the registry-sites test on the real `v1.2.4` contract.

**Verification** is a controller task in the runtime container; its results are
recorded here when done. The commands are listed in
`.superpowers/sdd/2026-11-25-gym-1.2.3-repin/task-1b-report.md`.

## Re-pin to release v1.2.0 (2026-11-23)

Learn's current templates are `configs/neural/gym-1.2.0/`. They pin Gym release
`v1.2.0`, revision `4d198064b3b568b6f0d08d6e3937d236fbc48e9b`. The `v1.1.1`
contract and templates remain valid for that revision.

| Item | Value |
| --- | --- |
| Wheel SHA-256 | `a9d8cdfb26f0e762baea690c9d88639e1dd172e714024a5029109d367978b297` |
| `_native` SHA-256 | `1f590dcf95d538b88b9b639d71783289281741a37f7884e412be55babc12970b` |
| `source_digest` / `file_digest` | `4cd56ee7f22dd8303f7d5ff293d88fd65f6071088a00dab73e5c1b176dbe7508` / `888d789820040c3dc9a795850f75580eb5e31bfb6760c3e1809933ad966561bd` |
| Rules IDs | Standard `spire-gym-native-standard-rules-v7`; M10/Gym66 `spire-gym-native-m10-rules-v4` |
| Dense fingerprints | Unchanged from `v1.1.1` (Standard combat `5d8147e1...`, Standard Run `bf8e1d11...`) |
| Compact combat view | Schema `spire-gym-standard-combat-view-compact-v1`; `standard-combat-compact-v1` is `49cd162afb9710bc6a27ed78eb6ef6dd84af83ae20317e0fffb106b5963ec3e8`, `standard-combat-compact-play-v1` is `fbfade07003bd64ad6071243ec3a52e23413c88c5758ca702a515945935439ae` |
| `rules_epoch` | `gym-1.2.0` |

**Gym changes** (`docs/releases/v1.2.0.md`): the combat-entry resource
descriptor, an opt-in compact standalone combat view, wider public search roots
and a card-queue order fix that changes gameplay and so the rules IDs.

**Learn changes.**
- Added `GYM_V1_2_0_CONTRACT`, which records the two compact fingerprints.
- **Compact Standard combat view** (Task 3). `[environment]` selects the layout:
  `standard_view_layout = "compact"` with `standard_view_preset` and the
  preset's fingerprint as `standard_view_fingerprint`. Dense stays the default
  and is the only layout before `v1.2.0` or in `standard-run`. The `v1.2.0`
  `standard-standalone` and `standard-stream` templates use
  `standard-combat-compact-v1`. Compact frames keep their narrow dtypes and rows
  through snapshot, validation, hashing and transfer; values widen to int64 on
  the device, and the two capacity-dependent inputs (known-coverage means, the
  sampled dispatch width) use the dense row counts. A gated test showed equal
  encoded features, critic values, logits and sampled and greedy actions, byte
  for byte on CPU, for 2,400 decisions from real v1.2.0 entries of all four
  characters (3,128 frames including 104 terminal frames) and for 480 decisions
  at the play preset's capacity edge (96 cards, 32 relics); that is the evidence,
  not a proof for every state. A compact config's raw-mode mapping is
  `spire-learn-standard-combat-compact-v1@<preset fingerprint>+gym-1.2.0`
  (standard-standalone only), so dense and compact checkpoints never load into
  each other. A capacity overflow is a `DriverFault`. Shard and panel entry
  validation constructs a dense environment without resetting, so a compact
  overflow would first appear at reset in training or a panel; baseline plans
  refuse the play preset for that reason. Throughput:
  `docs/neural-throughput-gym-1.2.0.md`.
- Added the six `configs/neural/gym-1.2.0/` files (runtime profile and five
  templates). The package overlay is the wheel extracted unchanged; the
  dependency venv is `v1.1.1`'s.
- Qualification, soak and `validation_profile.py` now default to the new profile.
- Tests reject checkpoints across `v1.1.1` and `v1.2.0` in both directions.

**Verification** (2026-11-23), all through `runtime_container.py` with exit
status 0 and `learner_changed: false`; outputs under
`artifacts/development/neural-combat/gym-1.2.0/`, which Git ignores.
- **Release.** Wheel and `_native` hashes match; `build_info()` matches the
  table, `dirty=false`.
- **Descriptors.** Four of six files are byte-identical to `v1.1.1`'s. The two
  Standard environment specs differ only in `rules_id` (v6 to v7).
- **Qualification.** `qualified_one_reset_per_mode` in all four modes.
- **Soak.** `soak_gym_v1.py --steps 3000 --characters` passed with no contract
  fault; its result equals the `v1.1.1` soak's under the same seeds, so it shows
  the adapters accept the build, not that the new rules are covered.
- **Card metadata.** The Gym's fingerprint is `effbb810...`, equal to the
  alias table's `gym_card_metadata_fingerprint`.

## Re-pin to release v1.1.1 (2026-11-16)

Learn's current templates are `configs/neural/gym-1.1.1/`. They pin Gym release
`v1.1.1`, revision `e3c13836bd1458be8a87b93160f5c350f78fcd80`. Unlike `v1.1.0`,
this release changes gameplay, so its rules IDs change too.

| Item | Value |
| --- | --- |
| Wheel SHA-256 | `fd4b6a2e50cca78ad2776b66694f7696ec74ee787db6e6cbe690f4c1fa81eb62` |
| `_native` SHA-256 | `eaeb61d767a53731f0cc2a2d8e0222db8298a4f0b6d1c3ea3c55cb3e0d4348e5` |
| `source_digest` / `file_digest` | `82b4384a1e51e57de7c0243c9e7a6a053b8aad9fdd4bb525610800418a5e5ad0` / `9ec87b6bf319ac24b4c055a89b87b65c65f1429798eb3cd59fb9ef77fbe1e1f8` |
| Rules IDs | Standard `spire-gym-native-standard-rules-v6`; M10/Gym66 `spire-gym-native-m10-rules-v3` (M9 moves to v4; Learn has no M9 mode) |
| Fingerprints | Unchanged: descriptors are byte-identical to `v1.1.0` apart from the two Standard environment specs' `rules_id` |
| `rules_epoch` | `gym-1.1.1` |

**Gym changes**, from the release notes (`docs/releases/v1.1.1.md` at tag
`v1.1.1`). A stress campaign found twelve gameplay faults; each fix follows the
original game:
- **End of combat.** A Smoke Bomb escape ends the battle like a win, so victory
  relics fire. Meat on the Bone checks its threshold before other heals.
- **Card cost.** A card's cost no longer depends on having a target, so
  Infernal Blade with no targetable enemy no longer faults.
- **Time Warp.** Its twelfth card can come from Distilled Chaos or a repeat.
- **Events and relics.** Omamori against event-transform curses; Tomb of Lord
  Red Mask with Ectoplasm.
- **Enemies.** An enemy dies only once, a Bronze Orb's Stasis card returns
  once, and The Boot no longer overspends the Heart's Invincible.
- **Choices and hand.**
  - A repeated card waits for an earlier open choice.
  - Nightmare works when Foresight's Scry opens first.
  - Retained cards return before Dead Branch, Dark Embrace and Feel No Pain
    act, so the hand stays within 10.

**Behaviour change.** When nothing can be targeted, observations now show a
known `effective_cost`, and cost-reading effects act there. The layouts are
unchanged. Watcher's draw-pile views also show costs in every window.

**Learn changes.**
- Added `GYM_V1_1_1_CONTRACT`, its own epoch and the five
  `configs/neural/gym-1.1.1/` profiles.
- Qualification, soak and `validation_profile.py` now default to them.
- Tests reject checkpoints across `v1.1.0` and `v1.1.1` in both directions.
- `v1.1.0`, `8726d467` and their templates remain valid for their own revisions.

**Verification** (2026-11-16). All checks ran through `runtime_container.py`,
each with exit status 0 and `learner_changed: false`.
- **Release.** The wheel and `_native` hashes match the release.
  `build_info()` matches the table, with `dirty=false`.
- **Descriptors.** Four files are byte-identical to `v1.1.0`'s. The two Standard
  environment specs differ only in `rules_id` (v5 to v6).
- **Qualification.** `qualified_one_reset_per_mode` in all four modes.
- **Soak.** `soak_gym_v1.py --steps 3000 --characters` passed with no contract
  fault. Every count equals the `v1.1.0` soak's under the same seeds, so these
  random rollouts did not reach the fixed paths. The soak establishes that the
  adapters accept the new build, not that the fixes are covered, including the
  no-target cost change.

The gated tensor tests were not repeated, for the same reason as for `v1.1.0`:
Learn's code under test is unchanged, and the descriptors match.

Outputs are under `artifacts/development/neural-combat/gym-1.1.1/`, which Git
ignores.

## Re-pin to release v1.1.0 (2026-11-16)

Learn's current templates are `configs/neural/gym-1.1.0/`. They pin the stable
Gym release `v1.1.0`, revision `26615ef470e420114f29a208103260b517ee4906`. Its
engine source is the same as `8726d467`'s; only the package version moved from
1.0.0 to 1.1.0. Between the two commits Gym changed 13 files: release notes,
version strings and lockfiles. The `8726d467` contract, templates and baseline
remain valid for that revision.

| Item | Value |
| --- | --- |
| Wheel SHA-256 | `b90f599e6a0d3106836e013cb2682d4213db6df7a0d3f37f4d4cfc80b853a54b` |
| `_native` SHA-256 | `55f60b4b76279f894d6c09c643da90086d3c44b5d2ef12c723d2640b4ddf324f` |
| `source_digest` / `file_digest` | `35ea001a49233209132ede98c85ffe9943e0e5366bad8e2876757a4865becaef` / `9e6eab51ad85b7c42917fefbe518796cb3b4517f0d2282c5f6480d2d0abd8867` |
| Rules IDs | Unchanged from `8726d467`: Standard `spire-gym-native-standard-rules-v5`; M10/Gym66 `spire-gym-native-m10-rules-v2` |
| Fingerprints | Unchanged: every captured descriptor is byte-identical to `8726d467`'s |
| `rules_epoch` | `gym-1.1.0` |

**Separate epoch.** By user decision, `v1.1.0` gets its own `rules_epoch` even
though its behaviour matches `8726d467`. Checkpoints and mappings do not cross
between the two builds in either direction, and tests pin both rejections. The
`8726d467` baseline therefore stays an `8726d467` result. Training on `v1.1.0`
starts from fresh weights.

**Learn changes.**
- Added `GYM_V1_1_0_CONTRACT` and the five `configs/neural/gym-1.1.0/` profiles.
- `qualify_gym_v1.py` and `soak_gym_v1.py` now default to these profiles.
- Added `configs/neural/profile-gym-1.1.0/` for the throughput profile. Its
  template is the `8726d467` baseline template re-bound to `v1.1.0`.

**Verification** (2026-11-16). Every check ran through
`scripts/neural/runtime_container.py`. Each finished with manifest exit status 0
and `learner_changed: false`.
- **Release.** The wheel hash and the extracted `_native` hash match the release.
  `build_info()` matches the table above, with `dirty=false`.
- **Descriptors.** `capture_gym_descriptors.py` output is byte-identical to the
  `8726d467` capture for all six files, including both Standard environment specs.
- **Qualification.** `qualify_gym_v1.py` reports `qualified_one_reset_per_mode`:
  four adapters and four resets, with no training imports.
- **Soak.** `soak_gym_v1.py --steps 3000 --characters` passed. Every mode count
  and every per-character A0/A20 Standard Run count is identical to the
  `8726d467` soak under the same seeds.

The gated tensor tests were not repeated. They test Learn's model, distribution,
PPO and checkpoint code against Gym descriptors. That code is unchanged, and the
descriptors and driver behaviour are identical to `8726d467`, where those tests
passed 34/34 on both CPU and GPU.

Outputs are under `artifacts/development/neural-combat/gym-1.1.0/`, which Git
ignores.

## Re-pin to build 8726d467 (2026-11-15)

Learn's current templates are `configs/neural/gym-8726d467/`. They pin Gym
revision `8726d467ad8579730ddf4fa236b24aeb2206b71a`, still version 1.0.0, from
Gym PR 112. The `1929e18b` contract and its `configs/neural/gym-v1.0.0/`
templates stay valid for that revision.

| Item | Value |
| --- | --- |
| Wheel SHA-256 | `96321606aa43ef73d50af4e6ed8d401aee26b88bc1044b16132935fd9c379fb7` |
| `_native` SHA-256 | `7019351538ae567abc2ffd7f40cc98d5c83419065685fcae12e13dd83867c86d` |
| `source_digest` / `file_digest` | `73f554e2a9a2cb20c23efff0daba83e4ff6a6bcd90e0fbd33b48f8534bce1d7a` / `98db0a9ac92e05c45424fb5658485ed16ee92a0cfcd49063728c2d9a905a6ccf` |
| Rules IDs | Standard `spire-gym-native-standard-rules-v5`; M10/Gym66 `spire-gym-native-m10-rules-v2` (`1929e18b`: `v3` / `v1`) |
| Fingerprints | Unchanged: every descriptor is byte-identical to the `1929e18b` fixtures |
| `rules_epoch` | `gym-1.0.0+8726d467` |

**Learn changes.** Each `GymContract` now carries its own `m10_rules_id` and
`standard_rules_id`. The drivers and run metadata read these from the
configured revision instead of hard-coded literals. A config therefore always
expects its own release's rules IDs, and a mismatched build fails closed.
`scripts/neural/qualify_gym_v1.py` and `soak_gym_v1.py` take `--profile-dir`,
defaulting to the current templates.

**Gym changes in this build** (see the packet's `DELIVERY.md`):
- **Speed.** Batch steps are faster, with byte-identical observations.
- **Compact observations.** `observation="compact"` is new and opt-in. Learn
  does not use it yet: its parser assumes the dense int64 layout.
- **Former fault paths fixed** (spire-3xq, Standard rules v4):
  - Berserk grants stacks above four;
  - queued Fire Breathing hits keep their damage;
  - post-victory cleanup opens no player choice;
  - a choice between a finished card and its queued repeat resolves before the
    repeat;
  - the 999 generated-card bound reports a typed `Unsupported`;
  - inconsistent offered choices keep an `Invariant` fault.
- **Shops** (spire-0kr, Standard rules v5). The Courier restocks each bought
  row in place, and Circlet costs 400 in a shop.

Rules changed while fingerprints did not. The new `rules_epoch` therefore
rejects `1929e18b` checkpoints and mappings, and vice versa. Results from the
two builds are not interchangeable.

**Verification** (2026-11-15). All runs used the offline runtime container
described below.
- **Packet.** All 84 `MANIFEST.sha256` entries verify. `build_info()` matches
  the table above, with `dirty=false`.
- **Descriptors.** Captured descriptors and the Standard catalog are
  byte-identical to the `1929e18b` fixtures. The Standard environment specs
  differ only in `rules_id`.
- **Qualification.** `qualify_gym_v1.py` reports `qualified_one_reset_per_mode`:
  four adapters, four resets, zero steps and one close each.
- **Soak.** `soak_gym_v1.py --steps 3000 --characters` passed with no contract
  fault: 3,000 steps in each of the four modes, plus 3,000-step Standard Runs
  for every character at A0 and A20.
  - The counts equal the `1929e18b` soak's under the same seeds, so these
    random rollouts did not reach the changed gameplay paths.
  - The soak therefore establishes adapter acceptance of the new build, not
    coverage of those fixes.

Outputs are under `artifacts/development/neural-combat/gym-8726d467/`, which
Git ignores.

## Contract identities

The wheel and native extension hashes below identify the local release packet;
the view fingerprints identify the public schemas Learn validates.

| Item | Gym 1.0.0 identity |
| --- | --- |
| Native build revision | `1929e18b9f44372e020877bd62f2a5c9dee3e64e` |
| Tag | `v1.0.0` = `fc3c0118` (docs/data only) |
| Build state / profile / features | clean / `release` / `spire-python/extension` |
| Source digest | `d4b3121226cfbb030b89731ed7ea3773f5c2b44988c9ec01c2355d53f2dfa9b2` |
| File digest | `dce682976f221f5686d16beda7ced03f0221624da0a9b83e8b5969f7300f60ce` |
| Wheel SHA-256 | `d157065d9389c92094bef34fc3a58024dd7c2632486dd60a7b4a9f6ace4774ad` |
| `_native` extension SHA-256 | `5398d2fd591e025f84435efb4d80909995a764303ce0bc6d87d74c68d4be88cf` |
| Common combat view v1 | `4c73f7de04d7b2875f473f8034c1cbacf984ea2d52d0a9428289c30cf1dff463` |
| Policy Run v3 | `28d92d89c437eea7fdc260240585bca466dee1fd74b9b3eb38513d2b34b0be64` |
| Card metadata v1 | `effbb810d345e906f6e20b47bd972e35d72ef48141378d54bd28b54afac5f406` |
| Standard combat view v1 | `5d8147e13ded030c7faa501a8202eb2588915c2e1330b30cac5b06afc9f9916e` |
| Standard Run observation v1 | `bf8e1d111bbf2171594231b99d8d6b701244249abfbb90a11e86c4b4a405f7ae` |

These values are the verified release identity recorded in the
[Gym 1.0.0 design](superpowers/specs/2026-11-11-gym-v1-standard-design.md).
Learn's `GYM_V1_CONTRACT` requires the native build identity, clean state and
the selected revision. Shared fingerprints do not select a contract: the
configured revision is authoritative.

## Learn adapters and decisions

The authored templates are
`configs/neural/gym-v1.0.0/{standalone,run,standard-standalone,standard-run}.toml`.
The two Standard modes use Standard combat features and public legal actions.
Standard standalone uses `StandardCombatVectorEnv`; Standard Run uses scalar
`RunEnv(profile="standard")` with one row and one worker. Its Run-mode driver is
batch-1. At noncombat Run boundaries Learn continues to use its existing random
controller; a learned Run policy is not part of this migration.

The contract is chosen by Gym revision, because common and Run fingerprints
are shared by earlier releases. `rules_epoch="gym-1.0.0"` is included in the
new raw-mode mappings. Gym changed rules without changing all schema
fingerprints, so this migration requires fresh weights. Earlier checkpoints
are rejected under the new epoch even when their tensor shapes match; their
identities and historical records remain tied to their original contracts.

`COMMON_V1` routings include `combat`, `combat_selection` and `noncombat`.
Standard combat also supports those routings and the `escaped` outcome. An
escape settles naturally with reward 0: it is neither a win nor a death, fault
or retry. Run-mode escapes continue the Run.

Both Standard modes run through the existing collector and runner by driver
family: `standard-standalone` behaves as standalone combat and `standard-run`
as combat inside a Run. Rollouts, identities and run metadata keep the exact
mode, and run metadata records the Standard profile, content, rules and reward
identities. Curriculum case sampling, scenario streams and calibration remain
legacy Ironclad standalone features.

### Conformance with the real 1.0.0 build

Native qualification and a driver soak found three Standard-only differences
from the common view. Learn now accepts each one explicitly, per view:

- Hidden draw-pile cards are `combat_cards` rows in zone `draw` with
  `zone_position` −1 and known 0 (descriptor `semantics.draw_rows`). This is the
  only unknown non-reference value that is not padding. The model already
  zeroes unknown numeric inputs.
- Potion capacity (16) exceeds every character's slots. Real empty slots are
  known zeroes, and unused capacity rows are unknown zeroes. Empty orb slots are
  also published as known zeroes. The common view keeps its rule that every
  empty potion slot is a known zero.
- A `standard-combat-v1` episode ends at the combat's own terminal, before Run
  settlement. Gym keeps the lifecycle active with phase `terminal` and reports
  the result in `terminal_reason` and the HP fields. Learn's adapter settles
  that visit as standalone combat does: inactive, with `last_exit` built from
  `terminal_reason`, the HP fields and the case's own catalog encounter. A
  terminal with no recognised reason is a contract fault.

## Rules changes affecting comparability

Gym 1.0.0 changes the rules represented by the combat score, independently of
the schema identity. Old panel results such as **41/64** and **35/64** therefore
cannot be compared as if they came from the same game. A fresh-weight
experiment on this release needs its own development baseline and selection
process.

- **Turn order** changed, affecting when player and enemy effects resolve.
- **Louse openings** changed, changing initial enemy behavior and damage.
- **Lagavulin** woken by Poison no longer keeps its Block.
- **Burning elite buffs** now scale with act; the power identifier was renamed
  from `regeneration` to `regenerate`.
- **Autoplayed cards** (for example Havoc, then Exhume) no longer keep their
  free-play waiver.
- **Stasis** changed its roll mapping, altering the selected card outcomes.
- **Power row order** changed in public observations, affecting the mapping of
  categorical rows even when the information remains public.

These rule and ordering changes alter encounters, action consequences or the
meaning of categorical positions. Matching dimensions or relabeling a
checkpoint fingerprint cannot establish score comparability.

## Privileged surfaces

Only public observations, public lifecycle fields and legal action masks reach
the learner. The following Gym surfaces must never be copied to policy or critic
features, lifecycle data or ordinary logs:

- `diagnostic()` and `effective_seed`;
- `exact_checkpoint`, `exact_restore`, `exact_fork` and `from_record`;
- `record` and `reproduction`;
- `take_completed_records()` and `take_fault_records()`;
- `np_random`.

Batch `diagnostics()` is reserved for fault evidence only. It is not an actor or
critic input. Public project seeds are not a substitute for original-game RNG
parity; RNG-001 and TIME-001 qualifications remain in force.

## Known limits

- Gym 1.0.0 delivers PublicSearch branching and tactical starts on Standard
  roots. Learn has not integrated PublicSearch or tactical-start curricula;
  both are follow-up work.
- Run noncombat decisions still use the random controller.
- No training run was part of this migration, and no learned policy was
  evaluated on 1.0.0.
- The soak below uses uniformly random legal actions. It establishes that
  Learn's adapters accept real 1.0.0 frames and boundaries; it does not
  establish playing strength or full rules coverage.
- Standard standalone was soaked with the single authored Ironclad case;
  other characters were soaked through Standard Runs.
- Simulator results do not establish transfer to the original game.

## Qualification status

**Qualified on 2026-11-12** against the verified release build. Every run
used the offline runtime container `spire-learn/task8-python:cuda-setup-20261028-a`
(`--network none`, read-only root, repository mounted read-only), the existing
locked dependency environment and the read-only 1.0.0 overlay. Nothing was
installed.

- **Build identity.** The wheel (`d157065d…`) and `_native` (`5398d2fd…`)
  hashes matched the release. `build_info()` reported revision `1929e18b…`,
  `dirty=false`, profile `release` and the published source and file digests.
- **Descriptors.** Fixtures captured with `scripts/neural/capture_gym_descriptors.py`
  matched all three published fingerprints. Common view v1 is byte-identical to
  the `afb51f5` fixture, and the Standard Run combat view equals the standalone
  Standard combat view.
- **Qualification.** `scripts/neural/qualify_gym_v1.py` exited 0 with status
  `qualified_one_reset_per_mode`: four adapters, four resets, zero steps, each
  driver closed once, and no training imports. The first two attempts failed
  on the draw-row and empty-slot differences above. Their outputs are kept
  beside the passing one.
- **Driver soak.** `scripts/neural/soak_gym_v1.py --steps N --output DIR`
  drives Learn's four real drivers with uniformly random
  legal actions; no learning was involved.
  - 3,000 steps each in `standalone`, `run`, `standard-standalone` and
    `standard-run`: 755, 41, 635 and 43 terminals respectively.
  - 2,000 Standard Run steps for each character at A0 and A20, ending 315 Runs
    in total.
  - It exposed the unsettled Standard terminal, and passed with no contract
    fault after the fix.

The generated outputs are under `artifacts/development/neural-combat/gym-v1.0.0/`
(`qualification/`, `qualification-failed-1/`, `qualification-failed-2/` and
`debug/`), which Git ignores.

## Drop-in v1.2.8

Spire Gym v1.2.8 (`6062571f6023f14ba64276776e4a65f5967a0189`) joins the
`gym-1.2.4` rules epoch. The v1.2.7 and v1.2.8 delivery packets agree on all
descriptor fingerprints and rules IDs. The v1.2.8 templates and runtime profile
are in [configs/neural/gym-1.2.8](../configs/neural/gym-1.2.8/). They use a
release-specific wheel, native extension and build identity.

Standard Run now constructs the Act 1 map before Neow. At Neow and its
floor-0 follow-ups, Gym publishes the act boss, map nodes, map edges and zero
Winged Greaves moves. The current node stays unknown until the first map move.
Act transitions still hide the boss until the next map is available. Learn's
floor-0 log rows use the logged Act 1 boss, then an injected boss source, then
`boss_unknown`.

The public search refusal set still contains 25 classes. The determinism check
passed Ruling AE at gated root `e70a839` with
`configs/neural/gym-1.2.8/runtime.json`. Gym v1.2.8 matches v1.2.7 everywhere
except observations at floor-0 Neow and Neow follow-up boundaries.

| Check | Result |
| --- | --- |
| Entry and qualification | Entry smoke OK (4 cases), 9/9 descriptors byte-identical to Gym v1.2.7, qualification passed, and card metadata fingerprint `effbb810…` unchanged. |
| `current` teacher, `--train-sample 200`, seed `2026112501` | Zero differences across 5,280 decision rows and 200 fight rows. Both builds recorded 174 victories and 26 deaths. Cost unit 0.2977 vs 0.2940 (+1.3%, no recalibration). |
| Full runs, selection-256 Ironclad runs 0–63, research seed `2026120101` | Same code under both profiles with the S1 student and stage-1 v1 player (full, keys on). Zero differing rows in `runs.jsonl` (64), `fights.jsonl` (524), and `policy_decisions.jsonl` (2,053), excluding timing fields. Both builds recorded 64 deaths, mean floor 15.23, and 551 probe calls. |
| Native on v1.2.8 | `--live-reader-check` 5 OK, with empty floor-0 log/live diffs and a known Neow boss encounter. `--search-value-native` OK. `--full-run-native` 11/11 OK. |
