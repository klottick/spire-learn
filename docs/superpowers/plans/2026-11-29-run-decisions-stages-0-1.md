# Run Decisions Stages 0–1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:**
- Build Baalorlord's decision dataset for all four characters (stage 0).
- Ship an Ironclad stage-1 run player. It combines imitation-trained heads, `path-rules-v1` with a measured elite-readiness probe, and keys. Gate R2 tests it against `noncombat-heuristic-v1`.

**Architecture:**
- **One canonical run-state record and option list.** Two sources produce it: the live Gym Run observation and a log floor rebuilt by the existing `run_states` reconstruction.
- **Dataset.** Stdlib code turns the logs into decision rows.
- **Policy.** A small torch option scorer trains on CPU in the runtime container.
- **Harness.** The full-run harness gains a character, panels, keys and a pluggable non-combat player. The stage-1 player routes each boundary:
  - learned heads for the strong decision types;
  - `path-rules-v1` for the map;
  - key rules;
  - the heuristic for everything else, counted.

**Tech Stack:**
- Python 3.12, stdlib in `src/` and `tests/unit`.
- numpy and torch only inside the runtime container (`scripts/neural/runtime_container.py`), with gated tests through `gated_tests_entry.py`.
- Spire Gym v1.2.6 (`configs/neural/gym-1.2.6/runtime.json`), rules epoch `gym-1.2.4`.
- **CPU only:** the GPU is held by the petranaki pilot, and nothing in this plan uses it.

**Spec:** `docs/superpowers/specs/2026-11-29-run-decisions-design.md`. Read it first. Also read:
- `docs/neural-full-run-panel.md` (the harness and gate R1);
- `docs/neural-distillation-gym-1.2.4.md` (S1);
- `src/spire_learn/neural/run_states.py` (the reconstruction conventions in its docstring);
- `src/spire_learn/neural/noncombat_heuristic.py` (how a Run observation is read).

## Global Constraints

- **Public observations only.** Policies, rules and the probe never read seeds (including the logs' `seed_played`), RNG state, draw order, unrevealed map content, privileged checkpoints or diagnostics.
- **Map columns:** the allow-list is `floor, x, y, kind, burning, visited, revealed`. `resolved_room` may be read only for nodes with `visited == 1`.
- **Faults are errors.** A fault is never a loss or a truncation, and nothing is silently retried. A failed chunk leaves no `summary.json`.
- **Baalorlord-derived data** (decision rows, coverage files, checkpoints trained on them) lives under `artifacts/` only, is never committed, and is published as aggregates only.
- **Gym checkouts are never modified.** `~/repos/spire-lab` may be read, read-only, for event option orders and pool constants, cited as `file:line` in configs.
- **No installs.** `tests/unit` stays stdlib-only. Tests that import numpy, torch or the Gym go in `tests/neural` or `tests/integration` and run through `gated_tests_entry.py` routes.
- **Repo tree and containers.** Never edit or commit the repo tree that a running container mounts. Container runs on unmerged commits use the gated root `~/repos/spire-learn-gated`, a detached checkout.
- **Container paths are absolute.** The container cwd is `/tmp`. An entry's `--output` lies inside `SPIRE_LEARN_RUNNER_OUTPUT`.
- **No GPU.** The training entry pins `device="cpu"` and refuses if CUDA is requested.
- **Experiment records.** Every result records the Gym revision and dirty state, the profile, config hashes, seeds and budgets.
- **Commits** end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Each task is a PR to klottick/spire-learn. Behaviour code gets two reviewers; docs, configs and tests get one.

## Pinned constants

| Name | Value |
|---|---|
| `GYM_REVISION` (v1.2.6) | `c5b79b9e60c41283760b7418ed26cc6b8edb2dd1` (`configs/neural/gym-1.2.6/runtime.json`; the harness guard accepts any revision in epoch `gym-1.2.4`) |
| `SPLIT` | `standard_stream.run_split(run_id)`; `run_id = str(as_int(run["timestamp"]))`, as in `run_states.state_at` |
| `STRONG_TYPES` | `card_reward`, `boss_relic`, `campfire`, `smith_target`, `event`, `sapphire` |
| `WEAK_TYPES` | `neow`, `shop_buy`, `shop_purge` (written to a separate file; not used for training in stage 1) |
| `ACCEPT_SHARE` | 0.95 rebuilt and mapped, per (character, strong type) |
| `CHAR_BLOCK` | `{"ironclad": 0, "silent": 1, "defect": 2, "watcher": 3}[character] * 2**22` |
| `PANELS` | `r1-64`: legacy and unchanged (Ironclad, partition `selection`, ordinals `2**34 + i`; its `--smoke` stays `2**34 + 64 + i`). `selection-256`: partition `selection`, ordinals `2**34 + CHAR_BLOCK + i`, `i < 256`. `final-512`: partition `final`, ordinals `2**34 + CHAR_BLOCK + i`, `i < 512`. `smoke`: partition `selection`, ordinals `2**35 + CHAR_BLOCK + i` |
| `R2_SEED` | 2026112901, the research seed for every R2 arm |
| `R2_ALPHA` | 0.05, two-sided, exact sign test on discordant pairs |
| `RANK_KEY` | `(floors_reached, heart_victory)` compared lexicographically |
| `PROBE_FIGHTS` | 2 per act elite; 1 per (act elite, burning type) for the emerald probe |
| `READY` | no deaths and mean HP loss ≤ 0.40 × current HP, over the 6 fights (3 elites × 2) |
| `READY_BURNING` | no deaths and mean HP loss ≤ 0.30 × current HP, over the 12 fights (3 elites × 4 burning types) |
| `HP_LOSS` | `hp_start - hp_end` for one probe fight. A death or a capped fight counts as `hp_start`. Healing can make it negative, and it is not clamped |
| `TRAIN_SEED` | 20261129 |
| `S1` | `artifacts/development/neural-combat/distill/train/s1-pilot`, final S1 seed 1, used as `student:<absolute path>` |

## Rulings (why, and the cost if wrong)

1. **The Heart smoke is scaled down.** The Gym has no public way to start a Standard Run in Act 3 or 4. Its Heart routes are Rust test fixtures. So Task 10 plays smoke runs and asserts the key and Act 4 mechanics on whatever they reach, and unit tests cover key handling on synthetic observations. The R2 panel then serves as the deep check: an Act 4 fault there aborts its chunk as an error. *Cost if wrong:* an Act 4 bug surfaces during R2 rather than in the smoke. That costs one chunk rerun.
2. **Feature parity is checked at the run start.** The spec's "a Gym-played floor rebuilt both ways" becomes:
   - for each character, the record from the Gym's first boundary equals the log path's record for a synthetic starter run entering floor 1 (deck, relics, max HP, gold, potions);
   - every ID the log path can emit is in the Run descriptor's vocabularies.

   *Cost if wrong:* a mid-run convention mismatch, such as an upgrade or a misc value, goes unseen. Task 2's conventions are unit-tested separately.
3. **Sapphire is a strong type.** The logs record `blue_key_relic_skipped_log` (the floor and the skipped relic) and `green_key_taken_log` (the emerald floor). Positive rows come from the former. Negative rows are treasure floors where a relic was gained while the sapphire key was not yet held.
4. **`smith_target` is added as a strong type,** from `campfire_choices[].data`. Its options are the upgradable cards in the deck. It is cheap, and smithing matters to the user's pathing heuristics.
5. **Neow and shop rows are written but not trained on** in stage 1, as the spec allows.
6. **The legacy panel stays byte-identical.** `--panel` defaults to `r1-64`, so R1 and the S1 panel numbers stay reproducible. The new panels carry their own identities.
7. **R2's heuristic arm runs with keys skipped,** as today. Its runs end at `act3_no_keys`, at most floor 51, while stage-1 runs can reach 57. That is intended: the gate compares the players as they would be used.
8. **Delegations are counted apart from fallbacks.** In stage 1 the heuristic plays, by design:
   - Neow, shops and non-key rewards;
   - selections other than the smith target;
   - later event stages;
   - transitions.

   Each such decision is counted as `delegated:<rule>` and reported per run, which meets the spec's "counted and reported". The heuristic's own `fallback` choices stay `fallback`. Stage 2's exit requires `delegated == 0`. *Cost if wrong:* none to play; only the naming in the reports.
9. **The CLI says `stage1:<dir>`, not the spec's `policy:<dir>`,** because the stage-1 player combines the policy, rules and the heuristic. Stage 2 adds `policy:`.
10. **Act 4 needs no routing.** With all three keys held, Standard enters Act 4 by itself through `proceed` and then `act3_continue` stages 1–4 (Gym `run/act3_end.rs`, and `examples/shared/public_keys.rs` for a public key player). The heuristic's transition rule already plays those. `choose_map` short-circuits without probing when one move is legal or when act == 4.
11. **The emerald key is a reward choice.** After a burning elite, the rewards screen offers `choice == "emerald"`. The stage-1 player takes it when keys are on, before the heuristic's reward order.
12. **Bottles in the probe.** The Run observation does not publish which card a bottle holds. The harness records the card the player picked at that bottle's `relic_equip` selection, which is a public choice, and passes it to the probe as `bottled_cards`. A bottle with no recorded card (one obtained by any other route) is left out of the probe entry, and the result is tagged `bottle_dropped`.
13. **Relic counters in the probe** come from `relics.visible_counter`, kept only for relics that `EntryResources` admits counters for, with the Gym default otherwise. They are part of the cache key.
14. **Probe fights obey `TURN_CAP` and `FIGHT_CAP`.** A capped probe fight counts as a death and is counted. Probe faults are faults.
15. **Artifacts in the gated root.** Before a native route that needs S1 or the trained policy, hard-link those directories into `~/repos/spire-learn-gated` (`cp -al`). Native tests fail, never skip, when an input is missing.
16. **`boss` is not in the record.** The logs only show bosses the player reached, so the field would leak future survival. The live map boss is public, but it is left out of stage 1 for parity.
17. **Event decisions.** Only an event's first decision stage goes to the policy. The policy needs the full option table for that stage, which comes from the event map (Task 3).

## Review Focus

1. **Out-of-pool options.** A logged option the Gym cannot offer to that character, such as a Prismatic Shard card or a colorless card, must be kept and counted under `fit`, not dropped (Task 2, `test_out_of_pool_option_is_kept_and_counted`).
2. **Several card choices on one floor** (Orrery, Prayer Wheel, Tiny House, event cards) must give one row each, sharing the state (Task 2, `test_two_card_choices_same_floor_give_two_rows`).
3. **Unseen option kinds.** A Gym boundary may offer an option kind or ID the scorer never saw (Singing Bowl, an unmapped event option). It must still be scored through the unknown-ID embedding and never raise (Task 8, `test_unknown_option_scores_finite`).
4. **Winged Boots moves.** A legal map move that is not on any enumerated path from the current node must still get a score: its node becomes the start of the paths searched (Task 7, `test_winged_move_is_scored`).
5. **Fusion Hammer and Coffee Dripper together.** Fires are worth only their other actions. The campfire option list from logs must not contain REST or SMITH (Task 2, `test_hammer_and_dripper_campfire_options`; Task 7, `test_fire_value_with_both_relics`). Sixth, covered in Task 7: an Act 3 key constraint that no path can satisfy is dropped and counted (`test_unsatisfiable_key_constraint_dropped`).

---

### Task 1: Run-state record, options and the Gym-side extractor

**Files:**
- Create: `src/spire_learn/neural/run_record.py`
- Test: `tests/unit/test_run_record.py`

**Interfaces:**
- Produces:
  - `RunStateRecord`: a frozen dataclass with these fields:
    - `character: str`, `ascension: int`, `act: int`, `floor: int`;
    - `hp: int`, `max_hp: int`, `gold: int`;
    - `deck: tuple[tuple[str, int, int], ...]`, as `(card_id, upgrades, misc)` sorted;
    - `relics: tuple[str, ...]`, in acquisition order;
    - `potions: tuple[str | None, ...]`, per slot with `None` for empty;
    - `keys: tuple[bool, bool, bool]`, as `(ruby, sapphire, emerald)`.
    - There is no `boss` field (Ruling 16). `potions` always has the slot count's length, with `None` padding, in both paths.
  - `Option`: a frozen dataclass with `kind: str` (one of `OPTION_KINDS`), `ident: str`, `upgrades: int = 0` and `extra: tuple[int, ...] = ()`.
  - `OPTION_KINDS = ("card", "skip", "singing_bowl", "relic", "potion", "rest_action", "event_option", "neow", "shop_card", "shop_relic", "shop_potion", "purge", "leave", "key", "map_node", "deck_card")`.
  - `class RunObservationReader`:
    - `__init__(self, descriptor: Mapping)`;
    - `.record(observation) -> RunStateRecord`;
    - `.options(observation, legal: Sequence[int]) -> list[tuple[int, Option]]`: action index and its option, for the boundary types in `STRONG_TYPES` plus `map_node`;
    - `.decision_type(observation, legal) -> str | None`: one of `STRONG_TYPES`, `"map"`, `"emerald_reward"` (a rewards screen with a legal `emerald` choice), or `None` for anything else. An event counts as `"event"` only at its first decision stage;
    - `.map_nodes(observation) -> list[dict]`: only allow-listed columns, with `resolved_room` present only on visited nodes.
- Reads arrays by index like `NoncombatHeuristic`, through `_scalar` and `_cell` with the `*_known` masks, so the tests can use nested lists.

- [ ] **Step 1: Write the failing tests** using a small synthetic descriptor and observation fixture in `tests/unit/test_run_record.py`:
  - `test_record_reads_public_fields`:
    - `record.deck == (("bash",0,0), ("defend",0,0), ...)`, sorted;
    - `record.keys == (False, True, False)` when `context.sapphire == 1`.
  - `test_map_allow_list_hides_unvisited_resolved_room`: an unvisited node's dict has no `"resolved_room"` key. Changing the fixture's unvisited `resolved_room` leaves `.map_nodes()` and `.record()` equal.
  - `test_options_card_reward`: a card-reward boundary gives `[(i, Option("card","pommel_strike",1)), ..., (j, Option("skip","skip"))]`.
  - `test_options_campfire_and_keys`:
    - recall maps to `Option("key","ruby")`;
    - the chest's sapphire maps to `Option("key","sapphire")`;
    - rest and smith map to `Option("rest_action","rest")` and `Option("rest_action","smith")`.
  - `test_special_event_choice_kinds_map`: a `shrine_upgrade` choice gives `Option("event_option","upgrade_shrine",extra=(-1, code))`.
  - `test_potions_padded_to_slots`.
  - `test_decision_type_routes`:
    - map → `"map"`;
    - card reward → `"card_reward"`;
    - a smith selection → `"smith_target"`;
    - a shop → `None`;
    - a rewards screen with `emerald` → `"emerald_reward"`;
    - a second event stage → `None`.
- [ ] **Step 2: Run** `python3 -m unittest tests.unit.test_run_record -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `run_record.py`.** Option kinds map from the descriptor vocabularies `choice`, `verb` and `row_group`:
  - event options become `Option("event_option", event_id, extra=(stage, option))`;
  - smith-selection rows become `Option("deck_card", card_id, upgrades)`;
  - the six accepted-handler events publish no `event_stage` or `event_option` (`upgrade_shrine`, `purifier`, `ancient_writing`, `joust`, `falling`, `tomb_of_lord_red_mask`). Their options become `Option("event_option", event_id, extra=(-1, choice_kind_code))`, where `choice_kind_code` is the index in the `choice` vocabulary.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** (`feat: canonical run-state record and Gym-side reader`).

### Task 2: Log-side states and decision rows

**Files:**
- Modify: `src/spire_learn/neural/run_states.py`. Extract the shared body of `state_at` into `_state_entering(run, floor, names, history, *, fight: FightFloor | None) -> FightState | Drop` without behaviour change. `state_at` keeps its signature and output.
- Create: `src/spire_learn/neural/expert_decisions.py`
- Test: `tests/unit/test_expert_decisions.py`. The existing `tests/unit/test_neural_run_states*.py` must pass unchanged.

**Interfaces:**
- Consumes: `RunStateRecord` and `Option` from Task 1; `run_states.run_history`, `NameAliases` (`standard_names.load_aliases(Path("configs/neural/standard/name-aliases.json"))`) and `EventMap` (Task 3).
- Produces:
  - `DecisionRow`: a frozen dataclass with `run_id: str`, `character: str`, `split: str`, `type: str`, `floor: int`, `state: RunStateRecord`, `options: tuple[Option, ...]`, `chosen: int` (an index into `options`), `run_floor_reached: int`, `run_victory: bool` and `tags: tuple[str, ...]`.
  - `record_at(run, floor, names, history, *, after_fight: bool) -> RunStateRecord | Drop`.
  - `decisions(run, names, event_map) -> tuple[list[DecisionRow], list[DecisionRow], list[Drop]]`, returning strong rows, weak rows and drops.
- **State conventions** (state = what the player sees at the decision):
  - `card_reward` on floor F ≥ 1: deck and relics entering F; HP and gold at the end of floor F (per-floor entry F-1); relics gained on F excluded. On floor 0, which is Neow's card choice, the state is the starter state.
  - `boss_relic` i: entering boss chest floor (17, 34) of act i+1.
  - `campfire`, `smith_target` and `event` on F: entering F.
  - `sapphire` on treasure floor F: entering F.
  - Weak `neow`: the starter state, which is `record_at(run, 0, ...)`: starter deck (with Ascender's Bane at A10+), starter relic, A20 starting HP and max HP, 99 gold, and empty potion slots.
- **Deck ambiguity:** the deck-ambiguity checks (`_upgrade_ambiguity` and the ambiguous-floor set) must cover every decision floor, not only fight floors. `_deck_history` gains a `floors` argument whose default reproduces today's behaviour.
- **Card-reward options** include `Option("singing_bowl","singing_bowl")` when Singing Bowl is held.
- **Smith-target options** are deduplicated by `(card_id, upgrades)`.
- **Event options** are the event map's option table for the logged stage (Task 3). Options whose `requires` condition fails on the record are removed. Conditions the map cannot state are not modelled, and the row is tagged `event_options_unconditioned`.
- **Pool fit** (`fit:out_of_pool`) uses `configs/neural/standard/card-metadata-gym-1.2.4.json`. A card is out of pool when its `color` is neither the character's color nor `colorless`. Curses and statuses are exempt.
- **Campfire options:**
  - REST unless Coffee Dripper;
  - SMITH unless Fusion Hammer, or if no card is upgradable;
  - LIFT if Girya with a counter below 3;
  - TOKE (logged `PURGE`) if Peace Pipe;
  - DIG if Shovel;
  - RECALL if the ruby key is not held.

  A logged choice outside the derived set is a drop, `campfire_option_unavailable`.
- **Keys held at floor F:** ruby from earlier RECALL rows, sapphire from an earlier `blue_key_relic_skipped_log` floor, emerald from an earlier `green_key_taken_log` floor.

- [ ] **Step 1: Write the failing tests** with synthetic run dicts in the raw-file shape (copy the field names from the `run_states.py` docstring and the existing run-states unit fixtures):
  - `test_card_reward_row_state_and_options`: options are `not_picked` plus picked, in that order, and then `skip`; `chosen` points to the picked card. A logged `SKIP` gives `chosen` = the skip option.
  - `test_two_card_choices_same_floor_give_two_rows`.
  - `test_out_of_pool_option_is_kept_and_counted`: a mapped card outside the character's pool keeps its row and gets the tag `fit:out_of_pool`.
  - `test_boss_relic_row`.
  - `test_campfire_options_derived`.
  - `test_hammer_and_dripper_campfire_options`: with both relics, the options contain neither rest nor smith.
  - `test_recall_sets_ruby_for_later_floors`.
  - `test_sapphire_positive_and_negative_rows`.
  - `test_smith_target_options_are_upgradable_cards`.
  - `test_event_row_uses_event_map`; an unmapped choice is a drop `event_unmapped:<event>`.
  - `test_unrebuildable_floor_is_dropped_with_run_states_reason`.
  - `test_upgrade_ambiguity_checked_on_campfire_floor`.
  - `test_neow_card_choice_uses_starter_state`.
  - `test_singing_bowl_option_when_held`.
  - `test_smith_target_dedup`.
  - `test_event_options_from_table_and_requires`.
  - `test_state_at_unchanged`: `state_at` on the existing fixture runs returns equal `FightState`s before and after the refactor. Compare against values captured in the test.
- [ ] **Step 2: Run** `python3 -m unittest tests.unit.test_expert_decisions tests.unit.test_neural_run_states tests.unit.test_neural_run_states_extract -v`. Expected: the new tests FAIL; the old tests pass.
- [ ] **Step 3: Implement** the refactor and `expert_decisions.py`.
- [ ] **Step 4: Run** the same command. Expected: all PASS.
- [ ] **Step 5: Commit** (`feat: expert decision rows from run logs`).

### Task 3: Event map

**Files:**
- Create: `configs/neural/run-decisions/event-map.json`, schema `spire-learn-event-map-v1`:

```json
{"events": {"<log event_name>": {
   "gym_event": "<id>", "source": "<spire-lab file:line>",
   "stages": {"0": [{"option": 0, "label": "...", "requires": {"gold": 85}}, ...]},
   "choices": {"<player_choice>": {"stage": 0, "option": 1}}}}}
```

  For the six accepted-handler events (Task 1), options and choices use `{"choice_kind": "<choice vocabulary name>"}` in place of `"option"`. `requires` admits only `gold`, `hp`, `max_hp`, `relic` and `card`.
- Create: `src/spire_learn/neural/event_map.py`, with:
  - `EventMap.load(path) -> EventMap`;
  - `.lookup(event_name, player_choice) -> tuple[str, int, int | str] | None`;
  - `.options(gym_event, stage, record) -> list[Option]`, with `requires` applied.
- Test: `tests/unit/test_event_map.py`

- [ ] **Step 1: Write the failing tests:**
  - `test_every_gym_event_is_in_descriptor_vocabulary`: read the vocabulary from `artifacts/development/neural-combat/gym-1.2.5/descriptors/standard-run-731fca0.json`, `skipUnless` the file exists. The epoch-equal v1.2.6 descriptor is identical.
  - `test_lookup_roundtrip`.
  - `test_unknown_schema_refused`.
  - `test_options_apply_requires`.
  - `test_choice_kind_events`.
  - `test_every_choice_points_into_its_stage_table`. Coverage of the logs is measured in Task 4.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Author the map.**
  - Take every `(event_name, player_choice)` pair in the local logs; list them with a scratch script in `~/scratch/spire-learn/`, never committed.
  - For each, read the Gym event's option order from spire-lab source, read-only, and record the citation.
  - Choices the Gym cannot express stay unmapped.
  - Commit only the mapping, which is names and indices, no run data.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** (`feat: event name map for expert decisions`). This is a config PR with one reviewer.

### Task 4: Expert dataset entry and stage-0 acceptance

**Files:**
- Create: `scripts/neural/expert_dataset_entry.py`. It is stdlib and runs on the host.
- Test: `tests/unit/test_expert_dataset_entry.py`

**Interfaces:**
- CLI: `--raw <dir>` (repeatable) `--aliases <path>` `--event-map <path>` `--output <new dir>`.
- It writes `<character>.jsonl` (strong rows), `<character>-weak.jsonl`, and `coverage.json`. Coverage holds, per character and type, the rows, drops by reason, the share and the `fit` counts, plus the input file hashes and the code revision.
- Exit status 3 if any (character, strong type) share is below `ACCEPT_SHARE`. The files are still written.
- Only A20 runs, deduplicated by `run_id`.

- [ ] **Step 1: Write the failing tests:**
  - `test_entry_writes_rows_and_coverage` (a synthetic raw directory);
  - `test_acceptance_failure_exits_3`;
  - `test_refuses_existing_output`;
  - `test_non_a20_runs_skipped`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit and PR** (`feat: expert dataset entry`).
- [ ] **Step 6: Build the dataset** after merge, on main, with no container running:

```bash
python3 scripts/neural/expert_dataset_entry.py \
  --raw artifacts/development/neural-combat/baalorlord-runs-20261119/raw \
  --raw artifacts/development/neural-combat/baalorlord-runs-20261119/raw-other/silent \
  --raw artifacts/development/neural-combat/baalorlord-runs-20261119/raw-other/defect \
  --raw artifacts/development/neural-combat/baalorlord-runs-20261119/raw-other/watcher \
  --aliases configs/neural/standard/name-aliases.json \
  --event-map configs/neural/run-decisions/event-map.json \
  --output artifacts/development/neural-combat/run-decisions/expert-v1
```

  Expected: exit 0. Record the coverage table (aggregates) in the SDD ledger. On exit 3, stop and report the failing cells to the user before Task 8. This is the spec's stage-0 stop.

### Task 5: Harness — character, panels, keys and a pluggable non-combat player

**Files:**
- Modify: `scripts/neural/full_run_entry.py`
- Test: `tests/unit/test_full_run_entry.py`

**Interfaces:**
- New CLI:
  - `--character {ironclad,silent,defect,watcher}`, default `ironclad`;
  - `--panel {r1-64,selection-256,final-512,smoke}`, default `r1-64`;
  - `--noncombat-player`, either `heuristic` (default) or `stage1:<absolute policy dir>[,arm=<full|card-only>][,keys=<on|off>]`.
  - `--smoke` keeps its legacy meaning (`r1-64`'s smoke ordinals). New smoke runs use `--panel smoke`. Legacy smoke ordinals overlap Ironclad `selection-256` indices 64–127. That is harmless because legacy smoke runs are never results, and it is documented in the code.
- Panel ordinals are as in `PANELS`. `panel_identity(panel, character)` covers the seeds, partition, character and settings. `r1-64` with Ironclad must equal `098eb73c9968a36db773b76e88027ba2400c446b94c32bf0ea9e92fda35a2b58`.
- `run_id` is `run-{index:03d}` on the new panels and `run-{index:02d}` on `r1-64`.
- Run rows gain `heart_victory: bool`, `act3_cleared: bool` and `keys: [ruby, sapphire, emerald]`, all read from the terminal observation's `context`.
- `act3_cleared` is derived: the terminal is `act3_no_keys`, or `act_reached >= 4`.
- `victory` keeps its old meaning on `r1-64` and means `heart_victory` on the new panels.
- `_resources`' cache key gains `character` and the non-combat spec.
- Characters other than Ironclad run only on `--panel smoke` in this plan, with the Ironclad priority list (smoke admits other files). `stage1:` with a `teacher:` combat player is refused, because the probe needs a fast player.
- `PlayContext` gains `character` and `noncombat` (a picklable spec).
- `noncombat_move` dispatches to a `NoncombatPlayer` protocol with `choose(observation, legal, flags) -> Choice`. `NoncombatHeuristic` already fits it; Task 9 supplies the stage-1 player.

- [ ] **Step 1: Write the failing tests:**
  - `test_legacy_panel_identity_unchanged`;
  - `test_panels_disjoint`: over (partition, ordinal) across `selection-256`, `final-512` and `smoke` for all four characters, `r1-64`, and the shard, M10 and combat-panel ordinals. The legacy smoke is excluded, and the test says why.
  - `test_final_panel_uses_final_partition`;
  - `test_new_panel_sizes_and_run_ids`;
  - `test_parse_noncombat_player`: the absolute path is required, and an unknown arm or keys value is refused;
  - `test_heart_fields_in_run_row`: a fake env ends with `heart_victory`;
  - `test_heuristic_still_skips_keys`.
- [ ] **Step 2: Run** `python3 -m unittest tests.unit.test_full_run_entry -v`. Expected: the new tests FAIL; the old tests pass.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: all PASS.
- [ ] **Step 5: Commit and PR** (`feat: full-run harness characters, panels, keys and pluggable non-combat player`). Two reviewers.

### Task 6: Elite-readiness probe

**Files:**
- Create: `src/spire_learn/neural/elite_probe.py`. The Gym and numpy are imported lazily.
- Create: `configs/neural/run-decisions/act-elites.json`, schema `spire-learn-act-elites-v1`. It holds:
  - `{"1": ["gremlin_nob","lagavulin","three_sentries"], "2": [...], "3": [...]}`, as Gym encounter IDs taken from the Run descriptor's `encounter` vocabulary;
  - a `source` citation per act;
  - `burning_types: ["strength","max_hp","metallicize","regeneration"]`.
- Test: `tests/unit/test_elite_probe.py` (stdlib parts) and `tests/integration/test_elite_probe_native.py` (route `--elite-probe`).

**Interfaces:**
- `ProbeResult`: a frozen dataclass with `fights: int`, `deaths: int`, `mean_hp_loss: float` and `cpu_seconds: float`.
- `catalog_entry(record: RunStateRecord, encounter: str, burning: str | None, relic_counters: Mapping, bottled_cards: Mapping) -> tuple[dict, tuple[str, ...]]`. It fills a `spire-gym-standard-combat-catalog-v1` entry from public state only and returns tags such as `bottle_dropped` (Rulings 12–13).
- `class EliteProbe`:
  - `__init__(self, player_factory, act_elites, *, fights_per_elite, research_seed)`;
  - `.ready(record, *, burning: bool, relic_counters: Mapping, bottled_cards: Mapping, decision_seed: int) -> tuple[bool, ProbeResult]`. It applies `READY` or `READY_BURNING`, with HP loss as in `HP_LOSS`.
  - It caches per `(deck, relics, relic_counters, bottled_cards, hp // 5, act, burning)` within one instance. The harness makes one instance per run.
  - Probe fights stop at `TURN_CAP` and `FIGHT_CAP` (Ruling 14).
- `player_factory()` returns an object with `act(frame, legal) -> int`. The native code plays `StandardCombatEnv(catalog, partition="selection", observation="compact", capacity_preset=STANDARD_COMPACT_PRESET)` and builds frames the way `student_eval_entry` and `policy_player` do for compact standalone panels.
- Seeds are `label.derive_seed(research_seed, decision_seed, encounter, burning or "-", k)`.

- [ ] **Step 1: Write the failing tests:**
  - **Unit:**
    - `test_catalog_entry_has_no_hidden_fields`: the keys are exactly those the catalog admits; no `seed`, `rng`, `draw_order` or `hand`;
    - `test_ready_thresholds`;
    - `test_cache_hits_same_bucket`;
    - `test_counters_in_cache_key`;
    - `test_bottle_without_card_dropped_and_tagged`;
    - `test_counters_filtered_to_admitted_relics`;
    - `test_capped_probe_fight_counts_as_death`.
  - **Native:**
    - `test_probe_plays_act1_elites_with_s1`: S1 from `S1`, with a starter-deck record; `fights == 6`; the result is finite;
    - `test_burning_probe_four_types`: `fights == 12`;
    - `test_act_elites_in_encounter_vocabulary`;
    - `test_entry_with_bottle_and_neows_lament_accepted`.
- [ ] **Step 2: Run** the unit tests. Expected: FAIL.
- [ ] **Step 3: Implement.** Add `"--elite-probe": "tests.integration.test_elite_probe_native"` to `gated_tests_entry.py`.
- [ ] **Step 4: Run** the unit tests (expected: PASS). Then run the native route in the container on the gated root:

```bash
python3 scripts/neural/runtime_container.py --root /home/klottick/repos/spire-learn-gated \
  --profile configs/neural/gym-1.2.6/runtime.json --entry gated_tests_entry.py \
  --output /home/klottick/repos/spire-learn-gated/artifacts/development/neural-combat/run-decisions/gated-probe-1 \
  --authority "run decisions Task 6 native tests" --cpus 4 --memory 8g --timeout 3600 \
  --env SPIRE_LEARN_RUN_NATIVE_INTEGRATION=1 -- --elite-probe
```

  Expected: exit 0, with no skips.
- [ ] **Step 5: Commit and PR** (`feat: elite readiness probe`). Two reviewers.

### Task 7: `path-rules-v1` and key rules

**Files:**
- Create: `src/spire_learn/neural/path_rules.py`. It is stdlib; the probe is injected.
- Create: `configs/neural/run-decisions/path-rules-v1.json`, schema `spire-learn-path-rules-v1`. Its values are below. After review, its sha256 is pinned in `path_rules.PATH_RULES_SHA256`, and any other file is refused outside smoke.
- Test: `tests/unit/test_path_rules.py`

**Config values (pre-registered; the user's heuristics are in the spec):**

```json
{"schema": "spire-learn-path-rules-v1",
 "value": {"monster": 1.0, "event": 0.6, "event_full_potions": 1.0, "treasure": 1.0, "shop": 0.5,
           "fire_rest": 1.0, "fire_smith": 1.0, "elite_combo": 3.0, "elite_unready": -2.0},
 "act1_hard_pool_penalty": 1.0, "easy_pool": {"1": null, "2": null, "3": null},
 "hallway_hp_cost": {"1": 0.12, "2": 0.15, "3": 0.18}, "rest_heal": 0.30, "hp_floor": 0.10,
 "rest_below": 0.50, "max_paths": 20000,
 "keys": {"ruby_sapphire_act": 3, "emerald_prefer_act": 3}}
```

The implementer fills `easy_pool` with the Gym's weak-pool counts from spire-lab source (read-only) and adds a `source` citation beside it. The test asserts the values are integers.

**Interfaces:**
- `enumerate_paths(nodes: list[dict], edges: list[tuple[int,int]], start_rows: list[int], boss_row: int, *, max_paths: int) -> list[list[int]]`. Above `max_paths` it raises `PathRulesError`, which is a fault.
- `PathRules.load(path) -> PathRules`.
- `PathRules.choose_map(record, nodes, edges, moves: list[tuple[int, int]], readiness: Callable[[bool], tuple[bool, ProbeResult]]) -> Choice`. `moves` are `(action index, target node row)`; `readiness(burning)` calls the probe, and its `mean_hp_loss` feeds the HP walk. With one move, or act == 4, it returns that move (or the lowest legal index) without calling `readiness` (Ruling 10).
- **Act 1 history.** The easy-pool count and "before the first fire" include the act's visited nodes: visited monster nodes (by `resolved_room`) count toward the easy pool, and a visited fire means the first fire has passed.
- `PathRules.key_override(record, decision_type, options) -> int | None`:
  - recall when act ≥ `ruby_sapphire_act` and ruby is not held;
  - sapphire at a chest under the same condition;
  - otherwise `None`.
- **Path score.** The sum of the room values along the path, plus:
  - `elite_combo` for each elite that is ready and followed by a usable fire before the next elite or the boss;
  - `elite_unready` for each elite when not ready (the burning elite uses `readiness(True)`);
  - fire value = `fire_rest` (unless Coffee Dripper) + `fire_smith` (unless Fusion Hammer);
  - `event_full_potions` replaces `event` when every potion slot is full;
  - `act1_hard_pool_penalty` for each Act 1 hallway fight past `easy_pool["1"]` that falls before the path's first fire;
  - a projected HP walk (hallway cost × max HP; elite cost = probe mean loss; a fire rests when projected HP is below `rest_below`) must stay ≥ `hp_floor` × max HP, else the path is dropped unless every path fails.
- **Act 3 keys.** When ruby or sapphire is missing, only paths containing a fire (and a treasure for sapphire) are eligible. If none is, the constraint is dropped and counted as `rule = "map:key-constraint-dropped"`.
- **Emerald.** If the emerald key is not held, a burning elite counts as an elite combo when `readiness(True)`. In Act 3 its combo value doubles.
- **Ties** go to the lowest action index. `Choice.rule` is `"map:path-rules-v1"`.

- [ ] **Step 1: Write the failing tests** on hand-built small maps:
  - `test_enumerate_paths_simple_dag`;
  - `test_enumerate_paths_cap_raises`;
  - `test_elite_fire_combo_preferred_when_ready`;
  - `test_fires_only_when_unready`;
  - `test_fire_value_with_both_relics`: Hammer and Dripper make a fire worth 0;
  - `test_event_equals_monster_with_full_potions`;
  - `test_act1_hard_pool_penalty_before_first_fire`;
  - `test_hp_floor_drops_path`;
  - `test_act3_requires_fire_and_chest_for_missing_keys`;
  - `test_unsatisfiable_key_constraint_dropped`;
  - `test_winged_move_is_scored`;
  - `test_key_override_recall_and_sapphire_only_in_act3`;
  - `test_config_hash_pinned`;
  - `test_single_move_and_act4_skip_probe`;
  - `test_visited_history_counts_toward_easy_pool`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit and PR** (`feat: path-rules-v1 and key rules`). Two reviewers. The config sha256 is pinned in this PR, before any panel run.

### Task 8: Run policy model and trainer (Ironclad)

**Files:**
- Create: `src/spire_learn/neural/run_policy_features.py` (stdlib): ID vocabularies built from the train split, and the encoding of a `(RunStateRecord, [Option])` pair into integer IDs and scalars.
- Create: `src/spire_learn/neural/run_policy.py`: the torch module, imported lazily.
- Create: `scripts/neural/run_policy_train_entry.py`: the container entry.
- Create: `configs/neural/run-decisions/run-policy-ironclad-v1.toml`
- Test: `tests/unit/test_run_policy_features.py` and `tests/neural/test_run_policy.py` (route `--run-policy`).

**Interfaces:**
- `FeatureVocab.build(rows: Iterable[DecisionRow]) -> FeatureVocab`, from the train split only. ID 0 is unknown; ID 1 is padding.
- `encode(vocab, state, options, decision_type) -> dict`, with lists of ints and floats.
- `RunPolicy(vocab_sizes, *, embed=64, hidden=256, layers=2)`:
  - `.forward(batch) -> (option_logits [B, max_options], value [B, 2])`;
  - the value outputs are floors reached / 57 and P(Heart win).
- `load_run_policy(directory: Path) -> RunPolicyPlayerModel`, which has `.scores(record, options, decision_type) -> list[float]`. At play time it sets `torch.set_num_threads(1)`, because the harness runs one process per run. It reads `summary.json`'s `chosen.checkpoint` and checks the file hashes, the config hash and the vocab hash.
- **Model.**
  - The state encoder sums the card embedding plus an upgrade embedding over the deck, mean-pools relics and potions, and concatenates the scalars: act one-hot, floor/57, HP share, max HP/100, gold/500 and the keys.
  - The option encoder is a kind embedding plus an ID embedding plus small integer extras.
  - The score is an MLP over `[state, option, type embedding]`.
  - The value head runs on the state.
- **Training.** The config holds:
  - `seed = 20261129`;
  - AdamW, `lr = 1e-3`, `weight_decay = 1e-4`, `batch = 256`;
  - `max_epochs = 40`, `patience = 4`, measured on selection-split NLL over `STRONG_TYPES`;
  - the loss: cross-entropy over the options, plus `0.1 ×` the value loss (MSE on floors, BCE on win);
  - `device = "cpu"`, `threads = 8`.
- The chosen checkpoint has the lowest selection NLL. The final split is never read.
- `summary.json` reports top-1 agreement and NLL per type on selection, and the hashes.

- [ ] **Step 1: Write the failing tests:**
  - **Unit:**
    - `test_vocab_from_train_split_only`;
    - `test_encode_pads_and_masks_options`;
    - `test_unknown_ids_map_to_zero`.
  - **Neural:**
    - `test_forward_shapes_and_mask`;
    - `test_unknown_option_scores_finite`;
    - `test_overfit_tiny_dataset`: top-1 = 1.0 on 32 rows within 200 steps;
    - `test_checkpoint_roundtrip_and_hash_check`;
    - `test_refuses_cuda_device`.
- [ ] **Step 2: Run** the unit tests. Expected: FAIL.
- [ ] **Step 3: Implement.** Add the `--run-policy` route.
- [ ] **Step 4: Run** the unit tests, then the neural route in the container (the same command shape as Task 6, `--cpus 4`). Expected: PASS, no skips.
- [ ] **Step 5: Commit and PR** (`feat: run policy scorer and trainer`). Two reviewers.
- [ ] **Step 6: Train** after merge, on main:

```bash
python3 scripts/neural/runtime_container.py --profile configs/neural/gym-1.2.6/runtime.json \
  --entry run_policy_train_entry.py \
  --output /home/klottick/repos/spire-learn/artifacts/development/neural-combat/run-decisions/policy-ironclad-v1 \
  --authority "run decisions Task 8 Ironclad imitation training (CPU)" --cpus 8 --memory 16g --timeout 14400 -- \
  --config /home/klottick/repos/spire-learn/configs/neural/run-decisions/run-policy-ironclad-v1.toml \
  --dataset /home/klottick/repos/spire-learn/artifacts/development/neural-combat/run-decisions/expert-v1/ironclad.jsonl \
  --output /home/klottick/repos/spire-learn/artifacts/development/neural-combat/run-decisions/policy-ironclad-v1/train
```

  Expected: `summary.json` with selection agreement per type. Record the aggregates in the ledger.

### Task 9: Stage-1 player and harness wiring

**Files:**
- Create: `src/spire_learn/neural/stage1_player.py`
- Modify: `scripts/neural/full_run_entry.py`, which builds the stage-1 player from `--noncombat-player stage1:...`.
- Test: `tests/unit/test_stage1_player.py`

**Interfaces:**
- `Stage1Player(reader: RunObservationReader, heuristic: NoncombatHeuristic, scorer, path_rules: PathRules | None, probe: EliteProbe | None, *, arm: str, keys: bool)`.
- `.choose(observation, legal, flags) -> Choice`. Routing:
  - **Strong types:** `key_override` if `keys` is on, else the scorer's argmax over the reader's options (ties to the lowest index), with `rule = "policy:<type>"`. With `keys=off`, key options are removed before scoring, and Recall is never chosen.
  - **`"map"`:** `path_rules.choose_map` when `arm == "full"`; the heuristic's map rule when `arm == "card-only"`.
  - **`arm == "card-only"`:** the policy is used for `card_reward` only.
  - **Everything else:** the heuristic, `rule = "heuristic:<rule>"`, which is not a fallback. Only the heuristic's own `fallback` choices count as fallbacks.
  - **`"emerald_reward"` with keys on:** take `emerald` (Ruling 11). With keys off, delegate.
  - **Keys off:** key options are removed unless they are the only legal options. Then the lowest legal key option is taken and counted as `keys-off-forced`.
  - **Transitions:** the heuristic's rule, which enters Act 4 by itself when the keys are held (Ruling 10).
  - **Delegations** are counted as `delegated:<rule>` (Ruling 8).
  - **`Choice` gains `scores: tuple[float, ...] | None`.** The harness writes `policy_decisions.jsonl`: run, decision, type, options, scores, chosen, rule. It holds public data only.
- The harness records, per run: rule counts, key-override counts, policy and rule disagreements on key decisions (the `campfire` head's argmax ≠ the override), and probe calls and CPU.

- [ ] **Step 1: Write the failing tests** with a fake scorer and fake probe:
  - `test_strong_types_use_scorer`;
  - `test_key_override_beats_scorer_and_counts_disagreement`;
  - `test_keys_off_never_takes_keys`;
  - `test_card_only_arm_routes`;
  - `test_other_boundaries_use_heuristic_not_fallback`;
  - `test_emerald_reward_taken_with_keys_on`;
  - `test_keys_off_forced_when_only_key_legal`;
  - `test_delegations_counted_not_fallback`;
  - `test_later_event_stage_delegated`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the unit tests plus `tests.unit.test_full_run_entry`. Expected: PASS.
- [ ] **Step 5: Commit and PR** (`feat: stage-1 run player`). Two reviewers.

### Task 10: Native smoke — parity, keys, Act 4 and all characters

**Files:**
- Modify: `tests/integration/test_full_run_native.py`

- [ ] **Step 1: Add the tests:**
  - `test_start_record_parity_all_characters` (Ruling 2): the reader's record at each character's first boundary, Neow at floor 0, equals `expert_decisions.record_at(run, 0, ...)` on a synthetic starter run.
  - `test_log_ids_in_run_vocabularies`: every alias target and event-map ID is in the live descriptor.
  - `test_stage1_smoke_ironclad`:
    - 8 runs on `--panel smoke` with `student:S1` and the trained policy;
    - complete outputs and no fallbacks beyond the heuristic's;
    - every key action taken was legal and set its `context` flag;
    - any run reaching Act 4 has `act_reached == 4` with no fault;
    - non-vacuous floor: across the 8 runs, policy `card_reward` decisions > 0, `path-rules-v1` map decisions > 0 and probe calls > 0;
    - the key events exercised (ruby, sapphire, emerald, Act 4 entered) are written to the evidence. Zero is allowed for those only, per Ruling 1; the key logic itself is pinned by Task 9's unit tests.
  - `test_other_characters_one_smoke_run`: Silent, Defect and Watcher, one run each with `teacher:current-v2` and the heuristic, capped at 2,000 decisions by a test-only cap; outputs complete.
- [ ] **Step 2: Hard-link S1 and the trained policy into the gated root (Ruling 15). Then run** the route in the container on the gated root (the command shape as in Task 6, `--cpus 8 --memory 24g --timeout 7200`, route `--full-run-native`). Expected: exit 0, no skips. Record the depth reached and the key events in the ledger.
- [ ] **Step 3: Commit and PR** (`test: stage-1 native smoke`). One reviewer.

### Task 11: Gate R2 and the results doc

**Files:**
- Create: `scripts/neural/run_gates.py`. It is stdlib and reuses `standard_results.mcnemar_exact`.
- Test: `tests/unit/test_run_gates.py`
- Create: `docs/neural-run-decisions-stage1.md`, aggregates only.

**Interfaces:**
- `rank_key(row) -> tuple[int, int]`.
- `compare(a_rows, b_rows) -> dict`, giving `higher`, `lower`, `ties`, `p` and a bootstrap mean floor difference with a 95% CI (10,000 resamples, seed 20261129). Rows pair by `index`, and the two sides must have identical seeds.
- CLI: `run_gates.py r2 --stage1 <dirs> --heuristic <dirs> [--arm name=<dirs>]... --out <json>`. Exit 0 on PASS (`p < 0.05` and `higher > lower`), and 5 on FAIL.
- **Input checks** (raising `GateInputError`, exit 2):
  - every chunk directory has `summary.json`;
  - each arm covers indices 0–255 exactly once;
  - all arms share the panel identity, character, combat player (checkpoint hashes) and research seed.
- **Censoring, as in R1:** a capped run keeps its floors and is flagged. If the stage-1 arm has at least 3 more capped runs than the heuristic, the verdict is `STOP` (exit 6) for a user ruling.

- [ ] **Step 1: Write the failing tests:**
  - `test_rank_key_orders_floors_then_heart`;
  - `test_compare_counts_and_p`;
  - `test_mismatched_seeds_refused`;
  - `test_r2_pass_and_fail_exit_codes`;
  - `test_incomplete_or_mismatched_arms_refused`;
  - `test_capped_runs_stop_rule`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit and PR** (`feat: run gates (R2)`). One reviewer.
- [ ] **Step 6: Play R2.** On main, `--panel selection-256 --character ironclad --seed 2026112901 --combat-player student:<S1 abs>`, in chunks of 8 runs, 8 CPUs per container, two chains at most. Four arms:
  - `heuristic`;
  - `stage1:<policy>,arm=full,keys=on` (the gated arm);
  - `stage1:<policy>,arm=card-only,keys=off` (report-only);
  - `stage1:<policy>,arm=full,keys=off` (report-only).

  Use silent background drivers in `~/scratch/spire-learn/` that wait on the driver's PID and notify only on finish or failure.
- [ ] **Step 7: Compute R2** with `run_gates.py r2`. On FAIL, stop and ask the user for a ruling; do not tune and rerun.
- [ ] **Step 8: Write the results doc.** Cover:
  - provenance;
  - coverage (stage 0);
  - selection agreement per type;
  - the R2 table and the report-only arms;
  - act-boss clears, keys collected and HP entering bosses;
  - S1's Act 4 and Heart results reported separately;
  - probe CPU per run and the total run CPU, which sizes the stage-2 budget;
  - fallbacks, caps and faults.

  Add a README pointer. Commit and PR (`docs: run decisions stage 1 results`). One reviewer.
