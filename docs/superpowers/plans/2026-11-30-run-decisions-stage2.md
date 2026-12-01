# Run Decisions: Stage 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every non-combat Ironclad decision becomes learned, with no rule playing a decision. The policy then improves from its own simulated runs with on-policy policy gradient, with combat frozen at S1.

**Architecture:**
- **arch-v4.** Arch-v3 gains learned families for the decisions rules still play: map, shop, Neow, deck selection, potion claims and later event stages. It also gains a value output on the Gym return scale. Weights transfer from the adopted stage-1 model in a function-preserving way.
- **Round 0.** It imitates the rules' own choices, recorded on train-split runs of the adopted stage-1 player. Gate R4 must show that round 0 does not lose to that player.
- **Rounds 1–8.** Each samples train runs from the last accepted policy, then applies PPO-clip updates with Monte-Carlo returns, a value baseline and a KL penalty toward round 0. A round is accepted only if it loses neither to the last accepted round nor to round 0 on `selection-256`.

**Tech Stack:**
- Python 3.12: stdlib on the host; torch and numpy in the runtime container only.
- Spire Gym v1.2.8 (`6062571`, epoch `gym-1.2.4`, profile `configs/neural/gym-1.2.8/runtime.json`).
- The runtime container (`scripts/neural/runtime_container.py`).
- CPU only.

**Spec:** `docs/superpowers/specs/2026-11-29-run-decisions-design.md`, sections "Stage 2: improvement from our own runs", "Shared state features", "Model" and "Panels and measurement".
- It builds on `docs/neural-run-decisions-stage1.md`, including "Model v2 and gate R3".
- It binds the findings in "Carried to the stage-2 plan" at the end of `docs/superpowers/plans/2026-11-30-run-decisions-model-v2.md`.

## Amendment 2026-12-01 (Ruling Q)

Stage 2 never offers a reopen-parent action: `cancel` on `smith_target` and `deck_select` selections, and the boss-relic or card-reward warning's `cancel_skip`. They are excluded like potion verbs. A boundary left with exactly one eligible action is `Mechanical("single")`; one left with none raises `Stage2Error`. "Legal actions" in the bijection test and in `single` means non-potion, non-reopen legal actions. `Stage2Player` also raises `Stage2Error` when one decision type repeats with an identical record and option list more than 50 times in a row. Prompted by R4 round 0, where greedy play looped campfire, smith, cancel.

## Global Constraints

**Authority.** The spec is the authority. User rulings since the spec:
- the act boss is a feature (2026-11-30);
- offline seed-derived public information is allowed, and play-time inputs stay player-visible;
- S1 plays with the v1.2.7 counters;
- Gym v1.2.8 was adopted (Ruling AE);
- after R3 failed, the user chose the seed check, and it adopted v2 seed 20261201.

**Baseline.** The adopted stage-1 baseline is `artifacts/development/neural-combat/run-decisions/seedcheck/v2-s20261201/train`. It is pinned by summary SHA-256 `3dd4092381b464baba43f8e08c29333419d91d57233999ff8252bf99a4c8bede`. Every stage-2 loader of it (`transfer_from_v3`) checks that hash. For stage-1 player runs, which take no hash option, the controller checks the recorded `stage1.policy_summary_sha256` against the pin after each run. `policy-ironclad-v2/train` is the arm that failed R3 and is never used.

**Public observations only at play time.**
- Never feed seeds, RNG state, draw order, unvisited room contents or upcoming rewards to the policy.
- The sampling RNG is the learner's own. It is seeded from the research seed, the round and the run index, never from an environment seed, and it never reaches the model.

**Faults.** Faults are errors, never losses, and are never retried. A failed chunk writes no `summary.json`.

**Partitions.**
- Training rows come only from the `train` split.
- Selection and final runs never feed training. A test enforces this in Task 6.
- `final-512` is played once, in Task 11.

**Gates.**
- **No tuning after a failed gate.** If R4 fails, or two consecutive rounds are rejected, stop and ask the user.
- **Pin before playing.** Every constant in "Pinned constants" is committed before any run uses it. ROUND_RUNS is pinned in Task 8, before round 1.

**Records and data.**
- **Record every experiment:**
  - the learner revision and dirty state;
  - the Gym build;
  - the panel identity and seeds;
  - the config, vocab, checkpoint and dataset hashes;
  - the round index and its parent policy hash.
- **Data stays local.** Baalorlord data and all rollouts stay local under `artifacts/`. Docs contain aggregates only, and fixtures are synthetic.

**Environment.**
- **Install nothing; no GPU.** Ask the user before adding any dependency.
- Never edit or commit a tree mounted by a running container.

**Disclosure.** RNG-001 and TIME-001 apply. These are simulator results.

## Pinned constants

| Name | Value |
|---|---|
| `STAGE2_TRAIN_REPLICA` | 200, the `train`-split replica reserved for stage-2 runs |
| Stage-2 train ordinal | `char_index * 2**22 + round * 2**16 + i`, with `round < 64` and `i < 2**16`. The seed is `environment_seed_for("train", replica=200, ordinal=…)` |
| `TRAIN_CHUNK_RUNS` | 256 runs per train-panel container call, with `--parallel 8`. Selection and final keep `CHUNK_RUNS` |
| `CLONE_RUNS` | 4,096 train runs (round index 0) by the adopted stage-1 player: full arm, keys on, argmax |
| `S2_TRAIN_SEED` | 2026120201, the research seed for every stage2-train run (clone and rollout). Gate seeds stay gate-only |
| `MECHANICAL` | The exhaustive, named set of boundaries with no real alternative. These are not counted as rule-played. The set is listed under the table |
| `RETURN_SCALE` | 50. The value output predicts return-to-go divided by 50, linear |
| Returns | Monte-Carlo: γ = 1, λ = 1. `G_t = episode_return − return_before_t`. Advantages are normalized per update |
| PPO settings | lr 1e-4 (AdamW, weight decay 1e-4); 3 epochs; minibatch 2,048 decisions; clip 0.2; value coefficient 0.5; entropy coefficient 0; KL coefficient β 0.05, toward round 0; gradient clip 1.0; update seed `20261202 + round` |
| Sampling | Train runs sample at temperature 1.0 from a learner RNG seeded by `sha256(S2_TRAIN_SEED, round, run index)`. Selection and final runs use argmax, with ties going to the lowest legal index |
| Elite probe | Off for the stage-2 player, which has no rule that consumes it. R4 measures the effect |
| `R_MAX` | 8 policy-gradient rounds |
| KL reference | Round 0, not the bare stage-1 model. Round 0 is stage 1 on the six imitation types, anchored to expert-v2, plus the cloned rules on the new types. The spec's "KL toward the stage-1 policy" has no stage-1 distribution on the new types. This is a controller ruling, presented to the user with the plan on 2026-11-30; the user said to continue |
| Round acceptance | Round k is accepted if `pair` refuses neither k vs the last accepted round nor k vs round 0, both at α 0.05 |
| Round stop | After `R_MAX` rounds, go on to the final panel. After 2 consecutive rejections, stop and ask the user before any final panel. A rejected round is discarded, and the next round trains from the last accepted policy on fresh ordinals |
| Gate research seed | `R3_SEED = 2026120101` for R4 and every round gate, and for no training run. The adopted baseline arm `full-run/r3/seedcheck-v2-s20261201` is reused as is |
| Final | `final-512`: the last accepted round vs the adopted stage-1 player. Seed `S2_FINAL_SEED = 2026120301`. Report-only, played once |
| `ROUND_RUNS` | Pinned by Task 8 before round 1 by this rule: the largest power of two ≤ `86400 / (1.2 × measured CPU-s per run)`, capped at 16,384. That is about one core-day per round, roughly one wall-hour on 24 cores, with 20% headroom. **Pinned 2026-12-01 (Task 8): 16,384.** Measured 2.565 CPU-s per run (656.6 CPU-s over 256 sampled stage2-train runs with the round-0 policy, train ordinal round 63, run alongside three selection containers). The rule's bound is 86400 / (1.2 × 2.565) ≈ 28,070, whose largest power of two is 16,384, equal to the cap |

**The `MECHANICAL` set.** Each entry is a named `Mechanical(name)`, and the list is exhaustive:
- `single`: exactly one non-potion legal action;
- `gold`: claim gold;
- `open_card_reward`: open a card reward (the pick itself is `card_reward`);
- `card_before_relic`: the claim order on the rewards screen;
- `relic`: claim a relic when no key competes;
- `open_chest`: open a chest;
- `proceed`: leave a rewards screen when nothing claimable remains;
- `act4_continue`: continue to Act 4 when legal, because the Heart is the goal.

The Task 11 exit check lists each mechanical name and its count individually.

**Potion verbs.** `use_potion` and `discard_potion` at non-combat boundaries are excluded from every option list and are never chosen, as in the heuristic. The one exception is a `discard:<potion>` option in `potion_reward`. "Legal actions" in the bijection test and in `single` means non-potion legal actions.

**Unclassified boundaries.** A boundary that is neither a typed decision nor a `Mechanical` name raises `Stage2Error`. Rules and fallbacks never play it.

**Rewards-screen routing** (`Stage2Player`):
1. Claim `gold`.
2. Open the card reward and decide `card_reward`.
3. Claim `relic`, or decide `sapphire` when a key competes.
4. Decide `emerald_reward`.
5. Claim `open_chest` where offered.
6. Decide `potion_reward`. Its options are every claimable potion plus `skip`, which is the legal `proceed` and leaves the screen. After a claim, the decision repeats over the potions still claimable, until `skip` or none remain.
7. `proceed`.


## Census of rule-played decisions (adopted baseline, R3 arm, 256 runs)

These counts come from that arm's `runs.jsonl` `heuristic_rules` and `policy_decisions.jsonl`. They set the families this plan adds:

| Rule | Count | New learned type |
|---|---|---|
| `map:path-rules-v1` | 3,875 (1,628 with more than one option) | `map` |
| `heuristic:shop:{buy,purge,leave}` | 520 | `shop` (purge targets go to `deck_select`) |
| `heuristic:neow` | 256 | `neow` |
| `heuristic:event:{first,least-loss}` | 744 | `event` for every stage and handler, ident `{event}:{choice}` at later stages |
| `heuristic:selection:{remove,upgrade}` | 457 | `deck_select` |
| `heuristic:rewards:potion` | 783 | `potion_reward` |
| `key:emerald-reward` | 2 | `emerald_reward` (take or skip; keys must be learned per the spec exit) |
| gold, card-reward opening, relic, chest, proceed | 6,901 | `MECHANICAL` |

## Review Focus

1. **A live decision whose options are not a bijection with its legal actions.** Example: a shop row priced above gold, or a select screen with confirm legal. Every option maps to exactly one legal action, and every legal action of a non-mechanical decision appears once. Covered by Task 3 `test_options_biject_legal_actions` and the Task 5 native check.
2. **A stored decision row that does not reproduce the logits it was played with.** PG would then train on features the player never saw. Covered by Task 5 `test_row_replay_reproduces_scores`.
3. **A rollout row from `selection`/`final`, or from a different parent policy, entering a PG update.** It must be refused, not filtered. Covered by Task 7 `test_refuses_non_train_rows` and `test_refuses_wrong_parent`.
4. **Transfer that silently changes arch-v3 behaviour.** On arch-v3 decision types with arch-v3 inputs, the transferred arch-v4 scores equal the v3 scores. Covered by Task 4 `test_transfer_preserves_v3_scores`.
5. **A cross-revision gate that accepts arms with different caps, rules epoch, config or missing identity keys.** Covered by Task 1 `test_pair_refuses_missing_identity_key` and Task 9 `test_stage2_gate_declares_rule_difference`.

---

### Task 1: Carried fixes from model v2

**Files:**
- Modify: `scripts/neural/run_gates.py`
- Modify: `tests/integration/test_live_reader_native.py`
- Modify: `src/spire_learn/neural/seed_bosses.py`
- Create: `scripts/neural/expert_boss_sources_entry.py`
- Test: `tests/unit/test_run_gates.py`, `tests/unit/test_seed_bosses.py`, `tests/unit/test_expert_boss_sources.py`

**Interfaces:**
- Produces:
  - `run_gates._identity(..., pair=True)` raises `GateInputError` naming the key when a pair-identity key is missing from either arm;
  - `seed_bosses.verified_boss(run, act) -> str | None` returns `None` on `SeedDerivationError`. The new `seed_bosses.boss_status(run, act) -> Literal["verified", "unverified", "abstained"]` reports which case applied, and the Task 1 entry counts it;
  - `expert_boss_sources_entry.py --dataset DIR --out FILE` writes, per character, the counts of logged, derived and unknown boss sources.

- [ ] **Step 1: Write failing tests**
  - `test_pair_refuses_missing_identity_key`: two arms that both omit `rules_epoch` → `GateInputError` containing `rules_epoch`.
  - `test_verified_boss_abstains_on_derivation_error`: a stub derivation raising `SeedDerivationError` → `None`.
  - `test_boss_source_counts`: synthetic runs with one logged, one derived and one unknown boss per character → `{"ironclad": {"logged": 1, "derived": 1, "unknown": 1}, …}`.
- [ ] **Step 2:** Run `PYTHONPATH=src:. python3 -m unittest tests.unit.test_run_gates tests.unit.test_seed_bosses tests.unit.test_expert_boss_sources`. Expected: FAIL.
- [ ] **Step 3: Implement**
  - The required-key check: use `p[key]`, not `p.get(key)`, for the pair extension fields.
  - The abstain path.
  - The counts entry.
  - In `ParityTrace`, add a stderr warning, `parity coverage: family boss has 0 checks`, when `SPIRE_LEARN_PARITY_RUNS` is set and the boss family count is 0. This mirrors the M2 warning.
- [ ] **Step 4:** Rerun Step 2. Expected: PASS. Then run full host discovery: no new failures or errors, and the test count is the base count plus the new tests.
- [ ] **Step 5:** Commit: `fix: carried model-v2 review items (pair keys, boss abstain, boss-source counts)`.
- [ ] **Step 6 (controller):** Run `expert_boss_sources_entry.py` on `expert-v2`. Record the four characters' counts in the ledger for the Task 11 doc.

### Task 2: Stage-2 train panel and return capture

**Files:**
- Modify: `scripts/neural/full_run_entry.py`
- Modify: `scripts/neural/full_run_entry.py` (`policy_rows.append`, the row writer) and `src/spire_learn/neural/stage1_player.py` (`stage1.last` row content)
- Test: `tests/unit/test_full_run_panels.py` (or the existing panel test module), `tests/unit/test_full_run_returns.py`

**Interfaces:**
- Produces:
  - `--panel stage2-train --round R`, with `R` from 0 to 63. Ordinals follow the pinned formula, and `--runs FIRST:COUNT` allows up to `TRAIN_CHUNK_RUNS` runs for this panel only.
  - `stage2_train_seed(character: str, round: int, index: int) -> int`.
  - For stage2-train chunks, `summary.json["provenance"]["panel"]` records `partition: "train"`, `round` and `replica: 200`.
  - `runs.jsonl` gains `episode_return` (float), the sum of every Gym step reward, and `reward_events` (a dict of event name to summed reward).
  - Each `policy_decisions.jsonl` row gains:
    - `return_before` (float), the cumulative reward before the decision;
    - `record` (the serialized `RunStateRecord`);
    - `partition`, `round`, `policy_summary_sha256`, `logp` (null for argmax players) and `sampled` (bool).
  - Disk: about 2 KB per row × 70 rows per run is roughly 140 KB per run, or about 2.3 GB for a 16,384-run round. Rollouts stay under `artifacts/`.

- [ ] **Step 1: Write failing tests**
  - `test_stage2_train_ordinals_disjoint`: for every character, rounds 0–63 and `i < 2**16`:
    - seeds are unique;
    - they fall inside replica 200's range;
    - they are disjoint from selection-256, final-512 and smoke seeds;
    - replica 200 is used by no other allocation. Scan `configs/neural/` and `src/` for train replicas; the scan list is in the test.
  - `test_train_chunk_limit`: a stage2-train run count of 256 is accepted and 257 is refused; selection still refuses `CHUNK_RUNS + 1`.
  - `test_episode_return_sums_steps`: a fake env with rewards `[1, 0, 5, -1]` → `episode_return == 5`, and `reward_events` sums by name.
  - `test_return_before_per_decision`: decisions at steps 1 and 3 get `return_before` 1 and 6.
- [ ] **Step 2:** Run the two modules. Expected: FAIL.
- [ ] **Step 3: Implement**
  - `play_run` accumulates rewards and info events instead of discarding them.
  - The row writer serializes the record with the existing `RunStateRecord` serializer.
- [ ] **Step 4:** Rerun the modules, then full host discovery. Expected: PASS, with no new failures; the count is the base plus the new tests.
- [ ] **Step 5:** Commit: `feat: stage-2 train panel and per-decision returns`.

### Task 3: Option families for every rule-played decision

**Files:**
- Modify: `src/spire_learn/neural/run_record.py` (the reader: options for new types)
- Modify: `src/spire_learn/neural/run_policy_features.py` (kinds, extras)
- Create: `src/spire_learn/neural/map_features.py` (subtree summaries)
- Test: `tests/unit/test_run_record_stage2.py`, `tests/unit/test_map_features.py`

**Interfaces:**
- Produces:
  - `STAGE2_TYPES = ("map", "shop", "neow", "deck_select", "potion_reward", "emerald_reward")`. `CLONE_TYPES = STAGE2_TYPES + ("event", "campfire", "sapphire")`. Here `event` covers rule-played later stages and `least-loss`; `campfire` covers `campfire:only-other` and the Ruby `key-override:campfire`; `sapphire` covers `key-override:sapphire`.
  - `event` covers every stage and handler. Later-stage and handler options use ident `{event}:{choice}`, keep the v3 `extra` encoding where stage 1 had one, and set `extra2 = (stage / 4,)`.
  - `campfire` covers every campfire boundary: rest, smith, and Lift / Toke / Dig as `rest_action` options.
  - `deck_select` covers every selection operation except the campfire `smith`, which stays `smith_target`. That includes `boss_relic_child` selections.
  - `RunObservationReader.decision(observation, legal) -> Decision | Mechanical`. A `Decision` carries `type`, `record` and `options`; each option has kind, ident, upgrades, `extra`, `extra2` and `action`, a legal action index. `Mechanical(name)` uses only the pinned names. Anything else raises `Stage2Error`.
  - `subtree_summary(nodes, edges, start_row) -> tuple[float, ...]`, of length `MAP_EXTRA = 14`.
  - `Option` keeps `extra: tuple[int, ...]` with its v3 meaning. It gains `extra2: tuple[float, ...]` (default `()`, serialized only when non-empty), and `from_json` parses it as floats.
  - The feature vector is the v3 `_extra(extra)` encoding in columns 0–5, unchanged (`[v0/4, v1/4, v2/4, p0, p1, p2]`), followed by `extra2` zero-padded in columns 6–21: `STAGE2_EXTRA_WIDTH = 16`, `EXTRA_FEATURES = 22`. New types set `extra = ()`, so columns 0–5 are zero.
  - The frozen constants `V3_OPTION_KINDS`, `V3_TYPES` and `V3_EXTRA_FEATURES = 6` stay alongside the grown lists, for loading v3.

**Option definitions** (the Extras column is `extra2`):

| Type | Options | Extras |
|---|---|---|
| `map` | One `map_node` per legal move, with ident = room kind | The node's `x / 6`, plus the subtree summary. For each of monster, elite, rest, shop, event and treasure, give the min and max count on any path from the node to the boss, divided by 10. Add burning-elite reachable (0/1) and path count `log2(1+n) / 10`. |
| `shop` | `shop_card` / `shop_relic` / `shop_potion` / `purge` per purchasable legal row, plus `leave` | price / 300, price / gold, and an on-sale flag |
| `neow` | One `neow` per blessing, with ident `bonus:cost`, the same naming as the expert weak rows | none |
| `deck_select` | One `deck_card` per eligible card, plus `confirm` / `cancel` when legal | A one-hot operation (remove, upgrade, transform, duplicate, other) and the remaining picks / 3 |
| `potion_reward` | One `potion` (take) per claimable potion, plus `skip`, which is the legal `proceed`; when slots are full, `discard:<potion>` options if legal | free slots / 5 |
| `emerald_reward` | `key` (take) plus `skip` | none |
| `event` | As in stage 1; later stages and handlers use ident `{event}:{choice}` | `stage / 4` |
| `campfire` | As in stage 1, plus `rest_action` Lift / Toke / Dig | none |

- [ ] **Step 1: Write failing tests**, built from synthetic observations, one per type:
  - `test_options_biject_legal_actions`: for each type, the `action`s are distinct, and every non-potion legal action of the decision appears once. The `discard:<potion>` options of `potion_reward` are the exception.
  - `test_mechanical_named`: gold claim, a single non-potion legal action, proceed with nothing claimable and Act 4 continue → the matching `Mechanical` names.
  - `test_unknown_boundary_raises`: a synthetic boundary that fits no type → `Stage2Error`.
  - `test_potion_verbs_excluded`: a map boundary with a legal `discard_potion` → map options only, and the bijection still holds over non-potion actions.
  - `test_every_rule_label_routed`: every rule label emitted by `noncombat_heuristic.py`, `path_rules.py` and `stage1_player.py` maps to a typed decision or a `Mechanical` name. The test holds the label list and fails on any unmapped label.
  - `test_later_stage_event_ident`: one test each for a later-stage handler event and a `least-loss` event.
  - `test_smith_stays_smith_target` and `test_boss_relic_child_is_deck_select`.
  - `test_encode_v3_rows_unchanged`: columns 0–5 of the encoded features for v3 rows equal the v3 encoding.
  - `test_subtree_summary_small_map`: a hand-built 4-row map with known min and max counts → the exact tuple.
  - `test_shop_unaffordable_rows_excluded`: a row priced above gold that the Gym marks not legal → absent.
  - `test_event_stage_extra`.
  - `test_map_features_ignore_unvisited_resolved_room`: changing an unvisited node's `resolved_room`, or any map column the reader does not publish as revealed, leaves every map option's extras unchanged.
  - `test_option_extra2_roundtrip`: an option with `extra2` `[0.25, 1.5]` survives `to_json`/`from_json` exactly, and a v3 row with no `extra2` loads unchanged.
- [ ] **Step 2:** Run the modules. Expected: FAIL.
- [ ] **Step 3: Implement.** Use the Gym's legal actions as the only source of options. Read the map, shop and selection fields the stage-1 reader already parses. Map node extras use only revealed nodes and edges.
- [ ] **Step 4:** Rerun the modules, then full discovery. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: learned option families for every non-mechanical decision`.

### Task 4: arch-v4 model, vocab extension and function-preserving transfer

**Files:**
- Modify: `src/spire_learn/neural/run_policy.py`
- Modify: `src/spire_learn/neural/run_policy_features.py`
- Modify: `scripts/neural/gated_tests_entry.py` (add route `--run-policy-v4` → `tests.neural.test_run_policy_v4`)
- Test: `tests/neural/test_run_policy_v4.py` (container), `tests/unit/test_run_policy_vocab_v4.py` (host)

**Interfaces:**
- Consumes: Task 3 `STAGE2_TYPES`, `CLONE_TYPES`, `EXTRA_FEATURES`.
- Produces:
  - Architecture id `run-policy-arch-v4`. Summary schema `spire-learn-run-policy-summary-v4`, checkpoint schema `…-checkpoint-v4`, vocab schema `spire-learn-run-policy-vocab-v3`.
  - `RunPolicy(..., value_outputs=3)`: floor/57 and P(win) stay sigmoid; return-to-go / `RETURN_SCALE` is linear.
  - `extend_vocab(v3: FeatureVocab, names: Iterable[str], kinds, types) -> FeatureVocab`. Existing ids are unchanged and new entries are appended.
  - `transfer_from_v3(v3_dir: Path, expected_summary_sha256: str, vocab: FeatureVocab, settings) -> tuple[model, TransferReport]`:
    - it refuses a v3 summary whose SHA-256 differs from `expected_summary_sha256`;
    - it copies every same-named, same-shaped tensor;
    - it copies the old rows of grown embeddings, and copies `extras` projection columns 0–5 exactly;
    - new extra columns, value-output rows and type embeddings start at zero.
  - `load_run_policy` and `FeatureVocab.from_json` dispatch on the architecture or vocab schema id. v3 loads with the frozen `V3_*` constants and an `extras` in-width of 6, and scores exactly as before. v4 uses the grown lists.
  - `RunPolicyPlayerModel.scores_and_value(record, options, decision_type) -> (logits, value)`.

- [ ] **Step 1: Write failing tests**
  - `test_transfer_preserves_v3_scores`: build a tiny v3 model with random weights, then transfer. On 50 random arch-v3 rows, including event rows with non-empty integer extras, the v4 logits equal the v3 logits within 1e-6.
  - `test_transfer_report_lists_new_params`.
  - `test_vocab_extension_keeps_ids`.
  - `test_v4_refuses_mismatched_summary_sha`.
  - `test_return_value_output_linear`.
  - `test_adopted_v3_still_loads`: the container test loads the adopted policy, checking `3dd40923…`, through `load_run_policy` and scores a fixture row identically to `42d1598`. The expected logits are captured at `42d1598` and stored in the fixture.
- [ ] **Step 2:** Run the host test locally. Run the container test via `gated_tests_entry.py --run-policy-v4`. Expected: FAIL.
- [ ] **Step 3: Implement.** The zero-initialized new parameters are what make the transfer function-preserving. New type embeddings must not shift old types' scores.
- [ ] **Step 4:** Rerun both. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: run policy arch-v4 with transfer from arch-v3`.

### Task 5: Stage-2 player and the `stage2` harness mode

**Files:**
- Create: `src/spire_learn/neural/stage2_player.py`
- Modify: `scripts/neural/full_run_entry.py`
- Modify: `scripts/neural/gated_tests_entry.py` (add route `--stage2-native`)
- Test: `tests/unit/test_stage2_player.py`, `tests/integration/test_stage2_native.py`

**Interfaces:**
- Consumes: Task 3 `RunObservationReader.decision`, Task 4 `scores_and_value`, Task 2 row fields.
- Produces:
  - `Stage2Player(policy_dir: Path, *, expected_summary_sha256: str, sample: bool, research_seed: int, round: int, run_index: int)`, with `.choose(observation, legal, flags) -> Choice`. `MECHANICAL` decisions get `rule="mechanical:<name>"`. Learned decisions get `rule="policy:<type>"`, and their rows carry `logp` when sampling.
  - Harness: `--noncombat-player stage2:<abs dir>,sha=<summary sha>[,sample=on]`. No elite probe. `summary.json["provenance"]["noncombat_player"] = {"kind": "stage2", "policy": <dir>, "sample": <bool>}`.
  - `summary.json["provenance"]["stage2"] = {policy_summary_sha256, architecture, round, sample, research_seed, mechanical_set_sha256}`. The stage-1 block is absent for stage-2 arms.
  - `runs.jsonl` gains `rule_played` and `mechanical` counts. `rule_played` counts every `Choice.rule` that is neither `policy:` nor `mechanical:`, and must be 0.
  - The #133 boss guards (a hidden boss or an out-of-vocabulary boss at a scored decision raises) apply unchanged. `Stage2Error` covers the Task 3 unclassified boundaries.
  - `Stage1Player` also writes a full Task 3 row (options from `RunObservationReader.decision`, with `chosen` set to the rule's action and `rule` set to the rule label) for every rule-played decision whose Task 3 type is in `CLONE_TYPES`. These rows are round 0's clone data. If `decision()` raises `Stage2Error` while a clone row is being written, the row is skipped and counted as `clone_unrouted` in `runs.jsonl`. The stage-1 run itself continues.

- [ ] **Step 1: Write failing tests**
  - `test_sampling_deterministic_per_run`: same seed and run index → same choices; a different run index → a different stream.
  - `test_sampling_rng_never_reads_env_seed`: the player constructor has no env-seed parameter, and no code path passes the environment seed to it. Use an AST scan of `stage2_player.py` like the Task 2 seed scan of model v2.
  - `test_logp_matches_softmax`: the logged `logp` equals `log_softmax(logits)[chosen]`.
  - `test_argmax_ties_lowest`.
  - `test_row_replay_reproduces_scores`: rebuild features from a written row's `record` and `options` → logits equal the logged `scores` within 1e-6.
  - `test_rule_played_zero` on a synthetic episode covering all types.
  - `test_clone_unrouted_counted`: a stage-1 rule boundary that makes `decision()` raise `Stage2Error` → no clone row, `clone_unrouted == 1`, and the run continues.
- [ ] **Step 2:** Run the unit tests. Expected: FAIL.
- [ ] **Step 3: Implement.** The native test `test_stage2_native` plays 4 stage2-train smoke runs, round 63, `i` 0–3. It uses the Task 4 transfer of the adopted model, with `sample=on` and the gym-1.2.8 profile, and asserts:
  - `rule_played == 0` and fallbacks are 0;
  - every row's options biject the legal actions;
  - a second identical call reproduces `policy_decisions.jsonl` byte for byte;
  - row replay reproduces the scores.
- [ ] **Step 4:** Run the units on the host. The controller runs `gated_tests_entry.py --stage2-native`, and also `--full-run-native` and `--live-reader-check`. Expected: all OK.
- [ ] **Step 5:** Commit: `feat: stage-2 player with sampled train rollouts`.

### Task 6: Round 0, cloning the rules and transferring stage 1

**Files:**
- Create: `scripts/neural/run_policy_clone_entry.py`
- Create: `configs/neural/run-decisions/run-policy-ironclad-s2-round0.toml`
- Modify: `src/spire_learn/neural/run_policy.py` (`train_round0`)
- Test: `tests/unit/test_run_policy_clone.py`, `tests/neural/test_run_policy_v4.py`

**Interfaces:**
- Consumes: Task 2 rows (from `CLONE_RUNS` stage-1 runs), Task 3 reader, Task 4 transfer.
- Produces:
  - `build_clone_rows(chunk_dirs) -> list[CloneRow]`. It takes the stage-1 rule rows of the `CLONE_TYPES` that Task 5 writes. Each row is labelled with the rule's choice. Rows with a single option are dropped and counted. Only `partition == "train"` is accepted.
  - `Round0Config` (TOML, unknown keys refused): the arch-v3 keys, plus `clone_weight = 1.0`, `expert_weight = 1.0`, `return_weight = 0.5`, `clone_holdout_share = 0.1`, `seed = 20261202`.
  - Vocab: `extend_vocab` from the adopted v3 vocab, with the new names, kinds and types taken from the train clone rows only (the option idents and the record names).
  - `train_round0(config, clone_rows, expert_dir, adopted_dir, output) -> dict`. The loss is:
    - `clone_weight` × cross-entropy on clone rows;
    - plus `expert_weight` × cross-entropy on expert-v2 train rows of the six stage-1 types, as an anchor, with their floor/win value loss at the existing `value_weight`;
    - plus `return_weight` × MSE of the return output against G / `RETURN_SCALE`, over every decision row in the clone runs (policy and rule rows alike).
    The checkpoint is selected by minimum `clone_weight × clone holdout NLL + expert_weight × expert-v2 selection NLL`. The clone holdout is a 10% hash split by run. The expert-v2 `selection` rows are the anchor's validation, and `final` rows are never read.
  - Output: an arch-v4 policy directory whose summary records the parent v3 SHA and the clone and expert dataset SHAs.

- [ ] **Step 1: Write failing tests**
  - `test_clone_refuses_non_train`.
  - `test_clone_drops_single_option_rows_counted`.
  - `test_clone_label_is_rule_choice`.
  - `test_round0_summary_records_parents`, in the container.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Implement.** Check that `build_clone_rows` finds counts within ±10% of the census table, scaled to 4,096 runs.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: round-0 rule cloning on stage-1 train runs`.

### Task 7: Policy-gradient trainer

**Files:**
- Create: `src/spire_learn/neural/run_policy_pg.py`
- Create: `scripts/neural/run_policy_pg_entry.py`
- Create: `configs/neural/run-decisions/run-policy-ironclad-s2-pg.toml` (the PPO settings above)
- Modify: `scripts/neural/gated_tests_entry.py` (add route `--run-policy-pg` → `tests.neural.test_run_policy_pg`)
- Test: `tests/unit/test_run_policy_pg_rows.py` (host), `tests/neural/test_run_policy_pg.py` (container)

**Interfaces:**
- Consumes:
  - Task 2 rows from `--panel stage2-train --round k`;
  - Task 4 model;
  - the parent policy (last accepted) and the reference policy (round 0).
- Produces:
  - `load_rollout_rows(chunk_dirs, *, round, parent_sha256) -> RolloutRows`. It refuses non-train rows, a wrong round, a wrong `policy_summary_sha256`, rows with `sampled == false` or missing `logp`, and runs without `episode_return`.
  - Censored runs have truncated returns. They are dropped and counted, and the load refuses the round if more than 2% of runs are censored (`MAX_CENSORED_SHARE = 0.02`).
  - `PgConfig` (TOML, unknown keys refused): `lr`, `weight_decay`, `epochs`, `minibatch`, `clip`, `value_coef`, `entropy_coef`, `kl_coef`, `grad_clip`, `seed_base`, `rollout_runs`, `max_censored_share`, `threads`, `device`. The values are the pinned PPO settings; `rollout_runs` is set by Task 8.
  - `pg_update(model, reference, rows, config) -> PgReport`. It reports per-epoch loss parts, mean KL, clip fraction and explained variance.
  - `run_policy_pg_entry.py --parent DIR --reference DIR --rollouts DIR... --config FILE --round k --output DIR`. It writes an arch-v4 policy directory whose summary records the round, the parent SHA, the reference SHA and the rollout dataset SHA.

- [ ] **Step 1: Write failing tests**
  - `test_refuses_non_train_rows`, `test_refuses_wrong_parent`, `test_refuses_unsampled_rows`.
  - `test_censored_runs_dropped_and_capped`: 1 censored run in 100 → dropped and counted; 3 in 100 → refused.
  - `test_mc_advantage`: `episode_return` 10 with `return_before` [0, 4, 9] and value outputs [0.1, 0.1, 0.0] → G = [10, 6, 1]. The raw advantages G − 50·V are [5, 1, 1], then normalized.
  - `test_clip_objective`: with ratio 1.5, A > 0 and clip 0.2, the objective uses 1.2·A.
  - `test_kl_zero_when_equal`, and a KL gradient that pushes logits toward the reference.
  - `test_pg_moves_logp_up_for_positive_advantage`, in the container on a 2-option toy.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Implement.** Before the epochs, compute advantages once under `torch.no_grad()` from the parent model's value output, and normalize them once over the rollout. Compute KL exactly over each decision's legal options, `KL(π_θ‖π_ref)`. The value loss is MSE on G / `RETURN_SCALE`. Floor and win outputs are not trained in PG.
- [ ] **Step 4:** Rerun. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: stage-2 PPO-clip trainer with KL to round 0`.

### Task 8: Cost measurement and the `ROUND_RUNS` pin (controller)

- [ ] **Step 1:** On the gated root at the merged Task 7 head, play stage2-train round 63, runs `i` 0–255 (one chunk). Use the Task 6 round-0 policy, or the Task 4 transfer if round 0 is not trained yet, with `sample=on` and `S2_TRAIN_SEED`.
- [ ] **Step 2:** Compute CPU-s per run from `report.json`, then `ROUND_RUNS` by the pinned rule.
- [ ] **Step 3:** Commit the value to "Pinned constants" in this plan and to the PG config (`rollout_runs`), in one config PR with one Sonnet reviewer. Do this before round 1.

### Task 9: Stage-2 gates

**Files:**
- Modify: `scripts/neural/run_gates.py`
- Test: `tests/unit/test_run_gates.py`

**Interfaces:**
- Produces:
  - `pair --gate R3|R4|S2-ROUND|S2-FINAL`. The default is `R3`, which behaves exactly as today.
  - `load_arm` checks within-arm consistency of the `stage2` block, alongside `noncombat_player` and `stage1`.
  - `evaluate_pair` takes its `_is_stage1` and `stage1`-block checks from the gate: R3 checks as today; R4 requires `b` to be stage-1 and `a` to be stage-2; S2-ROUND and S2-FINAL compare `stage2` blocks.
    - R4: `a` = stage-2 (any round), `b` = stage-1 full/keys-on. It allows exactly these declared differences: noncombat player kind, `path_rules_sha256`, `act_elites_sha256` and the probe block. All other identity must match, R3_SEED is required, and the panel is selection-256.
    - S2-ROUND: both arms are stage-2, with any differing policy, R3_SEED and selection-256.
    - S2-FINAL: `final-512`, `S2_FINAL_SEED`, report-only. Exit 0 unless there is a fault or a censor stop.
  - `stage2-round --candidate DIRS --previous DIRS --round0 DIRS --out FILE`. It runs both S2-ROUND pairs, then writes `{accepted: bool, pairs: {...}}`. Exit 0 means accepted and exit 5 means rejected. Exit 2 (input error) and exit 6 (censor stop) pass through unchanged. In round 1, `previous` is round 0 and both pairs coincide.

- [ ] **Step 1: Write failing tests**
  - `test_stage2_gate_declares_rule_difference`: R4 accepts a stage-2 vs stage-1 pair that differs only in the declared fields, and refuses a caps difference.
  - `test_stage2_round_rejects_if_either_pair_loses`.
  - `test_s2_final_requires_final_panel`.
  - `test_r3_default_unchanged`: `pair` without `--gate` reproduces the committed R3 fixture verdict.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Reuse `evaluate_pair` and the provenance from #133. Parameterize `load_arm` (`PANEL_RUNS` 256 or 512) and `check_shared` (partition and panel name) by gate, because these values are hard-coded to selection-256 today.
- [ ] **Step 4:** Rerun, then full discovery. Expected: PASS, with no new failures, the count rising only by the new tests, and `test_r3_default_unchanged` passing.
- [ ] **Step 5:** Commit: `feat: stage-2 gates R4, round acceptance and final report`.

### Task 10: Round 0 and gate R4 (controller)

- [ ] **Step 1:** Play `CLONE_RUNS`: stage2-train round 0, `i` 0–4095, with the adopted stage-1 player (`stage1:<adopted>,arm=full,keys=on`, argmax, probe on, `S2_TRAIN_SEED`). Use 16 chunks of 256. Check every chunk's `stage1.policy_summary_sha256` against the pin.
- [ ] **Step 2:** Train round 0 with `run_policy_clone_entry.py`. Record in the ledger:
  - the clone row counts by type;
  - the selection NLL per type;
  - the summary SHA;
  - `clone_unrouted`, which must be 0, or else each label is explained in the ledger and routed before round 0 trains.
- [ ] **Step 3:** Play selection-256 with `stage2:<round0>,sha=…`, argmax, R3_SEED, in 32 chunks.
- [ ] **Step 4:** Run `run_gates.py pair --gate R4 --a <round0 chunks> --b full-run/r3/seedcheck-v2-s20261201/chunk-*/runs`. If R4 is refused, stop and ask the user.
- [ ] **Step 5:** Record in the ledger: `rule_played` (must be 0), the count for each mechanical name, fallbacks, CPU-s per run, and the probe-off effect (mean floors, boss entry HP). Expect small shop differences: the shop rule's one-buy, one-purge per room limit depends on room history that the features do not carry.

### Task 11: PG rounds, final panel and results (controller and docs)

- [ ] **Step 1: The round loop**, for k = 1 … `R_MAX`:
  1. Play `ROUND_RUNS` stage2-train round k runs from the last accepted policy, with `sample=on` and `S2_TRAIN_SEED`.
  2. Run `run_policy_pg_entry.py`.
  3. Play selection-256 with the new policy, argmax.
  4. Run `run_gates.py stage2-round`.
  5. Apply the pinned acceptance and stop rules.
  6. Write one ledger line per round: the PgReport summary, the censored-run count, mean floors, act-boss clears, Heart, `rule_played`, the verdict and CPU.
  7. On 2 consecutive rejections, stop and ask the user. Do not go on to Step 2.
- [ ] **Step 2:** Play `final-512` once, for both the last accepted round and the adopted stage-1 player. Run `pair --gate S2-FINAL`.
- [ ] **Step 3: Diagnostics** (carried M4). From the selection-256 `policy_decisions.jsonl` of round 0 and the last accepted round, tabulate live pre-boss rest vs smith by act boss, on floors 15, 32 and 49.
- [ ] **Step 4: Write `docs/neural-run-decisions-stage2.md`**, with aggregates only. Cover:
  - the census;
  - round 0 and R4;
  - the round table;
  - the gates, disclosing that up to 9 gates (1 R4 plus up to 8 rounds, which is up to 17 pair tests) reuse selection-256;
  - the final panel with the Heart-win binomial 95% CI;
  - the stage-2 exit check: `rule_played == 0` and fallbacks 0 on the final panel, and each mechanical name listed with its count and reason;
  - the boss-source counts from Task 1;
  - the rest-by-boss table;
  - CPU;
  - the censored runs per round, and the bias from dropping them: it falls against the longest runs and is bounded by the 2% cap;
  - RNG-001 and TIME-001.
  Add a README line. One Sonnet reviewer.
- [ ] **Step 5:** Pin the stage-3 starting policy by summary SHA in the doc.
