# Learned run decisions: design

Status: draft for user approval (brainstormed 2026-11-29). Approach chosen by the user: 1, imitate Baalorlord and then improve from our own runs.

## Intent

The user's goal is to win Slay the Spire at Ascension 20 from Neow to the Heart with Ironclad, Silent, Defect and Watcher, on Spire Gym Standard rules. For this project, a win is a Heart kill, which needs all three keys. Ironclad comes first.

Combat is no longer the binding limit. The distilled S1 combat student plays fights about as well as the `current-v2` search teacher (`docs/neural-distillation-gym-1.2.4.md`). Yet almost every run on the 64-run panel ends in Act 1 (S1 and the teacher reach about 12 floors), because the hand-written `noncombat-heuristic-v1` builds weak decks and takes poor paths (`docs/neural-full-run-panel.md`).

This project replaces that heuristic with learned decisions for card rewards, rest sites, boss relics, events, Neow, shops, paths and keys. The user wants this for two reasons:
- less hand-tuning;
- full runs that reach deep floors, so the fights those runs meet become fresh training states for the combat students.

## Goals

- Heart wins at A20 on Gym Standard for each of the four characters, measured on fixed, seeded run panels. A separate model per character is fine (user, 2026-11-20).
- Per-character milestones, in order:
  1. beat `noncombat-heuristic-v1` on the run panel;
  2. clear the Act 1 boss in most runs;
  3. reach the Act 3 boss regularly;
  4. win against the Heart.
- Fights from our own runs feed the combat students' training data.
- **The end state has no hand-written rules in the decision loop** (user, 2026-11-29). Every run decision, including paths, keys, Neow and shops, comes from a learned model. `path-rules-v1` and the heuristic's Neow and shop rules are starting points only, used to initialise the learned heads and as baseline arms. After stage 2 they play no decisions.

## Non-goals

- Claims about the original game. Results are simulator results under RNG-001 and TIME-001.
- New combat search work. A learned value inside the search is a separate project.
- The transformer PPO arm (user, 2026-11-29).
- Changes to Spire Gym. Anything we need from the Gym is requested as a Bead.

## Anti-goals

These count as failure even if the numbers rise:
- **A bigger hand-written rule set.** Rules are allowed only as clearly labelled, pre-registered starting points: the path rules from the user's heuristics, and the existing heuristic as a baseline. Learning must be able to override them.
- **Any input a player cannot see:**
  - seeds, including the logs' `seed_played`;
  - RNG state or draw order;
  - unrevealed map content or upcoming rewards;
  - privileged checkpoints or diagnostics, whether as policy inputs or as training targets built from hidden information.
- **Publishing or committing Baalorlord-derived data.** It stays local under `artifacts/`; aggregates only.

## Constraints (standing, carried over)

- Faults are errors, never losses or truncations. Nothing is silently retried.
- Never edit or commit the repo tree that a running container mounts, and never `git pull` main while a container runs.
- Never modify a Gym checkout; `~/repos/spire-lab` is read-only.
- Install nothing. numpy and torch are container-only. Ask before any new dependency.
- The GPU is shared, Hermes first, through `gpu_wait`. It is held by the petranaki pilot until its "done" message. Stages 0–2 must run on CPU.
- Train, selection and final cases stay separate. Every experiment records:
  - the Gym revision and dirty state, and the profile;
  - the schema, reward and learner config, with hashes;
  - seeds and budgets.
- Pin: rules epoch `gym-1.2.4`, Gym v1.2.6 drop-in (`configs/neural/gym-1.2.6/runtime.json`). No mid-project re-pin unless a release fixes a blocker.
- Delivery: PRs to klottick/spire-learn. Behaviour code gets two reviewers (Sonnet medium plus Gemini Neon Low through Paseo); docs, configs and tests get one.

## What exists today

- **Full-run harness** (`scripts/neural/full_run_entry.py`):
  - plays whole Ironclad A20 Standard runs, with combat players `teacher:`, `checkpoint:` and `student:`, and `noncombat-heuristic-v1` for everything else;
  - **keys are skipped**, so runs end at the Act 3 boss;
  - uses a 64-run selection panel (ordinals `2**34 + i`) and caps of 500 actions per turn, 1,024 per fight and 10,000 decisions per run.
  - An S1-played Act 1 run costs about 3 CPU-seconds for about 300 decisions. A full Heart run is estimated at 20–40 CPU-seconds. The host has 32 threads.
- **Gym run observation** (Gym `docs/standard-run-api.md`, M34):
  - every character, A20, all acts and the Heart;
  - the public map: `map_nodes`, `map_edges` and `current_node`, with kind, burning elite, visited and revealed;
  - `offers` covering card, relic, potion, shop prices, Neow categories, rewards and drawbacks, and event options with parameters;
  - deck, relics, potions, keys (`ruby`, `sapphire`, `emerald` in `context`), HP and gold;
  - the reward `spire-gym-floor-key-terminal-reward-v1`.
  - Runs can be recorded and replayed to a chosen decision, which is how fights from our runs become combat states.
- **Expert logs** (local, `artifacts/development/neural-combat/baalorlord-runs-20261119/raw*/`). All runs are A20 and every win reaches floor 57, the Heart:

  | Character | A20 runs | Heart wins |
  |---|---|---|
  | Ironclad | 677 | 426 |
  | Silent | 627 | 337 |
  | Defect | 661 | 347 |
  | Watcher | 436 | 321 |

- **Reconstruction code** (`src/spire_learn/neural/run_states.py`, `standard_names.py`):
  - already rebuilds the deck (with upgrades) and relics at any floor (`deck_at`, `relics_at`);
  - maps his card and relic names to Gym IDs.
  - `standard_stream.run_split(run_id)` splits runs 80/10/10 into train, selection and final by hash. The combat datasets already use this split.
- **Combat players:**
  - S1 is Ironclad-only, trained on Ironclad train-split fights.
  - `current-v2` (the search teacher) plays any character on CPU, but slowly: about 13 CPU-seconds per Act 1 run, more for long runs.
  - The fight table already holds level-0 states for all four characters: about 10k fights each for Silent and Defect, and 6.7k for Watcher.

## What the logs record, per decision type

| Decision | Logged | Options known? | Use |
|---|---|---|---|
| Card reward | picked card (or skip, or Singing Bowl), `not_picked`, floor | yes, the full offer | imitation (strong) |
| Boss relic | picked, `not_picked` | yes | imitation (strong) |
| Rest site | REST / SMITH (+ target) / RECALL / LIFT / DIG / PURGE (Peace Pipe), floor | derivable from relics and keys held | imitation (strong); RECALL gives Ruby-key timing (1,766 cases) |
| Event | event name, `player_choice` string, HP, gold, cards and relics effects | the event's options are known from the Gym's descriptor once the strings are mapped | imitation after a name mapping |
| Neow | the chosen bonus and cost | no, the other three are not logged | weak (positive-only) |
| Shop | bought items and purges, with floors | no, the offers are not logged | weak (positive-only) |
| Path | room type taken per floor | no, the map is not logged | no imitation; rules first |
| Sapphire key | inferable: a treasure floor with no relic gained | partly | weak label |
| Emerald key | not identifiable | no | rules first |

## Approaches considered

1. **Imitate Baalorlord, then improve from our own runs (chosen).** A learned decision model scores each offered option. It is first trained to match his choices where the logs support it, with paths starting from the user's heuristics. It is then improved by learning from full runs with the combat student fighting. This uses the strongest data we have, gives a sensible start, and the second stage fixes what the logs cannot teach (paths, shops, Gym-specific differences).
2. **A run-value score.** Predict win odds from deck, relics and HP, and pick the option with the best prediction. It is simpler, but 2,400 outcomes are few and confounded with his combat skill. It is kept as a helper: the value head in approach 1.
3. **Learn from our own runs only, starting from the heuristic.** Runs are long and each outcome carries little signal, so this would likely need hundreds of thousands of runs. It is too slow and risky as a first step.

## Design

### Stages

| Stage | What | Compute |
|---|---|---|
| 0 | Expert decision dataset for all four characters, from the logs | CPU |
| 1 | Ironclad imitation policy, keys on, the path rules; gate R2 against the heuristic | CPU |
| 2 | Ironclad improvement from its own runs (combat frozen: S1) | CPU |
| 3 | Run-sourced combat states: label with `current-v2`, retrain the Ironclad combat student, re-measure runs | CPU labelling, GPU training (after the hold) |
| 4 | Silent, Defect, Watcher: each gets a combat student (distillation on its own fights), then stages 1–3 | CPU + GPU |

Each stage is its own implementation plan. The first plan covers stages 0 and 1.

### The decision player interface

- The harness gains `--noncombat-player`, which takes either `heuristic` (today's behaviour, unchanged, keys still skipped) or `policy:<absolute dir>`.
- A policy player:
  - reads the live public Run observation and legal actions;
  - returns one legal action and a record of the option scores;
  - may take keys.
- `--character` is added. The panels are per character, with disjoint ordinals, and the existing Ironclad panel stays reproducible.
- Decisions the policy does not cover are played by the declared fallback (the heuristic's rule). They are counted and reported, as fallbacks are today. A rising fallback count is a bug to fix, not a feature.

### Shared state features

The policy's inputs come from one canonical **run-state record**, which can be produced two ways:
- (a) from the live Gym observation;
- (b) from a reconstructed log floor.

Both must yield identical features for the same state, which a test checks with a Gym-played floor rebuilt both ways. The record holds:
- character, act and floor;
- HP and max HP, and gold;
- the deck as card IDs with upgrade levels;
- relics;
- potions and potion slots;
- the keys held;
- the next boss, where the map shows it.

Inputs the logs never provide are not used by imitation-trained heads. These are the map, shop offers and relic counters. The heads that need them (path, shop) are added in stage 2, where they learn from our own runs.

### Model

- One network per character. Its parts:
  - a run-state encoder: bags of card, relic and potion embeddings plus scalars;
  - an option encoder per option family: card, relic, potion, rest action, event option (event ID, option index, parameter semantics), Neow option, shop item with price, and map node with a summary of its reachable subtree;
  - a scorer `logit(state, option)`, softmax over the legal options;
  - a value head that predicts the run's outcome (floors and win). It serves as the stage-2 baseline, and it is approach 2 in its helper role.
- It must train on CPU in the container. The stage-1 dataset is about 100k decisions per character.
- Sizes and layer choices are left to the builder.

### Stage 0: the expert dataset

- For every A20 run, emit one row per logged decision. Each row carries:
  - the run-state record just before the decision;
  - the options, where they are known, and the chosen option;
  - the decision type, the floor, the split (`run_split`), and the run's final floor and outcome.
- **Event names:** a mapping table from his event names and `player_choice` strings to Gym event IDs and option indices. It is authored once, validated against the Gym's event descriptors, and unmapped strings are counted, not dropped silently. This is a data mapping, not strategy.
- **Weak labels** (Neow, shop and the inferred sapphire key) are kept in separate tables and used only as positive-only auxiliary terms, if at all. The builder may leave them out of stage 1 entirely.
- Rows whose state cannot be rebuilt are excluded and counted, using the same reasons `run_states.py` already reports.
- **Labels:** every A20 run is used with equal weight, wins and losses alike. A run's outcome is never an input, because it is future information. The builder may compare a wins-only variant on selection-split agreement.
- **Fit to the Gym:** count logged options the Gym could not offer, such as a card outside the character's Gym pool or an event option the Gym lacks. Report them per type.
- **Stage-0 acceptance (my call):** for each character and strong decision type, at least 95% of logged decisions rebuild and map. Below that, stop and report before stage 1.
- Outputs stay under `artifacts/`. Aggregate coverage per decision type and character is reported.

### Stage 1: imitation and keys

- **Harness first.** The harness has never driven key actions or Act 4: today it ends at `act3_no_keys`. Stage 1 begins with a smoke run through the Heart, using `current-v2` and smoke seeds. It checks that each key (Recall, the Sapphire chest choice, the burning elite) is a distinct legal action the player can take, and that the Act 4 route and the Heart fight run without faults.
- **Combat coverage.** The combat panels include Act 4 cases, and S1 was trained on the same train-split stream. But its Act 4 strength has never been reported on its own, and PPO, the earlier learner, was weakest there (`docs/neural-standard-baseline-gym-1.2.4.md`, by-act table). The smoke run and the R2 report therefore give S1's Act 4 and Heart results separately. Heart wins depend heavily on combat, so R2 is ranked on floors first.

- Train the scorer on the strong decision types: card reward, boss relic, rest site and mapped events. Use cross-entropy over the offered options, select on selection-split negative log-likelihood and top-1 agreement, and do not touch the final split.
- **Paths:** `path-rules-v1`, written from the heuristics the user will supply and pre-registered before any panel run. It includes the emerald key (the burning elite). Stage 0 does not depend on these rules; R2 does.
- **Keys:**
  - Ruby comes through the imitated rest-site choice (RECALL).
  - Sapphire comes through a rule in `path-rules-v1`, or the weak label.
  - The Act 3 ending takes the Heart route when all three keys are held.
- **Neow and shops:** the existing heuristic rules, labelled as the fallback, until stage 2.
- **Gate R2:**
  - Setup: the stage-1 policy against `noncombat-heuristic-v1`, both with S1 fighting, on the Ironclad selection run panel (256 runs, same seeds per player).
  - Test: exact two-sided sign test on the paired rank key (floors reached, then Heart win), α 0.05.
  - Pass: significantly better. On a fail, stop for a user ruling.
  - The gated comparison is the whole stage-1 player against the heuristic, keys and all. Report-only arms show where any gain comes from:
    - the heuristic with only the imitated card-reward head swapped in;
    - the stage-1 player with keys off.
    Taking keys may cost early floors, for example on the emerald elite, and these arms make that visible.
  - Power: with 256 pairs and about a third tied (as in R1), about 171 pairs are decisive. A pass needs 99 of them (57.9%) to go one way. Power is about 74% at a true 60% share and 88% at 62%.
  - Also reported: act-boss clears, keys collected, HP entering each boss, fallbacks and caps.

### `path-rules-v1` (from the user's heuristics, 2026-11-29)

The user's heuristics, as given:
- **Elites and fires together.** Optimize the combination of elites and fires. If the deck is poor at elite fights, path for fires alone.
- **Fires are strong.** Smithing and resting are both strong, so the path changes when the player holds Fusion Hammer (no smithing) or Coffee Dripper (no resting).
- **Keys are delayed.** The keys from fires (Ruby, by Recall) and chests (Sapphire) are usually best taken in Act 3, which delays the cost of giving up that floor, but not always, depending on the options.
- **Normal fights beat events,** mainly because fights give potions and events often don't. With a full potion belt the two are closer.
- **The hard pool is a big step up.** In Act 1, keep hard-pool fights to a minimum until after the first fire.

How the rules use them (my design; the constants are pre-registered before any panel run):
- **Map inputs are public only.** Path search and every map-reading head use an allow-list of `map_nodes` columns: floor, x, y, kind, burning, visited and revealed. `resolved_room` is used only for nodes already visited, so it never reveals a `?` room ahead. A test checks that changing a non-allowed or unvisited `resolved_room` value changes no score. The reachable-subtree summary in the option encoder is built from the same allow-list.
- **Path search.**
  - At each map choice, list every path from the current node to the act boss on the visible public map; act maps are small.
  - Score each path and take the first step of the best one. Ties go to the lowest legal index.
- **Elite readiness** is measured, not guessed from the deck:
  - Before scoring, build Standard combat catalog entries from the current public state: deck, relics, counters, potions and HP. Each entry uses one elite encounter from the current act's elite set, which is game knowledge, not the hidden next elite.
  - Play each entry a few times with the run's combat player, on research seeds.
  - The result is the expected HP loss and the death rate. "Poor at elites" means the death rate or expected loss is above a pre-registered threshold.
  - For the emerald key, the same probe runs with each of the Gym's four burning types (`strength`, `max_hp`, `metallicize`, `regeneration`) and averages over them, with a stricter threshold.
  - The probe only simulates publicly possible fights with their own seeds, so it reads no hidden state.
  - Cost: its CPU is part of each run's CPU. It is not in the 20–40 CPU-second estimate above, so stage 1 measures it. Probe size (fights per elite) is a pre-registered constant, and results are cached per (deck, relics, HP bucket, act) within a run. The stage-2 budget is set from the measured total.
- **Path score:**
  - **Elite–fire combos:** credit an elite only when the deck is ready and a usable fire follows it before the next elite or the boss.
  - **Fire value** is the sum of its usable actions: resting unless Coffee Dripper, smithing unless Fusion Hammer. A fire with neither (both relics) is worth little.
  - **Normal fights** rank above events. The gap shrinks to none when every potion slot is full.
  - **Act 1 hard pool:** penalise hallway fights past the easy-pool count that fall before the first fire on the path. The easy-pool count is read from the Gym's encounter rules, not assumed.
  - **HP feasibility:** projected HP along the path (probe losses, fixed hallway costs, rests) must stay above a floor. Paths that fail are dropped unless none pass.
  - Treasure and shops keep today's heuristic values.
- **Keys:**
  - **Ruby and Sapphire:** take them in Act 3 by default. If either key is missing, the Act 3 path must include a fire and a chest. Earlier key-taking is left for stage 2 to learn ("not always").
  - **Emerald:** a burning elite counts as an elite combo when the burning probe passes. If no emerald is held by Act 3, it is preferred there whenever its probe passes.
  - The rest-site head is imitated from Baalorlord, and his Recall timing (1,766 cases) is checked against the Act 3 default. If they disagree, the stage-1 player follows the rule, and the disagreement is reported.
- Stage 2 clones these rules into the learned path head, lets learning override them, and then retires them: the stage-2 player paths with the learned head alone. The readiness probe's outputs may stay as inputs to the path model if they help, but the model makes the choice.

### Stage 2: improvement from our own runs

- Start from the stage-1 weights and learn with an on-policy policy-gradient method over non-combat decisions only, with the combat player frozen. The reward is the Gym's floor/key/terminal reward. Keep a KL penalty toward the stage-1 policy, and use the value head as the baseline. The exact algorithm and its settings are left to the builder.
- **Path and shop heads:**
  - First cloned from `path-rules-v1` and the shop fallback, by imitating the rules' own choices on our runs, so learning starts from them rather than from random.
  - Then trained like the rest, with the map and shop offers as inputs.
- **Budget:** a round is sized in runs, with a pre-registered cap per round. The number is fixed in the stage-2 plan, after stage 1 has measured the real cost per run. At 20–40 CPU-seconds per deep run, 100k runs cost about 550–1,100 core-hours.
- **Acceptance:**
  - Each round is accepted only if it does not lose to the previous one on the selection panel (the same paired sign test).
  - **Stage 2 exit:** no decision on the panel is played by a rule. Every path, key, Neow and shop choice comes from a learned head, and fallbacks are reported as zero, or explained individually.
  - The final panel is played once, at the end of the stage.

### Stage 3: run-sourced combat states

- Record the stage-2 runs. Turn the fight-start decisions into combat recipes through the Gym's record and replay. The recipes come from train-seed runs only; selection and final panel runs never feed training.
- Label them with `current-v2` and retrain the combat student, reusing the distillation pipeline: `distill_label_entry`, `distill_train_entry`, gates. The new student must not lose to S1 on the existing combat panels.
- Re-measure the run panel, then alternate run learning and combat retraining while both improve.

### Stage 4: other characters

For each of Silent, Defect and Watcher, in that order (my call: the game's unlock order):
1. distil a combat student on its own train-split fights;
2. build the imitation policy from its logs;
3. repeat stages 1–3.

Most of the code is shared; each character mainly needs its own data and runs.

### Panels and measurement

- **Panels:** per character, one selection run panel of 256 seeds and one final run panel of 512 seeds.
  - Seeds are `environment_seed_for("selection", replica=0, ordinal=…)`:
    - selection: ordinals `2**34 + i` for `i < 256`, so today's 64-run panel is its prefix and the R1 and S1 numbers stay comparable;
    - final: `2**34 + 2**20 + i` for `i < 512`;
    - new smoke runs: `2**35 + i`. Old smoke runs used `2**34 + 64 + i`, which overlaps the new selection panel, so that rule is retired. Smoke runs are never results.
  - A test asserts that the panels are disjoint from each other, from smoke ordinals, and from the shard and combat-panel ordinals.
- **Metrics:**
  - floors reached;
  - act-boss clears;
  - keys;
  - Heart reached;
  - Heart wins, with an exact binomial 95% CI;
  - HP entering bosses;
  - fallbacks, caps and faults (faults abort the chunk, as today).
- **References:** Baalorlord's own A20 Heart rate (52–74% by character) and the public state of the art for bots (about 20%). These are context only, not comparable to the simulator (RNG-001).
- **Done for a character:** the final panel has been played after stage 3 has stopped improving across two rounds. The stated target is a Heart win rate whose 95% CI lies above 20% (my call; the user may set another).

## Decided

- **The user:**
  - the goal: A20 Heart wins, four characters, Ironclad first;
  - approach 1;
  - path rules seeded from the user's heuristics (the `path-rules-v1` section);
  - run-sourced combat states folded into this project;
  - no transformer PPO arm.
- **My calls, open to correction:**
  - per-character networks;
  - imitation only on the strong decision types;
  - path and shop learned only in stage 2;
  - keys on from stage 1;
  - 256/512 panels;
  - gate R2 as a sign test;
  - the 20% target;
  - the character order Silent, Defect, Watcher;
  - the stage-0 95% acceptance bar;
  - equal-weight labels with no outcome input;
  - the panel ordinals, with today's panel as a prefix;
  - the R2 report-only arms;
  - a Heart smoke test before stage 1's policy;
  - in `path-rules-v1`: whole-path scoring on the visible map, elite readiness measured by simulated elite fights with the combat player, keys by default in Act 3.

## Left to the builder

- Network sizes and encoders.
- The policy-gradient algorithm and its settings.
- The event mapping table's format.
- Whether to use the weak labels.
- File layout.
- Run chunking.
- The per-round run budget, within the stated cap rule.
