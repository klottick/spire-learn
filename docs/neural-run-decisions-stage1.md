# Run decisions, stage 1 results

Everything here is a simulator-only result for one character (Ironclad, ascension 20) on a 256-run selection
panel. Only aggregates are published: no run identifiers, seeds of individual runs, or per-run data from the
logged player's runs. The design is `docs/superpowers/specs/2026-11-29-run-decisions-design.md`; this document
reports what stages 0 and 1 measured.

## Summary

- Gate R2 passed. The stage-1 player (learned card, campfire, smith, event, Sapphire and boss-relic heads, path rules, an
  elite probe and key rules) ranks higher than the heuristic player on 145 of 256 paired runs and lower on 70
  (41 ties), a sign-test p of 3.5e-07, with a mean difference of +2.57 floors (95% interval 1.66 to 3.46).
- The gain is depth, not boss wins. Stage 1 enters the Act 1 boss in 165 runs against the heuristic's 101, but
  enters at about 0.45 of its HP against 0.68, and clears it in 38 runs against 37. The two arms are tied on
  clears.
- No run in any arm reached Act 4 or the Heart; no run cleared Act 3. One stage-1 run per full arm reached Act 3.
- A model defect found by the smoke test (an HP-blind campfire choice) was fixed before R2 (PR #119). The fixed
  policy still rests too little at low HP, and its event agreement regressed. Neither was tuned, by pre-registration.

## Provenance

| Item | Value |
|---|---|
| Gym | v1.2.6, revision `c5b79b9e60c41283760b7418ed26cc6b8edb2dd1`, release build, clean, in rules epoch `gym-1.2.4` |
| Learner | gated root commit `62e7d4679a9b08afe49a554cb27e31af425ae2f8`, the R2 run manifests record a clean head at this commit; no learner change during the series. The policy summary's own revision is null because git is not available in the container (the trainer now records the runner manifest's revision instead) |
| Combat player | S1 student (`s1-pilot` run 1), checkpoint SHA256 `dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6` (compact view) |
| Policy (arch-2) | checkpoint `4b6b47a3ba199e7b4aff05da8a6b555d3e381d139ac48a5e1645ec4bbd87f2ef`; vocab `db5dbf9ee64e564c8cc16bd01f64ecefba330069a0c6daf8179219ee8eec4cb9`; config `e98682ba547c5f20a9652e12bd94232084f332247eee315533ddbd45fead9ebb`; dataset `35d012f112eb2e64554cb78531ca42a32716c60d3ad4167be76917748bd87a2d` |
| Policy (arch-1, retired) | checkpoint `2cb640b03e4bb9713ed2e149e6fd1f86de99d6566848b6d2a64c7cabd87af0dc`, same vocab, config and dataset |
| Path rules | `path-rules-v1`, SHA256 `f6a3ca3650cd0aa59ea271c070d87986741f712337d76b2e3c4f39637015f18a` |
| Elite probe | 2 fights per elite, probe research seed 2026113010, played by the run's own combat player |
| Research seed | 2026112901 (R2 gate and run harness) |
| Panel | `selection-256`, identity SHA256 `9b3679cf594a860240c54d0a211135c5c90399f3f629e376a03dccc527c308dc`; Ironclad, A20, standard profile, experienced creation, full Neow, fight cap 1024, turn cap 500 |
| Selection | selection partition only. The final panel was not played and the policy's final-split rows were never read |
| Compute | CPU only, 8-way parallel, no GPU seconds |

R2 has four arms on the same 256 runs: the heuristic noncombat player (`noncombat-heuristic-v1`), the full
stage-1 player with keys on (the gated arm, "stage 1"), and two report-only arms: the full player with key
clicks off but key pathing still on (see "Keys off did not reach the path rules" below), and a card-only player (learned card-reward head only; smith, campfire and event decisions are delegated to the heuristic; no
path rules or probe; keys off). Rank key is floors reached, then Heart victory. The gate is a paired sign test (alpha 0.05) with a
10,000-resample bootstrap of the mean floor difference (seed 20261129). Censored runs stop the gate if the
stage-1 arm has 3 or more than the heuristic; the margin was not approached.

## Stage 0: expert coverage

Dataset `expert-v1` was built from 2,400 reconstructed A20 runs of the logged player across the four characters (none
skipped, none malformed, no undefined cells), code `b01ae29`, clean. Each row is one non-combat decision with the
public state rebuilt from the logs and the options the Gym would have offered.

Two shares are reported per character and decision type, and they mean different things:

- **Matching share**: rows whose names, options and event choices map onto Gym vocabulary. This is the stage-0
  acceptance quantity, with a 0.95 bar per (character, strong type).
- **Rebuild share**: rows whose full deck and state could be rebuilt exactly from the log. Losses here are
  reported with a bias check and do not gate. (The user ruled on 2026-11-30 to stop dropping rows for fields the
  data does not contain and to use relic counters; reading that as "matching gates, rebuild reports" is the
  controller's reading, pending user confirmation. If the 95% bar applied to rebuild share instead, no character
  would pass: Watcher is 0.77 to 0.83 and the others 0.86 to 0.92.)

Matching share is 1.000 for card reward, campfire, smith target, boss relic and Sapphire in every character.
Event is lower, from events the Gym maps differently: 0.972 Defect, 0.967 Silent, 0.966 Ironclad, 0.965 Watcher
(96.6% of event rows overall; 97.2% is Defect's share alone), all above the bar. The unmapped event rows in the Defect data are Match and Keep and Scrap Ooze.
Neow, shop buy and shop purge are recorded but not imitated in stage 1.

Rebuild share by character (range over strong types):

| Character | Rebuild share |
|---|---|
| Silent | 0.873 to 0.915 |
| Defect | 0.866 to 0.905 |
| Ironclad | 0.856 to 0.895 |
| Watcher | 0.765 to 0.834 |

The event type is lowest in each character. The losses are mostly decks that the log cannot reconstruct
(`deck_unrecoverable`) and relics that change the deck without a recorded trace.

**Kept versus dropped bias.** Rows lost to rebuild failures skew to winning runs. For Ironclad the share of
decisions from winning runs is 0.71 to 0.75 among kept rows and 0.85 to 0.88 among dropped rows, and mean floor
reached is about 52 versus about 56. Defect shows the same direction (kept 0.61 to 0.65, dropped 0.71 to 0.78),
Watcher the same at higher levels (0.80 to 0.83 versus 0.88 to 0.89), and Silent is close to even (0.64 to 0.69
versus 0.69 to 0.74). The training data therefore under-represents play from runs that went deepest. Stage 1 does
not reweight for this (pre-registered config), so any shortfall in late-run play is partly this bias.

Relic counters and bottled cards that the logs cannot recover no longer drop rows; they are tagged
(`relic_counter_unknown:<relic>`, `bottle_card_unknown:<relic>`) and the encoder carries an explicit unknown
state. At stage 1 only Neow's Lament's counter is recovered identically on both the log and live paths.

## Policy selection agreement

The policy is a supervised imitation of the logged Ironclad's decisions (23,113 training rows, 3,128 selection
rows; the final split is never read). Config values are the pre-registered v1 values for both architectures.
Selection top-1 agreement and negative log-likelihood (NLL, lower is better) per type:

| Type | Rows | Arch-1 top-1 / NLL | Arch-2 top-1 / NLL |
|---|---:|---|---|
| Campfire | 501 | 0.792 / 0.500 | 0.828 / 0.418 |
| Card reward | 1,699 | 0.635 / 0.923 | 0.617 / 0.970 |
| Event | 327 | 0.786 / 0.519 | 0.627 / 0.726 |
| Sapphire | 140 | 0.771 / 0.438 | 0.764 / 0.544 |
| Boss relic | 107 | 0.654 / 0.809 | 0.617 / 0.918 |
| Smith target | 354 | 0.489 / 1.356 | 0.494 / 1.470 |
| All | 3,128 | 0.666 / 0.836 | 0.645 / 0.892 |

Arch-1 trained 12 epochs (best epoch 8); arch-2 trained 9 (best epoch 5). R2 used arch-2.

### The arch-1 defect and its fix

Arch-1 passed its unit tests and its selection metrics, but the first stage-1 smoke test (8 runs) showed it
choosing smith at 26 of 26 live campfires, including at about 8 of 75 HP before the boss. The training data
was sane: below 20% HP the logged player rested 98 times and smithed 37. A diagnostic on the trained policy
found the HP sweep of rest-minus-smith score flat at about -2.1 from 5% to 90% HP, and campfire selection rows
under 20% HP predicted smith on 11 of 14. The model ignored HP.

The cause was in the state encoder: deck embeddings were sum-pooled and concatenated with the relic, potion and
scalar features before a single LayerNorm, so the summed deck dominated the statistics and squashed every scalar
(HP, act, floor, gold, keys) to near zero. The same effect is consistent with arch-1's Act 1 Sapphire picks in the smoke
test. The fix (PR #119, arch-2) gives the scalars their own projection outside the shared normalization and
pools the deck so its scale does not swamp them. It was written test first: a synthetic dataset whose label
depends only on HP share, with realistic deck sizes, failed on arch-1 (top-1 0.648 against a 0.9 floor) and
passes on arch-2. Hyperparameters were not changed; the fix is a bug fix, not tuning.

The retrain trades agreement across types (table above): campfire rose (0.792 to 0.828), event fell sharply
(0.786 to 0.627), card reward, boss relic and Sapphire fell slightly and smith target is level. HP is used now:
rest-minus-smith is +0.56 at 5% HP, about 0 at 20%, and -0.84, -1.71 and -2.87 at 40%, 60% and 90%. Low-HP
rests are still under-predicted: below 30% HP the policy predicted 8 rests where the log had 19 on 38 selection
rows. A smoke test on arch-2 still saw smith at 25 of 25 campfires, near the model's rest/smith break-even
(pre-boss HP about 21% to 39%). Under the pre-registration, R2 ran with this policy unchanged.

## R2 results

256 paired runs on the selection panel. Depth is floors reached (mean / median); Act 1 boss clears are runs that
won the Act 1 boss fight.

| Arm | Gated | Mean / median floor | Floors vs heuristic (higher / lower / ties) | Mean diff, 95% interval | Sign-test p |
|---|---|---|---|---|---|
| Heuristic | baseline | 12.74 / 12 | | | |
| Stage 1, full, keys on | yes | 15.31 / 16 | 145 / 70 / 41 | +2.57 [1.66, 3.46] | 3.5e-07 |
| Stage 1, full, key clicks off (key pathing on) | report only | 15.29 / 16 | 145 / 70 / 41 | +2.55 [1.64, 3.45] | 3.5e-07 |
| Stage 1, card-only, keys off | report only | 13.36 / 14 | 79 / 60 / 117 | +0.61 [-0.05, 1.30] | 0.127 |

**Verdict: PASS.** The gated arm passes the paired sign test and its bootstrap interval excludes zero. Taking keys
made no measurable difference to depth (15.31 versus 15.29), but this comparison does not isolate key pathing (see
below). The card-only arm shows that the learned
card-reward head on its own does not move depth significantly. The full arms differ from it in path rules, the
elite probe and the other learned heads, and the experiment did not separate their effects.

**Keys off did not reach the path rules.** In R2 the keys-off flag removed the key options from the stage-1
player's choices but was not passed to `path-rules-v1` (final review I1). That arm therefore still scored a ready
burning elite as the Emerald combo (doubled in Act 3) and, in Act 3, still restricted paths to ones with a fire
and a chest for keys it would never take; it entered burning elites exactly as often as the keys-on arm (14
against 14). The arm is "key clicks off, key pathing on", so the keys-on/keys-off comparison measures only the
cost of the key clicks, not of key-seeking paths such as the Emerald elite. The path rules now take the keys flag
(no Emerald combo and no Act 3 key constraint with keys off); the gated keys-on arm is unaffected. A corrected
report-only rerun of the keys-off arm (same panel and seeds) is possible and has not been run.

Terminal outcomes: every stage-1 run and all but two heuristic runs ended in death. The two heuristic exceptions
were censored by the per-fight cap (`fight_cap`). The heuristic had 2 more censored runs than stage 1; the gate
stops only if stage 1 has 3 or more censored runs than the heuristic.

## Act bosses, keys and HP

| Arm | Runs entering Act 1 boss | Act 1 boss clears | Share of entries cleared | Mean HP share entering |
|---|---:|---:|---:|---:|
| Heuristic | 101 | 37 | 36.6% | 0.68 |
| Stage 1, card-only, keys off | 118 | 37 | 31.4% | 0.65 |
| Stage 1, full, key clicks off | 164 | 37 | 22.6% | 0.44 |
| Stage 1, full, keys on | 165 | 38 | 23.0% | 0.45 |

Entering HP share is current over maximum HP at the start of the boss fight, averaged over entries. Over all
boss fights (including the few in Act 2), by boss for the gated arm against the heuristic:

| Boss | Stage 1 fights / wins / entering HP | Heuristic fights / wins / entering HP |
|---|---|---|
| Slime Boss | 50 / 11 / 0.40 | 31 / 14 / 0.67 |
| The Guardian | 46 / 11 / 0.48 | 26 / 7 / 0.67 |
| Hexaghost | 69 / 16 / 0.46 | 44 / 16 / 0.69 |
| Bronze Automaton (Act 2) | 4 / 1 / 0.42 | 3 / 0 / 0.47 |

**Key finding.** Stage 1 reaches the Act 1 boss far more often (165 of 256 runs against 101) and clears it no
more often (38 against 37, 14.8% against 14.5% of runs). It enters bosses at lower HP (0.40 to 0.48 against 0.67
to 0.69) and wins a smaller share of the fights it reaches (22.6% to 23.0% of Act 1 entries against 36.6%). These
are associations, not shown causes: stage 1 brings about 64 more runs to the Act 1 boss, and those entrants include
weaker runs that the heuristic never gets there, so the two entrant groups are not comparable (a selection
effect). The depth gain comes from reaching the boss more often, not from beating it. Act 1 boss entries and
clears are 101/37 (heuristic), 118/37 (card-only), 164/37 (full keys-off) and 165/38 (full keys-on), with mean
entering HP shares 0.676, 0.645, 0.444 and 0.448. Act 2 reached: 37, 37, 37, 38 runs (heuristic, card-only, full keys-off, full
keys-on); Act 2 boss clears 0, 0, 1, 1; Act 3 reached by 1 run in each full arm.

**Keys (keys-on arm).** Ruby 0, Sapphire 9, Emerald 5 of 256 runs held at the end. The five Emerald keys came from key-rule overrides. There were no key disagreements between the scorer and the key rules
and no Ruby keys. The keys-off arms hold none by construction.

### Boss-dependent resting

On 2026-11-30 the user noted that whether to rest before a boss is boss dependent: against Hexaghost one
usually does not, because its Divider attack scales with current HP. The logged player's play agrees. Among his
pre-boss campfires at under 50% HP (from a separate aggregate analysis of the Baalorlord logs, not part of R2) the rest rate is 5% before Hexaghost
(132 cases), 16% before the Slime Boss, 31% before the Guardian, 39% before the Champ and 51% before the
Automaton. The all-smith pre-boss choices seen in the smoke tests are therefore closer to the logged player's
play than they first looked, for Hexaghost especially, and low entering HP is not by itself evidence of a
wrong campfire choice. The policy does not see the next boss. A next-boss feature at the boss-eve fire is a
stage-2 item (below); R2 was pre-registered without it.

## Act 4 and the Heart

Reported separately because they are the project's goal. No stage-1 or heuristic run reached Act 4 or the
Heart: Heart victories 0, Act 3 clears 0 and total victories 0 in all four arms. The deepest run reached floor
37 (Act 3), and nothing is established about Act 4 or Heart play by stage 1. The stage-1 smoke tests allowed
zero Act 4 reaches for the same reason.

## Cost and budget

Run CPU is the sum of the harness's per-chunk CPU seconds. It includes combat, the elite probe and harness
overhead.

| Arm | Run CPU, total | Per run | Of which probe | Probe calls per run |
|---|---:|---:|---:|---:|
| Heuristic | 749 s | 2.9 s | none | none |
| Stage 1, card-only | 729 s | 2.8 s | none | none |
| Stage 1, full, key clicks off | 5,259 s | 20.5 s | 17.8 s | 8.35 |
| Stage 1, full, keys on | 5,278 s | 20.6 s | 17.8 s | 8.36 |

The elite probe is about 87% of a full-arm run and costs about 2.1 CPU seconds per call. Combat itself costs
about 1.8 to 2.0 seconds per run in every arm. These runs are shallow (mean 15 floors, about 194 decisions); a
run that reaches the Act 3 keys and beyond would cost more, and the spec's 20 to 40 CPU seconds per deep run
estimate left the probe out. Stage 2 sizes its per-round budget from this number: at 20.6 CPU seconds per run,
100,000 runs would cost about 570 core-hours on today's runs, before depth increases it. Probe results are
cached within a run per (deck, relics, potions, relic counters, bottled-card links, 5-HP bucket, act, burning
flag), and the probe size is a pre-registered constant. R2 keyed the cache on every published counter; the key
now holds only the counters the probe's catalog entry uses (a held relic with a counter rule and an admitted
value). Under v1.2.7, which publishes 16 more counters, the probe CPU per run has not been re-measured and
should be before stage 2 is sized. Probe fights are always drawn from the selection partition (a fixed part of
the player, now recorded in the stage-1 provenance).

## Fallbacks, caps and faults

Faults 0, fallbacks 0 and refused roots 0 in every arm. The delegated decisions (Neow, shops, rewards other
than cards, later event stages; first event stages go to the policy) are heuristic rules by design, labelled
`delegated:*`, and are not fallbacks. In the keys-off R2 arm, chests where only the relic remained after the key
was removed were scored and counted as `policy:sapphire` (274 decisions); they are now taken by rule
(`keys-off-only-option`) and not counted as policy decisions.
The two censored heuristic runs hit the per-fight cap; no stage-1 run was censored by any cap.

## Live and log state conventions (final review, after R2)

The policy is trained on states rebuilt from the logs (`expert_decisions`), so live play must show the card,
boss-relic and other heads the same state. Three gaps were found after R2 and are fixed or documented here; R2
itself ran before these fixes.

- **Card-reward order (Ruling X).** The log's card-reward state on floor F holds the HP, max HP and gold at the end
  of F, and the relics, keys and potions held entering F (those gained on F are left out). In R2 the stage-1
  player let the heuristic take a floor's relic (and, keys on, the Emerald key) before opening the card reward,
  so on every elite floor the card head saw a relic the training rows exclude. The stage-1 player now takes the
  gold first and opens the card reward before any relic or key on the same screen (`reward:card-before-relic`);
  heuristic mode is unchanged. Residual differences the live order cannot remove: a relic taken after the card
  reward whose pickup changes HP, max HP or gold (Strawberry, Pear, Mango, Old Coin) is in the log's end-of-floor
  values but not yet live; the card pick's own effects (Ceramic Fish's gold, Darkstone Periapt's max HP on a
  curse) and Singing Bowl's +2 max HP are in the log's values too; a relic gained earlier on F, for example in an
  event before its fight, is live but not in the log; a Singing Bowl gained on F is an option in the log but
  not live; and a second card reward on one floor (Prayer Wheel) sees the first pick in its deck live but not in
  the log. A native check (`--full-run-native`, stage-1 parity) asserts the rest and counts these residuals.
- **Neow's card choice (floor 0).** The log uses the starter state for Neow's card choice, while live play has
  Neow's cost (for example lost max HP or gold) already applied. This is an approximation, recorded by the live
  checks and not corrected.
- **Neow's `leave` (Ruling Y).** Neow's card choice offers `leave` instead of `skip`. The log path always emits
  `skip`, so `leave` was an option the policy had never seen; in R2 it was chosen at 43 of 85 Neow card choices
  in each stage-1 arm. The reader now maps it to the `skip` option (the same pass). It lowered every stage-1 arm
  alike, so the R2 verdict stands.
- **Relic counters.** The policy encodes only Neow's Lament's counter. A native check asserts that every other
  live counter leaves the policy features unchanged. Before stage 2 adds any other counter to the encoder, its
  live and log meanings must be checked for parity one by one.

## Caveats

- Simulator results only. No claim about transfer to the original game.
- RNG-001 and TIME-001 qualifications apply: the simulator's randomness and its timing and turn-clock
  behaviour are not claimed to match the original game, and project seeds are not original-game seeds.
- One character, one panel, one seed, one training run of each policy. The sign test pairs runs by panel index,
  and the gate says nothing about how large the effect would be on another panel.
- The stage-1 player imitates one logged player, with the rebuild bias above, and its combat is S1's. Entering-HP
  and boss-clear results reflect S1's combat as well as the non-combat choices, and this experiment does not
  separate the two. (In the 8-run arch-2 smoke test some boss deaths came from 46 to 62 HP; with 8 runs this is an
  anecdote, not evidence about combat strength.)
- Bottled cards are not published live, so the elite probe treats them as unlinked; relic counters are not
  published live for most relics (see below).
- The policy was not tuned after the smoke test. The campfire under-resting and the event regression are
  known and reported, not corrected.

## Follow-ups

- **Act-boss feature (user approved, 2026-11-30).** The user ruled that deriving information from a seed, such
  as the act boss, is not copying game information. After R2, the act boss becomes an input to every decision.
  Bosses of acts not yet reached are derived from the seed only if the derivation reproduces 100% of the
  logged bosses of the acts that were reached; otherwise an explicit "boss unknown" token is used. This also
  covers the boss-dependent resting above.
- **Gym v1.2.7 counters, adopted.** v1.2.7 (a drop-in in epoch `gym-1.2.4`) publishes `visible_counter` for 18
  relics, 16 of them new to the observation (Neow's Lament and Inserter were already published). The drop-in code
  was written on its own branch and its Ruling W determinism check passed on 2026-11-30; the results are recorded in `docs/neural-gym-v1-migration.md`, not here. The user directed adopting it now, with the combat student S1 playing with the new counters directly
  and no mask or measure-first step. The drop-in check is: descriptors, qualification and card metadata
  identical, and teacher rows identical except on roots that own one of the 16 new relics (listed and counted; roots owning only Neow's Lament or
  Inserter, already published, must match exactly); any
  other difference fails. Because those roots get new digests by design, R2 was run on v1.2.6 and its numbers
  are not comparable with a later series on v1.2.7 case by case.
- **Wider counter features.** The policy today uses only Neow's Lament's counter. With 16 more relics published live,
  the counters the logs also recover (Omamori, Girya, Ancient Tea Set, Maw Bank, N'loth's Hungry Face) can be
  added to the encoder once the live and log meanings are checked for parity. Relic and potion counts are not
  yet scalar features and are batched with the next schema change.
- **Stage 2 (from the spec).** Starting from the stage-1 weights, an on-policy policy-gradient method over
  non-combat decisions with the combat player frozen, a KL penalty toward stage 1 and the value head as the
  baseline. Path and shop heads are first cloned from `path-rules-v1` and the shop fallback, then trained with
  the map and shop offers as inputs. Rounds are sized in runs with a pre-registered cap, now informed by the
  20.6 CPU seconds per run above. A round is accepted only if it does not lose to the previous one on the
  selection panel; the stage ends when no panel decision is played by a rule and fallbacks are zero or
  individually explained. The final panel is played once, at the end. The measured gaps (HP entering bosses,
  campfire resting, event agreement, the unweighted winning-run bias) are the first things a stage-2 round has
  to improve.

## Model v2 and gate R3 (2026-11-30)

Model v2 changes the policy's inputs, not its method (the same imitation, the pre-registered v1 config values). Gate R3
asked whether it beats v1. It did not. A user-approved seed check then found no significant difference across three
training seeds per family, consistent with training-seed variance. Same limits as above: simulator only, Ironclad A20, `selection-256`, aggregates only.

### What changed in model v2

- **Act boss input.** The act boss is now an input to every decision. Offline, a row's boss comes from the log if
  recorded, else from the seed derivation for seed-verified runs, else `boss_unknown`. Live, it is read from the
  public map. Gym v1.2.8 (Bead spire-i9n) publishes the map and boss at the Neow screen, so Neow rows carry the
  Act 1 boss; `boss_hidden` remains only at live act transitions and is encoded as `boss_unknown`.
- **Seed derivation.** It reproduces 3,406 of 3,406 logged act bosses in verified runs. Logs from about October 2023
  appear to record a seed other than the one played (derived encounters match only at chance), so a run is verified
  only if the derivation reproduces every logged act 1 to 3 hallway and elite fight (at least 5 compared); bosses
  are then an independent holdout. Verified runs: Ironclad 344 of 675, Silent 364 of 626, Defect 374 of 659, Watcher
  310 of 435; none from 2024 on. Unverified runs get no derived boss.
- **Shared counters.** Live values were checked against the convention table. Omamori had 218 checks, Girya 23,
  and Neow's Lament 18 in one probe run. The validation did not include a log rebuild of the same run.
  Ancient Tea Set, Maw Bank, N'loth's Hungry Face and Lizard Tail are excluded because the log cannot pin their
  value or known-ness at the live state.
- **Pickup-delta correction.** The log's card-reward state now subtracts the known max HP, HP and gold effects of
  relics gained on the same floor, which the live state does not yet show. Live pickup-delta evidence is a single check.
  Use the Ruling AD sweep and the Lament probe as the evidence of record for counters and pickups
  in place of the default native run.
- **Count scalars and architecture.** Relic-count and potion-count scalars, in the new `run-policy-arch-v3` (arch-2
  artifacts are refused as retired).

### Dataset and training

`expert-v2` has the same 2,400 runs, 0 malformed, no undefined cells, and strong-row counts identical to `expert-v1`;
matching and rebuild shares are unchanged. Ironclad rows have 28,413 named bosses and 423 `boss_unknown` (1.5%);
no `boss_hidden`. The kept/dropped bias is as in v1. Selection agreement, v2 (arch-v3) against v1 (arch-2 above),
top-1 / NLL:

| Type | v1 | v2 |
|---|---|---|
| Campfire | 0.828 / 0.418 | 0.814 / 0.433 |
| Card reward | 0.617 / 0.970 | 0.606 / 0.969 |
| Event | 0.627 / 0.726 | 0.627 / 0.723 |
| Sapphire | 0.764 / 0.544 | 0.821 / 0.499 |
| Boss relic | 0.617 / 0.918 | 0.617 / 0.903 |
| Smith target | 0.494 / 1.470 | 0.506 / 1.488 |
| All | 0.645 / 0.892 | 0.640 / 0.893 |

Selection diagnostics: the mean rest-minus-smith score gap is -1.43 below 20% HP (13 rows), then -2.24, -2.79, -3.53
and -3.25 in the 20 to 40, 40 to 60, 60 to 80 and 80%+ bands. At the 159 pre-boss campfires the log rested 16 times
and the policy predicted 6; under 40% HP (29 rows) 9 against 2. By boss the samples are small: Hexaghost under 40% HP
(4 rows) 0 against 0, matching the logged no-rest; Guardian (6 rows) 3 against 0, Automaton (5) 2 against 0, Slime
Boss (7) 1 against 0. The policy still under-rests. Nothing was tuned, by pre-registration.

### Gate R3

R3 pairs two released players at different commits (Ruling 4, as amended when Gym v1.2.8 was adopted): baseline v1
at `3d7d5e3` and candidate v2 at `b28fad5`, both on Gym v1.2.8, `selection-256`, research seed 2026120101, S1
combat student, stage-1 full with keys on. The baseline is a replay on v1.2.8; the earlier v1.2.7 baseline was
retired. Same sign test and bootstrap as R2. **Verdict: FAIL.** v2 ranks higher on 38 runs, lower on 65, tied on 153
(p 0.010); mean floor difference -0.57, 95% interval [-1.13, 0.0]. Censoring 0 in both arms. Per the plan, nothing
was tuned and the user was asked.

Each arm ran 256 runs in 32 chunks at parallel 8 on a 32-CPU host, with 0 GPU-seconds.
Chunk reports give total CPU-s (CPU-s/run) of 5489 (21.44) for baseline v1 on v1.2.8, 5262 (20.55) for
candidate v2 (seed 20261129), 5144 (20.09) for seed check v1 s20261201, 5510 (21.52) for seed check v1 s20261202,
5516 (21.54) for seed check v2 s20261201, and 5436 (21.23) for seed check v2 s20261202.

### Seed check

The user chose a seed check first. The rule was recorded in the local, gitignored plan ledger before any
seed-check run and was committed only with these results. The rule was to retrain v1-style
(`3d7d5e3`, `expert-v1`) and
v2-style (`b28fad5`, `expert-v2`) with two more training seeds each (20261201, 20261202; configs identical except
the seed), play each on `selection-256` at its own commit, then take the per-index mean floor of the three v2 seeds
minus the three v1 seeds. If v2 is lower more often than higher with p < 0.05, keep v1 and R3 stands; otherwise adopt
the v2 seed with the highest mean selection floor as the stage-1 baseline.

| Arm (training seed) | Mean / median floor | Act 1 boss entries / clears | Act 2 boss entries / clears | Mean HP share at Act 1 boss | Rests / campfires | Keys R / S / E | Probe calls per run |
|---|---|---|---|---|---|---|---|
| v1 (20261129) | 15.37 / 16 | 167 / 39 | 3 / 1 | 0.440 | 22 / 765 | 0 / 9 / 6 | 8.38 |
| v1 (20261201) | 14.76 / 16 | 153 / 31 | 3 / 0 | 0.459 | 3 / 729 | 0 / 4 / 3 | 8.27 |
| v1 (20261202) | 15.20 / 16 | 165 / 40 | 3 / 0 | 0.484 | 35 / 752 | 0 / 12 / 5 | 8.45 |
| v2 (20261129) | 14.80 / 16 | 151 / 31 | 5 / 2 | 0.431 | 7 / 730 | 3 / 11 / 7 | 8.30 |
| v2 (20261201) | 15.30 / 16 | 166 / 40 | 6 / 1 | 0.403 | 6 / 757 | 0 / 4 / 2 | 8.42 |
| v2 (20261202) | 14.79 / 16 | 149 / 41 | 3 / 0 | 0.435 | 5 / 725 | 0 / 16 / 7 | 8.32 |

Every arm: faults 0, fallbacks 0, Act 3 clears 0, Act 4 and Heart 0. Keys are held at the end of the run.

Family test: v2 higher on 72 runs, lower on 91, tied on 93 (p 0.158); mean difference -0.15 [-0.46, +0.17]. That is
not significantly worse, so the rule adopts v2 seed 20261201 (highest v2 mean, 15.30) as the stage-1 baseline. As an
informational pair, that seed against the original v1 baseline is 54 / 54 / 148 (p 1). Single-seed means span about
0.5 to 0.6 floors (v1 14.76 to 15.37, v2 14.79 to 15.30), so R3's failure is consistent with training-seed variance
rather than a v2 defect; this is an inference from the spread and the family test, and the seed check does not show
v2 is better.

The adopted seed was chosen on the selection panel, so it is a model-selection result. `final-512` was not
played. No arm reached an Act 3 clear, Act 4 or the Heart.

#### Adopted stage-1 baseline

- Directory `artifacts/development/neural-combat/run-decisions/seedcheck/v2-s20261201/train`
- Training seed 20261201
- Learner revision `b28fad586a949226d2bd51fbc9c8ace6044a0aac`
- `summary.json` SHA-256 `3dd4092381b464baba43f8e08c29333419d91d57233999ff8252bf99a4c8bede`
- `checkpoint-best.pt` SHA-256 `38f5694f0a175ad3cdfc0c1b1f83f5bf1f2bfeb93de49398e2ef990684117f7b`
- `config.toml` SHA-256 `bbf2d7beffd27b1b0829ac0c78660eb378777ff2d19ed885f36c95a2cc214192`
- `vocab.json` SHA-256 `26e81b1d448972724560f6f9a4d40163a7900b30947e39e417e026d93cdc073c`
- Dataset SHA-256 `50a4515bb04b9b9088bb50686725fb0a60e1d02771f5f5e1b62f7c0942fb516f`

`policy-ironclad-v2/train` (seed 20261129) is the arm that failed R3 and was not adopted.
Pin the adopted baseline by its `summary.json` SHA-256 so the identity survives directory changes.

### Qualifications

- Simulator results only, with the RNG-001 and TIME-001 qualifications above; project seeds are not original-game
  seeds. One character, one panel, three training seeds per family.
- The arms differ by commit as well as by model. The v1 arms ran at `3d7d5e3` and the v2 arms at `b28fad5`. No
  reader file changed between them; the non-model differences are diagnostics, gate and test code and the v2
  config (`run_policy.py` and `run_policy_features.py` are the model and loader). v1 was replayed at its own
  commit `3d7d5e3`, and `full_run_entry.py` and the stage-1 player did not change between the two commits.
- Act 1 boss entries and entering-HP shares are descriptive. Rest counts per arm vary from 3 to 35 of about 740 campfires with no matching change in depth.
- Derived bosses exist only for verified runs; the rest are `boss_unknown`. The data stays local; only aggregates appear here.
