# Run decisions stage 2 results (2026-12-01)

Round 8 reached a mean of 19.09 floors on `final-512`, against 14.58 for the
adopted stage-1 player. It cleared the Act 1 boss in 191 of 512 runs, against
68 of 512. Both players finished with zero Heart wins. Round 8 recorded no
rule-played decisions and no fallbacks, but it FAILED in substance the
spec's requirement that every key choice comes from a learned head: its
emerald head was never trained, and it held the emerald key in 0 of 512
final runs. The final review found this defect. A targeted repair (Ruling U)
trained only the emerald embeddings. The repaired policy took the emerald key
at 8 of 8 emerald decisions on `selection-256`, passed its round gate and is
the stage-3 starting policy.

## Setup and provenance

These are Ironclad A20 results in Spire Gym v1.2.8, epoch `gym-1.2.4`, with the
frozen S1 combat student. The gate records identify a clean Gym build at
`6062571f6023f14ba64276776e4a65f5967a0189`. The runtime profile is
`configs/neural/gym-1.2.8/runtime.json`. Stage 2 uses `run-policy-arch-v4`
with public observations and eligible legal actions. The elite probe is off
in stage 2 and on in the adopted stage-1 full, keys-on arm.

The [stage-1 results](neural-run-decisions-stage1.md) pin the adopted baseline
at `artifacts/development/neural-combat/run-decisions/seedcheck/v2-s20261201/train`,
with summary SHA-256 `3dd4092381b464baba43f8e08c29333419d91d57233999ff8252bf99a4c8bede`.
The [stage-2 plan](superpowers/plans/2026-11-30-run-decisions-stage2.md) pins the
training, selection and final protocols. The clone and sampled rollouts use
the train split. Selection and final play use argmax and contribute no
training rows.

## Rule census and round 0

The starting census covers the adopted R3 arm on 256 runs.

| Stage-1 rule or boundary | Count | Stage-2 routing |
|---|---:|---|
| `map:path-rules-v1` | 3,875 (1,628 with multiple options) | `map` |
| `heuristic:shop:{buy,purge,leave}` | 520 | `shop`, with purge targets in `deck_select` |
| `heuristic:neow` | 256 | `neow` |
| `heuristic:event:{first,least-loss}` | 744 | `event` across stages and handlers |
| `heuristic:selection:{remove,upgrade}` | 457 | `deck_select` |
| `heuristic:rewards:potion` | 783 | `potion_reward` |
| `key:emerald-reward` | 2 | Intended `emerald_reward`; routed as Mechanical gold or relic (defect, below) |
| Gold, card-reward opening, relic, chest and proceed | 6,901 | Mechanical |

Clone collection kept 3,840 of the planned 4,096 runs (15 complete chunks) at
learner revision `744e960`. The 54,782 clone rows comprise 23,391 map, 12,367
potion reward, 6,632 deck selection, 5,231 shop, 3,840 Neow, 3,312 event, 6
campfire, 3 sapphire and 0 emerald reward rows. Under Ruling O, map, potion,
deck selection and Neow counts were within ±5% of the census scaled to 15
chunks. Shop and event rows were down 33% and 70%, respectively, because
leave-only shops and single-choice event continuations route to
`Mechanical(single)`.

The 0 emerald reward rows were a defect, found by the final review. Ruling O
had explained them as a lone emerald claim routing to `single`. That
explanation was wrong. Stage 1 claims the emerald while gold or a relic is
still on the reward screen, and the stage-2 router classified that boundary
as a mechanical gold or relic claim. The clone row was dropped silently.
Round 0 therefore had 0 `emerald_reward` rows, and its vocabulary lacked the
`emerald_reward` type and the `emerald` name. The untrained embeddings lost to
a trained `skip` (P(key) ≤ 0.002), and PPO never sampled the key. The reward
could not have valued the key anyway, since no run reached Act 4. PR #147
fixed the capture: it emits the emerald clone row, adds a `clone_divergent`
counter, makes round 0 refuse zero-row clone types and counts virtual emerald
decisions. The round-8 policy was repaired separately under Ruling U
([Emerald repair](#emerald-repair-ruling-u)).

Round 0 transferred the stage-1 weights, cloned the rule choices and retained
an expert-v2 imitation anchor. The initial trainer failed while parsing
stage-1 map options in value rows. PR #143 fixed value-row loading and round 0
trained at `7715f74`. Training used 49,337 clone rows with 5,445 held out,
23,113 expert training rows with 3,128 for selection, and 134,314 return
training rows. Four clone runs were censored. Epoch 1 of 5 was selected, with
clone holdout NLL 0.558 and top-1 agreement 0.871. Expert-v2 selection NLL
was 0.961 at epoch 1 and rose to 2.40 at epoch 5. Expert-v2 top-1 agreement
at the selected epoch was 0.646.

Round-0 policy directory `artifacts/development/neural-combat/run-decisions/s2-round0/train`
has summary SHA-256 `dbb87369bcf2c99e94a548f36989454330a5102c107cac69039bf3cf999c269e`.

### Boss feature sources

Task 1 counted boss labels by source on expert-v2 rows. Offline derivation
is restricted to verified runs. Live play reads the boss from the public map.

| Character | Logged | Derived | Unknown |
|---|---:|---:|---:|
| Ironclad | 33,283 | 530 | 508 |
| Silent | 29,797 | 616 | 463 |
| Defect | 30,906 | 927 | 548 |
| Watcher | 20,052 | 309 | 137 |

## Gate R4

R4 used `selection-256`. The adopted stage-1 R3 arm ran at clean learner
revision `b28fad5`. The round-0 arm first ran at clean revision `7715f74`
and stopped with exit 6 after a campfire smith choice repeatedly reopened
the campfire through `smith_target` cancel. Ruling Q and PR #145 removed
reopen-parent actions from committed choices. The round-0 replay
(`round0-r2`) ran at clean revision `da20c55` with the same weights and
research seed.

| Round-0 arm | Higher / lower / ties | Sign-test p | Mean floor difference [95% CI] | Censored, round 0 / stage 1 | Verdict |
|---|---|---:|---|---|---|
| First arm | 79 / 100 / 77 | 0.135 | −0.54 [−1.37, +0.29] | 34 / 0 (33 run cap, 1 fight cap) | STOP |
| Replay | 86 / 80 / 90 | 0.698 | +0.133 [−0.66, +0.93] | 1 / 0 (fight cap) | PASS |

Non-combat decisions fell from 342,317 in the looping arm to 17,509 in the
replay. The replay recorded zero rule-played decisions and zero fallbacks.
It recorded 176 boss entries with mean entering HP share 0.557, against 172
and 0.410 for stage 1. This comparison changes the run policy and the probe
setting together.

Gate files are `artifacts/development/neural-combat/run-decisions/r4-gate/r4-gate.json`
and `artifacts/development/neural-combat/run-decisions/r4-gate-r2/r4-gate.json`.

## Policy-gradient rounds and selection

Each candidate used PPO-clip on sampled runs from the last accepted policy,
with Monte Carlo returns, a learned value baseline and a KL penalty toward
round 0. End-of-update KL to round 0 grew from 0.0065 in round 1 to 0.113 by
round 8.

Round acceptance required passing against both the last accepted policy and
round 0. Pairs rank by floors reached and then Heart victory. The paired
sign test uses α = 0.05, and the reported floor intervals use a paired
bootstrap. A significant loss fails the pair. A candidate with at least 3 more censored runs than its comparator
stops the pair. `selection-256` served 11 gate evaluations: R4 twice (the
first arm and the replay), 8 round gates and the emerald repair gate. That is
20 pair tests: 2 for R4, 16 for the rounds and 2 for the repair. Round 1's
two comparisons coincide. Reuse makes the selection results dependent and subject to
selection bias. The final panel was reserved for round 8, the last accepted
round; the emerald repair did not replay it.

| Policy | Selection mean floors | Act 1 boss clears | Act 2 boss clears | Censored | p vs previous | p vs round 0 |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1 (R3 arm) | 15.297 | 40 | 1 | 0 | — | — |
| 0 (round0-r2) | 15.430 | 49 | 2 | 1 | — | — |
| 1 | 16.066 | 63 | 0 | 1 | 0.0054 | 0.0054 |
| 2 | 16.262 | 65 | 1 | 1 | 0.5250 | 0.0005 |
| 3 | 17.352 | 76 | 0 | 0 | 0.0054 | 4.29 × 10⁻⁸ |
| 4 | 17.945 | 80 | 1 | 0 | 0.0095 | 3.29 × 10⁻⁹ |
| 5 | 18.320 | 86 | 1 | 1 | 0.0530 | 2.00 × 10⁻¹¹ |
| 6 | 19.133 | 97 | 2 | 0 | 0.0025 | 6.51 × 10⁻¹⁴ |
| 7 | 19.230 | 95 | 3 | 0 | 1.0000 | 1.15 × 10⁻¹¹ |
| 8 | 19.508 | 98 | 2 | 0 | 0.1766 | 3.86 × 10⁻¹⁴ |

Under Ruling S, a rejected candidate would be discarded and the next round
would start from the last accepted policy. Two consecutive rejections would
stop the sequence before final evaluation. All eight rounds were accepted. Rounds 2, 5, 7 and 8 tied or had
non-significant differences against the previous round and were accepted
as non-inferior under the gate rule. The round gate files are under
`artifacts/development/neural-combat/run-decisions/s2-round{1..8}-gate/gate.json`.

### Sampled training rollouts and CPU

Each row covers 16,384 runs from complete chunks and describes the rollouts
used to train that round. The round-0 cost check measured 2.565 CPU-s per run
and set the pinned 16,384-run budget. The experiment was CPU-only.
CPU-s per run is an upper bound computed as 8 CPUs × summed chunk wall time
÷ runs, including container start-up.

| Round | Mean floors | Act 1 boss clears | Act 2 boss clears | Act 3 clears | Censored | CPU-s per run |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 14.491 | 2,803 | 32 | 0 | 12 | ≤3.30 |
| 2 | 15.285 | 3,340 | 35 | 0 | 7 | ≤3.44 |
| 3 | 15.690 | 3,633 | 42 | 2 | 11 | ≤3.52 |
| 4 | 16.309 | 4,170 | 52 | 1 | 9 | ≤3.63 |
| 5 | 16.693 | 4,494 | 63 | 0 | 8 | ≤3.65 |
| 6 | 17.217 | 4,925 | 73 | 0 | 7 | ≤3.78 |
| 7 | 17.360 | 4,958 | 68 | 0 | 4 | ≤3.74 |
| 8 | 17.647 | 5,122 | 74 | 0 | 8 | ≤3.75 |

On selection, the round-0 replay cost ≤6.90 CPU-s per run and the adopted
stage-1 arm cost ≤38.7 with the probe on. Final-panel costs are below.

Censored PPO trajectories were dropped because their returns are truncated.
This biases training against the longest runs. The 2% cap bounds the
share of dropped runs. Training refuses a round above the cap.

Three training chunks faulted with
`issued_combat_cards attempted 1000 (limit 999)`. Clone chunk 11 was
excluded under Ruling N. Round 6 chunk 58 and round 7 chunk 10 were each
replaced by a fresh chunk 64 under Ruling T. Replacing faulted chunks with
fresh seeds slightly biases training against runs that reach the Gym
card-issue cap in long, scaling combats. There were 3 faults in about
136,000 training runs (about 1 in 45,000), none in the selection or final
panels. The faulted chunks were excluded from training and scoring. The
round 6 and 7 rows above use the corrected complete-chunk aggregates. With the
user's approval, the `issued_combat_cards` cap was filed against Spire Gym
as bead spire-k79.

### Resting by boss

Campfire choices on `selection-256` compare round 0 (`round0-r2`) with
round 8. HP is the mean fraction of max HP at the campfire. No run reached
a floor-49 campfire.

| Floor | Boss | Round 0 n | Round 0 HP | Round 0 options, count (share) | Round 8 n | Round 8 HP | Round 8 options, count (share) |
|---:|---|---:|---:|---|---:|---:|---|
| 15 | Guardian | 53 | 0.50 | smith 38 (72%), rest 14 (26%), dig 1 (2%) | 65 | 0.68 | smith 52 (80%), rest 11 (17%), ruby 2 (3%) |
| 15 | Hexaghost | 71 | 0.48 | smith 60 (85%), rest 10 (14%), lift 1 (1%) | 91 | 0.61 | smith 72 (79%), rest 15 (16%), ruby 3 (3%), lift 1 (1%) |
| 15 | Slime Boss | 46 | 0.47 | smith 38 (83%), rest 8 (17%) | 65 | 0.66 | smith 42 (65%), ruby 12 (18%), rest 11 (17%) |
| 32 | Bronze Automaton | 6 | 0.59 | smith 4 (67%), rest 2 (33%) | 29 | 0.47 | rest 21 (72%), ruby 3 (10%), smith 3 (10%), lift 1 (3%), toke 1 (3%) |

## Final panel and stage-2 exit

Both arms played `final-512` once at clean learner revision `da20c55`.
S2-FINAL was report-only and returned **PASS**. Round 8 ranked higher in
294 pairs, lower in 75 and tied in 143 (p = 9.3 × 10⁻³²). The paired mean
floor difference was +4.51 with 95% CI [+3.84, +5.21].

| Arm | Mean floors | Act 1 boss clears | Act 2 boss clears | Act 3 clears | Heart wins | Censored | Act 1 boss-entry HP (entries) | CPU-s per run |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Round 8 | 19.09 | 191/512 | 2 | 0 | 0/512 | 0 | 0.716 (435) | ≤6.8 |
| Adopted stage 1 | 14.58 | 68/512 | 0 | 0 | 0/512 | 1 (fight cap) | 0.460 (306) | ≤42.1 (probe on) |

Neither arm reached Act 4. The Heart-win Clopper–Pearson binomial 95%
interval is [0, 0.72%] for each arm (upper bound 0.00718).

**Exit check.** Final-panel `rule_played == 0` and fallbacks were 0 for
both arms. Round 8 recorded 22,106 mechanical actions.

| Mechanical name | Count | Reason |
|---|---:|---|
| `single` | 7,338 | Exactly one eligible non-potion, non-reopen action |
| `proceed` | 4,841 | Leave a rewards screen with nothing claimable remaining |
| `gold` | 4,594 | Claim gold |
| `open_card_reward` | 3,887 | Open the reward so the policy can choose a card or skip |
| `open_chest` | 872 | Open a chest |
| `relic` | 325 | Claim a relic when no key competes |
| `card_before_relic` | 249 | Enforce the rewards-screen claim order |
| `act4_continue` | 0 | Continue to Act 4 when legal. No run reached Act 4 |
| `confirm_boss_relic_skip` | 0 | Confirm the committed boss-relic skip. No skip boundary arose |

Round 8 recorded 19,128 policy decisions across `card_reward` (4,318),
`map` (3,905), `event` (2,086), `campfire` (1,941), `potion_reward`
(1,910), `smith_target` (1,358), `deck_select` (1,137), `shop` (1,126),
`sapphire` (617), `neow` (512), `boss_relic` (193) and `emerald_reward` (25).
All 25 `emerald_reward` decisions chose `skip`, and round 8 held the emerald
key in 0 runs. Round 8 therefore FAILED in substance the spec's requirement
that every key choice comes from a learned head: the emerald head was never
trained (see [Rule census and round 0](#rule-census-and-round-0)).

### Keys

The table counts runs holding each key at the end of the run.

| Arm | Runs | Ruby | Sapphire | Emerald |
|---|---:|---:|---:|---:|
| final, round 8 | 512 | 92 | 218 | 0 |
| final, stage 1 | 512 | 0 | 16 | 17 |
| selection, stage 1 (R3 arm) | 256 | 0 | 4 | 2 |
| selection, round 0 (round0-r2) | 256 | 0 | 12 | 0 |
| selection, round 1 | 256 | 0 | 21 | 0 |
| selection, round 2 | 256 | 2 | 33 | 0 |
| selection, round 3 | 256 | 8 | 49 | 0 |
| selection, round 4 | 256 | 10 | 59 | 0 |
| selection, round 5 | 256 | 13 | 76 | 0 |
| selection, round 6 | 256 | 24 | 87 | 0 |
| selection, round 7 | 256 | 41 | 93 | 0 |
| selection, round 8 | 256 | 49 | 99 | 0 |
| selection, round 8 + emerald repair | 256 | 48 | 99 | 8 |
| rollouts, round 1 | 16384 | 130 | 1537 | 0 |
| rollouts, round 2 | 16384 | 669 | 2170 | 0 |
| rollouts, round 3 | 16384 | 1163 | 2814 | 0 |
| rollouts, round 4 | 16384 | 1705 | 3559 | 0 |
| rollouts, round 5 | 16384 | 1830 | 4400 | 0 |
| rollouts, round 6 | 16384 | 2379 | 4994 | 0 |
| rollouts, round 7 | 16384 | 3139 | 5510 | 0 |
| rollouts, round 8 | 16384 | 3876 | 6143 | 0 |

On `final-512`, round 8 raised ruby keys from 0 to 92 and sapphire keys from
16 to 218 over stage 1, but held the emerald key in 0 runs, against 17 for
stage 1. No round-1 to round-8 arm took the emerald key on selection or in
its training rollouts.

## Emerald repair (Ruling U)

The user chose a targeted repair of round 8.

**Method.** The repair adds the `emerald_reward` type row and the `emerald`
name row to round 8's vocabulary as copies of the UNKNOWN_ID rows, so the
start is function-identical to round 8. It trains only those rows and keeps
every other parameter frozen. Every non-emerald score is therefore
bit-identical to round 8, which the tests prove.

**Data and training.** The rows are the emerald boundaries from the stage-2
train rollouts, rounds 1–8 (512 chunks), labelled with the stage-1 rule
`key:emerald-reward`, which always takes the emerald. A 10% run-level holdout
gives 5,442 train and 605 holdout rows, with dataset sha `822f52ac…`.
Training ran 1 epoch on CPU in 4.6 CPU-s. Holdout mean P(key) rose from
3.4e-5 to 0.99995, above the 0.95 acceptance bar.

**Selection.** The repaired policy played `selection-256` at clean learner
revision `da20c55`, like the round-8 and round-0 arms it is compared with
(Ruling V).

| Repaired arm | Mean floors | Act 1 boss clears | Act 2 boss clears | Censored | Rule-played | Fallbacks | Emerald key taken |
|---|---:|---:|---:|---:|---:|---:|---:|
| round8e-da20 | 19.406 | 97 | 2 | 0 | 0 | 0 | 8/8 |

In all 256 runs, the decision sequence was identical to round 8's up to the
run's first emerald decision.

**Gate.** The `stage2-round` gate ACCEPTED the repair. Against round 8, the
repaired policy ranked higher in 0 pairs, lower in 2 and tied in 254
(p = 0.5), with mean floor difference −0.10 [−0.27, 0.00]. Against round 0
(`round0-r2`), it ranked higher in 135 pairs, lower in 38 and tied in 83
(p = 6.05 × 10⁻¹⁴), with mean floor difference +3.98 [+3.11, +4.85]. The 2 lower runs diverge only after the
emerald key changes the state. The gate file is
`artifacts/development/neural-combat/run-decisions/s2-round8e-gate/gate.json`.

The repaired arm first played at `30b0d79` (`round8e`). The gate refused
that arm with exit 2 because its learner revision differed from the other
arms. It was decision-identical to the `da20c55` replay and is kept as
evidence.

**Final panel not replayed.** `final-512` stays played once, for round 8.
The repaired policy is decision-identical to round 8 until an emerald
boundary, and round 8 faced such a boundary in at most 25 of 512 final runs.
The repaired policy's final-panel figures are therefore inferred, not
measured, for at most those 25 runs.

## Stage-3 starting policy

- The emerald-repaired policy in the gated root at `artifacts/development/neural-combat/run-decisions/s2-round8-emerald/train`
- `summary.json` SHA-256 `a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc`
- Parent: round 8 at `artifacts/development/neural-combat/run-decisions/s2-round8/train`,
  `summary.json` SHA-256 `edd65bf59c0a48776df197fee4bb5bfa776bfd651c0edc7e9fc0263e7064a2de`

The final gate file is
`artifacts/development/neural-combat/run-decisions/s2-final-gate/s2-final.json`.
In panel summaries, `provenance.stage2.round` records the panel's `--round`
argument, the stage2-train seed-ordinal component that defaults to 0 on
selection and final panels, while `policy_summary_sha256` identifies the
policy played in each arm.

## Caveats

- These are simulator-only results. RNG-001 and TIME-001 qualify the
  simulator's random sequences, timing and turn-clock behaviour. Project
  seeds reproduce cases within the simulator only. Transfer to the original game was
  outside the evaluation. [Intentional deviations](reference/spire-gym/docs/intentional-deviations.md).
- Results cover one character, one difficulty and a fixed combat student.
  The final boss-entry HP shares describe the runs that reached the boss
  in each arm. The arms reached it at different rates, so the shares
  cannot isolate an effect of any particular path or campfire choice.
