# Run decisions stage 3 results (2026-12-02)

Stage 3 retrained the Ironclad combat student on fights taken from our own
runs. It closed after one cycle as a negative result. Cycle 1's student,
S3-C1, FAILED regression screen G5 on the selection panel: over 251 paired
cases it won 223 against S1's 233, with 4 cases won only by S3-C1 and 14 won
only by S1 (exact McNemar p = 0.031). The boss panel (175 against 173,
p = 0.87) and the run-sourced panel RS-256 (126 against 130, p = 0.63) showed
no significant difference. In full runs on `selection-256`, S3-COMBAT gave
+0.54 floors, with 64 runs higher, 50 lower and 142 tied (p = 0.22). It was
computed for context only after the failed screen, and it is not an
improvement. By the user's decision, stage 3 closed after cycle 1. The
stage-3 end policy is therefore the stage-2 end policy, unchanged: the
emerald-repaired round 8 with S1. No stage-3 policy-gradient round was run,
and `final-512` was not played.

## Setup and provenance

These are Ironclad A20 results in Spire Gym v1.2.8, revision
`6062571f6023f14ba64276776e4a65f5967a0189`, a clean build in rules epoch
`gym-1.2.4`. The runtime profile is `configs/neural/gym-1.2.8/runtime.json`.
The [stage-3 plan](superpowers/plans/2026-12-01-run-decisions-stage3.md)
implements the "Stage 3: run-sourced combat states" section of the
[design spec](superpowers/specs/2026-11-29-run-decisions-design.md).

The starting points are pinned by SHA-256 and checked by every loader:

- **Run policy.** The emerald-repaired stage-2 policy
  `artifacts/development/neural-combat/run-decisions/s2-round8-emerald/train`,
  summary `a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc`
  ([stage-2 results](neural-run-decisions-stage2.md)).
- **S1.** `artifacts/development/neural-combat/distill/train/s1-pilot/run-1/train`,
  checkpoint (`checkpoint-best`)
  `dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6`,
  training summary `2140e04d32967c831b066d964835d52186faf300b78100f8864f876ecfe10c1c`
  ([distillation results](neural-distillation-gym-1.2.4.md)).
- **dataset-v1.** Manifest
  `f1af38cba5d096660e99521362384f5986ac77772bd39073a4341e4452afc8d7`, with
  1,460,864 training rows labelled on Gym v1.2.5 (`731fca0e…`).

Every run used a clean learner tree. The learner revisions were:

| Work | Learner revision |
|---|---|
| RS-256 source runs, cycle-1 collection and both run-case manifests | `256b9a4` |
| Labelling | `256b9a4`; chunks 10016 and 10128 at `87f20e5` (Ruling AJ) |
| S3-C1 training | `09e9853` (the training summary records "git unavailable"; the revision is from the controller ledger) |
| All six combat evaluations and both `selection-256` arms | `37659bc` |

Stage 3 ran on 2026-12-01 and 2026-12-02. Every comparison is on v1.2.8.
S1's v1.2.5 panel results were not reused; S1 was re-evaluated on v1.2.8.

## Method

**Recording runs as recipes.** Collection plays stage-2 style train runs with
Gym recording on. Each fight start becomes a Gym reachable recipe: a record
SHA-256 plus a step count. The Gym replays the public prefix and re-samples
hidden state on every reset, so a record is a Gym input only. Records,
record seeds and reset seeds never enter features, shard rows, labels or
reports. A fight start's kind (boss, elite, hallway, event or other) comes
from the public map node at the start of the fight (Ruling X). The Gym
classifies each start as supported, unsupported boundary or incompatible
replay. Only supported starts are used.

**Collection.** Cycle 1 played 8,192 sampled runs (32 chunks of 256) at
stage2-train round 33 with the repaired policy and S1. About 5% of runs,
chosen by a hash of the run's record, go to validation with all their
fights.

**Fight selection.** Every supported start is kept except Act 1 hallway
fights, which are thinned to 25% by a hash of the case ID. The thinning is
the same in every cycle.

**RS-256.** A run-sourced evaluation panel was built once, from one recorded
play of `selection-256` with the repaired policy (argmax) and S1. From each
of the 256 runs it takes one supported boss or elite start, chosen by hash,
or any supported start if the run has none. Its recipes come only from
selection runs, and its manifest role (`rs-eval`) is refused by the
labeller.

**Labelling.** The fights were labelled with the search teacher `current-v2`
and the cycle's label seed. Every 5th fight is a mixed fight, in which S1
plays some moves (a coin per move), and every 50th row written to a shard is
read back as a roundtrip check. These are dataset-v1's settings.

**Dataset and training.** The cycle-1 dataset is dataset-v1 plus the 18
cycle-1 label chunks, so it mixes rows from two Gym builds (v1.2.5 and
v1.2.8). The observation schema, fingerprint and descriptor digest must match
exactly across the two builds. S3-C1 has S1's architecture and distillation
settings (embedding 16, hidden 64, 3 value heads, τ 0.021474…, learning rate
3e-4, batch 512). It was trained from scratch with seed 1. The number of
gradient steps scales with the training rows:
`round(17120 × 2,067,151 / 1,460,864) = 24,225`. That keeps S1's 6.0 passes
over the training rows.

**Gates.** The gates are regression screens, not margin-based
non-inferiority tests.

- **G5** compares the new student with S1 on v1.2.8, with paired exact
  McNemar per panel. It uses the combat selection panel (`338fcbef…`) and
  boss panel (`5f9a0f41…`), which hold 256 reconstructed fight states each
  from one expert player's logged runs, and RS-256. It FAILS if any panel has
  more lower than higher pairs with p < 0.05. Censored and escaped sides are
  dropped with their case.
- **S3-COMBAT** plays the `selection-256` run panel with the cycle-start
  policy under both students. Pairs rank by floors reached, then Heart
  victory, with a sign test at α = 0.05. It FAILS on a significant loss and
  improves if higher > lower with p < 0.05.
- **Continuation.** A cycle continues only if G5 passes and both S3-COMBAT
  and the run step (S3-RUN) improve. A failed G5 stops the plan for the
  user, with no tuning.

## Results

### Probe and budget

The pre-plan probe swapped the combat player under the repaired run policy
on `selection-256` (learner `da20c55`). It used the teacher `current-v2` in
one arm and S1 in the other, with the same seeds.

| Combat player | Mean floors | Act 1 boss clears | Act 2 boss clears |
|---|---:|---:|---:|
| Teacher `current-v2` | 20.906 | 110 | 1 |
| S1 | 19.406 | 97 | 2 |

The teacher ranked higher in 84 pairs, lower in 39 and tied in 133 (sign
p = 6.1 × 10⁻⁵), with mean floor difference +1.50 [+0.66, +2.35]. Fight win
rates, teacher against S1, were 47% against 44% at the Act 1 boss, 88%
against 83% at Act 1 elites, 94% against 88% in Act 2 hallways, 53% against
55% at Act 2 elites, and 1 of 55 against 2 of 31 at the Act 2 boss. The
+1.50 floors is the observed gain from swapping in the teacher on this panel.
It is a reference point, not an upper bound for a learned combat player. The
teacher itself loses about half of Act 1 bosses. On
`final-512`, round 8 died most often at the Act 1 boss (244 deaths, 56% of
those fights) and in Act 2 hallways (99, 13%).

Task 3 measured cost on 256 train runs (Ruling AA).

- **Recording.** Recording left play unchanged (mean 18.50 floors in both
  arms) and raised CPU from 2.121 to 2.243 s per run (+5.7%), including
  0.118 s per run for start classification. Records averaged 19,038 bytes,
  with a maximum of 46,450, against an 8 MiB cap.
- **Start classes.** All 2,269 starts were supported, with none unsupported,
  incompatible or censored.
- **Micro-label (Ruling AF).** One full shard of 256 fights took 3.005 CPU-s
  of fight time per fight, or 3.05 CPU-s including recipe load and reset. It
  gave 18.3 rows per fight.
- **Projection.** About 36.6k fights, 31 core-hours of labelling, about 672k
  rows and about 3.5 GB of disk per cycle, against limits of 250 core-hours
  and 200 GiB. Every stop rule passed and the budget was GO. These measured
  budgets were added to the pinned constants as a dated amendment
  (2026-12-02).

### Collection and selection

All 32 collection chunks were clean, so no replacement chunk was needed. The
8,192 runs reached a mean of 17.82 floors, cleared the Act 1 boss 2,686 times
and the Act 2 boss 43 times. Eight runs were censored, and `rule_played` was
0.

The cycle-1 manifest drew 35,765 fights from 71,774 starts. It excluded
36,001 unselected Act 1 hallway starts and the 8 censored starts. No start
was incompatible, unsupported or over the record cap.

| Kind | Fights | | Act | Fights |
|---|---:|---|---|---:|
| Boss | 7,088 | | 1 | 23,823 |
| Elite | 5,705 | | 2 | 11,761 |
| Event | 510 | | 3 | 181 |
| Hallway | 22,462 | | | |

The split was 33,894 training fights from 7,763 runs and 1,871 validation
fights from 429 runs, in 133 training and 8 validation shards. Records
totalled 153 MB. The budget re-check before labelling projected about 30
core-hours and stayed GO.

RS-256 drew 256 fights from 2,341 starts in 256 clean source runs: 170 boss,
81 elite and 5 hallway fights (from runs with no supported boss or elite
start), 224 in Act 1 and 32 in Act 2.

### Labelling

All 18 label chunks, of up to 8 shards each, were verified, with no labelling
fault. They gave 606,287 training and 33,517 validation rows (17.9 rows per
fight), of which 556,059 were searched rows. Of the 35,765 fights, 28,613 were
teacher fights and 7,152 mixed. The teacher won 22,297 of its fights (77.9%),
died in 6,176 and escaped 140. The mixed fights were won 5,211 times (72.9%).

Fight CPU totalled 42.7 core-hours, against the adopted projection of 31
core-hours. Comparing fight time only (excluding recipe load and reset), that
is 4.29 CPU-s per fight against the probe shard's 3.005. It stayed well
within the 250 core-hour limit.

### Training

The dataset manifest `dcfd71dd…` holds 50 chunks: dataset-v1's 32 entries,
unchanged, and the 18 cycle-1 chunks.

| Gym build | Train rows | Validation rows |
|---|---:|---:|
| v1.2.5 (`731fca0e…`), dataset-v1 | 1,460,864 | 73,202 |
| v1.2.8 (`6062571f…`), cycle 1 | 606,287 | 33,517 |
| Total | 2,067,151 | 106,719 |

The training set is 41% larger than dataset-v1, and 29% of its rows are
run-sourced. S3-C1 trained for 24,225 steps on the GPU in 1.12 hours of wall time
(0.92 hours of GPU steps), with no time spent waiting for the GPU. The trainer
kept the checkpoint at step 24,000, with validation regret 0.0360 and value
loss 0.125. Regret fell from 0.0459 at step 1,000. That validation set
includes the cycle-1 rows, so the regret is not comparable with S1's 0.0397 on
dataset-v1's validation set alone. The chosen checkpoint SHA-256 is
`f687b019…`.

### G5

All six evaluations ran at learner `37659bc`. The v1.2.8 combat-panel
manifests matched the pinned SHAs (Ruling AH). Wins below count the paired
cases left after dropping.

| Panel | S1 wins | S3-C1 wins | S3-C1 higher | S3-C1 lower | Ties | Exact p | Win-rate difference [95% CI] | Dropped cases | Paired n |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Selection | 233 | 223 | 4 | 14 | 233 | 0.031 | −0.040 [−0.072, −0.008] | 5 (5 censored sides, 1 escaped side) | 251 |
| Boss | 173 | 175 | 21 | 19 | 213 | 0.87 | +0.008 [−0.043, +0.055] | 3 (1 censored side, 4 escaped sides) | 253 |
| RS-256 | 130 | 126 | 17 | 21 | 218 | 0.63 | −0.016 [−0.063, +0.031] | 0 | 256 |

**Verdict: FAIL** (exit 5). The selection panel has a significant loss. The
intervals are paired bootstraps of per-case win differences.

Over all 256 cases, unpaired, S1 won 235 selection cases (3 censored) and
S3-C1 224 (2 censored, 1 escape). On the boss panel S1 won 173 (1 censored,
2 escapes) and S3-C1 176 (2 escapes). On v1.2.5, S1 had won 233 and 172.

### S3-COMBAT

S3-COMBAT played `selection-256` with the repaired policy (argmax) under each
student. The S1 arm (`round8e-r`) replays stage 2's `round8e-da20` at the
shared learner revision, and its aggregates match it. The gate PASSED, with
no significant loss, but did not improve: S3-C1 ranked higher in 64 runs,
lower in 50 and tied in 142 (p = 0.22). The mean floor difference was +0.54
[−0.30, +1.36]. Neither arm had censored runs.

The other columns are aggregated from the arm run files for context. They
are not gated or tested.

| Arm | Mean floors | Act 1 boss clears | Act 2 boss clears | Act 1 boss entries (HP share) | Deaths, Act 1 / 2 / 3 | Ruby / sapphire / emerald keys | Rule-played | Fallbacks | CPU-s per run |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| Repaired policy + S3-C1 (`c1-combat`) | 19.945 | 114 | 1 | 220 (0.700) | 142 / 113 / 1 | 52 / 100 / 9 | 0 | 0 | ≤6.45 |
| Repaired policy + S1 (`round8e-r`) | 19.406 | 97 | 2 | 221 (0.702) | 159 / 95 / 2 | 48 / 99 / 8 | 0 | 0 | ≤6.35 |

No run in either arm reached Act 4.

### Compute and disk

CPU-s per run is an upper bound on allocated CPU capacity, rounded up:
8 CPUs × summed chunk wall time ÷ runs, including container start-up. It is
not process CPU, which the Task 3 probe measured. Disk is allocated space.

| Step | Cost |
|---|---|
| RS-256 source (256 runs, chunks of 8) | ≤14.29 CPU-s per run, ≤1.02 core-hours |
| Cycle-1 collection (8,192 runs) | ≤4.15 CPU-s per run, ≤9.44 core-hours |
| Labelling | 42.7 core-hours of fight CPU |
| S3-C1 training | 1.12 GPU wall-hours (5,454 CPU-s) |
| Disk (allocated) | 3.20 GB of labels, 0.66 GB of collection output, 0.20 GB of cycle-1 run cases |

## Interpretation

These results come from one cycle and one training seed. The points below
are hypotheses, not findings.

- **The same teacher.** The observed gain from swapping in the teacher on
  `selection-256` was +1.50 floors, and the teacher loses about half of Act 1
  bosses. On the combat selection panel S1 already matched the teacher on
  v1.2.5 (233 wins each). On RS-256, the run-sourced fights the new labels
  target, there was no measured gain for this training run: S3-C1 won 126
  against S1's 130, not a significant difference. That comparison cannot
  separate the effect of the added labels from the change in the training
  distribution.
- **Distribution shift.** 29% of the training rows now come from our own
  runs, whose fight states may differ from the reconstructed states of the
  combat panels. The selection-panel loss may reflect that shift. RS-256,
  which comes from our own runs, shows no gain to offset it.
- **Training recipe.** S3-C1 was trained from scratch on a 41% larger mixed
  dataset, with the step count scaled as for S1 and no other setting changed.
  Fine-tuning S1, or reweighting the sources, was not tried. Under the plan, a
  failed gate allows no tuning.
- **Seed variance.** On v1.2.5, two S1 training seeds differed by 8
  selection wins (233 and 225). The selection-panel gap here is 10 paired
  wins, from a single seed of S3-C1.

The full-run figures point the other way from the selection panel: +0.54
floors and 114 against 97 Act 1 boss clears. The difference in floors is not
significant, and no test was applied to the clear counts.

## Engineering findings

- **Ruling AJ: annotation key order (production bug).** The run-case writer
  serialised `annotations.json` with sorted keys, which orders case IDs as
  text. `load_shard` compared those keys with the cases' numeric order. The
  two orders differ only in shards whose cases cross from three-digit to
  four-digit run numbers. That affected two cycle-1 shards, 10016 (train)
  and 10133 (validation), and not RS-256 or the probe manifest. The failure stopped
  label chunk 10016 (shards 10016–10023) before any labelling. PR #156 makes
  the loader compare the keys as a set, leaving the file format and every SHA
  unchanged. The two chunks holding those shards were labelled at the fixed
  revision, `87f20e5`.
- **Pre-existing failing native routes.** These fail identically at
  `97f8bc4`, the base of Tasks 5 and 6 that found them, and were deferred to
  the final review.
  - `distill-native`: 13 tests run, with 1 failure and 2 errors. The runner's
    output directory is not under the distill output root, so the `--output`
    check refuses before the asserted path is reached. Three of its tests are
    therefore not exercised natively.
  - `transformer` and `transformer-cardmeta`: 1 error each, a
    `ContractError` on an extension-revision mismatch. Their create-runtime
    tests pin an older Gym revision than the v1.2.8 runtime.
- **G5 and incomplete summaries.** Student-evaluation summaries report
  status "incomplete" when any case is censored, and G5 accepted them by
  dropping censored sides. This was passed to the final review to check
  against G5's "completed, unfaulted" input requirement.

## Rulings

Rulings 1 and 2 come from the preflight scan, and W–Z and AA–AL from
execution. All stage-2 rulings stand.

| Ruling | Decision | Cost if wrong |
|---|---|---|
| 1 | Run Task 3 in two parts: Steps 1–2 after Task 2, and Steps 3–4 after Task 5 | Code for Tasks 4–7 written before the go/no-go; at most unused code |
| 2 | Read student-eval learner revision and dirty state from the runner manifest, or add them | A small extra change in Task 7 |
| W | Branch Task 2 from the unmerged Task 1 head | A rebase of Task 2 |
| X | A fight's kind comes from the public map node at fight start | Event-room fights classed `event`, not `elite`; a slightly shifted selection mix |
| Y | Detect incompatible replays by 10 pinned Gym message strings | A new Gym message is treated as a fault and fails loudly |
| Z | Keep per-run seeds in machine chunk outputs for gate pairing | Seeds stay in local, git-ignored chunk JSON, never a model input |
| AA | Play both probe arms (recording off and on) with the repaired policy | One extra 256-run chunk (about 10 minutes) |
| AB | Keep reset seeds in local case files as Gym reset inputs, never in rows | A seed in a local case file, never a model input |
| AC | Time classification as the recipe constructor and move reset timing to Step 3 | None for the budget, which labelling dominates |
| AD | Mixed student samples, reseeded per fight; a labelling fault fails the chunk; G5 pairs RS-256 on case ID and pins its manifest | No cost recorded; no labelling fault occurred |
| AE | Keep exact tau and critic-scale matching; take training rows from the dataset | No cost recorded |
| AF | Label one whole probe shard from a separate round-33 probe manifest, for cost only | About one shard of extra labelling CPU |
| AG | Start RS-256 source and collection at `256b9a4` while Task 7 was written | A rerun of about 6 core-hours if a Task 7 fix touched earlier code |
| AH | G5 pins the combat-panel manifest SHAs (`95727539…`, `124f202e…`) | One G5 refusal and a re-pin; the v1.2.8 manifests matched |
| AI | Train in the gated root, with dataset-v1 label chunks hard-linked | None for the data; the links can be removed |
| AJ | Treat annotation key order as a loader defect; fix it (#156) and label the affected chunks after the fix | Chunks labelled at two learner revisions, with identical content |
| AK | Defer the cross-build check to Task 11 | The limitation is disclosed later. The check was not run (see Limitations) |
| AL | Add the missing v1.2.8 student-eval plan and template (#158) | None; G5 does not compare the training revision |

User decisions during the stage:

- At 03:58Z on 2026-12-02 the user directed the work to continue without
  Neon. From then on, Codex was the sole reviewer, and the Neon plan review
  was dropped.
- On 2026-12-02, after the G5 FAIL, the user chose "Stop stage 3, report".

## Limitations

- **Simulator only.** These are simulator results. RNG-001: the Gym owns its
  randomness, and its mapping from seeds to outcomes differs from the
  original game's. TIME-001: the Secret Portal's playtime requirement is
  assumed to be satisfied. Transfer to the original game was not evaluated
  ([intentional deviations](reference/spire-gym/docs/intentional-deviations.md)).
- **Cross-build check not run.** The Ruling AK check was not run. It would
  have compared stored v1.2.5 first observations with rebuilt v1.2.8 ones on
  dataset-v1 fights holding counter relics. How the two builds' rows differ
  on those fights is therefore unmeasured.
- **Panel reuse.** The combat selection and boss panels were used in earlier
  stages, including S1's own evaluations and gates G2–G4. `selection-256`
  served 11 gate evaluations in stage 2 and served S3-COMBAT here. RS-256 is
  drawn from an S1 play of the same `selection-256` panel that the teacher
  probe and S3-COMBAT used, so those results are not independent panel-level
  confirmations of each other. The results on these panels are dependent and
  subject to selection bias.
- **One cycle.** Stage 3 stopped at the first screen. No PG round, S3-RUN or
  S3-CYCLE was run. S3-FINAL was not played: the stage-3 end arm is the
  stage-2 end arm, so it would compare an arm with itself. `final-512` stays
  played once, in stage 2.
- **Reviews.** Neon's reviews were skipped at the user's direction. Codex
  was the sole reviewer for code, and Opus reviewed the v1.2.8
  student-evaluation configs (#158). The final whole-branch review (Opus)
  ran alongside this document and is not reported here.
- **Scope.** One character, one difficulty, one training seed. The combat
  panels start from reconstructed states of one expert player's runs, so
  they measure combat with that player's decks. Only aggregates are reported.

## Artifacts

Paths are local and kept out of Git. Unless marked, they are under
`artifacts/development/neural-combat/` in the gated root.

| Artifact | Path | SHA-256 |
|---|---|---|
| Stage-3 end policy (the stage-2 end policy, unchanged) | `run-decisions/s2-round8-emerald/train/summary.json` | `a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc` |
| Stage-3 end student (S1, unchanged) checkpoint | `distill/train/s1-pilot/run-1/train/checkpoint-best` | `dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6` |
| Cycle-1 run cases | `run-cases/c1/manifest.json` | `55da35e09b23bc9ebb8eb8db49019d0cfef71e55c535b9b0784a13eb1e3f3b7d` |
| RS-256 | `run-cases/rs-256/manifest.json` | `0d421a32f16d517da22e106e3ca1187fa195919ce85f954eb6956e672963ae30` |
| Cycle-1 collection | `full-run/s3/train/c1/chunk-{0..31}` | |
| RS-256 source runs | `full-run/s3/rs-source/chunk-{0..31}` | |
| Cycle-1 labels | `distill/s3-label/c1/chunk-N` for N = 10000, 10008, …, 10136 (step 8, 18 chunks) | |
| Dataset manifest | `distill/dataset-s3-c1/dataset.json` | `dcfd71dd51188faaab1917c722df158ebf531d184f816d673244f7e7def0fd69` |
| S3-C1 training summary | `distill/train/s3-c1/run-1/train/summary.json` | `600c2701987966736f905882f39ebacbe82515371ee5356883f9f441c766f6b8` |
| S3-C1 chosen checkpoint | `distill/train/s3-c1/run-1/train/checkpoint-best` | `f687b019c7c0fa9de810df1c0e902978c187cd640c6ff3182abb5a2614bf50d3` |
| S3-C1 config | `configs/neural/distill-gym-1.2.8/s3-c1.toml` (in the repository) | distill hash `07d9300fb03c6828a52a20a18bcc526481e05b9c8e985d5753d67b64a5b6ce85`, model hash `70e30870de99753f202861dee764bfd1a27d9c9e1fc216e5ac4db055ebfe33d8` |
| Combat evaluations | `runs/gym-1.2.8/student-eval/{s1,s3-c1}-{selection,boss}` and `runs/gym-1.2.8/recipe-eval/{s1,s3-c1}-rs256` | |
| `selection-256` arms | `full-run/s3/select/{c1-combat,round8e-r}` | |
| G5 output | `~/scratch/spire-learn/stage3/c1/gates/g5-c1.json` | `8124d1b196a4b903e0cb2953dcc37888b00e21633edd2862b67941501bc3c543` |
| S3-COMBAT output | `~/scratch/spire-learn/stage3/c1/gates/s3-combat-c1.json` | `342d6246d322b4cacd134f4b903cc72bb5ccf9f14e171bb3f59e30b0bb188bf9` |
| Teacher-swap probe | `~/scratch/spire-learn/stage3-probe/findings.md`; runs in `full-run/s3-probe/teacher-select` | |
| Task 3 cost and budget probe | `~/scratch/spire-learn/stage3/probe/findings-steps1-2.md`; runs in `full-run/s3/probe` | |
