# DISTILL-10X: distil the 10× search teacher into S1b on elite and boss fights, design (2026-12-14)

## Authority

- **The decision.** `~/scratch/spire-learn/decisions/2026-12-14-interim-fable.md` (Fable, 2026-12-14). The user approved it on 2026-12-14:
  - **Q1.** Start, with the CPU ledger cap raised from 750 to 800 core-h.
  - **Q2.** The fine-tune may use the GPU in a window the user names. CPU is the fallback. The GPU path is gated on that window. Never touch llama-server.
  - **Q3.** The three-arm report panel discharges the search report owed from PG-LONG block 1.
  - **Q4.** PG stays closed.
- **Binding rules.** `AGENTS.md` (Ruling 2, simulator faults, public inputs only, no installs) and `docs/gym-repin.md` (epochs, receipt-only loading, historical gates keep their pins).
- **Fixed requirements.** The decision's numbers, gates, budget and abandon rules are copied verbatim below and are not design choices. Everything marked **Proposed** is a design call made here, with its cost if wrong.
- **Beads.** Epic `spire_learn-stp`. This design closes the parts of `spire_learn-dj9` (run-case pins), `spire_learn-2xw` (native combat-checkpoint acceptance) and `spire_learn-dlm` (the run-sourced panel, as RS-129) that DISTILL-10X needs.
- **Vocabulary.** STOP halts for the user. FAIL is a gate verdict. VOID is evidence that a fault outside Ruling 2 has spoiled. They are never merged.

## Intent

S1 plays every Ironclad fight. On our own runs' elite and boss states, the search teacher `onemove-10x-v2` wins clearly more often than S1, but costs about 68 CPU-s per run against 2.5. This project tries once to move part of that gap into a reflex student, S1b, that costs nothing extra per run. S1b plays elite and boss fights only; S1 keeps every other fight. It is step 1 of the expert-iteration loop (`spire_learn-sil`), with the strong teacher this time. Stage 3 failed with the weak teacher `current-v2`; this is the first test of the strong one on own-run states.

## Goals, non-goals, anti-goals

**Goals.**
1. Measure the teacher's headroom over S1 on fresh round-28 elite and boss states (rule H) before any labelling spend.
2. If H passes, label about 9,700 elite and boss fights with the 10× teacher, fine-tune S1 once into S1b, and gate S1b on RS-129 (gate DISTILL-10X).
3. Play the report-only three-arm 512-run panel. It discharges PG-LONG block 1's owed search report (Q3).
4. Leave the `gym-1.2.9` run-case, labelling, recipe-evaluation and combat-checkpoint paths working, which any later combat evaluation needs.

**Non-goals.**
- A stronger teacher, a bigger network, a value head, a transformer, a second seed or a second cycle.
- Hallway fights for S1b, old-epoch rows, or a regression screen on hallway panels.
- Run-policy training of any kind (PG stays closed, Q4); `sil.6` is a separate decision after a PASS.
- Rebuilding RS-256, the Baalorlord panels, BOSS-SEARCH or `final-512` (the rest of `spire_learn-dlm` stays deferred).

**Anti-goals** (things this design must not do).
- Retune after a failed gate, or appeal one.
- Feed seeds, records, hidden state or privileged diagnostics to any actor or critic. Records stay Gym inputs only.
- Treat a simulator fault as a loss, or retry an accepted effect. Only Ruling 2's censors are counted outcomes.
- Modify Spire Gym, `spire-learn-gated` outside the controller's pin moves, `~/repos/spire-lab`, or llama-server.
- Add dependencies.

## Constraints

- **Simulator.** Spire Gym v1.2.9 `7130cd19d52d5af6d19c87ed84bf268258029173`, clean, rules epoch `gym-1.2.9`, runtime profile `configs/neural/gym-1.2.9/runtime.json`. RNG-001 and TIME-001 apply to every result.
- **Launch path.** Every container runs through `scripts/neural/cpu_budget.py` (the shared ledger `~/scratch/spire-learn/run-search/budget.json`). At most two live jobs. Gameplay and labelling at `--cpus 8 --memory 24g --parallel 8`.
- **One revision.** All DISTILL-10X container jobs run at one clean, detached revision `G_D` of `$G = /home/klottick/repos/spire-learn-gated` (Ruling V: every arm compared in a gate shares one learner revision). `G_D` is the merge of the second code PR. The controller moves `$G` to `G_D`; nothing else touches it.
- **Trust.** In `gym-1.2.9` a combat checkpoint loads only as the pinned S1 import today (`epoch_import.RECEIPT_ONLY_EPOCHS`). S1b needs a native route bound to a host job record, like run policies (`spire_learn-2xw`).
- **Ruling 2.** A typed `Capacity` fault or an `issued_combat_cards` bound fault from a committed live step censors that fight. In evaluation it is neither a win nor a loss and is always counted. In labelling (training data), this plan defines the handling: the fight is dropped and counted (decision §4). Every other fault stops the lane.
- **Simplicity.** Least new surface. If the re-pin needs more than two PRs, or more than five review rounds, stop and bring back a smaller design (decision §4). After about five failed review rounds on one PR, redesign simpler.
- **Budget.** Ledger cap raised 750 → 800 (Q1). Project cap 205 core-h. Booked so far: 566.69 core-h.
- **GPU.** Only in a user-named window of at most 90 minutes, through the supervisor, with `gpu_wait`. `gpu_wait` alone does not protect llama-server (the S3-C1 crash loop of 2026-12-02), so the window is the protection.

## Where the code stands (origin/main `f8eecdb`)

The decision says "reuse stage 3's pipeline as is". Mapped onto the code, eight things stop that from working unchanged. Each one is a task below.

| # | Stage-3 piece | What blocks reuse as is | Where |
|---|---|---|---|
| 1 | Run-case training shards | The selection keeps every supported start except thinned Act 1 hallways. Restricted to elite and boss, a 16,384-run round-28 batch holds about 31,670 starts (measured on `pl-r29`: Act 1 14,590 boss and 10,660 elite; Act 2 2,558 boss and 3,728 elite; Act 3 134). The decision's 9,700 fights need a thinning rule | `run_cases.py:178-194`, `617-686` |
| 2 | RS panel | `build_rs_panel` is RS-256 only: `selection-256`, 256 runs, one case per run, pinned to the gym-1.2.4 repaired policy and S1 (`dj9`, Ruling F3). `load_shard` and `recipe_eval.load_panel` hard-code 256 cases and the RS-256 reset seed | `run_cases.py:84-90`, `689-759`, `966-980`; `recipe_eval_entry.py:207-224` |
| 3 | Labeller | `refuse_fault_censor` raises on a Ruling-2 fight, which fails the whole chunk. The decision drops and counts it | `distill_label_entry.py:418-423`, `486` |
| 4 | Distillation trainer | No warm start: the student is always freshly initialised from the seed, and `parent_checkpoint` is always null. "Fine-tune S1" needs one | `distill_train.py:47-51`, `1106-1141` |
| 5 | Hybrid player | `--search-player` accepts only `teacher:<name>`. S1b at elites and bosses needs a student there | `full_run_entry.py:452-470`, `844-848` |
| 6 | Combat-checkpoint loading | Receipt-only: "no registry entry ever admits one". S1b cannot load in labelling, evaluation or full runs | `epoch_import.py:64`, `689-722`, `1299-1320` |
| 7 | CPU supervisor | The cap raise is one-shot, to at most 750, after stage B was routed. There are no job kinds for labelling, recipe evaluation or training, and the renderer never emits `--gpu` | `cpu_budget.py:56-57`, `804-826`, `901-912`, `1077-1132` |
| 8 | Gates | G5 is a historical gate pinned to v1.2.8 (`distill_gates._gym_v1_2_8`). There is no headroom rule or DISTILL-10X gate | `distill_gates.py:240` |

What reuses unchanged: the recording harness (`full_run_entry --record-replay` on `stage2-train`), the native registry's loading of the round-28 policy, the labeller's run-case path with the S1 import as the mixed student, the dataset manifest and the trainer's epoch guards, the student-eval template for `gym-1.2.9`, recipe evaluation in student and teacher modes with `--kinds`, the teachers file `teachers-probe.json` (pinned by SHA, as `docs/gym-repin.md` allows), `standard_results.mcnemar_exact`, `run_gates.act1_boss`/`act2_bosses`, and PG-LONG's measured-limit and hold helpers (`pg_long.rollout_limits`, `check_failures`, `timed_out`, `commitment_core_h`).

## Approaches considered

**A. Two code PRs, then all compute at one revision (chosen).** PR 1 makes the data and evaluation path work: items 1, 2, 3, 5 and 7, plus a native selector. PR 2 adds the trainer's warm start, the student route, the controller with its gates, and the runbook: items 4, 6 and 8. After PR 2 merges, `$G` moves to `G_D` and every job runs there. It satisfies Ruling V with no replay. Its cost: PR 2 is written before H is known, so if H fails that effort is spent for nothing.

**B. PR 1, then H, then PR 2.** H would run before PR 2 is written. Under Ruling V the gate's S1 and 10× arms would then have to be replayed at PR 2's revision, about 12.5 extra core-h, and the 10× teacher would play RS-129 twice. Alternatively a user ruling could replace Ruling V for this project with a frozen-file check between the two revisions. Either way this is new process for a saving of development time only. **It is left as open question 1.**

**C. A pinned-constant route for S1b instead of a registry entry.** Add `PINNED_NATIVE_STUDENTS` beside `PINNED_IMPORTS`, set by a pins PR after training. It is less code than a registry kind, but it makes a third PR in the middle of the compute and a review stop before the gate. It is kept as the smallest cut if PR 2's review runs long (see "PR count").

**D. A full controller state machine like `pg_long.py`.** PG-LONG needed one for 16 dependent rounds. DISTILL-10X has one linear pass of about 14 lanes. The controller here is a stateless host tool: it prints each lane's spec from the evidence (the ledger, the host job records, and the gate documents it wrote), and it refuses out-of-order steps.

**E. A new panel for the report.** Rejected. A fresh `stage2-train` round played argmax gives fresh seeds with no panel code.

## Design

### 1. Seeds, rounds and panels (all new)

| Use | Source | Seeds |
|---|---|---|
| Collection (cycle 2) | `stage2-train` round 34 = `COLLECT_ROUND(2)`, indices 0–16,383, sampled, `--record-replay` | Research seed 2026120201 (`S2_TRAIN_SEED`, pinned by `run_cases`). No round from 30 to 63 has been played in any epoch (stage 3 used 33; M1 and PG-LONG used 9–29) |
| RS-129 source | `stage2-train` round 36, indices 0–4,095, sampled, `--record-replay` | Same research seed |
| RS-129 resets | `environment_seed_for("selection", replica=0, ordinal=2**33 + 2**21 + i)`, i = panel index 0–1,023 | Disjoint from RS-256's `2**33 + 2**20 + i` |
| Label seed | `distill_label_entry --seed` | 2026121401 |
| RS-129 teacher seed | `recipe_eval_entry --seed` | 2026121402 |
| Report panel DX-512 | `stage2-train` round 37, indices 0–511, argmax | Research seed 2026120201 |

Every source run is played by the round-28 policy `605f53668a6e66aef9911d0fc7bc834e5984882d0c7255e93a9c900a2971e4bf` (`$A/run-decisions/gym-1.2.9/run-search/pl-u28/pl-u28.update.a1/policy`, registry scope `production`) with S1 (`$A/epoch-import/gym-1.2.9/s1`, checkpoint `b67d1cd76baf96cb2a1c5c448e4c9a8295c336f4e3b53d4dca96ec632bdb45da`, summary `d83917db5633260fa7cbfbc1301c0e9e5964334664ccbbc77f24cc7561aafa0e`) as the combat player.

**Proposed: sampled sources for RS-129.** The decision's death and elite statistics come from sampled rollouts, and the collection is sampled. Argmax play takes elites so rarely that 300 Act 1 elite cases would need far more runs. Cost if wrong: RS-129 measures states from the training distribution, not from argmax play; the report panel covers argmax play.

### 2. Collection and the elite/boss selection (cycle 2)

- 64 chunks of 256 runs plus the spare `c-064` (`16384:256`), stop at 328 censored runs, abandon above 5 CPU-s per completed run.
- `run_cases.build_train_shards(..., cycle=2, selection="elite-boss-v1")`. The new selection keeps a start when all of these hold:
  - it is `supported`;
  - its `kind` is `elite` or `boss`;
  - the first byte of `sha256("dx-keep:" + case_id)` is below 78.
- Every other rule is stage 3's, unchanged: the 5% validation split by record hash, shard identity `20000 + j`, reset seeds `train_reset_seed(2, j, local)`, the 8 MiB record cap, and the shard caps.
- The manifest records `"selection": "elite-boss-v1"` and its rule text. A manifest without the field is stage 3's selection (`"s3"`). `parse_manifest` accepts only those two.
- **Proposed: uniform thinning at 78/256 (30.5%).** It gives about 9,650 fights from the measured 31,670, matching the decision's 9,700 and keeping the batch's act and kind mix. Keeping all Act 2 starts would weight training toward fights the teacher rarely wins. Cost if wrong: Act 2 gets 20% of the rows rather than more. Open question 4.

### 3. RS-129

- **Source.** 16 chunks of 256 runs plus the spare `c-016` (`4096:256`). Stop at 82 censored runs.
- **Build.** `run_cases.build_rs129_panel(chunks, out, builder)`. It requires every chunk to be:
  - `stage2-train` round 36, partition `train`, replica 200;
  - research seed 2026120201, `record_replay` true, `sample` true;
  - played by the round-28 policy and S1 (the three SHAs above);
  - on the pinned Gym.
  These are the RS-129 constants of `dj9`. RS-256's gym-1.2.4 constants stay as historical literals (Ruling F3).
- **Quotas** (decision): 400 Act 1 boss, 300 Act 1 elite, 54 each of `bronze_automaton`, `champ` and `collector` at the Act 2 boss, and 162 Act 2 elite. That is 1,024 cases, 324 of them in Act 2.
- **Selection.** At most one case per run, so cases are independent runs, as in RS-256.
  - Strata are filled in this order: the three Act 2 bosses (by encounter id), Act 2 elite, Act 1 elite, Act 1 boss.
  - Within a stratum, candidates are `supported` starts of that act, kind (and encounter) from runs not yet used. They are ranked by `sha256("rs129:" + case_id)`.
  - A stratum that cannot fill stops the build for a ruling.
  - Panel index i is the position after sorting the chosen cases by (run index, fight number).
  - With 4,096 runs the expected supply is about 210 per Act 2 boss against 54 needed.
- **Manifest.** Role `rs-eval`, `"panel": "RS-129"`, shards `rs-000` … (at most 256 entries each), case ids `rs129/<run id>/<fight id>`, cohort `rs129`, and annotations with `panel_index`, act, kind and encounter. Unlike RS-256, a case's panel index is not its run number: it comes from the annotation, and the lineage id `rs129:<case>:<shard>.<local>` binds it. `load_shard` and `recipe_eval.load_panel` dispatch on `panel` (absent means RS-256). RS-256 loading stays byte-for-byte as today.
- The labeller keeps refusing every `rs-eval` manifest.

### 4. The three RS-129 arms

Each arm is one lane of two `recipe_eval_entry.py` jobs, `--kinds boss` (562 cases) and `--kinds elite` (462 cases). All three arms have the same split and the same v2 summaries.

| Arm | Player | Job |
|---|---|---|
| S1 | `--student $S1` | 2 CPUs, serial |
| 10× | `--teacher onemove-10x-v2 --teachers configs/neural/search-teacher-gym-1.2.4/teachers-probe.json --allow-uncalibrated --seed 2026121402 --parallel 8` | 8 CPUs |
| S1b | `--student <admitted S1b>` | 2 CPUs, serial |

- A case is **won** when its outcome is `win`. `loss`, `escaped` and `incomplete` are non-wins.
- `incomplete` is allowed only with the censor reasons `turn_cap`, `fight_cap`, `capacity` and `issued_combat_cards`. Any other reason, or a failed job (a fault: no summary), makes the arm VOID.
- In teacher mode a root refused by a search branch's Capacity fault plays the public fallback move (`recipe_eval_entry`'s rule, unchanged), and is counted.

### 5. Labelling

- **Per job.** `distill_label_entry.py --run-cases <cycle-2 manifest> --teacher onemove-10x-v2 --teachers <teachers-probe.json> --allow-uncalibrated --shards I:1 --seed 2026121401 --mixed-student $S1 --parallel 8`. Stage 3's settings are unchanged: every 5th fight is mixed, with S1 playing each move with probability 1/2, and every 50th row is read back.
- **One shard per job.** That is about 38 train and 2 validation shards. The first train shard is lane `dx-l1`, and the rest are lane `dx-label`.
- **Ruling 2 in labels (this plan's truncation rule).** A fight whose live step is fault-censored (`censor.FAULT_CENSOR_REASONS`) writes no rows at all, mixed or teacher. It is counted in the chunk manifest's `counts.fault_censored` by reason and detail key. The chunk goes on. Turn and step caps keep their stage-3 rules. Any other fault fails the job, and the lane stops for the user.
- **Proposed: drop the whole fight, not a truncated prefix.** It is the least code and keeps no row whose fight outcome is unknown. Cost if wrong: a few fights' prefix rows lost (zero fault censors in 278,528 PG-LONG runs except one, in Act 3).

### 6. Fine-tune

- **Configs.** `configs/neural/distill-gym-1.2.9/s1b.toml` (`device = "cpu"`) and `s1b-gpu.toml` (`device = "cuda:0"` and the qualified GPU UUID). They are identical in every other field, and both identity hashes are equal. These are S1's and stage 3's settings:
  - S1's FF network (embedding 16, hidden 64, 3 value heads, model hash `70e30870…`);
  - tau `0.021474358974358898`, learning rate 3e-4, batch 512, `data_fraction` 1.0, seed 1;
  - the mapping `…+gym-1.2.9`.
- **Steps.** **Proposed:** `gradient_steps = 2625`, which is 6.0 passes at the decision's planned 224,000 rows (`round(17120 × 224000 / 1460864)`), fixed in advance. Recomputing it from the measured rows would need a config change after labelling, and so a third PR in the middle of the run. `eval_every = 250` gives 11 validations. Cost if wrong: if the measured rows are 180k–270k, training makes 5.0–7.5 passes instead of 6.0.
- **Warm start.** `distill_train_entry.py --init-student $S1` loads S1's chosen checkpoint through `checkpoint.load_checkpoint(..., purpose="warm_start")`. The pinned import allows warm start; resume stays refused. The weights are copied into the fresh student before step 1, and the optimizer is fresh. Every saved checkpoint's `parent_checkpoint` becomes `{"sha256": S1CK, "purpose": "warm_start"}`, and the summary records `init_student` (training summary SHA, checkpoint SHA). The chosen checkpoint is picked by the existing rule (lowest validation regret, then value loss).
- **Data.** Only the new rows (cycle-2 label chunks). The dataset manifest is built on the host by the controller from the label jobs' host records.
- **Device (Q2).** CPU is the default: the estimate is under 3 core-h. The GPU job (`s1b-gpu.toml`, `--gpu-wait`, kind `distill-train-gpu`, timeout 5,400 s) is launched only inside a window the user has named, with at least 90 minutes of it left. The controller never stops, signals or reconfigures llama-server. The renderer adds `--gpu GPU-c05e0ce3-c1c2-0c54-14e6-8a4a2eccaa1d` for that kind only.

### 7. Native combat-checkpoint acceptance (`2xw`)

- **A new registry entry kind `student`.** It has exactly these fields: `seq`, `prev_sha256`, `kind`, `scope: "production"`, `job`, `path`, `digests`, `job_record_sha256`, `parent_sha256`, and `inputs: {config_sha256, dataset_sha256, g_run}`.
  - `parent_sha256` must be the S1 import's checkpoint SHA (`S1CK`).
  - `digests` are the training job record's end digests for every file under the designated output `train/`.
- **Admission.** `native_registry.py admit-student --job J --dataset-sha D --config-sha C --g-run G` admits on the host, under the registry lock. It requires all of these:
  - the job record is a `distill-train` or `distill-train-gpu` job of scope `production`, rendered, and successful at `G`;
  - the designated output is unchanged since the job ended;
  - the summary is a complete `spire-learn-distill-train-summary-v1` whose `provenance.dataset_manifest_sha256` is D, and whose config file (the argv's `--config`, a file of this checkout) hashes to C;
  - its environment revision is in `gym-1.2.9`;
  - `init_student.checkpoint_sha256` is `S1CK`, and the chosen checkpoint is in `digests`;
  - the job has not been admitted before.
- **Recheck.** `recheck_entry` gets a `student` branch that reruns these checks from the cited record.
- **Loading.** `require_loadable` for kinds `student` and `checkpoint` in a registry epoch accepts, besides the pinned import, exactly one production `student` entry and only for `evaluate`, under these rules:
  - the path is lexically under the repository root (`_lexical_policy_path`);
  - the entry's path is the student directory, or the directory of the chosen checkpoint;
  - `summary.json` and every file of the chosen checkpoint directory have the entry's digests, and the file set equals the digest set.
  - Warm start and resume from a native student are refused: DISTILL-10X never needs them, and a second cycle is out of scope.
- **Proposed: digest-then-load, like the S1 import route today.** It is not the run-policy route's single-read snapshot, because checkpoints are loaded by `load_checkpoint` from a directory. Cost if wrong: a time-of-check race on a host-owned, read-only-mounted directory, which the S1 route already accepts.

### 8. The hybrid player with a student at elites and bosses

- `full_run_entry.py --search-player student:<abs dir> --search-kinds elite,boss` loads a second `CheckpointPlayer` through `resolve_student`. That player makes the listed fights' moves by reflex argmax; every other fight is the combat player's. `--teachers` is refused with a student search player.
- Provenance adds `search_player: "student:…"`, `search_kinds`, and `search_student` (`training_summary_sha256`, `checkpoint_sha256`, `chosen_step`, `chosen_name`, `template_sha256`). It adds no `search_config_sha256`. Fight rows keep `player: "search"|"combat"`, and run rows keep `search_fights`.
- Teacher search players are unchanged.

### 9. The ledger and the kinds

- **`set-cap` gets a second raise.** It is allowed once, only after the first raise, to at most `SECOND_RAISE_CEILING_CORE_H = 800.0`, with a reason. It is stored as `cap_raise_2` (absent reads as null), and `cap_core_h` returns the latest raise. The first raise's rules are unchanged.
- **New `KINDS`:**

  | Kind | Root under `$A` | Output | Entry | Memory |
  |---|---|---|---|---|
  | `label-chunk` | `distill/gym-1.2.9/distill-10x/label` | `--output {job_dir}/label` | `distill_label_entry.py` | 24g |
  | `recipe-eval` | `runs/gym-1.2.9/recipe-eval/distill-10x` | `--out {job_dir}/eval` | `recipe_eval_entry.py` | 24g |
  | `distill-train` | `distill/gym-1.2.9/distill-10x/train` | `--output {job_dir}/train` | `distill_train_entry.py` | 24g |
  | `distill-train-gpu` | same | same | same, with `--gpu` rendered | 24g |

  All four are production-only and not gameplay (no C11 censor sweep).
- Collection and the RS-129 source reuse `rollout-chunk`, and the report arms reuse `selection-chunk`. No DISTILL-10X lane is ever admitted as a registry batch or arm.

### 10. The controller (`scripts/neural/distill_10x.py`, host, stdlib)

It is stateless. It reads the ledger, the host job records (through `native_registry.load_job`), the registry and its own gate documents under `$DX/gates/` (`$DX = $A/distill/gym-1.2.9/distill-10x`), each written with an exclusive create.

- `spec --step S` writes `state/specs/dx-<S>.json` and prints the `admit-lane`, `lane` and `close-lane` commands. It derives timeouts and reservations from the evidence (§"Budget"). It refuses a step whose prerequisite document is missing, held or failing, and any reservation that would push the project's commitment past 205 core-h.
- `sources --lane L` prints the lane's successful job outputs, the spare's replacement resolved. It checks each with `pg_long.check_failures` (a non-timeout failure is a hold).
- `headroom`, `projection`, `dataset`, `gate` and `report` are the decision points below. Each writes one document, then exits 0 (PASS or GO), 5 (FAIL), 6 (STOP or hold) or 2 (input error or VOID).

### 11. Gated selectors at `G_D`

These run before any gameplay, in lane `dx-gated`, and each must pass with no skips:
- `--distill-10x` (new: record, build, label, evaluate and hybrid-play natively at small scale);
- `--distill-train` (extended with the warm-start test);
- `--repin-129-gym`;
- `--repin-129-censor`.

## Gate H and gate DISTILL-10X (verbatim, with exact arithmetic)

**Decision text, headroom rule H:**

> **First measurable step, headroom rule H.** Build panel RS-129: 1,024 fresh own-run cases from round-28 runs in `gym-1.2.9` (400 Act 1 boss, 300 Act 1 elite, 162 Act 2 boss at 54 per boss, 162 Act 2 elite). Play each once with S1 and with the 10× teacher. Continue only if 10× wins at least 6 points more cases than S1, exact McNemar p < 0.01. Otherwise stop before any labelling spend.

H counts are written W₁₀ and W₁ for the 10× and S1 wins over all 1,024 cases. The discordant counts are a = cases only 10× wins and b = cases only S1 wins.
- **H PASSES** when W₁₀ − W₁ ≥ 62 (6% of 1,024 is 61.44; computed as `Fraction(W₁₀ − W₁, 1024) >= Fraction(6, 100)`), a > b, and `mcnemar_exact(a, b) < 0.01` (two-sided exact).
- Otherwise H **FAILS** (exit 5): no labelling, and the project ends.
- **Proposed:** H also applies the gate's censor rule to its two arms (at most 20 censored cases each) and the VOID rule. These are the same plays the gate will use, so a breach would void the gate anyway. Stopping at H saves the labelling spend.

**Decision text, gate DISTILL-10X:**

> **Gate DISTILL-10X** (pre-registered; RS-129; S1b, S1 and 10× each play every case once). PASS needs all of:
>   - S1b wins − S1 wins is at least half of (10× wins − S1 wins);
>   - S1b against S1, exact McNemar p < 0.05, in S1b's favour;
>   - on the 324 Act 2 cases, S1b's win rate is no more than 2 points below S1's;
>   - censored cases count as non-wins and are at most 2% per arm; any fault outside Ruling 2 voids the evidence.

Exact arithmetic, with W_b for S1b's wins, c = cases only S1b wins, d = cases only S1 wins, and W^A2 for wins on the 324 cases with act 2:
1. 2 × (W_b − W₁) ≥ W₁₀ − W₁.
2. c > d and `mcnemar_exact(c, d) < 0.05`.
3. `Fraction(W_b^A2 − W₁^A2, 324) >= Fraction(-2, 100)`, which in integers is W_b^A2 − W₁^A2 ≥ −6.
4. Each arm has at most 20 censored cases (2% of 1,024 is 20.48). Censored cases are `incomplete` with a Ruling-2 or cap reason, and count as non-wins. A failed job, a missing case, a duplicate case, or an `incomplete` with any other reason is VOID (exit 2): no verdict, stop for the user.

PASS needs 1–4. Anything else is FAIL (exit 5). There is no retuning and no appeal.
- The three arms must cover the RS-129 manifest's 1,024 case ids exactly once each, read from the admitted panel SHA that H recorded.
- All jobs must have succeeded at `G_D`.
- S1's checkpoint must be `S1CK`; 10× must be `onemove-10x-v2` with config SHA `afd465f4c5b70b0e40eb0d334b5f12d0a320ff5eed46d07315303843058f6039`, teachers file `68443fc4…f75` and seed 2026121402; S1b must be the admitted `student` entry's chosen checkpoint.

**Decision text, outcomes:**

> **Pass:** S1b becomes the elite/boss player for evaluation, and I bring you a separate decision on matched-combat run-policy training (`sil.6`). **Fail:** no second cycle, no bigger network, no more data. Learn pauses until `spire-5ir`.

**Report-only panel (decision text):**

> **Report-only, after the gate:** one fresh 512-run argmax panel with the round-28 policy and three combat players: S1, 10× at elites and bosses, S1b at elites and bosses. This also settles the search report owed from PG-LONG block 1.

- **The panel.** DX-512: `stage2-train` round 37, indices 0–511, argmax, 64 chunks of 8 runs per arm. It is played after the gate on either verdict, because Q3 makes it the owed search report.
- **The report.** It is descriptive, with no verdict. Per arm:
  - mean floors;
  - Act 2 and Act 3 reach;
  - Act 1 and Act 2 boss wins per entry (`run_gates.act1_boss`, and the same rule for Act 2);
  - elite fights per run, and elite wins per entry, by act;
  - censored runs by reason.
- **Paired with the S1 arm:** floor signs (higher / lower / ties) and the exact sign-test p, labelled descriptive.

## Budget and abandon conditions

**Decision text, cost (§3):**

| Item | Core-h |
|---|---:|
| Case collection (one 16,384-run round-28 batch with case capture) and smoke | 23 |
| RS-129: 10× arm (S1 and S1b arms under 1) | 12 |
| Labelling, about 9,700 fights at `b-r9`'s measured 27–78 CPU-s per fight | 115 |
| Fine-tune on CPU, if no GPU window | 10 |
| Report-only 512-run panel, three arms | 15 |
| Contingency | 30 |
| **Cap** | **205** |

> - **Ledger:** 566.7 core-h booked of 750. This needs the cap raised to 800.
> - **GPU:** one fine-tune, at most 90 minutes, in a window agreed with you. `gpu_wait` alone is not enough: S3-C1 training crash-looped llama-server on 2026-12-02. The CPU fallback is in the table.

**Lanes, limits and expected spend.** A reservation is a commitment, not spend. The controller holds the project's commitment (open lanes at their reservation or more, closed lanes at reconciled spend, `pg_long.commitment_core_h`) at or under 205. The supervisor holds the ledger at or under 800.

| Lane | Jobs | CPUs | Timeout (s) | Reservation | Expected |
|---|---|---:|---|---|---:|
| `dx-gated` | 4 selectors, serial | 4 | 3,600 | 6 | 0.5 |
| `dx-col` | 64 × 256 + spare | 8 | `pg_long.rollout_limits` from `pl-r29` (600) | that rule, with c × 1.06 for recording (stage 3: +5.7%) | 13.2 |
| `dx-rss` | 16 × 256 + spare | 8 | the rule from `dx-col` | the rule, for 16 chunks: 15 × 256 × c + 2 × bound, or 1.5 × the scaled charge | 3.3 |
| `dx-rs-s1` | boss, elite | 2 | 3,600 | 2 × bound = 4.4 | 0.3 |
| `dx-rs-10x` | boss, elite | 8 | 14,400 boss, 7,200 elite | bounds 32.7 + 16.7 = 49.4 | 12–15 |
| `dx-l1` | shard 20000 | 8 | 7,200 | bound 16.7 | ≈ 3 |
| `dx-label` | the remaining shards, 2 live | 8 | max(3,600, 3 × `dx-l1`'s wall, rounded up to 60 s) | min(1.5 × c₁ × F_rest, the room left under 205 after 10 for training, 15 for the report and 1 for `dx-rs-s1b`) | ≈ 110 |
| `dx-train` | 1 (CPU) | 8 | 7,200 | bound 16.7 | ≤ 3 |
| `dx-train` (GPU, in window) | 1 | 4 | 5,400 | bound 6.3 | ≤ 1.5 |
| `dx-rs-s1b` | boss, elite | 2 | 3,600 | 4.4 | 0.3 |
| `dx-rep-s1` | 64 × 8 | 8 | from `pl-s28` (≥ 600) | 1.5 × 512 × c + 2 × bound | 0.7 |
| `dx-rep-10x` | 64 × 8 | 8 | max(3,600, 3 × `a2-gate`'s slowest chunk) | 1.5 × 512 × c(`a2-gate`) + 2 × bound | 11.8 |
| `dx-rep-s1b` | 64 × 8 | 8 | from `dx-rep-s1` | as `dx-rep-s1` | 0.7 |

c₁ is `dx-l1`'s reconciled CPU-s per labelled fight. F_rest is the manifest's fight count minus `dx-l1`'s fights. If the labelling reservation is capped by the room left, exhausting it (`lane` exit 3) is a STOP for the user, never a silent extension. Expected total is about 160 core-h, inside 205. The ledger would then stand at about 727 of 800.

**Decision text, abandon (§5):**

> - Rule H fails: the teacher has under 6 points of headroom on round-28 states.
> - The first labelling chunk projects past 170 core-h for the planned fights.
> - The gate fails. No retuning and no appeal, as before.
> - Any simulator fault outside Ruling 2.
> - `spire-5ir` is delivered first. Then finish the step in hand, report, and switch to the self-play track.

- **Projection.** It is `projection = c₁ × F_planned / 3600`. Above 170 it is an abandon (exit 6): `dx-label` is never admitted.
- **Other STOPs.** These are separate from the abandon rules: a C11 trip, any `lane` exit other than 0, a booked job with no record, a failed job that did not time out, the project commitment or the ledger cap, and any VOID.
- **No automatic replay.** No lane is replayed automatically. A replay needs a user ruling, as in M1.

## What is left to the builder

- Internal helper names and the split of private functions, error message wording, and CLI help text.
- How the native tests build their small fixtures: run counts, test-only quota overrides, and which first shard they label. They must stay deterministic and cheap.
- The layout of the controller's printed JSON and of the report document, beyond the fields named here.
- How `sources` presents chunk lists to `run_cases_entry.py`, as long as every path comes from a successful host job record.
- The wording of the runbook (`docs/neural-distill-10x.md`) and of the results document.

Everything numeric above is pinned and is not left to the builder.

## PR count

**Two code PRs, then a results PR.** The work fits, but PR 2 carries trust code (§7). The registry took the most review rounds in RUN-SEARCH. If PR 2 goes past five review rounds, the smallest cut is approach C: replace the `student` registry kind with a `PINNED_NATIVE_STUDENTS` constant and a tiny pins PR after training. That is a third PR, so under the decision it comes back to the user first. A second, smaller cut is to drop the S1b report-panel arm (§8's hybrid change), which is report-only.

## Open questions for the user

1. **Sequencing (Ruling V).** Default: both code PRs merge before any compute, so all arms share `G_D`. The alternative runs H after PR 1 and before PR 2 is written. Its cost is replaying the S1 and 10× RS-129 arms at the second revision (about 12.5 core-h, from contingency), or a ruling that replaces Ruling V with a frozen-file check. Which do you want?
2. **On an H FAIL.** Should the two-arm report panel (S1 and 10×, about 12.5 core-h) still be played to discharge PG-LONG's owed search report? The decision says to stop before labelling and does not say. Default: no, stop.
3. **GPU window.** CPU fine-tuning is estimated at under 3 core-h, so a GPU window saves wall time only. Default: CPU, unless you name a window.
4. **Labelling selection.** Default: uniform thinning of elite and boss starts to 30.5%. The alternative is to keep every Act 2 start and thin only Act 1 to reach about 9,700.
5. **Fixed step count.** Default: 2,625 gradient steps, fixed in advance (6 passes at the planned 224k rows), to avoid a config PR mid-run. The alternative recomputes the steps from the measured rows, which needs a third PR.
