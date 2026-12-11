# RUN-SEARCH M1: run-policy PG arms, design (2026-12-07, revision 5)

## Authority

- **The decision.** `~/scratch/spire-learn/decisions/2026-12-07-next-steps-fable.md`, with Addendum 1 and Addendum 2. The user delegated the decision to Fable and approved the 700 core-h cap. Addendum 2 overrides Addendum 1, which overrides the original decision.
- **Fixed requirements.** The following are taken as written: the arms, numbers, gate thresholds, budget, abandon rules, both "decisions made on your behalf" tables, and Addendum 2's rulings. Items Addendum 2 decides are marked **Ruled (Fable, Addendum 2, #n)**.
- **Controller calls.** Choices the decision leaves open are marked **Proposed (controller call)**, with the cost if wrong. Both kinds are collected at the end.
- **Review.** Revision 2 answered the Codex review `~/scratch/spire-learn/reviews/run-search-plan-codex.md` (C1–C2, I1–I8, M1–M2). Revision 3 answered the re-review `run-search-plan-codex-r1.md` (C1, C2, I1, I3, I5–I8, N1) under the controller rulings RS-C1 and RS-C2 in `~/scratch/spire-learn/run-search/rulings.md`. Revision 4 answered `run-search-plan-codex-r2.md` (C2, I3, I5–I8, N1, scope, job IDs). Revision 5 answers `run-search-plan-codex-r3.md` (the charge rule, under controller ruling RS-C3, and the implementation acceptance tests).
- **Vocabulary.** STOP means the run halts for the user. FAIL is a gate result. The two are never merged.
- **Beads.** Epic `spire_learn-xxc`, tasks .2–.7. Prerequisites `spire_learn-1wl`, `spire_learn-5hx` and `spire_learn-mcl`. `spire_learn-dj9` (the RS-256 re-pin) is not used by M1 and stays open.

## Fixed requirements

| Item | Value |
|---|---|
| Start, KL anchor, gate baseline | The imported emerald-repaired policy `epoch-import/gym-1.2.9/stage2-policy`, summary `fa3ba7845d94b1e9e594e57dc64b10350090f677afde49e3044b57c5d74b4f39` (`PSHA`). `boss-init` may replace the *start* only (§2) |
| Frozen | S1 combat (the imported checkpoint), the search teacher, the architecture. `sil.5` stays parked |
| Stage A | A1 `floors` and A2 `floors+wins-v1`. 4 rounds × 16,384 sampled runs each, S1 combat in rollouts, the existing stage-2 round acceptance, a smoke chunk first |
| Stage-A rounds (Ruled, #1a) | All 4 rounds are always played. A rejected round is discarded, and the next round trains from the last accepted policy. The candidate is the last accepted policy after round 4. No accepted round means "FAIL, no candidate", with no gate play; for #1e, that arm's mean is the baseline's |
| Stage B (Ruled, #1d, #1b, #4a) | Starts only after two stage-A FAILs; a STOP does not start it. `onemove-10x-v2` at elites and bosses in rollouts. 3 × 8,192 runs, all or nothing. No round rejection: the rounds chain, and round 3 is the candidate. The S1-only selection is still played each round, as a flagged diagnostic |
| Stage-B return (Ruled, #1e) | That of the A arm whose candidate has the higher gate mean floors; a tie goes to `floors` |
| Gate RUN-SEARCH | `selection-256`, paired by seed, one learner revision, both arms with elite/boss search, the baseline is `PSHA`. All three must hold: (1) mean floors +1.0 or more, with an exact two-sided sign test on paired floor differences, ties dropped, no Heart tiebreak (#2a), at p < 0.025 for each A arm and for the continuation (#1c), or p < 0.05 for B; (2) Act 3 reached ≥ 13/256; (3) Act 1 boss wins per fight entered ≥ 53%. A censor margin of 3 or more is a separate STOP that overrides PASS and FAIL (#2b) |
| Continuation (Ruled, #1c) | A stage-A pass plays 4 more rounds under #1a, gated at p < 0.025 against the passing candidate, pinned by path and SHA. If the continuation fails or has no candidate, M1 ends and the stage-A policy stays the result |
| A pass (Ruled, #1f) | A recommendation, not an adoption. No default, pin or config changes. More rounds need a new budget |
| `final-512` (Ruled, #4b, #4c) | Played once per policy, report-only, on every ending except a budget, abandon or fault STOP. The candidate is the M1 result; if every gate failed, the gate candidate with the highest gate mean floors (a tie goes to the later stage). The candidate arm is reserved up front. The import-with-search arm is played afterwards if the ledger then admits it |
| Abandon (B) | Measured cost > 90 CPU-s per run, or the 164th censored run in a B round, checked at chunk boundaries (#5c). The smoke stops at 6 of 256 censored runs |
| Cap | 700 core-h. The optional 750 question is unanswered, so ruling #4a applies |

**Operating choices** (M2). These are plan decisions, not decision text.
- At most two containers at once, each `--cpus 8 --memory 24g`, `--parallel 8`; that is 16 workers. The 12-CPU, 24-GB per-container limit comes from the controller's brief.
- CPU-only PG updates (Ruled, #5b). The decision permits short GPU updates through `gpu_wait` with CPU fallback. Measured CPU updates cost 337–411 s of wall time each (stage-2 rounds 1–8), so a GPU path would save about 1.5 h over M1.

## Where the code stands (main `b1312a8`)

1. **One shared hold.** `TRAINING_HOLD_EPOCHS` is shared by four trainers and checked only at the CLI entries (1wl).
2. **Fault-censored runs are refused.** `load_rollout_rows` raises on any fault-censored run (5hx).
3. **No current-epoch reference.** The PG entry requires a round-0 reference. The import records round 8, and its reference is the archived gym-1.2.4 `s2-round0` (`dbb87369…`) (mcl).
4. **Native artifacts cannot load.** In `gym-1.2.9`, `RECEIPT_ONLY_EPOCHS` loads only the two pinned imports, so every PG output would be refused (mcl).
   - The policy summary hashes its own payload, so a self-describing child would be **self-authorizing** (C1).
   - `_load_run_policy` and `stage2_summary` hash a file and later reopen it.
5. **No ordered wins.** The return the PG uses is `episode_return − return_before`, and its events are `new_floor` and `death`. Fight rows carry no decision index, so A2's per-decision bonus-to-go cannot be derived.
6. **No fitting gate.**
   - No gate compares two search arms that play different policies: `evaluate_pair` refuses search except under BOSS-SEARCH, and `_check_search` requires arm b to have none.
   - `main()` chooses 256 runs for any unrecognised final mode.
   - `stage2-round` pins only the comparators, so the previous policy's chunks could pass as the candidate.
7. **PG is CPU-only.** `PgConfig` refuses non-CPU devices.
8. **Inputs are bound loosely.** `_read_chunk` checks the parent SHA, round, sample flag, epoch, checkpoint and run count. It does not check the play revision, Gym build, scheduled seeds, full search identity or stream completeness (I6).
9. **The runner manifests no outputs.** `runtime_container.py` writes `manifest.json` before the container exists and `manifest-final.json` at the end, but records no output digests. An outer timeout removes the container (`docker rm --force`).
10. **Already in place.** Every run-policy writer records `rules_epoch`.

## Design

### 1. Prerequisites (before any hold lifts)

**1wl: holds, repair completeness, clone epoch.**
- **Per-trainer holds.** `TRAINING_HOLDS` has the keys `pg`, `emerald_repair`, `round0_clone` and `v3_imitation`, each `{"gym-1.2.9"}`. The check is `check_training_hold(epoch, *, trainer)`.
- **Where the hold is checked.** It is the first operation of every public reader and trainer:
  - `load_rollout_rows`, `pg_update`;
  - `load_emerald_rows`, `repair_emerald`;
  - `build_clone_rows`, `train_round0`;
  - `train_run_policy`.

  The CLI preflights stay.
- **Repair completeness.** `load_emerald_rows` refuses:
  - a summary/`runs.jsonl` count mismatch;
  - duplicate run IDs;
  - orphan decision rows.
- **Clone epoch.** `CloneRows.rules_epoch` carries the checked epoch, and `train_round0` refuses a mismatch before writing.

**5hx: the truncation contract** (Proposed, controller call, P1, revised per I2).
- **The boundary.** For a run with `censor_reason` in `FAULT_CENSOR_REASONS`, the producer's run row is the trusted boundary record:
  - `decisions`, the committed count including the faulting action;
  - `censor_reason`;
  - `censor_detail`, which must pass `censor.detail_key`;
  - `censor_fight`.
- **Validation.** Every decision row of that run has `decision < decisions`. There is no row past the boundary, and no successor or target exists.
- **The mask.** The whole run is masked: zero rows enter either loss, and nothing bootstraps. The trainer's Monte Carlo targets need the complete trajectory, so a partial return would score the fault like a death, which Ruling 2 forbids.
- **The boundary is recorded.** `{run, reason, detail_key, committed_decisions, rows_masked}` goes into `RolloutRows.truncations` and the PG output provenance.
- **Cap censors.** Turn, fight and run caps keep today's exclusion, recorded the same way.
- **Refusals.** A run censored for any reason outside the cap and fault sets, a fault censor with a malformed detail, and a batch with no eligible rows are all refused.
- **The 2% rule** (Ruled, #5c).
  - **Counting.** Each censored run counts once, whatever the reason.
  - **Denominator.** The unique scheduled runs of the admitted batch (§3). A replaced chunk's runs are not in it; its replacement's runs are.
  - **Limit.** Admissible while censored ≤ 2% of the denominator: 327 of 16,384, 163 of 8,192, 5 of 256.
  - **Stops.** In stage B, the 164th censored run of a round is the STOP, checked at chunk boundaries. The smoke stops at 6 of 256. **Proposed (controller call, P15):** stage A applies the same chunk-boundary STOP at the 328th, which only brings the loader's refusal forward.
  - **Reported.** The observed rate, the final-denominator rate, fault-only and cap-only rates, and the share of rows masked. The masked row share can exceed the run share.

**mcl: the PG reference, native admission and verified-byte loading** (P3, revised per C1 in both reviews).
- **PG reference.** `PG_REFERENCES = {"gym-1.2.9": PSHA}`. In an epoch with an entry:
  - `--reference` must have that SHA, whatever its recorded round;
  - the first parent is the reference, or the admitted `boss-init`;
  - every later parent records `parents.reference_summary_sha256 == PSHA`;
  - `parent_round < --round`.
- **The historical route is kept (N1).** `REGISTRY_EPOCHS = {"gym-1.2.9"}`.
  - In such an epoch the PG entry requires `--batch-seq` and refuses `--rollouts`.
  - In any other epoch (`gym-1.2.4`), the entry keeps `--rollouts`, the chunk-list loader `load_rollout_rows` and the round-0 lineage rule unchanged, and refuses `--batch-seq`.
  - The legacy loader keeps its epoch check, so it cannot read gym-1.2.9 chunks.
  - The shared policy reader keeps an explicit historical branch (below), so a gym-1.2.4 run policy loads with no registry, under today's purpose rules.
- **Host job records** (the trust root for admission). The supervisor (§8) creates `jobs/<job_id>.json` in its host-only state directory (`~/scratch/spire-learn/run-search/state/`, never mounted) *before* it spawns the runner, by exclusive create. It holds:
  - `job_id`, globally unique as `<lane>.<label>.a<attempt>` (for example `a1-r10.c-012.a1`); the short chunk label is for display only. An existing record is never overwritten or reused;
  - `lane`, `kind` (one of `rollout-chunk`, `pg-update`, `boss-init`, `selection-chunk`, `final-chunk`, `gated-selector`, `check`, `qual-*`);
  - the entry, and the fully rendered runner and entry argv;
  - the designated output directory and entry output path;
  - the expected inputs (parent SHA, batch seq, config SHA, round) and the `scope` (below);
  - the revision `G_RUN` (or the qualification revision `G_Q`).

  At the end, once the container's absence is proven (§8), the supervisor appends:
  - the runner process exit status;
  - `manifest-final.json`'s SHA and its `exit_status`;
  - whether `manifest-post.json` is present;
  - the start and end learner identity (`head`, `dirty`, `learner_changed`);
  - a digest of every file under the entry output path, read from the job's own directory.
- **Runner success** is the runner's full contract: process exit 0, `manifest-final.json` `exit_status` 0, and no `manifest-post.json`. On top of that, the learner must be clean at start and end, with `learner_changed: false`.
- **The registry.**
  - **Where.** `$G/artifacts/development/run-search-registry/gym-1.2.9.jsonl`, with the lock `gym-1.2.9.lock`. It is hash-chained JSON lines `{seq, prev_sha256, kind, scope, ...}`.
  - **Never writable.** It sits outside `artifacts/development/neural-combat`, the only tree the runner will mount writable (`_output_path`). It is also not the fixed `--ledger-bind` file. So neither the registry nor any of its ancestors is ever inside a writable mount.
  - **Who writes it.** Only `native_registry.py`, on the host, by atomic replace (temporary file, fsync, `os.replace`, directory fsync) under the lock. A concurrent reader in a container therefore sees a whole chain, old or new.
  - **Guard checks.** The guard refuses a symlink at any component from the repository root to the registry file. Inside a runner, it also refuses a registry file that is writable.
  - **Canonical only (I3).** Every production consumer (the guard, the PG loader, every admission and every gate) derives the registry path from its own trusted repository root; no production CLI takes a registry path. A test-only module override exists for unit tests. The host consumers (admissions and gates) also recheck each entry they use against its host job records (`job_record_sha256`), so a self-consistent chain that the host never wrote is refused even at the canonical path.
- **Admission** (host, under the registry lock). Every admission names a job ID, never a directory.
  - `admit-batch` and `admit-policy` load the job records and require:
    - the expected `kind` and entry;
    - argv equal to the expected rendering;
    - runner success;
    - a learner equal to the stated revision and clean;
    - the artifact path equal to the job's designated output;
    - current bytes equal to the digests in the job record;
    - inputs that match the requested parent, reference `PSHA`, batch and config;
    - the requested `--scope` equal to the job record's `expect.scope`, which the supervisor fixed at registration from the lane spec (`qual-*` kinds are always `qualification`; smoke lanes are `smoke`);
    - no output of the job already in another admitted entry.

    The entry is appended with those digests, its scope and the job's record SHA.
  - `admit-init` admits `boss-init` (§2), and `admit-arm` admits gate and acceptance arms (§6).
  - **Scopes.** Every entry records `scope`: `production`, `smoke` or `qualification` (the last at revision `G_Q`). Scope is separate from the guard's load `purpose` (`evaluate`, warm start, `resume`).
    - Every consumer takes `scope`, default `production`: the policy reader, `load_admitted_batch`, `load_admitted_arm`, and the CLIs that feed them (`full_run_entry.py --policy-scope`, the PG entry's `--batch-scope`).
    - A consumer accepts an entry only if its scope equals the requested scope. Ancestors in a parent chain may be production entries or base roles. A production consumer refuses any nonproduction entry anywhere in the chain.
    - Smoke and qualification scopes are requested only by their dedicated jobs (the smoke update and smoke play, and the four qualification jobs), whose rendered argv the job record fixes.
- **The shared guard.**
  - **The reader.** `read_verified_run_policy(path, *, expected_epoch, purpose, scope="production") -> VerifiedPolicyFiles`. It has three branches (N1):
    - an epoch in `REGISTRY_EPOCHS`: a pinned import or an admitted entry, as below; `resume` is refused;
    - any other receipt-only epoch: today's `_require_pinned`, unchanged;
    - any other epoch, including gym-1.2.4 and pre-epoch artifacts: today's `_require_historical` with today's purpose handling, and no registry read.
  - **What it reads.** Each file (summary, config, vocab, checkpoint) is read once. The path is resolved repository-relative, with no `..`, no symlink component and no `.partial-` component, to a regular file.
  - **What it accepts in a registry epoch.** A pinned import (the receipt rules, as today), or an admitted `run-policy` or `boss-init` entry of the requested scope whose recorded path and digests match the bytes read. Its parent chain must resolve through admitted entries to `PINNED_IMPORTS["stage2-policy"]`, at depth ≤ 32, with no cycle.
  - `require_loadable` delegates to it.
- **One snapshot for the caller pin and for torch.**
  - `stage2_summary` checks the caller's `sha=` pin against `VerifiedPolicyFiles.summary`.
  - The Stage-2 player builds its model from the same object: `_load_run_policy_bytes(files)` parses JSON, TOML and `torch.load(io.BytesIO(files.checkpoint))`.
  - Nothing reopens the directory.
- **Publication.** The saver owns its destination. `save_run_policy_v4` publishes through `publish_directory`: a partial directory, fsync, a no-replace rename and a parent fsync. The importer's `_build` reuses the same helper. In a registry epoch the saver refuses to write without a `native` block, which is descriptive only.
- **Combat checkpoints stay receipt-only** (P2).

**Lifting the hold.**
- **The qualification first (I7).** At the Task 7 merge (`G_Q`), the host orchestrates four separate supervised jobs (lane `native-qual`), with real host admissions between them, all with scope `qualification`:
  1. job 1: a sampled `stage2-train` rollout of 8 runs from `PSHA` (round 62), output under `$A/full-run/gym-1.2.9/run-search-qual/` (the gameplay entry requires `full-run`);
  2. `admit-batch`;
  3. job 2: a PG update through the narrowly scoped entry `run_search_qual_entry.py`, which lifts the `pg` hold in-process only for qualification batches and for outputs under `$A/run-search-qual/`. Its config is the qualification-only `run-search-qual.toml` (the stage-2 values with `rollout_runs = 8`), pinned in Task 7;
  4. job 3: a `--panel smoke` play of the new policy *before* admission, which must be refused by the guard (a nonzero exit, with the refusal in its log);
  5. `admit-policy`;
  6. job 4: the same play after admission, which must exit 0 with the policy's SHA in its provenance.

  A failure at any step is a STOP before Task 10. Before the jobs run, a host rehearsal renders the four real commands and parses them with the real runner, gameplay and PG parsers, and checks each output path against its entry's root rule.
- **Then the lift.** `TRAINING_HOLDS["pg"]` becomes empty in Task 10. The other three keys stay held.

### 2. Champ and Collector act-boss rows (I5; Ruled, #5a)

**The feature.**
- The live boss is read from `context.map_boss`. It becomes `RunStateRecord.boss`, which `encode()` turns into `boss_ids`. That feeds the `RunPolicy.bosses` embedding (64 wide), then `boss_norm`, then the state encoding.
- The imported boss table is: `awakened_one, boss_unknown, bronze_automaton, champ, collector, corrupt_heart, donu_and_deca, guardian, hexaghost, slime_boss, time_eater`.

**Evidence of exposure.** The training record anchors it.
- The round-0 summary `dbb87369…` records `hashes.expert_dataset_sha256 = 50a4515b…` and the expert path `run-decisions/expert-v2/ironclad.jsonl`. The stage-1 v3 summary `3dd40923…` records the same dataset hash.
- Its train-split Act 2 rows are: Automaton 2,433, Champ 2,266, Collector 2,499. The reviewer independently reproduced these counts.
- The rows were therefore imitation-trained in stage 1 and round 0. They received no PG gradient in rounds 1–8, and AdamW's decoupled weight decay shrank them slightly, so they are not exactly their round-0 values.
- **Expected verdict: TRAINED.**

**The check (`boss_rows_check.py`).** Outcomes are TRAINED, UNTRAINED and STOP. Both completed verdicts exit 0 and are written to `check.json`; the controller and `admit-init` branch on that attested file, never on the exit code. A STOP exits 6, an input error 2.
- **(a) Provenance.**
  - The round-0 summary file's SHA must be `dbb87369…`.
  - The expert file must hash to the recorded `expert_dataset_sha256`.
  - Reproducing the recorded split (the rows' `split` field) gives the counts.
  - Any missing or unverifiable input is a STOP.
- **(b) Live mapping.**
  - On the gym-1.2.9 `stage2-r40` rollout (16 chunks), every Act 2 policy row's `record.boss` must equal the run's public `act_bosses["2"]` in `runs.jsonl`.
  - `encode(vocab, record, options, type)["boss_id"]` (the real encoder, not a name lookup) must be that boss's own vocab id.
  - Each boss needs at least 1 row. The reviewer counted 6,014 Automaton, 6,705 Champ and 6,381 Collector rows.
  - Any mismatch, `UNKNOWN_ID` or `boss_unknown` is a **STOP: mapping defect**, and never a weight edit.
- **(c) Exposure.** TRAINED if each of `champ` and `collector` has at least 100 Act 2 train rows in (a). Otherwise UNTRAINED.
- **(d) Diagnostic only.** The L2 distances of each row to `UNKNOWN_ID`, `boss_unknown` and `bronze_automaton`.

**On UNTRAINED (Ruled, #5a; I5).** Only a confirmed-untrained, correctly mapped row is changed, and only after `G_RUN`, which includes the initializer code.
1. **`r0-sel`.** Play `r0-sel`, the import with S1 on `selection-256`, and admit it as an arm.
2. **Write `boss-init`.** Lane `boss-init`, job kind `boss-init`, entry `boss_row_init_entry.py`. Each failing row becomes a copy of the `bronze_automaton` row, and every other tensor is bit-identical. The parent and reference are `PSHA`, and `round` is 8.
3. **Admit it.** `admit-init --job J --boss-check-job C`. It binds the boss-check job record (runner success at its recorded revision, the exact checker entry and argv) and its attested `check.json` digest (verdict UNTRAINED, naming the rows), plus `PSHA`. It needs no PG batch.
4. **Its selection.** Play the paid S1 `selection-256` arm of `boss-init` and admit it.
5. **Its check.** Run `pair --gate S2-ROUND --a-arm <boss-init selection> --b-arm <r0-sel> --b-sha PSHA` (S1 and the import only; the arms are admitted, §6).
   - PASS: `P0` becomes `boss-init`, and the initial `PREV_SEL` is its own selection arm.
   - Anything else is a STOP (P16).

The KL anchor and the gate baseline stay `PSHA`.

### 3. Reward variants and rollout batches

**Eligibility (Ruled, #3; frozen as `floors+wins-v1`).**
- A fight counts only when its outcome is `victory`.
- Its public map node, recorded in the fight row's `kind` by `_fight_kind` at the first combat decision, gives the bonus:
  - **Boss node, +10:** act bosses, both Act 3 boss fights, the Heart.
  - **Elite node, +2:** burning elites, Shield and Spear.
- Any other node, an escape or a censored fight earns nothing.

**Counters (typed, with decision boundaries; I6).**
- **Run rows** gain `elites_won` and `bosses_won` (ints), plus `bonus_fights`: a list of `{case_id, kind, settled_before}` for every eligible won fight. `settled_before` is the `decisions` count when `finish_fight` ran: the index of the first decision row that can see the win. A terminal win's `settled_before` equals the run's final `decisions`.
- **Decision rows.** Every `policy_decisions.jsonl` row, virtual rows included, gains `elites_won_before` and `bosses_won_before`. A virtual row shares its real row's `decision` index, so it has the same counts.
- **Loader and admission checks.**
  - Each row's `elites_won_before` equals `#{f ∈ bonus_fights : f.kind == "elite" ∧ f.settled_before ≤ row.decision}`, and likewise for bosses. Adjacent wins, such as the two Act 3 bosses, therefore give a legitimate jump of 2.
  - `bonus_fights` equals the run's `fights.jsonl` rows with `outcome == "victory"` and `kind` in {`elite`, `boss`}, matched by `case_id` and `kind`.
  - The totals equal `len(bonus_fights)` by kind.
- **The return.** `G_t = (episode_return − return_before) + e·(elites_won − elites_won_before) + b·(bosses_won − bosses_won_before)`.
  - `REWARD_VARIANTS = {"floors": (0, 0), "floors+wins-v1": (2.0, 10.0)}`.
  - Under `floors` the counters are not read, so the targets equal today's. The test compares targets, not digests.
- **Lineage.** The variant is recorded in provenance. A parent's recorded variant must equal the config's. Only the base roles, `PSHA` and the admitted `boss-init`, carry none.
- **Shared round 9 (Ruled, #5b).** A1 and A2 update from one immutable round-9 batch.

**Rollout batches (admission; I6).** `native_registry.py admit-batch --scope S --round K --parent-sha S --scheduled FIRST:COUNT --search-identity FILE|none --jobs J... [--replaces J_OLD=J_NEW]` admits the batch from the job records (C1). It verifies, on the host:
- **The jobs.** The expected index set is the schedule `FIRST:COUNT`, minus `J_OLD`'s range, plus `J_NEW`'s range. `J_NEW` is the spare, with fresh indices outside the schedule (A `16384:256`, B `8192:256`), so a replacement that keeps any of the failed range is refused. The jobs' ranges are disjoint and tile the expected set exactly, with the same cardinality as the schedule. Every job succeeded, at one revision.
- **Each chunk.**
  - the Gym revision is pinned, and the summary is complete;
  - panel `stage2-train`, round `K`, replica 200;
  - `run_seeds` equal `stage2_train_seed("ironclad", K, i)` for exactly the job's indices, the spare's included;
  - `stage2.policy_summary_sha256 == S`, and `sample` is true;
  - `checkpoint.sha256 == S1CK`;
  - the search provenance is absent (`none`), or all six keys equal the identity file.
- **Completeness.** This follows `repin_determinism.py`'s scored and virtual decision rules:
  - run IDs are unique;
  - decision rows are in increasing `decision` order per run;
  - each run's policy-row count equals the sum of its `policy:*` rule counts (`heuristic_rules`, virtual rows included);
  - every fight and decision row is owned by a run of its chunk;
  - the counter checks above hold.
- **Recorded.** The digests from the job records, the scope, the expected index set, and the validated `rules_epoch` and S1 checkpoint SHA, which the loader compares before reading.

**The update binds the batch before reading any rows.** `load_admitted_batch(batch, *, round, parent_sha256, search_identity, expected_epoch, combat_checkpoint_sha256, scope="production")` compares the batch entry's round, parent, search identity, recorded `rules_epoch`, recorded checkpoint and scope with the requested values. Only then does it read each file once, hash those bytes, refuse any mismatch with the admitted digest, and parse the same bytes.

### 4. Stage A

- **PG settings.** The stage-2 settings are unchanged: lr 1e-4, AdamW weight decay 1e-4, 3 epochs, minibatch 2,048, clip 0.2, value 0.5, entropy 0, KL 0.05 toward `PSHA`, gradient clip 1.0, seed `20261202 + round`, 8 threads, CPU.
- **Rollouts.** `stage2-train` replica 200, `S2_TRAIN_SEED = 2026120201`, sampled, S1 combat.
- **Ordinal rounds** (Proposed, controller call, P7, corrected per M1). These are the panel round and also the policy round.
  - **Prior use:**
    - 0–8: gym-1.2.4 training;
    - 32–35: reserved for stage-3 collection (round 33 is on disk);
    - 40: the gym-1.2.9 re-baseline;
    - 63: gym-1.2.4 cost measurement.
  - **M1 uses:**
    - A: 9–12;
    - the continuation: 13–16;
    - B: 9–11, deliberately reusing A's ordinals in a separate arm (Ruled, #5b);
    - smokes: 62 (A) and 61 (B).
- **Smoke first.** One 256-run chunk at round 62, from the start policy. It goes through the full admission path:
  1. admit the batch, with its counter reconciliation;
  2. run a smoke update with `rollout_runs = 0`;
  3. admit the smoke policy;
  4. play 8 runs on `--panel smoke`.

  **Proposed (controller call, P14):** the smoke STOPs if its reconciled CPU-s per run exceed 4.4. The 24 core-h round reservation is sized to that rate with a failed job at its bound plus the next job's bound (§8). The smoke also STOPs at 6 of 256 censored runs (Ruled, #5c).
- **Round acceptance.** This is the existing `stage2-round` rule: refuse on a significant loss (p < 0.05) against the last accepted policy or against the import, and STOP on a censor margin of 3 or more. For M1:
  - the candidate is pinned too, with `--candidate-sha` and `--candidate-round`;
  - all three arms are admitted arms, passed with `--candidate-arm`, `--previous-arm` and `--round0-arm` from the canonical registry (I3, I7);
  - all 4 rounds are played (#1a), with transitions as in §6b.

  Historical calls without these flags are unchanged.
- **Faults.** A chunk that faults with a non-censor fault, or times out, is replaced once, by the spare chunk of that round, which has fresh indices (A chunk 64, `16384:256`; B chunk 32, `8192:256`). A second such fault in a round is a STOP. A failed job in any other lane (selection, gate, final, update, smoke, check) is a STOP. Failed and replaced work is charged.

### 5. Stage B

- **Entry.** Only after both A arms FAIL (#1d). The return follows #1e. The config is pre-committed in both variants, so the choice does not change the revision.
- **Smoke.** One 256-run chunk at round 61, with the search flags, from `P0`. It measures `c_B` (reconciled CPU-s per run) and `w_B` (chunk wall time), and fixes the B chunk timeout `T_B = ceil(2 × w_B / 300) × 300`.
- **Abandon.** `c_B` > 90 abandons B, as does a cumulative reconciled CPU-s per completed run > 90 at any later chunk boundary. The smoke stops at 6 censored runs, and a round at its 164th.
- **Round reservation.** `R_B(c) = max(1.1 × 8192 × c / 3600, 31 × 256 × c / 3600 + 2 × bound_B)` core-h, where `bound_B = 8 × (T_B + 300) / 3600`. The second term is the last launch after a failure: 31 successful chunks, the failed job at its bound, and the next job's bound. At `c` = 69 and `T_B` = 4,500 it is 173.4.
- **Funded-path check** (Ruled, #4a, with RS-C1's figures). The per-round non-rollout reserve is `U = 2.5 + 1.5` (the update and the diagnostic selection). The ring-fenced reserve is `F = 16 + 22 = 38` (the gate arm and the `final-512` candidate, as resized by the 2026-12-10 ruling in Calls; it was `7.5 + 12.5`). Once the round-1 check passes, `F` is protected by admitting the `b-gate` and `final-cand` lanes before any B rollout lane, so the ledger's admission invariant keeps it from B work.
  - **Before round 1:** `reconciled + 3 × (R_B(c_B) + U) + F ≤ 700`, which equals reconciled + 3 R_B + 12 + 38. If it fails: STOP before B (a budget STOP, so no `final-512`), report stage A, and ask the user.
  - **Before round j ∈ {2, 3}:** `reconciled + (4 − j) × (R_B(c) + U) + F ≤ 700` with `c = 1.15 × c_meas` (the 2026-12-11 ruling in Calls; it was `c_meas`), where `c_meas` is the reconciled B rollout CPU ÷ completed B rollout runs. The round's lane reserves the same `R_B(c)`, so the reservation and the check agree. `reconciled` already includes every finished lane and the reconciled exposure of open ones. C1 still applies: a check that fails at 700 but passes at 750 raises the cap once. If it fails, B ends: the gate plays round j − 1, labelled "short B", from the ring-fenced `F`.
- **Rounds.** These chain with no rejection (#1b): each round's parent is the previous round's admitted policy. Each round's S1 `selection-256` arm is played, admitted and reported as a flagged diagnostic. The candidate is round 3, or the short-B round.
- **Gate.** p < 0.05. Transitions are in §6b.

### 6. Gate RUN-SEARCH

**Mode.** `run_gates.py pair --gate RUN-SEARCH --a-arm SEQ --b-arm SEQ` (from the canonical registry), with pins:
- `--checkpoint`;
- `--a-policy-sha`;
- `--b-policy-sha`;
- `--search-config-sha`;
- `--alpha`, which accepts only `0.025` or `0.05`.

`RUN-SEARCH-FINAL` takes the same pins without `--alpha`:
- **Paired:** with `--b-arm` and `--b-policy-sha`.
- **One arm (#4c):** with neither. Giving exactly one of them is an input error.

**Dispatch (I7).** `_refuse_search` is skipped for BOSS-SEARCH, as today, and for the two new modes. BOSS-SEARCH's own path, `_check_search` and every historical gate are unchanged, and a test pins that. The new modes use `_check_search_both` and a panel map `GATE_PANEL` that only they consult.

**Inputs: admitted arms (I3).** `native_registry.py admit-arm --panel P --policy-sha S --search-identity FILE|none --jobs J...` admits an arm from the host job records (C1):
- every job is a `selection-chunk` or `final-chunk` that succeeded at `G_RUN`, with production scope;
- the outputs are the designated ones, and their bytes match the job-record digests;
- the jobs cover exactly the panel's scheduled indices.

The gate verifies the canonical registry chain, requires production arms, rechecks each arm entry against its host job records, rereads each chunk's `summary.json`, `runs.jsonl` and `fights.jsonl` once, and refuses any digest mismatch with the arm entry before computing anything. It then applies the completeness rules:
- **Runs.** `aggregates.runs` equals the `runs.jsonl` count. Run IDs are unique. Indices and seeds are exactly the schedule. `act_reached` is an int from 1 to 4.
- **Fights.** Every `case_id` is unique and matches `<run_id>/fight-NNN`. Every fight row's `run_id` and `run` index are owned by its chunk. Each run's fight count and outcome histogram equal its `fights` and `fight_outcomes`. Outcomes are in {`victory`, `death`, `escaped`, `censored`}.
- **Identity.** The stage-3 preconditions hold. Only `stage2.policy_summary_sha256` and `policy_round` may differ. Both arms carry identical search provenance with `SCFG`, kinds `["elite", "boss"]`, and `search_fights` on every run row.

**The criteria.** PASS needs all five; anything else is FAIL.
1. The mean paired floor difference is ≥ 1.0.
2. Higher > lower, counting the signs of paired floor differences with ties dropped (#2a).
3. Exact two-sided p < alpha.
4. Act 3 reached (`act_reached ≥ 3`) is ≥ 13 for the candidate.
5. The candidate's Act 1 boss wins ÷ entered is ≥ 0.53. Entered counts every `act == 1`, `kind == "boss"` fight row, escapes and censors included; won counts `outcome == "victory"`. With no entrants, the criterion fails explicitly.

**STOP (#2b).** A censor margin of 3 or more overrides the verdict. The report shows the observed-floors and settled-pair results side by side.

**Reported for both arms:**
- the raw counts behind every criterion;
- the bootstrap CI;
- Act 2 bosses: assignments from the public `act_bosses["2"]`, fights by the settled `encounter`, with unmatched and censored counts kept.

**Wording (#2c).** Every p-value and interval on `selection-256` is "an operational threshold on a reused panel, descriptive after selection". There is no overall error-rate claim.

**`RUN-SEARCH-FINAL`.** The same admitted-arm checks and report on `final-512` (512 runs, `S2_FINAL_SEED = 2026120301`, no alpha). It is report-only: PASS unless STOP. It is paired when the baseline arm was admitted, and one-arm otherwise (#4c).

**Uses.**

| Test | Candidate | Baseline | alpha |
|---|---|---|---|
| A1, A2 | the arm's last accepted policy (#1a) | `base-search` (`PSHA`) | 0.025 |
| Continuation | its last accepted policy | the stage-A passing candidate's gate arm, pinned by path and SHA | 0.025 (#1c) |
| B | round 3, or the short-B round | `base-search` | 0.05 |

**Determinism replay** (Proposed, controller call, P11, scoped per M1). The budgeted baseline arms at `G_RUN` (`r0-sel` and `base-search`) are joined to the re-baseline arms at `0fc27ef` on the complete set of (index, seed) pairs. For each pair it compares `floors_reached`, `terminal_reason` and the censor fields. It is a floor and outcome replay across learner revisions on one Gym build, narrower than the re-pin projection.
- `r0-sel`: any difference is a STOP.
- `base-search`: differences are reported only.

### 6b. State and transitions (I1)

**The arm state.** It is persisted by the controller in `state/<arm>.json` and replaced whole on every change: `{policy_path, policy_sha, policy_round, sel_arm_seq, accepted_in_stage}`.

- **Stage A** (#1a).
  - **Start.** `(P0, P0SHA, 8, the r0-sel arm or boss-init's selection arm, false)`.
  - **Rounds.** An accepted round (`stage2-round` exit 0) replaces the tuple with its own policy, SHA, round and selection arm, and sets `accepted_in_stage = true`. Exit 5 discards the round. Exit 6 or 2 is a STOP. All 4 rounds are played.
  - **The candidate.** After k = 12, `accepted_in_stage == false` means "FAIL, no candidate", with no gate play; that arm's mean for #1e is the baseline's. Otherwise the tuple is the candidate.
- **After the stage-A gates.** Exits are 0 PASS, 5 FAIL, 6 STOP and 2 an input error, which is also a STOP.
  - Any STOP holds for the user. No B is started (#1d) and no `final-512` is played.
  - One or two PASSes go to the continuation, with the higher gate mean floors on two; a tie goes to A1.
  - Two FAILs (either may be "no candidate") go to B.
- **The continuation** (#1c).
  - **Start.** The passing candidate's tuple, including its own selection arm as `PREV_SEL`, with `accepted_in_stage = false`.
  - **Rounds.** 13–16, as in stage A.
  - **Endings.**
    - No accepted round: "no candidate", and the M1 result is the stage-A candidate.
    - Otherwise, gate the continuation candidate against the stage-A candidate's gate arm, pinned by path and SHA, at 0.025:
      - PASS: the result is the continuation candidate.
      - FAIL: the result is the stage-A candidate.
      - STOP or exit 2: hold, with no `final-512`.
- **Stage B** (#1b).
  - **Rounds.** The tuple chains: each round's admitted policy is the next parent, with no acceptance.
  - **The gate**, at 0.05, on round 3 or the short-B round:
    - PASS: the result is the B candidate.
    - FAIL: M1 closes with no retuning. The next project is the self-play track, which waits on `spire-5ir`.
    - STOP or exit 2: hold.
  - **Other endings.** An abandon or a budget STOP is a hold, with no `final-512`.
- **Every non-STOP ending** gets `final-512` under #4b (§6). Any result is a recommendation (#1f): no default, pin or config changes.

### 7. GPU

None. PG updates run on CPU (Ruled, #5b; the decision allows the CPU fallback).

### 8. Budget enforcement (C2, I8)

**Ruled (controller, RS-C2): a stated conditional accounting bound.** This is not a proof independent of Docker.
- **The bound.** Each job is charged `bound = cpus × (timeout + 300 s)`. The 300 s covers the runner's documented cleanup tail: kill 30 s, logs 30 s, removal by name 30 s, removal by ID 30 s, plus inspection.
- **Overruns.** Any overrun found at reconciliation is charged as measured, never clamped. If any job's measured charge exceeds its bound, the ledger sets `cap_reached`, and no further lane or job is admitted.
- **Why it is acceptable.** The cap is a budget control, not a safety boundary. The residual risk is two slots × 8 CPUs × a cleanup tail.

**The supervisor** (`scripts/neural/cpu_budget.py`). It is the only launch path, from the first run (Task 3) onward.

- **Registration.** Under the ledger lock, the supervisor writes the host job record (§1) and books the job (`running`, exposure = `bound`) before spawning the runner.
  - It renders the full wrapper argv: `runtime_container.py --profile $G/configs/neural/gym-1.2.9/runtime.json --root $G --authority <authority text> --entry E --output <job dir> --cpus C --memory M --timeout T [--env ...] -- <entry args>`. The profile path, root and authority text are fixed in the ledger header. `M` is 24g for gameplay and updates and 8g for gated selectors. A gated selector is rendered with the selector as its sole entry argument and `--env SPIRE_LEARN_RUN_NATIVE_INTEGRATION=1`, which is what `gated_tests_entry.py` dispatches on. Its sampled-evidence flags (`--run-id`, `--ledger`, `--evidence`) belong to the separate tensor command and are never added.
  - Gameplay job directories sit under `$A/full-run/` and PG job directories under `$A/run-decisions/` (or `$A/run-search-qual/`), so each entry's own output-root rule holds.
  - Each job has a fresh directory under its lane; an existing directory or job record is refused.
  - **Spawn.** The supervisor writes `spawn_intent` before spawning, then the runner PID and its process start time.
- **Ownership.** The supervisor reads `container_name` from the job's `manifest.json`, resolves it to a container ID, and persists the ID with a deadline of `start + timeout + 300 s`. If the name never resolves, the only clean finish is: the runner process has exited, `manifest-final.json` says `container_removed: true`, and `docker inspect <name>` reports absence. Anything else HALTs and holds the slot.
- **The deadline.** Past it, the supervisor runs `docker kill <id>` and then `docker rm -f <id>`.
- **Absence.** The job's exposure and slot are released only once `docker inspect <id>` reports the container absent. Until then the job is an orphan that keeps its slot and its full exposure. A runner process that died, a `manifest-final.json` with `container_removed` false or "uncertain", or a cleanup that timed out all stay unreconciled. They never close at a fixed charge.
- **Charges (Ruled, controller, RS-C3).** The charge is made once absence is proven.
  - **Normal.** When the poll evidence is reliable (the container ID was confirmed and at least one poll exists), the charge is the measured cgroup CPU at the last persisted poll plus the conservative unobserved tail, (end − last poll) × cpus.
  - **Fallback.** Only when the evidence is unreliable (never polled, an unresolved ID, or a failed poll): elapsed × cpus.
  - **The end.** For the tail or elapsed, the end is `ended_at` only when the runner proved removal (`container_removed: true`); otherwise it is the supervisor's confirmed-absence time.
  - With no start time at all, the charge is `bound`.
  - Never clamped: a measured overrun is kept and sets `cap_reached`. The bound `cpus × (timeout + 300 s)` stays the booked admission exposure (RS-C2).
  - Quota time is not the normal charge, because it bills idle CPUs: on the archived `s1-search` chunks it gives about 151 CPU-s per run against about 69 measured.
- **Launch invariants** (under the lock, at every start and admission):
  - `Σ reconciled + Σ running exposures + new bound ≤ 700`;
  - at most 2 running jobs, orphans included;
  - `lane reconciled + lane running exposures + new bound ≤ lane reservation`, so a lane drops to 1 job near its reservation;
  - lane admission: `committed + reservation ≤ 700`;
  - no `HALT` file and no `cap_reached`.
- **HALT.** It is written on:
  - a failed cgroup read of a running owned job;
  - a failed kill or removal;
  - ambiguous ownership: a manifest naming another job, no manifest after 60 s, or an unowned `spire-learn-runtime-*` container;
  - a lane reaching its reservation.

  HALT blocks every new launch and admission. Live jobs keep running to their deadlines and are reconciled normally. Clearing HALT needs the explicit controller command `cpu_budget.py clear-halt --reason TEXT`, which is logged in the ledger.
- **Recovery.** `cpu_budget.py recover` handles four cases:
  - running owned containers are re-adopted, with their deadlines;
  - finished ones are reconciled once their absence is proven;
  - a job closes at 0 only with positive proof that no launch occurred: no `spawn_intent`; or the recorded runner PID (matched by its start time) is gone and no `manifest.json` exists, since the runner writes it before creating any container;
  - a runner that is alive, with or without a manifest, is re-adopted and keeps its slot;
  - a `spawn_intent` without a recorded PID HALTs and keeps the slot and bound until the controller proves no process names the job directory and no container names it;
  - anything ambiguous HALTs.
- **State.** `budget.json` and the host job records are replaced atomically (temporary file, fsync, `os.replace`, directory fsync), only while holding `flock` on the stable `budget.lock`.

**Every launch is booked.** Lanes with several serial gated jobs size for expected spend; if an earlier job's reconciled charge leaves no room, the lane HALTs and a fresh lane is admitted against the cap. That covers the boss check, the gated runs of Tasks 3b, 5, 6 and 7, the qualification jobs, every selector, smoke, rollout, update, selection, gate and final job, and every replacement or failed job.

**Job timeouts** (Proposed, controller call, P17). They are set from the re-baseline's measured chunk walls; `T_B` comes from the B smoke (§5).

| Job | cpus | Timeout (s) | Bound (core-h) | Basis |
|---|---:|---:|---:|---|
| S1 selection or smoke-play chunk (8 runs) | 8 | 120 | 0.93 | max measured wall 8 s |
| S1 rollout chunk (256 runs; qualification 8 runs) | 8 | 600 | 2.00 | max 74 s |
| Search selection or final chunk (8 runs) | 8 | 3,600 (780 until the 2026-12-10 ruling; `base-search` was played at 780 and keeps it) | 8.67 | max 301 s on the import; a1's round-12 policy took 91–346 s, then timed out at 781 s (Calls) |
| Search rollout chunk (256 runs) | 8 | `T_B`; 4,500 for the smoke | `8 × (T_B + 300) / 3600`; 10.67 at 4,500 | B smoke wall |
| PG update: A, qualification / B | 8 | 1,200 / 600 | 3.33 / 2.00 | 337–411 s measured on 16,384 runs |
| `boss-init` write | 2 | 1,800 | 1.17 | — |
| Gated selector | 4 | 3,600 | 4.33 | re-pin |
| Boss check | 2 | 3,600 | 2.17 | — |

**Reservations** (core-h). Every reservation lets the lane's last job start after the expected spend before it.
- **One metric.** Every rate here (the expected bases, the 4.4 s smoke threshold, `c_A`, `c_B`, `c_meas` and the 90 s abandon test) is measured cgroup CPU per run, the same metric the ledger charges under RS-C3. The reservations and the B funding figures are derived from it.
- **"Expected"** uses the decision's bases: 3.75 s per S1 rollout run, 69 s per search run and ≤ 6.9 s per S1 selection run. The measured gym-1.2.9 rate is 2.2 s per S1 rollout run.
- **"Max"** is the reservation: the most the ledger lets the lane charge before HALT, apart from an RS-C2 overrun.
- **Last launch.** In a lane with a replacement (the rollout rounds), the last launch must fit after the successful chunks, the failed job at its bound and the next job's bound. Other lanes have no replacement (a failure is a STOP), so they need only the expected spend before the last job plus its bound.
- **Stage-A rounds** are sized to P14's 4.4 s smoke threshold: `63 × 256 × 4.4 / 3600 + 2 × 2.00 = 23.71`, giving 24.
- **Stage-B rounds** reserve `R_B(c)` (§5): `c = c_B` for round 1 and `1.15 × c_meas` for rounds 2 and 3 (the user's ruling of 2026-12-11, Calls). Round 1's lane `b-r9`, reserved at `c_B` = 62.65, ran out at its last chunk (measured 68.49) and was extended under that ruling.
- **Search gate and final lanes** (the user's ruling of 2026-12-10, Calls) are sized by the last-launch rule at 90 CPU-s per search run (measured: 72.9 on `a1-gate`'s 11 completed chunks, 73.1 on `base-search`) and the 3,600 s chunk bound of 8.67: gate `31 × 8 × 90 / 3600 + 8.67 = 14.87`, giving 16; final `63 × 8 × 90 / 3600 + 8.67 = 21.27`, giving 22. `base-search`, already played, stays 7.5 at its 780 s.

| Lane | Expected | Max |
|---|---:|---:|
| Before `G_RUN`: `boss-check`; `pre-gated` (Task 5 `--run-policy-pg`, Task 6 `--run-policy-v4`, Task 7 `--run-policy-pg` on the legacy route), serial; `native-qual` (4 jobs, serial) | 0.2 + 0.6 + 0.3 | 2.5 + 6 + 4 = 12.5 |
| `t3b-tests` (conditional, `--run-policy-repair`) | 0.2 | 5 |
| `checks` at `G_RUN`: 5 selectors, serial | 1.5 | 6 |
| `r0-sel`; `base-search`; `smoke-a` | 0.4; 5.1; 0.6 | 1.5; 7.5; 4 |
| `boss-init`: write and selection (conditional) | 0.6 | 2.5 |
| Stage-A rollout rounds (7: shared round 9, then 3 per arm) | 7 × 17.1 = 119.7 | 7 × 24 = 168 |
| Stage-A updates (8); selections (8) | 4; 4 | 8 × 4 = 32; 8 × 1.5 = 12 |
| Stage-A gate arms (2) | 10.2 | 2 × 16 = 32 |
| **Stage A (without conditional lanes)** | **≈ 147** | **275.5** |
| Continuation: 4 rounds, 4 updates, 4 selections, 1 gate arm | 77.5 | 96 + 16 + 6 + 16 = 134 |
| `final-512` candidate; baseline if admitted | 9.8; 9.8 | 22; 22 |
| B smoke | 4.9 | 11 |
| B round (3) | 157 at `c_B` = 69 | `R_B(c_B)` = 173.4 at 69, `T_B` 4,500 |
| B per-round update and diagnostic (3); gate arm | 3 × 0.8; 5.1 | 3 × 4 = 12; 16 (RS-C1's 19.5 in all, 28 after the 2026-12-10 ruling) |

**Every branch** (core-h; "max" is the sum of the admitted reservations, plus 7.5 if the conditional lanes run). The figures are first-attempt totals: one booking per arm, at the 2026-12-10 ruling's reservations.

- **Carried separately: the failed first `a1-gate` attempt** (Calls, 2026-12-10). Its lane reserved 7.5 core-h, released when the reopened attempt closes it. From then on it commits only its reconciled spend, 7,774 CPU-s (2.16 core-h). The resumed path's `a1-gate-2` is the A1 gate arm counted in the table.

| Branch | Expected | Max admitted |
|---|---:|---:|
| An A pass, continuation, paired `final-512` | 147 + 77.5 + 19.6 = **244** | 275.5 + 134 + 44 = **453.5** |
| An A pass, `final-512` candidate only | 234 | 431.5 |
| Two A FAILs, B fully funded, paired `final-512` | 147 + 4.9 + 471 + 2.4 + 5.1 + 19.6 = **650** | ≤ 700, enforced by the funded-path checks and the ledger |
| Two A FAILs, B unfunded (a budget STOP, no `final-512`) | 152 | 286.5 |
| Two A FAILs, short B after round 1 or 2, gate and `final-512` (paired if admitted) | ≈ 335 or ≈ 493 | ≤ 700 |
| Any STOP | spend to the STOP | ≤ 700, or the measured overrun under RS-C2 |
| Contingency: a fresh gated lane after a `pre-gated` or `checks` lane exhausts its reservation (§8) | its selectors' spend | adds up to that lane's reservation to the branch max above, still under the 700 cap |

**Stage-B threshold.** With RS-C1's figures and the 2026-12-10 ruling's `F` = 38, the round-1 check passes for `R_B ≤ (700 − reconciled − 3 × 4 − 38) / 3`.
These cutoffs assume the smoke gives `T_B` = 4,500 s; a longer `T_B` lowers them.
- At the decision-basis reconciled spend of about 152, that is `R_B ≤ 166`. The last-launch term binds, so `c_B ≤ 65.6 s` per run (72.9 with C1's raise to 750).
- At the measured gym-1.2.9 stage-A rate (reconciled about 102), `R_B ≤ 182.7`. The 10% term binds, so `c_B ≤ 72.9`.

The re-baseline measured 69 s, so a B STOP is a real possibility, as #4a anticipates. The 90 s abandon rule is separate from the cap.

### 9. Results and beads

- **The results doc.** `docs/neural-run-search.md`, aggregates only. It covers:
  - the prerequisites and their PRs;
  - the boss-row verdict;
  - the smoke, determinism and per-arm round tables;
  - every gate's criteria with raw counts;
  - B, or its absence;
  - `final-512`, one or two arms;
  - the budget, expected / reserved / reconciled per lane;
  - **every `selection-256` query** in M1, with the prior uses of the panel and of `final-512`.
- **Caveats.**
  - RNG-001 and TIME-001; simulator only.
  - The #2c wording on reused-panel statistics.
  - Rule D UNCONFIRMED.
  - Stale floor and win heads, and PG-stale Champ and Collector rows.
  - A B result is reported as "this search-in-the-loop configuration passed or failed", not as an isolated matched-combat effect: B also differs in rounds, sample size and possibly return.
  - "0 fault censors in 4,096" refers to `stage2-r40` only.
- **Beads.**
  - Close 1wl, 5hx and mcl with their PRs.
  - Close xxc.2 with the spec and plan PR, xxc.3 with the prerequisite PRs, xxc.4 with the check, xxc.5 with the smoke, xxc.6 with the rounds and xxc.7 with the doc. Then close the epic with the doc and the ledger `~/scratch/spire-learn/ledgers/2026-12-07-run-search/`.
  - File a P3 bead, "native gym-1.2.9 combat-checkpoint acceptance".

## Contradictions between the decision and the code

1. **Anchor.** The decision's anchor is a round-8 policy whose recorded reference is gym-1.2.4's, but the PG entry requires a round-0 reference. Resolved by `PG_REFERENCES`; the historical route is kept (§1, N1).
2. **Holds.** One shared hold cannot be lifted for M1's paths only. Resolved by per-trainer holds (§1).
3. **Native outputs.** These are unloadable under a receipt-only epoch, and any summary-local or caller-supplied evidence would be self-authorizing. Resolved by admission tied to host job records and the read-only registry (§1).
4. **A2's bonus.** Fight rows carry no decision order. Resolved by play-time counters with `settled_before` boundaries (§3).
5. **The gate.** No gate pairs two search arms that play different policies. Resolved by RUN-SEARCH and RUN-SEARCH-FINAL, with a dedicated dispatch (§6).
6. **GPU.** The GPU is allowed but `PgConfig` is CPU-only. Ruled, #5b.
7. **The "emerald-shaped" premise.** It holds for PG only; imitation trained the rows (§2).
8. **`final-512`.** Pairing needs two arms. Ruled, #4c.
9. **#4a's 13 and 12 core-h.** These are below what the hard per-job bounds need. Ruled, RS-C1: use 19.5 and 12.5.
10. **The runner manifests no outputs, and its final manifest alone does not prove success.** Its own success contract adds process exit 0 and no `manifest-post.json`. Both are recorded host-side, and outputs are digested from the job's own directory (§1).
11. **The runner's timeout is not an upper bound on spend.** It applies to `docker wait`, and cleanup can add about 120 s more, or fail and leave an orphan. Ruled, RS-C2: a conditional accounting bound (§8).
12. **A registry under `artifacts/development/neural-combat` could be mounted writable.** An output equal to the tree's root is allowed by `_output_path`. The registry therefore lives in `artifacts/development/run-search-registry/` (§1).
13. **The legacy PG route.** Gym-1.2.4 callers and the existing gated PG test use `--rollouts`. That route, and the historical policy-load branch, are kept outside registry epochs (N1).
14. **Gated selectors dispatch only as a sole argument.** `gated_tests_entry.py` runs a native selector only when it is the one argument. The supervisor renders selectors that way (§8, I7).
15. **The stage-2 PG config pins 16,384 runs.** The 8-run qualification needs its own pinned config (§1, I7).

## Risks

- **Stage B may not be funded.** At the decision-basis stage-A spend it needs `c_B` ≤ 68.3 s per run (at `T_B` 4,500); 69 s was measured in the re-baseline. This is a real possibility (#4a). Stage A's measured rate makes it likelier to fit.
- **A2 may chase elites that S1 then loses.** The Act 1 boss and floors criteria catch that.
- **Stage-B round acceptance is only a diagnostic** (#1b). A bad round carries forward, bounded by the KL term.
- **A timed-out chunk is charged its full bound.** If timeouts are too tight, a deterministic replay times out again and STOPs.
- **The cap is conditional (RS-C2).** A Docker failure during cleanup can overrun a job's bound. The overrun is charged as measured, and the cap is then treated as reached.

## Out of scope

- RS-256 and the Baalorlord panels (`dlm`, `dj9`), and M0 step 2.
- Combat training and native combat checkpoints.
- A GPU path.
- `spire-5ir`.
- Any change to AGENTS.md or README rules text.

## Calls

**Ruled (Fable, Addendum 2).**

| Earlier | Ruling |
|---|---|
| P4 (boss-row init) | #5a: only a confirmed-untrained, correctly mapped row; a mapping defect or missing input is a STOP; it must pass one S1 selection against the import |
| P5 (shared round 9) | #5b: accepted |
| P6 (stalled arm) | #1a: all 4 rounds are played; the last accepted policy is the candidate; no accepted round is "FAIL, no candidate" |
| P8 (continuation) | #1c: p < 0.025 against the pinned candidate; a continuation fail or no candidate leaves the stage-A result |
| P9 (no B continuation) | #1f: a pass is a recommendation; more rounds need a new budget |
| P10 (`final-512`) | #4b, #4c: once per policy on every non-STOP ending; the candidate is reserved; the baseline is played when funded |
| P12 (CPU only) | #5b: accepted |
| P14 (B projection, part) | #4a: the all-or-nothing funded-path check before each B round; #5c: the 2% rule |
| Primary test | #2a: floor signs, ties dropped, no Heart tiebreak. #2b: the censor STOP. #2c: the wording |
| Eligibility | #3: the public map node; frozen as `floors+wins-v1` |
| Stage-B rounds | #1b: no rejection; round 3 is the candidate; S1 selection is a diagnostic |

**Ruled (controller, `~/scratch/spire-learn/run-search/rulings.md`).**

| Ruling | Effect |
|---|---|
| RS-C1 | Stage B's update, diagnostic and gate reserve is 19.5 core-h and its final candidate reserve 12.5, not #4a's 13 and 12 (§5, §8) |
| RS-C2 | The conditional accounting bound `cpus × (timeout + 300 s)`: kill by ID at the deadline, orphans hold their slot and exposure until absence is proven, an explicit HALT clear, and overruns charged as measured, after which the cap is reached (§8) |
| RS-C3 | The charge is measured cgroup CPU plus the unobserved tail × quota whenever the poll evidence is reliable; elapsed × quota only as the fallback; uncertain removals run to confirmed absence; overruns kept; RS-C2's exposure, deadline and HALT unchanged (§8) |

**Ruled (user, 2026-12-10): the search chunk timeout.**

- **What happened.** At Task 13 the first step, `t13.a1.gate-arm` (lane `a1-gate`, 32 × 8 search selection chunks of A1's round-12 policy), recorded exit 1: job `a1-gate.c-007.a1` timed out at the 780 s search-chunk timeout. It was not a hang. One run was still playing in Act 2 under search: the trained policy goes deeper than the import the timeout was sized from (re-baseline max 301 s). The completed chunks took 91–346 s; c-007 ran to 781 s. The supervisor wrote HALT; the lane stayed open (7.5 core-h, 7,774 CPU-s reconciled), and M1 held.
- **The ruling.** Raise the search selection and final chunk timeout to 3,600 s (bound 8.67 core-h) and resume. Gate lanes reserve 16 and final lanes 22 core-h, by the last-launch rule at 90 CPU-s per search run (measured 72.9 on `a1-gate`'s 11 completed chunks, 73.1 on `base-search`); `F` follows (38) and so do the stage-B funding checks (§5, §8). `base-search`, already played, keeps 7.5 core-h and its 780 s.
- **Unchanged.** Gate statistics, thresholds, alpha, panels, pins, every other timeout, reservation, stop rule, cap and seed. The gate had not been played.
- **Resuming.** `run_search_steps.py rule --step t13.a1.gate-arm --reason TEXT` records the ruling in M1's history. The step reopens as `t13.a1.gate-arm.r2` in the fresh lane `a1-gate-2`, as three phases of `run_search_steps.py reopen`, each safe to rerun after an interruption:
  - `open`, under the ledger lock: close `a1-gate` (releasing its unused reservation), clear the HALT with the ruling's reason (only a HALT of `a1-gate`'s failed job; any other HALT stays and is a STOP; a clear logged but not finished is completed), and admit `a1-gate-2` at 16;
  - `lane`: run `$G`'s `cpu_budget.py lane` on the same 32 jobs at 3,600 s, keeping its exit and JSON result in a durable receipt a rerun returns. The command exits with the receipt's exit, any validated supervisor lane exit 0–6, and prints one JSON document with the supervisor's nested result; only exit 1 can be ruled on, and 3, 4, 5 and 6 are holds in the step table. A per-attempt lock (`state/reopen/<step>.lane.lock`, non-blocking; a second caller is busy, exit 2) covers the receipt check, the child and the receipt's publication; the gated child inherits its descriptor, so the lock is held while that child lives even if its wrapper dies. The child's exit must be one of the supervisor's lane exits 0–6 and consistent with its own JSON lane result: exit 1 only for its report of a single job failure (exactly one job `failed`, the rest `success` or `not_started`, its `stop` naming that job's failure, HALT reported); exit 0 only with every job `success`, no `stop` and `halted` exactly `false` (the supervisor samples HALT after choosing its exit); exits 2 and 4 may come without a result only with empty stdout. An inconsistent exit (another code, exit 1 with empty, unparsable or contradictory stdout, a halted success, or exit 2 or 4 with non-empty stdout that is no report) is published normalized to exit 2 with the reason, so no rerun can surface it as 1. The receipt is read strictly (exactly its fields, this attempt, this argv, the same consistency check); an invalid one is exit 2. Without a receipt, it continues only on a proven all-success completion: the lane's full job set succeeded with no HALT since the lane started and none present (0). Anything else, any failure included, is an unrulable hold (exit 2); a failure is rulable only through a receipt recording exit 1, and an unexpected crash anywhere in the `reopen` command, its root binding included, is exit 2;
  - `close`: close `a1-gate-2`.

  The arm is admitted from `a1-gate-2`'s jobs alone. The amended generator runs from the main checkout; `$G` stays at `G_RUN`, and every container and admission command still calls `$G`'s scripts. `init`, `next`, `rule` and `reopen` confirm that the history's root is the ledger header's checkout and that it is clean at `G_RUN` (read-only git queries) before emitting or running anything; on drift M1 holds. `record` stays available: completed steps replay from the configs pinned at `G_RUN` (git objects), not the working tree. One lock serializes every history writer.

**Ruled (user, 2026-12-11): the exhausted stage-B round.**

- **What happened.** Step `t15.b.r9.rollouts` (lane `b-r9`, 32 chunks of 256 search runs and the spare `c-032`, `T_B` 4,200 s) recorded exit 3. Its reservation, 158.115307 core-h, was `R_B` at the smoke's `c_B` of 62.65 CPU-s per run; the chunks ran at 68.49. After 31 successful chunks (151.0 core-h reconciled) the last chunk's bound (36,000 CPU-s, 10 core-h) no longer fit: `b-r9.c-031.a1` was refused unregistered, the supervisor wrote HALT ("lane b-r9 is at its reservation: job b-r9.c-031.a1 (bound 36000 CPU-s) no longer fits after the lane's reconciled spend") and M1 held.
- **The ruling.** Extend the round and continue stage B, with the least new surface. One logged ledger action raises `b-r9`'s reservation to its reconciled spend plus the bounds of the unplayed chunk(s) and of the spare (so the one-replacement rule still holds), rounded up to 1e-6 core-h: 170.990285 on the ledger as it stands. Then the HALT is cleared with the ruling's reason, only the unplayed chunk(s) play in `b-r9` (the spare available as the spec had it), and the lane closes; `admit-batch` takes all 32 jobs of `b-r9`, one lane per batch, and the plan goes on to the B update. Rounds 2 and 3 use `c = 1.15 × c_meas` in `R_B` and in the funding check (§5, §8); C1 still applies.
- **Unchanged.** Timeouts, stop rules (164 censored, the 90 CPU-s abandon test, over the whole lane), gate, alpha, seeds, configs, round 1's `c_B`, every other reservation and the cap.
- **Resuming.** `run_search_steps.py rule --step t15.b.r9.rollouts --reason TEXT` accepts only a stage-B rollout lane step held at exit 3 of its `lane` command whose ledger shows that lane's exhaustion alone: the lane open; every booked job a successful, reconciled chunk of its schedule and the spare unplayed; the HALT, and the only halt since the lane's admission (with no clear or amendment since), the exhaustion stop of its first unplayed chunk. It records the extension with the ruling (the unplayed chunks, the old and new reservation, the reconciled spend, the HALT reason). The step reopens as `t15.b.r9.rollouts.x2` in the same lane, as Task 13a's three `reopen` phases: `open`, under the ledger lock, amends the reservation (the lane record's `reservation_core_h` and an `amend_lane_reservation` log event in one ledger commit, only on the ledger the ruling was granted on and within the cap; a cap refusal is exit 4) and clears the HALT (finishing an interrupted clear); `lane` plays the unplayed chunks and the spare under 13a's lock and receipt, where exit 0 also covers one failure replaced by the spare; `close` closes `b-r9`. `G_RUN`'s `cpu_budget.py` reads the lane record, never the log, so its status, lane and close-lane run on the amended ledger unchanged (tested on an export of `G_RUN`). Any nonzero exit of the extension is a STOP.

**Proposed (controller calls).**

| # | Call | Cost if wrong |
|---|---|---|
| P1 | Truncation masks the whole fault-censored run, with a validated boundary record and no bootstrap (§1) | A slight bias against runs that hit Gym capacity limits; the run share is bounded by 2%, though the row share can be larger |
| P2 | Combat checkpoints stay receipt-only (§1) | A later combat plan adds native acceptance (a new bead) |
| P3 | Native trust: admission only of a host-recorded job's designated output bytes under the runner's full success contract, with globally unique job IDs; one canonical registry outside every writable mount, rechecked against host job records at the gates; a separate `scope` (default production) bound to the job's kind and expected inputs and enforced at every consumer; one verified byte snapshot for the caller pin and torch (§1) | One admission step per batch, policy and arm; a lost registry or job record fails closed |
| P7 | The ordinal rounds (§4) | None found |
| P11 | The determinism replay: an S1 floor or outcome difference is a STOP (§6) | A spurious stop |
| P13 | The repository supervisor is the only launch path, from the first run, with the RS-C2 semantics: close at 0 only on positive proof of no launch, re-adopt live pre-manifest runners, and charge unproven removals up to confirmed absence (§8) | Two small PRs; an ambiguous restart waits on the controller |
| P14 | The stage-A smoke STOPs above 4.4 s per run; stage-A round lanes reserve 24 core-h to cover it with a failed job and the next job at their bounds (§4, §8) | Up to 35 more core-h of reserved exposure in stage A (55 with the continuation); it does not change the stage-B funding, which uses reconciled spend |
| P15 | Stage A also STOPs at the 328th censored run in admitted chunks and their chosen replacements (§1) | It only brings the loader's refusal forward |
| P16 | `boss-init` failing its S1 selection pair is a STOP (§2) | It waits on the user |
| P17 | The job timeouts in §8, with bounds of `cpus × (timeout + 300 s)`; lane reservations sized by the last-launch rule; the rendered commands rehearsed against the real parsers (§1, §8) | A too-tight timeout STOPs a deterministic replay |
| P18 | If every gate fails and the two A candidates tie on gate mean floors, the `final-512` candidate is A1 | Negligible |
