# RUN-SEARCH M1: run-policy PG arms, design (2026-12-07, revision 2)

## Authority

- **The decision.** `~/scratch/spire-learn/decisions/2026-12-07-next-steps-fable.md`, with Addendum 1 and Addendum 2. The user delegated the decision to Fable and approved the 700 core-h cap. Addendum 2 overrides Addendum 1, which overrides the original decision.
- **Fixed requirements.** The following are taken as written: the arms, numbers, gate thresholds, budget, abandon rules, both "decisions made on your behalf" tables, and Addendum 2's rulings. Items Addendum 2 decides are marked **Ruled (Fable, Addendum 2, #n)**.
- **Controller calls.** Choices the decision leaves open are marked **Proposed (controller call)**, with the cost if wrong. Both kinds are collected at the end.
- **Review.** Revision 2 answers the Codex review `~/scratch/spire-learn/reviews/run-search-plan-codex.md` (C1–C2, I1–I8, M1–M2).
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

**mcl: the PG reference, native admission and verified-byte loading** (P3 revised per C1).
- **PG reference.** `PG_REFERENCES = {"gym-1.2.9": PSHA}`. In an epoch with an entry:
  - `--reference` must have that SHA, whatever its recorded round;
  - the first parent is the reference itself, or the admitted `boss-init`;
  - every later parent records `parents.reference_summary_sha256 == PSHA`;
  - `parent_round < --round`.

  Without an entry, the round-0 rule is unchanged.
- **The registry: an independent, controller-owned admission record.**
  - **Where.** `artifacts/development/neural-combat/native-registry/gym-1.2.9.jsonl`, written only on the host by `scripts/neural/native_registry.py` (stdlib), under a stable lock file `gym-1.2.9.lock`.
  - **Entry shape.** Each entry is one JSON line: `{seq, prev_sha256 (a hash chain over the previous line's bytes), kind, ...}`.
  - **Read-only in the runtime.** The runtime mounts the gated root read-only, and the registry is never inside a runner output. The guard refuses a registry path that is writable, under `SPIRE_LEARN_RUNNER_OUTPUT`, a symlink, or not a regular file, whenever it runs inside the runner.
  - **Entry kinds.**
    - `rollout-batch` (§3).
    - `run-policy`: `path` (repository-relative), `summary_sha256`, `config_sha256`, `vocab_sha256`, `checkpoint_sha256`, `rules_epoch`, `writer` (`run_policy_pg_entry` or `boss_row_init`), `runner` (container name, `manifest_sha256`, `final_manifest_sha256`, exit 0, learner revision, `dirty: false`, `learner_changed: false`), `parent_summary_sha256`, `reference_summary_sha256`, `inputs` (`batch_seq` and `batch_sha256`, PG config SHA, reward variant), `depth`.
  - **Admission.** `native_registry.py admit-policy`, a host-side controller step, recomputes every hash from disk and reads the runner manifests. It requires:
    - the learner revision is `G_RUN` and clean;
    - the parent is the pinned import or an admitted entry;
    - the reference is `PSHA`;
    - the inputs match an admitted batch;
    - `depth` is the parent's + 1, at most 32.

    It then appends.
  - **Order.** No rollout, selection or update reads a policy before its admission line exists.
- **The shared guard.** `require_loadable("run-policy", path, expected_epoch="gym-1.2.9", ...)` accepts a pinned import as before, or a path with an admitted registry entry that passes all of these:
  - **The chain.** The registry's hash chain verifies from line 1.
  - **The path.** It is repository-relative, with no `..`, no symlink in any component under the root, and no `.partial-` component.
  - **The files.** Each is a regular file whose recomputed SHA equals the registry's.
  - **The lineage.** The parent chain resolves through admitted entries to the pinned import, without a cycle, at depth ≤ 32.
  - **The purpose.** `resume` is refused.

  The summary's own `native` block is descriptive only; trust comes from the registry. Combat checkpoints stay receipt-only (P2).
- **Verified-byte loading.**
  - `read_verified_run_policy(path, *, expected_epoch) -> VerifiedPolicyFiles` reads each file once, checks its digest against the receipt or the registry, and returns the bytes. This happens before torch is imported.
  - `_load_run_policy` and `stage2_summary` parse JSON, TOML and `torch.load(io.BytesIO(...))` only from those bytes.
- **Publication.**
  - The saver owns its destination.
  - `save_run_policy_v4` builds in `<output>.partial-<pid>`, fsyncs, makes a no-replace rename and fsyncs the parent. This is the shared `publish_directory`, which the importer's `_build` reuses with its receipt step.
  - In a receipt-only epoch the saver refuses to write without a `native` block. That is a write-side guard only.

**Lifting the hold.** After all prerequisites, and after a gated integration test proves PG → admission → Stage2 load under a test-scoped hold override, `TRAINING_HOLDS["pg"]` becomes empty. The other three keys stay held.

### 2. Champ and Collector act-boss rows (I5; Ruled, #5a)

**The feature.**
- The live boss is read from `context.map_boss`. It becomes `RunStateRecord.boss`, which `encode()` turns into `boss_ids`. That feeds the `RunPolicy.bosses` embedding (64 wide), then `boss_norm`, then the state encoding.
- The imported boss table is: `awakened_one, boss_unknown, bronze_automaton, champ, collector, corrupt_heart, donu_and_deca, guardian, hexaghost, slime_boss, time_eater`.

**Evidence of exposure.** The training record anchors it.
- The round-0 summary `dbb87369…` records `hashes.expert_dataset_sha256 = 50a4515b…` and the expert path `run-decisions/expert-v2/ironclad.jsonl`. The stage-1 v3 summary `3dd40923…` records the same dataset hash.
- Its train-split Act 2 rows are: Automaton 2,433, Champ 2,266, Collector 2,499. The reviewer independently reproduced these counts.
- The rows were therefore imitation-trained in stage 1 and round 0. They received no PG gradient in rounds 1–8, and AdamW's decoupled weight decay shrank them slightly, so they are not exactly their round-0 values.
- **Expected verdict: TRAINED.**

**The check (`boss_rows_check.py`).** Outcomes are TRAINED, UNTRAINED and STOP.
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

**On UNTRAINED (Ruled, #5a).** Only a confirmed-untrained, correctly mapped row is changed.
- **The edit.** The row is set to a copy of the `bronze_automaton` row, and every other tensor is bit-identical.
- **The output.** `boss-init` is written by `boss_row_init`, admitted in the registry with parent and reference `PSHA`, and recorded at `round = 8`.
- **Its own check.** It must then pass one S1 `selection-256` pair against the import: `pair --gate S2-ROUND --b-sha PSHA`, refusing a significant loss. **Proposed (controller call, P16):** a refusal is a STOP.
- **What it changes.** It replaces only the start policy, for all arms including B. The KL anchor and the gate baseline stay `PSHA`.
- **Budget.** Its selection lane is reserved, even though no initialisation is expected.

### 3. Reward variants and rollout batches

**Eligibility (Ruled, #3; frozen as `floors+wins-v1`).**
- A fight counts only when its outcome is `victory`.
- Its public map node, recorded in the fight row's `kind` by `_fight_kind` at the first combat decision, gives the bonus:
  - **Boss node, +10:** act bosses, both Act 3 boss fights, the Heart.
  - **Elite node, +2:** burning elites, Shield and Spear.
- Any other node, an escape or a censored fight earns nothing.

**Counters (typed, monotone; I6).**
- **Run rows** gain `elites_won` and `bosses_won`, as ints.
- **Decision rows.** Every `policy_decisions.jsonl` row, virtual rows included, gains `elites_won_before` and `bosses_won_before`.
- **When they move.** The counters are incremented in `finish_fight`, which runs before the next non-combat row is written. A terminal fight (a run ending in a victory) is finished on termination.
- **Loader checks.** Within each run, in decision order:
  - the counters are ints ≥ 0 and non-decreasing;
  - the last value is ≤ the run total;
  - the totals equal that run's `fights.jsonl` victory counts by `kind`.
- **The return.** `G_t = (episode_return − return_before) + e·(elites_won − elites_won_before) + b·(bosses_won − bosses_won_before)`.
  - `REWARD_VARIANTS = {"floors": (0, 0), "floors+wins-v1": (2.0, 10.0)}`.
  - Under `floors` the counters are not read, and the targets equal today's. The test compares targets, not file digests, because new rows carry extra fields.
- **Lineage.** The variant is recorded in provenance. A parent's recorded variant must equal the config's. Only the two verified base roles, `PSHA` and the admitted `boss-init`, carry no variant.
- **Shared round 9 (Ruled, #5b).** A1 and A2 update from one immutable round-9 batch: the reward is loader-only, and the behaviour inputs are identical.

**Rollout batches (admission; I6).** `native_registry.py admit-batch` records a `rollout-batch` entry. It verifies, on the host:
- **The explicit chunk list.** The scheduled index ranges plus any replacement chunk, with the replaced chunk named and excluded.
- **Runner and build.** For each chunk, the runner's `manifest-final.json` shows exit 0 and `learner_changed: false`, with the learner revision `G_RUN` and clean, and the Gym revision is the pinned one.
- **The chunk itself.**
  - the summary is complete;
  - panel `stage2-train`, round `k`, replica 200;
  - `run_seeds` equal `stage2_train_seed("ironclad", k, i)` for exactly its indices;
  - `stage2.policy_summary_sha256` is the parent SHA, and `sample` is true;
  - `checkpoint.sha256 == S1CK`.
- **Search identity.** Either no `search_*` key at all, or all six `SEARCH_PROVENANCE` keys equal to the frozen teacher identity, pinned from the stage-B smoke and checked against `SCFG`.
- **The stream.** Run rows are complete and unique, and every decision and fight row is owned by a run of its chunk. The counters reconcile, as above.
- **What is recorded.** The SHA-256 of `summary.json`, `runs.jsonl`, `fights.jsonl` and `policy_decisions.jsonl` for each chunk.

The PG entry takes `--batch SEQ`. The loader rereads exactly those files and refuses any digest change. A batch must have a single learner revision.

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

  **Proposed (controller call, P14):** the smoke STOPs if its counted CPU-s per run exceed 4.4, the basis of the 19 core-h round reservation. It STOPs at 6 of 256 censored runs (Ruled, #5c).
- **Round acceptance.** This is the existing `stage2-round` rule: refuse on a significant loss (p < 0.05) against the last accepted policy or against the import, and STOP on a censor margin of 3 or more. For M1 the candidate is pinned too: `--candidate-sha` and `--candidate-round` (I7). All 4 rounds are played (#1a).
- **Faults.** A chunk that faults with a non-censor fault, or times out, is replaced once, by chunk 64 of that round. A second such fault in a round is a STOP. Failed and replaced work is charged.

### 5. Stage B

- **Entry.** Only after both A arms FAIL (#1d). The return follows #1e. The config is pre-committed in both variants, so choosing one does not change the revision.
- **Smoke.** One 256-run chunk at round 61, with the search flags, from the start policy. It measures `c_B` (counted CPU-s per run) and `w_B` (chunk wall time).
- **Abandon.** `c_B` > 90 abandons B, as does a cumulative counted CPU-s per completed run > 90 at any later chunk boundary. The smoke stops at 6 censored runs; a round stops at its 164th.
- **Funded-path check** (Ruled, #4a; see §8 for the reservations). Before round 1, this must hold: reconciled spend + 3 × the round reservation at `c_B` + the remaining B non-rollout reservations + the `final-512` candidate reservation ≤ 700. Otherwise STOP before B, report stage A, and ask the user. The check repeats before rounds 2 and 3 at the measured rate. If it fails there, B ends, and its last round goes to the gate labelled "short B".
- **Rounds.** These chain with no rejection (#1b). Each round's S1-only `selection-256` arm is played and reported as a flagged diagnostic. The candidate is round 3, or the short-B round.
- **Gate.** p < 0.05. A pass is a recommendation (#1f), and gets no continuation inside M1.

### 6. Gate RUN-SEARCH

**Mode.** `run_gates.py pair --gate RUN-SEARCH`, with pins:
- `--checkpoint`;
- `--a-policy-sha`;
- `--b-policy-sha`;
- `--search-config-sha`;
- `--alpha`, which accepts only `0.025` or `0.05`.

It has its own dispatch path (I7). `_refuse_search` is skipped only for the two new modes. The both-arms search check is a new function, and BOSS-SEARCH's `_check_search` and every historical gate keep their behaviour.

**Inputs and completeness (I3).** For each arm and each chunk:
- **Runner.** The runner's `manifest-final.json` shows exit 0 and `learner_changed: false`. The gate records the SHA-256 of the summary, `runs.jsonl` and `fights.jsonl`.
- **Runs.** `aggregates.runs` equals the `runs.jsonl` count. Run IDs are unique across the arm. The indices and seeds are exactly the scheduled `selection-256` panel. `act_reached` is an int from 1 to 4.
- **Fights.**
  - every `case_id` is unique and matches `<run_id>/fight-NNN`;
  - every fight row's `run_id` and `run` index are owned by its chunk;
  - each run's fight-row count equals its `fights`, and its outcome histogram equals its `fight_outcomes`;
  - outcomes are in {`victory`, `death`, `escaped`, `censored`}.
- **Shared identity.** Every stage-3 precondition (`_check_stage3_pair`) applies. Only `stage2.policy_summary_sha256` and `policy_round` may differ. Both arms carry identical search provenance, with `SCFG` and kinds `["elite", "boss"]`, and `search_fights` on every run row.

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

**`RUN-SEARCH-FINAL`.** The same checks and report on `final-512` (512 runs, `S2_FINAL_SEED = 2026120301`, no alpha). It is report-only: PASS unless STOP. With only the candidate arm (#4c), a one-arm summary is written instead.

**Uses.**

| Test | Candidate | Baseline | alpha |
|---|---|---|---|
| A1, A2 | the arm's last accepted policy (#1a) | `base-search` (`PSHA`) | 0.025 |
| Continuation | its last accepted policy | the stage-A passing candidate's gate arm, pinned by path and SHA | 0.025 (#1c) |
| B | round 3, or the short-B round | `base-search` | 0.05 |

**Determinism replay** (Proposed, controller call, P11, scoped per M1). The budgeted baseline arms at `G_RUN` (`r0-sel` and `base-search`) are joined to the re-baseline arms at `0fc27ef` on the complete set of (index, seed) pairs. For each pair it compares `floors_reached`, `terminal_reason` and the censor fields. It is a floor and outcome replay across learner revisions on one Gym build, narrower than the re-pin projection.
- `r0-sel`: any difference is a STOP.
- `base-search`: differences are reported only.

### 7. GPU

None. PG updates run on CPU (Ruled, #5b; the decision allows the CPU fallback).

### 8. Budget enforcement (C2, I8)

**The hard bound.** No job runs except through the supervisor, from Task 1 onward.
- **A job's bound.** `cpus × (timeout + 120 s)`. The runner's outer timeout removes the container, and `--cpus` caps its CPU rate, so this bounds the job's spend whether or not the monitor works.
- **The global invariant.** At every job start, under the lock: `Σ reconciled charges + Σ running bounds + new bound ≤ 700`, and at most 2 jobs are running.
- **The lane rule.** A job starts only if `lane reconciled + lane running bounds + new bound ≤ lane reservation`. A lane may run 2 jobs only while that holds, so it throttles itself to 1 near its reservation.
- **Lane admission.** `committed = Σ closed lanes' reconciled spend + Σ open lanes' max(reservation, reconciled + running bounds)`. A lane is admitted only if `committed + its reservation ≤ 700`. A lane's reservation is released only after every job is reconciled and its container confirmed gone.

**Ownership.** The supervisor registers each job before launch: `lane`, `job_id`, a fresh output directory, `cpus`, `timeout`, start time and command.
- The container name is read from that directory's `manifest.json`.
- A missing or late manifest, or a name that is not the job's, charges the full bound.
- Replacement and parity chunks have their own job IDs and directories, never a shared glob.
- Failed and replaced jobs are charged.

**Charges** (T6-C1, capped at the job's bound):
- finished, polled: the last poll plus the tail × cpus;
- finished, unpolled: elapsed × cpus, from the runner manifests;
- no `manifest-final.json`: the full bound.

**The monitor.** It polls the cgroup `cpu.stat` every 5 s and persists every poll in the ledger.
- A failed read of a running owned container, or a failed `docker kill` at a lane's reservation, writes `HALT`. The supervisor then schedules nothing until the user clears it.
- On a restart, the supervisor re-adopts running containers and reconciles finished ones from their manifests.

**State.**
- `~/scratch/spire-learn/run-search/budget.json`, replaced atomically (temporary file, fsync, `os.replace`, fsync of the directory).
- It is written only while holding `flock` on a separate, stable `budget.lock`.

**Proposed (controller call, P13):** this is promoted into the repo as `scripts/neural/cpu_budget.py`, tested on the host, with a full command-path rehearsal against a fake runner at a 1 core-h cap.

**Job timeouts** (Proposed, controller call, P17). They are set from the re-baseline's measured chunk walls, and the B rollout timeout from the B smoke.

| Job | cpus | Timeout (s) | Bound (core-h) | Basis |
|---|---:|---:|---:|---|
| S1 selection chunk (8 runs) | 8 | 180 | 0.67 | max measured wall 8 s |
| S1 rollout chunk (256 runs) | 8 | 600 | 1.60 | max 74 s |
| Search selection or final chunk (8 runs) | 8 | 900 | 2.27 | max 301 s |
| Search rollout chunk (256 runs) | 8 | `ceil(2 × w_B / 300) × 300`; 4,500 for the smoke | 10.3 at 4,500 s | B smoke wall |
| PG update | 8 | 1,200 (A), 900 (B) | 2.93 / 2.27 | 337–411 s measured |
| Gated selector | 4 | 3,600 | 4.13 | re-pin |
| Boss check | 2 | 3,600 | 2.07 | — |

**Reservations** (core-h). "Expected" uses the decision's bases: 3.75 s per S1 rollout run, 69 s per search run and ≤ 6.9 s per S1 selection run. Measured gym-1.2.9 rates are lower (2.2 s per S1 rollout run). "Max" is the admitted reservation, which is the most the ledger can let the lane spend.

| Lane | Expected | Max |
|---|---:|---:|
| `checks`: 4 gated selectors | 1.0 | 5.5 |
| `boss-check` | 0.2 | 2.5 |
| `boss-init` selection (reserved; expected unused) | 0 | 1.5 |
| `smoke-a`: chunk, update, admission, 8-run load | 0.6 | 4 |
| `r0-sel` | 0.4 | 1.5 |
| `base-search` | 5.1 | 7.5 |
| Stage-A rollouts: round 9 (shared, 64 chunks), then 6 more | 7 × 17.1 = 119.7 | 7 × 19 = 133 |
| Stage-A updates (8) | 4.0 | 8 × 3.5 = 28 |
| Stage-A selections (8) | 4.0 | 8 × 1.5 = 12 |
| Stage-A gate arms (2) | 9.8 | 2 × 7.5 = 15 |
| **Stage A** | **≈ 144** | **≈ 210** |
| Continuation: 4 rollouts, 4 updates, 4 selections, 1 gate arm | 68.4 + 2 + 2 + 4.9 = 77.3 | 76 + 14 + 6 + 7.5 = 103.5 |
| `final-512` candidate; baseline if admitted | 9.8; 9.8 | 12.5; 12.5 |
| B smoke | 4.9 | 10.5 (one job bound) |
| B rollout round (3) | 157 at `c_B` = 69 | `max(8192 × c_B × 1.1, 8192 × c_B + bound) / 3600` = 172.7 at 69 |
| B updates (3), diagnostic selections (3), gate arm | 1 + 1.5 + 4.9 = 7.4 | 7.5 + 4.5 + 7.5 = 19.5 |

**Every branch** (core-h; "max" is the sum of the admitted reservations).

| Branch | Expected | Max admitted |
|---|---:|---:|
| A: one or both arms pass, continuation, paired `final-512` | 144 + 77.3 + 19.6 = **241** | 210 + 103.5 + 25 = **339** |
| A: a pass, `final-512` candidate only (baseline not admitted) | 231 | 326 |
| A: both FAIL, B fully funded and played, paired `final-512` | 144 + 4.9 + 471 + 7.4 + 19.6 = **647** | bounded by the funded-path check, then ≤ 700 by the ledger |
| A: both FAIL, B not funded (STOP before round 1; budget STOP, no `final-512`) | 149 | 220.5 |
| A: both FAIL, short B (fails the check before round 2 or 3) | ≈ 335 or ≈ 490, plus the gate and final | ≤ 700 |
| Any lane or fault STOP | spend to the STOP | ≤ 700 |

**Funded-path threshold.** With these reservations, B non-rollout 19.5 plus the final candidate 12.5 is 32, against #4a's 13 + 12 = 25. The plan uses its own, larger figures; see contradiction 9.
- At Fable's central stage-A spend (149, smoke included), B is funded at `c_B` ≤ 69.1 s per run, against 70.0 with #4a's figures.
- At the measured gym-1.2.9 stage-A rate (about 2.2 s per run, so about 100 including the smoke), B is funded at `c_B` ≤ about 75.

The 90 s abandon rule is separate from the cap.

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

1. **Anchor.** The decision's anchor is round 8, with a gym-1.2.4 reference, but the PG entry requires a round-0 reference. Resolved by `PG_REFERENCES` (§1).
2. **Holds.** One shared hold cannot be lifted for M1's paths only. Resolved by per-trainer holds (§1).
3. **Native outputs.** Every PG output is unloadable under a receipt-only epoch, and a summary-local authorization would trust itself. Resolved by the registry (§1).
4. **A2's bonus.** Fight rows carry no decision order. Resolved by play-time counters (§3).
5. **The gate.** No gate pairs two search arms that play different policies. Resolved by RUN-SEARCH (§6).
6. **GPU.** The GPU is allowed, but `PgConfig` is CPU-only. Resolved by CPU (Ruled, #5b).
7. **The "emerald-shaped" premise.** It holds for PG only; imitation trained the rows. The check is pre-registered (§2).
8. **`final-512`.** It needs two arms for pairing. Ruled by #4c.
9. **New: #4a's funded-path constants.** 13 core-h (updates, diagnostics, gate arm) and 12 (the final candidate) are below the reservations the hard per-job bounds require (19.5 and 12.5). The plan uses the larger figures, which is stricter: if this check passes, #4a's passes. It lowers the B threshold by about 1 s per run. The controller should confirm, or rule that the 13 and 12 are minimums.
10. **New: the runner records no output digests.** Batch and gate inputs are bound to the runner's exit status and `learner_changed` flag, plus digests the registry and the gate compute themselves (§3, §6).

## Risks

- **Stage B may not be funded.** At Fable's central stage-A spend it needs `c_B` ≤ 69 s per run; 69 s was measured in the re-baseline. This is a real possibility (#4a). Stage A's measured rate makes it likelier to fit.
- **A2 may chase elites that S1 then loses.** The Act 1 boss and floors criteria catch that.
- **Stage-B round acceptance is only a diagnostic** (#1b). A bad round carries forward, bounded by the KL term.
- **A timed-out chunk is charged its full bound.** If timeouts are too tight, a deterministic replay times out again and STOPs.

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
| P10 (`final-512`) | #4b, #4c: once per policy on every non-STOP ending; candidate reserved; the baseline when funded |
| P12 (CPU only) | #5b: accepted |
| P14 (B projection, part) | #4a: the all-or-nothing funded-path check before each B round; #5c: the 2% rule |
| Primary test | #2a: floor signs, ties dropped, no Heart tiebreak. #2b: the censor STOP. #2c: the wording |
| Eligibility | #3: the public map node; frozen as `floors+wins-v1` |
| Stage-B rounds | #1b: no rejection; round 3 is the candidate; S1 selection is a diagnostic |

**Proposed (controller calls).**

| # | Call | Cost if wrong |
|---|---|---|
| P1 | Truncation masks the whole fault-censored run, with a validated boundary record and no bootstrap (§1) | A slight bias against runs that hit Gym capacity limits; the run share is bounded by 2%, though the row share can be larger |
| P2 | Combat checkpoints stay receipt-only (§1) | A later combat plan adds native acceptance (a new bead) |
| P3 | Native trust comes from the controller-owned, hash-chained registry, read-only in the runtime, plus verified-byte loading (§1) | An admission step per policy and batch; a lost registry fails closed |
| P7 | The ordinal rounds above (§4) | None found |
| P11 | The determinism replay: an S1 floor or outcome difference is a STOP (§6) | A spurious stop |
| P13 | The supervisor and ledger in the repo, as the launch authority from Task 1 (§8) | Two small PRs |
| P14 | The stage-A smoke STOPs above 4.4 s per run (§4) | An early stop the user lifts |
| P15 | Stage A also STOPs at the 328th censored run at chunk boundaries (§1) | It only brings the loader's refusal forward |
| P16 | `boss-init` failing its S1 selection pair is a STOP (§2) | It waits on the user |
| P17 | The job timeouts and bounds above, and the funded-path check using them (§8, contradiction 9) | B is about 1 s per run less likely to be funded; a too-tight timeout STOPs |
| P18 | If every gate fails and the two A candidates tie on gate mean floors, the `final-512` candidate is A1 | Negligible |
