# DISTILL-10X: distil the 10× search teacher into S1b on elite and boss fights, design (2026-12-14, revision 6)

## Authority

- **The decision.** `~/scratch/spire-learn/decisions/2026-12-14-interim-fable.md` (Fable, 2026-12-14). The user approved it on 2026-12-14:
  - **Q1.** Start, with the CPU ledger cap raised from 750 to 800 core-h.
  - **Q2.** The fine-tune may use the GPU in a window the user names. This design uses CPU only (fix-round ruling R-B, below), and the user is told.
  - **Q3.** The three-arm report panel discharges the search report owed from PG-LONG block 1.
  - **Q4.** PG stays closed.
- **Binding rules.** `AGENTS.md` (Ruling 2, simulator faults, public inputs only, no installs) and `docs/gym-repin.md` (epochs, receipt-only loading, historical gates keep their pins). Ruling V applies: every arm a gate compares shares one clean learner revision.
- **Review.** Revision 2 answers Sol's plan review `~/scratch/spire-learn/reviews/distill-10x-plan-sol-r1.md` (1 Critical, 9 Important, 2 Minor) under the coordinator's fix-round rulings R-A to R-I. The rulings apply the user's standing rules: measure the best case first, and use the least new surface.
  - **R-A.** Two milestones. M1 is headroom rule H only, planned in detail now. M2 runs only if H passes and gets its own plan.
  - **R-B.** CPU only.
  - **R-C.** H is exactly as approved.
  - **R-D.** The second ledger raise is exactly 750 → 800.
  - **R-E.** No automatic spares on M1's recording lanes.
  - **R-F.** Evidence contracts in M1's scope.
  - **R-G.** Disjoint smoke indices, and the actor and evidence boundaries.
  - **R-H.** M2 booking feasibility.
  - **R-I.** A smoke only, and the full-suite failure-ID comparison.
- **Review, round 2.** Revision 3 answers `~/scratch/spire-learn/reviews/distill-10x-plan-sol-r2.md` (1 Critical, 6 Important, 2 Minor). The coordinator ruled three points:
  - M2's design target is one code PR. It comes back for a smaller design at the review limit, or before it would need a third re-pin code PR (I6).
  - An operator check for `spire-5ir` runs before each runbook step (I5).
  - The controller stays as small as possible. It reuses `run_search_steps.bind_root` and the `pg_long` helpers, with parameters added where needed. A generator step that would only wrap one existing command is a printed runbook command instead.
- **Review, round 3.** Revision 4 answers `~/scratch/spire-learn/reviews/distill-10x-plan-sol-r3.md` (0 Critical, 2 Important, 1 Minor).
  - The runbook calls the controller through a shell function that expands `$HOME` and reads `G_1` at invocation.
  - PG-LONG's `check_failures` is unchanged; DISTILL-10X checks a closed lane's exact scheduled jobs itself.
  - The recipe evaluator's entry validation stays in `main`.
- **Revision 5 (2026-12-15).** After the H PASS, the "M2 outline" takes M1's measured costs ("Measured costs, revision 5"). Nothing else changes. The M2 plan is `docs/superpowers/plans/2026-12-15-distill-10x-m2.md`.
- **Revision 6 (2026-12-15).** It answers `~/scratch/spire-learn/reviews/distill-10x-m2-plan-sol-r1.md` under two rulings.
  - **User ruling.** The project cap rises from 205 to 240 core-h for M2. The approved single labelling reservation is kept, with no block scheme. Every booking is checked by the serial forecast in requirement 2, against 240 and against the ledger's 800 separately. The one-step potion escapes stay in the labels and are counted.
  - **Controller ruling R-M2-B.** There is no pre-merge rehearsal. Requirement 7 now asks for a post-merge smoke on disjoint indices. Any smoke failure is a STOP and becomes a fix PR. The production fine-tune, admission and S1b evaluation run once; any admission or evidence failure is a STOP. The label drop is scoped to the verified production collection. M2's pin move follows M1's interactive verified-SHA procedure.
  - M1's lanes keep their 205 checks (M1 is closed).
  - **Plan fix round 2 (same day).** The labelling reservation is exactly requirement 2's approved term: a supervisor last-launch floor above it is a STOP for a user ruling, never an automatic higher booking. The production fine-tune books a fixed four-hour bound, and the smoke fine-tune only checks warm start and publication. Requirement 7 now credits the live smoke with ordinary label accounting only.
- **Fixed requirements.** The decision's numbers, gates, budget and abandon rules are copied verbatim below. Anything marked **Proposed** is a design call, with its cost if wrong.
- **Beads.** Epic `spire_learn-stp`. M1 closes `spire_learn-dj9` for RS-129's pins and the run-sourced-panel part of `spire_learn-dlm`. `spire_learn-2xw` (native combat-checkpoint acceptance) is M2's.
- **Vocabulary.** STOP halts for the user. FAIL is a verdict. VOID is evidence spoiled by a fault outside Ruling 2 or by malformed or foreign inputs. VOID is never FAIL or PASS.

## Intent

S1 plays every Ironclad fight. On our own runs' elite and boss states, the search teacher `onemove-10x-v2` wins clearly more often than S1, but it costs about 68 CPU-s per run against 2.5. DISTILL-10X tries once to move part of that gap into a reflex student, S1b, that costs nothing extra per run. S1b would play elite and boss fights only; S1 keeps every other fight. It is step 1 of the expert-iteration loop (`spire_learn-sil`), with the strong teacher this time.

The headroom is the best case. If the teacher's advantage on fresh round-28 states is too small, no student can close half of it. So M1 measures it before any labelling or student code is written.

## Milestones

- **M1: headroom rule H.**
  - One code PR.
  - The exact 750 → 800 ledger raise.
  - Building RS-129 from recorded round-28 runs.
  - The S1 and 10× RS-129 arms.
  - The H reader.
  - The round-28 training-case collection, played after an H PASS.
  - A linear runbook.
- **M2: DISTILL-10X proper,** only if H passes. Labelling, the warm-start trainer, native publication and admission of S1b, the hybrid S1b player, gate DISTILL-10X and the three-arm report. Under Ruling V the S1 and 10× RS-129 arms are replayed at M2's revision (about 12.5 core-h, within the 205 cap), so every gate arm shares that revision. M1's H arms are evidence for H only. M2 gets its own plan after H, under the binding requirements in "M2 outline".

## Goals, non-goals, anti-goals

**M1 goals.**
1. Build RS-129, 1,024 fresh own-run elite and boss cases, in `gym-1.2.9`.
2. Play it once with S1 and once with the 10× teacher, and read H exactly as approved.
3. On an H PASS, record the round-28 training collection, so M2 starts from measured inputs.
4. Keep every M1 booking, plus M2's replay of the two arms, inside the 205 core-h project cap.

**Non-goals in M1.** Labelling, any labeller change, training, the native student route, the hybrid player, the gate, the report panel, a GPU path, and rebuilding RS-256 or other deferred re-baselines.

**Anti-goals.**
- An H with conditions beyond the approved two.
- Retuning or an appeal after a FAIL.
- Treating a simulator fault as a loss, or retrying an accepted effect.
- Any seed, record, hidden state or privileged diagnostic in an actor's input, or in a gate or report document.
- A spare chunk that runs after a fault.
- Modifying Spire Gym, `~/repos/spire-lab`, llama-server, or `spire-learn-gated` outside the controller's one pin move.
- Adding dependencies.

## Constraints

- **Simulator.** Spire Gym v1.2.9 `7130cd19d52d5af6d19c87ed84bf268258029173`, clean, rules epoch `gym-1.2.9`, profile `configs/neural/gym-1.2.9/runtime.json`. RNG-001 and TIME-001 apply to every result.
- **Launch path.** `scripts/neural/cpu_budget.py` (shared ledger `~/scratch/spire-learn/run-search/budget.json`), at most two live jobs, gameplay at `--cpus 8 --memory 24g --parallel 8`.
- **One revision per milestone.** M1 runs at `G_1`, the M1 PR's merge, in `$G = /home/klottick/repos/spire-learn-gated`, detached and clean. The controller moves `$G` once, with the user's authority.
- **Ruling 2 in evaluation.** A typed `Capacity` fault or an `issued_combat_cards` bound fault from a committed live step censors that case. It is a non-win, always counted and reported, with detail validated by `censor.detail_key`. Turn-cap and fight-cap censors are also non-wins and are reported. Any other fault fails the job, and that arm is VOID.
- **Budget.** Ledger 566.69 core-h reconciled (every lane closed, no HALT) against 750, raised exactly to 800 (Q1). Project cap 205 core-h.

## Where the code stands (origin/main `f8eecdb`)

These are the pieces M1 touches. M2's pieces are in "M2 outline".

| Piece | State | Where |
|---|---|---|
| Recording | `full_run_entry --record-replay` on `stage2-train` works as is | `full_run_entry.py:104-118`, `:180` |
| RS panel builder and loaders | RS-256 only: `selection-256`, 256 runs, gym-1.2.4 pins (`dj9`, Ruling F3); `load_shard` and `recipe_eval.load_panel` hard-code 256 cases, panel index = run number, and `rs_reset_seed` | `run_cases.py:84-90`, `:689-759`, `:966-980`; `recipe_eval_entry.py:120`, `:180-229` |
| Recipe evaluation | Student and teacher modes and `--kinds` work as is. There is no case limit | `recipe_eval_entry.py:1-77`, `:785-812` |
| Supervisor cap | One raise only, ≤ 750, after stage B was routed | `cpu_budget.py:56-57`, `:804-826` |
| Supervisor kinds | No recipe-evaluation kind. Lanes without a spare stop at their first failure (HALT, exit 1) | `cpu_budget.py:901-912`, `:2935-2950` |
| Evidence helpers | `native_registry.load_job`, `require_rendering`, `require_success`, `require_designated_output`, `require_current_digests`, `read_output_summary`; `run_search_steps.ledger_root`, `gated_state`, `bind_root`, `job`, `lane_spec`; `pg_long.make_plan`, `lane_commands`, `rollout_limits`, `measure`, `commitment_core_h`; `censor.detail_key`; `standard_results.mcnemar_exact` (two-sided exact) | `native_registry.py:332-616`; `run_search_steps.py:1847-1872`, `:2753-2763`; `pg_long.py:148-155`, `:237-354`; `censor.py:150`; `standard_results.py:61` |

## Seeds and panels, with their verified history

On 2026-12-14 I scanned every `spire-learn-full-run-v1` summary under both checkouts' `artifacts/` (stdlib, read-only). `stage2-train` has been played only at these rounds:
- 0–8 (gym-1.2.4);
- 9–29 (gym-1.2.9, indices 0–16,383);
- 33 (gym-1.2.4, indices 0–8,191);
- 40 (gym-1.2.9, indices 0–4,095);
- 61 and 62 (gym-1.2.9, indices 0–255);
- 63 (gym-1.2.4, indices 0–255).

The native tests use rounds 33 and 63. **Rounds 34 and 36 have never been played, at any index.** Round 34 is `COLLECT_ROUND(2)`, which the stage-3 plan reserved for collection.

| Use | Source | Seeds and ordinals |
|---|---|---|
| RS-129 source | `stage2-train` round 36, indices 0–4,095, sampled, `--record-replay` | Research seed 2026120201 (`S2_TRAIN_SEED`) |
| Collection (M1, after an H PASS) | `stage2-train` round 34, indices 0–16,383, sampled, `--record-replay` | Same research seed |
| Smoke recording | `stage2-train` round 36, indices 65,280–65,311 | Disjoint from every production index above, inside the round's 65,536 |
| RS-129 resets | `environment_seed_for("selection", replica=0, ordinal=2**33 + 2**21 + i)`, i < 1,024 | Disjoint from RS-256's `2**33 + 2**20 + i` |
| Smoke panel resets | `ordinal = 2**33 + 2**22 + i` | Disjoint from both |
| RS-129 teacher seed | `recipe_eval_entry --seed` | 2026121402 |

Every source run is played by the round-28 policy `605f53668a6e66aef9911d0fc7bc834e5984882d0c7255e93a9c900a2971e4bf` (`$A/run-decisions/gym-1.2.9/run-search/pl-u28/pl-u28.update.a1/policy`, registry scope `production`) with S1 (`$A/epoch-import/gym-1.2.9/s1`, checkpoint `S1CK` = `b67d1cd76baf96cb2a1c5c448e4c9a8295c336f4e3b53d4dca96ec632bdb45da`, summary `d83917db5633260fa7cbfbc1301c0e9e5964334664ccbbc77f24cc7561aafa0e`).

**Proposed: sampled RS-129 sources.** The decision's death and elite statistics come from sampled rollouts. Argmax play takes elites too rarely to fill 300 Act 1 elite cases. Cost if wrong: RS-129 measures the training distribution's states; M2's report panel covers argmax play.

## M1 design

### 1. The ledger: exactly 750 → 800

- **The second raise.** `set_cap` keeps every existing rule for the first raise. It allows one more raise, only when the first raise is recorded as `from 700 to 750` and the request is exactly 800. It is stored as `cap_raise_2 = {at, from_core_h: 750.0, to_core_h: 800.0, reason}`. Every other second request is refused with `cap_already_raised`, as today. The raise never clears `cap_reached` (the sticky-cap rule).
- **On load.** A missing `cap_raise_2` reads as null, so the current `budget.json` stays readable unchanged. A present one must be exactly that record shape and those values, with `cap_raise` present, or the ledger refuses to open (`schema`).
- `cap_core_h` returns 800 after the second raise.

### 2. The `recipe-eval` kind

`KINDS["recipe-eval"]`:
- root `runs/gym-1.2.9/recipe-eval/distill-10x`;
- output `eval`, flag `--out`;
- memory 24g, entry `recipe_eval_entry.py`;
- scope `production`;
- not gameplay.

It is the only new kind. Recording lanes reuse `rollout-chunk`, with no spare in their lane specs, so the supervisor HALTs at the first failure (R-E). No DISTILL-10X lane is ever admitted to the registry.

### 3. RS-129

- **Builder.** `run_cases.build_rs129_panel(chunks, *, out, builder=None, smoke=False)`. It requires each chunk to be:
  - `stage2-train` round 36, partition `train`, replica 200;
  - research seed 2026120201, `record_replay` true, `sample` true, not `smoke`;
  - played by the round-28 policy and S1 (the three pinned SHAs, which are `dj9`'s RS-129 pins; RS-256's gym-1.2.4 literals stay);
  - on the pinned Gym.

  It also requires the chunks' run indices to be distinct, and every index to be inside the source range: production 0–4,095, smoke 65,280–65,311.
- **Quotas** (decision): 400 Act 1 boss, 300 Act 1 elite, 54 each of `bronze_automaton`, `champ` and `collector` at the Act 2 boss, and 162 Act 2 elite. That is 1,024 cases, 324 of them in Act 2. The smoke quotas are 4 Act 1 boss, 2 Act 1 elite and 1 Act 2 elite, with Act 2 boss strata at 0.
- **Selection.** At most one case per run, so cases are distinct runs.
  - Strata are filled in this order: the three Act 2 bosses by encounter id, Act 2 elite, Act 1 elite, Act 1 boss.
  - Within a stratum, candidates are `supported` starts of that act, kind (and encounter) in runs not yet used, ranked by `sha256("rs129:" + case_id)`.
  - A stratum that cannot fill stops the build for a ruling.
  - Panel index i is the position after sorting the chosen cases by (run index, fight number).
  - Measured supply on `pl-r29` scales to about 210 starts per Act 2 boss in 4,096 runs, against 54 needed.
- **Manifest.**
  - Role `rs-eval`, `panel` `RS-129` (smoke `RS-129-smoke`), `rules_epoch`, and the sources' summary SHAs.
  - Shards `rs-000`… of at most 256 entries. Case id `rs129/<run id>/<fight id>` (smoke `rs129s/…`), cohort `rs129` (smoke `rs129s`), lineage `rs129:<case>:<shard>.<local>`.
  - Annotations: `case_id`, `run_id`, `act`, `floor`, `kind`, `boss`, `encounter`, `steps`, `source` and `panel_index`.
  - The panel index comes from the annotation, not from the run number.
  - Annotations never hold a record, a record SHA beyond the shard's, or a seed. Reset seeds live only in the protected `cases.json`, as in RS-256.
- **Source digests.** Each RS-129 manifest source also records `fight_starts_sha256`, the SHA-256 of the exact `fight_starts.jsonl` bytes the build parsed. The summary SHA already binds every record. RS-256's `source()` entries are unchanged.
- **Loading.** `load_shard(role="rs-eval")` and `recipe_eval.load_panel` dispatch on the manifest's `panel` (RS-256 manifests already carry `"panel": "RS-256"`). An unknown panel is refused, and every RS-256 path stays as it is. The labeller keeps refusing every `rs-eval` manifest.

### 4. The two H arms

Each arm is one `recipe-eval` lane of two jobs, at `G_1`:
- `recipe_eval_entry.py --manifest <RS-129 manifest> --kinds boss --out {job_dir}/eval` (562 cases);
- the same with `--kinds elite` (462 cases).

The entry's existing flags take the player:

| Arm | Player | CPUs, timeout |
|---|---|---|
| S1 (`dx-rs-s1`) | `--student $S1` | 2 CPUs, 3,600 s each |
| 10× (`dx-rs-10x`) | `--teacher onemove-10x-v2 --teachers configs/neural/search-teacher-gym-1.2.4/teachers-probe.json --allow-uncalibrated --seed 2026121402 --parallel 8` | 8 CPUs; 14,400 s (boss), 7,200 s (elite) |

- **The teachers file.** It is reused and pinned by SHA: file `68443fc43ebe3ac3959467f8348bba88c047094b2a429a9aa5e4101f56d3bf75`, config `SCFG` = `afd465f4c5b70b0e40eb0d334b5f12d0a320ff5eed46d07315303843058f6039`.
- **Wins.** A case is won when its outcome is `win`. `loss`, `escaped` and `incomplete` are non-wins.
- **Teacher fallback.** In teacher mode a root refused by a search branch's Capacity fault plays the public fallback move (`recipe_eval_entry`'s existing rule) and is counted.

### 5. Evidence contracts (R-F)

The host controller reads evidence only through host job records (`native_registry.load_job`) and bytes it hashes once.

- **Binding the root.** The controller runs from `spire-learn-steps`, but the registry helpers read under `epoch_import.repository_root()`. Every command therefore:
  - takes the gated root from the ledger header (`run_search_steps.ledger_root`);
  - checks that it is clean at `--g-run` (`run_search_steps.gated_state`, as `pg_long` does);
  - reads all evidence inside `run_search_steps.bind_root(root)`.
- **Lane lifecycle.** Each lane is admitted, run and then closed (`cpu_budget.py close-lane`), using `pg_long.lane_commands`' three commands. Evidence from a lane is used only after the lane is closed. `pg_long.measure` already refuses an open lane. Lanes run one after another, so each `spec` sees the previous lanes' settled charges.
- **A settled lane.** A lane counts as settled only if all of these hold:
  - it is closed in the ledger;
  - its stored spec file equals the spec the controller regenerates;
  - the ledger's booked job IDs, and the host job records, are exactly the scheduled IDs, `cpu_budget.job_id(lane, label)` (attempt 1) for every label in that spec;
  - every one of those jobs passes `native_registry.require_rendering` and `require_success(rec, g_run=G_1)`.
  - each record's runner argv equals `cpu_budget.render_argv` of the job scheduled under its ID in that spec, so the selector or argv that ran is the scheduled one (this covers both `dx-gated` selectors).

  A timed-out job, a missing or extra job, a second attempt or an empty closed lane is a STOP. PG-LONG's `check_failures`, which accepts attested timeouts, is not used and is unchanged.

- **The recording lanes** (`dx-rss`, `dx-col`, and the smoke).
  - The lane is settled (above): exactly its scheduled jobs, each rendered by the supervisor and successful at `G_1`.
  - Its designated output is unchanged (`require_current_digests`).
  - Its chunk summary records a clean learner at `G_1`, the pinned Gym and epoch, and the expected round, seed, players, sample and record flags.
  - Its effective argv is the generated one.
  - The jobs' run ranges tile the lane's schedule exactly once.
  - A failed job is a STOP whether or not it timed out. There is no spare.
- **The RS-129 manifest.** It is read once, and its SHA-256 is the panel SHA. `run_cases.parse_manifest(data, manifest_path, role="rs-eval", expected_epoch="gym-1.2.9")` must report panel `RS-129` and the pinned identity.
  - Its sources must be exactly the `dx-rss` jobs: each source's `summary_sha256` and `fight_starts_sha256` equal that job's recorded digests of `run/summary.json` and `run/fight_starts.jsonl`. An edited fight-start file is therefore VOID even when it keeps the summary SHA and the class totals.
  - The annotations, read from the shard bytes the manifest pins, must meet the frozen panel exactly: the quotas per stratum, one case per run, panel indices exactly 0–1,023, and the case-id, cohort and lineage forms.
- **The H arms.**
  - Both jobs of each arm meet the recording lanes' record checks.
  - Each `eval/summary.json` is read once, against its recorded digest.
  - The summary's panel SHA and panel are the manifest's, its `--kinds` is the job's, and its player identity is pinned:
    - S1: checkpoint `S1CK` and training summary `d83917db…`;
    - 10×: teacher name, config SHA, teachers-file SHA and seed 2026121402.
  - The two jobs together cover the manifest's 1,024 case ids exactly once.
  - Each case's act and kind come from the pinned manifest's annotations. Each job's rows must be exactly the cases of its `--kinds`, and any row that disagrees is VOID.
  - Summaries are parsed strictly: duplicate keys and non-finite constants are refused, so a duplicated case cannot collapse.
  - Each row's `outcome` is one of `win`, `loss`, `escaped` and `incomplete`, and its censor state must match:
    - `win`, `loss` and `escaped` have `censor_reason` null and no `censor_detail`;
    - `incomplete` names `fight_cap`, `turn_cap` or a Ruling-2 reason;
    - a Ruling-2 reason has a detail that `censor.detail_key` accepts before it is counted.

    Anything else is VOID.
- **Boundaries (R-G).**
  - The H document, the arm summaries and the RS-129 annotations hold no record bytes and no environment or run seed.
  - The S1 actor receives only the public `CombatFrame` and the legal-index list.
  - The teacher receives only the public compact frame, the legal list and the decision's derived research seed. That seed is `recipe_eval_entry.RESEARCH_SEED_RULE`: the fight seed is `H(2026121402, shard index, local)`, and decision k's seed is `(fight seed × fight_cap + k) mod 2**64`. It never receives the environment seed or the record bytes, which are Gym inputs only. Its search is the Gym's public search.

### 6. Headroom rule H

**Decision text:**

> **First measurable step, headroom rule H.** Build panel RS-129: 1,024 fresh own-run cases from round-28 runs in `gym-1.2.9` (400 Act 1 boss, 300 Act 1 elite, 162 Act 2 boss at 54 per boss, 162 Act 2 elite). Play each once with S1 and with the 10× teacher. Continue only if 10× wins at least 6 points more cases than S1, exact McNemar p < 0.01. Otherwise stop before any labelling spend.

**Exact rule (R-C).** W₁₀ and W₁ are the 10× and S1 wins over the 1,024 cases. a is the number of cases only 10× wins, and b the number only S1 wins.
- **PASS** (exit 0) requires both:
  - W₁₀ − W₁ ≥ 62, computed as `Fraction(W₁₀ − W₁, 1024) >= Fraction(6, 100)` (6% of 1,024 is 61.44);
  - `mcnemar_exact(a, b) < 0.01`, two-sided exact.

  W₁₀ − W₁ = a − b, so the first condition already fixes the direction.
- **FAIL** (exit 5) is any other valid evidence. There is no labelling, and the project ends: Learn pauses until `spire-5ir`.
- **VOID** (exit 2) is any breach of §5. It gives no verdict and stops for the user.
- **Reporting.** Censored cases are non-wins. Each arm's censored counts, by reason and detail key, are always reported. H has no censor ceiling.
- **The document** `$DX/gates/headroom.json` (exclusive create) records:
  - the panel SHA;
  - both arms' job IDs and job-record SHAs;
  - W₁₀, W₁, a, b and the p-value;
  - wins by act and kind;
  - the censors;
  - the verdict.
- **The handoff to collection.** Before `dx-col`, `spec dx-col` re-derives H, read-only, from the panel and jobs the document cites. Every field must be equal, with verdict PASS. An edited or foreign document is VOID (exit 2).

### 7. The M1 smoke (R-I)

No gated rehearsal beyond one smoke. First the existing `--repin-129-gym` and `--repin-129-censor` selectors run at `G_1`, as `docs/gym-repin.md` requires before any gameplay at a new revision. Then the smoke runs, before production.

- **Recording.** `dx-smoke-rec` records 32 runs at the smoke indices.
- **Build.** The host builds `RS-129-smoke`.
- **Evaluation.** `dx-smoke-eval` runs the four production job shapes (S1 and 10×, boss and elite) on the smoke panel with the production argv generator.
- **Reader.** `headroom --smoke` runs every §5 check. It writes `$DX/gates/headroom-smoke.json` with verdict `SMOKE`; its exit is 0 or 2.


## M1 budget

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

**M1 lanes.**

| Lane | Jobs | CPUs | Timeout (s) | Reservation (core-h) | Expected |
|---|---|---:|---|---:|---:|
| `dx-gated` | `--repin-129-gym`, `--repin-129-censor` | 4 | 3,600 | 6 | 0.05 |
| `dx-smoke-rec` | 1 × 32 runs | 8 | 600 | 2.0 | 0.03 |
| `dx-smoke-eval` | 4 (the production shapes) | 2 and 8 | 3,600 | 21.7 (the sum of bounds) | 0.3 |
| `dx-rss` | 16 × 256, no spare | 8 | 600 (from `pl-r29`) | the rule below with N = 4,096 and c from `pl-r29` × 1.06, about 7.1 | 3.3 |
| `dx-rs-s1` | boss, elite | 2 | 3,600 | 4.4 | 0.3 |
| `dx-rs-10x` | boss, elite | 8 | 14,400 / 7,200 | 49.4 | 12–15 |
| `dx-col` (after an H PASS) | 64 × 256, no spare | 8 | from closed `dx-rss` | the rule below with N = 16,384 and c from closed `dx-rss`, projected about 19.7 | 13.2 |

- **Units.** Bound = cpus × (timeout + 300) / 3,600 core-h.
- **The recording rule.** For a target of N runs:
  - c is the predecessor's reconciled CPU-s over its completed runs;
  - timeout = max(600, 3 × the slowest charged wall, stepped up to 60 s);
  - reservation = max(1.5 × N × c / 3,600, (N − 256) × c / 3,600 + 2 × bound).

  This is `pg_long.rollout_limits` with a `target_runs` and a `cost_factor` parameter added. Their defaults keep PG-LONG's results unchanged.
- **The 1.06 factor.** It is stage 3's measured recording overhead. It is applied once, to c, only for `dx-rss` (from the unrecorded `pl-r29`).
  - `pl-r29` reconciled 44,503.33 CPU-s over 16,384 runs, with a slowest charged wall of 103.01 s. So the timeout is 600 s and `dx-rss` reserves 7.07 core-h.
  - `dx-col` takes c from the closed `dx-rss` lane with no factor. The projection is 19.66 core-h.
- **C11.** Both production recording lanes are admitted with `--stop-censored-at` (82 for `dx-rss`, 328 for `dx-col`) and `--abandon-cpu-s-per-run 5`. The supervisor enforces only the limits it is given.
- **The M2 reserve (R-H).** Every M1 `spec` refuses unless all three, summed, fit within 205:
  - the project's commitment (open `dx-*` lanes at their reservation or more, closed lanes at reconciled spend);
  - the new lane's reservation;
  - the M2 replay reserve of 53.8 core-h (`dx-rs-s1` 4.4 plus `dx-rs-10x` 49.4, as bookings).
- **The room.** Every `spec` prints the commitment, the reserve and the room left for M2.
- **Expectation.** M1 is expected to spend about 30 core-h, leaving about 175 under the project cap and the ledger near 597 of 800.

**Decision text, abandon (§5):**

> - Rule H fails: the teacher has under 6 points of headroom on round-28 states.
> - The first labelling chunk projects past 170 core-h for the planned fights.
> - The gate fails. No retuning and no appeal, as before.
> - Any simulator fault outside Ruling 2.
> - `spire-5ir` is delivered first. Then finish the step in hand, report, and switch to the self-play track.

**The `spire-5ir` check.** Before each runbook step, including after H and before `dx-col`, the operator reads `bd show spire-5ir` from `~/repos/spire-lab`. If it is delivered, they finish and settle the step in hand (its lane closed), report, and switch to the self-play track (decision §5).

**M1 STOPs.** These are:
- any `lane` exit other than 0;
- any job failure, a timeout included (there is no spare);
- a C11 trip (82 censored runs in `dx-rss`, 328 in `dx-col`, or more than 5 CPU-s per completed run);
- a controller exit 2;
- the project or ledger cap.

No replay without a user ruling.

## M2 outline (binding requirements for M2's plan)

M2 is planned only after an H PASS. Its plan must meet every requirement below. The requirements come from Sol's Critical and Important findings 2, 4 (second half), 5 (M2 parts), 6, 7 (M2 parts) and 9, and Minor 1.

**Scope, as decided.**
- Label about 9,700 elite and boss fights from `dx-col` (cycle 2, round 34) with `onemove-10x-v2`, using stage 3's recipe apart from the teacher and the fight kinds. The proposed selection is uniform thinning, `supported` elite or boss starts with `sha256("dx-keep:" + case_id)[0] < 78`, which gives about 9,650 of the measured 31,670. It is a user question in M2's plan.
- Fine-tune S1 once on the new rows only (S1's architecture, stage 3's settings, one config, one seed), on CPU.
- Gate DISTILL-10X on RS-129. The S1 and 10× arms are replayed at M2's revision, and S1b plays once.
- Then the three-arm report panel, `stage2-train` round 37 (never played), indices 0–511, argmax, played after the gate on either verdict.

**Measured costs, revision 5** (M1's ledger and job records; M2's plan has the derivations).
- **H.** PASS at `G_1` = `cada1af05b54a4eeca0e3527c47164f4f2988e24`: W₁₀ 647, W₁ 573 of 1,024, a 116, b 42, p 3.29e-9, no censors.
- **M1 spend.** 28.713 core-h reconciled, so 176.29 of the 205 remain. The ledger stands at 595.40 of 800.
- **Replay.** The 10× arm cost 11.756 core-h (boss 29,820 CPU-s over 562 cases, wall 3,920 s; elite 12,500 CPU-s over 462, wall 1,606 s), and the S1 arm 0.093. M2's 10× replay takes timeouts of 3 × those walls (11,820 s and 4,860 s), so its reservation is 38.4 core-h, not 49.4. With S1's 4.4 the replay books 42.8, not 53.8, and is expected to cost about 11.85.
- **10× cost per fight on RS-129.** Act 1 boss 47.85, Act 1 elite 26.44, Act 2 boss 65.59, Act 2 elite 27.94 CPU-s.
- **Supply.** `dx-col` holds 31,577 supported elite and boss starts. The `dx-keep` rule keeps exactly 9,714 (none over the record cap): 9,177 train fights in 36 shards and 537 validation fights in 3 shards.
- **Labelling.** Weighted by that mix, labelling projects 39.72 CPU-s per fight, 107.2 core-h in all (the decision estimated 115), and about 247k rows (about 233k train).
- **Booking (revision 6).** The approved single-lane reservation is 1.5 × c₁ × F_rest / 3,600 = 156.53 core-h at c₁ = 39.72 (F_rest = 9,458). It did not fit under 205, so the user raised the cap to 240. The serial forecast then peaks at 201.7 core-h at the label booking, with the ledger at 768.4 of 800. The ledger binds first, at c₁ ≈ 47.6 CPU-s per fight, and the project cap at about 49.3.
- **Report.** The 10× report arm reserves 17.76 core-h when its 64 chunks of 8 runs run one at a time (c 83.03 CPU-s per run from `a2-gate`; timeout 2,460 s from `a1-gate-2`'s slowest chunk). That is not the 35.04 of requirement 2's example, which assumed two chunks live at once.
- **Expected M2 total (revision 6).** About 139.9 core-h, smoke included, for a project total near 168.6 of 240 and a ledger near 735 of 800.

**Binding requirements.**
1. **Checkpoint publication (Critical).** `save_checkpoint` preflights its temporary directory with `purpose="resume"`, which gym-1.2.9 refuses, so the trainer cannot publish its first checkpoint. M2 must give the writer a private format, identity and payload verification path. It must keep the experimental-trim checks and every public load guard. A gym-1.2.9 test must cover the whole chain:
   - load the pinned S1 for `warm_start`;
   - write a native candidate and the final checkpoint;
   - refuse their evaluation before admission;
   - load the admitted student through recipe evaluation and the hybrid;
   - still refuse resume.
2. **Booking feasibility (Important 2).**
   - **Arithmetic.** The labelling reservation is 1.5 × c₁ × F_rest / 3,600 core-h, where c₁ is the first chunk's reconciled CPU-s per attempted fight.
   - **Serial forecast (revision 6).** Booking lane k with project commitment C needs `max(C + R_k, C + E_k + max_j(Σ_{k<i<j} E_i + R_j))` over the later lanes j, where R is a reservation and E an expected or measured charge. It must be at most 240, and the ledger's commitment plus the need above C at most 800.
   - **Feasibility.** In execution order, every later booking must be computed with its actual bounds and the charges before it: training, the S1, 10× and S1b RS-129 arms, and the three report arms. The 10× report arm alone needs at least 35.04 core-h of room at booking (83 CPU-s/run from `a2-gate`, with two 8-CPU, 3,900-second bounds).
   - **Stop.** If the approved reservation and the remaining work do not fit 240 (or the ledger's 800), STOP before bulk labelling and ask whether to proceed with a smaller booking.
   - **Test.** A projection below 170 that still cannot fund the rest.
3. **The labeller's Ruling-2 drop (Important 4).** Fights whose live step is fault-censored are dropped and counted, but only on DISTILL-10X's input route (a cycle-2 `elite-boss-v1` manifest). Every other labeller caller keeps the existing refusal.
   - Committed Capacity and `issued_combat_cards` faults are tested.
   - Non-fault fights that emit zero rows (caps, branch refusals) are counted separately.
   - Label lanes have no spare and STOP at the first failure.
4. **Evidence contracts (Important 5).**
   - Role-specific manifest checks run over the hashed bytes.
   - Every label shard and every report arm gets the M1 record checks: clean learner, rendered argv, designated output, digests and exact coverage.
   - The dataset compares each label tree with the supervisor's recorded digests.
   - The report binds exact 512-run coverage and the three player joins, with S1b bound to the gate's admitted student.
   - The gate binds the replayed arms' receipts.
   - A completed gate FAIL is followed by the report. That is a defined path, not a refused prerequisite.
   - Tests: a partial or foreign lane, a changed output, and a FAIL followed by the report.
5. **Native admission (Important 6).** Admission binds S1b to R7's attested dataset, the pinned fine-tune config and M2's revision, not to caller-supplied digests alone. The admission check sits on the raw input path, before the first read, in both consumers (`student_eval_entry.load_student` and the full-run CLI, which normalises its path today). The chosen checkpoint is derived from the checked summary, and the loader loads the verified weight bytes, or an immutable handoff is specified and enforced. Tests run the actual consumers with:
   - an unadmitted student;
   - an aliased path;
   - a changed payload;
   - another dataset or config;
   - the pinned S1 import.
6. **Disjoint smoke indices and the actor boundary (Important 7).** The M2 smoke uses indices and reset ordinals disjoint from production, with a disjointness test. The S1b actor is tested to receive only the public frame and the legal mask.
7. **Post-merge smoke (Important 9, revision 6, ruling R-M2-B).** There is no pre-merge rehearsal. After the merge and the single pin move, a smoke stage runs at M2's revision on disjoint smoke indices before any production lane:
   - it labels a few smoke fights with the 10× teacher, exercising the ordinary fight-count accounting. The smoke does not pass the drop flag, so the positive Ruling-2 drop route is covered by the labeller's committed-Capacity and issued-card unit tests;
   - it plays the hybrid with the pinned S1 standing in as the elite/boss student, covering the routing, the combat fallback for other fight kinds and the loaders. It must see at least one elite or boss fight routed to the student and at least one S1 combat fight;
   - it puts one report-shaped argmax chunk per arm through the report validator.

   No smoke student is admitted. Any smoke failure is a STOP and becomes a fix PR. The real fine-tune, admission and S1b evaluation run once in production, and any admission or evidence failure is a STOP. Before merge, the full suite's failure IDs are still compared with a fresh base run of the same checkout and artifacts, with the exit status kept.
8. **Step count (Minor 1).** M2's plan states whether the 224k planning rows are total or train-only. It reports the realised passes over the train rows. A pre-fixed step count stays a user question.
9. **CPU only (R-B).** There is no GPU path. If M2 ever needs one, it must enforce the named window at launch, budget the full start-to-termination interval, and give the concrete `--gpu-wait` value.
10. **The gate,** verbatim from the decision, with exact arithmetic. W_b is S1b's wins, c the cases only S1b wins, d the cases only S1 wins, and W^A2 the wins on the 324 Act 2 cases.

> **Gate DISTILL-10X** (pre-registered; RS-129; S1b, S1 and 10× each play every case once). PASS needs all of:
>   - S1b wins − S1 wins is at least half of (10× wins − S1 wins);
>   - S1b against S1, exact McNemar p < 0.05, in S1b's favour;
>   - on the 324 Act 2 cases, S1b's win rate is no more than 2 points below S1's;
>   - censored cases count as non-wins and are at most 2% per arm; any fault outside Ruling 2 voids the evidence.

   In integers: 2 × (W_b − W₁) ≥ W₁₀ − W₁; c > d and `mcnemar_exact(c, d) < 0.05`; W_b^A2 − W₁^A2 ≥ −6; at most 20 censored cases per arm. Valid evidence that misses any of these numerical criteria (21 or more censored cases included) is FAIL. VOID is only for malformed or out-of-scope evidence: a breach of the evidence contracts, or a fault outside Ruling 2.

> **Pass:** S1b becomes the elite/boss player for evaluation, and I bring you a separate decision on matched-combat run-policy training (`sil.6`). **Fail:** no second cycle, no bigger network, no more data. Learn pauses until `spire-5ir`.

> **Report-only, after the gate:** one fresh 512-run argmax panel with the round-28 policy and three combat players: S1, 10× at elites and bosses, S1b at elites and bosses. This also settles the search report owed from PG-LONG block 1.

**M2's surface, as recon found it** (origin/main `f8eecdb`):
- **Selection.** The selection keeps every supported start except thinned Act 1 hallways (`run_cases.py:178-194`).
- **Labeller.** It refuses every Ruling-2 fight (`distill_label_entry.py:418-423`).
- **Trainer.** It has no warm start (`distill_train.py:1106-1141`).
- **Hybrid.** `--search-player` is teacher-only (`full_run_entry.py:452-470`).
- **Loading.** Combat checkpoints are receipt-only (`epoch_import.py:64`, `:689-722`, `:1299-1320`).
- **Kinds.** There are no label or train kinds.
- **Gates.** G5 is historical (`distill_gates.py:240`).

M2's design target is one code PR. M1 is the first re-pin code PR and M2 the second, so the decision's two-PR limit holds. If M2 reaches five review rounds, or would need a third re-pin code PR, it comes back for a smaller design. The results documents may have their own PRs.

## What is left to the builder (M1)

- Helper names, error wording and CLI help text.
- The shape of the controller's printed JSON, beyond the fields named here.
- How the unit fixtures are built: synthetic chunks, scaled quotas through patching.
- The runbook's wording.

Every number above is pinned.

## Open questions for the user

1. **On an H FAIL.** Should the two-arm report panel (S1 and 10× at elites and bosses, about 12.5 core-h) still be played, to discharge PG-LONG's owed search report? The decision says to stop before labelling and is silent on this. Default: no, stop.
2. **The collection's timing.** By default `dx-col` (about 13 core-h) runs inside M1 but only after an H PASS, so a FAIL wastes none of it. Should it instead run before H, so M2's cost figures are measured earlier?
