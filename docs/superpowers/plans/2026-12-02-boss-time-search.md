# Search at Boss Time Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a named search teacher play chosen fight kinds (elites and bosses) inside full runs, and measure on selection-256 whether that beats S1-only play.

**Architecture:**
- `full_run_entry.py` gains an optional second combat player: `--search-player teacher:<name>` together with `--search-kinds`. Each fight's recorded `kind` routes its decisions either to the existing teacher path or to the `--combat-player`.
- `run_gates.py` gains a `BOSS-SEARCH` pair mode. It pins both arms to the same student and policy, lets only the search fields differ, and applies the pre-registered rule.
- The controller then runs the two arms, the gate and one scaling point, and writes up the results.

**Tech Stack:**
- Python 3.12, stdlib `unittest`.
- Spire Gym v1.2.8 in the runtime container (profile `configs/neural/gym-1.2.8/runtime.json`).

**Spec:** `docs/superpowers/specs/2026-12-02-boss-time-search-design.md`. The probe it builds on is summarised there. Its tooling is PR #162, and its findings are in `~/scratch/spire-learn/boss-probe/findings.md`.

## Global Constraints

- **Public information only.** Search uses only the Gym's public search root, through the existing `search_teacher_entry._decision` path. Search inputs never include seeds, hidden RNG or draw order.
- **Faults.** A Gym, teacher or bridge fault is an error, never a loss and never retried. A failed call leaves no `summary.json`.
- **Unchanged without the flags.** Without `--search-player`, the `runs.jsonl`, `fights.jsonl` and `summary.json` contents are unchanged, with one exception: every fight row gains `kind`, the value `start_fight` already computes. No other new keys, no changed values.
- **Research seeds.** Decision `d` of run `i` searches with `label.derive_seed(seed, i, d)` and the run's `rng`, exactly as the `teacher:` combat player does today. Results must not depend on chunking or `--parallel`.
- **Pins.**
  - Run policy: `stage2:<gated>/artifacts/development/neural-combat/run-decisions/s2-round8-emerald/train,sha=a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc`.
  - S1: `student:<gated>/artifacts/development/neural-combat/distill/train/s1-pilot/run-1/train` (checkpoint `dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6`, training summary `2140e04d…`).
  - Panel `selection-256` and research seed `2026120101`.
- **Search teacher.** `onemove-10x-v2` from `configs/neural/search-teacher-gym-1.2.4/teachers-probe.json`.
- **Resource caps while the Petranaki GPU window lasts.** One runtime container at a time, at most 12 CPUs and 24 GB, no GPU. Leave llama-server alone.
- **Workflow rules.**
  - Install nothing.
  - Never edit or commit a tree that a running container mounts.
  - Keep scratch in `~/scratch/spire-learn`.
  - No tuning after the gate.
  - Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **An event fight**, such as Mushrooms, Dead Adventurer or Lab, has kind `event`. With `--search-kinds elite,boss` the S1 student plays it. Test: `test_search_kinds_route_by_fight_kind`.
2. **Two combats with no boundary between them.** Each fight is routed by its own `kind`, never the previous fight's. Test: `test_back_to_back_fights_route_by_their_own_kind`.
3. **A search root refused with a documented class** plays the teacher's fallback and is counted. Any other refusal, or a `RunStateError`, raises in a searched fight exactly as in `teacher:` mode. Test: `test_search_fight_refusal_and_fault_match_teacher_mode`.
4. **A baseline call without the flags** must produce exactly what it produced before the change, apart from the fight-row `kind`. Test: `test_no_search_player_outputs_unchanged`.
5. **A gate arm b that played with a search player**, an arm a whose search teacher config differs from the pin, or an arm whose chunks disagree on any `search_*` key is an input error and never a PASS. Tests: `test_boss_search_refuses_b_with_search`, `test_boss_search_refuses_teacher_pin_mismatch` and `test_boss_search_refuses_mixed_chunks`.

---

### Task 1: Hybrid combat player in `full_run_entry`, plus the 1,024-sample teacher config

**Files:**
- Modify: `scripts/neural/full_run_entry.py` (module docstring, `PlayContext`, `run_chunk`, the per-run play loop, the fight row, the run row, the summary provenance, `main` argument parsing).
- Modify: `configs/neural/search-teacher-gym-1.2.4/teachers-probe.json` (add `onemove-32x-v2`).
- Test: `tests/unit/test_full_run_entry.py`.
- Test: `tests/integration/test_full_run_native.py` (the native route `--full-run-native`).
- Test: `tests/unit/test_search_teacher_entry.py` (the new teacher loads).

**Interfaces:**
- Consumes:
  - `search_teacher_entry._teacher(path, name, None, allow_uncalibrated=True) -> (teacher, config_sha, calibrated)`;
  - `entry._decision(search, compact, legal, view, teacher, rng, seed)`;
  - `_check_gym(teacher)`;
  - `parse_player`;
  - `FIGHT_KINDS`.
- Produces, for Task 2 and the controller:
  - CLI flags `--search-player teacher:<name>` and `--search-kinds K[,K...]`, where K comes from `SEARCH_KINDS = ("hallway", "elite", "boss", "event")`. Flags must be distinct, and the list must be non-empty.
  - Summary provenance keys, present only when `--search-player` is given:
    - `search_player` (`"teacher:<name>"`);
    - `search_kinds` (a list in `SEARCH_KINDS` order);
    - `search_config_sha256`;
    - `search_teacher_config`;
    - `search_teachers_sha256`;
    - `search_calibrated`.
  - The fight row key `player` (`"search"` or `"combat"`), present only when `--search-player` is given.
  - The fight row key `kind` (`hallway`, `elite`, `boss`, `event` or `other`; the value `start_fight` already computes), present on every fight row.
  - The run row key `search_fights` (an int), present only when `--search-player` is given.

- [ ] **Step 1: Write the failing unit tests** in `tests/unit/test_full_run_entry.py`. Use the module's existing fakes for envs and players.
  - `test_search_player_flags_parse_and_validate`:
    - `--search-player teacher:onemove-10x-v2 --search-kinds elite,boss` parses.
    - These are refused with an `argparse` error or `ValueError`:
      - `--search-kinds` without `--search-player`, and the reverse;
      - a `--search-player` that is not `teacher:`;
      - `--search-player` without `--teachers`;
      - an unknown kind;
      - a repeated kind;
      - an empty list;
      - a `teacher:` `--combat-player` together with `--search-player`;
      - `--search-player` with a `stage1:` non-combat player;
      - `--search-player` with `--record-replay`;
      - `--teachers` with a `student:` or `checkpoint:` `--combat-player` and no `--search-player` (still refused, as today).
  - `test_search_kinds_route_by_fight_kind`: in a run whose fights have kinds `hallway`, `event`, `elite` and `boss`, with kinds `elite,boss`:
    - the teacher decides every decision of the elite and boss fights, and the student every decision of the others;
    - fight rows carry `kind` values `hallway`, `event`, `elite` and `boss`, and `player` values `combat`, `combat`, `search` and `search`;
    - the run row has `search_fights == 2`.
  - `test_back_to_back_fights_route_by_their_own_kind`: an elite fight followed directly by a hallway fight, with no non-combat boundary, routes the second fight to the student.
  - `test_search_fight_refusal_and_fault_match_teacher_mode`:
    - in a searched fight, a documented root refusal plays the fallback and is counted in `refused_roots` and `refusal_classes`;
    - an undocumented refusal raises `RunFault`, or the same error the `teacher:` path raises, and no summary is written.
  - `test_search_decisions_use_the_teacher_seed_rule`: the seed passed to `_decision` for decision `d` of run `i` equals `label.derive_seed(seed, i, d)`. One run gives identical rows under `--parallel 1` and when played as its own one-run chunk.
  - `test_no_search_player_outputs_unchanged`: a run without the flags produces runs and summary dicts whose key sets and values equal those of the same run on the base revision, and fight rows that differ only by the added `kind`. Assert that no `search_*`, `player` or `search_fights` keys exist.

- [ ] **Step 2: Run them and confirm they fail.**
  Run: `python3.12 -B -m unittest tests.unit.test_full_run_entry -v`
  Expected: the new tests FAIL (unknown flag or missing keys); existing tests pass.

- [ ] **Step 3: Implement.**
  - Add `search_teacher: object = None` and `search_kinds: tuple[str, ...] = ()` to `PlayContext`.
  - In `run_chunk`:
    - load the search teacher with `_teacher(..., allow_uncalibrated=True)`;
    - pass it to `_check_gym` (the combat teacher, if any, is excluded by the refusal above);
    - record the provenance keys above.
  - In the play loop:
    - a fight is searched when `fight["kind"] in context.search_kinds`;
    - a searched decision goes through the existing teacher branch with `context.search_teacher`, which keeps the refusal counting and fault behaviour unchanged;
    - otherwise it goes to `player.act(frame, legal)`.
  - Add `kind` to every fight row. Add the `player` and `search_fights` keys only when a search player is set.
  - In `main`, relax the guard that refuses `--teachers` for `student:` and `checkpoint:` combat players: allow it when `--search-player` is given, and keep refusing it otherwise.
  - Update the module docstring: flags, routing, refusals and the new keys.

- [ ] **Step 4: Add `onemove-32x-v2` to `teachers-probe.json`.** Copy `onemove-10x-v2` and set `samples: 1024`, leaving every other field unchanged. Mention it in the file's `note`. Add `test_probe_teacher_32x_loads` to `tests/unit/test_search_teacher_entry.py`. It asserts that the teacher loads with `allow_uncalibrated=True`, has 1,024 samples, and passes the lifetime-limit check at 257 legal actions.

- [ ] **Step 5: Add a native test** to `tests/integration/test_full_run_native.py`: `test_search_player_plays_chosen_kinds`.
  - Play one `--smoke` run with the S1 student and the existing native test's non-combat player.
  - Use `--search-player teacher:current-v2 --teachers configs/neural/search-teacher-gym-1.2.4/teachers-v2.json --search-kinds hallway`; hallway comes first, so the test is fast. Cap decisions with the module's existing test cap, which requires `--parallel 1`.
  - Assert that:
    - every fight row has kind `hallway` exactly when its `player` is `search`;
    - at least one fight is searched;
    - the summary carries all six `search_*` keys;
    - a second identical call gives byte-identical `runs.jsonl` and `fights.jsonl`.
  - If the existing native module has no S1 or stage-2 inputs available, use the combat player that module already uses, and note it in the report.

- [ ] **Step 6: Run the host tests and confirm they pass.**
  Run: `python3.12 -B -m unittest tests.unit.test_full_run_entry tests.unit.test_full_run_panels tests.unit.test_full_run_recording tests.unit.test_full_run_returns tests.unit.test_search_teacher_entry -v`
  Expected: all pass; native tests skip on the host.

- [ ] **Step 7: Commit.**
  `git commit -m "feat: search player for chosen fight kinds in full runs"`
  The controller runs the native route `--full-run-native` in the container; the implementer does not run containers.

### Task 2: `BOSS-SEARCH` pair gate in `run_gates.py`

**Files:**
- Modify: `scripts/neural/run_gates.py` (module docstring, the gate tables, a new evaluation function, `main`).
- Test: `tests/unit/test_run_gates.py`.

**Interfaces:**
- Consumes: Task 1's provenance keys and run rows; the existing `load_arm`, `compare` (which returns `mean_floor_diff` and `mean_floor_diff_ci95`), `censored_count`, `check_shared`, `_check_stage2`, `_check_s3_play`, `_play_identity` and `mcnemar_exact`.
- Produces: the CLI below, the verdict JSON fields named in Step 3 and the exit codes 0 PASS, 5 FAIL, 6 STOP, 2 input error.

  ```
  pair --gate BOSS-SEARCH --a DIR... --b DIR... --checkpoint SHA --policy-sha SHA --search-config-sha SHA --out FILE
  ```

- [ ] **Step 1: Write the failing tests** in `tests/unit/test_run_gates.py`, reusing the existing `s3_arm` helper and extending it with optional search provenance.
  - `test_boss_search_passes_on_material_gain`: a is 21 floors on every run and b 20, so the mean difference is +1.0 with 256 higher and 0 lower. Verdict `PASS`, exit 0.
  - `test_boss_search_fails_below_margin`: half of a's runs are +1 and the rest tie, so the mean is +0.5 with p < 0.05. Verdict `FAIL`, exit 5.
  - `test_boss_search_fails_without_significance`: a mean of at least +1.0 with p ≥ 0.05, for example from a few large gains and many small losses. Verdict `FAIL`.
  - `test_boss_search_refuses_b_with_search`: arm b carries `search_player`. Exit 2.
  - `test_boss_search_refuses_teacher_pin_mismatch`: arm a's `search_config_sha256` differs from `--search-config-sha`. Exit 2.
  - `test_boss_search_refuses_other_differences`: the checkpoint, policy sha, panel or research seed differs between arms. Exit 2.
  - `test_boss_search_censor_stop`: a has 3 more capped runs than b. Verdict `STOP`, exit 6.
  - `test_boss_search_refuses_mixed_chunks`: in arm a, chunk 1 lacks `search_player` or has another `search_config_sha256` or `search_kinds`; or in arm b, chunk 1 has `search_player`. Exit 2 in each case.
  - `test_boss_search_refuses_other_kinds`: arm a's `search_kinds` is `["boss"]`, or `["hallway", "elite", "boss"]`. Exit 2.
  - `test_boss_search_pin_flags_are_per_gate`: `--search-config-sha` is refused on `S3-COMBAT` and `R3`; `--b-sha`, `--a-checkpoint` and `--a-policy-sha` are refused on `BOSS-SEARCH`. Exit 2.
  - `test_boss_search_refuses_learner_revision_difference`: the arms record different learner revisions. Exit 2.

- [ ] **Step 2: Run them and confirm they fail.**
  Run: `PYTHONPATH=.:src python3.12 -B -m unittest tests.unit.test_run_gates -v`
  Expected: the new tests FAIL; existing tests pass.

- [ ] **Step 3: Implement the `BOSS-SEARCH` mode.**
  - **Pins:** `checkpoint`, `policy_sha`, `search_config_sha`.
  - **Preconditions:** every precondition `_evaluate_s3` applies, through a shared helper or the same calls:
    - `check_shared` with one learner revision across arms;
    - `_check_stage2` on both arms;
    - `combat_player == "student"`;
    - a Gym revision in `_gym_v1_2_8()`;
    - equal `stage2` fields;
    - the checkpoint and policy pins.
  - **Play identity:** `_check_s3_play` with `combat_may_differ=False`. Give `_play_identity` a `search_may_differ: bool = False` parameter:
    - the within-arm comparison keeps the `search_*` keys, so every chunk of an arm must agree on them;
    - only the across-arm comparison passes `search_may_differ=True`.
  - **Search fields**, checked on every chunk:
    - a has `search_player`, `search_kinds == ["elite", "boss"]` and `search_config_sha256 ==` the pin;
    - b has no `search_*` keys.
  - **Pins are per gate:** `BOSS_SEARCH_PINS = ("checkpoint", "policy_sha", "search_config_sha")`. `--search-config-sha` is refused on every other gate, and every other gate's pins are refused on `BOSS-SEARCH`.
  - **Rule:** `mean_floor_diff` (a − b) ≥ `BOSS_SEARCH_MIN_MEAN = 1.0`, AND higher > lower, AND exact two-sided McNemar p < 0.05. Higher and lower use the existing `rank_key`, which is (floors reached, Heart victory). Otherwise the verdict is FAIL. The existing censor stop (a has at least 3 more capped runs) gives STOP.
  - **Output JSON** includes:
    - `gate`, `verdict`;
    - `compare`'s fields (`mean_floor_diff`, `mean_floor_diff_ci95`);
    - `higher`, `lower`, `ties`, `p`;
    - per-arm mean floors, censor counts and `heart_victory` counts;
    - the pins.
  - Update the module docstring.

- [ ] **Step 4: Run the tests and confirm they pass.**
  Run: `PYTHONPATH=.:src python3.12 -B -m unittest tests.unit.test_run_gates -v`
  Expected: all pass.

- [ ] **Step 5: Commit.**
  `git commit -m "feat: BOSS-SEARCH pair gate"`

### Task 3 (controller): runs, gate, scaling point and write-up

No implementer. Every run happens at one merged, clean revision of main in the gated root, one container at a time.

- [ ] **Step 1: Merge and run native tests.**
  - Merge the Task 1–2 PRs after review.
  - Move `~/repos/spire-learn-gated` to the merge commit; it must be clean.
  - Run the native routes `full-run-native`, `recipe-eval` and `search-teacher-entry` with `~/scratch/spire-learn/v2-native.sh`. All must pass.

- [ ] **Step 2: Write the run driver** at `~/scratch/spire-learn/boss-search/select.sh`. Copy `~/scratch/spire-learn/stage3/c1/select.sh` with these changes:
  - output under `full-run/boss-search/<label>/chunk-<c>`;
  - `--cpus 8 --memory 24g`, `--parallel 8`, 8 runs per call, 32 chunks;
  - an optional extra-arguments parameter for the search flags.

- [ ] **Step 3: Baseline arm `s1`.** S1 for every fight, pinned policy, seed `2026120101`, all 32 chunks. Every manifest must be clean.

- [ ] **Step 4: Hybrid arm `s1-search`.**
  - Same as the baseline, plus `--search-player teacher:onemove-10x-v2 --teachers configs/neural/search-teacher-gym-1.2.4/teachers-probe.json --search-kinds elite,boss`.
  - Watch chunk 0 with `docker stats`. If its peak memory exceeds 22 GB, stop before chunk 1 and rerun every chunk with `--parallel 6`. That changes neither seeds nor results.

- [ ] **Step 5: Gate.**

  ```
  PYTHONPATH=.:src python3 scripts/neural/run_gates.py pair --gate BOSS-SEARCH --a <s1-search chunks> --b <s1 chunks> \
    --checkpoint dc05eaf0f516bffc9c09acfcf83b7c1a9f171903436182e968ac4eaff64159d6 \
    --policy-sha a0710439eb2e0da01a9a3dbcd7f255d4c22ac7329c36fbdaffb67c9ad5d3e0cc \
    --search-config-sha <onemove-10x-v2 config sha> --out ~/scratch/spire-learn/boss-search/gate.json
  ```

  Record the verdict. Do not tune or rerun on FAIL or STOP; report to the user.

- [ ] **Step 6: Secondary report.** Write a scratch script, `~/scratch/spire-learn/boss-search/report.py`. From each arm's `fights.jsonl` (which now carries `kind` in both arms) and `runs.jsonl` it reports:
  - Act 1, 2 and 3 boss clears;
  - elite fights won and lost;
  - deaths by act and fight kind;
  - Act 3 clears and Heart wins;
  - CPU per run.

- [ ] **Step 7: Scaling point.** Run `~/scratch/spire-learn/boss-probe/parta.sh onemove-32x-v2 8`, then add it to `parta_analyze.py`'s arms. It is descriptive only.

- [ ] **Step 8: Write-up.**
  - Write `docs/neural-boss-time-search.md` with:
    - the probe's Part A table (search results only; no expert-derived numbers);
    - the gate verdict and secondary report;
    - the scaling point;
    - the caveat that the selection panel has been examined before;
    - the RNG-001 and TIME-001 qualifications.
  - Add a status row and a results row to `README.md`.
  - Open a PR with a Codex review, then merge.
