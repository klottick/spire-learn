# DISTILL-10X M1 runbook (headroom rule H)

The linear runbook for M1 of `docs/superpowers/specs/2026-12-14-distill-10x-design.md`. It runs only after the M1 PR
merges, with the user's go-ahead. Every controller call is `dx <verb> …`, the shell function below.

## Shell setup

Define `dx` once per shell. `$HOME` and `G_1` are expanded when `dx` is called, never when it is defined, and `dx`
refuses to run while `G_1` is unset. At R0, after the move, set
`G_1="$(git -C /home/klottick/repos/spire-learn-gated rev-parse HEAD)"` and check that it is the merge SHA.

```bash
dx() {
  python3.12 "$HOME/repos/spire-learn-steps/scripts/neural/distill_10x.py" \
    --state-dir "$HOME/scratch/spire-learn/run-search" \
    --g-run "${G_1:?set G_1 to the merge SHA recorded at R0}" "$@"
}
```

The roots below are fixed; define them in the same shell. `$G` is the ledger header's `root`, and every command `dx`
prints calls `$G`'s scripts.

```bash
G=/home/klottick/repos/spire-learn-gated
A=$G/artifacts/development/neural-combat
DX=$A/distill/gym-1.2.9/distill-10x
FR=$A/full-run/gym-1.2.9/run-search    # recording jobs: $FR/<lane>/<lane>.c-NNN.a1/run
```

## Before every step: `spire-5ir`

Before every step below, including after H and before `dx-col`, read (only) `spire-5ir`. In a step with two lanes
(R4), check again after the first lane settles and before the second lane's `spec`:

```bash
(cd ~/repos/spire-lab && bd show spire-5ir)
```

- **OPEN:** continue.
- **Closed (delivered):** finish and settle the step in hand (its lane closed), report it, write the results doc for
  what was measured, and switch to the self-play track. Don't open the next step.

## A lane step

Every lane step is `dx spec <lane>`, then its three printed commands, in order. `spec` prints JSON: run the `shell`
entries (the same argv as `commands`) one at a time and stop at the first nonzero exit.

1. `cpu_budget.py admit-lane --name <lane> --reservation <r>`, with the C11 limits `--stop-censored-at` and
   `--abandon-cpu-s-per-run` for `dx-rss` and `dx-col` (they are in the printed command);
2. `cpu_budget.py lane --spec ~/scratch/spire-learn/run-search/state/specs/<lane>.json`;
3. `cpu_budget.py close-lane --name <lane>`, only if `lane` exited 0.

`spec` writes `state/specs/<lane>.json` once, by exclusive create, and refuses (exit 6) unless every earlier lane in
`dx-gated`, `dx-smoke-rec`, `dx-smoke-eval`, `dx-rss`, `dx-rs-s1`, `dx-rs-10x`, `dx-col` is settled. Never rerun
`spec` for a lane. Any `lane` exit other than 0 is a STOP: the lane stays open, and every later `spec` refuses.

`spec` also prints the reservation, the project commitment (`commitment_core_h`), the M2 replay reserve (53.8), the
room left for M2 (`room_core_h`) and the ledger's cap and commitment (`ledger`). It refuses (exit 6) unless the
commitment, the reservation and the reserve fit the 205 core-h project cap, and the ledger admits the reservation.

## The steps

**R0. Revision and cap.**
- Merge the M1 PR. Then, in the shell that defined `dx` and the roots, define and run `r0_move` (the block below
  does both; it is the one pin move, and nothing else touches `$G`). It returns nonzero at the first failed check,
  and it switches nothing before every preflight check has passed:
  1. It fetches once (the three checkouts share `/home/klottick/repos/spire-learn/.git`). It takes `origin/main` as
     the merge SHA and verifies that it is a 40-hex commit whose subject is the M1 PR's merge (`… from
     klottick/distill-10x/m1`). If anything else merged after it, it stops for the user.
  2. Both `$G` and `spire-learn-steps` must be clean.
  3. The ledger must be idle. Its `status` must show no open lane, no live job (running or orphaned) and no HALT.
  4. No container may mount `$G`. The runner (`runtime_container.docker_command`) bind-mounts the repo live, as
     `-v $G:$G:ro`, so a container that is running, created, restarting or paused must not have `$G` as a mount
     source.
  5. It switches both checkouts to the merge SHA, detached, and stops if either switch fails.
  6. Both checkouts must then be detached and clean at the SHA. Only then does it set `G_1`.

  ```bash
  r0_move() {
    local repo=/home/klottick/repos/spire-learn steps=/home/klottick/repos/spire-learn-steps
    local state="$HOME/scratch/spire-learn/run-search" sha subject tree out ids mounts
    unset G_1
    git -C "$repo" fetch origin || return 1
    sha="$(git -C "$repo" rev-parse --verify 'origin/main^{commit}')" || return 1
    [[ "$sha" =~ ^[0-9a-f]{40}$ ]] || { echo "R0: origin/main is not a 40-hex commit: $sha" >&2; return 1; }
    subject="$(git -C "$repo" log -1 --format=%s "$sha")" || return 1
    [[ "$subject" == *" from klottick/distill-10x/m1" ]] \
      || { echo "R0: origin/main $sha is not the M1 merge ($subject)" >&2; return 1; }
    for tree in "$G" "$steps"; do
      out="$(git -C "$tree" status --porcelain)" || return 1
      [ -z "$out" ] || { echo "R0: $tree is dirty" >&2; return 1; }
    done
    out="$(python3.12 "$G/scripts/neural/cpu_budget.py" status --state-dir "$state" --cap 700)" || return 1
    python3.12 -c '
  import json, sys
  s = json.load(sys.stdin)
  busy = [name for name, lane in s["lanes"].items() if lane["status"] == "open"]
  live, halt = s["live_jobs"], s["halt"]
  if busy or live or s["halted"] or halt:
      sys.exit(f"R0: the ledger is not idle: open lanes {busy}, live jobs {live}, halt {halt!r}")
  ' <<<"$out" || return 1
    ids="$(docker ps -aq --no-trunc --filter status=running --filter status=created --filter status=restarting \
      --filter status=paused)" || return 1
    if [ -n "$ids" ]; then
      mounts="$(docker inspect --format '{{.Name}}{{range .Mounts}} {{.Source}}{{end}}' $ids)" || return 1
      if grep -F -e " $G" <<<"$mounts"; then
        echo "R0: a container mounts $G" >&2; return 1
      fi
    fi
    git -C "$G" switch --detach "$sha" || return 1
    git -C "$steps" switch --detach "$sha" || return 1
    for tree in "$G" "$steps"; do
      [ "$(git -C "$tree" rev-parse HEAD)" = "$sha" ] || { echo "R0: $tree is not at $sha" >&2; return 1; }
      if git -C "$tree" symbolic-ref -q HEAD >/dev/null; then echo "R0: $tree is not detached" >&2; return 1; fi
      out="$(git -C "$tree" status --porcelain)" || return 1
      [ -z "$out" ] || { echo "R0: $tree is dirty after the switch" >&2; return 1; }
    done
    G_1="$(git -C /home/klottick/repos/spire-learn-gated rev-parse HEAD)"
    echo "R0: G_1=$G_1"
  }
  r0_move
  ```

  Record the printed `G_1`. `dx` refuses (exit 2) unless `$G` is clean at `G_1`. Any nonzero `r0_move` is a STOP.
- Only after `r0_move` returned 0, raise the ledger cap, once, from 750 to exactly 800:

  ```bash
  [ -n "${G_1:-}" ] && python3.12 "$G/scripts/neural/cpu_budget.py" set-cap \
    --state-dir "$HOME/scratch/spire-learn/run-search" --cap 700 \
    --core-h 800 --reason "DISTILL-10X: user approval 2026-12-14 (Q1)"
  ```

**R1. `dx-gated`.** `dx spec dx-gated`, then its three commands. The lane runs the gated selectors
`--repin-129-gym` and `--repin-129-censor` at `G_1`, serially, before any gameplay (`docs/gym-repin.md`). Both must
pass. Its `spec` output shows `ledger.cap_core_h` 800 and `room_core_h` of at least 53.8 for M2.

**R2. The smoke.**
- Lane `dx-smoke-rec` (`dx spec dx-smoke-rec` and its three commands), then `dx sources dx-smoke-rec`.
- Build the smoke panel from the one recorded chunk, then check it:

  ```bash
  python3.12 "$G/scripts/neural/run_cases_entry.py" rs129 --smoke \
    --chunks "$FR/dx-smoke-rec/dx-smoke-rec.c-000.a1/run" --out "$DX/panels/rs129-smoke" \
    && dx panel --smoke --manifest "$DX/panels/rs129-smoke/manifest.json"
  ```

  `dx panel` runs only if the build exited 0. Any nonzero build exit is a STOP: don't check, and don't open the next
  lane.

- Lane `dx-smoke-eval` (its `spec` checks the smoke panel first), then:

  ```bash
  dx headroom --smoke --manifest "$DX/panels/rs129-smoke/manifest.json"
  ```

  It must exit 0 with verdict `SMOKE`. It writes `$DX/gates/headroom-smoke.json` once.

**R3. RS-129.**
- Lane `dx-rss`, then `dx sources dx-rss`. `dx-rss`'s `spec` prints its `limits` (measured from `pl-r29`, c × 1.06);
  `sources` prints `dx_col_limits`, measured from the closed `dx-rss`, for R6.
- Build RS-129 from the 16 recorded chunks, then check it:

  ```bash
  python3.12 "$G/scripts/neural/run_cases_entry.py" rs129 \
    --chunks "$FR"/dx-rss/dx-rss.c-{000..015}.a1/run --out "$DX/panels/rs129" \
    && dx panel --manifest "$DX/panels/rs129/manifest.json"
  ```

  `dx panel` runs only if the build exited 0. Record the panel SHA (`panel_sha256`).
- Any nonzero build exit is a STOP. A short stratum (`run_cases_entry: refused: …`, exit 2) is a STOP for a ruling.

**R4. The arms.** Lane `dx-rs-s1`, then lane `dx-rs-10x`, in that order. Each `spec` checks RS-129 against `dx-rss`
first; `dx-rs-10x`'s also checks the pinned teachers file. Repeat the `spire-5ir` check after `dx-rs-s1` settles and
before `dx spec dx-rs-10x`. If `spire-5ir` was delivered while S1 ran, don't book the 10× lane.

**R5. H.**

```bash
dx headroom --manifest "$DX/panels/rs129/manifest.json"
```

It writes `$DX/gates/headroom.json` once, by exclusive create.
- **Exit 0, PASS:** go to R6, after the `spire-5ir` check.
- **Exit 5, FAIL:** stop (the user's ruling of 2026-12-14: on an H FAIL, just stop, with no report panel). Record the
  FAIL, write the results doc (R7) and close the epic as FAIL. Learn pauses until `spire-5ir`.
- **Exit 2, VOID:** STOP for the user.

**R6. Collection (PASS only).** Lane `dx-col`. Its `spec` re-derives H and refuses without a matching PASS document
(an edited or foreign document is exit 2; no document or a FAIL is exit 6). Then `dx sources dx-col`.

**R7. Results.**
- `docs/neural-distill-10x-results.md`, in its own PR. It records:
  - the revision (`G_1`), its dirty state and the Gym pin (`7130cd19`, epoch `gym-1.2.9`);
  - the panel SHA;
  - the H document;
  - every lane's spend;
  - the collection's measured c: `dx-col`'s reconciled charge (`cpu_budget.py status`, its
    `lanes."dx-col".reconciled_cpu_s`) divided by its completed runs (the 16,384 runs its 64 chunk summaries tile, as
    `dx sources dx-col` checks);
  - the collection's supply: the elite and boss fight starts with `start_class` `supported`, counted from the 64
    attested `run/fight_starts.jsonl` files, each read against the digest `dx sources dx-col` prints
    (`fight_starts_sha256`);
  - the RNG-001 and TIME-001 qualifications;
  - that results are simulator results, not original-game transfer.
- Update beads `spire_learn-stp`, `-dj9` and `-dlm`.
- On a PASS, M2's plan is written next, under the spec's "M2 outline". Its design target is one code PR.

## STOP list

These are STOPs:
- any job failure, a timeout included (there is no spare);
- a C11 trip (supervisor exit 6: 82 censored runs in `dx-rss`, 328 in `dx-col`, or more than 5 CPU-s per completed
  run);
- any other nonzero `lane` exit;
- any nonzero `run_cases_entry.py` build exit (R2, R3), and any nonzero `r0_move` (R0);
- a controller exit 2 or 6;
- the project cap (205 core-h, with the 53.8 M2 reserve) or the ledger cap (800).

No replay without a user ruling. A simulator fault outside Ruling 2 also abandons the project.

## Exits

The controller's exits are `pg_long`'s:

| Exit | Meaning |
|---|---|
| 0 | OK; for `headroom`, PASS (or SMOKE with `--smoke`) |
| 5 | FAIL (`headroom` only) |
| 2 | VOID, or an input error (bad `--g-run` or `--state-dir`, `$G` not clean at `G_1`, a breached evidence contract) |
| 6 | STOP (an unsettled earlier lane, a reused lane name, the project or ledger cap, a HALTed ledger, no H PASS) |

# DISTILL-10X M2 runbook (S1b)

The linear runbook for M2 of `docs/superpowers/plans/2026-12-15-distill-10x-m2.md`. It runs only after the M2 PR
merges, with the user's go-ahead. M1's text above stays as it ran. Every controller call is `dx <verb> …`: M1's shell
function with `G_1` replaced by `G_RUN`, M2's pin (`G_2`, or `G_3` after a replay's pin move).

## M2 shell setup

Define `dx` once per shell. `$HOME` and `G_RUN` are expanded when `dx` is called, never when it is defined, and `dx`
refuses to run while `G_RUN` is unset. `dx` refuses (exit 2) unless `$G` is clean at `G_RUN`.

```bash
dx() {
  python3.12 "$HOME/repos/spire-learn-steps/scripts/neural/distill_10x.py" \
    --state-dir "$HOME/scratch/spire-learn/run-search" \
    --g-run "${G_RUN:?set G_RUN to the latest M2 pin recorded at M2-R0: G_3 if recorded, else G_2}" "$@"
}
```

The roots are M1's, with S1's import. Define them in the same shell. In a later shell, after M2-R0, set `G_RUN` from
the latest pin record, `G_3` if it exists, else `G_2`:

```bash
G_RUN="$(cat ~/scratch/spire-learn/distill-10x/G_3 2>/dev/null || cat ~/scratch/spire-learn/distill-10x/G_2)"
```

```bash
G=/home/klottick/repos/spire-learn-gated
A=$G/artifacts/development/neural-combat
DX=$A/distill/gym-1.2.9/distill-10x
S1=$A/epoch-import/gym-1.2.9/s1
FR=$A/full-run/gym-1.2.9/run-search    # recording jobs: $FR/<lane>/<lane>.c-NNN.a1/run
```

## Before every step: `spire-5ir`

Before every step below, read (only) `spire-5ir`, as in M1. In a step with more than one lane, check again after each
lane settles and before the next lane's `spec`:

```bash
(cd ~/repos/spire-lab && bd show spire-5ir)
```

- **OPEN:** continue.
- **Closed (delivered):** finish and settle the step in hand, report, and switch to the self-play track. Don't open
  the next step.

## An M2 lane step

Every lane step is `dx spec <lane>` and its three printed commands, in order, as in M1: `cpu_budget.py admit-lane`,
`cpu_budget.py lane --spec …` and `cpu_budget.py close-lane`, the last only if `lane` exited 0. Any nonzero exit is a
STOP.

A controller call in a lane step (`spec`, or the step's own `dx` verb) can STOP with exit 6 or be VOID with exit 2
(a breached evidence contract, such as a changed collection manifest). Either exit ends the step: run none of the
printed commands and open no later step.

`spec` writes `state/specs/<lane>.json` once, by exclusive create. Never rerun `spec` for a lane. It refuses (exit 6,
or exit 2 when the evidence it reads is breached) unless:
- every earlier M2 lane is settled at `G_RUN` (a replayed lane through its replay `<lane>-2`);
- M1's `dx-rss` and `dx-col` are settled at `G_1` (their specs regenerated byte for byte) and H's PASS re-derives;
- the lane's own prerequisite holds;
- the booking forecast fits the 240 core-h project cap and, separately, the ledger's 800, and the ledger admits the
  reservation.

`spec dx2-lab` also refuses (exit 6) when the last-launch floor is above the approved reservation.

## The M2 steps

- **M2-R0. The pin move.** It is interactive, one command at a time, checking every exit. It carries M1's ruling
  forward. Any failed check is a STOP.
  - Take the merge SHA from the M2 PR, and check that it is a 40-hex commit:

    ```bash
    git -C /home/klottick/repos/spire-learn fetch origin
    sha="$(gh pr view <M2 PR> --json mergeCommit -q .mergeCommit.oid)"
    [[ "$sha" =~ ^[0-9a-f]{40}$ ]] && git -C /home/klottick/repos/spire-learn cat-file -e "$sha^{commit}" \
      && echo "M2-R0: merge $sha"
    ```

  - Both checkouts must be clean. Each command must print nothing:

    ```bash
    git -C "$G" status --porcelain
    git -C /home/klottick/repos/spire-learn-steps status --porcelain
    ```

  - The ledger must be idle: no open lane, no live job (running or orphaned) and no HALT. Read them in the output of:

    ```bash
    python3.12 "$G/scripts/neural/cpu_budget.py" status --state-dir "$HOME/scratch/spire-learn/run-search" --cap 700
    ```

  - No container may mount `$G`. List the containers, then inspect their mounts, each command checked on its own:
    a nonzero exit from `docker ps` or `docker inspect` is a STOP, never an empty list. Only after both exited 0 is
    the mount list read:

    ```bash
    ids="$(docker ps -aq --no-trunc --filter status=running --filter status=created --filter status=restarting \
      --filter status=paused)"; echo "docker ps exit $?"
    ```

    The printed exit must be 0. If `ids` is empty, no container exists and the check passes. Otherwise:

    ```bash
    mounts="$(docker inspect --format '{{.Name}}{{range .Mounts}} {{.Source}}{{end}}' $ids)"; echo "docker inspect exit $?"
    ```

    The printed exit must be 0. Then this must print no container:

    ```bash
    grep -F -e " $G" <<<"$mounts"
    ```

  - Run no other launcher during the switch.
  - Switch `$G` and `spire-learn-steps` detached to the SHA:

    ```bash
    git -C "$G" switch --detach "$sha"
    git -C /home/klottick/repos/spire-learn-steps switch --detach "$sha"
    ```

  - Verify each checkout's HEAD, that it is detached, and that it is clean. For each of `"$G"` and
    `/home/klottick/repos/spire-learn-steps` as `tree`: `git -C "$tree" rev-parse HEAD` prints the SHA,
    `git -C "$tree" symbolic-ref -q HEAD` exits nonzero, and `git -C "$tree" status --porcelain` prints nothing.
  - Set `G_2` from the verified SHA, and record it (never overwriting a record):

    ```bash
    G_2="$(git -C "$G" rev-parse HEAD)"
    [ "$G_2" = "$sha" ] && mkdir -p ~/scratch/spire-learn/distill-10x \
      && (set -C; printf '%s\n' "$G_2" > ~/scratch/spire-learn/distill-10x/G_2) && G_RUN="$G_2"
    ```

  - The ledger cap stays 800. M2's project cap (240 core-h) is the controller's own.
  - Then lane `dx2-gated`. It runs, serially at `G_RUN`, the gated selectors `--distill-10x`, `--distill-train`,
    `--repin-129-gym` and `--repin-129-censor`. Each must pass; a skipped test fails its selector. The native
    labeller is exercised at `G_RUN` by the smoke label lane `dx2-smoke-lab` (M2-R1). The old gym-1.2.4 label container
    tests (`--distill-native`, `--distill-runcases`) are not run at this epoch: they refuse their gym-1.2.4 inputs on
    v1.2.9 (`docs/gym-repin.md:182`).
- **M2-R1. The smoke.** A smoke failure is a STOP and becomes a fix PR. It is replayed only on a user ruling
  (Replaying a failed M2 lane).
  - Lane `dx2-smoke-rec`, then `dx sources dx2-smoke-rec`. Its `lane` and `jobs[0].job` name the recording the
    collection is built from: `dx2-smoke-rec`'s own, or its replay `dx2-smoke-rec-2`'s.
  - Build the smoke collection from that one recorded chunk, then check it. Each command runs only if the one before
    it exited 0:

    ```bash
    pick='import json, sys; d = json.load(sys.stdin); print(d["lane"], d["jobs"][0]["job"], sep="/")'
    sources="$(dx sources dx2-smoke-rec)" && chunk="$(python3.12 -c "$pick" <<<"$sources")" \
      && python3.12 "$G/scripts/neural/run_cases_entry.py" train --cycle 3 --selection elite-boss-v1 \
        --chunks "$FR/$chunk/run" --out "$DX/smoke/run-cases" \
      && dx collection --smoke --manifest "$DX/smoke/run-cases/manifest.json"
    ```

  - Lane `dx2-smoke-lab`, then `dx dataset --smoke`.
  - Lane `dx2-smoke-train`.
  - Lane `dx2-smoke-rep`, then `dx smoke`, which must exit 0. It writes `$DX/gates/m2-smoke.json` once, with verdict
    `SMOKE`.
- **M2-R2. Replays.** Lane `dx2-rs-s1`, then lane `dx2-rs-10x`.
- **M2-R3. Collection and the first chunk.**
  - `dx sources dx-col`.
  - Build the collection from `dx-col`'s 64 chunks, then check it. `dx collection` runs only if the build exited 0:

    ```bash
    python3.12 "$G/scripts/neural/run_cases_entry.py" train --cycle 2 --selection elite-boss-v1 \
      --chunks "$FR"/dx-col/dx-col.c-{000..063}.a1/run --out "$DX/run-cases/dx-c2" \
      && dx collection --manifest "$DX/run-cases/dx-c2/manifest.json"
    ```

  - Lane `dx2-lab1`, then `dx projection`. It writes `$DX/gates/projection.json` once.
    - **GO** (exit 0): continue to M2-R4.
    - **ABANDON** (exit 6, verdict ABANDON): write the results doc; the project ends.
    - **STOP** (exit 6): ask the user about a smaller booking (or, for the last-launch floor, the higher booking).
- **M2-R4. Labels.**
  - Lane `dx2-lab`. After one failed chunk, resume only on the user's ruling (Resuming bulk labelling after a failed
    chunk).
  - Then `dx dataset`. Record the dataset SHA, `fault_dropped`, `zero_row` and `escaped`.
- **M2-R5. S1b.**
  - Lane `dx2-train`.
  - Then `dx admit`, then `dx student`. Record the seq.
  - An admission or evidence failure is a STOP.
- **M2-R6. Gate.**
  - Lane `dx2-rs-s1b`, then `dx gate`. It writes `$DX/gates/gate.json` once.
  - Exit 0 (PASS) or 5 (FAIL): go on to M2-R7. There is no retuning and no appeal.
  - Exit 2 (VOID): STOP.
- **M2-R7. Report.** Lanes `dx2-rep-s1`, `dx2-rep-s1b` and `dx2-rep-10x`, then `dx report`. It writes
  `$DX/gates/report.json` once.
- **M2-R8. Results.** Write the M2 results doc in its own PR. It records:
  - `G_2` (and `G_3`, after a replay's pin move), its clean state and the Gym pin, and `G_C` (fix 2's controller
    pin, `spire-learn-steps` only) after a resume, and `G_C2` (fix 3's) after the drop;
  - every document's SHA;
  - the label counts, and after the drop: shard 20012 and its 256 planned fights left out (9,458 labelled), both
    failed jobs and their charge, and that the stuck fight is unknown;
  - the realised passes over the train rows: `counters.rows_seen / dataset.train_prefix_rows`, from the train
    `summary.json`. Do not use its `passes`, which counts the permutations started: it reads 6 where about 5.77
    passes were consumed;
  - the gate and the report;
  - spend by lane;
  - RNG-001 and TIME-001, and that these are simulator results, not transfer to the original game.

  Close `spire_learn-2xw` and `spire_learn-stp`. On a PASS, S1b becomes the elite/boss evaluation player and Fable
  brings `sil.6`. On a FAIL, Learn pauses until `spire-5ir`.

## M2 STOP list

These are STOPs:
- any job failure, a timeout included (there is no spare);
- any nonzero `lane` exit;
- a controller exit 2 or 6;
- a forecast refusal;
- a count other than `PLANNED`;
- a smoke failure;
- an admission failure;
- the project cap or the ledger cap;
- any fault outside Ruling 2.

No replay, and no resume, without a user ruling.

## Replaying a failed M2 lane

A failed M2 lane `L` is replayed only on a user ruling, recorded in the ledger, and each lane at most once, as
`L-2`. Run each command on its own and stop at the first nonzero exit:

1. Close the failed lane, then record the ruling by clearing its HALT:

   ```bash
   python3.12 "$G/scripts/neural/cpu_budget.py" close-lane --state-dir "$HOME/scratch/spire-learn/run-search" \
     --cap 700 --name L
   python3.12 "$G/scripts/neural/cpu_budget.py" clear-halt --state-dir "$HOME/scratch/spire-learn/run-search" \
     --cap 700 --reason "<the user's ruling>"
   ```

2. If a fix PR changed main, redo M2-R0's pin move to that PR's merge SHA, with every check as written there. Record
   the new pin as `G_3`, never overwriting `G_2`, and set `G_RUN` from it:

   ```bash
   G_3="$(git -C "$G" rev-parse HEAD)"
   [ "$G_3" = "$sha" ] && (set -C; printf '%s\n' "$G_3" > ~/scratch/spire-learn/distill-10x/G_3) && G_RUN="$G_3"
   ```

   Every M2 lane settles at `G_RUN`, so a pin move is possible only while no M2 lane has settled yet (as when
   `dx2-gated` fails). Otherwise stop for a user ruling.
3. Run lane `L-2` as an M2 lane step: `dx spec L-2` and its three printed commands. `spec L-2` writes exactly `L`'s
   spec under the name `L-2` (job IDs `L-2.<label>.a1`), after `L`'s predecessors, prerequisite and forecast. It
   refuses (exit 6) unless `L` is closed, a HALT in the ledger's history names `L`, the ledger is not HALTed now and
   `L-2` was never specced or admitted. `spec L-3` always refuses (exit 6).

Every later M2 lane runs at that same `G_RUN`. Each reads `L` through `L-2`; `L` itself is never settled, and its
charge stays in the project commitment. `dx2-lab`'s prerequisite re-derives the GO projection from the commitments
now, and the stored projection records them as they stood before `dx2-lab` was booked. So `spec dx2-lab-2` refuses
(exit 6) whenever the failed lane's reconciled charge changes the projection, which any positive charge does; that
needs its own user ruling. A failure reconciled at zero CPU-s can leave the stored GO matching, and then the usual
replay checks apply.

M2-R3's `dx-col` paths need no such change: `dx-col` is an M1 lane, and M1's lanes are never replayed.

## Resuming bulk labelling after a failed chunk

This is the user's ruling of 2026-12-16 ("Fix PR, then resume"), not a replay. `dx2-lab` stopped when one job
(`dx2-lab.s-20012.a1`) timed out: its other booked jobs succeeded and the rest never started. The pre-registered 9,714
fights stay. Only the unfinished shards are labelled: the failed job's shard first and alone, under a four-hour
bound, then the shards whose job never started. Fix 2 changes only the controller (`distill_10x.py`), never code
that runs in a container. Run each command on its own and stop at the first nonzero exit:

1. Close `dx2-lab`, then record the ruling by clearing its HALT:

   ```bash
   python3.12 "$G/scripts/neural/cpu_budget.py" close-lane --state-dir "$HOME/scratch/spire-learn/run-search" \
     --cap 700 --name dx2-lab
   python3.12 "$G/scripts/neural/cpu_budget.py" clear-halt --state-dir "$HOME/scratch/spire-learn/run-search" \
     --cap 700 --reason "<the user's ruling>"
   ```

2. Move only `spire-learn-steps` to fix 2's merge SHA `G_C`, with M2-R0's checks for that checkout:
   - take the merge SHA from the fix PR and check that it is a 40-hex commit, as in M2-R0;
   - `git -C /home/klottick/repos/spire-learn-steps status --porcelain` must print nothing;
   - `git -C /home/klottick/repos/spire-learn-steps switch --detach "$sha"`;
   - its HEAD must be the SHA, detached (`symbolic-ref -q HEAD` exits nonzero) and clean.

   Then record `G_C`, never overwriting a record:

   ```bash
   G_C="$(git -C /home/klottick/repos/spire-learn-steps rev-parse HEAD)"
   [ "$G_C" = "$sha" ] && (set -C; printf '%s\n' "$G_C" > ~/scratch/spire-learn/distill-10x/G_C)
   ```

   `$G` and `G_RUN` stay at `G_3`: never switch `$G`, and never set `G_RUN` to `G_C`. Every settled M2 lane settles
   only at `G_3`, and every container runs from `$G`. `dx` keeps `--g-run "$G_RUN"` (`G_3`) and refuses (exit 2)
   unless `$G` is clean there. The controller never needs its own checkout at `G_RUN`.
3. Lane `dx2-lab-s` (the straggler), as an M2 lane step: `dx spec dx2-lab-s` and its three printed commands. It
   labels shard 20012 alone (job `dx2-lab-s.s-20012.a1`), parallel 1, with a 14,400 s timeout, booked at its bound
   (32.666667 core-h).
4. Lane `dx2-lab-r` (the rest): `dx spec dx2-lab-r` and its three printed commands. It labels shards 20016-20038 in
   shard order (jobs `dx2-lab-r.s-20016.a1` onwards), parallel 2, with `dx2-lab`'s 4,380 s timeout, booked
   `ceil_core_h(1.5 x c1 x F_U / 3600)`.
5. `dx dataset`, recorded as in M2-R4, then on to M2-R5. `labels dx2-lab`, `dataset`, `admit` and every later read
   take `dx2-lab`'s successful jobs, `dx2-lab-s` and `dx2-lab-r` together, each shard of 20001-20038 exactly once:
   `dx labels dx2-lab` refuses (exit 6) until both resume lanes have settled, then reports all 38 shards. The failed
   job is never read, and its charge stays in the project commitment.

Each resume lane's job is exactly `dx2-lab`'s for its shard (seed, teacher, collection pin,
`--drop-fault-censored`). Only the job ID and directory, and the straggler's timeout, differ. `spec dx2-lab-s` and
`spec dx2-lab-r` refuse (exit 6) unless:
- `dx2-lab` is closed and was never replayed, the ledger's history holds exactly one HALT naming it, and that HALT
  names one failed job of its schedule;
- the ledger is not HALTed now;
- every other booked `dx2-lab` job succeeded at `G_RUN`, every job never booked never started, the failed job's
  record and booking both show status `failed`, and every booked record agrees with its booking;
- the stored GO projection's `lab1` is `c1` re-derived now, and the collection checks again (the whole projection is
  not re-derived: it recorded the commitments before `dx2-lab` ran);
- the forecast fits the 240 core-h project cap and, separately, the ledger's 800.

`dx2-lab-r` also needs `dx2-lab-s` settled, and refuses (exit 6) when its last-launch floor is above its reservation.
After a `dx2-lab` that settled normally, both lanes refuse and are skipped. Neither lane is replayed: `spec
dx2-lab-s-2` and `spec dx2-lab-r-2` refuse (exit 6), and so does `spec dx2-lab-2` once a resume lane exists.

A timeout or failure in either lane is a STOP. After a `dx2-lab-s` timeout, the user decides between dropping the
shard and stopping.

The worksheet at the state `dx2-lab` stopped in (c1 = 40.799175 CPU-s per fight):

| Figure | Value |
|---|---:|
| `dx2-lab`'s reconciled charge (core-h) | 44.27 |
| C after `close-lane dx2-lab` (core-h) | 91.20 |
| `dx2-lab-s`: R_s = 8 x (14,400 + 300) / 3,600 (core-h) | 32.666667 |
| `dx2-lab-s`: E_s = c1 x 256 / 3,600 (core-h) | 2.90 |
| `dx2-lab-r`: F_U (fights) | 5,618 |
| `dx2-lab-r`: R_r = ceil_core_h(1.5 x c1 x F_U / 3,600) (core-h) | 95.504069 |
| `dx2-lab-r`: E_r = c1 x F_U / 3,600 (core-h) | 63.67 |
| `dx2-lab-r`: last-launch floor (core-h, a check) | 81.28 |
| Forecast need at `dx2-lab-s` (peak at `dx2-train`; cap 240) | 190.44 |
| Ledger need at `dx2-lab-s` (cap 800) | 757.13 |

## Dropping shard 20012 (user ruling 2026-12-17)

`dx2-lab-s` ran shard 20012 alone and timed out again at its 14,400 s bound (job `dx2-lab-s.s-20012.a1`, exit 124,
no output); one worker spent the four hours on a single fight. The user ruled "Drop 20012, finish M2": the shard's
256 planned train fights leave the labelled set, so the dataset covers 9,458 fights. `dx2-lab-r` labels the 23
unstarted shards, and M2 continues as planned. Fix 3 changes only the controller (`DROPPED_SHARDS = (20012,)` in
`distill_10x.py`). Run each command on its own and stop at the first nonzero exit:

1. Close `dx2-lab-s`, then record the ruling by clearing its HALT:

   ```bash
   python3.12 "$G/scripts/neural/cpu_budget.py" close-lane --state-dir "$HOME/scratch/spire-learn/run-search" \
     --cap 700 --name dx2-lab-s
   python3.12 "$G/scripts/neural/cpu_budget.py" clear-halt --state-dir "$HOME/scratch/spire-learn/run-search" \
     --cap 700 --reason "<the user's ruling>"
   ```

2. Move only `spire-learn-steps` to fix 3's merge SHA, with fix 2's checks for that checkout (step 2 of "Resuming
   bulk labelling after a failed chunk"), and record it as `G_C2`, never overwriting `G_C` or any other record:

   ```bash
   G_C2="$(git -C /home/klottick/repos/spire-learn-steps rev-parse HEAD)"
   [ "$G_C2" = "$sha" ] && (set -C; printf '%s\n' "$G_C2" > ~/scratch/spire-learn/distill-10x/G_C2)
   ```

   `$G` and `G_RUN` stay at `G_3`: never switch `$G`, and never set `G_RUN` to `G_C2`.
3. Lane `dx2-lab-r`: `dx spec dx2-lab-r` and its three printed commands. Its spec is the one fix 2 renders: shards
   20016-20038 in shard order, parallel 2, at `dx2-lab`'s 4,380 s timeout, booked `ceil_core_h(1.5 x c1 x F_U /
   3600)` = 95.504069 core-h, with its last-launch floor (81.28) a check.
4. `dx labels dx2-lab`. It refuses (exit 6) until `dx2-lab-r` has settled, then reports 37 shards: `dx2-lab`'s 14
   successes and `dx2-lab-r`'s 23, every shard of 20001-20038 but 20012 exactly once.
5. `dx dataset`, recorded as in M2-R4. Its document also records `dropped_shards` `[20012]`, `dropped_fights`
   (256, from the manifest), `dropped_jobs`, `planned_fights` 9,458 with `planned_fights_by_split`, and the ruling
   (`drop_ruling`). The collection is unchanged and still checks as `PLANNED` (9,714 fights): only the labelled set
   shrinks. Projected passes use the real train rows. Then on to M2-R5.

The drop holds only when `dx2-lab-s` is closed, the ledger's history holds exactly one HALT naming it (its one job,
failed), that job's record and booking both say `failed`, the record is valid against its booking and its end shows
a runner timeout, `dx2-lab`'s failed job of the same shard also timed out, both failed jobs' learners were clean at
`G_RUN`, its shard is exactly `DROPPED_SHARDS`, and the ledger is not HALTed now. In any other state the reading is
fix 2's: `dx2-lab-r` and every later lane need `dx2-lab-s` settled, and refuse (exit 6). While the ledger is HALTed,
every command that depends on the drop refuses (exit 6): `labels dx2-lab`, `dataset`, `admit`, `student`, `gate`,
`report` and every later M2 `spec`. Nothing continues until the user's ruling clears the HALT. In the drop, `dx2-lab-s` is never settled and never read: no
output of shard 20012, from either failed job, enters the labels, and `dx2-lab-s`'s charge stays in the project
commitment. A timeout or failure in `dx2-lab-r` is a STOP.

The M2 results doc must report the drop: shard 20012 and its 256 planned train fights left the labelled set (9,458
of the 9,714 planned fights labelled), both failed jobs and their charge, and that the fight that stalled the worker
for four hours is unknown (neither failed job left any output to identify it).

The worksheet at the state `dx2-lab-s` stopped in (c1 = 40.799175 CPU-s per fight):

| Figure | Value |
|---|---:|
| `dx2-lab-s`'s reconciled charge (core-h) | 6.59 |
| C after `close-lane dx2-lab-s` (core-h) | 97.80 |
| Ledger committed after `close-lane dx2-lab-s` (core-h) | 664.48 |
| `dx2-lab-r`: F_U (fights) | 5,618 |
| `dx2-lab-r`: R_r = ceil_core_h(1.5 x c1 x F_U / 3,600) (core-h) | 95.504069 |
| `dx2-lab-r`: E_r = c1 x F_U / 3,600 (core-h) | 63.67 |
| `dx2-lab-r`: last-launch floor (core-h, a check) | 81.28 |
| Forecast need at `dx2-lab-r` (peak at `dx2-train`; cap 240) | 194.13 |
| Ledger need at `dx2-lab-r` (cap 800) | 760.82 |

## M2 cost table (core-h, expected)

| Item | Core-h |
|---|---:|
| `dx2-gated` and the smoke (five lanes) | 1.8 |
| RS-129 replays (S1 0.09, 10× 11.76) | 11.85 |
| Labels (9,714 fights at 39.72 CPU-s) | 107.2 |
| Fine-tune on CPU (expected; booked at the fixed four-hour bound, 32.67) | 5.8 |
| S1b on RS-129 | 0.09 |
| Report (S1 0.67, S1b 0.67, 10× 11.81) | 13.15 |
| **M2 expected** | **139.9** |
| **Project** (M1's 28.71 plus M2) | **168.6 of 240** |

- **Peak.** The forecast peaks at 201.7 core-h (ledger 768.4) at the label booking.
- **Ledger.** It is expected to end near 735 of 800.

## M2 decisions

The plan's questions are settled:
1. **Fixed step count** (the user, 2026-12-15): 2,625 steps, fixed. The 224k rows are total rows, so this gives
   about 5.8 passes over the projected 233k train rows, and the realised passes are reported.
2. **Selection** (the user, 2026-12-15): uniform `dx-keep`, 9,714 fights (80% in Act 1).
3. **Fine-tune booking** (the coordinator's round-2 ruling): a fixed four-hour bound, 32.666667 core-h. The 100-step
   smoke fine-tune only checks warm start and publication.

## M2 exits

| Exit | Meaning |
|---|---|
| 0 | OK: PASS (`gate`), GO (`projection`) or SMOKE (`smoke`) |
| 5 | FAIL (`gate` only) |
| 2 | VOID, or an input error (bad `--g-run` or `--state-dir`, `$G` not clean at `G_RUN`, a breached evidence contract) |
| 6 | STOP, ABANDON included (an unsettled earlier lane, a reused lane name, a forecast or cap refusal, a HALTed ledger) |
