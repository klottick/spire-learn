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

Before every step below, including after H and before `dx-col`, read (only) `spire-5ir`:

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
- Merge the M1 PR. Then move `$G` and `spire-learn-steps` to the merge, detached (the one pin move; nothing else
  touches `$G`):

  ```bash
  git -C /home/klottick/repos/spire-learn fetch origin
  git -C /home/klottick/repos/spire-learn-gated switch --detach <merge SHA>
  git -C /home/klottick/repos/spire-learn-steps switch --detach <merge SHA>
  G_1="$(git -C /home/klottick/repos/spire-learn-gated rev-parse HEAD)"
  git -C /home/klottick/repos/spire-learn-gated status --porcelain    # must print nothing
  ```

  Check that `G_1` is the merge SHA and record it. `dx` refuses (exit 2) unless `$G` is clean at `G_1`.
- Raise the ledger cap, once, from 750 to exactly 800:

  ```bash
  python3.12 $G/scripts/neural/cpu_budget.py set-cap --state-dir "$HOME/scratch/spire-learn/run-search" --cap 700 \
    --core-h 800 --reason "DISTILL-10X: user approval 2026-12-14 (Q1)"
  ```

**R1. `dx-gated`.** `dx spec dx-gated`, then its three commands. The lane runs the gated selectors
`--repin-129-gym` and `--repin-129-censor` at `G_1`, serially, before any gameplay (`docs/gym-repin.md`). Both must
pass. Its `spec` output shows `ledger.cap_core_h` 800 and `room_core_h` of at least 53.8 for M2.

**R2. The smoke.**
- Lane `dx-smoke-rec` (`dx spec dx-smoke-rec` and its three commands), then `dx sources dx-smoke-rec`.
- Build the smoke panel from the one recorded chunk, then check it:

  ```bash
  python3.12 $G/scripts/neural/run_cases_entry.py rs129 --smoke \
    --chunks $FR/dx-smoke-rec/dx-smoke-rec.c-000.a1/run --out $DX/panels/rs129-smoke
  dx panel --smoke --manifest $DX/panels/rs129-smoke/manifest.json
  ```

- Lane `dx-smoke-eval` (its `spec` checks the smoke panel first), then:

  ```bash
  dx headroom --smoke --manifest $DX/panels/rs129-smoke/manifest.json
  ```

  It must exit 0 with verdict `SMOKE`. It writes `$DX/gates/headroom-smoke.json` once.

**R3. RS-129.**
- Lane `dx-rss`, then `dx sources dx-rss`. `dx-rss`'s `spec` prints its `limits` (measured from `pl-r29`, c × 1.06);
  `sources` prints `dx_col_limits`, measured from the closed `dx-rss`, for R6.
- Build RS-129 from the 16 recorded chunks, then check it:

  ```bash
  python3.12 $G/scripts/neural/run_cases_entry.py rs129 \
    --chunks $FR/dx-rss/dx-rss.c-{000..015}.a1/run --out $DX/panels/rs129
  dx panel --manifest $DX/panels/rs129/manifest.json
  ```

  Record the panel SHA (`panel_sha256`).
- A short stratum (`run_cases_entry: refused: …`, exit 2) is a STOP for a ruling.

**R4. The arms.** Lane `dx-rs-s1`, then lane `dx-rs-10x`, in that order. Each `spec` checks RS-129 against `dx-rss`
first; `dx-rs-10x`'s also checks the pinned teachers file.

**R5. H.**

```bash
dx headroom --manifest $DX/panels/rs129/manifest.json
```

It writes `$DX/gates/headroom.json` once, by exclusive create.
- **Exit 0, PASS:** go to R6, after the `spire-5ir` check.
- **Exit 5, FAIL:** stop. Write the results doc, close the epic as FAIL, and Learn pauses until `spire-5ir`. Raise
  open question 1 (the two-arm report panel) with the user.
- **Exit 2, VOID:** STOP for the user.

**R6. Collection (PASS only).** Lane `dx-col`. Its `spec` re-derives H and refuses without a matching PASS document
(an edited or foreign document is exit 2; no document or a FAIL is exit 6). Then `dx sources dx-col`.

**R7. Results.**
- `docs/neural-distill-10x-results.md`, in its own PR. It records:
  - the revision (`G_1`), its dirty state and the Gym pin (`7130cd19`, epoch `gym-1.2.9`);
  - the panel SHA;
  - the H document;
  - every lane's spend;
  - the collection's measured c and supply;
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
