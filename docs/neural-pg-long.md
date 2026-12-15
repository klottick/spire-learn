# PG-LONG: plain S1 run-policy PG in gated blocks (runbook)

**Closed (2026-12-12).** Block 1 passed and block 2 failed Gate PG-LONG, so the project is closed. Results: [`docs/neural-pg-long-results.md`](neural-pg-long-results.md).

PG-LONG continues stage-A run-policy PG from the A2 round-12 policy (`e3574946…`, config `run-search-a2.toml`
unchanged, 16,384 runs per round, S1 combat, no search lanes). It runs in blocks of 8 rounds, and a pre-registered gate
on the rollouts themselves ends each block. The decision is `~/scratch/spire-learn/decisions/2026-12-11-next-steps-fable.md`.
This page covers how the controller runs it. Results go in a separate document.

## Setup

- `$G` (`/home/klottick/repos/spire-learn-gated`) stays detached and clean at G_RUN `3319f3d`. Every container and
  admission command calls `$G`'s scripts.
- `scripts/neural/pg_long.py` runs from the detached worktree `/home/klottick/repos/spire-learn-steps`, as M1's step
  generator did.
- The ledger is M1's: state dir `~/scratch/spire-learn/run-search`, base cap 700, raised to 750. M1 spent 351.2 core-h.
- **M1's last HALT** (`lane b-r10: second failure`) blocks every admission until the user clears it. `round` refuses
  while any HALT is present.

```sh
P="python3.12 /home/klottick/repos/spire-learn-steps/scripts/neural/pg_long.py"
$P init --g-run 3319f3d52e72fe22d3188bb190afeba5327778a5 --block-cap 160   # once
$P status                                                                   # state, block spend, next action
```

`init` takes only the approved values: `--g-run 3319f3d52e72fe22d3188bb190afeba5327778a5` and `--block-cap 160`.
It refuses if `state/pg-long.json` exists or `$G` is not clean at that revision. It also refuses unless
`state/a2.json` is the A2 round-12 arm that the registry holds: the policy of `a2-u12.update.a1` and the arm of lane
`a2-s12`. It records `r0-sel`'s arm seq for the acceptance gate. The state file is
`~/scratch/spire-learn/run-search/state/pg-long.json`, replaced atomically under `state/pg-long.lock`.

## A round

```sh
$P round --round K        # prints round K's next step as JSON: run its "commands" in order, stop at the first nonzero exit
# ... repeat until the step is "acceptance"; run its stage2-round, then:
$P accept --round K --exit N
```

A round is M1's stage-A round under new lane names. Each step needs what the step before it admitted, so `round`
prints one step at a time. It derives that step from the ledger's lanes and the registry's entries. These are the
steps:

1. **rollouts**, in lane `pl-r<K>`: `admit-lane` (stop at 328 censored runs), then `lane` on
   `state/specs/pg-long-pl-r<K>.json`, then `close-lane`. The lane runs 64 sampled chunks of 256 runs and the spare
   `c-064`, played by the arm's policy.
2. **admit-batch**: production scope, round K, the arm's SHA as parent, `--scheduled 0:16384`, `--search-identity none`.
   If one chunk failed and the spare played, it adds `--replaces`.
3. **update**, in lane `pl-u<K>`: the PG job on that batch, with a reservation of 4 core-h and a timeout of 1,200 s.
4. **admit-policy.**
5. **selection**, in lane `pl-s<K>`: S1 `selection-256`, 32 × 8 argmax runs, with a reservation of 1.5 core-h.
6. **admit-arm.**
7. **acceptance**: `run_gates.py stage2-round` compares the candidate with the last accepted selection arm and with
   `r0-sel`. It writes `$FR/gates/pl-r<K>-acceptance.json`.

`accept` checks the acceptance document against its exit before it records anything:

| Exit | `accept` does |
|---|---|
| 0 | The arm becomes this round's policy and selection arm. |
| 5 | The round is discarded and the arm stays. |
| Anything else (6 is a censor STOP, 2 an input error) | The state is marked held and the tool refuses every round. Only the user releases it. |

On 0 or 5 for block 1's first round, `accept` also saves B0: the round's rollout lane as admitted (`pl-r13`, or
`pl-r13-2` after a replay) and the policy that played it.

**Limits** come from the previous rollout round: `a2-r12` for round 13, then `pl-r<K-1>`. The step's `limits` field
shows the inputs.

- **Timeout.** 3 × the slowest chunk's charged wall, rounded up to 60 s, and at least 600 s. Every chunk with a
  measured wall counts, failed ones included, so a timed-out chunk raises the next timeout.
- **Reservation.** The larger of these two:
  - 1.5 × the lane's reconciled charge;
  - 63 × 256 × c + 2 × bound, where c is the CPU-s per completed run and bound = 8 × (timeout + 300) / 3600.

For round 13 the inputs are a slowest chunk of 88.5 s and 40,752 CPU-s over 16,384 runs. That gives 600 s and
16.980114 core-h, against a last launch of 15.14.

**The block cap.** `round` refuses with exit 2 if the block's spend plus the round's lanes not yet admitted would
exceed the cap. The block's spend counts its PG-LONG lanes as the ledger commits them: an open lane at its reservation
or more, a closed lane at its reconciled spend. Block 1 holds `pl-r13`…`pl-r21` and `pl-u`/`pl-s` 13–20, with their
replays.

## Holds before admission (decision §5)

Before it prints a closed rollout lane's `admit-batch`, `round` makes two checks. Either failing exits 6 and marks the
state held, with nothing admitted:

- **Faults.** Every job the ledger booked in the lane must have its record. Every failed one, including one the spare
  replaced, must have timed out: its `manifest-final.json`, with the digest its job record holds, says
  `timed_out: true`. The manifest is read without blocking and only as a regular file, so damaged evidence holds
  instead of hanging. Any other failure is a fault for the user, even when the spare's success let the lane exit 0.
- **Cost.** The lane's reconciled CPU-s per completed run must be at most 5. This includes B8.

## A failed lane

Every failed lane HALTs the ledger. What the controller does depends on the lane command's exit:

| `lane` exit | Meaning | What the controller does |
|---|---|---|
| 1 | A job failed: a second chunk failure, or a failed update or selection job. | `round --round K --replay`. It holds (exit 6) unless every failed job of the lane timed out, as above. |
| 3 | The lane's reservation is exhausted. | `round --round K --replay`. |
| 6 | A C11 trip: more than 2% of runs censored. | Stop for the user. The decision makes this an abandon criterion. |
| 2, 4 or 5 | Any other refusal or HALT. | Stop for the user. |

`--replay` prints these commands for the round's latest lane:

1. `close-lane` on the failed lane, if it is still open;
2. `clear-halt`, with a reason that names the failure and the decision;
3. the same jobs, in the fresh lane `<lane>-2`.

`--replay` exits 6 (STOP) in four cases:

- the HALT is not that lane's job failure or reservation exhaustion;
- the lane's replay has already run;
- another lane of the block was already replayed;
- a hold, with `held` set: a booked job of the lane has no record, or a failed job of the lane did not time out, or
  the job a job-failure HALT names has no record that failed and timed out. A reservation-exhaustion HALT may name an
  unbooked job, so only the booked jobs are checked then.

Running `--replay` again before the new lane is admitted prints the same commands.

## The gate and the next block

Round 21 is block 1's evaluation round:

```sh
$P round --round 21 --eval-only     # the B8 rollouts, then admit-batch; then "step": null and the gate argv in "next"
<the "next" argv>                   # pg_long.py gate --b0-lane <saved B0> --b8-lane <B8> --out $FR/gates/pg-long-block1.json
$P next-block --cap 110              # only after a PASS: reruns the gate; on PASS the next block starts with B0 = B8
```

Run the printed argv as is: after a replay its lanes are `<lane>-2`. `gate` refuses (exit 2) any lanes other than the
current block's saved B0 and its replay-resolved B8.

**Gate PG-LONG** is pre-registered. PASS needs all four criteria, and anything else is FAIL. The arithmetic is exact
fractions.

| Criterion | PASS needs |
|---|---|
| Act 3 reached | count(B8) ≥ 1.6 × count(B0) |
| Mean floors | mean(B8) ≥ mean(B0) + 1.2 |
| Act 1 boss wins per entry | rate(B8) ≥ rate(B0), with entries in both batches |
| Censored runs | at most 2% in each batch |

The field definitions are `run_gates`'s:

- **Act 3 reached** means `act_reached >= 3`.
- **Act 1 boss** (`act1_boss`): every `act == 1`, `kind == "boss"` fight row counts as an entry, escapes and censors
  included. A `victory` counts as a win.
- **Censored** means `censored`, counted by reason with `censored_count`. A cap or a Ruling-2 fault censor counts;
  any other reason is an input error.

Each batch must be bound to the block, or the gate exits 2:

- the whole schedule `0:16384`, with 16,384 run rows;
- the block's first round for B0 and its evaluation round (first + 8) for B8;
- B0 played by its saved parent pin, and B8 by the current arm's policy.

The gate reads each lane's admitted batch:

- the registry's batch entry, with its chain verified;
- each job's `runs.jsonl` and `fights.jsonl`, read once through no-follow opens and refused unless their bytes have
  the admitted digests.

The run rows must cover the admitted index set exactly once. Every row must pass `native_registry`'s label checks:
`act_reached` and each fight's `act` are from 1 to 4, and each fight's `kind` and `outcome` are producer labels. Each
row must also pass its censor consistency check, `check_run_censor`. The report holds the raw counts for both batches: n, the
floors sum and mean, Act 3, Act 1 boss won and entered, and censoring. It also holds each criterion and the verdict.

| Exit | Verdict |
|---|---|
| 0 | PASS |
| 5 | FAIL |
| 2 | An input error: other lanes, a missing or unbound batch, a digest mismatch, a malformed row, or an existing `--out`. |

`next-block` reruns the gate on the state's B0 lane and the evaluation lane. Its outcome:

- **On a PASS**, the next block starts with these values:
  - its first round is the evaluation round;
  - its B0 is the B8 lane, whose batch is that round's training batch;
  - its cap is 110 core-h (`--cap` must be 110);
  - its B0 parent pin is the policy that played B8.
- **On a FAIL**, it marks the state held. Run-policy PG with frozen S1 is closed, with no retuning.

The decision pre-authorises two blocks after block 1, so there are at most three. After the last passed block, the
decision's report-only search pair (2 × 512 runs) is outside this tool.

## Stop rules (summary)

- **A round's acceptance exit is neither 0 nor 5.** The state is held.
- **A lane fails with a C11 trip, a supervision HALT or a refusal.** Stop for the user.
- **A rollout lane's failed job did not time out**, even behind a successful spare. `round` holds before admission or
  replay.
- **A second failed lane in a block.** Stop for the user.
- **The block cap or the ledger cap would be exceeded.** `round` exits 2, or `admit-lane` exits 4.
- **Gate FAIL.** PG-LONG closes.
- **Rollout cost passes 5 CPU-s per completed run** (decision §5), B8 included. `round` holds before the lane's
  `admit-batch`.
