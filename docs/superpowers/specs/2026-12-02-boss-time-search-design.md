# Search at boss time: design

**Date:** 2026-12-02. **Status:** for the user's approval.

## Why

In the boss-wall probe (findings in ~/scratch/spire-learn/boss-probe/findings.md; tooling in PR #162), the one-move search teacher with 320 samples per action (`onemove-10x-v2`) won 56–60% of Act 1 boss fights from the states our runs reach. S1 won 43% and the 1× dataset teacher 36%. Two seeds replicated the result, with paired p < 1e-4. The tree teacher at 10× did not help.

The question is whether this survives whole runs. Our best agent pairs the run policy (repaired stage-2 round 8) with S1. Does handing elite and boss fights to the 10× search raise floors and boss clears? It also shows what the Act 2 wall looks like once more Act 1 bosses fall. Every player won about 1 in 19 Act 2 bosses in the probe.

The user chose this over distilling the 10× teacher or fixing run decisions first.

## Goals

- **A hybrid combat player in `full_run_entry`.** S1 plays hallway and event fights. A named search teacher plays the fight kinds listed in `--search-kinds`. Choices are made from public information only, as today.
- **A pre-registered, paired comparison on selection-256 full runs.** It sets the hybrid against the S1-only baseline, with the same run policy, the same seeds and the same learner revision.
- **One scaling point on RS-256 boss and elite cases.** `onemove-32x-v2` uses 1,024 samples, the cap. It shows whether the gain keeps growing.

## Non-goals

- No training, distillation or run-policy changes. No final-512 run in this project.

## Anti-goals

- Search must never see seeds, hidden RNG or draw order. It uses only the Gym's public search root, as the probe did.
- A fault is an error, never a loss.
- No tuning after the gate.

## Approaches considered

1. **Search at boss time (chosen).** It is mostly plumbing and gives the fastest end-to-end answer.
2. **Distil the 10× teacher into a new student.** It needs 100+ CPU-hours of labels, and stage 3 showed distillation can stall.
3. **Fix run decisions first.** The evidence for it is only correlational, and its Act 1 gains are likely smaller.

## Design

### Harness

`full_run_entry` gains `--search-player teacher:<name>` (with `--teachers`) and `--search-kinds K,...`, where K is drawn from hallway, elite, boss and event. Hallway exists for fast native tests; the evaluation uses elite and boss.
- A fight whose recorded `kind` is listed is played by the search teacher, through the existing teacher path.
- Every other fight is played by the `--combat-player` (the S1 student).
- Each fight row records which player played it (only when a search player is set).
- Every fight row gains the fight's `kind` (hallway, elite, boss, event or other), in both arms, so the per-kind report reads it directly. This is the one deliberate output change for calls without the new flags.
- The summary records both players, the teacher config sha and the teachers-file sha.
- Research seeds follow the existing `H(seed, i, d)` rule, so results do not depend on chunking.
- Without the new flags, behaviour is unchanged, and outputs differ only by the new fight-row `kind` key.
- The stage-1 refusal of teacher combat stays as it is.

### Evaluation

| | Baseline | Hybrid |
|---|---|---|
| Fight player | S1 for every fight | S1, except elite and boss fights, which go to `onemove-10x-v2` |

- **Shared setup:** selection-256 with run policy `s2-round8-emerald` (summary a0710439…) for both arms. The baseline is replayed at the hybrid's learner revision.
- **Primary measure:** the paired per-run difference in floors reached. Higher and lower use the existing `run_gates.rank_key`, which is (floors reached, Heart victory).
- **Rule.** The hybrid is MATERIAL if its mean floors improve by at least 1.0 AND a two-sided sign test on per-run higher/lower gives p < 0.05.
- **Also reported:**
  - Act 1 and Act 2 boss clears;
  - Act 3 clears and Heart wins;
  - deaths by act and fight kind;
  - censors;
  - CPU per run.

### Scaling point

Add `onemove-32x-v2` (1,024 samples; otherwise identical) to `teachers-probe.json` and run it on the RS-256 boss and elite cases with seed 2026120203. Report it next to the 10× results. It is descriptive and changes no rule.

## Budget and constraints

- **Full runs.** A run has about 6–10 search-played fights at roughly 30–40 s each, so the hybrid arm costs about 15–25 CPU-hours. The baseline replay costs about 1–2 hours. Workers take about 2 GB each. While the Petranaki GPU window lasts (from 2026-12-02, about 2–3 days), spire-learn runs at most one runtime container at a time, capped at 12 CPUs and 24 GB, with 8 workers. That puts the hybrid arm at about 2–4 hours of wall time.
- **Scaling point.** About 8 CPU-hours.
- **Compute.** CPU only; nothing needs the GPU.

## Left to the builder

- Flag parsing and validation details.
- How the per-fight player is threaded through the existing `PlayContext` (one teacher loaded per worker).
- Native test coverage: a smoke run in which an elite or boss fight is played by a teacher and hallway fights by the student.
