# Spire Learn

Machine-learning agents that play full runs of Slay the Spire 1 in the
[Spire Gym](https://github.com/klottick/spire-gym) simulator.

**Goal:** win Ascension 20 runs from Neow to the Heart with all four characters.
Ironclad comes first. All results are simulator results. None has been tested in
the original game.

## Where it stands (December 2026)

| | |
|---|---|
| Character | Ironclad, A20, full runs |
| Simulator | Spire Gym v1.2.8 (`6062571f`), rules epoch `gym-1.2.4` |
| Combat player | **S1**, a small network distilled from a public-information search teacher. It matches the teacher on fixed fight panels. |
| Run player | A learned policy for every non-combat decision: map, cards, campfires, shops, events, Neow, relics and keys. It was trained by imitation, then by 8 rounds of PPO. |
| Best result | 19.1 mean floors on the 512-run final panel, against 14.6 for the stage-1 player. Act 1 boss cleared in 191 of 512 runs. Zero Heart wins. |
| Main wall | Bosses. Most runs die at the Act 1 boss or in Act 2. The search teacher itself loses about half of Act 1 boss fights. |
| In progress | Stage 3: retraining the combat student on fights reached in its own runs. |

## How the agent works

A run is played by two models.

1. **Combat.** A one-move search over Gym's public-information playouts acts as
   the teacher (`current-v2`, scoring wins by HP left, max HP gained and
   potions spent). About 1.5 million of its decisions were distilled into the
   S1 student network.
2. **Everything else.** A run-decision policy first imitates a strong human
   player's logged A20 runs (stage 1). It then replaces every remaining
   hand-written rule and improves through PPO rounds on full runs, held near
   the imitation policy by a KL penalty (stage 2).
3. **Closing the loop (stage 3, in progress).** Fights reached in the agent's
   own runs are recorded and relabelled by the teacher, and the student is
   retrained on them. The run policy is then updated against the new student.

Every candidate must pass a pre-registered gate on a fixed panel before it is
adopted. Final panels are played once.

## Results

Newest first. Each doc gives the setup, the exact pins, the gates and the limits.

| Doc | What it shows |
|---|---|
| [Run decisions, stage 2](docs/neural-run-decisions-stage2.md) | Every non-combat decision is learned. +4.5 floors over stage 1 on `final-512`. Includes the emerald-key repair. |
| [Run decisions, stage 1](docs/neural-run-decisions-stage1.md) | Imitation of a human player's logged runs. Gate R2: +2.6 floors over the heuristic. Includes model v2 and gate R3, which failed. |
| [Search distillation](docs/neural-distillation-gym-1.2.4.md) | 1.53M teacher labels. S1 wins 233 of 256 selection fights, the same as the teacher. PPO fine-tuning made it worse. |
| [Full-run panel and gate R1](docs/neural-full-run-panel.md) | 64 full runs: the `current-v2` teacher reaches 11.9 floors against 7.8 for `current`. |
| [Teacher value v2](docs/neural-teacher-value-v2.md) | HP- and potion-aware playout scoring for the search teacher. |
| [Search-teacher audit](docs/neural-search-teacher-gym-1.2.4.md) | Tree teachers at 1× and 3× cost do not beat the one-move search (gate G1). |
| [Standard baselines, Gym v1.2.4](docs/neural-standard-baseline-gym-1.2.4.md) | PPO combat baselines, rebuilt panels and search-teacher budgets. |
| [Standard foundation](docs/neural-standard-foundation-results.md) | PPO combat on fight states rebuilt from real runs, against a search reference. |

Earlier combat-only work (PPO baselines, curricula, throughput, Gym migrations)
is in the remaining `docs/neural-*.md` files. [Neural combat](docs/neural-combat.md)
and [the study](docs/neural-study.md) are the oldest. Those results come from
older Gym builds and cannot be compared with current ones.

Design specs and implementation plans are in
[`docs/superpowers/`](docs/superpowers/).

## Repository layout

| Path | Contents |
|---|---|
| `src/spire_learn/neural/` | Models, features, search teachers, distillation, run policy, PPO, gates and evaluation |
| `scripts/neural/` | Entry points for training, labelling, full-run panels and gates |
| `configs/neural/` | Experiment configs and runtime profiles, one directory per Gym pin |
| `tests/` | Unit tests (run on the host) and native integration tests (run in the container runtime) |
| `docs/` | Results, design specs and plans, and [reference copies of Gym docs](docs/reference/README.md) |
| `artifacts/` | Local datasets, checkpoints and run outputs. Mostly git-ignored. |

## Development

Python 3.12. The package declares no runtime dependencies, so it can be checked
and unit-tested on the host without installing anything:

```sh
PYTHONPATH=src python3.12 -B -c "import spire_learn"
PYTHONPATH=src python3.12 -B -m unittest tests.unit.test_config tests.unit.test_cases -v
```

Run the unit modules that cover the code you changed. Full discovery takes a
long time on the host, and some tests that predate current work fail there.
Tests that need the Gym, numpy or torch are opt-in and skip by default; a skip
is not evidence that a test passes. Those tests run in a separate container
runtime with locked dependencies. See the [development guide](docs/development.md).

The Gym's GitHub repo is `spire-gym`, but its Python package is `spire_lab`.

## Ground rules

- **Spire Gym owns the game.** This repo never copies or approximates game rules,
  and learner work never modifies the Gym.
- **Public information only.** Policies and critics see only public observations
  and legal actions. Seeds, hidden RNG state, unseen draw order and simulator
  diagnostics are never model inputs.
- **Faults are errors.** A simulator fault is never counted as a loss and is
  never silently retried.
- **Evaluation discipline.** Training, model selection and final evaluation use
  separate panels. Every experiment records its Gym revision, profile, schema,
  reward, config, seeds and resource budget.
- **Data stays local.** Datasets, checkpoints, rollouts and data derived from
  third-party run logs are kept out of Git. Original game code and assets never
  enter this repo.

[AGENTS.md](AGENTS.md) has the full contributor rules.

## License

No license has been chosen for the learner code. Copied Gym documentation keeps
its upstream attribution and license, recorded in the
[reference index](docs/reference/README.md).
