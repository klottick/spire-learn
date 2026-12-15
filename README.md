# Spire Learn

Machine-learning agents that play full runs of Slay the Spire 1 in the
[Spire Gym](https://github.com/klottick/spire-gym) simulator.

**Goal:** beat the Heart from a fresh run (Neow onward) at Ascension 20, the
hardest difficulty, with all four standard characters. Ironclad comes first.
Act 3 clears are reported separately on the way there.

All results are simulator results, and none has been tested in the original
game. Every results report must disclose the Gym's two
[intentional deviations](docs/reference/spire-gym/docs/intentional-deviations.md):
its seeds are not original-game seeds (RNG-001), and Secret Portal's time
requirement is assumed met (TIME-001).

## Where it stands (December 2026)

| | |
|---|---|
| Character | Ironclad, Ascension 20 (A20), full runs |
| Simulator | Spire Gym v1.2.9 (`7130cd19`), rules epoch `gym-1.2.9` |
| Combat player | **S1**, a small network distilled from a public-information search teacher. On the selection fight panel the adopted S1 wins as often as the teacher (233 of 256). On the boss panel it wins slightly less often (172 against 180). |
| Run player | Learned heads make every real non-combat choice: map, cards, campfires, shops, events, Neow, boss relics and keys. Only forced or mechanical actions, such as routine relic pickups, are handled directly. It was trained by imitation, then by 8 rounds of reinforcement learning on simulated runs. |
| Best result | Historical, gym-1.2.4 (Gym v1.2.8 and earlier): stage-2 round 8 averaged 19.1 floors on the 512-run final panel, against 14.6 for the stage-1 player. It cleared the Act 1 boss in 191 of 512 runs. Zero Act 3 clears and zero Heart wins. |
| Current run policy | Round 8 had an untrained emerald-key head and never took the key. A targeted repair trained only the two new emerald embedding rows, with every other weight frozen; the repaired policy took the key 8 of 8 times on the selection panel. It was not replayed on the final panel in gym-1.2.4. In gym-1.2.9 it was played once on the final panel, report-only: 19.07 floors ([re-baseline](docs/neural-gym-1.2.9-rebaseline.md)). Paired with S1 and the 10× search teacher on elite and boss fights, it is the best agent so far (selection panel only). |
| Main wall | Historical, gym-1.2.4 (Gym v1.2.8): Act 2. Letting a 10× one-move search teacher play elite and boss fights (S1 plays the rest) adds +2.07 floors on `selection-256` (84 higher, 23 lower, p = 2.4 × 10⁻⁹) and lifts Act 1 boss wins from 44% to 58%. Runs then die mostly in Act 2, where hallway fights are the largest killer and the Act 2 boss is won 12% of the time. See [boss-time search](docs/neural-boss-time-search.md). |
| Stage 3 | Closed after one cycle, with a negative result. The combat student was retrained with 606k teacher-labelled rows from fights in the agent's own runs. The new student did not pass the regression screen: on the selection fight panel it won 223 fights against S1's 233 (p = 0.031), with no significant improvement on the boss or run-sourced fight panels. In full runs it was +0.54 floors, which is not significant. See the [stage-3 results](docs/neural-run-decisions-stage3.md). |

## How the agent works

A run is played by two models.

1. **Combat.** A one-move search over Gym's public-information playouts acts as
   the teacher (`current-v2`, scoring wins by HP left, max HP gained and
   potions spent). About 1.5 million combat decisions, labelled by the teacher,
   were distilled into the S1 student network.
2. **Everything else.** A run-decision policy first imitates a strong human
   player's logged A20 runs (stage 1). Stage 2 replaces the remaining
   hand-written rules with learned heads, then improves the policy with PPO on
   simulated full runs. A penalty keeps each round close to the starting
   (cloned) policy.
3. **Closing the loop (stage 3, tried).** Fights reached in the agent's own
   runs were recorded and relabelled by the teacher, and the student was
   retrained on them. The first retrained student was not better than S1, so
   the stage closed after one cycle.

Every candidate must pass a pre-registered gate on a fixed panel before it is
adopted. In stage 2, the final panel was played once each by round 8 and the
stage-1 baseline. Stage 3 closed before reaching its final panel.

## Results

Newest first. Each doc gives the setup, the exact pins, the gates and the limits.

| Doc | What it shows |
|---|---|
| [DISTILL-10X M1](docs/neural-distill-10x-results.md) | Headroom rule H on Gym v1.2.9: on RS-129, 1,024 elite and boss fight starts from the round-28 policy's own sampled runs, the 10× search teacher won 647 cases against S1's 573 (+74, needed 62; a 116, b 42; exact McNemar p = 3.3 × 10⁻⁹; no censors in either H arm). **PASS.** Act 2 bosses: 23 against 13 of 162. These are fight-level wins from recorded states, not full-run outcomes. The 16,384-run training collection then recorded 31,577 supported elite and boss starts available for M2 to sample and label, at 2.87 CPU-s per run. 28.7 core-h. Nothing deployed changes. |
| [PG-LONG](docs/neural-pg-long-results.md) | Plain S1 run-policy PG from the A2 round-12 policy on Gym v1.2.9, in 8-round blocks gated on 16,384-run sampled rollouts from the training distribution (no search; not a held-out panel; the block-2 B8 was evaluation-only). Block 1 PASSED: mean floors 18.84 to 20.19 (+1.36), Act 3 in 100 to 208 runs. Block 2 FAILED: +0.77 floors against +1.2 needed, and Act 3 in 231 runs against 332.8 needed. The Act 2 boss win rate per entry stayed at 7–10%. Run-policy PG with frozen S1 is closed; self-play waits on Gym `spire-5ir`. 215.5 core-h. Nothing deployed changes. |
| [RUN-SEARCH M1](docs/neural-run-search.md) | Run-policy PG on Gym v1.2.9 with S1 combat. Two stage-A arms (floors; floors plus an elite/boss bonus) improved `selection-256` from 19.21 to 19.87 and 20.48 mean floors, but both FAILED the pre-registered search-paired gate (A2: +1.30 floors, sign-test p = 0.073 against 0.025, an operational threshold on a reused panel, descriptive after selection; Act 3 in 11/256 against 13). Stage B (search in the loop) completed 1 of 3 rounds (S1-only diagnostic +0.16 vs round 0) and was closed after chunk timeouts. Nothing deployed changes. |
| [Gym v1.2.9 re-baseline](docs/neural-gym-1.2.9-rebaseline.md) | The full-run agent (S1 with the imported repaired stage-2 policy) on Gym v1.2.9, rules epoch `gym-1.2.9`. Among the 1,323 stage-2 rollout runs that reached Act 2, all three Act 2 bosses were drawn in near-equal shares (ACT2-MIX PASS, conditioned on surviving Act 1). Mean floors 19.21 (`s1`) and 21.32 (`s1-search`) on `selection-256`, and 19.07 on a report-only `final-512`; no wins. The Act 1 determinism check against v1.2.8 passed for the `s1` arm only. |
| [Boss-wall probe and boss-time search](docs/neural-boss-time-search.md) | A one-move teacher with 10× samples wins 56–60% of Act 1 boss fights from our own runs' states, against 43% for S1 (replicated; 32× gives no more). Playing elites and bosses with it in full runs passes `BOSS-SEARCH`: +2.07 floors, Act 1 boss wins 44% to 58%. |
| [Value-scored search probe](docs/neural-value-search-probe.md) | Scoring moves with S1's learned value is INCONCLUSIVE against the 10× teacher on 160 expert bosses: half value, half 32 play-outs wins 109 against 120 (−6.9 points, 95% CI −14.1 to 0.0) at about a quarter of the CPU per decision. The value alone played poorly (22 of 170 development bosses, against 67 for S1's policy); a bounded check found no implementation discrepancy. Next: the user's rule P decision on a second seed. |
| [Run decisions, stage 3](docs/neural-run-decisions-stage3.md) | Closed after cycle 1. The student retrained on fights from the agent's own runs failed G5 on the selection panel (223 against S1's 233). The stage-2 policy with S1 remains the best agent. |
| [Run decisions, stage 2](docs/neural-run-decisions-stage2.md) | Every real non-combat choice is learned. Round 8 gains +4.5 floors over stage 1 on `final-512`. Includes the emerald-key defect and its selection-tested repair. |
| [Run decisions, stage 1](docs/neural-run-decisions-stage1.md) | Imitation of a human player's logged runs. Gate R2: +2.6 floors over the heuristic. Includes model v2 and gate R3, which failed. A seed check then found no significant difference, and another v2 replicate became the baseline. |
| [Search distillation](docs/neural-distillation-gym-1.2.4.md) | 1.53M teacher labels. The two S1 replicates win 233 and 225 of 256 selection fights, against 233 for the teacher. On the boss panel they win 172 and 156, against 180. PPO fine-tuning made S1 worse. |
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
| `configs/neural/` | Experiment configurations and Gym runtime profiles |
| `tests/` | Unit tests (run on the host) and native integration tests (run in the container runtime) |
| `docs/` | Results, design specs and plans, and [copies of Gym docs](docs/reference/README.md). The copies are historical reference, not current API or learner decisions. |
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
- **Deaths, censored runs and faults are different outcomes.** A genuine death
  is a valid result. A run cut short on purpose, for example at a fight cap, is
  reported as censored. Simulator faults are errors, not losses or successful
  truncations; do not silently retry accepted effects. One scoped exception
  (user Ruling 2, 2026-12-03, from rules epoch `gym-1.2.9`): a typed Gym
  `Capacity` fault or an `issued_combat_cards` bound fault raised by a committed
  live step censors that fight like the 500-action turn cap — neither a win nor
  a loss in evaluation, always counted and reported; the frozen session is
  closed and its run ends censored. In training the ruling makes it a
  truncation; until a training plan implements that truncation, training code
  refuses such trajectories. Faults at reset, on reads, inside search branches
  (which refuse the root instead) and every other fault keep their existing
  handling.
- **Evaluation discipline.** Training, model selection and final evaluation use
  separate panels. Every experiment records its Gym revision and dirty state,
  content and profile, schema, reward, config, seeds and resource budget.
- **Data stays local.** Datasets, checkpoints, rollouts and data derived from
  third-party run logs are kept out of Git. Original game code and assets never
  enter this repo.

[AGENTS.md](AGENTS.md) has the full contributor rules.

## License

No license has been chosen for the learner code. Copied Gym documentation keeps
its upstream attribution and license, recorded in the
[reference index](docs/reference/README.md).
