# Spire Learn

Machine-learning agents, training and experiments for Slay the Spire 1, consuming
[Spire Gym](https://github.com/klottick/spire-gym) as the environment.

## Repository boundary

- **spire-learn:** models, optimizers, rollout collection, training, evaluation,
  experiment configuration and checkpoint management.
- **spire-gym:** authoritative Rust simulation, game rules, native batching,
  public observations, legal actions/masks, rewards, termination and replay.

Do not duplicate gameplay rules here or modify the gym as part of learner work.
Use supported public interfaces; seeds, hidden RNG state, unseen draw order and
privileged simulator diagnostics are not policy or critic inputs.

The eventual objective is Heart victory across all four standard characters and
Ascension 0–20. Report Act 3 completion separately. Each experiment must name the
environment revision, supported content/profile, observation schema and reward
contract; planned gym capabilities are not implemented learner support.

## Current state

This is a local, dependency-light learner with initial Ironclad combat checkpoints. The
public combat model, PPO update path, collection, checkpoint and Task 7 training
and evaluation runner are authored. The single approved Task 7 CPU smoke ran
once: both mode tests passed with zero skips, recording 396 learned decisions,
444 environment slots, 28 accepted optimizer steps, and two updates per mode.
This is bounded training-plumbing evidence. Approved Tasks 1–7 are accepted
after parent and independent review. The Task 8 RTX 5090 calibration also
completed: 948 environment actions, 942 policy samples and three disposable
GPU optimizer probes, with no simulator faults. B16 was the fastest tested
standalone batch. Its [retained calibration report](artifacts/development/neural-combat/task-8/calibration/calibration-continuation-runtime-report.md)
records performance, memory, cleanup and qualifications. Task 8 is accepted
after parent and independent source/evidence review. These are bounded plumbing and performance results;
no playing-strength or frozen-policy evaluation is claimed. The general
training runner now has an authored device-aware extension with pure-test
coverage. The reviewed bounded GPU proof passed both standalone and normal Run
mode: two tests, 64 environment actions, 40 learned decisions and eight accepted
optimizer steps. Both final checkpoints passed same-backend state restoration
and CPU portability comparisons. See the [retained runtime
review](artifacts/development/neural-combat/task-9/gpu-proof/runtime-review-gpu-proof-20261029-e.md).
The separately approved bounded study then trained four checkpoints across
43,163 learned decisions and completed all 192 CPU selection comparisons, with
zero simulator faults. Results are mixed and seed-sensitive: see the
[study results](docs/neural-study.md). All normal-Run trials ended in death;
no full-Run victory, final-evaluation or original-game-transfer claim is made.
The earlier one-use study is complete. The subsequently approved overnight
campaign halted on a native Run fault after 79 healthy training segments
(238,574 learned decisions). Its 350 complete and two incomplete evaluation
rows show mixed intermediate results; no final-policy evaluation ran. The
[partial campaign results](docs/neural-study.md) preserve the fault, checkpoints,
accounting and coverage limits. No retry or further workload is authorized.
See the [retained CPU runtime
report](artifacts/development/neural-combat/task-7/task-7-training-smoke-runtime-report.md),
[development and evaluation checks](docs/development.md), and [neural combat
guide](docs/neural-combat.md) for evidence and qualifications. The M1 evaluator
and bounded CPU/native probes remain separate from this training evidence.
Historical PPO and two-policy proposals remain references, not implementation
commitments.

The randomized Ironclad combat curriculum has passed its bounded native/CUDA
qualification. The approved ten-hour campaign then stopped after about 22 minutes
on a native standalone combat fault in its first randomized segment. Four fixed
segments saved 16,384 training actions; development-panel wins rose from 22/64 to
31/64 in one paired replicate. Randomized training published no checkpoint and
mixed training never started, so their learning benefit remains unverified. The
[curriculum results](docs/neural-curriculum.md#2026-11-01-campaign-outcome) preserve
the failure, saved work and limits. The campaign is closed; no retry or further
workload is authorized.

Gym's November 1 native-fault fixes at `a86df922` were staged in a separate
Learn runtime overlay. Both adapters and the unchanged schema identities passed
a zero-gameplay container check. See the [runtime upgrade](docs/neural-runtime-upgrade.md)
for the exact pins, diagnosed causes and new config templates. Historical
campaign records remain unchanged. A separately approved campaign on this
release then stopped after about 25 minutes on another native standalone fault.
Six healthy segments saved 24,576 decisions and 1,536 optimizer steps, including
two randomized checkpoints. Fixed training's paired development panel moved
from 31/64 to 35/64 wins; randomized evaluation and mixed training never started.
The [fixed-Gym campaign results](docs/neural-curriculum.md#fixed-gym-campaign-c)
record the retained audit, independent review and P1 Gym issue `spire-14g`.
The original Learn audit did not determine the internal cause. Training is
stopped; the consumed campaign cannot be retried.

Learn now pins the stable Spire Gym release **v1.2.0**, revision
`4d198064b3b568b6f0d08d6e3937d236fbc48e9b`, with templates in
`configs/neural/gym-1.2.0/`; see the migration note. It fixes card-queue order
(new rules IDs) and adds an opt-in compact combat view, recorded in the contract
but not yet consumed. Like every pin, it has its own rules epoch, so checkpoints
never load across builds.

Release **v1.1.1** (`e3c13836bd1458be8a87b93160f5c350f78fcd80`, templates in
`configs/neural/gym-1.1.1/`) adopted the Standard combat and Run views with
twelve gameplay fixes and new rules IDs. Earlier builds (`v1.1.0`,
`8726d467`, `1929e18b`) and their templates remain valid for their own
revisions. Native qualification and the driver soak passed on all of them.
See the
[Gym 1.0.0 migration record](docs/neural-gym-v1-migration.md).

A fresh-weights mixed-stream baseline on `8726d467` reached its 405,504
learned-decision target on 2026-11-16. Its final policy won **37/64** paired
development cases, against 18/64 for the same untrained weights (exact McNemar
p = 6.6 × 10⁻⁵). These scores are not comparable with earlier builds. See the
[baseline results and limits](docs/neural-baseline-8726d467.md).
A [throughput profile on v1.1.0](docs/neural-throughput-plan-20261116.md) puts
about 64% of training time in Learn's per-element frame validation and about 1%
in Gym's native engine. It ranks the fixes; the first three leave learning unchanged.
A validation fast path, proven to accept exactly what the reference validator
accepts, raised training throughput from 64 to 173 decisions/s. Caching deterministic
stream checks then raised it to 285 decisions/s, with checkpoints proven
byte-identical on CPU.

A fresh-weights baseline on **v1.1.1**, with the same plan as the 8726d467 one,
trained 405,504 learned decisions in 47 minutes (about 145/s, against 58/s
before). Its final policy won **39/64** paired development cases, against 18/64
for the untrained weights (exact McNemar p = 5.7 × 10⁻⁶). A second replicate with
new seeds scored 38/64 (fresh 17/64), and the two agree on 59 of 64 cases. v1.1.1
changed gameplay, so these scores are not comparable with earlier builds. A
64-environment arm (2 larger PPO updates per segment instead of 8) trained about
14% faster in one run but finished at 33/64, so it was not adopted.

A [boss winnability diagnostic](docs/neural-boss-winnability-20261117.md) replayed
curriculum scenarios with Gym's public-information search. Search won every act 1
elite, but only 1 of 20 act 2–3 bosses (0 of 10 in act 3). The generated late
boss decks deal far too little damage for those fights, so the boss failures are
a curriculum problem first. [Curriculum v2](docs/neural-curriculum-v2-results.md)
uses Baalorlord's real winning decks for act 2 and 3 bosses. That makes
training-time boss wins far more common (act 2 and 3 rise from near zero to
2–14%), but there is no significant panel change on the v1 panel. On the
v2 panel, an HP-shaped reward trends slightly higher, not yet significantly. See the
[v1.1.1 baseline results and limits](docs/neural-baseline-gym-1.1.1.md).

The [Standard foundation results](docs/neural-standard-foundation-results.md) cover
the Standard-view baseline (two replicates, a new series not comparable with the
M10 results) on a panel of reconstructed public-run fight states, beside a search
reference and the player's recorded outcomes.

The [run decisions stage 1 results](docs/neural-run-decisions-stage1.md) cover the
non-combat player for full A20 Ironclad runs: expert coverage, policy agreement,
and the R2 gate against the heuristic. Stage 1 reaches the Act 1 boss far more
often but enters at lower HP and clears no more bosses; no run reached Act 4 or
the Heart. It also records model v2 and gate R3 (failed; a seed check found no
significant difference across three training seeds per family, consistent with
training-seed variance).

The [run decisions stage 2 results](docs/neural-run-decisions-stage2.md) cover eight accepted rounds and the final-panel comparison with stage 1.

The [Gym v1.2.0 Standard baselines](docs/neural-standard-baseline-gym-1.2.0.md) rerun
the two replicates on the v1.2.0 pin with a 500-action per-turn cap, beside the
panels, the search reference and the training-fight root availability. They are a
separate series from the v1.1.1 baselines and are not paired with them.

The [Gym v1.2.4 Standard baselines](docs/neural-standard-baseline-gym-1.2.4.md)
retrain both replicates on the current pin, which has native Gym playouts. The
doc also covers the rebuilt selection and boss panels, the search reference on
both panels, the training-fight root availability (99.5% of decisions) and the
calibrated search-teacher budgets. It is a separate series from v1.2.0.

The [search-teacher audit on Gym v1.2.4](docs/neural-search-teacher-gym-1.2.4.md)
compares the one-move search with tree teachers at 1×, 3× and 10× its cost on
the selection and boss panels. It also covers the self-consistency ceiling, gate
G1 and the teacher choice. G1 fails: neither tree teacher at 1× or 3× beats the
one-move search, which remains the teacher.

[Teacher value v2](docs/neural-teacher-value-v2.md) changes how the search
teachers score a playout. A win now scores by the HP left, max HP gained and
potions spent, with potions priced in HP, instead of a flat +1. The playouts use
Gym v1.2.5's native no-potions rule. The chosen dataset teacher is `current-v2`.
It wins as often as before (233 and 180 of 256), keeps 0.62 of max HP on the
selection panel against 0.38, and cuts pooled resource loss by about a third.

The [full-run panel and gate R1](docs/neural-full-run-panel.md) puts both teachers
through the same 64 full Ironclad A20 runs, with a pre-registered non-combat
heuristic. `current-v2` reaches more floors than `current` in 42 of the 64 pairs
and fewer in 2 (sign test p = 1.1 × 10⁻¹⁰), with a mean of 11.9 floors against
7.8. R1 passes. Most runs of both teachers still end in Act 1.

[Search distillation on Gym v1.2.5](docs/neural-distillation-gym-1.2.4.md) reports
the dataset of 1.53 million `current-v2` labels, the distilled students, PPO
started from distilled weights and gates G2–G4. The S1 students win 233 and 225
of 256 selection-panel cases against the teacher's 233 and PPO's 179 and 166.
G2 and G4 pass and G3 fails (S2 Medium does not beat S1), though PPO fine-tuning
lowers the distilled student. The transformer stage was cut down by ruling: S3 and
the full transformer grid were not run, and S2 was tried at one size. The data
curve (one seed) shows a small, diminishing gain from more labels, and the PPO
decline diagnostic is inconclusive by its pre-registered reading.

The separately approved fresh-weight campaign on this release has now completed
its development comparisons. Across 438,272 learned decisions, the final mixed
combat policy improved from **18/64 to 41/64 development wins**. All eight panels
completed, with no simulator faults or uncertain effects in the reconciled jobs.
A user-requested checkpoint cutover preserved model/optimizer/RNG state and
raised observed mixed-training throughput from 13.60 to 61.92 decisions/s.
See the [complete results and limits](docs/neural-curriculum.md#fresh-gym-campaign-results-2026-11-03).
This is one paired standalone Ironclad experiment; the protected final split
remains unrun. The original interrupted execution and both source phases are
retained. No additional training is authorized by this completion.

A later sustained campaign and its repaired continuation saved further mixed
training, but stopped on Learn orchestration failures. The available later
development comparison was 32/64 wins versus its parent checkpoint's 35/64;
latest saved shard442 is unevaluated. The
[November 4 investigation](docs/learning-investigation-20261104.md) records the
Docker timeout/cleanup issues, learning-diagnostic gaps and proposed comparisons.
Training and monitoring are stopped; no full-campaign or final-split result is
claimed for that continuation.

Python **3.12** matches the gym's current Python package requirement. Spire Learn
declares no runtime dependencies, and this project has not installed packages
into the host Python. Separate protected CPU runtime environments used for the
recorded native/probe evidence do contain qualified locked dependencies; see the
[development guide](docs/development.md). The gym is not a declared dependency.
Its GitHub repo name is `spire-gym`, but its Python distribution/import names
remain `spire-lab` / `spire_lab`; do not assume a PyPI package named `spire-gym`
exists.

From this directory, check the package without installing anything:

```sh
PYTHONPATH=src python3.12 -B -c "import spire_learn; print(spire_learn.__doc__)"
```

Hatchling is declared only as the Python packaging backend. Building/installing
the package will require that backend; no build or installation is part of this
bootstrap. Choose and lock learner dependencies in a separately scoped setup.

## Documentation

Start with the [copied reference index](docs/reference/README.md). It explains
which gym documents were copied, their provenance and the historical requirements
that must not be mistaken for current APIs or learner decisions. These are copies,
not a fork of simulator ownership; the gym originals remain unchanged.

Local code lives in `src/spire_learn/`. Keep large/generated datasets, checkpoints,
rollouts and experiment logs out of Git; document their provenance and storage
when actual experiments are introduced.

The [learning-strategy review](docs/learning-strategies.md) explains what the
expanded online literature search supports, what has failed in particular
settings, and the implications for our PPO, imitation and curriculum comparisons.
The [November 4 investigation](docs/learning-investigation-20261104.md) connects
those findings to the later training plateau/regression, the Docker timeout and
cleanup bugs, and proposed short comparisons before further sustained training.
The [Gym capability assessment](docs/gym-learning-capabilities.md) separates
supported strategies from environment gaps and learner-side work, including
the public-information requirements for any future search interface.

## Distribution

Local Git history exists. A license for new learner code has not been selected.
Copied gym documentation retains its upstream attribution/license, recorded in
the reference index. Original game code, binaries, assets and private verification
artifacts do not belong in this repository.
