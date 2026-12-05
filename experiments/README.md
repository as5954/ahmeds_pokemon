# Scaled 3v3 experiments

`run_scale.py` runs timed PPO training with periodic resumable checkpoints. It
can train several seeds concurrently and schedule checkpoint evaluations on
idle Showdown servers. For installation and the basic project workflow, see
the [repository README](../README.md); for agent implementation, see the
[3v3 package guide](../pokemon_3v3_pool_ppo/README.md).

## Training behavior

The runner's default is a 30-minute training budget per seed, with a
checkpoint every five minutes. It uses the `slot` policy, `win` reward, and
the current 3,267-feature observation. Its opponent curriculum mixes random,
max-base-power, and type-aware scripted opponents.

**Historical self-play is disabled in this runner.** The direct trainer can
sample frozen PPO snapshots, but `run_scale.py` sets that start point beyond
the timed run. Do not interpret these timed results as measuring the effect
of self-play.

## Run on a Linux compute node

Follow the cluster's current instructions for allocating a node. Training and
Showdown must run on the same node because the agent connects to localhost.
Install Node.js/npm for the bundled Showdown revision, and install the Python
environment as described in the repository README. Run the offline test and
pool check before starting a long run:

```bash
python pokemon_3v3_pool_ppo/offline_selftest.py
python pokemon_3v3_pool_ppo/prototype_3v3.py check-pool
```

For four seeds, one Showdown server per seed plus one for evaluations:

```bash
python experiments/run_scale.py \
  --seeds 42 43 44 45 \
  --servers 5 \
  --launch-showdown \
  --full-eval-seeds 42 43 44 45 \
  --output runs/experiments/my_4seeds
```

`--launch-showdown` builds the bundled server and starts each instance on a
separate port. Each instance gets private config, logs, and databases; do not
run multiple Showdown processes from the same server directory. The runner
stops launched servers when it exits. Request roughly three CPU cores per
server. A GPU is not expected to help: Showdown and feature encoding dominate
runtime, and the policy evaluates one observation at a time.

For a single already-running Showdown server, omit `--launch-showdown` and
`--servers`:

```bash
python experiments/run_scale.py \
  --seeds 42 \
  --output runs/experiments/seed42
```

To resume, keep the same output directory and add `--resume`:

```bash
python experiments/run_scale.py \
  --seeds 42 \
  --resume \
  --output runs/experiments/seed42
```

Training time accumulates across resumes. The trainer saves atomically and
starts a new battle after resuming; simulator state is not checkpointed.

## Evaluate a checkpoint

Final evaluations are run only for seeds passed to `--full-eval-seeds`. To
evaluate a checkpoint separately:

```bash
python experiments/evaluate.py \
  --weights runs/experiments/my_4seeds/seed_42/policy.pt \
  --opponents typebot heuristic \
  --modes greedy sampled first_move \
  --battles 500 \
  --seed 2027 \
  --max-concurrent-battles 10 \
  --output-json runs/experiments/my_4seeds/seed_42/evaluation_final.json
```

The evaluator uses matched seeded team selections across action modes, reports
95% Wilson intervals, and can cache the first-move baseline. Showdown's own
battle randomness is not guaranteed to be controlled by the seed. Evaluation
is limited to teams drawn from the fixed twelve-species pool.

## Recorded results

The four completed runs in `runs/experiments/cluster_4seeds_v2` each trained
for about 30 minutes and evaluated the final greedy policy over 500 battles
per opponent:

| Opponent | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Mean | First-move baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Type-aware bot | 51.8% | 49.6% | 52.2% | 52.8% | 51.6% | 25.4% |
| Held-out heuristic | 54.8% | 52.4% | 53.2% | 59.0% | 54.9% | 26.4% |

These are exploratory results for this restricted roster, not performance
against unrestricted competitive teams. Read
[`reports/3v3_changes_summary.md`](../reports/3v3_changes_summary.md) for the
policy ablation and interpretation. Run configuration and raw evaluations in
the seed directories are the provenance for these figures.

## Tests

The experiment utilities have offline unit tests:

```bash
python -m unittest experiments.test_metrics
```

Keep each experiment in its own output directory and record its settings,
seed, opponent mix, battle counts, and Showdown revision. Never expose the
local `--no-security` development server to the public internet.
