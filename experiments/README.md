# Scaled 3v3 experiments

`run_scale.py` runs timed or decision-budget PPO training with periodic
resumable checkpoints. It can train several seeds concurrently and schedule
checkpoint evaluations on idle Showdown servers. For installation and the basic project workflow, see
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

For a decision-count budget instead of elapsed training time, pass both
`--total-decisions` and `--checkpoint-decisions`:

```bash
python experiments/run_scale.py \
  --seeds 42 \
  --total-decisions 50000 \
  --checkpoint-decisions 10000 \
  --output runs/experiments/seed42_steps
```

Decision-budget checkpoints are exact cumulative decision targets. Timed runs
remain the default. Checkpoint evaluations default to greedy and sampled play
against both typebot and heuristic opponents; override these with
`--checkpoint-eval-modes` and `--checkpoint-eval-opponents`. PPO hyperparameters
including `--entropy`, `--gamma`, `--gae-lambda`, `--clip`, and `--epochs` are
recorded in the experiment config and must remain unchanged when resuming.

Time budgets accumulate training time across resumes; decision budgets use
cumulative decisions. The trainer saves atomically and starts a new battle
after resuming; simulator state is not checkpointed.
Checkpoints created before exact wait-step accounting lack an exact cumulative
decision count. They can be resumed with a time budget, but a decision-budget
run requires a fresh checkpoint.
Every evaluation is also collected into `results.csv`. Each seed folder has
its own copy, and the run folder has a combined one with a `seed` column. There
is one row per checkpoint, opponent and mode, with wins, battles, win rate,
Wilson interval and training time; the final evaluation's rows have
`stage=final`. The runner rebuilds these files from the `evaluation_*.json`
files after every evaluation. For runs made before this, or copied back from
elsewhere, rebuild them with
`python experiments/rebuild_results.py runs/experiments/<run>`.
Each seed also writes `training_metrics.csv` at checkpoint boundaries, even
when the timed runner skips evaluation. PPO metrics summarize updates since
the previous row; decision rates distinguish cumulative run throughput from
the current session. Opponent counts are cumulative across resumes.
The PPO diagnostics include clip fraction (the share of optimizer samples
whose probability ratio exceeded the clipping range) and explained variance
(`1 - Var(returns - values) / Var(returns)`, computed from rollout targets and
pre-update value predictions). Undefined explained variance for constant
targets is recorded as zero.
`training_episodes.jsonl` records each completed training episode's shaped
return, opponent mode, historical snapshot step when applicable, length,
explicit `won`/`lost` outcomes, and turn-cap forfeit status. Fixed evaluations
remain the preferred evidence for opponent comparisons.
On resume, episode rows beyond the saved checkpoint are removed before new
rows are appended; each row also carries a session ID. Fresh runs reset their
metrics and episode logs rather than mixing them with an earlier run.
`checkpoint_manifest.jsonl` records each time or decision target's numbered
policy and measured training time. Existing evaluation JSONs remain authoritative for
which policy was actually tested. If a resumed legacy run has neither a
manifest entry nor an evaluation JSON for a past target, the run log marks
that evaluation unavailable instead of substituting the latest policy.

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
95% Wilson intervals, and caches policy-independent first-move and scripted
agent baselines. Modes include `greedy`, `sampled`, `first_move`, `typebot`,
`heuristic`, `random`, and `maxpower`. It also writes
one compact battle record per opponent/mode/team pair to a sibling
`*.battles.jsonl` file (or to `--output-battles-jsonl` when specified). The
stable `team_pair_id` joins the same seeded teams across modes; rows include
the team-selection seed, sampled-action seed base, Python opponent RNG seed,
winner, turns, environment wait-step count, action-count summary, slot-0
legal/selected counts, voluntary and forced switches, status/setup move counts,
and bad-matchup switch counts.
Wait observations are handled as no-ops and excluded from agent decision and
switch statistics. PPO updates retain wait transitions for return propagation
but optimize and report metrics only on actual decision states. Status/setup
counts include status-category moves and do not misclassify self-lowering
attacks.
The Python opponent RNG is reseeded for each mode, but concurrent scheduling
can change draw order and Showdown's
own battle randomness is not guaranteed to be controlled by the seed. Treat
team-pair matching as useful pairing, not an exact replay guarantee.
Evaluation is limited to teams drawn from the fixed twelve-species pool.
Evaluation JSON also stores the evaluation-code fingerprint and whether the
project working tree was dirty. Bot-only matchups can omit `--weights`; greedy
and sampled modes still require a checkpoint.

Before a campaign, run the live integration smoke check against the local
Showdown server. It plays two battles for each evaluator mode against both
typebot and heuristic opponents, and does not train:

```bash
python experiments/live_evaluation_smoke.py \
  --weights runs/experiments/my_4seeds/seed_42/policy.pt \
  --showdown-port 8000
```

## Recorded results

The four completed runs in `runs/experiments/cluster_4seeds_v2` each trained
for about 30 minutes. Final evaluation ran 500 battles per opponent and
action mode; the table separates greedy and sampled results:

| Opponent | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Greedy mean | Sampled mean | First-move baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Type-aware bot | 51.8% | 49.6% | 52.2% | 52.8% | 51.6% | 47.0% | 25.4% |
| Held-out heuristic | 54.8% | 52.4% | 53.2% | 59.0% | 54.9% | 48.5% | 26.4% |

These are exploratory results for this restricted roster, not performance
against unrestricted competitive teams. Read
[`reports/3v3_changes_summary.md`](../reports/3v3_changes_summary.md) for the
policy ablation and interpretation. Run configuration and raw evaluations in
the seed directories are the provenance for these figures. Intermediate
checkpoint evaluations use sampled actions, whereas the final table reports
greedy and sampled results separately. The same team-selection seed was used
for all four training seeds and action modes, so seed-level results share
evaluation teams and are not independent test sets.

The earlier `cluster_4seeds` archive contains one completed initial result
(seed 44: 54.4% vs. typebot and 56.4% vs. the heuristic), followed by two
failed final-evaluation attempts at 14:39 and 15:44; v2 was the subsequent
rerun. The retry records' checkpoint metadata was incorrect because they
resumed past the intermediate targets. The
[`checkpoint_evaluation_corrections.jsonl`](../runs/experiments/cluster_4seeds/checkpoint_evaluation_corrections.jsonl)
sidecar reconciles tested checkpoint paths, decisions, and results from the
saved evaluation JSONs while leaving the original experiment log untouched.
Exact training time is unavailable where no successful source record saved
it, and is left null rather than inferred from the target label.

## Tests

The experiment utilities have offline unit tests:

```bash
python -m unittest experiments.test_metrics
```

Keep each experiment in its own output directory and record its settings,
seed, opponent mix, battle counts, and Showdown revision. Never expose the
local `--no-security` development server to the public internet.
