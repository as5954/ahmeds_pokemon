# Pokémon 3v3 reinforcement learning

This project trains a Pokémon Showdown agent for restricted Gen 9 3v3 singles.
Both players draw three Pokémon without replacement from the same fixed pool
of twelve. The agent uses a hand-implemented PPO learner in PyTorch and
`poke-env` to interact with a local Showdown server.

The maintained workflow is the 3v3 experiment. The earlier 1v1 and 2v2
prototypes and their standalone guides have been removed.

## Project map

- `pokemon_3v3_pool_ppo/` — environment, fixed roster, observation encoder,
  PPO, opponents, offline checks, evaluation, and human-play client.
- `experiments/` — timed multi-seed training, concurrent evaluation,
  confidence intervals, and experiment tests.
- `reports/3v3_changes_summary.md` — architecture changes and benchmark
  interpretation.
- `report/` — the coursework report (LaTeX), the script that generates its
  numbers, tables and figures, and the video plan.
- `runs/experiments/` — saved training runs and evaluation records.
- `models/` — checkpoint artifacts; the committed 3v3 checkpoint is an older
  flat-policy model, not the current slot policy.
- `pokemon-showdown/` — bundled Pokémon Showdown checkout.

For model and environment details, see
[`pokemon_3v3_pool_ppo/README.md`](pokemon_3v3_pool_ppo/README.md). For
cluster runs, resume procedures, and evaluation, see
[`experiments/README.md`](experiments/README.md).

## Requirements

- Python 3.12 recommended.
- Node.js 22.18 or newer for the bundled Showdown revision.
- A local Pokémon Showdown server. **Do not expose its `--no-security`
  development mode to the public internet.**

Create an environment and install the project dependencies from the repository
root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r pokemon_3v3_pool_ppo/requirements.txt
```

On Windows, create the environment with `py -3.12 -m venv .venv` and run
`.venv\Scripts\python.exe` instead of activating it.

## Configure Showdown

Install the bundled server dependencies once, then add the project format.
If you already have custom formats, merge the 3v3 entry rather than replacing
your configuration.

```bash
cd pokemon-showdown
npm install
cd ..
```

For a clean Showdown checkout, copy
`pokemon_3v3_pool_ppo/custom-formats-3v3.ts` to
`pokemon-showdown/config/custom-formats.ts`. Start the server from its
directory and leave it running:

```bash
cd pokemon-showdown
node pokemon-showdown start --no-security
```

The Python agent connects to `localhost:8000`; run it from another terminal on
the same machine. Record the Showdown revision with experiment results.

## Verify the setup

The offline self-test needs no running Showdown server. The remaining checks
are live integration tests:

```bash
python pokemon_3v3_pool_ppo/offline_selftest.py
python pokemon_3v3_pool_ppo/prototype_3v3.py info
python pokemon_3v3_pool_ppo/prototype_3v3.py check-pool
python pokemon_3v3_pool_ppo/prototype_3v3.py smoke --battles 12
```

## Train and evaluate

For a timed run with five-minute checkpoints:

```bash
python experiments/run_scale.py \
  --duration-minutes 30 \
  --checkpoint-minutes 5 \
  --seeds 42 \
  --output runs/experiments/local_seed42
```

The runner disables historical self-play and trains against the
scripted-opponent curriculum. Use `--total-decisions` with
`--checkpoint-decisions` for a decision-budget comparison instead of the
default time budget. Checkpoint curves evaluate greedy and sampled modes
against typebot and heuristic opponents by default. To scale across local
servers, see the experiments guide.

To evaluate a saved checkpoint against the type-aware training baseline and
the held-out `SimpleHeuristicsPlayer`:

```bash
python experiments/evaluate.py \
  --weights runs/experiments/local_seed42/seed_42/policy.pt \
  --opponents typebot heuristic \
  --modes greedy sampled first_move \
  --battles 500 \
  --seed 2027 \
  --output-json runs/experiments/local_seed42/seed_42/evaluation_final.json
```

Checkpoints, CSV metrics, JSON evaluations, and experiment configuration are
written under the selected output directory. Resuming requires the same
training settings and output path; the live Showdown battle itself is not
restored.

## Reproducing the report

The report (`report/rl_project_template.tex`) compares four conditions, each
trained with seeds 42-46 for 1,000,000 decisions (seeds 45 and 46 were added
after the first three had been analysed):

| Condition in the report | `run_scale.py` settings |
| --- | --- |
| Flat | `--architecture shared` |
| Flat+Critic | `--architecture separate` |
| Scorer | `--architecture slot` |
| Scorer-TB | `--architecture slot --opponent typebot` |

1. **Train** (12-17 hours per run on our cluster's CPUs, seeds in parallel). For
   example, for Scorer:

   ```bash
   python experiments/run_scale.py --architecture slot \
     --seeds 42 43 44 45 46 --full-eval-seeds 42 43 44 45 46 \
     --total-decisions 1000000 --checkpoint-decisions 25000 \
     --servers 4 --max-concurrent-battles 4 --launch-showdown \
     --output runs/experiments/slot_$(date +%Y%m%d_%H%M%S)
   ```

   On a cluster, `experiments/launch_report_runs.sh` starts all conditions
   in detached tmux sessions (see `reports/cluster_run_guide.md`). Every
   checkpoint is evaluated against typebot and the held-out heuristic bot
   (100 battles each). Each final policy plays 500 battles per opponent on
   the same seeded team pairings (`--eval-seed 2027`).
2. **Baselines.** `python experiments/run_baselines.py --launch-showdown`
   evaluates the random, always-first-move, maxpower, typebot and heuristic
   agents and the untrained networks on the same pairings.
3. **Feature-greedy control.** `experiments/evaluate.py --modes fg_attack
   fg_switch typebot heuristic --battles 500 --seed 2027` (also 2028, 2029 and
   2030). Rules fixed first: `reports/feature_greedy_preregistration.md`.
4. **Move-order test.** `python experiments/run_move_order_test.py
   --launch-showdown --servers 4`.
5. **Follow-up studies** (untied and depth-matched ablations, exploiter, low-noise
   continuation and its control, machine check; about 7 hours on two cores). Start one Showdown server per
   port, each from its own copy of `pokemon-showdown/`, then run
   `python experiments/run_followups.py --ports 8900 8901`. Rules fixed first:
   `reports/ablation_exploiter_preregistration.md`.
6. **Numbers, tables and figures.** `python report/make_report_assets.py`, then
   `python report/followup_stats.py`. The first recomputes every number quoted in the report (`report/generated/`) and
   every figure (`report/figures/`) from the run folders. It needs numpy,
   scipy and matplotlib. Edit the `RUNS` dictionary at its top if your run
   folders have other names. `python experiments/report_analysis.py` writes a
   longer Markdown summary to `reports/analysis/`.
7. **Agent video.** `python experiments/record_replays.py --policy
   before=runs/experiments/baselines/untrained/slot_seed42.pt --policy
   after=<run>/seed_42/policy.pt --opponent typebot --battles 6` saves
   Showdown replays of both policies on identical teams. Open them in a
   browser to record the video.

The run folders used in the report are listed in `report/make_report_assets.py`
(`RUNS`). Each holds the run configuration, every evaluation as JSON with
per-battle records, the training metrics and the episode log. Intermediate
checkpoints are not committed because of their size.

## Third-party code and acknowledgements

- **Pokémon Showdown** (`pokemon-showdown/`, MIT licence,
  https://github.com/smogon/pokemon-showdown): the battle simulator, bundled
  unmodified except for our custom 3v3 format
  (`pokemon_3v3_pool_ppo/custom-formats-3v3.ts`).
- **poke-env** (MIT licence, https://github.com/hsahovic/poke-env): the
  Python client and Gymnasium-style environment wrapper. We subclass its
  `SinglesEnv` (observation and reward), and use its `RandomPlayer`,
  `MaxBasePowerPlayer` and `SimpleHeuristicsPlayer` as opponents. The
  heuristic player is used only as a held-out evaluation opponent and
  baseline, not as a learning method. The reward uses poke-env's
  `reward_computing_helper` with our weights.
- **PyTorch** for tensors, autograd and the Adam optimiser. The PPO algorithm
  (`pokemon_3v3_pool_ppo/ppo.py`: clipped objective, GAE, masking,
  minibatching, per-network gradient clipping) and the network architectures
  are our own implementation; no RL library is used.
- **numpy, scipy, matplotlib** for analysis and figures.

## Reproducibility and collaboration

- Use a separate output directory for each experiment configuration.
- Record seeds, training settings, opponents, battle counts, and the Showdown
  revision.
- Keep virtual environments, secrets, and transient run checkpoints out of
  commits. Share only selected checkpoints with their provenance.
- Run the offline self-test and a short live smoke test after changes to the
  observation, policy, or Showdown integration.
- Follow the coursework rules for auditing and disclosure of AI assistance.
