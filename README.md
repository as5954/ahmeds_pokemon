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

## Current results

The recorded four-seed run in `runs/experiments/cluster_4seeds_v2` used the
slot policy for 30 minutes per seed, with 500 final evaluation battles per
opponent. Its greedy win rates were:

| Opponent | Greedy seed results | Greedy mean | Sampled mean | First-move baseline |
| --- | --- | ---: | ---: | ---: |
| Type-aware bot | 51.8%, 49.6%, 52.2%, 52.8% | 51.6% | 47.0% | 25.4% |
| Held-out heuristic | 54.8%, 52.4%, 53.2%, 59.0% | 54.9% | 48.5% | 26.4% |

These are results on random teams from this fixed pool, not unseen Pokémon
species or unrestricted competitive play. The timed runs disabled historical
self-play. The seed results and greedy mean are greedy; the sampled mean is
reported separately. Intermediate checkpoint evaluations used sampled
actions, so they are not directly comparable to the final greedy results. The
same seeded team selections were reused across the four seeds and action
modes, so those results are paired rather than independent test sets.
Showdown battle randomness is not fully controlled by the Python seeds. See
the run logs and
[`reports/3v3_changes_summary.md`](reports/3v3_changes_summary.md) for context.

`models/3v3_140200.pt` is retained as a historical flat-policy checkpoint. It
uses the older 2,823-feature, 26-action head and is not the current 3,267-
feature slot policy; do not present it as the model that produced the latest
timed-run results.

## Reproducibility and collaboration

- Use a separate output directory for each experiment configuration.
- Record seeds, training settings, opponents, battle counts, and the Showdown
  revision.
- Keep virtual environments, secrets, and transient run checkpoints out of
  commits. Share only selected checkpoints with their provenance.
- Run the offline self-test and a short live smoke test after changes to the
  observation, policy, or Showdown integration.
- Follow the coursework rules for auditing and disclosure of AI assistance.
