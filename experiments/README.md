# 3v3 PPO experiments

The timed training runner trains one seed for 30 minutes by default and writes
a resumable checkpoint every 5 minutes. It disables self-play and leaves the
PPO update, reward, and observations unchanged.

## Run on Hex (Linux)

Use a persistent project directory on a compute node allocated through Hex.
Pokémon Showdown and the Python runner must run on the **same node**, because
the agent connects to `localhost:8000`. Follow Hex's current instructions for
requesting a node/job and its Python environment; scheduler commands and GPU
module names vary by cluster allocation.

From the project directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r pokemon_3v3_pool_ppo/requirements.txt
python pokemon_3v3_pool_ppo/offline_selftest.py
python pokemon_3v3_pool_ppo/prototype_3v3.py info
```

Install Node.js/npm using the version supported by the bundled Showdown
revision. The repository includes Pokémon Showdown source at commit
`c7fa6f16503de510c319239b5b2d29d4f7abd8c4`. Install its Node dependencies
once, then add the custom format without deleting any existing formats:

```bash
cd pokemon-showdown
npm install
cd ..
# For a clean Showdown checkout, install the project's combined custom formats.
cp pokemon_3v3_pool_ppo/custom-formats-3v3.ts pokemon-showdown/config/custom-formats.ts
```

If `pokemon-showdown/config/custom-formats.ts` already exists, merge the
project's formats into it instead of overwriting your existing formats.
Record and share the Showdown revision (`git -C pokemon-showdown rev-parse
HEAD`) so runs use the same simulator version. In a terminal on the allocated
node, start Showdown and keep it running:

```bash
cd pokemon-showdown
node pokemon-showdown start --no-security
```

In another terminal on that same node, from the `my-pokemon` project root,
verify the server, run a live pool check, and launch the timed experiment:

```bash
curl -fsS -o /dev/null http://127.0.0.1:8000/
source .venv/bin/activate
python pokemon_3v3_pool_ppo/prototype_3v3.py check-pool
python experiments/run_scale.py \
  --duration-minutes 30 \
  --checkpoint-minutes 5 \
  --seeds 42 \
  --output runs/experiments/hex_seed42
```

Use a persistent output path so checkpoints and logs survive job/session
shutdown. If resuming, keep the same output directory and add `--resume`.
Do not expose the `--no-security` development server to the public internet.

**GPU note:** the current PPO model and training tensors are created on CPU,
and the feature setup limits PyTorch to one CPU thread. Therefore, allocating a
GPU does not currently accelerate this experiment; use a Hex CPU allocation
unless GPU support is added. PyTorch is still a dependency and the run can
execute on a GPU node, but the GPU will remain unused.

## Run timed training

Start the local Pokémon Showdown server, activate the shared environment with
`poke-env==0.16.1`, then run from the project root:

```bash
python experiments/run_scale.py
```

By default this runs seed 42. Checkpoints are written at 5, 10, 15, 20, 25,
and 30 accumulated training minutes. Each checkpoint gets 100 sampled-action
battles against `typebot`; these evaluations add wall-clock time but do not
count toward the 30-minute training budget. Evaluation battles run in
independent environments, 10 concurrently by default. Change the concurrency
with `--max-concurrent-battles`.

To adjust the duration or checkpoint frequency:

```bash
python experiments/run_scale.py --duration-minutes 60 --checkpoint-minutes 5
```

## Resume an interrupted run

Resume from the most recent checkpoint in the same output directory:

```bash
python experiments/run_scale.py \
  --duration-minutes 30 \
  --checkpoint-minutes 5 \
  --seeds 42 \
  --resume \
  --output runs/experiments/personal-pilot
```

Training time is cumulative across resumes. The trainer checks the time limit
after each PPO rollout/update, so a save can land slightly after the five-minute
boundary. Checkpoints are saved atomically, preserving the previous valid
checkpoint if a write is interrupted. Simulator state is not serialized, so
resuming starts a fresh battle.

## Final evaluation

The optional 500-battle evaluation runs only for seeds selected for reporting:

```bash
python experiments/run_scale.py --full-eval-seeds 42
```

It evaluates the final checkpoint against `typebot` and the held-out
`heuristic` opponent, using greedy, sampled, and first-move modes. First-move
results are cached in the shared run directory and reused when the evaluation
seed, battle count, concurrency, project and Showdown revisions, poke-env
version, and source fingerprint match.

To evaluate a checkpoint separately:

```bash
python experiments/evaluate.py \
  --weights runs/experiments/phase1_timed_training/seed_42/policy.pt \
  --opponents typebot heuristic \
  --modes greedy sampled first_move \
  --battles 500 \
  --seed 2027 \
  --max-concurrent-battles 10 \
  --baseline-cache runs/experiments/phase1_timed_training/first_move_baselines.json \
  --output-json runs/experiments/phase1_timed_training/seed_42/evaluation_final.json
```

Teams are seeded and matched across modes. Sampled policy actions use
per-battle/per-decision seeds, so worker scheduling does not change the
agent's sampling stream. Showdown's own battle randomness is not guaranteed to
be controlled by these seeds; reports preserve that limitation.

## Validation

The experiment helper tests do not require a running Showdown server:

```bash
python -m unittest experiments.test_metrics
```
