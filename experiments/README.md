# 3v3 PPO experiments

The timed training runner trains one seed for 30 minutes by default and writes
a resumable checkpoint every 5 minutes. It disables self-play. The policy
network, reward and observation default to the improved versions described in
[Policy, reward and observation](#policy-reward-and-observation); the
original setup is still available through options.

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

**GPU note:** use a Hex CPU allocation; a GPU would not speed this up. Almost
all of the time goes to the Showdown simulator and the Python feature encoder
(about 7 ms per decision). The PPO network is small (~1.9M parameters) and
evaluated on one observation at a time: a whole `choose_action` call takes
about 0.7 ms on one CPU thread. On a GPU, kernel-launch and host-to-device
copy overhead for a batch of one would cost about as much, so the run would
not get faster. More CPU cores do help: see the next section.

## Run faster with several Showdown servers

`--servers N` uses N local Showdown servers on ports 8000..8000+N-1, and
`--launch-showdown` starts and stops them for you (`node` must be on `PATH`).
Each server runs one job at a time: a seed's training, or one checkpoint
evaluation. So with several servers:

- seeds train at the same time instead of one after another;
- checkpoint evaluations run on an idle server while training continues,
  rather than pausing it between five-minute segments;
- final evaluations still run one at a time, so later seeds reuse the cached
  first-move baselines.

A good setting is one server per seed plus one for evaluations:

```bash
python experiments/run_scale.py \
  --seeds 42 43 44 45 \
  --servers 5 \
  --launch-showdown \
  --output runs/experiments/hex_4seeds
```

With four seeds, this takes about as long as a single seed did before (roughly
30 minutes plus the final evaluations), instead of about four times as long.
Each busy server uses about three cores (Showdown, its simulator process, and
the Python trainer or evaluator), so request roughly `3 x servers` cores. With
fewer cores, parallel jobs compete for CPU and each seed completes fewer
decisions in its fixed training time; compare `decisions` in
`experiment_log.jsonl` across runs if you change the server count.

Prefer `--launch-showdown` for more than one server. **Do not start several
servers from the same `pokemon-showdown` folder**: they share `logs/`,
`config/` and `databases/`, and one eventually crashes while two race to
replace the same file (seen as `CRASH: ... lastbattle.txt` in its log), which
leaves a battle, and the trainer waiting on it, hung. `--launch-showdown`
builds Showdown once and runs each server from its own private copy (code
hard-linked, so it takes almost no space on the same filesystem; about 160 MB
per server otherwise), removed again when the run ends. To run servers
yourself, give each one its own copy of the Showdown folder.

The default (`--servers 1`) behaves like before: one job at a time on port 8000.
`prototype_3v3.py` and `evaluate.py` also accept `--showdown-port`.

## Policy, reward and observation

The original agent plateaued at about 23% against `typebot` on every seed,
which is exactly the "always use the first move" baseline (23%). Inspecting
its actions showed why: whenever it attacked it chose move slot 0, and every
switch it made was forced. Its flat policy head has a separate output per
slot, and with roughly 170 PPO updates in a run it learned "slot 0 is usually
fine" instead of "the move that hits hardest here is good".

The defaults are now:

- `--architecture slot`: one shared network scores every move slot, and
  another every switch target, from a context vector plus that action's
  feature group. What makes a move good is learned once for every slot, and
  the policy cannot settle on a favourite slot index. The critic is a
  separate network, and gradients are clipped per network.
- Observation: the original 2,823 features plus one feature group per action
  (3,267 in total), including estimated damage, likely KOs, the foe's
  estimated threat to each team member, and speed. Opponent estimates use
  public base stats only. `--legacy-features` drops the new groups.
- `--reward win`: hp 0.1, faint 0.1, win 1 (the original was 1 / 1 / 5,
  where HP and faint shaping can outweigh winning). `--reward legacy`
  restores it.

Ablation: 12-minute runs (about 40,000 decisions), evaluated greedily over 300
fixed team pairs against `typebot` (±6 points per figure):

| Configuration | Seeds | Win rate |
| --- | --- | --- |
| Original (shared network, legacy reward and features) | 2 | 23.5% |
| Separate actor/critic | 2 | 20.7% |
| ... + win reward | 2 | 21.3% |
| ... + damage features, flat policy head | 1 | 21.3% |
| Slot policy + win reward | 3 | 48.5% |
| Slot policy + legacy reward | 2 | 48.7% |
| Slot policy + win reward, entropy 0.02 | 2 | 50.5% |

The policy structure made the difference; with the slot policy the two
rewards perform the same within noise. For reference, against `typebot`,
poke-env's `SimpleHeuristicsPlayer` wins 44%, random legal moves 9%, and
`typebot` itself 45%.

Full 30-minute `run_scale.py` runs with the defaults (3 seeds, about 115,000
decisions each; final evaluation of 300 battles per opponent, greedy):
**56% against `typebot`** (52–59%) and **58% against the held-out
`heuristic`** (55–61%), compared with 26% and 24% for first-move. Win rates
were still rising at 30 minutes. The agents switch voluntarily on 3–10% of
decisions (previously 0%).

Old checkpoints still load: `evaluate.py` detects the architecture and gives
models trained on 2,823 features only that prefix of the observation.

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

Runs started before the slot policy was added must be resumed with the
settings they were trained with: add `--architecture shared --reward legacy
--legacy-features`. The trainer refuses to resume with different settings.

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
