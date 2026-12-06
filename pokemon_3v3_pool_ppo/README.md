# 3v3 PPO agent

This package contains the maintained Pokémon battle environment and PPO agent.
For installation and the recommended timed-training workflow, start with the
[repository README](../README.md) and [experiment guide](../experiments/README.md).

## Environment and observation

- Both sides receive three distinct Pokémon, sampled in random order from the
  same twelve fixed Gen 9 sets in `pool.py`. The first is the lead.
- Battles are singles: one Pokémon is active per side. Team Preview and
  Terastallization are disabled.
- `features.py` encodes 3,267 bounded values. It includes the agent's team,
  battle state, revealed opponent information, and action-specific move and
  switch features. Unrevealed opposing Pokémon and hidden opponent spreads
  are not exposed. The roster uses a fixed set for each species, so once an
  opponent's species is revealed, its set is inferable; the information
  boundary protects unrevealed team members and opponent-specific hidden
  details, not unknown sets for known species.
- Damage and threat features are estimates, not Showdown's exact damage
  calculation. Opponent estimates use public base stats and a neutral assumed
  spread.
- The action space has 26 indices; the `poke-env` legal-action mask prevents
  invalid actions from being selected.

## Policy and reward

`ppo.py` implements clipped PPO, GAE, minibatch updates, Adam, entropy
regularization, and gradient clipping using PyTorch. The default `slot`
architecture has a context encoder, a shared scorer for the four move slots,
a shared scorer for the three team slots, and a separate critic. Shared
scoring lets the model compare an action by its features rather than relying
on its slot number.

The default `win` reward combines small HP and fainting signals with a
terminal win/loss reward. The direct trainer supports `shared` and `separate`
architectures and the `legacy` reward for controlled comparisons; the
recommended timed experiment uses `slot` and `win`.

## Train directly

With the local Showdown server running, a standalone training run can be
started from the repository root:

```bash
python pokemon_3v3_pool_ppo/prototype_3v3.py train \
  --steps 60000 \
  --eval-every 5000 \
  --eval-battles 100 \
  --output runs/3v3_direct \
  --seed 42
```

The direct trainer's `curriculum` samples random, max-power, and type-aware
opponents. It can add frozen historical PPO opponents after
`--selfplay-start` once snapshots exist. This is historical self-play: the
learner updates while its opponent remains frozen for a battle.

For cluster runs with timed checkpoints and concurrent Showdown servers, use
`experiments/run_scale.py` instead. That runner intentionally disables
historical self-play so its results measure the scripted-opponent curriculum.

To continue a direct run, use its existing output directory and checkpoint:

```bash
python pokemon_3v3_pool_ppo/prototype_3v3.py train \
  --steps 80000 \
  --eval-every 5000 \
  --eval-battles 100 \
  --output runs/3v3_direct \
  --resume runs/3v3_direct/training_checkpoint.pt
```

`--steps` is the cumulative target. Keep the training configuration unchanged
when resuming. The checkpoint restores optimizer and RNG state, but starts a
new battle. `training_metrics.csv` is written at checkpoint/evaluation
boundaries even with `--skip-evaluation`; it reports interval-averaged PPO
losses, entropy, approximate KL, clip fraction, explained variance, cumulative
and session throughput, opponent counts, and completed-episode return
summaries. Clip fraction is the share of optimizer samples outside the PPO
clipping range. Explained variance compares rollout returns with value
predictions before the update; constant-return batches are recorded as zero.
`training_episodes.jsonl` preserves each completed episode's shaped return and
opponent mode (including the selected historical snapshot step), explicit
`won`/`lost` outcomes, battle length, and turn-cap-forfeit status. Changing
evaluation battle count, seed, or PPO hyperparameters requires keeping the saved
configuration for a resumed run. Episodes beyond the latest checkpoint are
trimmed on resume, and each row includes a session ID. Fresh runs reset their
metrics and episode logs. Wait observations advance the environment but are
excluded from policy updates and decision statistics; their rewards and
transitions remain in the return calculation.

## Checks and other commands

```bash
python pokemon_3v3_pool_ppo/offline_selftest.py
python pokemon_3v3_pool_ppo/prototype_3v3.py info
python pokemon_3v3_pool_ppo/prototype_3v3.py check-pool
python pokemon_3v3_pool_ppo/prototype_3v3.py smoke --battles 12
python pokemon_3v3_pool_ppo/prototype_3v3.py evaluate \
  --weights runs/3v3_direct/policy.pt \
  --opponent heuristic \
  --battles 240
```

`play_vs_3v3.py` challenges a human on the local server.
`plot_results.py` optionally plots a trainer `results.csv` (requires
Matplotlib).

The fixed roster limits generalization: the current experiment tests team
compositions from these twelve species, not unseen species. The type-aware
opponent is a baseline, not an optimal player. Always validate the pool and
run a short live smoke test against the Showdown revision used for training.
