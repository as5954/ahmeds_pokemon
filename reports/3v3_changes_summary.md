# 3v3 PPO: policy changes and recorded results

This note explains the current 3v3 policy design and summarizes the recorded
multi-seed results. The maintained setup and commands are in the
[repository README](../README.md) and [experiment guide](../experiments/README.md).

## Why the first policy underperformed

The original flat policy assigned a separate output to every action index.
Audits found that it strongly preferred move slot 0 whenever that move was
legal, and its switches were almost always forced. Since the first move in a
set is often a strong attack, learning “slot 0 is usually acceptable” was an
easy shortcut compared with learning to compare moves by their battle
context. Its held-out results were close to the always-first-move baseline.

## Current policy design

The maintained defaults are the `slot` architecture, the `win` reward, and
the full 3,267-feature observation.

- **Slot policy (`pokemon_3v3_pool_ppo/ppo.py`):** a context encoder summarizes
  the battle. One shared scorer evaluates each move from the context and that
  move's features; another scores each switch target from the context and that
  Pokémon's features. The critic is separate from the actor. Gradients are
  clipped per network.
- **Action features (`pokemon_3v3_pool_ppo/features.py`):** 444 per-action
  features augment the original 2,823-value observation. Move slots include
  approximate damage, likely knockout, damage relative to the strongest
  available move, and usability. Switch slots include switch legality,
  estimated damage and threat, speed, matchup, species, and status.
- **Information boundary:** the encoder does not expose unrevealed enemy
  team members or hidden opponent spreads. Damage estimates use our actual
  stats and public opponent base stats with a neutral assumed spread; they
  are useful signals, not exact Showdown calculations.
- **Reward:** the default `win` preset uses HP and faint weights of 0.1 and a
  terminal victory weight of 1. The `legacy` preset remains available for
  controlled comparisons.
- **Learner:** PPO, GAE, action masking, minibatches, entropy regularization,
  and optimization are implemented in `ppo.py` with PyTorch tensor operations
  and autograd.

## What the ablation indicated

The documented 12-minute ablation against `typebot` found that changing the
reward or adding a separate critic alone did not improve the flat policy.
The slot architecture produced the large change:

| Configuration | Seeds | Mean win rate |
| --- | ---: | ---: |
| Flat policy, original reward and features | 2 | 23.5% |
| Flat policy, separate actor and critic | 2 | 20.7% |
| Flat policy, win-focused reward | 2 | 21.3% |
| Flat policy with added action features | 1 | 21.3% |
| Slot policy with win-focused reward | 3 | 48.5% |
| Slot policy with legacy reward | 2 | 48.7% |
| Slot policy, win reward, entropy 0.02 | 2 | 50.5% |

Each condition used a modest number of seeds and battles, so the table is
evidence about this experiment rather than a universal ranking of PPO
architectures. The change most associated with the improvement was sharing
the scorer across action slots; the reward change alone was not.

## Latest recorded timed run

The four completed runs in `runs/experiments/cluster_4seeds_v2` each trained
for about 30 minutes using the slot policy, win reward, and 3,267 features.
Final evaluations used 500 battles per opponent and greedy actions:

| Opponent | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Mean | First-move baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Type-aware bot | 51.8% | 49.6% | 52.2% | 52.8% | 51.6% | 25.4% |
| Held-out heuristic | 54.8% | 52.4% | 53.2% | 59.0% | 54.9% | 26.4% |

The raw experiment log and per-seed evaluations are the source for these
figures. The runs used the same seeded team-selection setup across action
modes, but Pokémon Showdown battle randomness is not fully controlled by
those seeds. The saved run configurations do not record a Showdown commit.

**These results do not test historical self-play.** The timed runner disables
historical opponents by setting the self-play start beyond the training
budget. The direct trainer supports frozen historical PPO opponents, but that
is a different experiment and needs a matched scripted-only comparison.

## Limits and interpretation

- Both sides draw teams from the same twelve fixed species. The study tests
  move choice and team-composition variation within that pool, not unseen
  species, team-building, or unrestricted competitive play.
- `typebot` is a rule-based baseline using approximate type and damage
  signals. `SimpleHeuristicsPlayer` is a separate held-out baseline, not a
  perfect opponent.
- Four training seeds and 500 evaluation battles per opponent provide a
  useful comparison, but do not eliminate sampling uncertainty or guarantee
  that performance will transfer to another Showdown revision.
- The project retains the `shared`, `separate`, and legacy-reward options for
  controlled 3v3 comparisons. The recommended new runs use `slot` and `win`.

## Relevant implementation

- `pokemon_3v3_pool_ppo/pool.py` — fixed teams and sampling.
- `pokemon_3v3_pool_ppo/features.py` — visible-state and action-feature
  encoding.
- `pokemon_3v3_pool_ppo/ppo.py` — models and PPO/GAE updates.
- `pokemon_3v3_pool_ppo/opponents.py` — scripted and frozen historical
  opponents.
- `pokemon_3v3_pool_ppo/prototype_3v3.py` — training, evaluation, and
  checkpoints.
- `experiments/run_scale.py` and `experiments/evaluate.py` — timed runs and
  reproducible evaluation.
