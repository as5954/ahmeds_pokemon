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
  are useful signals, not exact Showdown calculations. Because each species
  has one fixed set in this roster, revealing a species also makes its set
  inferable; the boundary is about unrevealed team members and hidden
  opponent-specific details, not unknown sets for known species.
- **Reward:** the default `win` preset uses HP and faint weights of 0.1 and a
  terminal victory weight of 1. The `legacy` preset remains available for
  controlled comparisons.
- **Learner:** PPO, GAE, action masking, minibatches, entropy regularization,
  and optimization are implemented in `ppo.py` with PyTorch tensor operations
  and autograd.

The documented slot-0 behavior audit was run on the old flat policy. There is
no matching saved audit for the slot policy, so the current win rates do not
by themselves establish how often it selects slot 0, switches voluntarily,
or uses less frequent moves.

## What the ablation indicated

The exploratory 12-minute ablation against `typebot` was recorded in notes,
but its per-run configurations, checkpoints, and raw evaluation files are
not present in the repository. In particular, the flat policy with added
action features has only one documented seed. Treat the values below as
unarchived exploratory evidence, not a reproducible or causal architecture
comparison:

| Configuration | Seeds | Mean win rate |
| --- | ---: | ---: |
| Flat policy, original reward and features | 2 | 23.5% |
| Flat policy, separate actor and critic | 2 | 20.7% |
| Flat policy, win-focused reward | 2 | 21.3% |
| Flat policy with added action features | 1 | 21.3% |
| Slot policy with win-focused reward | 3 | 48.5% |
| Slot policy with legacy reward | 2 | 48.7% |
| Slot policy, win reward, entropy 0.02 | 2 | 50.5% |

The notes suggest a large improvement alongside the slot-policy change, but
the slot condition also changed features, critic, and initialization. Without
the underlying run artifacts and a multi-seed flat-policy control using the
new action features, this does not establish that shared scoring alone caused
the improvement.

## Latest recorded timed run

The four completed runs in `runs/experiments/cluster_4seeds_v2` each trained
for about 30 minutes using the slot policy, win reward, and 3,267 features.
Final evaluations ran 500 battles per opponent and action mode:

| Opponent | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Greedy mean | Sampled mean | First-move baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Type-aware bot | 51.8% | 49.6% | 52.2% | 52.8% | 51.6% | 47.0% | 25.4% |
| Held-out heuristic | 54.8% | 52.4% | 53.2% | 59.0% | 54.9% | 48.5% | 26.4% |

The raw experiment log and per-seed evaluations are the source for these
figures. Intermediate checkpoint evaluations used sampled actions; the final
evaluations above report greedy and sampled results separately. The same
seeded team selections were reused across training seeds and action modes, so
the four seed results share evaluation teams rather than representing four
independent test sets. Pokémon Showdown battle randomness is not fully
controlled by those seeds. The saved run configurations do not record a
Showdown commit.

Thirty minutes was a configured training budget, not a convergence finding;
no longer-duration scaling run is saved. The intermediate evaluations used
100 sampled-policy battles per checkpoint and are noisy measurements, not
evidence that training had plateaued.

**These results do not test historical self-play.** The timed runner disables
historical opponents by setting the self-play start beyond the training
budget. The direct trainer supports frozen historical PPO opponents, but that
is a different experiment and needs a matched scripted-only comparison.

The v1 `cluster_4seeds` archive has one completed initial final evaluation:
seed 44 scored 54.4% against `typebot` and 56.4% against the heuristic in
greedy mode. Two later final-evaluation attempts failed (at 14:39 and 15:44),
after which v2 was run. This was an interrupted evaluation sequence, not a
quietly dropped completed four-seed result. The failed retries' intermediate
checkpoint metadata pointed repeatedly to their final policies. The
[`checkpoint_evaluation_corrections.jsonl`](../runs/experiments/cluster_4seeds/checkpoint_evaluation_corrections.jsonl)
sidecar records the checkpoint paths, decisions, and wins from each saved
evaluation JSON; original `experiment_log.jsonl` records remain unchanged.
Training time is left unknown where the evaluation JSONs do not contain it.
Keep the one completed seed separate; it is not a four-seed replication or an
aggregate with v2.

The old run configurations contain a generic `opponent_sampling` label that
mentions historical snapshots, but their recorded `selfplay_start` is the
maximum step value and evaluation was skipped during training. Those settings
mean no historical self-play was sampled in the timed runs. New run metadata
records the configured opponent schedule and whether snapshots could actually
be used; archived records remain unchanged.

## Older model and training record

`models/3v3_140200.pt` is a historical flat policy with 2,823 input features
and 26 action outputs. It is not the current 3,267-feature slot policy and
should not be presented as the model behind the v2 results.

`reports/3v3_training_results.csv` records an older 150,000-step run that did
include historical opponents. Its `typebot` win rate fluctuated: it was 26%
at 50,088 steps, reached 7% at 110,248, recovered to 27% at 140,200, and ended
at 25%. Entropy also varied substantially (for example, 0.11 at 90,024 and
0.78 at 140,200), so the saved data does not support a simple claim of
monotonic entropy collapse or steady decline. This is separate from the
scripted-only timed v2 experiment.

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
