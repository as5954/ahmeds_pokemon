# 3v3 PPO: speed-ups and win-rate improvements

This document summarises the changes to the 3v3 PPO project: why training
plateaued at about 23% against `typebot`, what was changed in the network,
observation and reward, and how each change affected the win rate. It also
covers the changes that make experiments faster to run.

**Result in brief:** in full 30-minute training runs, the agent now wins
**56% against `typebot`** and **58% against the held-out
`SimpleHeuristicsPlayer`**, up from about 23–26%. It also makes voluntary
switches (3–10% of decisions, previously 0%). The fix that mattered was the
structure of the policy network, not the reward.

Setup and usage instructions are in
[experiments/README.md](../experiments/README.md).

---

## 1. Running experiments faster

`experiments/run_scale.py` previously ran everything one after another: each
seed after the previous one, and training paused for an evaluation at every
checkpoint. A GPU would not help, because about 7 ms of each decision goes to
the Showdown simulator and the Python feature code, and under 1 ms to the
network.

| Change | Effect |
| --- | --- |
| `--servers N` and `--launch-showdown` | Runs N Showdown servers, each running one job at a time. Seeds train in parallel, and checkpoint evaluations run on idle servers instead of pausing training. A 2-seed test went from 282 s to 153 s of wall-clock time. |
| `--showdown-port` on `prototype_3v3.py` and `evaluate.py` | Lets each process use its own server. The default is 8000, as before. |
| Clean shutdown | Ctrl-C, or the cluster ending the job, stops all trainers and servers. |
| Private server folders | Servers started from the same `pokemon-showdown` folder race on shared log files, and one crashed mid-battle, which left a trainer hung. `--launch-showdown` builds Showdown once and runs each server from its own copy (hard-linked, so it uses almost no extra space on the same filesystem). |
| Missing Showdown folders | The launcher creates `logs/repl` (without it, Showdown does not start) and `config/chat-plugins`. Both are missing from a fresh clone of the repository. |

Example: 4 seeds in parallel, in about the time one seed used to take. Request
about 3 CPU cores per server.

```bash
python experiments/run_scale.py --seeds 42 43 44 45 --servers 5 --launch-showdown
```

---

## 2. Why the agent plateaued at about 23%

- **23% is exactly what "always use the first move" scores against
  `typebot`** (measured over 300 battles).
- The trained models were doing exactly that. Whenever they attacked they
  chose **move slot 0**, and every switch they made was forced by a faint.
  `models/3v3_140200.pt` behaves the same way.
- The original policy had a separate output for each move slot. "Slot 0 is
  usually fine" is easy to learn, because every Pokémon's set lists its main
  attacking move first. "Pick the move that is best in this position" has to
  be learned separately for every slot, from noisy battle outcomes. A
  30-minute run gives only a few hundred PPO updates, so the shortcut won on
  every seed.
- The policy and value function shared one network and one gradient-clipping
  budget. The value loss (5–15, against a policy loss of about 0.01) took
  most of the gradient budget, which weakened the policy's learning signal
  further.
- The agent did not avoid switching out of caution. A policy that ignores the
  battle state cannot tell when a switch is worth it.

---

## 3. What changed

### 3.1 Network (`pokemon_3v3_pool_ppo/ppo.py`)

| | Original (`--architecture shared`) | New default (`--architecture slot`) |
| --- | --- | --- |
| Policy | One shared encoder (2,823 → 256 → 256, tanh), then a 26-way output layer | **Context network** (3,267 → 256 → 128). **One move scorer** (context + that move's 87 features → 128 → 128 → 1), shared by all 4 move slots. **One switch scorer** (context + that Pokémon's 32 features → 128 → 128 → 1), shared by all 3 team slots |
| Value function | A head on the shared encoder | **A separate critic** (3,267 → 256 → 256 → 1) |
| Initialisation | PyTorch default | Orthogonal, with a near-uniform starting policy (output-layer gain 0.01) |
| Gradient clipping | 0.5 on all parameters together | 0.5 per network (actor and critic separately) |
| Parameters | 796k | 1.85M |

Because one scorer rates every move, "a strong move in this situation is
good" is learned once, from every decision, whichever slot the move is in.
The network cannot favour a slot by its position. The intermediate
`--architecture separate` option (a flat policy output with a separate critic)
was kept for comparison.

### 3.2 Observation (`pokemon_3v3_pool_ppo/features.py`): 2,823 → 3,267 features

The original 2,823 features are unchanged and still come first. One feature
group per action is appended, in the same order as the actions:

- **Each of the 4 moves (actions 6–9), 87 values:** the move descriptor
  (type, power, accuracy, priority, effects and so on), estimated damage to
  the foe as a fraction of its maximum HP, whether it likely KOs, its share
  of our best estimated damage, and whether it is usable this turn.
- **Each of the 3 team members (switch actions 0–2), 32 values:** active,
  fainted, HP, whether it can switch in, its best estimated damage against
  the foe, the foe's estimated threat to it, whether that threat would likely
  KO it, whether it outspeeds the foe, type matchups, species and status.

The damage estimates use a simplified Gen 9 damage formula. They use our real
stats and only the opponent's **public base stats**, with an assumed neutral
spread, so hidden opponent information is still never used. An offline test
checks this. `--legacy-features` trains without the new groups.

### 3.3 Reward (`pokemon_3v3_pool_ppo/prototype_3v3.py`)

The reward is the per-turn change in (our HP − their HP) × hp weight +
(their faints − our faints) × faint weight, plus ± the win weight at the end.

| Preset | HP | Faint | Win | Notes |
| --- | --- | --- | --- | --- |
| `legacy` (original) | 1 | 1 | 5 | The HP and faint terms can total ±12 over a game, more than the ±5 for winning, and returns of up to ±17 make the value loss large. |
| `win` (new default) | 0.1 | 0.1 | 1 | Winning dominates, and value targets stay within about ±2. |

### 3.4 Compatibility

- **Old checkpoints still load.** `ppo.load_policy` detects the
  architecture, and models trained on 2,823 features automatically receive
  only those. `evaluate.py`, `play_vs_3v3.py` and the audit scripts use this
  loader.
- **Resuming runs started with the old code** requires their original
  settings: `--architecture shared --reward legacy --legacy-features`. The
  trainer refuses to resume with different settings and says so.
- **New options** on `prototype_3v3.py train` and `run_scale.py`:
  `--architecture {slot,separate,shared}`, `--reward {win,legacy}` and
  `--legacy-features`. `prototype_3v3.py train` also has `--max-grad-norm`.

---

## 4. Impact on win rate

### 4.1 Baselines against `typebot` (300 battles)

| Agent | Win rate | Voluntary switches |
| --- | --- | --- |
| Random legal action | 9% | 16% |
| Max base power | 21% | 0% |
| Always use the first move | 23% | 0% |
| Original trained model (`models/3v3_140200.pt`) | 21% | 0% |
| poke-env `SimpleHeuristicsPlayer` | 44% | 1% |
| `typebot` (mirror) | 45% | 6% |

### 4.2 Ablation: which change mattered

12-minute training runs (about 40,000 decisions), evaluated greedily over 300
fixed team pairs against `typebot`. Each figure has a margin of about ±6
percentage points.

| Configuration | Seeds | Win rate (mean) |
| --- | --- | --- |
| Original (shared network, legacy reward and features) | 2 | 23.5% |
| + separate actor and critic | 2 | 20.7% |
| + `win` reward | 2 | 21.3% |
| + new features (still the flat policy output) | 1 | 21.3% |
| **Slot policy + `win` reward** | 3 | **48.5%** |
| Slot policy + `legacy` reward | 2 | 48.7% |
| Slot policy + `win` reward, entropy 0.02 | 2 | 50.5% |

The separate critic, the reward and the features each made no difference on
their own. The improvement came from the slot policy, which is the only
version able to use the per-action features.

### 4.3 Full 30-minute runs with the new defaults

`run_scale.py` with the defaults: 3 seeds, about 115,000 decisions each, 4
servers. Final evaluation: 300 battles per opponent, greedy actions, with 95%
Wilson intervals.

| Opponent | Seed 11 | Seed 12 | Seed 13 | Mean | First-move baseline |
| --- | --- | --- | --- | --- | --- |
| `typebot` | 58.7% [53–64] | 58.7% [53–64] | 51.7% [46–57] | **56.4%** | 26.3% |
| `heuristic` (held out) | 59.3% [54–65] | 61.0% [55–66] | 55.3% [50–61] | **58.5%** | 23.7% |

Checkpoint evaluations every 5 minutes (100 sampled-action battles against
`typebot`) were still rising at 30 minutes, for example
0.31 → 0.40 → 0.47 → 0.48 → 0.49 → 0.56 for seed 11. Longer training should
improve the win rate further. The final policies switch voluntarily on 3–10%
of decisions.

---

## 5. Caveats

- **The reward change had no measurable effect.** With the slot policy, the
  `win` and `legacy` rewards performed the same within noise. `win` is the
  default because it ties the objective to winning, but it should not be
  credited for the improvement.
- With 300 battles, each win rate is uncertain by about ±6 percentage points,
  and seeds vary (one 12-minute seed over-switched and reached only 42%).
- All runs were made on one local 32-core machine, with several runs sharing
  the CPU. Decisions per minute on Hex will differ.
- Showdown's own battle randomness is not controlled by the evaluation seed.
  Team pairs are seeded and identical across agents.

## 6. Files changed

| File | Change |
| --- | --- |
| `pokemon_3v3_pool_ppo/ppo.py` | Slot and separate actor-critic networks, `build_model`, `load_policy`, per-network gradient clipping |
| `pokemon_3v3_pool_ppo/features.py` | Per-action feature groups and the public-information damage estimates |
| `pokemon_3v3_pool_ppo/prototype_3v3.py` | Reward presets; `--architecture`, `--reward`, `--legacy-features`, `--max-grad-norm`, `--showdown-port`; resume compatibility |
| `pokemon_3v3_pool_ppo/opponents.py` | Frozen historical snapshots work with any architecture |
| `pokemon_3v3_pool_ppo/offline_selftest.py` | Tests for the new features and all three architectures |
| `experiments/run_scale.py` | Parallel servers, private server folders, clean shutdown, pass-through training options |
| `experiments/evaluate.py` | `--showdown-port`; architecture-aware loading |
| `experiments/test_metrics.py` | Port-pool test |
| `pokemon_3v3_pool_ppo/play_vs_3v3.py`, `audit_3v3_policy*.py` | Architecture-aware loading |
| `experiments/README.md`, `pokemon_3v3_pool_ppo/README.md` | Updated documentation |
