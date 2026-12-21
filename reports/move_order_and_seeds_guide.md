# Guide: the move-order test and the extra seeds

Two additions to the report:

1. **Move-order test (evaluation only, about 1 hour).** It tests the report's main explanation: the action scorer rates each move from its own features, so it shouldn't care which slot a move is in, while a flat head ties each output to a slot. Every trained policy is re-evaluated on the same 500 team pairings, but each of the agent's Pokémon has its four moves in a new order, with no move left in its old slot. The opponent's team is unchanged. Each battle is then compared with the same pairing in `evaluation_final.json`.
2. **Seeds 45 and 46 for all four conditions (about 14 hours, all in parallel).** This takes every condition from 3 to 5 seeds. The smallest possible permutation p-value then drops from 0.05 to about 0.004, so RQ2a and RQ4 can become actual answers instead of "suggestive".

## What changed in the code

| File | Change |
|---|---|
| `pokemon_3v3_pool_ppo/pool.py` | `reorder_moves`, `derangement`, `shuffled_move_orders`. `pack_team(names, move_orders=None)` behaves exactly as before by default. |
| `pokemon_3v3_pool_ppo/prototype_3v3.py` | `reset_teams(..., our_move_orders=None)` reorders only our team. |
| `experiments/evaluate.py` | New `--shuffle-moves-seed N`. Without it, nothing changes, including the baseline cache keys. Each battle record stores `agent_move_orders`. |
| `experiments/run_move_order_test.py` | **New driver.** One shuffled greedy evaluation for each finished seed of each condition. Writes to `runs/experiments/move_order/`, and skips jobs that are already done. |
| `experiments/launch_report_runs.sh` | New groups `move_order` and `extra_seeds`. `DRY_RUN=1` now writes nothing. |
| `experiments/run_baselines.py` | `run_jobs` accepts a custom command builder, which the new driver reuses. |
| `report/make_report_assets.py` | Move-order analysis: macros, `generated/tab_move_order.tex` and `stats.json["move_order"]`. Accepts 3 or more seeds per condition, adds `\numSeeds<Condition>` macros, and the per-seed table grows a column per seed. |
| `experiments/test_move_order.py` | 7 new tests. 63 tests pass in total. |

**Checked against a real Showdown server:**
- Showdown and poke-env list each Pokémon's moves in the new order, so the agent's actions 6–9 follow the new order. This was checked for every Pokémon in 3 battles.
- In a 6-battle run per policy, each shuffled battle used the same teams as the matching battle in the final evaluation, and every agent got the same new move orders.

## Step 1: commit and copy the code to the cluster

**On your laptop:**
```bash
cd ~/ahmed_pokemon
git add experiments/evaluate.py experiments/launch_report_runs.sh experiments/run_baselines.py \
        experiments/run_move_order_test.py experiments/test_evaluation.py experiments/test_move_order.py \
        experiments/record_replays.py pokemon_3v3_pool_ppo/pool.py pokemon_3v3_pool_ppo/prototype_3v3.py \
        report/ reports/move_order_and_seeds_guide.md README.md
git status --short | grep '\.pt$'      # must print nothing
git commit -m "Move-order test and extra seeds"

rsync -av --relative \
  experiments/evaluate.py experiments/launch_report_runs.sh experiments/run_baselines.py \
  experiments/run_move_order_test.py experiments/test_evaluation.py experiments/test_move_order.py \
  experiments/record_replays.py pokemon_3v3_pool_ppo/pool.py pokemon_3v3_pool_ppo/prototype_3v3.py \
  report/make_report_assets.py \
  spf35@<cluster-host>:~/ahmed_pokemon/
```

**On the cluster:**
```bash
cd ~/ahmed_pokemon
tmux ls                                   # nothing from earlier runs should still be running
source .venv/bin/activate
python -m unittest experiments.test_move_order experiments.test_evaluation experiments.test_metrics
deactivate
```
Expect `OK`. If anything fails, stop here and send me the output.

## Step 2: start the extra seeds (the long part)

```bash
cd ~/ahmed_pokemon
nproc; uptime                             # free cores = nproc minus the load average
DRY_RUN=1 bash experiments/launch_report_runs.sh extra_seeds     # check the 4 commands
bash experiments/launch_report_runs.sh extra_seeds
```

This starts 4 sessions: `shared4546`, `separate4546`, `slot4546` and `typebot4546`.
- **What each one does:** adds seeds 45 and 46 to the existing run folder with `--resume`, using 3 Showdown servers. Seeds 42–44 aren't touched.
- **Load:** 8 trainers and 12 servers, about the same as your earlier batch of separate, slot_typebot and seed 44, which ran at the same time.
- **Duration:** about 13–14 hours, then about 30 minutes of final evaluation.
- **Emails:** one per session at the end, so 4 in total.

You can log out once it says `Started`.

**Same settings:** the new seeds train with exactly the same settings as seeds 42–44; only the seed and the ports differ. I compared the stored `run_config.json` of seeds 42 and 44 in all four folders.

**One extra cost:** the code changed, so the first final evaluation in each folder plays the first-move baseline again (about 10 minutes). The result is cached after that.

## Step 3: run the move-order test

It's evaluation only, with 12 jobs of 1,000 battles each, on 4 servers (ports 8900–8903). It doesn't conflict with the training ports.
```bash
bash experiments/launch_report_runs.sh move_order
tail -f runs/experiments/launch/move_order.log      # Ctrl-C stops watching, not the run
```
- **If the extra seeds already use most of the cores,** start it either before them or after they finish. It takes about 1 hour on a quiet machine.
- **When it's done,** the log ends with `move_order finished with exit code 0`, and the session closes by itself. No email is sent.

**After the extra seeds finish, run it once more:**
```bash
bash experiments/launch_report_runs.sh move_order
```
Finished jobs are skipped, so this only runs the 8 new policies from seeds 45 and 46 (about 40 minutes). The analysis needs every finished seed to have a move-order result. Until then it skips the move-order table and prints a note.

## Step 4: check progress

```bash
python3 experiments/status.py            # training progress and the latest status per seed
ls runs/experiments/move_order/*.json    # move-order results: one per finished seed
```
Stuck trainers and stuck checkpoint evaluations restart or get skipped by themselves, the same as before.

## Step 5: copy the results back and rebuild the report

**On your laptop.** This copies the results without the intermediate checkpoints, which are too large for git:
```bash
cd ~/ahmed_pokemon
for r in shared_20261208_155856 separate_20261218_144646 slot_20261208_165622 \
         slot_typebot_20261218_144651 move_order; do
  rsync -av --exclude 'training_checkpoint.pt' --exclude 'policy_[0-9]*.pt' --exclude '.showdown-*' \
    spf35@<cluster-host>:~/ahmed_pokemon/runs/experiments/$r/ runs/experiments/$r/
done
pip install -r report/requirements.txt     # numpy, scipy, matplotlib (once)
python3 report/make_report_assets.py
```
`make_report_assets.py` rewrites `report/generated/` (numbers, tables, `stats.json`) and `report/figures/`. With 5 seeds everywhere, the per-seed table gains columns for seeds 45 and 46.

## Step 6: read the results

**Move-order test** (`stats.json` under `"move_order"`, and `generated/tab_move_order.tex`):

| What you see | What it means for the report |
|---|---|
| Flat and Flat+Critic drop a lot (more than 10 points), Scorer drops little (CI includes 0) | **Best case.** The flat heads tied each output to a slot, and the scorer didn't. The Discussion's "what it learns about Earthquake transfers to Surf" becomes a measured result. |
| The Scorer also drops clearly, but less than Flat | The scorer is only partly order-independent: its context network reads the moves in order, which the Discussion already admits. Report the difference between the two drops (the `MoveContrast…` macros) as the result. |
| Both drop by similar amounts | Being tied to slots doesn't explain the gap. The scorer's advantage is learning speed, not a different final representation. Say so in the Discussion; it's still a finding. |
| Neither drops | The flat heads also learned to read moves by their features rather than their slots. Then the scorer's benefit is about how fast it learns. |

**Extra seeds:** check the permutation p-values in `stats.json["comparisons"]`. With 5 seeds against 5, the smallest possible one-sided p is 1/252 ≈ 0.004.
- **RQ2a** (does the critic help?) and **RQ4** (does training only against typebot help?) become answered questions, whether the effect is clear or confidently small.
- **RQ1:** check that "every Scorer seed beats every Flat seed" still holds. If it doesn't, the sentence has to change.

## Step 7: update the report text

The numbers update by themselves. These sentences mention the seed count or the old p-value limit and need rewording:

| File | Text |
|---|---|
| `sections/4_results.tex` | Figure 2 and Table 1 captions ("mean of three seeds", "pooled over three seeds"). RQ1 ("every Scorer seed beats every Flat seed"), RQ2a and RQ4 conclusions. |
| `sections/5_discussion.tex` | "won by all three", "the three Scorer seeds disagree", "all 12 trained policies" (it becomes 20), and the "Three seeds per condition … bounds the permutation p at 0.05" limitation. |
| `sections/appendix.tex` | The "mean of three seeds" captions. |
| `sections/3_method.tex` | Protocol: the number of seeds per condition. |

**The move-order result needs a place in the report:**
- **Results:** one paragraph, with Table `tab_move_order.tex` if it fits, otherwise in the appendix.
- **Discussion:** one sentence in "Why does scoring actions work?".
- **Method:** a line under the protocol describing the test.

Keep the page limit in mind: replace text rather than add it. Send me the regenerated `report/generated/stats.json` and I'll write these updates.

## Timeline

| When | What |
|---|---|
| Today | Steps 1–3: about 30 minutes of your time. The seeds start; the move-order test finishes within about an hour. |
| +14 h | Four emails arrive; run `move_order` once more (about 40 minutes). |
| Next day | Steps 5–7. |

There's plenty of slack before 7 January, but start the seeds soon: a run that fails and has to be restarted costs another 14 hours.
