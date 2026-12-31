# Guide: Untied (and Deep-Flat) to 1M decisions on Hex

## What this is for

Scorer beats the flat networks by about 11 points at 1M decisions. We only know *why* it leads
early on, because the two ablations below stopped at 150k decisions. These runs take them to 1M.

| Network | Direct path (own features go straight to own score) | One scorer shared by all slots | At 1M already? |
| --- | --- | --- | --- |
| Scorer (`slot`) | yes | yes | yes |
| **Untied (`untied`)** | yes | **no: one scorer per slot** | **no** |
| Deep-Flat (`deepflat`) | no | no | no |
| Flat+Critic (`separate`) | no | no | yes |

- **Run 1, Untied, seeds 42-46: the one we need.**
- **Run 2, Deep-Flat, seeds 42-46: optional.** Only if cores are free. It checks that network depth
  still makes no difference at 1M.

Everything else (opponents, reward, PPO settings, seeds, evaluation battles) is the same as the main runs.

## Time and resources

- **Time:** our earlier 1M runs took 12-17 hours per seed. The seeds run in parallel, so allow most of
  a day, plus about 30 minutes of final evaluation.
- **Cores:** about 10-15 free for five seeds. If there are fewer, see "Not enough cores".
- **Disk:** about 2-3 GB per run.
- **Start by 2 January** at the latest, so there is time to add the results before 7 January, 20:00.

## 1. Copy the new code to the cluster (laptop)

This uses a separate folder, so the existing `~/ahmed_pokemon` is not changed.

```bash
git clone --depth 1 -b report-followups https://github.com/as5954/ahmeds_pokemon ~/pokemon_followup
cd ~/pokemon_followup
ssh spf35@<cluster-host> "mkdir -p ~/pokemon_followup"
rsync -av experiments pokemon_3v3_pool_ppo reports spf35@<cluster-host>:~/pokemon_followup/
```

## 2. Reuse the existing setup and test (cluster)

```bash
cd ~/pokemon_followup
ln -s ~/ahmed_pokemon/.venv .venv
ln -s ~/ahmed_pokemon/pokemon-showdown pokemon-showdown
ln -s ~/ahmed_pokemon/node-v22.20.0-linux-x64 node-v22.20.0-linux-x64
source .venv/bin/activate
python -m unittest experiments.test_untied      # expect: Ran 3 tests ... OK
deactivate
nproc; uptime; tmux ls                          # free cores = nproc minus the load average
```

If the test fails, stop and send Josh the output.

## 3. Start Untied (cluster)

```bash
tmux new -s untied1m
```

Then, inside that session:

```bash
cd ~/pokemon_followup
[ -f ~/.smtp_env ] && source ~/.smtp_env
RUN_NAME=untied1m NICE=0 bash experiments/cluster_run.sh \
  --architecture untied --seeds 42 43 44 45 46 --full-eval-seeds 42 43 44 45 46 \
  --total-decisions 1000000 --checkpoint-decisions 25000 --max-concurrent-battles 4 \
  --servers 8 --base-port 9400 \
  --notify-email spf35@bath.ac.uk --on-finish kill-session
```

Wait for `Showdown servers ready on ports [...]`, then press **Ctrl-b** and **d** to leave it running.
The session closes itself and sends an email when it finishes.

**Optional: Deep-Flat.** Do the same in a second session (`tmux new -s deepflat1m`), with
`RUN_NAME=deepflat1m`, `--architecture deepflat` and `--base-port 9500`.

**Not enough cores.** Run seeds 42 43 44 first with `--servers 5`. Then add 45 46 with `--servers 3`,
`--output runs/experiments/untied1m_<timestamp>` (the same folder) and `--resume`.

## 4. Check on it

```bash
cd ~/pokemon_followup
python3 experiments/status.py runs/experiments/untied1m_*
```

- Stuck trainers restart by themselves after 10 minutes.
- **If the whole run stops** (a reboot, for example), start it again with the same command plus
  `--output runs/experiments/untied1m_<timestamp> --resume`. It continues from the last checkpoint.
- Do not start a second copy while the first is running.

## 5. Move-order test, after training finishes (cluster, under an hour)

```bash
cd ~/pokemon_followup
export PATH="$PWD/node-v22.20.0-linux-x64/bin:$PATH" OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
source .venv/bin/activate
python -u experiments/run_move_order_test.py --launch-showdown --servers 4 --base-port 8900 \
  --run untied1m=$(ls -d runs/experiments/untied1m_*) \
  --output runs/experiments/move_order_untied1m
```

Run it inside tmux too. The separate `--output` folder matters: it keeps the existing move-order results safe.

## 6. Send the results back (laptop)

```bash
cd ~/pokemon_followup
git switch -c untied-1m-results
rsync -av --exclude 'training_checkpoint.pt' --exclude 'policy_[0-9]*.pt' --exclude '.showdown-*' \
  spf35@<cluster-host>:~/pokemon_followup/runs/experiments/ runs/experiments/
git add runs/experiments
git status --short | grep '\.pt$'     # should list only the final policy.pt files
git commit -m "Untied to 1M decisions, seeds 42-46"
git push -u origin untied-1m-results
```

Please keep every seed, including any that do badly, and do not rerun a seed because of its result.

---

## How we will read the result (fixed before the runs)

**Main measure.** Win rate averaged over all checkpoints after 500k decisions and over both opponents (typebot
and heuristic). On this measure Scorer averages 61.5% and Flat+Critic 50.7%, a gap of 10.8 points.

**Share kept** = (Untied - Flat+Critic) / (Scorer - Flat+Critic), with a 95% interval that resamples
seeds and pairings.

| Share kept | Untied would be about | What we say |
| --- | --- | --- |
| 75% or more | 58.8% or higher | The direct path explains the final lead. Sharing mainly speeds up learning. |
| 25-75% | 53.4-58.8% | Both matter for the final lead. |
| 25% or less | 53.4% or lower | Sharing explains the final lead. |

- If the interval crosses a boundary, we say the result is uncertain, whatever the central number.
- Final policies (500 battles per opponent) are reported beside it. If the two views disagree, we say so.
- **Move-order test:** a mean fall of 5 points or more means Untied is still tied to move slots at 1M.
- **Deep-Flat, if run:** 3 points or more above Flat+Critic, with an interval above zero, means depth helps
  at 1M. Otherwise we claim no gain from depth.
- We report the result whichever way it goes.
