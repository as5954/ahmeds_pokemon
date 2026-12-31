# Running Untied to 1M decisions (5 seeds)

This page replaces steps 1–6 of `untied_1m_guide.md`. Its "How we will read the result" section stays as written. Here, the run uses the normal project folder and launcher instead of a separate clone, so it gets:
- the Node 22 check, so a session can't start with the wrong Node version;
- the email when the run finishes;
- a fresh Showdown server for every retry, which fixes the freezes from 22 December;
- a guard against starting a second Untied run by mistake.

The settings match the Scorer and Flat+Critic runs it's compared with: the same opponent mix, reward, PPO settings, checkpoint every 25k decisions, and 100 and 500 evaluation battles. Only `--architecture untied` differs.

## 1. Commit and copy the code (laptop)

```bash
cd ~/ahmed_pokemon
git add experiments/launch_report_runs.sh report/followup_stats.py reports/untied_1m_guide.md reports/untied_1m_run.md
git commit -m "Untied to 1M: launcher groups, pre-registered analysis"
git push

rsync -av experiments pokemon_3v3_pool_ppo spf35@<cluster-host>:~/ahmed_pokemon/
```
`rsync` only overwrites code files. It never deletes anything, and the `runs/` folder isn't touched. Commit before any results exist, so the git history shows the reading rules were fixed first.

## 2. Check and start (cluster)

```bash
cd ~/ahmed_pokemon
tmux ls                       # nothing else of ours should be running
nproc; uptime                 # free cores = nproc minus the load average; about 10-15 needed
source .venv/bin/activate && python -m unittest experiments.test_untied experiments.test_metrics && deactivate
bash experiments/launch_report_runs.sh untied1m
```
- **What it starts:** one tmux session, `untied1m`, with seeds 42–46 in parallel on 8 Showdown servers (ports 9400–9407). The output folder is `runs/experiments/untied1m_<date>_<time>`.
- **Duration:** about 12–17 hours, then about 30 minutes of final evaluation.
- **When it finishes:** one email to spf35@bath.ac.uk, and the session closes itself. You can log out once it says `Started`.

**Not enough free cores?** Run 3 seeds first instead. Edit `--seeds`/`--full-eval-seeds` in `runs/experiments/launch/untied1m.sh` before it starts, or ask me for a two-step version.

## 3. Check progress

```bash
python3 experiments/status.py runs/experiments/untied1m_*
tail -5 runs/experiments/launch/untied1m.log
```
- **Lines like `Restarting the Showdown server on port 94xx`** are the fix at work. You don't need to do anything.
- **If the whole run stops** (a reboot, or a killed session), continue from the last checkpoints with:
  ```bash
  bash experiments/launch_report_runs.sh untied1m_resume
  ```
- **The launcher refuses to start `untied1m` a second time** while an `untied1m_*` folder exists. That's deliberate: the guide says no seed is rerun because of its result. The only exception is a folder from a start that never trained anything; for that case, use `NEW_UNTIED_RUN=1 bash experiments/launch_report_runs.sh untied1m`.

## 4. Move-order test (after the email, under an hour)

```bash
bash experiments/launch_report_runs.sh move_order_untied1m
```
- **Where results go:** `runs/experiments/move_order_untied1m/`, separate from the existing move-order results.
- **When it's done:** the log ends with `exit code 0`, and the session closes itself.

## 5. Copy the results back and analyse (laptop)

```bash
cd ~/ahmed_pokemon
for r in $(ssh spf35@<cluster-host> 'cd ~/ahmed_pokemon/runs/experiments && ls -d untied1m_2* move_order_untied1m'); do
  rsync -av --exclude 'training_checkpoint.pt' --exclude 'policy_[0-9]*.pt' --exclude '.showdown-*' \
    spf35@<cluster-host>:~/ahmed_pokemon/runs/experiments/$r/ runs/experiments/$r/
done
python3 report/make_report_assets.py      # first: rebuilds the main tables
python3 report/followup_stats.py          # then: the follow-ups, including Untied at 1M
git add runs/experiments/untied1m_2* runs/experiments/move_order_untied1m report/generated report/figures
git status --short | grep '\.pt$'         # only seed_*/policy.pt may appear
git commit -m "Untied to 1M decisions, seeds 42-46"
```
Keep every seed, including ones that do badly.

## What the analysis produces

`followup_stats.py` adds a section that follows `untied_1m_guide.md` exactly:

| Output | Contents |
|---|---|
| `\numUntiedFullLate`, `…LateTB`, `…LateH` | Main measure: Untied's win rate averaged over the checkpoints after 500k decisions and over both opponents |
| `\numUntiedFullShare`, `…ShareCi` | Share kept = (Untied − Flat+Critic) / (Scorer − Flat+Critic), with a 95% interval resampling seeds and pairings |
| `\numUntiedFullVerdict` | The pre-registered reading: direct path (75% or more), both (25–75%), sharing (25% or less), or uncertain if the interval crosses a boundary |
| `\numUntiedFullLateGap`, `…LateGain` | Scorer − Untied and Untied − Flat+Critic, in points, with intervals |
| `\numUntiedFullFinal…`, `\numUntiedFullViewsAgree` | The same reading on the final 500-battle policies, and whether the two views agree |
| `\numUntiedFullMove…`, `\numUntiedFullMoveTied` | Move-order change per opponent; "still tied" if the mean fall is 5 points or more |
| `generated/tab_untied_full.tex`, `figures/fig_untied_full.pdf` | A table (Flat+Critic, Untied, Scorer; late average and final) and learning curves to 1M |
| `followup_stats.json` → `"untied_full"` | Every number above, plus per-seed values |

**Checked:** with Flat+Critic standing in for Untied, the share comes out as exactly 0%; with Scorer standing in, exactly 100%. The Scorer and Flat+Critic late averages reproduce the guide's 61.5% and 50.7%. The guide's 61.5% is the average of the rounded 59.9% and 63.0%; unrounded, it's 61.4%.

## One thing to decide before the results arrive

The interval on the share kept is wide. In the checks above it spanned about 30–55 percentage points:
- Flat+Critic standing in: −32% to 24%.
- Scorer standing in: 85% to 116%.

The middle band, 25–75%, is only 50 points wide. So unless Untied lands close to Flat+Critic or close to Scorer, the pre-registered rule will most likely say **"uncertain"**, and a clear "both matter" verdict is nearly out of reach with five seeds.

That's not a problem with the run. It's worth knowing now, so the report frames the experiment fairly. If the group wants a different reading rule, change it in `untied_1m_guide.md` and commit it **before** any results exist. After that, keep it as written.
