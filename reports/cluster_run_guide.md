# How to start the report experiments on the cluster

This guide covers starting the runs from scratch, how they finish, and what to
do with the results. For why each run exists and where its results go in the
report, see `reports/experiment_plan.md`.

- **On the laptop:** commands that start with `cd ~/ahmed_pokemon` and use `rsync`.
- **On the cluster:** everything else, after `ssh spf35@<cluster-host>`.
- **`<cluster-host>`:** the same host you normally SSH to.

---

## Part A: one-off setup (about 15 minutes)

### A1. Commit the code and copy it to the cluster (laptop)

```bash
cd ~/ahmed_pokemon
git add experiments reports pokemon_3v3_pool_ppo
git commit -m "Report experiments: baselines, analysis, results.csv, launcher"
git rev-parse HEAD          # note this hash for the report's appendix

rsync -av --relative \
  experiments/run_scale.py experiments/status.py experiments/cluster_run.sh \
  experiments/README.md experiments/run_baselines.py experiments/report_analysis.py \
  experiments/rebuild_results.py experiments/launch_report_runs.sh \
  experiments/test_metrics.py experiments/test_report_analysis.py \
  pokemon_3v3_pool_ppo/prototype_3v3.py \
  spf35@<cluster-host>:~/ahmed_pokemon/
```
This copies only these files and deletes nothing. Run folders on the cluster
aren't touched.

### A2. Check the code on the cluster

```bash
ssh spf35@<cluster-host>
cd ~/ahmed_pokemon
source .venv/bin/activate
python -m unittest experiments.test_metrics experiments.test_report_analysis
python experiments/rebuild_results.py runs/experiments/shared_20261208_155856 runs/experiments/slot_20261208_165622
pip install matplotlib        # for the figures later
deactivate
```
- **Tests:** expect `Ran 38 tests ... OK`. If anything fails, stop here.
- **`rebuild_results.py`:** fills in `results.csv` for the two finished runs on the cluster.

### A3. Email settings (optional)

```bash
nano ~/.smtp_env
```
Type these two lines, with your Gmail address and the 16-character app password, no spaces:
```bash
export SMTP_USER='yourname@gmail.com'
export SMTP_PASSWORD='abcdefghijklmnop'
```
Save with **Ctrl-O** then **Enter**, and exit with **Ctrl-X**. Then:
```bash
chmod 600 ~/.smtp_env            # only you can read it
ls -l ~/.smtp_env                # must start with -rw-------
```
Test it:
```bash
source .venv/bin/activate && source ~/.smtp_env
python -c "from experiments.run_scale import send_notification_email as s; s('spf35@bath.ac.uk', 'Cluster test', 'It works.')"
deactivate
```
`Sent notification email to spf35@bath.ac.uk` means it works. Any other message:
see the table in Part E. Without this file, the runs work the same but send no email.

---

## Part B: start the runs

### B1. Check that the machine has room

```bash
ps -u $USER -o pid,args | grep "pokemon-showdown start" | grep -v grep   # should print nothing
tmux ls                                                                  # old sessions?
nproc                                                                    # total cores
uptime                                                                   # load average
```
- **Old Showdown servers:** if the first command prints any, stop them with `kill <PID>`.
- **Free cores:** roughly `nproc` minus the first load-average number.
- **What each run needs:** each training seed uses about 1.5–2 cores.

| Command | Starts | Needs about |
|---|---|---|
| `priority1` | baselines (≈40 min) + `separate`, 3 seeds (≈13 h) | 7 cores |
| `priority2` | `slot_typebot`, 3 seeds + seed 44 of shared and of slot (≈13–14 h) | 10 cores |
| `v1` (optional) | `v1`, 2 seeds (≈12 h) | 4 cores |

### B2. Preview, then start

```bash
cd ~/ahmed_pokemon
DRY_RUN=1 bash experiments/launch_report_runs.sh priority1    # shows what would start
bash experiments/launch_report_runs.sh priority1
```
If at least 10 more cores are free, also start priority 2 now:
```bash
bash experiments/launch_report_runs.sh priority2
```
Otherwise, start `priority2` when the `separate` email arrives. Start `v1` last,
if there's room and time.

You'll see one line per session, for example:
```
Started 'separate'  (watch: tmux attach -t separate   log: runs/experiments/launch/separate.log)
```

**Notes:**
- **Run it straight from your SSH shell.** The launcher creates its own tmux
  sessions, so you don't need to open one first.
- **You can log out.** Close the laptop once the sessions have started; they keep running.
- **It checks before starting.** If a session of the same name already exists,
  or seed 44's target folders are missing, it starts **nothing** and explains why.

### B3. Check that they really started (about 2 minutes later)

```bash
tmux ls
tail -5 runs/experiments/launch/separate.log
```
- **`tmux ls`** should list `baselines` and `separate`, plus the others if you started them.
- **The log** should show `Showdown servers ready on ports [...]`.
- **To watch a session live:** `tmux attach -t separate`, then **Ctrl-b** then **d** to leave it running.

---

## Part C: while they run

```bash
cd ~/ahmed_pokemon
python3 experiments/status.py        # every condition: stage, progress, speed, stuck?
tmux ls                              # which sessions are still running
```
- **`results.csv`** in each run folder fills up as checkpoints are evaluated,
  every 25k decisions (about 20 minutes per seed). You can copy it or open it at any time.
- **A stuck trainer** is restarted from its last checkpoint by itself after 10
  minutes. `status.py` and the log show `trainer stopped (...); restarting`.
- **Don't** start a second copy of a run that's still going, and don't edit its folder.

---

## Part D: how each run finishes (does it close itself?)

**Yes.** Every session closes itself when its run ends.

| Session | When it's done | Email to spf35@bath.ac.uk? |
|---|---|---|
| `separate`, `slot_typebot`, `shared44`, `slot44`, `v1` | Stops its Showdown servers, sends the email, **closes its tmux session**. It also closes on failure, after emailing the error. | Yes, once at the end. The subject starts with `[run_scale OK]`, `PARTIAL` or `FAILED`. |
| `baselines` | **Closes** if it succeeded. If it failed, it **stays open** so you can read the error (`tmux attach -t baselines`). | No. Check `tail -1 runs/experiments/launch/baselines.log`, which ends with `finished with exit code 0` on success. |

Each session's full output is kept in `runs/experiments/launch/<session>.log`,
and the exact command it ran in `runs/experiments/launch/<session>.sh`.

When `tmux ls` no longer lists a session, that run is finished. Check the
email, or `status.py`, to see whether it succeeded.

---

## Part E: getting the results

### E1. After the baselines (about 40 minutes in): first look

On the cluster:
```bash
cd ~/ahmed_pokemon && source .venv/bin/activate
python experiments/report_analysis.py
deactivate
```
On the laptop:
```bash
cd ~/ahmed_pokemon
rsync -av spf35@<cluster-host>:~/ahmed_pokemon/reports/analysis/ reports/analysis/
```
Open `reports/analysis/summary.md`. Table 1 now has the random-agent row.
Conditions still running show as "needs … runs". Re-run the analysis whenever
you like.

### E2. When every run has finished

1. **Run the analysis again** on the cluster: same commands as in E1.
2. **Copy the analysis to the laptop**, and the run folders too if you want them
   locally. They are large, because they include every checkpoint.
   ```bash
   rsync -av spf35@<cluster-host>:~/ahmed_pokemon/reports/analysis/ reports/analysis/
   rsync -av spf35@<cluster-host>:~/ahmed_pokemon/runs/experiments/ runs/experiments/   # optional
   ```
3. **Check Table 0** in `summary.md`. Each comparison must differ only in the setting
   its question is about.
4. **Write up RQ2 and RQ4** using the interpretation tables in `experiment_plan.md` §1.
5. **Put the figures in LaTeX:** use the `fig_*.pdf` files.

---

## Part F: if something goes wrong

| Problem | What to do |
|---|---|
| The launcher says a session already exists | `tmux attach -t <name>` to see what it is. If it's an old one, `tmux kill-session -t <name>` |
| The log says `Port(s) [...] already have a server` | Find the old server with `ps -u $USER -o pid,args \| grep "pokemon-showdown start"`, `kill <PID>` it, then start that group again |
| An email says `FAILED` or `PARTIAL` | The email lists each failed seed with its error and log file. Fix the cause if there is one, then resume (next row). `PARTIAL` means some seeds finished and others didn't; `FAILED` means none finished. |
| An email says a checkpoint evaluation was skipped | That evaluation hung twice (more than 30 minutes each; they normally take 2–5). The seed still finished, including its final evaluation; only that point on the learning curve is missing. Resume (next row) to fill it in, which takes a few minutes. |
| Resume a training run that stopped | Run the command from `runs/experiments/launch/<session>.sh` again, adding `--output runs/experiments/<its folder> --resume` (the `shared44` and `slot44` commands already have both). Finished checkpoints are kept. |
| The baselines stopped partway | `bash experiments/launch_report_runs.sh baselines`; finished evaluations are skipped |
| The test email says `Username and Password not accepted` | Wrong address or app password: `nano ~/.smtp_env` |
| The test email says `timed out` or `Network is unreachable` | The cluster blocks outgoing email. Runs work without it; use `status.py` |
| `status.py` shows "may be stuck" for more than 20 minutes | Look at the log. The watchdog should have restarted it; if not, tell us what the log says |
| The machine gets overloaded | Every run resumes from its last checkpoint, so stopping one costs at most 25k decisions. Stop the lowest priority first (`v1`): `tmux attach -t v1` then Ctrl-C. Resume it later. |

---

## Cheat sheet

```bash
bash experiments/launch_report_runs.sh priority1     # start baselines + separate
bash experiments/launch_report_runs.sh priority2     # start slot_typebot + seed 44 runs
bash experiments/launch_report_runs.sh v1            # optional
python3 experiments/status.py                        # progress of everything
tmux ls                                              # what is still running
tmux attach -t <name>      # watch one   (Ctrl-b then d to leave)
tail -f runs/experiments/launch/<name>.log           # follow a log (Ctrl-C stops following only)
python experiments/report_analysis.py                # tables and figures (inside .venv)
```
