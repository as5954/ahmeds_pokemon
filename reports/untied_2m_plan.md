# Untied continued to 2M decisions: plan and reading rule

Written on 31 December 2026, before any 2M results exist. Commit this file before the run
finishes, so the rule can be shown to have come first.

## Why

At 1M decisions the pre-registered Untied test (`untied_1m_guide.md`) gave "uncertain":
share kept 64% [47, 81]. Untied was still 3.9 points [1.7, 6.0] behind Scorer on the late
average, but it was the only agent still clearly improving:

| Agent | Slope after 500k (points per 100k) |
|---|---|
| Untied | +0.99 [0.82, 1.16], all five seeds positive |
| Flat+Critic | +0.55 |
| Scorer | −0.11 [−0.25, 0.06] |

The open question is whether sharing one scorer across slots **raises the final level**,
or only **makes learning faster**. Training Untied further answers that directly.

## What is run

- The same five Untied seeds (42–46), continued from their 1M checkpoints to 2M decisions.
  Every setting is unchanged. The learning rate and entropy coefficient are constant
  (no annealing), so continuing is the same as having set a 2M budget from the start.
- It runs in a **copy** of the 1M folder (`untied2m_<same timestamp>`), so the 1M results,
  which the pre-registered test used, are never overwritten.
- Checkpoint evaluations every 25k decisions (100 battles per opponent), and a final
  evaluation at 2M (500 battles per opponent, the same pairings as every other final).

## Reading rule (fixed now)

This is an **exploratory** follow-up, and is labelled as such in the report. The 1M result
stays the pre-registered answer.

**Main measure:** Untied's greedy win rate averaged over the checkpoints from 1.525M to 2M
decisions and over both opponents (the same kind of window as the 1M "late average").

**Compared with:** Scorer's late average after 500k at 1M (61.4%). Scorer was not trained
past 1M. Its curve has been flat since about 150k decisions, so its 1M plateau stands in
for its level at 2M. The report states this assumption.

**Test:** Scorer − Untied, with a 95% hierarchical-bootstrap interval (seeds within each
condition, and the 100 checkpoint pairings).

| Result | Verdict | What it means for RQ2 |
|---|---|---|
| Interval includes 0 and the gap is at most 2 points | **caught up** | Sharing mainly speeds up learning; given time, a separate scorer per slot reaches the same level |
| Interval entirely above 0 | **still behind** | Sharing also raises the final level, not only the speed |
| Interval entirely below 0 | **ahead** | Untied ends higher than Scorer; sharing costs final level |
| Interval includes 0 but the gap is over 2 points | **inconclusive** | Five seeds can't tell; say so |

**Also reported, not used for the verdict:**
- the final 2M policy (500 battles) against Scorer's final 1M policy, with its interval;
- Untied's slope over 1.5M–2M, to say whether it has levelled off by 2M;
- per-opponent numbers.

## Move-order test on the 2M policies (added 1 January, before it was run)

Same test as at 1M: each Pokémon's moves are shuffled (shuffle seed 7) and the final
policies play the same 500 pairings per opponent.

- **Same rule as at 1M:** a mean fall of 5 points or more means "still tied to move slots".
  At 1M the fall was 16.9 points.
- **Change since 1M** (exploratory): the 2M fall minus the 1M fall, on the same seeds and
  pairings, with a paired 95% bootstrap interval.

| Interval for the change | Reading |
|---|---|
| Entirely below 0 | Less tied than at 1M: the five slot scorers are becoming more alike with training |
| Includes 0 | No clear change since 1M |
| Entirely above 0 | More tied than at 1M |

Run it with `bash experiments/launch_report_runs.sh move_order_untied2m`, only after every
seed has finished at 2M. The launcher refuses before that, because until then the copied
folder still holds the 1M `policy.pt`, and those would be tested instead.

## Analysis

`report/followup_stats.py` has a section `untied_2m` that applies exactly this rule. It
skips itself until at least three seeds have a `completed` record at 2M decisions, then
writes the `\numUntiedTwo…` macros (including `UntiedTwoVerdict`) and
`report/figures/fig_untied_2m.pdf`. It was tested on a stand-in folder before the run.

## Running it

On the cluster, after copying the updated launcher:

```bash
cd ~/ahmed_pokemon
bash experiments/launch_report_runs.sh untied2m
```

- **First start:** copies `runs/experiments/untied1m_20261230_134119` to
  `runs/experiments/untied2m_20261230_134119`, then resumes every seed to 2M. The copy is 2 GB or more (check first with `du -sh runs/experiments/untied1m_20261230_134119` and `df -h ~`).
- **After a stop:** run the same command again. It resumes in the copy and doesn't copy again.
- **Time:** about 11–12 hours of training per seed, all five in parallel, so roughly
  15–20 hours including evaluations. One email when it finishes.
- **Ports:** 9400–9407, the same as the 1M run (which has finished).
- **Progress:** `python3 experiments/status.py` shows it by default.

## Deadline

The report is due 7 January. If the run isn't finished by **5 January**, report the 1M
result only and put "train Untied longer" in Future Work. Don't rush the analysis of a
half-finished run.
