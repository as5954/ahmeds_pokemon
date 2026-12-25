# Experiment plan for the CM32032 report

What we still need to run, how to run it, and where each result goes in the report.
It covers only the experiments and how they support the report's sections and
the marking criteria. Writing the Background, recording the videos and so on
are not covered here.

Today: 18 December 2026. Deadline: 7 January 2027, 20:00.

---

## 1. Research questions

**Umbrella question:** How does the way the policy network represents actions
affect how quickly and how well a PPO agent learns 3v3 Pokémon battles, and
what limits the best agent?

| | Question | Comparison | Status |
|---|---|---|---|
| **RQ1** | With identical features, reward and training, does scoring each action from its own features (`slot`) learn faster and reach a higher win rate than a flat output head (`shared`)? | slot vs shared | **Answered** (2 seeds; adding a 3rd) |
| **RQ2** | Is that gain due to the action scorer or to the separate critic? | separate vs shared, slot vs separate | **Needs the `separate` run** |
| **RQ3** | Does the policy generalise to an opponent it never trained against, or does it exploit its training opponent? | heuristic vs typebot win rate, same teams | **Answered** |
| **RQ4** | Is the slot policy's plateau at about 60% caused by its training opponents? | slot_typebot vs slot | **Needs the `slot_typebot` run** |
| Motivation | Did the original flat policy's slot-0 collapse come from the network, or from the old features and reward? | shared vs v1 | Optional: needs the `v1` run |

### What each outcome means (decide this before the results come in)

Writing down the interpretation of every outcome in advance means the report
can't be accused of fitting the story to the data. That matters for Rigour.

**RQ2.** Δ = final greedy win rate difference, judged against the paired 95% interval and the spread across seeds.

| Result | Conclusion |
|---|---|
| separate ≈ shared, slot > separate | The gain comes from the **action scorer** |
| separate ≈ slot > shared | The gain comes from the **separate critic** |
| shared < separate < slot | Both contribute; report each step's share |
| separate < shared | Separating the critic alone hurts; the scorer needs it, or the two interact |

Prior hints, not evidence:
- An unarchived 12-minute ablation found the flat head with a separate critic at 20.7%, against 23.5% for the shared version.
- In our 1M runs, the shared critic explains more of the return than slot's critic does (explained variance 0.35 vs 0.30, Table 6).

Both lean towards "the scorer, not the critic". That is why the prediction is worth stating up front.

**RQ4.** Compare against slot's typebot and heuristic win rates.

| Result | Conclusion |
|---|---|
| Both go up | Easy training opponents were wasting about half the training |
| Typebot up, heuristic flat or down | It exploits its training opponent (links to RQ3) |
| No change | The training opponents aren't the cause. The limit lies in the agent (features, network size) or in the game (team matchup, luck: see Table 7) |
| Both go down | Variety in training opponents was helping |

---

## 2. What is missing, and why it matters for the mark

| Missing | Why the spec needs it | Fix |
|---|---|---|
| **Random-agent baseline** | The FAQ says the agent "should clearly outperform an agent that selects actions randomly". We only have the always-first-move baseline. | `run_baselines.py` (≈40 min, no training) |
| **Scripted bots playing our side** | Tells the reader whether 60% is good. The spec asks for "informative baselines". | same script |
| **Untrained networks (0 decisions)** | The learning curves have to start from the untrained network to show learning; it's also the "before" agent for the video | same script |
| **`separate` condition** | RQ2: the "investigate why approaches performed differently" part of the >70% descriptor | 3 seeds × 1M decisions |
| **`slot_typebot` condition** | RQ4: tests a specific explanation for the plateau | 3 seeds × 1M decisions |
| **Third seed (44) for shared and slot** | "Assess the reliability of their comparisons": two seeds can't show spread | resume the existing folders with `--seeds 44` |
| `v1` condition (optional) | Supports the slot-0 collapse story with our own data instead of an unarchived audit | 2–3 seeds × 1M decisions |
| **Analysis and figures** | Learning curves, intervals, paired comparisons, behaviour | `report_analysis.py` (done; re-run when results arrive) |

---

## 3. Experiment design

### Conditions

Every condition trains for 1,000,000 decisions with PPO and identical settings
(learning rate 3e-4, γ 0.99, GAE λ 0.95, clip 0.2, 4 epochs, minibatch 64,
entropy 0.01, rollout 256, grad-norm 0.5). Each one changes exactly one thing
relative to the condition it's compared with.

| Condition (`RUN_NAME`) | Network | Features | Reward | Training opponents | Seeds | Compared with |
|---|---|---|---|---|---|---|
| `v1` (optional) | flat, shared critic | old (2,823) | legacy | curriculum | 42, 43 (44) | shared |
| `shared` | flat, shared critic | full (3,267) | win | curriculum | 42, 43, **44** | v1, separate, slot |
| `separate` | flat, **separate critic** | full | win | curriculum | **42, 43, 44** | shared, slot |
| `slot` | **per-action scorer**, separate critic | full | win | curriculum | 42, 43, **44** | shared, separate |
| `slot_typebot` | per-action scorer, separate critic | full | win | **typebot only** | **42, 43, 44** | slot |

Curriculum = random 20%, maxpower 30%, typebot 50%; no self-play. Bold = still to run.

`report_analysis.py` checks this automatically. Table 0 lists the settings in
which each compared pair differs, so a mistake in a command shows up there.

### Evaluation protocol (already built in)

- **Checkpoint evaluations:** every 25k decisions, 100 battles against each of typebot and the heuristic bot, greedy and sampled. These give the learning curves.
- **Final evaluation:** 500 battles against each opponent, in greedy, sampled and always-first-move modes.
- **Matched teams:** every evaluation uses `--eval-seed 2027`, so **every agent plays the same 500 team pairings**. Comparisons are therefore paired by team pairing.
- **Statistics:**
  - Each win rate gets a Wilson 95% interval.
  - A difference between conditions gets a paired-bootstrap 95% interval over team pairings.
  - Each seed is also shown, because the intervals cover evaluation noise, not differences between training seeds.
- **The heuristic bot never appears in training**, so it measures generalisation (RQ3).

---

## 4. How to run it

The step-by-step instructions are in **`reports/cluster_run_guide.md`**: setup,
starting, checking, how the runs finish, getting the results, and what to do if
something fails. In short:

1. Commit; `rsync` the code to the cluster; run the tests (guide, Part A).
2. Optional email file: `~/.smtp_env`, `chmod 600` (guide, A3).
3. `bash experiments/launch_report_runs.sh priority1`, then `priority2` when
   there are free cores, and `v1` last (guide, Part B).
4. Check with `python3 experiments/status.py`. Each training run emails once
   and closes its own session when it's done (guide, Parts C and D).
5. `python experiments/report_analysis.py` on the cluster; copy
   `reports/analysis/` back (guide, Part E).

## 5. Where each output goes in the report

The 7-page limit is tight. Suggested budget: 3 figures and 3 small tables in
the main body, the rest in the appendices. Every element answers a named question.

| Output | Report section | Answers | The sentence it supports |
|---|---|---|---|
| **Table 0** (conditions) | Method | all | "Each condition changes one design choice; everything else is fixed (Table 0)." |
| **Fig. 1** `fig_learning_curves` | Results | RQ1, RQ2, RQ4, "how quickly" | Learning curves from 0 decisions, every condition, against both opponents, with the random and first-move baselines |
| **Table 1** (final win rates + baselines) | Results | "how well", baselines | Final performance with intervals; clearly above random and the scripted bots' level |
| **Table 2** (paired differences) | Results | RQ1, RQ2, RQ4 | Each question's answer as a difference with a 95% interval and seed agreement |
| **Table 3** (learning speed) | Results (or merge into Table 2) | RQ1, RQ4 | Decisions to reach 50%; second-half slope ≈ 0 = plateau |
| **Table 4** (generalisation gap) | Results | RQ3 | heuristic − typebot on the same teams |
| `fig_final_win_rates` | Appendix (or main, instead of Table 1) | RQ1–RQ4 | The same as Table 1, visually |
| **Table 5** (behaviour) | Discussion | why, RQ1 | Slot-0 rate, switching, move variety: what each network learned to do |
| **Fig. 2** `fig_training_dynamics` | Discussion | RQ2, RQ4 | Critic quality (explained variance) and exploration (entropy) over training |
| **Fig. 3** `fig_training_opponents` | Discussion | RQ4 | Training win rate per opponent: random and maxpower are nearly saturated |
| **Table 7** (team matchups) | Discussion | umbrella "what limits" | Share of team pairings no agent ever wins: a ceiling from team luck |
| Table 6 (training dynamics) | Appendix | RQ2, RQ4 | The numbers behind Fig. 2 |
| `configurations.csv`, run configs | Appendix (reproducibility) | — | Every hyperparameter; how they were chosen |

### What the existing results already say

From the shared and slot runs, 2 seeds each, regenerated by the script:

| Result | Numbers | Table |
|---|---|---|
| **RQ1, final win rate** | Slot beats shared by **+7.8 points** against typebot [95% CI +4.0, +11.7] and **+11.8** against heuristic [+8.0, +15.5]. Both slot seeds are above both shared seeds. | 2 |
| **RQ1, learning speed** | Slot's three-checkpoint mean reaches 50% at **75k–100k decisions**. Shared reaches it only at **650k and 950k** against typebot, and at 200k–325k against heuristic. | 3 |
| **Plateau** | Slot's second-half slope is about 0 (−0.4 and +0.0 points per 100k), so it has levelled off at about 60%. **Shared is still rising slowly** (+0.6 and +0.9 per 100k), so the gap may narrow with more training. | 3 |
| **RQ3** | Gap (heuristic − typebot) is **+0.5** for slot [−2.9, +3.9] and **−3.5** for shared [−7.0, 0.0]. | 4 |
| **Behaviour** | Neither network collapses onto slot 0 (26–43% when legal). Both use 34–39 different moves and many status/set-up moves. Both rarely switch out of bad matchups (10–26%). | 5 |
| **Matchups** | 10% of team pairings were never won in 8 attempts. Slot loses 23–25% of pairings in both seeds and wins 43–45% in both, so the team draw decides much of each outcome. | 7 |

The plateau finding needs care in the write-up: shared's slight upward slope
is a limitation to state, not something to hide.

---

## 6. Limitations to state in the report

Stating these openly earns Rigour marks; leaving them out loses them.

| Limitation | What to say |
|---|---|
| **Few training seeds** | 3 per condition (2 if seed 44 isn't finished). The intervals cover evaluation noise; the seed spread is shown separately. |
| **Checkpoint noise** | Each checkpoint is 100 battles (about ±10 points), so the curves are smoothed in Table 3. |
| **Scripted opponents only** | Generalisation is tested against one unseen scripted bot, not human players or self-play. |
| **Showdown randomness** | Not fully controlled by the seed; only the team pairings are matched. |
| **Fixed budget** | 1M decisions per run. Shared hadn't fully plateaued (Table 3). |
| **Hyperparameters not tuned per architecture** | Same settings for all conditions. This keeps the comparison fair, but may not be each network's best. |
| **Rough measures** | "Bad matchup" and damage estimates are our own approximations. |

---

## 7. Checklist against the >70% grade descriptor

| Descriptor | Covered by |
|---|---|
| "design experiments to answer specific research questions" | §1: each RQ maps to one comparison; interpretations written before results |
| "selecting baselines and comparisons that help them evaluate their approaches" | Random, first-move, maxpower, typebot, heuristic agents; untrained networks; the ablation ladder v1 → shared → separate → slot |
| "investigate why their approaches performed differently" | RQ2 (scorer vs critic), RQ4 (training opponents), Table 5 (behaviour), Fig. 2 (critic and entropy), Table 7 (matchup ceiling) |
| "assess the reliability of their comparisons" | Wilson and paired-bootstrap intervals, per-seed columns, 3 seeds, matched teams |
| "explain how any experimental limitations affect their conclusions" | §6 |
| "beyond a straightforward application of methods covered in lectures" | Own PPO; the action-scoring network is a refinement justified by the failure analysis; a controlled ablation |
| "how quickly and how well your agent(s) learn" (Results section) | Fig. 1 and Table 3 (how quickly), Tables 1 and 2 (how well) |
| FAQ: "clearly outperform an agent that selects actions randomly", learning curves | Table 1 random row, Fig. 1 baselines and the 0-decision point |
| "carefully selected figures … clearly legible" | 3 main figures sized for the template, as vector PDFs, labelled directly, with colour-blind-safe colours plus markers |
| Reproducibility (Source Code, appendix) | `runs/experiments/launch/*.sh` (exact commands), `run_config.json` per seed, the commit hash, the README |

---

## 8. Timeline

| Dates | Step |
|---|---|
| 18–19 Dec | Steps 1–4: commit and copy the code, start `priority1` (and `priority2` if cores allow) |
| 19–20 Dec | Copy the baselines back; run `report_analysis.py`; draft Method and Results with the RQ1/RQ3 numbers |
| 20–21 Dec | Priority 1–2 runs finish; start `v1` or seed 44 if not done yet |
| 22–23 Dec | All runs back; final analysis; fill in the RQ2/RQ4 tables using the interpretations in §1 |
| 23 Dec – 3 Jan | Write Discussion, Limitations and Future Work from Tables 5–7; record videos |
| 4–6 Jan | Check the 7-page limit, figure legibility, the GenAI declaration and the README |
| 7 Jan, 20:00 | Deadline |

Leave about a day's slack for any run that has to be restarted; the watchdog
handles stuck trainers by itself.
