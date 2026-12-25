# Research questions: Q&A on the shared vs slot runs

Notes from a discussion of the research questions for the CM32032 report. The
results come from the two 1M-decision cluster runs:

- `runs/experiments/shared_20261208_155856` (`--architecture shared`, seeds 42 and 43)
- `runs/experiments/slot_20261208_165622` (`--architecture slot`, seeds 42 and 43)

> **Correction (18 Dec):** the answers below say shared reached about 50% against
> typebot by about 400k decisions. Measured with a three-checkpoint average (which
> smooths the 100-battle noise), shared first reaches 50% only at 650k and 950k
> decisions (200k–325k against heuristic). Its learning curve is also still rising
> slightly at 1M. See `reports/experiment_plan.md` and the generated
> `reports/analysis/summary.md` for the current numbers.

The original draft questions being discussed were:

> **The best of both:** one umbrella question with a sub-question per refinement. For example:
>
> *What stops PPO from learning good action choices in 3v3 Pokémon battles, and which design changes fix it?*
>
> - RQ1a: Does scoring actions from their own features fix the flat policy's slot-0 collapse and its slow learning? Is that because of the action scorer or the separate critic? (v1 → v2, plus the `separate` ablation)
> - RQ1b: Does the improved agent generalise to an opponent it never saw, or does it exploit its training opponent? (analysis you mostly already have)
> - RQ1c (only if there's time): Does [one targeted fix] lift the plateau at around 60%? (v2 → v3)

---

## 1. What is the difference between the two runs in terms of these research questions?

The two runs answer part of RQ1a and give you material for RQ1b and RQ1c. One finding cuts against the wording of RQ1a: the `shared` policy did not collapse onto slot 0.

### What the two runs compare

Both runs used the same settings apart from the network:
- **Same features and reward:** the full 3,267 features and the `win` reward.
- **Same training:** opponent mix of 20% random, 30% maxpower and 50% typebot; learning rate 3e-4; entropy 0.01; 1M decisions.
- **Seeds:** 42 and 43 for each run.

| | `shared` | `slot` |
|---|---|---|
| How actions are chosen | one output per action index | each move and switch scored from its own features |
| Critic | shares a network with the actor | separate network |

So the comparison tests the architecture alone. It is **not** a full v1 → v2 comparison, because v1 also used the older features and the legacy reward.

### Final results (500 battles per opponent, greedy play)

| | typebot (trained against) | heuristic (never seen in training) |
|---|---|---|
| shared, seed 42 / 43 | 52.2% / 51.4% | 48.4% / 48.2% |
| slot, seed 42 / 43 | 60.6% / 58.6% | 56.0% / 64.2% |
| **Mean: shared → slot** | **51.8% → 59.6%** | **48.3% → 60.1%** |
| Always first move (baseline) | 25.4% | 25.6% |

Each single-seed result is accurate to about ±4.5 points. Both slot seeds beat both shared seeds against both opponents.

### RQ1a: does scoring each action fix the slot-0 collapse and the slow learning?

- **Slow learning: yes, clearly.**
  - At 25k decisions, slot was already at 41–48% against typebot; shared was at 20–25%.
  - Slot reached about 60% by 100–200k decisions.
  - Shared needed about 400k decisions to reach about 50%, and stayed there.
- **Slot-0 collapse: these runs can't test it.** With the new features, the shared policy never collapsed:

  | How often slot 0 was picked when it was legal | at 25k | at 1M |
  |---|---|---|
  | shared | 14–27% | 27–35% |
  | slot | 40–54% | 32–44% |
  | first-move baseline | 100% | 100% |

  The old audit found the collapse with the old features. The likely explanation is that the per-move damage features, not the network change, removed it. Testing that needs a true v1 run with the old features and legacy reward.
- **Is it the action scorer or the separate critic? Not answered yet.** `shared` → `slot` changes both at once. You need a run with `--architecture separate` (flat outputs, separate critic) to split the two.

### RQ1b: does the agent generalise to an opponent it never saw?

Training includes typebot, and the heuristic opponent is never seen, so these runs answer RQ1b directly.
- **slot:** does as well against heuristic as against typebot (60.1% vs 59.6%). It isn't exploiting its training opponent.
- **shared:** drops slightly against heuristic (48.3% vs 51.8%). That's within noise for two seeds.

The architecture difference is about the same against both opponents: +8 points against typebot and +12 against heuristic.

### RQ1c: does the slot policy plateau at about 60%?

These runs confirm the plateau and give you the v2 baseline, but they don't test a fix.
- **slot:** greedy play against typebot stays around 56–68% (mean about 62%) from about 100–300k decisions through to 1M. Training ten times longer than the 30-minute runs added about 8 points, all of it early.
- **shared:** levels off at about 50% from about 400k decisions.
- **Caveat:** checkpoint results come from 100 battles each, so they vary by about ±10 points between checkpoints. Say "levels off", not an exact number.

### What's still missing

1. **`separate` architecture, 2 seeds, 1M decisions:** needed for the scorer-vs-critic half of RQ1a. At about 24 decisions per second that's roughly 12 hours.
2. **True v1** (`shared` with the old features and legacy reward): only needed if you want to show the slot-0 collapse and what fixed it. If `run_scale.py` doesn't already pass those settings through to the trainer, I can add them.
3. **RQ1c:** a v3 change, tested against this slot run as the baseline.

I'd reword RQ1a, since these runs don't support the collapse claim. For example: "Does scoring actions from their own features make the policy learn faster and reach a higher win rate than a flat output head, and is that because of the scorer or the separate critic?"

---

## 2. Given the results and the specification, are these good research questions?

The structure fits the spec well; the details need work. The spec's description of a grade above 70% asks you to "design experiments to answer specific research questions", "investigate why [your] approaches performed differently" and "assess the reliability of [your] comparisons". One umbrella question with sub-questions, each answered by a comparison of v1 → v2 → v3, does exactly that. The FAQ also explicitly allows "successive variants or refinements of a single algorithm".

### Each question against the spec and your results

**Umbrella: keep it, but make it neutral.** "Which design changes fix it" assumes the answer. The spec's Results section asks "how quickly and how well your agent(s) learn", so build that wording in:
> *How does the design of the policy network affect how quickly and how well PPO learns to choose actions in 3v3 Pokémon battles?*

**RQ1a: the strongest question, but its premise is wrong as written.**
- **The premise:** your results show the flat (`shared`) policy picking slot 0 only 27–35% of the time. With the current features it doesn't collapse, so "does it fix the collapse" can't be answered from these runs.
- **What it should measure instead:** learning speed and final win rate. You have clear evidence for both:
  - **Speed:** slot reaches about 60% by 100–200k decisions; shared needs about 400k to reach about 50%.
  - **Final win rate:** slot 59.6% vs shared 51.8% against typebot.
- **Keep "scorer or critic?":** it's the "why did they perform differently" part the spec rewards. It needs the `separate` run, two seeds at about 12 hours each in parallel, which fits before 7 January.
- **The collapse can still appear in the report**, as motivation in the Method section: the old flat policy with the old features collapsed, and that's why you designed the slot policy. Present it as background, not as a question your experiments answer.

**RQ1b: good, and already answered.** Training uses typebot but never heuristic:
- **slot:** 59.6% against typebot, 60.1% against heuristic.
- **shared:** 51.8% against typebot, 48.3% against heuristic.

It also covers the reliability point. Be clear in the write-up that heuristic is **one** unseen scripted opponent.

**RQ1c: drop it, or move it to Future Work.** Three weeks are left and you have a 7-page limit. Two questions answered thoroughly will score higher than three answered thinly, and the spec rewards rigour over breadth. Your result that the slot policy levels off at about 60% between 100k and 1M decisions belongs in the Discussion, with "what might lift the plateau" (for example historical self-play) in Future Work.

### Gaps the spec will catch

1. **No random-agent baseline.** The FAQ says your agent "should clearly outperform an agent that selects actions randomly". Your results only include the always-first-move baseline. `evaluate.py` can produce this without training, in a few minutes, with a Showdown server running on port 8000:
   ```bash
   python experiments/evaluate.py --modes random maxpower typebot \
     --opponents typebot heuristic --battles 500 \
     --output-json runs/experiments/scripted_baselines.json
   ```
   This also tells you how strong the hand-written bots are when they play against each other, which helps readers judge whether 60% is good.
2. **Only two seeds.** For "assess the reliability of their comparisons", report each seed separately with its 95% intervals, which you already have. Say plainly that two seeds is a limitation. Add a third seed only if compute allows.
3. **Learning curves.** The spec asks for them, and your checkpoint results every 25k decisions give you shared vs slot (and later `separate`). Mention that each point comes from 100 battles, so it varies by about ±10 points.

### Suggested final set

- **RQ1:** Does scoring each action from its own features make PPO learn faster and reach a higher win rate than a flat output head? *(shared vs slot: done)*
- **RQ2:** Is the improvement due to the action scorer or the separate critic? *(add `separate`: about 12 hours)*
- **RQ3:** Does the learned policy generalise to an opponent it never trained against? *(done)*

Each one maps to a single figure or table, which keeps the report within 7 pages.

---

## 3. Could you rewrite the questions so they make sense? What should the fix be, to keep the final question, so that any result is worth reporting? If the report were written as it is, how would it be marked against the specification?

I've checked how the training opponents are set up in the code. One option for the final question needs no code changes, so I'll base the rewrite on that.

### Rewritten questions

**Umbrella:** *How does the way the policy network represents actions affect how quickly and how well a PPO agent learns 3v3 Pokémon battles, and what limits the best agent?*

**RQ1 (speed and strength):** *With identical features, reward and training, does scoring each action from its own features (`slot`) learn faster and reach a higher win rate than a flat output head (`shared`)?*
- **Measures:** decisions needed to reach 50% against typebot; final greedy win rate over 500 battles against both opponents.
- **Status: answered.**
  - Slot is at 41–48% by 25k decisions; shared is at 20–25%.
  - Final win rate is 59.6% vs 51.8% against typebot and 60.1% vs 48.3% against heuristic.

**RQ2 (why):** *Is that gain due to the action scorer or to the separate critic?*
- **Test:** add `--architecture separate` (flat outputs plus a separate critic).
- **Every outcome answers the question:**
  - `separate` ≈ `shared` → the gain comes from the scorer.
  - `separate` ≈ `slot` → the gain comes from the critic.
  - In between → both contribute.

**RQ3 (generalisation):** *Does the policy generalise to an opponent it never trained against, or does it exploit its training opponent?*
- **Measure:** heuristic win rate minus typebot win rate.
- **Status: answered.** Slot: +0.5 points. Shared: −3.5 points.

**RQ4 (the plateau):** *Is the slot policy's plateau at about 60% caused by its training opponents?*

### The change to test in RQ4: train against typebot only

This is the evidence behind the hypothesis, taken from the last 5,000 training battles of each slot seed:

| Training opponent | Share of training battles | Slot training win rate (end of run) |
|---|---|---|
| random | 20% | ~90% |
| maxpower | 30% | ~82% |
| typebot | 50% | ~57% |

Half the training battles are against opponents the agent already beats almost every time, so they teach it little. The test is the same slot setup with `--opponent typebot`, so every battle is against the hardest opponent. `run_scale.py` already supports this, so no code changes are needed.

Every outcome tells you something:

| Result | What it shows |
|---|---|
| Both win rates go up | The plateau came from easy opponents wasting training |
| Typebot goes up, heuristic doesn't (or drops) | The agent exploits its training opponent instead of improving. This links to RQ3 and is a strong finding. |
| No change | The training opponents aren't the cause. The limit is the agent itself (features, network size) or luck in the game. Explain in Discussion; Future Work. |
| Both go down | Variety in training opponents was helping, which is also worth reporting |

The more ambitious alternative is **historical self-play**: training against frozen copies of earlier versions of the agent. It would score higher on Quality ("beyond lectures"), but it needs code changes. The trainer only saves those copies during its own evaluations, which `run_scale.py` turns off. With three weeks left, I'd use typebot-only and put self-play in Future Work.

### Runs to start

Each takes about 12–13 hours. Both can run at the same time:
```bash
RUN_NAME=separate NICE=0 bash experiments/cluster_run.sh --architecture separate \
  --seeds 42 43 --full-eval-seeds 42 43 --total-decisions 1000000 --checkpoint-decisions 25000 \
  --servers 4 --max-concurrent-battles 4 --base-port 8300 \
  --notify-email spf35@bath.ac.uk --on-finish kill-session 2>&1 | tee separate_console.log

RUN_NAME=slot_typebot NICE=0 bash experiments/cluster_run.sh --architecture slot --opponent typebot \
  --seeds 42 43 --full-eval-seeds 42 43 --total-decisions 1000000 --checkpoint-decisions 25000 \
  --servers 4 --max-concurrent-battles 4 --base-port 8400 \
  --notify-email spf35@bath.ac.uk --on-finish kill-session 2>&1 | tee slot_typebot_console.log
```
Also run the scripted baselines (a few minutes, no training). These include the random agent, which the FAQ explicitly asks you to beat:
```bash
python experiments/evaluate.py --modes random maxpower typebot --opponents typebot heuristic \
  --battles 500 --showdown-port <a running server> --output-json runs/experiments/scripted_baselines.json
```

### How the report would likely be marked as it stands

This is my reading of the grade descriptors, not a prediction the markers have to match. A lot depends on the writing, the figures and the videos.

**Estimate as it stands: about 60–67%,** in the "above 60" band.

| Criterion | What works in your favour | What would cost marks as it stands |
|---|---|---|
| **Quality** | A hard domain (hidden information, random outcomes, team selection); your own PPO; the slot network is a real refinement; about 60% against bots, more than double the first-move baseline | 60% against scripted bots isn't strong play in absolute terms. Markers will judge it against the difficulty of the problem. |
| **Understanding** | Clear reasoning for why per-action scoring should help | RQ1a as written claims the slot policy "fixes the slot-0 collapse", but your own data shows shared doesn't collapse. A marker who reads your results will see the contradiction. |
| **Rigour** | 500-battle evaluations with 95% intervals, matched teams, a held-out opponent, learning curves | **No random-agent baseline**, which the FAQ explicitly asks for. "Scorer or critic?" is asked but not answered. Only two seeds. RQ1c is a placeholder. |
| **Presentation** | Unknown yet | RQs that the experiments don't answer weaken the link between "question, experiment, conclusion", which the above-70 descriptor stresses |

**With the changes above, about 68–75% is realistic.** These are the parts of the above-70 descriptor they address:

| Descriptor wording | What covers it |
|---|---|
| "Design experiments to answer specific research questions" | Each RQ maps to exactly one comparison |
| "Investigate why their approaches performed differently" | RQ2 (the `separate` run) and RQ4 |
| "Assess the reliability of their comparisons" | Wilson intervals, results per seed, two seeds stated as a limitation |
| "Selecting baselines and comparisons" | Random, first-move and the scripted bots as reference points |

The spec says grades above 70 are rare. Well-written figures and a tight report within 7 pages matter as much as the extra runs.

**Required items that are easy to forget:**
- **Agent video:** before and after training, at most 2 minutes. The 25k vs 1M checkpoints would work.
- **The GenAI declaration:** this is an Open Lane assessment, so state where AI tools were used, including for this code.
- **A README** that reproduces the runs.
- **Commit the code**, so results can be traced to it. The cluster runs currently record `project_commit: null`.

---

## 4. Would randomising the moves of each Pokémon, so that it doesn't spam a single one (and maybe learns to use buffs on itself or debuffs on the opponent), and improving switching, improve performance and the report mark?

Probably neither, on both counts. The agent already does what you're hoping for, and changing the game now would cost you more marks than it gains.

### The agent doesn't repeat one move

Across 500 battles per seed with greedy play, all four seeds look like this:

| | shared 42 | shared 43 | slot 42 | slot 43 |
|---|---|---|---|---|
| Different moves used | 39 | 39 | 38 | 34 |
| Most-used move's share of all moves | 8.1% | 7.0% | 9.9% | 9.5% |
| Status / boosting moves | 29% | 16% | 22% | 13% |

- **No single move dominates.** The most-used move is under 10% of all moves for every seed.
- **It already boosts itself and weakens the opponent:** Swords Dance, Calm Mind, Synthesis and Roost on itself; Spore, Will-O-Wisp and Thunder Wave on the opponent.

**Shuffling move order wouldn't help slot:** the slot policy uses one scorer for every move, so the order of the moves makes no difference to it. Shuffling would only matter for `shared`.

**Randomising each Pokémon's moveset would change the game itself:** every result so far would no longer be comparable.

**Forcing random moves isn't needed:** PPO already explores by sampling actions, with an entropy bonus to keep it trying different moves.

### Switching is a real weakness, but don't fix it now

| | shared 42 | shared 43 | slot 42 | slot 43 |
|---|---|---|---|---|
| Voluntary switches per decision | 4.0% | 9.3% | 11.4% | 3.9% |
| Switches out when in a bad matchup | 11% | 18% | 26% | 10% |

It stays in when facing a bad matchup 74–90% of the time. Even so, I wouldn't try to fix it now:

1. **The cause is unclear.**
   - **Staying in can be correct:** switching costs a turn and the incoming Pokémon takes a hit.
   - **"Bad matchup" is your own rough measure**, not a judgement of what the right move was.
   - **Switching may not be what holds the win rate down:** slot seed 42 switches three times as often as seed 43, yet both win about 60%. That's only two seeds, so it's weak evidence.
2. **A direct fix means rewarding switches.** That kind of reward shaping is a known source of reward hacking, where the agent switches to collect the reward rather than to win. It also changes what the agent is trained to do, so it would no longer be a like-for-like comparison.
3. **It costs another 12-hour run with no question behind it.** A change that doesn't test a hypothesis adds nothing for Rigour. RQ2 (`separate`) and RQ4 (typebot-only) both do test one.

### What would raise the mark

Turn these numbers into a short **behaviour analysis** in Results or Discussion, comparing shared and slot. It needs no new runs:
- **Move variety and use of status moves:** shows what the agent actually learned, which counts towards "Understanding".
- **Slot-0 rates:** corrects the old collapse story with your own data.
- **Switching as a limitation:** "rarely switches out of bad matchups", with a suggested cause.

Put "improve switching", for example through self-play or a better switch-threat feature, in **Future Work**. Your own data motivates it, which is what the spec asks Future Work to do.

If the typebot-only run (RQ4) changes switching behaviour, that's worth reporting as well, and it comes from a run you're already doing.
