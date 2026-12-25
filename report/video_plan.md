# Videos: presentation (≤ 4 min) and agent before/after (≤ 2 min)

Both videos are mandatory: each missing deliverable costs 10 marks. Going
over the time limit costs 5 marks, and nothing after the limit is watched.
**Every member must speak** in the presentation, at a normal speaking pace.

## 1. Agent performance video (≤ 2 minutes)

The spec asks for the agent "before and after training, clearly demonstrating
that learning has occurred". Speeding up the footage is allowed if it stays
clear.

**Record the replays.** Start a local Showdown server first (see the main
README), then:

```bash
python experiments/record_replays.py \
  --policy before=runs/experiments/baselines/untrained/slot_seed42.pt \
  --policy after=runs/experiments/slot_typebot_20261218_144651/seed_42/policy.pt \
  --opponent typebot --battles 8 --seed 7 --output replays
```

This plays the same 8 team matchups with the untrained network ("before") and
the trained Scorer-TB network ("after"). It saves one `.html` replay per
battle in `replays/before/` and `replays/after/`, and writes
`replays/summary.json` with each turn's action. Open the replays in a browser;
they load the Showdown client from the web. Screen-record them, for example
with OBS, at 2–4× speed.

**Suggested cut (about 1:50):**

| Time | Content |
|---|---|
| 0:00–0:10 | Title card: "Before training (untrained network) vs after 1M decisions. Same teams, same opponent (typebot)." |
| 0:10–0:45 | **Before**, one battle at 3× speed. The untrained policy switches back and forth almost every turn and rarely attacks. In our test it took about 30 turns to lose. Caption: "Untrained: random-looking switching, loses." |
| 0:45–1:25 | **After**, the same matchup. It picks super-effective moves: in our test, Torch Song into Amoonguss, Flower Trick into Swampert, Thunderbolt into Corviknight. It switches to a better matchup, and wins in about half the turns. Caption the key moves. |
| 1:25–1:50 | The learning-curve figure (`report/figures/fig_learning_curves.png`) with one line of text: "Win rate vs typebot: 10% untrained → 62% trained (random agent 10%, best rule-based bot 48%)." |

**Be honest in the selection.** The trained agent wins about 60%, not every
game. Pick matchups that show typical behaviour, and keep the overall win rate
on screen so a hand-picked win cannot mislead. A loss in which the trained
agent still plays sensibly is fine to include.

## 2. Presentation video (≤ 4 minutes, every member speaks)

Use 6–7 slides and about 35–40 seconds per speaker. The figures in
`report/figures/` are made for this. Read the script below at a natural pace
and time it. It is about 520 words, roughly 3.5 minutes.

| # | Speaker | Slide | Script (shorten freely) |
|---|---|---|---|
| 1 | Member 1 | Title + a Showdown screenshot | "We trained reinforcement-learning agents to play three-versus-three Pokémon battles in Pokémon Showdown. Each side gets three random Pokémon from a pool of twelve. Both players pick a move or a switch at the same time. Damage, accuracy and critical hits are random, and you can't see the opponent's unrevealed Pokémon. The state space is far too large for a table, around 10^14 HP combinations alone, so we need function approximation." |
| 2 | Member 2 | PPO + action masking | "We implemented PPO ourselves in PyTorch: clipped objective, GAE advantages, illegal actions masked out, and a reward dominated by winning. The agent observes 3,267 features: the field, every visible Pokémon, and features of each available action, such as estimated damage and whether a move would knock the opponent out." |
| 3 | Member 3 | Architecture figure | "Our key design question is how to turn those features into action probabilities. A standard flat head gives each action index its own output. But index 0 is Earthquake for one Pokémon and Moonblast for another. Our action scorer instead rates each move with one shared network from that move's own features. It learns what makes a move good once, for all 39 moves." |
| 4 | Member 4 | Learning curves + results table | "We ran a controlled study: three seeds per condition, one million decisions each, and 500 matched evaluation battles. The scorer passes 50% against its training opponent after 75 to 100 thousand decisions, about ten times sooner than the flat head, and finishes 13 to 16 points ahead. Every scorer seed beats every flat seed. Our best agent wins 62% against typebot and 63% against a heuristic bot it never trained against. A random agent wins 10%." |
| 5 | Member 1 or 5 | Comparison figure | "Why does it work? Giving the flat head a separate critic adds only about 2 to 7 points, with wide intervals. The scorer itself adds 9 to 11 points on top. It isn't capacity, since the actors are within 5% in size, and it isn't better value fitting. The scorer simply learns more from every decision. Win rates against the unseen opponent match the training opponent, so the agent learned general play, not exploits." |
| 6 | Member 2 or 6 | Behaviour + limits | "What limits the best agent? Training only against the hardest opponent gained just 2 to 3 points, so easy opponents aren't the bottleneck. Instead, many games are decided by team matchup and dice: our three seeds disagree on 46% of the team pairings. The clearest weakness is switching: the agent leaves a bad matchup only 19% of the time." |
| 7 | Member 3 | Conclusions + future work | "In short: scoring actions by their features, not their slot, made PPO learn about ten times faster and play better than hand-written bots. Next we'd try self-play, an attention-based policy over all Pokémon, and lookahead search to learn better switching. Thanks for watching." |

If your group has 4 members, members 1–3 take the last three rows. Check every
number against `report/generated/numbers.tex` before recording. The script uses
the values at the time of writing.
