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
| 1:25–1:50 | The learning-curve figure (`report/figures/fig_learning_curves.png`) with one line of text: "Win rate vs typebot: about 10% untrained → 62% trained (random agent 10%, best rule-based bot 51%)." |

**Be honest in the selection.** The trained agent wins about 60%, not every
game. Pick matchups that show typical behaviour, and keep the overall win rate
on screen so a hand-picked win cannot mislead. A loss in which the trained
agent still plays sensibly is fine to include.

## 2. Presentation video (≤ 4 minutes, every member speaks)

Use 6–7 slides and about 35–40 seconds per speaker. The figures in
`report/figures/` are made for this. Read the script below at a natural pace
and time it. It is about 560 words, roughly 3 minutes 45 seconds, so rehearse with a timer.

| # | Speaker | Slide | Script (shorten freely) |
|---|---|---|---|
| 1 | Member 1 | Title + a Showdown screenshot | "We trained reinforcement-learning agents to play three-versus-three Pokémon battles in Pokémon Showdown. Each side gets three random Pokémon from a pool of twelve. Both players pick a move or a switch at the same time. Damage, accuracy and critical hits are random, and you can't see the opponent's unrevealed Pokémon. The state space is far too large for a table, around 10^15 HP combinations alone, so we need function approximation." |
| 2 | Member 2 | PPO + action masking | "We implemented PPO ourselves in PyTorch: clipped objective, GAE advantages, illegal actions masked out, and a reward dominated by winning. The agent observes 3,267 features: the field, every visible Pokémon, and features of each available action, such as estimated damage and whether a move would knock the opponent out." |
| 3 | Member 3 | Architecture figure | "Our key design question is how to turn those features into action probabilities. A standard flat head gives each action index its own output. But index 0 is Earthquake for one Pokémon and Moonblast for another. Our action scorer instead rates each move with one shared network from that move's own features. It learns what makes a move good once, for all 39 moves." |
| 4 | Member 4 | Learning curves + results table | "We ran five seeds per condition, one million decisions each, and tested everyone on the same 500 team pairings. The scorer learns several times sooner than the flat head and stays about 11 points ahead. Our best agent wins 62% against typebot and 64% against a heuristic bot it never trained against. But a one-line rule that just uses our damage estimates already wins about half. The flat agents don't clearly beat that rule. The scorers beat it by 8 to 13 points, and they beat the best scripted bot by 7 to 11." |
| 5 | Member 5 | "Why the scorer helps" figure (`fig_why`) | "Why does it work? A separate critic adds nothing. So we took the scorer apart, piece by piece. Making the flat network deeper does nothing. Feeding each action's features straight to its own output adds 11 points early in training. Sharing one scorer across all slots adds another 15. Then we rearranged each Pokémon's four moves and replayed the same battles. The game is identical, but the flat heads lost 14 to 19 points, the unshared version lost 8 to 12, and the shared scorer barely changed. Without sharing, networks partly memorise which slot holds which move." |
| 6 | Member 6 | Limits | "What limits the best agent? Not easy opponents: training only against the hardest one barely helps. Partly luck: replaying the same battle changes the winner about one time in five. We also tried quieter, less noisy training, but it did no better than our control. And we trained new agents just to beat ours. Those won only 46%, so we found no obvious weak spot, although longer training might." |
| 7 | Member 3 | Conclusions + future work | "In short: scoring actions by their features, not their slot, made PPO learn several times faster and play better than hand-written bots. Next we'd try self-play, attention over all Pokémon, and lookahead search. Thanks for watching." |

With six members, one member also takes row 7. Check every
number against `report/generated/numbers.tex` before recording. The script uses
the values at the time of writing.
