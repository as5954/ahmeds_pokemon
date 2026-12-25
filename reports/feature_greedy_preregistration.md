# Feature-greedy baseline: rules fixed before any battle was run

Question: how much of the agents' roughly 60% win rate do the hand-made action
features give for free? The control bot reads the same observation as the
agents and learns nothing. The result is reported whatever it shows.

## The bot (`pokemon_3v3_pool_ppo/feature_greedy.py`)

**FG-ATTACK (primary)**

1. Waiting, or one legal action: take it.
2. Otherwise play the legal move (actions 6-9) with the highest share of best
   estimated damage. Ties go to the lowest index.
3. If every legal move has zero estimated damage, play the lowest-index one.
4. If no move is legal, take the legal switch with the highest best damage minus
   threat; ties go to higher HP, then lowest index.
5. Never take any other action. Count the decisions on which Tera was legal.

**FG-SWITCH (secondary)**: before step 2, switch out when the foe likely KOs the
active Pokemon, it does not outspeed the foe, no legal move is a likely KO, and
at least one legal switch is not itself likely KOed. Choose among those safe
switches by step 4.

Neither variant is tuned after win rates are seen. One bug fix is allowed, from
the action logs only, and must be written down.

## Evaluation

`evaluate.py`, 500 battles per seed, variant and opponent; pairing seeds 2027 (the
agents' own), 2028, 2029 and 2030; opponents typebot and heuristic; typebot and
heuristic also play our side as anchors. The anchors must land within a few
points of the report's reference matchups (typebot seat 47.2 / 53.2, heuristic
seat 48.0 / 48.6 against typebot / heuristic) or the run stops.

## Analysis (`experiments/feature_greedy_analysis.py`)

- Bot: 2,000 pooled battles per variant and opponent, Wilson 95% interval.
- Gap: agent's mean greedy win rate over its 5 seeds minus the better variant's
  win rate, per opponent. Interval: gap +/- 1.96 * sqrt(s^2/5 + p(1-p)/n), and
  the stricter t version (2.78).
- Pairing seed 2027 only: McNemar's exact test per agent seed on the same 500 pairs.
- Main comparison: the heuristic bot, because typebot is itself a cruder
  damage-greedy bot.

## Outcome rules (gap against the heuristic bot)

| Gap | Reading | What the report says |
| --- | --- | --- |
| Agent ahead by 10 points or more | PPO learned substantial play beyond its features | The headline holds, now backed by a control |
| Agent ahead by 3-10 points, interval above 0 | PPO adds a modest amount on top of the features | Say so plainly; lead with the gap, not the raw 60% |
| Within 3 points, or interval includes 0 | The features carry most of the performance | Reframe around the action representation |
| Bot ahead | The agent fails to use the information it is given | A serious finding: state it and show where the choices differ |

The plan's rows can overlap, so the reading order is fixed here: an interval that
includes 0, or a gap within 3 points either way, is row 3; "bot ahead" needs a gap
below -3 with the interval below 0.
