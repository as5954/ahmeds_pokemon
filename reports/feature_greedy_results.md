# Feature-greedy control: results

Rules were fixed first, in `feature_greedy_preregistration.md`. Full output:
`runs/experiments/feature_greedy/analysis.md`. Battles were run at commit `bac18c3`,
pairing seeds 2027-2030, 500 battles per seed, player and opponent (16,000 in total).

## Win rates (%)

| Player | vs typebot | vs heuristic |
| --- | --- | --- |
| FG-ATTACK (n = 2,000) | 48.5 [46.4, 50.7] | 52.3 [50.2, 54.5] |
| FG-SWITCH (n = 2,000) | 47.9 [45.8, 50.1] | 51.2 [49.1, 53.4] |
| typebot (n = 2,000) | 51.3 [49.1, 53.5] | 53.5 [51.3, 55.7] |
| heuristic (n = 2,000) | 48.8 [46.6, 51.0] | 49.9 [47.7, 52.0] |
| SCORER (5 seeds, 500 each) | 59.3 (sd 0.9) | 60.4 (sd 2.9) |
| SCORER-TB (5 seeds, 500 each) | 61.5 (sd 0.8) | 64.0 (sd 1.5) |

Brackets are Wilson 95% intervals. At seed 2027 all four anchors were within 1.6
points of the report's reference matchups.

## Gap to the better variant (FG-ATTACK), in points

| Agent | vs heuristic (main) | t interval | vs typebot | t interval | Pre-registered row (heuristic) |
| --- | --- | --- | --- | --- | --- |
| SCORER-TB | +11.7 [9.1, 14.2] | [8.0, 15.3] | +13.0 [10.7, 15.3] | [9.7, 16.2] | Ahead by 10 points or more |
| SCORER | +8.1 [4.7, 11.4] | [3.3, 12.8] | +10.8 [8.4, 13.1] | [7.5, 14.1] | Ahead by 3-10 points |

McNemar on the shared seed 2027 pairs, against the heuristic bot: SCORER-TB beats
FG-ATTACK in all 5 training seeds (p <= 0.001), SCORER in 4 of 5 (seed 42: p = 0.22).

## Reading

- Both agents clearly beat the control. SCORER-TB lands in the top row, but its
  interval reaches below 10 points; SCORER lands in the "modest amount" row.
- The control tests one simple rule over the features. It shows PPO does more than
  play the highest-rated move, not that no better hand-written rule exists.
- FG-ATTACK did no better than typebot in the same seat, so the fuller damage
  estimate alone bought nothing measurable.
- FG-SWITCH was not better than FG-ATTACK (-1.1 and -0.6 points, intervals
  overlapping), so this switch rule adds no measurable value.
- FLAT and FLAT+CRITIC take the same 3,267 inputs as the scorers, action features
  included (checked in all 20 checkpoints and run configs).

## Behaviour

| Player | Voluntary switches (of decisions) | Status/set-up (of moves) | Turns per battle |
| --- | --- | --- | --- |
| FG-ATTACK | 0.0% | 0.0% | 7.5 |
| FG-SWITCH | 6.9% | 0.0% | 7.9 |
| SCORER | 7.6% | 19.6% | 9.2 |
| SCORER-TB | 13.6% | 17.6% | 9.8 |

## Text for the report

> SCORER-TB beats the feature-greedy bot by 11.7 points against the heuristic bot
> (95% CI 9.1 to 14.2) and SCORER by 8.1 (4.7 to 11.4), so PPO learns play beyond
> picking the move its features rate best.

## Deviations from the plan

1. The seed 2027 run was killed after 6 of 8 matchups. It was resumed; the six
   finished matchups were kept, not replayed.
2. Tera was never legal: the format has Terastal Clause. The plan's statement that
   the agents could use Tera, and the matching comment in `feature_greedy.py`, are
   wrong. The logged count is 0 of 56,642 decisions over seeds 2028-2030; seed
   2027's count was lost in the interruption.
3. After the runs, `feature_greedy_analysis.py` was changed to leave seeds with an
   incomplete Tera count out of that rate. No win-rate calculation changed.
4. No bot bug fix was needed.
