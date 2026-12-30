| Agent | vs typebot | vs heuristic |
| --- | --- | --- |
| SCORER (5 seeds) | 59.3 (sd 0.9) | 60.4 (sd 2.9) |
| SCORER-TB (5 seeds) | 61.5 (sd 0.8) | 64.0 (sd 1.5) |
| FLAT (5 seeds) | 47.2 (sd 7.2) | 45.8 (sd 6.7) |
| FLAT+CRITIC (5 seeds) | 49.4 (sd 3.1) | 51.5 (sd 1.6) |
| fg_attack (n=2000) | 48.5 [46.4, 50.7] | 52.3 [50.2, 54.5] |
| fg_switch (n=2000) | 47.9 [45.8, 50.1] | 51.2 [49.1, 53.4] |
| typebot (n=2000) | 51.3 [49.1, 53.5] | 53.5 [51.3, 55.7] |
| heuristic (n=2000) | 48.8 [46.6, 51.0] | 49.9 [47.7, 52.0] |

| Gap (agent - bot, points) | 95% CI | t interval | outcome | seed 2027 only | McNemar p per agent seed |
| --- | --- | --- | --- | --- | --- |
| SCORER-TB - fg_attack vs heuristic (better variant): +11.7 | [+9.1, +14.2] | [+8.0, +15.3] | agent ahead by 10 points or more | +11.2 [+6.6, +15.8] | 0.000, 0.000, 0.001, 0.000, 0.000 |
| SCORER-TB - fg_switch vs heuristic: +12.8 | [+10.2, +15.3] | [+9.1, +16.4] | agent ahead by 10 points or more | +13.6 [+9.0, +18.2] | 0.000, 0.000, 0.000, 0.000, 0.000 |
| SCORER - fg_attack vs heuristic (better variant): +8.1 | [+4.7, +11.4] | [+3.3, +12.8] | agent ahead by 3-10 points | +7.6 [+2.5, +12.7] | 0.224, 0.000, 0.004, 0.004, 0.000 |
| SCORER - fg_switch vs heuristic: +9.2 | [+5.8, +12.5] | [+4.4, +13.9] | agent ahead by 3-10 points | +10.0 [+4.9, +15.1] | 0.042, 0.000, 0.000, 0.000, 0.000 |
| SCORER-TB - fg_attack vs typebot (better variant): +13.0 | [+10.7, +15.3] | [+9.7, +16.2] | agent ahead by 10 points or more | +12.7 [+8.3, +17.2] | 0.000, 0.000, 0.000, 0.000, 0.000 |
| SCORER-TB - fg_switch vs typebot: +13.6 | [+11.3, +15.9] | [+10.3, +16.8] | agent ahead by 10 points or more | +14.1 [+9.7, +18.6] | 0.000, 0.000, 0.000, 0.000, 0.000 |
| SCORER - fg_attack vs typebot (better variant): +10.8 | [+8.4, +13.1] | [+7.5, +14.1] | agent ahead by 10 points or more | +10.5 [+6.1, +15.0] | 0.000, 0.000, 0.000, 0.000, 0.000 |
| SCORER - fg_switch vs typebot: +11.4 | [+9.0, +13.7] | [+8.1, +14.7] | agent ahead by 10 points or more | +11.9 [+7.5, +16.4] | 0.000, 0.000, 0.000, 0.000, 0.000 |

| Player | slot-0 | vol. switches | leaves bad matchup | status/set-up | turns |
| --- | --- | --- | --- | --- | --- |
| fg_attack | 54% | 0.0% | 0% | 0.0% | 7.5 |
| fg_switch | 51% | 6.9% | 21% | 0.0% | 7.9 |
| typebot | 58% | 6.5% | 39% | 0.0% | 8.0 |
| heuristic | 61% | 1.3% | 8% | 0.0% | 7.7 |
| SCORER | 36% | 7.6% | 19% | 19.6% | 9.2 |
| SCORER-TB | 36% | 13.6% | 28% | 17.6% | 9.8 |
| FLAT | 25% | 5.6% | 12% | 29.6% | 10.2 |
| FLAT+CRITIC | 39% | 6.2% | 14% | 13.8% | 9.0 |

Tera legal (decisions, pairing seeds [2028, 2029, 2030]): fg_attack 0 of 27980, fg_switch 0 of 28662
Turn-cap forfeits: 0
