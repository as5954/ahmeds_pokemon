"""Feature-greedy control: play what the agents' own action features rate best.

Nothing here is learned. The bot reads the observation vector the PPO agents
get (the action-slot groups written by features.action_slot_features) and the
legal-action mask, and nothing else. Both variants were fixed before any win
rate was seen; see reports/feature_greedy_preregistration.md.

* fg_attack: the legal move with the highest estimated damage; after a faint,
  the switch with the best (damage - threat).
* fg_switch: fg_attack, but first switch out when the foe likely KOs the active
  Pokemon, we do not outspeed it, no legal move likely KOs, and a legal switch
  is not itself likely KOed.
"""
from __future__ import annotations

import threading
from collections import Counter
from typing import Any

import numpy as np

from features import (
    MOVE_SLOTS_START, MOVE_SLOT_WIDTH, MOVE_WIDTH, N_FEATURES, TEAM_SIZE,
    TEAM_SLOTS_START, TEAM_SLOT_WIDTH,
)

FG_MODES = ("fg_attack", "fg_switch")

FIRST_MOVE_ACTION = 6
MOVE_COUNT = 4
FIRST_TERA_ACTION = 22

# Offsets inside a move group (after the move descriptor) and a team group.
MOVE_LIKELY_KO = MOVE_WIDTH + 1
MOVE_SHARE_OF_BEST = MOVE_WIDTH + 2  # not clipped by HP, unlike the raw damage at + 0
TEAM_ACTIVE = 0
TEAM_HP = 2
TEAM_BEST_DAMAGE = 4
TEAM_THREAT = 5
TEAM_THREAT_KO = 6
TEAM_OUTSPEEDS = 7

# Decisions per mode on which Terastallizing was legal. The agents may use it;
# this bot never does. Evaluation workers are threads, hence the lock.
TERA_LEGAL_TURNS: Counter[str] = Counter()
_COUNT_LOCK = threading.Lock()


def _best_switch(team: np.ndarray, switches: list[int]) -> int:
    """Highest damage - threat, then higher HP, then lowest index."""
    return max(switches, key=lambda i: (
        team[i, TEAM_BEST_DAMAGE] - team[i, TEAM_THREAT], team[i, TEAM_HP], -i,
    ))


def feature_greedy_action(observation: dict[str, Any], mode: str) -> int:
    if mode not in FG_MODES:
        raise ValueError(f"Unknown feature-greedy mode: {mode}")
    mask = np.asarray(observation["action_mask"], dtype=bool)
    features = np.asarray(observation["observation"], dtype=np.float64)
    if features.shape != (N_FEATURES,):
        raise ValueError(f"Expected {N_FEATURES} features, got {features.shape}")
    moves = features[MOVE_SLOTS_START:TEAM_SLOTS_START].reshape(MOVE_COUNT, MOVE_SLOT_WIDTH)
    team = features[TEAM_SLOTS_START:N_FEATURES].reshape(TEAM_SIZE, TEAM_SLOT_WIDTH)
    legal_moves = [j for j in range(MOVE_COUNT) if mask[FIRST_MOVE_ACTION + j]]
    legal_switches = [i for i in range(TEAM_SIZE) if mask[i]]

    if mask[FIRST_TERA_ACTION:FIRST_TERA_ACTION + MOVE_COUNT].any():
        with _COUNT_LOCK:
            TERA_LEGAL_TURNS[mode] += 1

    if not legal_moves:
        if not legal_switches:
            raise ValueError("Neither a move nor a switch is legal")
        return _best_switch(team, legal_switches)

    if mode == "fg_switch":
        active = next((i for i in range(TEAM_SIZE) if team[i, TEAM_ACTIVE] == 1), None)
        safe = [i for i in legal_switches if team[i, TEAM_THREAT_KO] == 0]
        if (
            safe
            and active is not None
            and team[active, TEAM_THREAT_KO] == 1
            and team[active, TEAM_OUTSPEEDS] == 0
            and all(moves[j, MOVE_LIKELY_KO] == 0 for j in legal_moves)
        ):
            return _best_switch(team, safe)

    # max() keeps the first of equals, so ties, and turns on which every legal
    # move has zero estimated damage, go to the lowest action index.
    return FIRST_MOVE_ACTION + max(legal_moves, key=lambda j: moves[j, MOVE_SHARE_OF_BEST])
