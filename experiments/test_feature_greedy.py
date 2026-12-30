from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from experiments.evaluate import MODES, _select_action
from feature_greedy import FG_MODES, TERA_LEGAL_TURNS, feature_greedy_action
from features import (
    MOVE_SLOTS_START, MOVE_SLOT_WIDTH, MOVE_WIDTH, N_FEATURES, TEAM_SLOTS_START,
    TEAM_SLOT_WIDTH,
)


def make_observation(legal, moves=(), team=()):
    """moves: (damage, likely KO, share) per slot. team: the first 8 features per slot."""
    features = np.zeros(N_FEATURES, dtype=np.float32)
    for j, values in enumerate(moves):
        start = MOVE_SLOTS_START + j * MOVE_SLOT_WIDTH + MOVE_WIDTH
        features[start:start + 3] = values
        features[start + 3] = float(6 + j in legal)
    for i, values in enumerate(team):
        start = TEAM_SLOTS_START + i * TEAM_SLOT_WIDTH
        features[start:start + 8] = values
    mask = np.zeros(26, dtype=np.int64)
    mask[list(legal)] = 1
    return {"observation": features, "action_mask": mask}


# active, fainted, HP, can switch in, best damage, threat, threat KOs, outspeeds
THREATENED = (1, 0, 0.5, 0, 0.4, 0.8, 1, 0)
SAFE_GOOD = (0, 0, 0.7, 1, 0.6, 0.2, 0, 0)
SAFE_POOR = (0, 0, 1.0, 1, 0.3, 0.2, 0, 1)
UNSAFE_BEST = (0, 0, 0.1, 1, 1.0, 0.2, 1, 0)
WEAK_MOVES = ((0.2, 0, 0.5), (0.4, 0, 1.0), (0, 0, 0), (0.1, 0, 0.25))


class FeatureGreedyTests(unittest.TestCase):
    def both(self, observation):
        return [feature_greedy_action(observation, mode) for mode in FG_MODES]

    def test_clipped_damage_uses_share_of_best_and_ties_go_to_lowest_index(self):
        moves = ((1.0, 1, 0.6), (1.0, 1, 1.0), (1.0, 1, 1.0), (0.3, 0, 0.1))
        self.assertEqual(self.both(make_observation({6, 7, 8, 9}, moves)), [7, 7])
        # The best move is disabled: take the best legal one.
        self.assertEqual(self.both(make_observation({6, 9}, moves)), [6, 6])

    def test_zero_damage_turns_play_lowest_legal_move(self):
        observation = make_observation({0, 7, 9}, ((0, 0, 0),) * 4, (SAFE_GOOD,))
        self.assertEqual(self.both(observation), [7, 7])

    def test_forced_switch_uses_damage_minus_threat_then_hp_then_index(self):
        fainted = (1, 1, 0, 0, 0, 0, 0, 0)
        self.assertEqual(
            self.both(make_observation({1, 2}, team=(fainted, SAFE_POOR, SAFE_GOOD))), [2, 2])
        low = (0, 0, 0.4, 1, 0.5, 0.25, 0, 0)
        high = (0, 0, 0.9, 1, 0.5, 0.25, 0, 0)
        self.assertEqual(self.both(make_observation({1, 2}, team=(fainted, low, high))), [2, 2])
        self.assertEqual(self.both(make_observation({1, 2}, team=(fainted, high, high))), [1, 1])

    def test_fg_switch_needs_all_four_conditions(self):
        legal = {1, 2, 6, 7, 8, 9}
        team = (THREATENED, UNSAFE_BEST, SAFE_GOOD)

        def play(moves=WEAK_MOVES, team=team, legal=legal, mode="fg_switch"):
            return feature_greedy_action(make_observation(legal, moves, team), mode)

        self.assertEqual(play(), 2)  # not the unsafe switch, although it scores higher
        self.assertEqual(play(mode="fg_attack"), 7)
        not_threatened = (*THREATENED[:6], 0, 0)
        self.assertEqual(play(team=(not_threatened, UNSAFE_BEST, SAFE_GOOD)), 7)
        faster = (*THREATENED[:7], 1)
        self.assertEqual(play(team=(faster, UNSAFE_BEST, SAFE_GOOD)), 7)
        ko = ((0.2, 0, 0.5), (0.4, 1, 1.0), (0, 0, 0), (0, 0, 0))
        self.assertEqual(play(moves=ko), 7)
        # A KO move that is not legal this turn does not count.
        self.assertEqual(play(moves=ko, legal={1, 2, 6}), 2)
        self.assertEqual(play(team=(THREATENED, UNSAFE_BEST, UNSAFE_BEST)), 7)

    def test_never_terastallizes_and_counts_legal_turns(self):
        legal = {1, 6, 7, 8, 9, 22, 23, 24, 25}
        observation = make_observation(legal, WEAK_MOVES, (THREATENED, SAFE_GOOD))
        before = dict(TERA_LEGAL_TURNS)
        self.assertEqual(self.both(observation), [7, 1])
        for mode in FG_MODES:
            self.assertEqual(TERA_LEGAL_TURNS[mode], before.get(mode, 0) + 1)

    def test_evaluator_dispatch_waits_and_single_actions(self):
        self.assertLessEqual(set(FG_MODES), set(MODES))
        battle = SimpleNamespace(wait=False)
        for mode in FG_MODES:
            observation = make_observation({1, 6, 7}, WEAK_MOVES, (THREATENED, UNSAFE_BEST))
            self.assertEqual(_select_action(None, observation, mode, 0, battle), 7)
            self.assertEqual(_select_action(None, make_observation({2}), mode, 0, battle), 2)
            waiting = SimpleNamespace(wait=True)
            self.assertEqual(_select_action(None, make_observation({0}), mode, 0, waiting), 0)


if __name__ == "__main__":
    unittest.main()
