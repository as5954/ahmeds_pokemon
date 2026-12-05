from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.evaluate import (
    _select_action,
    evaluate_checkpoint,
    evaluate_mode,
    write_battle_records,
)


class EvaluationBattleRecordTests(unittest.TestCase):
    def test_records_pair_identity_outcome_turns_actions_and_seeds(self) -> None:
        battle = SimpleNamespace(
            won=False,
            lost=False,
            turn=0,
            active_pokemon=SimpleNamespace(moves={}),
            available_moves=[],
        )
        env = SimpleNamespace(env=SimpleNamespace(battle1=battle), close=lambda: None)

        def reset_teams(_env, *, ours, theirs):
            battle.turn = 0
            battle.won = False
            battle.lost = False
            return {"action_mask": np.ones(26, dtype=bool)}, None, ours, theirs

        def step_safely(_env, _action):
            battle.turn = 7
            battle.won = True
            return {}, 0.0, True, 0

        with (
            patch("experiments.evaluate.make_env", return_value=env),
            patch("experiments.evaluate.reset_teams", side_effect=reset_teams),
            patch("experiments.evaluate.step_safely", side_effect=step_safely),
            patch("experiments.evaluate._select_action", return_value=6),
            patch("experiments.evaluate.describe_action", return_value="MOVE:protect"),
            patch("experiments.evaluate.bad_matchup", return_value=False),
        ):
            result = evaluate_mode(
                "typebot",
                None,
                "greedy",
                [(("A", "B", "C"), ("D", "E", "F"))],
                seed=2027,
                opponent_rng_seed=88,
                max_concurrent_battles=1,
            )

        record = result["battle_records"][0]
        self.assertEqual(record["team_pair_id"], "2027:000000")
        self.assertEqual(record["winner"], "agent")
        self.assertEqual(record["turns"], 7)
        self.assertEqual(record["action_summary"], {"MOVE:protect": 1})
        self.assertEqual(record["team_seed"], 2027)
        self.assertEqual(record["opponent_rng_seed"], 88)
        self.assertEqual(record["slot0_legal_decisions"], 1)
        self.assertEqual(record["slot0_selected_decisions"], 1)
        self.assertEqual(record["slot0_selection_rate"], 1.0)

    def test_action_statistics_track_opportunities_and_move_usage(self) -> None:
        move = SimpleNamespace(
            id="spore",
            category=SimpleNamespace(name="STATUS"),
            self_boost=None,
            boosts=None,
        )
        battle = SimpleNamespace(
            won=False,
            lost=False,
            turn=0,
            active_pokemon=SimpleNamespace(moves={"spore": move}),
            available_moves=[move],
        )
        env = SimpleNamespace(env=SimpleNamespace(battle1=battle), close=lambda: None)
        actions = iter([0, 6, 6])
        step_count = 0

        def reset_teams(_env, *, ours, theirs):
            return {"action_mask": np.ones(26, dtype=bool)}, None, ours, theirs

        def step_safely(_env, _action):
            nonlocal step_count
            step_count += 1
            battle.turn = step_count
            return {
                "action_mask": np.ones(26, dtype=bool)
            }, 0.0, step_count == 3, 0

        with (
            patch("experiments.evaluate.make_env", return_value=env),
            patch("experiments.evaluate.reset_teams", side_effect=reset_teams),
            patch("experiments.evaluate.step_safely", side_effect=step_safely),
            patch(
                "experiments.evaluate._select_action",
                side_effect=lambda *_args: next(actions),
            ),
            patch("experiments.evaluate.describe_action", return_value="action"),
            patch("experiments.evaluate.bad_matchup", return_value=True),
        ):
            result = evaluate_mode(
                "typebot",
                None,
                "greedy",
                [(("A", "B", "C"), ("D", "E", "F"))],
                seed=1,
                opponent_rng_seed=2,
                max_concurrent_battles=1,
            )

        record = result["battle_records"][0]
        self.assertEqual(record["slot0_legal_decisions"], 3)
        self.assertEqual(record["slot0_selected_decisions"], 2)
        self.assertAlmostEqual(record["slot0_selection_rate"], 2 / 3)
        self.assertEqual(record["voluntary_switches"], 1)
        self.assertEqual(record["forced_switches"], 0)
        self.assertEqual(record["bad_matchup_opportunities"], 3)
        self.assertEqual(record["bad_matchup_switches"], 1)
        self.assertEqual(record["status_setup_move_counts"], {"spore": 2})

    def test_scripted_mode_orders_are_converted_to_environment_actions(self) -> None:
        battle = object()
        player = SimpleNamespace()
        observation = {"action_mask": np.ones(26, dtype=bool)}
        with (
            patch(
                "experiments.evaluate.typebot_order",
                return_value="typebot-order",
            ) as choose_typebot,
            patch(
                "experiments.evaluate.SinglesEnv.order_to_action",
                return_value=8,
            ) as convert,
        ):
            action = _select_action(
                None, observation, "typebot", 0, battle, player
            )

        self.assertEqual(action, 8)
        choose_typebot.assert_called_once_with(player, battle)
        convert.assert_called_once_with("typebot-order", battle)

    def test_writes_one_compact_json_object_per_line(self) -> None:
        records = [
            {"team_pair_id": "10:000000", "winner": "agent"},
            {"team_pair_id": "10:000001", "winner": "opponent"},
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "battles.jsonl"
            write_battle_records(path, records)
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(rows, records)

    def test_baseline_cache_reuses_battle_records_with_matching_seed_config(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "policy.pt"
            weights.touch()
            cache = root / "baseline.json"
            records_path = root / "battles.jsonl"

            def fake_evaluate_mode(
                opponent, _model, mode, _pairs, seed, opponent_rng_seed,
                _concurrency, _port,
            ):
                return {
                    "mode": mode,
                    "battles": 1,
                    "wins": 1,
                    "ties": 0,
                    "win_rate": 1.0,
                    "wilson_95": [0.2, 1.0],
                    "decisions_per_battle": 1.0,
                    "cap_forfeits": 0,
                    "concurrent_battles": 1,
                    "elapsed_seconds": 0.1,
                    "battle_records": [{
                        "team_pair_index": 0,
                        "team_pair_id": f"{seed}:000000",
                        "team_seed": seed,
                        "opponent_rng_seed": opponent_rng_seed,
                        "opponent": opponent,
                        "mode": mode,
                        "winner": "agent",
                    }],
                }

            with (
                patch("experiments.evaluate.load_policy", return_value=None),
                patch("experiments.evaluate._git_revision", return_value="revision"),
                patch(
                    "experiments.evaluate.evaluate_mode",
                    side_effect=fake_evaluate_mode,
                ) as evaluate,
            ):
                first = evaluate_checkpoint(
                    weights, ("typebot",), ("first_move", "typebot"), 1, 2027, 1,
                    cache, battle_records_path=records_path,
                )
                second = evaluate_checkpoint(
                    weights, ("typebot",), ("first_move", "typebot"), 1, 2027, 1,
                    cache, battle_records_path=records_path,
                )

            rows = [
                json.loads(line)
                for line in records_path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(first["battle_records"]["records"], 2)
        self.assertEqual(second["first_move_baselines"]["reused"], ["typebot"])
        self.assertEqual(
            second["scripted_agent_baselines"]["reused"], ["typebot:typebot"]
        )
        self.assertEqual(rows[0]["team_pair_id"], "2027:000000")
        self.assertTrue(rows[0]["evaluation_id"])
        self.assertTrue(any(
            row["record_id"].endswith(":2027:000000:typebot:first_move")
            for row in rows
        ))
        self.assertTrue(rows[0]["weights"].endswith("policy.pt"))


if __name__ == "__main__":
    unittest.main()
