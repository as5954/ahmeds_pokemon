"""Tests for the move-order test: reordered teams, seeded orders, and the driver."""
from __future__ import annotations

import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from experiments.evaluate import evaluate_checkpoint
from experiments.run_move_order_test import plan_jobs, shuffled_command
from pool import SETS, derangement, pack_team, reorder_moves, shuffled_move_orders


def move_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("- ")]


class ReorderTests(unittest.TestCase):
    def test_default_pack_is_unchanged(self) -> None:
        names = ("garchomp", "amoonguss", "kingambit")
        self.assertEqual(pack_team(names), "\n\n".join(SETS[n] for n in names))
        self.assertEqual(pack_team(names, {}), pack_team(names))

    def test_reorder_moves_only_the_move_lines(self) -> None:
        text = SETS["amoonguss"]
        reordered = reorder_moves(text, (3, 2, 0, 1))
        original = move_lines(text)
        self.assertEqual(move_lines(reordered), [original[i] for i in (3, 2, 0, 1)])
        other = lambda t: [line for line in t.splitlines() if not line.startswith("- ")]
        self.assertEqual(other(reordered), other(text))

    def test_reorder_rejects_a_non_permutation(self) -> None:
        with self.assertRaises(ValueError):
            reorder_moves(SETS["amoonguss"], (0, 0, 1, 2))

    def test_derangement_moves_every_move(self) -> None:
        rng = random.Random(1)
        for _ in range(500):
            order = derangement(rng)
            self.assertEqual(sorted(order), [0, 1, 2, 3])
            self.assertTrue(all(order[i] != i for i in range(4)))

    def test_orders_are_reproducible_and_only_for_our_team(self) -> None:
        names = ("garchomp", "amoonguss", "kingambit")
        first = shuffled_move_orders(random.Random(7), names)
        self.assertEqual(first, shuffled_move_orders(random.Random(7), names))
        self.assertEqual(set(first), set(names))
        packed = pack_team(names, first)
        for name in names:
            original = move_lines(SETS[name])
            self.assertIn("\n".join(original[i] for i in first[name]), packed)


class EvaluateCheckpointTests(unittest.TestCase):
    def run_checkpoint(self, root: Path, move_order_seed):
        weights = root / "policy.pt"
        weights.touch()
        seen = {}

        def fake_evaluate_mode(opponent, _model, mode, pairs, seed, rng_seed,
                               _concurrency, _port, move_orders=None):
            seen["pairs"], seen["orders"] = pairs, move_orders
            return {"mode": mode, "battles": len(pairs), "wins": 0, "battle_records": []}

        with (
            patch("experiments.evaluate.load_policy", return_value=None),
            patch("experiments.evaluate._git_revision", return_value="revision"),
            patch("experiments.evaluate.evaluate_mode", side_effect=fake_evaluate_mode),
        ):
            report = evaluate_checkpoint(
                weights, ("typebot",), ("greedy",), 20, 2027, 1, root / "cache.json",
                battle_records_path=root / "b.jsonl", move_order_seed=move_order_seed,
            )
        return report, seen

    def test_shuffle_keeps_the_team_pairings_and_orders_our_team(self) -> None:
        with TemporaryDirectory() as directory:
            plain, plain_seen = self.run_checkpoint(Path(directory), None)
            shuffled, seen = self.run_checkpoint(Path(directory), 7)
        self.assertIsNone(plain_seen["orders"])
        self.assertIsNone(plain["move_order_shuffle"])
        self.assertEqual(seen["pairs"], plain_seen["pairs"])
        self.assertEqual(len(seen["orders"]), 20)
        for (ours, _), orders in zip(seen["pairs"], seen["orders"]):
            self.assertEqual(set(orders), set(ours))
        self.assertEqual(shuffled["move_order_shuffle"]["seed"], 7)


class DriverTests(unittest.TestCase):
    def test_plans_one_job_per_finished_seed_and_passes_the_shuffle_flags(self) -> None:
        with TemporaryDirectory() as directory:
            run = Path(directory) / "slot_run"
            for seed, finished in ((42, True), (43, True), (44, False)):
                folder = run / f"seed_{seed}"
                folder.mkdir(parents=True)
                (folder / "policy.pt").touch()
                if finished:
                    (folder / "evaluation_final.json").write_text(json.dumps({}))
            jobs = plan_jobs({"slot": run}, 500)
            args = SimpleNamespace(opponents=["typebot", "heuristic"], eval_seed=2027,
                                   shuffle_seed=7, max_concurrent_battles=10,
                                   output=Path(directory) / "out")
            command = shuffled_command(args, jobs[0], 8900)
        self.assertEqual([job.name for job in jobs], ["slot_seed42", "slot_seed43"])
        self.assertIn("--shuffle-moves-seed", command)
        self.assertEqual(command[command.index("--seed") + 1], "2027")
        self.assertEqual(command[command.index("--battles") + 1], "500")
        self.assertEqual(command[command.index("--modes") + 1], "greedy")
        self.assertIn(str(args.output / "agent_mode_baselines.json"), command)


if __name__ == "__main__":
    unittest.main()


class ShowdownStartLockTests(unittest.TestCase):
    def test_second_run_waits_until_the_first_has_started_its_servers(self) -> None:
        import threading
        import time
        from experiments import run_scale

        events: list[str] = []
        with TemporaryDirectory() as directory, \
                patch.object(run_scale, "SHOWDOWN_DIR", Path(directory)):
            first_has_lock = threading.Event()

            def first() -> None:
                with run_scale.showdown_start_lock():
                    events.append("first in")
                    first_has_lock.set()
                    time.sleep(0.3)
                    events.append("first out")

            def second() -> None:
                first_has_lock.wait()
                with run_scale.showdown_start_lock():
                    events.append("second in")

            threads = [threading.Thread(target=first), threading.Thread(target=second)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(5)
        self.assertEqual(events, ["first in", "first out", "second in"])

    def test_build_is_retried_once_before_failing(self) -> None:
        from experiments import run_scale

        results = iter([SimpleNamespace(returncode=1), SimpleNamespace(returncode=0)])
        with TemporaryDirectory() as directory, \
                patch.object(run_scale.subprocess, "run", side_effect=lambda *a, **k: next(results)) as run:
            run_scale.build_showdown(Path(directory) / "build.log")
        self.assertEqual(run.call_count, 2)
        with TemporaryDirectory() as directory, \
                patch.object(run_scale.subprocess, "run", return_value=SimpleNamespace(returncode=1)):
            with self.assertRaises(SystemExit):
                run_scale.build_showdown(Path(directory) / "build.log")


class ServerRestartOnRetryTests(unittest.TestCase):
    def make_shared(self):
        from unittest.mock import MagicMock
        from experiments import run_scale

        shared = run_scale.SharedState([9200])
        shared.servers = MagicMock()
        return run_scale, shared

    def test_stalled_trainer_gets_a_fresh_server_before_restarting(self) -> None:
        run_scale, shared = self.make_shared()
        command = ["python", "train", "--showdown-port", "9200"]
        calls = iter([run_scale.ProcessStalled("no battle for 10 min"), None])

        def run_logged(*_args, **_kwargs):
            outcome = next(calls)
            if outcome is not None:
                raise outcome

        with TemporaryDirectory() as directory, \
                patch.object(shared, "run_logged", side_effect=run_logged), \
                patch.object(run_scale, "latest_checkpoint", return_value=(0, None)):
            log = Path(directory) / "train.log"
            log.touch()
            run_scale.run_training(
                SimpleNamespace(stall_minutes=10, stall_restarts=3), shared, 46,
                command, log, Path(directory), Path(directory) / "ckpt.pt", {},
            )
        shared.servers.restart.assert_called_once()
        self.assertEqual(shared.servers.restart.call_args.args[0], 9200)

    def test_timed_out_evaluation_gets_a_fresh_server_before_its_retry(self) -> None:
        run_scale, shared = self.make_shared()
        command = ["python", "evaluate.py", "--showdown-port", "9200"]
        calls = iter([run_scale.ProcessStalled("still running after 30 min"), None])

        def run_logged(*_args, **_kwargs):
            outcome = next(calls)
            if outcome is not None:
                raise outcome

        with TemporaryDirectory() as directory, \
                patch.object(shared, "run_logged", side_effect=run_logged):
            log = Path(directory) / "evaluation.log"
            log.touch()
            run_scale.run_evaluation(SimpleNamespace(), shared, command, log, 30)
        shared.servers.restart.assert_called_once()
        self.assertEqual(shared.servers.restart.call_args.args[0], 9200)

    def test_restart_problems_never_hide_the_retry(self) -> None:
        run_scale, shared = self.make_shared()
        shared.servers.restart.side_effect = RuntimeError("port busy")
        shared.restart_server(["x", "--showdown-port", "9200"], "test")  # must not raise
        shared.restart_server(["x"], "no port in command")  # nothing to restart
        self.assertEqual(shared.servers.restart.call_count, 1)

    def test_external_servers_are_left_alone(self) -> None:
        from experiments import run_scale

        fleet = run_scale.ShowdownFleet(Path("/nonexistent"), None)
        self.assertFalse(fleet.restart(9200))
