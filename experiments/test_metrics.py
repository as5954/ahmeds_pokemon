from __future__ import annotations

import csv
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from experiments.evaluate import load_baseline_cache
from experiments.metrics import wilson_interval
from experiments.run_scale import (
    PortPool,
    ProcessStalled,
<<<<<<< HEAD
=======
    failed_seed_details,
>>>>>>> Full_logs-with-new-arch
    SharedState,
    checkpoint_from_evaluation,
    checkpoint_targets,
    evaluation_path_for,
    load_checkpoint_manifest,
    latest_checkpoint,
    numbered_policy_steps,
    resolve_manifest_checkpoint,
    evaluation_rows,
    run_seed,
    run_training,
    training_budget,
    update_results_csv,
)
from pokemon_3v3_pool_ppo.prototype_3v3 import prepare_training_logs


class WilsonIntervalTests(unittest.TestCase):
    def test_interval_is_symmetric_around_half_for_balanced_results(self) -> None:
        low, high = wilson_interval(50, 100)
        self.assertAlmostEqual(low + high, 1.0)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)

    def test_all_wins_and_no_wins_stay_inside_probability_bounds(self) -> None:
        self.assertAlmostEqual(wilson_interval(0, 100)[0], 0.0)
        self.assertAlmostEqual(wilson_interval(100, 100)[1], 1.0)

    def test_rejects_invalid_counts(self) -> None:
        with self.assertRaises(ValueError):
            wilson_interval(1, 0)
        with self.assertRaises(ValueError):
            wilson_interval(2, 1)


class ExperimentCostControlTests(unittest.TestCase):
    def test_checkpoint_targets_include_interval_boundaries_and_final_duration(self) -> None:
        self.assertEqual(
            checkpoint_targets(30 * 60, 5 * 60),
            [300, 600, 900, 1200, 1500, 1800],
        )
        self.assertEqual(checkpoint_targets(620, 300), [300, 600, 620])

    def test_decision_budget_uses_decision_units_in_targets_and_filenames(self) -> None:
        args = SimpleNamespace(total_decisions=2500, checkpoint_decisions=1000)
        self.assertEqual(
            training_budget(args),
            ("decisions", 2500, 1000, [1000, 2000, 2500]),
        )
        self.assertEqual(
            evaluation_path_for(Path("/runs/seed_42"), 1000, "decisions").name,
            "evaluation_000001000decisions.json",
        )

    def test_legacy_checkpoint_is_marked_as_having_inexact_decision_count(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory)
            torch.save({
                "steps": 1200,
                "training_elapsed_seconds": 300.0,
            }, output / "training_checkpoint.pt")
            checkpoint = latest_checkpoint(output)

        self.assertEqual(checkpoint, (1200, 300.0, False))

    def test_fresh_training_resets_logs_and_resume_trims_post_checkpoint_episodes(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results.csv"
            metrics = root / "training_metrics.csv"
            episodes = root / "training_episodes.jsonl"
            results.write_text("stale result\n", encoding="utf-8")
            metrics.write_text("stale metrics\n", encoding="utf-8")
            episodes.write_text(
                '{"steps":4,"session_id":"old"}\n'
                '{"steps":8,"session_id":"interrupted"}\n',
                encoding="utf-8",
            )
            result_fields = ["steps", "wins"]
            metric_fields = ["steps", "entropy"]

            prepare_training_logs(
                results,
                metrics,
                episodes,
                result_fields,
                metric_fields,
                resuming=False,
            )

            self.assertEqual(results.read_text(encoding="utf-8").splitlines(), [
                "steps,wins"
            ])
            self.assertEqual(metrics.read_text(encoding="utf-8").splitlines(), [
                "steps,entropy"
            ])
            self.assertEqual(episodes.read_text(encoding="utf-8"), "")

            results.write_text("steps,wins\n5,2\n", encoding="utf-8")
            metrics.write_text("steps,entropy\n5,0.5\n", encoding="utf-8")
            episodes.write_text(
                '{"steps":4,"environment_steps":4,"session_id":"kept"}\n'
                '{"steps":5,"environment_steps":8,"session_id":"discarded"}\n',
                encoding="utf-8",
            )
            prepare_training_logs(
                results,
                metrics,
                episodes,
                result_fields,
                metric_fields,
                resuming=True,
                checkpoint_steps=5,
                checkpoint_environment_steps=6,
            )
            episode_rows = [
                json.loads(line)
                for line in episodes.read_text(encoding="utf-8").splitlines()
            ]
            result_contents = results.read_text(encoding="utf-8")
            metric_contents = metrics.read_text(encoding="utf-8")

        self.assertEqual(result_contents, "steps,wins\n5,2\n")
        self.assertEqual(metric_contents, "steps,entropy\n5,0.5\n")
        self.assertEqual(episode_rows, [{
            "steps": 4,
            "environment_steps": 4,
            "session_id": "kept",
        }])

    def test_baseline_cache_starts_empty_and_rejects_unknown_schema(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            self.assertEqual(
                load_baseline_cache(path),
                {"schema_version": 1, "entries": {}},
            )
            path.write_text('{"schema_version": 2, "entries": {}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_baseline_cache(path)


class CheckpointProvenanceTests(unittest.TestCase):
    def test_evaluation_json_is_authoritative_for_tested_checkpoint(self) -> None:
        with TemporaryDirectory() as directory:
            evaluation = Path(directory) / "evaluation_0000300s.json"
            evaluation.write_text(json.dumps({
                "weights": "/old/worktree/seed_42/policy_00007168.pt",
            }), encoding="utf-8")
            checkpoint = checkpoint_from_evaluation(evaluation, 300)
        self.assertEqual(checkpoint["decisions"], 7168)
        self.assertEqual(checkpoint["checkpoint"], "policy_00007168.pt")
        self.assertIsNone(checkpoint["training_seconds"])
        self.assertEqual(checkpoint["time_source"], "unrecorded")

    def test_manifest_resolves_checkpoint_after_resume(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory)
            policy = output / "policy_00007168.pt"
            policy.touch()
            manifest = output / "checkpoint_manifest.jsonl"
            manifest.write_text(json.dumps({
                "target_seconds": 300,
                "training_seconds": 301.25,
                "decisions": 7168,
                "checkpoint": policy.name,
                "time_source": "trainer_checkpoint",
            }) + "\n", encoding="utf-8")
            entries = load_checkpoint_manifest(output)
            self.assertEqual(entries[300]["decisions"], 7168)
            self.assertEqual(
                resolve_manifest_checkpoint(output, entries[300]), policy
            )

    def test_intermediate_checkpoint_path_must_include_step_number(self) -> None:
        with self.assertRaises(ValueError):
            numbered_policy_steps("policy.pt")

    def test_resumed_seed_records_the_checkpoint_in_each_evaluation_json(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "seed_42"
            output.mkdir()
            torch.save({
                "steps": 42000,
                "training_elapsed_seconds": 600.0,
            }, output / "training_checkpoint.pt")
            for target, step, wins in ((300, 10000, 31), (600, 20000, 42)):
                policy = output / f"policy_{step:08d}.pt"
                policy.touch()
                (output / f"evaluation_{target:07d}s.json").write_text(
                    json.dumps({
                        "weights": f"/old/run/seed_42/{policy.name}",
                        "results": {
                            "typebot": [{
                                "battles": 100,
                                "wins": wins,
                                "win_rate": wins / 100,
                                "wilson_95": [0.2, 0.5],
                            }]
                        },
                    }),
                    encoding="utf-8",
                )
            args = SimpleNamespace(
                duration_minutes=10,
                checkpoint_minutes=5,
                opponent="curriculum",
                rollout=256,
                learning_rate=0.0003,
                architecture="slot",
                reward="win",
                legacy_features=False,
                intermediate_eval_battles=100,
                eval_battles=500,
                eval_seed=2027,
                max_concurrent_battles=1,
                showdown_ports=[8000],
                full_eval_seeds=set(),
                resume=True,
                eval_opponents=["typebot", "heuristic"],
            )
            shared = SharedState([8000])
            try:
                self.assertTrue(run_seed(args, 42, root, shared))
            finally:
                shared.evaluations.shutdown(wait=True)
            record = json.loads(
                (root / "experiment_log.jsonl").read_text(encoding="utf-8")
            )
        self.assertEqual(
            [entry["decisions"] for entry in record["checkpoint_evaluations"]],
            [10000, 20000],
        )
        self.assertEqual(
            [Path(entry["checkpoint"]).name
             for entry in record["checkpoint_evaluations"]],
            ["policy_00010000.pt", "policy_00020000.pt"],
        )
        self.assertTrue(all(
            entry["training_seconds"] is None
            for entry in record["checkpoint_evaluations"]
        ))

    def test_missing_resumed_target_is_marked_unavailable(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "seed_42"
            output.mkdir()
            torch.save({
                "steps": 42000,
                "training_elapsed_seconds": 300.0,
            }, output / "training_checkpoint.pt")
            args = SimpleNamespace(
                duration_minutes=5,
                checkpoint_minutes=5,
                opponent="curriculum",
                rollout=256,
                learning_rate=0.0003,
                architecture="slot",
                reward="win",
                legacy_features=False,
                intermediate_eval_battles=100,
                eval_battles=500,
                eval_seed=2027,
                max_concurrent_battles=1,
                showdown_ports=[8000],
                full_eval_seeds=set(),
                resume=True,
                eval_opponents=["typebot", "heuristic"],
            )
            shared = SharedState([8000])
            try:
                self.assertTrue(run_seed(args, 42, root, shared))
            finally:
                shared.evaluations.shutdown(wait=True)
            record = json.loads(
                (root / "experiment_log.jsonl").read_text(encoding="utf-8")
            )
        entry = record["checkpoint_evaluations"][0]
        self.assertEqual(entry["status"], "unavailable")
        self.assertNotIn("checkpoint", entry)
        self.assertIn("not substituted", entry["reason"])

    def test_existing_evaluation_is_authoritative_even_if_resume_time_is_earlier(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "seed_42"
            output.mkdir()
            torch.save({
                "steps": 42000,
                "training_elapsed_seconds": 120.0,
            }, output / "training_checkpoint.pt")
            (output / "evaluation_0000300s.json").write_text(
                json.dumps({
                    "weights": "/old/run/seed_42/policy_00007168.pt",
                    "results": {
                        "typebot": [{
                            "battles": 100,
                            "wins": 40,
                            "win_rate": 0.4,
                            "wilson_95": [0.3, 0.5],
                        }]
                    },
                }),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                duration_minutes=5,
                checkpoint_minutes=5,
                opponent="curriculum",
                rollout=256,
                learning_rate=0.0003,
                architecture="slot",
                reward="win",
                legacy_features=False,
                intermediate_eval_battles=100,
                eval_battles=500,
                eval_seed=2027,
                max_concurrent_battles=1,
                showdown_ports=[8000],
                full_eval_seeds=set(),
                resume=True,
                eval_opponents=["typebot", "heuristic"],
            )
            shared = SharedState([8000])
            try:
                self.assertTrue(run_seed(args, 42, root, shared))
            finally:
                shared.evaluations.shutdown(wait=True)
            record = json.loads(
                (root / "experiment_log.jsonl").read_text(encoding="utf-8")
            )
        evaluation = record["checkpoint_evaluations"][0]
        self.assertEqual(evaluation["checkpoint"],
                         "/old/run/seed_42/policy_00007168.pt")
        self.assertIsNone(evaluation["training_seconds"])

    def test_decision_budget_records_each_checkpoint_mode_and_opponent(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "seed_42"
            output.mkdir()
            torch.save({
                "steps": 1000,
                "training_elapsed_seconds": 12.0,
                "decision_count_exact": True,
            }, output / "training_checkpoint.pt")
            policy = output / "policy_00001000.pt"
            policy.touch()
            evaluation_path_for(output, 1000, "decisions").write_text(
                json.dumps({
                    "weights": f"/old/run/seed_42/{policy.name}",
                    "results": {
                        opponent: [
                            {
                                "mode": mode,
                                "battles": 20,
                                "wins": 10,
                                "win_rate": 0.5,
                                "wilson_95": [0.3, 0.7],
                            }
                            for mode in ("greedy", "sampled")
                        ]
                        for opponent in ("typebot", "heuristic")
                    },
                }),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                total_decisions=1000,
                checkpoint_decisions=1000,
                opponent="curriculum",
                rollout=256,
                learning_rate=0.0003,
                architecture="slot",
                reward="win",
                legacy_features=False,
                intermediate_eval_battles=20,
                eval_battles=500,
                eval_seed=2027,
                max_concurrent_battles=1,
                showdown_ports=[8000],
                full_eval_seeds=set(),
                resume=True,
                eval_opponents=["typebot", "heuristic"],
                checkpoint_eval_modes=["greedy", "sampled"],
                checkpoint_eval_opponents=["typebot", "heuristic"],
            )
            shared = SharedState([8000])
            try:
                self.assertTrue(run_seed(args, 42, root, shared))
            finally:
                shared.evaluations.shutdown(wait=True)
            record = json.loads(
                (root / "experiment_log.jsonl").read_text(encoding="utf-8")
            )
            seed_rows = list(csv.DictReader(
                (output / "results.csv").read_text(encoding="utf-8").splitlines()))
            run_rows = list(csv.DictReader(
                (root / "results.csv").read_text(encoding="utf-8").splitlines()))

        self.assertEqual(
            [(row["decisions"], row["opponent"], row["mode"], row["wins"]) for row in seed_rows],
            [("1000", "typebot", "greedy", "10"), ("1000", "typebot", "sampled", "10"),
             ("1000", "heuristic", "greedy", "10"), ("1000", "heuristic", "sampled", "10")],
        )
        self.assertEqual(run_rows, seed_rows)
        self.assertEqual(
            [
                (entry["opponent"], entry["mode"])
                for entry in record["checkpoint_evaluations"]
            ],
            [
                ("typebot", "greedy"),
                ("typebot", "sampled"),
                ("heuristic", "greedy"),
                ("heuristic", "sampled"),
            ],
        )
        self.assertEqual(
            record["checkpoint_evaluations"][0]["target_decisions"], 1000
        )
        self.assertEqual(record["config"]["entropy"], 0.01)

    def test_stuck_checkpoint_evaluation_is_skipped_and_final_still_runs(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "seed_42"
            output.mkdir()
            torch.save({"steps": 2000, "training_elapsed_seconds": 20.0,
                        "decision_count_exact": True}, output / "training_checkpoint.pt")
            for steps in (1000, 2000):
                (output / f"policy_{steps:08d}.pt").touch()
            (output / "policy.pt").touch()
            calls = []

            def fake_run_logged(command, log_path, **watch):
                json_path = Path(command[command.index("--output-json") + 1])
                weights = command[command.index("--weights") + 1]
                calls.append((json_path.name, watch.get("timeout_seconds")))
                log_path.write_text("", encoding="utf-8")
                if json_path.name == "evaluation_000001000decisions.json":
                    raise ProcessStalled("still running after 30 min")
                modes = command[command.index("--modes") + 1:command.index("--battles")]
                json_path.write_text(json.dumps({
                    "weights": weights,
                    "results": {
                        opponent: [{"mode": mode, "battles": 20, "wins": 10,
                                    "win_rate": 0.5, "wilson_95": [0.3, 0.7]}
                                   for mode in modes]
                        for opponent in ("typebot", "heuristic")
                    },
                }), encoding="utf-8")

            args = SimpleNamespace(
                total_decisions=2000, checkpoint_decisions=1000, opponent="curriculum",
                rollout=256, learning_rate=0.0003, architecture="slot", reward="win",
                legacy_features=False, intermediate_eval_battles=20, eval_battles=500,
                eval_seed=2027, max_concurrent_battles=1, showdown_ports=[8000],
                full_eval_seeds={42}, resume=True,
                eval_opponents=["typebot", "heuristic"],
                checkpoint_eval_modes=["greedy", "sampled"],
                checkpoint_eval_opponents=["typebot", "heuristic"],
                eval_timeout_minutes=180, checkpoint_eval_timeout_minutes=30,
            )
            shared = SharedState([8000])
            try:
                with patch.object(shared, "run_logged", side_effect=fake_run_logged):
                    self.assertTrue(run_seed(args, 42, root, shared))
            finally:
                shared.evaluations.shutdown(wait=True)
            record = json.loads((root / "experiment_log.jsonl").read_text(encoding="utf-8"))
            details = failed_seed_details(root, [42])
            final_exists = (output / "evaluation_final.json").is_file()
            timed_out_log_exists = (
                output / "evaluation_000001000decisions.timedout.log").is_file()

        self.assertEqual(calls, [
            ("evaluation_000001000decisions.json", 1800),
            ("evaluation_000001000decisions.json", 1800),
            ("evaluation_000002000decisions.json", 1800),
            ("evaluation_final.json", 10800),
        ])
        self.assertTrue(final_exists)
        self.assertTrue(timed_out_log_exists)
        self.assertEqual(record["status"], "completed")
        statuses = [(entry["target_decisions"], entry["status"])
                    for entry in record["checkpoint_evaluations"]]
        self.assertEqual(statuses[0], (1000, "timed_out"))
        self.assertEqual({status for _, status in statuses[1:]}, {"completed"})
        self.assertEqual(len(details), 1)
        self.assertIn("skipped after timing out twice at 1000", details[0])

    def test_email_details_name_each_failed_seed_from_its_latest_record(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            records = [
                {"seed": 44, "status": "failed", "error": "old", "log": "a.log"},
                {"seed": 43, "status": "completed"},
                {"seed": 44, "status": "failed", "error": "still running after 180 min",
                 "log": "b.log"},
                {"seed": 42, "status": "failed", "error": "x", "log": "c.log"},
                {"seed": 42, "status": "completed"},
            ]
            (root / "experiment_log.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in records) + "not json\n",
                encoding="utf-8")
            details = failed_seed_details(root, [42, 43, 44])
            missing = failed_seed_details(root / "missing", [44])

        self.assertEqual(details, ["seed 44 failed: still running after 180 min\n  log: b.log"])
        self.assertEqual(missing, [])

    def test_decision_training_command_forwards_budget_and_ppo_settings(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "seed_7"
            args = SimpleNamespace(
                total_decisions=10,
                checkpoint_decisions=10,
                opponent="curriculum",
                rollout=256,
                learning_rate=0.0003,
                gamma=0.97,
                gae_lambda=0.9,
                clip=0.15,
                epochs=3,
                minibatch=32,
                entropy=0.02,
                max_grad_norm=0.4,
                architecture="slot",
                reward="win",
                legacy_features=False,
                intermediate_eval_battles=5,
                eval_battles=20,
                eval_seed=2027,
                max_concurrent_battles=1,
                showdown_ports=[8000],
                full_eval_seeds=set(),
                resume=False,
                checkpoint_eval_modes=["greedy"],
                checkpoint_eval_opponents=["typebot"],
            )
            shared = SharedState([8000])
            captured_commands = []

            def fake_run_logged(command, _log_path, **_watch):
                captured_commands.append(command)
                torch.save({
                    "steps": 10,
                    "training_elapsed_seconds": 2.0,
                    "decision_count_exact": True,
                }, output / "training_checkpoint.pt")
                (output / "policy_00000010.pt").touch()
                (output / "policy.pt").touch()

            def fake_checkpoint_evaluation(
                _args, _shared, weights, evaluation_path, _cache, _log
            ):
                evaluation_path.write_text(json.dumps({
                    "weights": str(weights.resolve()),
                    "results": {
                        "typebot": [{
                            "mode": "greedy",
                            "battles": 5,
                            "wins": 3,
                            "win_rate": 0.6,
                            "wilson_95": [0.2, 0.9],
                        }]
                    },
                }), encoding="utf-8")

            try:
                with (
                    patch.object(shared, "run_logged", side_effect=fake_run_logged),
                    patch(
                        "experiments.run_scale.run_checkpoint_evaluation",
                        side_effect=fake_checkpoint_evaluation,
                    ),
                ):
                    self.assertTrue(run_seed(args, 7, root, shared))
            finally:
                shared.evaluations.shutdown(wait=True)

        command = captured_commands[0]
        self.assertEqual(command[command.index("--steps") + 1], "10")
        for flag, value in (
            ("--gamma", "0.97"),
            ("--gae-lambda", "0.9"),
            ("--clip", "0.15"),
            ("--epochs", "3"),
            ("--minibatch", "32"),
            ("--entropy", "0.02"),
            ("--max-grad-norm", "0.4"),
        ):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertNotIn("--time-limit-seconds", command)


<<<<<<< HEAD
=======
class ResultsCsvTests(unittest.TestCase):
    @staticmethod
    def write_evaluation(path: Path, weights: str, wins: int, battles: int,
                         modes=("greedy",)) -> None:
        path.write_text(json.dumps({"weights": weights, "results": {"typebot": [
            {"mode": mode, "battles": battles, "wins": wins, "ties": 0,
             "win_rate": wins / battles, "wilson_95": [0.1, 0.9]} for mode in modes]}}),
            encoding="utf-8")

    def make_seed(self, root: Path, seed: int) -> Path:
        output = root / f"seed_{seed}"
        output.mkdir(parents=True)
        (output / "checkpoint_manifest.jsonl").write_text(
            json.dumps({"decisions": 25000, "training_seconds": 100.04}) + "\n"
            + json.dumps({"decisions": 50000, "training_seconds": 200.0}) + "\n",
            encoding="utf-8")
        # Written out of order: rows must still come out sorted by checkpoint.
        self.write_evaluation(evaluation_path_for(output, 50000, "decisions"),
                              f"/cluster/seed_{seed}/policy_00050000.pt", 6, 10)
        self.write_evaluation(evaluation_path_for(output, 25000, "decisions"),
                              f"/cluster/seed_{seed}/policy_00025000.pt", 3, 10)
        self.write_evaluation(output / "evaluation_final.json",
                              f"/cluster/seed_{seed}/policy.pt", 300, 500,
                              ("greedy", "first_move"))
        return output

    def test_rows_cover_every_checkpoint_then_the_final_evaluation(self) -> None:
        with TemporaryDirectory() as directory:
            output = self.make_seed(Path(directory), 42)
            rows = evaluation_rows(output)

        self.assertEqual(
            [(r["stage"], r["decisions"], r["training_seconds"], r["mode"], r["wins"])
             for r in rows],
            [("checkpoint", 25000, 100.0, "greedy", 3), ("checkpoint", 50000, 200.0, "greedy", 6),
             ("final", 50000, 200.0, "greedy", 300), ("final", 50000, 200.0, "first_move", 300)],
        )
        self.assertEqual({r["seed"] for r in rows}, {42})

    def test_rebuilding_is_idempotent_and_combines_seeds_in_the_run_folder(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in (43, 42):
                self.make_seed(root, seed)
            update_results_csv(root / "seed_42")
            first = (root / "results.csv").read_text(encoding="utf-8")
            update_results_csv(root / "seed_42")
            update_results_csv(root / "seed_43")
            second = (root / "results.csv").read_text(encoding="utf-8")
            seed_rows = (root / "seed_43" / "results.csv").read_text(encoding="utf-8")

        self.assertEqual(first, second)
        rows = list(csv.DictReader(second.splitlines()))
        self.assertEqual(len(rows), 8)
        self.assertEqual([row["seed"] for row in rows], ["42"] * 4 + ["43"] * 4)
        self.assertEqual(len(seed_rows.splitlines()), 5)

    def test_half_written_evaluation_is_skipped_until_the_next_rebuild(self) -> None:
        with TemporaryDirectory() as directory:
            output = self.make_seed(Path(directory), 42)
            evaluation_path_for(output, 75000, "decisions").write_text('{"weights": "/x/pol',
                                                                       encoding="utf-8")
            rows = evaluation_rows(output)

        self.assertEqual(len(rows), 4)

    def test_trainer_leaves_results_csv_alone_when_its_evaluation_is_off(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results.csv"
            results.write_text("seed,stage\n42,final\n", encoding="utf-8")
            prepare_training_logs(None, root / "training_metrics.csv",
                                  root / "training_episodes.jsonl", ["steps"], ["steps"],
                                  resuming=False)
            contents = results.read_text(encoding="utf-8")

        self.assertEqual(contents, "seed,stage\n42,final\n")


>>>>>>> Full_logs-with-new-arch
class WatchdogTests(unittest.TestCase):
    IDLE_CHILD = [sys.executable, "-c", "import time; time.sleep(60)"]

    def test_process_without_progress_is_stopped(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shared = SharedState([8000])
            try:
                with patch("experiments.run_scale.WATCH_INTERVAL_SECONDS", 0.1):
                    started = time.monotonic()
                    with self.assertRaisesRegex(ProcessStalled, "no training battle"):
                        shared.run_logged(
                            self.IDLE_CHILD, root / "child.log",
                            progress_file=root / "episodes.jsonl", stall_seconds=1,
                        )
                self.assertLess(time.monotonic() - started, 20)
                self.assertEqual(shared._children, set())
            finally:
                shared.evaluations.shutdown(wait=True)

    def test_process_over_time_limit_is_stopped(self) -> None:
        with TemporaryDirectory() as directory:
            shared = SharedState([8000])
            try:
                with patch("experiments.run_scale.WATCH_INTERVAL_SECONDS", 0.1):
                    with self.assertRaisesRegex(ProcessStalled, "still running"):
                        shared.run_logged(
                            self.IDLE_CHILD, Path(directory) / "child.log",
                            timeout_seconds=1,
                        )
            finally:
                shared.evaluations.shutdown(wait=True)

    def test_stalled_trainer_restarts_from_latest_checkpoint(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory)
            torch.save({"steps": 25000, "training_elapsed_seconds": 900.0,
                        "decision_count_exact": True},
                       output / "training_checkpoint.pt")
            log_path = output / "train_to_000050000decisions.log"
            commands = []

            def stall_once(command, log, **_watch):
                commands.append(command)
                log.write_text("partial output\n", encoding="utf-8")
                if len(commands) == 1:
                    raise ProcessStalled("no training battle finished for 10 min")

            shared = SharedState([8000])
            record: dict = {}
            try:
                with patch.object(shared, "run_logged", side_effect=stall_once):
                    run_training(
                        SimpleNamespace(stall_minutes=10, stall_restarts=3), shared, 7,
                        ["trainer", "--steps", "50000"], log_path, output,
                        output / "training_checkpoint.pt", record,
                    )
            finally:
                shared.evaluations.shutdown(wait=True)

        self.assertNotIn("--resume", commands[0])
        self.assertEqual(commands[1][-2:], ["--resume", str(output / "training_checkpoint.pt")])
        self.assertEqual(record["trainer_restarts"][0]["resumed_from_decisions"], 25000)
        self.assertTrue(record["trainer_restarts"][0]["stalled_log"].endswith(".stalled1.log"))

    def test_seed_fails_after_restart_limit(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory)
            log_path = output / "train.log"

            def always_stall(_command, log, **_watch):
                log.write_text("", encoding="utf-8")
                raise ProcessStalled("no training battle finished for 10 min")

            shared = SharedState([8000])
            try:
                with patch.object(shared, "run_logged", side_effect=always_stall):
                    with self.assertRaisesRegex(ProcessStalled, "gave up after 2 restarts"):
                        run_training(
                            SimpleNamespace(stall_minutes=10, stall_restarts=2), shared, 7,
                            ["trainer"], log_path, output, output / "ckpt.pt", {},
                        )
            finally:
                shared.evaluations.shutdown(wait=True)
            self.assertTrue((output / "train.stalled2.log").exists())


class PortPoolTests(unittest.TestCase):
    def test_each_port_is_leased_to_one_job_at_a_time(self) -> None:
        pool = PortPool([8000, 8001])
        with pool.lease() as first, pool.lease() as second:
            self.assertEqual({first, second}, {8000, 8001})
            acquired = threading.Event()

            def third_job() -> None:
                with pool.lease():
                    acquired.set()

            worker = threading.Thread(target=third_job)
            worker.start()
            self.assertFalse(acquired.wait(0.2), "a busy port was leased twice")
        self.assertTrue(acquired.wait(5), "a released port was not reused")
        worker.join()


if __name__ == "__main__":
    unittest.main()
