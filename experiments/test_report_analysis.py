"""Tests for the report analysis and the baseline runner (no Showdown needed)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import report_analysis as analysis
from experiments import run_baselines


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def evaluation(results: dict[str, dict[str, tuple[int, int]]]) -> dict:
    return {"results": {
        opponent: [{"mode": mode, "wins": wins, "battles": battles,
                    "win_rate": wins / battles} for mode, (wins, battles) in modes.items()]
        for opponent, modes in results.items()}}


def battle_record(index: int, opponent: str, mode: str, won: bool) -> dict:
    return {"team_pair_index": index, "opponent": opponent, "mode": mode,
            "winner": "agent" if won else "opponent", "decisions": 10, "turns": 9,
            "voluntary_switches": 1, "forced_switches": 1, "slot0_legal_decisions": 8,
            "slot0_selected_decisions": 2, "bad_matchup_opportunities": 4,
            "bad_matchup_switches": 1, "action_summary": {"tackle": 6, "swordsdance": 3,
                                                          "SWITCH pikachu": 1},
            "status_setup_move_counts": {"swordsdance": 3}}


def make_seed(root: Path, run: str, seed: int, architecture: str, win_every: int,
              opponent: str = "curriculum") -> Path:
    """A seed folder whose agent wins every `win_every`-th of 20 team pairings."""
    folder = root / run / f"seed_{seed}"
    write_json(folder / "run_config.json", {"state_features": 3267, "args": {
        "architecture": architecture, "reward": "win", "legacy_features": False,
        "opponent": opponent, "lr": 3e-4, "seed": seed, "output": str(folder)}})
    records, counts = [], {}
    for opp in ("typebot", "heuristic"):
        for mode in ("greedy", "sampled", "first_move"):
            wins = 0
            for index in range(20):
                won = index % win_every == 0 if mode != "first_move" else index % 4 == 0
                wins += won
                records.append(battle_record(index, opp, mode, won))
            counts.setdefault(opp, {})[mode] = (wins, 20)
    write_json(folder / "evaluation_final.json", evaluation(counts))
    (folder / "evaluation_final.battles.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    for step, wins in ((25000, 3), (50000, 6), (75000, 9), (100000, 12)):
        write_json(folder / f"evaluation_{step:09d}decisions.json", evaluation(
            {o: {"greedy": (wins, 20), "sampled": (wins - 1, 20)} for o in ("typebot", "heuristic")}))
    with (folder / "training_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["steps", "ppo_entropy", "ppo_explained_variance", "ppo_value_loss",
                         "ppo_approx_kl", "ppo_clip_fraction"])
        for step in (25000, 50000, 75000, 100000):
            writer.writerow([step, 1 - step / 200000, step / 400000, 0.2, 0.03, 0.1])
    episodes = [{"steps": s, "opponent_mode": "typebot", "won": s % 3 == 0} for s in range(0, 100000, 500)]
    (folder / "training_episodes.jsonl").write_text(
        "\n".join(json.dumps(e) for e in episodes) + "\n", encoding="utf-8")
    (folder / "checkpoint_manifest.jsonl").write_text(
        json.dumps({"decisions": 100000, "training_seconds": 3600}) + "\n", encoding="utf-8")
    return folder


class StatisticsTests(unittest.TestCase):
    def test_newcombe_interval_contains_the_difference_and_is_symmetric_at_half(self) -> None:
        low, high = analysis.newcombe_difference(60, 100, 40, 100)
        self.assertLess(low, 0.2)
        self.assertGreater(high, 0.2)
        low, high = analysis.newcombe_difference(50, 100, 50, 100)
        self.assertAlmostEqual(low, -high)

    def test_threshold_uses_a_three_checkpoint_mean(self) -> None:
        points = [(25000, 2, 10), (50000, 9, 10), (75000, 2, 10), (100000, 2, 10),
                  (125000, 6, 10), (150000, 7, 10)]
        # One lucky checkpoint (0.9) is not enough; 0.2, 0.6, 0.7 averages 0.5 at 150k.
        self.assertEqual(analysis.smoothed_threshold(points, 0.5), 150000)
        self.assertIsNone(analysis.smoothed_threshold(points, 0.9))

    def test_slope_is_in_points_per_100k_decisions(self) -> None:
        points = [(100000 * i, 50 + i, 100) for i in range(1, 6)]
        self.assertAlmostEqual(analysis.slope_per_100k(points), 0.01)
        self.assertTrue(math.isnan(analysis.slope_per_100k(points[:2])))

    def test_paired_bootstrap_is_reproducible_and_centred(self) -> None:
        differences = np.array([0.0, 1.0] * 250)
        first = analysis.paired_bootstrap(differences)
        self.assertEqual(first, analysis.paired_bootstrap(differences))
        self.assertLess(first[0], 0.5)
        self.assertGreater(first[1], 0.5)


class DiscoveryTests(unittest.TestCase):
    def test_newest_folder_per_condition_and_slot_is_not_slot_typebot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_seed(root, "slot_20261201_000000", 42, "slot", 2)
            make_seed(root, "slot_20261208_000000", 42, "slot", 2)
            make_seed(root, "slot_typebot_20261209_000000", 42, "slot", 2, "typebot")
            make_seed(root, "speedtest_20261208_000000", 42, "slot", 2)
            conditions = analysis.discover(root, [])
            self.assertEqual(set(conditions), {"slot", "slot_typebot"})
            self.assertEqual(conditions["slot"].seeds[42].folder.parent.name,
                             "slot_20261208_000000")

    def test_explicit_runs_merge_seeds_from_several_folders(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_seed(root, "a", 42, "shared", 2)
            make_seed(root, "b", 44, "shared", 2)
            conditions = analysis.discover(root, [f"shared={root / 'a'}", f"shared={root / 'b'}"])
            self.assertEqual(sorted(conditions["shared"].seeds), [42, 44])

    def test_bad_override_is_rejected(self) -> None:
        with self.assertRaises(SystemExit):
            analysis.discover(Path("."), ["nonsense=somewhere"])


class SummaryTests(unittest.TestCase):
    def test_summary_answers_rq1_with_paired_difference_and_lists_missing_baselines(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in (42, 43):
                make_seed(root / "runs", "shared_20261208_000000", seed, "shared", 4)
                make_seed(root / "runs", "slot_20261208_000000", seed, "slot", 2)
            conditions = analysis.discover(root / "runs", [])
            baselines = analysis.load_baselines(root / "missing")
            report = analysis.Report(root)
            analysis.configuration_table(report, conditions)
            analysis.final_table(report, conditions, baselines)
            analysis.comparison_table(report, conditions)
            analysis.generalisation_table(report, conditions)
            analysis.behaviour_table(report, conditions, baselines)
            analysis.learning_speed_table(report, conditions, 0.5)
            analysis.training_dynamics_table(report, conditions)
            analysis.matchup_table(report, conditions, baselines)
            text = report.write("# test\n").read_text(encoding="utf-8")

            # slot wins 10/20 and shared 5/20 on the same pairings: +25 points.
            self.assertIn("**+25.0**", text)
            self.assertIn("differ only in ['architecture']", text)
            self.assertIn("all 2 slot seeds above all 2 shared seeds", text)
            self.assertIn("random-agent baseline", text)
            self.assertIn("needs `separate` and `shared` runs", text)
            rows = list(csv.DictReader(
                (root / "comparisons.csv").read_text(encoding="utf-8").splitlines()))
            self.assertAlmostEqual(float(rows[0]["difference"]), 0.25)
            behaviour = list(csv.DictReader(
                (root / "behaviour.csv").read_text(encoding="utf-8").splitlines()))
            self.assertAlmostEqual(float(behaviour[0]["slot0"]), 0.25)

    def test_scripted_and_untrained_baselines_are_read(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            write_json(folder / "scripted_random.json",
                       evaluation({"typebot": {"random": (40, 500)}}))
            write_json(folder / "untrained_slot_seed42.json",
                       evaluation({"typebot": {"greedy": (20, 100)}}))
            baselines = analysis.load_baselines(folder)
            self.assertEqual(baselines.scripted["random"][("typebot", "random")], (40, 500))
            self.assertEqual(baselines.untrained["slot"][42][("typebot", "greedy")], (20, 100))

    def test_figures_are_written_when_matplotlib_is_available(self) -> None:
        plt = analysis.setup_matplotlib()
        if plt is None:
            self.skipTest("matplotlib not installed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_seed(root / "runs", "slot_20261208_000000", 42, "slot", 2)
            conditions = analysis.discover(root / "runs", [])
            baselines = analysis.load_baselines(None)
            paths = analysis.figure_learning_curves(plt, root, conditions, baselines)
            paths += analysis.figure_final(plt, root, conditions, baselines)
            paths += analysis.figure_dynamics(plt, root, conditions)
            paths += analysis.figure_training_opponents(plt, root, conditions)
            self.assertEqual(len(paths), 8)
            self.assertTrue(all(path.stat().st_size > 0 for path in paths))


class BaselineRunnerTests(unittest.TestCase):
    def args(self, output: Path) -> argparse.Namespace:
        return argparse.Namespace(
            output=output, agents=["random", "first_move"], opponents=["typebot", "heuristic"],
            architectures=["slot", "shared"], seeds=[42, 43], battles=500,
            untrained_battles=100, eval_seed=2027, max_concurrent_battles=10)

    def test_plans_scripted_agents_and_untrained_policies(self) -> None:
        jobs = run_baselines.plan_jobs(self.args(Path("out")))
        names = [job.name for job in jobs]
        self.assertEqual(names[:2], ["scripted_random", "scripted_first_move"])
        self.assertIn("untrained_shared_seed43", names)
        untrained = next(job for job in jobs if job.name == "untrained_slot_seed42")
        self.assertEqual((untrained.modes, untrained.battles), (("greedy", "sampled"), 100))

    def test_scripted_command_has_no_weights_and_uses_the_final_evaluation_seed(self) -> None:
        args = self.args(Path("out"))
        job = run_baselines.plan_jobs(args)[0]
        command = run_baselines.job_command(args, job, 8501)
        self.assertNotIn("--weights", command)
        self.assertEqual(command[command.index("--seed") + 1], "2027")
        self.assertEqual(command[command.index("--modes") + 1], "random")
        self.assertEqual(command[command.index("--showdown-port") + 1], "8501")

    def test_untrained_policy_matches_the_trainers_initial_network(self) -> None:
        import torch
        from features import seed_all
        from ppo import build_model

        with tempfile.TemporaryDirectory() as directory:
            path = run_baselines.save_untrained_policy("slot", 42, Path(directory) / "p.pt")
            saved = torch.load(path, weights_only=True)
            seed_all(42)
            expected = build_model("slot").state_dict()
            other = run_baselines.save_untrained_policy("slot", 43, Path(directory) / "q.pt")
            self.assertTrue(all(torch.equal(saved[k], expected[k]) for k in expected))
            self.assertFalse(all(torch.equal(saved[k], v)
                                 for k, v in torch.load(other, weights_only=True).items()))


if __name__ == "__main__":
    unittest.main()
