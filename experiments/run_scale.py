"""Run timed Phase 1 PPO training with periodic resumable checkpoints."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "pokemon_3v3_pool_ppo" / "prototype_3v3.py"
EVALUATOR = ROOT / "experiments" / "evaluate.py"
MAX_STEPS = 2**63 - 1
SELFPLAY_DISABLED_START = MAX_STEPS


def git_revision(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def checkpoint_targets(duration_seconds: int, interval_seconds: int) -> list[int]:
    targets = list(range(interval_seconds, duration_seconds, interval_seconds))
    if not targets or targets[-1] != duration_seconds:
        targets.append(duration_seconds)
    return targets


def latest_checkpoint(output: Path) -> tuple[int, float]:
    path = output / "training_checkpoint.pt"
    if not path.is_file():
        return 0, 0.0
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return (
        int(checkpoint["steps"]),
        float(checkpoint.get("training_elapsed_seconds", 0.0)),
    )


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def run_logged(command: list[str], log_path: Path) -> None:
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            text=True,
        )


def evaluation_command(
    args: argparse.Namespace,
    weights: Path,
    opponents: list[str],
    modes: list[str],
    battles: int,
    output_json: Path,
    baseline_cache: Path,
) -> list[str]:
    return [
        sys.executable,
        str(EVALUATOR),
        "--weights",
        str(weights),
        "--opponents",
        *opponents,
        "--modes",
        *modes,
        "--battles",
        str(battles),
        "--seed",
        str(args.eval_seed),
        "--max-concurrent-battles",
        str(args.max_concurrent_battles),
        "--baseline-cache",
        str(baseline_cache),
        "--output-json",
        str(output_json),
    ]


def run_seed(args: argparse.Namespace, seed: int, run_root: Path) -> bool:
    output = run_root / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    duration_seconds = args.duration_minutes * 60
    interval_seconds = args.checkpoint_minutes * 60
    targets = checkpoint_targets(duration_seconds, interval_seconds)
    record: dict[str, Any] = {
        "experiment": "phase1_timed_training",
        "seed": seed,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "project_commit": git_revision(ROOT),
        "showdown_commit": git_revision(ROOT.parent / "pokemon-showdown"),
        "config": {
            "training_minutes": args.duration_minutes,
            "checkpoint_interval_minutes": args.checkpoint_minutes,
            "checkpoint_targets_seconds": targets,
            "opponent": args.opponent,
            "selfplay_start": SELFPLAY_DISABLED_START,
            "rollout": args.rollout,
            "learning_rate": args.learning_rate,
            "intermediate_eval_battles": args.intermediate_eval_battles,
            "final_eval_battles": args.eval_battles,
            "evaluation_seed": args.eval_seed,
            "max_concurrent_battles": args.max_concurrent_battles,
            "full_eval": seed in args.full_eval_seeds,
        },
        "checkpoint_evaluations": [],
    }
    active_log = output / "training.log"
    baseline_cache = run_root / "first_move_baselines.json"
    resume_path = output / "training_checkpoint.pt"

    try:
        saved_steps, saved_elapsed = latest_checkpoint(output)
        if saved_steps and not args.resume:
            raise ValueError(
                f"Checkpoint already exists in {output}; pass --resume to continue "
                "or choose a new --output directory."
            )
        for target_seconds in targets:
            if saved_elapsed < target_seconds:
                training_command = [
                    sys.executable,
                    str(TRAINER),
                    "train",
                    "--steps",
                    str(MAX_STEPS),
                    "--rollout",
                    str(args.rollout),
                    "--eval-every",
                    str(MAX_STEPS),
                    "--skip-evaluation",
                    "--time-limit-seconds",
                    str(target_seconds),
                    "--checkpoint-interval-seconds",
                    str(interval_seconds),
                    "--output",
                    str(output),
                    "--opponent",
                    args.opponent,
                    "--selfplay-start",
                    str(SELFPLAY_DISABLED_START),
                    "--lr",
                    str(args.learning_rate),
                    "--seed",
                    str(seed),
                ]
                if saved_steps:
                    training_command.extend(["--resume", str(resume_path)])
                active_log = output / f"train_to_{target_seconds:07d}s.log"
                run_logged(training_command, active_log)
                saved_steps, saved_elapsed = latest_checkpoint(output)
                if saved_elapsed < target_seconds:
                    raise RuntimeError(
                        f"Trainer stopped at {saved_elapsed:.1f}s, before target "
                        f"{target_seconds}s."
                    )

            weights = output / f"policy_{saved_steps:08d}.pt"
            if not weights.is_file():
                raise FileNotFoundError(f"Training checkpoint is missing: {weights}")
            evaluation_path = output / f"evaluation_{target_seconds:07d}s.json"
            if not evaluation_path.is_file():
                active_log = output / f"evaluation_{target_seconds:07d}s.log"
                run_logged(
                    evaluation_command(
                        args,
                        weights,
                        ["typebot"],
                        ["sampled"],
                        args.intermediate_eval_battles,
                        evaluation_path,
                        baseline_cache,
                    ),
                    active_log,
                )
            evaluation_result = json.loads(evaluation_path.read_text(encoding="utf-8"))
            typebot_result = evaluation_result["results"]["typebot"][0]
            record["checkpoint_evaluations"].append(
                {
                    "training_seconds": saved_elapsed,
                    "decisions": saved_steps,
                    "checkpoint": str(weights),
                    "evaluation": str(evaluation_path),
                    "battles": typebot_result["battles"],
                    "wins": typebot_result["wins"],
                    "win_rate": typebot_result["win_rate"],
                    "wilson_95": typebot_result["wilson_95"],
                }
            )

        final_weights = output / "policy.pt"
        record["status"] = "completed"
        record["checkpoint"] = str(final_weights)
        record["decisions"] = saved_steps
        record["training_seconds"] = saved_elapsed
        if seed in args.full_eval_seeds:
            evaluation_path = output / "evaluation_final.json"
            active_log = output / "evaluation_final.log"
            run_logged(
                evaluation_command(
                    args,
                    final_weights,
                    args.eval_opponents,
                    ["greedy", "sampled", "first_move"],
                    args.eval_battles,
                    evaluation_path,
                    baseline_cache,
                ),
                active_log,
            )
            record["full_evaluation"] = str(evaluation_path)
            full_report = json.loads(evaluation_path.read_text(encoding="utf-8"))
            record["full_evaluation_results"] = full_report["results"]
    except (OSError, subprocess.CalledProcessError, ValueError, RuntimeError) as error:
        record["status"] = "failed"
        record["error"] = str(error)
        record["log"] = str(active_log)
    finally:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        append_jsonl(run_root / "experiment_log.jsonl", record)
    print(f"seed {seed}: {record['status']}")
    return record["status"] == "completed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-minutes", type=int, default=30)
    parser.add_argument("--checkpoint-minutes", type=int, default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--opponent",
        choices=("curriculum", "random", "maxpower", "typebot"),
        default="curriculum",
    )
    parser.add_argument("--rollout", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--intermediate-eval-battles", type=int, default=100)
    parser.add_argument("--eval-battles", type=int, default=500)
    parser.add_argument("--eval-seed", type=int, default=2027)
    parser.add_argument("--max-concurrent-battles", type=int, default=10)
    parser.add_argument(
        "--eval-opponents",
        nargs="+",
        choices=("random", "maxpower", "typebot", "heuristic"),
        default=["typebot", "heuristic"],
    )
    parser.add_argument(
        "--full-eval-seeds",
        nargs="*",
        type=int,
        default=[],
        help="Training seeds whose final checkpoints should get the full evaluation.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue accumulated training time from the saved checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs" / "experiments" / "phase1_timed_training",
    )
    args = parser.parse_args()
    if args.duration_minutes < 1 or args.checkpoint_minutes < 1:
        parser.error("duration and checkpoint interval must be positive minutes")
    if args.checkpoint_minutes > args.duration_minutes:
        parser.error("checkpoint interval cannot exceed training duration")
    if args.rollout < 1:
        parser.error("rollout must be positive")
    if args.intermediate_eval_battles < 1 or args.eval_battles < 1:
        parser.error("evaluation battle counts must be positive")
    if args.max_concurrent_battles < 1:
        parser.error("--max-concurrent-battles must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("training seeds must be unique")
    if not set(args.full_eval_seeds).issubset(args.seeds):
        parser.error("--full-eval-seeds must be selected from --seeds")

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    succeeded = 0
    for seed in args.seeds:
        succeeded += run_seed(args, seed, args.output)
    print(
        f"Completed {succeeded}/{len(args.seeds)} seeds; "
        f"log: {args.output / 'experiment_log.jsonl'}"
    )
    if succeeded != len(args.seeds):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
