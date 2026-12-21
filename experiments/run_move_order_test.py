"""Move-order test: does each trained policy depend on the order of its moves?

Each of our Pokemon always has the same four moves, but a flat output head ties
"action 6" to whatever move happens to be first. The action scorer rates every
move from that move's own features, so it should not care which slot a move is
in. This script tests that claim directly, without any training.

For every finished seed of every condition it repeats the final greedy
evaluation (the same 500 team pairings, ``--seed 2027``, against typebot and
heuristic), except that each of the agent's Pokemon gets its moves in a new
order: a random derangement, so no move stays in its slot. The opponent's team
is unchanged. ``report/make_report_assets.py`` then compares every pairing with
the same pairing in ``evaluation_final.json``.

    python experiments/run_move_order_test.py --launch-showdown --servers 4 --base-port 8900

Results: ``runs/experiments/move_order/<condition>_seed<N>.json`` (+ .battles.jsonl).
Finished jobs are skipped on a re-run, so the command can be repeated after a failure.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_baselines import Job, run_jobs  # noqa: E402
from experiments.run_scale import EVALUATOR, git_revision, showdown_servers  # noqa: E402

# The report's four conditions (keep in step with RUNS in report/make_report_assets.py).
DEFAULT_RUNS = {
    "shared": "runs/experiments/shared_20261208_155856",
    "separate": "runs/experiments/separate_20261218_144646",
    "slot": "runs/experiments/slot_20261208_165622",
    "slot_typebot": "runs/experiments/slot_typebot_20261218_144651",
}
OPPONENTS = ("typebot", "heuristic")


def plan_jobs(runs: dict[str, Path], battles: int) -> list[Job]:
    """One job per seed that has a final policy and a final evaluation to compare with."""
    jobs = []
    for condition, run in runs.items():
        for seed_dir in sorted(run.glob("seed_*")):
            policy = seed_dir / "policy.pt"
            if policy.is_file() and (seed_dir / "evaluation_final.json").is_file():
                seed = int(seed_dir.name.split("_", 1)[1])
                jobs.append(Job(f"{condition}_seed{seed}", ("greedy",), battles,
                                policy, condition, seed))
    return jobs


def shuffled_command(args: argparse.Namespace, job: Job, port: int) -> list[str]:
    return [
        sys.executable, str(EVALUATOR),
        "--weights", str(job.weights),
        "--opponents", *args.opponents,
        "--modes", *job.modes,
        "--battles", str(job.battles),
        "--seed", str(args.eval_seed),
        "--shuffle-moves-seed", str(args.shuffle_seed),
        "--max-concurrent-battles", str(args.max_concurrent_battles),
        # Its own cache file: never touches the run folder's baseline cache.
        "--baseline-cache", str(args.output / "agent_mode_baselines.json"),
        "--output-json", str(args.output / f"{job.name}.json"),
        "--output-battles-jsonl", str(args.output / f"{job.name}.battles.jsonl"),
        "--showdown-port", str(port),
    ]


def parse_runs(values: list[str] | None) -> dict[str, Path]:
    if not values:
        return {name: (ROOT / path).resolve() for name, path in DEFAULT_RUNS.items()}
    runs = {}
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--run expects CONDITION=PATH, got {value!r}")
        runs[name] = Path(path).resolve()
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", metavar="CONDITION=PATH",
                        help="Run folder to test (repeatable). Default: the report's four conditions.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/experiments/move_order")
    parser.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=list(OPPONENTS))
    parser.add_argument("--battles", type=int, default=500,
                        help="Must match the final evaluation (500) for a paired comparison.")
    parser.add_argument("--eval-seed", type=int, default=2027,
                        help="Must match the final evaluation's --eval-seed (2027).")
    parser.add_argument("--shuffle-seed", type=int, default=7)
    parser.add_argument("--max-concurrent-battles", type=int, default=10)
    parser.add_argument("--servers", type=int, default=1)
    parser.add_argument("--base-port", type=int, default=8900)
    parser.add_argument("--launch-showdown", action="store_true")
    parser.add_argument("--timeout-minutes", type=float, default=120.0)
    parser.add_argument("--force", action="store_true", help="Re-run finished jobs.")
    parser.add_argument("--dry-run", action="store_true", help="List the jobs and stop.")
    args = parser.parse_args()
    if min(args.battles, args.servers, args.max_concurrent_battles) < 1:
        parser.error("--battles, --servers and --max-concurrent-battles must be positive")
    runs = parse_runs(args.run)
    missing = [str(path) for path in runs.values() if not path.is_dir()]
    if missing:
        raise SystemExit(f"Run folder(s) not found: {', '.join(missing)}")
    args.output = args.output.resolve()
    args.ports = [args.base_port + i for i in range(args.servers)]

    jobs = plan_jobs(runs, args.battles)
    if not args.force:
        jobs = [job for job in jobs if not (args.output / f"{job.name}.json").exists()]
    if args.dry_run:
        for job in jobs:
            print(f"{job.name}: {job.weights}")
        print(f"{len(jobs)} job(s)")
        return
    if not jobs:
        print(f"All move-order evaluations already exist in {args.output}")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "move_order_config.json").write_text(json.dumps({
        "started": datetime.now(timezone.utc).isoformat(),
        "project_commit": git_revision(ROOT),
        "runs": {name: str(path) for name, path in runs.items()},
        "eval_seed": args.eval_seed,
        "shuffle_seed": args.shuffle_seed,
        "battles": args.battles,
        "opponents": args.opponents,
        "max_concurrent_battles": args.max_concurrent_battles,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"{len(jobs)} evaluation(s) to run on port(s) {args.ports}", flush=True)
    with showdown_servers(args.ports, args.launch_showdown, args.output):
        failures = run_jobs(args, jobs, shuffled_command)
    if failures:
        raise SystemExit(f"{len(failures)} evaluation(s) failed: {', '.join(failures)}")
    print(f"Move-order results written to {args.output}")


if __name__ == "__main__":
    main()
