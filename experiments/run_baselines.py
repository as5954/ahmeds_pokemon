"""Evaluate the reference agents that the report compares the trained policies against.

Two kinds of baseline, on the same 500 seeded team pairings as every final
evaluation (``--eval-seed 2027``), so all win rates are directly comparable:

* Scripted agents playing our side: always-first-move, random legal action
  (poke-env ``RandomPlayer``), highest base power, the type-aware bot and the
  held-out heuristic bot, each against typebot and heuristic opponents.
* Untrained policies: each architecture's network exactly as training starts it
  (``seed_all(seed)`` then ``build_model``), evaluated with the same settings as
  the checkpoint evaluations (100 battles, greedy and sampled). These are the
  0-decision points of the learning curves and the "before" agent for the video.

Results go to ``--output`` (default ``runs/experiments/baselines``); finished
jobs are skipped on a re-run, so the command can be repeated after a failure.
``experiments/report_analysis.py`` reads this folder.

    python experiments/run_baselines.py --launch-showdown --servers 2 --base-port 8500
"""
from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pokemon_3v3_pool_ppo"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PACKAGE))

import torch  # noqa: E402

from experiments.run_scale import EVALUATOR, git_revision, showdown_servers  # noqa: E402

SCRIPTED_AGENTS = ("first_move", "random", "maxpower", "typebot", "heuristic")
ARCHITECTURES = ("shared", "separate", "slot")
OPPONENTS = ("typebot", "heuristic")


@dataclass(frozen=True)
class Job:
    name: str
    modes: tuple[str, ...]
    battles: int
    weights: Path | None = None
    architecture: str | None = None
    seed: int | None = None


def save_untrained_policy(architecture: str, seed: int, path: Path) -> Path:
    """Save the network a training run with this seed starts from.

    The trainer calls seed_all(seed) and then build_model() before anything
    else draws random numbers, so this reproduces its initial weights.
    """
    from features import seed_all
    from ppo import build_model

    seed_all(seed)
    model = build_model(architecture)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


def plan_jobs(args: argparse.Namespace) -> list[Job]:
    jobs = [
        Job(f"scripted_{agent}", (agent,), args.battles) for agent in args.agents
    ]
    for architecture in args.architectures:
        for seed in args.seeds:
            name = f"untrained_{architecture}_seed{seed}"
            weights = args.output / "untrained" / f"{architecture}_seed{seed}.pt"
            jobs.append(Job(name, ("greedy", "sampled"), args.untrained_battles,
                            weights, architecture, seed))
    return jobs


def job_command(args: argparse.Namespace, job: Job, port: int) -> list[str]:
    command = [sys.executable, str(EVALUATOR)]
    if job.weights is not None:
        command += ["--weights", str(job.weights)]
    command += [
        "--opponents", *args.opponents,
        "--modes", *job.modes,
        "--battles", str(job.battles),
        "--seed", str(args.eval_seed),
        "--max-concurrent-battles", str(args.max_concurrent_battles),
        "--output-json", str(args.output / f"{job.name}.json"),
        "--output-battles-jsonl", str(args.output / f"{job.name}.battles.jsonl"),
        "--showdown-port", str(port),
    ]
    return command


def run_jobs(args: argparse.Namespace, jobs: list[Job], command=None) -> list[str]:
    """Run jobs on the given ports, one job per port at a time. Returns failures.

    command(args, job, port) builds each job's command line (default: job_command).
    """
    command = command or job_command
    pending: queue.Queue[Job] = queue.Queue()
    for job in jobs:
        pending.put(job)
    failures: list[str] = []
    lock = threading.Lock()
    logs = args.output / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def worker(port: int) -> None:
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            log_path = logs / f"{job.name}.log"
            print(f"{job.name}: started on port {port}", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                try:
                    result = subprocess.run(
                        command(args, job, port), stdout=log,
                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                        timeout=args.timeout_minutes * 60 or None, check=False,
                    )
                    ok = result.returncode == 0
                except subprocess.TimeoutExpired:
                    ok = False
            with lock:
                print(f"{job.name}: {'done' if ok else 'FAILED, see ' + str(log_path)}",
                      flush=True)
                if not ok:
                    failures.append(job.name)

    threads = [threading.Thread(target=worker, args=(port,)) for port in args.ports]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/experiments/baselines")
    parser.add_argument("--agents", nargs="+", choices=SCRIPTED_AGENTS,
                        default=list(SCRIPTED_AGENTS))
    parser.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=list(OPPONENTS))
    parser.add_argument("--architectures", nargs="*", choices=ARCHITECTURES,
                        default=list(ARCHITECTURES),
                        help="Untrained policies to evaluate; pass none to skip them.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--battles", type=int, default=500,
                        help="Battles per opponent for scripted agents (match final evaluations).")
    parser.add_argument("--untrained-battles", type=int, default=100,
                        help="Battles per opponent and mode for untrained policies "
                             "(match the checkpoint evaluations).")
    parser.add_argument("--eval-seed", type=int, default=2027)
    parser.add_argument("--max-concurrent-battles", type=int, default=10)
    parser.add_argument("--servers", type=int, default=1)
    parser.add_argument("--base-port", type=int, default=8500)
    parser.add_argument("--launch-showdown", action="store_true")
    parser.add_argument("--timeout-minutes", type=float, default=180.0)
    parser.add_argument("--force", action="store_true", help="Re-run finished jobs.")
    args = parser.parse_args()
    if min(args.battles, args.untrained_battles, args.servers) < 1:
        parser.error("--battles, --untrained-battles and --servers must be positive")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    args.ports = [args.base_port + i for i in range(args.servers)]

    jobs = plan_jobs(args)
    if not args.force:
        jobs = [job for job in jobs if not (args.output / f"{job.name}.json").exists()]
    if not jobs:
        print(f"All baseline evaluations already exist in {args.output}")
        return
    (args.output / "baselines_config.json").write_text(json.dumps({
        "started": datetime.now(timezone.utc).isoformat(),
        "project_commit": git_revision(ROOT),
        "eval_seed": args.eval_seed,
        "battles": args.battles,
        "untrained_battles": args.untrained_battles,
        "opponents": args.opponents,
        "agents": args.agents,
        "architectures": args.architectures,
        "seeds": args.seeds,
        "max_concurrent_battles": args.max_concurrent_battles,
    }, indent=2) + "\n", encoding="utf-8")

    # Built here, before any worker starts: seeding is global, so building
    # networks from several threads at once could mix up their weights.
    for job in jobs:
        if job.architecture is not None:
            save_untrained_policy(job.architecture, job.seed, job.weights)
    print(f"{len(jobs)} evaluation(s) to run on port(s) {args.ports}", flush=True)
    with showdown_servers(args.ports, args.launch_showdown, args.output):
        failures = run_jobs(args, jobs)
    if failures:
        raise SystemExit(f"{len(failures)} evaluation(s) failed: {', '.join(failures)}")
    print(f"Baselines written to {args.output}")


if __name__ == "__main__":
    main()
