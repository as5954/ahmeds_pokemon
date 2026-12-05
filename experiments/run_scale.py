"""Run timed Phase 1 PPO training with periodic resumable checkpoints.

Each Showdown server port is leased to one job (a seed's training, or one
checkpoint evaluation) at a time. With several servers (--servers N), seeds
train concurrently and checkpoint evaluations run on idle servers instead of
pausing training. With the default single server, jobs run one after another.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import torch

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "pokemon_3v3_pool_ppo" / "prototype_3v3.py"
EVALUATOR = ROOT / "experiments" / "evaluate.py"
SHOWDOWN_DIR = ROOT / "pokemon-showdown"
SERVER_START_TIMEOUT_SECONDS = 300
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


class PortPool:
    """Hands out Showdown ports so that each server runs one job at a time.

    One job per server keeps poke-env's per-process usernames from colliding
    and keeps a timed training run from sharing a simulator process.
    """

    def __init__(self, ports: list[int]) -> None:
        self._free: queue.Queue[int] = queue.Queue()
        for port in ports:
            self._free.put(port)

    @contextmanager
    def lease(self) -> Iterator[int]:
        port = self._free.get()
        try:
            yield port
        finally:
            self._free.put(port)


class SharedState:
    """Objects shared by the seed threads of one run_scale invocation."""

    def __init__(self, ports: list[int]) -> None:
        self.ports = PortPool(ports)
        self.evaluations = ThreadPoolExecutor(
            max_workers=len(ports), thread_name_prefix="evaluation"
        )
        # Final evaluations share the first-move baseline cache file; running
        # them one at a time lets later seeds reuse the cached baselines.
        self.final_evaluation_lock = threading.Lock()
        self.log_lock = threading.Lock()
        self._stopping = False
        self._children: set[subprocess.Popen[str]] = set()
        self._children_lock = threading.Lock()

    def run_logged(self, command: list[str], log_path: Path) -> None:
        with log_path.open("w", encoding="utf-8") as log:
            with self._children_lock:
                if self._stopping:
                    raise RuntimeError("Run interrupted before this step started.")
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    text=True,
                )
                self._children.add(process)
            try:
                return_code = process.wait()
            finally:
                with self._children_lock:
                    self._children.discard(process)
        if return_code:
            raise subprocess.CalledProcessError(return_code, command)

    def stop(self) -> None:
        """Stop running trainers/evaluators and start no new ones."""
        with self._children_lock:
            self._stopping = True
            children = list(self._children)
        for child in children:
            child.terminate()
        self.evaluations.shutdown(wait=False, cancel_futures=True)


def showdown_ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2):
            return True
    except urllib.error.HTTPError:
        return True  # The server answered, even if not with 200.
    except (OSError, ValueError):
        return False


def wait_for_showdown(port: int, process: subprocess.Popen[bytes], log: Path) -> None:
    deadline = time.monotonic() + SERVER_START_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if showdown_ready(port):
            return
        if process.poll() is not None:
            raise RuntimeError(f"Showdown on port {port} exited; see {log}")
        time.sleep(0.5)
    raise RuntimeError(f"Showdown on port {port} did not start; see {log}")


def stop_process_group(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        pass


@contextmanager
def showdown_servers(ports: list[int], launch: bool, log_dir: Path) -> Iterator[None]:
    """Check (or, with launch=True, start and later stop) Showdown servers."""
    if not launch:
        missing = [port for port in ports if not showdown_ready(port)]
        if missing:
            raise SystemExit(
                f"No Showdown server answering on port(s) {missing}. Start them "
                "(see experiments/README.md) or pass --launch-showdown."
            )
        yield
        return

    busy = [port for port in ports if showdown_ready(port)]
    if busy:
        raise SystemExit(
            f"Port(s) {busy} already have a server; stop it or drop --launch-showdown."
        )
    # Showdown builds into dist/ once; every instance then starts with --skip-build.
    build_log = log_dir / "showdown_build.log"
    with build_log.open("wb") as stream:
        if subprocess.run(["node", "build"], cwd=SHOWDOWN_DIR, stdout=stream,
                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode:
            raise SystemExit(f"Building Showdown failed; see {build_log}")
    instances_root = Path(tempfile.mkdtemp(prefix=".showdown-", dir=log_dir))
    with ExitStack() as stack:
        stack.callback(shutil.rmtree, instances_root, ignore_errors=True)
        processes: list[tuple[int, subprocess.Popen[bytes], Path]] = []
        for port in ports:
            instance = make_showdown_instance(instances_root / str(port))
            log = log_dir / f"showdown_{port}.log"
            stream = stack.enter_context(log.open("wb"))
            process = subprocess.Popen(
                ["node", "pokemon-showdown", "start", "--no-security",
                 "--skip-build", str(port)],
                cwd=instance,
                stdout=stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            stack.callback(stop_process_group, process)
            processes.append((port, process, log))
        for port, process, log in processes:
            wait_for_showdown(port, process, log)
        print(f"Showdown servers ready on ports {ports}", flush=True)
        yield


def _link_or_copy(source: str, destination: str) -> None:
    try:
        os.link(source, destination)
    except OSError:  # e.g. a different filesystem
        shutil.copy2(source, destination)


def make_showdown_instance(instance: Path) -> Path:
    """A private Showdown directory for one server.

    Servers started from one directory share config/, logs/ and databases/,
    and crash when they race to replace the same file (e.g. logs/lastbattle.txt),
    leaving battles hung. Each instance hard-links the built code (no extra
    disk space; Showdown replaces files by rename, so the originals are never
    modified), symlinks node_modules, and gets its own copies of the rest.
    """
    private = {"config", "logs", "databases"}
    skipped = {"node_modules", ".git", "test", *private}
    shutil.copytree(
        SHOWDOWN_DIR, instance, symlinks=True, copy_function=_link_or_copy,
        ignore=lambda directory, names: (
            [name for name in names if name in skipped]
            if Path(directory) == SHOWDOWN_DIR else []
        ),
    )
    (instance / "node_modules").symlink_to(SHOWDOWN_DIR / "node_modules")
    shutil.copytree(SHOWDOWN_DIR / "config", instance / "config")
    shutil.copytree(
        SHOWDOWN_DIR / "databases", instance / "databases",
        ignore=shutil.ignore_patterns("*.db*"),
    )
    # Showdown exits at startup without logs/repl, and its chat plugins log
    # (harmless) CRASH lines without config/chat-plugins; a fresh clone of this
    # repository has neither, because empty folders are not committed.
    (instance / "logs" / "repl").mkdir(parents=True)
    (instance / "config" / "chat-plugins").mkdir(exist_ok=True)
    return instance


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


def append_jsonl(path: Path, record: dict[str, Any], lock: threading.Lock) -> None:
    with lock, path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def evaluation_command(
    args: argparse.Namespace,
    weights: Path,
    opponents: list[str],
    modes: list[str],
    battles: int,
    output_json: Path,
    baseline_cache: Path,
    port: int,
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
        "--showdown-port",
        str(port),
    ]


def run_checkpoint_evaluation(
    args: argparse.Namespace,
    shared: SharedState,
    weights: Path,
    evaluation_path: Path,
    baseline_cache: Path,
    log_path: Path,
) -> None:
    with shared.ports.lease() as port:
        shared.run_logged(
            evaluation_command(
                args,
                weights,
                ["typebot"],
                ["sampled"],
                args.intermediate_eval_battles,
                evaluation_path,
                baseline_cache,
                port,
            ),
            log_path,
        )


def run_seed(
    args: argparse.Namespace, seed: int, run_root: Path, shared: SharedState
) -> bool:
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
            "architecture": args.architecture,
            "reward": args.reward,
            "legacy_features": args.legacy_features,
            "intermediate_eval_battles": args.intermediate_eval_battles,
            "final_eval_battles": args.eval_battles,
            "evaluation_seed": args.eval_seed,
            "max_concurrent_battles": args.max_concurrent_battles,
            "showdown_servers": len(args.showdown_ports),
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
        # (target, weights, evaluation path, evaluation log, pending evaluation)
        checkpoints: list[tuple[int, Path, Path, Path, Future[None] | None]] = []
        with shared.ports.lease() as port:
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
                        "--architecture",
                        args.architecture,
                        "--reward",
                        args.reward,
                        *(["--legacy-features"] if args.legacy_features else []),
                        "--showdown-port",
                        str(port),
                    ]
                    if saved_steps:
                        training_command.extend(["--resume", str(resume_path)])
                    active_log = output / f"train_to_{target_seconds:07d}s.log"
                    shared.run_logged(training_command, active_log)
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
                evaluation_log = output / f"evaluation_{target_seconds:07d}s.log"
                pending = None
                if not evaluation_path.is_file():
                    # Evaluates on another idle server (or after training, when
                    # this is the only one) while training continues here.
                    pending = shared.evaluations.submit(
                        run_checkpoint_evaluation,
                        args,
                        shared,
                        weights,
                        evaluation_path,
                        baseline_cache,
                        evaluation_log,
                    )
                checkpoints.append(
                    (saved_elapsed, weights, evaluation_path, evaluation_log, pending)
                )

        for checkpoint_seconds, weights, evaluation_path, evaluation_log, pending in checkpoints:
            if pending is not None:
                active_log = evaluation_log
                pending.result()
            evaluation_result = json.loads(evaluation_path.read_text(encoding="utf-8"))
            typebot_result = evaluation_result["results"]["typebot"][0]
            record["checkpoint_evaluations"].append(
                {
                    "training_seconds": checkpoint_seconds,
                    "decisions": int(weights.stem.split("_")[-1]),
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
            with shared.final_evaluation_lock, shared.ports.lease() as port:
                shared.run_logged(
                    evaluation_command(
                        args,
                        final_weights,
                        args.eval_opponents,
                        ["greedy", "sampled", "first_move"],
                        args.eval_battles,
                        evaluation_path,
                        baseline_cache,
                        port,
                    ),
                    active_log,
                )
            record["full_evaluation"] = str(evaluation_path)
            full_report = json.loads(evaluation_path.read_text(encoding="utf-8"))
            record["full_evaluation_results"] = full_report["results"]
    except (
        OSError,
        subprocess.CalledProcessError,
        ValueError,
        RuntimeError,
        CancelledError,
    ) as error:
        record["status"] = "failed"
        record["error"] = str(error)
        record["log"] = str(active_log)
    finally:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        append_jsonl(run_root / "experiment_log.jsonl", record, shared.log_lock)
    print(f"seed {seed}: {record['status']}", flush=True)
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
    parser.add_argument(
        "--architecture",
        choices=("slot", "separate", "shared"),
        default="slot",
        help="'shared' reproduces the original network (needed to resume older runs).",
    )
    parser.add_argument(
        "--reward",
        choices=("win", "legacy"),
        default="win",
        help="'legacy' reproduces the original hp1/faint1/win5 reward.",
    )
    parser.add_argument(
        "--legacy-features",
        action="store_true",
        help="Train without the damage-estimate features (original observation).",
    )
    parser.add_argument("--intermediate-eval-battles", type=int, default=100)
    parser.add_argument("--eval-battles", type=int, default=500)
    parser.add_argument("--eval-seed", type=int, default=2027)
    parser.add_argument("--max-concurrent-battles", type=int, default=10)
    parser.add_argument(
        "--servers",
        type=int,
        default=1,
        help=(
            "Number of local Showdown servers, on consecutive ports from "
            "--base-port. Each runs one job at a time, so up to this many seeds "
            "train at once and checkpoint evaluations use idle servers."
        ),
    )
    parser.add_argument("--base-port", type=int, default=8000)
    parser.add_argument(
        "--launch-showdown",
        action="store_true",
        help="Start the Showdown servers (needs node on PATH) and stop them on exit.",
    )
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
    if args.servers < 1:
        parser.error("--servers must be positive")
    if not 1 <= args.base_port <= 65535 - args.servers + 1:
        parser.error("--base-port leaves no room for the requested servers")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("training seeds must be unique")
    if not set(args.full_eval_seeds).issubset(args.seeds):
        parser.error("--full-eval-seeds must be selected from --seeds")

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    args.showdown_ports = list(range(args.base_port, args.base_port + args.servers))
    cpus = os.cpu_count() or 1
    if args.servers * 3 > cpus:
        print(
            f"Warning: {args.servers} servers on {cpus} CPUs. Each busy server uses "
            "about 3 cores (Showdown, its simulator, and the Python process); "
            "CPU contention lowers decisions per training minute.",
            flush=True,
        )
    # Turn SIGTERM (e.g. a cluster job ending) into a normal exit so launched
    # Showdown servers are stopped.
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, lambda num, _frame: sys.exit(128 + num))
        
    shared = SharedState(args.showdown_ports)
    with showdown_servers(args.showdown_ports, args.launch_showdown, args.output):
        seed_pool = ThreadPoolExecutor(
            max_workers=len(args.seeds), thread_name_prefix="seed"
        )
        try:
            futures = [
                seed_pool.submit(run_seed, args, seed, args.output, shared)
                for seed in args.seeds
            ]
            outcomes = [future.result() for future in futures]
        except BaseException:
            shared.stop()
            raise
        finally:
            seed_pool.shutdown(wait=True)
            shared.evaluations.shutdown(wait=True)
    succeeded = sum(outcomes)
    print(
        f"Completed {succeeded}/{len(args.seeds)} seeds; "
        f"log: {args.output / 'experiment_log.jsonl'}"
    )
    if succeeded != len(args.seeds):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
