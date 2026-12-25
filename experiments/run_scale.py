"""Run budgeted Phase 1 PPO training with periodic resumable checkpoints.

Each Showdown server port is leased to one job (a seed's training, or one
checkpoint evaluation) at a time. With several servers (--servers N), seeds
train concurrently and checkpoint evaluations run on idle servers instead of
pausing training. With the default single server, jobs run one after another.
Training budgets can be specified in elapsed minutes or cumulative decisions.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import queue
import re
import shutil
import signal
import smtplib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timezone
from email.message import EmailMessage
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
PPO_DEFAULTS = {
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "epochs": 4,
    "minibatch": 64,
    "entropy": 0.01,
    "max_grad_norm": 0.5,
}
CHECKPOINT_EVAL_MODES = ("greedy", "sampled")
CHECKPOINT_EVAL_OPPONENTS = ("typebot", "heuristic")
# poke-env waits without a timeout for battle messages, so a lost message
# leaves a trainer or evaluator idle forever. These limits detect that.
WATCH_INTERVAL_SECONDS = 30
DEFAULT_STALL_MINUTES = 10
DEFAULT_STALL_RESTARTS = 3
DEFAULT_EVAL_TIMEOUT_MINUTES = 180
<<<<<<< HEAD
=======
# A 100-battle checkpoint evaluation normally takes 2-5 minutes.
DEFAULT_CHECKPOINT_EVAL_TIMEOUT_MINUTES = 30
>>>>>>> Full_logs-with-new-arch


class ProcessStalled(RuntimeError):
    """A trainer or evaluator made no progress in time and was stopped."""


def stop_child(process: subprocess.Popen[str]) -> None:
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def watch_problem(
    started: float,
    progress_file: Path | None,
    stall_seconds: float,
    timeout_seconds: float,
) -> str | None:
    """Why a running process should be stopped, or None if it is healthy."""
    now = time.time()
    if timeout_seconds and now - started > timeout_seconds:
        return f"still running after {(now - started) / 60:.0f} min"
    if progress_file is not None and stall_seconds:
        last = started  # An older file is from before this process started.
        try:
            last = max(last, progress_file.stat().st_mtime)
        except OSError:
            pass
        if now - last > stall_seconds:
            return f"no training battle finished for {(now - last) / 60:.0f} min"
    return None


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
        self.servers: ShowdownFleet | None = None  # set once the servers are up
        self.evaluations = ThreadPoolExecutor(
            max_workers=len(ports), thread_name_prefix="evaluation"
        )
        # Evaluations that use static agent baselines share a cache file.
        self.baseline_cache_lock = threading.Lock()
        self.log_lock = threading.Lock()
        self._stopping = False
        self._children: set[subprocess.Popen[str]] = set()
        self._children_lock = threading.Lock()

<<<<<<< HEAD
=======
    def restart_server(self, command: list[str], reason: str) -> None:
        """Before a retry: replace the Showdown server the command was using."""
        port = command_port(command)
        if self.servers is None or port is None:
            return
        try:
            self.servers.restart(port, reason)
        except Exception as error:  # a failed restart must not hide the original problem
            print(f"Could not restart the Showdown server on port {port}: {error}", flush=True)

>>>>>>> Full_logs-with-new-arch
    def run_logged(
        self,
        command: list[str],
        log_path: Path,
        *,
        progress_file: Path | None = None,
        stall_seconds: float = 0.0,
        timeout_seconds: float = 0.0,
    ) -> None:
        """Run command with output to log_path.

        Raises ProcessStalled after stopping the process if progress_file goes
        unchanged for stall_seconds, or the process outlives timeout_seconds.
        """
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
            started = time.time()
            try:
                while True:
                    try:
                        return_code = process.wait(timeout=WATCH_INTERVAL_SECONDS)
                        break
                    except subprocess.TimeoutExpired:
                        problem = watch_problem(
                            started, progress_file, stall_seconds, timeout_seconds
                        )
                        if problem:
                            stop_child(process)
                            raise ProcessStalled(problem) from None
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
def showdown_start_lock() -> Iterator[None]:
    """Let only one run at a time build Showdown and start its servers.

    Every run builds into the same SHOWDOWN_DIR/dist. Runs launched together
    (e.g. launch_report_runs.sh extra_seeds) used to build at the same moment,
    overwrite each other's files and fail with "Building Showdown failed".
    Waiting runs print a note and continue once the lock is free.
    """
    path = SHOWDOWN_DIR / ".run_scale_start.lock"
    try:
        handle = path.open("a")
    except OSError:
        yield  # cannot create the lock file: behave as before
        return
    with handle:
        locked = False
        try:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("Another run is building/starting Showdown; waiting for it...", flush=True)
                fcntl.flock(handle, fcntl.LOCK_EX)
            locked = True
        except OSError:
            pass  # filesystem without locking support: behave as before
        try:
            yield
        finally:
            if locked:
                fcntl.flock(handle, fcntl.LOCK_UN)


def build_showdown(build_log: Path, attempts: int = 2) -> None:
    for attempt in range(1, attempts + 1):
        with build_log.open("wb" if attempt == 1 else "ab") as stream:
            if attempt > 1:
                stream.write(f"\n--- retry {attempt} of {attempts} ---\n".encode())
                stream.flush()
            ok = subprocess.run(["node", "build"], cwd=SHOWDOWN_DIR, stdout=stream,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode == 0
        if ok:
            return
    raise SystemExit(f"Building Showdown failed; see {build_log}")


class ShowdownFleet:
    """The Showdown servers of one run, with a way to replace a single one.

    A server can stop answering while its process stays alive; poke-env then
    waits forever, so a retry on the same server freezes again. restart(port)
    stops that server and starts a fresh one on the same port. Callers hold the
    port's lease, so no other job is using it.
    """

    def __init__(self, log_dir: Path, instances_root: Path | None) -> None:
        self.log_dir = log_dir
        self.instances_root = instances_root  # None: servers we did not start
        self.processes: dict[int, subprocess.Popen[bytes]] = {}
        self.streams: dict[int, Any] = {}
        self.restarts: dict[int, int] = {}
        self._lock = threading.Lock()

    def start(self, port: int, instance_name: str, log: Path) -> subprocess.Popen[bytes]:
        assert self.instances_root is not None
        instance = make_showdown_instance(self.instances_root / instance_name)
        stream = log.open("wb")
        process = subprocess.Popen(
            ["node", "pokemon-showdown", "start", "--no-security",
             "--skip-build", str(port)],
            cwd=instance,
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        with self._lock:
            self.processes[port] = process
            self.streams[port] = stream
        return process

    def restart(self, port: int, reason: str = "") -> bool:
        """Replace the server on port. Returns False if this run did not start it."""
        if self.instances_root is None or port not in self.processes:
            return False
        with self._lock:
            old, stream = self.processes[port], self.streams[port]
            count = self.restarts[port] = self.restarts.get(port, 0) + 1
        stop_process_group(old)
        stream.close()
        log = self.log_dir / f"showdown_{port}.restart{count}.log"
        print(f"Restarting the Showdown server on port {port}"
              f"{f' ({reason})' if reason else ''}; log: {log.name}", flush=True)
        process = self.start(port, f"{port}_restart{count}", log)
        wait_for_showdown(port, process, log)
        return True

    def stop_all(self) -> None:
        with self._lock:
            items = list(self.processes.items())
        for port, process in items:
            stop_process_group(process)
            self.streams[port].close()


def command_port(command: list[str]) -> int | None:
    """The --showdown-port value in a trainer or evaluator command, if any."""
    try:
        return int(command[command.index("--showdown-port") + 1])
    except (ValueError, IndexError):
        return None


@contextmanager
def showdown_servers(ports: list[int], launch: bool, log_dir: Path) -> Iterator[ShowdownFleet]:
    """Check (or, with launch=True, start and later stop) Showdown servers."""
    if not launch:
        missing = [port for port in ports if not showdown_ready(port)]
        if missing:
            raise SystemExit(
                f"No Showdown server answering on port(s) {missing}. Start them "
                "(see experiments/README.md) or pass --launch-showdown."
            )
        yield ShowdownFleet(log_dir, None)
        return

    busy = [port for port in ports if showdown_ready(port)]
    if busy:
        raise SystemExit(
            f"Port(s) {busy} already have a server; stop it or drop --launch-showdown."
        )
    # Showdown builds into dist/ once; every instance then starts with --skip-build.
    # The lock is held until this run's servers are up, so no other run rebuilds
    # dist/ while they are loading it.
    build_log = log_dir / "showdown_build.log"
    with ExitStack() as stack:
        with showdown_start_lock():
            build_showdown(build_log)
            instances_root = Path(tempfile.mkdtemp(prefix=".showdown-", dir=log_dir))
            stack.callback(shutil.rmtree, instances_root, ignore_errors=True)
            fleet = ShowdownFleet(log_dir, instances_root)
            stack.callback(fleet.stop_all)
            started = [
                (port, fleet.start(port, str(port), log_dir / f"showdown_{port}.log"),
                 log_dir / f"showdown_{port}.log")
                for port in ports
            ]
            for port, process, log in started:
                wait_for_showdown(port, process, log)
        print(f"Showdown servers ready on ports {ports}", flush=True)
        yield fleet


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


def training_budget(args: argparse.Namespace) -> tuple[str, int, int, list[int]]:
    total_decisions = getattr(args, "total_decisions", None)
    if total_decisions is not None:
        interval = args.checkpoint_decisions
        return (
            "decisions",
            int(total_decisions),
            int(interval),
            checkpoint_targets(int(total_decisions), int(interval)),
        )
    duration = int(args.duration_minutes) * 60
    interval = int(args.checkpoint_minutes) * 60
    return "seconds", duration, interval, checkpoint_targets(duration, interval)


def target_field(target_unit: str) -> str:
    if target_unit not in {"seconds", "decisions"}:
        raise ValueError(f"Unknown training target unit: {target_unit}")
    return f"target_{target_unit}"


def evaluation_path_for(output: Path, target: int, target_unit: str) -> Path:
    if target_unit == "seconds":
        return output / f"evaluation_{target:07d}s.json"
    if target_unit == "decisions":
        return output / f"evaluation_{target:09d}decisions.json"
    raise ValueError(f"Unknown training target unit: {target_unit}")


def latest_checkpoint(output: Path) -> tuple[int, float, bool]:
    path = output / "training_checkpoint.pt"
    if not path.is_file():
        return 0, 0.0, True
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return (
        int(checkpoint["steps"]),
        float(checkpoint.get("training_elapsed_seconds", 0.0)),
        bool(checkpoint.get("decision_count_exact", False)),
    )


def numbered_policy_steps(path: str | Path) -> int:
    name = Path(path).name
    prefix, suffix = "policy_", ".pt"
    if not name.startswith(prefix) or not name.endswith(suffix):
        raise ValueError(f"Expected a numbered policy checkpoint, got {path!s}.")
    step_text = name[len(prefix) : -len(suffix)]
    if not step_text.isdigit():
        raise ValueError(f"Invalid policy checkpoint filename: {name}.")
    return int(step_text)


def checkpoint_from_evaluation(
    evaluation_path: Path, target: int, target_unit: str = "seconds"
) -> dict[str, Any]:
    result = json.loads(evaluation_path.read_text(encoding="utf-8"))
    weights = result.get("weights")
    if not isinstance(weights, str):
        raise ValueError(f"Evaluation is missing its checkpoint path: {evaluation_path}")
    decisions = numbered_policy_steps(weights)
    if target_unit == "decisions" and decisions != target:
        raise ValueError(
            f"Decision-target evaluation {evaluation_path} tested {decisions} "
            f"decisions, not target {target}."
        )
    return {
        target_field(target_unit): target,
        "target_unit": target_unit,
        "training_seconds": None,
        "decisions": decisions,
        "checkpoint": Path(weights).name,
        "evaluation_weights": weights,
        "time_source": "unrecorded",
    }


def load_checkpoint_manifest(
    output: Path, target_unit: str = "seconds"
) -> dict[int, dict[str, Any]]:
    manifest_path = output / "checkpoint_manifest.jsonl"
    if not manifest_path.is_file():
        return {}
    entries: dict[int, dict[str, Any]] = {}
    with manifest_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            entry = json.loads(line)
            entry_unit = entry.get("target_unit", "seconds")
            if entry_unit != target_unit:
                raise ValueError(
                    f"Checkpoint manifest uses {entry_unit}, not {target_unit}: "
                    f"{manifest_path}:{line_number}."
                )
            target = int(entry[target_field(target_unit)])
            numbered_policy_steps(entry["checkpoint"])
            if target in entries and entries[target] != entry:
                raise ValueError(
                    f"Conflicting checkpoint manifest entries for {target}s "
                    f"in {manifest_path}:{line_number}."
                )
            entries[target] = entry
    return entries


def resolve_manifest_checkpoint(output: Path, entry: dict[str, Any]) -> Path | None:
    local_path = output / Path(entry["checkpoint"]).name
    if local_path.is_file():
        return local_path
    recorded_path = Path(entry["checkpoint"])
    return recorded_path if recorded_path.is_file() else None


RESULTS_FIELDS = [
    "seed", "stage", "decisions", "training_seconds", "opponent", "mode",
    "battles", "wins", "ties", "win_rate", "wilson_low", "wilson_high", "evaluation",
]
_results_lock = threading.Lock()
EVALUATION_FILE = re.compile(r"^evaluation_(\d+)(decisions|s)\.json$")


def evaluation_rows(seed_output: Path) -> list[dict[str, Any]]:
    """One row per evaluated (checkpoint, opponent, mode), from the evaluation JSONs.

    The JSON files are the source of truth, so the CSV can always be rebuilt
    from them: resumes, retries and re-runs never duplicate or lose a row.
    """
    seed_text = seed_output.name.removeprefix("seed_")
    seed = int(seed_text) if seed_text.isdigit() else seed_text
    seconds: dict[int, float] = {}
    manifest = seed_output / "checkpoint_manifest.jsonl"
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                seconds[int(entry["decisions"])] = float(entry["training_seconds"])
            except (ValueError, KeyError, TypeError):
                continue
    sources: list[tuple[str, Path]] = sorted(
        (("checkpoint", path) for path in seed_output.glob("evaluation_*.json")
         if EVALUATION_FILE.match(path.name)),
        key=lambda item: item[1].name,
    )
    final = seed_output / "evaluation_final.json"
    if final.is_file():
        sources.append(("final", final))

    rows: list[dict[str, Any]] = []
    for stage, path in sources:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # being written right now; the next rebuild picks it up
        try:
            decisions: int | None = numbered_policy_steps(data.get("weights") or "")
        except ValueError:
            decisions = max(seconds) if stage == "final" and seconds else None
        for opponent, results in (data.get("results") or {}).items():
            for result in results if isinstance(results, list) else []:
                wilson = result.get("wilson_95") or [None, None]
                rows.append({
                    "seed": seed,
                    "stage": stage,
                    "decisions": decisions if decisions is not None else "",
                    "training_seconds": (round(seconds[decisions], 1)
                                         if decisions in seconds else ""),
                    "opponent": opponent,
                    "mode": result.get("mode", ""),
                    "battles": result.get("battles", ""),
                    "wins": result.get("wins", ""),
                    "ties": result.get("ties", ""),
                    "win_rate": result.get("win_rate", ""),
                    "wilson_low": wilson[0],
                    "wilson_high": wilson[1],
                    "evaluation": path.name,
                })
    return rows


def write_csv_atomically(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULTS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def update_results_csv(seed_output: Path) -> None:
    """Rewrite seed_N/results.csv and the run's combined results.csv.

    Never raises: a problem writing the summary must not fail a training run.
    """
    try:
        with _results_lock:
            write_csv_atomically(seed_output / "results.csv", evaluation_rows(seed_output))
            run_root = seed_output.parent
            rows = [row for folder in sorted(run_root.glob("seed_*")) if folder.is_dir()
                    for row in evaluation_rows(folder)]
            write_csv_atomically(run_root / "results.csv", rows)
    except OSError as error:
        print(f"warning: could not update results.csv in {seed_output}: {error}",
              flush=True)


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


def run_training(
    args: argparse.Namespace,
    shared: SharedState,
    seed: int,
    command: list[str],
    log_path: Path,
    output: Path,
    resume_path: Path,
    record: dict[str, Any],
) -> None:
    """Run one trainer segment; if it stalls, restart from the last checkpoint."""
    stall_minutes = getattr(args, "stall_minutes", DEFAULT_STALL_MINUTES)
    restarts = getattr(args, "stall_restarts", DEFAULT_STALL_RESTARTS)
    watch: dict[str, Any] = {}
    if stall_minutes > 0:
        watch = {
            "progress_file": output / "training_episodes.jsonl",
            "stall_seconds": stall_minutes * 60,
        }
    for attempt in range(1, restarts + 2):
        try:
            shared.run_logged(command, log_path, **watch)
            return
        except ProcessStalled as error:
            if attempt > restarts:
                raise ProcessStalled(
                    f"{error}; gave up after {restarts} restarts"
                ) from error
            stalled_log = log_path.with_name(f"{log_path.stem}.stalled{attempt}.log")
            log_path.replace(stalled_log)
            saved_steps = latest_checkpoint(output)[0]
            if saved_steps and "--resume" not in command:
                command = [*command, "--resume", str(resume_path)]
            record.setdefault("trainer_restarts", []).append({
                "at": datetime.now(timezone.utc).isoformat(),
                "reason": str(error),
                "resumed_from_decisions": saved_steps,
                "stalled_log": str(stalled_log),
            })
            print(
                f"seed {seed}: trainer stopped ({error}); restarting from "
                f"{saved_steps:,} decisions [restart {attempt} of {restarts}]",
                flush=True,
            )
<<<<<<< HEAD
=======
            shared.restart_server(command, f"seed {seed} trainer stalled")
>>>>>>> Full_logs-with-new-arch


def run_evaluation(
    args: argparse.Namespace,
    shared: SharedState,
    command: list[str],
    log_path: Path,
<<<<<<< HEAD
) -> None:
    """Run an evaluator; if it exceeds the time limit, retry it once."""
    minutes = getattr(args, "eval_timeout_minutes", DEFAULT_EVAL_TIMEOUT_MINUTES)
=======
    minutes: float | None = None,
) -> None:
    """Run an evaluator; if it exceeds the time limit, retry it once."""
    if minutes is None:
        minutes = getattr(args, "eval_timeout_minutes", DEFAULT_EVAL_TIMEOUT_MINUTES)
>>>>>>> Full_logs-with-new-arch
    watch = {"timeout_seconds": minutes * 60} if minutes > 0 else {}
    try:
        shared.run_logged(command, log_path, **watch)
    except ProcessStalled as error:
        log_path.replace(log_path.with_name(f"{log_path.stem}.timedout.log"))
        print(f"{log_path.parent.name} {log_path.name}: {error}; retrying once",
              flush=True)
<<<<<<< HEAD
=======
        shared.restart_server(command, f"{log_path.name} timed out")
>>>>>>> Full_logs-with-new-arch
        shared.run_logged(command, log_path, **watch)


def run_checkpoint_evaluation(
    args: argparse.Namespace,
    shared: SharedState,
    weights: Path,
    evaluation_path: Path,
    baseline_cache: Path,
    log_path: Path,
) -> None:
    modes = getattr(args, "checkpoint_eval_modes", ["sampled"])
    opponents = getattr(args, "checkpoint_eval_opponents", ["typebot"])
    static_modes = {"first_move", "typebot", "heuristic", "random", "maxpower"}
    cache_lock = (
        shared.baseline_cache_lock
        if any(mode in static_modes for mode in modes)
        else nullcontext()
    )
    with cache_lock:
        with shared.ports.lease() as port:
            run_evaluation(
                args,
                shared,
                evaluation_command(
                    args,
                    weights,
                    opponents,
                    modes,
                    args.intermediate_eval_battles,
                    evaluation_path,
                    baseline_cache,
                    port,
                ),
                log_path,
                getattr(
                    args,
                    "checkpoint_eval_timeout_minutes",
                    DEFAULT_CHECKPOINT_EVAL_TIMEOUT_MINUTES,
                ),
            )
    update_results_csv(evaluation_path.parent)


def run_seed(
    args: argparse.Namespace, seed: int, run_root: Path, shared: SharedState
) -> bool:
    output = run_root / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    target_unit, budget_total, budget_interval, targets = training_budget(args)
    checkpoint_modes = getattr(args, "checkpoint_eval_modes", ["sampled"])
    checkpoint_opponents = getattr(
        args, "checkpoint_eval_opponents", ["typebot"]
    )
    budget_name = "training_decisions" if target_unit == "decisions" else "training_seconds"
    interval_name = (
        "checkpoint_interval_decisions"
        if target_unit == "decisions"
        else "checkpoint_interval_seconds"
    )
    config = {
        budget_name: budget_total,
        interval_name: budget_interval,
        "checkpoint_targets": targets,
        "checkpoint_target_unit": target_unit,
        "opponent": args.opponent,
        "selfplay_start": SELFPLAY_DISABLED_START,
        "historical_self_play": False,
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
        "checkpoint_eval_modes": checkpoint_modes,
        "checkpoint_eval_opponents": checkpoint_opponents,
    }
    config.update({
        name: getattr(args, name, default)
        for name, default in PPO_DEFAULTS.items()
    })
    if target_unit == "seconds":
        config["training_minutes"] = args.duration_minutes
        config["checkpoint_interval_minutes"] = args.checkpoint_minutes
        config["checkpoint_targets_seconds"] = targets
    record: dict[str, Any] = {
        "experiment": "phase1_training",
        "seed": seed,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "project_commit": git_revision(ROOT),
        "showdown_commit": git_revision(ROOT.parent / "pokemon-showdown"),
        "config": config,
        "checkpoint_evaluations": [],
        "training_metrics_csv": str(output / "training_metrics.csv"),
        "training_episodes_jsonl": str(output / "training_episodes.jsonl"),
    }
    active_log = output / "training.log"
    baseline_cache = run_root / "agent_mode_baselines.json"
    resume_path = output / "training_checkpoint.pt"

    try:
        saved_steps, saved_elapsed, decision_count_exact = latest_checkpoint(output)
        record["decision_count_exact"] = decision_count_exact
        if saved_steps and not args.resume:
            raise ValueError(
                f"Checkpoint already exists in {output}; pass --resume to continue "
                "or choose a new --output directory."
            )
        if target_unit == "decisions" and saved_steps and not decision_count_exact:
            raise ValueError(
                "This checkpoint predates exact wait-step accounting. Start a "
                "fresh decision-budget run or resume with a time budget."
            )
        checkpoint_manifest = load_checkpoint_manifest(output, target_unit)
        manifest_path = output / "checkpoint_manifest.jsonl"
        checkpoints: list[dict[str, Any]] = []
        with shared.ports.lease() as port:
            for target in targets:
                target_key = target_field(target_unit)
                evaluation_path = evaluation_path_for(output, target, target_unit)
                evaluation_log = evaluation_path.with_suffix(".log")
                checkpoint_entry = checkpoint_manifest.get(target)
                training_target_reached = (
                    saved_elapsed >= target
                    if target_unit == "seconds"
                    else saved_steps >= target
                )
                if evaluation_path.is_file():
                    evaluated_entry = checkpoint_from_evaluation(
                        evaluation_path, target, target_unit
                    )
                    if checkpoint_entry is not None and (
                        checkpoint_entry["checkpoint"]
                        != evaluated_entry["checkpoint"]
                        or checkpoint_entry["decisions"] != evaluated_entry["decisions"]
                    ):
                        raise ValueError(
                            f"Checkpoint manifest disagrees with evaluation "
                            f"{evaluation_path}."
                        )
                    if checkpoint_entry is None:
                        checkpoint_entry = evaluated_entry
                        append_jsonl(manifest_path, checkpoint_entry, shared.log_lock)
                        checkpoint_manifest[target] = checkpoint_entry
                elif (
                    checkpoint_entry is None
                    and target_unit == "decisions"
                    and saved_steps >= target
                    and (output / f"policy_{target:08d}.pt").is_file()
                ):
                    exact_policy = output / f"policy_{target:08d}.pt"
                    checkpoint_entry = {
                        "target_decisions": target,
                        "target_unit": target_unit,
                        "training_seconds": None,
                        "decisions": target,
                        "checkpoint": exact_policy.name,
                        "time_source": "numbered_decision_checkpoint",
                    }
                    append_jsonl(manifest_path, checkpoint_entry, shared.log_lock)
                    checkpoint_manifest[target] = checkpoint_entry
                elif not training_target_reached:
                    training_command = [
                        sys.executable,
                        str(TRAINER),
                        "train",
                        "--steps",
                        str(target if target_unit == "decisions" else MAX_STEPS),
                        "--rollout",
                        str(args.rollout),
                        "--eval-every",
                        str(MAX_STEPS),
                        "--skip-evaluation",
                        "--output",
                        str(output),
                        "--opponent",
                        args.opponent,
                        "--selfplay-start",
                        str(SELFPLAY_DISABLED_START),
                        "--lr",
                        str(args.learning_rate),
                        "--gamma",
                        str(getattr(args, "gamma", PPO_DEFAULTS["gamma"])),
                        "--gae-lambda",
                        str(getattr(args, "gae_lambda", PPO_DEFAULTS["gae_lambda"])),
                        "--clip",
                        str(getattr(args, "clip", PPO_DEFAULTS["clip"])),
                        "--epochs",
                        str(getattr(args, "epochs", PPO_DEFAULTS["epochs"])),
                        "--minibatch",
                        str(getattr(args, "minibatch", PPO_DEFAULTS["minibatch"])),
                        "--entropy",
                        str(getattr(args, "entropy", PPO_DEFAULTS["entropy"])),
                        "--max-grad-norm",
                        str(getattr(args, "max_grad_norm", PPO_DEFAULTS["max_grad_norm"])),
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
                    if target_unit == "seconds":
                        training_command.extend([
                            "--time-limit-seconds",
                            str(target),
                            "--checkpoint-interval-seconds",
                            str(budget_interval),
                        ])
                    if saved_steps:
                        training_command.extend(["--resume", str(resume_path)])
                    target_label = (
                        f"{target:07d}s"
                        if target_unit == "seconds"
                        else f"{target:09d}decisions"
                    )
                    active_log = output / f"train_to_{target_label}.log"
                    run_training(
                        args, shared, seed, training_command, active_log,
                        output, resume_path, record,
                    )
                    (
                        saved_steps,
                        saved_elapsed,
                        decision_count_exact,
                    ) = latest_checkpoint(output)
                    record["decision_count_exact"] = decision_count_exact
                    reached_target = (
                        saved_elapsed >= target
                        if target_unit == "seconds"
                        else saved_steps >= target
                    )
                    if not reached_target:
                        raise RuntimeError(
                            f"Trainer stopped at {saved_elapsed:.1f}s / {saved_steps} "
                            f"decisions, before {target_unit} target {target}."
                        )
                    weights = output / f"policy_{saved_steps:08d}.pt"
                    if not weights.is_file():
                        raise FileNotFoundError(
                            f"Training checkpoint is missing: {weights}"
                        )
                    new_entry = {
                        target_key: target,
                        "target_unit": target_unit,
                        "training_seconds": saved_elapsed,
                        "decisions": saved_steps,
                        "checkpoint": weights.name,
                        "time_source": "trainer_checkpoint",
                    }
                    if checkpoint_entry is not None and checkpoint_entry != new_entry:
                        raise ValueError(
                            f"Checkpoint manifest disagrees with training state "
                            f"at target {target} {target_unit}."
                        )
                    if checkpoint_entry is None:
                        append_jsonl(manifest_path, new_entry, shared.log_lock)
                        checkpoint_manifest[target] = new_entry
                    checkpoint_entry = new_entry

                unavailable_reason = None
                weights = (
                    resolve_manifest_checkpoint(output, checkpoint_entry)
                    if checkpoint_entry is not None
                    else None
                )
                if checkpoint_entry is None:
                    unavailable_reason = (
                        "No target checkpoint manifest or saved evaluation records "
                        "which checkpoint was tested; final weights were not substituted."
                    )
                elif weights is None and not evaluation_path.is_file():
                    unavailable_reason = (
                        f"Recorded target checkpoint is missing: "
                        f"{checkpoint_entry['checkpoint']}."
                    )

                pending = None
                if unavailable_reason is None and not evaluation_path.is_file():
                    assert weights is not None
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
                checkpoints.append({
                    target_key: target,
                    "target_unit": target_unit,
                    "checkpoint_entry": checkpoint_entry,
                    "weights": weights,
                    "evaluation_path": evaluation_path,
                    "evaluation_log": evaluation_log,
                    "pending": pending,
                    "unavailable_reason": unavailable_reason,
                })

        for checkpoint in checkpoints:
            target = checkpoint[target_field(target_unit)]
            evaluation_path = checkpoint["evaluation_path"]
            evaluation_log = checkpoint["evaluation_log"]
            checkpoint_entry = checkpoint["checkpoint_entry"]
            if checkpoint["unavailable_reason"] is not None:
                record["checkpoint_evaluations"].append({
                    target_field(target_unit): target,
                    "target_unit": target_unit,
                    "status": "unavailable",
                    "reason": checkpoint["unavailable_reason"],
                    "evaluation": str(evaluation_path),
                })
                continue
            pending = checkpoint["pending"]
            if pending is not None:
                active_log = evaluation_log
                try:
                    pending.result()
                except ProcessStalled as error:
                    # One stuck checkpoint evaluation costs one point on the
                    # learning curve; it must not stop the final evaluation.
                    print(
                        f"seed {seed}: skipping the checkpoint evaluation at "
                        f"{target:,} {target_unit} ({error} twice)",
                        flush=True,
                    )
                    record["checkpoint_evaluations"].append({
                        target_field(target_unit): target,
                        "target_unit": target_unit,
                        "status": "timed_out",
                        "reason": f"{error} (twice)",
                        "evaluation": str(evaluation_path),
                        "log": str(evaluation_log),
                    })
                    continue
            evaluation_result = json.loads(evaluation_path.read_text(encoding="utf-8"))
            evaluated_checkpoint = checkpoint_from_evaluation(
                evaluation_path, target, target_unit
            )
            if (
                evaluated_checkpoint["checkpoint"]
                != Path(checkpoint_entry["checkpoint"]).name
                or evaluated_checkpoint["decisions"] != checkpoint_entry["decisions"]
            ):
                raise ValueError(
                    f"Evaluation {evaluation_path} used "
                    f"{evaluated_checkpoint['checkpoint']}, but target metadata "
                    f"records {checkpoint_entry['checkpoint']}."
                )
            for opponent in checkpoint_opponents:
                opponent_results = evaluation_result["results"].get(opponent)
                if not isinstance(opponent_results, list) or len(opponent_results) != len(
                    checkpoint_modes
                ):
                    raise ValueError(
                        f"Evaluation {evaluation_path} does not contain one result "
                        f"per configured mode for {opponent}."
                    )
                for mode, mode_result in zip(checkpoint_modes, opponent_results):
                    if mode_result.get("mode", mode) != mode:
                        raise ValueError(
                            f"Evaluation {evaluation_path} mode ordering does not "
                            f"match configured mode {mode}."
                        )
                    record["checkpoint_evaluations"].append({
                        target_field(target_unit): target,
                        "target_unit": target_unit,
                        "training_seconds": checkpoint_entry["training_seconds"],
                        "time_source": checkpoint_entry["time_source"],
                        "decisions": evaluated_checkpoint["decisions"],
                        "checkpoint": evaluation_result["weights"],
                        "evaluation": str(evaluation_path),
                        "status": "completed",
                        "opponent": opponent,
                        "mode": mode,
                        "battles": mode_result["battles"],
                        "wins": mode_result["wins"],
                        "win_rate": mode_result["win_rate"],
                        "wilson_95": mode_result["wilson_95"],
                    })

        final_weights = output / "policy.pt"
        record["status"] = "completed"
        record["checkpoint"] = str(final_weights)
        record["decisions"] = saved_steps
        record["training_seconds"] = saved_elapsed
        if seed in args.full_eval_seeds:
            evaluation_path = output / "evaluation_final.json"
            active_log = output / "evaluation_final.log"
            with shared.baseline_cache_lock, shared.ports.lease() as port:
                run_evaluation(
                    args,
                    shared,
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
            update_results_csv(output)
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
        update_results_csv(output)
    print(f"seed {seed}: {record['status']}", flush=True)
    return record["status"] == "completed"


<<<<<<< HEAD
=======
def failed_seed_details(run_root: Path, seeds: list[int]) -> list[str]:
    """One line per seed whose latest record in experiment_log.jsonl failed."""
    latest: dict[int, dict[str, Any]] = {}
    try:
        lines = (run_root / "experiment_log.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("seed") in seeds:
            latest[record["seed"]] = record
    details = []
    for seed in seeds:
        record = latest.get(seed)
        if record is None:
            continue
        if record.get("status") == "failed":
            details.append(
                f"seed {seed} failed: {record.get('error')}\n"
                f"  log: {record.get('log')}"
            )
        skipped = [
            entry for entry in record.get("checkpoint_evaluations", [])
            if entry.get("status") == "timed_out"
        ]
        if skipped:
            targets = ", ".join(
                f"{entry.get('target_decisions', entry.get('target_seconds'))}"
                for entry in skipped
            )
            details.append(
                f"seed {seed}: checkpoint evaluation skipped after timing out "
                f"twice at {targets}; rerun with --resume to fill it in"
            )
    return details


>>>>>>> Full_logs-with-new-arch
def send_notification_email(to_address: str, subject: str, body: str) -> None:
    """Send a plain-text email using SMTP settings from the environment.

    Needs SMTP_USER and SMTP_PASSWORD; SMTP_HOST (default smtp.gmail.com),
    SMTP_PORT (default 587, or 465 for implicit TLS) and SMTP_FROM are optional.
    Never raises: a failed email must not hide the training result.
    """
    user = os.environ.get("SMTP_USER")
    password = os.environ.get("SMTP_PASSWORD")
    if not user or not password:
        print("SMTP_USER/SMTP_PASSWORD not set; skipping notification email", flush=True)
        return
    host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    port = int(os.environ.get("SMTP_PORT", "587"))
    message = EmailMessage()
    message["From"] = os.environ.get("SMTP_FROM", user)
    message["To"] = to_address
    message["Subject"] = subject
    message.set_content(body)
    try:
        if port == 465:
            smtp: smtplib.SMTP = smtplib.SMTP_SSL(host, port, timeout=60)
        else:
            smtp = smtplib.SMTP(host, port, timeout=60)
        with smtp:
            if port != 465:
                smtp.starttls()
            smtp.login(user, password)
            smtp.send_message(message)
        print(f"Sent notification email to {to_address}", flush=True)
    except (OSError, smtplib.SMTPException) as error:
        print(f"Could not send notification email: {error}", flush=True)


def end_session(mode: str) -> None:
    """Close the tmux/screen session this runs in, or power off the machine."""
    if mode == "none":
        return
    if mode == "shutdown":
        # -n: fail instead of waiting for a password nobody will type.
        command = ["sudo", "-n", "shutdown", "-h", "now"]
    elif os.environ.get("TMUX"):
        command = ["tmux", "kill-session"]
    elif os.environ.get("STY"):
        command = ["screen", "-S", os.environ["STY"], "-X", "quit"]
    else:
        print("--on-finish kill-session: not inside tmux or screen; leaving it open", flush=True)
        return
    print(f"Ending session: {' '.join(command)}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    subprocess.run(command, check=False)


def run_experiment(args: argparse.Namespace) -> int:
    """Train every seed and return how many succeeded."""
    shared = SharedState(args.showdown_ports)
<<<<<<< HEAD
    with showdown_servers(args.showdown_ports, args.launch_showdown, args.output):
=======
    with showdown_servers(args.showdown_ports, args.launch_showdown, args.output) as servers:
        shared.servers = servers
>>>>>>> Full_logs-with-new-arch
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
    return sum(outcomes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    budget_group = parser.add_mutually_exclusive_group()
    budget_group.add_argument("--duration-minutes", type=int)
    budget_group.add_argument("--total-decisions", type=int)
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument("--checkpoint-minutes", type=int)
    checkpoint_group.add_argument("--checkpoint-decisions", type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--opponent",
        choices=("curriculum", "random", "maxpower", "typebot"),
        default="curriculum",
    )
    parser.add_argument("--rollout", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=PPO_DEFAULTS["gamma"])
    parser.add_argument(
        "--gae-lambda", type=float, default=PPO_DEFAULTS["gae_lambda"]
    )
    parser.add_argument("--clip", type=float, default=PPO_DEFAULTS["clip"])
    parser.add_argument("--epochs", type=int, default=PPO_DEFAULTS["epochs"])
    parser.add_argument("--minibatch", type=int, default=PPO_DEFAULTS["minibatch"])
    parser.add_argument("--entropy", type=float, default=PPO_DEFAULTS["entropy"])
    parser.add_argument(
        "--max-grad-norm", type=float, default=PPO_DEFAULTS["max_grad_norm"]
    )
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
    parser.add_argument(
        "--checkpoint-eval-modes",
        nargs="+",
        choices=("greedy", "sampled", "first_move", "typebot", "heuristic",
                 "random", "maxpower"),
        default=list(CHECKPOINT_EVAL_MODES),
    )
    parser.add_argument(
        "--checkpoint-eval-opponents",
        nargs="+",
        choices=("random", "maxpower", "typebot", "heuristic"),
        default=list(CHECKPOINT_EVAL_OPPONENTS),
    )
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
        help="Resume a saved checkpoint within the selected time or decision budget.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs" / "experiments" / "phase1_timed_training",
    )
    parser.add_argument(
        "--stall-minutes",
        type=float,
        default=DEFAULT_STALL_MINUTES,
        help=(
            "Restart a trainer from its last checkpoint when no training battle "
            "finishes for this long (0 disables)."
        ),
    )
    parser.add_argument(
        "--stall-restarts",
        type=int,
        default=DEFAULT_STALL_RESTARTS,
        help="Restarts allowed per checkpoint segment before the seed fails.",
    )
    parser.add_argument(
        "--eval-timeout-minutes",
        type=float,
        default=DEFAULT_EVAL_TIMEOUT_MINUTES,
<<<<<<< HEAD
        help="Stop and retry once an evaluation running this long (0 disables).",
=======
        help="Stop and retry once a final evaluation running this long (0 disables).",
    )
    parser.add_argument(
        "--checkpoint-eval-timeout-minutes",
        type=float,
        default=DEFAULT_CHECKPOINT_EVAL_TIMEOUT_MINUTES,
        help=(
            "Stop and retry once a checkpoint evaluation running this long; if "
            "the retry also runs this long, that checkpoint is skipped (0 disables)."
        ),
>>>>>>> Full_logs-with-new-arch
    )
    parser.add_argument(
        "--notify-email",
        help=(
            "Email this address when the run ends (success or failure). SMTP "
            "settings come from SMTP_USER, SMTP_PASSWORD, SMTP_HOST, SMTP_PORT."
        ),
    )
    parser.add_argument(
        "--on-finish",
        choices=("none", "kill-session", "shutdown"),
        default="none",
        help=(
            "After the run ends (not on Ctrl-C): kill-session closes the "
            "tmux/screen session; shutdown powers off the machine "
            "(needs passwordless sudo)."
        ),
    )
    args = parser.parse_args()
    if args.total_decisions is not None:
        if args.total_decisions < 1:
            parser.error("--total-decisions must be positive")
        if args.checkpoint_decisions is None:
            parser.error("--checkpoint-decisions is required with --total-decisions")
        if args.checkpoint_decisions < 1:
            parser.error("--checkpoint-decisions must be positive")
        if args.checkpoint_decisions > args.total_decisions:
            parser.error("--checkpoint-decisions cannot exceed --total-decisions")
        args.duration_minutes = None
        args.checkpoint_minutes = None
    else:
        if args.checkpoint_decisions is not None:
            parser.error("--checkpoint-decisions requires --total-decisions")
        args.duration_minutes = 30 if args.duration_minutes is None else args.duration_minutes
        args.checkpoint_minutes = 5 if args.checkpoint_minutes is None else args.checkpoint_minutes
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
<<<<<<< HEAD
    if args.stall_minutes < 0 or args.stall_restarts < 0 or args.eval_timeout_minutes < 0:
=======
    if (
        args.stall_minutes < 0
        or args.stall_restarts < 0
        or args.eval_timeout_minutes < 0
        or args.checkpoint_eval_timeout_minutes < 0
    ):
>>>>>>> Full_logs-with-new-arch
        parser.error("--stall-minutes, --stall-restarts and --eval-timeout-minutes "
                     "cannot be negative")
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
        
    started = time.monotonic()
    status = "FAILED"
    summary = "The run stopped before finishing."
    succeeded = 0
    interrupted = False
    try:
        succeeded = run_experiment(args)
<<<<<<< HEAD
        status = "OK" if succeeded == len(args.seeds) else "PARTIAL"
=======
        if succeeded == len(args.seeds):
            status = "OK"
        else:
            status = "PARTIAL" if succeeded else "FAILED"
>>>>>>> Full_logs-with-new-arch
        summary = (
            f"Completed {succeeded}/{len(args.seeds)} seeds; "
            f"log: {args.output / 'experiment_log.jsonl'}"
        )
<<<<<<< HEAD
=======
        failures = failed_seed_details(args.output, args.seeds)
        if failures:
            summary += "\n\n" + "\n".join(failures)
>>>>>>> Full_logs-with-new-arch
        print(summary, flush=True)
    except KeyboardInterrupt:
        interrupted = True
        status = "INTERRUPTED"
        summary = "Stopped with Ctrl-C."
        raise
    except BaseException:
        summary = "The run raised an error:\n\n" + traceback.format_exc()
        raise
    finally:
        if args.notify_email:
            hours = (time.monotonic() - started) / 3600
            send_notification_email(
                args.notify_email,
                f"[run_scale {status}] seeds {args.seeds} on {socket.gethostname()}",
                f"{summary}\n\nOutput: {args.output}\n"
                f"Elapsed: {hours:.2f} h\nCommand: {' '.join(sys.argv)}\n",
            )
        if not interrupted:
            end_session(args.on_finish)
    if succeeded != len(args.seeds):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
