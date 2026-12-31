"""Show what each seed of the latest (or given) run_scale runs is doing now.

    python3 experiments/status.py                      # latest run of each condition
                                                       # and every move-order test
    python3 experiments/status.py runs/experiments/X   # specific run or move_order folders

Whatever is running right now is listed first, then everything else.

Needs only the standard library, so it runs with the system python3 and
never touches the training environment. Reads the run folders and `ps`.
"""
from __future__ import annotations

import csv
import getpass
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "experiments"
DEFAULT_PREFIXES = ("v1", "shared", "separate", "slot", "slot_typebot", "untied1m", "untied2m", "deepflat1m")


def latest_run(prefix: str) -> Path | None:
    # Exact <prefix>_<date>_<time> names, so "slot" never matches slot_typebot_*.
    pattern = re.compile(rf"^{re.escape(prefix)}_\d{{8}}_\d{{6}}$")
    candidates = [p for p in RUNS.iterdir() if p.is_dir() and pattern.match(p.name)] \
        if RUNS.is_dir() else []
    return max(candidates, key=lambda p: p.stat().st_mtime, default=None)


def processes() -> list[tuple[int, str]]:
    """(seconds running, command line) of this user's processes."""
    result = subprocess.run(
        ["ps", "-u", getpass.getuser(), "-o", "etimes=,args="],
        capture_output=True, text=True, check=False,
    )
    found = []
    for line in result.stdout.splitlines():
        elapsed, _, command = line.strip().partition(" ")
        if elapsed.isdigit():
            found.append((int(elapsed), command.strip()))
    return found


def is_move_order(folder: Path) -> bool:
    return re.match(r"^move_order(_|$)", folder.name) is not None


def move_order_folders() -> list[Path]:
    """Every move-order test folder: move_order, move_order_untied1m, ..."""
    if not RUNS.is_dir():
        return []
    return sorted(p for p in RUNS.iterdir() if p.is_dir() and is_move_order(p))


def mentions(line: str, folder: Path) -> bool:
    """True if a command line names this folder (seed_4 does not match seed_42)."""
    return re.search(re.escape(str(folder)) + r"(/|\s|$)", line) is not None


def flag(command: str, name: str) -> str | None:
    match = re.search(rf"{re.escape(name)}[ =](\S+)", command)
    return match.group(1) if match else None


def last_jsonl(path: Path) -> dict | None:
    """The last complete line of a JSONL file, read from the end."""
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(size - 8192, 0))
            lines = stream.read().splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return None


def last_rate(seed_dir: Path) -> float | None:
    """Cumulative decisions per training second at the latest checkpoint."""
    try:
        with (seed_dir / "training_metrics.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, csv.Error):
        rows = []
    for row in reversed(rows):  # Skip rows with a missing or unreadable value.
        try:
            rate = float(row.get("train_decisions_per_second") or "")
        except ValueError:
            continue
        if rate > 0:
            return rate
    # Fallback: the checkpoint manifest records decisions and training time.
    entry = last_jsonl(seed_dir / "checkpoint_manifest.jsonl")
    try:
        seconds = float(entry["training_seconds"])
        return float(entry["decisions"]) / seconds if seconds > 0 else None
    except (TypeError, KeyError, ValueError):
        return None


def hours(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def finished_seeds(run: Path) -> dict[int, str]:
    finished = {}
    try:
        for line in (run / "experiment_log.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            finished[int(record["seed"])] = record.get("status", "?")
    except (OSError, ValueError, KeyError):
        pass
    return finished


def run_scale_runner(run: Path, ps_lines: list[str]) -> list[str]:
    return [line for line in ps_lines
            if re.match(r"\S*python\S*\s+(-\S+\s+)*\S*run_scale\.py\s", line)
            and mentions(line, Path("runs/experiments") / run.name)]


def move_order_output(command: str) -> str:
    """The output folder a run_move_order_test.py command writes to."""
    return Path(flag(command, "--output") or "runs/experiments/move_order").name


def move_order_runner(folder: Path, ps_lines: list[str]) -> list[str]:
    return [line for line in ps_lines
            if re.match(r"\S*python\S*\s+(-\S+\s+)*\S*run_move_order_test\.py(\s|$)", line)
            and move_order_output(line) == folder.name]


def move_order_evaluations(folder: Path, ps: list[tuple[int, str]]) -> dict[str, int]:
    """Job name -> seconds running, for evaluate.py processes writing into this folder."""
    running = {}
    for elapsed, line in ps:
        output = flag(line, "--output-json") if "evaluate.py" in line else None
        if output and Path(output).parent.name == folder.name and Path(output).suffix == ".json":
            running[Path(output).stem] = elapsed
    return running


def is_running(folder: Path, ps: list[tuple[int, str]]) -> bool:
    ps_lines = [line for _, line in ps]
    if is_move_order(folder):
        return bool(move_order_runner(folder, ps_lines) or move_order_evaluations(folder, ps))
    return bool(run_scale_runner(folder, ps_lines))


def move_order_plan(folder: Path, runner: list[str]) -> dict[str, Path]:
    """Condition -> run folder it tests: from the live command, else move_order_config.json."""
    runs: dict[str, Path] = {}
    if runner:
        for value in re.findall(r"--run[ =](\S+)", runner[0]):
            name, _, path = value.partition("=")
            if path:
                runs[name] = Path(path) if Path(path).is_absolute() else ROOT / path
    if not runs:
        try:
            config = json.loads((folder / "move_order_config.json").read_text(encoding="utf-8"))
            # Paths may come from another machine: find the folder by name here.
            runs = {name: RUNS / Path(path).name for name, path in config.get("runs", {}).items()}
        except (OSError, ValueError, AttributeError):
            pass
    return runs


def describe_move_order(folder: Path, ps: list[tuple[int, str]]) -> None:
    ps_lines = [line for _, line in ps]
    runner = move_order_runner(folder, ps_lines)
    running = move_order_evaluations(folder, ps)
    state = "running" if runner or running else "not running (finished or stopped)"
    print(f"\n=== {folder.name} (move-order test): {state}")
    plan = move_order_plan(folder, runner)
    if not plan:
        print("    no move_order_config.json yet and no live command to read the plan from")
        return
    total_done = total_jobs = 0
    for condition, run in plan.items():
        if not run.is_dir():
            print(f"  {condition}: run folder {run.name} not found here")
            continue
        # Same rule as run_move_order_test.plan_jobs: a final policy and a final evaluation.
        seeds = sorted(int(d.name.split("_", 1)[1]) for d in run.glob("seed_*")
                       if (d / "policy.pt").is_file() and (d / "evaluation_final.json").is_file())
        done, now, failed, waiting = [], [], [], []
        for seed in seeds:
            job = f"{condition}_seed{seed}"
            started = (folder / "logs" / f"{job}.log").is_file()
            if job in running:
                now.append(f"seed {seed} ({hours(running[job])} so far)")
            elif (folder / f"{job}.json").is_file():
                done.append(seed)
            elif started:
                failed.append(seed)
            else:
                waiting.append(seed)
        total_done, total_jobs = total_done + len(done), total_jobs + len(seeds)
        print(f"  {condition}: {len(done)} of {len(seeds)} seeds done")
        if now:
            print(f"    running:  {', '.join(now)}")
        if waiting:
            print(f"    waiting:  seeds {', '.join(map(str, waiting))}"
                  + ("" if runner else " (not started; run the same launcher group again)"))
        if failed:
            print(f"    FAILED:   seeds {', '.join(map(str, failed))}  <- see {folder.name}/logs/; "
                  "running the same launcher group again retries only these")
    if total_jobs:
        print(f"    overall: {total_done} of {total_jobs} evaluations done (500 battles per opponent each)")


def describe(run: Path, ps: list[tuple[int, str]]) -> None:
    if is_move_order(run):
        describe_move_order(run, ps)
        return
    ps_lines = [line for _, line in ps]
    runner = run_scale_runner(run, ps_lines)
    total_text = flag(runner[0], "--total-decisions") if runner else None
    total = int(total_text) if total_text and total_text.isdigit() else 0
    state = "running" if runner else "not running (finished or stopped)"
    print(f"\n=== {run.name}: {state}")
    if total:
        print(f"    budget: {total:,} decisions per seed")
    finished = finished_seeds(run)

    for seed_dir in sorted(run.glob("seed_*")):
        seed = int(seed_dir.name.split("_")[1])
        mine = [line for line in ps_lines if mentions(line, seed_dir)]
        training = [line for line in mine if "prototype_3v3.py train" in line]
        # Only evaluations writing into this seed folder; a move-order test also
        # names the seed's policy.pt but writes elsewhere.
        evaluating = [line for line in mine if "evaluate.py" in line
                      and mentions(flag(line, "--output-json") or "", seed_dir)]

        episode = last_jsonl(seed_dir / "training_episodes.jsonl")
        decisions = int(episode["steps"]) if episode else 0
        manifest = last_jsonl(seed_dir / "checkpoint_manifest.jsonl")
        saved = int(manifest["decisions"]) if manifest else 0
        checkpoints = len(list(seed_dir.glob("policy_*.pt")))
        evaluated = len([p for p in seed_dir.glob("evaluation_*.json")
                         if p.name != "evaluation_final.json"])

        # A live process wins over the log: a failed seed may have been resumed.
        if seed in finished and not training and not evaluating:
            stage = f"FINISHED ({finished[seed]})"
        elif any("evaluation_final" in line for line in evaluating):
            stage = "final evaluation (500 battles per opponent and mode)"
        elif training:
            target = flag(training[0], "--steps") or ""
            # Time-budget runs pass an effectively unlimited --steps.
            if target.isdigit() and int(target) < 2**62:
                stage = f"training towards checkpoint at {int(target):,}"
            else:
                stage = "training"
        elif evaluating:
            stage = "checkpoint evaluation only (training done or between steps)"
        else:
            stage = "between steps (starting the next trainer or evaluation)"
        print(f"  seed {seed}: {stage}")

        progress = f"{decisions:,} decisions"
        if total:
            progress += f" of {total:,} ({decisions / total:.0%})"
        print(f"    progress:    {progress}; last checkpoint {saved:,}")
        rate = last_rate(seed_dir)
        if rate and total and (training or seed not in finished) and decisions < total:
            print(f"    speed:       {rate:.1f} decisions/s; ~{hours((total - decisions) / rate)} "
                  "of training left")
        print(f"    evaluations: {evaluated} of {checkpoints} checkpoints done")
        for line in evaluating:
            output = flag(line, "--output-json") or "?"
            print(f"    running:     evaluation -> {Path(output).name}")
        log = max(seed_dir.glob("train_to_*.log"), key=lambda p: p.stat().st_mtime, default=None)
        if log is not None:
            age = time.time() - log.stat().st_mtime
            note = "  <- no output for a while; check it" if training and age > 3600 else ""
            episodes = seed_dir / "training_episodes.jsonl"
            if training and episodes.is_file():
                quiet = time.time() - episodes.stat().st_mtime
                if quiet > 600:
                    note = f"  <- no training battle finished for {hours(quiet)}; may be stuck"
            print(f"    current log: {log.name}{note}")


def main() -> None:
    runs = [Path(arg).resolve() for arg in sys.argv[1:]]
    if not runs:
        runs = [run for prefix in DEFAULT_PREFIXES if (run := latest_run(prefix))]
        runs += move_order_folders()
    if not runs:
        raise SystemExit(f"No run folders found in {RUNS}")
    ps = processes()
    servers = [line for _, line in ps if "pokemon-showdown start" in line]
    live = [run for run in runs if is_running(run, ps)]
    print(f"Showdown servers running: {len(servers)}")
    print(f"Running now: {', '.join(run.name for run in live) if live else 'nothing'}")
    # Running first, then the rest; each group keeps its usual order.
    for run in live + [run for run in runs if run not in live]:
        describe(run, ps)


if __name__ == "__main__":
    main()
