"""Show what each seed of the latest (or given) run_scale runs is doing now.

<<<<<<< HEAD
    python3 experiments/status.py                      # latest shared_* and slot_* runs
=======
    python3 experiments/status.py                      # latest run of each condition
>>>>>>> Full_logs-with-new-arch
    python3 experiments/status.py runs/experiments/X   # specific run folders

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
<<<<<<< HEAD
DEFAULT_PREFIXES = ("shared", "slot")


def latest_run(prefix: str) -> Path | None:
    candidates = [p for p in RUNS.glob(f"{prefix}_*") if p.is_dir()]
=======
DEFAULT_PREFIXES = ("v1", "shared", "separate", "slot", "slot_typebot")


def latest_run(prefix: str) -> Path | None:
    # Exact <prefix>_<date>_<time> names, so "slot" never matches slot_typebot_*.
    pattern = re.compile(rf"^{re.escape(prefix)}_\d{{8}}_\d{{6}}$")
    candidates = [p for p in RUNS.iterdir() if p.is_dir() and pattern.match(p.name)] \
        if RUNS.is_dir() else []
>>>>>>> Full_logs-with-new-arch
    return max(candidates, key=lambda p: p.stat().st_mtime, default=None)


def processes() -> list[str]:
    """Command lines of this user's processes."""
    result = subprocess.run(
        ["ps", "-u", getpass.getuser(), "-o", "args="],
        capture_output=True, text=True, check=False,
    )
    return result.stdout.splitlines()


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


def describe(run: Path, ps_lines: list[str]) -> None:
    runner = [line for line in ps_lines
              if re.match(r"\S*python\S*\s+(-\S+\s+)*\S*run_scale\.py\s", line)
              and mentions(line, Path("runs/experiments") / run.name)]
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
        evaluating = [line for line in mine if "evaluate.py" in line]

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
    if not runs:
        raise SystemExit(f"No run folders found in {RUNS}")
    ps_lines = processes()
    servers = [line for line in ps_lines if "pokemon-showdown start" in line]
    print(f"Showdown servers running: {len(servers)}")
    for run in runs:
        describe(run, ps_lines)


if __name__ == "__main__":
    main()
