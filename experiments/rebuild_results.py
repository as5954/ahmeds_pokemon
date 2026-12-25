"""Rebuild results.csv for runs that are finished or still running.

run_scale.py now keeps seed_N/results.csv and the run's combined results.csv
up to date by itself. Use this for runs made before that change, or after
copying runs back from the cluster:

    python experiments/rebuild_results.py runs/experiments/shared_20261208_155856
    python experiments/rebuild_results.py runs/experiments/*_2026*

Each row is one evaluation of one checkpoint against one opponent in one mode
(stage 'checkpoint' every 25k decisions, 'final' for the 500-battle evaluation).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.run_scale import evaluation_rows, update_results_csv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="Run folders (containing seed_*/).")
    args = parser.parse_args()
    for run in args.runs:
        seeds = sorted(folder for folder in run.glob("seed_*") if folder.is_dir())
        if not seeds:
            print(f"{run}: no seed_* folders, skipped")
            continue
        for seed in seeds:
            update_results_csv(seed)
        counts = ", ".join(f"{seed.name} {len(evaluation_rows(seed))} rows" for seed in seeds)
        print(f"{run}/results.csv: {counts}")


if __name__ == "__main__":
    main()
