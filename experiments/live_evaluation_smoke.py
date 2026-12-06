"""Run two live battles per mode against both scripted reference opponents.

Requires a local Showdown server, but does not train or modify a checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.evaluate import DEFAULT_SHOWDOWN_PORT, MODES, evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--showdown-port", type=int, default=DEFAULT_SHOWDOWN_PORT)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--max-concurrent-battles", type=int, default=2)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"checkpoint does not exist: {args.weights}")
    if args.max_concurrent_battles < 1:
        parser.error("--max-concurrent-battles must be positive")

    with TemporaryDirectory(prefix="pokemon-live-eval-smoke-") as directory:
        temporary = Path(directory)
        report = evaluate_checkpoint(
            args.weights,
            ("typebot", "heuristic"),
            MODES,
            2,
            args.seed,
            args.max_concurrent_battles,
            temporary / "agent_mode_baselines.json",
            args.showdown_port,
            temporary / "battles.jsonl",
        )

    for opponent in ("typebot", "heuristic"):
        results = report["results"][opponent]
        if len(results) != len(MODES) or any(row["battles"] != 2 for row in results):
            raise RuntimeError(
                f"Smoke check did not complete two battles for each mode against "
                f"{opponent}: {results}"
            )
    expected_records = 2 * len(MODES) * 2
    if report["battle_records"]["records"] != expected_records:
        raise RuntimeError(
            f"Expected {expected_records} battle records; got "
            f"{report['battle_records']['records']}."
        )
    print(json.dumps({
        opponent: {
            row["mode"]: {
                "battles": row["battles"],
                "wins": row["wins"],
                "wait_steps": row["wait_steps"],
            }
            for row in report["results"][opponent]
        }
        for opponent in ("typebot", "heuristic")
    }, indent=2))


if __name__ == "__main__":
    main()
