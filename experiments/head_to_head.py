"""Greedy win rate of one saved policy against another, frozen, greedy policy.

Reuses evaluate.py unchanged (same team pairings, same records); only the
opponent's seat differs: it is played by --opponent-weights.

    python experiments/head_to_head.py --weights A.pt --opponent-weights B.pt \
        --output runs/experiments/exploiter/x.json --showdown-port 8000
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pokemon_3v3_pool_ppo")]

from experiments import evaluate  # noqa: E402
from pool import sample_team  # noqa: E402
from ppo import load_policy  # noqa: E402

ORIGINAL_MAKE_ENV = evaluate.make_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--opponent-weights", type=Path, required=True)
    parser.add_argument("--battles", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--max-concurrent-battles", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--showdown-port", type=int, default=8000)
    args = parser.parse_args()
    frozen = load_policy(args.opponent_weights)

    def make_env(_opponent, port, **kwargs):
        env = ORIGINAL_MAKE_ENV("curriculum", port, **kwargs)
        env.opponent.add_snapshot(frozen, 0)
        env.opponent.choose_for_next_battle(0, strategy="historical", start=0, historical_prob=1.0)
        # Closing these environments can hang after the last battle, so the process
        # exits directly once the results are written (end of main).
        env.close = lambda *a, **k: None
        return env

    evaluate.make_env = make_env
    rng = random.Random(args.seed)
    pairs = [(sample_team(rng), sample_team(rng)) for _ in range(args.battles)]
    result = evaluate.evaluate_mode(
        "frozen", load_policy(args.weights), "greedy", pairs, args.seed, args.seed,
        args.max_concurrent_battles, args.showdown_port)
    records = result.pop("battle_records")
    # At the 120-turn cap our side forfeits, which would count a stalemate as a loss.
    decided = [r for r in records if not r["cap_forfeit"]]
    result["stalemates"] = len(records) - len(decided)
    result["win_rate_decided"] = sum(r["winner"] == "agent" for r in decided) / len(decided)
    result["win_rate_stalemate_half"] = (result["wins"] + result["stalemates"] / 2) / len(records)
    result.update(weights=str(args.weights), opponent_weights=str(args.opponent_weights), seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    evaluate.write_battle_records(args.output.with_suffix(".battles.jsonl"), records)
    print(f"{args.weights} vs {args.opponent_weights}: {result['win_rate']:.1%} "
          f"[{result['wilson_95'][0]:.1%}, {result['wilson_95'][1]:.1%}]", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
