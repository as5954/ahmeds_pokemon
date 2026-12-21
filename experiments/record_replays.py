"""Record Showdown replays of one or more policies on the SAME team matchups.

Made for the coursework's before/after agent video: run the untrained network
and the trained one on identical teams against the same opponent, then open
the saved .html replays in a browser and screen-record them side by side or
one after the other.

    python experiments/record_replays.py \\
        --policy before=runs/experiments/baselines/untrained/slot_seed42.pt \\
        --policy after=runs/experiments/slot_20261208_165622/seed_42/policy.pt \\
        --opponent typebot --battles 4 --seed 7 --output replays

Each policy gets its own folder (replays/before/, replays/after/) with one
.html file per battle, plus summary.json listing the teams, winner, turns and
the agent's chosen action each turn. Showdown's own dice are not seeded, so
the two runs share teams and opponent, not luck. A local Showdown server must
be running on --showdown-port.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pokemon_3v3_pool_ppo"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PACKAGE))

from poke_env.ps_client import AccountConfiguration  # noqa: E402

from features import seed_all  # noqa: E402
from pool import sample_team  # noqa: E402
from ppo import choose_action, load_policy  # noqa: E402
from prototype_3v3 import (  # noqa: E402
    DEFAULT_SHOWDOWN_PORT,
    describe_action,
    make_env,
    reset_teams,
    step_safely,
)


def record(label: str, weights: Path, pairs, opponent: str, port: int, output: Path,
           seed: int) -> list[dict]:
    folder = output / label
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    model = load_policy(weights)
    # Short, unique names keep the replay titles readable ("Agent vs Opponent").
    tag = random.Random().randrange(10**6)
    env = make_env(opponent, port,
                   account_configurations=(AccountConfiguration(f"{label[:8]}{tag}", None),
                                           AccountConfiguration(f"opp{tag}", None)),
                   save_replays=str(folder))
    battles = []
    try:
        for index, (ours, theirs) in enumerate(pairs):
            observation, _, _, _ = reset_teams(env, ours=ours, theirs=theirs)
            done, actions = False, []
            while not done:
                battle = env.env.battle1
                action, _, _ = choose_action(model, observation, deterministic=True)
                if not getattr(battle, "wait", False):
                    actions.append(f"turn {battle.turn}: {describe_action(battle, action)}")
                observation, _, done, _ = step_safely(env, np.int64(action))
            battle = env.env.battle1
            battles.append({
                "battle": index, "tag": battle.battle_tag, "agent_team": list(ours),
                "opponent_team": list(theirs),
                "winner": "agent" if battle.won else "opponent" if battle.lost else "tie",
                "turns": battle.turn, "actions": actions,
            })
            print(f"{label} battle {index}: {battles[-1]['winner']} in {battle.turn} turns",
                  flush=True)
    finally:
        env.close()
        for duplicate in folder.glob(f"opp{tag} - *.html"):  # the opponent's copy
            duplicate.unlink()
    return battles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", action="append", required=True, metavar="LABEL=PATH",
                        help="A policy to record; repeat for before/after.")
    parser.add_argument("--opponent", default="typebot",
                        choices=("random", "maxpower", "typebot", "heuristic"))
    parser.add_argument("--battles", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7, help="Chooses the team matchups.")
    parser.add_argument("--showdown-port", type=int, default=DEFAULT_SHOWDOWN_PORT)
    parser.add_argument("--output", type=Path, default=ROOT / "replays")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    pairs = [(sample_team(rng), sample_team(rng)) for _ in range(args.battles)]
    summary = {"opponent": args.opponent, "seed": args.seed, "policies": {}}
    for item in args.policy:
        label, _, path = item.partition("=")
        if not label or not path:
            parser.error("--policy expects LABEL=PATH")
        summary["policies"][label] = {
            "weights": path,
            "battles": record(label, Path(path), pairs, args.opponent, args.showdown_port,
                              args.output, args.seed),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for label, data in summary["policies"].items():
        wins = sum(b["winner"] == "agent" for b in data["battles"])
        print(f"{label}: won {wins}/{len(data['battles'])}; replays in {args.output / label}")


if __name__ == "__main__":
    main()
