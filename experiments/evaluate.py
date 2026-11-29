"""Evaluate a 3v3 PPO checkpoint with fixed teams and Wilson intervals.

Run from the repository root, with the local Showdown server running:
    python experiments/evaluate.py --weights runs/experiments/phase1_scale_test/seed_42/policy.pt
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import secrets
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pokemon_3v3_pool_ppo"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PACKAGE))

from features import seed_all  # noqa: E402
from pool import sample_team  # noqa: E402
from ppo import PolicyModel, as_tensors, load_policy  # noqa: E402
from prototype_3v3 import (  # noqa: E402
    DEFAULT_SHOWDOWN_PORT, make_env, reset_teams, step_safely,
)
from experiments.metrics import wilson_interval  # noqa: E402

MODES = ("greedy", "sampled", "first_move")
OPPONENTS = ("random", "maxpower", "typebot", "heuristic")


def _git_revision(path: Path) -> str | None:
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


def _evaluation_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        PACKAGE / "pool.py",
        PACKAGE / "prototype_3v3.py",
    ):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_baseline_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": 1, "entries": {}}
    cache = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(cache, dict)
        or cache.get("schema_version") != 1
        or not isinstance(cache.get("entries"), dict)
    ):
        raise ValueError(f"Unsupported first-move baseline cache: {path}")
    return cache


def _select_action(
    model: PolicyModel | None,
    observation: dict[str, Any],
    mode: str,
    sample_seed: int,
) -> int:
    mask = np.asarray(observation["action_mask"], dtype=bool)
    if mode == "first_move":
        legal_attacks = np.flatnonzero(mask[6:10])
        if legal_attacks.size:
            return int(legal_attacks[0] + 6)
        legal_actions = np.flatnonzero(mask)
        if not legal_actions.size:
            raise ValueError("No legal actions in observation")
        return int(legal_actions[0])

    if model is None:
        raise ValueError(f"Mode {mode!r} requires a PPO model")
    state, action_mask = as_tensors(observation)
    distribution, _ = model(state, action_mask)
    if mode == "greedy":
        action = distribution.probs.argmax(dim=-1)
    elif mode == "sampled":
        generator = torch.Generator(device="cpu")
        generator.manual_seed(sample_seed)
        action = torch.multinomial(
            distribution.probs, num_samples=1, generator=generator
        ).squeeze(-1)
    else:
        raise ValueError(f"Unknown action mode: {mode}")
    return int(action.item())


def evaluate_mode(
    opponent: str,
    model: PolicyModel | None,
    mode: str,
    team_pairs: list[tuple[tuple[str, str, str], tuple[str, str, str]]],
    seed: int,
    max_concurrent_battles: int,
    showdown_port: int = DEFAULT_SHOWDOWN_PORT,
) -> dict[str, Any]:
    games = len(team_pairs)
    worker_count = min(max_concurrent_battles, games)
    # PokeEnv's SingleAgentWrapper supports one active battle per environment.
    # Run independent environments concurrently instead of changing poke-env internals.
    envs = [make_env(opponent, showdown_port) for _ in range(worker_count)]
    start = time.perf_counter()

    def run_worker(worker_index: int) -> Counter[str]:
        env = envs[worker_index]
        stats: Counter[str] = Counter()
        for game_index in range(worker_index, games, worker_count):
            our_team, their_team = team_pairs[game_index]
            observation, _, _, _ = reset_teams(
                env, ours=our_team, theirs=their_team
            )
            decisions = 0
            done = False
            while not done:
                action_seed = seed + game_index * 1_000_003 + decisions
                action = _select_action(model, observation, mode, action_seed)
                mask = np.asarray(observation["action_mask"], dtype=bool)
                if not 0 <= action < len(mask) or not mask[action]:
                    raise RuntimeError(f"{mode} selected illegal action {action}")
                observation, _, done, forced_forfeit = step_safely(env, action)
                stats["cap_forfeits"] += forced_forfeit
                decisions += 1

            battle = env.env.battle1
            stats["wins"] += int(bool(battle.won))
            stats["ties"] += int(not battle.won and not battle.lost)
            stats["decisions"] += decisions
        return stats

    try:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            worker_stats = list(executor.map(run_worker, range(worker_count)))
    finally:
        for env in envs:
            env.close()

    stats: Counter[str] = Counter()
    for worker_stat in worker_stats:
        stats.update(worker_stat)
    elapsed = time.perf_counter() - start
    wins = stats["wins"]
    low, high = wilson_interval(wins, games)
    return {
        "mode": mode,
        "battles": games,
        "wins": wins,
        "ties": stats["ties"],
        "win_rate": wins / games,
        "wilson_95": [low, high],
        "decisions_per_battle": stats["decisions"] / games,
        "cap_forfeits": stats["cap_forfeits"],
        "concurrent_battles": worker_count,
        "elapsed_seconds": round(elapsed, 2),
    }


def evaluate_checkpoint(
    weights: Path,
    opponents: tuple[str, ...],
    modes: tuple[str, ...],
    games: int,
    seed: int,
    max_concurrent_battles: int,
    baseline_cache: Path,
    showdown_port: int = DEFAULT_SHOWDOWN_PORT,
) -> dict[str, Any]:
    model = load_policy(weights)

    team_rng = random.Random(seed)
    team_pairs = [
        (sample_team(team_rng), sample_team(team_rng))
        for _ in range(games)
    ]
    random.seed(secrets.randbits(64))
    project_revision = _git_revision(ROOT)
    showdown_revision = _git_revision(ROOT.parent / "pokemon-showdown")
    cache_config = {
        "games": games,
        "seed": seed,
        "max_concurrent_battles": max_concurrent_battles,
        "project_commit": project_revision,
        "evaluation_fingerprint": _evaluation_fingerprint(),
        "showdown_commit": showdown_revision,
        "poke_env": "0.16.1",
    }
    cache_key = json.dumps(cache_config, sort_keys=True)
    cache = (
        load_baseline_cache(baseline_cache)
        if "first_move" in modes
        else {"schema_version": 1, "entries": {}}
    )
    entry = cache["entries"].setdefault(
        cache_key, {"config": cache_config, "opponents": {}}
    )
    cached_baselines = entry["opponents"]
    computed_baselines: list[str] = []
    reused_baselines: list[str] = []
    results: dict[str, Any] = {}
    for opponent in opponents:
        mode_results: dict[str, dict[str, Any]] = {}
        if "first_move" in modes:
            if opponent in cached_baselines:
                mode_results["first_move"] = cached_baselines[opponent]
                reused_baselines.append(opponent)
            else:
                baseline = evaluate_mode(
                    opponent, None, "first_move", team_pairs, seed,
                    max_concurrent_battles, showdown_port,
                )
                mode_results["first_move"] = baseline
                cached_baselines[opponent] = baseline
                computed_baselines.append(opponent)
                baseline_cache.parent.mkdir(parents=True, exist_ok=True)
                baseline_cache.write_text(
                    json.dumps(cache, indent=2) + "\n", encoding="utf-8"
                )
        for mode in modes:
            if mode != "first_move":
                mode_results[mode] = evaluate_mode(
                    opponent, model, mode, team_pairs, seed,
                    max_concurrent_battles, showdown_port,
                )
        results[opponent] = [mode_results[mode] for mode in modes]

    return {
        "weights": str(weights.resolve()),
        "seed": seed,
        "opponents": list(opponents),
        "max_concurrent_battles": max_concurrent_battles,
        "results": results,
        "provenance": {
            "project_commit": project_revision,
            "showdown_commit": showdown_revision,
            "poke_env": "0.16.1",
        },
        "first_move_baselines": {
            "cache": str(baseline_cache.resolve()),
            "computed": computed_baselines,
            "reused": reused_baselines,
        },
        "note": (
            "Team selection is seeded and matched across modes. Showdown battle "
            "randomness is not guaranteed to be controlled by this seed."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=["typebot", "heuristic"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--battles", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--max-concurrent-battles", type=int, default=10)
    parser.add_argument("--baseline-cache", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument(
        "--showdown-port", type=int, default=DEFAULT_SHOWDOWN_PORT,
        help="Port of the local Showdown server (default 8000).",
    )
    args = parser.parse_args()
    if args.battles < 1:
        parser.error("--battles must be positive")
    if args.max_concurrent_battles < 1:
        parser.error("--max-concurrent-battles must be positive")
    if not args.weights.is_file():
        parser.error(f"checkpoint does not exist: {args.weights}")

    seed_all(args.seed)
    baseline_cache = args.baseline_cache or args.weights.parent / "first_move_baselines.json"
    report = evaluate_checkpoint(
        args.weights,
        tuple(args.opponents),
        tuple(args.modes),
        args.battles,
        args.seed,
        args.max_concurrent_battles,
        baseline_cache,
        args.showdown_port,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
