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
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from poke_env.environment import SinglesEnv
from poke_env.player import (
    MaxBasePowerPlayer,
    RandomPlayer,
    SimpleHeuristicsPlayer,
)
from poke_env.ps_client import AccountConfiguration

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pokemon_3v3_pool_ppo"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PACKAGE))

from features import bad_matchup, seed_all  # noqa: E402
import feature_greedy  # noqa: E402
from feature_greedy import FG_MODES, feature_greedy_action  # noqa: E402
from opponents import TypeAwarePlayer, typebot_order  # noqa: E402
from pool import sample_team, shuffled_move_orders  # noqa: E402
from ppo import PolicyModel, as_tensors, load_policy  # noqa: E402
from prototype_3v3 import (  # noqa: E402
    DEFAULT_SHOWDOWN_PORT, FORMAT, describe_action, make_env, reset_teams,
    step_safely,
)
from experiments.metrics import wilson_interval  # noqa: E402

POLICY_MODES = ("greedy", "sampled")
SCRIPTED_MODES = ("typebot", "heuristic", "random", "maxpower")
STATIC_MODES = ("first_move", *SCRIPTED_MODES, *FG_MODES)
MODES = (*POLICY_MODES, *STATIC_MODES)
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
        PACKAGE / "features.py",
        PACKAGE / "feature_greedy.py",
        PACKAGE / "opponents.py",
        PACKAGE / "ppo.py",
        PACKAGE / "prototype_3v3.py",
        ROOT / "experiments" / "metrics.py",
    ):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _working_tree_dirty(path: Path) -> bool | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(result.stdout.strip())


def _evaluation_account_configurations() -> tuple[
    AccountConfiguration, AccountConfiguration
]:
    return (
        AccountConfiguration(f"eval{uuid.uuid4().hex[:12]}", None),
        AccountConfiguration(f"eval{uuid.uuid4().hex[:12]}", None),
    )


def load_baseline_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": 1, "entries": {}}
    cache = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(cache, dict)
        or cache.get("schema_version") != 1
        or not isinstance(cache.get("entries"), dict)
    ):
        raise ValueError(f"Unsupported agent baseline cache: {path}")
    return cache


def _select_action(
    model: PolicyModel | None,
    observation: dict[str, Any],
    mode: str,
    sample_seed: int,
    battle: Any = None,
    scripted_player: Any = None,
) -> int:
    mask = np.asarray(observation["action_mask"], dtype=bool)
    legal_actions = np.flatnonzero(mask)
    if not legal_actions.size:
        raise ValueError("No legal actions in observation")
    if battle is not None and bool(getattr(battle, "wait", False)):
        return int(legal_actions[0])
    if mode == "first_move":
        legal_attacks = np.flatnonzero(mask[6:10])
        if legal_attacks.size:
            return int(legal_attacks[0] + 6)
        return int(legal_actions[0])

    if mode in FG_MODES:
        if legal_actions.size == 1:
            return int(legal_actions[0])
        return feature_greedy_action(observation, mode)

    if mode in SCRIPTED_MODES:
        if battle is None or scripted_player is None:
            raise ValueError(f"Mode {mode!r} requires a battle and scripted player")
        if legal_actions.size == 1:
            return int(legal_actions[0])
        order = (
            typebot_order(scripted_player, battle)
            if mode == "typebot"
            else scripted_player.choose_move(battle)
        )
        return int(SinglesEnv.order_to_action(order, battle))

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


def _make_scripted_player(mode: str) -> Any:
    player_type = {
        "typebot": TypeAwarePlayer,
        "heuristic": SimpleHeuristicsPlayer,
        "random": RandomPlayer,
        "maxpower": MaxBasePowerPlayer,
    }.get(mode)
    if player_type is None:
        raise ValueError(f"Unknown scripted action mode: {mode}")
    return player_type(battle_format=FORMAT, start_listening=False)


def _is_status_move(move: Any) -> bool:
    category = getattr(getattr(move, "category", None), "name", "")
    return category.upper() == "STATUS"


def _action_move(battle: Any, action: int) -> Any | None:
    if not 6 <= action < 10 or battle.active_pokemon is None:
        return None
    known_moves = list(battle.active_pokemon.moves.values())[:4]
    available_moves = battle.available_moves
    known_ids = {move.id for move in known_moves}
    action_moves = (
        available_moves
        if len(available_moves) == 1 and available_moves[0].id not in known_ids
        else known_moves
    )
    index = (action - 6) % 4
    return action_moves[index] if index < len(action_moves) else None


def evaluate_mode(
    opponent: str,
    model: PolicyModel | None,
    mode: str,
    team_pairs: list[tuple[tuple[str, str, str], tuple[str, str, str]]],
    seed: int,
    opponent_rng_seed: int,
    max_concurrent_battles: int,
    showdown_port: int = DEFAULT_SHOWDOWN_PORT,
    move_orders: list[dict[str, tuple[int, ...]]] | None = None,
) -> dict[str, Any]:
    """move_orders[i], if given, reorders our Pokemon's moves in team pairing i."""
    games = len(team_pairs)
    worker_count = min(max_concurrent_battles, games)
    random.seed(opponent_rng_seed)
    np.random.seed(opponent_rng_seed & 0xFFFFFFFF)
    # PokeEnv's SingleAgentWrapper supports one active battle per environment.
    # Run independent environments concurrently instead of changing poke-env internals.
    envs = [
        make_env(
            opponent,
            showdown_port,
            account_configurations=_evaluation_account_configurations(),
        )
        for _ in range(worker_count)
    ]
    scripted_players = [
        _make_scripted_player(mode) if mode in SCRIPTED_MODES else None
        for _ in range(worker_count)
    ]
    start = time.perf_counter()

    def run_worker(
        worker_index: int,
    ) -> tuple[Counter[str], Counter[str], list[dict[str, Any]]]:
        env = envs[worker_index]
        stats: Counter[str] = Counter()
        status_setup_moves: Counter[str] = Counter()
        battle_records: list[dict[str, Any]] = []
        for game_index in range(worker_index, games, worker_count):
            our_team, their_team = team_pairs[game_index]
            our_move_orders = move_orders[game_index] if move_orders else None
            # Passed only when used, so a normal evaluation calls reset_teams as before.
            extra = {"our_move_orders": our_move_orders} if our_move_orders else {}
            observation, _, _, _ = reset_teams(
                env, ours=our_team, theirs=their_team, **extra
            )
            decisions = 0
            action_summary: Counter[str] = Counter()
            wait_steps = 0
            slot0_legal = 0
            slot0_selected = 0
            voluntary_switches = 0
            forced_switches = 0
            bad_matchup_opportunities = 0
            bad_matchup_switches = 0
            battle_status_setup_moves: Counter[str] = Counter()
            cap_forfeit = False
            done = False
            while not done:
                action_seed = seed + game_index * 1_000_003 + decisions
                mask = np.asarray(observation["action_mask"], dtype=bool)
                battle = env.env.battle1
                waiting = bool(getattr(battle, "wait", False))
                action = _select_action(
                    model,
                    observation,
                    mode,
                    action_seed,
                    battle,
                    scripted_players[worker_index],
                )
                if not 0 <= action < len(mask) or not mask[action]:
                    raise RuntimeError(f"{mode} selected illegal action {action}")
                if waiting:
                    wait_steps += 1
                else:
                    action_summary[describe_action(battle, action)] += 1
                    slot0_legal += int(len(mask) > 6 and bool(mask[6]))
                    slot0_selected += int(action == 6)
                    has_legal_move = bool(np.any(mask[6:10]))
                    has_legal_switch = bool(np.any(mask[:6]))
                    if action < 6:
                        if has_legal_move:
                            voluntary_switches += 1
                        else:
                            forced_switches += 1
                    in_bad_matchup = bad_matchup(battle)
                    if in_bad_matchup and has_legal_move and has_legal_switch:
                        bad_matchup_opportunities += 1
                        bad_matchup_switches += int(action < 6)
                    move = _action_move(battle, action)
                    if move is not None and _is_status_move(move):
                        battle_status_setup_moves[move.id] += 1
                observation, _, done, forced_forfeit = step_safely(env, action)
                stats["cap_forfeits"] += forced_forfeit
                cap_forfeit = cap_forfeit or bool(forced_forfeit)
                if not waiting:
                    decisions += 1

            battle = env.env.battle1
            won = bool(battle.won)
            lost = bool(battle.lost)
            stats["wins"] += int(won)
            stats["ties"] += int(not won and not lost)
            stats["decisions"] += decisions
            team_pair_id = f"{seed}:{game_index:06d}"
            battle_records.append({
                "team_pair_id": team_pair_id,
                "team_pair_index": game_index,
                "team_seed": seed,
                "sampled_action_seed_base": seed + game_index * 1_000_003,
                "opponent_rng_seed": opponent_rng_seed,
                "opponent": opponent,
                "mode": mode,
                "agent_team": list(our_team),
                "opponent_team": list(their_team),
                "agent_move_orders": (
                    {name: list(order) for name, order in our_move_orders.items()}
                    if our_move_orders else None
                ),
                "winner": "agent" if won else "opponent" if lost else "tie",
                "turns": int(battle.turn),
                "decisions": decisions,
                "environment_steps": decisions + wait_steps,
                "wait_steps": wait_steps,
                "action_summary": dict(sorted(action_summary.items())),
                "slot0_legal_decisions": slot0_legal,
                "slot0_selected_decisions": slot0_selected,
                "slot0_selection_rate": (
                    slot0_selected / slot0_legal if slot0_legal else None
                ),
                "voluntary_switches": voluntary_switches,
                "forced_switches": forced_switches,
                "status_setup_move_counts": dict(
                    sorted(battle_status_setup_moves.items())
                ),
                "bad_matchup_opportunities": bad_matchup_opportunities,
                "bad_matchup_switches": bad_matchup_switches,
                "bad_matchup_switch_rate": (
                    bad_matchup_switches / bad_matchup_opportunities
                    if bad_matchup_opportunities else None
                ),
                "cap_forfeit": cap_forfeit,
            })
            status_setup_moves.update(battle_status_setup_moves)
        return stats, status_setup_moves, battle_records

    try:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            worker_results = list(executor.map(run_worker, range(worker_count)))
    finally:
        for env in envs:
            env.close()

    stats: Counter[str] = Counter()
    status_setup_moves: Counter[str] = Counter()
    battle_records = []
    for worker_stat, worker_moves, worker_records in worker_results:
        stats.update(worker_stat)
        status_setup_moves.update(worker_moves)
        battle_records.extend(worker_records)
    battle_records.sort(key=lambda result: result["team_pair_index"])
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
        "wait_steps": sum(
            record["wait_steps"] for record in battle_records
        ),
        "cap_forfeits": stats["cap_forfeits"],
        "status_setup_move_counts": dict(sorted(status_setup_moves.items())),
        "concurrent_battles": worker_count,
        "elapsed_seconds": round(elapsed, 2),
        "battle_records": battle_records,
    }


def write_battle_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")))
            stream.write("\n")


def evaluate_checkpoint(
    weights: Path | None,
    opponents: tuple[str, ...],
    modes: tuple[str, ...],
    games: int,
    seed: int,
    max_concurrent_battles: int,
    baseline_cache: Path,
    showdown_port: int = DEFAULT_SHOWDOWN_PORT,
    battle_records_path: Path | None = None,
    move_order_seed: int | None = None,
) -> dict[str, Any]:
    uses_policy = any(mode in POLICY_MODES for mode in modes)
    if uses_policy and weights is None:
        raise ValueError("A checkpoint is required for greedy or sampled modes.")
    if weights is not None and not weights.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {weights}")
    model = load_policy(weights) if uses_policy and weights is not None else None

    team_rng = random.Random(seed)
    team_pairs = [
        (sample_team(team_rng), sample_team(team_rng))
        for _ in range(games)
    ]
    # Move-order test: the same pairings, but each of our Pokemon has its moves
    # in a different order (every move in a new slot). Drawn from a separate RNG
    # so the team pairings stay identical to the unshuffled evaluation.
    move_orders = None
    if move_order_seed is not None:
        order_rng = random.Random(move_order_seed)
        move_orders = [shuffled_move_orders(order_rng, ours) for ours, _ in team_pairs]
    opponent_rng_seed = (seed ^ 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    project_revision = _git_revision(ROOT)
    showdown_revision = _git_revision(ROOT.parent / "pokemon-showdown")
    evaluation_fingerprint = _evaluation_fingerprint()
    cache_config = {
        "games": games,
        "seed": seed,
        "opponent_rng_seed": opponent_rng_seed,
        "max_concurrent_battles": max_concurrent_battles,
        "project_commit": project_revision,
        "evaluation_fingerprint": evaluation_fingerprint,
        "showdown_commit": showdown_revision,
        "poke_env": "0.16.1",
    }
    if move_order_seed is not None:  # absent otherwise, so existing cache keys still match
        cache_config["move_order_seed"] = move_order_seed
    cache_key = json.dumps(cache_config, sort_keys=True)
    cache = (
        load_baseline_cache(baseline_cache)
        if any(mode in STATIC_MODES for mode in modes)
        else {"schema_version": 1, "entries": {}}
    )
    entry = cache["entries"].setdefault(
        cache_key, {"config": cache_config, "opponents": {}}
    )
    cached_baselines = entry.setdefault("scripted_baselines", {})
    cached_battle_records = entry.setdefault("scripted_battle_records", {})
    computed_first_move: list[str] = []
    reused_first_move: list[str] = []
    computed_scripted: list[str] = []
    reused_scripted: list[str] = []
    results: dict[str, Any] = {}
    battle_records: list[dict[str, Any]] = []
    for opponent in opponents:
        mode_results: dict[str, dict[str, Any]] = {}
        for mode in modes:
            if mode in STATIC_MODES:
                baseline_key = f"{opponent}:{mode}"
                if (
                    baseline_key in cached_baselines
                    and baseline_key in cached_battle_records
                ):
                    mode_results[mode] = cached_baselines[baseline_key]
                    battle_records.extend(cached_battle_records[baseline_key])
                    if mode == "first_move":
                        reused_first_move.append(opponent)
                    else:
                        reused_scripted.append(baseline_key)
                    continue
                baseline = evaluate_mode(
                    opponent, None, mode, team_pairs, seed,
                    opponent_rng_seed,
                    max_concurrent_battles, showdown_port, move_orders,
                )
                baseline_records = baseline.pop("battle_records")
                mode_results[mode] = baseline
                cached_baselines[baseline_key] = baseline
                cached_battle_records[baseline_key] = baseline_records
                battle_records.extend(baseline_records)
                if mode == "first_move":
                    computed_first_move.append(opponent)
                else:
                    computed_scripted.append(baseline_key)
                baseline_cache.parent.mkdir(parents=True, exist_ok=True)
                baseline_cache.write_text(
                    json.dumps(cache, indent=2) + "\n", encoding="utf-8"
                )
            else:
                mode_result = evaluate_mode(
                    opponent, model, mode, team_pairs, seed,
                    opponent_rng_seed,
                    max_concurrent_battles, showdown_port, move_orders,
                )
                battle_records.extend(mode_result.pop("battle_records"))
                mode_results[mode] = mode_result
        results[opponent] = [mode_results[mode] for mode in modes]

    id_fields = {
        "weights": str(weights.resolve()) if weights is not None else None,
        "seed": seed,
        "opponent_rng_seed": opponent_rng_seed,
        "evaluation_fingerprint": cache_config["evaluation_fingerprint"],
        "games": games,
        "opponents": opponents,
        "modes": modes,
        "max_concurrent_battles": max_concurrent_battles,
    }
    if move_order_seed is not None:
        id_fields["move_order_seed"] = move_order_seed
    evaluation_id = hashlib.sha256(
        json.dumps(id_fields, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    for record in battle_records:
        record["evaluation_id"] = evaluation_id
        record["record_id"] = (
            f"{evaluation_id}:{record['team_pair_id']}:"
            f"{record['opponent']}:{record['mode']}"
        )
        record["weights"] = str(weights.resolve()) if weights is not None else None
    battle_records.sort(
        key=lambda result: (
            result["opponent"], result["mode"], result["team_pair_index"]
        )
    )
    if battle_records_path is not None:
        write_battle_records(battle_records_path, battle_records)

    return {
        "weights": str(weights.resolve()) if weights is not None else None,
        "seed": seed,
        "opponent_rng_seed": opponent_rng_seed,
        "seeds": {
            "team_selection": seed,
            "sampled_action_base": seed,
            "python_opponent_rng": opponent_rng_seed,
            "showdown_rng_controlled": False,
        },
        "opponents": list(opponents),
        "max_concurrent_battles": max_concurrent_battles,
        "move_order_shuffle": (
            None if move_order_seed is None else {
                "seed": move_order_seed,
                "scheme": "per team pairing, each of the agent's Pokemon gets a "
                          "random derangement of its four moves (no move keeps "
                          "its slot); the opponent's team is unchanged",
            }
        ),
        "results": results,
        "battle_records": {
            "schema_version": 1,
            "path": (
                str(battle_records_path.resolve())
                if battle_records_path is not None
                else None
            ),
            "records": len(battle_records),
            "team_pair_id_format": "<seed>:<zero-padded-pair-index>",
        },
        "provenance": {
            "project_commit": project_revision,
            "project_working_tree_dirty": _working_tree_dirty(ROOT),
            "showdown_commit": showdown_revision,
            "evaluation_fingerprint": evaluation_fingerprint,
            "poke_env": "0.16.1",
        },
        "first_move_baselines": {
            "cache": str(baseline_cache.resolve()),
            "computed": computed_first_move,
            "reused": reused_first_move,
        },
        "scripted_agent_baselines": {
            "computed": computed_scripted,
            "reused": reused_scripted,
        },
        "note": (
            "Team selection is seeded and matched across modes. Python opponent "
            "randomness is reseeded identically for each mode; concurrent battle "
            "scheduling can affect its draw order. Showdown battle randomness is "
            "not guaranteed to be controlled by this seed."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        help="Required for greedy/sampled modes; omit for bot-only comparisons.",
    )
    parser.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=["typebot", "heuristic"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--battles", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--max-concurrent-battles", type=int, default=10)
    parser.add_argument("--baseline-cache", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-battles-jsonl", type=Path)
    parser.add_argument(
        "--showdown-port", type=int, default=DEFAULT_SHOWDOWN_PORT,
        help="Port of the local Showdown server (default 8000).",
    )
    parser.add_argument(
        "--shuffle-moves-seed", type=int,
        help="Move-order test: give each of our Pokemon its moves in a new order "
             "(seeded; the team pairings are unchanged). Omit for a normal evaluation.",
    )
    args = parser.parse_args()
    if args.battles < 1:
        parser.error("--battles must be positive")
    if args.max_concurrent_battles < 1:
        parser.error("--max-concurrent-battles must be positive")
    if any(mode in POLICY_MODES for mode in args.modes) and args.weights is None:
        parser.error("--weights is required when using greedy or sampled modes")
    if args.weights is not None and not args.weights.is_file():
        parser.error(f"checkpoint does not exist: {args.weights}")

    seed_all(args.seed)
    output_parent = (
        args.output_json.parent
        if args.output_json is not None
        else Path.cwd()
    )
    weights_parent = args.weights.parent if args.weights is not None else output_parent
    baseline_cache = (
        args.baseline_cache or weights_parent / "agent_mode_baselines.json"
    )
    if args.output_battles_jsonl is not None:
        battle_records_path = args.output_battles_jsonl
    elif args.output_json is not None:
        battle_records_path = args.output_json.with_name(
            f"{args.output_json.stem}.battles.jsonl"
        )
    else:
        battle_records_path = weights_parent / (
            f"evaluation_{args.seed}_{time.time_ns()}.battles.jsonl"
        )
    report = evaluate_checkpoint(
        args.weights,
        tuple(args.opponents),
        tuple(args.modes),
        args.battles,
        args.seed,
        args.max_concurrent_battles,
        baseline_cache,
        args.showdown_port,
        battle_records_path,
        args.shuffle_moves_seed,
    )
    # Decisions on which the bot could have Terastallized (it never does), over
    # all opponents. Results reused from the baseline cache are not counted.
    report["feature_greedy_tera_legal_turns"] = dict(feature_greedy.TERA_LEGAL_TURNS)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
