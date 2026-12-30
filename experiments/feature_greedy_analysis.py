"""Compare the feature-greedy bots with the trained agents.

Rules are fixed in reports/feature_greedy_preregistration.md. Reads the four
evaluation files and the agents' saved final evaluations; needs no server:
    python experiments/feature_greedy_analysis.py
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.metrics import wilson_interval  # noqa: E402

RUNS = ROOT / "runs/experiments"
AGENTS = {
    "SCORER": "slot_20261208_165622",
    "SCORER-TB": "slot_typebot_20261218_144651",
    "FLAT": "shared_20261208_155856",
    "FLAT+CRITIC": "separate_20261218_144646",
}
SCORERS = ("SCORER-TB", "SCORER")
VARIANTS = ("fg_attack", "fg_switch")
MODES = (*VARIANTS, "typebot", "heuristic")
OPPONENTS = ("typebot", "heuristic")
AGENT_SEEDS = (42, 43, 44, 45, 46)
PAIRED_SEED = 2027
Z, T4 = 1.96, 2.78


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def gap_summary(agent_rates: list[float], bot_wins: int, bot_games: int) -> dict:
    """Agent mean minus bot, in points, with the normal and t intervals."""
    p = bot_wins / bot_games
    gap = statistics.mean(agent_rates) - p
    se = math.sqrt(statistics.variance(agent_rates) / len(agent_rates)
                   + p * (1 - p) / bot_games)
    return {"gap": 100 * gap,
            "ci": [100 * (gap - Z * se), 100 * (gap + Z * se)],
            "ci_t": [100 * (gap - T4 * se), 100 * (gap + T4 * se)]}


def outcome(gap: float, ci: list[float]) -> str:
    if abs(gap) < 3 or ci[0] <= 0 <= ci[1]:
        return "features carry most of the performance"
    if gap < 0:
        return "bot ahead"
    return ("agent ahead by 10 points or more" if gap >= 10
            else "agent ahead by 3-10 points")


def mcnemar(agent: dict[int, bool], bot: dict[int, bool]) -> tuple[int, int, float]:
    """(pairs only the agent won, pairs only the bot won, exact two-sided p)."""
    if agent.keys() != bot.keys():
        raise ValueError("Agent and bot did not play the same team pairs")
    only_agent = sum(agent[i] and not bot[i] for i in agent)
    only_bot = sum(bot[i] and not agent[i] for i in agent)
    n = only_agent + only_bot
    tail = sum(math.comb(n, k) for k in range(min(only_agent, only_bot) + 1)) / 2**n
    return only_agent, only_bot, min(1.0, 2 * tail)


def behaviour(records: list[dict]) -> dict:
    """The definitions behind the report's behaviour table (make_report_assets.py)."""
    def total(key):
        return sum(r[key] for r in records)

    moves = sum(n for r in records for name, n in r["action_summary"].items()
                if not name.startswith("SWITCH"))
    return {
        "slot0": total("slot0_selected_decisions") / total("slot0_legal_decisions"),
        "voluntary_switches": total("voluntary_switches") / total("decisions"),
        "leaves_bad_matchup": total("bad_matchup_switches") / total("bad_matchup_opportunities"),
        "status": sum(sum(r["status_setup_move_counts"].values()) for r in records) / moves,
        "turns": total("turns") / len(records),
    }


def wins(records: list[dict], opponent: str, mode: str) -> dict[int, bool]:
    return {r["team_pair_index"]: r["winner"] == "agent" for r in records
            if r["opponent"] == opponent and r["mode"] == mode}


def teams(records: list[dict]) -> dict[int, tuple]:
    return {r["team_pair_index"]: (tuple(r["agent_team"]), tuple(r["opponent_team"]))
            for r in records}


def analyse(folder: Path, seeds: list[int]) -> dict:
    bot = {s: read_jsonl(folder / f"eval_seed{s}.battles.jsonl") for s in seeds}
    reports = {s: json.loads((folder / f"eval_seed{s}.json").read_text()) for s in seeds}
    agents = {name: {s: [r for r in read_jsonl(
        RUNS / run / f"seed_{s}/evaluation_final.battles.jsonl") if r["mode"] == "greedy"]
        for s in AGENT_SEEDS} for name, run in AGENTS.items()}
    for by_seed in agents.values():
        for records in by_seed.values():
            if teams(records) != teams(bot[PAIRED_SEED]):
                raise ValueError("Team pairs differ from the agents' evaluation")

    result: dict = {"bots": {}, "agents": {}, "gaps": {}, "mcnemar": {}, "behaviour": {}}
    for mode in MODES:
        for opponent in OPPONENTS:
            per_seed = {s: sum(wins(bot[s], opponent, mode).values()) for s in seeds}
            games = sum(len(wins(bot[s], opponent, mode)) for s in seeds)
            won = sum(per_seed.values())
            result["bots"][f"{mode}:{opponent}"] = {
                "wins": won, "battles": games, "win_rate": won / games,
                "wilson_95": wilson_interval(won, games), "wins_per_seed": per_seed}
    for opponent in OPPONENTS:
        best = max(VARIANTS, key=lambda m: result["bots"][f"{m}:{opponent}"]["wins"])
        for name in AGENTS:
            rates = [statistics.mean(wins(agents[name][s], opponent, "greedy").values())
                     for s in AGENT_SEEDS]
            result["agents"][f"{name}:{opponent}"] = {
                "mean": statistics.mean(rates), "sd": statistics.stdev(rates), "seeds": rates}
            for variant in VARIANTS:
                row = result["bots"][f"{variant}:{opponent}"]
                gap = gap_summary(rates, row["wins"], row["battles"])
                paired_only = gap_summary(rates, row["wins_per_seed"][PAIRED_SEED], 500)
                gap.update(outcome=outcome(gap["gap"], gap["ci"]),
                           outcome_t=outcome(gap["gap"], gap["ci_t"]),
                           better_variant=variant == best,
                           seed_2027_gap=paired_only["gap"], seed_2027_ci=paired_only["ci"])
                result["gaps"][f"{name}:{variant}:{opponent}"] = gap
                result["mcnemar"][f"{name}:{variant}:{opponent}"] = {
                    s: mcnemar(wins(agents[name][s], opponent, "greedy"),
                               wins(bot[PAIRED_SEED], opponent, variant))
                    for s in AGENT_SEEDS}
    for mode in MODES:
        result["behaviour"][mode] = behaviour(
            [r for s in seeds for r in bot[s] if r["mode"] == mode])
    for name in AGENTS:
        result["behaviour"][name] = behaviour(
            [r for s in AGENT_SEEDS for r in agents[name][s]])
    # The Tera count lives in the evaluating process, so a seed that reused any
    # feature-greedy matchup from the cache has an incomplete count: leave it out.
    counted = [s for s in seeds if not any(
        key.endswith(VARIANTS) for key in reports[s]["scripted_agent_baselines"]["reused"])]
    result["tera_seeds"] = counted
    result["tera_legal_turns"] = {
        m: sum(reports[s]["feature_greedy_tera_legal_turns"].get(m, 0) for s in counted)
        for m in VARIANTS}
    result["decisions"] = {
        m: sum(r["decisions"] for s in counted for r in bot[s] if r["mode"] == m)
        for m in VARIANTS}
    result["cap_forfeits"] = sum(r["cap_forfeit"] for s in seeds for r in bot[s])
    return result


def interval(ci) -> str:
    return f"[{ci[0]:+.1f}, {ci[1]:+.1f}]"


def render(result: dict) -> str:
    lines = ["| Agent | vs typebot | vs heuristic |", "| --- | --- | --- |"]
    for name in AGENTS:
        cells = [result["agents"][f"{name}:{o}"] for o in OPPONENTS]
        lines.append(f"| {name} (5 seeds) | " + " | ".join(
            f"{100 * c['mean']:.1f} (sd {100 * c['sd']:.1f})" for c in cells) + " |")
    for mode in MODES:
        cells = [result["bots"][f"{mode}:{o}"] for o in OPPONENTS]
        lines.append(f"| {mode} (n={cells[0]['battles']}) | " + " | ".join(
            f"{100 * c['win_rate']:.1f} [{100 * c['wilson_95'][0]:.1f}, "
            f"{100 * c['wilson_95'][1]:.1f}]" for c in cells) + " |")
    lines += ["", "| Gap (agent - bot, points) | 95% CI | t interval | outcome | "
              "seed 2027 only | McNemar p per agent seed |",
              "| --- | --- | --- | --- | --- | --- |"]
    for opponent in reversed(OPPONENTS):
        for name in SCORERS:
            for variant in VARIANTS:
                key = f"{name}:{variant}:{opponent}"
                g = result["gaps"][key]
                ps = ", ".join(f"{p:.3f}" for _, _, p in result["mcnemar"][key].values())
                lines.append(
                    f"| {name} - {variant} vs {opponent}{' (better variant)' if g['better_variant'] else ''}: "
                    f"{g['gap']:+.1f} | {interval(g['ci'])} | {interval(g['ci_t'])} | {g['outcome']} | "
                    f"{g['seed_2027_gap']:+.1f} {interval(g['seed_2027_ci'])} | {ps} |")
    lines += ["", "| Player | slot-0 | vol. switches | leaves bad matchup | status/set-up | turns |",
              "| --- | --- | --- | --- | --- | --- |"]
    for name, b in result["behaviour"].items():
        lines.append(f"| {name} | {b['slot0']:.0%} | {b['voluntary_switches']:.1%} | "
                     f"{b['leaves_bad_matchup']:.0%} | {b['status']:.1%} | {b['turns']:.1f} |")
    lines += ["", f"Tera legal (decisions, pairing seeds {result['tera_seeds']}): " + ", ".join(
        f"{m} {n} of {result['decisions'][m]}" for m, n in result["tera_legal_turns"].items()),
        f"Turn-cap forfeits: {result['cap_forfeits']}"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RUNS / "feature_greedy")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2027, 2028, 2029, 2030])
    args = parser.parse_args()
    if PAIRED_SEED not in args.seeds:
        parser.error(f"--seeds must include {PAIRED_SEED}, the agents' pairing seed")
    result = analyse(args.folder, args.seeds)
    (args.folder / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    text = render(result)
    (args.folder / "analysis.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
