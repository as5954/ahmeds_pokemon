"""Build the report's tables and figures from finished experiment runs.

Reads the run folders written by run_scale.py (one per condition) and the
baseline folder written by run_baselines.py, and writes to --output
(default reports/analysis):

  summary.md                every table, with the research question it answers
  *.csv                     the same numbers, for plotting elsewhere
  fig_*.png / fig_*.pdf     figures sized for the report template
                            (needs matplotlib; tables are written without it)

Conditions are found automatically as the newest folder in runs/experiments
named <condition>_<YYYYmmdd>_<HHMMSS> (the RUN_NAME used by cluster_run.sh):

  shared        flat output head, shared actor-critic          (RQ1, RQ2)
  separate      flat output head, separate critic              (RQ2)
  slot          per-action scorer, separate critic             (RQ1-RQ4)
  slot_typebot  slot, trained only against typebot             (RQ4)
  v1            shared with the old features and legacy reward (motivation)

Override or add folders with --run CONDITION=PATH (repeatable; seeds from
several folders of one condition are merged).

All final evaluations use the same 500 seeded team pairings, so comparisons
are paired by team pairing: the 95% interval for a difference resamples
pairings (bootstrap). Training seeds are few, so every table also lists each
seed; state both in the report.

    python experiments/report_analysis.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.metrics import wilson_interval  # noqa: E402

# Fixed condition -> colour mapping (validated categorical palette, slots 1-5 in
# this order), so a condition keeps its colour whichever conditions are present.
CONDITIONS = ("shared", "slot", "separate", "slot_typebot", "v1")
LABELS = {
    "shared": "Flat head (shared)",
    "slot": "Action scorer (slot)",
    "separate": "Flat head + separate critic",
    "slot_typebot": "Slot, typebot-only training",
    "v1": "Flat v1 (old features, legacy reward)",
}
COLOURS = {
    "shared": "#257de0", "slot": "#f47230", "separate": "#00b894",
    "slot_typebot": "#f2a600", "v1": "#ee7fac",
}
MARKERS = {"shared": "o", "slot": "s", "separate": "^", "slot_typebot": "D", "v1": "v"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

OPPONENTS = ("typebot", "heuristic")
OPPONENT_LABELS = {"typebot": "vs type-aware bot (in training)",
                   "heuristic": "vs heuristic bot (never trained against)"}
SCRIPTED_AGENTS = ("random", "first_move", "maxpower", "typebot", "heuristic")
SCRIPTED_LABELS = {"random": "Random legal action", "first_move": "Always first move",
                   "maxpower": "Highest base power", "typebot": "Type-aware bot",
                   "heuristic": "Heuristic bot"}
TRAINING_OPPONENTS = ("random", "maxpower", "typebot")

# (A, B, research question): the difference reported is A - B.
COMPARISONS = (
    ("slot", "shared", "RQ1: action scorer vs flat head"),
    ("separate", "shared", "RQ2: does a separate critic alone help?"),
    ("slot", "separate", "RQ2: does the action scorer help beyond the critic?"),
    ("slot_typebot", "slot", "RQ4: typebot-only training vs curriculum"),
    ("shared", "v1", "Motivation: new features and reward vs original v1"),
)
# Settings that may legitimately differ between runs of one comparison.
UNCONTROLLED_KEYS = {"command", "output", "resume", "seed", "showdown_port",
                     "eval_every", "eval_battles", "skip_evaluation",
                     "time_limit_seconds", "checkpoint_interval_seconds"}
RUN_NAME = re.compile(r"^(?P<condition>.+)_(\d{8})_(\d{6})$")
CHECKPOINT_EVAL = re.compile(r"^evaluation_(\d+)decisions\.json$")
BOOTSTRAP_SAMPLES = 10_000


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def evaluation_counts(data: dict[str, Any]) -> dict[tuple[str, str], tuple[int, int]]:
    """{(opponent, mode): (wins, battles)} from an evaluate.py JSON."""
    counts = {}
    for opponent, results in data.get("results", {}).items():
        for result in results:
            counts[(opponent, result["mode"])] = (int(result["wins"]), int(result["battles"]))
    return counts


@dataclass
class SeedRun:
    condition: str
    seed: int
    folder: Path

    @cached_property
    def config(self) -> dict[str, Any]:
        path = self.folder / "run_config.json"
        return read_json(path) if path.exists() else {}

    @property
    def settings(self) -> dict[str, Any]:
        settings = dict(self.config.get("args", {}))
        if "state_features" in self.config:
            settings["state_features"] = self.config["state_features"]
        return settings

    @cached_property
    def final(self) -> dict[tuple[str, str], tuple[int, int]] | None:
        path = self.folder / "evaluation_final.json"
        return evaluation_counts(read_json(path)) if path.exists() else None

    @cached_property
    def final_records(self) -> list[dict[str, Any]]:
        path = self.folder / "evaluation_final.battles.jsonl"
        return read_jsonl(path) if path.exists() else []

    @cached_property
    def curve(self) -> dict[tuple[str, str], list[tuple[int, int, int]]]:
        """{(opponent, mode): [(decisions, wins, battles), ...]} sorted by decisions."""
        points: dict[tuple[str, str], list[tuple[int, int, int]]] = defaultdict(list)
        for path in self.folder.glob("evaluation_*decisions.json"):
            match = CHECKPOINT_EVAL.match(path.name)
            if not match:
                continue
            for key, (wins, battles) in evaluation_counts(read_json(path)).items():
                points[key].append((int(match.group(1)), wins, battles))
        return {key: sorted(value) for key, value in points.items()}

    @cached_property
    def metrics(self) -> list[dict[str, float]]:
        path = self.folder / "training_metrics.csv"
        if not path.exists():
            return []
        rows = []
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    rows.append({key: float(row[key]) for key in (
                        "steps", "ppo_entropy", "ppo_explained_variance",
                        "ppo_value_loss", "ppo_approx_kl", "ppo_clip_fraction")})
                except (KeyError, ValueError):
                    continue
        return sorted(rows, key=lambda row: row["steps"])

    @cached_property
    def episodes(self) -> list[tuple[int, str, bool]]:
        path = self.folder / "training_episodes.jsonl"
        if not path.exists():
            return []
        return [(int(r["steps"]), r.get("opponent_mode", "?"), bool(r.get("won")))
                for r in read_jsonl(path)]

    @property
    def decisions(self) -> int:
        points = [p[0] for values in self.curve.values() for p in values]
        return max(points, default=0)


@dataclass
class Condition:
    name: str
    seeds: dict[int, SeedRun] = field(default_factory=dict)

    @property
    def finished(self) -> list[SeedRun]:
        return [run for _, run in sorted(self.seeds.items()) if run.final is not None]

    @property
    def all_runs(self) -> list[SeedRun]:
        return [run for _, run in sorted(self.seeds.items())]


def discover(runs_root: Path, overrides: list[str]) -> dict[str, Condition]:
    folders: dict[str, list[Path]] = defaultdict(list)
    newest: dict[str, Path] = {}
    if runs_root.is_dir():
        for folder in sorted(runs_root.iterdir()):
            match = RUN_NAME.match(folder.name)
            if folder.is_dir() and match and match.group("condition") in CONDITIONS:
                newest[match.group("condition")] = folder  # sorted: newest wins
    for condition, folder in newest.items():
        folders[condition].append(folder)
    explicit: dict[str, list[Path]] = defaultdict(list)
    for item in overrides:
        name, _, path = item.partition("=")
        if name not in CONDITIONS or not path:
            raise SystemExit(f"--run expects CONDITION=PATH with CONDITION in {CONDITIONS}")
        explicit[name].append(Path(path))
    folders.update(explicit)

    conditions: dict[str, Condition] = {}
    for name in CONDITIONS:
        condition = Condition(name)
        for folder in folders.get(name, []):
            for seed_folder in sorted(folder.glob("seed_*")):
                try:
                    seed = int(seed_folder.name.removeprefix("seed_"))
                except ValueError:
                    continue
                if seed in condition.seeds:
                    print(f"note: {name} seed {seed} found again in {folder}; using it")
                condition.seeds[seed] = SeedRun(name, seed, seed_folder)
        if condition.seeds:
            conditions[name] = condition
    return conditions


@dataclass
class Baselines:
    scripted: dict[str, dict[tuple[str, str], tuple[int, int]]]
    scripted_records: dict[str, list[dict[str, Any]]]
    untrained: dict[str, dict[int, dict[tuple[str, str], tuple[int, int]]]]


def load_baselines(folder: Path | None) -> Baselines:
    scripted, records, untrained = {}, {}, defaultdict(dict)
    if folder and folder.is_dir():
        for agent in SCRIPTED_AGENTS:
            path = folder / f"scripted_{agent}.json"
            if path.exists():
                scripted[agent] = evaluation_counts(read_json(path))
                battles = folder / f"scripted_{agent}.battles.jsonl"
                records[agent] = read_jsonl(battles) if battles.exists() else []
        for path in folder.glob("untrained_*_seed*.json"):
            match = re.match(r"^untrained_(.+)_seed(\d+)\.json$", path.name)
            if match:
                untrained[match.group(1)][int(match.group(2))] = evaluation_counts(read_json(path))
    return Baselines(scripted, records, dict(untrained))


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

def won(record: dict[str, Any]) -> float:
    """1.0 if the agent won this evaluation battle (ties and losses are 0)."""
    return float(record.get("winner") == "agent")


def rate(wins: int, battles: int) -> float:
    return wins / battles if battles else math.nan


def newcombe_difference(w1: int, n1: int, w2: int, n2: int) -> tuple[float, float]:
    """95% interval for p1 - p2 from two Wilson intervals (Newcombe's method 10)."""
    p1, p2 = w1 / n1, w2 / n2
    l1, u1 = wilson_interval(w1, n1)
    l2, u2 = wilson_interval(w2, n2)
    diff = p1 - p2
    return (diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
            diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def per_pairing_wins(runs: Iterable[SeedRun], opponent: str, mode: str = "greedy") -> np.ndarray | None:
    """Win rate per team pairing, averaged over seeds (index = team_pair_index)."""
    tables = []
    for run in runs:
        wins = {r["team_pair_index"]: won(r)
                for r in run.final_records if r["opponent"] == opponent and r["mode"] == mode}
        if wins:
            tables.append(wins)
    if not tables:
        return None
    common = sorted(set.intersection(*(set(t) for t in tables)))
    return np.array([[t[i] for i in common] for t in tables]).mean(axis=0)


def paired_bootstrap(differences: np.ndarray, seed: int = 2027) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(differences), size=(BOOTSTRAP_SAMPLES, len(differences)))
    means = differences[samples].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def smoothed_threshold(points: list[tuple[int, int, int]], threshold: float, window: int = 3) -> int | None:
    """First checkpoint where the mean of the last `window` checkpoint win rates reaches threshold."""
    rates = [rate(w, n) for _, w, n in points]
    for index in range(window - 1, len(points)):
        if np.mean(rates[index - window + 1:index + 1]) >= threshold:
            return points[index][0]
    return None


def slope_per_100k(points: list[tuple[int, int, int]]) -> float:
    if len(points) < 3:
        return math.nan
    x = np.array([p[0] for p in points], dtype=float) / 100_000
    y = np.array([rate(p[1], p[2]) for p in points])
    return float(np.polyfit(x, y, 1)[0])


def pct(value: float | None, digits: int = 1) -> str:
    return "–" if value is None or math.isnan(value) else f"{100 * value:.{digits}f}%"


def points_(value: float, digits: int = 1) -> str:
    return "–" if math.isnan(value) else f"{100 * value:+.{digits}f}"


def ci_text(low: float, high: float) -> str:
    return f"[{100 * low:+.1f}, {100 * high:+.1f}]"


def decisions_text(value: int | None) -> str:
    return "not reached" if value is None else f"{value // 1000}k"


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------

class Report:
    def __init__(self, output: Path):
        self.output = output
        self.sections: list[str] = []

    def section(self, title: str, purpose: str, lines: list[str]) -> None:
        self.sections.append(f"## {title}\n\n*{purpose}*\n\n" + "\n".join(lines) + "\n")

    def csv(self, name: str, header: list[str], rows: list[list[Any]]) -> None:
        with (self.output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    def write(self, preamble: str) -> Path:
        path = self.output / "summary.md"
        path.write_text(preamble + "\n" + "\n".join(self.sections), encoding="utf-8")
        return path


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def configuration_table(report: Report, conditions: dict[str, Condition]) -> None:
    rows, csv_rows, warnings = [], [], []
    for name, condition in conditions.items():
        runs = condition.all_runs
        settings = runs[0].settings
        hours = []
        for run in runs:
            manifest = run.folder / "checkpoint_manifest.jsonl"
            if manifest.exists():
                last = read_jsonl(manifest)[-1]
                hours.append(last.get("training_seconds", 0) / 3600)
        row = [LABELS[name], settings.get("architecture", "?"), settings.get("reward", "?"),
               "old" if settings.get("legacy_features") else "full",
               settings.get("opponent", "?"),
               ", ".join(f"{run.seed}{'' if run.final else '*'}" for run in runs),
               f"{min(run.decisions for run in runs) // 1000}k",
               f"{np.mean(hours):.1f} h" if hours else "–"]
        rows.append(row)
        csv_rows.append([name, *row[1:]])
        for run in runs[1:]:
            differing = sorted(key for key in set(settings) | set(run.settings)
                               if key not in UNCONTROLLED_KEYS
                               and settings.get(key) != run.settings.get(key))
            if differing:
                warnings.append(f"- **{name}**: seed {run.seed} differs from seed {runs[0].seed} in {differing}")
    for a, b, question in COMPARISONS:
        if a in conditions and b in conditions:
            sa, sb = conditions[a].all_runs[0].settings, conditions[b].all_runs[0].settings
            differing = sorted(key for key in set(sa) | set(sb)
                               if key not in UNCONTROLLED_KEYS and sa.get(key) != sb.get(key))
            warnings.append(f"- {question}: `{a}` and `{b}` differ only in {differing or 'nothing'}")
    report.csv("configurations.csv", ["condition", "architecture", "reward", "features",
                                      "training_opponent", "seeds", "min_decisions",
                                      "mean_training_hours"], csv_rows)
    report.section(
        "Table 0: conditions and controlled variables",
        "Method section: what each run changed. Every comparison should differ only in the "
        "setting its research question is about. * = seed has no final evaluation yet.",
        table(["Condition", "Network", "Reward", "Features", "Training opponent", "Seeds",
               "Decisions", "Training time"], rows) + ["", "Settings that differ:", ""] + warnings)


def final_table(report: Report, conditions: dict[str, Condition], baselines: Baselines) -> None:
    rows, csv_rows = [], []
    for name, condition in conditions.items():
        runs = condition.finished
        if not runs:
            continue
        for mode in ("greedy", "sampled"):
            cells = [LABELS[name], mode]
            for opponent in OPPONENTS:
                per_seed = [run.final.get((opponent, mode)) for run in runs]
                per_seed = [c for c in per_seed if c]
                if not per_seed:
                    cells += ["–", "–"]
                    continue
                wins, battles = sum(c[0] for c in per_seed), sum(c[1] for c in per_seed)
                low, high = wilson_interval(wins, battles)
                seed_text = " / ".join(pct(rate(*c), 1) for c in per_seed)
                cells += [f"**{pct(rate(wins, battles))}** [{pct(low, 0)}, {pct(high, 0)}]", seed_text]
                for run, counts in zip(runs, per_seed):
                    csv_rows.append([name, run.seed, mode, opponent, counts[0], counts[1],
                                     rate(*counts), *wilson_interval(*counts)])
            rows.append(cells)
    first_move = None
    for condition in conditions.values():
        for run in condition.finished:
            first_move = first_move or {o: run.final.get((o, "first_move")) for o in OPPONENTS}
    for agent in SCRIPTED_AGENTS:
        counts = baselines.scripted.get(agent, {})
        if agent == "first_move" and not counts and first_move:
            counts = {(o, "first_move"): c for o, c in first_move.items() if c}
        cells = [f"*Baseline: {SCRIPTED_LABELS[agent]}*", "–"]
        found = False
        for opponent in OPPONENTS:
            c = counts.get((opponent, agent))
            if c:
                found = True
                low, high = wilson_interval(*c)
                cells += [f"{pct(rate(*c))} [{pct(low, 0)}, {pct(high, 0)}]", ""]
                csv_rows.append([f"baseline_{agent}", "", agent, opponent, c[0], c[1], rate(*c), low, high])
            else:
                cells += ["*not run*", ""]
        if found or agent == "random":
            rows.append(cells)
    report.csv("final_results.csv", ["condition", "seed", "mode", "opponent", "wins", "battles",
                                     "win_rate", "wilson_low", "wilson_high"], csv_rows)
    header = ["Agent", "Mode"]
    for opponent in OPPONENTS:
        header += [f"{OPPONENT_LABELS[opponent]}: pooled [95% CI]", "per seed"]
    lines = table(header, rows)
    if "random" not in baselines.scripted:
        lines += ["", "**Missing:** the random-agent baseline (the spec's FAQ requires beating it). "
                      "Run `experiments/run_baselines.py`."]
    report.section("Table 1: final win rates against both opponents",
                   "Results section, main table. 500 battles per seed and opponent on the same "
                   "team pairings; pooled over seeds with a Wilson 95% interval.", lines)


def comparison_table(report: Report, conditions: dict[str, Condition]) -> None:
    rows, csv_rows = [], []
    for a, b, question in COMPARISONS:
        if a not in conditions or b not in conditions:
            rows.append([question, "–", "–", "–", "–", f"needs `{a}` and `{b}` runs"])
            continue
        runs_a, runs_b = conditions[a].finished, conditions[b].finished
        for opponent in OPPONENTS:
            wins_a = per_pairing_wins(runs_a, opponent)
            wins_b = per_pairing_wins(runs_b, opponent)
            if wins_a is None or wins_b is None or len(wins_a) != len(wins_b):
                continue
            diff = wins_a - wins_b
            low, high = paired_bootstrap(diff)
            seeds_a = sorted(rate(*r.final[(opponent, "greedy")]) for r in runs_a)
            seeds_b = sorted(rate(*r.final[(opponent, "greedy")]) for r in runs_b)
            if seeds_a[0] > seeds_b[-1]:
                separation = f"all {len(seeds_a)} {a} seeds above all {len(seeds_b)} {b} seeds"
            elif seeds_a[-1] < seeds_b[0]:
                separation = f"all {a} seeds below all {b} seeds"
            else:
                separation = "seed ranges overlap"
            rows.append([question, opponent, pct(wins_a.mean()), pct(wins_b.mean()),
                         f"**{points_(diff.mean())}** {ci_text(low, high)}", separation])
            csv_rows.append([a, b, opponent, wins_a.mean(), wins_b.mean(), diff.mean(), low, high,
                             len(seeds_a), len(seeds_b), separation])
    report.csv("comparisons.csv", ["a", "b", "opponent", "a_win_rate", "b_win_rate",
                                   "difference", "ci_low", "ci_high", "a_seeds", "b_seeds",
                                   "seed_separation"], csv_rows)
    report.section(
        "Table 2: answers to the research questions (final greedy win rate, A − B)",
        "Results section. Difference in percentage points; the 95% interval resamples the "
        "500 shared team pairings (paired bootstrap). It covers evaluation noise, not "
        "variation between training seeds: read it together with the seed column.",
        table(["Question", "Opponent", "A", "B", "A − B [95% CI]", "Training seeds"], rows))


def learning_speed_table(report: Report, conditions: dict[str, Condition], threshold: float) -> None:
    rows, csv_rows = [], []
    for name, condition in conditions.items():
        for opponent in OPPONENTS:
            reach, auc, plateau, slope = [], [], [], []
            for run in condition.all_runs:
                points = run.curve.get((opponent, "greedy"), [])
                if not points:
                    continue
                reached = smoothed_threshold(points, threshold)
                second_half = [p for p in points if p[0] > points[-1][0] / 2]
                values = (reached, float(np.mean([rate(w, n) for _, w, n in points])),
                          rate(sum(p[1] for p in second_half), sum(p[2] for p in second_half)),
                          slope_per_100k(second_half))
                reach.append(values[0]); auc.append(values[1])
                plateau.append(values[2]); slope.append(values[3])
                csv_rows.append([name, run.seed, opponent, values[0] or "", *values[1:],
                                 points[-1][0]])
            if reach:
                rows.append([LABELS[name], opponent,
                             " / ".join(decisions_text(r) for r in reach),
                             " / ".join(pct(a) for a in auc),
                             " / ".join(pct(p) for p in plateau),
                             " / ".join(points_(s) for s in slope)])
    report.csv("learning_speed.csv", ["condition", "seed", "opponent", "decisions_to_threshold",
                                      "mean_win_rate_over_training", "second_half_win_rate",
                                      "second_half_slope_per_100k", "last_checkpoint"], csv_rows)
    report.section(
        f"Table 3: learning speed and plateau (greedy checkpoint evaluations, per seed)",
        f"Results section, 'how quickly'. Decisions until the mean of three consecutive "
        f"checkpoints first reaches {threshold:.0%}; the mean over all checkpoints (area under "
        f"the learning curve); the win rate over the second half of training and its slope "
        f"(points per 100k decisions; about 0 means a plateau). Each checkpoint is 100 battles.",
        table(["Condition", "Opponent", f"Decisions to {threshold:.0%}", "Mean over training",
               "Second-half win rate", "Second-half slope"], rows))


def generalisation_table(report: Report, conditions: dict[str, Condition]) -> None:
    rows, csv_rows = [], []
    for name, condition in conditions.items():
        runs = condition.finished
        typebot = per_pairing_wins(runs, "typebot")
        heuristic = per_pairing_wins(runs, "heuristic")
        if typebot is None or heuristic is None or len(typebot) != len(heuristic):
            continue
        diff = heuristic - typebot
        low, high = paired_bootstrap(diff)
        seeds = " / ".join(points_(rate(*r.final[("heuristic", "greedy")])
                                  - rate(*r.final[("typebot", "greedy")])) for r in runs)
        rows.append([LABELS[name], pct(typebot.mean()), pct(heuristic.mean()),
                     f"**{points_(diff.mean())}** {ci_text(low, high)}", seeds])
        csv_rows.append([name, typebot.mean(), heuristic.mean(), diff.mean(), low, high])
    report.csv("generalisation.csv", ["condition", "vs_typebot", "vs_heuristic", "gap",
                                      "ci_low", "ci_high"], csv_rows)
    report.section(
        "Table 4: generalisation to the unseen opponent (RQ3)",
        "Results section. Heuristic minus typebot win rate on the same team pairings. "
        "Clearly negative = the agent exploits its training opponent; near 0 = it generalises.",
        table(["Condition", "vs typebot", "vs heuristic", "Gap [95% CI]", "Gap per seed"], rows))


def behaviour_table(report: Report, conditions: dict[str, Condition], baselines: Baselines) -> None:
    def summarise(records: list[dict[str, Any]]) -> dict[str, float]:
        decisions = sum(r["decisions"] for r in records)
        moves: Counter[str] = Counter()
        for r in records:
            moves.update({k: v for k, v in r.get("action_summary", {}).items()
                          if not k.startswith("SWITCH")})
        move_total = sum(moves.values()) or 1
        return {
            "slot0": sum(r["slot0_selected_decisions"] for r in records)
                     / max(1, sum(r["slot0_legal_decisions"] for r in records)),
            "voluntary": sum(r["voluntary_switches"] for r in records) / max(1, decisions),
            "bad_matchup": sum(r["bad_matchup_switches"] for r in records)
                           / max(1, sum(r["bad_matchup_opportunities"] for r in records)),
            "distinct": float(len(moves)),
            "top_move": max(moves.values(), default=0) / move_total,
            "status": sum(sum(r.get("status_setup_move_counts", {}).values()) for r in records)
                      / move_total,
            "turns": float(np.mean([r["turns"] for r in records])),
        }

    keys = ("slot0", "voluntary", "bad_matchup", "distinct", "top_move", "status", "turns")
    rows, csv_rows = [], []

    def add(label: str, name: str, groups: list[list[dict[str, Any]]], seeds: list[Any]) -> None:
        stats = [summarise(g) for g in groups if g]
        if not stats:
            return
        cells = [label]
        for key in keys:
            values = [s[key] for s in stats]
            if key in ("distinct", "turns"):
                cells.append(" / ".join(f"{v:.0f}" if key == "distinct" else f"{v:.1f}" for v in values))
            else:
                cells.append(" / ".join(pct(v, 0) for v in values))
        rows.append(cells)
        for seed, s in zip(seeds, stats):
            csv_rows.append([name, seed, *(s[k] for k in keys)])

    for name, condition in conditions.items():
        runs = condition.finished
        add(LABELS[name], name,
            [[r for r in run.final_records if r["mode"] == "greedy"] for run in runs],
            [run.seed for run in runs])
    for agent in ("random", "typebot", "heuristic"):
        records = baselines.scripted_records.get(agent, [])
        add(f"*{SCRIPTED_LABELS[agent]}*", f"baseline_{agent}", [records], [""])
    report.csv("behaviour.csv", ["condition", "seed", *keys], csv_rows)
    report.section(
        "Table 5: what the agents learned to do (final evaluation, greedy, both opponents, per seed)",
        "Results or Discussion: behaviour behind the win rates. Slot-0 = how often move slot 0 "
        "was chosen when legal (the old flat policy's failure); voluntary switches per decision; "
        "share of bad matchups the agent switched out of; distinct moves used; most-used move's "
        "share of all moves; status or set-up moves' share; turns per battle.",
        table(["Agent", "Slot-0 rate", "Voluntary switches", "Switched out of bad matchup",
               "Distinct moves", "Top move share", "Status/set-up share", "Turns"], rows))


def training_dynamics_table(report: Report, conditions: dict[str, Condition]) -> None:
    rows, csv_rows = [], []
    for name, condition in conditions.items():
        cells = [LABELS[name]]
        per_seed = []
        for run in condition.all_runs:
            if not run.metrics:
                continue
            end = run.metrics[-1]["steps"]
            last = [m for m in run.metrics if m["steps"] > 0.75 * end]
            per_seed.append({k: float(np.mean([m[k] for m in last])) for k in (
                "ppo_entropy", "ppo_explained_variance", "ppo_value_loss", "ppo_approx_kl")})
            csv_rows.extend([name, run.seed, *(m[k] for k in (
                "steps", "ppo_entropy", "ppo_explained_variance", "ppo_value_loss",
                "ppo_approx_kl", "ppo_clip_fraction"))] for m in run.metrics)
        if not per_seed:
            continue
        for key in ("ppo_entropy", "ppo_explained_variance", "ppo_value_loss", "ppo_approx_kl"):
            cells.append(" / ".join(f"{s[key]:.3f}" for s in per_seed))
        windows = []
        for opponent in TRAINING_OPPONENTS:
            texts = []
            for run in condition.all_runs:
                if not run.episodes:
                    continue
                end = run.episodes[-1][0]
                last = [won for steps, mode, won in run.episodes
                        if mode == opponent and steps > end - 100_000]
                texts.append(pct(float(np.mean(last)), 0) if last else "–")
            windows.append(" / ".join(texts))
        rows.append(cells + windows)
    report.csv("training_dynamics.csv", ["condition", "seed", "decisions", "entropy",
                                         "explained_variance", "value_loss", "approx_kl",
                                         "clip_fraction"], csv_rows)
    report.section(
        "Table 6: training dynamics at the end of training (last quarter, per seed)",
        "Discussion: why the conditions differ (RQ2) and why learning levels off (RQ4). "
        "Explained variance = how much of the return the critic predicts (1 is perfect); "
        "entropy = how random the policy still is. Last three columns: training win rate in "
        "the last 100k decisions against each training opponent ('–' = not in its training mix).",
        table(["Condition", "Policy entropy", "Critic explained variance", "Value loss",
               "Approx. KL", "Train vs random", "Train vs maxpower", "Train vs typebot"], rows))


def matchup_table(report: Report, conditions: dict[str, Condition], baselines: Baselines) -> None:
    rows, csv_rows = [], []
    for opponent in OPPONENTS:
        attempts: dict[int, list[float]] = defaultdict(list)
        best: dict[int, list[float]] = defaultdict(list)
        sources = 0
        for name, condition in conditions.items():
            for run in condition.finished:
                for r in run.final_records:
                    if r["opponent"] == opponent and r["mode"] in ("greedy", "sampled"):
                        attempts[r["team_pair_index"]].append(won(r))
                        if name == "slot" and r["mode"] == "greedy":
                            best[r["team_pair_index"]].append(won(r))
                sources += 1
        for agent, records in baselines.scripted_records.items():
            for r in records:
                if r["opponent"] == opponent:
                    attempts[r["team_pair_index"]].append(won(r))
        if not attempts:
            continue
        per_pair = [np.mean(v) for v in attempts.values()]
        never = sum(1 for v in attempts.values() if max(v) == 0) / len(attempts)
        always = sum(1 for v in attempts.values() if min(v) == 1) / len(attempts)
        slot_always = (sum(1 for v in best.values() if min(v) == 1) / len(best)) if best else math.nan
        slot_never = (sum(1 for v in best.values() if max(v) == 0) / len(best)) if best else math.nan
        n_attempts = int(np.median([len(v) for v in attempts.values()]))
        rows.append([opponent, f"{len(attempts)}", f"{n_attempts}", pct(never), pct(always),
                     pct(slot_never), pct(slot_always)])
        csv_rows.append([opponent, len(attempts), n_attempts, never, always, slot_never,
                         slot_always, float(np.mean(per_pair))])
    report.csv("matchups.csv", ["opponent", "team_pairings", "attempts_per_pairing",
                                "never_won", "always_won", "slot_never_won", "slot_always_won",
                                "mean_win_rate"], csv_rows)
    report.section(
        "Table 7: how much depends on the team matchup (umbrella question: what limits the best agent?)",
        "Discussion. Every agent plays the same team pairings. A pairing that no agent wins in "
        "any attempt is probably lost on team matchup or luck, so it bounds what any policy "
        "change can gain. 'Slot' columns use the slot condition's greedy seeds only.",
        table(["Opponent", "Team pairings", "Attempts per pairing", "Never won by any agent",
               "Won by every attempt", "Slot: never won", "Slot: won by every seed"], rows))


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def setup_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": TEXT_2,
        "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "savefig.dpi": 200, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })
    return plt


def legend_below(fig, axes, note: str | None = None, xlabel: str | None = None) -> None:
    """One shared legend (and optional note) under the panels, without overlaps."""
    handles, labels = [], []
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    rows = math.ceil(len(labels) / 3) if labels else 0
    reserve = 0.06 * rows + (0.06 if note else 0) + (0.05 if xlabel else 0) + 0.02
    fig.tight_layout(rect=(0, reserve, 1, 1))
    if xlabel:  # after tight_layout, which would otherwise leave room for it twice
        fig.supxlabel(xlabel, y=reserve - 0.045, fontsize=9, color=TEXT)
    if labels:
        fig.legend(handles, labels, loc="lower center", ncol=min(3, len(labels)),
                   bbox_to_anchor=(0.5, 0.06 if note else 0.0), frameon=False)
    if note:
        fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=7.5, color=TEXT_2)


def save(fig, output: Path, name: str) -> list[Path]:
    paths = [output / f"{name}.png", output / f"{name}.pdf"]
    for path in paths:
        fig.savefig(path)
    return paths


def mean_curve(runs: list[SeedRun], opponent: str, untrained: dict[int, Any] | None):
    """Decisions and per-seed win rates on the checkpoints every seed has."""
    curves = []
    for run in runs:
        points = {d: rate(w, n) for d, w, n in run.curve.get((opponent, "greedy"), [])}
        if untrained and run.seed in untrained and (opponent, "greedy") in untrained[run.seed]:
            points[0] = rate(*untrained[run.seed][(opponent, "greedy")])
        if points:
            curves.append(points)
    if not curves:
        return None, None
    common = sorted(set.intersection(*(set(c) for c in curves)))
    return np.array(common), np.array([[c[d] for d in common] for c in curves])


def baseline_lines(ax, baselines: Baselines, conditions: dict[str, Condition], opponent: str,
                   *, labelled: bool = True, outside: bool = False) -> None:
    references = []
    random_counts = baselines.scripted.get("random", {}).get((opponent, "random"))
    if random_counts:
        references.append(("random agent", rate(*random_counts)))
    first_move = baselines.scripted.get("first_move", {}).get((opponent, "first_move"))
    if not first_move:
        for condition in conditions.values():
            for run in condition.finished:
                first_move = first_move or run.final.get((opponent, "first_move"))
    if first_move:
        references.append(("always first move", rate(*first_move)))
    for label, value in references:
        ax.axhline(value * 100, color=TEXT_2, linewidth=1.0, linestyle=(0, (4, 3)),
                   zorder=5 if outside else 1)
        if not labelled:
            continue
        if outside:
            ax.text(1.02, value * 100, label, transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=7.5, color=TEXT_2, clip_on=False)
        else:
            ax.text(0.99, value * 100 + 1.2, label, transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=7.5, color=TEXT_2)


def figure_learning_curves(plt, output, conditions, baselines) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    for ax, opponent in zip(axes, OPPONENTS):
        for name, condition in conditions.items():
            settings = condition.all_runs[0].settings
            # Untrained networks are built with the full features; v1's takes the old ones.
            untrained = (None if settings.get("legacy_features")
                         else baselines.untrained.get(settings.get("architecture", name)))
            x, y = mean_curve(condition.all_runs, opponent, untrained)
            if x is None:
                continue
            colour = COLOURS[name]
            if len(y) > 1:
                ax.fill_between(x / 1000, y.min(0) * 100, y.max(0) * 100, color=colour,
                                alpha=0.15, linewidth=0, zorder=2)
            ax.plot(x / 1000, y.mean(0) * 100, color=colour, marker=MARKERS[name],
                    markersize=4, markevery=max(1, len(x) // 8), zorder=3,
                    label=f"{LABELS[name]} ({len(y)} seeds)")
        baseline_lines(ax, baselines, conditions, opponent)
        ax.set_title(OPPONENT_LABELS[opponent], color=TEXT)
        ax.set_ylim(0, 100)
        ax.set_xlim(left=0)
    axes[0].set_ylabel("Win rate, greedy (%)")
    for ax in axes:
        ax.set_xlabel("")
    legend_below(fig, axes, xlabel="Training decisions (thousands)",
                 note="Line = mean of seeds; band = range across seeds. Each point is 100 "
                      "battles (about ±10 points of noise)"
                      + ("; 0 = untrained network." if baselines.untrained else "."))
    paths = save(fig, output, "fig_learning_curves")
    plt.close(fig)
    return paths


def figure_final(plt, output, conditions, baselines) -> list[Path]:
    present = [name for name, c in conditions.items() if c.finished]
    if not present:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    for ax, opponent in zip(axes, OPPONENTS):
        for index, name in enumerate(present):
            runs = conditions[name].finished
            counts = [run.final[(opponent, "greedy")] for run in runs]
            wins, battles = sum(c[0] for c in counts), sum(c[1] for c in counts)
            low, high = wilson_interval(wins, battles)
            value = rate(wins, battles) * 100
            ax.bar(index, value, width=0.62, color=COLOURS[name], zorder=2)
            ax.errorbar(index, value, yerr=[[value - low * 100], [high * 100 - value]],
                        color=TEXT, capsize=3, linewidth=1, zorder=3)
            ax.scatter([index] * len(counts), [rate(*c) * 100 for c in counts], s=14,
                       color="white", edgecolor=TEXT, linewidth=0.8, zorder=4)
            ax.text(index, high * 100 + 2, f"{value:.0f}%", ha="center", va="bottom",
                    fontsize=8, color=TEXT)
        baseline_lines(ax, baselines, conditions, opponent,
                       labelled=opponent == OPPONENTS[-1], outside=True)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([LABELS[n].replace(" (", "\n(").replace(", ", ",\n") for n in present],
                           fontsize=7)
        ax.set_title(OPPONENT_LABELS[opponent], color=TEXT)
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Final win rate, greedy (%)")
    legend_below(fig, axes, note="Bar = pooled over seeds with Wilson 95% interval; dots = "
                                 "individual seeds (500 battles each); dashed = baselines.")
    paths = save(fig, output, "fig_final_win_rates")
    plt.close(fig)
    return paths


def figure_dynamics(plt, output, conditions) -> list[Path]:
    panels = (("ppo_entropy", "Policy entropy"),
              ("ppo_explained_variance", "Critic explained variance"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    drawn = False
    for ax, (key, title) in zip(axes, panels):
        for name, condition in conditions.items():
            series = [{m["steps"]: m[key] for m in run.metrics} for run in condition.all_runs if run.metrics]
            if not series:
                continue
            common = sorted(set.intersection(*(set(s) for s in series)))
            if not common:
                continue
            y = np.array([[s[d] for d in common] for s in series])
            x = np.array(common) / 1000
            ax.plot(x, y.mean(0), color=COLOURS[name], marker=MARKERS[name], markersize=4,
                    markevery=max(1, len(x) // 8), label=LABELS[name])
            if len(y) > 1:
                ax.fill_between(x, y.min(0), y.max(0), color=COLOURS[name], alpha=0.15, linewidth=0)
            drawn = True
        ax.set_title(title, color=TEXT)
        ax.set_xlim(left=0)
    if not drawn:
        plt.close(fig)
        return []
    legend_below(fig, axes, xlabel="Training decisions (thousands)",
                 note="Mean of seeds; band = range across seeds. One point per 25k-decision segment.")
    paths = save(fig, output, "fig_training_dynamics")
    plt.close(fig)
    return paths


def figure_training_opponents(plt, output, conditions, window: int = 50_000) -> list[Path]:
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0), sharey=True)
    drawn = False
    for ax, opponent in zip(axes, TRAINING_OPPONENTS):
        for name, condition in conditions.items():
            per_seed = []
            for run in condition.all_runs:
                bins: dict[int, list[bool]] = defaultdict(list)
                for steps, mode, won in run.episodes:
                    if mode == opponent:
                        bins[steps // window].append(won)
                if bins:
                    per_seed.append({b: float(np.mean(v)) for b, v in bins.items() if len(v) >= 30})
            per_seed = [s for s in per_seed if s]
            if not per_seed:
                continue
            common = sorted(set.intersection(*(set(s) for s in per_seed)))
            if not common:
                continue
            x = (np.array(common) + 0.5) * window / 1000
            y = np.array([[s[b] for b in common] for s in per_seed]).mean(0) * 100
            ax.plot(x, y, color=COLOURS[name], marker=MARKERS[name], markersize=4,
                    markevery=max(1, len(x) // 6), label=LABELS[name])
            drawn = True
        ax.set_title(f"Training battles vs {opponent}", color=TEXT)
        ax.set_ylim(0, 100)
        ax.set_xlim(left=0)
    if not drawn:
        plt.close(fig)
        return []
    axes[0].set_ylabel("Training win rate (%)")
    legend_below(fig, axes, xlabel="Training decisions (thousands)",
                 note=f"Mean of seeds, in {window // 1000}k-decision windows. A condition "
                      "without a line in a panel never trained against that opponent.")
    paths = save(fig, output, "fig_training_opponents")
    plt.close(fig)
    return paths


# ----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs/experiments")
    parser.add_argument("--run", action="append", default=[], metavar="CONDITION=PATH")
    parser.add_argument("--baselines", type=Path, default=ROOT / "runs/experiments/baselines")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/analysis")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Win rate for the 'decisions to reach' column (default 0.5).")
    args = parser.parse_args()

    conditions = discover(args.runs_root, args.run)
    if not conditions:
        raise SystemExit(f"No runs found in {args.runs_root}; pass --run CONDITION=PATH.")
    baselines = load_baselines(args.baselines)
    args.output.mkdir(parents=True, exist_ok=True)

    report = Report(args.output)
    configuration_table(report, conditions)
    final_table(report, conditions, baselines)
    comparison_table(report, conditions)
    learning_speed_table(report, conditions, args.threshold)
    generalisation_table(report, conditions)
    behaviour_table(report, conditions, baselines)
    training_dynamics_table(report, conditions)
    matchup_table(report, conditions, baselines)

    figures: list[Path] = []
    plt = setup_matplotlib()
    if plt is None:
        print("matplotlib is not installed: tables written, figures skipped "
              "(pip install matplotlib).")
    else:
        figures += figure_learning_curves(plt, args.output, conditions, baselines)
        figures += figure_final(plt, args.output, conditions, baselines)
        figures += figure_dynamics(plt, args.output, conditions)
        figures += figure_training_opponents(plt, args.output, conditions)

    sources = "\n".join(
        f"- `{name}`: " + ", ".join(sorted({str(run.folder.parent.relative_to(ROOT)
                                                if run.folder.is_relative_to(ROOT)
                                                else run.folder.parent)
                                            for run in condition.all_runs}))
        for name, condition in conditions.items())
    missing = [name for name in CONDITIONS if name not in conditions]
    preamble = (
        "# Experiment analysis for the report\n\n"
        "Generated by `experiments/report_analysis.py`; do not edit by hand, re-run it.\n\n"
        f"Runs used:\n{sources}\n\n"
        f"Baselines: `{args.baselines}` "
        f"({'found' if baselines.scripted or baselines.untrained else 'not found: run experiments/run_baselines.py'})\n\n"
        + (f"Conditions not run yet: {', '.join(missing)}\n\n" if missing else "")
        + ("Figures: " + ", ".join(f"`{p.name}`" for p in figures if p.suffix == '.png') + "\n"
           if figures else "")
    )
    path = report.write(preamble)
    print(f"Wrote {path} and {len(figures)} figure files to {args.output}")


if __name__ == "__main__":
    main()
