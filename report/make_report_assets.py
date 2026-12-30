"""Build every number, table and figure used in the LaTeX report.

Reads the finished runs through experiments/report_analysis.py's loaders and
writes:

  report/generated/numbers.tex   \\newcommand macros for numbers quoted in the text
  report/generated/tab_*.tex     tables (booktabs)
  report/figures/fig_*.pdf/png   figures sized for the 5.5 in NeurIPS text width
  report/generated/stats.json    the same statistics, machine-readable

Nothing in the report is typed in by hand: re-run this after any new run.

    python report/make_report_assets.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import report_analysis as ra  # noqa: E402
from experiments.metrics import wilson_interval  # noqa: E402

RUNS = {
    "shared": "runs/experiments/shared_20261208_155856",
    "separate": "runs/experiments/separate_20261218_144646",
    "slot": "runs/experiments/slot_20261208_165622",
    "slot_typebot": "runs/experiments/slot_typebot_20261218_144651",
}
ORDER = ("shared", "separate", "slot", "slot_typebot")
SHORT = {"shared": "Flat", "separate": "Flat+Critic", "slot": "Scorer",
         "slot_typebot": "Scorer-TB"}
TEX = {"shared": r"\Flat", "separate": r"\FlatCritic", "slot": r"\Scorer",
       "slot_typebot": r"\ScorerTB"}
MACRO = {"shared": "Flat", "separate": "FlatCritic", "slot": "Scorer",
         "slot_typebot": "ScorerTB"}
# Second member of each colour pair is dashed / hatched, so figures survive greyscale.
STYLE = {"shared": "-", "separate": (0, (4, 1.3)), "slot": "-", "slot_typebot": (0, (1.6, 1.0))}
ra.COLOURS["slot_typebot"] = "#7a3b00"  # dark, so the two scorers differ in greyscale
HATCH = {"shared": "", "separate": "////", "slot": "", "slot_typebot": "////"}
OPP_MACRO = {"typebot": "TB", "heuristic": "H"}
COMPARISONS = (
    ("slot", "shared", "RQ1", "Scorer $-$ Flat"),
    ("separate", "shared", "RQ2a", "Flat+Critic $-$ Flat"),
    ("slot", "separate", "RQ2b", "Scorer $-$ Flat+Critic"),
    ("slot_typebot", "slot", "RQ4", "Scorer-TB $-$ Scorer"),
)
BOOT = 10_000
RNG_SEED = 2027


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

def win_matrix(condition: ra.Condition, opponent: str, mode: str = "greedy"):
    """Array [seed, pairing] of 0/1 wins on the 500 shared team pairings."""
    rows, seeds = [], []
    for run in condition.finished:
        wins = {r["team_pair_index"]: ra.won(r) for r in run.final_records
                if r["opponent"] == opponent and r["mode"] == mode}
        rows.append(wins)
        seeds.append(run.seed)
    common = sorted(set.intersection(*(set(r) for r in rows)))
    return np.array([[r[i] for i in common] for r in rows]), seeds, common


def hierarchical_bootstrap(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float]:
    """95% CI of mean(a) - mean(b): resample seeds in each condition, then pairings.

    a, b: [seed, pairing] arrays on the same pairings. Covers both training-seed
    variation and evaluation (team pairing) noise.
    """
    n_pairs = a.shape[1]
    out = np.empty(BOOT)
    for k in range(BOOT):
        sa = rng.integers(0, a.shape[0], a.shape[0])
        sb = rng.integers(0, b.shape[0], b.shape[0])
        idx = rng.integers(0, n_pairs, n_pairs)
        out[k] = a[sa][:, idx].mean() - b[sb][:, idx].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float]:
    """95% CI of mean(a) - mean(b) when a and b come from the SAME agents.

    a, b: [seed, pairing] arrays with matching rows (same seed) and columns (same
    pairing). Seeds and pairings are resampled jointly for both arms.
    """
    out = np.empty(BOOT)
    for k in range(BOOT):
        s = rng.integers(0, a.shape[0], a.shape[0])
        idx = rng.integers(0, a.shape[1], a.shape[1])
        out[k] = a[s][:, idx].mean() - b[s][:, idx].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def contrast_bootstrap(drop_a: np.ndarray, drop_b: np.ndarray, rng) -> tuple[float, float]:
    """95% CI of mean(drop_a) - mean(drop_b) for two different conditions.

    drop_*: [seed, pairing] per-battle differences (shuffled - original) on the
    same pairings. Seeds are resampled within each condition, pairings jointly.
    """
    return hierarchical_bootstrap(drop_a, drop_b, rng)


def move_order_matrices(name: str, condition, folder: Path, opponent: str):
    """Original and shuffled [seed, pairing] greedy wins, on pairings found in both.

    Uses the finished seeds that have a move-order result and returns their
    numbers as well; returns None if there are none.
    """
    original, shuffled, used = [], [], []
    for run in condition.finished:
        path = folder / f"{name}_seed{run.seed}.battles.jsonl"
        if not path.is_file():
            continue
        used.append(run.seed)
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
        shuffled.append({r["team_pair_index"]: ra.won(r) for r in records
                         if r["opponent"] == opponent and r["mode"] == "greedy"})
        original.append({r["team_pair_index"]: ra.won(r) for r in run.final_records
                         if r["opponent"] == opponent and r["mode"] == "greedy"})
    if not used:
        return None
    common = sorted(set.intersection(*(set(r) for r in original + shuffled)))
    to_array = lambda rows: np.array([[r[i] for i in common] for r in rows])
    return to_array(original), to_array(shuffled), used


def pairing_bootstrap(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float]:
    """95% CI resampling pairings only (seeds fixed): evaluation noise alone."""
    diff = a.mean(axis=0) - b.mean(axis=0)
    idx = rng.integers(0, len(diff), (BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def permutation_p(seed_a: list[float], seed_b: list[float]) -> float:
    """Exact one-sided permutation p-value that A's seed mean exceeds B's."""
    pooled = np.array(seed_a + seed_b)
    n = len(seed_a)
    observed = np.mean(seed_a) - np.mean(seed_b)
    count = total = 0
    for chosen in itertools.combinations(range(len(pooled)), n):
        mask = np.zeros(len(pooled), bool)
        mask[list(chosen)] = True
        total += 1
        count += (pooled[mask].mean() - pooled[~mask].mean()) >= observed - 1e-12
    return count / total


def welch_t(seed_a: list[float], seed_b: list[float]) -> tuple[float, float]:
    from scipy import stats
    result = stats.ttest_ind(seed_a, seed_b, equal_var=False)
    return float(result.statistic), float(result.pvalue)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def p100(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def signed(x: float, digits: int = 1) -> str:
    text = f"{100 * x:+.{digits}f}"
    text = text[1:] if float(text) == 0 else text
    return text.replace("-", "$-$")  # a real minus sign in LaTeX


def k_range(values: list[int | None]) -> str:
    if any(v is None for v in values):
        return "n/r"
    low, high = min(values) // 1000, max(values) // 1000
    return f"{low}k" if low == high else f"{low}--{high}k"


class Numbers:
    def __init__(self):
        self.macros: dict[str, str] = {}

    def __setitem__(self, name: str, value: str) -> None:
        if not name.isalpha():
            raise ValueError(f"macro name must be letters only: {name}")
        self.macros[name] = value

    def write(self, path: Path) -> None:
        lines = ["% Generated by report/make_report_assets.py -- do not edit."]
        for name, value in sorted(self.macros.items()):
            lines.append(f"\\newcommand{{\\num{name}}}{{{value}}}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def k_text(decisions: int | None) -> str:
    return "n/r" if decisions is None else f"{decisions // 1000}k"


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
        "axes.labelsize": 8.5, "legend.fontsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 7.5, "axes.edgecolor": ra.TEXT_2, "axes.labelcolor": ra.TEXT,
        "xtick.color": ra.TEXT_2, "ytick.color": ra.TEXT_2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": ra.GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6,
        "pdf.fonttype": 42, "savefig.dpi": 300,
    })
    return plt


def save(fig, folder: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)


def fig_architecture(plt, folder: Path) -> None:
    """Schematic of the flat head and the action scorer. All text is at least 8 pt."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.85), gridspec_kw={"width_ratios": [1, 1.3]})
    for ax, w in zip(axes, (10, 13)):
        ax.set_xlim(0, w)
        ax.set_ylim(0, 5)
        ax.axis("off")

    def box(ax, x, y, w, h, text, colour):
        ax.add_patch(FancyBboxPatch((x + 0.1, y), w - 0.2, h, boxstyle="round,pad=0.03,rounding_size=0.2",
                                    linewidth=0.8, edgecolor=ra.TEXT_2, facecolor=colour))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8,
                color=ra.TEXT, linespacing=1.1)

    def arrow(ax, x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                     linewidth=0.8, color=ra.TEXT_2, shrinkA=0, shrinkB=0))

    obs, mlp, scorer, out = "#eef2f7", "#dbe8fb", "#fde3d4", "#f3f3f3"
    ax = axes[0]
    ax.set_title("(a) flat head", fontsize=8.5, pad=1)
    box(ax, 0.0, 2.1, 2.7, 1.6, "all 3,267\nfeatures", obs)
    box(ax, 3.4, 2.1, 2.5, 1.6, "256–256\nnetwork", mlp)
    box(ax, 6.6, 2.1, 3.3, 1.6, "one logit\nper index", out)
    arrow(ax, 2.7, 2.9, 3.45, 2.9)
    arrow(ax, 5.9, 2.9, 6.65, 2.9)
    ax.text(5.0, 0.8, "logit $i$ belongs to slot $i$,\nwhatever move is in it",
            ha="center", va="center", fontsize=8, color=ra.TEXT_2)

    ax = axes[1]
    ax.set_title("(b) action scorer", fontsize=8.5, pad=1)
    box(ax, 0.0, 3.2, 3.3, 1.5, "all 3,267\nfeatures", obs)
    box(ax, 4.1, 3.2, 3.0, 1.5, "context\nnetwork", mlp)
    box(ax, 0.0, 0.5, 3.3, 1.5, "action $j$\'s\nfeatures $a_j$", obs)
    box(ax, 7.6, 1.75, 2.8, 1.7, "scorer\n$f([c,a_j])$", scorer)
    box(ax, 10.9, 1.75, 2.1, 1.7, "logit\nof $j$", out)
    arrow(ax, 3.3, 3.95, 4.15, 3.95)
    arrow(ax, 7.05, 3.7, 7.7, 3.2)
    ax.text(7.6, 3.75, "$c$", ha="center", va="bottom", fontsize=8, color=ra.TEXT)
    arrow(ax, 3.3, 1.25, 7.65, 2.2)
    arrow(ax, 10.35, 2.6, 10.95, 2.6)
    ax.text(8.9, 0.65, "same scorer for every move,\na second one for switches",
            ha="center", va="center", fontsize=8, color=ra.TEXT_2)
    fig.tight_layout(pad=0.1, w_pad=0.4)
    save(fig, folder, "fig_architecture")
    plt.close(fig)


def available_curve(runs, opponent, untrained):
    """Decisions, mean, min and max over the seeds that have each checkpoint.

    Untrained networks (decision 0) were evaluated for seeds 42-44 only, and one
    Scorer checkpoint has no evaluation, so seeds can differ between points.
    """
    by_step = defaultdict(list)
    for run in runs:
        for d, w, n in run.curve.get((opponent, "greedy"), []):
            by_step[d].append(ra.rate(w, n))
        if untrained and run.seed in untrained:
            by_step[0].append(ra.rate(*untrained[run.seed][(opponent, "greedy")]))
    x = np.array(sorted(by_step))
    return x, *(np.array([f(by_step[d]) for d in x]) for f in (np.mean, np.min, np.max))


def fig_learning_curves(plt, folder: Path, conditions, baselines, numbers_out: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.35), sharey=True)
    for ax, opponent in zip(axes, ra.OPPONENTS):
        for name in ORDER:
            runs = conditions[name].finished
            untrained = baselines.untrained.get("slot" if name == "slot_typebot" else name)
            x, mean, low, high = available_curve(runs, opponent, untrained)
            ax.fill_between(x / 1000, 100 * low, 100 * high,
                            color=ra.COLOURS[name], alpha=0.16, linewidth=0)
            ax.plot(x / 1000, 100 * mean, color=ra.COLOURS[name], linestyle=STYLE[name],
                    marker=ra.MARKERS[name], markevery=8, markersize=3.6,
                    linewidth=1.3, label=SHORT[name])
        # Reference lines on the same first 100 pairings as the checkpoint evaluations.
        def first_100(records, mode):
            return 100 * np.mean([ra.won(r) for r in records if r["opponent"] == opponent
                                  and r["mode"] == mode and r["team_pair_index"] < 100])
        for agent, label in (("random", "random"), ("first_move", "first move")):
            value = first_100(baselines.scripted_records[agent], agent)
            ax.axhline(value, color=ra.TEXT_2, linewidth=0.8, linestyle=(0, (4, 3)))
            ax.text(1000, value + 1.3, label, ha="right", va="bottom", fontsize=7, color=ra.TEXT_2)
        control = ra.read_jsonl(ROOT / "runs/experiments/feature_greedy/eval_seed2027.battles.jsonl")
        ax.axhline(first_100(control, "fg_attack"), color=ra.TEXT, linewidth=1.0,
                   linestyle=(0, (1, 1.5)), label="feature-greedy rule")
        title = {"typebot": "vs typebot (training opponent)",
                 "heuristic": "vs heuristic bot (never seen in training)"}[opponent]
        ax.set_title(title)
        ax.set_xlim(-8, 1010)
        ax.set_ylim(0, 75)
        ax.set_xticks([0, 250, 500, 750, 1000])
        ax.set_xlabel("training decisions (thousands)")
    axes[0].set_ylabel("greedy win rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.02), columnspacing=1.2, handlelength=2.4)
    fig.tight_layout(pad=0.2, w_pad=1.4, rect=(0, 0.07, 1, 1))
    save(fig, folder, "fig_learning_curves")
    plt.close(fig)


def fig_comparisons(plt, folder: Path, stats: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.95),
                             gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    labels = [c[3].replace("$-$", "−") for c in COMPARISONS]
    offsets = {"typebot": -0.16, "heuristic": 0.16}
    colours = {"typebot": ra.TEXT, "heuristic": ra.TEXT_2}
    markers = {"typebot": "o", "heuristic": "s"}
    for opponent in ra.OPPONENTS:
        for row, (a, b, rq, _) in enumerate(COMPARISONS):
            s = stats["comparisons"][f"{rq}_{opponent}"]
            y = row + offsets[opponent]
            ax.plot([100 * s["hier_low"], 100 * s["hier_high"]], [y, y], color=colours[opponent],
                    linewidth=1.4, solid_capstyle="butt")
            ax.plot(100 * s["diff"], y, marker=markers[opponent], color=colours[opponent],
                    markersize=4, linestyle="none",
                    label={"typebot": "vs typebot", "heuristic": "vs heuristic"}[opponent]
                    if row == 0 else None)
    ax.axvline(0, color=ra.TEXT_2, linewidth=0.8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([f"{c[2]}: {lab}" for c, lab in zip(COMPARISONS, labels)])
    ax.invert_yaxis()
    ax.set_xlabel("difference in final win rate (points)")
    ax.set_title("(a) final win rate, A − B")
    ax.legend(loc="lower right", frameon=False, handlelength=1, borderaxespad=0.1)
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    for row, name in enumerate(ORDER):
        for opponent in ra.OPPONENTS:
            e = stats["move_order"]["conditions"][f"{name}_{opponent}"]
            y = row + offsets[opponent]
            ax.plot([100 * e["low"], 100 * e["high"]], [y, y], color=ra.COLOURS[name],
                    linewidth=1.4, solid_capstyle="butt")
            ax.plot(100 * e["change"], y, marker=markers[opponent], color=ra.COLOURS[name],
                    markersize=4.2, linestyle="none")
    ax.axvline(0, color=ra.TEXT_2, linewidth=0.8)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([SHORT[n] for n in ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("change in win rate (points)")
    ax.set_title("(b) after shuffling move order")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(pad=0.2, w_pad=1.2)
    save(fig, folder, "fig_comparisons")
    plt.close(fig)


def fig_dynamics(plt, folder: Path, conditions) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.9))
    window = 50_000
    for name in ORDER:
        runs = conditions[name].all_runs
        # (a) training win rate vs typebot, 50k windows
        edges = np.arange(0, 1_000_001, window)
        per_seed = []
        for run in runs:
            ep = [(s, w) for s, m, w in run.episodes if m == "typebot"]
            vals = []
            for lo in edges[:-1]:
                sel = [w for s, w in ep if lo <= s < lo + window]
                vals.append(np.mean(sel) if sel else np.nan)
            per_seed.append(vals)
        y = np.nanmean(np.array(per_seed, float), axis=0)
        axes[0].plot((edges[:-1] + window / 2) / 1000, 100 * y, color=ra.COLOURS[name], linestyle=STYLE[name],
                     marker=ra.MARKERS[name], markevery=4, markersize=3, linewidth=1.2,
                     label=SHORT[name])
        for ax, key in ((axes[1], "ppo_explained_variance"), (axes[2], "ppo_entropy")):
            series = [np.array([[m["steps"], m[key]] for m in run.metrics]) for run in runs]
            n = min(len(s) for s in series)
            xs = series[0][:n, 0] / 1000
            ys = np.mean([s[:n, 1] for s in series], axis=0)
            ax.plot(xs, ys, color=ra.COLOURS[name], linestyle=STYLE[name], marker=ra.MARKERS[name], markevery=8,
                    markersize=3, linewidth=1.2)
    axes[0].set_title("(a) train win % vs typebot")
    axes[1].set_title("(b) critic expl. variance")
    axes[2].set_title("(c) policy entropy")
    for ax in axes:
        ax.set_xlabel("decisions (thousands)")
        ax.set_xlim(0, 1000)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(pad=0.2, rect=(0, 0.1, 1, 1), w_pad=0.8)
    save(fig, folder, "fig_dynamics")
    plt.close(fig)


def fig_difficulty(plt, folder: Path, stats: dict) -> None:
    d = stats["difficulty"]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.9), sharey=True)
    for ax, opponent in zip(axes, ra.OPPONENTS):
        bins = d[opponent]["bins"]
        x = np.arange(len(bins))
        width = 0.2
        for k, name in enumerate(ORDER):
            vals = [100 * b["rates"][name] for b in bins]
            ax.bar(x + (k - 1.5) * width, vals, width * 0.92, color=ra.COLOURS[name], hatch=HATCH[name],
                   edgecolor="white", linewidth=0,
                   label=SHORT[name])
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b['label']}\n(n={b['n']})" for b in bins])
        ax.set_title({"typebot": "vs typebot", "heuristic": "vs heuristic"}[opponent])
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("greedy win rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(pad=0.2, rect=(0, 0.1, 1, 1))
    save(fig, folder, "fig_difficulty")
    plt.close(fig)


def fig_training_opponents(plt, folder: Path, conditions) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.8), sharey=True)
    window = 50_000
    edges = np.arange(0, 1_000_001, window)
    for ax, opponent in zip(axes, ra.TRAINING_OPPONENTS):
        for name in ORDER:
            per_seed = []
            for run in conditions[name].all_runs:
                ep = [(s, w) for s, m, w in run.episodes if m == opponent]
                if not ep:
                    continue
                vals = []
                for lo in edges[:-1]:
                    sel = [w for s, w in ep if lo <= s < lo + window]
                    vals.append(np.mean(sel) if sel else np.nan)
                per_seed.append(vals)
            if not per_seed:
                continue
            y = np.nanmean(np.array(per_seed, float), axis=0)
            ax.plot((edges[:-1] + window / 2) / 1000, 100 * y, color=ra.COLOURS[name], linestyle=STYLE[name],
                    marker=ra.MARKERS[name], markevery=4, markersize=3, linewidth=1.2,
                    label=SHORT[name])
        ax.set_title(f"vs {opponent}")
        ax.set_xlabel("decisions (thousands)")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("training win rate (%)")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(pad=0.2, rect=(0, 0.1, 1, 1))
    save(fig, folder, "fig_training_opponents")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", type=Path, default=ROOT / "runs/experiments/baselines")
    parser.add_argument("--output", type=Path, default=ROOT / "report")
    parser.add_argument("--move-order", type=Path, default=ROOT / "runs/experiments/move_order",
                        help="Results of experiments/run_move_order_test.py (skipped if absent).")
    args = parser.parse_args()

    generated = args.output / "generated"
    figures = args.output / "figures"
    generated.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    conditions = ra.discover(Path("/nonexistent"), [f"{k}={ROOT / v}" for k, v in RUNS.items()])
    baselines = ra.load_baselines(args.baselines)
    for name in ORDER:
        if len(conditions[name].finished) < 3:
            raise SystemExit(f"{name}: expected at least 3 finished seeds")

    rng = np.random.default_rng(RNG_SEED)
    num = Numbers()
    for name in ORDER:
        count = len(conditions[name].finished)
        num[f"Seeds{MACRO[name]}"] = str(count)
        num[f"SeedsWord{MACRO[name]}"] = {3: "three", 4: "four", 5: "five"}.get(count, str(count))
    stats: dict = {"conditions": {}, "comparisons": {}, "generalisation": {},
                   "baselines": {}, "difficulty": {}}

    # ---- final win rates, learning speed, AUC --------------------------------
    matrices = {}
    for name in ORDER:
        c = conditions[name]
        entry = {}
        for opponent in ra.OPPONENTS:
            m, seeds, _ = win_matrix(c, opponent)
            matrices[(name, opponent)] = m
            seed_rates = m.mean(axis=1)
            sampled, _, _ = win_matrix(c, opponent, "sampled")
            curves = [run.curve[(opponent, "greedy")] for run in c.finished]
            to50 = [ra.smoothed_threshold(p, 0.5) for p in curves]
            auc = [float(np.mean([ra.rate(w, n) for _, w, n in p])) for p in curves]
            second = [float(np.mean([ra.rate(w, n) for d, w, n in p if d > 500_000])) for p in curves]
            slope = [ra.slope_per_100k([q for q in p if q[0] > 500_000]) for p in curves]
            lo, hi = wilson_interval(int(m.sum()), m.size)
            entry[opponent] = {
                "pooled": float(m.mean()), "wilson": [lo, hi], "seeds": seeds,
                "per_seed": seed_rates.tolist(), "sd": float(seed_rates.std(ddof=1)),
                "sampled": float(sampled.mean()), "sampled_per_seed": sampled.mean(axis=1).tolist(),
                "to50": to50, "auc": auc, "second_half": second, "slope": slope,
            }
            tag = MACRO[name] + OPP_MACRO[opponent]
            num[f"Win{tag}"] = p100(m.mean())
            num[f"Sd{tag}"] = p100(seed_rates.std(ddof=1))
            num[f"Min{tag}"] = p100(seed_rates.min())
            num[f"Max{tag}"] = p100(seed_rates.max())
            num[f"Sampled{tag}"] = p100(sampled.mean())
            num[f"Auc{tag}"] = p100(np.mean(auc))
            num[f"Second{tag}"] = p100(np.mean(second))
            num[f"Slope{tag}"] = signed(np.mean(slope))
            num[f"ToFifty{tag}"] = k_range(to50)
        stats["conditions"][name] = entry

    # ---- comparisons -----------------------------------------------------------
    for a, b, rq, _ in COMPARISONS:
        for opponent in ra.OPPONENTS:
            ma, mb = matrices[(a, opponent)], matrices[(b, opponent)]
            diff = float(ma.mean() - mb.mean())
            hl, hh = hierarchical_bootstrap(ma, mb, rng)
            pl, ph = pairing_bootstrap(ma, mb, rng)
            sa, sb = ma.mean(axis=1).tolist(), mb.mean(axis=1).tolist()
            perm = permutation_p(sa, sb)
            t, pt = welch_t(sa, sb)
            separated = min(sa) > max(sb)
            stats["comparisons"][f"{rq}_{opponent}"] = {
                "a": a, "b": b, "diff": diff, "hier_low": hl, "hier_high": hh,
                "pair_low": pl, "pair_high": ph, "perm_p": perm, "welch_t": t,
                "welch_p": pt, "separated": separated,
            }
            tag = rq.replace("RQ", "Rq").replace("1", "One").replace("2", "Two").replace(
                "4", "Four") + OPP_MACRO[opponent]
            num[f"Diff{tag}"] = signed(diff)
            num[f"AbsDiff{tag}"] = f"{100 * abs(diff):.1f}"
            num[f"Ci{tag}"] = f"[{signed(hl)}, {signed(hh)}]"
            num[f"PairCi{tag}"] = f"[{signed(pl)}, {signed(ph)}]"
            num[f"Perm{tag}"] = f"{perm:.3f}"
            num[f"Welch{tag}"] = f"{pt:.3f}" if pt >= 0.001 else r"$<$0.001"

    for opponent in ra.OPPONENTS:
        cmp_ = stats["comparisons"]
        num[f"ScorerShare{OPP_MACRO[opponent]}"] = (
            f"{100 * cmp_[f'RQ2b_{opponent}']['diff'] / cmp_[f'RQ1_{opponent}']['diff']:.0f}")
        # Scorer against the better rule-based bot on the same pairings.
        bots = {b: {r["team_pair_index"]: ra.won(r) for r in baselines.scripted_records[b]
                    if r["opponent"] == opponent} for b in ("typebot", "heuristic")}
        best = max(bots, key=lambda b: np.mean(list(bots[b].values())))
        for name in ORDER:
            m, _, common = win_matrix(conditions[name], opponent)
            bot = np.array([[bots[best][i] for i in common]])
            lo, hi = hierarchical_bootstrap(m, bot, rng)
            tag = MACRO[name] + OPP_MACRO[opponent]
            num[f"VsBot{tag}"] = signed(m.mean() - bot.mean())
            num[f"AbsVsBot{tag}"] = f"{100 * abs(m.mean() - bot.mean()):.1f}"
            num[f"VsBotCi{tag}"] = f"[{signed(lo)}, {signed(hi)}]"
        for name in ORDER:
            num[f"ToFiftyMed{MACRO[name]}{OPP_MACRO[opponent]}"] = k_text(
                int(np.median(stats["conditions"][name][opponent]["to50"])))
    gains = [stats["conditions"][n][o]["pooled"] - stats["conditions"][n][o]["sampled"]
             for n in ORDER for o in ra.OPPONENTS]
    num["GreedyGainMin"], num["GreedyGainMax"] = f"{100 * min(gains):.1f}", f"{100 * max(gains):.1f}"
    hours = [ra.read_jsonl(run.folder / "checkpoint_manifest.jsonl")[-1]["training_seconds"] / 3600
             for n in ORDER for run in conditions[n].finished]
    num["HoursMin"], num["HoursMax"] = f"{min(hours):.1f}", f"{max(hours):.1f}"
    num["HoursTotal"] = f"{sum(hours):.0f}"

    # ---- generalisation (RQ3) ---------------------------------------------------
    for name in ORDER:
        mt, mh = matrices[(name, "typebot")], matrices[(name, "heuristic")]
        gap = float(mh.mean() - mt.mean())
        # Same pairing indices are different battles vs different opponents, so the
        # pairing resample is shared but seeds are resampled jointly (same agent).
        out = np.empty(BOOT)
        for k in range(BOOT):
            s = rng.integers(0, mt.shape[0], mt.shape[0])
            idx = rng.integers(0, mt.shape[1], mt.shape[1])
            out[k] = mh[s][:, idx].mean() - mt[s][:, idx].mean()
        lo, hi = float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
        stats["generalisation"][name] = {"gap": gap, "hier_low": lo, "hier_high": hi,
                                         "per_seed": (mh.mean(1) - mt.mean(1)).tolist()}
        num[f"Gap{MACRO[name]}"] = signed(gap)
        num[f"GapCi{MACRO[name]}"] = f"[{signed(lo)}, {signed(hi)}]"

    # ---- baselines ----------------------------------------------------------------
    for agent in ra.SCRIPTED_AGENTS:
        for opponent in ra.OPPONENTS:
            counts = baselines.scripted[agent][(opponent, agent)]
            value = ra.rate(*counts)
            stats["baselines"][f"{agent}_{opponent}"] = value
            name = {"random": "Random", "first_move": "First", "maxpower": "Maxpower",
                    "typebot": "Typebot", "heuristic": "Heuristic"}[agent]
            num[f"Base{name}{OPP_MACRO[opponent]}"] = p100(value)
    for name in ORDER:
        for opponent in ra.OPPONENTS:
            arch = "slot" if name == "slot_typebot" else name  # same network at step 0
            vals = [ra.rate(*v[(opponent, "greedy")]) for v in baselines.untrained[arch].values()]
            num[f"Untrained{MACRO[name]}{OPP_MACRO[opponent]}"] = p100(np.mean(vals))
            stats["baselines"][f"untrained_{name}_{opponent}"] = float(np.mean(vals))

    # ---- pairing difficulty (where does the scorer gain?) --------------------------
    for opponent in ra.OPPONENTS:
        bot_wins = defaultdict(list)
        for agent, records in baselines.scripted_records.items():
            for r in records:
                if r["opponent"] == opponent:
                    bot_wins[r["team_pair_index"]].append(ra.won(r))
        _, _, common = win_matrix(conditions["slot"], opponent)
        score = np.array([sum(bot_wins[i]) for i in common])  # 0..5 scripted bots won
        groups = [("hard", score <= 1), ("medium", (score >= 2) & (score <= 3)),
                  ("easy", score >= 4)]
        bins = []
        for label, sel in groups:
            rates = {name: float(matrices[(name, opponent)][:, sel].mean()) for name in ORDER}
            bins.append({"label": label, "n": int(sel.sum()), "rates": rates})
        stats["difficulty"][opponent] = {"bins": bins}
        for b in bins:
            lab = b["label"].capitalize()
            for name in ("shared", "slot"):
                num[f"Diff{lab}{MACRO[name]}{OPP_MACRO[opponent]}"] = p100(b["rates"][name])
            num[f"DiffN{lab}{OPP_MACRO[opponent]}"] = str(b["n"])
            num[f"DiffGain{lab}{OPP_MACRO[opponent]}"] = signed(
                b["rates"]["slot"] - b["rates"]["shared"])

    # ---- matchup ceiling ------------------------------------------------------------
    for opponent in ra.OPPONENTS:
        m = matrices[("slot", opponent)]
        num[f"SlotNever{OPP_MACRO[opponent]}"] = p100((m.max(axis=0) == 0).mean())
        num[f"SlotAlways{OPP_MACRO[opponent]}"] = p100((m.min(axis=0) == 1).mean())
        allm = np.vstack([matrices[(n, opponent)] for n in ORDER])
        num[f"AnyNever{OPP_MACRO[opponent]}"] = p100((allm.max(axis=0) == 0).mean())
        # seed disagreement on the same pairing for the scorer
        num[f"SlotSplit{OPP_MACRO[opponent]}"] = p100(
            ((m.max(axis=0) == 1) & (m.min(axis=0) == 0)).mean())

    # ---- behaviour -------------------------------------------------------------------
    behaviour = {}
    def behaviour_of(records):
        dec = sum(r["decisions"] for r in records)
        vol = sum(r["voluntary_switches"] for r in records)
        bad = sum(r["bad_matchup_opportunities"] for r in records)
        badsw = sum(r["bad_matchup_switches"] for r in records)
        s0l = sum(r["slot0_legal_decisions"] for r in records)
        s0 = sum(r["slot0_selected_decisions"] for r in records)
        status = sum(sum(r["status_setup_move_counts"].values()) for r in records)
        moves = sum(v for r in records for k, v in r["action_summary"].items()
                    if not k.startswith("SWITCH"))
        turns = float(np.mean([r["turns"] for r in records]))
        return {"switch": vol / dec, "bad_switch": badsw / bad if bad else math.nan,
                "slot0": s0 / s0l if s0l else math.nan, "status": status / moves if moves else 0,
                "turns": turns}
    for name in ORDER:
        recs = [r for run in conditions[name].finished for r in run.final_records
                if r["mode"] == "greedy"]
        behaviour[name] = behaviour_of(recs)
    for agent in ("random", "typebot", "heuristic"):
        behaviour[f"bot_{agent}"] = behaviour_of(baselines.scripted_records[agent])
    stats["behaviour"] = behaviour
    for name in ORDER:
        b = behaviour[name]
        num[f"BadSwitch{MACRO[name]}"] = p100(b["bad_switch"], 0)
        num[f"Status{MACRO[name]}"] = p100(b["status"], 0)
        num[f"SlotZero{MACRO[name]}"] = p100(b["slot0"], 0)
        num[f"Switch{MACRO[name]}"] = p100(b["switch"], 1)
    for agent in ("random", "typebot", "heuristic"):
        b = behaviour[f"bot_{agent}"]
        cap = agent.capitalize()
        num[f"BadSwitchBot{cap}"] = p100(b["bad_switch"], 0)

    # ---- training dynamics -------------------------------------------------------------
    dyn = {}
    for name in ORDER:
        per = []
        for run in conditions[name].all_runs:
            end = run.metrics[-1]["steps"]
            last = [m for m in run.metrics if m["steps"] > 0.75 * end]
            ev = float(np.mean([m["ppo_explained_variance"] for m in last]))
            ent = float(np.mean([m["ppo_entropy"] for m in last]))
            eend = run.episodes[-1][0]
            tb = [w for s, mo, w in run.episodes if mo == "typebot" and s > eend - 100_000]
            early = [w for s, mo, w in run.episodes if mo == "typebot" and s <= 50_000]
            per.append((ev, ent, float(np.mean(tb)), float(np.mean(early))))
        arr = np.array(per)
        dyn[name] = {"ev": arr[:, 0].mean(), "entropy": arr[:, 1].mean(),
                     "train_tb": arr[:, 2].mean(), "train_tb_early": arr[:, 3].mean()}
        num[f"Ev{MACRO[name]}"] = f"{arr[:, 0].mean():.2f}"
        num[f"Ent{MACRO[name]}"] = f"{arr[:, 1].mean():.2f}"
        num[f"TrainTB{MACRO[name]}"] = p100(arr[:, 2].mean(), 0)
        num[f"TrainTBEarly{MACRO[name]}"] = p100(arr[:, 3].mean(), 0)
        hours = np.mean([run.metrics[-1].get("steps", 0) for run in conditions[name].all_runs])
    stats["dynamics"] = dyn

    # ---- move-order test (is the policy tied to move slots?) ------------------------------
    move_order = {}
    for name in ORDER:
        for opponent in ra.OPPONENTS:
            pair = move_order_matrices(name, conditions[name], args.move_order, opponent)
            if pair is not None:
                move_order[(name, opponent)] = pair
    complete = len(move_order) == len(ORDER) * len(ra.OPPONENTS)
    num["HaveMoveOrder"] = "1" if complete else "0"
    if not complete:
        print(f"Move-order results incomplete in {args.move_order}: table and macros skipped")
    else:
        stats["move_order"] = {"conditions": {}, "contrasts": {}}
        drops = {}
        seed_sets = {tuple(used) for _, _, used in move_order.values()}
        if len(seed_sets) != 1:
            print(f"warning: move-order seeds differ between conditions: {seed_sets}")
        move_seeds = sorted(set.intersection(*(set(s) for s in seed_sets)))
        stats["move_order"]["seeds"] = move_seeds
        words = {3: "three", 4: "four", 5: "five"}
        num["MoveSeedsWord"] = words.get(len(move_seeds), str(len(move_seeds)))
        num["MoveSeedsRange"] = f"{move_seeds[0]}--{move_seeds[-1]}"
        for (name, opponent), (orig, shuf, _) in move_order.items():
            drop = shuf - orig
            drops[(name, opponent)] = drop
            lo, hi = paired_bootstrap(shuf, orig, rng)
            per_seed = (shuf.mean(1) - orig.mean(1)).tolist()
            stats["move_order"]["conditions"][f"{name}_{opponent}"] = {
                "original": float(orig.mean()), "shuffled": float(shuf.mean()),
                "change": float(drop.mean()), "low": lo, "high": hi,
                "per_seed_change": per_seed, "pairings": int(orig.shape[1]),
            }
            tag = MACRO[name] + OPP_MACRO[opponent]
            num[f"MoveOrig{tag}"] = p100(orig.mean())
            num[f"MoveShuf{tag}"] = p100(shuf.mean())
            num[f"MoveChange{tag}"] = signed(drop.mean())
            num[f"AbsMoveChange{tag}"] = f"{100 * abs(drop.mean()):.1f}"
            num[f"MoveChangeCi{tag}"] = f"[{signed(lo)}, {signed(hi)}]"
            num[f"MoveChangeMin{tag}"] = signed(min(per_seed))
            num[f"MoveChangeMax{tag}"] = signed(max(per_seed))
        for a, b in (("slot", "shared"), ("slot", "separate")):
            for opponent in ra.OPPONENTS:
                da, db = drops[(a, opponent)], drops[(b, opponent)]
                lo, hi = contrast_bootstrap(da, db, rng)
                value = float(da.mean() - db.mean())
                stats["move_order"]["contrasts"][f"{a}_vs_{b}_{opponent}"] = {
                    "value": value, "low": lo, "high": hi}
                tag = MACRO[a] + MACRO[b] + OPP_MACRO[opponent]
                num[f"MoveContrast{tag}"] = signed(value)
                num[f"MoveContrastCi{tag}"] = f"[{signed(lo)}, {signed(hi)}]"
        write_move_order_table(generated, stats["move_order"])

    # ---- run metadata -------------------------------------------------------------------
    total_battles = 0
    for name in ORDER:
        for run in conditions[name].all_runs:
            total_battles += len(run.episodes)
    num["TrainingBattles"] = f"{total_battles:,}".replace(",", "{,}")
    eval_battles = sum(len(run.final_records) for n in ORDER for run in conditions[n].finished)
    num["FinalEvalBattles"] = f"{eval_battles:,}".replace(",", "{,}")

    num.write(generated / "numbers.tex")
    (generated / "stats.json").write_text(json.dumps(stats, indent=1, default=float),
                                          encoding="utf-8")
    write_tables(generated, stats, behaviour)

    plt = setup_plt()
    fig_architecture(plt, figures)
    fig_learning_curves(plt, figures, conditions, baselines, {})
    fig_comparisons(plt, figures, stats)
    fig_dynamics(plt, figures, conditions)
    fig_difficulty(plt, figures, stats)
    fig_training_opponents(plt, figures, conditions)
    print(f"Wrote {generated} and {figures}")


def write_move_order_table(folder: Path, move_order: dict) -> None:
    """Original vs shuffled-move-order win rates on the same 500 pairings."""
    lines = [
        "% Generated by report/make_report_assets.py -- do not edit.",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{vs typebot} & \multicolumn{2}{c}{vs heuristic (held out)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Agent & original $\to$ shuffled & change [95\% CI] & original $\to$ shuffled & change [95\% CI] \\",
        r"\midrule",
    ]
    for name in ORDER:
        cells = [TEX[name]]
        for opponent in ra.OPPONENTS:
            e = move_order["conditions"][f"{name}_{opponent}"]
            cells.append(f"{p100(e['original'])} $\\to$ {p100(e['shuffled'])}")
            cells.append(f"{signed(e['change'])} [{signed(e['low'])}, {signed(e['high'])}]")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (folder / "tab_move_order.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(folder: Path, stats: dict, behaviour: dict) -> None:
    c = stats["conditions"]
    # Table: final win rates + learning speed
    lines = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{vs typebot (training opponent)} & "
             r"\multicolumn{3}{c}{vs heuristic (held out)} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             r"Agent & final & AUC & to 50\% & final & AUC & to 50\% \\", r"\midrule"]
    for name in ORDER:
        cells = [TEX[name]]
        for opponent in ra.OPPONENTS:
            e = c[name][opponent]
            best = max(c[n][opponent]["pooled"] for n in ORDER)
            final = f"{p100(e['pooled'])} $\\pm$ {p100(e['sd'])}"
            if e["pooled"] == best:
                final = r"\textbf{" + final + "}"
            cells += [final, p100(np.mean(e["auc"])), k_range(e["to50"])]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    names = {"random": "Random legal action", "first_move": "Always first move",
             "maxpower": "Highest base power", "typebot": "Typebot (rule-based)",
             "heuristic": "Heuristic bot (rule-based)"}
    for agent in ra.SCRIPTED_AGENTS:
        cells = [r"\textit{" + names[agent] + "}"]
        for opponent in ra.OPPONENTS:
            cells += [p100(stats["baselines"][f"{agent}_{opponent}"]), "--", "--"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (folder / "tab_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table: behaviour
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Agent & slot-0 rate & vol.\ switches & leaves bad matchup & status/set-up & turns \\",
             r"\midrule"]
    rows = [(TEX[n], behaviour[n]) for n in ORDER] + [
        (r"\textit{Random}", behaviour["bot_random"]),
        (r"\textit{Typebot}", behaviour["bot_typebot"]),
        (r"\textit{Heuristic bot}", behaviour["bot_heuristic"])]
    for label, b in rows:
        lines.append(" & ".join([label, p100(b["slot0"], 0) + r"\%", p100(b["switch"], 1) + r"\%",
                                 p100(b["bad_switch"], 0) + r"\%", p100(b["status"], 0) + r"\%",
                                 f"{b['turns']:.1f}"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (folder / "tab_behaviour.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Appendix table: per-seed results and all statistics
    all_seeds = sorted({seed for name in ORDER for seed in c[name]["typebot"]["seeds"]})
    lines = [r"\begin{tabular}{@{}ll" + "c" * (len(all_seeds) + 2) + r"@{}}", r"\toprule",
             "Agent & opponent & " + " & ".join(f"seed {seed}" for seed in all_seeds)
             + r" & sampled (pooled) & 2nd-half slope \\",
             r"\midrule"]
    for name in ORDER:
        for opponent in ra.OPPONENTS:
            e = c[name][opponent]
            by_seed = dict(zip(e["seeds"], e["per_seed"]))
            cells = [p100(by_seed[seed]) if seed in by_seed else "--" for seed in all_seeds]
            lines.append(" & ".join([TEX[name], opponent, *cells, p100(e["sampled"]),
                                     signed(np.mean(e['slope']))]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (folder / "tab_per_seed.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Agent & vs typebot & vs heuristic & gap [95\% CI] \\", r"\midrule"]
    for name in ORDER:
        g = stats["generalisation"][name]
        lines.append(" & ".join([TEX[name], p100(c[name]["typebot"]["pooled"]),
                                 p100(c[name]["heuristic"]["pooled"]),
                                 f"{signed(g['gap'])} [{signed(g['hier_low'])}, {signed(g['hier_high'])}]"])
                     + r" \\")
    lines.append(r"\midrule")
    for agent in ra.SCRIPTED_AGENTS:
        t, h = (stats["baselines"][f"{agent}_{o}"] for o in ra.OPPONENTS)
        lines.append(" & ".join([r"\textit{" + names[agent] + "}", p100(t), p100(h), signed(h - t)])
                     + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (folder / "tab_generalisation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r"Question & opponent & difference & 95\% CI (seeds + teams) & 95\% CI (teams only) & "
             r"perm.\ $p$ / Welch $p$ \\", r"\midrule"]
    for a, b, rq, label in COMPARISONS:
        for opponent in ra.OPPONENTS:
            s = stats["comparisons"][f"{rq}_{opponent}"]
            lines.append(" & ".join([
                f"{rq}: {label}", opponent, signed(s["diff"]),
                f"[{signed(s['hier_low'])}, {signed(s['hier_high'])}]",
                f"[{signed(s['pair_low'])}, {signed(s['pair_high'])}]",
                f"{s['perm_p']:.3f} / " + (f"{s['welch_p']:.3f}" if s['welch_p'] >= 0.001 else "$<$0.001")]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (folder / "tab_statistics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
