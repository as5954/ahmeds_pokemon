"""Numbers, tables and figures for the control, ablation, exploiter and robustness checks.

    python report/followup_stats.py        # after report/make_report_assets.py

Writes report/generated/followup.tex, tab_main.tex, tab_late.tex, tab_control.tex,
tab_exploiter.tex and figures/fig_why.pdf, fig_limits.pdf. Anything not yet run is skipped with a note.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "report")]
import make_report_assets as m  # noqa: E402
from experiments import report_analysis as ra  # noqa: E402

RUNS = ROOT / "runs/experiments"
FG = RUNS / "feature_greedy"
OPP = ("typebot", "heuristic")
SEEDS = (42, 43, 44, 45, 46)
rng = np.random.default_rng(m.RNG_SEED)


@lru_cache(None)
def records(path: Path) -> tuple:
    return tuple(json.loads(line) for line in path.open(encoding="utf-8"))


def wins(path: Path, opponent: str, mode: str = "greedy", n: int = 500) -> np.ndarray:
    d = {r["team_pair_index"]: float(r["winner"] == "agent") for r in records(path)
         if r["opponent"] == opponent and r["mode"] == mode}
    if len(d) != n:
        raise ValueError(f"{path}: {len(d)} battles for {opponent}/{mode}")
    return np.array([d[i] for i in range(n)])


def ci(samples) -> tuple[float, float]:
    return tuple(np.percentile(samples, [2.5, 97.5]))


def boot(fn, reps: int = 10_000):
    return ci([fn() for _ in range(reps)])


def pick(k: int, size: int) -> np.ndarray:
    return rng.integers(0, size, k)


def span(lo: float, hi: float) -> str:
    return f"[{m.signed(lo)}, {m.signed(hi)}]"


def final(name: str, opponent: str) -> np.ndarray:
    return np.array([wins(ROOT / m.RUNS[name] / f"seed_{s}/evaluation_final.battles.jsonl", opponent) for s in SEEDS])


def checkpoint_cube(folder: Path, steps, opponent: str) -> np.ndarray:
    """[checkpoint, pairing] greedy wins on the 100 checkpoint pairings; missing files are left out."""
    rows = []
    for s in steps:
        p = folder / f"evaluation_{s:09d}decisions.battles.jsonl"
        if p.exists():
            rows.append(wins(p, opponent, n=100))
    return np.array(rows)


def main() -> None:
    num = m.Numbers()
    out: dict = {}
    gen, figs = ROOT / "report/generated", ROOT / "report/figures"

    # ---- 1. late-training average: checkpoints after 500k (100 battles each) ------------
    late_steps = range(525_000, 1_000_001, 25_000)
    late = {(n, o): np.array([checkpoint_cube(ROOT / m.RUNS[n] / f"seed_{s}", late_steps, o).mean(0) for s in SEEDS])
            for n in m.ORDER for o in OPP}  # [seed, pairing]: mean over checkpoints
    for (n, o), x in late.items():
        t = m.MACRO[n] + m.OPP_MACRO[o]
        num[f"Late{t}"] = m.p100(x.mean())
        num[f"LateSd{t}"] = m.p100(x.mean(1).std(ddof=1))
        num[f"LateMin{t}"], num[f"LateMax{t}"] = m.p100(x.mean(1).min()), m.p100(x.mean(1).max())
    rows = []
    comparisons = json.loads((gen / "stats.json").read_text())["comparisons"]
    for tag, label, a, b in (("RqOne", r"\Scorer{} $-$ \Flat", "slot", "shared"),
                             ("RqTwoa", r"\FlatCritic{} $-$ \Flat", "separate", "shared"),
                             ("RqTwob", r"\Scorer{} $-$ \FlatCritic", "slot", "separate"),
                             ("RqFour", r"\ScorerTB{} $-$ \Scorer", "slot_typebot", "slot")):
        cells = [label]
        for o in OPP:
            fa, fb, la, lb = final(a, o), final(b, o), late[a, o], late[b, o]
            for key, x, y in (("Final", fa, fb), ("Late", la, lb)):
                d, (lo, hi) = x.mean() - y.mean(), m.hierarchical_bootstrap(x, y, rng)
                if key == "Final":  # same intervals as Appendix Table tab:stats
                    e = comparisons[f"{tag.replace('RqOne', 'RQ1').replace('RqTwoa', 'RQ2a').replace('RqTwob', 'RQ2b').replace('RqFour', 'RQ4')}_{o}"]
                    lo, hi = e["hier_low"], e["hier_high"]
                out[f"{key}_{tag}_{o}"] = [d, lo, hi]
                num[f"{key}Diff{tag}{m.OPP_MACRO[o]}"] = m.signed(d)
                num[f"{key}Abs{tag}{m.OPP_MACRO[o]}"] = m.p100(abs(d))
                num[f"{key}Ci{tag}{m.OPP_MACRO[o]}"] = span(lo, hi)
                cells.append(f"{m.signed(d)} {span(lo, hi)}")
        rows.append(" & ".join(cells) + r" \\")
    (gen / "tab_late.tex").write_text("\n".join([
        r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{vs typebot} & \multicolumn{2}{c}{vs heuristic} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Comparison & final & late avg. & final & late avg. \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")

    # ---- 2. feature-greedy control, all four agents, same 500 pairings ------------------
    rows, control = [], {}
    for o in OPP:
        for mode in ("fg_attack", "fg_switch", "typebot", "heuristic"):
            own = wins(FG / "eval_seed2027.battles.jsonl", o, mode)
            pooled = np.concatenate([wins(FG / f"eval_seed{s}.battles.jsonl", o, mode) for s in (2027, 2028, 2029, 2030)])
            control[mode, o] = own, pooled
            t = {"fg_attack": "FgA", "fg_switch": "FgS", "typebot": "Tbot", "heuristic": "Hbot"}[mode] + m.OPP_MACRO[o]
            num[f"{t}Own"], num[f"{t}Pool"] = m.p100(own.mean()), m.p100(pooled.mean())
    for n in m.ORDER:
        cells = [m.TEX[n]]
        for o in OPP:
            a, (own, pooled) = final(n, o), control["fg_attack", o]
            lo, hi = m.hierarchical_bootstrap(a, own[None, :], rng)
            t = m.MACRO[n] + m.OPP_MACRO[o]
            num[f"Fg{t}"], num[f"FgCi{t}"] = m.signed(a.mean() - own.mean()), span(lo, hi)
            num[f"FgAbs{t}"] = m.p100(abs(a.mean() - own.mean()))
            out[f"fg_{n}_{o}"] = [a.mean() - own.mean(), lo, hi]
            plo, phi = boot(lambda: a[pick(5, 5)][:, pick(500, 500)].mean() - pooled[pick(2000, 2000)].mean())
            num[f"FgPool{t}"], num[f"FgPoolCi{t}"] = m.signed(a.mean() - pooled.mean()), span(plo, phi)
            num[f"FgPoolAbs{t}"] = m.p100(abs(a.mean() - pooled.mean()))
            la, first = late[n, o], own[:100]
            llo, lhi = m.hierarchical_bootstrap(la, first[None, :], rng)
            num[f"FgLate{t}"], num[f"FgLateCi{t}"] = m.signed(la.mean() - first.mean()), span(llo, lhi)
            num[f"FgLateAbs{t}"] = m.p100(abs(la.mean() - first.mean()))
            cells += [f"{m.signed(a.mean() - pooled.mean())} {span(plo, phi)}", f"{m.signed(la.mean() - first.mean())} {span(llo, lhi)}"]
            out[f"fg_late_{n}_{o}"] = [la.mean() - first.mean(), llo, lhi]
        rows.append(" & ".join(cells) + r" \\")
    (gen / "tab_control.tex").write_text("\n".join([
        r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{vs typebot} & \multicolumn{2}{c}{vs heuristic} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Agent $-$ feature-greedy & final policy & late average & final policy & late average \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")

    # typebot in our seat over the same 2,000 battles as the feature-greedy rule: the best scripted player
    for n in ("slot", "slot_typebot"):
        for o in OPP:
            ref = control["typebot", o][1]
            a, t = final(n, o), m.MACRO[n] + m.OPP_MACRO[o]
            lo, hi = boot(lambda: a[pick(5, 5)][:, pick(500, 500)].mean() - ref[pick(2000, 2000)].mean())
            num[f"BestBotAbs{t}"], num[f"BestBotCi{t}"] = m.p100(abs(a.mean() - ref.mean())), span(lo, hi)
            num[f"TypebotSeat{m.OPP_MACRO[o]}"] = m.p100(ref.mean())

    # ---- 3. dice: the same rule-based player replays the same 500 pairings --------------
    flips, shares = [], []
    for mode in ("typebot", "heuristic"):
        for o in OPP:
            a = wins(RUNS / f"baselines/scripted_{mode}.battles.jsonl", o, mode)
            b = control[mode, o][0]
            flips.append((a != b).mean())
            p = (a.mean() + b.mean()) / 2
            shares.append((flips[-1] / 2) / (p * (1 - p)))
    disagree = [np.mean([(x[i] != x[j]).mean() for i in range(5) for j in range(i)]) for x in (final("slot", o) for o in OPP)]
    num["FlipMin"], num["FlipMax"] = f"{100 * min(flips):.0f}", f"{100 * max(flips):.0f}"
    num["DiceShareMin"], num["DiceShareMax"] = f"{100 * min(shares):.0f}", f"{100 * max(shares):.0f}"
    num["SeedDisagreeMin"], num["SeedDisagreeMax"] = f"{100 * min(disagree):.0f}", f"{100 * max(disagree):.0f}"
    out["flips"], out["dice_share"], out["seed_disagree"] = flips, shares, disagree

    # ---- 4. equal exposure: training win rate after the same number of typebot battles --
    def typebot_outcomes(name, seed):
        return np.array([w for _, mode, w in ra.SeedRun(name, seed, ROOT / m.RUNS[name] / f"seed_{seed}").episodes if mode == "typebot"], float)
    episodes = {(n, s): typebot_outcomes(n, s) for n in m.ORDER for s in SEEDS}
    for k, word in ((20_000, "Twenty"), (40_000, "Forty")):
        for n in ("slot", "slot_typebot"):
            v = [episodes[n, s][k - 2500:k].mean() for s in SEEDS if len(episodes[n, s]) >= k]
            num[f"Equal{word}{m.MACRO[n]}"] = m.p100(np.mean(v))
            out[f"equal_{k}_{n}"] = [np.mean(v), len(v)]
    # decisions until the last 1,000 typebot battles reach 45%
    reaches = {}
    for n in m.ORDER:
        reach = []
        for s in SEEDS:
            ep = [(d, w) for d, mode, w in ra.SeedRun(n, s, ROOT / m.RUNS[n] / f"seed_{s}").episodes if mode == "typebot"]
            w = np.array([x[1] for x in ep], float)
            roll = np.convolve(w, np.ones(1000) / 1000, "valid")
            hit = np.flatnonzero(roll >= 0.45)
            reach.append(ep[hit[0] + 999][0] if len(hit) else None)
        out[f"train45_{n}"] = reach
        reaches[n] = reach
        if None not in reach:
            num[f"TrainReach{m.MACRO[n]}"] = f"{np.median(reach) / 1000:.0f}k"
        else:
            num[f"TrainReach{m.MACRO[n]}"] = "n/r"
    num["ReachMaxScorer"] = f"{max(reaches['slot']) / 1000:.0f}k"
    num["ReachMinFlats"] = f"{min(reaches['shared'] + reaches['separate']) / 1000:.0f}k"
    kl = {n: [x["ppo_approx_kl"] for s in SEEDS for x in ra.SeedRun(n, s, ROOT / m.RUNS[n] / f"seed_{s}").metrics] for n in m.ORDER}
    out["kl_mean_max"] = {n: [float(np.mean(v)), float(max(v))] for n, v in kl.items()}
    everything = [x for v in kl.values() for x in v]
    out["kl_quantiles"] = np.percentile(everything, [2.5, 50, 97.5]).tolist()

    # ---- 5. untied-scorer ablation ------------------------------------------------------
    plt = m.setup_plt()
    base = RUNS / "untied_followup"
    ready = [s for s in SEEDS if (base / f"seed_{s}/DONE").exists()]
    steps = list(range(25_000, 150_001, 25_000))
    if len(ready) >= 3:
        early = {}
        for n in ("shared", "separate", "slot"):
            early[n] = {o: np.array([checkpoint_cube(ROOT / m.RUNS[n] / f"seed_{s}", steps, o) for s in SEEDS]) for o in OPP}
        early["untied"] = {o: np.array([checkpoint_cube(base / f"seed_{s}", steps, o) for s in ready]) for o in OPP}
        deep = RUNS / "deepflat_followup"
        deep_ready = [s for s in SEEDS if (deep / f"seed_{s}/DONE").exists()] if (deep).exists() else []
        if len(deep_ready) == 5:
            early["deepflat"] = {o: np.array([checkpoint_cube(deep / f"seed_{s}", steps, o) for s in deep_ready]) for o in OPP}
        both = {n: (e["typebot"] + e["heuristic"]) / 2 for n, e in early.items()}  # [seed, checkpoint, pairing]
        auc = {n: x.mean() for n, x in both.items()}
        for n, tag in (("shared", "Flat"), ("separate", "FlatCritic"), ("slot", "Scorer"), ("untied", "Untied"), ("deepflat", "Deep")):
            if n in auc:
                num[f"Early{tag}"] = m.p100(auc[n])
        def diff(a, b):
            f = lambda x, idx: x[pick(len(x), len(x))][:, :, idx].mean()
            def one():
                idx = pick(100, 100)
                return f(both[a], idx) - f(both[b], idx)
            return auc[a] - auc[b], *boot(one, 5000)
        def share_once():
            idx = pick(100, 100)
            f = lambda n: both[n][pick(len(both[n]), len(both[n]))][:, :, idx].mean()
            c = f("separate")
            return (f("untied") - c) / (f("slot") - c)
        share = (auc["untied"] - auc["separate"]) / (auc["slot"] - auc["separate"])
        slo, shi = boot(share_once, 5000)
        num["UntiedShare"], num["UntiedShareCi"] = f"{100 * share:.0f}", f"[{100 * slo:.0f}, {100 * shi:.0f}]".replace("-", "$-$")
        num["SharingShare"] = f"{100 - round(100 * share):.0f}"
        gains = [("SharingGain", "slot", "untied"), ("DirectGain", "untied", "separate"), ("EarlyGain", "slot", "separate")]
        if "deepflat" in auc:
            gains += [("DepthGain", "deepflat", "separate"), ("PathGain", "untied", "deepflat")]
        for tag, a, b in gains:
            d, lo, hi = diff(a, b)
            num[tag], num[tag + "Ci"], num[tag + "Abs"] = m.signed(d), span(lo, hi), m.p100(abs(d))
            out[tag] = [d, lo, hi]
        out.update(untied_seeds=ready, early_auc=auc, share=[share, slo, shi],
                   early_per_seed={n: x.mean((1, 2)).tolist() for n, x in both.items()})
        order = {}
        for o in OPP:
            a = np.array([wins(base / f"seed_{s}/evaluation_final.battles.jsonl", o) for s in ready])
            b = np.array([wins(base / f"seed_{s}/evaluation_shuffled.battles.jsonl", o) for s in ready])
            lo, hi = m.paired_bootstrap(b, a, rng)
            order[o] = b.mean() - a.mean(), lo, hi
            t = m.OPP_MACRO[o]
            num[f"UntiedWin{t}"], num[f"UntiedShuffled{t}"] = m.p100(a.mean()), m.p100(b.mean())
            num[f"UntiedMove{t}"], num[f"UntiedMoveCi{t}"] = m.signed(b.mean() - a.mean()), span(lo, hi)
            num[f"UntiedMoveAbs{t}"] = m.p100(abs(b.mean() - a.mean()))
        out["untied_move_order"] = {o: list(order[o]) for o in OPP}
        if "deepflat" in auc:
            order["deepflat"] = {}
            for o in OPP:
                a, b = (np.array([wins(deep / f"seed_{s}/{f}.battles.jsonl", o) for s in deep_ready]) for f in ("evaluation_final", "evaluation_shuffled"))
                lo, hi = m.paired_bootstrap(b, a, rng)
                order["deepflat"][o] = b.mean() - a.mean(), lo, hi
                t = m.OPP_MACRO[o]
                num[f"DeepWin{t}"], num[f"DeepShuffled{t}"] = m.p100(a.mean()), m.p100(b.mean())
                num[f"DeepMove{t}"], num[f"DeepMoveCi{t}"] = m.signed(b.mean() - a.mean()), span(lo, hi)
                num[f"DeepMoveAbs{t}"] = m.p100(abs(b.mean() - a.mean()))
            out["deepflat_move_order"] = {o: list(v) for o, v in order["deepflat"].items()}
        num["UntiedSeedsWord"] = {3: "three", 4: "four", 5: "five"}[len(ready)]
        fig_why(plt, figs, steps, both, order)
    else:
        print(f"untied ablation: {len(ready)} seeds ready, skipped")

    check = RUNS / "slot_machinecheck_followup"
    done = [s for s in (42, 43) if (check / f"seed_{s}/DONE").exists()]
    if done:
        st = steps[:4]
        new = np.mean([[checkpoint_cube(check / f"seed_{s}", st, o).mean() for o in OPP] for s in done])
        old = [np.mean([checkpoint_cube(ROOT / m.RUNS["slot"] / f"seed_{s}", st, o).mean() for o in OPP]) for s in SEEDS]
        num["MachineNew"], num["MachineOld"] = m.p100(new), m.p100(np.mean(old))
        out["machine_check"] = [new, float(np.mean(old)), old, done]

    # ---- 6. exploiter -------------------------------------------------------------------
    base = RUNS / "exploiter_followup"
    done = [s for s in (101, 102, 103) if (base / f"seed_{s}/DONE").exists()]
    if done:
        rows, vals = [], []
        for s in done:
            d, mirror = (json.loads((base / f"seed_{s}/{f}.json").read_text()) for f in ("exploiter_vs_victim", "victim_vs_victim"))
            tb = wins(base / f"seed_{s}/evaluation_final.battles.jsonl", "typebot").mean()
            vals.append((d["win_rate_stalemate_half"], d["win_rate_decided"], d["stalemates"], mirror["win_rate_stalemate_half"], mirror["stalemates"], tb))
            rows.append(f"seed {s - 59} & " + " & ".join([m.p100(vals[-1][0]), str(d["stalemates"]), m.p100(vals[-1][3]), str(mirror["stalemates"]), m.p100(tb)]) + r" \\")
        v = np.array(vals)
        num["Exploit"], num["ExploitMin"], num["ExploitMax"] = m.p100(v[:, 0].mean()), m.p100(v[:, 0].min()), m.p100(v[:, 0].max())
        num["ExploitTb"], num["Mirror"] = m.p100(v[:, 5].mean()), m.p100(v[:, 3].mean())
        num["MirrorStall"] = m.p100(v[:, 4].mean() / 500)
        ref = np.array([checkpoint_cube(ROOT / m.RUNS["slot_typebot"] / f"seed_{s}", [150_000], "typebot").mean() for s in SEEDS])
        num["ExploitRef"], num["ExploitRefLate"] = m.p100(ref.mean()), m.p100(late["slot_typebot", "typebot"].mean())
        out["exploiter"] = dict(rows=v.tolist(), seeds=done, reference=ref.tolist())
        (gen / "tab_exploiter.tex").write_text("\n".join([
            r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
            r" & \multicolumn{2}{c}{exploiter vs victim} & \multicolumn{2}{c}{victim vs itself} & exploiter \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"Victim (\ScorerTB) & win \% & stalemates & win \% & stalemates & vs typebot \\", r"\midrule",
            *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")

    # ---- 7. low-noise continuation ------------------------------------------------------
    arms = {k: RUNS / f for k, f in (("quiet", "lownoise_followup"), ("control", "lownoise_control_followup"))}
    done = [s for s in SEEDS if all((d / f"seed_{s}/DONE").exists() for d in arms.values())]
    if len(done) >= 3:
        load = lambda d, f: np.array([[wins(d / f"seed_{s}/{f}.battles.jsonl", o) for o in OPP] for s in done]).mean(1)
        before = (load(arms["quiet"], "evaluation_before") + load(arms["control"], "evaluation_before")) / 2
        after = {k: load(d, "evaluation_final") for k, d in arms.items()}
        out["lownoise"] = dict(seeds=done, before=before.mean(1).tolist(), **{k: v.mean(1).tolist() for k, v in after.items()})
        for key, x, y in (("LowNoise", after["quiet"], before), ("Control", after["control"], before),
                          ("LowNoiseNet", after["quiet"], after["control"])):
            lo, hi = m.paired_bootstrap(x, y, rng)
            num[key], num[key + "Ci"] = m.signed(x.mean() - y.mean()), span(lo, hi)
            num[key + "Abs"] = f"{100 * abs(x.mean() - y.mean()):.1f}"
            out["lownoise"][key] = [x.mean() - y.mean(), lo, hi]
        first = [i for i, s in enumerate(done) if s <= 44]  # what the first rule was applied to
        alone = load(arms["quiet"], "evaluation_before")
        num["LowNoiseFirstAbs"] = f"{100 * (after['quiet'][first].mean() - alone[first].mean()):.1f}"
        num["LowNoiseFirst"] = m.signed(after["quiet"][first].mean() - alone[first].mean())
        num["LowNoiseBefore"], num["LowNoiseAfter"], num["ControlAfter"] = (
            m.p100(v.mean()) for v in (before, after["quiet"], after["control"]))
        num["LowNoiseSeedsWord"] = {3: "three", 4: "four", 5: "five"}[len(done)]

    untied_full(num, out, gen, figs, late)
    untied_2m(num, out, gen, figs, late)
    main_table(gen, late, control)
    move_order_table(gen, num, out)
    # the rule's own typebot-heuristic gap, beside the learners' gaps
    p = gen / "tab_generalisation.tex"
    text = p.read_text(encoding="utf-8")
    if "Feature-greedy" not in text:
        a, b = (control["fg_attack", o][1].mean() for o in OPP)
        row = f"\\textit{{Feature-greedy rule}} & {m.p100(a)} & {m.p100(b)} & {m.signed(b - a)} \\\\\n"
        lines = []
        for line in text.splitlines():  # rule-based bots over the same 2,000 battles as in Table 1
            for label, mode in (("Typebot (rule-based)", "typebot"), ("Heuristic bot (rule-based)", "heuristic")):
                if label in line:
                    x, y = (control[mode, o][1].mean() for o in OPP)
                    line = f"\\textit{{{label}}} & {m.p100(x)} & {m.p100(y)} & {m.signed(y - x)} \\\\"
            lines.append(line)
        p.write_text("\n".join(lines).replace("\\bottomrule", row + "\\bottomrule") + "\n", encoding="utf-8")
    behaviour_table(gen, num, out)
    lines = [f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in num.macros.items()]
    (gen / "followup.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (gen / "followup_stats.json").write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} numbers")


# ---- Untied to 1M decisions (reports/untied_1m_guide.md, rules fixed before the runs) ----------
LATE_STEPS = range(525_000, 1_000_001, 25_000)
SHARE_BANDS = (0.25, 0.75)  # share kept: <= 25% sharing, 25-75% both, >= 75% direct path
MOVE_TIED = 0.05            # a mean fall of 5 points or more: still tied to move slots


def latest_run(prefix: str) -> Path | None:
    """Newest run_scale folder for RUN_NAME=prefix (runs/experiments/<prefix>_<timestamp>)."""
    folders = sorted(f for f in RUNS.glob(f"{prefix}_2*") if f.is_dir())
    return folders[-1] if folders else None


def share_verdict(lo: float, hi: float) -> str:
    """The pre-registered reading; an interval crossing a band boundary is 'uncertain'."""
    low, high = SHARE_BANDS
    if lo >= high:
        return "direct"
    if hi <= low:
        return "sharing"
    if lo >= low and hi <= high:
        return "both"
    return "uncertain"


def share_kept(x: dict, reps: int = 10_000) -> tuple[float, float, float]:
    """(Untied - Flat+Critic) / (Scorer - Flat+Critic) with a 95% interval.

    x[n]: [seed, pairing] win rates averaged over both opponents, on the same pairings.
    Seeds are resampled within each condition and pairings jointly, as for every
    other comparison in the report.
    """
    point = (x["untied"].mean() - x["separate"].mean()) / (x["slot"].mean() - x["separate"].mean())
    pairs = x["slot"].shape[1]
    samples = []
    for _ in range(reps):
        idx = pick(pairs, pairs)
        f = {n: v[pick(len(v), len(v))][:, idx].mean() for n, v in x.items()}
        samples.append((f["untied"] - f["separate"]) / (f["slot"] - f["separate"]))
    lo, hi = ci(samples)
    return float(point), float(lo), float(hi)


def untied_full(num, out: dict, gen: Path, figs: Path, late: dict,
                folder: Path | None = None, move_folder: Path | None = None,
                label: str = "untied1m") -> None:
    """Untied trained to 1M decisions, read with the rules fixed in reports/untied_1m_guide.md.

    Main measure: greedy win rate averaged over all checkpoints after 500k decisions
    (100 battles each) and over both opponents. Final policies (500 battles per
    opponent) are reported beside it, and the move-order test if it has been run.
    Writes the UntiedFull* macros, tab_untied_full.tex and fig_untied_full.pdf.
    """
    folder = folder or latest_run(label)
    move_folder = move_folder or RUNS / f"move_order_{label}"
    if folder is None:
        print(f"untied at 1M: no runs/experiments/{label}_* folder yet, skipped")
        return
    ready = [s for s in SEEDS if (folder / f"seed_{s}/evaluation_final.battles.jsonl").exists()]
    if len(ready) < 3:
        print(f"untied at 1M: {len(ready)} seeds finished in {folder.name}, skipped")
        return
    if len(ready) < len(SEEDS):
        print(f"untied at 1M: only seeds {ready} finished; numbers use those")

    # main measure: late-checkpoint average, both opponents
    untied_late = {o: np.array([checkpoint_cube(folder / f"seed_{s}", LATE_STEPS, o).mean(0) for s in ready]) for o in OPP}
    both = {n: (late[n, "typebot"] + late[n, "heuristic"]) / 2 for n in ("separate", "slot", "shared")}
    both["untied"] = (untied_late["typebot"] + untied_late["heuristic"]) / 2
    share, lo, hi = share_kept({n: both[n] for n in ("untied", "separate", "slot")})
    verdict = share_verdict(lo, hi)
    res: dict = {"folder": str(folder), "seeds": ready,
                 "late": {n: float(v.mean()) for n, v in both.items()},
                 "late_per_seed": both["untied"].mean(1).tolist(),
                 "share": [share, lo, hi], "verdict": verdict}

    num["UntiedFullSeedsWord"] = {3: "three", 4: "four", 5: "five"}[len(ready)]
    num["UntiedFullLate"] = m.p100(both["untied"].mean())
    num["UntiedFullLateScorer"], num["UntiedFullLateFlatCritic"] = (m.p100(both[n].mean()) for n in ("slot", "separate"))
    for o in OPP:
        num[f"UntiedFullLate{m.OPP_MACRO[o]}"] = m.p100(untied_late[o].mean())
    num["UntiedFullShare"] = f"{100 * share:.0f}"
    num["UntiedFullShareCi"] = f"[{100 * lo:.0f}, {100 * hi:.0f}]".replace("-", "$-$")
    num["UntiedFullVerdict"] = {
        "direct": "the direct path explains the final lead; sharing mainly speeds up learning",
        "both": "both the direct path and sharing matter for the final lead",
        "sharing": "sharing one scorer explains the final lead",
        "uncertain": "the result is uncertain: the interval crosses a band boundary",
    }[verdict]
    for tag, a, b in (("Gap", "slot", "untied"), ("Gain", "untied", "separate")):
        d, (dlo, dhi) = both[a].mean() - both[b].mean(), m.hierarchical_bootstrap(both[a], both[b], rng)
        num[f"UntiedFullLate{tag}"], num[f"UntiedFullLate{tag}Ci"] = m.signed(d), span(dlo, dhi)
        res[f"late_{tag.lower()}"] = [float(d), dlo, dhi]

    # final policies, 500 battles per opponent, same pairings as every final evaluation
    fin = {o: np.array([wins(folder / f"seed_{s}/evaluation_final.battles.jsonl", o) for s in ready]) for o in OPP}
    fboth = {n: (final(n, "typebot") + final(n, "heuristic")) / 2 for n in ("separate", "slot")}
    fboth["untied"] = (fin["typebot"] + fin["heuristic"]) / 2
    fshare, flo, fhi = share_kept(fboth)
    fverdict = share_verdict(flo, fhi)
    res.update(final={n: float(v.mean()) for n, v in fboth.items()}, final_share=[fshare, flo, fhi],
               final_verdict=fverdict, views_agree=fverdict == verdict)
    for o in OPP:
        num[f"UntiedFullFinal{m.OPP_MACRO[o]}"] = m.p100(fin[o].mean())
    num["UntiedFullFinal"] = m.p100(fboth["untied"].mean())
    num["UntiedFullFinalShare"] = f"{100 * fshare:.0f}"
    num["UntiedFullFinalShareCi"] = f"[{100 * flo:.0f}, {100 * fhi:.0f}]".replace("-", "$-$")
    num["UntiedFullViewsAgree"] = "agree" if fverdict == verdict else "disagree"

    # move-order test on the 1M policies, if run (experiments/run_move_order_test.py)
    moved = [move_folder / f"{label}_seed{s}.battles.jsonl" for s in ready]
    if all(p.exists() for p in moved):
        changes = {}
        for o in OPP:
            a = fin[o]
            b = np.array([wins(p, o) for p in moved])
            mlo, mhi = m.paired_bootstrap(b, a, rng)
            changes[o] = [float(b.mean() - a.mean()), mlo, mhi]
            t = m.OPP_MACRO[o]
            num[f"UntiedFullMove{t}"], num[f"UntiedFullMoveCi{t}"] = m.signed(b.mean() - a.mean()), span(mlo, mhi)
        fall = -np.mean([changes[o][0] for o in OPP])
        res["move_order"] = {**changes, "mean_fall": float(fall), "still_tied": bool(fall >= MOVE_TIED)}
        num["UntiedFullMoveFall"] = m.p100(fall)
        num["UntiedFullMoveTied"] = "still tied to move slots" if fall >= MOVE_TIED else "no longer tied to move slots"
    else:
        print(f"untied at 1M: move-order results not found in {move_folder}, skipped that part")
    out["untied_full"] = res

    rows = []
    for n, label_tex in (("separate", r"\FlatCritic"), ("untied", r"\Untied"), ("slot", r"\Scorer")):
        if n == "untied":
            cells = [m.p100(untied_late[o].mean()) for o in OPP] + [m.p100(fin[o].mean()) for o in OPP]
        else:
            cells = [m.p100(late[n, o].mean()) for o in OPP] + [m.p100(final(n, o).mean()) for o in OPP]
        rows.append(f"{label_tex} & " + " & ".join(cells) + r" \\")
    share_row = (f"Share of the lead kept & \\multicolumn{{2}}{{c}}{{{100 * share:.0f}\\% [{100 * lo:.0f}, {100 * hi:.0f}]}} & "
                 f"\\multicolumn{{2}}{{c}}{{{100 * fshare:.0f}\\% [{100 * flo:.0f}, {100 * fhi:.0f}]}} \\\\").replace("-", "$-$")
    (gen / "tab_untied_full.tex").write_text("\n".join([
        "% Generated by report/followup_stats.py -- do not edit.",
        r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{after 500k (checkpoints)} & \multicolumn{2}{c}{final policy (500 battles)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Agent & typebot & heuristic & typebot & heuristic \\", r"\midrule",
        *rows, r"\midrule", share_row, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")
    fig_untied_full(m.setup_plt(), figs, folder, ready)
    print(f"untied at 1M: {len(ready)} seeds, share kept {100 * share:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}] -> {verdict}")


def fig_untied_full(plt, folder: Path, run: Path, seeds) -> None:
    """Learning curves to 1M: Scorer, Untied and Flat+Critic, mean over seeds and both opponents."""
    steps = list(range(25_000, 1_000_001, 25_000))

    def curve(seed_dirs):
        rows = []
        for d in seed_dirs:
            per = []
            for st in steps:
                p = d / f"evaluation_{st:09d}decisions.battles.jsonl"
                per.append(np.mean([wins(p, o, n=100).mean() for o in OPP]) if p.exists() else np.nan)
            rows.append(per)
        return np.nanmean(np.array(rows), axis=0)

    colours = {**ra.COLOURS, "untied": "#7b3fa0"}
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for n, label, dirs in (("slot", "Scorer", [ROOT / m.RUNS["slot"] / f"seed_{s}" for s in SEEDS]),
                           ("untied", "Untied", [run / f"seed_{s}" for s in seeds]),
                           ("separate", "Flat+Critic", [ROOT / m.RUNS["separate"] / f"seed_{s}" for s in SEEDS])):
        ax.plot([s / 1000 for s in steps], 100 * curve(dirs), color=colours[n], label=label,
                linestyle=(0, (1, 1)) if n == "untied" else "-")
    ax.axvspan(500, 1000, color=ra.GRID, alpha=0.5, linewidth=0)
    ax.text(750, 71, "late average (after 500k)", ha="center", fontsize=7, color=ra.TEXT_2)
    ax.set_xlabel("training decisions (thousands)")
    ax.set_ylabel("greedy win rate (%)")
    ax.set_ylim(20, 75)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.2)
    m.save(fig, folder, "fig_untied_full")


# ---- Untied continued to 2M decisions (exploratory; rule in reports/untied_2m_plan.md) --------
EXT_STEPS = range(1_525_000, 2_000_001, 25_000)
CATCH_UP = 0.02  # within 2 points, with an interval that includes 0: "caught up"


def finished_at(folder: Path, seed: int, decisions: int) -> bool:
    """True if the seed's latest experiment_log record is a completed run at >= decisions."""
    log = folder / "experiment_log.jsonl"
    if not log.exists():
        return False
    last = None
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("seed") == seed:
                last = r
    return bool(last and last.get("status") == "completed" and (last.get("decisions") or 0) >= decisions)


def untied_2m(num, out: dict, gen: Path, figs: Path, late: dict, folder: Path | None = None) -> None:
    """Is Untied still behind Scorer after 2M decisions?

    Untied: mean over its checkpoints from 1.525M to 2M decisions (both opponents).
    Scorer: its late average after 500k at 1M. Scorer was not trained past 1M; its
    curve is flat from about 150k (slope about -0.1 points per 100k after 500k), so
    its 1M plateau stands in for its level at 2M. That assumption is stated in the
    report. The final 2M Untied policy (500 battles) is compared with Scorer's
    final 1M policy beside it.
    """
    folder = folder or latest_run("untied2m")
    if folder is None:
        print("untied at 2M: no runs/experiments/untied2m_* folder yet, skipped")
        return
    ready = [s for s in SEEDS if finished_at(folder, s, 2_000_000)]
    if len(ready) < 3:
        print(f"untied at 2M: {len(ready)} seeds finished at 2M in {folder.name}, skipped")
        return
    ext = {o: np.array([checkpoint_cube(folder / f"seed_{s}", EXT_STEPS, o).mean(0) for s in ready]) for o in OPP}
    untied = (ext["typebot"] + ext["heuristic"]) / 2
    scorer = (late["slot", "typebot"] + late["slot", "heuristic"]) / 2
    gap, (lo, hi) = scorer.mean() - untied.mean(), m.hierarchical_bootstrap(scorer, untied, rng)
    if lo <= 0 <= hi and abs(gap) <= CATCH_UP:
        verdict = "caught up"
    elif lo > 0:
        verdict = "still behind"
    elif hi < 0:
        verdict = "ahead"
    else:
        verdict = "inconclusive"
    # slope over the last 500k: is Untied still improving at 2M?
    steps = list(EXT_STEPS)
    slopes = []
    for s in ready:
        ys = [np.mean([wins(folder / f"seed_{s}/evaluation_{st:09d}decisions.battles.jsonl", o, n=100).mean() for o in OPP])
              for st in steps if (folder / f"seed_{s}/evaluation_{st:09d}decisions.battles.jsonl").exists()]
        xs = [st / 1e5 for st in steps if (folder / f"seed_{s}/evaluation_{st:09d}decisions.battles.jsonl").exists()]
        slopes.append(float(np.polyfit(xs, ys, 1)[0]))
    fin = {o: np.array([wins(folder / f"seed_{s}/evaluation_final.battles.jsonl", o) for s in ready]) for o in OPP}
    ufin = (fin["typebot"] + fin["heuristic"]) / 2
    sfin = (final("slot", "typebot") + final("slot", "heuristic")) / 2
    fgap, (flo, fhi) = sfin.mean() - ufin.mean(), m.hierarchical_bootstrap(sfin, ufin, rng)
    # Move-order test on the 2M policies, if run. Same rule as at 1M (a mean fall of
    # 5 points or more: still tied), plus the change in the fall since 1M on the
    # same seeds and pairings (exploratory; reports/untied_2m_plan.md).
    move2 = [RUNS / "move_order_untied2m" / f"untied2m_seed{s}.battles.jsonl" for s in ready]
    move1 = [RUNS / "move_order_untied1m" / f"untied1m_seed{s}.battles.jsonl" for s in ready]
    one = latest_run("untied1m")
    move_res = None
    if one is not None and all(p.exists() for p in move2 + move1):
        fall2 = np.mean([fin[o] - np.array([wins(p, o) for p in move2]) for o in OPP], axis=0)
        fin1 = {o: np.array([wins(one / f"seed_{s}/evaluation_final.battles.jsonl", o) for s in ready]) for o in OPP}
        fall1 = np.mean([fin1[o] - np.array([wins(p, o) for p in move1]) for o in OPP], axis=0)
        clo, chi = m.paired_bootstrap(fall2, fall1, rng)
        change = float(fall2.mean() - fall1.mean())
        trend = "less tied than at 1M" if chi < 0 else "more tied than at 1M" if clo > 0 else "no clear change since 1M"
        move_res = {"fall_2m": float(fall2.mean()), "fall_1m": float(fall1.mean()),
                    "change": [change, clo, chi], "still_tied": bool(fall2.mean() >= MOVE_TIED), "trend": trend}
        num["UntiedTwoMoveFall"], num["UntiedTwoMoveFallOne"] = m.p100(fall2.mean()), m.p100(fall1.mean())
        num["UntiedTwoMoveChange"], num["UntiedTwoMoveChangeCi"] = m.signed(change), span(clo, chi)
        num["UntiedTwoMoveTied"] = "still tied to move slots" if fall2.mean() >= MOVE_TIED else "no longer tied to move slots"
        num["UntiedTwoMoveTrend"] = trend
        print(f"untied at 2M: move-order fall {100 * fall2.mean():.1f} (1M: {100 * fall1.mean():.1f}), "
              f"change {100 * change:+.1f} [{100 * clo:+.1f}, {100 * chi:+.1f}] -> {trend}")
    else:
        print("untied at 2M: move-order results for 2M (or 1M) not found, skipped that part")
    out["untied_2m"] = {"folder": str(folder), "seeds": ready, "late": float(untied.mean()), "move_order": move_res,
                        "late_per_seed": untied.mean(1).tolist(), "gap": [float(gap), lo, hi], "verdict": verdict,
                        "slope_per_100k": slopes, "final": float(ufin.mean()), "final_gap": [float(fgap), flo, fhi]}
    num["UntiedTwoSeedsWord"] = {3: "three", 4: "four", 5: "five"}[len(ready)]
    num["UntiedTwoLate"] = m.p100(untied.mean())
    for o in OPP:
        num[f"UntiedTwoLate{m.OPP_MACRO[o]}"] = m.p100(ext[o].mean())
        num[f"UntiedTwoFinal{m.OPP_MACRO[o]}"] = m.p100(fin[o].mean())
    num["UntiedTwoGap"], num["UntiedTwoGapCi"] = m.signed(gap), span(lo, hi)
    num["UntiedTwoFinal"] = m.p100(ufin.mean())
    num["UntiedTwoFinalGap"], num["UntiedTwoFinalGapCi"] = m.signed(fgap), span(flo, fhi)
    num["UntiedTwoSlope"] = f"{100 * np.mean(slopes):+.1f}".replace("-", "$-$")
    num["UntiedTwoVerdict"] = verdict
    fig_untied_2m(m.setup_plt(), figs, folder, ready)
    print(f"untied at 2M: {len(ready)} seeds, Scorer - Untied {100 * gap:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] -> {verdict}")


def fig_untied_2m(plt, folder: Path, run: Path, seeds) -> None:
    """Untied to 2M; Scorer and Flat+Critic to 1M, where their runs end."""
    def curve(seed_dirs, steps):
        rows = []
        for d in seed_dirs:
            rows.append([np.mean([wins(d / f"evaluation_{st:09d}decisions.battles.jsonl", o, n=100).mean() for o in OPP])
                         if (d / f"evaluation_{st:09d}decisions.battles.jsonl").exists() else np.nan for st in steps])
        return np.nanmean(np.array(rows), axis=0)

    colours = {**ra.COLOURS, "untied": "#7b3fa0"}
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    one, two = list(range(25_000, 1_000_001, 25_000)), list(range(25_000, 2_000_001, 25_000))
    for n, label, dirs, steps in (("slot", "Scorer", [ROOT / m.RUNS["slot"] / f"seed_{s}" for s in SEEDS], one),
                                  ("untied", "Untied", [run / f"seed_{s}" for s in seeds], two),
                                  ("separate", "Flat+Critic", [ROOT / m.RUNS["separate"] / f"seed_{s}" for s in SEEDS], one)):
        y = 100 * curve(dirs, steps)
        ax.plot([s / 1000 for s in steps], y, color=colours[n], label=label,
                linestyle=(0, (1, 1)) if n == "untied" else "-")
        if n == "slot":  # Scorer's plateau (mean after 500k), what Untied at 2M is compared with
            ax.hlines(np.mean(y[20:]), 1000, 2000, color=colours[n], linewidth=1, linestyle=(0, (4, 2)), alpha=0.7)
    ax.axvspan(1500, 2000, color=ra.GRID, alpha=0.5, linewidth=0)
    ax.axvline(1000, color=ra.TEXT_2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.text(1020, 74, "Scorer and Flat+Critic\nruns end at 1M", fontsize=6.5, color=ra.TEXT_2, va="top")
    ax.set_xlabel("training decisions (thousands)")
    ax.set_ylabel("greedy win rate (%)")
    ax.set_ylim(20, 75)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.2)
    m.save(fig, folder, "fig_untied_2m")


HEALING = {"synthesis", "roost", "slackoff"}


def behaviour_table(gen: Path, num, out: dict) -> None:
    """Appendix behaviour table: agents, the control and the scripted players, both opponents pooled."""
    def summary(recs):
        moves = sum(v for r in recs for k, v in r["action_summary"].items() if not k.startswith("SWITCH"))
        status = Counter()
        for r in recs:
            status.update(r["status_setup_move_counts"])
        t = lambda k: sum(r[k] for r in recs)
        return dict(slot0=t("slot0_selected_decisions") / t("slot0_legal_decisions"),
                    switches=t("voluntary_switches") / t("decisions"),
                    leaves=t("bad_matchup_switches") / t("bad_matchup_opportunities"),
                    status=sum(status.values()) / moves,
                    healing=sum(v for k, v in status.items() if k in HEALING) / moves,
                    turns=t("turns") / len(recs))
    rows, seed_status = [], {}
    def add(label, recs):
        b = summary(recs)
        rows.append(" & ".join([label] + [f"{100 * b[k]:.0f}\\%" for k in ("slot0", "switches", "leaves", "status", "healing")]
                               + [f"{b['turns']:.1f}"]) + r" \\")
        return b
    for n in m.ORDER:
        per_seed = [[r for r in records(ROOT / m.RUNS[n] / f"seed_{s}/evaluation_final.battles.jsonl") if r["mode"] == "greedy"] for s in SEEDS]
        b = add(m.TEX[n], [r for x in per_seed for r in x])
        seed_status[n] = [summary(x)["status"] for x in per_seed]
        num[f"StatusShare{m.MACRO[n]}"], num[f"HealShare{m.MACRO[n]}"] = f"{100 * b['status']:.0f}", f"{100 * b['healing']:.0f}"
        num[f"StatusRange{m.MACRO[n]}"] = f"{100 * min(seed_status[n]):.0f}--{100 * max(seed_status[n]):.0f}"
    out["status_per_seed"] = seed_status
    rows.append(r"\midrule")
    for label, mode in (("Feature-greedy rule", "fg_attack"), ("\\quad with switching", "fg_switch"), ("Typebot", "typebot"), ("Heuristic bot", "heuristic")):
        add(rf"\textit{{{label}}}", [r for s in (2027, 2028, 2029, 2030) for r in records(FG / f"eval_seed{s}.battles.jsonl") if r["mode"] == mode])
    b = add(r"\textit{Random}", list(records(RUNS / "baselines/scripted_random.battles.jsonl")))
    num["StatusShareRandom"] = f"{100 * b['status']:.0f}"
    (gen / "tab_behaviour_all.tex").write_text("\n".join([
        r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
        r"Player & slot 0 & voluntary switches & leaves bad matchup & non-damaging moves & healing moves & turns \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")


def move_order_table(gen: Path, num, out: dict) -> None:
    """Appendix move-order table: the four 1M-decision agents, then the early policies."""
    stats = json.loads((gen / "stats.json").read_text())["move_order"]["conditions"]
    lines = (gen / "tab_move_order.tex").read_text(encoding="utf-8")
    if "150k" in lines:
        return
    rows = [r"\midrule"]
    for label, folder, seeds, key in ((r"\Deep, 150k", "deepflat_followup", SEEDS, None), (r"\Untied, 150k", "untied_followup", SEEDS, None),
                                      (r"\Scorer, 100k (2 seeds)", "slot_machinecheck_followup", (42, 43), "ScorerEarly")):
        cells = [label]
        for o in OPP:
            try:
                a, b = (np.array([wins(RUNS / folder / f"seed_{s}/{f}.battles.jsonl", o) for s in seeds]) for f in ("evaluation_final", "evaluation_shuffled"))
            except FileNotFoundError:
                break
            lo, hi = m.paired_bootstrap(b, a, rng)
            if key:
                num[f"{key}Move{m.OPP_MACRO[o]}"], num[f"{key}MoveCi{m.OPP_MACRO[o]}"] = m.signed(b.mean() - a.mean()), span(lo, hi)
                out[f"{key}_{o}"] = [a.mean(1).tolist(), b.mean(1).tolist(), lo, hi]
            cells += [f"{m.p100(a.mean())} $\\to$ {m.p100(b.mean())}", f"{m.signed(b.mean() - a.mean())} {span(lo, hi)}"]
        else:
            rows.append(" & ".join(cells) + r" \\")
    (gen / "tab_move_order.tex").write_text(lines.replace(r"\bottomrule", "\n".join(rows) + "\n" + r"\bottomrule"), encoding="utf-8")


def main_table(gen: Path, late: dict, control: dict) -> None:
    def base(mode, o):
        return m.p100(wins(RUNS / f"baselines/scripted_{mode}.battles.jsonl", o, mode).mean())
    conditions = ra.discover(Path("/x"), [f"{k}={ROOT / v}" for k, v in m.RUNS.items()])
    rows = []
    for n in m.ORDER:
        cells = [m.TEX[n]]
        for o in OPP:
            f = final(n, o)
            text = f"{m.p100(f.mean())} $\\pm$ {m.p100(f.mean(1).std(ddof=1))}"
            cells += [text, m.p100(late[n, o].mean())]
        rows.append(" & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    for label, mode in ((r"Feature-greedy rule$^\dagger$", "fg_attack"), (r"Typebot$^\dagger$", "typebot"), (r"Heuristic bot$^\dagger$", "heuristic"),
                        ("Always first move", "first_move"), ("Highest base power", "maxpower"), ("Random", "random")):
        cells = [rf"\textit{{{label}}}"]
        for o in OPP:
            value = m.p100(control[mode, o][1].mean()) if mode in ("fg_attack", "typebot", "heuristic") else base(mode, o)
            cells += [value, "--"]
        rows.append(" & ".join(cells) + r" \\")
    (gen / "tab_main.tex").write_text("\n".join([
        r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{vs typebot (in training)} & \multicolumn{2}{c}{vs heuristic bot (held out)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Agent & final & late avg. & final & late avg. \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")


def fig_why(plt, folder: Path, steps, both: dict, order: dict) -> None:
    """(a) learning curves of the ablation; (b) move-order change of all networks."""
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.25), gridspec_kw={"width_ratios": [1.15, 1]})
    colours = {**ra.COLOURS, "untied": "#7b3fa0", "deepflat": "#6b6b6b"}
    labels = {**m.SHORT, "untied": "Untied", "deepflat": "Deep-Flat"}
    marks = {"shared": "o", "separate": "^", "slot": "s", "slot_typebot": "D", "untied": "v", "deepflat": "P"}
    styles = {**m.STYLE, "untied": (0, (1, 1)), "deepflat": (0, (3, 1, 1, 1))}
    ax = axes[0]
    for n in [k for k in ("slot", "untied", "separate", "shared", "deepflat") if k in both]:
        y = 100 * both[n].mean(2)  # [seed, checkpoint]
        x = np.array(steps) / 1000
        ax.fill_between(x, y.min(0), y.max(0), color=colours[n], alpha=0.13, linewidth=0)
        ax.plot(x, y.mean(0), color=colours[n], linestyle=styles[n], marker=marks[n], markersize=3.6,
                linewidth=1.4, label=f"{labels[n]} ({y.mean():.1f})")
    ax.set_xlabel("training decisions (thousands)")
    ax.set_ylabel("greedy win rate (%)")
    ax.set_title("(a) early learning")
    ax.set_xticks([25, 50, 75, 100, 125, 150])
    handles = ax.get_legend_handles_labels()
    ax.set_ylim(12, 72)
    ax = axes[1]
    stats = json.loads((ROOT / "report/generated/stats.json").read_text())["move_order"]["conditions"]
    names = [k for k in ("shared", "separate", "deepflat", "untied", "slot", "slot_typebot") if k != "deepflat" or k in order]
    for row, n in enumerate(names):
        for o, dy, mk in (("typebot", -0.17, "o"), ("heuristic", 0.17, "s")):
            if n in ("untied", "deepflat"):
                c, lo, hi = (order if n == "untied" else order[n])[o]
            else:
                e = stats[f"{n}_{o}"]
                c, lo, hi = e["change"], e["low"], e["high"]
            ax.plot([100 * lo, 100 * hi], [row + dy] * 2, color=colours[n], linewidth=1.4, solid_capstyle="butt")
            ax.plot(100 * c, row + dy, marker=mk, color=colours[n], markersize=4.2, linestyle="none")
    ax.axvline(0, color=ra.TEXT_2, linewidth=0.8)
    ax.set_yticks(range(len(names)), [labels[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("change in win rate (points)")
    for mk, name in (("o", "vs typebot"), ("s", "vs heuristic")):
        ax.plot([], [], marker=mk, color=ra.TEXT_2, linestyle="none", markersize=4.2, label=name)
    ax.legend(loc="lower left", frameon=False, handletextpad=0.1, borderaxespad=0.0)
    ax.set_title("(b) after rearranging moves")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(pad=0.2, w_pad=1.0, rect=(0, 0.09, 1, 1))
    fig.legend(*handles, loc="lower center", ncol=5, frameon=False, handlelength=1.9, handletextpad=0.4, columnspacing=0.8, borderaxespad=0.0)
    m.save(fig, folder, "fig_why")


if __name__ == "__main__":
    main()
