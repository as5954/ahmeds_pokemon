"""Run the pre-registered follow-ups (reports/ablation_exploiter_preregistration.md).

Needs running Showdown servers, one per port; each port runs one job at a time.
Finished jobs are skipped, so the command can be repeated.

    python experiments/run_followups.py --ports 8900 8901
"""
from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "pokemon_3v3_pool_ppo/prototype_3v3.py"
EVALUATOR = ROOT / "experiments/evaluate.py"
RUNS = ROOT / "runs/experiments"
SCORER = RUNS / "slot_20261208_165622"
TYPEBOT = RUNS / "slot_typebot_20261218_144651"
UNTIED, EXPLOITER, CHECK, LOWNOISE, CONTROL, DEEPFLAT = (RUNS / n for n in (
    "untied_followup", "exploiter_followup", "slot_machinecheck_followup", "lownoise_followup",
    "lownoise_control_followup", "deepflat_followup"))
QUIET = ("--rollout", 2048, "--minibatch", 512, "--lr", 1e-4)


def train(out, steps, seed, *extra):
    """25,000-decision segments that resume from the checkpoint, as run_scale.py trains."""
    commands = []
    for target in range(25000, steps + 1, 25000):
        resume = [] if target == 25000 else ["--resume", str(out / "training_checkpoint.pt")]
        commands.append([str(TRAINER), "train", "--steps", str(target), "--eval-every", str(2**62),
                         "--skip-evaluation", "--seed", str(seed), "--output", str(out),
                         *map(str, extra), *resume])
    return commands


def evaluate(out, name, weights, battles, *extra):
    return [str(EVALUATOR), "--weights", str(weights), "--opponents", "typebot", "heuristic",
            "--modes", "greedy", "--battles", str(battles), "--seed", "2027",
            "--output-json", str(out / f"{name}.json"),
            "--output-battles-jsonl", str(out / f"{name}.battles.jsonl"),
            "--baseline-cache", str(out / "agent_mode_baselines.json"), *extra]


def duel(out, name, a, b):
    return [str(ROOT / "experiments/head_to_head.py"), "--weights", str(a), "--opponent-weights", str(b),
            "--output", str(out / f"{name}.json")]


def curve(out, steps):
    return [evaluate(out, f"evaluation_{s:09d}decisions", out / f"policy_{s:08d}.pt", 100)
            for s in range(25000, steps + 1, 25000)]


def jobs():
    for folder, architecture in ((UNTIED, "untied"), (DEEPFLAT, "deepflat")):
        for seed in (42, 43, 44, 45, 46):
            out = folder / f"seed_{seed}"
            yield out, [*train(out, 150000, seed, "--architecture", architecture), *curve(out, 150000),
                        evaluate(out, "evaluation_final", out / "policy.pt", 500),
                        evaluate(out, "evaluation_shuffled", out / "policy.pt", 500, "--shuffle-moves-seed", "7")]
    for seed, victim_seed in ((101, 42), (102, 43), (103, 44)):
        out, victim = EXPLOITER / f"seed_{seed}", TYPEBOT / f"seed_{victim_seed}/policy.pt"
        yield out, [*train(out, 150000, seed, "--opponent", "historical", "--frozen-opponent", victim),
                    duel(out, "exploiter_vs_victim", out / "policy.pt", victim),
                    duel(out, "victim_vs_victim", victim, victim),
                    evaluate(out, "evaluation_final", out / "policy.pt", 500)]
    for seed in (42, 43):
        out = CHECK / f"seed_{seed}"
        yield out, [*train(out, 100000, seed), *curve(out, 100000),
                    evaluate(out, "evaluation_final", out / "policy.pt", 500),
                    evaluate(out, "evaluation_shuffled", out / "policy.pt", 500, "--shuffle-moves-seed", "7")]
    for seed in (42, 43, 44, 45, 46):
        for folder, settings in ((LOWNOISE, QUIET), (CONTROL, ())):
            out, start = folder / f"seed_{seed}", SCORER / f"seed_{seed}/policy.pt"
            yield out, [evaluate(out, "evaluation_before", start, 500),
                        *train(out, 100000, 1000 + seed, "--init-weights", start, *settings),
                        evaluate(out, "evaluation_final", out / "policy.pt", 500)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", type=int, nargs="+", default=[8900, 8901])
    args = parser.parse_args()
    todo: queue.Queue = queue.Queue()
    for job in jobs():
        if not (job[0] / "DONE").exists():
            todo.put(job)

    def worker(port: int) -> None:
        while True:
            try:
                out, commands = todo.get_nowait()
            except queue.Empty:
                return
            out.mkdir(parents=True, exist_ok=True)
            started = time.time()
            for command in commands:
                with (out / "console.log").open("a") as log:
                    code = subprocess.run([sys.executable, *command, "--showdown-port", str(port)],
                                          cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
                if code:
                    print(f"FAILED ({code}) {out.parent.name}/{out.name}: {' '.join(command)[:200]}", flush=True)
                    break
            else:
                (out / "DONE").write_text(f"{time.time() - started:.0f} s\n")
                print(f"done {out.parent.name}/{out.name} in {(time.time() - started) / 60:.1f} min", flush=True)

    threads = [threading.Thread(target=worker, args=(p,)) for p in args.ports]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
