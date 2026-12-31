"""Tests for experiments/status.py: move-order progress and running-first order.

Standard library only, like status.py itself.
"""
from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments import status


def make_run(runs: Path, name: str, seeds) -> Path:
    run = runs / name
    for seed in seeds:
        d = run / f"seed_{seed}"
        d.mkdir(parents=True)
        (d / "policy.pt").write_bytes(b"")
        (d / "evaluation_final.json").write_text("{}")
    return run


class StatusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.runs = Path(self.tmp.name) / "runs" / "experiments"
        self.runs.mkdir(parents=True)
        patcher = patch.object(status, "RUNS", self.runs)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def output(self, argv, ps):
        buffer = io.StringIO()
        with patch.object(status, "processes", return_value=ps), \
                patch.object(status.sys, "argv", ["status.py", *argv]), \
                contextlib.redirect_stdout(buffer):
            status.main()
        return buffer.getvalue()

    def test_move_order_progress_while_running(self):
        run = make_run(self.runs, "untied1m_20261230_134119", (42, 43, 44, 45, 46))
        folder = self.runs / "move_order_untied1m"
        (folder / "logs").mkdir(parents=True)
        for seed in (42, 43):  # finished
            (folder / f"untied1m_seed{seed}.json").write_text("{}")
            (folder / "logs" / f"untied1m_seed{seed}.log").write_text("")
        (folder / "logs" / "untied1m_seed44.log").write_text("")  # started, still running
        ps = [
            (5400, f"python -u experiments/run_move_order_test.py --launch-showdown --servers 4 "
                   f"--base-port 8900 --run untied1m={run} --output runs/experiments/move_order_untied1m"),
            (1500, f"/x/.venv/bin/python /x/experiments/evaluate.py --weights {run}/seed_44/policy.pt "
                   f"--output-json {folder}/untied1m_seed44.json --showdown-port 8900"),
        ]
        text = self.output([str(folder)], ps)
        self.assertIn("move_order_untied1m (move-order test): running", text)
        self.assertIn("untied1m: 2 of 5 seeds done", text)
        self.assertIn("running:  seed 44 (25 min so far)", text)
        self.assertIn("waiting:  seeds 45, 46", text)
        self.assertNotIn("FAILED", text)
        self.assertIn("overall: 2 of 5 evaluations done", text)
        # The Untied run itself must not report seed 44 as being evaluated.
        (run / "experiment_log.jsonl").write_text("".join(
            json.dumps({"seed": s, "status": "completed"}) + "\n" for s in (42, 43, 44, 45, 46)))
        text = self.output([str(run)], ps)
        self.assertIn("seed 44: FINISHED (completed)", text)

    def test_failed_job_after_runner_exits(self):
        make_run(self.runs, "slot_20261208_165622", (42, 43))
        folder = self.runs / "move_order"
        (folder / "logs").mkdir(parents=True)
        (folder / "move_order_config.json").write_text(json.dumps(
            {"runs": {"slot": "/elsewhere/runs/experiments/slot_20261208_165622"}}))
        (folder / "slot_seed42.json").write_text("{}")
        (folder / "logs" / "slot_seed42.log").write_text("")
        (folder / "logs" / "slot_seed43.log").write_text("Traceback ...")
        text = self.output([str(folder)], [])
        self.assertIn("not running", text)
        self.assertIn("slot: 1 of 2 seeds done", text)
        self.assertIn("FAILED:   seeds 43", text)

    def test_running_items_listed_first(self):
        old = make_run(self.runs, "shared_20261208_155856", (42,))
        live = make_run(self.runs, "untied2m_20261230_134119", (42,))
        mo = self.runs / "move_order"
        mo.mkdir()
        ps = [(60, f"python -u experiments/run_scale.py --architecture untied "
                   f"--total-decisions 2000000 --output runs/experiments/{live.name} --resume")]
        text = self.output([], ps)
        self.assertIn(f"Running now: {live.name}", text)
        order = [text.index(f"=== {name}") for name in (live.name, old.name, mo.name)]
        self.assertEqual(order, sorted(order))
        self.assertIn(f"=== {live.name}: running", text)

    def test_default_lists_every_move_order_folder(self):
        for name in ("move_order", "move_order_untied1m"):
            (self.runs / name).mkdir()
        (self.runs / "move_orderly").mkdir()  # not a move-order folder
        names = [p.name for p in status.move_order_folders()]
        self.assertEqual(names, ["move_order", "move_order_untied1m"])

    def test_default_output_folder_when_no_output_flag(self):
        self.assertEqual(status.move_order_output("python experiments/run_move_order_test.py --servers 2"),
                         "move_order")


if __name__ == "__main__":
    unittest.main()
