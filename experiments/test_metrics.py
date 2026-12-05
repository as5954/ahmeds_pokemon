from __future__ import annotations

import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.evaluate import load_baseline_cache
from experiments.metrics import wilson_interval
from experiments.run_scale import PortPool, checkpoint_targets


class WilsonIntervalTests(unittest.TestCase):
    def test_interval_is_symmetric_around_half_for_balanced_results(self) -> None:
        low, high = wilson_interval(50, 100)
        self.assertAlmostEqual(low + high, 1.0)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)

    def test_all_wins_and_no_wins_stay_inside_probability_bounds(self) -> None:
        self.assertAlmostEqual(wilson_interval(0, 100)[0], 0.0)
        self.assertAlmostEqual(wilson_interval(100, 100)[1], 1.0)

    def test_rejects_invalid_counts(self) -> None:
        with self.assertRaises(ValueError):
            wilson_interval(1, 0)
        with self.assertRaises(ValueError):
            wilson_interval(2, 1)


class ExperimentCostControlTests(unittest.TestCase):
    def test_checkpoint_targets_include_interval_boundaries_and_final_duration(self) -> None:
        self.assertEqual(
            checkpoint_targets(30 * 60, 5 * 60),
            [300, 600, 900, 1200, 1500, 1800],
        )
        self.assertEqual(checkpoint_targets(620, 300), [300, 600, 620])

    def test_baseline_cache_starts_empty_and_rejects_unknown_schema(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            self.assertEqual(
                load_baseline_cache(path),
                {"schema_version": 1, "entries": {}},
            )
            path.write_text('{"schema_version": 2, "entries": {}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_baseline_cache(path)


class PortPoolTests(unittest.TestCase):
    def test_each_port_is_leased_to_one_job_at_a_time(self) -> None:
        pool = PortPool([8000, 8001])
        with pool.lease() as first, pool.lease() as second:
            self.assertEqual({first, second}, {8000, 8001})
            acquired = threading.Event()

            def third_job() -> None:
                with pool.lease():
                    acquired.set()

            worker = threading.Thread(target=third_job)
            worker.start()
            self.assertFalse(acquired.wait(0.2), "a busy port was leased twice")
        self.assertTrue(acquired.wait(5), "a released port was not reused")
        worker.join()


if __name__ == "__main__":
    unittest.main()
