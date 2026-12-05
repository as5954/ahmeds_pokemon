from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pokemon_3v3_pool_ppo"))
from pokemon_3v3_pool_ppo.ppo import ActorCritic3, explained_variance, ppo_update


class PPODiagnosticTests(unittest.TestCase):
    def test_explained_variance_handles_perfect_and_constant_targets(self) -> None:
        self.assertAlmostEqual(
            explained_variance([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
            1.0,
        )
        self.assertAlmostEqual(
            explained_variance([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]),
            0.0,
        )
        self.assertEqual(explained_variance([1.0, 1.0], [0.0, 2.0]), 0.0)

    def test_clip_fraction_counts_clipped_optimizer_samples(self) -> None:
        torch.manual_seed(3)
        model = ActorCritic3(input_dim=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        observations = torch.zeros((4, 4))
        masks = torch.ones((4, 26), dtype=torch.bool)
        actions = torch.zeros(4, dtype=torch.long)
        with torch.no_grad():
            distribution, values = model(observations, masks)
            old_logp = distribution.log_prob(actions) - 2.0
        batch = {
            "obs": observations.numpy(),
            "mask": masks.numpy(),
            "action": actions.numpy(),
            "logp": old_logp.numpy(),
            "value": values.numpy(),
            "reward": np.asarray([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "done": np.ones(4, dtype=np.float32),
        }

        metrics = ppo_update(
            model, optimizer, batch, 0.0, epochs=1, minibatch=4
        )

        self.assertEqual(metrics["clip_fraction"], 1.0)
        self.assertTrue(np.isfinite(list(metrics.values())).all())
        self.assertGreaterEqual(metrics["explained_variance"], 0.0)
        self.assertLessEqual(metrics["explained_variance"], 1.0)


if __name__ == "__main__":
    unittest.main()
