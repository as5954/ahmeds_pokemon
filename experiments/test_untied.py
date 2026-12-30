import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pokemon_3v3_pool_ppo"))
from features import MOVE_SLOT_WIDTH, MOVE_SLOTS_START, N_FEATURES  # noqa: E402
from ppo import build_model, load_policy  # noqa: E402


class UntiedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.rand(5, N_FEATURES)
        self.mask = torch.zeros(5, 26, dtype=torch.bool)
        self.mask[:, [0, 1, 6, 7, 8, 9]] = True

    def test_round_trip_and_slot_specific(self):
        model = build_model("untied")
        copy = load_policy(model.state_dict())
        self.assertEqual(type(copy), type(model))
        a, b = model(self.x, self.mask)[0].logits, copy(self.x, self.mask)[0].logits
        torch.testing.assert_close(a, b)
        # identical move features in every slot: tied scorer gives equal logits, untied does not
        x = self.x.clone()
        block = x[:, MOVE_SLOTS_START:MOVE_SLOTS_START + MOVE_SLOT_WIDTH]
        for j in range(4):
            x[:, MOVE_SLOTS_START + j * MOVE_SLOT_WIDTH:MOVE_SLOTS_START + (j + 1) * MOVE_SLOT_WIDTH] = block
        spread = lambda m: (lambda l: (l.max(-1).values - l.min(-1).values).max().item())(m(x, self.mask)[0].logits[:, 6:10])
        self.assertLess(spread(build_model("slot")), 1e-5)
        self.assertGreater(spread(model), 1e-5)

    def test_unshared_with_equal_weights_matches_slot(self):
        slot, untied = build_model("slot"), build_model("untied")
        state = slot.state_dict()
        new = {k: v for k, v in state.items() if "scorer" not in k}
        for name, count in (("move_scorer", 4), ("switch_scorer", 3)):
            for i in range(count):
                for k, v in state.items():
                    if k.startswith(name):
                        new[k.replace(name, f"{name}.{i}")] = v
        untied.load_state_dict(new)
        torch.testing.assert_close(slot(self.x, self.mask)[0].logits, untied(self.x, self.mask)[0].logits)

    def test_deepflat_ignores_its_slot_features_except_through_context(self):
        model = build_model("deepflat")
        copy = load_policy(model.state_dict())
        self.assertEqual(type(copy), type(model))
        torch.testing.assert_close(model(self.x, self.mask)[0].logits, copy(self.x, self.mask)[0].logits)
        with torch.no_grad():
            model.context[0].weight[:, MOVE_SLOTS_START:] = 0  # cut the only route for action features
        y = self.x.clone()
        y[:, MOVE_SLOTS_START:] = torch.rand_like(y[:, MOVE_SLOTS_START:])
        torch.testing.assert_close(model(self.x, self.mask)[0].logits, model(y, self.mask)[0].logits)


if __name__ == "__main__":
    unittest.main()
