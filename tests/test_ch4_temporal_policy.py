"""Check the GPU policy math against the independent dense trajectory replay."""
import unittest

import numpy as np

from experiments.ch4.temporal_policy import TEMPORAL, WindowRanker, cap_quarter, observe
from experiments.ch4.window_predictor import FEATURES, features

try:
    import torch
except ImportError:
    torch = None


class TemporalPolicy(unittest.TestCase):
    def test_current_sample_is_part_of_mean_and_reset(self):
        rng = np.random.default_rng(15)
        raw = rng.uniform(size=(40, 4, 8, 19))
        state = {m: np.zeros_like(raw[0]) for m in TEMPORAL}
        ema = np.zeros_like(raw[0])
        for t, value in enumerate(raw, 1):
            out = {m: observe(value, state[m], m, t % 5 == 0, t % 20 == 0)
                   for m in TEMPORAL}
            if t % 20 == 0:
                x, refs = features(raw[t-16:t:5], ema, 5)
                ema = refs["EMA8"]
                for m in TEMPORAL:
                    expected = x[..., 1] if m == "Mean5" else refs[m]
                    np.testing.assert_allclose(out[m], expected)
                self.assertFalse(state["H5"].any() or state["Mean5"].any())
        with self.assertRaises(ValueError):
            observe(raw[0], state["H5"], "absent", True, True)

    @unittest.skipIf(torch is None, "requires torch")
    def test_device_gates_and_batched_window(self):
        rng = np.random.default_rng(23)
        raw = rng.uniform(size=(60, 4, 8, 21))
        weights = rng.normal(size=(4, 8, len(FEATURES)))
        bias = rng.normal(size=(4, 8))
        model = dict(weights=weights.tolist(), intercept=bias.tolist())
        ema = np.zeros_like(raw[0])
        one = WindowRanker(model, (8, 21), 5, "cpu")
        batch = WindowRanker(model, (2, 8, 21), 5, "cpu")
        for t in range(1, 61):
            if t % 20 == 0:
                x, refs = features(raw[t-16:t:5], ema, 5)
                ema = refs["EMA8"]
                expected = (x * weights[:, :, None]).sum(-1) + bias[:, :, None]
            for group in range(4):
                s = torch.tensor(raw[t-1, group].tolist(), dtype=torch.float32)
                given = one.update(s, group, torch.tensor([t]))
                if t % 5 == 0:
                    other = batch.update(torch.stack((s, s.flip(-1))), group, t, rank=t % 20 == 0)
                    if t % 20 == 0:
                        torch.testing.assert_close(given, other[0])
                        np.testing.assert_allclose(given.tolist(), expected[group], atol=2e-6)
                    else:
                        self.assertIsNone(other)

    @unittest.skipIf(torch is None, "requires torch")
    def test_cap_optimizes_only_positive_swaps(self):
        for k in (3, 6, 8, 12):
            active = torch.arange(k).expand(2, 3, -1)
            scores = torch.arange(12).expand(2, 3, -1).clone().float()
            scores[1, 0] *= -1
            scores[1, 1].zero_()
            result = cap_quarter(scores, active)
            quota = min(max(1, k // 4), 12-k)
            self.assertEqual(sorted(result[0, 0].tolist()),
                             list(range(quota, k)) + list(range(12-quota, 12)))
            self.assertTrue(torch.equal(result[1, :2], active[1, :2]))
