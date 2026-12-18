"""Synthetic CPU checks for the first-group directory descriptors and gain objectives."""
from itertools import combinations
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import directory_heads as dh, natural_ablation as old
from experiments.ch4.instruct_report import directory_stats


def sample(n, rng):
    k = np.tile([1, 2, 4, 6], (n, 1))
    raw = [dh.features(rng.random((4, 11)), w) for w in k]
    x = {d: np.stack([r[d] for r in raw]) for d in dh.WIDTHS}
    x.update(length=rng.normal(size=(n, 1)), text=rng.normal(size=(n, 3584)),
             early=rng.normal(size=(n, 3584)), directory=x["D2"])
    return x, k


class DescriptorTests(unittest.TestCase):
    def test_head_stats_and_jaccard(self):
        k = [1, 2, 3, 4]
        scores = np.array([[3, 3, 3, 1, 0], [1, 2, 3, 0, 0],
                           [0, 0, 0, 1, 2], [1, 2, 0, 0, 0]], float)
        heads = np.stack([directory_stats(h[None], k) for h in scores])
        d = dh.features(scores, k)
        for name in ("D1", "D2"):
            np.testing.assert_array_equal(d[name], directory_stats(scores, k))
        np.testing.assert_allclose(d["D3"], np.r_[heads.mean(0), heads.std(0)])
        np.testing.assert_array_equal(d["D4"], heads.ravel())
        sets = ({0, 1}, {1, 2}, {3, 4}, {0, 1})
        overlaps = [len(a & b)/len(a | b) for a, b in combinations(sets, 2)]
        np.testing.assert_array_equal(d["D5"], np.r_[heads.ravel(), overlaps])
        rev = dh.features(scores[::-1], k)
        np.testing.assert_allclose(d["D3"], rev["D3"])
        np.testing.assert_array_equal(rev["D4"], heads[::-1].ravel())

    def test_identity_and_variable_lengths(self):
        for pages in (10, 49, 200):
            d = dh.features(np.ones((4, pages)), np.array([1, 2, 3, 4], dtype=np.uint32))
            self.assertEqual([len(v) for v in d.values()], [11, 11, 22, 44, 50])
            np.testing.assert_array_equal(d["D3"][11:], np.zeros(11))
            np.testing.assert_array_equal(d["D5"][-6:], np.ones(6))

    def test_bad_scores_or_widths(self):
        a = np.ones((4, 6))
        for bad in (a[:3], a[None], a[0], -a, a*np.nan, np.vstack([a[:3], np.zeros(6)])):
            with self.assertRaises(ValueError):
                dh.features(bad, [1, 2, 3, 4])
        for k in ([0, 1, 2, 3], [1, 3, 2, 4], [1, 2, 2, 4], [1, 2, 3, 7],
                  [1, 2, 3, 4.], [1, 3, 4]):
            with self.assertRaises(ValueError):
                dh.features(a, k)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(123)
        cls.x, cls.k = sample(72, rng)
        cls.dev, cls.dk = sample(9, rng)
        cls.y = rng.integers(0, 2, size=(72, 4), dtype=np.uint8)

    def test_stage1_reproduces_old_models(self):
        with threadpool_limits(limits=1):
            out = dh.fit(self.x, self.y, self.k, self.dev, self.dk)
            idx = np.arange(len(self.y))
            train, dev = old.project(self.x, self.dev, idx, dict(directory=11, early=64))
        self.assertEqual(len(out), 18)
        for name in ("D2", "D5"):
            for family in ("lr", "mlp", "gbt"):
                self.assertIn(f"{family}_{name}", out)
        for z in out.values():
            self.assertEqual(z.shape, (len(dh.learn.SEEDS), len(self.dk), 4))
            self.assertTrue(np.all((0 <= z) & (z <= 1)))
        np.testing.assert_array_equal(out["prior"][0, 0], self.y.mean(0))
        for width, d in [(6, "D1"), (11, "D2")]:
            for with_early in (True, False):
                a, b = (np.hstack([v["early"][:, :6], v["directory"][:, :width]]) if with_early
                        else v["directory"][:, :width] for v in (train, dev))
                key = ("lr_early_" if with_early else "lr_")+d
                pred = dh.learn.predict(dh.learn.fit_model("lr", a, self.y.astype(int), 42), b)
                np.testing.assert_allclose(out[key][0], pred, atol=1e-12)
                np.testing.assert_array_equal(out[key][0], out[key][-1])

    def test_direct_gains_are_signed(self):
        # Per-lane sign and non-monotonic reversals must work even for unsigned inputs.
        y = np.tile(np.array([1, 0, 1, 1], dtype=np.uint8), (len(self.y), 1))
        z = dh.fit(self.x, y, self.k, self.dev, self.dk, stage=2)
        self.assertEqual(len(z), 6)
        for d in ("D2", "D5"):
            for target in ("rescue", "net", "cost"):
                expected = [0, 0, 1, 1] if target == "rescue" else [1, 0, 1, 1]
                np.testing.assert_allclose(z[f"lr_{d}_{target}"], np.tile(expected, (5, len(self.dk), 1)))
        z = dh.fit(self.x, 1-y, self.k, self.dev, self.dk, stage=2)
        np.testing.assert_array_equal(z["lr_D5_net"][0, 0], [-1, 0, -1, -1])
        np.testing.assert_array_equal(z["lr_D5_rescue"][0, 0], [-1, 0, 0, 0])

    def test_cost_converts_rate_to_incremental_gain_then_clips(self):
        y = np.tile([0, 0, 0, 1], (len(self.y), 1))
        k = self.dk.copy()
        k[0], k[1] = [1, 2, 3, 4], [1, 2, 4, 10]
        z = dh.fit(self.x, y, self.k, self.dev, k, stage=2)
        # Train spends four extra pages from R20 to R50. Half cost gives half
        # predicted gain and double cost is clipped at one.
        np.testing.assert_allclose(z["lr_D2_cost"][0, :2, 3], [.5, 1.])
        np.testing.assert_allclose(z["lr_D2_net"][0, :2, 3], [1., 1.])
        self.assertEqual(dh.MIB_PER_K, 212992/2**20)

    def test_no_dev_fit(self):
        with threadpool_limits(limits=1):
            out = dh.fit(self.x, self.y, self.k, self.dev, self.dk, stage=2)
            modified = {k: v.copy() for k, v in self.dev.items()}
            for key in modified:
                modified[key][1:] *= 5.
            alternate = dh.fit(self.x, self.y, self.k, modified, self.dk, stage=2)
        for key in out:
            np.testing.assert_array_equal(out[key][:, 0], alternate[key][:, 0])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            dh.fit(self.x, self.y, self.k, self.dev, self.dk, stage=3)
        with self.assertRaises(ValueError):
            dh.fit(self.x, self.y[:, :3], self.k, self.dev, self.dk)
        with self.assertRaises(ValueError):
            dh.fit(self.x, self.y, self.k, self.dev, self.dk*0, stage=2)
        with self.assertRaises(ValueError):
            dh.fit(dict(self.x, D1=self.x["D1"]+1), self.y, self.k, self.dev, self.dk, stage=2)


if __name__ == "__main__":
    unittest.main()
