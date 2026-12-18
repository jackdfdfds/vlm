"""Independent synthetic checks. No experiment data, answers or sealed runs required."""
from itertools import product
import unittest

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from experiments.ch4 import floor_policy as floor, risk_policy as rp


def features(rng, n):
    # Non-unit norms expose regressions in the original pre-PCA semantic transform.
    return dict(length=rng.normal(size=(n, 1)), early=rng.normal(size=(n, 13))*rng.uniform(.2, 8, (n, 1)),
                directory=rng.random((n, 11)), colour=rng.random(n), pages=rng.integers(8, 128, n))


def caps(k, kv, batches, j):
    return np.array([[len(ids), k[ids, j].sum(), k[ids, j].sum(), k[ids, j].max(), kv[ids, j].max()]
                     for ids in batches])


class TestRiskPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(335)
        cls.train = features(rng, 600)
        cls.dev = features(rng, 13)
        cls.y = rng.integers(0, 2, (600, 4))
        cls.y[:, -1] = 1  # Also exercise constant probability heads.
        with threadpool_limits(limits=1):
            cls.a = rp.fit(cls.train, cls.y)

    def test_all_binary_patterns_including_harmful_upgrade(self):
        y = np.array(list(product((0, 1), repeat=4)))
        for j in (1, 2):
            win, loss = np.split(rp.events(y, j), 2, axis=1)
            np.testing.assert_array_equal(win-loss, y-y[:, [j]])
            self.assertFalse((win*loss).any())
            net, _ = rp.utility(rp.events(y, j), 0, j)
            penalized, _ = rp.utility(rp.events(y, j), 1, j)
            np.testing.assert_array_equal(net, win-loss)
            np.testing.assert_array_equal(penalized, y-y[:, [j]]-loss)
        for invalid in (y+1, y[:, :3]):
            with self.assertRaises(ValueError):
                rp.events(invalid, 1)

    def test_loss_gate_is_one_sided_and_inclusive(self):
        rates = np.array([[.4, .1, 0., 0., .2, .4, 0., .5]])
        scores, allow = rp.utility(rates, 1, 2, np.array([.2, .3, 0., .1]))
        np.testing.assert_allclose(scores, [[0., -.7, 0., -1.]])
        np.testing.assert_array_equal(allow, [[True, False, True, True]])
        rates[0, 2] = .1
        with self.assertRaises(ValueError):
            rp.utility(rates, 1, 2)

    def test_original_projections_and_probabilities(self):
        with threadpool_limits(limits=1):
            train, dev = rp.ub.ex.ab.project(self.train, self.dev, np.arange(600), rp.DIMS)
            actual = rp.project(self.a, self.dev)
            values = rp.predict(self.a, self.dev, 1)[0]
            for key, tag in (("length", "length"), ("directory", "M1"), ("early", "semantic")):
                with self.subTest(key=key):
                    np.testing.assert_allclose(actual[key], dev[key], atol=1e-11)
                    model = rp.ub.learn.fit_model("lr", train[key], self.y, rp.ub.dx.SEEDS[0])
                    reference = rp.ub.learn.predict(model, dev[key])
                    np.testing.assert_allclose(values[tag][0], reference, atol=1e-11)
            np.testing.assert_array_equal(values["F0"][0], np.tile(self.y.mean(0), (13, 1)))

    def test_predecision_keys_only_and_no_eval_population_statistics(self):
        for key in ("y", "source", "image", "answer", "late_scores"):
            with self.assertRaises(ValueError):
                rp.predict(self.a, {**self.dev, key: None}, 1)
        with self.assertRaises(ValueError):
            rp.population("test", None)
        with self.assertRaises(ValueError):
            rp.fit(self.dev, self.y[:13])
        alone = {key: arr[4:5] for key, arr in self.dev.items()}
        a, c, f = rp.predict(self.a, alone, 2)
        b, d, g = rp.predict(self.a, self.dev, 2)
        for key, (score, allow) in a.items():
            np.testing.assert_allclose(score, b[key][0][4:5], atol=1e-12)
            if allow is not None:
                np.testing.assert_array_equal(allow, b[key][1][4:5])
        np.testing.assert_array_equal(c, d[4:5])
        np.testing.assert_array_equal(f, g[4:5])

    def test_neighbour_distances_and_population_shrinkage(self):
        z = rp.project(self.a, self.dev)
        for query in (True, False):
            dist = ((self.a["train_geo"]-z["geo"][0])**2).sum(1)
            dist += ((self.a["train_directory"]-z["directory"][0])**2).mean(1)
            if query:
                dist += ((self.a["train_early"]-z["early"][0])**2).mean(1)
            expected = np.argsort(dist)[:25]
            ix = rp.neighbours(self.a, z, query)
            np.testing.assert_array_equal(ix[0], expected)
            target = rp.events(self.y, 1)
            rates = (target[expected].sum(0)+5*target.mean(0))/30
            np.testing.assert_allclose(rp.local_rate(target, ix)[0], rates)

    def test_colour_consistency_including_boundary(self):
        for count in (511, 512, 513):
            image = np.repeat([0, 127, 255], [count, 256, 768-count]).astype(np.uint8).reshape(32, 32)
            gray = Image.fromarray(image)
            self.assertEqual(rp.colour(gray), count/1024)
            self.assertEqual(floor.paper_like(gray), rp.colour(gray) >= .5)

    def test_strict_feasibility_and_optimum_after_reordering(self):
        rng = np.random.default_rng(56)
        # Exercise non-contiguous subsets with ties in K and a separate resident-memory peak.
        for j in (1, 2):
            inputs = rp.predict(self.a, self.dev, j)
            values, _, flags = inputs
            for _ in range(4):
                k = np.sort(rng.integers(1, 12, (13, 4)), axis=1)
                kv = 10*k+rng.integers(5, 100, (13, 1))
                order = rng.permutation(13)[:12]
                batches = np.split(order, [3, 7])
                limits = caps(k, kv, batches, j)
                routes = rp.allocate(k, kv, j, inputs, order, limits, 456)
                self.assertEqual(set(routes), set(rp.NAMES))
                np.testing.assert_array_equal(routes["fixed"], np.full(12, j))
                guards = floor.allocate(k[order], kv[order], flags[order], limits, j, 456)
                for name in ("GUARD", "WEIGHT"):
                    np.testing.assert_array_equal(routes[name], guards[name])
                offset = 0
                for ids, (n, _, total, peak, mem) in zip(batches, limits, strict=True):
                    choices = np.array(list(product(range(4), repeat=n)))
                    costs = k[ids, choices]
                    ok = ((costs.sum(1) == total) & (costs.max(1) <= peak)
                          & (kv[ids, choices].max(1) <= mem))
                    for tag, lanes in routes.items():
                        chosen = lanes[offset:offset+n]
                        self.assertTrue((choices[ok] == chosen).all(1).any(), tag)
                        if tag in values:
                            score, allow = values[tag]
                            legal = ok if allow is None else ok & allow[ids, choices].all(1)
                            self.assertTrue((choices[legal] == chosen).all(1).any(), tag)
                            expected = score[ids, choices[legal]].sum(1).max()
                            self.assertAlmostEqual(float(score[ids, chosen].sum()), float(expected), msg=tag)
                    offset += n

    def test_invalid_layout_is_rejected_before_replay(self):
        k = np.tile([1, 2, 3, 4], (13, 1))
        inputs = rp.predict(self.a, self.dev, 1)
        order = np.arange(6)
        valid = caps(k, k, np.split(order, 2), 1)
        bad = valid.copy()
        bad[-1, -1] += 1
        for idx, lim in ((order, bad), (order, valid[:1]), (order//2, valid), (order-1, valid)):
            with self.subTest(order=idx.tolist(), limits=lim.tolist()):
                with self.assertRaises(ValueError):
                    rp.allocate(k, k, 1, inputs, idx, lim, 12)


if __name__ == "__main__":
    unittest.main()
