"""Synthetic-only tests for the geometry and image-colour controls."""
from itertools import product
import unittest

import numpy as np
from PIL import Image

from experiments.ch4 import floor_policy as fp


class TestFloorPolicy(unittest.TestCase):
    def test_colour_quantization_and_inclusive_majority(self):
        samples = np.repeat([0, 128, 255], [512, 256, 256]).astype(np.uint8)
        samples[:256] = 63
        image = Image.fromarray(samples.reshape(32, 32))
        self.assertTrue(fp.paper_like(image))
        samples[0] = 64
        self.assertFalse(fp.paper_like(Image.fromarray(samples.reshape(32, 32))))
        self.assertTrue(fp.paper_like(Image.new("RGB", (9, 43), (53, 162, 234))))

    def test_floor_always_permits_reference(self):
        k = np.array([[1, 2, 3, 4], [4, 6, 8, 12], [5, 8, 12, 20]])
        flags = np.array([False, False, True])
        np.testing.assert_array_equal(fp.page_floor(k, flags, 1, "FLOOR"), [2, 4, 4])
        np.testing.assert_array_equal(fp.page_floor(k, flags, 1, "GUARD"), [2, 4, 8])
        for v in fp.VARIANTS:
            result = fp.route(k, k, flags, 1, np.array([1, 2, 0]), v)
            cost = k[np.arange(len(k)), result]
            self.assertGreaterEqual(cost[0], 2)
            self.assertEqual(cost.sum(), k[:, 1].sum())
        for v in ("GUARD", "WEIGHT"):
            np.testing.assert_array_equal(fp.route(k, k, np.ones(3, bool), 1, np.arange(3), v), 1)

    def test_brute_force_all_policies_with_both_peaks(self):
        rng = np.random.default_rng(421)
        for n in range(1, 7):
            choices = np.asarray(list(product(range(4), repeat=n)))
            for _ in range(4):
                k = np.cumsum(rng.integers(1, 8, (n, 4)), axis=1)
                kv = 500*k+rng.integers(1, 5000, (n, 1))
                flags = rng.random(n) < .5
                perm = rng.permutation(n)
                widths = k[np.arange(n), choices]
                memory = kv[np.arange(n), choices]
                for j in (1, 2):
                    reference = k[:, j]
                    common = ((widths.sum(1) == reference.sum()) & (widths.max(1) <= reference.max())
                              & (memory.max(1) <= kv[:, j].max()))
                    for variant in fp.VARIANTS:
                        valid = common & (widths >= np.minimum(reference, np.ceil(k[:, 0].mean()))).all(1)
                        if variant != "FLOOR":
                            valid &= (widths[:, flags] >= reference[flags]).all(1)
                        weight = 1+flags if variant == "WEIGHT" else np.ones(n)
                        best = (np.log(widths[valid]) @ weight).max()
                        selected = fp.route(k, kv, flags, j, perm, variant)
                        observed = k[np.arange(n), selected]
                        self.assertTrue((choices[valid] == selected).all(1).any())
                        self.assertAlmostEqual(float(np.log(observed) @ weight), float(best))

    def test_invalid_inputs_rejected(self):
        k = np.tile([2, 4, 6, 8], (2, 1))
        flags = np.array([True, False])
        args = [k, k, flags, 1, np.arange(2), "GUARD"]
        for i, value in ((0, k[:, ::-1]), (0, k[:, :3]), (1, k.astype(float)), (2, flags.astype(int)),
                         (3, 0), (4, [1, 1]), (5, "other")):
            invalid = args.copy()
            invalid[i] = value
            with self.assertRaises(ValueError):
                fp.route(*invalid)

    def test_layout_checks_caps_and_alignment(self):
        k = np.array([[1, 2, 3, 5], [2, 3, 5, 8], [4, 9, 12, 20], [3, 6, 10, 15]])
        kv = 10*k
        flags = np.array([True, False, False, False])
        caps = np.array([[2, 5, 5, 3, 30], [2, 15, 15, 9, 90]])
        methods = fp.allocate(k, kv, flags, caps, 1, 77)
        for variant in fp.VARIANTS:
            self.assertEqual(methods[variant].shape, (4,))
            for offset in (0, 2):
                g = slice(offset, offset+2)
                perm = np.random.default_rng(77+offset).permutation(2)
                expected = fp.route(k[g], kv[g], flags[g], 1, perm, variant)
                np.testing.assert_array_equal(expected, methods[variant][g])
        with self.assertRaises(ValueError):
            fp.allocate(k, kv, flags, caps[:1], 1, 77)
        caps[0, -1] += 1
        with self.assertRaises(ValueError):
            fp.allocate(k, kv, flags, caps, 1, 77)


if __name__ == "__main__":
    unittest.main()
