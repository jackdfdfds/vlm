"""Synthetic checks for the matched rescue control experiment."""
from unittest import TestCase, main

import numpy as np

from experiments.ch4 import directory_rescue as rescue


class RescueTests(TestCase):
    def test_prior_and_d2(self):
        y = np.array([[0, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [1, 1, 1, 1]])
        rng = np.random.default_rng(13)
        x = {k: rng.normal(size=(4, d)) for k, d in (("D2", 11), ("D5", 50), ("length", 1), ("early", 6))}
        z = {k: v[:2] for k, v in x.items()}
        k = np.tile([1, 2, 3, 4], (4, 1))
        values = rescue.scores(x, z, y)
        self.assertEqual(set(values), set(rescue.BLOCKS))
        # R20 -> R50 has one rescue and one reversal. Only the rescue counts.
        self.assertTrue((values["prior_rescue"] == [-.25, 0, .5, .25]).all())
        original = rescue.heads._gains(x, z, y, k, k[:2])
        np.testing.assert_array_equal(values[rescue.D2], original[rescue.D2])
        with self.assertRaises(ValueError):
            rescue.scores(x, z, y*2)

    def test_seed_average_and_paired_direction(self):
        y = np.array([[1, 0, 1, 0], [0, 0, 0, 0]])
        draws = np.array([[0, 1]]), [np.array([0]), np.array([1])], np.array([[0, 1]])
        routes = {key: np.zeros((2, 2), dtype=int) for key in rescue.BLOCKS}
        routes[rescue.D2][1, 0] = 1
        result = rescue.compare(routes, y, draws, routes[rescue.D2])
        self.assertEqual(result[rescue.D2]["correct"], .5)
        for ci in ("image_ci", "batch_ci"):
            self.assertEqual(result["prior_rescue"]["vs_D2"][ci], [25., 25.])
        with self.assertRaisesRegex(ValueError, "routes"):
            rescue.compare(routes, y, draws, routes["prior_rescue"])


if __name__ == "__main__":
    main()
