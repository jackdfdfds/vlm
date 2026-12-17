"""CPU-only checks of the single-request timing policy with synthetic inputs."""
import unittest
from unittest.mock import Mock

import numpy as np

from experiments.ch4 import instruct_online_fit as online


class OnlineFitTest(unittest.TestCase):
    def test_fold_only_first_seed_and_normalized_state(self):
        rng = np.random.default_rng(42)
        archive = dict(pilot=np.array(online.PILOT_SHA), early_unit=np.array(True),
                       seeds=online.SEEDS, early_projection=rng.normal(size=(3584, 6)),
                       early_offset=rng.normal(size=6), lr_early_W=rng.normal(size=(5, 4, 6)),
                       lr_early_b=rng.normal(size=(5, 4)))
        archive["lr_early_W"][1:] = np.nan
        w, b = online.merge(archive)
        x = online.normalized(rng.normal(size=(7, 3584)), True)
        z = x @ archive["early_projection"] + archive["early_offset"]
        expected = z @ archive["lr_early_W"][0].T + archive["lr_early_b"][0]
        np.testing.assert_allclose(x @ w + b, expected, rtol=0, atol=1e-11)
        with self.assertRaises(ValueError):
            online.merge(dict(archive, early_unit=np.array(False)))

    def test_first_midpoint_and_unattainable_target(self):
        k = np.array([[1, 3, 7, 9], [2, 4, 8, 10], [2, 2, 6, 7], [1, 2, 3, 99]])
        p = np.array([[.1, .9, 1., 1.], [.2, .6, 1., 1.],
                      [.3, .4, 1., 1.], [1., 0., .25, .9]])
        # The selected tiers change at .2 and .4. Two suboptimal tiers cross
        # at .25, so the earliest suitable interval is (.2, .25).
        price, cost = online.calibrate(p, k, cap=4, target=9)
        self.assertAlmostEqual(price, .225)
        self.assertEqual(cost, 8)
        actual = online.choose(p, k, price, 4)
        self.assertEqual(actual.dtype, np.int64)
        np.testing.assert_array_equal(actual, [1, 0, 1, 0])
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            online.calibrate(p, k, cap=4, target=5)
        with self.assertRaisesRegex(ValueError, "cap"):
            online.choose(p, k, price, 1)

    def test_verify_distinct_batch_and_request_decisions(self):
        k = np.tile([1, 2, 3, 4, 5], (270, 1))
        p = np.tile([.1, .6, .9, 1.], (270, 1))
        audit = dict(features_sha256="frozen")
        locked = dict(k=k, features_sha256=np.array("frozen"), source=np.zeros(len(k)),
                      lr_early=p[None], **{"R20.lr_early": np.ones((1, 270), dtype=int)})
        expected = online.verify_holdout(locked, k, audit, p, .15, 4)
        np.testing.assert_array_equal(expected, np.full(270, 2))
        with self.assertRaisesRegex(ValueError, "hashes"):
            online.verify_holdout(locked, k, dict(features_sha256="other"), p, .15, 4)
        locked["R20.lr_early"][0, 0] = 2
        with self.assertRaises(AssertionError):
            online.verify_holdout(locked, k, audit, p, .15, 4)
        path = Mock()
        path.read_bytes.return_value = b"changed"
        with self.assertRaisesRegex(ValueError, "Changed archive"):
            online.locked(path, online.FIT_SHA)


if __name__ == "__main__":
    unittest.main()
