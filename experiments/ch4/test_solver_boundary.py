"""Independent synthetic checks of the post hoc dispatcher and tie diagnostics."""
from fractions import Fraction
from itertools import count, product
import unittest
from unittest.mock import patch

import numpy as np

try:
    import numba
except ModuleNotFoundError as exc:
    if exc.name != "numba":
        raise
    numba = None
else:
    from experiments.ch4 import solver_boundary as boundary


def exact_count(k, value, total, peak):
    """Enumerate actual lane strings. No common scale, offsets or DP helpers."""
    ratios = [[Fraction.from_float(float(x)) for x in row] for row in value]
    best, copies = None, 0
    for lanes in product(range(4), repeat=len(k)):
        costs = [int(k[i, j]) for i, j in enumerate(lanes)]
        if max(costs) > peak or sum(costs) != total:
            continue
        score = sum(ratios[i][j] for i, j in enumerate(lanes))
        if best is None or score > best:
            best, copies = score, 1
        elif score == best:
            copies += 1
    return copies


@unittest.skipIf(numba is None, "Optional E1/E2 dependencies unavailable")
class BoundaryTest(unittest.TestCase):
    def test_exact_counts_on_both_sides_of_budget_and_holes(self):
        k = np.array([[0, 2, 2, 8], [1, 1, 3, 5], [1, 3, 5, 9], [2, 4, 4, 6]])
        value = np.array([[0., 1., 1., 100.], [0., 0., .5, -.1],
                          [0., -.3, .1, 20.], [0., -.5, -.5, .3]])
        for total in range(4, 19):
            args = k, value, total, 6
            n = exact_count(*args)
            self.assertEqual(boundary.multiplicity(*args), n)
            if n:
                np.testing.assert_array_equal(boundary.packed_only(*args), boundary.s.r.dp.optimize(*args))
            else:
                with self.assertRaises(ValueError):
                    boundary.packed_only(*args)

    def test_distinct_lane_counts_survive_cancellation_and_large_ties(self):
        k = np.ones((3, 4), dtype=int)
        tiny = np.nextafter(0., 1.)
        v = np.array([[1e16]*4, [0., tiny, tiny, -tiny], [-1e16]*4])
        self.assertEqual(boundary.multiplicity(k, v, 3, 1), 4*2*4)
        np.testing.assert_array_equal(boundary.packed_only(k, v, 3, 1), [0, 1, 0])
        k = np.zeros((96, 4), dtype=int)
        self.assertEqual(boundary.multiplicity(k, k, 0, 0), 4**96)

    def test_forced_path_bypasses_both_dispatch_guards_without_changing_ties(self):
        k = np.array([[1, 0, 0, 0], [2, 0, 1, 0], [0, 1, 0, 0]])
        v = np.array([[-1., -1., -1., 1.], [0., 1., 1., 0.], [-1., -1., 0., -1.]])
        high = np.finfo(float).max
        wide = np.tile([0., np.nextafter(0., 1.), high, -high], (8, 1))
        for args, reason in (((k, v, 2, 3), "small_batch"),
                             ((np.tile([0, 64, 128, 192], (8, 1)), wide, 512, 192), "score_history")):
            self.assertEqual(boundary.s.ab.profile(*args)["fallback_reason"], reason)
            expected = boundary.s.r.dp.optimize(*args)
            with patch.object(boundary.s.r.dp, "optimize", side_effect=AssertionError("Delegated")):
                np.testing.assert_array_equal(boundary.packed_only(*args), expected)

    def test_huge_cases_rejected_before_packing_or_counting(self):
        k = np.tile([0, 10**12, 2*10**12, 3*10**12], (8, 1))
        args = k, k, 8*10**12, 3*10**12
        with patch.object(boundary.risk_solver, "_pack", side_effect=AssertionError("Allocated")):
            with self.assertRaisesRegex(ValueError, "synthetic range"):
                boundary.packed_only(*args)
        with self.assertRaisesRegex(ValueError, "small stress"):
            boundary.multiplicity(*args)

    def test_timing_excludes_warmup_and_checks_all_lanes(self):
        s = boundary.s
        # Replace compilation and clock with deterministic synthetic calls.
        with (patch.object(s, "SYNTH", (17, 294)),
              patch.object(s.jit, "solve", wraps=s.r.dp.optimize) as fake_jit,
              patch.object(boundary, "perf_counter_ns", side_effect=count(0, 2500)) as clock):
            result = boundary.experiment(8, 640)
            calls = len(s.SYNTH)*s.REPS
            self.assertEqual(fake_jit.call_count, s.WARMUP+calls)
            self.assertEqual(clock.call_count, 2*4*calls)
            self.assertEqual(result["p50_ms"], dict.fromkeys(("B1", "B4", "A4", "forced"), .0025))
            self.assertEqual(result["reasons"], [None, None])
            self.assertEqual(len(result["history_bits"]), len(s.SYNTH))
            self.assertTrue(all(0 < x <= 8*2**20 for x in result["history_bits"]))
        with patch.object(s.jit, "solve", return_value=np.full(8, -1)):
            with self.assertRaisesRegex(ValueError, "Changed lanes"):
                boundary.experiment(8, 640)


if __name__ == "__main__":
    unittest.main()
