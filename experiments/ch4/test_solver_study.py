"""Lightweight, synthetic E1/E2 benchmark checks. No Numba compilation or dataset access."""
import gc
from itertools import count
import unittest
from unittest.mock import Mock, patch

import numpy as np

try:
    import numba
except ModuleNotFoundError as exc:
    if exc.name != "numba":
        raise
    numba = None
else:
    from experiments.ch4 import solver_study as study


@unittest.skipIf(numba is None, "E1/E2 benchmark requires optional Numba")
class TestSolverStudy(unittest.TestCase):
    def test_repartition_preserves_every_image_and_partial_batch(self):
        ids = np.arange(300)
        images = np.r_[0, np.repeat(np.arange(1, 150), 2), 150]
        for size in study.SIZES:
            groups = study.repartition(ids, images, size)
            np.testing.assert_array_equal(np.concatenate(groups), ids)
            for a, b in zip(groups, groups[1:]):
                self.assertNotEqual(images[a[-1]], images[b[0]])
                self.assertLessEqual(abs(len(a)-size), 1)
            if size == 64:
                self.assertEqual(list(map(len, groups)), [65, 64, 64, 64, 43])

    def test_dev_tie_order_maps_back_to_frozen_lanes(self):
        order = np.arange(300)[::-1]
        k = np.tile([1, 2, 3, 5], (300, 1))
        data = dict(k=k, kv=10*k, tokens=np.arange(300)+100,
                    image=np.r_[0, np.repeat(np.arange(1, 150), 2), 150], y=k % 2)
        block = dict(order=order, Risk=np.arange(300) % 4)
        with patch.object(study.r, "SEEDS", (442,)):
            cases = study.development(data, {1: k/10}, {1: [block]}, 20, 1)
        offset = 0
        for c in cases:
            n = len(c["tokens"])
            position = offset+np.random.default_rng(442+offset).permutation(n)
            np.testing.assert_array_equal(c["tokens"], 100+order[position])
            np.testing.assert_array_equal(c["expected"], block["Risk"][position])
            np.testing.assert_array_equal(c["y"], data["y"][order[position]])
            self.assertEqual(c["args"][2:], (n*2, 2))
            offset += n
        self.assertEqual(offset, 300)

    def test_case_applies_memory_mask_without_mutating_geometry(self):
        k = np.array([[1, 2, 3, 5], [1, 3, 4, 5]])
        mem = 100*k+np.array([[100], [0]])
        c = study.case(k, mem, k[:, ::-1], 5, 3, 300, np.array([120, 180]))
        cost, scores, total, peak = c["args"]
        np.testing.assert_array_equal(cost, [[1, 2, 4, 4], [1, 3, 4, 4]])
        self.assertEqual(k[0, 2], 3)
        self.assertEqual(scores.dtype, np.float64)
        self.assertTrue(scores.flags.c_contiguous)
        self.assertIsNone(c["y"])
        self.assertEqual((total, peak), (5, 3))

    def test_synthetic_stress_only_uses_feasible_interventions(self):
        for factor, levels in study.STRESS.items():
            rows = [study.synthetic(7, 20, 1, factor, level) for level in levels]
            for level, case in zip(levels, rows, strict=True):
                cost, value, total, peak = case["args"]
                self.assertEqual(study.r.reachable(cost, peak, total), total)
                self.assertIsNone(case["y"])
                self.assertIsNone(case["expected"])
                if factor == "ties":
                    self.assertEqual(np.all(value == 0, axis=1).sum(), level//5)
                    np.testing.assert_array_equal(cost, rows[0]["args"][0])
                else:
                    np.testing.assert_array_equal(value, rows[0]["args"][1])
                if factor == "capacity":
                    np.testing.assert_array_equal(cost, rows[0]["args"][0])
                if factor == "lattice":
                    np.testing.assert_array_equal(cost[:, 1:], rows[0]["args"][0][:, 1:])
                    self.assertEqual((total, peak), rows[0]["args"][2:])
            if factor == "capacity":
                self.assertEqual(rows[0]["args"][2], cost.min(axis=1).sum())
                self.assertEqual(total, np.where(cost <= peak, cost, 0).max(axis=1).sum())
                self.assertTrue((np.diff([v["args"][2] for v in rows]) >= 0).all())

    def test_exact_witness_survives_cancellation_and_rejects_bad_traces(self):
        k = np.tile([1, 2, 3, 4], (3, 1))
        v = np.zeros_like(k, dtype=float)
        v[:, 0] = [2**53, np.nextafter(0., 1.), -2**53]
        lanes = np.zeros(3, int)
        self.assertEqual(study.witness(k, v, 3, 1, lanes), (1, 2**1074))
        for bad in (lanes[:-1], lanes.astype(float), lanes-1, lanes+4, lanes+1):
            with self.assertRaises(ValueError):
                study.witness(k, v, 3, 1, bad)
        with self.assertRaises(ValueError):
            study.witness(k, v, 6, 1, lanes+1)

    def test_rotation_determinism_and_gc_restoration(self):
        calls = []
        def invoke(name):
            self.assertFalse(gc.isenabled())
            calls.append(name)
            return np.array([0])
        methods = {name: lambda n=name: invoke(n) for name in "abc"}
        before = gc.isenabled()
        with (patch.object(study, "SOLVERS", methods), patch.object(study, "REPS", 3),
              patch.object(study, "perf_counter_ns", side_effect=count(100, 7))):
            _, times = study.timed((), 0, tuple(methods))
            self.assertEqual("".join(calls), "abcacbcab")
            self.assertEqual(times, {m: [7]*3 for m in methods})
            methods["a"] = Mock(side_effect=[np.array([0]), np.array([1])])
            with self.assertRaisesRegex(ValueError, "Nondeterministic"):
                study.timed((), 0, tuple(methods))
        self.assertEqual(gc.isenabled(), before)

    def test_peak_is_increment_and_tracing_stops_on_failure(self):
        tracker = Mock()
        tracker.get_traced_memory.side_effect = [(10, 10), (15, 100), (22, 22)]
        methods = {"B1": lambda: np.array([0])}
        with patch.object(study, "tracemalloc", tracker), patch.object(study, "SOLVERS", methods):
            self.assertEqual(study.footprint(()), {"B1": 90})
            methods["B1"] = Mock(side_effect=RuntimeError("mock"))
            with self.assertRaises(RuntimeError):
                study.footprint(())
        self.assertEqual(tracker.stop.call_count, 2)

    def test_statistics_distinguish_calls_batches_and_requests(self):
        observations = []
        for i, n in enumerate((5, 15)):
            methods = {}
            for name in study.SOLVERS:
                times = ([1, 2, 3], [4, 10, 40])[i]
                methods[name] = dict(ns=[t*(2 if name == "B1" else 1)*10**6 for t in times],
                                     different=2*i, fallback=not i, optimal=not i,
                                     objective=n/2, gap=2*i, hit=n-i)
            observations.append(dict(size=n, total=20, peak=5, bits=7, target=10, reachable=14,
                                     tokens=440, token_cv=.4, cost_cv=.2, zero_rows=1,
                                     b2_object=False, a2_reason=None, a3_reason=None,
                                     a4_reason="small_batch" if not i else None,
                                     jit_buffer_bytes=128, methods=methods))
        memory = [dict.fromkeys(study.SOLVERS, m) for m in (45, 100)]
        summary = study.summary(observations, memory)
        result = summary["methods"]["A4"]
        self.assertEqual((result["call_count"], summary["batches"], summary["requests"]), (6, 2, 20))
        self.assertEqual(result["p50_ms"], 3.5)
        self.assertAlmostEqual(result["p95_ms"], 32.5)
        self.assertEqual(result["speed_vs_B1"], 2.)
        self.assertEqual(summary["nonfallback_p50_ms"]["A4"], 10.)
        self.assertEqual(result["batch_optimal"], .5)
        self.assertEqual(result["assignment_agreement"], .5)
        self.assertEqual(result["lane_agreement"], .9)
        self.assertEqual(result["mean_gap_per_request"], .1)
        self.assertEqual(result["accuracy"], .95)
        self.assertEqual(result["traced_peak_bytes"], 100)


if __name__ == "__main__":
    unittest.main()
