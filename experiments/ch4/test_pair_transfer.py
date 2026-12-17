"""Synthetic CPU checks of the follow-up transfer protocol."""
from itertools import product
import json
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import pair_fit as fit, pair_probe as probe, pair_report as report


class TransferTest(unittest.TestCase):
    def test_geometry_and_matching(self):
        q = dict(index=3, image_sha256="a", question="What?")
        k = probe.widths(100, 8, 23)
        self.assertEqual(k, dict(R20=5, R50=12, R75=19, all_pages=23, F=23))
        results = {label: dict(tokens=[13], history=[9], generated_tokens=2, truncated=False,
                               k=c, pcie_bytes=0 if label == "F" else c*probe.BYTES)
                   for label, c in k.items()}
        row = dict(q, visual=100, anchors=8, pages=23, order=probe.order(3), results=results)
        probe.check(row, q, {})
        for label in k:
            results[label]["pcie_bytes"] += 1
            with self.assertRaises(ValueError):
                probe.check(row, q, {})
            results[label]["pcie_bytes"] -= 1
        with self.assertRaises(ValueError):
            probe.check(row, dict(q, question="Other?"), {})

    def test_exact_half_point_swaps_and_adjustment(self):
        for d in ([0, 0], [1, 2, -.5], [0, -2, 1, 1], [.5, -.5, 1., 2., 1.]):
            exact = sum(abs(np.dot(sign, d)) >= abs(sum(d))
                        for sign in product([-1, 1], repeat=len(d)))/2**len(d)
            self.assertEqual(report.exact_p(d), exact)
        with self.assertRaises(ValueError):
            report.exact_p([.32])
        g = report.gate(dict(vs_random=dict(delta_correct=7, p_exact=.012),
                             vs_multi_copy=dict(delta_correct=-3, p_exact=.013)))
        self.assertFalse(g["passed"])
        self.assertEqual(list(g["holm_p"].values()), [.024, .024])

    def test_held_out_prediction_and_ties(self):
        rng = np.random.default_rng(15)
        x = {n: rng.normal(size=(300, d)) for n, d in
             (("early", 18), ("length", 1), ("text", 23), ("directory", 11))}
        y = rng.integers(0, 2, (300, 3))
        with threadpool_limits(limits=1):
            params = fit.fit(x, y)
            test = {n: v[:4].copy() for n, v in x.items()}
            test["length"][1::2] = test["length"][::2]
            baseline = fit.probabilities(params, test)
            test["early"][-1] = -1.
            new = fit.probabilities(params, test)
        self.assertEqual(len(baseline), 6)
        for name in baseline:
            np.testing.assert_allclose(baseline[name][:3], new[name][:3])
        bad = dict(x, text=x["text"][:290])
        with self.assertRaises(ValueError):
            fit.fit(bad, y)
        p = {"lr_early": np.array([[.1, .5, .5], [.7, .8, .96], [.2, .1, .5], [.2, .1, .5]])}
        choices = fit.decide([dict(question="A")]*4, test, p)
        np.testing.assert_array_equal(choices["R20_to_R50"]["lr_early"], [1, 0])
        np.testing.assert_array_equal(choices["R50_to_all_pages"]["lr_early"], [-1, 0])
        np.testing.assert_array_equal(choices["R20_to_R50"]["image_length"], [0, 0])

    def test_closed_form_cost_and_correctness(self):
        k = np.tile([5, 12, 19, 23, 23], (80, 1))
        rows = []
        for i in range(80):
            results = {}
            for j, l in enumerate(probe.LABELS):
                results[l] = dict(correct=bool(i % 2 or j >= 1), ttft_ms=70., e2e_ms=90.,
                                  generated_tokens=2, decode_ms=8., empty=False, truncated=False,
                                  pcie_bytes=0 if l == "F" else int(k[i, j])*probe.BYTES,
                                  live_visual_kv_mb=2.+j)
            rows.append(dict(first_no=False, task="read" if i % 2 else "complex",
                             table_format=report.GROUPS[i//16], results=results))
        zero = np.zeros(40, dtype=np.int8)
        decision = dict(lr_early=zero+1, chars=zero-1, multi_copy=zero, random=zero)
        choices = {fit.TRAIN[a]+"_to_"+fit.TRAIN[b]: decision for a, b in fit.PAIRS}
        res = report.analyze(rows, k, choices)
        json.dumps(res, allow_nan=False)
        self.assertTrue(res["gate"]["passed"])
        self.assertEqual(res["fixed"]["F"]["pcie_mib"], 0)
        self.assertEqual(res["fixed"]["all_pages"]["by_task"]["complex"], 40)
        methods = res["points"]["R20_to_R50"]["methods"]
        for name, expected in (("oracle", 80), ("lr_early", 80), ("chars", 40), ("random", 60)):
            self.assertEqual(methods[name]["correct"], expected)
            self.assertEqual(methods[name]["total_k"], 40*17)
            self.assertEqual(methods[name]["peak_k"], 12)
        self.assertEqual(methods["lr_early"]["vs_random"]["ci_pp"], [25., 25.])
        self.assertEqual(res["points"]["R50_to_all_pages"]["informative_pairs"], 0)
        k[1, 1] += 1
        with self.assertRaises(ValueError):
            report.analyze(rows, k, choices)


if __name__ == "__main__":
    unittest.main()
