"""CPU-only 7B report checks with synthetic second-turn observations."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import instruct_report as report


def observation(ids, prediction, cut=False):
    return dict(tokens=ids, prediction=prediction, history=[12], truncated=cut,
                generated_tokens=len(ids)+int(not cut), ttft_ms=3., decode_ms=2.,
                routing_ms=.5, e2e_ms=6., pcie_bytes=0, live_visual_kv_mb=7., gpu_directory_mb=1.)


class InstructReportTest(unittest.TestCase):
    def test_before_routing_features_and_fusions(self):
        p = np.tile(np.array([.4, .3, .2, .1]), (4, 1))
        values = report.directory_stats(p, [1, 2, 3, 4, 4])
        np.testing.assert_allclose(values, [1., -p[0] @ np.log(p[0]) / np.log(4),
                                            1.6, .9, .4, .7, .9, 1., 1., 1.48, 1.588])
        rng = np.random.default_rng(42)
        x = {name: rng.normal(size=(30, dim)) for name, dim in
             (("text", 24), ("early", 24), ("directory", 11), ("length", 1))}
        labels = rng.integers(0, 2, (24, 4))
        with report.threadpool_limits(limits=1):
            scores = report.fit(x, labels, np.arange(24), np.arange(24, 30), 42)
        self.assertEqual(len(scores), 18)
        for key in ("lr_early", "mlp_early_dir", "gbt_text_dir"):
            self.assertEqual(scores[key].shape, (6, 4))

    def test_short_answer_and_redaction(self):
        ref = dict(answer="50%", answer_form="numeric_or_year", answers=[])
        low = observation([1], "50")
        full = observation([2, 3], "50.0%.")
        scored = report.score(full, ref, full, low)
        self.assertTrue(scored["correct"] and scored["first_changed_vs_r083"])
        self.assertFalse(scored["first_changed_vs_full"])
        self.assertFalse(set(scored) & {"tokens", "prediction", "history", "answer"})
        for lane in (low, observation([2, 4], "around 50%"), observation([], ""),
                     observation([2]*64, "50%", cut=True)):
            self.assertFalse(report.score(lane, ref, full, low)["correct"])

    def test_native_rounding_and_anchor_shortfall(self):
        k = dict(R083=2, R20=5, R30=8, R50=12, F=23)
        raw = dict(visual=100, anchors=8, pages=23, k_by_label=k)
        self.assertEqual(report.native_k(raw), [2, 5, 8, 12, 23])
        with self.assertRaises(ValueError):
            report.native_k(dict(raw, k_by_label=dict(k, R083=3)))
        raw.update(visual=104, anchors=4, pages=25,
                   k_by_label=dict(R083=3, R20=6, R30=9, R50=14, F=25))
        self.assertEqual(report.native_k(raw), [3, 6, 9, 14, 25])

    def test_grouped_folds_and_equal_page_cost(self):
        source = np.repeat(["ChartQA", "TabMWP", "VQAv2"], 10)
        k = np.repeat([[2, 5, 8, 12, 23], [4, 10, 15, 25, 46], [3, 6, 9, 14, 25]], 10, axis=0)
        y = np.eye(5, dtype=int)[np.arange(30) % 5]
        tiers = np.arange(30) % 4

        def fake_fit(x, train_y, tr, te, seed):
            self.assertEqual((len(tr), len(te)), (24, 6))
            self.assertFalse(set(tr//2) & set(te//2))
            self.assertEqual(len(set(source[te])), 3)
            np.testing.assert_array_equal(train_y, y[tr, :4])
            return {"lr_text": np.tile([.3, .4, .6, .8], (len(te), 1))}

        with patch.object(report, "fit", side_effect=fake_fit):
            weights, splits = report.evaluate({}, y, k, source, tiers)
        for repeat, folds in enumerate(splits):
            self.assertEqual(len(folds), 5)
            self.assertEqual(sorted(sum(folds, [])), list(range(30)))
            for j, point in ((1, "R20"), (2, "R30")):
                for te in folds:
                    cost = k[te, :4]
                    exact = cost[:, j].sum()
                    ceiling = (weights[point]["oracle"][repeat, te]*y[te, :4]).sum()
                    self.assertGreaterEqual(ceiling, y[te, j].sum())
                    for name, routed in weights[point].items():
                        w = routed[repeat, te]
                        np.testing.assert_allclose(w.sum(1), 1.)
                        self.assertLessEqual(cost[w > 0].max(), k[:, j].max())
                        if name == "oracle_cap":
                            self.assertLessEqual((w*cost).sum(), exact)
                            self.assertGreaterEqual((w*y[te, :4]).sum(), ceiling)
                        else:
                            self.assertAlmostEqual((w*cost).sum(), exact)
                            self.assertLessEqual((w*y[te, :4]).sum(), ceiling+1e-9)


if __name__ == "__main__":
    unittest.main()
