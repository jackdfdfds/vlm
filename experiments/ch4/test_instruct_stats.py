"""Synthetic checks for the 7B held-out paired comparisons."""
import json
import unittest

import numpy as np

from experiments.ch4 import instruct_stats as stats


def synthetic():
    rows = []
    for i in range(270):
        batch, q = divmod(i, 30)
        source = ("ChartQA", "TabMWP", "VQAv2")[q//10]
        scale = (batch+1)*(2 if q >= 20 else 1)
        results = {}
        for j, lane in enumerate(stats.LABELS):
            right = (q == 0 and j == 2) or (q == 29 and lane == "all_pages")
            results[lane] = dict(
                correct=right, truncated=(q == 29 and j == 0), differs_from_full=right,
                first_changed_vs_r083=right, first_changed_vs_full=right,
                vqa_consensus=.6 if source == "VQAv2" else None, generated_tokens=3,
                ttft_ms=2., decode_ms=6., routing_ms=1., e2e_ms=9., pcie_bytes=100*scale,
                live_visual_kv_mb=11., gpu_directory_mb=1.)
        rows.append(dict(dataset=source, task="read", rule_label="R30", question_label="R20",
                         k=[scale*j for j in range(1, 6)], results=results))
    weights = {}
    for name in ("R20", "R30", "source_R20", "source_R30"):
        j = 1 if name.endswith("R20") else 2
        base = np.eye(4, dtype=np.float32)[np.full((5, 270), j)]
        early = base.copy()
        # The first three seeds shift one tier between the two questions on
        # the same image. Only their first question can benefit at R20.
        early[:3, ::30] = np.eye(4)[j+1]
        early[:3, 1::30] = np.eye(4)[j-1]
        weights[name] = dict(lr_early=early, lr_early_dir=base, lr_length=base,
                             adapted_rule=base, random=(base+early)/2,
                             oracle_cap=np.eye(4)[np.zeros((5, 270), dtype=int)])
    return rows, weights


class HeldOutStatsTest(unittest.TestCase):
    def test_gate_holm_order_ties_and_strict_thresholds(self):
        def decide(p, q, fixed=1, rule=1, within=1):
            main = dict(vs_fixed=dict(p_exact=p, delta_correct=fixed),
                        vs_rule=dict(p_exact=q, delta_correct=rule))
            source = dict(vs_fixed=dict(delta_correct=within))
            return stats.gate(dict(R20=dict(methods=dict(lr_early=main)),
                                   source_R20=dict(methods=dict(lr_early=source))))

        self.assertEqual(decide(.01, .04)["adjusted_p"], dict(vs_fixed=.02, vs_rule=.04))
        self.assertEqual(decide(.04, .01)["adjusted_p"], dict(vs_fixed=.04, vs_rule=.02))
        self.assertEqual(decide(.02, .02)["adjusted_p"], dict(vs_fixed=.04, vs_rule=.04))
        self.assertEqual(decide(.03, .02)["adjusted_p"], dict(vs_fixed=.04, vs_rule=.04))
        self.assertEqual(decide(.92, .80)["adjusted_p"], dict(vs_fixed=1., vs_rule=1.))
        self.assertIs(decide(.01, .04)["proceed"], True)
        self.assertIs(decide(.025, .04)["proceed"], False)
        self.assertIs(decide(.01, .05)["proceed"], False)
        for condition in (dict(fixed=0), dict(rule=-1), dict(within=0), dict(within=1.11e-16)):
            self.assertIs(decide(.01, .01, **condition)["proceed"], False)

    def test_only_random_accepts_marginal_probabilities(self):
        rows, weights = synthetic()
        methods = weights["R20"]
        # Each mixture still meets all cost constraints.
        methods["lr_early"] = methods["random"]
        with self.assertRaisesRegex(ValueError, "one-hot"):
            stats.summarize(rows, {"R20": methods})

    def test_paired_effects_and_aggregates(self):
        rows, weights = synthetic()
        report = stats.summarize(rows, weights)
        json.dumps(report, allow_nan=False)
        self.assertNotIn("records", report)
        self.assertEqual((report["first_changed_four"], report["nonmonotone_four"]), (9, 9))
        self.assertEqual(report["all_pages_audit"]["only_all_pages"], 9)
        fixed = report["fixed"]
        self.assertEqual(fixed["R083"]["counts"]["truncated"], 9)
        self.assertEqual(fixed["R20"]["counts"]["missed"], 9)
        self.assertEqual(fixed["R30"]["by_source"]["ChartQA"], .1)
        self.assertEqual(fixed["R30"]["mean"]["kv_MiB"], 11.)
        self.assertEqual(fixed["R30"]["tpot_ms"], 3.)
        self.assertAlmostEqual(fixed["R30"]["vqa_consensus"], .6)
        for point in ("R20", "source_R20"):
            result = report["points"][point]
            self.assertEqual(result["total"], 80*45)
            self.assertEqual(result["batches"], [dict(total=80*b, peak=4*b) for b in range(1, 10)])
            metrics = result["methods"]
            early = metrics["lr_early"]
            self.assertAlmostEqual(early["correct"], 5.4)
            self.assertAlmostEqual(sum(early["pages_by_source"].values()), 80*45)
            self.assertAlmostEqual(early["vs_random"]["delta_correct"], 2.7)
            for key in ("vs_fixed", "vs_rule", "vs_pair_swap", "vs_length"):
                p = early[key]
                np.testing.assert_allclose(p["batch_delta"], [.6]*9)
                np.testing.assert_allclose(p["ci_pp"], [2., 2.])
                self.assertLess(p["image_ci_pp"][0], 2.)
                self.assertGreater(p["image_ci_pp"][1], 2.)
                self.assertEqual(p["per_seed"], [9, 9, 9, 0, 0])
                self.assertEqual((p["wins"], p["ties"], p["losses"]), (9, 0, 0))
                self.assertEqual(p["p_exact"], 2/512)
            self.assertAlmostEqual(metrics["lr_early_dir"]["vs_semantic"]["delta_correct"], -5.4)
        comparison = report["points"]["R30"]["methods"]["lr_early"]["vs_fixed"]
        self.assertEqual(comparison["losses"], 9)
        self.assertEqual(comparison["p_exact"], 2/512)

    def test_image_clusters_sign_flip_and_ties(self):
        source = np.tile(np.repeat(["ChartQA", "TabMWP", "VQAv2"], 10), 9)
        compare = stats.Paired(source)
        zero = np.zeros((1, 270))
        # Both paired-image draws and source-stratified draws must cancel.
        for effect in (np.tile([1., -1.], 135), np.where(source == "ChartQA", 1.,
                                                       np.where(source == "TabMWP", -1., 0.))):
            p = compare(effect[None], zero)
            self.assertEqual(p["image_ci_pp"], [0., 0.])
            self.assertEqual(p["p_exact"], 1.)
            self.assertEqual(p["ties"], 9)
        delta = np.zeros((1, 270))
        delta[0, [0, 30, 60]] = 1
        p = compare(delta, zero)
        self.assertEqual((p["p_exact"], p["ties"]), (.25, 6))
        cancel = np.zeros((5, 270))
        cancel[:3, 0] = 1
        cancel[1:3, 1] = -1
        cancel[2, 2] = -1
        tied = compare(cancel, zero)
        self.assertEqual(tied["per_seed"], [1, 0, -1, 0, 0])
        self.assertEqual(tied["delta_correct"], 0.)

    def test_reject_unbalanced_or_unmatched_allocations(self):
        rows, weights = synthetic()
        rows[1]["dataset"] = "TabMWP"
        with self.assertRaisesRegex(ValueError, "balanced"):
            stats.summarize(rows, weights)
        rows, weights = synthetic()
        methods = weights["source_R20"]
        # Within each batch, spend one extra page on ChartQA taken from TabMWP.
        methods["lr_early"] = methods["adapted_rule"].copy()
        methods["lr_early"][:, 0] = np.eye(4)[2]
        methods["lr_early"][:, 10] = np.eye(4)[0]
        with self.assertRaisesRegex(ValueError, "page cost"):
            stats.summarize(rows, {"source_R20": methods})
        methods["lr_early"][:, 20] = np.eye(4)[2]  # exceeds the first batch peak
        with self.assertRaisesRegex(ValueError, "Invalid allocation"):
            stats.summarize(rows, {"R20": methods})


if __name__ == "__main__":
    unittest.main()
