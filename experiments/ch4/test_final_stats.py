"""Only synthetic matrices. These tests never load a benchmark partition."""
import json
import unittest

import numpy as np

from experiments.ch4 import final_stats as fs, robust_replay as r


def example(scene="S1", rate="20", exact=True):
    """One low-cost and one tied high-cost alternative per question."""
    image = np.r_[np.repeat(np.arange(120), 2), np.arange(120, 180)]
    source = np.repeat(np.arange(5), 60)
    k = np.tile([1, 2, 3, 4, 5, 8, 8], (300, 1))
    kv = 5000+k*r.BYTES
    kv[:, -1] -= 100
    pcie = k*r.BYTES
    pcie[:, -1] = 0
    y = np.tile([0, 1, 1, 1, 1, 1, 0], (300, 1))
    y[::5, 1] = 0
    cuts = np.zeros_like(y)
    cuts[::5, 1] = 1
    d = dict(image=image, source=source, visual=np.full(300, 40), k=k, kv=kv, y=y,
             cut=cuts, m1=np.tile([.5, .8, .9, .9], (300, 1)), pcie_bytes=pcie,
             task=np.where(np.arange(300) % 2, "lookup", "read"))
    j = fs.LANES.index(rate)
    layouts = [r.layout(d, scene, 20, seed) for seed in r.SEEDS]
    ids = np.stack([np.concatenate(g) for g in layouts])
    caps = np.array([[[len(g), k[g, j].sum(), k[g, j].sum(), k[g, j].max(), kv[g, j].max()]
                      for g in groups] for groups in layouts])
    baseline = np.full(ids.shape, j)
    routes = {name: baseline.copy() for name in fs.METHODS}
    random = np.eye(4)[baseline]
    if not exact:
        # With a loose cap every tier below or equal to the peak is feasible.
        random = np.zeros_like(random)
        random[:, :, :j+1] = 1/(j+1)
        routes["A4"][:] = 0
    return d, ids, caps, routes, random, scene, rate, exact


class TestFinalStats(unittest.TestCase):
    def test_cases_use_both_lower_bounds(self):
        def good():
            return dict(estimate=1., bonferroni_image=[.1, 2.],
                        bonferroni_batch=[.01, 2.], wins=8)
        a = {"M1-"+ref: good() for ref in fs.PRIMARY}
        self.assertEqual(fs.decision(a)["case"], 1)
        a["M1-F0"]["bonferroni_image"][0] = 0.
        self.assertEqual(fs.decision(a)["case"], 2)
        a["M1-20"]["bonferroni_batch"][0] = -.2
        self.assertEqual(fs.decision(a)["case"], 3)
        a["M1-20"] = good()
        a["M1-20"]["estimate"] = 0.
        self.assertEqual(fs.decision(a)["case"], 3)
        a["M1-20"]["estimate"] = float("nan")
        with self.assertRaises(ValueError):
            fs.decision(a)

    def test_cluster_percentiles_and_roundoff(self):
        draws = np.linspace(-.1, .3, 5000)
        comp = fs._comparison(np.array([.1, 0., -.1]), draws, draws, family=True)
        self.assertEqual((comp["wins"], comp["ties"], comp["losses"]), (1, 1, 1))
        np.testing.assert_allclose(comp["image_ci"], [-9., 29.])
        np.testing.assert_allclose(comp["bonferroni_batch"], [-10+1/3, 30-1/3])
        self.assertEqual(fs._bounds(np.full(5000, 1e-14), 2.5), [0., 0.])

    def test_exact_cost_and_no_performance_difference(self):
        data = example()
        t = fs.panel(*data)
        json.dumps(t, allow_nan=False)
        self.assertEqual(t["source_counts"], dict.fromkeys(r.SOURCES, 60))
        self.assertEqual(t["unique_images"], 180)
        self.assertEqual(t["decision"]["case"], 3)
        self.assertEqual(t["flexible_rate"], 0.)
        self.assertEqual(t["target_k"], 600)
        a = t["methods"]["M1"]
        self.assertEqual(a["correct"], 240)
        self.assertEqual(a["seed_correct"], [240.]*10)
        self.assertEqual(a["truncated_rate"], .2)
        self.assertEqual(a["same_image"]["pairs"], 120.)
        self.assertEqual(a["same_image"]["informative"], 0.)
        self.assertEqual(a["utilization"], 1)
        self.assertEqual(a["unused_k"], 0.)
        self.assertIsNone(a["downgrade"]["conditional"])
        self.assertEqual(a["delta_by_source"], dict.fromkeys(r.SOURCES, 0.))
        adjusted = {k for k, v in t["comparisons"].items() if "bonferroni_image" in v}
        self.assertEqual(adjusted, {"M1-20", "M1-F0", "M1-F1"})
        self.assertEqual(t["comparisons"]["M1-F0"]["bonferroni_batch"], [0., 0.])
        self.assertEqual(t["comparisons"]["M1-F"]["estimate"], 80.)
        self.assertEqual(t["fixed"]["F"]["refill_mib"], 0.)
        self.assertEqual(t["fixed"]["all_pages"]["total_refill_bytes"], 300*8*r.BYTES)
        self.assertIsNone(t["savings"]["M1-F"]["refill"])
        self.assertGreater(t["savings"]["M1-F"]["kv"]["estimate"], 0.)
        for field in ("image_ci", "batch_ci"):
            np.testing.assert_allclose(t["savings"]["M1-30"]["refill"][field], [100/3]*2)

    def test_slack_random_marginals_and_exclusion(self):
        t = fs.panel(*example(scene="S6", exact=False))
        self.assertEqual(t["n"], 240)
        self.assertEqual(t["unique_images"], 120)
        self.assertNotIn("TabMWP", t["source_counts"])
        self.assertIsNone(t["decision"])
        self.assertEqual(t["flexible_rate"], 1.)
        random = t["methods"]["random"]
        self.assertEqual(random["correct"], 96.)
        self.assertEqual(random["truncated_rate"], .10)
        self.assertEqual(random["peak_k"], 2)
        self.assertEqual(random["utilization"], .75)
        self.assertEqual(random["downgrade"]["count"], 120)
        self.assertEqual(random["downgrade"]["rate"], .4)
        self.assertEqual(random["downgrade"]["conditional"], .8)
        self.assertEqual(t["methods"]["A4"]["unused_k"], 240)
        self.assertEqual(t["comparisons"]["M1-A4"]["delta_correct"], 192)
        self.assertEqual(t["comparisons"]["M1-A4"]["wins"], 10)
        self.assertNotIn("bonferroni_image", t["comparisons"]["M1-20"])

    def test_auxiliary_has_no_primary_gate(self):
        t = fs.panel(*example(rate="30"))
        self.assertIsNone(t["decision"])
        self.assertEqual(t["comparisons"]["M1-30"]["batch_ci"], [0., 0.])
        self.assertEqual(t["comparisons"]["M1-20"]["delta_correct"], 60)
        self.assertEqual(t["source_comparisons"]["ChartQA"]["image_ci"], [0., 0.])
        self.assertFalse(any("bonferroni_image" in a for a in t["comparisons"].values()))

    def test_stops_on_changed_order_caps_and_labels(self):
        for error in ("layout", "cap", "cut", "shape", "transfer"):
            data = example()
            d, ids, caps, routes = data[:4]
            if error == "layout":
                ids[0, 0] = ids[0, 1]
            if error == "cap":
                caps[1, 1, 4] += 1
            if error == "cut":
                d["y"][0, 1] = 1
            if error == "shape":
                del routes["A5"]
            if error == "transfer":
                d["pcie_bytes"][2, 0] += 1
            with self.subTest(error=error), self.assertRaises(ValueError):
                fs.panel(*data)

    def test_stops_on_violated_constraint_or_declared_optimum(self):
        for error in ("peak", "underspent", "random", "oracle", "m1"):
            data = example(exact=error == "underspent")
            d, ids, _, routes, random = data[:5]
            if error == "peak":
                routes["A5"][0, 0] = 2
            if error == "underspent":
                routes["F0"][0, 1] = 0
            if error == "random":
                random[0, 0, 0] = -.5
            if error == "oracle":
                routes["oracle"][0, np.flatnonzero(d["y"][ids[0], 1])[0]] = 0
            if error == "m1":
                routes["M1"][0, 0] = 0
            with self.subTest(error=error), self.assertRaises(ValueError):
                fs.panel(*data)

    def test_swaps_keep_same_image_lanes(self):
        d, ids = example()[:2]
        d["y"][:, :4] = 0
        d["y"][::2, 0] = 1
        d["y"][1::2, 1] = 1
        swaps = fs._swaps(d, ids, ids % 2, 1, fs.mech._pairs(d))
        self.assertEqual(swaps["better"], 120)
        self.assertEqual(swaps["delta_vs_random"], 120)
        self.assertEqual(swaps["informative"], 120)
        self.assertEqual(swaps["worse"], 0)


if __name__ == "__main__":
    unittest.main()
