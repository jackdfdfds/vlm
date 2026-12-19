"""E5 reporting checks on synthetic measurements, no GPU or development records."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import e5_report as rep
from experiments.ch4.instruct_report import directory_stats


class ReportTests(unittest.TestCase):
    def test_solver_agreement_requires_pairs_and_does_not_export_content(self):
        def batch(name, **fields):
            row = dict(index=0, scores=[[0.5]], value=[1.], lane=1, k=2, ids=[[2, 5]],
                       tokens=[7], pcie_bytes=40, kv_bytes=100, prediction="private")
            return dict(series="resources", method=name, rows=[dict(row, **fields)], j=1)

        base = batch("Risk")
        self.assertEqual(rep.solver_checks([base]), [])
        a, b = rep.solver_checks([base, batch("RiskDP"), batch("RiskGreedy", ids=[[1, 3]])])
        self.assertEqual((a["n"], a["ids_match"], b["ids_match"], b["lane_match"]), (1, 1, 0, 1))
        self.assertNotIn("private", json.dumps(a))
        with self.assertRaises(ValueError):
            rep.solver_checks([base, batch("RiskPacked", index=1)])

    def test_stats_are_finite_and_do_not_impute_unavailable(self):
        self.assertIsNone(rep.stats([None, None]))
        self.assertEqual(rep.stats([2., 1., None])["p50"], 1.5)
        self.assertEqual(rep.stats([2., 1., None])["n"], 2)
        with self.assertRaises(ValueError):
            rep.stats([float("nan")])
        with self.assertRaises(ValueError):
            rep.stats(["abc"])

    def test_coverage_is_separate_from_matches(self):
        value = rep.summary([dict(ids_match=True, value_error=0.),
                             dict(ids_match=False, value_error=1.), dict(value_error=2., prediction="private")])
        self.assertEqual(value["n"], 3)
        self.assertEqual(value["ids_match"], 1)
        self.assertEqual(value["ids_match_n"], 2)
        self.assertEqual(value["value_error"], 2.)
        self.assertEqual(value["value_error_zero"], 1)
        self.assertNotIn("private", json.dumps(value))
        self.assertIsNone(rep.summary([]))

    def test_contrast_preserves_whole_image_and_batch_pairing(self):
        a = [[(0, 2, 0, 1, 10, 20, 30), (1, 2, 0, 0, 20, 40, 50)], [(2, 3, 0, 1, 15, 30, 35)]]
        b = [[(0, 2, 0, 1, 20, 40, 40), (1, 2, 0, 0, 40, 80, 70)], [(2, 3, 0, 0, 30, 60, 50)]]
        x = rep.contrast(a, b)
        self.assertEqual(x["images"], 2)
        self.assertEqual(x["sources"]["VQAv2"]["rescued"], 1)
        self.assertAlmostEqual(x["accuracy_pp"]["estimate"], 100/3)
        self.assertEqual(x["refill_saving_pct"]["batch95"], [50., 50.])
        self.assertEqual(x["visual_saving_pct"]["image95"], [50., 50.])
        self.assertAlmostEqual(x["both_turns_saving_pct"]["estimate"], 100*(1-115/160))
        self.assertIsNone(rep.contrast(a[:1], b[:1])["accuracy_pp"]["batch95"])
        for left, right in ((a, b[::-1]), (a*2, b*2), (a, [b[0]+b[1]])):
            with self.assertRaises(ValueError):
                rep.contrast(left, right)

    def test_stock_features_and_coverage_are_independent(self):
        a = dict(length_w=np.ones((1, 1)), length_b=0., directory_w=np.eye(11), directory_b=0.)
        a.update({"change1"+str(i): np.array(0.) for i in range(8)})
        scores = np.tile([1, 3, 5, 2], (4, 1))
        ids = np.tile([1, 2], (4, 4, 1)).tolist()
        costs = [1, 2, 3, 4]
        common = dict(index=0, ids=ids, k=2, scores=scores.tolist(), costs=costs,
                      visual=20, anchors=4, pages=4, history=[42], pcie_bytes=2, kv_bytes=2,
                      tokens=[7], prediction="private")
        row = dict(common, lane=1, directory=directory_stats(scores, costs), length=2., colour=.6,
                   win=[0.]*4, loss=[0.]*4, value=[0.]*4)
        batch = dict(method="Risk", j=1, offset=0, rows=[row])
        stock = {1: dict(method="fixed", stock_routing=True, rows=[common])}
        source = dict(data=dict(k=np.asarray([costs]), kv=np.asarray([costs])),
                      x=dict(length=np.array([[2.]]), colour=np.array([.6])))
        with patch.object(rep, "model", return_value=a):
            record, = rep.control(batch, stock, source)
            self.assertTrue(record["lane_match"] and record["ids_match"])
            self.assertEqual(record["value_error"], 0.)
            self.assertTrue(record["ids_topk"])
            row.update(k=1, ids=np.tile([2], (4, 4, 1)).tolist(), lane=0, value=[1., 0., 0., 0.])
            record, = rep.control(batch, stock, source)
            self.assertFalse(record["lane_match"])
            self.assertNotIn("ids_match", record)
            self.assertEqual(record["value_error"], 1.)
            stock[1]["stock_routing"] = False
            with self.assertRaises(ValueError):
                rep.control(batch, stock, source)
        self.assertFalse(rep.control(batch, {}, source))

    @staticmethod
    def batch():
        row = {tag: 1 for tag in rep.ROW}
        row.update(index=0, generated=2, tokens=[1], prefill_count=2, pcie_bytes=1, kv_bytes=4,
                   workspace=dict.fromkeys(rep.TEMP, 0))
        meter = dict(memory=dict.fromkeys(rep.MEM, 1), stages={}, profiler=None,
                     transfers={tag: dict(bytes=1, calls=1) for tag in rep.DMA})
        return dict(series="check", method="Risk", j=1, size=20, block=0, mode="natural",
                    repeat=0, rows=[row], wall_ms=200, offset=0, gpu_batch=1, waiting_bytes=4,
                    weight_bytes=1, batch_wait_ms=0, trial=["check", "Risk", 1, 20, 0, "natural", 0],
                    decision=dict(predict_ms=.3, solve_ms=.2, other_ms=.1, fallback=False), meter=meter)

    def test_four_way_attribution_is_post_hoc_and_requires_coverage(self):
        measured = [dict(index=3, lane=1, offline_lane=0, offline_correct=1, same_lane_correct=0, correct=1)]
        batch = dict(method="Risk")
        audits = {(j,): [dict(index=3, correct=int(j == 1), same_lane_correct=int(j == 0))] for j in range(4)}
        stock = {j: dict(trial=[j]) for j in range(4)}
        self.assertFalse(rep.attribution(batch, measured, {0: stock[0]}, audits))
        x, = rep.attribution(batch, measured, stock, audits)
        self.assertEqual(x["online_equal"], 1)
        self.assertEqual(x["historical_policy_current_answers"], 0)
        self.assertEqual(x["current_policy_current_answers"], 1)
        audits[(0,)][0]["index"] = 8
        with self.assertRaises(ValueError):
            rep.attribution(batch, measured, stock, audits)

    def test_full_uses_resident_bytes_not_recalled_page_cost(self):
        doc = self.batch()
        doc.update(method="F", j=4)
        doc["trial"][1:3] = ["F", 4]
        doc["rows"][0].update(visual=24, kv_bytes=24*28*2048, history_h2d=0, pcie_bytes=0, archive_bytes=0)
        for field in doc["meter"]["transfers"].values():
            field["bytes"] = 0
        rep.verify(doc, {"20": [[0]]})
        doc["rows"][0].update(kv_bytes=4*2048)
        with self.assertRaises(ValueError):
            rep.verify(doc, {"20": [[0]]})

    def test_ledger_identity_and_repeated_prefill(self):
        jobs = {"20": [[0]]}
        rep.verify(self.batch(), jobs)
        invalid = self.batch()
        invalid["rows"][0]["tpot_ms"] = None
        with self.assertRaises(ValueError):
            rep.verify(invalid, jobs)
        for key in ("history_h2d", "archive_bytes", "kv_bytes", "pcie_bytes", "prefill_count", "index"):
            b = self.batch()
            b["rows"][0][key] = 9
            with self.assertRaises(ValueError):
                rep.verify(b, jobs)

    def test_pair_measures_compare_only_matching_repeats(self):
        x, y, z = (self.batch() for _ in range(3))
        for b in (x, y, z):
            b["series"] = "perf"
        y.update(method="fixed", j=2, wall_ms=300)
        z.update(repeat=1, wall_ms=900)
        test, = rep.speed_pairs([x, y, z])
        self.assertEqual(test["repeats"], 1)
        self.assertEqual(test["steps"]["wall_ms"]["faster"], 1)
        self.assertEqual(test["requests_s_change_pct"], 50.)
        y["rows"][0]["index"] = 3
        with self.assertRaises(ValueError):
            rep.speed_pairs([x, y])

    def test_admission_includes_all_measured_modes(self):
        x = self.batch()
        x["rows"][0].update(costs=[1, 1, 3, 4], lane=1)
        d = dict(k=np.array([[1, 1, 3, 4]]), kv=np.array([[4, 4, 6, 7]]))
        rep.admission(x, d)
        x["rows"][0].update(lane=2, k=3, kv_bytes=6)
        with self.assertRaises(ValueError):
            rep.admission(x, d)

    def test_throughput_is_elapsed_time_weighted(self):
        a, b = self.batch(), self.batch()
        b["wall_ms"] = 800
        b["rows"][0].update(generated=4, tpot_ms=3.)
        p = rep.measurements([a, b])
        self.assertEqual(p["requests_s"], 2.)
        self.assertEqual(p["tokens_s"], 6.)
        self.assertEqual(p["step_weighted_tpot_ms"], 2.5)
        self.assertEqual(p["stages"]["T7"]["cpu_ms"]["mean"], .2)
        self.assertIsNone(p["stages"]["T7"]["gpu_ms"])


if __name__ == "__main__":
    unittest.main()
