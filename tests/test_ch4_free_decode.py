"""CPU checks for EOS-aware static-batch accounting and paired comparisons."""
import unittest
from types import SimpleNamespace

import numpy as np

from experiments.ch4.free_decode import (
    COMMON, METHODS, METRICS, Lanes, check_routes, choose_batch, summarize, validate,
)


def sample(method):
    lanes = Lanes(2, [8], 0)
    lanes.accept([8, 3])
    lanes.accept([8, 4])
    lanes.accept([7, 8])
    counts = lanes.report()
    row = dict.fromkeys(COMMON, "test")
    row.update(dict.fromkeys(METRICS, 0))
    row.update(counts)
    row.update(steps=2, repeats=1, rep=0, status="ok", method=method, limit=3,
               batch=2, route_events={"F": 0, "E": 12}.get(method, 4),
               refresh_steps=2 if method == "E" else 0,
               step_ms=[2, 3], wall_ms=10, ttft_ms=5, decode_ms=5,
               end_to_end_tok_s=400, decode_tok_s=400,
               output_ids_d2h_bytes=48, feedback_ids_h2d_bytes=32,
               added_head_group_pages=0, route_sha256="abc", final_cache_verified=method != "F")
    return row


class TestFreeDecode(unittest.TestCase):
    def test_eos_padding_and_limit(self):
        lanes = Lanes(3, [7, 8], 9)
        self.assertEqual(lanes.accept([7, 2, 3]), [9, 2, 3])
        self.assertEqual(lanes.accept([4, 8, 1]), [9, 9, 1])
        self.assertEqual(lanes.accept([8, 7, 5]), [9, 9, 5])
        self.assertEqual(lanes.output, [[7], [2, 8], [3, 1, 5]])
        report = lanes.report()
        self.assertEqual(report["first_eos_positions"], [1, 2, None])
        self.assertEqual(report["generated_tokens"], 6)
        self.assertEqual(report["content_tokens"], 4)
        self.assertEqual(report["padded_tokens"], 3)
        self.assertEqual(report["active_counts"], [3, 2, 1])
        self.assertEqual(report["capped"], 1)
        self.assertNotIn("output", report)

    def test_all_first_token_eos(self):
        lanes = Lanes(2, [7, 8], 9)
        lanes.accept([8, 7])
        self.assertEqual(lanes.report()["content_tokens"], 0)
        with self.assertRaises(ValueError):
            lanes.accept([8, 7])

    def test_batch_selection_ignores_answers(self):
        records = [dict(image_bytes=im, question=q) for im, q in
                   [(b"a", "A"), (b"a", "B"), (b"b", "BB"), (b"c", "C")]]
        picked = choose_batch(records, list, 2)
        self.assertEqual([r["question"] for r, _ in picked], ["A", "C"])
        with self.assertRaises(ValueError):
            choose_batch(records, list, 3)

    def test_check_slot_differences(self):
        old, new = np.array([[0, 1]]), np.array([[0, 2]])
        cache = SimpleNamespace(
            method="A20", check=lambda: None, directory={4: None}, batch=1, h=1, k=2, pages=3, d=128,
            history=[(0, 4, old), (20, 4, new)], changes=1, up_idx=8, down_idx=32,
            cpu={4: None}, d2h=3*4*128*4)
        check_routes(cache, 20)
        cache.changes = 0
        with self.assertRaises(ValueError):
            check_routes(cache, 20)

    def test_summary_rejects_any_unpaired_output(self):
        records = [sample(m) for m in METHODS]
        report = summarize(records)
        self.assertEqual(report["matched_d20_a20_pairs"], 1)
        for changed in [dict(output_sha256=["bad", "hash"]), dict(route_sha256="different"),
                        dict(prompt_sha256="wrong"), dict(first_prediction_sha256="wrong")]:
            with self.assertRaises(ValueError):
                summarize(records[:-1] + [dict(records[-1], **changed)])
        failed = dict(records[-1], status="oom")
        report = summarize(records[:-1] + [failed])
        self.assertEqual(report["matched_d20_a20_pairs"], 0)
        self.assertIsNone(report["cells"][-1]["decode_tok_s"])

    def test_exclude_padding_and_duplicate_eos(self):
        base = sample("E")
        validate(base)
        for bad in [dict(active_counts=[2, 2, 1]), dict(generated_tokens=6), dict(padded_tokens=0),
                    dict(first_eos_positions=[1, 2]), dict(decode_tok_s=800),
                    dict(output_ids_d2h_bytes=32), dict(added_head_group_pages=1)]:
            with self.assertRaises(ValueError):
                validate(dict(base, **bad))
