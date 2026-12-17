"""CPU-only transfer and per-source budget checks. All inputs are synthetic."""
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from experiments.ch4 import budget_evaluate as ev
from experiments.ch4 import budget_expansion as sampling
from experiments.ch4 import budget_learn as learn
from experiments.ch4 import expansion_report as report


def block():
    # Three sources, ten questions each. At R20 the mixed solution transfers
    # ten pages from B to A. Separately constrained optima keep both at R20.
    source = np.repeat(["ChartQA", "TabMWP", "VQAv2"], 10)
    k = np.repeat([[1, 2, 3, 5, 9], [1, 2, 3, 5, 9], [2, 3, 5, 8, 14]], 10, axis=0)
    active = np.repeat([[0, .6, .85, 1], [1, .7, 0, 0], [0, .95, 1, .1]], 10, axis=0)
    pred = {key: active.copy() for key in ("lr_length", "lr_text", "lr_prefill", "lr_prefill_dir")}
    y = np.eye(5, dtype=int)[np.repeat([2, 0, 1], 10)]
    rows = [dict(dataset=tag, task="read", question_label="R30", rule_label="R30",
                 anchors=4, visual=4+4*int(k[i, -1]),
                 results={lane: dict(added=0, truncated=False) for lane in ev.LANES})
            for i, tag in enumerate(source)]
    return source, k, pred, y, rows


class TransferTest(unittest.TestCase):
    def test_block_and_within_source_constraints(self):
        source, k, pred, y, rows = block()
        calls = []

        def checked(cost, values, total, peak):
            chosen = ev.route(cost, values, total, peak)
            calls.append((cost.copy(), total, peak, chosen))
            for w in chosen.values():
                np.testing.assert_array_equal(w.sum(1), np.ones(len(cost)))
                self.assertEqual(int((cost*w).sum()), total)
                self.assertLessEqual(int(cost[w > 0].max()), peak)
            return chosen

        with patch.object(report, "route", side_effect=checked):
            result = report.analyze(pred, y, k, rows)
        self.assertEqual(len(calls), 8)
        order = np.random.default_rng(42).permutation(30)
        groups = [order] + [order[source[order] == t] for t in np.unique(source)]
        for b, (label, lane, total, peak) in enumerate((("R20", 1, 70, 3), ("R30", 2, 110, 5))):
            point = result["points"][label]
            self.assertEqual(point["limits"], [[total, peak]])
            for i, group in enumerate(groups):
                cost, local, cap, _ = calls[4*b+i]
                np.testing.assert_array_equal(cost, k[group, :4])
                self.assertEqual((local, cap), (int(k[group, lane].sum()), peak))
            for key, stats in point["methods"].items():
                self.assertLessEqual(stats["peak"]["k"], peak)
                if not key.endswith("oracle_cap"):
                    self.assertAlmostEqual(stats["mean"]["k"]*30, total)
                else:
                    self.assertLessEqual(stats["mean"]["k"]*30, total+1e-8)
                rule = "within_adapted_rule" if key.startswith("within_") else "adapted_rule"
                self.assertAlmostEqual(stats["vs_rule"]["delta_correct"],
                                       stats["correct"] - point["methods"][rule]["correct"])
        methods = result["points"]["R20"]["methods"]
        self.assertEqual(result["fixed"]["R20"]["correct"], 10)
        self.assertEqual(methods["lr_prefill"]["correct"], 30)
        self.assertEqual(methods["within_lr_prefill"]["correct"], 10)
        self.assertEqual(methods["within_oracle"]["correct"], 20)
        self.assertEqual(methods["within_oracle_cap"]["correct"], 25)
        self.assertEqual(methods["within_lr_prefill"]["by_source"],
                         {"ChartQA": 0., "TabMWP": 0., "VQAv2": 1.})
        self.assertEqual(methods["lr_prefill"]["vs_fixed"]["delta_correct"], 20)
        high = result["points"]["R30"]["methods"]
        self.assertEqual(high["oracle_cap"]["correct"], 30)
        self.assertLess(high["oracle"]["correct"], high["oracle_cap"]["correct"])

    def test_incomplete_or_unbalanced_block_fails(self):
        _, k, pred, y, rows = block()
        with self.assertRaisesRegex(ValueError, "complete blocks"):
            report.analyze(pred, y, k, rows[:-2])
        rows[0]["dataset"] = rows[1]["dataset"] = "TabMWP"
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            report.analyze(pred, y, k, rows)

    def test_pilot_only_and_label_blind_choices(self):
        _, k, _, y, rows = block()
        rng = np.random.default_rng(7)
        data = {name: rng.normal(size=(94, d)) for name, d in
                (("length", 1), ("text", 10), ("prefill", 10), ("directory", 50))}
        train = {name: x[:64] for name, x in data.items()}
        new = {name: x[64:] for name, x in data.items()}
        targets = rng.integers(0, 2, size=(64, 5))
        with threadpool_limits(limits=1), patch.object(
                learn, "project_fit", wraps=learn.project_fit) as project, patch.object(
                learn, "fit_model", wraps=learn.fit_model) as fit:
            pred = report.transfer(train, targets, new)
        for c in project.call_args_list:
            name, matrix = c.args
            np.testing.assert_array_equal(matrix, train[name])
        self.assertEqual(fit.call_count, 18)
        for c in fit.call_args_list:
            self.assertEqual(c.args[1].shape[0], 64)
            np.testing.assert_array_equal(c.args[2], targets[:, :4])
        self.assertTrue(all(v.shape == (30, 4) for v in pred.values()))
        with self.assertRaisesRegex(ValueError, "pilot"):
            report.transfer(train, targets[:63], new)
        with self.assertRaisesRegex(ValueError, "pilot"):
            report.transfer(dict(train, text=train["text"][:63]), targets, new)
        with self.assertRaisesRegex(ValueError, "pilot"):
            report.transfer(train, targets, dict(new, prefill=new["prefill"][:-1]))

        def choose(labels):
            decisions = []

            def capture(*args):
                # analyze adds hindsight baselines afterward. Record only deployable choices.
                w = ev.route(*args)
                decisions.append({name: v.copy() for name, v in w.items()})
                return w

            with patch.object(report, "route", side_effect=capture):
                stats = report.analyze(pred, labels, k, rows)
            return decisions, stats

        original, first = choose(y)
        changed, second = choose(1-y)
        self.assertNotEqual(first["fixed"]["R20"]["correct"], second["fixed"]["R20"]["correct"])
        self.assertEqual(len(original), 8)
        self.assertEqual(len(original), len(changed))
        for a, b in zip(original, changed):
            self.assertEqual(set(a), set(b))
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_pilot_source_accounting(self):
        source, k, pred, y, _ = block()
        splits = [[np.random.default_rng(i).permutation(30).tolist()] for i in range(2)]
        predictions = {key: np.stack([x, x]) for key, x in pred.items()}
        routed = ev.route(k[:, :4], pred, 70, 3)
        weights = {key: np.stack([x, x]) for key, x in routed.items()}
        result = ev.source_accounting(y, k, source, splits, predictions, weights)
        self.assertEqual(set(result), set(source))
        for tag, fixed, mixed, hits, upper in (("ChartQA", 20, 30, 0, 5),
                                              ("TabMWP", 20, 10, 0, 5),
                                              ("VQAv2", 30, 30, 10, 10)):
            r = result[tag]
            self.assertEqual((r["fixed_pages"], r["fixed_correct"]), (fixed, hits))
            self.assertEqual(r["restricted_oracle"], [upper, upper])
            for key in pred:
                self.assertEqual((r[key]["pages"], r[key]["correct"]), (mixed, 10))
                self.assertEqual(r[key]["restricted"], [hits, hits])


class DuplicateTest(unittest.TestCase):
    @staticmethod
    def image(number, compression=6):
        buf = io.BytesIO()
        Image.new("RGB", (24, 24), (number, 70, 100)).save(buf, "PNG", compress_level=compression)
        return buf.getvalue()

    def test_reject_relabelled_and_reencoded_images(self):
        pilot = [self.image(i) for i in range(32)]
        old = [dict(dataset="ChartQA", image_id="original")]
        assets = {sampling.digest(blob): blob for blob in pilot}
        questions = [dict(question=f"q{i}", reference="abc", type="read", answer_form="text")
                     for i in (0, 1)]

        def entry(name, blob):
            return json.dumps(dict(dataset="ChartQA", split="train", image_path=name, image_id=name,
                                   source="human", image_sha256=sampling.digest(blob), questions=questions))

        self.assertNotEqual(pilot[0], self.image(0, 0))
        for name, blob in (("original", self.image(44)), ("renamed", pilot[0]),
                           ("reencoded", self.image(0, 0)), ("two_new", self.image(80, 0))):
            manifest = (entry("first", self.image(80))+"\n"+entry(name, blob)).encode()
            files = {"manifest.jsonl": manifest, "first": self.image(80), name: blob}
            with self.subTest(case=name), patch.object(sampling, "read_sources", return_value=(old, assets)), \
                    patch.object(Path, "read_bytes", lambda path: files[path.name]), \
                    self.assertRaisesRegex(ValueError, "repeated image"):
                sampling.collect(Path("synthetic"))


if __name__ == "__main__":
    unittest.main()
