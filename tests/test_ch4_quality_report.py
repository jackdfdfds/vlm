"""CPU-only checks for paired scoring, shard validation and cluster bootstrap."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from experiments.ch4.quality_report import (
    format_match, load_shards, main, paired, report, score, sensitivity,
)


def generation(text="25", eos=True):
    return dict(text="</think>\nFinal Answer: " + text, tokens=[7, 9], eos=eos)


def sample(row=0, seed=42, **methods):
    return dict(row_idx=row, image_id="paper", image_sha256=f"{row:064x}",
                question="At which S value?", answer="25", history=[1, 3, 5],
                seed=seed, limit=2, results=methods)


class TestQuality(unittest.TestCase):
    def test_fit_hash_required_and_propagated(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            a = sample(Window=generation())
            path = folder / "0.json"
            path.write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError, "fit hash"):
                load_shards([folder])
            path.write_text(json.dumps(dict(a, fit_sha256="a"*64)))
            out = report(load_shards([folder]), draws=10)
            self.assertEqual(out["fit_sha256"], "a"*64)
            other = sample(seed=44, Window=generation())
            (folder / "1.json").write_text(json.dumps(dict(other, fit_sha256="b"*64)))
            with self.assertRaisesRegex(ValueError, "pool"):
                load_shards([folder], seeds=2)

    def test_sensitivity_archived_dev32_cli(self):
        archive = Path(__file__).resolve().parents[1] / "outputs/ch4_probe/quality_dev32_8192.json"
        out = StringIO()
        with redirect_stdout(out):
            main(["--sensitivity", str(archive)])
        result = json.loads(out.getvalue())
        full, shared = result["all_pairs"], result["common_parsed"]
        self.assertEqual(full["n"], 32)
        self.assertEqual(full["strict"], dict(P20=11, T=6, E=8, F=15))
        self.assertEqual(full["reviewed"], dict(P20=12, T=6, E=9, F=17))
        self.assertEqual(shared["n"], 23)
        self.assertNotIn(355, shared["rows"])  # EOS but no parsed final answer.
        self.assertEqual(shared["strict"], dict(P20=9, T=4, E=6, F=11))
        self.assertEqual(shared["reviewed"], dict(P20=10, T=4, E=7, F=13))
        for control, strict, reviewed in (
            ("T", (6, 1, 0.125), (7, 1, 0.0703125)),
            ("E", (5, 2, 0.453125), (5, 2, 0.453125)),
            ("F", (2, 6, 0.2890625), (1, 6, 0.125)),
        ):
            for metric, (wins, losses, p) in (("strict", strict), ("reviewed", reviewed)):
                self.assertEqual(full["P20_minus"][control][metric], dict(
                    wins=wins, losses=losses, ties=32 - wins - losses,
                    delta_pp=100 * (wins - losses) / 32, mcnemar_two_sided_p=p))

    def test_sensitivity_keeps_failures_and_rejects_dependent_pairs(self):
        rows = {(i, 42): dict(sample(row=i, P20=generation(), T=generation(),
                                     E=generation(), F=dict(error="OOM")), image_id=f"p{i}")
                for i in range(2)}
        quality = report(rows, draws=10)
        original = deepcopy(quality)
        result = sensitivity(quality)
        self.assertEqual(quality, original)
        self.assertEqual(result["common_parsed"]["n"], 0)
        contrasts = result["all_pairs"]["P20_minus"]
        self.assertEqual(contrasts["T"]["strict"]["mcnemar_two_sided_p"], 1)
        self.assertEqual(contrasts["F"]["strict"]["mcnemar_two_sided_p"], 0.5)
        for field in ("row", "paper"):
            bad = deepcopy(quality)
            bad["records"][1][field] = bad["records"][0][field]
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                sensitivity(bad)
        quality["records"][0]["results"]["T"]["parsed"] = 1
        with self.assertRaisesRegex(ValueError, "flags"):
            sensitivity(quality)

    def test_format_equivalence(self):
        for pred, gold, q in [
            ("S=25.0", "25", "At which S value?"),
            ("τ = 0.50", ".5", "Which τ value?"),
            ("p ∈ [0.9,0.999]", r"p \in [0.9, 0.999]", ""),
            ("−12,000", "-1.2e4", ""),
            ("12.0 %", r"12\%", ""),
        ]:
            with self.subTest(pred=pred):
                self.assertTrue(format_match(pred, gold, q))
        for pred, gold in [
            ("1", "10"), ("3%", "3"), ("X=25", "25"), ("S=25", "Y=25"),
            ("1,00", "100"), ("25 cm", "25"), ("3.01", "3"),
            ("The answer is 25", "25"), ("S=25 or S=5", "25"), ("", ""),
        ]:
            with self.subTest(pred=pred):
                self.assertFalse(format_match(pred, gold, "At which S value?"))

    def test_stops(self):
        trunc = score(generation(eos=False), "25", "", 2)
        self.assertTrue(trunc["think_end"] and trunc["truncated"])
        self.assertFalse(trunc["reviewed"])
        unfinished = generation()
        unfinished["text"] = "reasoning Final Answer: 25"
        self.assertFalse(score(unfinished, "25", "", 2)["parsed"])
        with self.assertRaises(ValueError):
            score(generation(eos=False), "25", "", 3)
        with self.assertRaises(ValueError):
            score(generation(), "25", "", 1)

    def test_length_diagnostics_use_same_path_and_preserve_failures(self):
        rows = {}
        for i, raw in enumerate((generation(), generation(eos=False), {"error": "oom"})):
            if i < 2:
                raw["tokens"] = [7] * (2049 + i)
                raw["added"] = i
            if i == 1:
                raw["text"] = "unfinished"
            record = sample(row=i, F=raw)
            record["limit"] = 2050
            rows[i, 42] = record
        d = report(rows, draws=10)["diagnostics"]
        self.assertEqual(d["all_methods_eos"], 1)
        f = d["methods"]["F"]
        self.assertEqual(f["prefix_limits"]["2048"], dict(truncated=2, strict=0, reviewed=0))
        self.assertEqual(f["prefix_limits"]["2050"], dict(truncated=1, strict=1, reviewed=1))
        self.assertEqual(f["truncated_before_think_end"], 1)
        self.assertAlmostEqual(f["truncated_tail_4gram_repeat_mean"], 1 - 1/253)
        self.assertIsNone(f["added_head_group_pages"])

    def test_image_weighted_cluster_resampling(self):
        # Two seeds in one image. Papers contain two and one distinct charts.
        deltas = [("a", 0, [1, 1, 0]), ("a", 0, [-1, -1, 0]),
                  ("a", 1, [1, 1, 0]), ("b", 2, [0, 0, -1])]
        stats = paired(deltas)
        self.assertAlmostEqual(stats["strict"]["delta_pp"], 100/3)
        self.assertEqual(stats["strict"]["ci95_pp"], [0, 50])
        self.assertEqual(stats["truncated"]["ci95_pp"], [-100, 0])
        self.assertEqual(stats["papers"], 2)
        self.assertIsNone(paired(deltas[:3])["strict"]["ci95_pp"])
        self.assertEqual(stats, paired(deltas[::-1]))

    def test_disjoint_method_shards_and_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            for seed in (42, 123):
                a = sample(seed=seed, T=dict(error="OOM"))
                b = sample(seed=seed, Shared=generation("S=25"))
                (source / f"{seed}_a.json").write_text(json.dumps(a))
                (source / f"{seed}_b.json").write_text(json.dumps(b))
            records = load_shards([source], 1, 2, ["T", "Shared"])
            result = report(records, draws=50)
            self.assertEqual(result["totals"]["T"]["failed"], 2)
            self.assertEqual(result["totals"]["Shared"]["strict"], 0)
            self.assertEqual(result["totals"]["Shared"]["reviewed"], 2)
            self.assertEqual(result["comparisons"][0]["left"], "Shared")
            self.assertEqual(result["comparisons"][0]["reviewed"]["delta_pp"], 100)
            json.dumps(result, allow_nan=False)
            with self.assertRaisesRegex(ValueError, "seeds per chart"):
                load_shards([source], 1, 3)
            with self.assertRaisesRegex(ValueError, "charts"):
                load_shards([source], 2, 2)
            with self.assertRaisesRegex(ValueError, "method set"):
                load_shards([source], 1, 2, ["T", "Shared", "F"])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_shards([source, source], 1, 2)

    def test_shard_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "a.json").write_text(json.dumps(sample(E=generation())))
            for change in (dict(history=[0]), dict(image_id="other"), dict(limit=3),
                           dict(answer="3"), dict(row_idx=1)):
                with self.subTest(change=change):
                    (folder / "b.json").write_text(json.dumps(dict(sample(T=generation()), **change)))
                    with self.assertRaises(ValueError):
                        load_shards([folder])

    def test_baseline_prefix(self):
        old = {(0, 42): sample(F=generation(eos=False), T=generation(eos=False))}
        new = deepcopy(old)
        new[0, 42]["limit"] = 4
        for name, tokens in (("F", [7, 9, 3]), ("T", [7, 8, 3])):
            new[0, 42]["results"][name].update(tokens=tokens, eos=True)
        baseline = report(new, old)["baseline"]
        self.assertEqual(baseline["same_history"], 1)
        self.assertEqual(baseline["methods"]["F"]["same_prefix_recovered"], 1)
        self.assertEqual(baseline["methods"]["T"]["same_prefix_recovered"], 0)
        self.assertEqual(baseline["methods"]["F"]["change"]["strict"]["delta_pp"], 100)
        new[0, 42]["question"] = "changed"
        with self.assertRaisesRegex(ValueError, "identity"):
            report(new, old)
