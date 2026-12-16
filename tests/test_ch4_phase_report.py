"""End-to-end paired Dev report checks on synthetic, CPU-only shards."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.ch4 import phase_boundaries, phase_replay, phase_report


def sample(i, base):
    lanes = {}
    # The first free token after the common prefix can already differ.
    for j, name in enumerate(phase_report.LABELS):
        prefix = [12345] + ([1] if name == "F" else [2]) * 9 + [j // 3] * 10
        if name == "Focus4":
            prefix[10] = 4
        lanes[name] = dict(tokens=prefix + [j, 9], text="</think>\nFinal Answer: private_gold",
                           eos=True, added=0 if name == "F" else 2)
    answer = dict(row_idx=i+1000, image_id=f"paper{i}", image_sha256=f"{i:064x}",
                  seed=42+i, split="dev", seed_mode="legacy", base_seed=42,
                  question="private_question", answer="private_gold", results=lanes,
                  history=[12345], limit=4096, k=1, gpu="NVIDIA L4")
    layer = dict(base, index=i, row=i+1000, paper=f"paper{i}", image_sha256=f"{i:064x}",
                 trace_sha256=f"{i+100:064x}", entry_trace_sha256=f"{i+200:064x}")
    return answer, layer


class PhaseReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x = np.random.default_rng(11).uniform(size=(32, 22, 8, 2)).astype("f") / 2
        cls.base = dict(phase_replay.evaluate(x, x, 1), boundaries=phase_boundaries.collect(x, x, 1))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.answers, self.layers, self.out = root/"answers", root/"layers", root/"out"
        self.answers.mkdir()
        self.layers.mkdir()
        for i in range(128, 160):
            answer, layer = sample(i, self.base)
            (self.answers/f"{i}.json").write_text(json.dumps(answer))
            (self.layers/f"{i}.json").write_text(json.dumps(layer))
        self.argv = ["--answers", str(self.answers), "--layers", str(self.layers),
                     "--out", str(self.out)]

    def test_reports_contain_only_approved_metrics(self):
        phase_report.main(self.argv)
        results = {f.stem: json.loads(f.read_bytes()) for f in self.out.glob("*.json")}
        self.assertEqual(set(results), {"quality", "replay", "boundaries"})
        self.assertEqual(results["quality"]["totals"]["Even"]["strict"], 32)
        self.assertAlmostEqual(
            results["quality"]["totals"]["Even"]["added_pages_per_1000_inputs"], 2000 / 21)
        for comparison in results["quality"]["comparisons"]:
            self.assertEqual(comparison["strict"]["mcnemar_exact_two_sided_p"], 1.)
        self.assertEqual(results["replay"]["protocol"]["steps"], 32 * 21)
        self.assertEqual(len(results["boundaries"]["records"]), 16)
        self.assertNotIn("boundaries", results["replay"]["records"][0])
        self.assertNotIn("private_", json.dumps(results))
        for r in results["quality"]["records"]:
            self.assertEqual(r["results"]["Focus3"]["tokens"], 22)
            self.assertNotIn("history", r)

    def test_paired_exact_direction(self):
        samples = {}
        for i in range(128, 133):
            record, _ = sample(i, self.base)
            record["results"]["Focus3"]["text"] = "</think>\nFinal Answer: wrong"
            samples[i + 1000, i + 42] = record
        result = phase_report._quality(samples)
        diff = next(c["strict"] for c in result["comparisons"]
                    if c["left"] == "Even" and c["right"] == "Focus3")
        self.assertEqual((diff["left_only"], diff["right_only"]), (5, 0))
        self.assertEqual(diff["mcnemar_exact_two_sided_p"], 2 / 32)

    def test_reject_missing_or_misnumbered_shards(self):
        (self.layers/"142.json").rename(self.layers/"160.json")
        with self.assertRaisesRegex(ValueError, "indices"):
            phase_report.main(self.argv)
        self.assertFalse(self.out.exists())

    def test_pair_metadata_order_and_prefix_checks(self):
        for key, bad in (("seed", 42), ("split", "test"), ("limit", 8192), ("k", 3),
                         ("row_idx", 10), ("image_id", "wrong"), ("image_sha256", "a"*64)):
            answer, layer = sample(128, self.base)
            answer[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                phase_report._validate_pair(128, answer, layer)
        answer, layer = sample(128, self.base)
        for name, index in (("F", 0), ("Focus4", 9), ("Focus3", 19), ("EMA8", 19)):
            bad = deepcopy(answer)
            bad["results"][name]["tokens"][index] = 888
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "tokens"):
                phase_report._validate_pair(128, bad, layer)
        with self.assertRaisesRegex(ValueError, "lane order"):
            phase_report._validate_pair(
                128, dict(answer, results=dict(reversed(list(answer["results"].items())))), layer)
        with self.assertRaisesRegex(ValueError, "length"):
            phase_report._validate_pair(128, answer, dict(layer, tokens=20))
        answer["results"]["F"]["tokens"].extend([3] * 2000)
        phase_report._validate_pair(128, answer, dict(layer, tokens=512))

    def test_reject_overlap_in_any_prior_experiment(self):
        for key in ("row", "paper", "image_sha256", "trace_sha256"):
            _, layer = sample(128, self.base)
            old = dict(row=77, paper="old", image_sha256="f"*64, trace_sha256="e"*64)
            old[key] = layer["entry_trace_sha256" if key == "trace_sha256" else key]
            path = self.out.parent/"old.json"
            path.write_text(json.dumps(dict(records=[old])))
            args = self.argv + ["--previous", str(phase_report.PREVIOUS[0]), str(path)]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Repeated"):
                phase_report.main(args)
        self.assertFalse(self.out.exists())

    def test_unexpected_raw_outputs_cannot_leak_through_replay(self):
        _, layer = sample(128, deepcopy(self.base))
        for dest in (layer, layer["methods"]["Even"],
                     layer["boundaries"]["candidates"]["8-8-8-8"]["Focus3"]):
            dest["text"] = "private_output"
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                phase_report._validate_metrics(layer)
            del dest["text"]
