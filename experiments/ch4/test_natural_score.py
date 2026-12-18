"""CPU-only scoring checks, with no natural_v1 data or model outputs."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from experiments.ch4 import natural_probe as probe
from experiments.ch4 import natural_score as ns


def question(source, answer="42", **kw):
    return dict(dataset=source, reference=answer, answers=[answer], **kw)


def lane(prediction="42", **kwargs):
    result = dict(prediction=prediction, tokens=[1], truncated=False, generated_tokens=2, k=2,
                  pcie_bytes=2**20, live_visual_kv_mb=2., gpu_directory_mb=.05,
                  ttft_ms=10., decode_ms=4., e2e_ms=14.)
    result.update(kwargs)
    return result


def record(image, source, answers):
    scores = {}
    for label, correct, k in zip(ns.LABELS, answers, (1, 2, 3, 5, 6, 7, 7), strict=True):
        response = lane("42" if correct else "Invalid response", k=k)
        ref = question(source)
        if source in ("VQAv2", "TextVQA"):
            ref["answers"] *= 10
        scores[label] = ns.lane_result(response, ref, lane())
    return dict(dataset=source, image=image, visual=32, first_no=False, results=scores)


def mock_shard(base):
    dest = base/"run/train-01"
    dest.mkdir(parents=True)
    upload = base/"upload/train/train-01.zip"
    upload.parent.mkdir(parents=True)
    private = base/"local/train.jsonl"
    private.parent.mkdir()
    refs, prompts = [], []
    with ZipFile(upload, "w") as z:
        for ds in ns.SOURCES:
            count = 1 if ds == "TabMWP" else 2
            for _ in range(20//count):
                image = f"unit-test-image-{len(refs)}".encode()
                sha = ns.digest(image)
                z.writestr(sha, image)
                for _ in range(count):
                    i = len(refs)
                    q = dict(question=f"secret-question-{i}", index=i, image_sha256=sha)
                    prompts.append(q)
                    ref = dict(**q, split="train", official_split="train", uid=f"train-01-{i:03d}",
                               shard=1, dataset=ds, reference="42", answers=["42"]*10, type="read")
                    refs.append(ref)
        z.writestr("inputs.json", json.dumps(prompts))
    private.write_bytes("".join(json.dumps(r)+"\n" for r in refs).encode())
    pack = ns.digest(upload.read_bytes())
    bundle = dict(shards=[dict(path="upload/train/train-01.zip", sha256=pack)],
                  splits=dict(train=dict(references_sha256=ns.digest(private.read_bytes()))))
    manifest = json.dumps(bundle).encode()
    (base/"natural_v1.json").write_bytes(manifest)
    meta = dict(probe.static_meta(pack), gpu="mock", pytorch="mock", transformers="mock")
    for q in prompts:
        lanes = {}
        for label, k in probe.widths(32, 4, 7).items():
            directory = 0 if label == "F" else .125
            lanes[label] = lane("42" if label != "R20" else "secret-prediction", history=[7],
                                first_reply="Yes", k=k, pcie_bytes=0 if label == "F" else k*212992,
                                gpu_directory_mb=directory, live_visual_kv_mb=(64+26*(4+4*k))/512+directory)
        i = q["index"]
        raw = dict(**meta, **q, order=probe.order(pack, i), visual=32, anchors=4, pages=7, results=lanes)
        blob = json.dumps(raw).encode()
        (dest/f"{i:03d}.json").write_bytes(blob)
        np.savez_compressed(dest/f"{i:03d}.npz", raw_sha=ns.digest(blob), early=np.ones(3584),
                            scores=np.ones((4, 7)), text=np.ones(3584))
    return ns.digest(manifest)


class ScoreTest(unittest.TestCase):
    def test_load_complete_shard_and_reject_changed_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            signature = mock_shard(root)
            with patch.object(ns, "OUT", root), patch.object(ns, "MANIFEST_SHA", signature):
                rows, stamps = ns.load([1], root)
                self.assertEqual(len(rows), 100)
                self.assertNotIn("secret", json.dumps([rows, stamps]))
                summary = ns.summarize(rows)
                self.assertEqual(summary["images"], 60)
                self.assertEqual(summary["same_image"]["R20_to_R50"]["pairs"], 40)
                self.assertEqual(summary["fixed"]["R20"]["correct"], 0)
                self.assertEqual(summary["fixed"]["R50"]["correct"], 100)
                for ids in ([1, 1], [0], [7], [], [2, 1]):
                    with self.assertRaises(ValueError):
                        ns.load(ids, root)
                path = root/"run/train-01/099.json"
                path.write_bytes(path.read_bytes()+b"\n")
                with self.assertRaisesRegex(ValueError, "feature archive"):
                    ns.load([1], root)

    def test_consensus_and_whole_answer(self):
        for name in ("VQAv2", "TextVQA"):
            ref = dict(question(name, "Red car"), answers=["Red car"]*8+["blue"]*2)
            self.assertEqual(ns.grade(" RED   car. ", False, ref), (True, 1.))
            self.assertEqual(ns.grade("blue", False, ref), (False, .6))
            self.assertEqual(ns.grade("the red car", False, ref), (False, 1.))
            self.assertEqual(ns.grade("red car", True, ref), (False, 0.))
            self.assertEqual(ns.grade("", False, ref), (False, 0.))
            self.assertEqual(ns.grade("Final answer: red car", False, ref), (False, 0.))

    def test_chart(self):
        ref = question("ChartQA", "1000", answer_form="numeric_or_year")
        self.assertEqual(ns.grade("1,000.00", False, ref), (True, 1.))
        self.assertEqual(ns.grade("950", False, ref), (False, 1.))
        self.assertEqual(ns.grade("1,050", False, ref), (False, 1.))
        self.assertEqual(ns.grade("1051", False, ref), (False, 0.))
        self.assertEqual(ns.grade("1050%", False, ref), (False, 0.))
        self.assertEqual(ns.grade("0.5", False, question("ChartQA", "50%")), (False, 1.))
        self.assertEqual(ns.grade("0.01", False, question("ChartQA", "0")), (False, 0.))
        self.assertEqual(ns.grade("0", False, question("ChartQA", "0")), (True, 1.))

    def test_table_diagnostic_does_not_change_primary(self):
        for ds, text, cut, expected in (("TabMWP", "  \n42.\nActually 7", False, 1),
                                         ("TabMWP", "42\nreason", True, 0),
                                         ("TabMWP", "7\n42", False, 0),
                                         ("TabMWP", "", False, 0),
                                         ("DocVQA", "42\nreason", False, 0)):
            out = ns.lane_result(lane(text, truncated=cut), question(ds), lane())
            self.assertEqual((out["correct"], out["table_first_line"]), (0, expected))

    def test_table_units(self):
        self.assertEqual(ns.grade("42.00", False, question("TabMWP")), (True, 1.))
        self.assertEqual(ns.grade("$42.00", False, question("TabMWP")), (False, 0.))
        self.assertEqual(ns.grade("$42.00", False, question("TabMWP", unit="$")), (True, 1.))
        self.assertEqual(ns.grade("42 girls", False, question("TabMWP", unit="girls")), (False, 0.))
        self.assertEqual(ns.grade("42%", False, question("TabMWP")), (False, 0.))
        self.assertEqual(ns.grade("42.1", False, question("TabMWP")), (False, 0.))

    def test_doc_aliases(self):
        ref = dict(question("DocVQA", "Friday"), answers=["Friday", "ABCDE"])
        self.assertEqual(ns.grade("abcde.", False, ref), (True, 1.))
        self.assertEqual(ns.grade("abcd", False, ref), (False, .8))
        self.assertEqual(ns.grade("ABCde.", True, ref), (False, 0.))
        self.assertEqual(ns.similarity("12", "13"), 0.)
        self.assertEqual(ns.similarity("23", "123"), 1-1/3)

    def test_private_fields_and_metrics(self):
        public = ns.lane_result(lane("private"), question("TabMWP"), lane())
        self.assertNotIn("private", json.dumps(public))
        self.assertNotIn("tokens", public)
        for bad in (dict(ttft_ms=float("nan")), dict(decode_ms=-1.), dict(generated_tokens=0),
                    dict(truncated=1), dict(pcie_bytes=5.3), dict(error="server error")):
            with self.assertRaises(ValueError):
                ns.lane_result(lane(**bad), question("TabMWP"), lane())

    def test_kv_and_transfer_consistency(self):
        raw = dict(visual=32, anchors=4, pages=7, results={})
        for label, k in zip(ns.LABELS, (1, 2, 3, 5, 6, 7, 7), strict=True):
            dir_mib = 0 if label == "F" else .125
            raw["results"][label] = lane(
                k=k, pcie_bytes=0 if label == "F" else k*212992,
                live_visual_kv_mb=(64+26*(4+4*k))/512+dir_mib, gpu_directory_mb=dir_mib)
        ns.verify_cost(raw)
        for label, field in (("F", "pcie_bytes"), ("all_pages", "live_visual_kv_mb"),
                             ("R083", "gpu_directory_mb")):
            invalid = deepcopy(raw)
            invalid["results"][label][field] += 1
            with self.assertRaises(ValueError):
                ns.verify_cost(invalid)

    def test_image_pairs_and_costs(self):
        a = record(0, "DocVQA", [0, 0, 0, 1, 1, 1, 0])
        b = record(0, "DocVQA", [1, 1, 1, 0, 1, 1, 1])
        t = record(1, "TabMWP", [0]*7)
        out = ns.summarize([a, b, t])
        point = out["same_image"]["R20_to_R50"]
        self.assertEqual(point, dict(pairs=1, informative=1, random=1., oracle=2, headroom=1.,
                                     headroom_pp=50., total_k=7, peak_k=5))
        self.assertEqual(out["nonmonotone"], 1)
        self.assertEqual(out["never_correct"], 1)
        self.assertEqual(out["changes"]["R20_to_R50"],
                         dict(gained=1, lost=1, delta_pp=0., ci_pp=[0., 0.]))
        self.assertIsNone(ns.summarize([t])["same_image"]["R20_to_R50"])
        self.assertEqual(out["fixed"]["R20"]["pcie_mib"], 1.)
        self.assertEqual(out["fixed"]["R20"]["tpot_ms"], 4.)
        self.assertEqual(out["fixed"]["R20"]["kv_mib"], 2.)
        b["results"]["R20"]["generated_tokens"] = 3
        self.assertEqual(ns.fixed([a, b], "R20")["tpot_ms"], 8/3)
        b["results"]["R20"]["generated_tokens"] = 1
        self.assertIsNone(ns.fixed([b], "R20")["tpot_ms"])
        self.assertNotIn("Invalid response", json.dumps(out))

    def test_changed_groups(self):
        r = record(0, "ChartQA", [1]*7)
        with self.assertRaises(ValueError):
            ns.summarize([r])
        with self.assertRaises(ValueError):
            ns.summarize([r, dict(r, dataset="DocVQA")])
        other = deepcopy(r)
        other["results"]["R20"]["k"] = 3
        with self.assertRaises(ValueError):
            ns.summarize([r, other])


if __name__ == "__main__":
    unittest.main()
