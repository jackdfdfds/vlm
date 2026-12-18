"""Synthetic checks for the blinded token-limit replay. No torch or image data needed."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from experiments.ch4 import directory_limits as dl


class Tokenizer:
    @staticmethod
    def decode(ids, skip_special_tokens=True):
        assert skip_special_tokens
        return " ".join(map(str, ids))+" "


def fake(ids, k=3):
    return dict(tokens=ids, prefixes=dl.prefixes(Tokenizer(), ids),
                history=[23], generated_tokens=min(len(ids)+1, 256), k=k,
                pcie_bytes=dl.probe.p.BYTES*k if k is not None else 0, live_visual_kv_mb=4.)


def sample():
    old = dict(image_sha256="image", results={})
    for label in dl.LABELS:
        cut = label == "R20"
        ids = list(range(64)) if cut else [7]
        old["results"][label] = dict(prediction=Tokenizer.decode(ids).strip(), tokens=ids,
                                    history=[23], generated_tokens=min(len(ids)+1, 64),
                                    truncated=cut, k=3, live_visual_kv_mb=4.,
                                    pcie_bytes=0 if label == "F" else dl.probe.p.BYTES*3)
    job = dl.schedule(dict(index=8), old)
    head = dl.header("train-01", dict(pack_sha256="sha"), job, "file")
    raw = dict(header=head, lanes={})
    for name in head["order"]:
        mode, label = name.split(".")
        raw["lanes"][name] = fake(list(range(128)) if mode == "legacy" else [22],
                                  None if label == "F" else 3)
    return raw, old, head


class LimitTest(unittest.TestCase):
    def test_blind_schedule(self):
        _, old, _ = sample()
        q = dict(index=8, reference="do not send", question="private")
        j = dl.schedule(q, old)
        self.assertEqual(j, dict(index=8, legacy=["R20"]))
        jobs = {key: dict(pack_sha256="hash", jobs=[dict(index=i, legacy=[]) for i in range(20)])
                for key in dl.ALL}
        blob = dl.encode(jobs)
        self.assertEqual(dl.read_jobs(blob, dl.digest(blob)), jobs)
        for extra in (dict(reference="leak"), dict(prediction="leak"), dict(index=True),
                      dict(legacy=["R20", "R20"]), dict(legacy=["unknown"])):
            bad = deepcopy(jobs)
            bad["dev-01"]["jobs"][0].update(extra)
            blob = dl.encode(bad)
            with self.assertRaises(ValueError):
                dl.read_jobs(blob, dl.digest(blob))
        with self.assertRaises(ValueError):
            dl.read_jobs(blob, "bad")
        with self.assertRaises(ValueError):
            dl.load("holdout")
        with self.assertRaises(ValueError):
            dl.source("holdout-01", Path("."))

    def test_prefix_eos_and_cutoff(self):
        raw, old, meta = sample()
        self.assertTrue(raw["lanes"]["legacy.R20"]["prefixes"]["64"].endswith(" "))
        row = dl.reconstruct(raw, old, meta)
        self.assertEqual(row["uid"], "train-01-008")
        out = row["results"]
        self.assertEqual(set(out), set(dl.PROTOCOLS))
        for limit in dl.LIMITS:
            self.assertEqual(set(out["number"][limit]), set(dl.LABELS))
            self.assertEqual(out["legacy"][limit]["F"]["tokens"], [7])
            self.assertEqual(out["number"][limit]["F"]["tokens"], [22])
            self.assertFalse(out["number"][limit]["F"]["truncated"])
            self.assertEqual(out["number"][limit]["F"]["pcie_bytes"], 0)
            lane = out["legacy"][limit]["R20"]
            self.assertEqual(lane["generated_tokens"], min(limit, 129))
            self.assertEqual(lane["truncated"], limit <= 128)
            self.assertEqual(lane["prediction"], Tokenizer.decode(list(range(min(128, limit)))).strip())
        for size in (0, 63, 64, 65, 127, 128, 129, 255, 256):
            raw["lanes"]["number.R20"] = fake(list(range(size)))
            out = dl.reconstruct(raw, old, meta)["results"]["number"]
            for cap in dl.LIMITS:
                self.assertEqual(out[cap]["R20"]["truncated"], size >= cap)
                self.assertEqual(out[cap]["R20"]["generated_tokens"], min(size+1, cap))

    def test_reject_drift(self):
        raw, old, meta = sample()
        for key, val in (("tokens", [99]*128), ("history", [999]), ("k", 5),
                         ("generated_tokens", 128), ("live_visual_kv_mb", 2.), ("pcie_bytes", 1)):
            changed = deepcopy(raw)
            changed["lanes"]["legacy.R20"][key] = val
            with self.assertRaises(ValueError):
                dl.reconstruct(changed, old, meta)
        raw["lanes"]["legacy.R20"]["prefixes"]["64"] = "wrong prediction"
        with self.assertRaisesRegex(ValueError, "prefix mismatch"):
            dl.reconstruct(raw, old, meta)
        with self.assertRaises(ValueError):
            dl.check(raw, meta, tokenizer=Tokenizer())
        with self.assertRaises(ValueError):
            dl.check(raw, dict(meta, script="bad"))
        raw["lanes"].popitem()
        with self.assertRaises(ValueError):
            dl.check(raw, meta)

    def test_resume_each_lane(self):
        raw, _, meta = sample()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"008.json"
            calls = []

            def infer(mode, label):
                key = f"{mode}.{label}"
                if len(calls) == 3 and not path.with_suffix(".resume").exists():
                    raise RuntimeError("stop")
                calls.append(key)
                return raw["lanes"][key]

            with self.assertRaises(RuntimeError):
                dl.resume(path, meta, Tokenizer(), infer)
            self.assertEqual(len(json.loads(path.read_bytes())["lanes"]), 3)
            path.with_suffix(".resume").touch()
            self.assertEqual(dl.resume(path, meta, Tokenizer(), infer), 8)
            self.assertEqual(dl.resume(path, meta, Tokenizer(), infer), 8)
            self.assertEqual(calls, meta["order"])
            self.assertEqual(json.loads(path.read_bytes()), raw)
            with self.assertRaises(ValueError):
                dl.resume(path, dict(meta, jobs_sha256="different"), Tokenizer(), infer)

    def test_generator_prompt_and_seven_rates(self):
        def turn(question, **kw):
            return Obj(question=question, **kw)

        def run(policy, turns, max_new_tokens):
            self.assertEqual(turns[0].question, dl.probe.p.PROMPT)
            self.assertEqual(turns[1].metadata, {"raw_question": "test"})
            self.assertEqual(turns[1].question, "test"+dl.SUFFIX[mode])
            self.assertEqual(max_new_tokens, 256)
            self.assertEqual(policy.rate, dl.probe.RATES.get(label))
            k = dl.probe.widths(32, 4, 7)[label]
            policy.last_pcie_bytes = 0 if label == "F" else k*dl.probe.p.BYTES
            policy.get_memory_stats = lambda: dict(live_visual_kv_mb=4)
            policy.memory = Obj(total_visual_tokens=32, total_anchor_tokens=4,
                                directories=[Obj(num_pages=7)],
                                diagnostics=Obj(last_selected_page_tensors=[Obj(shape=[k])]*4))
            return Obj(turns=[Obj(generated_token_ids=[23]),
                              Obj(generated_token_ids=[8], prediction="8", profile=Obj(
                                  active_visual_pages=k, generated_tokens=2))])

        runner = Obj(run_session=run, tokenizer=Tokenizer())
        with patch.dict("sys.modules", {"vlm_shelf.engine.session_runner": Obj(TurnInput=turn)}):
            for mode in dl.PROTOCOLS:
                for label in dl.LABELS:
                    record = dl.generate(runner, {}, Obj, Obj, object(), "test", mode, label)
                    self.assertEqual(record["tokens"], [8])

    def test_collect_and_load(self):
        raw, old, meta = sample()
        items = {"008.json": (old, meta)}
        with TemporaryDirectory() as tmp, patch.object(dl, "verified_block", return_value=("sha", items)), \
                patch.object(dl, "KEYS", {"train": ["train-01"]}):
            base = Path(tmp)
            path = base/"test.zip"
            with ZipFile(path, "w") as z:
                z.writestr("008.json", json.dumps(raw))
            sha = dl.digest(path.read_bytes())
            with self.assertRaises(ValueError):
                dl.collect("train-01", path, "bad", base)
            dl.collect("train-01", path, sha, base)
            dl.collect("train-01", path, sha, base)
            rows, evidence = dl.load("train", base)
            self.assertEqual(rows, [dl.reconstruct(raw, old, meta)])
            self.assertEqual(len(evidence["outputs"]), 64)
            old["results"]["F"]["prediction"] = "different"
            self.assertNotEqual(dl.load("train", base)[1]["outputs"], evidence["outputs"])
            folder = base/"limits/run/train-01"
            (folder/"999.json").touch()
            with self.assertRaises(ValueError):
                dl.load("train", base)
            with ZipFile(path, "a") as z:
                z.writestr("../bad", "0")
            with self.assertRaises(ValueError):
                dl.collect("train-01", path, dl.digest(path.read_bytes()), base)


if __name__ == "__main__":
    unittest.main()
