"""CPU checks on fabricated paired records. No reference data, weights or GPU are used."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.ch4 import pair_low as low


def lane(k, resident=False):
    return dict(history=[12], first_reply="Yes", tokens=[24], prediction="synthetic",
                generated_tokens=2, truncated=False, k=k, pcie_bytes=0 if resident else k*low.BYTES,
                ttft_ms=1., decode_ms=2., e2e_ms=4., routing_ms=.5, live_visual_kv_mb=4.,
                gpu_directory_mb=.1)


class SupplementTest(unittest.TestCase):
    def setUp(self):
        p = low.probe
        self.q = dict(index=0, image_sha256="1"*64, question="Which value?")
        self.runtime = dict(gpu="test", pytorch="one", transformers="two")
        self.base = dict(**self.q, **self.runtime, model=p.MODEL, revision=p.REVISION, config=p.CONFIG_SHA,
                         pack_sha256=low.PACK, prompt=p.PROMPT, suffix=p.SUFFIX, limit=p.LIMIT,
                         script=low.script_sha(p.__file__), order=p.order(0), visual=100, anchors=8,
                         pages=23, results={name: lane(k, name == "F") for name, k in
                                            p.widths(100, 8, 23).items()})
        self.blob = json.dumps(self.base).encode()
        self.row = dict(**low._header(self.base, self.blob), results=dict(R083=lane(2), R30=lane(8)))

    def test_order_widths_and_boundary(self):
        self.assertEqual(low.widths(100, 8, 23), {"R083": 2, "R30": 8})
        self.assertEqual(low.widths(104, 4, 25), {"R083": 3, "R30": 9})
        self.assertEqual(sum(low.order(i)[0] == "R083" for i in range(80)), 40)
        for i in range(0, 80, 2):
            self.assertEqual(low.order(i), low.order(i+1)[::-1])
        for count in (0, 1, 63, 64):
            self.row["results"]["R30"].update(tokens=[7]*count, truncated=count == 64,
                                               generated_tokens=min(64, count+1))
            low.check(self.row, self.blob)

    def test_reject_changed_records(self):
        for key, value in (("script", "changed"), ("base_script", "changed"), ("gpu", "other"),
                           ("order", low.order(0)[::-1]), ("index", 1), ("anchors", 9),
                           ("question", "other"), ("base_sha", "1"*64)):
            with self.subTest(key=key), patch.dict(self.row, {key: value}), self.assertRaises(ValueError):
                low.check(self.row, self.blob)
        for key, value in (("tokens", list(range(65))), ("history", [99]), ("first_reply", "No"),
                           ("generated_tokens", 1), ("truncated", True), ("pcie_bytes", 0),
                           ("k", 3), ("routing_ms", float("nan")), ("ttft_ms", -1)):
            with self.subTest(key=key), patch.dict(self.row["results"]["R083"], {key: value}):
                with self.assertRaises(ValueError):
                    low.check(self.row, self.blob)
        with self.assertRaises(ValueError):
            low.check(self.row, self.blob+b"\n")
        with self.assertRaises(ValueError):
            low._base(self.blob, self.q, dict(self.runtime, pytorch="other"))
        with self.assertRaises(ValueError):
            low._base(self.blob, dict(self.q, question="other"), self.runtime)

    def test_only_new_lanes_and_verified_resume(self):
        calls = []

        def session(runner, cfg, image, question, label, shelf, full):
            self.assertEqual(question, self.q["question"])
            calls.append(label)
            return (100, 8, 23), deepcopy(self.row["results"][label])

        with TemporaryDirectory() as folder, patch.object(low.probe, "session", side_effect=session):
            path = Path(folder)/"000.json"
            args = path, self.blob, self.base, None, None, None, None, None
            self.assertTrue(low.supplement(*args, warm=True))
            self.assertEqual(calls, list(low.LABELS)+low.order(0))
            self.assertEqual(json.loads(path.read_bytes()), self.row)
            calls.clear()
            self.assertFalse(low.supplement(*args))
            self.assertEqual(calls, [])
            self.row["results"]["R30"]["generated_tokens"] = 5
            path.write_text(json.dumps(self.row), encoding="utf8")
            with self.assertRaises(ValueError):
                low.supplement(*args)
            self.assertEqual(calls, [])

    def test_incomplete_or_misaligned_pair_not_published(self):
        for bad in (RuntimeError("interruption"), ((104, 4, 25), lane(3))):
            sessions = [((100, 8, 23), lane(8)), bad]
            with TemporaryDirectory() as folder, patch.object(low.probe, "session", side_effect=sessions):
                path = Path(folder)/"000.json"
                with self.assertRaises((ValueError, RuntimeError)):
                    low.supplement(path, self.blob, self.base, None, None, None, None, None)
                self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
