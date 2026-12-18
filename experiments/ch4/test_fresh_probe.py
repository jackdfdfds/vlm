"""Synthetic tests for blind fresh-v1 early capture and resumable exports."""
from contextlib import nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.ch4 import fresh_probe as fr

QUESTION = dict(index=0, image_sha256="a"*64, question="Example?")
SHA = "f"*64
RUNTIME = dict(gpu="synthetic", pytorch="sim", transformers="sim")


def simulate(suffix, label):
    geom = [256, 20, 59]
    k = fr.fp.probe.widths(*geom)[label]
    full = label == "F"
    directory = 0 if full else geom[2]*6208
    kv = (2*geom[0]+26*(geom[1]+4*k))*2048+directory
    lane = dict(history=[8], prediction="2", first_reply="Yes", tokens=[7], generated_tokens=2,
                truncated=False, k=0 if full else k, pcie_bytes=0 if full else k*fr.fp.p.BYTES,
                gpu_directory_mb=directory/2**20, live_visual_kv_mb=kv/2**20,
                ttft_ms=10., decode_ms=1., routing_ms=0., e2e_ms=11.)
    return (None, lane, None) if full else (geom, lane, np.ones((4, geom[2]), np.float32))


def infer(suffix, label):
    x = None if label == "F" else np.arange(3584, dtype=np.float32)
    return (*simulate(suffix, label), x)


class TestFreshProbe(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)/"fresh-01"
        self.folder.mkdir()
        self.path = self.folder/"000.json"

    def run_one(self, call=infer, numeric=True):
        return fr.resume(self.path, QUESTION, SHA, numeric, RUNTIME, call)

    def test_export_contract_and_resume(self):
        call = Mock(side_effect=infer)
        self.assertEqual(self.run_one(call), 7)
        self.assertEqual(self.run_one(call), 0)
        self.assertEqual([x.args for x in call.call_args_list],
                         [(fr.fp.limits.NUMBER_SUFFIX, label) for label in fr.fp.probe.order(SHA, 0)])
        buf = io.StringIO()
        with redirect_stdout(buf):
            fr.export(self.folder, 0, 1)
        path = self.folder.parent/"fresh-01_0_1.zip"
        text = f"Export {path.as_posix()} {fr.digest(path.read_bytes())} {path.stat().st_size}"
        self.assertEqual(buf.getvalue().strip(), text)
        with ZipFile(path) as z:
            self.assertEqual(z.namelist(), ["000.json", "000.npz", "000.early.npy"])
            blob = z.read("000.json")
            raw = json.loads(blob)
            fr.fp.check(raw, QUESTION, SHA, True)
            fr.fp.read_features(io.BytesIO(z.read("000.npz")), blob, raw)
            v = fr.read_early(io.BytesIO(z.read("000.early.npy")), raw)
        np.testing.assert_array_equal(v, np.arange(3584))
        self.assertEqual(v.dtype, np.float32)
        self.assertNotIn("early_sha256", raw["results"]["F"])
        with self.assertRaises(ValueError):
            self.run_one(call, False)
        with self.assertRaises(ValueError):
            fr.resume(self.path, QUESTION, SHA, True, {**RUNTIME, "gpu": "other"}, call)
        self.assertEqual(call.call_count, 7)

    def test_lane_journal_and_shallow_tampering(self):
        seq = fr.fp.probe.order(SHA, 0)
        seen = []

        def partial(suffix, label):
            self.assertEqual(suffix, fr.fp.p.SUFFIX)
            if len(seen) == 4:
                raise TimeoutError
            seen.append(label)
            return infer(suffix, label)

        with self.assertRaises(TimeoutError):
            self.run_one(partial, False)
        self.assertEqual(seen, seq[:4])
        self.assertFalse(self.path.exists())
        path = self.path.with_suffix(".early.npy")
        original = path.read_bytes()
        np.save(path, np.ones(3584, np.float32))
        call = Mock(side_effect=infer)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.run_one(call, False)
        call.assert_not_called()
        path.write_bytes(original)
        self.assertEqual(self.run_one(call, False), 3)
        self.assertEqual([x.args[1] for x in call.call_args_list], seq[4:])
        np.save(path, np.ones(3584, np.float32))
        with self.assertRaisesRegex(ValueError, "shallow inputs"):
            self.run_one(call, False)

    def test_changed_history_or_shallow_features_are_rejected(self):
        def drift(suffix, label):
            geom, lane, scores, x = infer(suffix, label)
            if label == "R20":
                x[0] = 9
            return geom, lane, scores, x

        with self.assertRaisesRegex(ValueError, "Shallow inputs changed"):
            self.run_one(drift)
        self.assertFalse(self.path.exists())
        self.run_one()
        raw = json.loads(self.path.read_bytes())
        for label in fr.fp.LABELS:
            modified = json.loads(self.path.read_bytes())
            modified["results"][label]["early_sha256"] = "bad"
            with self.assertRaises(ValueError):
                fr.read_early(self.path.with_suffix(".early.npy"), modified)
        raw["results"]["R50"]["history"] = [1]
        with self.assertRaises(ValueError):
            fr.fp.check(raw, QUESTION, SHA, True)

    def test_vector_contract(self):
        x = np.ones(3584, np.float32)
        for invalid in (x[:-1], x.astype(float), x*0, x*np.inf, x*np.nan, x[None]):
            with self.assertRaises(ValueError):
                fr.early_sha(invalid)

    def test_full_shard_without_torch_or_reference_labels(self):
        root = self.folder.parent
        pack = root/"fresh-01.zip"
        rows = []
        with ZipFile(pack, "w") as z:
            for i in range(60):
                buf = io.BytesIO()
                Image.new("RGB", (3, 3), (i, 0, 0)).save(buf, format="PNG")
                sha = fr.digest(buf.getvalue())
                z.writestr(sha, buf.getvalue())
                for _ in range(1 if i < 20 else 2):
                    rows.append(dict(index=len(rows), image_sha256=sha, question=f"Q{len(rows)}"))
            z.writestr("inputs.json", json.dumps(rows))
        args = SimpleNamespace(model=Path(fr.fp.p.MODEL), pack=[pack], sha=[fr.digest(pack.read_bytes())],
                               out=root/"fresh_v1"/"run", start=0, stop=100, wait_seconds=0)
        gpu = SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda: "synthetic"),
                              inference_mode=nullcontext, __version__="sim")
        fake = {"torch": gpu, "transformers": SimpleNamespace(__version__="sim"),
                "experiments.ch3.common": SimpleNamespace(load_qwen_vl_backbone=Mock(return_value=(Mock(), None))),
                "vlm_shelf.config": SimpleNamespace(load_frozen_ch3_config=Mock(return_value=({}, None)))}
        buf = io.StringIO()
        with patch.dict(sys.modules, fake), patch.object(fr.fp.p, "components", return_value=(Mock(), None, None)), \
                patch.object(fr, "generate", side_effect=lambda *a: infer(*a[-2:])) as gen, redirect_stdout(buf):
            fr.run(args)
        self.assertEqual(gen.call_count, 700)
        logs = [line.split() for line in buf.getvalue().splitlines() if line.startswith("Export ")]
        self.assertEqual(len(logs), 11)
        for i, (_, path, stamp, size) in enumerate(logs):
            name = "fresh-01.zip" if i == 10 else f"fresh-01_{i*10}_{i*10+10}.zip"
            archive = args.out/name
            self.assertEqual(path, archive.as_posix())
            self.assertEqual(stamp, fr.digest(archive.read_bytes()))
            self.assertEqual(int(size), archive.stat().st_size)
            with ZipFile(archive) as z:
                self.assertEqual(len(z.namelist()), 300 if i == 10 else 30)
                if i == 10:
                    for q in rows:
                        stem = f"{q['index']:03d}"
                        raw = json.loads(z.read(stem+".json"))
                        fr.fp.check(raw, q, args.sha[0], q["index"] < 20)
                        fr.read_early(io.BytesIO(z.read(stem+".early.npy")), raw)

    def test_observer_excludes_first_turn_decode_and_suffix(self):
        layer = Mock()
        runner = SimpleNamespace(
            adapter=SimpleNamespace(lm=SimpleNamespace(layers=[None, None, layer])),
            _user_start_ids=np.zeros((1, 2)), _assistant_start_ids=np.zeros((1, 1)),
            _encode_text=lambda s: np.zeros((1, len(s))))
        register = layer.input_layernorm.register_forward_hook
        suffix = "suffix"
        question = "123"
        size = 2+len(question+suffix)+1
        prefill = Mock()
        prefill.shape = (1, size, 3584)
        saved = np.arange(3584, dtype=np.float32)
        prefill.__getitem__ = Mock()
        reduction = prefill.__getitem__.return_value.float.return_value.mean
        reduction.return_value.cpu.return_value.numpy.return_value = saved

        def fake(runner, cfg, factory, full, image, q, s, label):
            callback, = register.call_args.args
            policy = factory(config=cfg)
            policy.current_turn_idx = 0
            callback(None, (), prefill)
            policy.current_turn_idx = 1
            callback(None, (), prefill)
            callback(None, (), np.zeros((1, 1, 3584)))
            return simulate(s, label)

        args = (runner, {}, SimpleNamespace, None, None, question, suffix)
        with patch.object(fr.fp, "generate", side_effect=fake):
            _, _, _, vec = fr.generate(*args, "R20")
        np.testing.assert_array_equal(vec, saved)
        prefill.__getitem__.assert_called_once_with((0, slice(2, 5)))
        reduction.assert_called_once_with(0)
        register.return_value.remove.assert_called_once()
        with patch.object(fr.fp, "generate", return_value=simulate(suffix, "F")):
            self.assertIsNone(fr.generate(*args, "F")[-1])
        register.assert_called_once()
        with patch.object(fr.fp, "generate", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                fr.generate(*args, "R50")
        self.assertEqual(register.return_value.remove.call_count, 2)


if __name__ == "__main__":
    unittest.main()
