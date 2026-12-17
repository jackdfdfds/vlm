"""CPU-only tests for blind semantic pooling, resume and local alignment."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.ch4 import semantic_probe as sp

try:
    import torch
except ImportError:
    torch = None


def turn(question, suffix):
    return "user\n" + question.strip() + "\nRULE" + suffix


class Tokenizer:
    def __init__(self, overhang=1):
        self.overhang = overhang

    def apply_chat_template(self, *args, **kwargs):
        return "user\n__Q__::end"

    def __call__(self, prompt, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        i = prompt.index("?")
        # Simulate BPE merging the terminal question mark with a newline.
        spans = [(j, j+1) for j in range(i)] + [(i, i+1+self.overhang)]
        spans.extend((j, j+1) for j in range(i+1+self.overhang, len(prompt)))
        return dict(input_ids=list(range(len(spans))), offset_mapping=spans)


def make_history(tokenizer):
    prompt = turn("Hi?", "::end")
    ids = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)["input_ids"]
    return [777, 888] + ids, len(ids)+1


class QuestionTest(unittest.TestCase):
    def test_span_excludes_instructions_and_reply(self):
        for extra in (0, 1):
            tok = Tokenizer(extra)
            history, length = make_history(tok)
            self.assertEqual(sp.question_span(tok, "Hi?", history, length, turn), (6, 9, bool(extra)))
            with self.assertRaisesRegex(ValueError, "tokenization"):
                sp.question_span(tok, "Hi?", history[:-1], length, turn)
        tok = Tokenizer(2)  # punctuation token also contains the first letter of RULE
        with self.assertRaisesRegex(ValueError, "non-whitespace"):
            sp.question_span(tok, "Hi?", *make_history(tok), turn)

    @unittest.skipIf(torch is None, "requires CPU torch")
    def test_isolated_text_forward_and_unmodified_multimodal_forward(self):
        tokenizer = Tokenizer()
        history, length = make_history(tokenizer)
        ids = torch.arange(1, 4).reshape(1, 3)*10
        lm = Mock(return_value=SimpleNamespace(last_hidden_state=ids[..., None].bfloat16()))
        lm.norm.side_effect = lambda x: x*2
        adapter = SimpleNamespace(lm=lm, meta=SimpleNamespace(num_layers=2),
                                  finish_decoder_layer=lambda i, x, **kwargs: x)
        runner = SimpleNamespace(tokenizer=tokenizer, adapter=adapter, _encode_text=Mock(return_value=ids))

        def forward(wrapped, cfg, image, question, seed, limit, decoder, neutral_history, prefill_scores):
            self.assertIsNot(wrapped, runner)
            self.assertTrue(neutral_history)
            self.assertEqual((question, seed, limit), ("Hi?", 49, 8192))
            x = torch.arange(length).reshape(1, length, 1).bfloat16()
            for i in range(2):
                self.assertIs(wrapped.adapter.finish_decoder_layer(i, x), x)
            prefill_scores.update({g: torch.ones(8, 3)*.05 for g in range(4)})
            return decoder.generate({"history": history})

        module = SimpleNamespace(probe=forward, second_turn=turn)
        item = dict(index=7, question="Hi?", image_sha256="7"*64)
        # Exercise the real CPU PyTorch reductions, isolating the optional native
        # Torch/NumPy ABI bridge on systems with NumPy 2 and older CPU wheels.
        with patch.dict(sys.modules, {"experiments.ch4.probe": module}), patch.object(
                torch.Tensor, "numpy", lambda t: np.asarray(t.tolist(), dtype=np.float32)):
            x, y, record = sp.collect(runner, None, None, item)
        self.assertIs(runner.adapter, adapter)
        runner._encode_text.assert_called_once_with("Hi?")
        lm.assert_called_once_with(input_ids=ids, use_cache=False, return_dict=True)
        self.assertEqual((x.dtype, y.dtype), (np.float32, np.float32))
        self.assertEqual((x.item(), y.item()), (20, 14))
        self.assertEqual(record["history"], sp.fingerprint(history))
        self.assertEqual((record["text_tokens"], record["fused_tokens"]), (3, 3))


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/"semantic.npz"
        self.items = [dict(index=i, image_sha256=f"{i//2:064x}", question=f"private_{i}")
                      for i in range(64)]
        p = patch.object(sp, "read_pack", return_value=(self.items, "a"*64))
        p.start()
        self.addCleanup(p.stop)
        self.meta = dict(model=sp.MODEL, gpu="test", torch="1", transformers="2",
                         config="b"*64, pack="a"*64, pooling=sp.POOL, width=3)
        self.x = np.arange(1, 193, dtype="f").reshape(64, 3)
        self.y = self.x+10
        self.records = []
        signals = {}
        previous = []
        for i, item in enumerate(self.items):
            score = signals[f"q{i}"] = np.full((4, 8, 3), (i+1)/1000, dtype="f")
            prev = dict(index=i, image_sha256=item["image_sha256"], history=sp.fingerprint([i]))
            previous.append(prev)
            self.records.append(dict(**prev, scores=sp.array_digest(score), text_tokens=3, fused_tokens=3,
                                     boundary_whitespace=i%2 == 1, text_sha256=sp.array_digest(self.x[i]),
                                     fused_sha256=sp.array_digest(self.y[i])))
        np.savez(self.root/"signals.npz", meta=json.dumps(dict(self.meta, records=previous)), **signals)

    def save(self, n=64):
        sp._save(self.path, self.meta, self.records[:n], self.x[:n], self.y[:n])

    def test_checkpoint_and_complete(self):
        self.save(4)
        self.assertFalse(self.path.with_suffix(".tmp").exists())
        x, y, _, records = sp._restore(self.path, self.items, self.meta)
        self.assertEqual(len(records), 4)
        np.testing.assert_array_equal(x, self.x[:4])
        np.testing.assert_array_equal(y, self.y[:4])
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            sp.load_semantic(self.root)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            sp._restore(self.path, self.items, dict(self.meta, gpu="different"))
        self.save()
        x, y, info = sp.load_semantic(self.root)
        self.assertEqual((info["matched"], info["boundary_whitespace"]), (64, 32))
        np.testing.assert_array_equal(x, self.x)
        np.testing.assert_array_equal(y, self.y)
        self.assertNotIn("private_", json.dumps(info))
        self.assertNotIn("records", info["meta"])

    def test_reject_wrong_image_history_directory_or_embedding(self):
        for key in ("image_sha256", "history", "scores", "text_sha256", "fused_sha256"):
            with self.subTest(key=key), patch.dict(self.records[48], {key: "d"*64}):
                self.save()
                with self.assertRaises(ValueError):
                    sp.load_semantic(self.root)
        self.x[5, 2] = np.nan
        self.save()
        with self.assertRaisesRegex(ValueError, "matrix"):
            sp.load_semantic(self.root)


if __name__ == "__main__":
    unittest.main()
