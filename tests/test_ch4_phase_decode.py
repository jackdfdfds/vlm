"""Exercise the paired mask decoder without a checkpoint or CUDA runtime."""
import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class PhaseDecoderTest(unittest.TestCase):
    def setUp(self):
        # Isolate the real mask/extension logic from the CUDA checkpoint adapter.
        path = Path(__file__).resolve().parents[1] / "experiments/ch4/paired_decode.py"
        spec = importlib.util.spec_from_file_location("phase_decode_test_subject", path)
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"experiments.ch4.probe": Mock()}):
            spec.loader.exec_module(self.module)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.labels = ["F", "Focus3", "P20", "Even", "EMA8", "Focus4"]
        self.raw = torch.rand((81, 4, 4), generator=torch.Generator().manual_seed(3))

    def decode(self, limit, prior=None):
        masks = []
        adapter = Mock(device="cpu", dtype=torch.float32)
        adapter.meta.eos_token_ids = [0]
        adapter.vl_model.get_input_embeddings.return_value = lambda ids: ids.float().unsqueeze(-1)
        adapter.rotary_emb.return_value = (None, None)
        layer = SimpleNamespace(input_layernorm=lambda x: x, self_attn=SimpleNamespace(scaling=1))
        adapter.lm.layers = [layer] * 4
        adapter.project_qkv.side_effect = lambda i, x, *args: (x[:, None],) * 5
        adapter.finish_decoder_layer.side_effect = lambda i, x, attn: x
        # Only the first lane ends early. Extensions compact it away.
        logits = torch.zeros(1, 20)
        logits[:, 1] = 100

        def predict(x):
            out = logits.expand(len(x), 1, 20).clone()
            if len(masks) == 4 * 12:
                out[0, 0, 0] = 200
            return out

        def attention(q, keys, values, attn_mask, **kwargs):
            masks.append(attn_mask[:, 0, 0, :16].reshape(len(q), 4, 4).clone())
            return q

        def score(q, *args, **kwargs):
            step, group = divmod(len(masks), 4)
            return self.raw[step + 1, group].expand(len(q), -1)

        adapter.compute_logits.side_effect = predict
        runner = SimpleNamespace(adapter=adapter, tokenizer=Mock())
        runner.tokenizer.decode.return_value = ""
        shelf = SimpleNamespace(num_kv_heads=1, num_q_heads=1, head_dim=1,
                                shallow_layers=0, entry_to_group_idx={i: i for i in range(4)},
                                directories=[Mock() for _ in range(4)], config=Mock())
        keys = [torch.zeros((1, 1, 17, 1)) for _ in range(4)]
        active = {g: torch.zeros((1, 1, 1), dtype=torch.long) for g in range(4)}
        decoder = self.module.Decoder(self.labels, graph=False, prior=prior)
        decoder.start, decoder.end = 0, 16
        with patch.object(self.module, "score_pages_with_bounds", score), patch.object(
                self.module.nnf, "scaled_dot_product_attention", attention):
            result = decoder.generate(runner, shelf, keys, keys.copy(), 17, torch.arange(16),
                                      active, logits, 42, limit, {"k": 1, "limit": limit})
        return masks, result

    def test_masks_and_changes_across_two_cycles(self):
        masks, record = self.decode(81)
        slots = {"Focus3": ("13", "34", "23", "34"), "Focus4": ("14", "34", "24", "34"),
                 "Even": ("13", "24", "13", "24"), "P20": ("", "1234", "", "1234"),
                 "EMA8": ("", "1234", "", "1234")}
        ema = torch.zeros((4, 4))
        pages = {m: [0] * 4 for m in slots}
        counts = dict.fromkeys(self.labels, 0)
        for t in range(1, 81):
            if t % 5 == 0:
                ema = .8 * ema + .2 * self.raw[t] / self.raw[t].sum(-1, keepdim=True)
            for group in range(4):
                mask = masks[(t-1)*4 + group]
                self.assertTrue(mask[0].all())
                for lane, name in enumerate(self.labels[1:], 1):
                    if t % 10 == 0 and str(group+1) in slots[name][(t//10-1) % 4]:
                        score = self.raw[t] if name == "P20" else ema
                        new = score[group].argmax().item()
                        counts[name] += new != pages[name][group]
                        pages[name][group] = new
                    self.assertEqual(mask[lane].sum().item(), 4)
                    self.assertTrue(mask[lane, pages[name][group]].all())
        self.assertEqual({k: v["added"] for k, v in record["results"].items()}, counts)

    def test_compaction_retains_lane_state(self):
        _, prior = self.decode(19)
        full_masks, reference = self.decode(45)
        masks, resumed = self.decode(45, prior)
        self.assertTrue(prior["results"]["F"]["eos"])
        self.assertEqual(reference, resumed)
        for i, mask in enumerate(masks):
            self.assertTrue(torch.equal(mask, full_masks[i][1:] if i >= 18*4 else full_masks[i]))
