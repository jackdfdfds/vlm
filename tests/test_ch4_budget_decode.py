"""CPU reference for the five-lane adaptive budget sweep."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None


def load_subject(name, dependency):
    path = Path(__file__).resolve().parents[1] / "experiments/ch4" / (name + ".py")
    spec = importlib.util.spec_from_file_location("budget_test_" + name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"experiments.ch4." + dependency: Mock()}):
        spec.loader.exec_module(module)
    return module


@unittest.skipIf(torch is None, "requires torch")
class BudgetDecoderTest(unittest.TestCase):
    def setUp(self):
        self.module = load_subject("paired_decode", "probe")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.labels = ("R083", "R20", "R30", "R50", "F")
        rng = torch.Generator().manual_seed(77)
        self.scores = torch.rand((81, 4, 5, 2, 9), generator=rng)
        self.start = {g: torch.rand((2, 9), generator=rng) for g in range(4)}
        self.indices = 2 + torch.randperm(40, generator=rng)[:36]

    def test_grouped_attention(self):
        gen = torch.Generator().manual_seed(141)
        q = torch.randn(3, 12, 1, 16, generator=gen, dtype=torch.float64)
        k, v = torch.randn(2, 3, 4, 97, 16, generator=gen, dtype=torch.float64)
        mask = torch.rand(3, 4, 97, generator=gen) > .55
        mask[..., -5:] = False
        # Independent explicit KV replication, non-default scale, distinct query and KV heads.
        scores = (q @ k.repeat_interleave(3, 1).transpose(-2, -1)) * .31
        weights = scores.masked_fill(~mask.repeat_interleave(3, 1).unsqueeze(2), -torch.inf)
        expected = weights.softmax(-1) @ v.repeat_interleave(3, 1)
        try:
            actual = self.module.grouped_attention(q, k, v, mask, .31)
        except TypeError as exc:
            if "scale" not in str(exc):
                raise
            # Torch 2.0 has SDPA but only the default scale.
            orig = torch.nn.functional.scaled_dot_product_attention
            def old_sdpa(query, key, value, attn_mask, scale):
                return orig(query * (4 * scale), key, value, attn_mask=attn_mask)
            with patch.object(self.module.nnf, "scaled_dot_product_attention", old_sdpa):
                actual = self.module.grouped_attention(q, k, v, mask, .31)
        torch.testing.assert_close(expected, actual)
        with self.assertRaises(ValueError):
            self.module.grouped_attention(q.expand(-1, -1, 2, -1), k, v, mask, .31)

    def test_capacities(self):
        self.assertEqual(self.module.BUDGET_LABELS, self.labels)
        self.assertEqual(self.module.budget_sizes(256, 59),
                         dict(R083=6, R20=13, R30=20, R50=32, F=59))
        self.assertEqual(self.module.budget_sizes(40, 2),
                         dict(R083=1, R20=2, R30=2, R50=2, F=2))
        for invalid in [(40, 0), (40, 11)]:
            with self.assertRaises(ValueError):
                self.module.budget_sizes(*invalid)

    def test_short_and_natural_prompts(self):
        second_turn = load_subject("probe", "exp_ch4_gates_g1_g2").second_turn
        prefix = "<|im_end|>\n<|im_start|>user\nQuestion?\n"
        suffix = "<|im_end|>\n<|im_start|>assistant\n"
        self.assertEqual(second_turn(" Question? ", suffix), prefix +
                         "End with 'Final Answer: <short answer>' without explanation after it."
                         + suffix)
        closed = "<think>\n\n</think>\n\n"
        for tail in ("", "<think>\n", closed):
            self.assertEqual(second_turn("Question?", suffix + tail, short_answer=True),
                             prefix + "Reply with only the short answer, without explanation."
                             + suffix + closed)

    def decode(self, limit, prior=None, early_eos=False, prefix_steps=None):
        masks = []
        adapter = Mock(device="cpu", dtype=torch.float32)
        adapter.meta.eos_token_ids = [0]
        adapter.vl_model.get_input_embeddings.return_value = lambda ids: ids.float().unsqueeze(-1)
        adapter.rotary_emb.return_value = (None, None)
        layer = SimpleNamespace(input_layernorm=lambda x: x, self_attn=SimpleNamespace(scaling=1))
        # One shallow layer, four groups of two layers, two query heads per KV head.
        adapter.lm.layers = [layer] * 9

        def project(i, x, *args):
            q = x[:, None].expand(-1, 4, -1, -1)
            return q, q, q, q[:, :2], q[:, :2]

        adapter.project_qkv.side_effect = project
        adapter.finish_decoder_layer.side_effect = lambda i, x, attn: x
        logits = torch.zeros(1, 20)
        logits[:, 1] = 100

        def predict(x):
            out = logits.expand(len(x), 1, 20).clone()
            if early_eos and len(masks) == 9 * 12:
                out[2, 0, 0] = 200
            return out

        def attention(q, keys, values, attn_mask, **kwargs):
            self.assertTrue(torch.equal(attn_mask[:, ::2], attn_mask[:, 1::2]))
            masks.append(attn_mask[:, ::2, 0].clone())
            return q

        def score(q, *args, **kwargs):
            t, layer_idx = divmod(len(masks), 9)
            lanes = [0, 1, 3, 4] if len(q) == 4 else list(range(5))
            return self.scores[t + 1, (layer_idx - 1)//2, lanes].repeat_interleave(2, 1)

        adapter.compute_logits.side_effect = predict
        runner = SimpleNamespace(adapter=adapter, tokenizer=Mock())
        runner.tokenizer.decode.return_value = ""
        shelf = SimpleNamespace(num_kv_heads=2, num_q_heads=4, head_dim=1,
                                total_anchor_tokens=4, shallow_layers=1,
                                entry_to_group_idx={1 + 2*g: g for g in range(4)},
                                directories=[Mock() for _ in range(4)], config=Mock())
        keys = [torch.zeros((1, 2, 44, 1)) for _ in range(9)]
        decoder = self.module.Decoder(self.labels, graph=False, prior=prior, prefill_scores=self.start,
                                      prefix_steps=prefix_steps)
        decoder.start, decoder.end = 2, 42
        with patch.object(self.module, "score_pages_with_bounds", score), patch.object(
                self.module.nnf, "scaled_dot_product_attention", attention):
            result = decoder.generate(runner, shelf, keys, keys.copy(), 44, self.indices, {},
                                      logits, 42, limit, {"k": 1, "visual": 40, "limit": limit})
        return masks, result

    def test_prefix_replays_same_shape_and_first_refresh(self):
        masks, full = self.decode(45)
        short, audit = self.decode(45, prefix_steps=12)
        self.assertEqual(len(short), 11 * 9)
        for a, b in zip(short, masks):
            self.assertTrue(torch.equal(a, b))
        for name in self.labels:
            self.assertEqual(full["results"][name]["tokens"][:12], audit["results"][name]["tokens"])
        with self.assertRaises(ValueError):
            self.module.Decoder(self.labels, prefix_steps=0)
        with self.assertRaises(ValueError):
            self.module.Decoder(self.labels, prior=full, prefix_steps=12)

    def test_page_membership_and_changes(self):
        masks, result = self.decode(81)
        widths = dict(R083=1, R20=2, R30=3, R50=5, F=9)
        self.assertEqual(result["k_by_label"], widths)
        self.assertEqual((result["anchors"], result["pages"]), (4, 9))
        active = {(g, j): self.start[g].topk(widths[name]).indices
                  for g in range(4) for j, name in enumerate(self.labels)}
        counts = dict.fromkeys(self.labels, 0)
        ema = torch.zeros_like(self.scores[0])
        for t in range(1, 81):
            if t % 5 == 0:
                raw = self.scores[t]
                ema = .8 * ema + .2 * raw / raw.sum(-1, keepdim=True)
            visible = torch.arange(44 + 81) < 44 + t
            self.assertTrue((masks[(t-1)*9] == visible).all())
            for g in range(4):
                i = (t-1)*9 + 1 + 2*g
                self.assertTrue(torch.equal(masks[i], masks[i+1]))
                for j, name in enumerate(self.labels):
                    if t % 10 == 0 and str(g+1) in ("13", "34", "23", "34")[(t//10-1) % 4]:
                        new = ema[g, j].topk(widths[name]).indices
                        for head in range(2):
                            old = active[g, j][head]
                            counts[name] += len(set(new[head].tolist()) - set(old.tolist()))
                        active[g, j] = new
                    expected = visible.expand(2, -1).clone()
                    expected[:, self.indices] = False
                    page_ids = self.indices.view(9, 4)[active[g, j]].flatten(1)
                    expected.scatter_(1, page_ids, True)
                    self.assertTrue(torch.equal(masks[i][j], expected), (t, g, name))
        self.assertEqual({name: v["added"] for name, v in result["results"].items()}, counts)

    def test_middle_lane_eos_then_extension(self):
        _, prior = self.decode(19, early_eos=True)
        full, reference = self.decode(45, early_eos=True)
        masks, resumed = self.decode(45, prior, early_eos=True)
        self.assertTrue(prior["results"]["R30"]["eos"])
        self.assertEqual(reference, resumed)
        for i, mask in enumerate(masks):
            expected = full[i] if i < 18*9 else full[i][[0, 1, 3, 4]]
            self.assertTrue(torch.equal(mask, expected[..., :mask.size(-1)]))
