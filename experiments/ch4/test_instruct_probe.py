"""CPU checks for the two-turn 7B probe, including actual shelf paging and gathers."""
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from experiments.ch4 import instruct_probe as probe

try:
    import torch
except ImportError:
    torch = None


# 100 visual tokens, 8 anchors, 23 four-token pages. Native K rounds to nearest
# (including ties to even), unlike the earlier Qwen3 ceil-based experiment.
WIDTHS = {"R083": 2, "R20": 5, "R30": 8, "R50": 12, "F": 23, "all_pages": 23}
BYTES_PER_PAGE = 26 * 4 * 4 * 128 * 2 * 2


@unittest.skipIf(torch is None, "requires CPU torch")
class TwoTurnTest(unittest.TestCase):
    def test_first_token_sees_second_budget(self):
        root = Path(__file__).resolve().parents[2]
        # OpenCV is imported by an unrelated pruning baseline.
        with patch.object(sys, "path", [str(root/"src"), *sys.path]), patch.dict(
                sys.modules, {"cv2": NS()}), patch.object(torch.cuda, "is_available", return_value=False):
            from vlm_shelf.config import load_frozen_ch3_config
            from vlm_shelf.baselines import pruning_baselines, spatial_shelf_policy
            runner_cls, shelf, full = probe.components()
            cfg, _ = load_frozen_ch3_config(root/probe.CONFIG)
            runner = runner_cls.__new__(runner_cls)
            meta = NS(num_layers=28, num_q_heads=28, num_kv_heads=4, head_dim=128,
                      is_qwen3_vl=False, eos_token_ids=[0], spatial_merge_size=2,
                      image_token_id=201, vision_start_token_id=202)
            runner.adapter = NS(meta=meta, dtype=torch.bfloat16, device=torch.device("cpu"),
                                compute_logits=lambda x: x, rotary_emb=rotary)
            runner.tokenizer = NS(decode=lambda ids, **kw: str(ids[0]))
            runner._encode_text = lambda s: torch.ones((1, len(s)), dtype=torch.long)
            runner._sys_prefix_ids = runner._user_start_ids = runner._encode_text("a")
            runner._assistant_start_ids = runner._turn_end_ids = runner._encode_text("b")
            image, question = object(), "How many?"
            rates, decode_steps = [], []

            def ingest(policy, tracker, picture, **kw):
                self.assertIs(picture, image)
                grid = torch.arange(100)
                policy.prepare_image_metadata(10, 10, torch.stack((grid*0, grid//10, grid%10)))
                forward(policy, "image_prefix", 100, vis_span=(0, 100))
                policy.commit_image_metadata()

            def segment(policy, pos_tracker, token_ids, phase, query_mask=None):
                if phase == "decode":
                    decode_steps.append((policy.current_turn_idx, token_ids.shape[1]))
                    return torch.zeros(1, 1, 128)  # EOS
                self.assertEqual(phase, "query_prefill")
                if policy.current_turn_idx == 1:
                    self.assertEqual(query_mask.numel(), len(question)+1)
                    self.assertEqual(token_ids.shape[1], len(question+probe.SUFFIX)+2)
                if isinstance(policy, shelf):
                    rates.append(policy.memory.config.rho_r)
                # Each prefill contributes one synthetic text KV. The first logit
                # reads the actual visible KV length passed to deep attention.
                length = forward(policy, phase, 1)
                logits = torch.zeros(1, 1, 128)
                logits[0, 0, length] = 1.
                return logits

            runner._ingest_image_prefix = ingest
            runner._run_text_segment = segment
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            with patch.object(torch.cuda, "synchronize"), patch.object(
                    spatial_shelf_policy, "sdpa_or_flash_attention", kv_length), patch.object(
                    pruning_baselines, "sdpa_or_flash_attention", kv_length):
                for label, width in WIDTHS.items():
                    with self.subTest(label=label):
                        rates.clear()
                        decode_steps.clear()
                        geometry, lane = probe.session(runner, cfg, image, question, label, shelf, full)
                        resident = label == "F"
                        self.assertEqual(geometry, None if resident else (100, 8, 23))
                        self.assertEqual(rates, [] if resident else [.083, probe.RATES.get(label, 1.)])
                        self.assertEqual(cfg.rho_r, .083)
                        self.assertEqual(lane["history"], [101])
                        self.assertEqual(lane["tokens"], [8 + 4*width + 2])
                        self.assertEqual(decode_steps, [(0, 2), (1, 1), (1, 2)])
                        self.assertEqual(lane["generated_tokens"], 2)
                        self.assertFalse(lane["truncated"])
                        self.assertEqual(lane["pcie_bytes"], 0 if resident else width*BYTES_PER_PAGE)
                        self.assertGreater(lane["ttft_ms"], 0)
                        self.assertGreaterEqual(lane["e2e_ms"], lane["ttft_ms"] + lane["decode_ms"])


def rotary(x, pos):
    ones = torch.ones(1, pos.shape[-1], 128, dtype=x.dtype)
    return ones, ones*0


def forward(policy, phase, length, **kwargs):
    q = torch.zeros(1, 28, length, 128, dtype=torch.bfloat16)
    kv = q[:, :4]
    for i in range(28):
        output = policy.forward_layer(i, phase, q, q, kv, kv, kv, 128**-.5, **kwargs)
    return output


def kv_length(q, k, v, **kwargs):
    return k.shape[2]


class CheckpointTest(unittest.TestCase):
    def test_holdout_bounds_and_pilot_default(self):
        base = ["probe", "--pack", "inputs.zip", "--out", "instruct7b", "--model", probe.MODEL]
        with patch.object(probe, "read_inputs", return_value=list(range(300))):
            for flags, start, stop in (([], 0, 30), (["--start", "30", "--stop", "300"], 30, 300),
                                       (["--start", "173", "--stop", "220"], 173, 220)):
                with patch.object(sys, "argv", base + flags):
                    self.assertEqual(probe.selected_inputs(probe.arguments("")), list(range(start, stop)))
            for start, stop in ((-1, 30), (30, 30), (40, 30), (30, 301)):
                with self.assertRaises(ValueError):
                    probe.selected_inputs(NS(start=start, stop=stop))

    def setUp(self):
        self.q = dict(index=0, question="How many?", image_sha256="1"*64)
        self.meta = dict(model=probe.MODEL, revision=probe.REVISION, gpu="test",
                         config=probe.CONFIG_SHA, pack_sha256=probe.PACK, limit=probe.LIMIT,
                         prompt=probe.PROMPT, suffix=probe.SUFFIX, pytorch="1", transformers="2")
        order = list(probe.LABELS)
        random.Random(42).shuffle(order)
        lanes = {label: dict(history=[1], first_reply="Yes", prediction="two", tokens=[2],
                             generated_tokens=2, truncated=False, k=k, ttft_ms=5., decode_ms=2.,
                             e2e_ms=8., routing_ms=.1, live_visual_kv_mb=3., gpu_directory_mb=.1,
                             pcie_bytes=0 if label == "F" else k*BYTES_PER_PAGE)
                 for label, k in WIDTHS.items()}
        self.row = dict(**self.meta, **self.q, visual=100, anchors=8, pages=23, order=order,
                        k_by_label={l: WIDTHS[l] for l in probe.LANES}, text=[1.]*3584, results=lanes)

    def test_round_trip_and_eos_boundary(self):
        probe.validate(json.loads(json.dumps(self.row)), self.q, self.meta)
        lane = self.row["results"]["R30"]
        lane.update(tokens=[2]*63, generated_tokens=64)
        probe.validate(self.row, self.q, self.meta)
        lane.update(tokens=[2]*64, truncated=True)
        probe.validate(self.row, self.q, self.meta)

    def test_reject_bad_resume(self):
        for fields, label, value in [
                ("question", None, "different"), ("revision", None, "other"),
                ("text", None, [float("nan")]*3584), ("anchors", None, 9),
                ("history", "R083", []), ("history", "R30", [3]),
                ("k", "R20", 2), ("pcie_bytes", "F", BYTES_PER_PAGE),
                ("pcie_bytes", "all_pages", 0), ("generated_tokens", "R50", 1),
                ("truncated", "R20", True)]:
            with self.subTest(fields=fields, label=label):
                target = self.row if label is None else self.row["results"][label]
                with patch.dict(target, {fields: value}), self.assertRaises(ValueError):
                    probe.validate(self.row, self.q, self.meta)


if __name__ == "__main__":
    unittest.main()
