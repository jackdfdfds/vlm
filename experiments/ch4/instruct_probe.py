"""Chapter 4 short-answer pilot on the frozen Chapter 3 engine. No reference answers."""
import argparse
from copy import deepcopy
import io
import json
from pathlib import Path
import random
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.ch4.budget_pilot import LANES, atomic_json, digest
from experiments.ch4.budget_report import RATES
from experiments.ch4.directory_audit import CONFIG_SHA
from experiments.ch4.expansion_probe import PACK, SIZE, read_inputs


MODEL = "Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
LABELS = (*LANES, "all_pages")
CONFIG = Path("configs/frozen_ch3.yaml")
PROMPT = "Is there an image in this message? Answer Yes or No."
SUFFIX = "\nAnswer the question using a single word or short phrase."
LIMIT = 64
COUNT = 30


def selected_inputs(args):
    """Retain the original development run by default. Stop is exclusive."""
    if not 0 <= args.start < args.stop <= SIZE:
        raise ValueError(f"Expected 0 <= start < stop <= {SIZE}")
    return read_inputs(args.pack)[args.start:args.stop]


def arguments(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=COUNT)
    return p.parse_args()


def validate(row, q, meta):
    if (any(row[k] != v for k, v in {**q, **meta}.items()) or len(row["text"]) != 3584
            or not np.isfinite(row["text"]).all() or tuple(row["results"]) != LABELS
            or row["visual"] != row["anchors"] + 4*row["pages"]):
        raise ValueError("Incompatible 7B result")
    prior = row["results"]["R083"]["history"]
    if len(prior) != 1:
        raise ValueError("Expected one-token neutral answer")
    for label, lane in row["results"].items():
        k = row["pages"] if label in ("F", "all_pages") else row["k_by_label"][label]
        expected = 0 if label == "F" else k*4*26*4*128*2*2
        tokens = len(lane["tokens"])
        if (not 0 < k <= row["pages"] or lane["history"] != prior or lane["k"] != k
                or lane["pcie_bytes"] != expected or lane["generated_tokens"] > LIMIT
                or lane["truncated"] != (tokens == LIMIT)
                or lane["generated_tokens"] != tokens + int(not lane["truncated"])):
            raise ValueError(f"Inconsistent history, bytes, or token count for {label}")


def components():
    import torch
    from vlm_shelf.engine.session_runner import MultiTurnSessionRunner
    from vlm_shelf.baselines import FullCachePolicy, SpatialShelfCh3Policy

    class Runner(MultiTurnSessionRunner):
        def _greedy_decode(self, policy, pos_tracker, first_token_id, max_new_tokens, **kwargs):
            limit = 1 if policy.current_turn_idx == 0 else max_new_tokens
            return super()._greedy_decode(policy, pos_tracker, first_token_id, limit, **kwargs)

    class SecondTurn:
        def on_turn_start(self, turn_idx, image_pils=None):
            if turn_idx == 1:
                if self.rate is not None:
                    self.config.rho_r = self.rate
                torch.cuda.synchronize()
                self.start = perf_counter()
            super().on_turn_start(turn_idx, image_pils=image_pils)

        def on_turn_end(self):
            super().on_turn_end()
            if self.current_turn_idx == 1:
                torch.cuda.synchronize()
                self.elapsed = (perf_counter()-self.start)*1000

    class Shelf(SecondTurn, SpatialShelfCh3Policy):
        pass

    class Full(SecondTurn, FullCachePolicy):
        pass

    return Runner, Shelf, Full


def session(runner, cfg, image, question, label, shelf, full):
    from vlm_shelf.engine.session_runner import TurnInput

    policy = full() if label == "F" else shelf(config=deepcopy(cfg))
    policy.rate = None if label == "F" else RATES.get(label, 1.)
    turns = [TurnInput(PROMPT, new_images=[image]),
             TurnInput(question + SUFFIX, metadata={"raw_question": question})]
    result = runner.run_session(policy, turns, max_new_tokens=LIMIT)
    first, second = result.turns
    p = second.profile
    geometry = None
    if label != "F":
        m = policy.memory
        geometry = (m.total_visual_tokens, m.total_anchor_tokens, m.directories[0].num_pages)
        widths = [int(m.diagnostics.last_selected_page_tensors[i].shape[-1]) for i in range(4)]
        if (len(set(widths)) != 1 or m.shallow_layers != 2 or m.num_kv_heads != 4
                or p.active_visual_pages != widths[0] or p.total_shelf_pages != geometry[-1]):
            raise ValueError("Unexpected Qwen2.5 page geometry")
    stats = policy.get_memory_stats()
    lane = dict(history=first.generated_token_ids, first_reply=first.prediction,
                prediction=second.prediction, tokens=second.generated_token_ids,
                truncated=len(second.generated_token_ids) == LIMIT, generated_tokens=p.generated_tokens,
                k=p.active_visual_pages, ttft_ms=p.prefill_ms, decode_ms=p.decode_ms,
                routing_ms=p.routing_ms, e2e_ms=policy.elapsed, pcie_bytes=policy.last_pcie_bytes,
                live_visual_kv_mb=stats["live_visual_kv_mb"], gpu_directory_mb=stats["gpu_directory_mb"])
    return geometry, lane


def run(args):
    import torch
    import transformers
    from experiments.ch3.common import load_qwen_vl_backbone
    from vlm_shelf.config import load_frozen_ch3_config

    items = selected_inputs(args)
    if args.model.name != MODEL or digest(CONFIG.read_bytes().replace(b"\r\n", b"\n")) != CONFIG_SHA:
        raise ValueError("Expected original 7B model and frozen config")
    cfg, _ = load_frozen_ch3_config(CONFIG, tier="standard")
    meta = dict(model=MODEL, revision=REVISION, gpu=torch.cuda.get_device_name(), pack_sha256=PACK,
                pytorch=str(torch.__version__), transformers=transformers.__version__, config=CONFIG_SHA,
                prompt=PROMPT, suffix=SUFFIX, limit=LIMIT)
    print(meta, flush=True)
    cls, shelf, full = components()
    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 128*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    runner = cls(model, processor)
    if runner.adapter.meta.num_layers != 28 or runner.adapter.meta.num_kv_heads != 4:
        raise ValueError("Expected 28 layers and four KV heads")
    args.out.mkdir(exist_ok=True, parents=True)
    warmed = False
    with ZipFile(args.pack) as z, torch.inference_mode():
        for q in items:
            i = q["index"]
            path = args.out/f"{i:03d}.json"
            if path.exists():
                validate(json.loads(path.read_bytes()), q, meta)
                continue
            with Image.open(io.BytesIO(z.read(q["image_sha256"]))) as picture:
                image = picture.convert("RGB")
            question = q["question"]
            ids = runner._encode_text(question)
            hidden = runner.adapter.lm(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
            text = hidden[0].float().mean(0).cpu().tolist()
            if not warmed:
                for label in ("F", "R20"):
                    session(runner, cfg, image, question, label, shelf, full)
                warmed = True
            order = list(LABELS)
            random.Random(i+42).shuffle(order)
            lanes, sizes = {}, set()
            for label in order:
                geometry, lanes[label] = session(runner, cfg, image, question, label, shelf, full)
                if geometry is not None:
                    sizes.add(geometry)
            (n, a, p), = sizes
            lanes["F"]["k"] = p
            row = dict(**meta, **q, visual=n, anchors=a, pages=p, order=order, text=text,
                       k_by_label={l: lanes[l]["k"] for l in LANES},
                       results={l: lanes[l] for l in LABELS})
            validate(row, q, meta)
            atomic_json(path, row)
            print(i+1, n, row["k_by_label"], [lanes[l]["generated_tokens"] for l in LABELS], flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
