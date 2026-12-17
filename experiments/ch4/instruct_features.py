"""Check input causality before using the 7B first routed group's scores.

The question vector is from layer 3's input, AFTER both complete shallow layers
and BEFORE the first selection. Other groups have already seen a budget.
"""
import argparse
from copy import deepcopy
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.ch4.instruct_probe import (
    CONFIG, CONFIG_SHA, COUNT, LIMIT, MODEL, PACK, PROMPT, RATES, REVISION, SUFFIX,
    components, digest, read_inputs, validate,
)


def capture(runner, policy, question, picture, lane):
    from vlm_shelf.engine.session_runner import TurnInput

    first = TurnInput(PROMPT, new_images=[picture])
    second = TurnInput(question+SUFFIX, metadata={"raw_question": question})
    start = runner._user_start_ids.shape[1]
    count = runner._encode_text(question).shape[1]
    size = start + runner._encode_text(second.question).shape[1] + runner._assistant_start_ids.shape[1]
    saved = []

    def observe(module, inputs, output):
        if policy.current_turn_idx == 1 and output.shape[1] == size:
            saved.append(output[0, start:start+count].float().mean(0).cpu().numpy())

    handle = runner.adapter.lm.layers[2].input_layernorm.register_forward_hook(observe)
    try:
        turns = runner.run_session(policy, [first, second], max_new_tokens=1).turns
    finally:
        handle.remove()
    mem = policy.memory
    d = mem._group_decisions[0]
    if (len(saved) != 1 or turns[0].generated_token_ids != lane["history"]
            or turns[1].generated_token_ids != lane["tokens"][:1]
            or mem.entry_to_group_idx[2] != 0 or d.nominal_k_pages != lane["k"]):
        raise ValueError("Feature rerun must reproduce first answer token and routing width")
    return saved[0], d.kv_group_scores[0].float().cpu().numpy()


def run(args):
    import torch
    import transformers
    from experiments.ch3.common import load_qwen_vl_backbone
    from vlm_shelf.config import load_frozen_ch3_config

    cfg, _ = load_frozen_ch3_config(CONFIG, tier="standard")
    if digest(CONFIG.read_bytes().replace(b"\r\n", b"\n")) != CONFIG_SHA or args.model.name != MODEL:
        raise ValueError("Model or frozen config mismatch")
    meta = dict(model=MODEL, revision=REVISION, gpu=torch.cuda.get_device_name(), pack_sha256=PACK,
                pytorch=str(torch.__version__), transformers=transformers.__version__, config=CONFIG_SHA,
                prompt=PROMPT, suffix=SUFFIX, limit=LIMIT)
    cls, shelf, _ = components()
    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 128*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    runner = cls(model, processor)
    with ZipFile(args.pack) as z, torch.inference_mode():
        for q in read_inputs(args.pack)[:COUNT]:
            i = q["index"]
            path = args.out/f"{i:03d}.npz"
            blob = path.with_suffix(".json").read_bytes()
            raw = json.loads(blob)
            validate(raw, q, meta)
            if path.exists():
                read(path, blob, raw["pages"])
                continue
            with Image.open(io.BytesIO(z.read(q["image_sha256"]))) as image:
                picture = image.convert("RGB")
            results = []
            for label in ("R083", "R50"):
                policy = shelf(config=deepcopy(cfg))
                policy.rate = RATES[label]
                results.append(capture(runner, policy, q["question"], picture, raw["results"][label]))
            if not all(np.array_equal(a, b) for a, b in zip(*results)):
                raise ValueError(f"Budget dependence at {i}")
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(f, raw_sha=digest(blob), early=results[0][0], scores=results[0][1])
            read(tmp, blob, raw["pages"])
            tmp.replace(path)
            print("Identical across R083 and R50", i+1, flush=True)


def read(path, blob, pages):
    with np.load(path, allow_pickle=False) as data:
        early, scores = data["early"], data["scores"]
        if (data["raw_sha"].item() != digest(blob) or early.shape != (3584,) or scores.shape != (4, pages)
                or not np.isfinite(early).all() or not np.isfinite(scores).all() or scores.min() < 0
                or not early.any() or not scores.any()):
            raise ValueError("Invalid 7B feature archive")
        return early, scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
