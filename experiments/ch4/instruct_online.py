"""Matched-tier overhead pilot on the frozen L4. No answers or reference files needed."""
import argparse
import io
import json
from pathlib import Path
import random
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.ch4.instruct_probe import (
    CONFIG, CONFIG_SHA, COUNT, LANES, MODEL, PACK, RATES, REVISION, SUFFIX,
    atomic_json, components, digest, read_inputs, session,
)

INDICES = [i for start in range(COUNT, 300, 30) for i in range(start, start+6)]
FIRST = set(random.Random(20261217).sample(INDICES, len(INDICES)//2))
MATCH = ("history", "tokens", "generated_tokens", "truncated", "prediction",
         "k", "pcie_bytes", "live_visual_kv_mb", "gpu_directory_mb")


def widths(n, anchors, pages):
    if n != anchors+4*pages or pages < 1:
        raise ValueError("Unexpected shelf geometry")
    return [min(pages, max(1, round(max(round(n*r), round(n*(.08+r))-anchors)/4)))
            for r in RATES.values()]


def choose(h, w, b, price, cap, geometry):
    """Take no external question ID, candidate lane or cost prediction."""
    import torch
    z = h.float().mean(0).double()
    p = torch.sigmoid((z/z.norm().clamp_min(1e-30)) @ w + b).tolist()
    costs = widths(*geometry)
    options = [j for j, c in enumerate(costs) if c <= cap]
    return max(options, key=lambda j: p[j]-price*costs[j])


def online(runner, cfg, picture, question, shelf, head):
    """Change the private policy copy immediately before its first deep-layer QKV."""
    before = perf_counter()
    start = runner._user_start_ids.shape[1]
    count = runner._encode_text(question).shape[1]
    size = start + runner._encode_text(question+SUFFIX).shape[1] + runner._assistant_start_ids.shape[1]
    selected = []
    policy = None

    def observe(module, inputs, output):
        if policy.current_turn_idx != 1 or output.shape[1] != size:
            return
        mem = policy.memory
        geometry = (mem.total_visual_tokens, mem.total_anchor_tokens, mem.directories[0].num_pages)
        j = choose(output[0, start:start+count], *head, geometry)
        selected.append(j)
        policy.config.rho_r = RATES[LANES[j]]
        if mem.config.rho_r != policy.config.rho_r:
            raise ValueError("Budget did not propagate to the shelf")

    def instance(config):
        nonlocal policy
        policy = shelf(config=config)
        return policy

    handle = runner.adapter.lm.layers[2].input_layernorm.register_forward_hook(observe)
    setup_ms = (perf_counter()-before)*1000
    try:
        # Use the same standard initial value on every question, independently of control.
        geometry, lane = session(runner, cfg, picture, question, "R083", instance, None)
    finally:
        before = perf_counter()
        handle.remove()
        cleanup_ms = (perf_counter()-before)*1000
    lane.update(setup_ms=setup_ms, cleanup_ms=cleanup_ms)
    if len(selected) != 1 or lane["k"] != widths(*geometry)[selected[0]]:
        raise ValueError("The first prefill decision did not set the observed width")
    return selected[0], lane


def verify(row, meta, i, target):
    a, b = row["dynamic"], row["preset"]
    if (row["meta"] != meta or row["index"] != i or row["selected"] != target
            or row["dynamic_first"] != (i in FIRST) or any(a[k] != b[k] for k in MATCH)
            or a["pcie_bytes"] != a["k"]*26*4*4*128*2*2
            or any(not np.isfinite(lane[k]) or lane[k] <= 0 for lane in (a, b)
                   for k in ("ttft_ms", "e2e_ms"))):
        raise ValueError(f"Unmatched physical pair at {i}")


def run(args):
    import torch
    import transformers
    from experiments.ch3.common import load_qwen_vl_backbone
    from vlm_shelf.config import load_frozen_ch3_config

    if args.model.name != MODEL or digest(CONFIG.read_bytes().replace(b"\r\n", b"\n")) != CONFIG_SHA:
        raise ValueError("Wrong model or config")
    items = read_inputs(args.pack)
    with np.load(args.head, allow_pickle=False) as data:
        w, b = data["w"], data["b"]
        price, cap = float(data["price"]), int(data["cap"])
        expected = data["expected"]
    if (w.shape != (3584, 4) or b.shape != (4,) or expected.shape != (270,)
            or not np.isin(expected, range(4)).all() or cap != 36 or not 0 < price < 1):
        raise ValueError("Invalid calibrated head")
    meta = dict(model=MODEL, revision=REVISION, config=CONFIG_SHA, pack=PACK,
                head=digest(args.head.read_bytes()), script=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
                torch=str(torch.__version__), transformers=transformers.__version__, gpu=torch.cuda.get_device_name())
    head = (torch.as_tensor(w, device="cuda", dtype=torch.float64),
            torch.as_tensor(b, device="cuda", dtype=torch.float64), price, cap)
    cfg, _ = load_frozen_ch3_config(CONFIG, tier="standard")
    cls, shelf, _ = components()
    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 128*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    runner = cls(model, processor)
    args.out.mkdir(exist_ok=True, parents=True)
    with ZipFile(args.pack) as z, torch.inference_mode():
        for i in [0, *INDICES]:
            q = items[i]
            path = args.out/f"{i:03d}.json"
            if i and path.exists():
                verify(json.loads(path.read_bytes()), meta, i, int(expected[i-COUNT]))
                continue
            with Image.open(io.BytesIO(z.read(q["image_sha256"]))) as im:
                picture = im.convert("RGB")
            question = q["question"]
            if i == 0:
                online(runner, cfg, picture, question, shelf, head)
                session(runner, cfg, picture, question, "R20", shelf, None)
                continue
            target = int(expected[i-COUNT])
            row = dict(meta=meta, index=i, dynamic_first=i in FIRST)
            for dynamic in (i in FIRST, i not in FIRST):
                if dynamic:
                    row["selected"], row["dynamic"] = online(runner, cfg, picture, question, shelf, head)
                else:
                    _, row["preset"] = session(runner, cfg, picture, question, LANES[target], shelf, None)
            verify(row, meta, i, target)
            atomic_json(path, row)
            print("Matched", i, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "model", "out", "head"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
