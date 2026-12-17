"""Blind extraction followed by five-way answer generation for new Chapter 4 questions."""
import argparse
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.ch4.budget_pilot import MODEL, PUBLIC_KEYS, atomic_json, check, digest
from experiments.ch4.semantic_probe import CONFIG, LIMIT, POOL, array_digest, collect, fingerprint


PACK = "e2b850a15f702e1c5168c6fbf4f5520dd6196746e58fd9cdaeac501d25eb0213"
SIZE = 300


def read_inputs(path):
    with ZipFile(path) as z:
        if digest(path.read_bytes()) != PACK:
            raise ValueError("Incorrect expansion pack")
        items = json.loads(z.read("inputs.json"))
        ids = set()
        if len(items) != SIZE or len(z.namelist()) != SIZE//2 + 1:
            raise ValueError("Incorrect expansion size")
        for i, q in enumerate(items):
            sid = q["image_sha256"]
            if (set(q) != set(PUBLIC_KEYS) or i != q["index"] or not q["question"].strip()
                    or (i % 2 == 0 and (sid in ids or digest(z.read(sid)) != sid))
                    or (i % 2 and (sid != items[i-1]["image_sha256"]
                                   or q["question"] == items[i-1]["question"]))):
                raise ValueError(f"Unexpected public input at {i}")
            ids.add(sid)
    return items


def read_features(path, q, env):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["meta"].item())
        x, h, scores = (archive[key] for key in ("text", "prefill", "scores"))
    r = meta["record"]
    if (meta["env"] != env or meta["pool"] != POOL or r["index"] != q["index"]
            or r["image_sha256"] != q["image_sha256"] or scores.ndim != 3
            or scores.shape[:2] != (4, 8) or x.shape != (2560,) or h.shape != x.shape
            or any(t.dtype != np.float32 or not np.isfinite(t).all() or array_digest(t) != r[k]
                   for t, k in ((x, "text_sha256"), (h, "fused_sha256"), (scores, "scores")))):
        raise ValueError("Incompatible feature file")
    return x, h, scores, r["history"]


def validate(row, q, env, pages, history):
    check(row, q, PACK, False, LIMIT, grouped=True)
    if (row["pages"] != pages or fingerprint(row["history"]) != history
            or any(row[k] != value for k, value in env.items())):
        raise ValueError("Feature and generation mismatch")


def run(args):
    import torch
    import transformers
    from experiments.ch4.paired_decode import (
        MultiTurnSessionRunner, budget_probe, load_frozen_ch3_config, load_qwen_vl_backbone,
    )

    items = read_inputs(args.pack)
    if args.model.name != MODEL or not 0 <= args.start < args.stop <= SIZE:
        raise ValueError("Expected Qwen3-VL-4B-Thinking and valid range")
    env = dict(model=MODEL, pack_sha256=PACK, gpu=torch.cuda.get_device_name(),
               pytorch=str(torch.__version__), transformers=transformers.__version__)
    cfg, _ = load_frozen_ch3_config(CONFIG, tier="standard")
    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 256*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    runner = MultiTurnSessionRunner(model, processor)
    args.out.mkdir(exist_ok=True, parents=True)
    print(env, flush=True)

    def image(z, q):
        with Image.open(io.BytesIO(z.read(q["image_sha256"]))) as picture:
            return picture.convert("RGB")

    with ZipFile(args.pack) as z:
        for q in items[args.start:args.stop]:
            i = q["index"]
            path = args.out/f"{i:03d}.npz"
            if not path.exists():
                x, h, record, scores = collect(runner, cfg, image(z, q), q, with_pages=True)
                meta = json.dumps(dict(env=env, pool=POOL, record=record))
                temp = path.with_suffix(".part")
                with temp.open("wb") as out:
                    np.savez_compressed(out, text=x, prefill=h, scores=scores, meta=meta)
                temp.replace(path)
            read_features(path, q, env)
            if i % 10 == 9 or i == args.start:
                print("features", i+1, flush=True)
        if args.features_only:
            return
        calibrate = True
        for q in items[args.start:args.stop]:
            i = q["index"]
            path = args.out/f"{i:03d}.json"
            _, _, s, history = read_features(path.with_suffix(".npz"), q, env)
            if path.exists():
                validate(json.loads(path.read_bytes()), q, env, s.shape[-1], history)
                continue
            inputs = runner, cfg, image(z, q), q["question"], 42+i
            if calibrate:
                eager = budget_probe(*inputs, 45, graph=False, grouped_sdpa=True)
                graph = budget_probe(*inputs, 45, grouped_sdpa=True)
                if graph != eager:
                    raise ValueError("Graph/eager calibration failed")
                print("Calibration passed", i, flush=True)
                calibrate = False
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            row = budget_probe(*inputs, LIMIT, grouped_sdpa=True)
            row.update(q, **env, peak_bytes=torch.cuda.max_memory_allocated(),
                       elapsed_s=time.monotonic()-start)
            validate(row, q, env, s.shape[-1], history)
            atomic_json(path, row)
            print("question", i+1, round(row["elapsed_s"], 1),
                  [len(l["tokens"]) for l in row["results"].values()], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=SIZE)
    parser.add_argument("--features-only", action="store_true")
    run(parser.parse_args())
