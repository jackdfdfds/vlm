"""Paired table transfer on the frozen 7B GPU runner. No references."""
import argparse
from copy import deepcopy
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.ch4.instruct_features import capture, read
from experiments.ch4.instruct_probe import (
    CONFIG, CONFIG_SHA, LIMIT, MODEL, PROMPT, REVISION, SUFFIX, atomic_json, components,
    digest, session,
)

RATES = {"R20": .20, "R50": .50, "R75": .75, "all_pages": 1.0}
LABELS = (*RATES, "F")
N = 80
BYTES = 26*4*4*128*2*2


def inputs(path, sha):
    if digest(path.read_bytes()) != sha:
        raise ValueError("Unexpected table pack")
    with ZipFile(path) as archive:
        items = json.loads(archive.read("inputs.json"))
        if len(items) != N or len(archive.namelist()) != N//2+1:
            raise ValueError("Wrong input size")
        seen = set()
        for i, q in enumerate(items):
            key = q["image_sha256"]
            if (set(q) != {"index", "image_sha256", "question"} or q["index"] != i
                    or not q["question"].strip() or (not i % 2 and (key in seen or
                    digest(archive.read(key)) != key)) or (i % 2 and
                    (key != items[i-1]["image_sha256"] or q["question"] == items[i-1]["question"]))):
                raise ValueError(f"Invalid pair or non-blind input at {i}")
            seen.add(key)
    return items


def order(i):
    labels = list(LABELS)
    random.Random(2042+i).shuffle(labels)
    return labels


def widths(n, a, p):
    if n != a + 4*p or p <= 0 or a < 0:
        raise ValueError("Invalid geometry")
    k = {l: min(p, max(1, round(max(round(n*r), round(n*(.08+r))-a)/4)))
         for l, r in RATES.items()}
    return dict(k, F=p)


def check(raw, q, env):
    k = widths(raw["visual"], raw["anchors"], raw["pages"])
    if (any(raw[t] != v for t, v in {**q, **env}.items())
            or raw["order"] != order(q["index"]) or tuple(raw["results"]) != LABELS):
        raise ValueError("Checkpoint does not match")
    history = raw["results"]["R20"]["history"]
    for name, lane in raw["results"].items():
        n = len(lane["tokens"])
        expected = 0 if name == "F" else k[name]*BYTES
        if (len(history) != 1 or lane["history"] != history or lane["k"] != k[name]
                or lane["pcie_bytes"] != expected or lane["truncated"] != (n == LIMIT)
                or lane["generated_tokens"] != min(n+1, LIMIT) or n > LIMIT):
            raise ValueError(f"Changed geometry, history or generation in {name}")


def read_features(path, blob, raw):
    h, s = read(path, blob, raw["pages"])
    if isinstance(path, io.BytesIO):
        path.seek(0)
    with np.load(path, allow_pickle=False) as data:
        x = data["text"]
        if x.shape != h.shape or not np.isfinite(x).all() or not x.any():
            raise ValueError("Invalid text state")
    return h, s, x


def run(args):
    import torch
    import transformers
    from experiments.ch3.common import load_qwen_vl_backbone
    from vlm_shelf.config import load_frozen_ch3_config

    items = inputs(args.pack, args.sha)
    if args.model.name != MODEL or digest(CONFIG.read_bytes().replace(b"\r\n", b"\n")) != CONFIG_SHA:
        raise ValueError("Model/config mismatch")
    cfg, _ = load_frozen_ch3_config(CONFIG, tier="standard")
    meta = dict(model=MODEL, revision=REVISION, gpu=torch.cuda.get_device_name(), pack_sha256=args.sha,
                pytorch=str(torch.__version__), transformers=transformers.__version__, config=CONFIG_SHA,
                prompt=PROMPT, suffix=SUFFIX, limit=LIMIT,
                script=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")))
    cls, shelf, full = components()

    class ThreeQuarters(shelf):
        def on_turn_start(self, turn_idx, image_pils=None):
            if turn_idx == 1:
                self.rate = .75
            super().on_turn_start(turn_idx, image_pils=image_pils)

    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 128*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    runner = cls(model, processor)
    args.out.mkdir(exist_ok=True, parents=True)
    warmed = False
    with ZipFile(args.pack) as archive, torch.inference_mode():
        for q in items:
            i, question = q["index"], q["question"]
            path = args.out/f"{i:03d}.json"
            feature = path.with_suffix(".npz")
            with Image.open(io.BytesIO(archive.read(q["image_sha256"]))) as im:
                picture = im.convert("RGB")
            if not path.exists():
                if not warmed:
                    for label in ("F", "R20"):
                        session(runner, cfg, picture, question, label, shelf, full)
                    warmed = True
                lanes, geometry = {}, set()
                for label in order(i):
                    policy = ThreeQuarters if label == "R75" else shelf
                    g, lanes[label] = session(runner, cfg, picture, question, label, policy, full)
                    if g is not None:
                        geometry.add(g)
                (n, a, p), = geometry
                lanes["F"]["k"] = p
                raw = dict(**meta, **q, visual=n, anchors=a, pages=p, order=order(i),
                           results={l: lanes[l] for l in LABELS})
                check(raw, q, meta)
                atomic_json(path, raw)
            blob = path.read_bytes()
            raw = json.loads(blob)
            check(raw, q, meta)
            if not feature.exists():
                ids = runner._encode_text(question)
                text = runner.adapter.lm(input_ids=ids, use_cache=False, return_dict=True)
                x = text.last_hidden_state[0].float().mean(0).cpu().numpy()
                values = []
                for label in ("R20", "all_pages"):
                    instance = shelf(config=deepcopy(cfg))
                    instance.rate = RATES[label]
                    values.append(capture(runner, instance, question, picture, raw["results"][label]))
                if not all(np.array_equal(lo, hi) for lo, hi in zip(*values)):
                    raise ValueError(f"Early features depend on budget at {i}")
                tmp = path.with_suffix(".part")
                with tmp.open("wb") as output:
                    np.savez_compressed(output, raw_sha=digest(blob), early=values[0][0],
                                        scores=values[0][1], text=x)
                read_features(tmp, blob, raw)
                tmp.replace(feature)
            read_features(feature, blob, raw)
            print("Complete", i+1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "out", "model"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--sha", required=True)
    run(p.parse_args())
