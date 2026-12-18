"""Seven physical lanes on one blind 100-question shard. No local labels required."""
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

from experiments.ch4 import pair_probe as p
from experiments.ch4.budget_report import RATES as STANDARD, _unique
from experiments.ch4.natural_pack import read_shard


RATES = {**STANDARD, "R75": .75, "all_pages": 1.}
LABELS = (*RATES, "F")


def static_meta(sha):
    return dict(model=p.MODEL, revision=p.REVISION, pack_sha256=sha, config=p.CONFIG_SHA,
                prompt=p.PROMPT, suffix=p.SUFFIX, limit=p.LIMIT,
                script=p.digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")))


def order(sha, i):
    labels = list(LABELS)
    random.Random(f"nat-v1:{sha}:{i}").shuffle(labels)
    return labels


def widths(n, a, pages):
    if not all(type(x) is int and x > 0 for x in (n, a, pages)) or n != a+4*pages:
        raise ValueError("Unexpected geometry")
    return dict({l: min(pages, max(1, round(max(round(n*r), round(n*(.08+r))-a)/4)))
                 for l, r in RATES.items()}, F=pages)


def check(raw, q, meta):
    k = widths(raw["visual"], raw["anchors"], raw["pages"])
    if (any(raw[t] != v for t, v in {**q, **meta}.items())
            or raw["order"] != order(meta["pack_sha256"], q["index"])
            or tuple(raw["results"]) != LABELS or type(raw["index"]) is not int
            or any(not isinstance(raw[t], str) or not raw[t] for t in ("gpu", "pytorch", "transformers"))):
        raise ValueError("Wrong inputs, runtime, script or order")
    h = raw["results"]["R20"]["history"]
    for label, lane in raw["results"].items():
        n = len(lane["tokens"])
        if (len(h) != 1 or lane["history"] != h or lane["k"] != k[label]
                or lane["pcie_bytes"] != (0 if label == "F" else k[label]*p.BYTES)
                or n > p.LIMIT or lane["truncated"] != (n == p.LIMIT)
                or lane["generated_tokens"] != min(n+1, p.LIMIT)):
            raise ValueError(f"Invalid lane {label} on {q['index']}")


def run(args):
    import torch
    import transformers
    from experiments.ch3.common import load_qwen_vl_backbone
    from vlm_shelf.config import load_frozen_ch3_config

    items = read_shard(args.pack, args.sha)
    if (args.model.name != p.MODEL or not 0 <= args.start < args.stop <= len(items)
            or p.digest(p.CONFIG.read_bytes().replace(b"\r\n", b"\n")) != p.CONFIG_SHA):
        raise ValueError("Model, row range or config mismatch")
    meta = dict(static_meta(args.sha), gpu=torch.cuda.get_device_name(),
                pytorch=str(torch.__version__), transformers=transformers.__version__)
    cfg, _ = load_frozen_ch3_config(p.CONFIG, tier="standard")
    cls, shelf, full = p.components()

    class ThreeQuarters(shelf):
        def on_turn_start(self, turn_idx, image_pils=None):
            if turn_idx == 1:
                self.rate = RATES["R75"]
            super().on_turn_start(turn_idx, image_pils=image_pils)

    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 128*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    runner = cls(model, processor)
    print(meta, flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    warm = False
    with ZipFile(args.pack) as z, torch.inference_mode():
        for q in items[args.start:args.stop]:
            started = perf_counter()
            i, text = q["index"], q["question"]
            path = args.out/f"{i:03d}.json"
            features = path.with_suffix(".npz")
            with Image.open(io.BytesIO(z.read(q["image_sha256"]))) as im:
                picture = im.convert("RGB")
            if not path.exists():
                if not warm:
                    for label in ("F", "R20"):
                        p.session(runner, cfg, picture, text, label, shelf, full)
                    warm = True
                lanes, sizes = {}, set()
                seq = order(args.sha, i)
                for label in seq:
                    cls_ = ThreeQuarters if label == "R75" else shelf
                    g, lanes[label] = p.session(runner, cfg, picture, text, label, cls_, full)
                    if g is not None:
                        sizes.add(g)
                (n, a, pages), = sizes
                lanes["F"]["k"] = pages
                raw = dict(**meta, **q, visual=n, anchors=a, pages=pages, order=seq,
                           results={l: lanes[l] for l in LABELS})
                check(raw, q, meta)
                p.atomic_json(path, raw)
            blob = path.read_bytes()
            raw = json.loads(blob, object_pairs_hook=_unique)
            check(raw, q, meta)
            if not features.exists():
                hidden = runner.adapter.lm(input_ids=runner._encode_text(text), use_cache=False,
                                           return_dict=True).last_hidden_state
                x = hidden[0].float().mean(0).cpu().numpy()
                vals = []
                for label in ("R20", "all_pages"):
                    instance = shelf(config=deepcopy(cfg))
                    instance.rate = RATES[label]
                    vals.append(p.capture(runner, instance, text, picture, raw["results"][label]))
                if not all(np.array_equal(lo, hi) for lo, hi in zip(*vals, strict=True)):
                    raise ValueError(f"Budget-dependent early inputs on {i}")
                tmp = features.with_suffix(".part")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, raw_sha=p.digest(blob), early=vals[0][0], scores=vals[0][1], text=x)
                p.read_features(tmp, blob, raw)
                tmp.replace(features)
            p.read_features(features, blob, raw)
            print("Complete", i+1, round(perf_counter()-started, 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pack", "model", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=100)
    run(parser.parse_args())
