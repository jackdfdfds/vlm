"""Collect only the prefill routing scores, plus blinded replay fingerprints."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from experiments.ch4.budget_pilot import MODEL, read_pack


PREFIX = 12
LIMIT = 8192
CONTROL = "Describe this image."


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def run(args):
    import torch
    import transformers
    from experiments.ch4.paired_decode import (
        BUDGET_LABELS, Decoder, MultiTurnSessionRunner, load_frozen_ch3_config,
        load_qwen_vl_backbone, probe,
    )

    class Neutral(Decoder):
        """An image-specific reference distribution, without the user's question."""
        def generate(self, *args):
            return None

    items, digest = read_pack(args.pack)
    if args.model.name != MODEL:
        raise ValueError("Expected the pilot model")
    config = Path("configs/frozen_ch3.yaml")
    cfg, _ = load_frozen_ch3_config(config, tier="standard")
    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 256*28**2, 1024*28**2)
    runner = MultiTurnSessionRunner(model, processor)
    meta = dict(model=MODEL, torch=str(torch.__version__), transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(), config=hashlib.sha256(config.read_bytes()).hexdigest(),
                pack=digest, prefix=PREFIX, limit=LIMIT, control=CONTROL, records=[])
    print({k: v for k, v in meta.items() if k != "records"}, flush=True)
    arrays = {}

    def collect(image, question, seed, control=False):
        scores = {}
        decoder = (Neutral if control else Decoder)(
            BUDGET_LABELS, graph=True, prefill_scores=scores, grouped_sdpa=True, prefix_steps=PREFIX)
        result = probe(runner, cfg, image, question, seed, LIMIT, decoder=decoder,
                       neutral_history=True, prefill_scores=scores)
        # Only the four tensors written at step zero. No decoded text or replay state in features.
        value = torch.stack([scores[g] for g in range(4)]).float().cpu().numpy()
        if value.shape[:2] != (4, 8) or not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError("Invalid directory scores")
        return value, result

    with zipfile.ZipFile(args.pack) as inputs:
        for q in items:
            i = q["index"]
            image = Image.open(io.BytesIO(inputs.read(q["image_sha256"]))).convert("RGB")
            if i % 2 == 0:
                arrays[f"control{i//2}"], _ = collect(image, CONTROL, 42+i, True)
            scores, r = collect(image, q["question"], 42+i)
            if scores.shape[2] != r["pages"] or scores.shape != arrays[f"control{i//2}"].shape:
                raise ValueError("Unexpected page geometry")
            arrays[f"q{i}"] = scores
            ids = {k: v["tokens"] for k, v in r["results"].items()}
            meta["records"].append(dict(
                index=i, seed=42+i, image_sha256=q["image_sha256"], history=fingerprint(r["history"]),
                visual=r["visual"], anchors=r["anchors"], pages=r["pages"], k_by_label=r["k_by_label"],
                first=fingerprint(ids["F"][:1]), prefixes={k: fingerprint(t) for k, t in ids.items()}))
            if i == 0:
                again, check = collect(image, q["question"], 42+i)
                if not np.array_equal(again, scores) or check != r:
                    raise ValueError("Repeated directory capture diverged")
                print("Repeated capture identical", flush=True)
            if (i+1) % 8 == 0:
                temp = args.out.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.savez_compressed(f, meta=json.dumps(meta, allow_nan=False), **arrays)
                temp.replace(args.out)
                print(i+1, "questions", flush=True)
    print("Complete SHA256", hashlib.sha256(args.out.read_bytes()).hexdigest(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
