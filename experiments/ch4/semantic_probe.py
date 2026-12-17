"""Frozen Qwen text and multimodal question means. No answer decoding.

python -m experiments.ch4.semantic_probe --pack inputs.zip --model Qwen3-VL-4B-Thinking --out semantic.npz
"""
import argparse
from copy import copy
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from experiments.ch4.budget_pilot import MODEL, digest, read_pack
from experiments.ch4.directory_probe import LIMIT, fingerprint


CONFIG = Path("configs/frozen_ch3.yaml")
POOL = "FP32 mean of final normalized hidden states on question tokens only"


def array_digest(x):
    return digest(np.asarray(x, dtype="<f4", order="C").tobytes())


def question_span(tokenizer, question, history, length, second_turn):
    """Match tokens in the actual second forward pass, including its leading reply."""
    suffix = tokenizer.apply_chat_template(
        [{"role": "user", "content": "__Q__"}], tokenize=False, add_generation_prompt=True
    ).split("__Q__", 1)[1]
    prompt = second_turn(question, suffix)
    prefix = second_turn("__Q__", "").split("__Q__", 1)[0]
    start, end = len(prefix), len(prefix) + len(question.strip())
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids, spans = encoded["input_ids"], encoded["offset_mapping"]
    if (not prompt.startswith(prefix + question.strip()) or len(ids) != len(spans)
            or len(ids)+1 != length or history[-len(ids):] != ids):
        raise ValueError("Second-turn tokenization mismatch")
    selected = [i for i, (a, b) in enumerate(spans) if a < end and b > start and b > a]
    if not selected or selected != list(range(selected[0], selected[-1]+1)):
        raise ValueError("Missing or noncontiguous question tokens")
    # Qwen's BPE can combine the final punctuation and a template newline.
    # Include that token but no token containing any other template text.
    left, right = spans[selected[0]][0], spans[selected[-1]][1]
    if (left > start or right < end or prompt[left:start].strip() or prompt[end:right].strip()
            or any(prompt[b:c].strip() for (_, b), (c, _) in zip(
                spans[selected[0]:selected[-1]], spans[selected[0]+1:selected[-1]+1]))):
        raise ValueError("Question span intersects non-whitespace template content")
    return selected[0]+1, selected[-1]+2, left < start or right > end


class _Capture:
    """Read-only adapter proxy on a copied runner. All model calls are unchanged."""
    def __init__(self, adapter):
        self.adapter = adapter
        self.hidden = None

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def finish_decoder_layer(self, i, *args, **kwargs):
        x = self.adapter.finish_decoder_layer(i, *args, **kwargs)
        if i == self.adapter.meta.num_layers-1 and not kwargs:
            self.hidden = x
        return x


class _PrefillOnly:
    def observe(self, *args):
        pass

    def generate(self, *args):
        return args[-1]["history"]


def collect(runner, cfg, image, q, *, with_pages=False):
    import torch
    from experiments.ch4.probe import probe, second_turn

    question = q["question"]
    with torch.inference_mode():
        ids = runner._encode_text(question)
        lm = runner.adapter.lm
        text = lm(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        if text.shape[:2] != ids.shape or not ids.shape[1]:
            raise ValueError("Unexpected standalone question shape")
        text_mean = text[0].float().mean(dim=0).cpu().numpy()
        wrapped = copy(runner)
        wrapped.adapter = _Capture(runner.adapter)
        scores = {}
        history = probe(wrapped, cfg, image, question, 42+q["index"], LIMIT,
                        decoder=_PrefillOnly(), neutral_history=True, prefill_scores=scores)
        x = wrapped.adapter.hidden
        lo, hi, boundary = question_span(runner.tokenizer, question, history, x.shape[1], second_turn)
        fused_mean = lm.norm(x)[0, lo:hi].float().mean(dim=0).cpu().numpy()
        pages = torch.stack([scores[g] for g in range(4)]).float().cpu().numpy()
        if (pages.shape[:2] != (4, 8) or not np.isfinite(pages).all() or np.any(pages < 0)
                or not np.isfinite([text_mean, fused_mean]).all()):
            raise ValueError("Invalid representations")
        record = dict(index=q["index"], image_sha256=q["image_sha256"], history=fingerprint(history),
                      scores=array_digest(pages), text_tokens=ids.shape[1], fused_tokens=hi-lo,
                      boundary_whitespace=boundary, text_sha256=array_digest(text_mean),
                      fused_sha256=array_digest(fused_mean))
        if with_pages:
            return text_mean, fused_mean, record, pages
        return text_mean, fused_mean, record


def _restore(path, items, expected, complete=False):
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != ["fused", "meta", "text"]:
            raise ValueError("Unexpected semantic archive")
        meta = json.loads(data["meta"].item())
        text, fused = data["text"], data["fused"]
    records = meta.pop("records")
    n = len(records)
    if (not 0 < n <= len(items) or (complete and n != len(items))
            or any(meta.get(k) != v for k, v in expected.items())):
        raise ValueError("Incompatible semantic checkpoint")
    for key, matrix in (("text", text), ("fused", fused)):
        if (matrix.dtype != np.float32 or matrix.shape != (n, meta["width"])
                or not np.isfinite(matrix).all() or np.any(~np.any(matrix, axis=1))):
            raise ValueError("Invalid semantic matrix")
        for i, r in enumerate(records):
            if (r["index"] != i or r["image_sha256"] != items[i]["image_sha256"]
                    or r[key+"_tokens"] <= 0 or r[key+"_sha256"] != array_digest(matrix[i])):
                raise ValueError(f"Misaligned {key} vector at {i}")
    return text, fused, meta, records


def _save(path, meta, records, text, fused):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, meta=json.dumps(dict(meta, records=records), allow_nan=False),
                            text=np.stack(text), fused=np.stack(fused))
    tmp.replace(path)


def load_semantic(root):
    """Local audit against the independently captured question directory and history."""
    root = Path(root)
    items, pack = read_pack(root/"inputs.zip")
    path = root/"semantic.npz"
    with np.load(root/"signals.npz", allow_pickle=False) as data:
        previous = json.loads(data["meta"].item())
        expected = {k: previous[k] for k in ("gpu", "torch", "transformers", "config")}
        expected.update(model=MODEL, pack=pack, pooling=POOL)
        if previous["pack"] != pack or previous["model"] != MODEL or len(previous["records"]) != 64:
            raise ValueError("Unexpected directory archive")
        text, fused, meta, records = _restore(path, items, expected, complete=True)
        for i, r in enumerate(records):
            old = previous["records"][i]
            if (old["index"] != i or old["image_sha256"] != r["image_sha256"]
                    or old["history"] != r["history"] or r["scores"] != array_digest(data[f"q{i}"])):
                raise ValueError(f"Directory or history mismatch at {i}")
    return text, fused, dict(meta={k: meta[k] for k in (*expected, "width")},
                             semantic_sha256=digest(path.read_bytes()), matched=len(records),
                             boundary_whitespace=sum(bool(r["boundary_whitespace"]) for r in records))


def run(args):
    import torch
    import transformers
    from experiments.ch4.probe import (
        MultiTurnSessionRunner, load_frozen_ch3_config, load_qwen_vl_backbone,
    )

    items, pack = read_pack(args.pack)
    if args.model.name != MODEL or args.out.suffix != ".npz":
        raise ValueError("Expected the pilot model and a .npz output")
    cfg, _ = load_frozen_ch3_config(CONFIG, tier="standard")
    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 256*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    runner = MultiTurnSessionRunner(model, processor)
    meta = dict(model=MODEL, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                transformers=transformers.__version__, config=digest(CONFIG.read_bytes().replace(b"\r\n", b"\n")),
                pack=pack, pooling=POOL, width=runner.adapter.meta.hidden_size)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    text, fused, records = [], [], []
    if args.out.exists():
        x, y, _, records = _restore(args.out, items, meta)
        text, fused = list(x), list(y)
    print(meta, "resume", len(records), flush=True)
    with zipfile.ZipFile(args.pack) as inputs:
        for q in items[len(records):]:
            with Image.open(io.BytesIO(inputs.read(q["image_sha256"]))) as image:
                x, y, record = collect(runner, cfg, image.convert("RGB"), q)
            text.append(x)
            fused.append(y)
            records.append(record)
            if len(records) == 1 or len(records) % 4 == 0:
                _save(args.out, meta, records, text, fused)
                print(len(records), "questions", flush=True)
    _restore(args.out, items, meta, complete=True)
    print("Complete SHA256", digest(args.out.read_bytes()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
