"""Prepare a blind input pack, run five paired capacities, then join references locally."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

from PIL import Image


ROOT = Path("outputs/raw/budget")
PACK_SHA256 = "e37736034639d3b9df002a682ee104908563fee898bd553587ff2e47346129a5"
MANIFESTS = (
    ("ChartQA_train_pilot.jsonl", "4f81198763d8f9b7c17a50f9e68551bea9ca415ce75c4cd88317b567d17bff43"),
    ("additional/manifest.jsonl", "9c3c0488242a7b435e5dd79c95b519eba97ef6e943d9527d0a82dd839558196a"),
)
# Manual operation labels fixed before inference, positional in the pinned ChartQA manifest.
CHART_TASKS = (["read", "trend"] * 3 + ["trend", "complex"] + ["read", "trend"] * 3
               + ["complex", "trend"] + ["read", "complex"] * 8)
LANES = ("R083", "R20", "R30", "R50", "F")
MODEL = "Qwen3-VL-4B-Thinking"
PUBLIC_KEYS = ("index", "image_sha256", "question")
ENV_KEYS = ("model", "gpu", "pytorch", "transformers")
RAW_KEYS = set(PUBLIC_KEYS + ENV_KEYS) | {
    "pack_sha256", "seed", "short_answer", "limit", "history", "results", "k", "visual",
    "pages", "anchors", "k_by_label", "layout", "peak_bytes", "elapsed_s",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def read_sources(root):
    rows, images = [], {}
    for filename, expected in MANIFESTS:
        path = root / filename
        data = path.read_bytes()
        if digest(data) != expected:
            raise ValueError(f"Unexpected manifest or order: {filename}")
        for line in data.decode("utf8").splitlines():
            r = json.loads(line)
            chart = r["dataset"] == "ChartQA"
            img = root/"charts"/r["image_id"] if chart else path.parent/r["image_path"]
            blob = img.read_bytes()
            with Image.open(io.BytesIO(blob)) as image:
                image.load()
            sha = digest(blob)
            if (sha in images or sha != r.get("image_sha256", sha)
                    or len(r["questions"]) != 2 or r["split"] != "train"):
                raise ValueError("Image identity, train split or pair mismatch")
            images[sha] = blob
            for q in r["questions"]:
                i = len(rows)
                form = {"text": "short_text", "numeric": "numeric_or_year"}.get(
                    q["answer_form"], q["answer_form"])
                rows.append(dict(index=i, image_sha256=sha, question=q["question"],
                                 dataset=r["dataset"], image_id=r["image_id"], source=r["source"],
                                 task=CHART_TASKS[i] if chart else q["type"], answer_form=form,
                                 answer=str(q["reference"]), answers=q.get("answers", [])))
    return rows, images


def prepare(root):
    rows, images = read_sources(root)
    inputs = [{k: row[k] for k in PUBLIC_KEYS} for row in rows]
    # Fixed timestamps keep the input pack reproducible across machines.
    dest = root/"inputs.zip"
    tmp = dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        z.writestr(zipfile.ZipInfo("inputs.json"), json.dumps(inputs).encode())
        for sha, data in images.items():
            z.writestr(zipfile.ZipInfo(sha), data)
    checked, pack = read_pack(tmp)
    if inputs != checked:
        raise ValueError("Input round trip failed")
    tmp.replace(dest)
    atomic_json(root/"references.json", dict(pack_sha256=pack, rows=rows))
    print(len(images), "images,", len(rows), "questions, SHA256", pack)


def read_pack(path):
    pack = digest(path.read_bytes())
    if PACK_SHA256 and pack != PACK_SHA256:
        raise ValueError("Unexpected blind pack SHA256")
    with zipfile.ZipFile(path) as z:
        items = json.loads(z.read("inputs.json"))
        seen = set()
        if len(items) != 64 or len(z.namelist()) != 33:
            raise ValueError("Unexpected pack size")
        for i, q in enumerate(items):
            sha = q["image_sha256"]
            if (set(q) != set(PUBLIC_KEYS) or q["index"] != i or not q["question"].strip()
                    or (i % 2 == 0 and (sha in seen or digest(z.read(sha)) != sha))
                    or (i % 2 and (sha != items[i-1]["image_sha256"]
                                   or q["question"].strip().lower() == items[i-1]["question"].strip().lower()))):
                raise ValueError(f"Invalid blind input {i}")
            seen.add(sha)
    return items, pack


def check(row, q, pack, short, limit, grouped=False):
    expected = dict(q, pack_sha256=pack, seed=42 + q["index"], short_answer=short,
                    limit=limit, model=MODEL)
    if (set(row) - {"grouped_sdpa"} != RAW_KEYS or row.get("grouped_sdpa", False) is not grouped
            or any(row.get(k) != v for k, v in expected.items())
            or tuple(row["results"]) != LANES or not row["history"]
            or any(not x["tokens"] or len(x["tokens"]) > limit
                   or not x["eos"] and len(x["tokens"]) != limit for x in row["results"].values())):
        raise ValueError(f"Incompatible record {q['index']}")


def run(args):
    import torch
    import transformers
    from experiments.ch4.paired_decode import (
        MultiTurnSessionRunner, budget_probe, load_frozen_ch3_config, load_qwen_vl_backbone,
    )

    items, pack = read_pack(args.pack)
    if not 0 <= args.start < args.stop <= len(items) or args.limit < 1 or args.model.name != MODEL:
        raise ValueError("Invalid question range, model or generation length")
    args.out.mkdir(exist_ok=True, parents=True)
    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 256*28**2, 1024*28**2)
    runner = MultiTurnSessionRunner(model, processor)
    cfg, _ = load_frozen_ch3_config(Path("configs/frozen_ch3.yaml"), tier="standard")
    meta = dict(pack_sha256=pack, model=MODEL, gpu=torch.cuda.get_device_name(),
                pytorch=str(torch.__version__), transformers=transformers.__version__)
    print(meta, flush=True)
    with zipfile.ZipFile(args.pack) as z:
        for q in items[args.start:args.stop]:
            i = q["index"]
            out = args.out/f"{i:03d}.json"
            if out.exists():
                existing = json.loads(out.read_text(encoding="utf8"))
                check(existing, q, pack, args.short, args.limit, args.grouped_sdpa)
                if any(existing[k] != v for k, v in meta.items()):
                    raise ValueError("Resume environment changed")
                continue
            image = Image.open(io.BytesIO(z.read(q["image_sha256"]))).convert("RGB")
            inputs = (runner, cfg, image, q["question"], 42+i)
            if args.calibrate:
                # Always compare the natural prompt so the check spans refreshes even in a short run.
                eager = budget_probe(*inputs, 45, graph=False, grouped_sdpa=args.grouped_sdpa)
                graph = budget_probe(*inputs, 45, grouped_sdpa=args.grouped_sdpa)
                if graph != eager:
                    raise ValueError("Graph replay differs from eager at calibration")
                print("Eager = graph", i, graph["k_by_label"], flush=True)
                args.calibrate = False
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            row = budget_probe(*inputs, args.limit, short_answer=args.short, grouped_sdpa=args.grouped_sdpa)
            row.update(q, **meta, peak_bytes=torch.cuda.max_memory_allocated(),
                       elapsed_s=time.monotonic()-start)
            check(row, q, pack, args.short, args.limit, args.grouped_sdpa)
            atomic_json(out, row)
            print(i, round(row["elapsed_s"], 1), [len(x["tokens"]) for x in row["results"].values()],
                  round(row["peak_bytes"]/2**30, 2), flush=True)


def join(root, raw, out, count):
    refs = json.loads((root/"references.json").read_text(encoding="utf8"))
    items, pack = read_pack(root/"inputs.zip")
    original, _ = read_sources(root)
    if (pack != refs["pack_sha256"] or refs["rows"] != original or len(original) != len(items)
            or not 2 <= count <= len(items) or count % 2 or out.resolve() == raw.resolve()):
        raise ValueError("Invalid references, count or output directory")
    out.mkdir(exist_ok=True, parents=True)
    for i in range(count):
        name = f"{i:03d}.json"
        r = json.loads((raw/name).read_text(encoding="utf8"))
        ref = refs["rows"][i]
        if i == 0:
            protocol = (r["short_answer"], r["limit"], r.get("grouped_sdpa", False))
            env = {k: r[k] for k in ENV_KEYS}
        check(r, items[i], pack, *protocol)
        if (any(ref[k] != v for k, v in items[i].items())
                or any(r[k] != v for k, v in env.items())):
            raise ValueError("Question or execution environment mismatch")
        atomic_json(out/name, {**r, **ref})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    sub.add_parser("prepare").add_argument("--root", type=Path, default=ROOT)
    a = sub.add_parser("run")
    a.add_argument("--pack", type=Path, required=True)
    a.add_argument("--model", type=Path, default=Path("/content")/MODEL)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--stop", type=int, default=64)
    a.add_argument("--limit", type=int, default=8192)
    a.add_argument("--short", action="store_true")
    a.add_argument("--calibrate", action="store_true")
    a.add_argument("--grouped-sdpa", action="store_true",
                   help="Decode with shared KV heads using noncausal SDPA over grouped query rows")
    j = sub.add_parser("join")
    j.add_argument("--root", type=Path, default=ROOT)
    j.add_argument("--raw", type=Path, required=True)
    j.add_argument("--out", type=Path, required=True)
    j.add_argument("--count", type=int, default=64)
    args = p.parse_args()
    if args.op == "prepare":
        prepare(args.root)
    elif args.op == "run":
        run(args)
    else:
        join(args.root, args.raw, args.out, args.count)


if __name__ == "__main__":
    main()
