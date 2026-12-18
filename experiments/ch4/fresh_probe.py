"""Blind fresh-v1 inference. Capture the layer-3 question mean before first routing."""
import argparse
import io
import json
from pathlib import Path
import re
from time import monotonic, sleep
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from experiments.ch4 import final_probe as fp
from experiments.ch4.budget_pilot import digest
from experiments.ch4.budget_report import _unique


SCRIPT = digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
EXTENSIONS = ("json", "npz", "early.npy")


def early_sha(x):
    if (not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.shape != (3584,)
            or not np.isfinite(x).all() or not x.any()):
        raise ValueError("Expected a finite, nonzero float32 shallow vector of length 3584")
    return digest(x.tobytes())


def read_early(path, raw):
    """Read a Path or open npy stream after fp.check and fp.read_features."""
    x = np.load(path, allow_pickle=False)
    stamp = early_sha(x)
    lanes = raw["results"]
    if (raw.get("fresh_script") != SCRIPT or tuple(lanes) != fp.LABELS
            or "early_sha256" in lanes["F"]
            or any(lanes[l].get("early_sha256") != stamp for l in fp.probe.RATES)):
        raise ValueError("Incompatible script or inconsistent shallow inputs across lanes")
    return x


def generate(runner, cfg, shelf, full, image, question, suffix, label):
    """Run the original two turns. The observer excludes user, suffix and assistant tokens."""
    if label == "F":
        return (*fp.generate(runner, cfg, shelf, full, image, question, suffix, label), None)
    # fp.generate creates the policy. Observe that exact instance without modifying its state.
    active = []
    saved = []

    def factory(**kwargs):
        policy = shelf(**kwargs)
        active.append(policy)
        return policy

    start = runner._user_start_ids.shape[1]
    count = runner._encode_text(question).shape[1]
    size = start + runner._encode_text(question+suffix).shape[1] + runner._assistant_start_ids.shape[1]

    def observe(module, inputs, output):
        if active[0].current_turn_idx == 1 and output.shape[1] == size:
            saved.append(output[0, start:start+count].float().mean(0).cpu().numpy())

    hook = runner.adapter.lm.layers[2].input_layernorm.register_forward_hook(observe)
    try:
        result = fp.generate(runner, cfg, factory, full, image, question, suffix, label)
    finally:
        hook.remove()
    if len(active) != 1 or len(saved) != 1:
        raise ValueError("Expected exactly one second-turn prefill")
    return (*result, saved[0])


def resume(path, q, sha, number, runtime, infer):
    """Commit the shallow vector before the corresponding final_probe lane journal entry."""
    feature = path.with_suffix(".early.npy")
    journal = path.with_suffix(".state")
    if not path.exists() and journal.exists():
        work = json.loads(journal.read_bytes(), object_pairs_hook=_unique)["work"]
        routed = [v for l, v in work["lanes"].items() if l != "F"]
        if routed:
            stamp = early_sha(np.load(feature, allow_pickle=False))
            if any(lane.get("early_sha256") != stamp for lane in routed):
                raise ValueError("Damaged shallow checkpoint")

    def bound(suffix, label):
        geom, lane, scores, early = infer(suffix, label)
        if label == "F":
            if early is not None:
                raise ValueError("Full resident lane must not supply a shallow vector")
        else:
            stamp = early_sha(early)
            if not feature.exists():
                temp = feature.with_suffix(".part")
                with temp.open("wb") as out:
                    np.save(out, early, allow_pickle=False)
                temp.replace(feature)
            if early_sha(np.load(feature, allow_pickle=False)) != stamp:
                raise ValueError(f"Shallow inputs changed on lane {label}")
            lane["early_sha256"] = stamp
        return geom, lane, scores

    meta = dict(**runtime, fresh_script=SCRIPT)
    added = fp.resume(path, q, sha, number, meta, bound)
    raw = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if any(raw[k] != v for k, v in meta.items()):
        raise ValueError("Generation runtime or script changed")
    read_early(feature, raw)
    return added


def export(folder, start, stop):
    name = folder.name if (start, stop) == (0, 100) else f"{folder.name}_{start}_{stop}"
    archive = folder.parent/f"{name}.zip"
    tmp = archive.with_suffix(".part")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for i in range(start, stop):
            for ext in EXTENSIONS:
                entry = f"{i:03d}.{ext}"
                z.writestr(entry, (folder/entry).read_bytes())
    tmp.replace(archive)
    print("Export", archive.as_posix(), digest(archive.read_bytes()), archive.stat().st_size, flush=True)


def run(args):
    import torch
    import transformers
    from experiments.ch3.common import load_qwen_vl_backbone
    from vlm_shelf.config import load_frozen_ch3_config

    p = fp.p
    if (args.model.name != p.MODEL or not 0 <= args.start < args.stop <= 100
            or len(args.pack) != len(args.sha) or len({v.stem for v in args.pack}) != len(args.pack)
            or any(not re.fullmatch(r"fresh-0[123]\.zip", v.name) for v in args.pack)
            or any(not re.fullmatch("[a-f0-9]{64}", v) for v in args.sha)
            or digest(p.CONFIG.read_bytes().replace(b"\r\n", b"\n")) != p.CONFIG_SHA):
        raise ValueError("Unexpected model, range, fresh packs or frozen config")
    runtime = dict(gpu=torch.cuda.get_device_name(), pytorch=str(torch.__version__),
                   transformers=transformers.__version__)
    print("Runtime", runtime, "model", p.MODEL, p.REVISION, "fresh_script", SCRIPT, flush=True)
    cfg, _ = load_frozen_ch3_config(p.CONFIG, tier="standard")
    cls, shelf, full = p.components()
    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 128*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    runner = cls(model, processor)
    for pack, sha in zip(args.pack, args.sha, strict=True):
        deadline = monotonic()+args.wait_seconds
        while not pack.exists() and monotonic() < deadline:
            sleep(2)
        items = fp.read_shard(pack, sha)
        tables = fp.limits.singleton_ids(items)
        folder = args.out/pack.stem
        folder.mkdir(exist_ok=True, parents=True)
        chunk = args.start
        with ZipFile(pack) as z, torch.inference_mode():
            for q in items[args.start:args.stop]:
                i = q["index"]
                started = monotonic()
                try:
                    with Image.open(io.BytesIO(z.read(q["image_sha256"]))) as im:
                        image = im.convert("RGB")

                    def infer(suffix, label):
                        return generate(runner, cfg, shelf, full, image, q["question"], suffix, label)

                    added = resume(folder/f"{i:03d}.json", q, sha, i in tables, runtime, infer)
                except Exception:
                    with (folder/"errors.log").open("a", encoding="utf8") as log:
                        print("Index", i, file=log)
                        traceback.print_exc(file=log)
                    raise
                print("Complete", pack.stem, i+1, "new", added, round(monotonic()-started, 3), "s", flush=True)
                if i+1-chunk == 10 or i+1 == args.stop:
                    export(folder, chunk, i+1)
                    chunk = i+1
        if (args.start, args.stop) == (0, 100):
            export(folder, 0, 100)
        print("DONE", pack.stem, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pack", "sha"):
        parser.add_argument("--"+arg, required=True, action="append", type=Path if arg == "pack" else str)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--wait-seconds", type=int, default=1800)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=100)
    run(parser.parse_args())
