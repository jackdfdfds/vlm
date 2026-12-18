"""Blind, seven-lane generation for the frozen natural-question evaluation."""
import argparse
import base64
from copy import deepcopy
import io
import json
import math
from pathlib import Path
from time import monotonic, sleep
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from experiments.ch4 import directory_limits as limits
from experiments.ch4.budget_pilot import atomic_json, digest
from experiments.ch4.budget_report import _unique
from experiments.ch4.natural_pack import read_shard

probe = limits.probe
p = probe.p
LABELS = probe.LABELS


def header(sha, number):
    meta = probe.static_meta(sha)
    meta.update(suffix=limits.NUMBER_SUFFIX if number else p.SUFFIX,
                protocol="number_64" if number else "legacy_64",
                script=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")))
    return meta


def validate_scores(s, pages):
    if (s.shape != (4, pages) or s.dtype != np.float32 or not np.isfinite(s).all()
            or s.min() < 0 or (s.sum(1) <= 0).any()):
        raise ValueError("Expected first-group preselection scores [4, pages]")
    return digest(s.tobytes())


def descriptors(scores, raw):
    """Same operations as instruct_report.directory_stats, without sklearn on the GPU."""
    pages = raw["pages"]
    validate_scores(scores, pages)
    s = np.asarray(scores, dtype=float)
    mass = s.sum(-1)
    prob = s/np.maximum(mass[:, None], 1e-30)
    top = np.sort(prob, axis=-1)[:, ::-1]
    entropy = -(prob*np.log(np.maximum(prob, 1e-30))).sum(-1)/np.log(pages)
    stats = [mass, entropy, top[:, 0]*pages, top[:, :3].sum(1)]
    stats.extend(top[:, :raw["results"][label]["k"]].sum(1) for label in LABELS[:4])
    stats.extend(np.quantile(prob*pages, [.5, .9, .99], axis=-1))
    return np.stack(stats, axis=1).mean(0)


def read_features(path, blob, raw):
    with np.load(path, allow_pickle=False) as f:
        if sorted(f.files) != ["directory", "raw_sha", "scores"] or f["raw_sha"].item() != digest(blob):
            raise ValueError("Changed prediction record")
        scores, directory = f["scores"], f["directory"]
    stamp = validate_scores(scores, raw["pages"])
    if (raw["score_sha256"] != {label: stamp for label in probe.RATES}
            or directory.shape != (11,) or not np.isfinite(directory).all()
            or not np.allclose(directory, descriptors(scores, raw), rtol=1e-12, atol=1e-14)):
        raise ValueError("Scores differ across routed lanes or invalid descriptor")
    return scores, directory


def check(raw, q, sha, number):
    probe.check(raw, q, header(sha, number))
    if set(raw["score_sha256"]) != set(probe.RATES) or len(set(raw["score_sha256"].values())) != 1:
        raise ValueError("Budget-dependent directory scores")
    for name, lane in raw["results"].items():
        if (not isinstance(lane["prediction"], str) or type(lane["truncated"]) is not bool
                or any(type(t) is not int or t < 0 for t in lane["history"]+lane["tokens"])
                or any(not math.isfinite(lane[k]) or lane[k] < 0 for k in
                       ("ttft_ms", "decode_ms", "routing_ms", "e2e_ms", "gpu_directory_mb"))):
            raise ValueError("Malformed generation")
        directory = 0 if name == "F" else raw["pages"]*6208
        kv = (2*raw["visual"]+26*(raw["anchors"]+4*lane["k"]))*2048+directory
        if lane["gpu_directory_mb"]*2**20 != directory or lane["live_visual_kv_mb"]*2**20 != kv:
            raise ValueError("Inconsistent physical allocation")


def generate(runner, cfg, shelf, full, image, q, suffix, label):
    """Mirror instruct_probe.session, with a per-question suffix and a read-only score snapshot."""
    from vlm_shelf.engine.session_runner import TurnInput

    policy = full() if label == "F" else shelf(config=deepcopy(cfg))
    policy.rate = None if label == "F" else probe.RATES[label]
    turns = [TurnInput(p.PROMPT, new_images=[image]),
             TurnInput(q+suffix, metadata={"raw_question": q})]
    first, second = runner.run_session(policy, turns, max_new_tokens=p.LIMIT).turns
    profile = second.profile
    geom, scores = None, None
    if label != "F":
        m = policy.memory
        geom = [m.total_visual_tokens, m.total_anchor_tokens, m.directories[0].num_pages]
        widths = [int(m.diagnostics.last_selected_page_tensors[i].shape[-1]) for i in range(4)]
        k = probe.widths(*geom)[label]
        first_group = m._group_decisions[0]
        if (widths != [k]*4 or m.shallow_layers != 2 or m.num_kv_heads != 4
                or profile.active_visual_pages != k or profile.total_shelf_pages != geom[-1]
                or m.entry_to_group_idx[2] != 0 or first_group.nominal_k_pages != k):
            raise ValueError("Unexpected 7B routing geometry")
        # This is the full tensor used before the first Top-K. No selected pages or later groups.
        scores = first_group.kv_group_scores[0].float().cpu().numpy()
    stats = policy.get_memory_stats()
    lane = dict(history=first.generated_token_ids, first_reply=first.prediction,
                prediction=second.prediction, tokens=second.generated_token_ids,
                truncated=len(second.generated_token_ids) == p.LIMIT,
                generated_tokens=profile.generated_tokens, k=profile.active_visual_pages,
                ttft_ms=profile.prefill_ms, decode_ms=profile.decode_ms,
                routing_ms=profile.routing_ms, e2e_ms=policy.elapsed, pcie_bytes=policy.last_pcie_bytes,
                live_visual_kv_mb=stats["live_visual_kv_mb"], gpu_directory_mb=stats["gpu_directory_mb"])
    return geom, lane, scores


def resume(path, q, sha, number, runtime, infer):
    """Publish the JSON last. The lane journal survives interrupted pair publication."""
    feature = path.with_suffix(".npz")
    if path.exists():
        blob = path.read_bytes()
        raw = json.loads(blob, object_pairs_hook=_unique)
        check(raw, q, sha, number)
        read_features(feature, blob, raw)
        return 0
    journal = path.with_suffix(".state")
    seq = probe.order(sha, q["index"])
    meta = dict(**header(sha, number), **runtime, **q, order=seq)
    work = dict(header=meta, geom=None, scores=None, hashes={}, lanes={})
    if journal.exists():
        record = json.loads(journal.read_bytes(), object_pairs_hook=_unique)
        work = record["work"]
        if (digest(limits.encode(work)) != record["stamp"] or work["header"] != meta
                or list(work["lanes"]) != seq[:len(work["lanes"])]):
            raise ValueError("Incompatible or damaged lane checkpoint")
    count = 0
    for label in seq[len(work["lanes"]):]:
        geom, lane, scores = infer(meta["suffix"], label)
        if label != "F":
            stamp = validate_scores(scores, geom[-1])
            encoded = base64.b64encode(scores.tobytes()).decode("ascii")
            if work["geom"] is None:
                work.update(geom=geom, scores=encoded)
            if work["geom"] != geom or work["scores"] != encoded:
                raise ValueError(f"First-group inputs changed on lane {label}")
            work["hashes"][label] = stamp
        elif geom is not None or scores is not None:
            raise ValueError("Full resident must not supply directory features")
        work["lanes"][label] = lane
        atomic_json(journal, dict(work=work, stamp=digest(limits.encode(work))))
        count += 1
    n, a, pages = work["geom"]
    work["lanes"]["F"]["k"] = pages
    raw = dict(**meta, visual=n, anchors=a, pages=pages, score_sha256=work["hashes"],
               results={label: work["lanes"][label] for label in LABELS})
    check(raw, q, sha, number)
    scores = np.frombuffer(base64.b64decode(work["scores"], validate=True), np.float32).reshape(4, pages)
    blob = (json.dumps(raw, ensure_ascii=False, allow_nan=False)+"\n").encode()
    temp = path.with_suffix(".part")
    with temp.open("wb") as out:
        np.savez_compressed(out, raw_sha=digest(blob), scores=scores, directory=descriptors(scores, raw))
    read_features(temp, blob, raw)
    temp.replace(feature)
    temp.write_bytes(blob)
    temp.replace(path)
    journal.unlink()
    return count


def export(folder, start, stop):
    name = folder.name if (start, stop) == (0, 100) else f"{folder.name}_{start}_{stop}"
    archive = folder.parent/f"{name}.zip"
    tmp = archive.with_suffix(".part")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for i in range(start, stop):
            for ext in ("json", "npz"):
                entry = f"{i:03d}.{ext}"
                z.writestr(entry, (folder/entry).read_bytes())
    tmp.replace(archive)
    print("Export", archive, digest(archive.read_bytes()), archive.stat().st_size, flush=True)


def run(args):
    import torch
    import transformers
    from experiments.ch3.common import load_qwen_vl_backbone
    from vlm_shelf.config import load_frozen_ch3_config

    if (args.model.name != p.MODEL or not 0 <= args.start < args.stop <= 100
            or len(args.pack) != len(args.sha) or len({v.stem for v in args.pack}) != len(args.pack)
            or digest(p.CONFIG.read_bytes().replace(b"\r\n", b"\n")) != p.CONFIG_SHA):
        raise ValueError("Unexpected model, range, packs or frozen config")
    runtime = dict(gpu=torch.cuda.get_device_name(), pytorch=str(torch.__version__),
                   transformers=transformers.__version__)
    print("Runtime", runtime, "model", p.MODEL, p.REVISION, flush=True)
    cfg, _ = load_frozen_ch3_config(p.CONFIG, tier="standard")
    cls, shelf, full = p.components()
    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 128*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    runner = cls(model, processor)
    for pack, sha in zip(args.pack, args.sha, strict=True):
        deadline = monotonic()+args.wait_seconds
        while not pack.exists() and monotonic() < deadline:
            sleep(2)
        items = read_shard(pack, sha)
        tables = limits.singleton_ids(items)
        folder = args.out/pack.stem
        folder.mkdir(exist_ok=True, parents=True)
        chunk = args.start
        with ZipFile(pack) as z, torch.inference_mode():
            for q in items[args.start:args.stop]:
                i = q["index"]
                start = monotonic()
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
                print("Complete", pack.stem, i+1, "new", added, round(monotonic()-start, 3), "s", flush=True)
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
