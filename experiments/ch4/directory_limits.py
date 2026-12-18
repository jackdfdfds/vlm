"""Blind, resumable TabMWP length and prompt controls on the frozen 7B runner.

Prepare and collect locally. Only run needs CUDA. No answers, prior token IDs,
model predictions or scoring code are required on the GPU.
"""
import argparse
import base64
from collections import Counter
from copy import deepcopy
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile

from PIL import Image

from experiments.ch4 import natural_probe as probe
from experiments.ch4.budget_pilot import ROOT, atomic_json, digest
from experiments.ch4.budget_report import _unique
from experiments.ch4.natural_pack import read_shard


BASE = ROOT/"natural_v1"
KEYS = {split: [f"{split}-{i+1:02d}" for i in range(n)] for split, n in (("train", 6), ("dev", 3))}
ALL = KEYS["train"] + KEYS["dev"]
LIMITS = (64, 128, 256)
LABELS = probe.LABELS
LEGACY_SUFFIX = probe.p.SUFFIX
NUMBER_SUFFIX = ("\nReturn only the final numerical answer as a single number. "
                 "Do not include units, words, calculations, or explanations.")
SUFFIX = {"legacy": LEGACY_SUFFIX, "number": NUMBER_SUFFIX}
PROTOCOLS = tuple(SUFFIX)
RUNTIME = dict(gpu="NVIDIA L4", pytorch="2.14.1+cu130", transformers="5.27.1")
REPORT_SHA = "8001a0ea83dad27c96688eb2ef91864350877e6f7a7685f3b2f3791e74a529cf"
COSTS = ("k", "pcie_bytes", "live_visual_kv_mb")


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def schedule(q, old):
    """No gold or correctness selection. Extend only existing censored trajectories."""
    return dict(index=q["index"], legacy=[l for l in LABELS if old["results"][l]["truncated"]])


def source(key, base):
    """Local only. Verify every original JSON/NPZ pair against the published joint seal."""
    from experiments.ch4 import natural_score as ns

    if key not in ALL:
        raise ValueError("Out-of-scope pack")
    split = key.split("-")[0]
    report = (ns.OUT/"natural_ablation.json").read_bytes().replace(b"\r\n", b"\n")
    if digest(report) != REPORT_SHA:
        raise ValueError("Changed source report")
    evidence = json.loads(report, object_pairs_hook=_unique)["locked"]["evidence"][split][key]
    sha = evidence["pack_sha256"]
    questions = read_shard(base/f"upload/{split}/{key}.zip", sha)
    chosen = {r["index"] for r in ns.references(split, base)
              if r["uid"].startswith(key+"-") and r["dataset"] == "TabMWP"}
    if chosen != singleton_ids(questions):
        raise ValueError("Unexpected table selection")
    raw, hashes, jobs = {}, [], []
    meta = dict(probe.static_meta(sha), **RUNTIME)
    for q in questions:
        i = q["index"]
        path = base/"run"/key/f"{i:03d}.json"
        blob = path.read_bytes()
        hashes.append([digest(blob), digest(path.with_suffix(".npz").read_bytes())])
        if i in chosen:
            old = json.loads(blob, object_pairs_hook=_unique)
            probe.check(old, q, meta)
            ns.verify_cost(old)
            raw[i] = old
            jobs.append(schedule(q, old))
    if digest(json.dumps(hashes).encode()) != evidence["runs_sha256"]:
        raise ValueError(f"Prior run changed on {key}")
    return dict(pack_sha256=sha, jobs=jobs), raw


def singleton_ids(questions):
    counts = Counter(q["image_sha256"] for q in questions)
    return {q["index"] for q in questions if counts[q["image_sha256"]] == 1}


def prepare(base=BASE):
    jobs = {key: source(key, base)[0] for key in ALL}
    path = base/"limits/jobs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encode(jobs)
    if path.exists() and path.read_bytes() != data:
        raise ValueError("Incompatible job file")
    path.write_bytes(data)
    count = sum(len(j["legacy"]) for v in jobs.values() for j in v["jobs"])
    print(path, digest(data), "legacy extensions", count, "number", len(ALL)*20*len(LABELS))


def read_jobs(blob, sha):
    if digest(blob) != sha:
        raise ValueError("Wrong jobs digest")
    jobs = json.loads(blob, object_pairs_hook=_unique)
    if set(jobs) != set(ALL):
        raise ValueError("Unexpected split or missing shard")
    for block in jobs.values():
        if set(block) != {"pack_sha256", "jobs"} or len(block["jobs"]) != 20:
            raise ValueError("Malformed blind job file")
        for j in block["jobs"]:
            if (set(j) != {"index", "legacy"} or type(j["index"]) is not int
                    or not 0 <= j["index"] < 100 or not isinstance(j["legacy"], list)
                    or j["legacy"] != [l for l in LABELS if l in j["legacy"]]):
                raise ValueError("Wrong index, repeated lane or unexpected job field")
    return jobs


def header(key, block, job, sha):
    work = [f"legacy.{l}" for l in job["legacy"]] + [f"number.{l}" for l in LABELS]
    random.Random(f"tab-limits:{block['pack_sha256']}:{job['index']}").shuffle(work)
    return dict(key=key, index=job["index"], pack_sha256=block["pack_sha256"], jobs_sha256=sha,
                script=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
                model=probe.p.MODEL, revision=probe.p.REVISION, config=probe.p.CONFIG_SHA,
                prompt=probe.p.PROMPT, suffix=SUFFIX, limits=list(LIMITS), order=work, **RUNTIME)


def prefixes(tokenizer, ids):
    # Never truncate decoded characters or reconstruct a prefix by splitting whitespace.
    return {str(n): tokenizer.decode(ids[:n], skip_special_tokens=True) for n in LIMITS}


def check_lane(lane, protocol, tokenizer=None):
    ids = lane["tokens"]
    texts = lane["prefixes"]
    if (not isinstance(ids, list) or len(ids) > LIMITS[-1]
            or any(type(i) is not int or i < 0 for i in ids)
            or type(lane["generated_tokens"]) is not int
            or lane["generated_tokens"] != min(len(ids)+1, LIMITS[-1])
            or (protocol == "legacy" and len(ids) < LIMITS[0])
            or len(lane["history"]) != 1 or set(texts) != set(map(str, LIMITS))
            or any(not isinstance(v, str) for v in texts.values())
            or any(texts[str(n)] != texts[str(LIMITS[-1])] for n in LIMITS if len(ids) <= n)
            or (tokenizer is not None and texts != prefixes(tokenizer, ids))):
        raise ValueError("Invalid generation or token boundary")


def check(raw, meta, *, complete=True, tokenizer=None):
    todo = meta["order"]
    if (raw["header"] != meta or list(raw["lanes"]) != todo[:len(raw["lanes"])]
            or (complete and len(raw["lanes"]) != len(todo))):
        raise ValueError("Stale, out-of-order or incomplete checkpoint")
    for task, lane in raw["lanes"].items():
        check_lane(lane, task.split(".")[0], tokenizer)


def generate(runner, cfg, shelf, full, picture, text, protocol, label):
    from vlm_shelf.engine.session_runner import TurnInput

    policy = full() if label == "F" else shelf(config=deepcopy(cfg))
    policy.rate = None if label == "F" else probe.RATES[label]
    turns = [TurnInput(probe.p.PROMPT, new_images=[picture]),
             TurnInput(text+SUFFIX[protocol], metadata={"raw_question": text})]
    first, second = runner.run_session(policy, turns, max_new_tokens=LIMITS[-1]).turns
    profile, ids = second.profile, second.generated_token_ids
    texts = prefixes(runner.tokenizer, ids)
    if texts[str(LIMITS[-1])].strip() != second.prediction:
        raise ValueError("Different tokenizer or EOS handling")
    k = None  # Resident full has no selection. Restore equivalent K locally.
    if label != "F":
        m = policy.memory
        k = probe.widths(m.total_visual_tokens, m.total_anchor_tokens, m.directories[0].num_pages)[label]
        if (profile.active_visual_pages != k or any(
                m.diagnostics.last_selected_page_tensors[i].shape[-1] != k for i in range(4))):
            raise ValueError("Mismatched routing geometry")
    return dict(history=first.generated_token_ids, tokens=ids, prefixes=texts,
                generated_tokens=profile.generated_tokens, k=k, pcie_bytes=policy.last_pcie_bytes,
                live_visual_kv_mb=policy.get_memory_stats()["live_visual_kv_mb"])


def resume(path, meta, tokenizer, infer):
    raw = (json.loads(path.read_bytes(), object_pairs_hook=_unique) if path.exists()
           else dict(header=meta, lanes={}))
    check(raw, meta, complete=False, tokenizer=tokenizer)
    for task in meta["order"][len(raw["lanes"]):]:
        protocol, label = task.split(".")
        lane = infer(protocol, label)
        check_lane(lane, protocol, tokenizer)
        raw["lanes"][task] = lane
        atomic_json(path, raw)
    return len(raw["lanes"])


def run(args):
    import torch
    import transformers
    from experiments.ch3.common import load_qwen_vl_backbone
    from vlm_shelf.config import load_frozen_ch3_config

    jobs = read_jobs(args.jobs.read_bytes(), args.sha)
    runtime = dict(gpu=torch.cuda.get_device_name(), pytorch=str(torch.__version__),
                   transformers=transformers.__version__)
    if (runtime != RUNTIME or args.model.name != probe.p.MODEL or not 0 <= args.start < args.stop <= 20
            or digest(probe.p.CONFIG.read_bytes().replace(b"\r\n", b"\n")) != probe.p.CONFIG_SHA):
        raise ValueError(f"Wrong runtime {runtime}, model, range or config")
    cfg, _ = load_frozen_ch3_config(probe.p.CONFIG, tier="standard")
    cls, shelf, full = probe.p.components()
    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 128*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    runner = cls(model, processor)
    with torch.inference_mode():
        for key in args.keys:
            block = jobs[key]
            pack = args.packs/(key+".zip")
            questions = read_shard(pack, block["pack_sha256"])
            if [j["index"] for j in block["jobs"]] != sorted(singleton_ids(questions)):
                raise ValueError("Mismatch between work list and blind pack")
            folder = args.out/key
            folder.mkdir(parents=True, exist_ok=True)
            with ZipFile(pack) as archive:
                for pos in range(args.start, args.stop):
                    job = block["jobs"][pos]
                    i = job["index"]
                    q = questions[i]
                    with Image.open(io.BytesIO(archive.read(q["image_sha256"]))) as im:
                        picture = im.convert("RGB")
                    meta = header(key, block, job, args.sha)
                    count = resume(folder/f"{i:03d}.json", meta, runner.tokenizer,
                                   lambda mode, l: generate(runner, cfg, shelf, full, picture,
                                                            q["question"], mode, l))
                    print("Complete", key, pos+1, i, count, flush=True)
            if args.start == 0 and args.stop == 20:
                print("DONE", key, flush=True)


def reconstruct(raw, old, meta):
    """Validate nesting, including token-by-token legacy agreement at the old limit."""
    check(raw, meta)
    results = {mode: {cap: {} for cap in LIMITS} for mode in PROTOCOLS}
    for mode in PROTOCOLS:
        for label in LABELS:
            orig = old["results"][label]
            new = raw["lanes"].get(f"{mode}.{label}")
            if new is None:
                if mode != "legacy" or orig["truncated"]:
                    raise ValueError("Missing censored trajectory")
            elif (new["history"] != orig["history"]
                  or new["k"] != (None if label == "F" else orig["k"])
                  or any(new[k] != orig[k] for k in COSTS[1:])):
                raise ValueError("Changed first reply, pages, bytes or KV")
            for cap in LIMITS:
                ids = (new if new is not None else orig)["tokens"][:cap]
                pred = new["prefixes"][str(cap)].strip() if new is not None else orig["prediction"]
                lane = dict(tokens=ids, prediction=pred, truncated=len(ids) == cap,
                            generated_tokens=min(len(ids)+1, cap), **{k: orig[k] for k in COSTS})
                if mode == "legacy" and cap == 64 and any(v != orig[k] for k, v in lane.items()):
                    raise ValueError(f"Legacy prefix mismatch for {meta['key']} {meta['index']} {label}")
                results[mode][cap][label] = lane
    return dict(uid=f"{meta['key']}-{meta['index']:03d}", image_sha256=old["image_sha256"], results=results)


def verified_block(key, base):
    if key not in ALL:
        raise ValueError("Out-of-scope pack")
    blob = (base/"limits/jobs.json").read_bytes()
    sha = digest(blob)
    block = read_jobs(blob, sha)[key]
    rebuilt, old = source(key, base)
    if block != rebuilt:
        raise ValueError("Changed or incomplete work list")
    items = {f"{j['index']:03d}.json": (old[j["index"]], header(key, block, j, sha))
             for j in block["jobs"]}
    return sha, items


def collect(key, path, sha, base=BASE):
    data = path.read_bytes()
    if path.suffix == ".b64":
        data = base64.b64decode(data.strip(), validate=True)
    if digest(data) != sha:
        raise ValueError("Changed export")
    _, items = verified_block(key, base)
    folder = base/"limits/run"/key
    pending = {}
    with ZipFile(io.BytesIO(data)) as z:
        if sorted(z.namelist()) != sorted(items) or any(p.file_size > 2**20 for p in z.infolist()):
            raise ValueError("Unexpected files")
        for name, (old, meta) in items.items():
            blob = z.read(name)
            raw = json.loads(blob, object_pairs_hook=_unique)
            reconstruct(raw, old, meta)
            dest = folder/name
            if dest.exists() and dest.read_bytes() != blob:
                raise ValueError("Conflicting checkpoint")
            if not dest.exists():
                pending[dest] = blob
    folder.mkdir(parents=True, exist_ok=True)
    for path, blob in pending.items():
        # Write original Linux bytes so a later re-import is byte-identical on Windows.
        tmp = path.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(path)
    print("Verified", key, len(items), "tables,", len(pending), "new")


def load(split, base=BASE):
    if split not in KEYS:
        raise ValueError("Train/dev only")
    rows, stamps = [], []
    for key in KEYS[split]:
        sha, items = verified_block(key, base)
        folder = base/"limits/run"/key
        if sorted(p.name for p in folder.iterdir()) != sorted(items):
            raise ValueError("Missing or extra result")
        for name, (old, meta) in items.items():
            blob = (folder/name).read_bytes()
            row = reconstruct(json.loads(blob, object_pairs_hook=_unique), old, meta)
            rows.append(row)
            stamps.append([row["uid"], digest(encode(old)), digest(blob)])
    return rows, dict(jobs_sha256=sha, outputs=digest(encode(stamps)), script=meta["script"],
                      legacy_report_sha256=REPORT_SHA, runtime=RUNTIME)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    r = commands.add_parser("run")
    r.add_argument("--jobs", type=Path, required=True)
    r.add_argument("--sha", required=True)
    r.add_argument("--packs", type=Path, default=Path("."))
    r.add_argument("--model", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--keys", nargs="+", choices=ALL, default=ALL)
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--stop", type=int, default=20)
    c = commands.add_parser("collect")
    c.add_argument("key", choices=ALL)
    c.add_argument("path", type=Path)
    c.add_argument("--sha", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "run":
        run(args)
    else:
        collect(args.key, args.path, args.sha)
