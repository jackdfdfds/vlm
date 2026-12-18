"""Re-extract only TabMWP inputs under the frozen number-only prompt. No answer keys."""
import argparse
import base64
from copy import deepcopy
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from experiments.ch4 import directory_limits as limits
from experiments.ch4.budget_pilot import digest
from experiments.ch4.budget_report import _unique


CHECK = ("R20", "all_pages")
JOBS = "cbddabe7f224ad8dff82d57a14945abddf678d2a1e2cf306b6641b31012f82f7"
ROOT = limits.BASE/"unified"


def capture(runner, policy, question, picture, lane):
    """First-group scores and question span only. Decode one token to verify the prior run."""
    from vlm_shelf.engine.session_runner import TurnInput

    first = TurnInput(limits.probe.p.PROMPT, new_images=[picture])
    second = TurnInput(question+limits.NUMBER_SUFFIX, metadata={"raw_question": question})
    start = runner._user_start_ids.shape[1]
    count = runner._encode_text(question).shape[1]
    size = start + runner._encode_text(second.question).shape[1] + runner._assistant_start_ids.shape[1]
    saved = []

    def observe(module, inputs, output):
        if policy.current_turn_idx == 1 and output.shape[1] == size:
            saved.append(output[0, start:start+count].float().mean(0).cpu().numpy())

    hook = runner.adapter.lm.layers[2].input_layernorm.register_forward_hook(observe)
    try:
        turns = runner.run_session(policy, [first, second], max_new_tokens=1).turns
    finally:
        hook.remove()
    mem = policy.memory
    decision = mem._group_decisions[0]
    if (len(saved) != 1 or turns[0].generated_token_ids != lane["history"]
            or turns[1].generated_token_ids != lane["tokens"][:1]
            or mem.entry_to_group_idx[2] != 0 or decision.nominal_k_pages != lane["k"]):
        raise ValueError("First token, history or width failed to reproduce")
    return saved[0], decision.kv_group_scores[0].float().cpu().numpy()


def binding(key, block, job, folder):
    blob = (folder/key/f"{job['index']:03d}.json").read_bytes()
    raw = json.loads(blob, object_pairs_hook=_unique)
    limits.check(raw, limits.header(key, block, job, JOBS))
    lanes = [raw["lanes"]["number."+label] for label in CHECK]
    pages = lanes[-1]["k"]
    if type(pages) is not int or not 0 < lanes[0]["k"] < pages:
        raise ValueError("Invalid physical comparison widths")
    script = digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    return lanes, pages, digest(limits.encode([key, job["index"], script, digest(blob)]))


def verify(early, scores, pages):
    if (early.shape != (3584,) or scores.shape != (4, pages)
            or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (early, scores))
            or not early.any() or scores.min() < 0 or (scores.sum(1) <= 0).any()):
        raise ValueError("Malformed first-group features")


def checksum(stamp, early, scores):
    return digest(stamp.encode()+early.tobytes()+scores.tobytes())


def read(blob, pages, stamp):
    with np.load(io.BytesIO(blob), allow_pickle=False) as obj:
        if sorted(obj.files) != ["checksum", "early", "scores"]:
            raise ValueError("Unexpected fields in feature checkpoint")
        early, scores = obj["early"], obj["scores"]
        verify(early, scores, pages)
        if obj["checksum"].item() != checksum(stamp, early, scores):
            raise ValueError("Features or number-prompt trajectory changed")
    return early, scores


def save(path, values, pages, stamp):
    early, scores = values[0]
    if len(values) != 2 or not all(np.array_equal(a, b) for a, b in zip(*values, strict=True)):
        raise ValueError("Inputs depend on routed budget")
    verify(early, scores, pages)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, early=early, scores=scores, checksum=checksum(stamp, early, scores))
    read(tmp.read_bytes(), pages, stamp)
    tmp.replace(path)


def run(args):
    import torch
    import transformers
    from experiments.ch3.common import load_qwen_vl_backbone
    from vlm_shelf.config import load_frozen_ch3_config

    jobs = limits.read_jobs(args.jobs.read_bytes(), JOBS)
    runtime = dict(gpu=torch.cuda.get_device_name(), pytorch=str(torch.__version__),
                   transformers=transformers.__version__)
    p = limits.probe.p
    if (runtime != limits.RUNTIME or args.model.name != p.MODEL
            or digest(p.CONFIG.read_bytes().replace(b"\r\n", b"\n")) != p.CONFIG_SHA):
        raise ValueError("Unexpected environment, model or config")
    cfg, _ = load_frozen_ch3_config(p.CONFIG, tier="standard")
    cls, shelf, _ = p.components()
    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 128*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    runner = cls(model, processor)
    with torch.inference_mode():
        for key in args.keys:
            block = jobs[key]
            pack = args.packs/f"{key}.zip"
            questions = limits.read_shard(pack, block["pack_sha256"])
            if [j["index"] for j in block["jobs"]] != sorted(limits.singleton_ids(questions)):
                raise ValueError("Changed selection of tables")
            folder = args.out/key
            folder.mkdir(parents=True, exist_ok=True)
            paths = []
            with ZipFile(pack) as z:
                for job in block["jobs"]:
                    i = job["index"]
                    path = folder/f"{i:03d}.npz"
                    lanes, pages, stamp = binding(key, block, job, args.source)
                    if not path.exists():
                        q = questions[i]
                        with Image.open(io.BytesIO(z.read(q["image_sha256"]))) as im:
                            picture = im.convert("RGB")
                        values = []
                        for label, lane in zip(CHECK, lanes, strict=True):
                            policy = shelf(config=deepcopy(cfg))
                            policy.rate = limits.probe.RATES[label]
                            values.append(capture(runner, policy, q["question"], picture, lane))
                        save(path, values, pages, stamp)
                    read(path.read_bytes(), pages, stamp)
                    paths.append(path)
                    print("Verified", key, len(paths), flush=True)
            archive = args.out/f"{key}.zip"
            tmp = archive.with_suffix(".part")
            with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as export:
                for path in paths:
                    export.write(path, arcname=path.name)
            tmp.replace(archive)
            print("DONE", key, digest(archive.read_bytes()), archive.stat().st_size, flush=True)


def collect(key, path, sha, base=limits.BASE):
    blob = path.read_bytes()
    if path.suffix == ".b64":
        blob = base64.b64decode(blob.strip(), validate=True)
    if key not in limits.ALL or digest(blob) != sha:
        raise ValueError("Unexpected pack or changed download")
    block = limits.read_jobs((base/"limits/jobs.json").read_bytes(), JOBS)[key]
    jobs = {f"{job['index']:03d}.npz": job for job in block["jobs"]}
    pending = {}
    folder = base/"unified"/key
    with ZipFile(io.BytesIO(blob)) as z:
        if sorted(z.namelist()) != sorted(jobs) or any(p.file_size > 2**20 for p in z.infolist()):
            raise ValueError("Incomplete or unexpected checkpoint list")
        for name, job in jobs.items():
            data = z.read(name)
            _, pages, stamp = binding(key, block, job, base/"limits/run")
            read(data, pages, stamp)
            dest = folder/name
            if dest.exists() and dest.read_bytes() != data:
                raise ValueError("Incompatible existing checkpoint")
            if not dest.exists():
                pending[dest] = data
    folder.mkdir(parents=True, exist_ok=True)
    for dest, data in pending.items():
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
    print("Validated", key, len(jobs), "tables,", len(pending), "new")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run")
    r.add_argument("--jobs", type=Path, default=Path("jobs.json"))
    r.add_argument("--packs", type=Path, default=Path("."))
    r.add_argument("--source", type=Path, default=Path("limits/run"))
    r.add_argument("--model", type=Path, default=Path(limits.probe.p.MODEL))
    r.add_argument("--out", type=Path, default=Path("unified"))
    r.add_argument("--keys", nargs="+", choices=limits.ALL, default=limits.ALL)
    c = commands.add_parser("collect")
    c.add_argument("key", choices=limits.ALL)
    c.add_argument("path", type=Path)
    c.add_argument("--sha", required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        collect(args.key, args.path, args.sha)
