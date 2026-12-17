"""Supplement the 80 frozen two-turn table probes with R083 and R30 only."""
import argparse
import io
import json
import math
from pathlib import Path
import random
from zipfile import ZipFile

from PIL import Image

from experiments.ch4 import pair_probe as probe
from experiments.ch4.budget_report import RATES as NATIVE_RATES, _unique


PACK = "fc71989bc39b784927499feb898b7f9cdce192ad702453d665be0bb76941b6fd"
RATES = {"R083": .083, "R30": .30}
LABELS = tuple(RATES)
RUNTIME = ("gpu", "pytorch", "transformers")
GEOMETRY = ("visual", "anchors", "pages")
PUBLIC = ("index", "question", "image_sha256")
BYTES = probe.BYTES
LIMIT = probe.LIMIT


def script_sha(path):
    return probe.digest(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def order(i):
    """A random first lane per image, reversed for the second prompt."""
    reverse = random.Random(6083+i//2).getrandbits(1) ^ (i % 2)
    return list(reversed(LABELS)) if reverse else list(LABELS)


def widths(n, a, p):
    probe.widths(n, a, p)  # also checks aligned P=4 geometry
    return {name: min(p, max(1, round(max(round(n*r), round(n*(.08+r))-a)/4)))
            for name, r in RATES.items()}


def _base(blob, q=None, runtime=None):
    raw = json.loads(blob, object_pairs_hook=_unique)
    meta = dict(model=probe.MODEL, revision=probe.REVISION, pack_sha256=PACK, config=probe.CONFIG_SHA,
                prompt=probe.PROMPT, suffix=probe.SUFFIX, limit=LIMIT, script=script_sha(probe.__file__))
    if runtime is not None:
        meta.update(runtime)
    if (type(raw["index"]) is not int or not 0 <= raw["index"] < probe.N
            or not all(type(raw[k]) is int for k in GEOMETRY)
            or not all(isinstance(raw[k], str) and raw[k] for k in RUNTIME)):
        raise ValueError("Invalid base metadata")
    probe.check(raw, q if q is not None else {k: raw[k] for k in PUBLIC}, meta)
    return raw


def _header(raw, blob):
    fields = (*PUBLIC, *RUNTIME, *GEOMETRY, "model", "revision", "pack_sha256",
              "config", "prompt", "suffix", "limit")
    return dict({key: raw[key] for key in fields}, order=order(raw["index"]),
                base_sha=probe.digest(blob), base_script=raw["script"], script=script_sha(__file__))


def check(low, blob):
    """Verify a supplement against the exact, unmodified original question JSON bytes."""
    raw = _base(blob)
    header = _header(raw, blob)
    if (set(low) != {*header, "results"} or tuple(low["results"]) != LABELS
            or any(type(low[k]) is not type(v) or low[k] != v for k, v in header.items())):
        raise ValueError("Wrong base, environment, order or script for supplement")
    expected = widths(*(raw[key] for key in GEOMETRY))
    prior = raw["results"]["R20"]
    for name, lane in low["results"].items():
        ids = lane["tokens"]
        if (lane.get("error") or lane["history"] != prior["history"]
                or lane["first_reply"] != prior["first_reply"] or not isinstance(lane["prediction"], str)
                or not isinstance(ids, list) or len(ids) > LIMIT
                or not all(type(x) is int and x >= 0 for x in ids + lane["history"])
                or not all(type(lane[k]) is int for k in ("k", "pcie_bytes", "generated_tokens"))
                or lane["k"] != expected[name] or lane["pcie_bytes"] != expected[name]*BYTES
                or lane["truncated"] is not (len(ids) == LIMIT)
                or lane["generated_tokens"] != min(len(ids)+1, LIMIT)):
            raise ValueError(f"Invalid history, generation or page accounting for {name}")
        for field in ("ttft_ms", "decode_ms", "routing_ms", "e2e_ms",
                      "live_visual_kv_mb", "gpu_directory_mb"):
            v = lane[field]
            if type(v) not in (float, int) or not math.isfinite(v) or v < 0:
                raise ValueError(f"Invalid {field} in {name}")


def supplement(path, blob, raw, picture, runner, cfg, shelf, full, *, warm=False):
    """Resume a sealed question or commit both lanes together."""
    if path.exists():
        check(json.loads(path.read_bytes(), object_pairs_hook=_unique), blob)
        return False
    header = _header(raw, blob)
    geometry = tuple(raw[k] for k in GEOMETRY)
    lanes = {}
    for name in (list(LABELS) if warm else []) + header["order"]:
        actual, lane = probe.session(runner, cfg, picture, raw["question"], name, shelf, full)
        if actual != geometry:
            raise ValueError(f"Changed visual layout at {raw['index']}")
        lanes[name] = lane
    low = dict(**header, results={key: lanes[key] for key in LABELS})
    check(low, blob)
    probe.atomic_json(path, low)
    return True


def run(args):
    import torch
    import transformers
    from experiments.ch3.common import load_qwen_vl_backbone
    from vlm_shelf.config import load_frozen_ch3_config

    if (args.sha != PACK or args.base.resolve() == args.out.resolve()
            or args.model.name != probe.MODEL or script_sha(probe.CONFIG) != probe.CONFIG_SHA
            or any(NATIVE_RATES[name] != value for name, value in RATES.items())):
        raise ValueError("Expected the frozen pack, 7B model, config, rates and a separate output folder")
    items = probe.inputs(args.pack, args.sha)
    runtime = dict(gpu=torch.cuda.get_device_name(), pytorch=str(torch.__version__),
                   transformers=transformers.__version__)
    args.out.mkdir(parents=True, exist_ok=True)
    pending = []
    for q in items:
        name = f"{q['index']:03d}.json"
        blob = (args.base/name).read_bytes()
        raw = _base(blob, q, runtime)
        path = args.out/name
        if path.exists():
            check(json.loads(path.read_bytes(), object_pairs_hook=_unique), blob)
        else:
            pending.append((path, blob, raw))
    print("Validated", len(items)-len(pending), "remaining", len(pending), flush=True)
    if not pending:
        return
    cfg, _ = load_frozen_ch3_config(probe.CONFIG, tier="standard")
    cls, shelf, full = probe.components()
    model, processor = load_qwen_vl_backbone(str(args.model), "cuda", "bfloat16", 128*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    runner = cls(model, processor)
    with ZipFile(args.pack) as archive, torch.inference_mode():
        for i, (path, blob, raw) in enumerate(pending):
            with Image.open(io.BytesIO(archive.read(raw["image_sha256"]))) as im:
                picture = im.convert("RGB")
            supplement(path, blob, raw, picture, runner, cfg, shelf, full, warm=i == 0)
            print("Complete", raw["index"]+1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pack", "model", "out", "base"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--sha", required=True)
    run(parser.parse_args())
