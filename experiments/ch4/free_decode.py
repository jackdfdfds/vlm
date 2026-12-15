"""Static-batch greedy answer throughput, independent of fixed-token replay.

From repository root on a dedicated L4:
  PYTHONPATH=src python -u -m experiments.ch4.free_decode --images 1 --batch 4 \
      --limit 256 --repeats 5 --out /content/free.jsonl
This writes free.jsonl (trials), free.json (summary) and free.csv (method medians).
To revalidate a copied JSONL without a GPU, choose a new summary file:
  python -m experiments.ch4.free_decode --summarize free.jsonl --out review.json
CPU checks: python -m unittest discover -s tests -p test_ch4_free_decode.py

The assistant prefix closes the reasoning segment. The model greedily emits
the answer and decides when to stop. Each request sees only its own image and
question. After EOS the lane still consumes batch work, with an explicit PAD
input, but no additional output is counted. This is a short-answer timing
experiment, not an accuracy evaluation or a long-reasoning workload.
"""
import argparse
from collections import defaultdict
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import time

import numpy as np

from experiments.ch4.system_decode import Cache, due, greedy_tokens, inputs, measure, trace_hash
from experiments.ch4.system_report import step_costs


METHODS = ("F", "T", "E", "D20", "A20")
RULE = ("Answer in two short sentences. First give the answer, then briefly justify "
        "it using visible evidence from the chart. Use at most 60 words.")


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def choose_batch(records, encode, batch):
    """First complete equal-length bucket, without inspecting answers or outputs."""
    buckets = defaultdict(list)
    seen = set()
    for row in records:
        image = hashlib.sha256(row["image_bytes"]).digest()
        if image in seen:
            continue
        seen.add(image)
        body = encode("\n" + row["question"].strip() + "\n" + RULE)
        group = buckets[len(body)]
        group.append((row, body))
        if len(group) == batch:
            return group
    raise ValueError("Not enough unique Dev charts with equal prompt lengths")


def prepare(runner, records, batch, side):
    import torch
    tokenizer = runner.tokenizer

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    group = choose_batch(records, encode, batch)
    selected, bodies = zip(*group)
    encoded, _ = inputs(runner, selected, batch, images=1, side=side, steps=1, full_replay=True)
    ids = encoded["input_ids"]
    # Keep identical image geometry and the chat prefix. Replace the generic
    # replay prompt after vision_end by a separately tokenized per-chart body.
    end = (ids[0] == runner.adapter.meta.vision_end_token_id).nonzero().flatten()
    if len(end) != 1:
        raise ValueError("Expected one visual sequence per request")
    prefix = ids[:, :int(end[0])+1]
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": "__QUESTION__"}], tokenize=False, add_generation_prompt=True)
    suffix = template.split("__QUESTION__", 1)[1]
    if "</think>" not in suffix:
        if "<think>" not in suffix:
            suffix += "<think>\n"
        suffix += "\n</think>\n\n"
    tail = encode(suffix)
    body = torch.tensor([question + tail for question in bodies], dtype=ids.dtype)
    encoded["input_ids"] = torch.cat((prefix, body), dim=1)
    encoded["attention_mask"] = torch.ones_like(encoded["input_ids"])
    meta = dict(dev_rows=[row["row_idx"] for row in selected],
                image_sha256=[hashlib.sha256(row["image_bytes"]).hexdigest() for row in selected],
                prompt_sha256=digest(encoded["input_ids"].numpy()))
    return encoded, meta


class Lanes:
    """EOS belongs to valid output once. The tail after that is computation only."""
    def __init__(self, batch, eos_ids, pad_id):
        self.eos = set(eos_ids)
        self.pad = pad_id
        self.output = [[] for _ in range(batch)]
        self.stop = [None] * batch
        self.active_counts = []

    def accept(self, tokens):
        if len(tokens) != len(self.output) or all(self.stop):
            raise ValueError("Invalid batch or forward after all lanes ended")
        self.active_counts.append(self.stop.count(None))
        next_input = [self.pad] * len(tokens)
        for i, token in enumerate(tokens):
            if self.stop[i] is not None:
                continue
            self.output[i].append(token)
            if token in self.eos:
                self.stop[i] = len(self.output[i])
            else:
                next_input[i] = token
        return next_input

    def report(self):
        lengths = [len(seq) for seq in self.output]
        actual = sum(lengths)
        return dict(lengths=lengths, first_eos_positions=self.stop, active_counts=self.active_counts,
                    output_sha256=[digest(seq) for seq in self.output],
                    first_prediction_sha256=digest([seq[0] for seq in self.output]),
                    generated_tokens=actual, content_tokens=actual-sum(bool(x) for x in self.stop),
                    padded_tokens=len(lengths)*max(lengths)-actual,
                    eos_count=len(lengths)-self.stop.count(None), capped=self.stop.count(None))


def check_routes(cache, steps):
    """Recompute changed slot counts from the CPU history, including padded rows."""
    cache.check()
    if cache.method == "F":
        if cache.history or cache.h2d or cache.d2h or cache.up_idx or cache.down_idx or cache.changes:
            raise ValueError("Full must not offload pages")
        return
    expected = [(s, g) for s in range(steps+1) if not s or due(cache.method, s)
                for g in sorted(cache.directory)]
    if [(s, g) for s, g, _ in cache.history] != expected:
        raise ValueError("Unexpected routing schedule")
    prior, added = {}, 0
    for step, entry, slots in cache.history:
        if (slots.shape != (cache.batch*cache.h, cache.k) or slots.min() < 0
                or slots.max() >= cache.pages or np.any(np.diff(np.sort(slots)) == 0)):
            raise ValueError("Bad working set")
        if step:
            added += int(np.count_nonzero(prior[entry] != slots))
        prior[entry] = slots
    if (added != cache.changes or cache.up_idx != added*8 or
            cache.down_idx != len(expected)*cache.batch*cache.h*cache.k*8 or
            cache.d2h != cache.batch*cache.h*cache.pages*4*cache.d*2*2*len(cache.cpu)):
        raise ValueError("Transfer accounting disagrees with slot history")


def trial(runner, cfg, method, encoded, limit):
    import psutil
    import torch
    adapter = runner.adapter
    batch = len(encoded["input_ids"])
    pad = runner.tokenizer.pad_token_id
    if pad is None:
        raise ValueError("Missing explicit padding token")
    lanes = Lanes(batch, adapter.meta.eos_token_ids, pad)
    grid = encoded["image_grid_thw"]
    stamps = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    ids = encoded["input_ids"].to(adapter.device)
    cache = Cache(runner, cfg, method, batch, limit-1, ids, grid)
    for step in range(limit):
        if step == 0:
            pred = cache.forward(ids, pixels=encoded["pixel_values"], grid=grid)
        else:
            previous = torch.tensor(next_input, dtype=torch.long, device=adapter.device)[:, None]
            pred = cache.forward(previous, step=step)
        # The synchronous read is required for online EOS and feedback. Count
        # its latency and bytes even when only one lane still makes progress.
        next_input = lanes.accept(pred.cpu().tolist())
        stamps.append(time.perf_counter())
        if all(lanes.stop):
            break
    torch.cuda.synchronize()
    end = time.perf_counter()
    peak, rss = torch.cuda.max_memory_allocated(), psutil.Process().memory_info().rss
    steps = len(stamps)-1
    check_routes(cache, steps)
    metrics = lanes.report()
    wall = (end-start)*1000
    first = (stamps[0]-start)*1000
    times = (np.diff(stamps)*1000).tolist()
    decode_ms = (end-stamps[0])*1000
    refreshes, refresh_cost, plain_cost = step_costs(times, method)
    total = metrics["generated_tokens"]
    metrics.update(
        prompt_tokens=cache.prompt, visual_tokens=cache.nvis, k=cache.k, steps=steps,
        step_ms=times, refresh_steps=refreshes, refresh_step_mean_ms=refresh_cost,
        nonrefresh_step_mean_ms=plain_cost, wall_ms=wall, ttft_ms=first, decode_ms=decode_ms,
        lane_stop_ms=[(stamps[n-1]-start)*1000 for n in metrics["lengths"]],
        tpot_ms=decode_ms/steps if steps else None,
        decode_tok_s=1000*(total-batch)/decode_ms if steps else None,
        end_to_end_tok_s=1000*total/wall, content_tok_s=1000*metrics["content_tokens"]/wall,
        pad_fraction=metrics["padded_tokens"]/(batch*(steps+1)),
        peak_allocated_bytes=peak, process_rss_end_bytes=rss,
        added_head_group_pages=cache.changes, prefill_archive_d2h_bytes=cache.d2h,
        indices_d2h_bytes=cache.down_idx, indices_h2d_bytes=cache.up_idx,
        refresh_kv_h2d_bytes=cache.h2d, accounted_kv_index_bytes=cache.d2h+cache.h2d+cache.down_idx+cache.up_idx,
        output_ids_d2h_bytes=batch*(steps+1)*8, feedback_ids_h2d_bytes=batch*steps*8,
        final_cache_verified=method != "F", route_events=len(cache.history),
        route_sha256=trace_hash(cache.history))
    return metrics


METRICS = ("ttft_ms", "tpot_ms", "wall_ms", "steps", "generated_tokens", "content_tokens",
           "padded_tokens", "pad_fraction", "eos_count", "capped", "decode_tok_s",
           "end_to_end_tok_s", "content_tok_s", "peak_allocated_bytes", "process_rss_end_bytes",
           "refresh_steps", "refresh_step_mean_ms", "nonrefresh_step_mean_ms",
           "prefill_archive_d2h_bytes", "refresh_kv_h2d_bytes", "accounted_kv_index_bytes",
           "indices_d2h_bytes", "indices_h2d_bytes", "output_ids_d2h_bytes", "feedback_ids_h2d_bytes")
COMMON = ("mode", "gpu", "torch", "transformers", "model", "batch", "images", "side", "limit",
          "warmup_steps", "repeats", "dev_rows", "image_sha256", "prompt_sha256")


def validate(row):
    batch, limit, lengths = row["batch"], row["limit"], row["lengths"]
    eos = row["first_eos_positions"]
    if (len(lengths) != batch or len(eos) != batch or
            any(n < 1 or n > limit or n != (position if position is not None else limit)
                for n, position in zip(lengths, eos))):
        raise ValueError("Bad EOS positions or lengths")
    steps = max(lengths)-1
    active = [sum(n > s for n in lengths) for s in range(steps+1)]
    stop = sum(x is not None for x in eos)
    if (steps != row["steps"] or active != row["active_counts"] or
            sum(active) != row["generated_tokens"] or sum(active)-stop != row["content_tokens"] or
            row["capped"] != batch-stop or row["eos_count"] != stop or
            batch*(steps+1)-sum(active) != row["padded_tokens"]):
        raise ValueError("EOS or padding accounting mismatch")
    refreshes = sum(due(row["method"], s+1) for s in range(steps))
    events = 0 if row["method"] == "F" else 4*(1+refreshes)
    if (row["refresh_steps"] != refreshes or row["route_events"] != events
            or len(row["step_ms"]) != steps or len(row["output_sha256"]) != batch
            or (row["method"] != "F" and not row["final_cache_verified"])):
        raise ValueError("Missing or unverified decode or refresh")
    counted = sum(row[k] for k in ("prefill_archive_d2h_bytes", "refresh_kv_h2d_bytes",
                                   "indices_d2h_bytes", "indices_h2d_bytes"))
    if (row["refresh_kv_h2d_bytes"] != row["added_head_group_pages"] * 16384 or
            row["output_ids_d2h_bytes"] != batch*(steps+1)*8 or
            row["feedback_ids_h2d_bytes"] != batch*steps*8 or
            row["accounted_kv_index_bytes"] != counted):
        raise ValueError("Transfer count mismatch")
    if (not math.isclose(row["wall_ms"], row["ttft_ms"] + row["decode_ms"]) or
            not math.isclose(row["end_to_end_tok_s"]*row["wall_ms"], 1000*sum(lengths)) or
            (steps and not math.isclose(row["decode_tok_s"]*row["decode_ms"], 1000*(sum(lengths)-batch)))):
        raise ValueError("Time or throughput accounting mismatch")


def summarize(rows):
    if not rows:
        raise ValueError("No trial data")
    meta = {k: rows[0][k] for k in COMMON}
    repeats = meta["repeats"]
    trials, reference = {}, {}
    for row in rows:
        method = row["method"]
        key = method, row["rep"]
        if (key in trials or row["status"] not in ("ok", "oom")
                or any(row[k] != meta[k] for k in COMMON)):
            raise ValueError("Duplicate, invalid or unmatched trials")
        trials[key] = row
        if row["status"] == "oom":
            continue
        validate(row)
        signature = [row[k] for k in ("output_sha256", "route_sha256", "lengths", "first_eos_positions",
                                       "refresh_kv_h2d_bytes", "accounted_kv_index_bytes")]
        family = "periodic" if method in ("D20", "A20") else method
        if reference.setdefault(family, signature) != signature:
            raise ValueError(f"Output, slot or transfer mismatch in {family}")
        if reference.setdefault("first", row["first_prediction_sha256"]) != row["first_prediction_sha256"]:
            raise ValueError("Prefill prediction mismatch")
    if set(trials) != {(method, r) for method in METHODS for r in range(repeats)}:
        raise ValueError("Incomplete trial grid")
    cells = []
    for method in METHODS:
        successful = [trials[method, r] for r in range(repeats) if trials[method, r]["status"] == "ok"]
        cell = dict(method=method, successes=len(successful), oom=repeats-len(successful))
        for key in METRICS:
            values = [r[key] for r in successful if r[key] is not None]
            cell[key] = median(values) if values else None
        cells.append(cell)
    pairs = sum(trials["D20", r]["status"] == trials["A20", r]["status"] == "ok" for r in range(repeats))
    return dict(configuration=meta, cells=cells, matched_d20_a20_pairs=pairs,
                notes="Per-method medians over successful repetitions of one static batch. "
                      "Generated tokens include first EOS, content omits EOS. After EOS full batch "
                      "cost including KV traffic is charged but padding is excluded from throughput. "
                      "TTFT starts after CPU preprocessing. Wall includes host token decisions. "
                      "TPOT covers consecutive batch steps. Different methods may emit different lengths. "
                      "Reasoning closed in prompt. Short-answer performance only.")


def write_summary(rows, path):
    result = summarize(rows)
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    with path.with_suffix(".csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["cells"][0]))
        writer.writeheader()
        writer.writerows(result["cells"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=int, choices=[1], default=1)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--side", type=int, default=512)
    p.add_argument("--model", default="/content/Qwen3-VL-4B-Thinking")
    p.add_argument("--data", type=Path, default=Path("/content/val.parquet"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--summarize", type=Path)
    args = p.parse_args()
    if min(args.batch, args.repeats, args.limit) < 1 or args.side < 224 or args.side % 32:
        p.error("Use positive batch, repeats, limit and a side divisible by 32")
    if args.out.suffix != (".json" if args.summarize else ".jsonl"):
        p.error("Use .jsonl for a new trial log or .json for --summarize")
    if any(args.out.with_suffix(s).exists() for s in (".json", ".csv")) or args.out.exists():
        p.error("Choose a new output path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        rows = [json.loads(line) for line in args.summarize.read_text(encoding="utf-8").splitlines()]
        write_summary(rows, args.out)
        return
    import torch
    import transformers
    from experiments.ch4.exp_ch4_gates_g1_g2 import (
        MultiTurnSessionRunner, load_frozen_ch3_config, load_isolated_charxiv_split, load_qwen_vl_backbone,
    )
    torch.manual_seed(42)
    torch.set_num_threads(1)
    records, _ = load_isolated_charxiv_split(args.data, max_sessions=200)
    cfg, _ = load_frozen_ch3_config(Path("configs/frozen_ch3.yaml"), tier="standard")
    model, processor = load_qwen_vl_backbone(args.model, "cuda", "bfloat16", 256*28**2, 1024*28**2)
    runner = MultiTurnSessionRunner(model, processor)
    encoded, meta = prepare(runner, records, args.batch, args.side)
    meta.update(mode="greedy_static_batch_closed_think", model=Path(args.model).name, batch=args.batch,
                images=1, side=args.side, repeats=args.repeats, limit=args.limit,
                torch=torch.__version__, transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(), warmup_steps=20)
    rows = []
    with torch.inference_mode(), args.out.open("x", encoding="utf-8") as f:
        warm = greedy_tokens(runner, cfg, encoded, 20)
        for r in range(args.repeats):
            offset = r % len(METHODS)
            for method in METHODS[offset:] + METHODS[:offset]:
                gc.collect()
                torch.cuda.empty_cache()
                row = dict(meta, method=method, rep=r)
                try:
                    phase = "warmup"
                    measure(runner, cfg, method, encoded, warm, False)
                    phase = "measured"
                    row.update(trial(runner, cfg, method, encoded, args.limit))
                    row["status"] = "ok"
                    validate(row)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.synchronize()
                    row.update(status="oom", phase=phase, peak_allocated_bytes=torch.cuda.max_memory_allocated())
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                rows.append(row)
                print(r, method, row["status"], row.get("lengths"), row.get("eos_count"), flush=True)
    write_summary(rows, args.out.with_suffix(".json"))


if __name__ == "__main__":
    main()
