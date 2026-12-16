"""Chapter 4 fixed-token replay on a real Qwen3-VL-4B batch. No quality claims.

Run from repository root with PYTHONPATH=src. For a short GPU check:
  python -m experiments.ch4.system_decode --full-replay --images 1 --batches 1 --steps 21 \
      --methods F T E D20 A20 --repeats 1 --out /content/check.jsonl

Each request uses distinct Dev images fitted into equal-size squares. All lanes
run jointly in every forward. TTFT begins after CPU image processing. Each
step consumes a fixed text token and computes real next-token logits. Replay
ignores EOS. TPOT percentiles describe batch steps rather than user requests.
With --full-replay, generate the forced tokens in an untimed greedy Full pass
per batch. Record the first EOS per lane but keep going for exactly --steps
tokens. Otherwise, preserve the legacy repeated-question input and warmup.

Even, Focus3 and Focus4 observe every group every five steps like EMA8,
but only two groups exchange pages at a time, every ten steps. Choose a
multiple of 40 decode steps for equal decision counts with synchronous EMA8.
"""
import argparse
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import time

import numpy as np

from experiments.ch4.phase_policy import SCHEDULES, due_group
from experiments.ch4.temporal_policy import TEMPORAL, WindowRanker, cap_quarter, observe

PERIOD = {"F": 0, "T": 0, "E": 1, "A20": 20, "D20": 20}
OBSERVED = (*TEMPORAL, "Window")
PERIOD.update(dict.fromkeys((*OBSERVED, "Bonus"), 20))
PERIOD.update(dict.fromkeys(SCHEDULES, 10))
OBSERVED = (*OBSERVED, *SCHEDULES)
ASYNC = ("E", "A20", "Bonus", *OBSERVED)
PAGE = 4
GREEDY = "full_greedy_fixed_replay"


def page_delta(active, wanted, pages, stride_pages):
    """For flattened (request, head) rows, produce packed host/GPU page addresses.

    Active slots have a fixed physical order independent of current score rank.
    The GPU working set shares its row with anchors and text after the slots.
    """
    if (active.shape != wanted.shape or active.ndim != 2 or
            stride_pages < active.shape[1] or pages < active.shape[1]):
        raise ValueError("Inconsistent page or slot dimensions")
    match = active[:, :, None] == wanted[:, None, :]
    rows, slots = np.nonzero(~match.any(axis=2))
    add = wanted[~match.any(axis=1)]
    active[rows, slots] = add
    return rows * pages + add, rows * stride_pages + slots


def due(method, step):
    """Whether this step includes any refresh, even when only two groups are due."""
    return bool(PERIOD[method] and step > 0 and step % PERIOD[method] == 0)


def refresh_groups(method, step):
    if not due(method, step):
        return ()
    if method in SCHEDULES:
        return tuple(g for g in range(4) if due_group(method, step, g))
    return (0, 1, 2, 3)


def route_plan(method, steps):
    """Decode-only decisions in forward order. Group IDs are zero-based."""
    return [(s, g) for s in range(1, steps+1) for g in refresh_groups(method, s)]


def refresh_trace(cache, steps):
    """Audit and count actual additions per (step, group) outside the timing window."""
    if cache.method == "F":
        if cache.history or cache.changes:
            raise AssertionError("Unexpected Full routing")
        return []
    entries = tuple(cache.directory)
    plan = [(0, g) for g in range(4)] + route_plan(cache.method, steps)
    if len(entries) != 4 or len(plan) != len(cache.history):
        raise AssertionError("Missing group route")
    active, trace = {}, []
    for (s, g), (step, i, slots) in zip(plan, cache.history):
        if (s, entries[g]) != (step, i):
            raise AssertionError("Unexpected group route order")
        if step:
            additions = int((slots != active[g]).sum())
            trace.append([step, g, additions])
        active[g] = slots
    if sum(row[2] for row in trace) != cache.changes:
        raise AssertionError("Addition count does not match changed physical slots")
    return trace


def eos_positions(tokens, eos_ids):
    """One-based first EOS per lane, limited to the forced input tokens."""
    matches = np.isin(tokens, list(eos_ids))
    return [int(row.argmax()) + 1 if row.any() else None for row in matches]


def trace_hash(history):
    """Hash physical slot IDs in (step, entry) order outside the timing interval."""
    h = hashlib.sha256()
    for step, entry, pages in history:
        h.update(np.asarray([step, entry, *pages.shape], dtype="<i8").tobytes())
        h.update(pages.astype("<i8", copy=False).tobytes())
    return h.hexdigest()


class Cache:
    """Post-RoPE KV offload. Prompt, spatial anchors and all generated text stay live."""
    def __init__(self, runner, config, method, batch, steps, ids, grid, window_model=None,
                 cap=False):
        import torch
        from vlm_shelf.mrope import SessionPositionTracker, compute_mrope_cos_sin
        from vlm_shelf.spatial_paging import build_spatial_page_layout
        from vlm_shelf.shelf_cache import LayerGroupDirectory

        self.runner, self.cfg, self.method = runner, config, method
        self.a = adapter = runner.adapter
        self.t = torch
        self.batch = batch
        meta = adapter.meta
        self.h, self.d = meta.num_kv_heads, meta.head_dim
        self.group_q = meta.num_q_heads // self.h
        self.steps = steps
        self.kv, self.cpu, self.active, self.directory = {}, {}, {}, {}
        self.history = []
        self.cap = cap
        self.live_ids = {} if cap or method == "Bonus" else None
        self.h2d = self.d2h = self.down_idx = self.up_idx = self.changes = 0
        self.shallow = config.resolve_shallow_layers(meta.num_layers, is_qwen3_vl=True)
        self.tracker = SessionPositionTracker(batch, meta.spatial_merge_size,
                                              meta.image_token_id, meta.vision_start_token_id, adapter.device)
        self.seg = seg = self.tracker.advance_multimodal_segment(ids, image_grid_thw=grid)
        self.nvis = sum(end-start for start, end, _ in seg.visual_spans)
        if len(seg.visual_spans) * batch != grid.shape[0] or not self.nvis:
            raise ValueError("Unexpected image spans")
        self.prompt = ids.shape[1]
        self.k = 0
        if method == "F":
            return
        groups = config.compute_layer_groups(meta.num_layers, is_qwen3_vl=True)
        if len(groups) != 4 or any(len(g) != 8 for g in groups):
            raise ValueError("System replay expects four groups of eight deep layers")
        self.entry = {layer: group[0] for group in groups for layer in group}
        self.group_id = {g[0]: j for j, g in enumerate(groups)}
        self.directory = {g[0]: LayerGroupDirectory(g[0], g, directory_int8=True) for g in groups}
        page_indices, centers = [], []
        for start, end, (_, height, width) in seg.visual_spans:
            layout = build_spatial_page_layout(
                height, width, seg.position_ids_3d[:, 0, start:end].cpu(), rho_a=config.rho_a,
                anchor_mode=config.anchor_mode, page_mode=config.page_mode,
                page_h=config.page_h, page_w=config.page_w, align_remainder=True)
            if layout.page_size != PAGE or not layout.valid_mask.all():
                raise ValueError("System replay needs aligned P4 pages")
            page_indices.append(layout.page_token_indices.flatten() + start)
            centers.append(layout.page_centroids_3d)
        index = torch.cat(page_indices)
        keep = torch.ones(self.prompt, dtype=torch.bool)
        keep[index] = False
        if keep.sum().item() + len(index) != self.prompt:
            raise ValueError("Duplicate page positions")
        self.keep = keep.nonzero().flatten().to(adapter.device)
        self.index = index.to(adapter.device)
        self.pages = len(index) // PAGE
        self.k = min(self.pages, max(1, math.ceil(config.rho_r * self.nvis / PAGE)))
        self.offset = self.k * PAGE
        self.deep_len = self.offset + len(self.keep)
        self.stride_pages = math.ceil((self.deep_len + steps) / PAGE)
        centroid = torch.cat(centers, dim=1)[:, None, :].expand(3, batch, -1)
        self.centroid = compute_mrope_cos_sin(adapter.rotary_emb, centroid, adapter.dtype, adapter.device)
        self.stream = torch.cuda.Stream() if method in ASYNC else torch.cuda.current_stream()
        self.observer = "EMA8" if method in SCHEDULES else method
        if self.observer in TEMPORAL:
            self.memory = {i: torch.zeros((batch, self.h, self.pages), dtype=torch.float32,
                                          device=adapter.device) for i in self.directory}
        if method == "Window":
            self.window = WindowRanker(window_model, (batch, self.h, self.pages), self.k, adapter.device)
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.used = [False, False]
        # Gather from a CPU archive into two pinned slots, one H2D per layer.
        if PERIOD[method]:
            shape = (2, 2 * batch * self.h * self.k, PAGE, self.d)
            self.pin = torch.empty(shape, dtype=adapter.dtype, pin_memory=True)
            self.stage = torch.empty(shape, dtype=adapter.dtype, device=adapter.device)
            self.stream.wait_stream(torch.cuda.current_stream())

    def score(self, i, qpre, q, resident):
        from vlm_shelf.mrope import score_pages_with_bounds
        t, a = self.t, self.a
        b, h, g = self.batch, self.h, self.group_q
        last = q[:, :, -1:].contiguous()
        qf = last.float().view(b, h, g, self.d)
        sink = t.einsum("bhgd,bhkd->bhgk", qf, resident.float())
        sink = (sink * float(a.lm.layers[i].self_attn.scaling)).logsumexp(-1, keepdim=True)
        d = self.directory[i]
        scores = score_pages_with_bounds(
            last, qpre[:, :, -1:].contiguous(), d.get_m_pre(a.dtype), d.get_M_pre(a.dtype),
            d.cos_bar, d.sin_bar, scorer_mode=self.cfg.scorer_mode, bound_mode=self.cfg.bound_mode,
            normalize_per_query_softmax=True, ellipsoid_beta=self.cfg.ellipsoid_beta, sink_lse=sink)
        return scores.view(b, h, g, self.pages).mean(2)

    def route(self, i, qpre, q, resident):
        return self.score(i, qpre, q, resident).topk(self.k).indices

    def archive(self, i, qpre, q, kpre, k, v):
        t, b, h, d = self.t, self.batch, self.h, self.d
        if self.method == "F" or i < self.shallow:
            buffers = [k.new_empty((b, h, self.prompt + self.steps, d)) for _ in range(2)]
            for data, dst in zip((k, v), buffers):
                dst[:, :, :self.prompt].copy_(data)
            self.kv[i] = buffers
            return

        entry = self.entry[i]
        buffers = [k.new_empty((b, h, self.stride_pages * PAGE, d)) for _ in range(2)]
        for data, dst in zip((k, v), buffers):
            dst[:, :, self.offset:self.deep_len].copy_(data.index_select(2, self.keep))
        if entry == i:
            pre = kpre.index_select(2, self.index).view(b, h, self.pages, PAGE, d)
            self.directory[i].append(pre.amin(3), pre.amax(3), *self.centroid)
            self.selected = self.route(i, qpre, q, buffers[0][:, :, self.offset:self.deep_len])
            self.active[i] = self.selected.cpu().numpy().reshape(b*h, self.k)
            if self.live_ids is not None:
                self.live_ids[i] = self.selected
            self.history.append((0, i, self.active[i].copy()))
            self.down_idx += self.selected.numel() * self.selected.element_size()
        self.cpu[i] = []
        gather = self.selected[:, :, :, None, None].expand(-1, -1, -1, PAGE, d)
        for data, dst in zip((k, v), buffers):
            paged = data.index_select(2, self.index).view(b, h, self.pages, PAGE, d)
            self.cpu[i].append(paged.view(-1, PAGE, d).cpu())
            self.d2h += paged.numel() * paged.element_size()
            # No initial H2D: prefill already has the selected pages on device.
            dst[:, :, :self.offset].copy_(paged.gather(2, gather).flatten(2, 3))
        self.kv[i] = buffers

    def select_changes(self, i, wanted, step):
        self.down_idx += wanted.numel() * wanted.element_size()
        if self.live_ids is not None:
            self.live_ids[i] = wanted
        src, dst = page_delta(self.active[i], wanted.cpu().numpy().reshape(-1, self.k),
                              self.pages, self.stride_pages)
        if self.cap:
            counts = np.bincount(src // self.pages, minlength=self.batch * self.h)
            if counts.max() > max(1, self.k // 4):
                raise AssertionError("Per-head swap limit exceeded")
        # The blocking CPU read above also completes previous group users on
        # the compute stream; the snapshots require no further GPU transfers.
        self.history.append((step, i, self.active[i].copy()))
        self.src = self.t.from_numpy(src)
        self.dst = self.t.from_numpy(dst).to(self.a.device)
        self.up_idx += self.dst.numel() * self.dst.element_size()
        self.changes += len(src)
        # The copy stream may use dst and write KV after prior users finish.
        self.stream.wait_stream(self.t.cuda.current_stream())

    def enqueue(self, i):
        t, n, slot = self.t, len(self.src), i % 2
        if not n:
            return
        if self.used[slot]:
            self.ready[slot].synchronize()
        for j in range(2):
            t.index_select(self.cpu[i][j], 0, self.src, out=self.pin[slot, j*n:(j+1)*n])
        with t.cuda.stream(self.stream):
            incoming = self.stage[slot, :2*n]
            incoming.copy_(self.pin[slot, :2*n], non_blocking=True)
            self.h2d += incoming.numel() * incoming.element_size()
            for j in range(2):
                dst = self.kv[i][j].view(-1, PAGE, self.d)
                dst.index_copy_(0, self.dst, incoming[j*n:(j+1)*n])
            self.ready[slot].record(self.stream)
        self.used[slot] = True

    def append(self, i, qpre, q, k, v, step, refresh):
        deep = self.method != "F" and i >= self.shallow
        past = (self.deep_len if deep else self.prompt) + step - 1
        for data, dst in zip((k, v), self.kv[i]):
            dst[:, :, past:past+1].copy_(data)
        if deep and self.entry[i] == i and (refresh or (self.method in OBSERVED and step % 5 == 0)):
            resident = self.kv[i][0][:, :, self.offset:past+1]
            scores = self.score(i, qpre, q, resident)
            if self.observer in TEMPORAL:
                scores = observe(scores, self.memory[i], self.observer, True, refresh)
            elif self.method == "Window":
                scores = self.window.update(scores, self.group_id[i], step, rank=refresh)
            elif self.method == "Bonus":
                scores = scores + self.t.zeros_like(scores).scatter_(-1, self.live_ids[i], 0.0001)
            if refresh:
                wanted = cap_quarter(scores, self.live_ids[i]) if self.cap else scores.topk(self.k).indices
                self.select_changes(i, wanted, step)
        if refresh:
            if self.entry[i] == i or self.method == "D20":
                self.enqueue(i)
            if len(self.src):
                self.t.cuda.current_stream().wait_event(self.ready[i % 2])
        return [x[:, :, :past+1] for x in self.kv[i]]

    def forward(self, ids, step=0, pixels=None, grid=None):
        from vlm_shelf.engine.backbone_adapter import sdpa_or_flash_attention
        a = self.a
        if step:
            x = a.vl_model.get_input_embeddings()(ids)
            positions = self.tracker.advance_text_tokens(1)
            masks, deepstack = None, None
        else:
            x, masks, deepstack, _ = a.build_multimodal_embeds(ids, pixels, grid)
            positions = self.seg.position_ids_3d
        cos, sin = a.rotary_emb(x, positions)
        refreshing = refresh_groups(self.method, step)
        for i, layer in enumerate(a.lm.layers):
            pre, q, kpre, k, v = a.project_qkv(i, layer.input_layernorm(x), cos, sin)
            # One gate for selection, physical copies, waits and next-layer
            # prefetch. An idle group must never reuse a previous group's delta.
            refresh = bool(refreshing and i >= self.shallow and self.group_id[self.entry[i]] in refreshing)
            if step:
                k, v = self.append(i, pre, q, k, v, step, refresh)
            else:
                self.archive(i, pre, q, kpre, k, v)
            attention = sdpa_or_flash_attention(q, k, v, scaling=float(layer.self_attn.scaling),
                                                 past_len=k.shape[2]-q.shape[2], use_flash_if_cuda=False)
            x = a.finish_decoder_layer(i, x, attention, visual_pos_masks=masks,
                                       deepstack_visual_embeds=deepstack)
            if refresh and self.method in ASYNC and self.entry.get(i+1) == self.entry[i]:
                self.enqueue(i+1)
        return a.compute_logits(x[:, -1:])[:, -1].argmax(-1)

    def check(self):
        """Outside timed regions compare every final resident slot to the CPU archive."""
        if self.method == "F":
            return
        if self.h2d != self.changes * 8 * 2 * PAGE * self.d * self.a.dtype.itemsize:
            raise AssertionError("Unexpected payload length for four groups of eight layers")
        for i, pair in self.cpu.items():
            active = self.active[self.entry[i]]
            src = active + np.arange(len(active))[:, None] * self.pages
            idx = self.t.from_numpy(src.flatten())
            for j, data in enumerate(pair):
                expected = data.index_select(0, idx)
                live = self.kv[i][j][:, :, :self.offset].cpu().reshape(-1, PAGE, self.d)
                if not self.t.equal(live, expected):
                    raise AssertionError(f"Stale or misrouted KV at layer {i}")


def inputs(runner, records, batch, images, side, steps, full_replay=False):
    from PIL import Image, ImageOps
    import torch

    subset = records[:batch*images]
    if len(subset) != batch*images:
        raise ValueError("Insufficient Dev images")
    charts = []
    for r in subset:
        with Image.open(io.BytesIO(r["image_bytes"])) as im:
            charts.append(ImageOps.pad(im.convert("RGB"), (side, side), color="white"))
    tag = "<|vision_start|><|image_pad|><|vision_end|>"
    content = tag * images + "Describe the main pattern and justify it using the plotted values."
    prompt = runner.tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    encoded = runner.processor(text=[prompt]*batch, images=charts, return_tensors="pt", padding=False)
    grid = encoded["image_grid_thw"]
    if grid.shape != (batch*images, 3) or not torch.equal(grid, grid[:1].expand_as(grid)):
        raise ValueError("Expected identical patch geometry and independent visual sequences")
    if not torch.equal(encoded["input_ids"], encoded["input_ids"][:1].expand_as(encoded["input_ids"])):
        raise ValueError("Unequal prompt lengths or vision positions")
    if full_replay:
        return encoded, None
    # Deterministic source text, different per request. No ground truth in the replay.
    tokens = []
    for row in subset[::images]:
        seq = runner.tokenizer.encode(row["question"], add_special_tokens=False)
        tokens.append((seq * math.ceil(steps / len(seq)))[:steps])
    return encoded, torch.tensor(tokens, dtype=torch.long).to(runner.adapter.device)


def greedy_tokens(runner, cfg, encoded, steps):
    """Untimed causal Full pass. No truncation or padding at EOS."""
    import torch
    ids = encoded["input_ids"].to(runner.adapter.device)
    grid = encoded["image_grid_thw"]
    cache = Cache(runner, cfg, "F", ids.size(0), steps, ids, grid)
    generated = [cache.forward(ids, pixels=encoded["pixel_values"], grid=grid)]
    for step in range(1, steps):
        generated.append(cache.forward(generated[-1][:, None], step=step))
    tokens = torch.stack(generated, dim=1)
    torch.cuda.synchronize()
    return tokens


def measure(runner, cfg, method, encoded, tokens, verify, window_model=None, cap=False):
    import torch
    import psutil
    process = psutil.Process()
    batch, steps = tokens.shape
    # Allocate CUDA timing handles and preload the fixed text before TTFT.
    stamps = [torch.cuda.Event(enable_timing=True) for _ in range(steps+1)]
    for stamp in stamps:
        stamp.record()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    ids = encoded["input_ids"].to(runner.adapter.device)
    grid = encoded["image_grid_thw"]
    cache = Cache(runner, cfg, method, batch, steps, ids, grid, window_model=window_model, cap=cap)
    predictions = [cache.forward(ids, pixels=encoded["pixel_values"], grid=grid)]
    torch.cuda.synchronize()
    first = time.perf_counter()
    ttft_ms = (first - start) * 1000
    live_bytes = torch.cuda.memory_allocated()
    stamps[0].record()
    for j in range(steps):
        predictions.append(cache.forward(tokens[:, j:j+1], step=j+1))
        stamps[j+1].record()
    torch.cuda.synchronize()
    end = time.perf_counter()
    peak = torch.cuda.max_memory_allocated()
    rss = process.memory_info().rss
    times = [a.elapsed_time(b) for a, b in zip(stamps, stamps[1:])]
    pred = torch.stack(predictions).cpu().numpy()
    if verify:
        cache.check()
    return dict(steps=steps, prompt_tokens=cache.prompt, visual_tokens=cache.nvis, k=cache.k,
                ttft_ms=ttft_ms, tpot_ms=(end-first)*1000/steps,
                step_ms_p50=float(np.percentile(times, 50)), step_ms_p95=float(np.percentile(times, 95)),
                step_ms=times, decode_tok_s=batch*steps/(end-first),
                end_to_end_tok_s=batch*(steps+1)/(end-start), wall_ms=(end-start)*1000,
                peak_allocated_bytes=peak, after_prefill_allocated_bytes=live_bytes,
                process_rss_end_bytes=rss, prefill_archive_d2h_bytes=cache.d2h,
                indices_d2h_bytes=cache.down_idx, indices_h2d_bytes=cache.up_idx,
                refresh_kv_h2d_bytes=cache.h2d, added_head_group_pages=cache.changes,
                refreshes_per_request=sum(due(method, s+1) for s in range(steps)),
                final_cache_verified=bool(verify and method != "F"),
                refresh_trace=refresh_trace(cache, steps) if verify else None,
                route_sha256=trace_hash(cache.history), route_events=len(cache.history),
                predicted_prefix_sha256=hashlib.sha256(pred[:-1].T.tobytes()).hexdigest(),
                first_token_ids=pred[0].tolist(), argmax_sha256=hashlib.sha256(pred.tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="/content/Qwen3-VL-4B-Thinking")
    parser.add_argument("--data", type=Path, default=Path("/content/val.parquet"))
    parser.add_argument("--out", type=Path, required=True, help="New JSONL file, one line per trial")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--start", type=int, default=0, help="First Dev index in the isolated split")
    parser.add_argument("--fit", type=Path, help="Frozen coefficients for the Window method")
    parser.add_argument("--cap-quarter", action="store_true",
                        help="Limit positive swaps to max(1, floor(K/4)) per refresh and KV head")
    parser.add_argument("--images", type=int, choices=(1, 4), nargs="+", default=[1, 4])
    parser.add_argument("--methods", nargs="+", choices=list(PERIOD), default=["F", "T", "E", "A20"])
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--side", type=int, default=512, help="Chart canvas side, in pixels")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1, help="Short untimed warmups per cell")
    parser.add_argument("--full-replay", action="store_true",
                        help="Untimed greedy Full source, fixed length past EOS, up to 20 warmup steps per trial")
    args = parser.parse_args()
    count = max(args.batches) * max(args.images)
    if (min(args.batches) < 1 or args.start < 0 or args.start+count > 200 or args.steps < 1 or args.repeats < 1 or
            args.warmup < 0 or args.side < 224 or args.side % 32):
        parser.error("Need positive steps and batches, up to 200 Dev images and side divisible by 32")
    if args.out.exists():
        parser.error("Use a new output path")
    if args.steps < 20 and any(PERIOD[m] == 20 for m in args.methods):
        print("WARNING: <20 steps will not exercise periodic refresh", flush=True)
    if args.steps % 40 and any(m in SCHEDULES for m in args.methods):
        print("WARNING: partial 40-step cycles may unbalance group decision counts", flush=True)

    import torch
    import transformers
    from experiments.ch4.exp_ch4_gates_g1_g2 import (
        MultiTurnSessionRunner, load_frozen_ch3_config,
        load_isolated_charxiv_split, load_qwen_vl_backbone,
    )

    torch.manual_seed(42)
    torch.set_num_threads(1)
    records, _ = load_isolated_charxiv_split(args.data, max_sessions=args.start+count)
    records = records[args.start:]
    if ("Window" in args.methods) != bool(args.fit):
        parser.error("Use --fit exactly when benchmarking Window")
    window_model, fit_sha = None, None
    if args.fit:
        from experiments.ch4.window_predictor import load_model
        window_model, fit_sha = load_model(args.fit)
        for r in records:
            paper = hashlib.sha256(r["image_id"].encode()).hexdigest()
            digest = hashlib.sha256(r["image_bytes"]).hexdigest()
            if any(m["row"] == r["row_idx"] or m["paper_sha256"] == paper
                   or m["image_sha256"] == digest for m in window_model["training"]):
                parser.error("Training and evaluation data overlap")
    cfg, _ = load_frozen_ch3_config(Path("configs/frozen_ch3.yaml"), tier="standard")
    model, processor = load_qwen_vl_backbone(args.model, "cuda", "bfloat16", 256*28**2, 1024*28**2)
    runner = MultiTurnSessionRunner(model, processor)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    warm_steps = min(args.steps, 20 if args.full_replay else 2) if args.warmup else 0
    version = dict(model=Path(args.model).name, gpu=torch.cuda.get_device_name(),
                   torch=torch.__version__, transformers=transformers.__version__, side=args.side,
                   mode=GREEDY if args.full_replay else "fixed_text_replay", warmup=args.warmup,
                   warmup_steps=warm_steps,
                   warmup_schedule="each_trial" if args.full_replay else "first_trial_only")
    if args.start or fit_sha:
        version.update(dev_start=args.start, fit_sha256=fit_sha)
    if args.cap_quarter:
        version["cap_quarter"] = True
    with torch.inference_mode(), args.out.open("x", encoding="utf-8") as f:
        for images in args.images:
            for batch in args.batches:
                encoded, tokens = inputs(runner, records, batch, images, args.side, args.steps,
                                         args.full_replay)
                meta = dict(version, batch=batch, images=images, steps=args.steps,
                            dev_rows=[r["row_idx"] for r in records[:batch*images]])
                if args.full_replay:
                    torch.cuda.empty_cache()
                    try:
                        tokens = greedy_tokens(runner, cfg, encoded, args.steps)
                    except torch.cuda.OutOfMemoryError as exc:
                        # No common replay exists. Do not label untested methods as OOM.
                        for rep in range(args.repeats):
                            for method in args.methods:
                                failed = dict(meta, rep=rep, method=method, status="source_oom",
                                              token_sha256=None, detail=str(exc)[:400])
                                f.write(json.dumps(failed) + "\n")
                        f.flush()
                    if tokens is None:
                        print(images, batch, "Full source OOM; batch untested", flush=True)
                        gc.collect()
                        torch.cuda.empty_cache()
                        continue
                    meta["first_eos_positions"] = eos_positions(tokens.cpu().numpy(),
                                                                 runner.adapter.meta.eos_token_ids)
                meta["token_sha256"] = hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest()
                hashes, routes = {}, {}
                for rep in range(args.repeats):
                    offset = rep % len(args.methods)
                    for method in args.methods[offset:]+args.methods[:offset]:
                        row = dict(meta, method=method, rep=rep)
                        gc.collect()
                        torch.cuda.empty_cache()
                        try:
                            phase = "warmup"
                            if args.full_replay or rep == 0:
                                for _ in range(args.warmup):
                                    measure(runner, cfg, method, encoded, tokens[:, :warm_steps], False,
                                            window_model, args.cap_quarter)
                            phase = "measured"
                            row.update(measure(runner, cfg, method, encoded, tokens, True,
                                               window_model, args.cap_quarter))
                            digest = row["argmax_sha256"]
                            key = "periodic" if method in ("D20", "A20") else method
                            row["argmax_matches_first"] = hashes.setdefault(key, digest) == digest
                            routes.setdefault(key, row["route_sha256"])
                            row["route_matches_first"] = routes[key] == row["route_sha256"]
                            if args.full_replay and method == "F":
                                row["reproduced_source"] = row["predicted_prefix_sha256"] == meta["token_sha256"]
                            row["status"] = "ok"
                        except torch.cuda.OutOfMemoryError as exc:
                            # Keep cache references alive until both streams have drained.
                            torch.cuda.synchronize()
                            row.update(status="oom", phase=phase, detail=str(exc)[:400],
                                       peak_allocated_bytes=torch.cuda.max_memory_allocated())
                        f.write(json.dumps(row, allow_nan=False) + "\n")
                        f.flush()
                        print(images, batch, rep, method, row["status"], row.get("decode_tok_s"), flush=True)
                        if row["status"] == "oom":
                            gc.collect()
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
