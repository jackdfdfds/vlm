"""Paired quality comparisons. CUDA graphs accelerate decoding, not a timing benchmark.

Keep identical prefill, sampled quantiles and text budgets across strategies. The
Snap and ReKV lanes are attention-mask adaptations of the corresponding scoring
rules, not physical compression. All per-lane costs count logical page changes.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as nnf
from PIL import Image
from experiments.ch4.phase_policy import SCHEDULES, due_group
from experiments.ch4.temporal_policy import TEMPORAL, WindowRanker, observe

from experiments.ch4.probe import (
    MultiTurnSessionRunner, load_frozen_ch3_config, load_isolated_charxiv_split,
    load_qwen_vl_backbone, probe, score_pages_with_bounds,
)


BUDGET_RATIOS = {"R083": .083, "R20": .20, "R30": .30, "R50": .50}
BUDGET_LABELS = (*BUDGET_RATIOS, "F")


def budget_sizes(visual, pages):
    """Apply the Chapter 4 per-KV-head page rule, clipping at non-anchor capacity."""
    if not (0 < 4 * pages <= visual):
        raise ValueError("Expected complete, nonempty pages")
    return {**{name: min(pages, math.ceil(visual * rate / 4))
               for name, rate in BUDGET_RATIOS.items()}, "F": pages}


def _budget_mask(scores, labels, widths):
    """Fixed-shape page membership for independent, unpadded Top-K selections."""
    selected = torch.zeros_like(scores, dtype=torch.bool)
    for j, name in enumerate(labels):
        k = widths[name]
        if k == scores.size(-1):
            selected[j].fill_(True)
        else:
            selected[j].scatter_(-1, scores[j].topk(k).indices, True)
    return selected


def grouped_attention(q, keys, values, mask, scale):
    """Single decode token. Query heads in one KV group share keys and a visibility mask."""
    b, h, length, d = keys.shape
    if (q.shape[0] != b or q.shape[1] % h or q.shape[2:] != (1, d)
            or mask.shape != (b, h, length) or values.shape != keys.shape):
        raise ValueError("Expected one query token and a shared mask per KV head")
    # Independent queries act as rows. No causal mask or positional transform is applied here.
    out = nnf.scaled_dot_product_attention(
        q.reshape(b, h, -1, d), keys, values, attn_mask=mask.unsqueeze(2), scale=scale)
    return out.reshape_as(q)


def budget_probe(runner, cfg, image_pil, question, seed, limit, *, graph=True,
                 prior=None, short_answer=False, grouped_sdpa=False):
    """Four independent Focus3 capacities and Full under one common text history.

    As in the other paired probes, the first token comes from shared, full
    prefill. Budget-specific masks apply from the first decode input onward.
    """
    if limit < 1 or not math.isclose(cfg.rho_r, BUDGET_RATIOS["R083"]):
        raise ValueError("Expected positive limit and the standard 8.3% routing configuration")
    if prior is not None and (prior["limit"] >= limit or prior["short_answer"] != short_answer
                              or prior.get("grouped_sdpa", False) != grouped_sdpa
                              or tuple(prior["results"]) != BUDGET_LABELS):
        raise ValueError("Incompatible source budget run")
    scores = {}
    decoder = Decoder(BUDGET_LABELS, graph, prior=prior, prefill_scores=scores,
                      grouped_sdpa=grouped_sdpa)
    result = probe(runner, cfg, image_pil, question, seed, limit, decoder=decoder,
                   neutral_history=True, short_answer=short_answer, prefill_scores=scores)
    result.update(short_answer=short_answer, limit=limit, seed=seed)
    if grouped_sdpa:
        result["grouped_sdpa"] = True
    if prior is not None:
        if any(prior[key] != result[key] for key in ("seed", "history", "visual", "k_by_label")):
            raise ValueError("Source budget history, seed or capacities changed")
        for name, old in prior["results"].items():
            if old["tokens"] != result["results"][name]["tokens"][:len(old["tokens"])]:
                raise ValueError(f"Source token prefix diverged in {name}")
    return result


def limited(old, scores, shared):
    """Pair lowest residents with best non-residents, cap positive swaps.

    The shared policy receives the same number of exchanges as the per-head
    policy would use at this step, conditional on *its own* history.
    """
    k = old.size(-1)
    m = max(1, k // 2)
    v, rank = scores.gather(-1, old).sort(dim=-1)
    gain, new = scores.scatter(-1, old, -torch.inf).topk(k)
    gain = gain - v
    fixed = (gain > 0) & (torch.arange(k, device=old.device) < m)
    if shared:
        order = gain.flatten().argsort(descending=True, stable=True)
        take = torch.arange(order.numel(), device=old.device) < fixed.sum()
        chosen = torch.zeros_like(take).scatter(0, order, take).view_as(gain)
    else:
        chosen = fixed
    return torch.where(chosen, new, old.gather(-1, rank))


def phase_table(labels, device):
    """Build group gates once so CUDA graph replay only indexes its current row."""
    if not any(name in SCHEDULES for name in labels):
        return None
    return torch.tensor([[[due_group(name, step, group) if name in SCHEDULES else False
                           for name in labels] for group in range(4)]
                         for step in range(1, 41)], dtype=torch.bool, device=device)


class Decoder:
    def __init__(self, labels, graph=True, prior=None, window_model=None, prefill_scores=None,
                 grouped_sdpa=False, prefix_steps=None):
        self.labels = labels
        if prefix_steps is not None and (prefix_steps < 1 or prior is not None):
            raise ValueError("Prefix checks require a fresh run and a positive length")
        self.prefix_steps = prefix_steps
        self.grouped_sdpa = grouped_sdpa
        self.window_model = window_model
        self.graph = graph
        self.prior = prior
        self.prefill_scores = prefill_scores
        self.static = {}

    def observe(self, i, q, keys, start, end, scale):
        """Adapt windowed SnapKV and mean-key coarse retrieval to the common prompt."""
        h, dim = keys.size(1), keys.size(-1)
        vis = keys[0, :, start:end].float()
        length = end-start
        gqa = q.size(1)//h
        self.start, self.end = start, end
        if "Snap" in self.labels:
            win = min(16, q.size(2))
            query = q[0, :, -win:].float().reshape(h, gqa*win, dim)
            dot = torch.bmm(query, keys[0].float().transpose(-2, -1)).view(h, gqa, win, -1)
            pos = torch.arange(keys.size(2), device=q.device)
            future = pos[None, :] > pos[-win:, None]
            val = (dot * scale).masked_fill(future, -torch.inf).softmax(-1)
            imp = val[..., start:end].mean((1, 2))
            pooled = nnf.avg_pool1d(imp, 5, 1, 2)
            self.static[i, "Snap"] = pooled.topk(round(length * .2759)).indices + start
        if "ReKV" in self.labels:
            size = math.ceil(length/4)
            blocks = torch.stack([b.mean(1).flatten() for b in vis.split(size, 1)])
            mean_q = q[0].float().reshape(h, -1, dim).mean(1).flatten()
            best = nnf.cosine_similarity(blocks, mean_q[None, :]).argmax()
            ids = torch.arange(size, device=q.device) + size * best + start
            self.static[i, "ReKV"] = ids.clamp_max(end-1).expand(h, -1)

    def generate(self, runner, shelf, keys, values, origin, indices, active, logits,
                 seed, limit, result):
        a, cfg = runner.adapter, shelf.config
        b, h, d = len(self.labels), shelf.num_kv_heads, shelf.head_dim
        g, k = shelf.num_q_heads // h, result["k"]
        device = a.device
        prefix = keys[0].size(2)
        # Reproduce the source run's exact tensor shapes up to the old cap.
        old_limit = self.prior["limit"] if self.prior else limit
        cap = prefix + old_limit
        lanes = list(range(b))
        labels = list(self.labels)
        # In-place appends avoid retaining an entire reallocated history at every step.
        for cache in (keys, values):
            for i, x in enumerate(cache):
                storage = x.new_zeros((b, h, cap, d))
                storage[:, :, :prefix].copy_(x)
                cache[i] = storage
        offsets = torch.arange(cap, device=device)
        sink = torch.ones(cap, device=device, dtype=torch.bool)
        sink[indices] = False
        page_idx = indices.view(-1, 4)
        modes = {"T":0, "E":1, "P10":10, "P20":20, "P40":40,
                 "Fixed":20, "Shared":20, "Bonus":20}
        modes.update(dict.fromkeys(TEMPORAL, 20))
        modes["Window"] = 20
        periods = torch.tensor([modes.get(p, 0) for p in self.labels], device=device)
        shallow = shelf.shallow_layers
        widths = None
        if self.prefill_scores is None:
            phases = phase_table(labels, device)
            live = [x[:1].expand(b, -1, -1).clone() for x in active.values()]
        else:
            if tuple(labels) != BUDGET_LABELS or set(self.prefill_scores) != set(range(4)):
                raise ValueError("Budget sweep requires all lanes and four prefill rankings")
            widths = budget_sizes(result["visual"], len(page_idx))
            if k != widths["R083"] or result["visual"] != shelf.total_anchor_tokens + indices.numel():
                raise ValueError("Inconsistent visual budget")
            result.update(anchors=shelf.total_anchor_tokens, pages=len(page_idx), k_by_label=widths)
            phases = phase_table(["Focus3" if p in BUDGET_RATIOS else p for p in labels], device)
            live = [_budget_mask(self.prefill_scores[i].expand(b, -1, -1), labels, widths)
                    for i in range(4)]
        if phases is not None and len(live) != 4:
            raise ValueError("Staggered schedules require four layer groups")
        # Index by method, not lane: extensions compact the surviving lanes.
        memory = {(name, group): torch.zeros((h, len(page_idx)), device=device, dtype=torch.float32)
                  for name in labels if name in TEMPORAL or name in SCHEDULES or name in BUDGET_RATIOS
                  for group in range(len(live))}
        if "Window" in labels:
            window = WindowRanker(self.window_model, (h, len(page_idx)), k, device)
            memory.update(window.state)
        text_step = torch.ones(1, dtype=torch.long, device=device)
        input_id = torch.zeros((b, 1), dtype=torch.long, device=device)
        additions = torch.zeros(b, dtype=torch.long, device=device)
        static_masks = []
        special = [j for j, name in enumerate(self.labels) if name in ("Snap", "ReKV")]
        full = [j for j, name in enumerate(self.labels) if name == "F"]
        for i in range(len(keys)):
            mask = torch.ones((b, h, self.end-self.start), device=device, dtype=torch.bool)
            for j in special:
                mask[j].fill_(False)
                mask[j].scatter_(1, self.static[i, self.labels[j]]-self.start, True)
            static_masks.append(mask)

        def step():
            x = a.vl_model.get_input_embeddings()(input_id)
            pos = (origin + text_step-1).view(1, 1, 1).expand(3, b, 1)
            cos, sin = a.rotary_emb(x, pos)
            slot = text_step + prefix-1
            valid = offsets <= slot
            periodic = ((text_step % periods.clamp_min(1)) == 0) & (periods > 0)
            if phases is not None:
                due_by_group = periodic | phases.index_select(0, (text_step - 1) % 40)[0]
            if memory:
                sample, refresh = (text_step % 5 == 0), (text_step % 20 == 0)
            additions.zero_()
            for i, layer in enumerate(a.lm.layers):
                pre, q, _, key, val = a.project_qkv(i, layer.input_layernorm(x), cos, sin)
                keys[i].index_copy_(2, slot, key)
                values[i].index_copy_(2, slot, val)
                if i in shelf.entry_to_group_idx:
                    group = shelf.entry_to_group_idx[i]
                    due = periodic if phases is None else due_by_group[group]
                    directory = shelf.directories[group]
                    dots = torch.einsum("bhgd,bhkd->bhgk", q.float().view(b,h,g,d),
                                        keys[i].float()) * float(layer.self_attn.scaling)
                    resident = dots.masked_fill(~(valid & sink), -torch.inf).logsumexp(-1, keepdim=True)
                    scores = score_pages_with_bounds(
                        q, pre, directory.get_m_pre(a.dtype), directory.get_M_pre(a.dtype),
                        directory.cos_bar, directory.sin_bar, scorer_mode=cfg.scorer_mode,
                        bound_mode=cfg.bound_mode, normalize_per_query_softmax=True,
                        sink_lse=resident, ellipsoid_beta=cfg.ellipsoid_beta,
                    ).reshape(b, h, g, -1).mean(2)
                    prev = live[group]
                    if widths is not None:
                        # EMA state follows each lane's own trajectory after tokens diverge.
                        # Only a scheduled group can replace its page membership.
                        rank = torch.stack([
                            observe(scores[j], memory[name, group], "EMA8", sample, refresh)
                            if name != "F" else scores[j] for j, name in enumerate(labels)])
                        new = _budget_mask(rank, labels, widths)
                        additions.add_((new & ~prev).sum((1, 2)) * due)
                        prev.copy_(torch.where(due[:, None, None], new, prev))
                        base = sink.expand(b, h, -1).clone()
                        base.index_copy_(2, indices, prev.repeat_interleave(4, dim=-1))
                    else:
                        new = scores.topk(k).indices
                        for j, name in enumerate(labels):
                            if name in ("Fixed","Shared"):
                                new[j].copy_(limited(prev[j], scores[j], name=="Shared"))
                            elif name == "Bonus":
                                bias = torch.zeros_like(scores[j]).scatter_(-1, prev[j], .0001)
                                new[j].copy_((scores[j]+bias).topk(k).indices)
                            elif name in TEMPORAL or name in SCHEDULES:
                                rule = "EMA8" if name in SCHEDULES else name
                                rank = observe(scores[j], memory[name, group], rule, sample, refresh)
                                new[j].copy_(rank.topk(k).indices)
                            elif name == "Window":
                                rank = window.update(scores[j], group, text_step)
                                new[j].copy_(rank.topk(k).indices)
                        diff = ~(new.unsqueeze(-1) == prev.unsqueeze(-2)).any(-1)
                        additions.add_(diff.sum((1,2)) * due)
                        prev.copy_(torch.where(due[:,None,None], new, prev))
                        base = sink.expand(b,h,-1).clone()
                        base.scatter_(2, page_idx[prev].flatten(2), True)
                        for j in full:
                            base[j].fill_(True)
                mask = valid.expand(b,h,-1).clone() if i < shallow else (valid & base)
                for j in special:
                    mask[j,:,self.start:self.end].copy_(static_masks[i][j])
                scale = float(layer.self_attn.scaling)
                if self.grouped_sdpa:
                    out = grouped_attention(q, keys[i], values[i], mask, scale)
                else:
                    out = nnf.scaled_dot_product_attention(
                        q, keys[i], values[i], attn_mask=mask.repeat_interleave(g,1).unsqueeze(2),
                        enable_gqa=True, scale=scale)
                x = a.finish_decoder_layer(i, x, out.transpose(1,2).reshape(b,1,-1))
            return a.compute_logits(x)[:, -1].float().topk(20)


        def capture():
            snapshot = [x.clone() for x in live]
            saved_memory = {key: value.clone() for key, value in memory.items()}
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                warm = step()
                for _ in range(2):
                    step()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            # Warmup must not advance the temporal state seen by the real step.
            for p, old in zip(live, snapshot):
                p.copy_(old)
            for key, old in saved_memory.items():
                memory[key].copy_(old)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.graph(graph, stream=stream):
                captured = step()
            graph.replay()
            torch.testing.assert_close(warm.values, captured.values, atol=.01, rtol=.001)
            for p, old in zip(live, snapshot):
                p.copy_(old)
            for key, old in saved_memory.items():
                memory[key].copy_(old)
            return graph, captured

        if self.graph:
            graph, captured = capture()
        rng = torch.Generator(device=device).manual_seed(seed)
        done = [False]*b
        seqs = [[] for _ in range(b)]
        change_counts = [0]*b
        top, vocab = logits.expand(b,-1).topk(20)
        for t in range(1, limit+1):
            p = (top/.6).softmax(-1)
            p.masked_fill_(p.cumsum(-1)-p > .95, 0)
            u = torch.rand((), device=device, generator=rng)
            ranks = (p.cumsum(-1) < u*p.sum(-1,keepdim=True)).sum(-1,keepdim=True)
            input_id.copy_(vocab.gather(1, ranks.clamp_max(19)))
            for j, (token, count) in zip(lanes, torch.stack((input_id[:,0], additions), 1).tolist()):
                if not done[j]:
                    seqs[j].append(token)
                    if t > 1:
                        change_counts[j] += count
                    done[j] = token in a.meta.eos_token_ids
            # Prefix audits retain the full cache shape and only shorten the loop.
            if all(done) or t==limit or t == self.prefix_steps:
                break
            text_step.fill_(t)
            if t == old_limit:
                for j, name in enumerate(self.labels):
                    old = self.prior["results"][name]
                    if (old["tokens"] != seqs[j] or old["eos"] != done[j]
                            or old["added"] != change_counts[j]):
                        raise ValueError(f"Source replay diverged in {name}")
                # Compact once at the extension boundary. Keep the RNG and
                # every surviving lane's positions, text KV and page state.
                if self.graph:
                    torch.cuda.synchronize()
                    del graph, captured
                lanes = [j for j, ended in enumerate(done) if not ended]
                select = torch.tensor(lanes, dtype=torch.long, device=device)
                labels = [self.labels[j] for j in lanes]
                b = len(lanes)
                special = [j for j, name in enumerate(labels) if name in ("Snap", "ReKV")]
                full = [j for j, name in enumerate(labels) if name == "F"]
                periods = periods.index_select(0, select)
                if phases is not None:
                    phases = phases.index_select(2, select)
                additions = additions.index_select(0, select)
                input_id = input_id.index_select(0, select)
                live = [x.index_select(0, select) for x in live]
                static_masks = [x.index_select(0, select) for x in static_masks]
                previous_cap, cap = cap, prefix + limit
                for cache in (keys, values):
                    for i, x in enumerate(cache):
                        storage = x.new_zeros((b, h, cap, d))
                        storage[:, :, :previous_cap].copy_(x.index_select(0, select))
                        cache[i] = storage
                offsets = torch.arange(cap, device=device)
                sink = torch.ones(cap, device=device, dtype=torch.bool)
                sink[indices] = False
                if self.graph:
                    graph, captured = capture()
            if self.graph:
                graph.replay()
                top, vocab = captured
            else:
                top, vocab = step()
        result["results"] = {name: dict(tokens=seq, eos=flag, added=count,
            text=runner.tokenizer.decode(seq[:-1] if flag else seq, skip_special_tokens=False))
            for name,seq,flag,count in zip(self.labels,seqs,done,change_counts)}
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("/content/val.parquet"))
    p.add_argument("--model", default="/content/Qwen3-VL-4B-Thinking")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seed-mode", choices=("legacy","hashed"), default="legacy",
                   help="legacy reproduces Dev-8. Use hashed for multi-seed studies.")
    p.add_argument("--split", choices=("dev","test"), default="dev")
    p.add_argument("--eager",action="store_true")
    p.add_argument("--extend-from", type=Path, nargs="+",
                   help="Original shards only. Replay old lanes exactly before extending the cap.")
    labels = ["F","T","E","P10","P20","P40","Fixed","Shared","Bonus","Snap","ReKV"]
    p.add_argument("--labels", nargs="+", choices=labels+list(TEMPORAL)+["Window"]+list(SCHEDULES), default=labels)
    p.add_argument("--fit", type=Path, help="Frozen coefficients for Window")
    p.add_argument("--trace-dir", type=Path, help="Also replay up to 512 Full decode inputs at stride 1")
    p.add_argument("--phase-dir", type=Path, help="Save one all-layer phase diagnostic per Dev chart")
    args = p.parse_args()
    if args.count <= 0 or args.start < 0 or args.limit < 1 or len(set(args.labels)) != len(args.labels):
        p.error("Bad count, start, limit or duplicate label")
    records, meta = load_isolated_charxiv_split(args.data, split=args.split, max_sessions=args.start+args.count)
    if len(records) != args.start+args.count:
        p.error("Split too small")
    if ("Window" in args.labels) != bool(args.fit):
        p.error("Use --fit exactly when the Window lane is requested")
    if args.trace_dir and "F" not in args.labels:
        p.error("Dense replay needs a Full lane")
    if args.phase_dir and ("F" not in args.labels or args.split != "dev"):
        p.error("All-layer diagnostics need a Full lane on Dev")
    window_model, fit_sha = None, None
    if args.fit:
        from experiments.ch4.window_predictor import load_model
        window_model, fit_sha = load_model(args.fit)
        for r in records[args.start:]:
            paper = hashlib.sha256(r["image_id"].encode()).hexdigest()
            digest = hashlib.sha256(r["image_bytes"]).hexdigest()
            if any(m["row"] == r["row_idx"] or m["paper_sha256"] == paper
                   or m["image_sha256"] == digest for m in window_model["training"]):
                p.error("Training and evaluation data overlap")
        print("Window", fit_sha, flush=True)
    if args.trace_dir:
        args.trace_dir.mkdir(parents=True, exist_ok=False)
    if args.phase_dir:
        args.phase_dir.mkdir(parents=True, exist_ok=False)
    print(meta)
    args.out.mkdir(parents=True, exist_ok=False)
    model, processor = load_qwen_vl_backbone(args.model,"cuda","bfloat16",256*28**2,1024*28**2)
    runner = MultiTurnSessionRunner(model, processor)
    cfg, _ = load_frozen_ch3_config(Path("configs/frozen_ch3.yaml"),tier="standard")
    for i in range(args.start,len(records)):
        record = records[i].copy()
        raw = record.pop("image_bytes")
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        key = f"{args.seed}:{record['image_id']}:{record['row_idx']}:2"
        seed = (args.seed+i if args.seed_mode=="legacy" else
                int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"big") >> 1)
        prior = None
        reused = False
        if args.extend_from:
            paths = [folder/f"{i}.json" for folder in args.extend_from if (folder/f"{i}.json").is_file()]
            if len(paths) != 1:
                raise ValueError(f"Expected exactly one source file at chart {i}")
            prior = json.loads(paths[0].read_text(encoding="utf-8"))
            if "extension" in prior:
                raise ValueError("Extend directly from the original run to preserve batch shapes")
            if (prior.get("fit_sha256") != fit_sha or list(prior["results"]) != args.labels or prior["limit"] >= args.limit
                    or prior["seed"] != seed or prior["split"] != args.split
                    or prior.get("seed_mode", "legacy") != args.seed_mode
                    or prior.get("model", Path(args.model).name) != Path(args.model).name
                    or prior["gpu"] != torch.cuda.get_device_name()
                    or prior["image_sha256"] != hashlib.sha256(raw).hexdigest()
                    or any(prior[k] != record[k] for k in ("image_id", "row_idx", "answer", "question"))):
                raise ValueError(f"Invalid source at chart {i}")
            reused = all(v["eos"] for v in prior["results"].values())
        if reused:
            result = prior.copy()
        else:
            decoder = Decoder(args.labels, not args.eager, prior=prior, window_model=window_model)
            result = probe(runner,cfg,Image.open(io.BytesIO(raw)).convert("RGB"),record["question"],
                           seed,args.limit,decoder=decoder)
        if prior:
            if (any(result[k] != prior[k] for k in ("history","k","visual")) or
                    any(v["tokens"] != result["results"][label]["tokens"][:len(v["tokens"])]
                        for label,v in prior["results"].items())):
                raise ValueError(f"Inconsistent history or token prefix at chart {i}")
            result["extension"] = dict(reused=reused, old_limit=prior["limit"],
                                       survivors=[k for k,v in prior["results"].items() if not v["eos"]])
        result.update(record, seed=seed, base_seed=args.seed, seed_mode=args.seed_mode,
                      limit=args.limit, image_sha256=hashlib.sha256(raw).hexdigest(),
                      gpu=torch.cuda.get_device_name(), split=args.split, model=Path(args.model).name,
                      peak_bytes=prior["peak_bytes"] if reused else torch.cuda.max_memory_allocated(),
                      elapsed_s=time.perf_counter()-start)
        if fit_sha:
            result["fit_sha256"] = fit_sha
        (args.out/f"{i}.json").write_text(json.dumps(result),encoding="utf-8")
        print(i, round(result["elapsed_s"],1), [len(v["tokens"]) for v in result["results"].values()],
              flush=True)
        if args.trace_dir or args.phase_dir:
            from experiments.ch4.groups import run_one
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            path = args.trace_dir / str(i) if args.trace_dir else None
            stats = run_one(runner, cfg, image, result, 512, 1, path,
                            phase_index=i if args.phase_dir else None)
            if args.phase_dir:
                (args.phase_dir / f"{i}.json").write_text(
                    json.dumps(stats, allow_nan=False) + "\n", encoding="utf-8")


if __name__=="__main__":
    main()
