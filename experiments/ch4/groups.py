"""Figure 4.5: teacher-force saved Full tokens and vary the directory sharing depth.

PYTHONPATH=src python -m experiments.ch4.groups --raw /content/dev8_4096 \
    --count 8 --max-tokens 512 --output /content/groups.json

Add --every 1 --trace-dir /content/dense for per-token G4 trajectories, then
python -m experiments.ch4.budget_replay /content/dense --count 8 \
    --sample-every 1 --intervals 1 5 10 20 40 80 --output /content/dense.json

Use the same model revision, image processor and Dev split as probe.py. This
measures layer-wise agreement on fixed Full queries, not generation quality or
speed. All directories coexist during replay. Candidate footprints are tensor
byte accounts and exclude allocator overhead, the text cache and model weights.
"""
import argparse
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.ch4.exp_ch4_gates_g1_g2 import (
    MultiTurnSessionRunner, SessionPositionTracker, SpatialShelfMemory,
    load_frozen_ch3_config, load_isolated_charxiv_split, load_qwen_vl_backbone,
    score_pages_with_bounds, sdpa_or_flash_attention,
)


COUNTS = (1, 2, 4, 6, 32)


def diagnostics(directory, pre, q, keys, positions, indices, config, scale):
    """Use the checkpoint as batch axis to prevent time aggregation in routing."""
    heads, dim = keys.size(1), keys.size(-1)
    gqa = q.size(1) // heads
    length = keys.size(2)
    scores, mass = [], []
    lower = directory.get_m_pre(keys.dtype)
    upper = directory.get_M_pre(keys.dtype)
    for pos in positions.split(8):
        relative = pos - (length - q.size(2))
        qp = q.index_select(2, relative).transpose(0, 2).contiguous()
        raw = pre.index_select(2, relative).transpose(0, 2).contiguous()
        # All cached prefixes coexist. Mask future teacher-forced keys from
        # both Full softmax and the resident log-sum-exp.
        logits = torch.einsum("thgd,hkd->thgk", qp.float().view(-1, heads, gqa, dim),
                              keys[0].float()) * scale
        future = torch.arange(length, device=keys.device)[None, :] > pos[:, None]
        logits.masked_fill_(future[:, None, None, :], -torch.inf)
        resident = logits.index_fill(-1, indices, -torch.inf).logsumexp(-1, keepdim=True)
        routed = score_pages_with_bounds(
            qp, raw, lower, upper, directory.cos_bar, directory.sin_bar,
            scorer_mode=config.scorer_mode, bound_mode=config.bound_mode,
            normalize_per_query_softmax=True, sink_lse=resident, ellipsoid_beta=config.ellipsoid_beta,
        )
        scores.append(routed.view(len(pos), heads, gqa, -1).mean(2))
        probs = logits.softmax(-1).index_select(-1, indices)
        mass.append(probs.view(len(pos), heads, gqa, -1, 4).sum(-1).mean(2))
    return torch.cat(scores), torch.cat(mass)


def measure(scores, mass, entries, k):
    # [deep layer, sampled step, KV head, directory page]
    if k < 1:
        return None
    src = torch.tensor(entries, device=scores.device)
    recalls, captures = [], []
    for block, target in zip(scores.split(128, dim=1), mass.split(128, dim=1)):
        selected = block.index_select(0, src).topk(k, dim=-1).indices
        oracle = target.topk(k, dim=-1).indices
        hit = torch.zeros_like(target, dtype=torch.bool).scatter_(-1, oracle, True)
        recalls.append(hit.gather(-1, selected).float().mean((-1, -2)))
        captures.append(target.gather(-1, selected).sum((-1, -2)))
    recall, covered = torch.cat(recalls, dim=1), torch.cat(captures, dim=1)
    total = mass.sum((-1, -2))
    valid = total > 1e-9
    follow = (src != torch.arange(len(src), device=src.device))[:, None]

    def percentage(x, mask):
        subset = x[mask]
        return float(subset.mean().item() * 100) if subset.numel() else None

    coverage = covered / total.clamp_min(1e-9)
    return {
        "k": k,
        "coverage_pct": percentage(coverage, valid),
        "recall_pct": percentage(recall, valid),
        "follow_coverage_pct": percentage(coverage, valid & follow),
        "follow_recall_pct": percentage(recall, valid & follow),
        "skipped_layer_steps": int((~valid).sum().item()),
    }


def footprints(shelf, layouts, visual, k):
    """Account for actual aliasing of shared RoPE centroids and for two staging layers."""
    size = torch.empty((), dtype=shelf.dtype).element_size()
    kv_token = 2 * size * shelf.num_kv_heads * shelf.head_dim
    resident = (4 * visual + 32 * shelf.total_anchor_tokens) * kv_token
    per_page = (32 + 2) * 4 * kv_token
    result = {}
    for g, groups in layouts.items():
        dirs = [shelf.directories[shelf.entry_to_group_idx[group[0]]] for group in groups]
        tensors = {v.data_ptr(): v.numel() * v.element_size() for d in dirs
                   for v in vars(d).values() if isinstance(v, torch.Tensor)}
        result[g] = dict(directory_bytes=sum(tensors.values()),
                         directory_logical_bytes=sum(d.gpu_nbytes() for d in dirs))
    limit = resident + result[4]["directory_bytes"] + k * per_page
    for row in result.values():
        base = resident + row["directory_bytes"]
        adjusted = min(shelf.total_shelf_pages, max(0, (limit - base) // per_page))
        row.update(fixed_bytes=base + per_page * k, adjusted_k=adjusted,
                   adjusted_bytes=base + per_page * adjusted if adjusted else None)
    return dict(resident_bytes=resident, bytes_per_k=per_page, cap_bytes=limit), result


def save_trace(path, record, steps, every, scores, masses, runner, y, query_pos):
    """Only store scores, Full mass, raw entropy and trace provenance."""
    entropy = []
    for idx in query_pos.split(16):
        lp = runner.adapter.compute_logits(y.index_select(1, idx))[0].float().log_softmax(-1)
        entropy.append(-(lp.exp() * lp).sum(-1))
    entropy = torch.cat(entropy).cpu().numpy()
    if not np.isfinite(entropy).all():
        raise ValueError("Nonfinite Full entropy")
    # Deep layer offsets 0/8/16/24 are the G4 entry layers used by probe.py.
    trace = torch.stack((scores[::8], masses[::8]), dim=2).transpose(0, 1).contiguous()
    meta = {key: record[key] for key in ("image_sha256", "image_id", "k", "row_idx")}
    full = record["results"]["F"]
    meta.update(teacher_forced=True, sample_every=every, sampled_decode_steps=int(steps[-1].item()),
                full_tokens=len(full["tokens"]), full_eos=full["eos"])
    np.savez_compressed(path.with_suffix(".npz"), trace=trace.cpu().numpy(), entropy=entropy)
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")


@torch.inference_mode()
def run_one(runner, config, image, record, max_tokens, every, trace_path=None, *, phase_index=None):
    a = runner.adapter
    meta = a.meta
    if meta.num_layers != 36 or not meta.is_qwen3_vl:
        raise ValueError("Expected Qwen3-VL-4B-Thinking")
    configs = {g: replace(config, num_layer_groups=g) for g in COUNTS}
    layouts = {g: c.compute_layer_groups(36, is_qwen3_vl=True) for g, c in configs.items()}
    shelf = SpatialShelfMemory(num_layers=36, num_kv_heads=meta.num_kv_heads,
                               num_q_heads=meta.num_q_heads, head_dim=meta.head_dim,
                               dtype=a.dtype, device=a.device, config=configs[32], is_qwen3_vl=True)
    pos = SessionPositionTracker(batch_size=1, spatial_merge_size=meta.spatial_merge_size,
                                 image_token_id=meta.image_token_id,
                                 vision_start_token_id=meta.vision_start_token_id, device=a.device)
    prefix = torch.cat([runner._sys_prefix_ids, runner._user_start_ids], 1)
    ids, pixels, grid = runner._prepare_image_segment(image, prepend_ids=prefix)
    seg = pos.advance_multimodal_segment(ids, image_grid_thw=grid)
    x, mask, deep, _ = a.build_multimodal_embeds(input_ids=ids, pixel_values=pixels, image_grid_thw=grid)
    start, end, (_, height, width) = seg.visual_spans[0]
    if end - start != record["visual"]:
        raise ValueError("Visual sequence differs from probe")
    layout = shelf.prepare_new_image(grid_h=height, grid_w=width,
                                     vis_pos_ids_3d=seg.position_ids_3d[:, :, start:end],
                                     rotary_emb=a.rotary_emb)
    if layout.page_size != 4 or not layout.valid_mask.all():
        raise ValueError("Expected aligned P4 pages")
    indices = layout.page_token_indices.flatten().to(a.device) + start
    cos_x, sin_x = a.rotary_emb(x, seg.position_ids_3d)
    tokens = record["results"]["F"]["tokens"]
    count = min(max_tokens, len(tokens) - 1)
    if count < every:
        raise ValueError("Full output too short for requested sample interval")
    history = record["history"]
    seq = torch.tensor([history + tokens[:count]], device=a.device)
    y = a.vl_model.get_input_embeddings()(seq)
    cos_y, sin_y = a.rotary_emb(y, pos.advance_text_tokens(seq.size(1)))
    steps = torch.arange(0, count + 1, every, device=a.device)
    query_pos = steps + len(history) - 1
    # One fixed workspace. Avoid materializing two additional all-layer stacks
    # at the end of a long trajectory. Directory math operates on 8 queries.
    scores = torch.empty((32, len(steps), meta.num_kv_heads, layout.num_pages),
                         dtype=torch.float32, device=a.device)
    masses = torch.empty_like(scores)
    for i, layer in enumerate(a.lm.layers):
        scale = float(layer.self_attn.scaling)
        _, qx, raw_k, kx, vx = a.project_qkv(i, layer.input_layernorm(x), cos_x, sin_x)
        shelf.ingest_image_layer_kv(i, k_pre_vis=raw_k[:, :, start:end],
                                    k_post_vis=kx[:, :, start:end], v_vis=vx[:, :, start:end])
        x_out = sdpa_or_flash_attention(qx, kx, vx, scaling=scale, past_len=0)
        x = a.finish_decoder_layer(i, x, x_out, visual_pos_masks=mask, deepstack_visual_embeds=deep)
        pre, q, _, k, v = a.project_qkv(i, layer.input_layernorm(y), cos_y, sin_y)
        all_k = torch.cat((kx, k), 2)
        if i >= 4:
            directory = shelf.directories[shelf.entry_to_group_idx[i]]
            s, m = diagnostics(directory, pre, q, all_k, query_pos + kx.size(2), indices, config, scale)
            scores[i - 4].copy_(s)
            masses[i - 4].copy_(m)
        y_out = sdpa_or_flash_attention(q, all_k, torch.cat((vx, v), 2), scaling=scale, past_len=kx.size(2))
        y = a.finish_decoder_layer(i, y, y_out)
    shelf.commit_pending_image()
    if not torch.isfinite(scores.amax()) or not torch.isfinite(masses.amax()):
        raise ValueError("Nonfinite scores")
    if trace_path is not None:
        save_trace(trace_path, record, steps, every, scores, masses, runner, y, query_pos)
    if phase_index is not None:
        from experiments.ch4.phase_replay import evaluate
        from experiments.ch4.phase_boundaries import collect
        if every != 1 or record["split"] != "dev":
            raise ValueError("Staggered replay needs dense Dev steps")
        full_scores, full_mass = scores.cpu().numpy(), masses.cpu().numpy()
        values = evaluate(full_scores, full_mass, record["k"])
        boundaries = collect(full_scores, full_mass, record["k"])
        for label in ("Even", "Focus3"):
            uniform = boundaries["candidates"]["8-8-8-8"][label]
            primary = values["methods"][label]
            if (uniform["added"] != primary["added"] or
                    abs(uniform["coverage_pct"] - primary["coverage_pct"]) > 1e-6):
                raise ValueError("Uniform replay mismatch in boundary diagnostic")
        return dict(index=phase_index, row=record["row_idx"], paper=record["image_id"],
                    image_sha256=record["image_sha256"], boundaries=boundaries, **values)
    # Step 0 is the common initial set, excluded from the decode quality means.
    scores, masses = scores[:, 1:], masses[:, 1:]
    k = record["k"]
    budget, rows = footprints(shelf, layouts, end - start, k)
    for g, groups in layouts.items():
        entry = [group[0] - 4 for group in groups for _ in group]
        rows[g]["fixed"] = measure(scores, masses, entry, k)
        rows[g]["adjusted"] = measure(scores, masses, entry, rows[g]["adjusted_k"])
    return dict(row=record["row_idx"], tokens=count, checkpoints=len(steps)-1, budget=budget, groups=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--model", default="/content/Qwen3-VL-4B-Thinking")
    p.add_argument("--data", type=Path, default=Path("/content/val.parquet"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trace-dir", type=Path, help="Optional new directory for dense G4 replay")
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--start", type=int, default=0, help="First Dev index, including raw chart filenames")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--every", type=int, default=20)
    p.add_argument("--phase", action="store_true", help="Evaluate staggered schedules on all layers")
    args = p.parse_args()
    if args.phase and args.every != 1:
        p.error("--phase requires --every 1")
    if args.start < 0 or not 1 <= args.count <= 200-args.start or not 1 <= args.every <= args.max_tokens:
        p.error("Invalid count or sample interval")
    if args.trace_dir:
        args.trace_dir.mkdir(parents=True, exist_ok=False)
    config, _ = load_frozen_ch3_config(Path("configs/frozen_ch3.yaml"), tier="standard")
    records, _ = load_isolated_charxiv_split(args.data, max_sessions=args.start+args.count)
    if len(records) != args.start+args.count:
        p.error("Not enough Dev rows")
    model, processor = load_qwen_vl_backbone(args.model, "cuda", "bfloat16", 256*28**2, 1024*28**2)
    runner = MultiTurnSessionRunner(model, processor)
    report = dict(every=args.every, max_tokens=args.max_tokens, gpu=torch.cuda.get_device_name(),
                  layouts={g: replace(config, num_layer_groups=g).compute_layer_groups(36, True)
                           for g in COUNTS}, records=[])
    for i, rec in enumerate(records[args.start:], start=args.start):
        raw = json.loads((args.raw / f"{i}.json").read_text(encoding="utf-8"))
        if raw["row_idx"] != rec["row_idx"] or raw["image_sha256"] != hashlib.sha256(rec["image_bytes"]).hexdigest():
            raise ValueError(f"Dev image mismatch at {i}")
        image = Image.open(io.BytesIO(rec["image_bytes"])).convert("RGB")
        target = args.trace_dir / str(i) if args.trace_dir else None
        result = run_one(runner, config, image, raw, args.max_tokens, args.every, target,
                         phase_index=i if args.phase else None)
        report["records"].append(result)
        print(i, result["tokens" if args.phase else "checkpoints"], flush=True)
    if args.phase:
        from experiments.ch4.phase_replay import summarize
        result = summarize(report["records"])
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return
    report["summary"] = {}
    for g in COUNTS:
        rows = [r["groups"][g] for r in report["records"]]
        summary = report["summary"][g] = {}
        for key in ("directory_bytes", "fixed_bytes", "directory_logical_bytes", "adjusted_bytes"):
            vals = [r[key] for r in rows if r[key] is not None]
            summary[key] = sum(vals) / len(vals) if vals else None
        for kind in ("fixed", "adjusted"):
            valid = [r[kind] for r in rows if r[kind] is not None]
            summary[kind] = {"feasible": len(valid)}
            for key in ("coverage_pct", "recall_pct", "follow_coverage_pct", "follow_recall_pct", "k"):
                vals = [v[key] for v in valid if v[key] is not None]
                summary[kind][key] = sum(vals) / len(vals) if vals else None
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["summary"])


if __name__ == "__main__":
    main()
