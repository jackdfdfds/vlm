"""Dev-only paired refresh probe. Full KV stays on device. No physical traffic claims."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.ch4.exp_ch4_gates_g1_g2 import (
    MultiTurnSessionRunner, SessionPositionTracker, SpatialShelfMemory,
    load_frozen_ch3_config, load_isolated_charxiv_split, load_qwen_vl_backbone,
    score_pages_with_bounds, sdpa_or_flash_attention,
)

# F, T, E, and three periodic policies, all in the same forward pass.
PERIODS = (None, 0, 1, 10, 20, 40)
LABELS = ("F", "T", "E", "P10", "P20", "P40")


def second_turn(question, suffix, short_answer=False):
    """Form an open-ended answer prompt. The short variant closes only reasoning."""
    instruction = "End with 'Final Answer: <short answer>' without explanation after it."
    if short_answer:
        instruction = "Reply with only the short answer, without explanation."
        if "</think>" not in suffix:
            if "<think>" not in suffix:
                suffix += "<think>\n"
            suffix += "\n</think>\n\n"
    return "<|im_end|>\n<|im_start|>user\n" + question.strip() + "\n" + instruction + suffix


@torch.inference_mode()
def probe(runner, frozen_cfg, image_pil, question, seed, limit, *, decoder=None,
          neutral_history=False, short_answer=False, prefill_scores=None):
    adapter = runner.adapter
    device = adapter.device
    dtype = adapter.dtype
    num_layers = adapter.meta.num_layers
    h_kv = adapter.meta.num_kv_heads
    h_q = adapter.meta.num_q_heads
    g_gqa = h_q // h_kv
    dim = adapter.meta.head_dim

    # Build SpatialShelfMemory ONLY to construct the authentic 2D Morton page layout & INT8 directory!
    shelf = SpatialShelfMemory(
        num_layers=num_layers,
        num_kv_heads=h_kv,
        num_q_heads=h_q,
        head_dim=dim,
        dtype=dtype,
        device=device,
        config=frozen_cfg,
        is_qwen3_vl=adapter.meta.is_qwen3_vl,
        batch_size=1,
    )
    pos_tracker = SessionPositionTracker(
        batch_size=1,
        spatial_merge_size=adapter.meta.spatial_merge_size,
        image_token_id=adapter.meta.image_token_id,
        vision_start_token_id=adapter.meta.vision_start_token_id,
        device=device,
    )

    # Full Cache KV storage per layer: list of (K_post, V)
    full_k: list[torch.Tensor] = [None] * num_layers  # type: ignore[list-item]
    full_v: list[torch.Tensor] = [None] * num_layers  # type: ignore[list-item]

    # 1. Image prefix forward (Full Cache + Shelf directory build)
    prepend = torch.cat([runner._sys_prefix_ids, runner._user_start_ids], dim=1)
    img_ids, pixel_values, image_grid_thw = runner._prepare_image_segment(image_pil, prepend_ids=prepend)
    seg_pos = pos_tracker.advance_multimodal_segment(img_ids, image_grid_thw=image_grid_thw)
    inputs_embeds, visual_pos_masks, deepstack_embeds, _ = adapter.build_multimodal_embeds(
        input_ids=img_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw
    )
    s_vis, e_vis, (_, llm_h, llm_w) = seg_pos.visual_spans[0]
    n_vis = e_vis - s_vis
    shelf.prepare_new_image(
        grid_h=llm_h,
        grid_w=llm_w,
        vis_pos_ids_3d=seg_pos.position_ids_3d[:, :, s_vis:e_vis],
        rotary_emb=adapter.rotary_emb,
    )

    cos, sin = adapter.rotary_emb(inputs_embeds, seg_pos.position_ids_3d)
    hidden = inputs_embeds
    for l_idx in range(num_layers):
        layer = adapter.lm.layers[l_idx]
        normed = layer.input_layernorm(hidden)
        q_pre, q_post, k_pre, k_post, v = adapter.project_qkv(l_idx, normed, cos, sin)
        shelf.ingest_image_layer_kv(
            l_idx,
            k_pre_vis=k_pre[:, :, s_vis:e_vis, :],
            k_post_vis=k_post[:, :, s_vis:e_vis, :],
            v_vis=v[:, :, s_vis:e_vis, :],
        )
        full_k[l_idx] = k_post
        full_v[l_idx] = v
        attn_out = sdpa_or_flash_attention(q_post, k_post, v, scaling=float(layer.self_attn.scaling), past_len=0)
        hidden = adapter.finish_decoder_layer(
            l_idx, hidden, attn_out, visual_pos_masks=visual_pos_masks, deepstack_visual_embeds=deepstack_embeds
        )
    shelf.commit_pending_image()
    entry_layers = sorted(shelf.entry_to_group_idx.keys())
    page_size = shelf.effective_page_size
    n_pages = shelf.directories[0].num_pages
    k_routed = max(1, min(n_pages, int(math.ceil((frozen_cfg.rho_r * n_vis) / max(1, page_size)))))

    batch = len(PERIODS)
    if (page_size != 4 or len(entry_layers) != 4 or not shelf.valid_mask_pages.all()
            or any(len(group) != 8 for group in shelf.layer_groups)):
        raise ValueError("Expected aligned P4 pages and four groups of eight layers")
    indices = shelf.shelf_global_vis_order_flat.to(device) + s_vis
    if indices.unique().numel() + shelf.total_anchor_tokens != n_vis:
        raise ValueError("Incomplete or overlapping visual pages")
    active = {}
    trace = []
    changes = []
    finished = [False] * batch

    def forward(ids, step=None):
        b, length = ids.shape
        pos = pos_tracker.advance_text_tokens(length).expand(-1, b, -1)
        x = adapter.vl_model.get_input_embeddings()(ids)
        cos, sin = adapter.rotary_emb(x, pos)
        for i, layer in enumerate(adapter.lm.layers):
            pre, q, _, key, val = adapter.project_qkv(i, layer.input_layernorm(x), cos, sin)
            past = full_k[i].size(2)
            keys = full_k[i] = torch.cat((full_k[i].expand(b, -1, -1, -1), key), 2)
            values = full_v[i] = torch.cat((full_v[i].expand(b, -1, -1, -1), val), 2)
            scale = float(layer.self_attn.scaling)
            if decoder is not None and step == 0:
                decoder.observe(i, q, keys, s_vis, e_vis, scale)
            if step is not None and i in entry_layers:
                group = shelf.entry_to_group_idx[i]
                directory = shelf.directories[group]
                # Last query sees the entire prefix, including the current text key.
                last = q[:, :, -1:].contiguous()
                dots = torch.einsum("bhgd,bhkd->bhgk", last.float().view(b, h_kv, g_gqa, dim),
                                    keys.float()) * scale
                resident = dots.index_fill(-1, indices, -torch.inf).logsumexp(-1, keepdim=True)
                scores = score_pages_with_bounds(
                    last, pre[:, :, -1:].contiguous(), directory.get_m_pre(dtype),
                    directory.get_M_pre(dtype), directory.cos_bar, directory.sin_bar,
                    scorer_mode=frozen_cfg.scorer_mode, bound_mode=frozen_cfg.bound_mode,
                    normalize_per_query_softmax=True, sink_lse=resident,
                    ellipsoid_beta=frozen_cfg.ellipsoid_beta,
                ).reshape(b, h_kv, g_gqa, n_pages).mean(2)
                if step % 20 == 0 and not finished[0]:
                    mass = dots[0].softmax(-1).index_select(-1, indices)
                    mass = mass.view(h_kv, g_gqa, n_pages, page_size).sum(-1).mean(1)
                    trace.append(torch.stack([scores[0], mass]))
                chosen = scores.topk(k_routed).indices
                if step == 0:
                    active[group] = chosen.expand(batch, -1, -1).clone()
                    if prefill_scores is not None:
                        # Different K lanes must select directly from the whole prompt ranking.
                        prefill_scores[group] = scores[0]
                else:
                    for j, period in enumerate(PERIODS):
                        if period and step % period == 0 and not finished[j]:
                            prev, new = active[group][j], chosen[j]
                            added = ~(new.unsqueeze(-1) == prev.unsqueeze(-2)).any(-1)
                            changes.append(torch.stack([added.sum(), added.new_tensor(
                                step, dtype=torch.long), added.new_tensor(j, dtype=torch.long)]))
                            prev.copy_(new)
                    # The Full lane always retains every visual token.
                    mask = torch.ones((batch, h_kv, past), dtype=torch.bool, device=device)
                    mask[:, :, indices] = False
                    selected = indices.view(n_pages, page_size)[active[group]].flatten(2)
                    mask.scatter_(2, selected, True)
                    mask[0] = True
            valid = mask if step and i >= entry_layers[0] else None
            out = sdpa_or_flash_attention(q, keys, values, scaling=scale, past_len=past,
                                          past_valid_mask=valid)
            x = adapter.finish_decoder_layer(i, x, out)
        return adapter.compute_logits(x[:, -1:])[:, -1].float()

    encode = runner._encode_text
    if neutral_history:
        first = "Is there an image in this message? Answer Yes or No."
        choices = ("Yes", "No")
    else:
        first = "Is this figure a single plot or a grid of multiple subplots? Answer Single or Multiple."
        choices = ("Single", "Multiple")
    first += "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    options = torch.cat([encode(choice) for choice in choices], 1)
    if options.shape != (1, 2):
        raise ValueError("First-turn choices must each be a single token")
    first_ids = encode(first)
    reply = options[:, forward(first_ids)[0, options[0]].argmax()].view(1, 1)
    suffix = runner.tokenizer.apply_chat_template(
        [{"role": "user", "content": "__Q__"}], tokenize=False, add_generation_prompt=True
    ).split("__Q__", 1)[1]
    prompt = second_turn(question, suffix, short_answer)
    second = torch.cat((reply, encode(prompt)), 1)
    logits = forward(second, 0).expand(batch, -1)
    if decoder is not None:
        return decoder.generate(
            runner, shelf, full_k, full_v, pos_tracker.next_pos, indices, active,
            logits[:1], seed, limit, dict(history=first_ids[0].tolist() + second[0].tolist(),
                                         layout=runner.tokenizer.decode(reply[0]),
                                         k=k_routed, visual=n_vis))
    rng = torch.Generator(device=device).manual_seed(seed)
    sequences = [[] for _ in PERIODS]
    for t in range(1, limit + 1):
        top, vocab = logits.topk(20)
        probs = (top / 0.6).softmax(-1)
        probs.masked_fill_(probs.cumsum(-1) - probs > 0.95, 0)
        # Common random number across lanes. EOS in one lane never shifts the others.
        u = torch.rand((), device=device, generator=rng)
        rank = (probs.cumsum(-1) < u * probs.sum(-1, keepdim=True)).sum(-1, keepdim=True)
        tokens = vocab.gather(1, rank.clamp_max(19))
        for j, token in enumerate(tokens.flatten().tolist()):
            if not finished[j]:
                sequences[j].append(token)
                finished[j] = token in adapter.meta.eos_token_ids
        if all(finished) or t == limit:
            break
        logits = forward(tokens, t)

    return dict(history=first_ids[0].tolist() + second[0].tolist(),
                layout=runner.tokenizer.decode(reply[0]), k=k_routed, visual=n_vis,
                results={name: dict(tokens=seq, eos=done, text=runner.tokenizer.decode(
                    seq[:-1] if done else seq, skip_special_tokens=False))
                         for name, seq, done in zip(LABELS, sequences, finished)}), dict(
        trace=torch.stack(trace).view(-1, len(entry_layers), 2, h_kv, n_pages).cpu().numpy(),
        changes=torch.stack(changes).cpu().numpy() if changes else np.empty((0, 3), dtype=int))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/content/Qwen3-VL-4B-Thinking")
    parser.add_argument("--data", type=Path, default=Path("/content/val.parquet"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--limit", type=int, default=2048)
    parser.add_argument("--extend-from", type=Path, help="Re-run charts with truncated lanes, check identical prefixes")
    args = parser.parse_args()
    if not 1 <= args.count <= 200 or args.limit < 1:
        parser.error("Expected 1 to 200 Dev images and a positive generation limit")
    args.out.mkdir(parents=True, exist_ok=False)
    records, meta = load_isolated_charxiv_split(args.data, max_sessions=args.count)
    print(meta, flush=True)
    model, processor = load_qwen_vl_backbone(args.model, "cuda", "bfloat16", 256*28**2, 1024*28**2)
    runner = MultiTurnSessionRunner(model, processor)
    config, _ = load_frozen_ch3_config(Path("configs/frozen_ch3.yaml"), tier="standard",
                                       record_oracle_recall=False)
    for i, rec in enumerate(records):
        raw = rec.pop("image_bytes")
        before = None
        if args.extend_from:
            before = json.loads((args.extend_from / f"{i}.json").read_text(encoding="utf-8"))
            if (before["limit"] >= args.limit or before["image_sha256"] != hashlib.sha256(raw).hexdigest()
                    or before["seed"] != 42 + i or set(before["results"]) != set(LABELS)
                    or any(before[key] != rec[key] for key in ("question", "row_idx", "answer", "image_id"))):
                raise ValueError(f"Invalid source at chart {i}")
        reuse = before is not None and all(v["eos"] for v in before["results"].values())
        if reuse:
            result = before.copy()
            with np.load(args.extend_from / f"{i}.npz") as f:
                arrays = dict(f)
        else:
            torch.cuda.reset_peak_memory_stats()
            result, arrays = probe(runner, config, Image.open(io.BytesIO(raw)).convert("RGB"),
                                   rec["question"], 42+i, args.limit)
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        if before:
            same = {label: v["tokens"] == result["results"][label]["tokens"][:len(v["tokens"])]
                    for label,v in before["results"].items()}
            result["extension"] = dict(reused=reuse, old_limit=before["limit"], matching_prefix=same)
            if before["history"] != result["history"] or not all(same.values()):
                raise ValueError(f"Nonidentical rerun at chart {i}: {same}")
        result.update(rec, seed=42+i, limit=args.limit, image_sha256=hashlib.sha256(raw).hexdigest())
        np.savez_compressed(args.out / f"{i}.npz", **arrays)
        (args.out / f"{i}.json").write_text(json.dumps(result), encoding="utf-8")
        print(i, result["layout"], result["k"], [len(x["tokens"]) for x in result["results"].values()],
              flush=True)


if __name__ == "__main__":
    main()
