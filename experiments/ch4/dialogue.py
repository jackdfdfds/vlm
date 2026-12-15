"""Five-turn, image-grounded Dev diagnostic. This is a derived protocol.

Run in the repository root with PYTHONPATH=src:
python -m experiments.ch4.dialogue --out /content/dialogue --count 2 --limit 512

Each method keeps its own complete generated history, including thought tokens
and incomplete outputs. At each user turn all visual keys are visible during
prefill. The four policies then use distinct visual masks during decoding.
Physical KV never leaves the GPU in this diagnostic.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from experiments.ch4.analyze_probe import exact, extract


POLICIES = {"F": None, "T": 0, "E": 1, "P20": 20}
DESCRIPTIONS = {1: "title", 2: "x-axis label", 3: "y-axis label"}


def answerable(index, seed):
    """One answerable and one unavailable image in each consecutive pair."""
    bit = hashlib.sha256(f"fifth:{seed}:{index // 2}".encode()).digest()[0] % 2
    return index % 2 == bit


def detail(metadata, image):
    """Use annotated labels only for unambiguous, nonempty descriptive fields."""
    n = int(metadata["num_subplots"])
    row, col = metadata.get("subplot_row"), metadata.get("subplot_col")
    location = None
    if n == 1:
        location = "the plot"
    elif metadata.get("subplot_loc"):
        location = str(metadata["subplot_loc"])
    elif row and col:
        location = f"the subplot at row {row}, column {col} (one-based, from the upper left)"
    for i in range(1, 5):
        question = metadata.get(f"descriptive_q{i}")
        label = str(metadata.get(f"descriptive_a{i}") or "").strip()
        if (location and question in DESCRIPTIONS and label
                and label.casefold() not in {"not applicable", "n/a", "none"}):
            return (f"Read the {DESCRIPTIONS[question]} of {location}. Copy just the label.",
                    label, f"descriptive_q{i}={question}")
    # Fixed pixel criterion for a fallback that is independently reproducible.
    rgb = np.asarray(image)
    fraction = float((np.ptp(rgb, axis=-1) >= 50).mean())
    return ("Is at least 0.5% of this image visibly colored? A pixel counts if its largest "
            "and smallest RGB channels differ by at least 50 of 255. Answer Yes or No.",
            "Yes" if fraction >= .005 else "No", "rgb_range50_fraction0.005")


def questions(record, metadata, image, available):
    width, height = image.size
    layout = "Wide" if width > height else "Tall" if width < height else "Square"
    panels = int(metadata["num_subplots"])
    if panels < 1 or not record["question"].strip() or not record["answer"].strip():
        raise ValueError("Missing gold or invalid subplot count")
    target = "this image" if available else "a different image from the source paper, not supplied here"
    return [
        ("Is the full image wider than tall, taller than wide, or square? "
         "Answer Wide, Tall, or Square.", layout, "image_dimensions"),
        (record["question"] + "\nEnd with 'Final Answer: <short answer>' without explanation after it.",
         record["answer"], "reasoning_q"),
        ("How many plot panels does the entire image contain? Count a single plot as one. "
         "Answer with an integer.", str(panels), "num_subplots"),
        detail(metadata, image),
        (f"Is the number of plot panels in {target} odd or even? "
         "Answer Odd, Even, or Unknown if the supplied evidence is insufficient.",
         ("Odd" if panels % 2 else "Even") if available else "Unknown",
         "panel_parity" if available else "unseen_image"),
    ]


def prompt_tokens(runner, question, turn):
    prefix = "" if turn == 1 else "<|im_end|>\n<|im_start|>user\n"
    suffix = runner.tokenizer.apply_chat_template(
        [{"role": "user", "content": "__Q__"}], tokenize=False, add_generation_prompt=True
    ).split("__Q__", 1)[1]
    if turn != 2:
        # Short-answer probes use the same explicit empty thought as Dev-8.
        suffix = suffix.split("<think>", 1)[0] + "<think>\n\n</think>\n\n"
    return runner._encode_text(prefix + question.strip() + suffix)


def run_dialogue(runner, config, image, tasks, seed, limit, short_limit):
    import torch
    from experiments.ch4.probe import (SessionPositionTracker, SpatialShelfMemory,
                                       score_pages_with_bounds, sdpa_or_flash_attention)

    adapter = runner.adapter
    meta, device, dtype = adapter.meta, adapter.device, adapter.dtype
    batch, heads, dim = len(POLICIES), meta.num_kv_heads, meta.head_dim
    gqa = meta.num_q_heads // heads
    tracker = SessionPositionTracker(1, meta.spatial_merge_size, meta.image_token_id,
                                     meta.vision_start_token_id, device)
    shelf = SpatialShelfMemory(
        num_layers=meta.num_layers, num_kv_heads=heads, num_q_heads=meta.num_q_heads,
        head_dim=dim, dtype=dtype, device=device, config=config, is_qwen3_vl=meta.is_qwen3_vl,
        batch_size=1,
    )
    prompts = [prompt_tokens(runner, task[0], i) for i, task in enumerate(tasks, 1)]
    prefix = torch.cat((runner._sys_prefix_ids, runner._user_start_ids), dim=1)
    ids, pixels, grid = runner._prepare_image_segment(image, prepend_ids=prefix)
    seg = tracker.advance_multimodal_segment(ids, image_grid_thw=grid)
    x, masks, deep, _ = adapter.build_multimodal_embeds(
        input_ids=ids, pixel_values=pixels, image_grid_thw=grid)
    start, end, (_, height, width) = seg.visual_spans[0]
    shelf.prepare_new_image(grid_h=height, grid_w=width,
                            vis_pos_ids_3d=seg.position_ids_3d[:, :, start:end],
                            rotary_emb=adapter.rotary_emb)
    past = ids.shape[1]
    capacity = past + sum(p.shape[1] for p in prompts) + limit + 4 * short_limit
    storage = torch.empty((meta.num_layers, 2, batch, heads, capacity, dim),
                          device=device, dtype=dtype)
    cos, sin = adapter.rotary_emb(x, seg.position_ids_3d)
    for i, layer in enumerate(adapter.lm.layers):
        _, q, pre_k, key, val = adapter.project_qkv(i, layer.input_layernorm(x), cos, sin)
        shelf.ingest_image_layer_kv(i, k_pre_vis=pre_k[:, :, start:end],
                                    k_post_vis=key[:, :, start:end], v_vis=val[:, :, start:end])
        storage[i, 0, :, :, :past] = key
        storage[i, 1, :, :, :past] = val
        out = sdpa_or_flash_attention(q, key, val, float(layer.self_attn.scaling), 0)
        x = adapter.finish_decoder_layer(i, x, out, visual_pos_masks=masks, deepstack_visual_embeds=deep)
    shelf.commit_pending_image()
    if not shelf.valid_mask_pages.all() or shelf.effective_page_size != 4:
        raise ValueError("This protocol requires aligned P4")
    indices = shelf.shelf_global_vis_order_flat.to(device) + start
    pages = indices.reshape(-1, 4)
    k = min(len(pages), max(1, math.ceil(config.rho_r * (end - start) / 4)))
    # Padding an already finished row cannot advance its rotary position or
    # contribute a text key to any later turn. Keep separate valid-token counts.
    initial_pos = tracker.next_pos.expand(batch).clone()
    next_pos = initial_pos.clone()
    valid = torch.zeros((batch, capacity), dtype=torch.bool, device=device)
    valid[:, :past] = True
    active = {}
    history = [[] for _ in POLICIES]
    logs = []

    def forward(tokens, step, enabled, refresh):
        nonlocal past
        length = tokens.shape[1]
        upto = past + length
        pos = next_pos[:, None] + torch.arange(length, device=device)[None]
        keep = torch.tensor(enabled, dtype=torch.bool, device=device)
        valid[:, past:upto] = keep[:, None]
        next_pos.add_(keep.long() * length)
        hidden = adapter.vl_model.get_input_embeddings()(tokens)
        cos, sin = adapter.rotary_emb(hidden, pos[None].expand(3, -1, -1))
        past_mask = valid[:, None, :past].expand(-1, heads, -1)
        attention_mask = past_mask
        for i, layer in enumerate(adapter.lm.layers):
            pre, q, _, key, val = adapter.project_qkv(i, layer.input_layernorm(hidden), cos, sin)
            keys, values = storage[i, :, :, :, :upto].unbind(0)
            keys[:, :, past:] = key
            values[:, :, past:] = val
            scale = float(layer.self_attn.scaling)
            if i in shelf.entry_to_group_idx:
                group = shelf.entry_to_group_idx[i]
                if step == 0 or refresh:
                    directory = shelf.directories[group]
                    query = q[:, :, -1:].contiguous()
                    dots = torch.einsum("bhgd,bhkd->bhgk", query.float().view(batch, heads, gqa, dim),
                                        keys.float()) * scale
                    dots.masked_fill_(~valid[:, None, None, :upto], -torch.inf)
                    dots.index_fill_(-1, indices, -torch.inf)
                    scores = score_pages_with_bounds(
                        query, pre[:, :, -1:].contiguous(), directory.get_m_pre(dtype),
                        directory.get_M_pre(dtype), directory.cos_bar, directory.sin_bar,
                        scorer_mode=config.scorer_mode, bound_mode=config.bound_mode,
                        normalize_per_query_softmax=True, sink_lse=dots.logsumexp(-1, keepdim=True),
                        ellipsoid_beta=config.ellipsoid_beta,
                    ).view(batch, heads, gqa, len(pages)).mean(2)
                    chosen = scores.topk(k).indices
                    if step == 0:
                        active[group] = chosen
                    else:
                        for j in refresh:
                            active[group][j].copy_(chosen[j])
                if step > 0:
                    attention_mask = past_mask.clone()
                    attention_mask[1:, :, indices] = False
                    attention_mask.scatter_(2, pages[active[group]].flatten(2), True)
            out = sdpa_or_flash_attention(q, keys, values, scale, past, past_valid_mask=attention_mask)
            hidden = adapter.finish_decoder_layer(i, hidden, out)
        past = upto
        return adapter.compute_logits(hidden[:, -1:])[:, -1].float()

    for turn, ((question, gold, source), prompt) in enumerate(zip(tasks, prompts), 1):
        active.clear()
        maximum = limit if turn == 2 else short_limit
        turn_seed = seed + 1000003 * turn
        rng = torch.Generator(device=device).manual_seed(turn_seed)
        previous = [hashlib.sha256(json.dumps(tokens).encode()).hexdigest() for tokens in history]
        logits = forward(prompt.expand(batch, -1), 0, [True]*batch, [])
        seqs, refreshed = ([[] for _ in POLICIES] for _ in range(2))
        ended = [False] * batch
        for step in range(1, maximum + 1):
            values, vocab = logits.topk(20)
            probs = (values / 0.6).softmax(-1)
            probs.masked_fill_(probs.cumsum(-1) - probs > 0.95, 0)
            draw = torch.rand((), device=device, generator=rng)
            rank = (probs.cumsum(-1) < draw * probs.sum(-1, keepdim=True)).sum(-1, keepdim=True)
            token = vocab.gather(1, rank.clamp_max(19))
            for j, value in enumerate(token.flatten().tolist()):
                if not ended[j]:
                    seqs[j].append(value)
                    ended[j] = value in meta.eos_token_ids
            if all(ended):
                break
            refresh = [j for j, period in enumerate(POLICIES.values())
                       if not ended[j] and period and step % period == 0 and step < maximum]
            for j in refresh:
                refreshed[j].append(step)
            # Commit a final non-EOS token even at the cap. The next prompt
            # provides the turn delimiter exactly once for every lane.
            logits = forward(token, step, [not done for done in ended], refresh)
        results = {}
        prompt_ids = prompt[0].tolist()
        for j, method in enumerate(POLICIES):
            visible = seqs[j][:-1] if ended[j] else seqs[j]
            history[j].extend(prompt_ids + visible)
            text = runner.tokenizer.decode(visible, skip_special_tokens=False)
            final = extract(text if turn == 2 else "</think>" + text, ended[j])
            results[method] = dict(tokens=seqs[j], eos=ended[j], text=text, prediction=final,
                                   correct=exact(final, gold), refused=exact(final, "Unknown"),
                                   refresh_steps=refreshed[j], previous_history_sha256=previous[j],
                                   history_tokens=len(history[j]))
        lengths = [len(h) for h in history]
        if ((next_pos - initial_pos).tolist() != lengths or
                (valid[:, :past].sum(-1) - ids.shape[1]).tolist() != lengths):
            raise RuntimeError("Padding entered text history or shifted rotary positions")
        logs.append(dict(turn=turn, question=question, gold=gold, source=source, seed=turn_seed,
                         prompt_ids=prompt_ids, limit=maximum, results=results))
    return dict(turns=logs, visual=end-start, k=k)


def summarize(sessions):
    n = len(sessions)
    yes = sum(s["answerable"] for s in sessions)
    if not n or yes * 2 != n:
        raise ValueError("Expected balanced fifth turns")
    results = {}
    for method in POLICIES:
        rows = [[turn["results"][method] for turn in s["turns"]] for s in sessions]
        answerable_rows = [r[-1] for s, r in zip(sessions, rows) if s["answerable"]]
        unavailable_rows = [r[-1] for s, r in zip(sessions, rows) if not s["answerable"]]
        results[method] = dict(
            correct_by_turn=[sum(r[t]["correct"] for r in rows) for t in range(5)],
            truncated_by_turn=[sum(not r[t]["eos"] for r in rows) for t in range(5)],
            mean_t2_4=sum(r[t]["correct"] for r in rows for t in (1, 2, 3)) / (3*n),
            correct_refusal=sum(r["refused"] for r in unavailable_rows) / (n - yes),
            false_refusal=sum(r["refused"] for r in answerable_rows) / yes,
            answerable_correct=sum(r["correct"] for r in answerable_rows) / yes,
            refreshes=sum(len(t["refresh_steps"]) for r in rows for t in r),
        )
    return dict(protocol="local-five-turn-v1", charts=n, answerable=yes, methods=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/content/Qwen3-VL-4B-Thinking")
    parser.add_argument("--data", type=Path, default=Path("/content/val.parquet"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--short-limit", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 2 <= args.count <= 200 or args.count % 2 or min(args.limit, args.short_limit) < 1:
        parser.error("Use a positive token limit and an even number of Dev images from 2 to 200")
    import pyarrow.parquet as pq
    import torch
    from PIL import Image
    from experiments.ch4.probe import (MultiTurnSessionRunner, load_frozen_ch3_config,
                                       load_isolated_charxiv_split, load_qwen_vl_backbone)

    args.out.mkdir(parents=True, exist_ok=False)
    records, split = load_isolated_charxiv_split(args.data, max_sessions=args.count)
    fields = ["num_subplots", "subplot_row", "subplot_col", "subplot_loc"]
    fields += [f"descriptive_{kind}{i}" for i in range(1, 5) for kind in ("q", "a")]
    meta = pq.read_table(args.data, columns=fields).to_pylist()
    model, processor = load_qwen_vl_backbone(args.model, "cuda", "bfloat16", 256*28**2, 1024*28**2)
    runner = MultiTurnSessionRunner(model, processor)
    config, _ = load_frozen_ch3_config(Path("configs/frozen_ch3.yaml"), tier="standard",
                                       record_oracle_recall=False)
    sessions = []
    for index, record in enumerate(records):
        raw = record.pop("image_bytes")
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        available = answerable(index, args.seed)
        tasks = questions(record, meta[record["row_idx"]], image, available)
        with torch.inference_mode():
            session = run_dialogue(runner, config, image, tasks, args.seed + index, args.limit, args.short_limit)
        session.update(row_idx=record["row_idx"], image_id=record["image_id"], seed=args.seed + index,
                       answerable=available, image_sha256=hashlib.sha256(raw).hexdigest())
        sessions.append(session)
        (args.out / f"{index}.json").write_text(json.dumps(session), encoding="utf-8")
        print(index, session["row_idx"], [t["source"] for t in session["turns"]], flush=True)
    summary = summarize(sessions)
    summary.update(split=split, seed=args.seed, limit=args.limit, short_limit=args.short_limit)
    text = json.dumps(summary, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
