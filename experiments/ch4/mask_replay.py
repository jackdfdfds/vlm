"""Compare physical A20 to full-storage masks, outside timed trials.

All passes consume the same greedy Full tokens. Check an on-device gather
in physical slot order, then compare masks with forced and independent routes.
Only identifiers, hashes and aggregate diagnostics leave the GPU session.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.ch4.system_decode import (
    Cache, PAGE, due, eos_positions, greedy_tokens, inputs, trace_hash,
)


def page_agreement(left, right, steps, num_pages):
    """Count selected pages independently per request/head, ignoring slot order."""
    count = 0
    exact = 0
    common = 0
    total = 0
    if len(left) != len(right) or len(left) != 4 * (steps // 20 + 1):
        raise ValueError("Expected four layer groups at prefill and every 20 steps")
    shape = left[0][2].shape
    for index, ((t, i, a), (u, j, b)) in enumerate(zip(left, right)):
        if (t != u or t != (index // 4) * 20 or i != j or i != 4 + 8*(index % 4)
                or a.ndim != 2 or a.shape != shape or a.shape != b.shape or not a.size):
            raise ValueError("Different decision schedule or geometry")
        for pages in (a, b):
            if (pages.dtype.kind not in "iu" or (pages < 0).any() or (pages >= num_pages).any()
                    or np.any(np.diff(np.sort(pages, axis=1), axis=1) == 0)):
                raise ValueError("Bad page set")
        matches = (a[:, :, None] == b[:, None, :]).any(-1)
        if t == 0:
            if not matches.all():
                raise ValueError("Mismatched initial sets")
            continue
        exact += int(matches.all(-1).sum())
        count += len(a)
        common += int(matches.sum())
        total += a.size
    if not total:
        raise ValueError("No refresh after prefill")
    return dict(head_sets=count, identical_head_sets=exact, page_slots=total,
                common_pages=common, overlap=common / total)


def agreement(physical, masked):
    """Compare predictions after consuming each input. Step zero is prefill."""
    if (physical.shape != masked.shape or physical.ndim != 2 or len(physical) <= 20
            or not physical.size or not np.array_equal(physical[0], masked[0])):
        raise ValueError("Different prediction geometry or initial logits argmax")
    same = physical[1:] == masked[1:]
    due_steps = np.arange(1, len(physical)) % 20 == 0
    return dict(predictions=same.size, identical=int(same.sum()), fraction=float(same.mean()),
                refresh_predictions=same[due_steps].size,
                identical_at_refresh=int(same[due_steps].sum()),
                identical_by_request=same.sum(0).tolist(),
                first_difference=[None if s.all() else int((~s).argmax()+1) for s in same.T])


def check_visibility(mask, index, selected):
    """Read the mask back, independently building the expected set on CPU."""
    rows = mask.reshape(-1, mask.shape[-1])
    pages = index.reshape(-1, PAGE)
    allowed = np.ones(rows.shape, dtype=bool)
    allowed[:, index] = False
    allowed[np.arange(len(rows))[:, None], pages[selected].reshape(len(rows), -1)] = True
    if not np.array_equal(allowed, rows):
        raise AssertionError("Incorrect visibility of a page, anchor or text position")


class Masked(Cache):
    """Use the same prefill, directory, and layer groups, keeping original KV order."""
    def archive(self, i, qpre, q, kpre, k, v):
        super().archive(i, qpre, q, kpre, k, v)
        if i >= self.shallow:
            # No CPU page fetches. Use the original prefill tensors as the reference.
            del self.cpu[i]
            self.kv[i] = []
            for data in (k, v):
                buf = data.new_empty((self.batch, self.h, self.prompt + self.steps, self.d))
                buf[:, :, :self.prompt].copy_(data)
                self.kv[i].append(buf)

    def decode(self, ids, step, forced, packed):
        from vlm_shelf.engine.backbone_adapter import sdpa_or_flash_attention
        t, a = self.t, self.a
        past = self.prompt + step - 1
        x = a.vl_model.get_input_embeddings()(ids)
        cos, sin = a.rotary_emb(x, self.tracker.advance_text_tokens(1))
        mask = None
        positions = None
        for i, layer in enumerate(a.lm.layers):
            pre, q, _, k, v = a.project_qkv(i, layer.input_layernorm(x), cos, sin)
            keys, values = self.kv[i]
            keys[:, :, past:past+1].copy_(k)
            values[:, :, past:past+1].copy_(v)
            if i in self.directory:
                if due("A20", step):
                    if forced is None:
                        resident = t.cat((keys.index_select(2, self.keep),
                                          keys[:, :, self.prompt:past+1]), dim=2)
                        selected = self.route(i, pre, q, resident)
                        self.active[i] = selected.cpu().numpy().reshape(-1, self.k)
                    else:
                        self.active[i] = forced[step, i]
                    self.history.append((step, i, self.active[i].copy()))
                    self.selected_ids[i] = t.as_tensor(self.active[i], device=a.device)
                pages = self.selected_ids[i].view(self.batch, self.h, self.k)
                selected = self.index.view(-1, PAGE)[pages].flatten(2)
                if packed:
                    kept = t.cat((self.keep, t.arange(self.prompt, past+1, device=a.device)))
                    order = t.cat((selected, kept.expand(self.batch, self.h, -1)), dim=2)
                    positions = order.unsqueeze(-1).expand(-1, -1, -1, self.d)
                else:
                    mask = t.ones((self.batch, self.h, past), device=a.device, dtype=t.bool)
                    mask[:, :, self.index] = False
                    mask.scatter_(2, selected, True)
                    if step == 1 or due("A20", step):
                        check_visibility(mask.cpu().numpy(), self.index.cpu().numpy(), self.active[i])
                        self.visibility_checks += 1
            if positions is not None:
                keys, values = (buf.gather(2, positions) for buf in (keys, values))
            else:
                keys, values = keys[:, :, :past+1], values[:, :, :past+1]
            attention = sdpa_or_flash_attention(
                q, keys, values, scaling=float(layer.self_attn.scaling), past_len=keys.size(2)-1,
                past_valid_mask=mask, use_flash_if_cuda=False)
            x = a.finish_decoder_layer(i, x, attention)
        return a.compute_logits(x[:, -1:])[:, -1].argmax(-1)


def replay(runner, cfg, encoded, tokens, mode, forced=None):
    import torch
    ids = encoded["input_ids"].to(runner.adapter.device)
    grid = encoded["image_grid_thw"]
    physical = mode == "A20"
    cls = Cache if physical else Masked
    cache = cls(runner, cfg, "A20" if physical else "T", *tokens.shape, ids, grid)
    cache.visibility_checks = 0
    predictions = [cache.forward(ids, pixels=encoded["pixel_values"], grid=grid)]
    if physical:
        cache.check()
    else:
        cache.selected_ids = {i: torch.as_tensor(p, device=ids.device) for i, p in cache.active.items()}
    for step in range(1, tokens.size(1)+1):
        token = tokens[:, step-1:step]
        if physical:
            pred = cache.forward(token, step=step)
            if due("A20", step):
                cache.check()
        else:
            pred = cache.decode(token, step, forced, packed=mode == "gpu_gather")
        predictions.append(pred)
    values = torch.stack(predictions).cpu().numpy()
    print(mode, "done", len(cache.history), flush=True)
    geometry = dict(deep_layers=len(cache.kv) - cache.shallow, groups=len(cache.directory),
                    kv_heads=cache.h, k=cache.k, num_pages=cache.pages,
                    prompt_tokens=cache.prompt, visual_tokens=cache.nvis)
    return values, cache.history, geometry, cache.visibility_checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("/content/val.parquet"))
    p.add_argument("--model", default="/content/Qwen3-VL-4B-Thinking")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--steps", type=int, default=1024)
    args = p.parse_args()
    if args.steps < 20 or args.out.exists():
        p.error("Use at least 20 steps and a new output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    import torch
    import transformers
    from experiments.ch4.exp_ch4_gates_g1_g2 import (
        MultiTurnSessionRunner, load_frozen_ch3_config, load_isolated_charxiv_split,
        load_qwen_vl_backbone)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    records, _ = load_isolated_charxiv_split(args.data, max_sessions=4)
    cfg, _ = load_frozen_ch3_config(Path("configs/frozen_ch3.yaml"), tier="standard")
    model, processor = load_qwen_vl_backbone(args.model, "cuda", "bfloat16", 256*28**2, 1024*28**2)
    runner = MultiTurnSessionRunner(model, processor)
    with torch.inference_mode():
        encoded, _ = inputs(runner, records, 4, 1, 512, args.steps, full_replay=True)
        tokens = greedy_tokens(runner, cfg, encoded, args.steps)
        values, history, geometry, _ = replay(runner, cfg, encoded, tokens, "A20")
        source = tokens.cpu().numpy()
        result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                      transformers=transformers.__version__, model=Path(args.model).name,
                      dev_rows=[r["row_idx"] for r in records], images=1, batch=4, side=512,
                      steps=args.steps, checks_per_deep_layer=1+args.steps//20, **geometry,
                      first_eos_positions=eos_positions(source, runner.adapter.meta.eos_token_ids),
                      token_sha256=hashlib.sha256(source.tobytes()).hexdigest(),
                      route_sha256=trace_hash(history),
                      argmax_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                      scope="Full greedy replay. Agreement excludes prefill, hashes include it. "
                            "Physical A20 slots verified at each update. GPU gather and fixed "
                            "mask use A20 decisions. No timing or free-generation accuracy.")
        fixed = {(t, i): v for t, i, v in history}
        for mode, forced in [("gpu_gather", fixed), ("fixed_pages", fixed),
                             ("independent_pages", None)]:
            pred, routes, layout, checks = replay(runner, cfg, encoded, tokens, mode, forced)
            if layout != geometry or (mode != "gpu_gather" and checks != len(history)):
                raise ValueError("Inconsistent layout or missing mask checks")
            pages = page_agreement(history, routes, args.steps, geometry["num_pages"])
            if forced is not None and trace_hash(routes) != result["route_sha256"]:
                raise ValueError("Forced page replay diverged")
            result[mode] = dict(pages=pages, predictions=agreement(values, pred),
                                mask_checks=checks, route_sha256=trace_hash(routes),
                                argmax_sha256=hashlib.sha256(pred.tobytes()).hexdigest())
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
