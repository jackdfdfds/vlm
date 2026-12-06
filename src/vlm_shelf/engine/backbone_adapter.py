"""Non-destructive backbone adapter for Qwen2.5-VL and Qwen3-VL on transformers 5.x."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F

from vlm_shelf.mrope import apply_forward_mrope

_HAS_FLASH_ATTN = importlib.util.find_spec("flash_attn") is not None
if _HAS_FLASH_ATTN:
    from flash_attn import flash_attn_func  # type: ignore


@dataclass
class BackboneMeta:
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    spatial_merge_size: int
    image_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    eos_token_ids: list[int]
    is_qwen3_vl: bool


def sdpa_or_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scaling: float,
    past_len: int,
    use_flash_if_cuda: bool = True,
    past_valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact bottom-right causal attention supporting GQA, FA2, and CPU/GPU SDPA.

    Args:
        q: `(B, H_q, q_len, D)`
        k: `(B, H_kv, kv_len, D)` where `kv_len = past_len + q_len`
        v: `(B, H_kv, kv_len, D)`
        scaling: `1 / sqrt(D)`
        past_len: Number of cached past tokens strictly preceding `q`.
        past_valid_mask: Optional `(B, H_kv, past_len)` bool mask (used ONLY for non-aligned
            per-KV-head padded ablations; `None` on zero-pad aligned runs -> zero overhead!).
    Returns:
        `(B, q_len, H_q * D)` contiguous output ready for `o_proj`.
    """
    bsz, h_q, q_len, dim = q.shape
    h_kv = k.shape[1]
    kv_len = k.shape[2]
    use_gqa = h_q != h_kv

    if past_valid_mask is not None:
        # Masked SDPA path (only triggered for non-aligned ragged per-KV-head ablations)
        valid_full = torch.ones((bsz, h_kv, q_len, kv_len), dtype=torch.bool, device=q.device)
        if past_len > 0:
            valid_full[:, :, :, :past_len] = past_valid_mask.to(device=q.device).unsqueeze(2)
        if q_len > 1 and kv_len >= q_len:
            tril = torch.tril(torch.ones((q_len, q_len), dtype=torch.bool, device=q.device))
            valid_full[:, :, :, kv_len - q_len :] = tril.view(1, 1, q_len, q_len)
        if use_gqa:
            g_gqa = h_q // h_kv
            valid_full = valid_full.repeat_interleave(g_gqa, dim=1)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=valid_full,
            dropout_p=0.0,
            is_causal=False,
            scale=scaling,
            enable_gqa=use_gqa,
        )
        return out.transpose(1, 2).reshape(bsz, q_len, h_q * dim).contiguous()

    if (
        use_flash_if_cuda
        and _HAS_FLASH_ATTN
        and q.device.type == "cuda"
        and q.dtype in (torch.float16, torch.bfloat16)
    ):
        # FlashAttention-2 natively applies bottom-right causal alignment!
        out = flash_attn_func(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=0.0,
            softmax_scale=scaling,
            causal=(q_len > 1),
        )
        return out.reshape(bsz, q_len, h_q * dim).contiguous()

    if q_len == 1:
        # Pure decode step: attend to all cached tokens without any mask tensor!
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=scaling,
            enable_gqa=use_gqa,
        )
    elif past_len == 0 and kv_len == q_len:
        # Fresh prefill with no past tokens: top-left == bottom-right causal!
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=True,
            scale=scaling,
            enable_gqa=use_gqa,
        )
    else:
        # Incremental prefill (past_len > 0 and q_len > 1): exact bottom-right causal mask
        mask = torch.ones((q_len, kv_len), dtype=torch.bool, device=q.device)
        if kv_len >= q_len:
            mask[:, kv_len - q_len :] = torch.tril(
                torch.ones((q_len, q_len), dtype=torch.bool, device=q.device)
            )
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask.view(1, 1, q_len, kv_len),
            dropout_p=0.0,
            is_causal=False,
            scale=scaling,
            enable_gqa=use_gqa,
        )

    return out.transpose(1, 2).reshape(bsz, q_len, h_q * dim).contiguous()


def compute_partial_qk_attention(
    q_sub: torch.Tensor,
    k_all: torch.Tensor,
    vis_slice: slice | torch.Tensor,
    scaling: float,
    causal_query_offsets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Materialize ONLY the query-to-visual attention block (O(|Q|*N_v), FlashAttn-safe).

    Returns:
        `(B, H_q, Q_sub, N_vis)` attention probabilities after softmax over permitted keys.
    """
    bsz, h_q, q_len, dim = q_sub.shape
    h_kv = k_all.shape[1]
    kv_len = k_all.shape[2]
    g_gqa = h_q // h_kv

    q_f = q_sub.float().view(bsz, h_kv, g_gqa, q_len, dim)
    k_f = k_all.float()  # (B, H_kv, kv_len, D)
    logits = torch.einsum("bhgqd,bhkd->bhgqk", q_f, k_f) * float(scaling)

    if causal_query_offsets is not None:
        # Mask out keys strictly after each query's causal position
        k_pos = torch.arange(kv_len, device=q_sub.device).view(1, 1, 1, 1, kv_len)
        q_pos = causal_query_offsets.to(device=q_sub.device).view(1, 1, 1, q_len, 1)
        logits = logits.masked_fill(k_pos > q_pos, float("-inf"))

    probs = torch.softmax(logits, dim=-1).view(bsz, h_q, q_len, kv_len)
    if isinstance(vis_slice, slice):
        return probs[:, :, :, vis_slice]
    return torch.index_select(probs, dim=-1, index=vis_slice.to(device=probs.device))


class BackboneAdapter:
    """Unified adapter over frozen `Qwen2_5_VLForConditionalGeneration` / `Qwen3VLForConditionalGeneration`."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.vl_model = model.model  # Qwen2_5_VLModel or Qwen3VLModel
        self.lm = self.vl_model.language_model
        self.lm_head = model.lm_head

        cls_name = model.__class__.__name__.lower()
        is_qwen3 = "qwen3" in cls_name

        cfg = model.config
        text_cfg = getattr(cfg, "text_config", cfg)
        vis_cfg = getattr(cfg, "vision_config", None)

        num_layers = int(text_cfg.num_hidden_layers)
        num_q_heads = int(text_cfg.num_attention_heads)
        num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", num_q_heads))
        head_dim = int(getattr(text_cfg, "head_dim", text_cfg.hidden_size // num_q_heads))
        hidden_size = int(text_cfg.hidden_size)
        spatial_merge = int(getattr(vis_cfg, "spatial_merge_size", 2)) if vis_cfg is not None else 2

        image_token_id = int(getattr(cfg, "image_token_id", 151655))
        vision_start_id = int(getattr(cfg, "vision_start_token_id", 151652))
        vision_end_id = int(getattr(cfg, "vision_end_token_id", 151653))

        eos_raw = getattr(cfg, "eos_token_id", getattr(text_cfg, "eos_token_id", 151645))
        if isinstance(eos_raw, (list, tuple)):
            eos_ids = [int(x) for x in eos_raw]
        elif eos_raw is not None:
            eos_ids = [int(eos_raw)]
        else:
            eos_ids = [151645]
        # Qwen chat template uses <|im_end|> (151645) as turn stop token
        if 151645 not in eos_ids and getattr(text_cfg, "vocab_size", 0) > 151645:
            eos_ids.append(151645)

        self.meta = BackboneMeta(
            num_layers=num_layers,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=hidden_size,
            spatial_merge_size=spatial_merge,
            image_token_id=image_token_id,
            vision_start_token_id=vision_start_id,
            vision_end_token_id=vision_end_id,
            eos_token_ids=eos_ids,
            is_qwen3_vl=is_qwen3,
        )

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    @property
    def rotary_emb(self) -> torch.nn.Module:
        return self.lm.rotary_emb

    def project_qkv(
        self,
        layer_idx: int,
        normed_hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run native q/k/v projections (including Qwen3 q_norm/k_norm) and M-RoPE.

        Returns:
            `(q_pre, q_post, k_pre, k_post, v)` all shaped `(B, H, L, D)`.
        """
        attn = self.lm.layers[layer_idx].self_attn
        bsz, q_len, _ = normed_hidden.shape
        head_dim = self.meta.head_dim

        q = attn.q_proj(normed_hidden).view(bsz, q_len, -1, head_dim)
        k = attn.k_proj(normed_hidden).view(bsz, q_len, -1, head_dim)
        v = attn.v_proj(normed_hidden).view(bsz, q_len, -1, head_dim)

        # Qwen3-VL applies RMSNorm to Q and K BEFORE RoPE!
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q = attn.q_norm(q)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k = attn.k_norm(k)

        q_pre = q.transpose(1, 2)
        k_pre = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos_u = cos.unsqueeze(1)
        sin_u = sin.unsqueeze(1)
        q_post = apply_forward_mrope(q_pre, cos_u, sin_u)
        k_post = apply_forward_mrope(k_pre, cos_u, sin_u)
        return q_pre, q_post, k_pre, k_post, v

    def finish_decoder_layer(
        self,
        layer_idx: int,
        residual: torch.Tensor,
        attn_out_flat: torch.Tensor,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Apply o_proj + residual + post_attention_layernorm + MLP (+ Qwen3 DeepStack)."""
        layer = self.lm.layers[layer_idx]
        attn_proj = layer.self_attn.o_proj(attn_out_flat)
        hidden = residual + attn_proj
        residual_mlp = hidden
        hidden = layer.post_attention_layernorm(hidden)
        hidden = layer.mlp(hidden)
        hidden = residual_mlp + hidden

        # Qwen3-VL DeepStack visual residual injection after layers 0, 1, 2
        if (
            deepstack_visual_embeds is not None
            and visual_pos_masks is not None
            and layer_idx < len(deepstack_visual_embeds)
            and hasattr(self.lm, "_deepstack_process")
        ):
            hidden = self.lm._deepstack_process(
                hidden,
                visual_pos_masks,
                deepstack_visual_embeds[layer_idx],
            )
        return hidden

    def build_multimodal_embeds(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[list[torch.Tensor]], Optional[torch.Tensor]]:
        """Embed tokens and scatter vision encoder features into `inputs_embeds`.

        Returns:
            `(inputs_embeds, visual_pos_masks, deepstack_embeds, image_embeds_flat)`
        """
        inputs_embeds = self.vl_model.get_input_embeddings()(input_ids)
        visual_pos_masks = None
        deepstack_embeds = None
        image_embeds_flat = None

        if pixel_values is not None and image_grid_thw is not None:
            img_out = self.vl_model.get_image_features(
                pixel_values.to(device=self.device, dtype=self.dtype),
                image_grid_thw.to(device=self.device),
                return_dict=True,
            )
            if hasattr(img_out, "pooler_output"):
                pooler = img_out.pooler_output
                if isinstance(pooler, (list, tuple)):
                    image_embeds_flat = torch.cat(pooler, dim=0)
                else:
                    image_embeds_flat = pooler
                if hasattr(img_out, "deepstack_features") and img_out.deepstack_features is not None:
                    deepstack_embeds = [
                        torch.cat(feat, dim=0) if isinstance(feat, (list, tuple)) else feat
                        for feat in img_out.deepstack_features
                    ]
            elif isinstance(img_out, tuple):
                first = img_out[0]
                image_embeds_flat = torch.cat(first, dim=0) if isinstance(first, (list, tuple)) else first
                if len(img_out) > 1 and isinstance(img_out[1], (list, tuple)):
                    deepstack_embeds = [
                        torch.cat(feat, dim=0) if isinstance(feat, (list, tuple)) else feat
                        for feat in img_out[1]
                    ]
            else:
                image_embeds_flat = img_out

            image_embeds_flat = image_embeds_flat.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            image_mask = input_ids == self.meta.image_token_id
            visual_pos_masks = image_mask
            inputs_embeds = inputs_embeds.masked_scatter(
                image_mask.unsqueeze(-1).expand_as(inputs_embeds),
                image_embeds_flat,
            )

        return inputs_embeds, visual_pos_masks, deepstack_embeds, image_embeds_flat

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normed = self.lm.norm(hidden_states)
        return self.lm_head(normed)
