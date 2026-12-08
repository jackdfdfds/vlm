"""Unified Multi-Turn & Multi-Image VLM Session Runner (Chapter 3).

Supports:
- Qwen2.5-VL and Qwen3-VL backbones on transformers 5.24.1 (CPU or GPU)
- Causal separation of image prefix (write-once layer-streaming offload) and turn query prefill
- Multi-turn conversation history retaining model's own generated predictions
- Mid-conversation dynamic multi-image insertion (MMDU Table 3.3)
- Turn-wise Refresh baselines (FastV / PyramidDrop) with genuine re-prefill latency measurement
- Deterministic Greedy Decoding (`do_sample=False`)
- Offline ground-truth answer NLL evaluation for PersistRoute Delta-NLL diagnostics (Table 3.2)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn.functional as F

from vlm_shelf.baselines.base import VisualMemoryPolicy
from vlm_shelf.engine.backbone_adapter import BackboneAdapter
from vlm_shelf.mrope import SessionPositionTracker
from vlm_shelf.profiling import (
    SessionProfile,
    SyncTimer,
    TurnProfile,
    get_host_rss_gb,
    read_peak_gpu_mem_gb,
    reset_peak_memory,
)


@dataclass
class TurnInput:
    question: str
    new_images: list[Any] = field(default_factory=list)  # PIL Images introduced on this turn
    ground_truth: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnOutput:
    turn_idx: int
    question: str
    prediction: str
    generated_token_ids: list[int]
    profile: TurnProfile


@dataclass
class SessionOutput:
    session_id: str
    method: str
    turns: list[TurnOutput]
    profile: SessionProfile
    retained_visual_mask: torch.Tensor
    turn_active_visual_masks: list[torch.Tensor] = field(default_factory=list)
    extra_diagnostics: dict[str, Any] = field(default_factory=dict)


class MultiTurnSessionRunner:
    """Executes multi-turn, multi-image VLM sessions under any `VisualMemoryPolicy`."""

    def __init__(
        self,
        model: torch.nn.Module,
        processor: Any,
        system_prompt: str = "You are a helpful assistant.",
        max_new_tokens: int = 48,
    ) -> None:
        self.adapter = BackboneAdapter(model)
        self.processor = processor
        self.tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens

        # Cache standard Qwen chat template token IDs
        self._sys_prefix_ids = self._encode_text(
            f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"
        )
        self._user_start_ids = self._encode_text("<|im_start|>user\n")
        self._assistant_start_ids = self._encode_text("<|im_end|>\n<|im_start|>assistant\n")
        self._turn_end_ids = self._encode_text("<|im_end|>\n")

    def _encode_text(self, text: str) -> torch.Tensor:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor([ids], dtype=torch.long, device=self.adapter.device)

    def _prepare_image_segment(
        self,
        image_pil: Any,
        prepend_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Use the official Qwen processor to produce exact `<|vision_start|><|image_pad|>...<|vision_end|>`
        token IDs, `pixel_values`, and `image_grid_thw` for a single image.
        """
        img_tag = "<|vision_start|><|image_pad|><|vision_end|>"
        proc_out = self.processor(
            text=[img_tag],
            images=[image_pil],
            return_tensors="pt",
            padding=False,
        )
        img_ids = proc_out["input_ids"].to(device=self.adapter.device)
        pixel_values = proc_out["pixel_values"]
        image_grid_thw = proc_out["image_grid_thw"]
        if prepend_ids is not None and prepend_ids.numel() > 0:
            img_ids = torch.cat([prepend_ids.to(self.adapter.device), img_ids], dim=1)
        return img_ids, pixel_values, image_grid_thw

    @torch.inference_mode()
    def _run_decoder_layers(
        self,
        policy: VisualMemoryPolicy,
        phase: str,
        inputs_embeds: torch.Tensor,
        position_ids_3d: torch.Tensor,
        vis_span: Optional[tuple[int, int]] = None,
        query_mask: Optional[torch.Tensor] = None,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_embeds: Optional[list[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Run all decoder layers through `policy.forward_layer` and return last hidden states."""
        cos, sin = self.adapter.rotary_emb(inputs_embeds, position_ids_3d)
        hidden = inputs_embeds
        for layer_idx in range(self.adapter.meta.num_layers):
            layer = self.adapter.lm.layers[layer_idx]
            residual = hidden
            normed = layer.input_layernorm(hidden)
            q_pre, q_post, k_pre, k_post, v = self.adapter.project_qkv(layer_idx, normed, cos, sin)
            attn_out = policy.forward_layer(
                layer_idx=layer_idx,
                phase=phase,
                q_pre=q_pre,
                q_post=q_post,
                k_pre=k_pre,
                k_post=k_post,
                v=v,
                scaling=float(layer.self_attn.scaling),
                vis_span=vis_span,
                query_mask=query_mask,
            )
            hidden = self.adapter.finish_decoder_layer(
                layer_idx=layer_idx,
                residual=residual,
                attn_out_flat=attn_out,
                visual_pos_masks=visual_pos_masks,
                deepstack_visual_embeds=deepstack_embeds,
            )
            del residual, normed, q_pre, q_post, k_pre, k_post, v, attn_out
        return hidden

    @torch.inference_mode()
    def _ingest_image_prefix(
        self,
        policy: VisualMemoryPolicy,
        pos_tracker: SessionPositionTracker,
        image_pil: Any,
        prepend_ids: Optional[torch.Tensor] = None,
    ) -> None:
        img_ids, pixel_values, image_grid_thw = self._prepare_image_segment(
            image_pil=image_pil, prepend_ids=prepend_ids
        )
        seg_pos = pos_tracker.advance_multimodal_segment(img_ids, image_grid_thw=image_grid_thw)
        inputs_embeds, visual_pos_masks, deepstack_embeds, image_embeds_flat = (
            self.adapter.build_multimodal_embeds(
                input_ids=img_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
        )
        assert len(seg_pos.visual_spans) == 1
        s, e, (llm_t, llm_h, llm_w) = seg_pos.visual_spans[0]
        _ = llm_t
        policy.prepare_image_metadata(
            grid_h=llm_h,
            grid_w=llm_w,
            vis_pos_ids_3d=seg_pos.position_ids_3d[:, :, s:e],
            vis_embeds=image_embeds_flat,
            image_pil=image_pil,
        )
        pos_3d_in = seg_pos.position_ids_3d
        vis_span_in = (s, e)
        keep_vis_local = (
            policy.get_input_visual_keep_indices()
            if hasattr(policy, "get_input_visual_keep_indices")
            else None
        )
        if keep_vis_local is not None:
            # Authentic input-level visual token pruning (FocusUI / HistPrune-GUI):
            # drops non-selected visual tokens BEFORE Layer 0 while preserving surviving
            # tokens' original 3D M-RoPE position IDs!
            seq_len = int(inputs_embeds.shape[1])
            dev = inputs_embeds.device
            keep_local_dev = keep_vis_local.to(device=dev, dtype=torch.long)
            parts: list[torch.Tensor] = []
            if s > 0:
                parts.append(torch.arange(0, s, dtype=torch.long, device=dev))
            parts.append(s + keep_local_dev)
            if e < seq_len:
                parts.append(torch.arange(e, seq_len, dtype=torch.long, device=dev))
            keep_seq = torch.cat(parts, dim=0)
            inputs_embeds = torch.index_select(inputs_embeds, dim=1, index=keep_seq)
            pos_3d_in = torch.index_select(pos_3d_in, dim=2, index=keep_seq)
            if visual_pos_masks is not None:
                visual_pos_masks = torch.index_select(visual_pos_masks, dim=1, index=keep_seq)
            if deepstack_embeds is not None:
                deepstack_embeds = [
                    torch.index_select(ds, dim=0, index=keep_local_dev) for ds in deepstack_embeds
                ]
            vis_span_in = (s, s + int(keep_local_dev.numel()))

        self._run_decoder_layers(
            policy=policy,
            phase="image_prefix",
            inputs_embeds=inputs_embeds,
            position_ids_3d=pos_3d_in,
            vis_span=vis_span_in,
            visual_pos_masks=visual_pos_masks,
            deepstack_embeds=deepstack_embeds,
        )
        policy.commit_image_metadata()

    @torch.inference_mode()
    def _run_text_segment(
        self,
        policy: VisualMemoryPolicy,
        pos_tracker: SessionPositionTracker,
        token_ids: torch.Tensor,
        phase: str,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pos_3d = pos_tracker.advance_text_tokens(int(token_ids.shape[1]))
        embeds = self.adapter.vl_model.get_input_embeddings()(token_ids)
        return self._run_decoder_layers(
            policy=policy,
            phase=phase,
            inputs_embeds=embeds,
            position_ids_3d=pos_3d,
            query_mask=query_mask,
        )

    @torch.inference_mode()
    def _greedy_decode(
        self,
        policy: VisualMemoryPolicy,
        pos_tracker: SessionPositionTracker,
        first_token_id: int,
        max_new_tokens: int,
    ) -> tuple[list[int], float]:
        """Deterministic Greedy Decoding (`do_sample=False`) with boundary-only timing (ZERO per-token SyncTimer!)."""
        eos_set = set(self.adapter.meta.eos_token_ids)
        generated = [first_token_id]
        if first_token_id in eos_set or max_new_tokens <= 1:
            return generated, 0.0

        cur_tok = first_token_id
        tok_buf = torch.empty((1, 1), dtype=torch.long, device=self.adapter.device)
        with SyncTimer(self.adapter.device) as t_dec:
            for _ in range(max_new_tokens - 1):
                tok_buf.fill_(cur_tok)
                hidden = self._run_text_segment(
                    policy=policy,
                    pos_tracker=pos_tracker,
                    token_ids=tok_buf,
                    phase="decode",
                )
                logits = self.adapter.compute_logits(hidden[:, -1:, :])
                next_tok = int(torch.argmax(logits[0, -1], dim=-1).item())
                generated.append(next_tok)
                cur_tok = next_tok
                if next_tok in eos_set:
                    break
        return generated, t_dec.elapsed_ms

    @torch.inference_mode()
    def run_session(
        self,
        policy: VisualMemoryPolicy,
        turns: list[TurnInput],
        session_id: str = "session_0",
        max_new_tokens: Optional[int] = None,
    ) -> SessionOutput:
        """Run a full multi-turn (optionally multi-image) conversation under `policy`."""
        max_tok = max_new_tokens if max_new_tokens is not None else self.max_new_tokens
        reset_peak_memory(self.adapter.device)

        pos_tracker = SessionPositionTracker(
            batch_size=1,
            spatial_merge_size=self.adapter.meta.spatial_merge_size,
            image_token_id=self.adapter.meta.image_token_id,
            vision_start_token_id=self.adapter.meta.vision_start_token_id,
            device=self.adapter.device,
        )
        policy.reset(self.adapter, batch_size=1)

        turn_outputs: list[TurnOutput] = []
        turn_active_masks: list[torch.Tensor] = []
        history_turns: list[tuple[TurnInput, str]] = []
        eos_set = set(self.adapter.meta.eos_token_ids)
        session_started_text = False
        session_e2e_ms = 0.0

        for t_idx, turn in enumerate(turns):
            # Turn-wise Refresh baselines (e.g. FastV Refresh, PDrop Refresh) rebuild from scratch
            # on every turn t >= 1 so visual selection adapts to Q_t (paying real refresh latency!).
            if policy.requires_turn_refresh and t_idx > 0:
                policy.reset(self.adapter, batch_size=1)
                pos_tracker.reset(batch_size=1, device=self.adapter.device)
                session_started_text = False

            policy.on_turn_start(t_idx, image_pils=turn.new_images)
            t_prefill = SyncTimer(self.adapter.device)
            with t_prefill:
                if policy.requires_turn_refresh and t_idx > 0:
                    for h_idx, (h_turn, h_ans) in enumerate(history_turns):
                        prepend = (
                            torch.cat([self._sys_prefix_ids, self._user_start_ids], dim=1)
                            if not session_started_text
                            else self._user_start_ids
                        )
                        session_started_text = True
                        if h_turn.new_images:
                            for img_i, img_pil in enumerate(h_turn.new_images):
                                self._ingest_image_prefix(
                                    policy,
                                    pos_tracker,
                                    img_pil,
                                    prepend_ids=prepend if img_i == 0 else None,
                                )
                            q_hist_ids = torch.cat(
                                [
                                    self._encode_text(h_turn.question),
                                    self._assistant_start_ids,
                                    self._encode_text(h_ans),
                                    self._turn_end_ids,
                                ],
                                dim=1,
                            )
                        else:
                            q_hist_ids = torch.cat(
                                [
                                    prepend,
                                    self._encode_text(h_turn.question),
                                    self._assistant_start_ids,
                                    self._encode_text(h_ans),
                                    self._turn_end_ids,
                                ],
                                dim=1,
                            )
                        self._run_text_segment(
                            policy, pos_tracker, q_hist_ids, phase="image_prefix"
                        )

                prepend_cur = (
                    torch.cat([self._sys_prefix_ids, self._user_start_ids], dim=1)
                    if not session_started_text
                    else self._user_start_ids
                )
                session_started_text = True

                raw_q_str = str(
                    turn.metadata.get("raw_question")
                    or turn.question.split("\nAnswer ")[0].strip()
                    or turn.question
                )
                raw_q_ids = self._encode_text(raw_q_str)
                if turn.new_images:
                    for img_i, img_pil in enumerate(turn.new_images):
                        self._ingest_image_prefix(
                            policy,
                            pos_tracker,
                            img_pil,
                            prepend_ids=prepend_cur if img_i == 0 else None,
                        )
                    q_body_ids = self._encode_text(turn.question)
                    q_full_ids = torch.cat([q_body_ids, self._assistant_start_ids], dim=1)
                    q_mask = torch.zeros((q_full_ids.shape[1],), dtype=torch.bool)
                    raw_len = min(int(q_body_ids.shape[1]), int(raw_q_ids.shape[1]))
                    q_mask[:raw_len] = True
                    q_mask[-1] = True
                else:
                    q_body_ids = self._encode_text(turn.question)
                    q_full_ids = torch.cat(
                        [prepend_cur, q_body_ids, self._assistant_start_ids], dim=1
                    )
                    q_mask = torch.zeros((q_full_ids.shape[1],), dtype=torch.bool)
                    offset_q = int(prepend_cur.shape[1])
                    raw_len = min(int(q_body_ids.shape[1]), int(raw_q_ids.shape[1]))
                    q_mask[offset_q : offset_q + raw_len] = True
                    q_mask[-1] = True

                # Precompute query index tensor ONCE on device so layer loops do zero nonzero() / .item()!
                q_idx_dev = torch.nonzero(q_mask, as_tuple=False).squeeze(-1).to(self.adapter.device)

                hidden_q = self._run_text_segment(
                    policy=policy,
                    pos_tracker=pos_tracker,
                    token_ids=q_full_ids,
                    phase="query_prefill",
                    query_mask=q_idx_dev,
                )
                first_logits = self.adapter.compute_logits(hidden_q[:, -1:, :])
                first_tok = int(torch.argmax(first_logits[0, -1], dim=-1).item())

            prefill_ms = t_prefill.elapsed_ms

            # Autoregressive greedy decoding (timed once at turn boundary)
            gen_ids, decode_ms = self._greedy_decode(
                policy=policy,
                pos_tracker=pos_tracker,
                first_token_id=first_tok,
                max_new_tokens=max_tok,
            )

            # Close assistant turn in KV cache with exact Qwen chat template tokens
            close_ms = 0.0
            if not policy.requires_turn_refresh:
                with SyncTimer(self.adapter.device) as t_close:
                    last_tok_t = torch.tensor(
                        [[gen_ids[-1]]], dtype=torch.long, device=self.adapter.device
                    )
                    if gen_ids[-1] in eos_set:
                        close_ids = torch.cat([last_tok_t, self._encode_text("\n")], dim=1)
                    else:
                        close_ids = torch.cat([last_tok_t, self._turn_end_ids], dim=1)
                    self._run_text_segment(
                        policy=policy,
                        pos_tracker=pos_tracker,
                        token_ids=close_ids,
                        phase="decode",
                    )
                close_ms = t_close.elapsed_ms

            session_e2e_ms += prefill_ms + decode_ms + close_ms

            # Commit decode workspace & settle deferred CUDA events AFTER boundary sync (zero stalls!)
            policy.on_turn_end()
            # Capture active GPU visual visibility mask for Turn t BEFORE untimed diagnostics
            turn_active_masks.append(policy.get_turn_active_visual_mask())
            # Execute optional untimed oracle recall strictly OUTSIDE TTFT/TPOT/E2E timers!
            policy.run_untimed_turn_diagnostics()

            clean_ids = [tid for tid in gen_ids if tid not in eos_set]
            pred_text = self.tokenizer.decode(clean_ids, skip_special_tokens=True).strip()
            history_turns.append((turn, pred_text))

            extra = policy.get_extra_diagnostics()
            t_prof = TurnProfile(
                turn_idx=t_idx,
                ttft_ms=prefill_ms if t_idx == 0 else 0.0,
                prefill_ms=prefill_ms,
                decode_ms=decode_ms,
                routing_ms=policy.last_routing_ms,
                h2d_transfer_ms=policy.last_h2d_ms,
                generated_tokens=len(gen_ids),
                pcie_transfer_mb=policy.last_pcie_bytes / (1024.0 * 1024.0),
                pcie_transfer_count=policy.last_pcie_transfer_count,
                active_visual_pages=int(
                    len(extra.get("last_selected_pages_by_group", {}).get(0, []))
                ),
                total_shelf_pages=int(extra.get("total_shelf_pages", 0)),
            )
            turn_outputs.append(
                TurnOutput(
                    turn_idx=t_idx,
                    question=turn.question,
                    prediction=pred_text,
                    generated_token_ids=clean_ids,
                    profile=t_prof,
                )
            )

        mem_stats = policy.get_memory_stats()
        extra_diag = policy.get_extra_diagnostics()
        sess_prof = SessionProfile(
            method=policy.name,
            device_type=self.adapter.device.type,
            ttft_ms=turn_outputs[0].profile.prefill_ms if turn_outputs else 0.0,
            total_prefill_ms=sum(t.profile.prefill_ms for t in turn_outputs),
            total_decode_ms=sum(t.profile.decode_ms for t in turn_outputs),
            total_routing_ms=float(extra_diag.get("total_routing_ms", sum(t.profile.routing_ms for t in turn_outputs))),
            total_h2d_ms=float(extra_diag.get("total_h2d_ms", sum(t.profile.h2d_transfer_ms for t in turn_outputs))),
            session_e2e_ms=session_e2e_ms,
            total_generated_tokens=sum(t.profile.generated_tokens for t in turn_outputs),
            live_visual_kv_mb=mem_stats["live_visual_kv_mb"],
            full_visual_kv_mb=mem_stats["full_visual_kv_mb"],
            cpu_shelf_mb=mem_stats["cpu_shelf_mb"],
            gpu_directory_mb=mem_stats["gpu_directory_mb"],
            peak_gpu_mem_gb=read_peak_gpu_mem_gb(self.adapter.device),
            peak_host_rss_gb=get_host_rss_gb(),
            pcie_total_mb=float(extra_diag.get("pcie_total_mb", sum(t.profile.pcie_transfer_mb for t in turn_outputs))),
            pcie_transfer_count=int(
                extra_diag.get("pcie_transfer_count", sum(t.profile.pcie_transfer_count for t in turn_outputs))
            ),
            pcie_overfetch_mb=float(extra_diag.get("pcie_overfetch_mb", 0.0)),
            head_overlap_pct=float(extra_diag.get("head_overlap_pct", 100.0)),
            unique_pages_transferred=int(
                extra_diag.get(
                    "unique_pages_transferred",
                    sum(t.profile.active_visual_pages for t in turn_outputs),
                )
            ),
            eta_gpu_measured=mem_stats["eta_gpu_measured"],
            eta_gpu_theoretical=mem_stats["eta_gpu_theoretical"],
            attn_backend=str(extra_diag.get("attn_backend", "sdpa")),
            implementation_tag=str(extra_diag.get("implementation_tag", policy.implementation_tag)),
            turns=[t.profile for t in turn_outputs],
        )

        return SessionOutput(
            session_id=session_id,
            method=policy.name,
            turns=turn_outputs,
            profile=sess_prof,
            retained_visual_mask=policy.get_retained_visual_mask(),
            turn_active_visual_masks=turn_active_masks,
            extra_diagnostics=extra_diag,
        )

    @torch.inference_mode()
    def compute_answer_nll(
        self,
        image_pil: Any,
        question: str,
        answer_text: str,
        drop_visual_indices: Optional[torch.Tensor] = None,
    ) -> float:
        """Compute teacher-forced ground-truth answer NLL, optionally deleting a subset of visual tokens.

        Used by the offline PersistRoute Delta-NLL oracle (`NLL_deleted - NLL_full`) in Table 3.2.
        """
        img_ids, pixel_values, image_grid_thw = self._prepare_image_segment(
            image_pil=image_pil,
            prepend_ids=torch.cat([self._sys_prefix_ids, self._user_start_ids], dim=1),
        )
        q_ids = torch.cat([self._encode_text(question), self._assistant_start_ids], dim=1)
        ans_ids = self._encode_text(answer_text)
        if ans_ids.numel() == 0:
            return 0.0
        full_ids = torch.cat([img_ids, q_ids, ans_ids], dim=1)

        tracker = SessionPositionTracker(
            batch_size=1,
            spatial_merge_size=self.adapter.meta.spatial_merge_size,
            image_token_id=self.adapter.meta.image_token_id,
            vision_start_token_id=self.adapter.meta.vision_start_token_id,
            device=self.adapter.device,
        )
        seg_pos = tracker.advance_multimodal_segment(full_ids, image_grid_thw=image_grid_thw)
        inputs_embeds, visual_pos_masks, deepstack_embeds, _ = self.adapter.build_multimodal_embeds(
            input_ids=full_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )
        pos_3d = seg_pos.position_ids_3d
        s, e, _ = seg_pos.visual_spans[0]

        if drop_visual_indices is not None and drop_visual_indices.numel() > 0:
            seq_len = int(full_ids.shape[1])
            keep_mask = torch.ones((seq_len,), dtype=torch.bool, device=self.adapter.device)
            drop_global = s + drop_visual_indices.to(device=self.adapter.device)
            drop_global = drop_global[(drop_global >= s) & (drop_global < e)]
            keep_mask[drop_global] = False
            keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
            inputs_embeds = torch.index_select(inputs_embeds, dim=1, index=keep_idx)
            pos_3d = torch.index_select(pos_3d, dim=2, index=keep_idx)
            if visual_pos_masks is not None:
                visual_pos_masks = torch.index_select(visual_pos_masks, dim=1, index=keep_idx)
            if deepstack_embeds is not None:
                vis_keep_local = keep_mask[s:e]
                vis_keep_idx = torch.nonzero(vis_keep_local, as_tuple=False).squeeze(-1)
                deepstack_embeds = [
                    torch.index_select(ds, dim=0, index=vis_keep_idx) for ds in deepstack_embeds
                ]

        from vlm_shelf.baselines.pruning_baselines import FullCachePolicy

        dummy_pol = FullCachePolicy()
        dummy_pol.reset(self.adapter, batch_size=1)
        hidden = self._run_decoder_layers(
            policy=dummy_pol,
            phase="image_prefix",
            inputs_embeds=inputs_embeds,
            position_ids_3d=pos_3d,
            visual_pos_masks=visual_pos_masks,
            deepstack_embeds=deepstack_embeds,
        )
        ans_len = int(ans_ids.shape[1])
        # Predict ans_ids[0..ans_len-1] from positions [-(ans_len+1) .. -2]
        pred_hidden = hidden[:, -(ans_len + 1) : -1, :]
        logits = self.adapter.compute_logits(pred_hidden).float()
        loss = F.cross_entropy(logits[0], ans_ids[0], reduction="mean")
        return float(loss.item())
