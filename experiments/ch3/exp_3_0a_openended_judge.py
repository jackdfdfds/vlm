#!/usr/bin/env python3
"""Batch 1 Route C: Exp 3.0-A Open-Ended Evaluation Fix (max_new_tokens=512 + Local Qwen2.5-32B Judge).

Phase 1 (`--phase generate`): Generates open-ended multi-turn responses with `max_new_tokens=512` on
  ConvBench (50 sessions) for Full Cache, SnapKV (18%), and Ours (P=16, h_w=0.0).
Phase 2 (`--phase judge`): Loads lossless bf16 `Qwen/Qwen2.5-32B-Instruct` on G4 96GB (`temperature=0`),
  grades every response on a 0-10 scale using archived `configs/judge_prompts/convbench_judge_v1.txt`,
  produces per-turn judge score table with 95% bootstrap CI & paired bootstrap p-values, and exports
  a 30-sample human inspection audit Markdown file (`convbench_judge_audit_30.md`).
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.ch3.common import load_qwen_vl_backbone, save_table_outputs, warmup_runner
from vlm_shelf.baselines.kv_compression_baselines import SnapKVPolicy
from vlm_shelf.baselines.pruning_baselines import FullCachePolicy
from vlm_shelf.baselines.spatial_shelf_policy import SpatialShelfCh3Policy
from vlm_shelf.config import SpatialShelfConfig
from vlm_shelf.datasets.mt_vqa_gqa_convbench import MultiTurnSessionSample
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner, TurnInput
from vlm_shelf.metrics.stats import bootstrap_ci_95, fmt_ci, paired_bootstrap_test


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_convbench_sessions(json_path: Path, max_sessions: int = 50) -> list[MultiTurnSessionSample]:
    raw = json.loads(json_path.read_text(encoding="utf-8"))[:max_sessions]
    samples: list[MultiTurnSessionSample] = []
    for item in raw:
        img = Image.open(item["image_path"]).convert("RGB")
        turns: list[TurnInput] = []
        for t_i, qa in enumerate(item["turns"]):
            turns.append(
                TurnInput(
                    question=str(qa["question"]).strip(),
                    new_images=[img] if t_i == 0 else [],
                    ground_truth=qa.get("answers", qa.get("answer", [""])),
                )
            )
        samples.append(
            MultiTurnSessionSample(
                session_id=str(item.get("session_id", f"cb_{len(samples)}")),
                benchmark="ConvBench",
                task_type="open_ended",
                turns=turns,
            )
        )
    return samples


def phase_generate(
    model_path: str,
    convbench_json: Path,
    out_dir: Path,
    max_sessions: int = 50,
    max_new_tokens: int = 512,
    resume: bool = True,
) -> Path:
    gen_path = out_dir / "convbench_512_generations.json"
    if resume and gen_path.exists():
        print(f"[{_ts()}] Reusing cached generations at {gen_path}", flush=True)
        return gen_path

    samples = load_convbench_sessions(convbench_json, max_sessions=max_sessions)
    model, proc = load_qwen_vl_backbone(
        model_path=model_path, device_str="cuda", dtype_str="bfloat16",
        min_pixels=256 * 28 * 28, max_pixels=1024 * 28 * 28,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=max_new_tokens)
    warmup_runner(runner, samples[0], warmup_runs=1)

    policies = [
        ("full", "Full Cache (100%)", FullCachePolicy()),
        ("snapkv", "SnapKV (Std)", SnapKVPolicy(target_eta_gpu=0.2546, name="SnapKV (Std)")),
        (
            "ours",
            "Ours P=16 (A=8%, R=10%, h_w=0.0)",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, page_h=4, page_w=4, ellipsoid_beta=0.6,
                    horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                ),
                name="Ours P=16 (512 tok)",
            ),
        ),
    ]

    all_gens: dict[str, Any] = {"max_new_tokens": max_new_tokens, "n_sessions": len(samples), "methods": {}}
    for key, label, pol in policies:
        t0 = time.perf_counter()
        recs = []
        for s in samples:
            out = runner.run_session(pol, s.turns, session_id=s.session_id, max_new_tokens=max_new_tokens)
            t_list = []
            for ti, to in zip(s.turns, out.turns):
                gt = ti.ground_truth[0] if isinstance(ti.ground_truth, list) and ti.ground_truth else str(ti.ground_truth)
                t_list.append({"turn": to.turn_idx + 1, "question": ti.question, "reference": gt, "response": to.prediction})
            recs.append({"session_id": s.session_id, "turns": t_list})
        pol.reset(runner.adapter, batch_size=1)
        gc.collect()
        torch.cuda.empty_cache()
        avg_len = sum(len(t["response"].split()) for r in recs for t in r["turns"]) / max(1, sum(len(r["turns"]) for r in recs))
        all_gens["methods"][key] = {"label": label, "elapsed_s": round(time.perf_counter() - t0, 1), "avg_words": round(avg_len, 1), "sessions": recs}
        print(f"  [3.0-A Gen] {label}: {len(recs)} sessions, avg_words={avg_len:.1f}, {all_gens['methods'][key]['elapsed_s']}s", flush=True)

    gen_path.write_text(json.dumps(all_gens, ensure_ascii=False, indent=2), encoding="utf-8")
    del model, proc, runner
    gc.collect()
    torch.cuda.empty_cache()
    return gen_path


def _parse_judge_json(txt: str) -> tuple[float, str]:
    m = re.search(r"\{[^}]*\"score\"\s*:\s*(\d+(?:\.\d+)?)[^}]*\}", txt, re.S)
    if m:
        sc = max(0.0, min(10.0, float(m.group(1))))
        rm = re.search(r"\"reason\"\s*:\s*\"([^\"]+)\"", txt)
        reason = rm.group(1).strip() if rm else txt.strip()[:160]
        return sc, reason
    m2 = re.search(r"\b(10|[0-9])\b", txt)
    return (float(m2.group(1)) if m2 else 5.0), txt.strip()[:160]


def phase_judge(
    judge_model_path: str,
    prompt_path: Path,
    gen_path: Path,
    out_dir: Path,
) -> None:
    print(f"\n[{_ts()}] === [3.0-A Judge] Loading {judge_model_path} (bf16, temperature=0) ===", flush=True)
    sys_prompt = prompt_path.read_text(encoding="utf-8").strip()
    gens = json.loads(gen_path.read_text(encoding="utf-8"))

    tok = AutoTokenizer.from_pretrained(judge_model_path)
    jmodel = AutoModelForCausalLM.from_pretrained(
        judge_model_path, dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True
    )
    jmodel.eval()

    graded: dict[str, Any] = {}
    audit_samples: list[dict[str, Any]] = []

    for mkey, mdata in gens["methods"].items():
        t0 = time.perf_counter()
        sess_scores: list[float] = []
        turn_buckets: dict[int, list[float]] = {1: [], 2: [], 3: []}
        for s_idx, sess in enumerate(mdata["sessions"]):
            t_scs = []
            for t in sess["turns"]:
                user_msg = (
                    f"Turn {t['turn']} Question:\n{t['question']}\n\n"
                    f"Reference Answer:\n{t['reference']}\n\n"
                    f"Assistant Response:\n{t['response']}"
                )
                msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}]
                inp_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                enc = tok(inp_txt, return_tensors="pt").to(jmodel.device)
                with torch.inference_mode():
                    out_ids = jmodel.generate(**enc, max_new_tokens=96, do_sample=False)
                gen_txt = tok.decode(out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
                sc, reason = _parse_judge_json(gen_txt)
                t_scs.append(sc)
                turn_buckets.setdefault(int(t["turn"]), []).append(sc)
                if len(audit_samples) < 30 and s_idx < 10 and int(t["turn"]) == 1:
                    audit_samples.append({
                        "method": mdata["label"], "session_id": sess["session_id"], "turn": t["turn"],
                        "question": t["question"][:200], "reference": t["reference"][:250],
                        "response": t["response"][:350], "judge_score": sc, "judge_reason": reason,
                    })
            sess_scores.append(sum(t_scs) / max(1, len(t_scs)))
        ci = bootstrap_ci_95(sess_scores)
        graded[mkey] = {
            "label": mdata["label"],
            "sess_scores": sess_scores,
            "ci": ci,
            "turn_means": {k: round(sum(v) / max(1, len(v)), 2) for k, v in sorted(turn_buckets.items()) if v},
            "avg_words": mdata["avg_words"],
            "judge_s": round(time.perf_counter() - t0, 1),
        }
        print(
            f"  [Judge {mdata['label']}] Avg={ci['mean']:.2f} ± {ci['half_width']:.2f}/10 | "
            f"Turns={graded[mkey]['turn_means']} | {graded[mkey]['judge_s']}s",
            flush=True,
        )

    p_ours_vs_snap = paired_bootstrap_test(graded["ours"]["sess_scores"], graded["snapkv"]["sess_scores"])
    p_ours_vs_full = paired_bootstrap_test(graded["ours"]["sess_scores"], graded["full"]["sess_scores"])
    rows = []
    for mkey in ("full", "snapkv", "ours"):
        g = graded[mkey]
        tm = g["turn_means"]
        rows.append(
            {
                "Method": g["label"],
                "N": len(g["sess_scores"]),
                "Avg Words": g["avg_words"],
                "Turn 1 (/10)": tm.get(1),
                "Turn 2 (/10)": tm.get(2),
                "Turn 3 (/10)": tm.get(3),
                "Avg Score (95% CI /10)": fmt_ci(g["ci"]["mean"], g["ci"]["half_width"]),
                "Retention (%)": round(100.0 * g["ci"]["mean"] / max(1e-6, graded["full"]["ci"]["mean"]), 1),
                "vs SnapKV": f"{p_ours_vs_snap['diff']:+.2f} (p={p_ours_vs_snap['p_value']:.4f})" if mkey == "ours" else "-",
            }
        )
    save_table_outputs(
        rows, out_dir, "w1_exp3_0a_convbench_judge_512",
        extra_json={"ours_vs_snapkv": p_ours_vs_snap, "ours_vs_full": p_ours_vs_full, "judge_model": judge_model_path},
    )

    # Export 30-sample human inspection sheet (Manual 3.0-A requirement!)
    lines = ["# ConvBench 30-Sample Local Judge Inspection Sheet (Manual 3.0-A)\n", f"- Judge Model: `{judge_model_path}` (`temperature=0`, `max_new_tokens=512`)\n"]
    for i, a in enumerate(audit_samples[:30], 1):
        lines.append(f"## Sample {i} | `{a['session_id']}` | {a['method']} | Judge: **{a['judge_score']}/10**\n")
        lines.append(f"- **Q**: {a['question']}\n- **Ref**: {a['reference']}\n- **Resp**: {a['response']}\n- **Judge Reason**: {a['judge_reason']}\n- **Human Check**: [ ] Agree / [ ] Disagree\n")
    (out_dir / "convbench_judge_audit_30.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[{_ts()}] Exported 30-sample human inspection sheet -> {out_dir / 'convbench_judge_audit_30.md'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch 1 Route C: Exp 3.0-A ConvBench 512 + Qwen2.5-32B Judge.")
    parser.add_argument("--vlm-path", type=str, default="/root/vlm/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--judge-path", type=str, default="/root/vlm/Qwen2.5-32B-Instruct")
    parser.add_argument("--convbench-json", type=Path, default=Path("/root/vlm_data/batch1_datasets/convbench.json"))
    parser.add_argument("--prompt-path", type=Path, default=Path("/root/vlm/configs/judge_prompts/convbench_judge_v1.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/ch3_batch1"))
    parser.add_argument("--max-sessions", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--phase", type=str, choices=["generate", "judge", "all"], default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gen_path = args.out_dir / "convbench_512_generations.json"
    if args.phase in ("generate", "all"):
        gen_path = phase_generate(args.vlm_path, args.convbench_json, args.out_dir, args.max_sessions, args.max_new_tokens, args.resume)
    if args.phase in ("judge", "all"):
        phase_judge(args.judge_path, args.prompt_path, gen_path, args.out_dir)


if __name__ == "__main__":
    main()
