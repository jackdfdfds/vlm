#!/usr/bin/env python3
"""Resilient, disk-guarded overnight pre-staging script for all 6 Chapter 3 validation benchmarks.

Downloads ONLY compact validation/evaluation splits via HF-Mirror (`https://hf-mirror.com`)
using `curl -fSL -C - --retry 8 --retry-all-errors` (automatic byte-exact resume on TLS drops),
streams shards one-by-one, deletes temporary raw parquet/zip archives immediately after extracting
compact JSON + image folders, and writes a structured status manifest (`overnight_status.json`).

Materialized outputs under `--data-dir` (default `/root/vlm_data/datasets`):
  1. `mt-gqa.json`     + `mt-gqa_images/`      (lmms-lab/GQA testdev_balanced)
  2. `mmdu.json`       + `mmdu_images/`        (laolao77/MMDU benchmark.json + mmdu_pics.zip)
  3. `convbench.json`  + `convbench_images/`   (liushuo12345/ConvBench ConvBench.xlsx + referenced images)
  4. `mt-textvqa.json` + `mt-textvqa_images/`  (lmms-lab/textvqa validation shards)
  5. `mt-docvqa.json`  + `mt-docvqa_images/`   (lmms-lab/DocVQA DocVQA/validation shards)
  6. `mt-vqa-v2.json`  + `dev-200.json` + `mt-vqa-v2_images/` (lmms-lab/VQAv2 validation shards)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import time
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image


HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(str(path)).free / (1024.0**3)


def download_url_resumable(
    url: str,
    dest: Path,
    max_attempts: int = 6,
    max_time_sec: int = 900,
) -> Path:
    """Download a file with byte-exact HTTP Range resume (`curl -C -`) and backoff retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    if dest.exists() and dest.stat().st_size > 0:
        return dest

    last_err = ""
    for attempt in range(1, max_attempts + 1):
        cmd = [
            "curl",
            "-fSL",
            "-C",
            "-",
            "--connect-timeout",
            "25",
            "--max-time",
            str(max_time_sec),
            "--retry",
            "5",
            "--retry-delay",
            "4",
            "--retry-all-errors",
            url,
            "-o",
            str(part),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and part.exists() and part.stat().st_size > 0:
            part.replace(dest)
            return dest
        # If server rejects range offset (HTTP 416) on corrupted .part, clear .part before retry
        if "416" in res.stderr and part.exists():
            part.unlink(missing_ok=True)
        last_err = res.stderr.strip()[-240:]
        wait_s = min(60, 5 * attempt)
        log(f"  [retry {attempt}/{max_attempts}] {url} failed ({last_err}); sleeping {wait_s}s")
        time.sleep(wait_s)

    raise RuntimeError(f"Failed to download {url} after {max_attempts} attempts: {last_err}")


def hf_dataset_file_url(repo: str, rfilename: str) -> str:
    encoded = urllib.parse.quote(rfilename, safe="/")
    return f"{HF_ENDPOINT}/datasets/{repo}/resolve/main/{encoded}"


def extract_image_bytes(img_cell: Any) -> bytes | None:
    if img_cell is None:
        return None
    if isinstance(img_cell, bytes):
        return img_cell
    if isinstance(img_cell, dict):
        b = img_cell.get("bytes")
        if isinstance(b, bytes) and len(b) > 0:
            return b
    return None


def save_image_bytes(raw_bytes: bytes, out_path: Path, max_side: int | None = None, as_png: bool = False) -> Path:
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = im.convert("RGB")
        if max_side is not None and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        if as_png:
            im.save(out_path, format="PNG", optimize=True)
        else:
            im.save(out_path, format="JPEG", quality=93)
    return out_path


def normalize_answers(ans_obj: Any) -> list[str]:
    if ans_obj is None:
        return []
    if isinstance(ans_obj, str):
        s = ans_obj.strip()
        return [s] if s else []
    if isinstance(ans_obj, list):
        out: list[str] = []
        for item in ans_obj:
            if isinstance(item, dict) and "answer" in item:
                s = str(item["answer"]).strip()
                if s:
                    out.append(s)
            elif item is not None:
                s = str(item).strip()
                if s:
                    out.append(s)
        return out
    return [str(ans_obj).strip()]


def _majority_answer(answers: list[str]) -> str:
    if not answers:
        return ""
    counts: dict[str, int] = {}
    for a in answers:
        al = a.strip().lower()
        if al:
            counts[al] = counts.get(al, 0) + 1
    if not counts:
        return ""
    return max(counts.items(), key=lambda kv: kv[1])[0]


def pick_diverse_rows(
    rows: list[dict[str, Any]],
    max_turns: int,
    require_distinct_answers: bool = False,
) -> list[dict[str, Any]]:
    """Deduplicate identical questions and pick maximally distinct questions across turns."""
    seen_q: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for r in rows:
        q = str(r["question"]).strip()
        ql = q.lower()
        if q and ql not in seen_q:
            seen_q.add(ql)
            uniq.append(r)

    if require_distinct_answers and len(uniq) > 1:
        # Filter to rows with distinct majority answers so Turn t+1 targets a different text span!
        seen_ans: set[str] = set()
        distinct_uniq: list[dict[str, Any]] = []
        for r in uniq:
            maj = _majority_answer(r["answers"])
            if maj and maj not in seen_ans:
                seen_ans.add(maj)
                distinct_uniq.append(r)
        uniq = distinct_uniq

    if len(uniq) <= max_turns:
        return uniq

    # Greedy diversity selection by lowest Jaccard token overlap with previously selected turns
    selected = [uniq[0]]
    remaining = uniq[1:]
    while len(selected) < max_turns and remaining:
        sel_toks = [set(s["question"].lower().split()) for s in selected]
        best_idx = 0
        best_score = float("inf")
        for idx, cand in enumerate(remaining):
            c_toks = set(cand["question"].lower().split())
            max_ov = max(
                (len(c_toks & st) / float(max(1, len(c_toks | st))) for st in sel_toks),
                default=0.0,
            )
            cand_ans = _majority_answer(cand["answers"])
            ans_pen = sum(0.50 for s in selected if cand_ans and cand_ans == _majority_answer(s["answers"]))
            score = max_ov + ans_pen
            if score < best_score:
                best_score = score
                best_idx = idx
        selected.append(remaining.pop(best_idx))
    return selected


# ---------------------------------------------------------------------------
# 1. MT-GQA (lmms-lab/GQA testdev_balanced + val_balanced top-up -> up to 1,000+ 3-turn sessions)
# ---------------------------------------------------------------------------
def prepare_mt_gqa(out_dir: Path, tmp_dir: Path, max_sessions: int = 1000, force: bool = False) -> dict[str, Any]:
    out_json = out_dir / "mt-gqa.json"
    img_dir = out_dir / "mt-gqa_images"
    if out_json.exists() and not force:
        n = len(json.loads(out_json.read_text(encoding="utf-8")))
        if n >= max_sessions:
            log(f"[MT-GQA] Already prepared ({n} >= {max_sessions} sessions) -> skipping")
            return {"status": "ok", "sessions": n, "path": str(out_json)}

    log("[MT-GQA] Downloading testdev_balanced_instructions (2 MB) + images (63 MB)...")
    inst_pq = tmp_dir / "gqa_testdev_inst.parquet"
    img_pq = tmp_dir / "gqa_testdev_img.parquet"
    download_url_resumable(
        hf_dataset_file_url("lmms-lab/GQA", "testdev_balanced_instructions/testdev-00000-of-00001.parquet"),
        inst_pq,
    )
    download_url_resumable(
        hf_dataset_file_url("lmms-lab/GQA", "testdev_balanced_images/testdev-00000-of-00001.parquet"),
        img_pq,
    )

    t_inst = pq.read_table(inst_pq)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in t_inst.to_pylist():
        img_id = str(row.get("imageId", row.get("image_id", ""))).strip()
        q = str(row.get("question", "")).strip()
        ans = normalize_answers(row.get("answer"))
        if img_id and q and ans:
            grouped.setdefault(img_id, []).append({"question": q, "answers": ans})

    eligible_ids = [iid for iid, rows in grouped.items() if len(pick_diverse_rows(rows, 3)) >= 3]
    target_set = set(eligible_ids[:max_sessions])
    log(f"[MT-GQA] Found {len(eligible_ids)} multi-turn images in testdev_balanced; extracting up to {len(target_set)}")

    saved_imgs: dict[str, str] = {}
    t_img = pq.read_table(img_pq)
    for row in t_img.to_pylist():
        iid = str(row.get("id", row.get("imageId", ""))).strip()
        if iid not in target_set:
            continue
        raw = extract_image_bytes(row.get("image"))
        if raw:
            p = save_image_bytes(raw, img_dir / f"{iid}.jpg")
            saved_imgs[iid] = str(p)

    sessions = []
    seen_image_ids: set[str] = set()
    for iid in eligible_ids[:max_sessions]:
        if iid not in saved_imgs:
            continue
        turns = pick_diverse_rows(grouped[iid], max_turns=3)
        if len(turns) < 3:
            continue
        seen_image_ids.add(iid)
        sessions.append(
            {
                "session_id": f"MT-GQA_{iid}",
                "benchmark": "MT-GQA",
                "split": "testdev_balanced",
                "image_path": saved_imgs[iid],
                "turns": turns,
            }
        )

    inst_pq.unlink(missing_ok=True)
    img_pq.unlink(missing_ok=True)

    # Top up cleanly from val_balanced with disjoint image IDs if max_sessions > len(testdev)
    if len(sessions) < max_sessions and free_gb(out_dir) >= 6.0:
        need = max_sessions - len(sessions)
        log(f"[MT-GQA] Topping up {need} more disjoint 3-turn sessions from val_balanced...")
        val_inst_pq = tmp_dir / "gqa_val_inst.parquet"
        try:
            download_url_resumable(
                hf_dataset_file_url("lmms-lab/GQA", "val_balanced_instructions/val-00000-of-00001.parquet"),
                val_inst_pq,
            )
            val_grouped: dict[str, list[dict[str, Any]]] = {}
            for row in pq.read_table(val_inst_pq).to_pylist():
                iid = str(row.get("imageId", row.get("image_id", ""))).strip()
                if not iid or iid in seen_image_ids:
                    continue
                q = str(row.get("question", "")).strip()
                ans = normalize_answers(row.get("answer"))
                if q and ans:
                    val_grouped.setdefault(iid, []).append({"question": q, "answers": ans})
            val_eligible = [iid for iid, rows in val_grouped.items() if len(pick_diverse_rows(rows, 3)) >= 3]
            val_target_set = set(val_eligible[:need])
            val_inst_pq.unlink(missing_ok=True)

            val_saved: dict[str, str] = {}
            for shard_i in range(3):
                if len(val_saved) >= len(val_target_set) or free_gb(out_dir) < 6.0:
                    break
                val_img_pq = tmp_dir / f"gqa_val_img_{shard_i}.parquet"
                try:
                    download_url_resumable(
                        hf_dataset_file_url("lmms-lab/GQA", f"val_balanced_images/val-{shard_i:05d}-of-00003.parquet"),
                        val_img_pq,
                    )
                except Exception as exc:
                    log(f"  [MT-GQA] Warn: val_balanced_images shard {shard_i} unavailable: {exc}")
                    break
                for batch in pq.read_table(val_img_pq).to_batches(max_chunksize=256):
                    for row in batch.to_pylist():
                        iid = str(row.get("id", row.get("imageId", ""))).strip()
                        if iid not in val_target_set or iid in val_saved:
                            continue
                        raw = extract_image_bytes(row.get("image"))
                        if raw:
                            p = save_image_bytes(raw, img_dir / f"{iid}.jpg")
                            val_saved[iid] = str(p)
                val_img_pq.unlink(missing_ok=True)

            for iid in val_eligible:
                if len(sessions) >= max_sessions:
                    break
                if iid not in val_saved:
                    continue
                turns = pick_diverse_rows(val_grouped[iid], max_turns=3)
                if len(turns) < 3:
                    continue
                sessions.append(
                    {
                        "session_id": f"MT-GQA_{iid}",
                        "benchmark": "MT-GQA",
                        "split": "val_balanced",
                        "image_path": val_saved[iid],
                        "turns": turns,
                    }
                )
        except Exception as exc:
            log(f"[MT-GQA] Warn: val_balanced top-up skipped ({exc}); keeping {len(sessions)} testdev sessions")
            val_inst_pq.unlink(missing_ok=True)

    out_json.write_text(json.dumps(sessions, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[MT-GQA] Done: {len(sessions)} sessions -> {out_json}")
    return {"status": "ok", "sessions": len(sessions), "path": str(out_json)}


# ---------------------------------------------------------------------------
# 2. MMDU (laolao77/MMDU benchmark.json + mmdu_pics.zip -> 110 multi-image sessions)
# ---------------------------------------------------------------------------
def prepare_mmdu(out_dir: Path, tmp_dir: Path, force: bool = False) -> dict[str, Any]:
    out_json = out_dir / "mmdu.json"
    img_dir = out_dir / "mmdu_images"
    if out_json.exists() and not force:
        n = len(json.loads(out_json.read_text(encoding="utf-8")))
        if n > 0:
            log(f"[MMDU] Already prepared ({n} sessions) -> skipping")
            return {"status": "ok", "sessions": n, "path": str(out_json)}

    log("[MMDU] Downloading benchmark.json (3.6 MB) + mmdu_pics.zip (142 MB)...")
    bench_path = tmp_dir / "mmdu_benchmark.json"
    zip_path = tmp_dir / "mmdu_pics.zip"
    # Reuse already-probed benchmark.json if present in /tmp
    probe_cached = Path("/tmp/ch3_schema_probe/mmdu_benchmark.json")
    if probe_cached.exists() and probe_cached.stat().st_size > 100_000 and not bench_path.exists():
        shutil.copy2(probe_cached, bench_path)
    download_url_resumable(hf_dataset_file_url("laolao77/MMDU", "benchmark.json"), bench_path)
    download_url_resumable(hf_dataset_file_url("laolao77/MMDU", "mmdu_pics.zip"), zip_path)

    img_dir.mkdir(parents=True, exist_ok=True)
    log(f"[MMDU] Extracting {zip_path} -> {img_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(img_dir)

    # Index all extracted image files by basename and relative suffix for 100% hit rate
    name_to_path: dict[str, str] = {}
    for p in img_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            name_to_path[p.name] = str(p)
            rel = p.relative_to(img_dir).as_posix()
            name_to_path[rel] = str(p)
            name_to_path["/" + rel] = str(p)

    raw_items = json.loads(bench_path.read_text(encoding="utf-8"))
    sessions = []
    missing_img_refs = 0
    for item in raw_items:
        raw_imgs = item.get("image", [])
        if isinstance(raw_imgs, str):
            raw_imgs = [raw_imgs]
        resolved_imgs: list[str] = []
        for img_ref in raw_imgs:
            key = str(img_ref).lstrip("/")
            cand = name_to_path.get(img_ref) or name_to_path.get(key) or name_to_path.get(Path(key).name)
            if cand is not None:
                resolved_imgs.append(cand)
            else:
                missing_img_refs += 1

        convs = item.get("conversations", [])
        img_cursor = 0
        turns = []
        i = 0
        while i < len(convs):
            msg = convs[i]
            role = str(msg.get("from", msg.get("role", ""))).lower()
            if role in ("user", "human"):
                q_raw = str(msg.get("value", msg.get("content", "")))
                n_here = q_raw.count("<ImageHere>")
                if n_here == 0 and "<image>" in q_raw:
                    n_here = q_raw.count("<image>")
                turn_imgs: list[str] = []
                if n_here > 0:
                    turn_imgs = resolved_imgs[img_cursor : img_cursor + n_here]
                    img_cursor += n_here
                elif i == 0 and img_cursor == 0 and resolved_imgs:
                    # Fallback if no placeholder token was used in Turn 0
                    turn_imgs = list(resolved_imgs)
                    img_cursor = len(resolved_imgs)

                q_clean = q_raw.replace("<ImageHere>", "").replace("<image>", "").strip()
                ans_text = ""
                if i + 1 < len(convs):
                    nxt = convs[i + 1]
                    nxt_role = str(nxt.get("from", nxt.get("role", ""))).lower()
                    if nxt_role in ("assistant", "gpt"):
                        ans_text = str(nxt.get("value", nxt.get("content", ""))).strip()
                        i += 1
                if q_clean:
                    turns.append(
                        {
                            "question": q_clean,
                            "image_paths": turn_imgs,
                            "answer": ans_text,
                        }
                    )
            i += 1

        if turns and any(t["image_paths"] for t in turns):
            sessions.append(
                {
                    "session_id": f"MMDU_{item.get('id', len(sessions))}",
                    "benchmark": "MMDU",
                    "turns": turns,
                }
            )

    out_json.write_text(json.dumps(sessions, ensure_ascii=False, indent=2), encoding="utf-8")
    zip_path.unlink(missing_ok=True)
    bench_path.unlink(missing_ok=True)
    log(f"[MMDU] Done: {len(sessions)} multi-image sessions (missing refs={missing_img_refs}) -> {out_json}")
    return {"status": "ok", "sessions": len(sessions), "missing_img_refs": missing_img_refs, "path": str(out_json)}


# ---------------------------------------------------------------------------
# 3. ConvBench (liushuo12345/ConvBench ConvBench.xlsx + referenced images)
# ---------------------------------------------------------------------------
def prepare_convbench(out_dir: Path, tmp_dir: Path, max_sessions: int = 578, force: bool = False) -> dict[str, Any]:
    out_json = out_dir / "convbench.json"
    img_dir = out_dir / "convbench_images"
    if out_json.exists() and not force:
        n = len(json.loads(out_json.read_text(encoding="utf-8")))
        if n > 0:
            log(f"[ConvBench] Already prepared ({n} sessions) -> skipping")
            return {"status": "ok", "sessions": n, "path": str(out_json)}

    log("[ConvBench] Downloading ConvBench.xlsx (1.2 MB)...")
    xlsx_path = tmp_dir / "ConvBench.xlsx"
    probe_cached = Path("/tmp/ch3_schema_probe/ConvBench.xlsx")
    if probe_cached.exists() and probe_cached.stat().st_size > 100_000 and not xlsx_path.exists():
        shutil.copy2(probe_cached, xlsx_path)
    download_url_resumable(hf_dataset_file_url("liushuo12345/ConvBench", "ConvBench.xlsx"), xlsx_path)

    df = pd.read_excel(xlsx_path, sheet_name=0, engine="openpyxl")
    rows = df.head(max_sessions).to_dict(orient="records")
    unique_img_names = sorted({str(r["image_id"]).strip() for r in rows if pd.notna(r.get("image_id"))})
    img_dir.mkdir(parents=True, exist_ok=True)
    log(f"[ConvBench] Downloading {len(unique_img_names)} referenced images (4 parallel workers)...")

    def _dl_one(img_name: str) -> tuple[str, bool]:
        dst = img_dir / img_name
        if dst.exists() and dst.stat().st_size > 0:
            return img_name, True
        url = hf_dataset_file_url("liushuo12345/ConvBench", f"visit_bench_images/{img_name}")
        try:
            download_url_resumable(url, dst, max_attempts=5, max_time_sec=180)
            return img_name, True
        except Exception as e:
            log(f"  [ConvBench] Warn: failed {img_name}: {e}")
            return img_name, False

    ok_imgs: set[str] = set()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_dl_one, name) for name in unique_img_names]
        done_cnt = 0
        for fut in as_completed(futs):
            name, ok = fut.result()
            if ok:
                ok_imgs.add(name)
            done_cnt += 1
            if done_cnt % 100 == 0 or done_cnt == len(unique_img_names):
                log(f"  [ConvBench] Images progress: {done_cnt}/{len(unique_img_names)} (ok={len(ok_imgs)})")

    sessions = []
    for r in rows:
        img_name = str(r.get("image_id", "")).strip()
        if img_name not in ok_imgs:
            continue
        turns = []
        for q_col, a_col in [
            ("The_first_turn_instruction", "first_turn_answer"),
            ("The_second_turn_instruction", "second_turn_answer"),
            ("The_third_turn_instruction", "third_turn_answer"),
        ]:
            q = str(r.get(q_col, "")).strip() if pd.notna(r.get(q_col)) else ""
            a = str(r.get(a_col, "")).strip() if pd.notna(r.get(a_col)) else ""
            if q:
                turns.append({"question": q, "answers": [a] if a else [""]})
        if len(turns) == 3:
            sessions.append(
                {
                    "session_id": f"ConvBench_{r.get('ID', len(sessions))}",
                    "benchmark": "ConvBench",
                    "image_path": str(img_dir / img_name),
                    "turns": turns,
                }
            )

    out_json.write_text(json.dumps(sessions, ensure_ascii=False, indent=2), encoding="utf-8")
    xlsx_path.unlink(missing_ok=True)
    log(f"[ConvBench] Done: {len(sessions)} 3-turn sessions -> {out_json}")
    return {"status": "ok", "sessions": len(sessions), "path": str(out_json)}


# ---------------------------------------------------------------------------
# 4 & 5. Streaming Multi-Turn Parquet Builder (MT-TextVQA, MT-DocVQA, MT-VQA-v2)
# ---------------------------------------------------------------------------
def _prepare_streamed_multiturn_parquet(
    benchmark: str,
    repo: str,
    shard_rfilenames: list[str],
    out_dir: Path,
    tmp_dir: Path,
    out_json_name: str,
    img_dir_name: str,
    min_turns: int = 3,
    max_turns: int = 4,
    target_sessions: int = 400,
    extra_dev_json_name: str | None = None,
    extra_dev_sessions: int = 0,
    is_ocr: bool = False,
    save_as_png: bool | None = None,
    require_distinct_answers: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    out_json = out_dir / out_json_name
    dev_json = (out_dir / extra_dev_json_name) if extra_dev_json_name else None
    img_dir = out_dir / img_dir_name
    use_png = is_ocr if save_as_png is None else save_as_png

    if out_json.exists() and not force and (dev_json is None or dev_json.exists()):
        n = len(json.loads(out_json.read_text(encoding="utf-8")))
        if n > 0:
            log(f"[{benchmark}] Already prepared ({n} sessions) -> skipping")
            return {"status": "ok", "sessions": n, "path": str(out_json)}

    total_needed = target_sessions + extra_dev_sessions
    grouped: dict[str, list[dict[str, Any]]] = {}
    saved_imgs: dict[str, str] = {}
    img_dir.mkdir(parents=True, exist_ok=True)

    for shard_idx, rfilename in enumerate(shard_rfilenames):
        ready_cnt = sum(
            1
            for rows in grouped.values()
            if len(pick_diverse_rows(rows, min_turns, require_distinct_answers=require_distinct_answers)) >= min_turns
        )
        if ready_cnt >= total_needed and shard_idx > 0:
            log(f"[{benchmark}] Reached {ready_cnt} >= {total_needed} sessions; stopping early at shard {shard_idx}")
            break
        if free_gb(out_dir) < 6.0:
            log(f"[{benchmark}] Disk guard triggered ({free_gb(out_dir):.1f} GiB free); stopping shard download")
            break

        local_pq = tmp_dir / f"{benchmark.lower()}_shard_{shard_idx}.parquet"
        log(f"[{benchmark}] Downloading shard {shard_idx+1}/{len(shard_rfilenames)}: {rfilename}...")
        download_url_resumable(hf_dataset_file_url(repo, rfilename), local_pq)

        table = pq.read_table(local_pq)
        cols = set(table.column_names)
        if shard_idx == 0:
            log(f"[{benchmark}] Schema columns: {sorted(cols)} (rows in shard 0: {table.num_rows})")

        # Read row-by-row via batches to keep RAM low on 15 GiB host!
        for batch in table.to_batches(max_chunksize=256):
            for row in batch.to_pylist():
                q = str(row.get("question", "")).strip()
                if not q:
                    continue
                ans = normalize_answers(row.get("answers", row.get("answer", row.get("multiple_choice_answer"))))
                if not ans:
                    continue

                raw_img = extract_image_bytes(row.get("image"))
                # Build stable document/image ID
                if "ucsf_document_id" in cols and row.get("ucsf_document_id"):
                    page_no = row.get("ucsf_document_page_no", "1")
                    img_key = f"{row['ucsf_document_id']}_p{page_no}"
                elif "image_id" in cols and row.get("image_id") is not None:
                    img_key = str(row["image_id"])
                elif "imageId" in cols and row.get("imageId") is not None:
                    img_key = str(row["imageId"])
                elif "docId" in cols and row.get("docId") is not None:
                    img_key = str(row["docId"])
                elif raw_img is not None:
                    img_key = hashlib.sha1(raw_img).hexdigest()[:16]
                else:
                    continue

                safe_key = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in img_key)
                if safe_key not in saved_imgs and raw_img is not None:
                    ext = ".png" if use_png else ".jpg"
                    img_path = img_dir / f"{safe_key}{ext}"
                    # Keep DocVQA/TextVQA crisp (max_side=1600), standard VQA compact (max_side=1024)
                    save_image_bytes(raw_img, img_path, max_side=(1600 if is_ocr else 1024), as_png=use_png)
                    saved_imgs[safe_key] = str(img_path)

                if safe_key in saved_imgs:
                    grouped.setdefault(safe_key, []).append({"question": q, "answers": ans})

        # Immediately remove raw parquet shard so disk usage stays tiny!
        local_pq.unlink(missing_ok=True)
        ready_cnt = sum(
            1
            for rows in grouped.values()
            if len(pick_diverse_rows(rows, min_turns, require_distinct_answers=require_distinct_answers)) >= min_turns
        )
        log(f"[{benchmark}] After shard {shard_idx+1}: {ready_cnt} eligible multi-turn images (disk free: {free_gb(out_dir):.1f} GiB)")

    all_sessions = []
    kept_img_paths: set[str] = set()
    for img_key, rows in grouped.items():
        turns = pick_diverse_rows(rows, max_turns=max_turns, require_distinct_answers=require_distinct_answers)
        if len(turns) < min_turns:
            continue
        img_path = saved_imgs[img_key]
        all_sessions.append(
            {
                "session_id": f"{benchmark}_{img_key}",
                "benchmark": benchmark,
                "image_path": img_path,
                "turns": turns,
            }
        )
        kept_img_paths.add(img_path)
        if len(all_sessions) >= total_needed:
            break

    # Remove unused single-turn images to keep dataset directory lean!
    pruned_imgs = 0
    for p in img_dir.iterdir():
        if p.is_file() and str(p) not in kept_img_paths:
            p.unlink(missing_ok=True)
            pruned_imgs += 1

    main_sessions = all_sessions[:target_sessions]
    out_json.write_text(json.dumps(main_sessions, ensure_ascii=False, indent=2), encoding="utf-8")

    result: dict[str, Any] = {
        "status": "ok",
        "sessions": len(main_sessions),
        "pruned_unused_images": pruned_imgs,
        "path": str(out_json),
    }
    if dev_json is not None and extra_dev_sessions > 0:
        dev_slice = all_sessions[target_sessions : target_sessions + extra_dev_sessions]
        dev_json.write_text(json.dumps(dev_slice, ensure_ascii=False, indent=2), encoding="utf-8")
        result["dev_sessions"] = len(dev_slice)
        result["dev_path"] = str(dev_json)
        log(f"[{benchmark}] Also saved disjoint Dev set: {len(dev_slice)} sessions -> {dev_json}")

    log(f"[{benchmark}] Done: {len(main_sessions)} sessions (pruned {pruned_imgs} unused single-turn imgs) -> {out_json}")
    return result


def verify_all_loaders(data_dir: Path) -> dict[str, Any]:
    """Load 2 samples from every materialized benchmark with allow_synthetic_fallback=False."""
    from vlm_shelf.datasets import load_mmdu_benchmark, load_mt_ocr_benchmark, load_multiturn_benchmark

    checks: dict[str, Any] = {}
    for bm in ["MT-GQA", "ConvBench", "MT-VQA-v2", "Dev-200"]:
        try:
            s = load_multiturn_benchmark(bm, data_dir=data_dir, max_sessions=2, allow_synthetic_fallback=False)
            checks[bm] = {"ok": True, "sample_turns": len(s[0].turns) if s else 0}
        except Exception as e:
            checks[bm] = {"ok": False, "error": str(e)}
    for bm in ["MT-DocVQA", "MT-TextVQA"]:
        try:
            s = load_mt_ocr_benchmark(bm, data_dir=data_dir, max_sessions=2, allow_synthetic_fallback=False)
            checks[bm] = {"ok": True, "sample_turns": len(s[0].turns) if s else 0}
        except Exception as e:
            checks[bm] = {"ok": False, "error": str(e)}
    try:
        s = load_mmdu_benchmark(data_dir=data_dir, max_sessions=2, allow_synthetic_fallback=False)
        checks["MMDU"] = {"ok": True, "sample_turns": len(s[0].turns) if s else 0}
    except Exception as e:
        checks["MMDU"] = {"ok": False, "error": str(e)}
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-stage all 6 Chapter 3 validation datasets overnight.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("VLM_DATA_DIR", "/root/vlm_data")) / "datasets",
    )
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/ch3_dl"))
    parser.add_argument(
        "--benchmarks",
        nargs="*",
        default=["mt-gqa", "mmdu", "convbench", "mt-textvqa", "mt-docvqa", "mt-vqa-v2"],
    )
    parser.add_argument("--mt-gqa-sessions", type=int, default=1000)
    parser.add_argument("--mt-vqav2-sessions", type=int, default=1000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.data_dir.parent / "overnight_status.json"

    status: dict[str, Any] = {
        "started_at": datetime.now().isoformat(),
        "hf_endpoint": HF_ENDPOINT,
        "data_dir": str(args.data_dir),
        "benchmarks": {},
    }

    def _save_status() -> None:
        status["updated_at"] = datetime.now().isoformat()
        status["disk_free_gb"] = round(free_gb(args.data_dir), 2)
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    _save_status()

    # Ordered fastest/smallest first so every benchmark lands cleanly without wasting time
    tasks = {
        "mt-gqa": lambda: prepare_mt_gqa(args.data_dir, args.tmp_dir, max_sessions=args.mt_gqa_sessions, force=args.force),
        "mmdu": lambda: prepare_mmdu(args.data_dir, args.tmp_dir, force=args.force),
        "convbench": lambda: prepare_convbench(args.data_dir, args.tmp_dir, max_sessions=578, force=args.force),
        "mt-textvqa": lambda: _prepare_streamed_multiturn_parquet(
            benchmark="MT-TextVQA",
            repo="lmms-lab/textvqa",
            shard_rfilenames=[f"data/validation-{i:05d}-of-00003.parquet" for i in range(3)],
            out_dir=args.data_dir,
            tmp_dir=args.tmp_dir,
            out_json_name="mt-textvqa.json",
            img_dir_name="mt-textvqa_images",
            min_turns=2,  # Official TextVQA val has max 2 Qs/image (1,834 2-turn images)
            max_turns=4,
            target_sessions=400,
            is_ocr=True,
            save_as_png=False,  # Natural-scene photos: crisp quality=93 JPEG (fast & compact)
            require_distinct_answers=True,
            force=args.force,
        ),
        "mt-docvqa": lambda: _prepare_streamed_multiturn_parquet(
            benchmark="MT-DocVQA",
            repo="lmms-lab/DocVQA",
            shard_rfilenames=[f"DocVQA/validation-{i:05d}-of-00006.parquet" for i in range(6)],
            out_dir=args.data_dir,
            tmp_dir=args.tmp_dir,
            out_json_name="mt-docvqa.json",
            img_dir_name="mt-docvqa_images",
            min_turns=3,
            max_turns=4,
            target_sessions=400,
            is_ocr=True,
            force=args.force,
        ),
        "mt-vqa-v2": lambda: _prepare_streamed_multiturn_parquet(
            benchmark="MT-VQA-v2",
            repo="lmms-lab/VQAv2",
            shard_rfilenames=[f"data/validation-{i:05d}-of-00068.parquet" for i in range(26)],
            out_dir=args.data_dir,
            tmp_dir=args.tmp_dir,
            out_json_name="mt-vqa-v2.json",
            img_dir_name="mt-vqa-v2_images",
            min_turns=3,
            max_turns=3,
            target_sessions=args.mt_vqav2_sessions,
            extra_dev_json_name="dev-200.json",
            extra_dev_sessions=200,
            is_ocr=False,
            force=args.force,
        ),
    }

    for bm in args.benchmarks:
        if bm not in tasks:
            log(f"[Skip] Unknown benchmark key: {bm}")
            continue
        status["benchmarks"][bm] = {"status": "running"}
        _save_status()
        try:
            res = tasks[bm]()
            status["benchmarks"][bm] = res
        except Exception as exc:
            log(f"[ERROR] {bm} failed: {exc}")
            status["benchmarks"][bm] = {"status": "failed", "error": str(exc)}
        _save_status()

    # Clean up temporary download folder
    shutil.rmtree(args.tmp_dir, ignore_errors=True)
    status["loader_verification"] = verify_all_loaders(args.data_dir)
    status["completed_at"] = datetime.now().isoformat()
    _save_status()

    log("=== Overnight Chapter 3 Dataset Preparation Summary ===")
    log(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
