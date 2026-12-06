"""Standardized accuracy and OCR evaluation scorers for Chapter 3 benchmarks."""
from __future__ import annotations

import re
from typing import Any


def normalize_answer(text: str) -> str:
    text = str(text).strip().lower()
    # Collapse thousands-separator commas inside numbers (e.g. "$1,250" -> "$1250")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"[^\w\s\.\-\$\%]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def anls_score(prediction: str, ground_truths: str | list[str], threshold: float = 0.5) -> float:
    """Official DocVQA Average Normalized Levenshtein Similarity (ANLS) with substring check."""
    if isinstance(ground_truths, str):
        gts = [ground_truths]
    else:
        gts = list(ground_truths)
    pred_n = normalize_answer(prediction)
    best = 0.0
    for gt in gts:
        gt_n = normalize_answer(gt)
        if not gt_n:
            continue
        if gt_n in pred_n:
            return 1.0
        dist = _levenshtein(pred_n, gt_n)
        nl = dist / float(max(len(pred_n), len(gt_n)))
        score = 1.0 - nl if nl < threshold else 0.0
        best = max(best, score)
    return best


def vqa_soft_accuracy(prediction: str, ground_truths: str | list[str]) -> float:
    """VQA-v2 / GQA normalized match accuracy (supports short-form & sentence answers)."""
    if isinstance(ground_truths, str):
        gts = [ground_truths]
    else:
        gts = list(ground_truths)
    pred_n = normalize_answer(prediction)
    if not pred_n:
        return 0.0
    # Match exact or word-boundary containment for generative VLMs like Qwen2.5-VL
    matches = 0
    for gt in gts:
        gt_n = normalize_answer(gt)
        if not gt_n:
            continue
        if pred_n == gt_n or re.search(rf"\b{re.escape(gt_n)}\b", pred_n):
            matches += 1
    if len(gts) >= 3:
        # Standard VQA-v2 consensus: min(1.0, count / 3)
        return min(1.0, matches / 3.0)
    return 1.0 if matches > 0 else 0.0


def spatial_quadrant_score(prediction: str, expected_quadrant: str) -> float:
    """Evaluate spatial location answers (top-left, top-right, bottom-left, bottom-right, left, right)."""
    pred_n = normalize_answer(prediction)
    exp_n = normalize_answer(expected_quadrant)
    synonym_groups = {
        "top left": ["top left", "upper left", "top-left", "upper-left"],
        "top center": ["top center", "upper center", "top middle", "upper middle", "top-center"],
        "top right": ["top right", "upper right", "top-right", "upper-right"],
        "middle left": ["middle left", "center left", "mid left", "middle-left", "left center"],
        "center": ["center", "middle", "middle center"],
        "middle right": ["middle right", "center right", "mid right", "middle-right", "right center"],
        "bottom left": ["bottom left", "lower left", "bottom-left", "lower-left"],
        "bottom center": ["bottom center", "lower center", "bottom middle", "lower middle", "bottom-center"],
        "bottom right": ["bottom right", "lower right", "bottom-right", "lower-right"],
        "right": ["right", "right side", "right-hand"],
        "left": ["left", "left side", "left-hand"],
    }
    accepted = synonym_groups.get(exp_n, [exp_n])
    for phrase in accepted:
        if phrase in pred_n:
            return 1.0
    return 0.0


def open_ended_rouge_score(prediction: str, ground_truths: str | list[str]) -> float:
    """ROUGE-L F1 score for open-ended multi-turn benchmarks (ConvBench, MMDU)."""
    if isinstance(ground_truths, str):
        gts = [ground_truths]
    else:
        gts = [str(g) for g in ground_truths if g]
    pred_s = str(prediction).strip()
    if not pred_s or not gts:
        return 0.0
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        return max(float(scorer.score(gt, pred_s)["rougeL"].fmeasure) for gt in gts)
    except Exception:
        # Pure-Python token F1 fallback if rouge_score is unavailable
        p_toks = set(normalize_answer(pred_s).split())
        best = 0.0
        for gt in gts:
            g_toks = set(normalize_answer(gt).split())
            if not p_toks or not g_toks:
                continue
            inter = len(p_toks & g_toks)
            prec = inter / len(p_toks)
            rec = inter / len(g_toks)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            best = max(best, f1)
        return best


def point_in_box_score(prediction: str, gt_box: list[float] | tuple[float, ...]) -> float:
    """Standard ScreenSpot Point-in-Box 2D UI grounding metric (predicted box center inside GT box)."""
    m = re.search(
        r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]",
        str(prediction),
    )
    if not m or len(gt_box) < 4:
        return 0.0
    x1, y1, x2, y2 = [float(m.group(k)) for k in range(1, 5)]
    px, py = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    return 1.0 if (float(gt_box[0]) <= px <= float(gt_box[2]) and float(gt_box[1]) <= py <= float(gt_box[3])) else 0.0


def score_turn(prediction: str, ground_truth: Any, task_type: str = "vqa") -> float:
    if ground_truth is None:
        return 0.0
    if task_type == "ocr":
        return anls_score(prediction, ground_truth)
    if task_type == "spatial":
        if (
            isinstance(ground_truth, (list, tuple))
            and len(ground_truth) == 4
            and all(isinstance(v, (int, float)) for v in ground_truth)
        ):
            return point_in_box_score(prediction, ground_truth)
        return spatial_quadrant_score(prediction, str(ground_truth))
    if task_type in ("open_ended", "convbench", "mmdu"):
        return open_ended_rouge_score(prediction, ground_truth)
    return vqa_soft_accuracy(prediction, ground_truth)
