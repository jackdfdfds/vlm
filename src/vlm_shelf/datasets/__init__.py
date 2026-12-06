"""Dataset loaders, self-constructed MT-OCR builders, and scoring functions."""
from vlm_shelf.datasets.mmdu_loader import build_synthetic_mmdu_sessions, load_mmdu_benchmark
from vlm_shelf.datasets.mt_ocr_builder import (
    build_mt_ocr_from_hf_dataset,
    build_synthetic_multiturn_ocr,
    load_mt_ocr_benchmark,
)
from vlm_shelf.datasets.mt_vqa_gqa_convbench import (
    MultiTurnSessionSample,
    build_mrope_spatial_drift_samples,
    build_synthetic_multiturn_vqa,
    load_multiturn_benchmark,
)
from vlm_shelf.datasets.scoring import anls_score, score_turn, spatial_quadrant_score, vqa_soft_accuracy

__all__ = [
    "MultiTurnSessionSample",
    "build_synthetic_multiturn_vqa",
    "build_mrope_spatial_drift_samples",
    "load_multiturn_benchmark",
    "build_synthetic_multiturn_ocr",
    "build_mt_ocr_from_hf_dataset",
    "load_mt_ocr_benchmark",
    "build_synthetic_mmdu_sessions",
    "load_mmdu_benchmark",
    "anls_score",
    "vqa_soft_accuracy",
    "spatial_quadrant_score",
    "score_turn",
]
