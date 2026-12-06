"""Offline & re-inference persistent-memory quality diagnostics (Table 3.2)."""
from vlm_shelf.metrics.diagnostics import (
    MemoryDiagnosticSummary,
    compute_active_evidence_recall,
    compute_archive_completeness,
    compute_csr,
    compute_future_drop,
    compute_ncrp,
    compute_page_level_delta_nll_oracle,
    compute_reinference_restoration_auc,
    compute_restoration_auc,
    compute_utility_capture,
    compute_wtr,
    estimate_restoration_auc_from_utilities,
    summarize_diagnostics,
)

__all__ = [
    "MemoryDiagnosticSummary",
    "compute_wtr",
    "compute_future_drop",
    "compute_archive_completeness",
    "compute_active_evidence_recall",
    "compute_utility_capture",
    "compute_csr",
    "compute_ncrp",
    "compute_restoration_auc",
    "compute_reinference_restoration_auc",
    "estimate_restoration_auc_from_utilities",
    "compute_page_level_delta_nll_oracle",
    "summarize_diagnostics",
]
