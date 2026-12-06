"""GQA-aligned routing and oracle page recall utilities."""
from vlm_shelf.routing.gqa_router import (
    RoutingDecision,
    compute_oracle_page_recall,
    route_gqa_pages,
)

__all__ = ["RoutingDecision", "route_gqa_pages", "compute_oracle_page_recall"]
