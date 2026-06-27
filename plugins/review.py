"""
plugins/review.py — Global Review Capability Plugin (Phase 19 example).
"""

from __future__ import annotations


def register(registry) -> None:
    try:
        from agents.admin_subgraph import global_reviewer
        registry.register_implementation(
            capability_name="global_review",
            handler=global_reviewer,
            node_name="Global_Reviewer",
            version="1.0",
            description="Global Reviewer — scores completeness, quality, consistency (never blocks flow)",
        )
    except ImportError as exc:
        import logging
        logging.getLogger("plugins.review").warning(
            "Could not register global_review: %s", exc
        )
