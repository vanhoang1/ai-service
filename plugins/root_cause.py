"""
plugins/root_cause.py — Root Cause Analysis Capability Plugin (Phase 19 example).
"""

from __future__ import annotations


def register(registry) -> None:
    try:
        from agents.admin_subgraph import root_cause_analyzer
        registry.register_implementation(
            capability_name="root_cause_analysis",
            handler=root_cause_analyzer,
            node_name="Root_Cause_Analyzer",
            version="1.0",
            description="Root Cause Analyzer — derives candidate root causes from evidence",
        )
    except ImportError as exc:
        import logging
        logging.getLogger("plugins.root_cause").warning(
            "Could not register root_cause_analysis: %s", exc
        )
