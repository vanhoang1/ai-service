"""
plugins/support.py — Support Analysis Capability Plugin (Phase 19 example).
"""

from __future__ import annotations


def register(registry) -> None:
    try:
        from agents.admin_subgraph import support_analyst
        registry.register_implementation(
            capability_name="support_analysis",
            handler=support_analyst,
            node_name="Support_Analyst",
            version="1.0",
            description="Support Analyst — LLM-backed (expert model), reads coordinator_context",
        )
    except ImportError as exc:
        import logging
        logging.getLogger("plugins.support").warning(
            "Could not register support_analysis: %s", exc
        )
