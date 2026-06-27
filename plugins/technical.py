"""
plugins/technical.py — Technical Analysis Capability Plugin (Phase 19 example).
"""

from __future__ import annotations


def register(registry) -> None:
    try:
        from agents.admin_subgraph import technical_analyst
        registry.register_implementation(
            capability_name="technical_analysis",
            handler=technical_analyst,
            node_name="Technical_Analyst",
            version="1.0",
            description="Technical Analyst — LLM-backed (expert model), reads coordinator_context",
        )
    except ImportError as exc:
        import logging
        logging.getLogger("plugins.technical").warning(
            "Could not register technical_analysis: %s", exc
        )
