"""
plugins/business.py — Business Analysis Capability Plugin (Phase 19 example).

Registers the Business_Analyst node from admin_subgraph as the implementation
of the "business_analysis" capability.

To replace Business_Analyst with a different implementation (e.g. Claude Opus):
  1. Create plugins/business_v2.py
  2. Call registry.register_implementation("business_analysis", new_handler, ...)
  3. Remove or rename plugins/business.py
  → Coordinator never changes.
"""

from __future__ import annotations


def register(registry) -> None:
    """Called by PluginLoader at startup."""
    try:
        from agents.admin_subgraph import business_analyst
        registry.register_implementation(
            capability_name="business_analysis",
            handler=business_analyst,
            node_name="Business_Analyst",
            version="1.0",
            description="Business Analyst — LLM-backed (expert model), reads coordinator_context",
        )
    except ImportError as exc:
        import logging
        logging.getLogger("plugins.business").warning(
            "Could not register business_analysis: %s", exc
        )
