"""
plugins/reporter.py — Report Generation Capability Plugin (Phase 19 example).
"""

from __future__ import annotations


def register(registry) -> None:
    try:
        from agents.admin_subgraph import reporter
        registry.register_implementation(
            capability_name="report_generation",
            handler=reporter,
            node_name="Reporter",
            version="1.0",
            description="Reporter — produces final 9-section investigation report",
        )
    except ImportError as exc:
        import logging
        logging.getLogger("plugins.reporter").warning(
            "Could not register report_generation: %s", exc
        )
