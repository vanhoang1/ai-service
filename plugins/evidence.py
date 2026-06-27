"""
plugins/evidence.py — Evidence Collection Capability Plugin (Phase 19 example).
"""

from __future__ import annotations


def register(registry) -> None:
    try:
        from agents.admin_subgraph import evidence_collector
        registry.register_implementation(
            capability_name="evidence_collection",
            handler=evidence_collector,
            node_name="Evidence_Collector",
            version="1.0",
            description="Evidence Collector — gathers + scores evidence from analyst outputs",
        )
    except ImportError as exc:
        import logging
        logging.getLogger("plugins.evidence").warning(
            "Could not register evidence_collection: %s", exc
        )
