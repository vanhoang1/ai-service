"""
agents/kb_retrieval_policy.py — Typed retrieval classes (Phase 4).

Architecture contract:
  - Coordinator and agents NEVER call kb.search(collection="...") directly.
  - Each collection has one typed class: BusinessRetrieval, TechnicalRetrieval,
    CodeRetrieval, PromptRetrieval.
  - Access policy is enforced per the REGISTRY.allowed_retrieval_nodes.
  - Agents (Business_Analyst, Support_Analyst, Technical_Analyst) have NO import
    of PromptRetrieval — structural isolation is the primary enforcement mechanism.
  - Runtime enforcement: if a disallowed node calls PromptRetrieval.search(),
    a PermissionError is raised (caught and logged in non-production).

Usage (in coordinator only):
    from agents.kb_retrieval_policy import BusinessRetrieval, PromptRetrieval

    ctx  = BusinessRetrieval.search("quy trình đặt hàng", caller="Investigation_Coordinator")
    docs = PromptRetrieval.search_by_graph_node("Business_Analyst", caller="Investigation_Coordinator")

Usage (in analysis agents — only investigation-target collections):
    from agents.kb_retrieval_policy import BusinessRetrieval, TechnicalRetrieval, CodeRetrieval

    ctx = BusinessRetrieval.search("barcode scanner policy")
    # PromptRetrieval is intentionally not importable from analysis agent modules.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from kb_collection_registry import REGISTRY, get_spec, is_allowed, resolve_name

logger = logging.getLogger("kb_retrieval_policy")


# =============================================================================
# LOW-LEVEL KB ACCESS  (shared implementation, not exposed to agents)
# =============================================================================

def _raw_search(query: str, collection: str, n: int) -> tuple[list[dict], float]:
    """Semantic search via AIGateway. Returns (results, elapsed_ms)."""
    t0 = time.perf_counter()
    try:
        from core.ai_gateway import get_ai_gateway
        results   = get_ai_gateway().retrieve(query, collection, top_k=n)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return results, round(elapsed_ms, 1)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.warning("KB search error (%s): %s", collection, exc)
        return [], round(elapsed_ms, 1)


def _raw_search_with_filter(
    query: str,
    collection: str,
    n: int,
    where: dict[str, Any] | None = None,
) -> tuple[list[dict], float]:
    """Semantic search with metadata filter via AIGateway. Returns (results, elapsed_ms)."""
    t0 = time.perf_counter()
    try:
        from core.ai_gateway import get_ai_gateway
        results    = get_ai_gateway().retrieve_with_filter(query, collection, top_k=n, where=where)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return results, round(elapsed_ms, 1)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.warning("KB filtered search error (%s): %s", collection, exc)
        return [], round(elapsed_ms, 1)


def _fmt_results(results: list[dict], max_chars: int = 3000) -> str:
    """Format raw results into a context string for LLM prompts."""
    parts: list[str] = []
    total = 0
    for i, r in enumerate(results):
        text = r.get("content", r.get("page_content", ""))[:600]
        if total + len(text) > max_chars:
            break
        parts.append(f"[{i+1}] {text}")
        total += len(text)
    return "\n\n".join(parts) if parts else "(Không tìm thấy ngữ cảnh liên quan)"


# =============================================================================
# BASE CLASS
# =============================================================================

class _BaseRetrieval:
    """
    Base for all typed retrieval classes.

    Subclasses declare COLLECTION = "xxx_collection".
    All methods enforce access policy via kb_collection_registry.is_allowed().
    """
    COLLECTION: str = ""

    @classmethod
    def _check_access(cls, caller: str) -> None:
        if caller and not is_allowed(caller, cls.COLLECTION):
            spec = get_spec(cls.COLLECTION)
            msg = (
                f"[POLICY VIOLATION] Node '{caller}' attempted to access "
                f"'{cls.COLLECTION}'. "
                f"Allowed nodes: {sorted(spec.allowed_retrieval_nodes) or 'all'}."
            )
            logger.warning(msg)
            raise PermissionError(msg)

    @classmethod
    def search(
        cls,
        query: str,
        n: int | None = None,
        caller: str = "",
    ) -> list[dict]:
        """Return raw result dicts for query."""
        cls._check_access(caller)
        spec = get_spec(cls.COLLECTION)
        results, elapsed = _raw_search(query, cls.COLLECTION, n or spec.default_top_k)
        logger.debug("%s.search(%r) → %d results (%.1f ms)", cls.__name__, query[:50], len(results), elapsed)
        return results

    @classmethod
    def search_str(
        cls,
        query: str,
        n: int | None = None,
        caller: str = "",
        max_chars: int = 3000,
    ) -> str:
        """Return formatted context string for LLM prompts."""
        return _fmt_results(cls.search(query, n=n, caller=caller), max_chars=max_chars)

    @classmethod
    def search_multi(
        cls,
        queries: list[str],
        n_per_query: int | None = None,
        caller: str = "",
        dedup: bool = True,
    ) -> list[dict]:
        """Run multiple queries and merge results, optionally deduplicating."""
        cls._check_access(caller)
        spec = get_spec(cls.COLLECTION)
        seen_ids: set[str] = set()
        merged: list[dict] = []
        for query in queries:
            results, _ = _raw_search(query, cls.COLLECTION, n_per_query or spec.default_top_k)
            for r in results:
                key = r.get("content", "")[:100]
                if dedup and key in seen_ids:
                    continue
                seen_ids.add(key)
                merged.append(r)
        return merged


# =============================================================================
# TYPED RETRIEVAL CLASSES
# =============================================================================

class BusinessRetrieval(_BaseRetrieval):
    """
    Retrieval from business_collection.
    Accessible by all investigation nodes.
    Contains: SOP, manuals, requirements, business rules, Excel data.
    """
    COLLECTION = "business_collection"


class TechnicalRetrieval(_BaseRetrieval):
    """
    Retrieval from technical_collection.
    Accessible by all investigation nodes.
    Contains: architecture docs, API catalog, DB schemas, module docs.
    """
    COLLECTION = "technical_collection"


class CodeRetrieval(_BaseRetrieval):
    """
    Retrieval from source_code_collection.
    Accessible by all investigation nodes.
    Contains: raw source code chunks (controllers, services, repos, SQL).
    """
    COLLECTION = "source_code_collection"


class PromptRetrieval(_BaseRetrieval):
    """
    Retrieval from prompt_collection.
    RESTRICTED: only Investigation_Coordinator, Prompt_Manager,
    Workflow_Planner, Agent_Builder, Prompt_Optimizer may access.

    DO NOT import this class in Business_Analyst, Support_Analyst,
    Technical_Analyst, Evidence_Collector, or Root_Cause_Analyzer modules.
    """
    COLLECTION = "prompt_collection"

    @classmethod
    def search_by_prompt_type(
        cls,
        prompt_type: str,
        n: int | None = None,
        caller: str = "",
    ) -> list[dict]:
        """Search for prompts of a specific type (e.g. 'workflow', 'system_prompt')."""
        cls._check_access(caller)
        spec = get_spec(cls.COLLECTION)
        return _raw_search_with_filter(
            query=prompt_type,
            collection=cls.COLLECTION,
            n=n or spec.default_top_k,
            where={"prompt_type": {"$eq": prompt_type}},
        )[0]

    @classmethod
    def search_by_graph(
        cls,
        graph_name: str,
        n: int | None = None,
        caller: str = "",
    ) -> list[dict]:
        """Search for all prompts belonging to a specific LangGraph."""
        cls._check_access(caller)
        spec = get_spec(cls.COLLECTION)
        return _raw_search_with_filter(
            query=graph_name,
            collection=cls.COLLECTION,
            n=n or spec.default_top_k,
            where={"graph": {"$eq": graph_name}},
        )[0]

    @classmethod
    def search_by_graph_node(
        cls,
        node_name: str,
        n: int | None = None,
        caller: str = "",
    ) -> list[dict]:
        """Search for prompts owned by or describing a specific graph node."""
        cls._check_access(caller)
        spec = get_spec(cls.COLLECTION)
        return _raw_search_with_filter(
            query=node_name,
            collection=cls.COLLECTION,
            n=n or spec.default_top_k,
            where={"graph_node": {"$eq": node_name}},
        )[0]

    @classmethod
    def search_by_stage(
        cls,
        stage: str,
        n: int | None = None,
        caller: str = "",
    ) -> list[dict]:
        """Search for prompts at a specific workflow stage."""
        cls._check_access(caller)
        spec = get_spec(cls.COLLECTION)
        return _raw_search_with_filter(
            query=stage,
            collection=cls.COLLECTION,
            n=n or spec.default_top_k,
            where={"stage": {"$eq": stage}},
        )[0]


# =============================================================================
# REGISTRY-DRIVEN FACTORY  (for runtime use, e.g. dynamic dashboards)
# =============================================================================

_CLASS_MAP: dict[str, type[_BaseRetrieval]] = {
    "business_collection":    BusinessRetrieval,
    "technical_collection":   TechnicalRetrieval,
    "source_code_collection": CodeRetrieval,
    "prompt_collection":      PromptRetrieval,
}


def get_retrieval_class(collection_name: str) -> type[_BaseRetrieval]:
    """Return the typed retrieval class for a collection name."""
    name = resolve_name(collection_name)
    cls = _CLASS_MAP.get(name)
    if cls is None:
        raise ValueError(
            f"No retrieval class for '{collection_name}'. "
            f"Known: {', '.join(_CLASS_MAP)}."
        )
    return cls


def search_collection(
    collection_name: str,
    query: str,
    n: int | None = None,
    caller: str = "",
) -> list[dict]:
    """Generic search dispatcher — used by smoke tests and orchestration layer."""
    return get_retrieval_class(collection_name).search(query, n=n, caller=caller)
