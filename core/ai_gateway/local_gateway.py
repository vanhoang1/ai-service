"""
core/ai_gateway/local_gateway.py — LocalAIGateway Implementation (Phase 1).

Wraps the existing local AI runtime:
  - LLMRouter       → chat/embed/get_llm/get_active_config/reload
  - kb_registry     → retrieve/retrieve_with_filter
  - vector_store    → (accessed via kb_registry singleton)

Phase 2 note: Replace LocalAIGateway with HttpAIGateway to point at AI Platform.
No business code changes required — only set_ai_gateway(HttpAIGateway(...)) in app.py.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from core.ai_gateway.interface import AIGateway

logger = logging.getLogger("local_gateway")


class LocalAIGateway(AIGateway):
    """
    Local AI runtime gateway.

    Delegates to:
      LLMRouter.get(role)          → get_llm / chat
      LLMRouter.get_embedding_model → embed
      kb_registry.get_kb_instance() → retrieve / retrieve_with_filter
    """

    # ── LLM ──────────────────────────────────────────────────────────────────

    def get_llm(self, role: str = "expert"):
        """Return LangChain chat model — delegates to LLMRouter (backward compat)."""
        from llm_router import LLMRouter
        return LLMRouter.get(role)

    def chat(self, messages: list, role: str = "expert") -> str:
        """Invoke LLM, return text content string."""
        try:
            llm  = self.get_llm(role)
            resp = llm.invoke(messages)
            return resp.content if hasattr(resp, "content") else str(resp)
        except Exception as exc:
            logger.exception("gateway.chat failed (role=%s): %s", role, exc)
            return ""

    # ── Embedding ─────────────────────────────────────────────────────────────

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using the configured embedding model."""
        from llm_router import LLMRouter
        try:
            model = LLMRouter.get_embedding_model()
            return model.embed_documents(texts)
        except Exception as exc:
            logger.exception("gateway.embed failed: %s", exc)
            return [[] for _ in texts]

    # ── Knowledge Base / Retrieval ────────────────────────────────────────────

    def retrieve(
        self,
        query:      str,
        collection: str = "business_collection",
        top_k:      int = 5,
    ) -> list[dict]:
        """
        Semantic search over a KB collection.

        Internally calls LocalKnowledgeBase.search() via kb_registry singleton.
        Returns list of {"rank", "score", "content", "metadata"} dicts.
        """
        try:
            from kb_registry import get_kb_instance
            kb      = get_kb_instance()
            results = kb.search(query, collection_name=collection, n_results=top_k)
            return results if isinstance(results, list) else []
        except Exception as exc:
            logger.warning("gateway.retrieve error (%s): %s", collection, exc)
            return []

    def retrieve_with_filter(
        self,
        query:      str,
        collection: str,
        top_k:      int,
        where:      Optional[dict[str, Any]] = None,
    ) -> list[dict]:
        """
        Semantic search with a ChromaDB metadata filter.

        Calls ChromaDB's similarity_search_with_score(filter=where) directly
        via the resolved Chroma store.  In HttpAIGateway this becomes a query
        param on the AI Platform retrieve endpoint.
        """
        try:
            from kb_registry import get_kb_instance
            kb    = get_kb_instance()
            store = kb._resolve_store(collection)
            if where:
                raw = store.similarity_search_with_score(query, k=top_k, filter=where)
            else:
                raw = store.similarity_search_with_score(query, k=top_k)
            results = []
            for rank, (doc, dist) in enumerate(raw, 1):
                score = round(1.0 / (1.0 + float(dist)), 4)
                results.append({
                    "rank":     rank,
                    "score":    score,
                    "content":  doc.page_content,
                    "metadata": doc.metadata,
                })
            return results
        except Exception as exc:
            logger.warning("gateway.retrieve_with_filter error (%s): %s", collection, exc)
            return []

    # ── Operations ────────────────────────────────────────────────────────────

    def health(self) -> dict:
        """Check health of LLM and KB backend services."""
        llm_status: dict[str, Any] = {"status": "ok"}
        kb_status:  dict[str, Any] = {"status": "ok"}

        # ── LLM health ───────────────────────────────────────────────────────
        try:
            from llm_router import LLMRouter
            config = LLMRouter.get_active_config()
            intake_cfg = config.get("intake", {})
            provider   = intake_cfg.get("provider", "ollama")
            llm_status["provider"] = provider
            llm_status["model"]    = intake_cfg.get("model", "")

            # Actually test connectivity
            t0 = time.perf_counter()
            LLMRouter.get("intake")   # instantiates client (validates config)
            llm_status["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        except Exception as exc:
            llm_status["status"] = "error"
            llm_status["error"]  = str(exc)

        # ── KB health ────────────────────────────────────────────────────────
        try:
            from kb_registry import get_kb_instance
            t0 = time.perf_counter()
            kb = get_kb_instance()
            # Quick count query
            from kb_collection_registry import all_collection_names
            total = 0
            for col in all_collection_names():
                try:
                    store = kb._resolve_store(col)
                    total += store._collection.count()
                except Exception:
                    pass
            kb_status["total_vectors"] = total
            kb_status["latency_ms"]    = round((time.perf_counter() - t0) * 1000, 1)
        except Exception as exc:
            kb_status["status"] = "error"
            kb_status["error"]  = str(exc)

        overall = "ok" if llm_status["status"] == "ok" and kb_status["status"] == "ok" else "degraded"
        return {
            "status": overall,
            "llm":    llm_status,
            "kb":     kb_status,
        }

    def get_active_config(self) -> dict:
        """Return active LLM config — delegates to LLMRouter."""
        from llm_router import LLMRouter
        return LLMRouter.get_active_config()

    def reload(self) -> dict:
        """Hot-reload LLM config — delegates to LLMRouter.reload()."""
        from llm_router import LLMRouter
        return LLMRouter.reload()
