"""
core/ai_gateway/interface.py — AIGateway Abstract Interface.

Design contract:
  - All AI-runtime access goes through this interface.
  - Business logic (agents, API routes) only imports from core.ai_gateway.
  - No module outside core/ai_gateway/ may import Ollama, ChromaDB, or any
    specific AI provider library directly.
  - LocalAIGateway wraps the current local runtime (LLMRouter + LocalKnowledgeBase).
  - Future phases replace LocalAIGateway with HttpAIGateway (no business code changes).

Methods:
  get_llm(role)                  → LangChain BaseChatModel   (backward-compat for .invoke())
  chat(messages, role)           → str                       (forward-looking: single call, returns text)
  retrieve(query, collection, k) → list[dict]                (semantic KB search)
  retrieve_with_filter(...)      → list[dict]                (semantic KB search + metadata filter)
  embed(texts)                   → list[list[float]]         (get embedding vectors)
  health()                       → dict                      (AI services health check)
  get_active_config()            → dict                      (current model configuration)
  reload()                       → dict                      (hot-reload model config, returns new config)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class AIGateway(ABC):
    """
    Abstract gateway to all AI capabilities.

    Every concrete implementation must satisfy this contract identically so
    that swapping LocalAIGateway for HttpAIGateway is a one-line change:
        set_ai_gateway(HttpAIGateway(base_url=...))
    """

    # ── LLM ──────────────────────────────────────────────────────────────────

    @abstractmethod
    def get_llm(self, role: str = "expert"):
        """
        Return a LangChain-compatible chat model for the given role.

        Backward-compatibility method: callers that do `llm.invoke(messages)`
        continue working without any logic change.

        Args:
            role: "intake" | "expert" (or custom role from config.yaml)

        Returns:
            BaseChatModel — ready for .invoke() / .stream()
        """

    @abstractmethod
    def chat(self, messages: list, role: str = "expert") -> str:
        """
        Invoke LLM and return the text content.

        Forward-looking method: in HttpAIGateway this becomes a single HTTP
        request, decoupled from LangChain entirely.

        Args:
            messages: list of LangChain message objects (SystemMessage, HumanMessage)
            role:     "intake" | "expert"

        Returns:
            str — the model's response text
        """

    # ── Embedding ─────────────────────────────────────────────────────────────

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Return embedding vectors for a list of texts.

        Args:
            texts: raw text strings to embed

        Returns:
            list of float vectors (one per input text)
        """

    # ── Knowledge Base / Vector Store ─────────────────────────────────────────

    @abstractmethod
    def retrieve(
        self,
        query:      str,
        collection: str = "business_collection",
        top_k:      int = 5,
    ) -> list[dict]:
        """
        Semantic search over a KB collection.

        Returns a list of result dicts, each with:
            {"rank": int, "score": float, "content": str, "metadata": dict}
        """

    @abstractmethod
    def retrieve_with_filter(
        self,
        query:      str,
        collection: str,
        top_k:      int,
        where:      Optional[dict[str, Any]] = None,
    ) -> list[dict]:
        """
        Semantic search with a metadata filter (ChromaDB WHERE-clause format
        on local; translated to query params on HTTP platform).

        Same return format as retrieve().
        """

    # ── Operations ────────────────────────────────────────────────────────────

    @abstractmethod
    def health(self) -> dict:
        """
        Check the health of all AI backend services.

        Returns a dict with at least:
            {"llm": {"status": "ok"|"error", ...},
             "kb":  {"status": "ok"|"error", ...}}
        """

    @abstractmethod
    def get_active_config(self) -> dict:
        """
        Return the current active model configuration (no secrets).

        Shape mirrors LLMRouter.get_active_config():
            {"intake": {"provider": ..., "model": ..., ...},
             "expert": {...},
             "embedding": {...}}
        """

    @abstractmethod
    def reload(self) -> dict:
        """
        Hot-reload AI configuration without restarting.

        Returns the new active config dict.
        """

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def close(self) -> None:
        """
        Release resources held by this gateway (HTTP connections, thread pools).

        Default is a no-op — LocalAIGateway has nothing to close.
        RemoteAIGateway overrides this to close the httpx.Client.
        Called by app.py lifespan shutdown.
        """
