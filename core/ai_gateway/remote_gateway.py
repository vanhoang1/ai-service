"""
core/ai_gateway/remote_gateway.py — RemoteAIGateway implementation.

Routes all AI calls to a remote AI Platform via HTTP.
Business layer cannot distinguish LocalAIGateway from RemoteAIGateway —
both implement AIGateway identically.

Activate:
    AI_MODE=REMOTE
    AI_PLATFORM_URL=http://ai-platform.internal:9000

create_gateway() in factory.py selects this implementation automatically.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from core.ai_gateway.interface import AIGateway
from core.http.ai_platform_client import AIPlatformClient

logger = logging.getLogger("remote_gateway")


# =============================================================================
# RemoteChatModel — adapter that quacks like LangChain BaseChatModel
# =============================================================================

class _ChatResponse:
    """Minimal response object matching LangChain AIMessage shape."""

    def __init__(self, content: str) -> None:
        self.content = content

    def __str__(self) -> str:
        return self.content


def _serialize_messages(messages: list) -> list[dict]:
    """
    Normalize agent message formats to wire JSON for the AI Platform.

    Accepts two forms used by agents in this project:
      - list of (role, content) tuples — most agent prompts
      - list of LangChain message objects — SystemMessage / HumanMessage
    """
    wire: list[dict] = []
    for m in messages:
        if isinstance(m, tuple) and len(m) == 2:
            role, content = m
            wire.append({
                "role":    "user" if role == "human" else str(role),
                "content": str(content),
            })
        else:
            # LangChain message object: has .type ("system" | "human" | "ai")
            # and .content (str)
            role    = getattr(m, "type", "user")
            content = getattr(m, "content", str(m))
            wire.append({
                "role":    "user" if role == "human" else str(role),
                "content": str(content),
            })
    return wire


class RemoteChatModel:
    """
    LangChain-compatible chat model backed by the AI Platform HTTP API.

    Implements the interface subset used by this project:
        .invoke(messages)  → object with .content  (most agents)
        .stream(messages)  → yields objects with .content (streaming consumers)

    Returned by RemoteAIGateway.get_llm(role).
    Not a BaseChatModel subclass — it only needs to quack like one.
    """

    def __init__(self, client: AIPlatformClient, role: str) -> None:
        self._client = client
        self._role   = role

    def invoke(self, messages) -> _ChatResponse:
        wire    = _serialize_messages(messages if isinstance(messages, list) else [messages])
        content = self._client.chat(wire, self._role)
        return _ChatResponse(content)

    def stream(self, messages):
        """Single-chunk fallback — AI Platform SSE streaming added in Phase 3."""
        yield self.invoke(messages)


# =============================================================================
# RemoteAIGateway
# =============================================================================

class RemoteAIGateway(AIGateway):
    """
    AIGateway that forwards every request to a remote AI Platform over HTTP.

    Business agents call the same get_llm() / retrieve() / embed() methods as
    with LocalAIGateway — only the transport changes.

    All HTTP calls go through AIPlatformClient (retry, timeout, logging).
    """

    def __init__(self, base_url: str) -> None:
        self._client = AIPlatformClient(base_url=base_url)
        logger.info("RemoteAIGateway initialized → %s", base_url)

    # ── LLM ──────────────────────────────────────────────────────────────────

    def get_llm(self, role: str = "expert") -> RemoteChatModel:
        """Return a RemoteChatModel for the given role (intake | expert)."""
        return RemoteChatModel(self._client, role)

    def chat(self, messages: list, role: str = "expert") -> str:
        """Serialize messages and call POST /api/v1/chat on the AI Platform."""
        return self._client.chat(_serialize_messages(messages), role)

    # ── Embedding ─────────────────────────────────────────────────────────────

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Call POST /api/v1/embed on the AI Platform."""
        return self._client.embed(texts)

    # ── Knowledge Base ────────────────────────────────────────────────────────

    def retrieve(
        self,
        query:      str,
        collection: str = "business_collection",
        top_k:      int = 5,
    ) -> list[dict]:
        """Call POST /api/v1/retrieve on the AI Platform."""
        return self._client.retrieve(query, collection, top_k)

    def retrieve_with_filter(
        self,
        query:      str,
        collection: str,
        top_k:      int,
        where:      Optional[dict[str, Any]] = None,
    ) -> list[dict]:
        """Call POST /api/v1/retrieve with optional metadata filter."""
        return self._client.retrieve(query, collection, top_k, filter=where)

    # ── Operations ────────────────────────────────────────────────────────────

    def health(self) -> dict:
        """
        Forward GET /api/v1/health and normalize to LocalAIGateway shape:
            {"status": ..., "llm": {...}, "kb": {...}}
        """
        raw = self._client.health()
        # If the AI Platform returns a richer shape, pass it through.
        # If it returns a flat {"status": "ok"} (e.g. older version), normalize it.
        if "llm" not in raw or "kb" not in raw:
            status = raw.get("status", "error")
            return {
                "status": status,
                "llm":    {"status": status},
                "kb":     {"status": status},
                **{k: v for k, v in raw.items() if k not in ("status", "llm", "kb")},
            }
        return raw

    def get_active_config(self) -> dict:
        """Forward GET /api/v1/config from the AI Platform."""
        return self._client.config()

    def reload(self) -> dict:
        """Forward POST /api/v1/reload to the AI Platform."""
        return self._client.reload()

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()
        logger.info("RemoteAIGateway closed")
