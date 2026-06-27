"""
core/http/ai_platform_client.py — Shared HTTP client for AI Platform API.

Every remote AI call goes through this class.
RemoteAIGateway is the only caller — no other module imports this file.

Timeouts (per-operation):
    retrieve : 15 s
    embed    : 60 s
    chat     : 300 s
    other    : 30 s

Retry policy — 3 attempts, exponential backoff (0.5 / 1.0 / 2.0 s) on:
    HTTP 429, 500, 502, 503, 504, and network timeouts.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import httpx

logger = logging.getLogger("ai_platform_client")

_RETRYABLE_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_MAX_RETRIES:      int             = 3
_BACKOFF:          tuple[float, ...] = (0.5, 1.0, 2.0)

_TIMEOUT_RETRIEVE = httpx.Timeout(15.0,  connect=5.0)
_TIMEOUT_EMBED    = httpx.Timeout(60.0,  connect=5.0)
_TIMEOUT_CHAT     = httpx.Timeout(300.0, connect=5.0)
_TIMEOUT_DEFAULT  = httpx.Timeout(30.0,  connect=5.0)


class AIPlatformClient:
    """
    Synchronous HTTP client wrapping all AI Platform endpoints.

    AI Platform API contract:
        POST /api/v1/retrieve → {"results": [...]}
        POST /api/v1/chat     → {"content": "..."}
        POST /api/v1/embed    → {"embeddings": [[...]]}
        GET  /api/v1/health   → {"status": "...", "llm": {...}, "kb": {...}}
        GET  /api/v1/config   → {"intake": {...}, "expert": {...}, ...}
        POST /api/v1/reload   → {"intake": {...}, "expert": {...}, ...}
    """

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._client   = httpx.Client(
            base_url      = self._base_url,
            follow_redirects = True,
        )

    # ── Internal HTTP helpers ─────────────────────────────────────────────────

    def _post(self, path: str, body: dict, timeout: httpx.Timeout) -> dict:
        last_exc: Optional[Exception] = None

        for attempt in range(_MAX_RETRIES):
            t0 = time.perf_counter()
            try:
                resp = self._client.post(path, json=body, timeout=timeout)
                ms   = round((time.perf_counter() - t0) * 1000, 1)

                if resp.status_code in _RETRYABLE_STATUS and attempt < _MAX_RETRIES - 1:
                    logger.warning(
                        "[RemoteGateway] POST %s → %d  retry=%d",
                        path, resp.status_code, attempt + 1,
                    )
                    time.sleep(_BACKOFF[attempt])
                    continue

                logger.info("[RemoteGateway] POST %s %d ms", path, ms)
                resp.raise_for_status()
                return resp.json()

            except httpx.TimeoutException as exc:
                ms = round((time.perf_counter() - t0) * 1000, 1)
                logger.warning(
                    "[RemoteGateway] timeout POST %s  retry=%d  (%.0f ms)",
                    path, attempt + 1, ms,
                )
                last_exc = exc
                if attempt < _MAX_RETRIES - 1:
                    time.sleep(_BACKOFF[attempt])

            except httpx.HTTPStatusError as exc:
                ms = round((time.perf_counter() - t0) * 1000, 1)
                logger.error(
                    "[RemoteGateway] HTTP error POST %s → %d: %s  (%.0f ms)",
                    path, exc.response.status_code, exc.response.text[:200], ms,
                )
                raise

        raise last_exc or RuntimeError(
            f"POST {path} failed after {_MAX_RETRIES} retries"
        )

    def _get(self, path: str, timeout: httpx.Timeout = _TIMEOUT_DEFAULT) -> dict:
        last_exc: Optional[Exception] = None

        for attempt in range(_MAX_RETRIES):
            t0 = time.perf_counter()
            try:
                resp = self._client.get(path, timeout=timeout)
                ms   = round((time.perf_counter() - t0) * 1000, 1)

                if resp.status_code in _RETRYABLE_STATUS and attempt < _MAX_RETRIES - 1:
                    logger.warning(
                        "[RemoteGateway] GET %s → %d  retry=%d",
                        path, resp.status_code, attempt + 1,
                    )
                    time.sleep(_BACKOFF[attempt])
                    continue

                logger.info("[RemoteGateway] GET %s %d ms", path, ms)
                resp.raise_for_status()
                return resp.json()

            except httpx.TimeoutException as exc:
                ms = round((time.perf_counter() - t0) * 1000, 1)
                logger.warning(
                    "[RemoteGateway] timeout GET %s  retry=%d  (%.0f ms)",
                    path, attempt + 1, ms,
                )
                last_exc = exc
                if attempt < _MAX_RETRIES - 1:
                    time.sleep(_BACKOFF[attempt])

            except httpx.HTTPStatusError as exc:
                ms = round((time.perf_counter() - t0) * 1000, 1)
                logger.error(
                    "[RemoteGateway] HTTP error GET %s → %d: %s  (%.0f ms)",
                    path, exc.response.status_code, exc.response.text[:200], ms,
                )
                raise

        raise last_exc or RuntimeError(
            f"GET {path} failed after {_MAX_RETRIES} retries"
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query:      str,
        collection: str,
        top_k:      int,
        filter:     Optional[dict[str, Any]] = None,
    ) -> list[dict]:
        body: dict[str, Any] = {
            "query":      query,
            "collection": collection,
            "top_k":      top_k,
        }
        if filter:
            body["filter"] = filter
        resp = self._post("/api/v1/retrieve", body, _TIMEOUT_RETRIEVE)
        return resp.get("results", [])

    def chat(
        self,
        messages: list[dict],
        role:     str = "expert",
    ) -> str:
        resp = self._post(
            "/api/v1/chat",
            {"messages": messages, "role": role},
            _TIMEOUT_CHAT,
        )
        return resp.get("content", "")

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._post("/api/v1/embed", {"texts": texts}, _TIMEOUT_EMBED)
        return resp.get("embeddings", [[] for _ in texts])

    def health(self) -> dict:
        try:
            return self._get("/api/v1/health")
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def config(self) -> dict:
        try:
            return self._get("/api/v1/config")
        except Exception as exc:
            logger.warning("[RemoteGateway] config fetch failed: %s", exc)
            return {}

    def reload(self) -> dict:
        try:
            return self._post("/api/v1/reload", {}, _TIMEOUT_DEFAULT)
        except Exception as exc:
            logger.error("[RemoteGateway] reload failed: %s", exc)
            return {}

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
