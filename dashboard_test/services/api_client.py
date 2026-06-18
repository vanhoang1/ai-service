"""
dashboard_test/services/api_client.py — Unified HTTP client for the AI Service.

Single source of truth for all endpoint URLs.  All Dashboard service modules
import from here instead of constructing URLs themselves.

Usage:
    from dashboard_test.services.api_client import get_client, R

    data = get_client().get(R.HEALTH)
    data = get_client().post(R.KB_UPLOAD, files=..., data=...)
"""
from __future__ import annotations

import threading
from typing import Any, Optional

import requests

from dashboard_test.config import AI_API_URL


# =============================================================================
# URL REGISTRY  (R is the short alias used throughout the codebase)
# =============================================================================

class _Routes:
    """Canonical URL paths for every API endpoint.

    Versioned API (/api/v1/*)  — all user-facing + KB + Testing + Catalog
    Management (/workflow/*, /workspace/*, …) — internal ops, no version prefix
    Legacy aliases — kept for backward compat only; prefer canonical forms
    """

    # ── Versioned API (/api/v1/) ──────────────────────────────────────────────
    HEALTH         = "/api/v1/health"
    VERSION        = "/api/v1/version"
    CHAT           = "/api/v1/chat"
    ANALYZE_EMAIL  = "/api/v1/analyze-email"
    RAG_SEARCH     = "/api/v1/rag/search"

    # Knowledge Base
    KB             = "/api/v1/kb"          # base prefix
    KB_STATUS      = "/api/v1/kb/status"
    KB_HEALTH      = "/api/v1/kb/health"
    KB_DOCUMENTS   = "/api/v1/kb/documents"
    KB_SEARCH      = "/api/v1/kb/search"
    KB_UPLOAD      = "/api/v1/kb/upload"
    KB_REBUILD     = "/api/v1/kb/rebuild"
    KB_REBUILD_STATUS = "/api/v1/kb/rebuild-status"
    KB_DEBUG       = "/api/v1/kb/debug"
    KB_CONFIG      = "/api/v1/kb/config"
    KB_STORAGE_VALIDATE = "/api/v1/kb/storage/validate"
    KB_STORAGE_MIGRATE  = "/api/v1/kb/storage/migrate"
    KB_STATISTICS    = "/api/v1/kb/statistics"
    KB_COLLECTIONS   = "/api/v1/kb/collections"
    KB_SCAN          = "/api/v1/kb/scan"
    KB_CANCEL        = "/api/v1/kb/cancel"
    KB_DELETE_ALL    = "/api/v1/kb/all"

    # Catalog
    CATALOG        = "/api/v1/catalog"
    CATALOG_STATS  = "/api/v1/catalog/statistics"
    CATALOG_SEARCH = "/api/v1/catalog/search"
    CATALOG_REBUILD = "/api/v1/catalog/rebuild"

    # Investigation
    INVESTIGATION        = "/api/v1/investigation"
    INVESTIGATION_REPORT = "/api/v1/investigation/report"
    INVESTIGATION_LIST   = "/api/v1/investigation/list"

    # Testing
    TESTING        = "/api/v1/testing"     # base prefix
    TESTING_HISTORY    = "/api/v1/testing/history"
    TESTING_KB_HEALTH  = "/api/v1/testing/kb/health"
    TESTING_RETRIEVAL  = "/api/v1/testing/retrieval"
    TESTING_ANALYZE    = "/api/v1/testing/analyze"
    TESTING_PERFORMANCE = "/api/v1/testing/performance"
    TESTING_WORKFLOW   = "/api/v1/testing/workflow"

    # ── Management (no version prefix) ────────────────────────────────────────
    WORKFLOW_LATEST  = "/workflow/latest"
    WORKFLOW_RUNS    = "/workflow/runs"
    WORKSPACE_SUBMIT = "/workspace/submit"
    WORKSPACE_RESULT = "/workspace/result"   # + /{run_id}
    OBSERVABILITY_TRACES = "/observability/traces"
    MODEL_RELOAD     = "/model-router/reload"
    KB_GENERATOR_STATUS = "/kb-generator/status"
    KB_GENERATOR_TRIGGER = "/kb-generator/trigger"
    PIPELINE_TRIGGER = "/pipeline/trigger"

    # ── Legacy (redirect to canonical) ────────────────────────────────────────
    _LEGACY_HEALTH = "/health"   # → GET /api/v1/health  (307 redirect)
    _LEGACY_CHAT   = "/chat"     # → POST /api/v1/chat   (alias)


# Public alias: "R" is 1 character — convenient in call sites
R = _Routes()


# =============================================================================
# CLIENT
# =============================================================================

class ApiClient:
    """
    Thin HTTP wrapper over requests.  All methods:
      - prepend self._base_url to the path
      - return a dict: response JSON on success, {"_error": "..."} on failure
      - never raise (fail-open)
    """

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")

    def _url(self, path: str) -> str:
        return f"{self._base_url}{path}"

    # ── Core HTTP methods ─────────────────────────────────────────────────────

    def get(
        self,
        path: str,
        params: Optional[dict] = None,
        timeout: float = 10.0,
    ) -> dict:
        try:
            r = requests.get(self._url(path), params=params, timeout=timeout)
            return r.json() if r.ok else {"_error": f"HTTP {r.status_code}", "_body": r.text[:300]}
        except requests.exceptions.ConnectionError:
            return {"_error": "connection_refused", "_url": self._url(path)}
        except requests.exceptions.Timeout:
            return {"_error": "timeout", "_url": self._url(path)}
        except Exception as exc:
            return {"_error": str(exc), "_url": self._url(path)}

    def post(
        self,
        path: str,
        body: Optional[dict] = None,
        files: Any = None,
        data: Optional[dict] = None,
        timeout: float = 60.0,
    ) -> dict:
        try:
            kw: dict = {"timeout": timeout}
            if files is not None:
                kw["files"] = files
                if data:
                    kw["data"] = data
            elif body is not None:
                kw["json"] = body
            r = requests.post(self._url(path), **kw)
            return r.json() if r.ok else {"_error": f"HTTP {r.status_code}", "_body": r.text[:300]}
        except requests.exceptions.ConnectionError:
            return {"_error": "connection_refused", "_url": self._url(path)}
        except requests.exceptions.Timeout:
            return {"_error": "timeout", "_url": self._url(path)}
        except Exception as exc:
            return {"_error": str(exc), "_url": self._url(path)}

    def delete(
        self,
        path: str,
        body: Optional[dict] = None,
        timeout: float = 10.0,
    ) -> dict:
        try:
            kw: dict = {"timeout": timeout}
            if body is not None:
                kw["json"] = body
            r = requests.delete(self._url(path), **kw)
            return r.json() if r.ok else {"_error": f"HTTP {r.status_code}", "_body": r.text[:300]}
        except requests.exceptions.ConnectionError:
            return {"_error": "connection_refused", "_url": self._url(path)}
        except Exception as exc:
            return {"_error": str(exc), "_url": self._url(path)}

    def patch(
        self,
        path: str,
        body: Optional[dict] = None,
        timeout: float = 10.0,
    ) -> dict:
        try:
            kw: dict = {"timeout": timeout}
            if body is not None:
                kw["json"] = body
            r = requests.patch(self._url(path), **kw)
            return r.json() if r.ok else {"_error": f"HTTP {r.status_code}", "_body": r.text[:300]}
        except requests.exceptions.ConnectionError:
            return {"_error": "connection_refused", "_url": self._url(path)}
        except requests.exceptions.Timeout:
            return {"_error": "timeout", "_url": self._url(path)}
        except Exception as exc:
            return {"_error": str(exc), "_url": self._url(path)}

    # ── Streaming GET (SSE / text/event-stream) ───────────────────────────────

    def stream(self, path: str, body: Optional[dict] = None, timeout: float = 120.0):
        """POST that returns a streaming response object (caller iterates lines)."""
        return requests.post(
            self._url(path), json=body, timeout=timeout, stream=True
        )

    # ── Ping helper ───────────────────────────────────────────────────────────

    def ping(self, path: str = R.HEALTH, timeout: float = 3.0) -> tuple[bool, float, str]:
        """Returns (ok, latency_ms, message)."""
        import time as _time
        try:
            t0 = _time.perf_counter()
            r  = requests.get(self._url(path), timeout=timeout)
            ms = (_time.perf_counter() - t0) * 1000
            return True, round(ms, 1), f"HTTP {r.status_code}"
        except requests.exceptions.ConnectionError:
            return False, 0.0, "Connection refused"
        except requests.exceptions.Timeout:
            return False, timeout * 1000, "Timeout"
        except Exception as exc:
            return False, 0.0, str(exc)[:80]

    @property
    def base_url(self) -> str:
        return self._base_url


# =============================================================================
# SINGLETON
# =============================================================================

_client_lock = threading.Lock()
_client: Optional[ApiClient] = None


def get_client() -> ApiClient:
    """Return the process-wide ApiClient singleton (lazy init)."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = ApiClient(AI_API_URL)
    return _client


def reset_client() -> None:
    """Force a new singleton (e.g., after AI_API_URL changes in tests)."""
    global _client
    with _client_lock:
        _client = None
