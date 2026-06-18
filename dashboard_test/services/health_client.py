"""
dashboard_test/services/health_client.py — Health checks for all external services.

All checks are non-blocking and return safe defaults on failure.
Dashboard uses these to display status banners, never to gate functionality.
"""
from __future__ import annotations

import time as _time

import requests as _req

from dashboard_test.config import AI_API_URL, OLLAMA_URL, LANGSMITH_ENDPOINT
from dashboard_test.services.api_client import get_client, R


def _ping_url(url: str, timeout: float = 3.0) -> tuple[bool, str]:
    """Ping any absolute URL. Returns (ok, message)."""
    try:
        t0 = _time.perf_counter()
        r  = _req.get(url, timeout=timeout)
        ms = (_time.perf_counter() - t0) * 1000
        return True, f"HTTP {r.status_code} ({ms:.0f}ms)"
    except _req.exceptions.ConnectionError:
        return False, "Connection refused"
    except _req.exceptions.Timeout:
        return False, "Timeout"
    except Exception as exc:
        return False, str(exc)[:80]


def check_startup_health() -> dict:
    """
    Quick startup health check. Returns dict with service statuses.
    Called once on dashboard load — results cached in session_state.
    """
    ai_ok,   ai_msg   = _ping_url(f"{AI_API_URL}{R.HEALTH}", 3.0)
    oll_ok,  oll_msg  = _ping_url(f"{OLLAMA_URL}/api/tags",  3.0)
    ls_ok,   ls_msg   = _ping_url(f"{LANGSMITH_ENDPOINT}/ok", 3.0)

    return {
        "ai_server": {"ok": ai_ok,  "msg": ai_msg,  "url": AI_API_URL},
        "ollama":    {"ok": oll_ok, "msg": oll_msg,  "url": OLLAMA_URL},
        "langsmith": {"ok": ls_ok,  "msg": ls_msg,   "url": LANGSMITH_ENDPOINT},
    }


def check_all_services() -> dict:
    """Full service check — called from System Health tab."""
    result = check_startup_health()

    # ChromaDB: check via AI service /api/v1/health (embedded, not HTTP server)
    health_data = get_client().get(R.HEALTH, timeout=5)
    if "_error" not in health_data:
        chroma_info = health_data.get("vector_store") or health_data.get("chromadb")
        if chroma_info:
            result["chromadb"] = {"ok": True, "msg": str(chroma_info), "url": "embedded"}
        else:
            result["chromadb"] = {"ok": True, "msg": "AI Server OK (ChromaDB embedded)", "url": "embedded"}
    else:
        result["chromadb"] = {"ok": False, "msg": health_data["_error"], "url": "embedded"}

    return result


def get_detailed_health() -> dict | None:
    """GET /api/v1/health -> full health dict or None on error."""
    data = get_client().get(R.HEALTH, timeout=5)
    return None if "_error" in data else data
