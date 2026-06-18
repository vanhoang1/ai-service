"""
services/health_client.py — Health checks for all external services.

All checks are non-blocking and return safe defaults on failure.
Dashboard uses these to display status banners, never to gate functionality.
"""
from __future__ import annotations

import time
from typing import Optional

import requests

from dashboard_test.config import AI_API_URL, OLLAMA_URL, LANGSMITH_ENDPOINT


def ping(url: str, timeout: float = 3.0) -> tuple[bool, float, str]:
    """HTTP GET ping. Returns (ok, latency_ms, message)."""
    try:
        t0 = time.perf_counter()
        r  = requests.get(url, timeout=timeout)
        ms = (time.perf_counter() - t0) * 1000
        return True, round(ms, 1), f"HTTP {r.status_code}"
    except requests.exceptions.ConnectionError:
        return False, 0.0, "Connection refused"
    except requests.exceptions.Timeout:
        return False, timeout * 1000, "Timeout"
    except Exception as exc:
        return False, 0.0, str(exc)[:80]


def check_startup_health() -> dict:
    """
    Quick startup health check. Returns dict with service statuses.
    Called once on dashboard load — results cached in session_state.
    """
    ai_ok,      _, ai_msg      = ping(f"{AI_API_URL}/health", timeout=3.0)
    ollama_ok,  _, ollama_msg  = ping(f"{OLLAMA_URL}/api/tags", timeout=3.0)
    langsmith_ok, _, ls_msg    = ping(f"{LANGSMITH_ENDPOINT}/ok", timeout=3.0)

    return {
        "ai_server":  {"ok": ai_ok,       "msg": ai_msg,      "url": AI_API_URL},
        "ollama":     {"ok": ollama_ok,    "msg": ollama_msg,  "url": OLLAMA_URL},
        "langsmith":  {"ok": langsmith_ok, "msg": ls_msg,      "url": LANGSMITH_ENDPOINT},
    }


def check_all_services() -> dict:
    """Full service check — called from System Health tab."""
    result = check_startup_health()

    # ChromaDB: check via AI service /health endpoint (embedded, not HTTP server)
    try:
        r = requests.get(f"{AI_API_URL}/health", timeout=5)
        if r.ok:
            health_data = r.json()
            chroma_info = health_data.get("vector_store") or health_data.get("chromadb")
            if chroma_info:
                result["chromadb"] = {"ok": True, "msg": str(chroma_info), "url": "embedded"}
            else:
                result["chromadb"] = {"ok": True, "msg": "AI Server OK (ChromaDB embedded)", "url": "embedded"}
        else:
            result["chromadb"] = {"ok": False, "msg": f"AI Server HTTP {r.status_code}", "url": "embedded"}
    except Exception as exc:
        result["chromadb"] = {"ok": False, "msg": str(exc)[:80], "url": "embedded"}

    return result


def get_detailed_health() -> Optional[dict]:
    """GET /health → full health dict or None on error."""
    try:
        r = requests.get(f"{AI_API_URL}/health", timeout=5)
        return r.json() if r.ok else None
    except Exception:
        return None
