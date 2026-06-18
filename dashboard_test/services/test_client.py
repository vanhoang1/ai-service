"""
dashboard_test/services/test_client.py — HTTP client for the AI Testing Center API.
"""
from __future__ import annotations

from typing import Optional
import requests

from dashboard_test.config import AI_API_URL

_BASE = f"{AI_API_URL}/api/v1/testing"


def _get(path: str, params: dict | None = None, timeout: float = 15.0) -> dict:
    try:
        r = requests.get(f"{_BASE}{path}", params=params, timeout=timeout)
        return r.json() if r.ok else {"_error": f"HTTP {r.status_code}: {r.text[:200]}"}
    except requests.exceptions.ConnectionError:
        return {"_error": "connection_refused"}
    except Exception as exc:
        return {"_error": str(exc)}


def _post(path: str, body: dict | None = None, timeout: float = 60.0) -> dict:
    try:
        r = requests.post(f"{_BASE}{path}", json=body, timeout=timeout)
        return r.json() if r.ok else {"_error": f"HTTP {r.status_code}: {r.text[:200]}"}
    except requests.exceptions.ConnectionError:
        return {"_error": "connection_refused"}
    except Exception as exc:
        return {"_error": str(exc)}


def _delete(path: str, timeout: float = 10.0) -> dict:
    try:
        r = requests.delete(f"{_BASE}{path}", timeout=timeout)
        return r.json() if r.ok else {"_error": f"HTTP {r.status_code}"}
    except Exception as exc:
        return {"_error": str(exc)}


# ── History ───────────────────────────────────────────────────────────────────

def get_history(limit: int = 50) -> list[dict]:
    result = _get("/history", params={"limit": limit})
    if isinstance(result, list):
        return result
    return []


def get_history_run(run_id: str) -> dict:
    return _get(f"/history/{run_id}")


def delete_history_run(run_id: str) -> dict:
    return _delete(f"/history/{run_id}")


# ── KB Health ─────────────────────────────────────────────────────────────────

def kb_health() -> dict:
    return _get("/kb/health")


# ── Retrieval Test ────────────────────────────────────────────────────────────

def test_retrieval(query: str, collection: str = "technical", top_k: int = 5) -> dict:
    return _post("/retrieval", {"query": query, "collection": collection, "top_k": top_k})


# ── AI Analysis ───────────────────────────────────────────────────────────────

def analyze_failure(
    test_name: str,
    failure_message: str,
    traceback: str,
    stdout: str = "",
) -> dict:
    return _post("/analyze", {
        "test_name":       test_name,
        "failure_message": failure_message,
        "traceback":       traceback,
        "stdout":          stdout,
    }, timeout=90.0)


# ── Performance ───────────────────────────────────────────────────────────────

def run_benchmark(endpoint: str = "/api/v1/health", requests_count: int = 20) -> dict:
    return _post("/performance", {
        "endpoint":       endpoint,
        "requests_count": requests_count,
    }, timeout=120.0)


# ── Workflow Test ─────────────────────────────────────────────────────────────

def run_workflow_test(
    email_body: str,
    subject: str = "Test Email",
    sender: str = "test@example.com",
    email_category: Optional[str] = None,
) -> dict:
    body: dict = {"email_body": email_body, "subject": subject, "sender": sender}
    if email_category:
        body["email_category"] = email_category
    return _post("/workflow", body, timeout=180.0)
