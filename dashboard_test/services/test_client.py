"""
dashboard_test/services/test_client.py — HTTP client for the AI Testing Center API.
"""
from __future__ import annotations

from typing import Optional

from dashboard_test.services.api_client import get_client, R


# ── History ───────────────────────────────────────────────────────────────────

def get_history(limit: int = 50) -> list[dict]:
    result = get_client().get(R.TESTING_HISTORY, params={"limit": limit})
    if isinstance(result, list):
        return result
    return result.get("runs", []) if "_error" not in result else []


def get_history_run(run_id: str) -> dict:
    return get_client().get(f"{R.TESTING_HISTORY}/{run_id}")


def delete_history_run(run_id: str) -> dict:
    return get_client().delete(f"{R.TESTING_HISTORY}/{run_id}")


# ── KB Health ─────────────────────────────────────────────────────────────────

def kb_health() -> dict:
    return get_client().get(R.TESTING_KB_HEALTH)


# ── Retrieval Test ────────────────────────────────────────────────────────────

def test_retrieval(query: str, collection: str = "technical", top_k: int = 5) -> dict:
    return get_client().post(R.TESTING_RETRIEVAL, body={"query": query, "collection": collection, "top_k": top_k})


# ── AI Analysis ───────────────────────────────────────────────────────────────

def analyze_failure(
    test_name: str,
    failure_message: str,
    traceback: str,
    stdout: str = "",
) -> dict:
    return get_client().post(R.TESTING_ANALYZE, body={
        "test_name":       test_name,
        "failure_message": failure_message,
        "traceback":       traceback,
        "stdout":          stdout,
    }, timeout=90.0)


# ── Performance ───────────────────────────────────────────────────────────────

def run_benchmark(endpoint: str = "/api/v1/health", requests_count: int = 20) -> dict:
    return get_client().post(R.TESTING_PERFORMANCE, body={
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
    return get_client().post(R.TESTING_WORKFLOW, body=body, timeout=180.0)
