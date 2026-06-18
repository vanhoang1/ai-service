"""
dashboard_test/services/workflow_client.py — Workflow / run tracking API calls.
"""
from __future__ import annotations

from typing import Optional

from dashboard_test.services.api_client import get_client, R


def get_latest_run() -> Optional[dict]:
    """GET /workflow/latest — most recent pipeline run."""
    data = get_client().get(R.WORKFLOW_LATEST, timeout=5)
    return None if "_error" in data else data


def list_runs(limit: int = 20) -> list[dict]:
    """GET /workflow/runs?limit=N — list recent runs."""
    data = get_client().get(R.WORKFLOW_RUNS, params={"limit": limit}, timeout=5)
    if "_error" in data:
        return []
    return data if isinstance(data, list) else data.get("runs", [])


def get_run(run_id: str) -> Optional[dict]:
    """GET /workflow/runs/{run_id} — single run detail."""
    data = get_client().get(f"{R.WORKFLOW_RUNS}/{run_id}", timeout=5)
    return None if "_error" in data else data


def get_events(run_id: str) -> list[dict]:
    """GET /workflow/events/{run_id} — SSE event list as snapshot."""
    data = get_client().get(f"/workflow/events/{run_id}", timeout=10)
    if "_error" in data:
        return []
    return data if isinstance(data, list) else data.get("events", [])


def get_graph_url() -> str:
    """Return the LangGraph Studio URL (always static — not a network call)."""
    return "http://localhost:2024"
