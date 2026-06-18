"""
services/workflow_client.py — Workflow / run tracking API calls.
"""
from __future__ import annotations

from typing import Optional

import requests

from dashboard_test.config import AI_API_URL


def get_latest_run() -> Optional[dict]:
    """
    GET /workflow/latest — most recent pipeline run.
    Returns run dict or None on error.
    """
    try:
        r = requests.get(f"{AI_API_URL}/workflow/latest", timeout=5)
        return r.json() if r.ok else None
    except Exception:
        return None


def list_runs(limit: int = 20) -> list[dict]:
    """GET /workflow/runs?limit=N — list recent runs."""
    try:
        r = requests.get(f"{AI_API_URL}/workflow/runs", params={"limit": limit}, timeout=5)
        if r.ok:
            data = r.json()
            return data if isinstance(data, list) else data.get("runs", [])
    except Exception:
        pass
    return []


def get_run(run_id: str) -> Optional[dict]:
    """GET /workflow/runs/{run_id} — single run detail."""
    try:
        r = requests.get(f"{AI_API_URL}/workflow/runs/{run_id}", timeout=5)
        return r.json() if r.ok else None
    except Exception:
        return None


def get_events(run_id: str) -> list[dict]:
    """
    GET /workflow/events/{run_id} — SSE event list as snapshot.
    The original dashboard polled this endpoint to build the step-by-step view.
    Returns list of event dicts or [] on error.
    """
    try:
        r = requests.get(f"{AI_API_URL}/workflow/events/{run_id}", timeout=10, stream=False)
        if r.ok:
            data = r.json()
            return data if isinstance(data, list) else data.get("events", [])
    except Exception:
        pass
    return []


def get_graph_url() -> str:
    """Return the LangGraph Studio URL (always static — not a network call)."""
    return "http://localhost:2024"
