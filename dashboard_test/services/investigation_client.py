"""
services/investigation_client.py — Load finished investigation reports.

Two sources:
1. AI Service API  — GET /workspace/result/{run_id}
2. Local mail_out/ — read JSON files written by workspace_manager
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import requests

from dashboard_test.config import AI_API_URL, MAIL_OUT


def get_investigation_report(run_id: str) -> Optional[dict]:
    """
    GET /workspace/result/{run_id} — fetch finished report from AI service.
    Returns parsed dict or None on error / not-found.
    """
    try:
        r = requests.get(f"{AI_API_URL}/workspace/result/{run_id}", timeout=10)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:
            return None
    except Exception:
        pass
    return None


def list_mail_out_files(limit: int = 50) -> list[Path]:
    """
    List JSON files in mail_out/ sorted newest-first.
    Returns [] if directory doesn't exist.
    """
    if not MAIL_OUT.exists():
        return []
    files = sorted(MAIL_OUT.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]


def load_mail_out_file(path: Path) -> Optional[dict]:
    """Read and parse a JSON file from mail_out/. Returns None on parse error."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def get_latest_mail_out() -> Optional[dict]:
    """Convenience: load the most recently modified mail_out JSON."""
    files = list_mail_out_files(limit=1)
    if files:
        return load_mail_out_file(files[0])
    return None


def get_observability_traces(limit: int = 20) -> list[dict]:
    """GET /observability/traces — local trace records from traces.db."""
    try:
        r = requests.get(
            f"{AI_API_URL}/observability/traces",
            params={"limit": limit},
            timeout=5,
        )
        if r.ok:
            data = r.json()
            return data if isinstance(data, list) else data.get("traces", [])
    except Exception:
        pass
    return []
