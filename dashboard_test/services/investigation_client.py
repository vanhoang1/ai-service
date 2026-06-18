"""
dashboard_test/services/investigation_client.py — Load finished investigation reports.

Two sources:
1. AI Service API  — GET /workspace/result/{run_id}
2. Local mail_out/ — read JSON files written by workspace_manager
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from dashboard_test.config import MAIL_OUT
from dashboard_test.services.api_client import get_client, R


def get_latest_report() -> Optional[dict]:
    """GET /api/v1/investigation/report — latest investigation report (architecture tab)."""
    data = get_client().get(R.INVESTIGATION_REPORT, timeout=5)
    return None if "_error" in data else data


def get_investigation_report(run_id: str) -> Optional[dict]:
    """GET /workspace/result/{run_id} — fetch finished report from AI service."""
    data = get_client().get(f"{R.WORKSPACE_RESULT}/{run_id}", timeout=10)
    if "_error" in data:
        return None
    return data


def list_mail_out_files(limit: int = 50) -> list[Path]:
    """List JSON files in mail_out/ sorted newest-first."""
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
    data = get_client().get(R.OBSERVABILITY_TRACES, params={"limit": limit}, timeout=5)
    if "_error" in data:
        return []
    return data if isinstance(data, list) else data.get("traces", [])
