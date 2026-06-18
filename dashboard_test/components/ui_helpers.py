"""
components/ui_helpers.py — Small, self-contained UI helpers used across pages.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Optional

from dashboard_test.components.styles import COLORS


# ── Status badge ──────────────────────────────────────────────────────────────

_STATUS_CFG: dict[str, tuple[str, str, str]] = {
    "COMPLETED":             (COLORS["green"],  "✅", "Điều tra hoàn thành"),
    "NEED_MORE_INFORMATION": (COLORS["orange"], "⚠️", "Cần thêm thông tin"),
    "ESCALATED":             (COLORS["red"],    "🚨", "Đã leo thang"),
    "PROCESSED":             (COLORS["blue"],   "ℹ️", "Đã xử lý"),
    "IN_PROGRESS":           (COLORS["yellow"], "⏳", "Đang xử lý"),
    "PENDING":               (COLORS["purple"], "🕐", "Chờ xử lý"),
}


def status_badge_html(status: str) -> str:
    """Return an HTML span styled as a coloured badge for the given status."""
    color, icon, label = _STATUS_CFG.get(
        status.upper() if status else "",
        (COLORS["text_muted"], "❓", status or "Unknown"),
    )
    return (
        f'<span class="status-badge" '
        f'style="background:{color}22;color:{color};border:1px solid {color}55;">'
        f'{icon} {label}</span>'
    )


def service_status_html(name: str, ok: bool, msg: str, url: str = "") -> str:
    """One-line service health row as HTML."""
    icon  = "🟢" if ok else "🔴"
    color = COLORS["green"] if ok else COLORS["red"]
    url_part = f' <small style="color:{COLORS["text_muted"]}">({url})</small>' if url else ""
    return (
        f'<div style="padding:6px 0;border-bottom:1px solid {COLORS["border"]};">'
        f'{icon} <strong style="color:{color}">{name}</strong>{url_part} '
        f'<span style="color:{COLORS["text_muted"]};font-size:0.8rem;">{msg}</span>'
        f"</div>"
    )


# ── Date / time formatting ────────────────────────────────────────────────────

def fmt_dt(value: Optional[str | float | int], default: str = "—") -> str:
    """
    Format an ISO-8601 string or Unix timestamp into a human-readable string.
    Returns `default` if value is None or unparseable.
    """
    if not value:
        return default
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(float(value)).strftime("%Y-%m-%d %H:%M:%S")
        # Try ISO with timezone first, then without
        for fmt in ("%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z",
                    "%Y-%m-%dT%H:%M:%S.%f",    "%Y-%m-%dT%H:%M:%S"):
            try:
                return datetime.strptime(value[:26], fmt[:len(fmt)]).strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
        return str(value)
    except Exception:
        return str(value)


# ── Confidence bar ────────────────────────────────────────────────────────────

def confidence_bar_html(pct: int, width: str = "100%") -> str:
    """
    HTML progress bar for 0-100 confidence %.
    Color: green ≥70, orange ≥40, red <40.
    """
    if pct >= 70:
        color = COLORS["green"]
    elif pct >= 40:
        color = COLORS["orange"]
    else:
        color = COLORS["red"]
    return (
        f'<div class="conf-bar-wrap" style="width:{width};">'
        f'<div class="conf-bar-fill" style="width:{pct}%;background:{color};"></div>'
        f"</div>"
    )


def parse_confidence(raw) -> int:
    """Normalise raw confidence value (float 0-1, or str '75%', or int) → int 0-100."""
    if raw is None:
        return 0
    try:
        if isinstance(raw, str) and "%" in raw:
            return min(100, max(0, int(float(raw.rstrip("%")))))
        f = float(raw)
        return min(100, max(0, int(f * 100 if f <= 1.0 else f)))
    except (ValueError, TypeError):
        return 0


# ── JUnit XML parser ──────────────────────────────────────────────────────────

def parse_junit(xml_text: str) -> dict:
    """
    Parse a JUnit XML string and return summary dict:
    {tests, failures, errors, skipped, passed, cases: [...]}
    """
    try:
        root = ET.fromstring(xml_text)
        suites = root.iter("testsuite")
        total = failures = errors = skipped = 0
        cases: list[dict] = []
        for suite in suites:
            total    += int(suite.get("tests",    0))
            failures += int(suite.get("failures", 0))
            errors   += int(suite.get("errors",   0))
            skipped  += int(suite.get("skipped",  0))
            for tc in suite.iter("testcase"):
                status = "passed"
                detail = ""
                if tc.find("failure") is not None:
                    status = "failed"
                    detail = (tc.find("failure").get("message") or "")[:200]
                elif tc.find("error") is not None:
                    status = "error"
                    detail = (tc.find("error").get("message") or "")[:200]
                elif tc.find("skipped") is not None:
                    status = "skipped"
                cases.append({
                    "name":      tc.get("name", ""),
                    "classname": tc.get("classname", ""),
                    "time":      float(tc.get("time", 0)),
                    "status":    status,
                    "detail":    detail,
                })
        return {
            "tests":    total,
            "failures": failures,
            "errors":   errors,
            "skipped":  skipped,
            "passed":   total - failures - errors - skipped,
            "cases":    cases,
        }
    except Exception:
        return {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "passed": 0, "cases": []}
