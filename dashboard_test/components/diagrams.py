"""
components/diagrams.py — HTML diagram generators (pipeline chain, tree view).
"""
from __future__ import annotations

from dashboard_test.components.styles import COLORS


# ── Pipeline chain (horizontal) ───────────────────────────────────────────────

_CHAIN_COLORS = {
    "intake":     ("#3b82f6", "#1d4ed8"),   # blue
    "expert":     ("#8b5cf6", "#6d28d9"),   # purple
    "guardrail":  ("#10b981", "#047857"),   # green
    "reviewer":   ("#f59e0b", "#b45309"),   # amber
    "analyst":    ("#ec4899", "#be185d"),   # pink
    "collector":  ("#06b6d4", "#0e7490"),   # cyan
    "classifier": ("#84cc16", "#4d7c0f"),   # lime
}

_ACTIVE_BORDER  = COLORS["green"]
_DEFAULT_BG     = "#1e293b"
_DEFAULT_BORDER = "#334155"


def _node_color(label: str) -> tuple[str, str]:
    key = label.lower()
    for k, (bg, border) in _CHAIN_COLORS.items():
        if k in key:
            return bg, border
    return _DEFAULT_BG, _DEFAULT_BORDER


def chain_html(steps: list[str], active: str = "") -> str:
    """
    Render a horizontal pipeline chain as an HTML string.

    Args:
        steps:  ordered list of step labels
        active: label of the currently executing step (gets a green border pulse)
    """
    parts: list[str] = []
    for i, step in enumerate(steps):
        bg, border = _node_color(step)
        is_active  = active and active.lower() in step.lower()
        if is_active:
            border = _ACTIVE_BORDER
            extra  = f"box-shadow:0 0 0 2px {_ACTIVE_BORDER};"
        else:
            extra  = ""
        parts.append(
            f'<span class="chain-node" '
            f'style="background:{bg};border:1px solid {border};{extra}">'
            f"{step}</span>"
        )
        if i < len(steps) - 1:
            parts.append('<span class="chain-arrow">→</span>')

    return '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:4px;">' + "".join(parts) + "</div>"


# ── Evidence tree (nested list) ───────────────────────────────────────────────

def tree_html(data: list | dict, depth: int = 0) -> str:
    """
    Render nested lists/dicts as a compact HTML tree with color-coded bullets.
    Used for evidence_list and affected_modules display.
    """
    indent   = depth * 16
    color    = [COLORS["blue"], COLORS["purple"], COLORS["green"], COLORS["orange"]][depth % 4]
    bullet   = ["●", "◆", "▸", "–"][depth % 4]

    if isinstance(data, list):
        rows = []
        for item in data:
            if isinstance(item, (dict, list)):
                rows.append(tree_html(item, depth + 1))
            else:
                rows.append(
                    f'<div style="padding:2px 0;padding-left:{indent}px;">'
                    f'<span style="color:{color};margin-right:6px;">{bullet}</span>'
                    f'<span style="color:{COLORS["text_bright"]};font-size:0.85rem;">{item}</span>'
                    f"</div>"
                )
        return "".join(rows)

    if isinstance(data, dict):
        rows = []
        for k, v in data.items():
            rows.append(
                f'<div style="padding:2px 0;padding-left:{indent}px;">'
                f'<span style="color:{color};margin-right:6px;">{bullet}</span>'
                f'<span style="color:{COLORS["text_muted"]};font-size:0.8rem;">{k}: </span>'
            )
            if isinstance(v, (dict, list)):
                rows.append("</div>" + tree_html(v, depth + 1))
            else:
                rows.append(
                    f'<span style="color:{COLORS["text_bright"]};font-size:0.85rem;">{v}</span>'
                    f"</div>"
                )
        return "".join(rows)

    return (
        f'<div style="padding:2px 0;padding-left:{indent}px;">'
        f'<span style="color:{color};margin-right:6px;">{bullet}</span>'
        f'<span style="color:{COLORS["text_bright"]};font-size:0.85rem;">{data}</span>'
        f"</div>"
    )
