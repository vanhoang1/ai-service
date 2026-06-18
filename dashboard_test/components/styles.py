"""
components/styles.py — Shared CSS injected once in main.py via st.markdown().

IMPORTANT: Never hard-code background or text colors on top-level containers
(stAppViewContainer, stApp, .main, body). Those are owned by .streamlit/config.toml.
Only add structural tweaks and component-level decoration here.
"""

BASE_CSS = """
<style>
/* ── Layout tweaks (structural only — no bg/color overrides) ─── */
.block-container { padding-top: 1rem; padding-bottom: 1rem; }

/* ── Tab bar ────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] { gap: 10px; }
.stTabs [data-baseweb="tab"]      { font-size: 14px; font-weight: 600; padding: 8px 18px; }

/* ── Metric cards — uses theme secondary bg ─────────────────── */
[data-testid="metric-container"] {
    background    : var(--secondary-background-color, #1e293b);
    border        : 1px solid rgba(148, 163, 184, 0.18);
    border-radius : 8px;
    padding       : 12px 16px;
}

/* ── Code blocks ─────────────────────────────────────────────── */
.stCodeBlock { font-size: 0.8rem; }

/* ── Status badge ────────────────────────────────────────────── */
.status-badge {
    display       : inline-block;
    padding       : 4px 12px;
    border-radius : 20px;
    font-size     : 0.8rem;
    font-weight   : 600;
    letter-spacing: 0.03em;
}

/* ── Chain diagram nodes ─────────────────────────────────────── */
.chain-node {
    display      : inline-block;
    padding      : 6px 14px;
    border-radius: 6px;
    font-size    : 0.82rem;
    font-weight  : 600;
    white-space  : nowrap;
}
.chain-arrow {
    display       : inline-block;
    color         : rgba(148, 163, 184, 0.6);
    font-size     : 1.1rem;
    vertical-align: middle;
    margin        : 0 4px;
}

/* ── Confidence bar ──────────────────────────────────────────── */
.conf-bar-wrap {
    background   : rgba(148, 163, 184, 0.15);
    border-radius: 4px;
    height       : 8px;
    width        : 100%;
    overflow     : hidden;
}
.conf-bar-fill {
    height       : 100%;
    border-radius: 4px;
    transition   : width 0.3s ease;
}

/* ── Log box (monospace output area) ────────────────────────── */
.log-box {
    background   : rgba(0, 0, 0, 0.35);
    border       : 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 8px;
    padding      : 12px;
    font-family  : monospace;
    font-size    : 12px;
    max-height   : 320px;
    overflow-y   : auto;
    white-space  : pre-wrap;
    color        : var(--text-color, #f1f5f9);
}
</style>
"""

# Colours reused in Python-rendered inline HTML blocks.
# These are decoration colours for badges/charts — NOT text/bg for layout containers.
COLORS = {
    "bg_card":     "rgba(30, 41, 59, 0.7)",   # semi-transparent card
    "border":      "rgba(148, 163, 184, 0.18)",
    "text_muted":  "rgba(148, 163, 184, 0.85)",
    "text_bright": "#f1f5f9",
    "green":       "#22c55e",
    "orange":      "#f97316",
    "red":         "#ef4444",
    "blue":        "#60a5fa",
    "yellow":      "#eab308",
    "purple":      "#a855f7",
}
