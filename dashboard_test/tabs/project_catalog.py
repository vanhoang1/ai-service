"""
dashboard_test/tabs/project_catalog.py — Project Knowledge Catalog tab.

Shows the full PKC: entities by type, graphs, statistics, search.
Reads directly from knowledge_catalog/ JSON files OR via API.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from dashboard_test.config import AI_API_URL

_ROOT         = Path(__file__).parent.parent.parent
_CATALOG_DIR  = _ROOT / "knowledge_catalog"

# ── API helpers ────────────────────────────────────────────────────────────────
import requests

def _api_get(path: str, params: dict | None = None) -> dict | list | None:
    try:
        r = requests.get(f"{AI_API_URL}/api/v1/catalog{path}",
                         params=params, timeout=8)
        return r.json() if r.ok else None
    except Exception:
        return None


def _load_json(filename: str) -> Any:
    path = _CATALOG_DIR / filename
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


# ── Colour palette for entity types ───────────────────────────────────────────
_TYPE_COLOR: dict[str, str] = {
    "system":          "#60a5fa",
    "application":     "#60a5fa",
    "module":          "#a78bfa",
    "package":         "#a78bfa",
    "service":         "#34d399",
    "controller":      "#4ade80",
    "repository":      "#86efac",
    "worker":          "#fbbf24",
    "job":             "#fbbf24",
    "cron":            "#fbbf24",
    "route":           "#f97316",
    "api_endpoint":    "#f97316",
    "database_table":  "#22d3ee",
    "entity_model":    "#818cf8",
    "integration":     "#e879f9",
    "dependency":      "#e879f9",
    "business_feature":"#fb923c",
    "business_domain": "#fb923c",
    "env_var":         "#94a3b8",
    "config":          "#94a3b8",
    "workflow":        "#f43f5e",
    "enum_class":      "#d1d5db",
}


def _badge(label: str, color: str = "#60a5fa") -> str:
    return (
        f'<span style="background:{color}20;border:1px solid {color}40;'
        f'color:{color};padding:2px 8px;border-radius:12px;'
        f'font-size:10px;font-family:monospace;font-weight:600">'
        f'{label}</span>'
    )


def _entity_row(e: dict) -> str:
    etype  = e.get("type", "")
    color  = _TYPE_COLOR.get(etype, "#94a3b8")
    name   = e.get("name", "—")
    desc   = (e.get("description") or "")[:100]
    src    = (e.get("source_file") or "").split("/")[-1].split("\\")[-1]
    conf   = e.get("confidence", 0)
    badge  = _badge(etype, color)
    return (
        f'<div style="display:flex;align-items:flex-start;gap:10px;'
        f'padding:6px 0;border-bottom:1px solid #1e293b">'
        f'  <div style="min-width:140px">{badge}</div>'
        f'  <div style="flex:1">'
        f'    <div style="color:#e2e8f0;font-size:13px;font-weight:600">{name}</div>'
        f'    <div style="color:#64748b;font-size:11px">{desc}</div>'
        f'  </div>'
        f'  <div style="text-align:right;min-width:100px">'
        f'    <div style="color:#64748b;font-size:11px;font-family:monospace">{src}</div>'
        f'    <div style="color:#475569;font-size:10px">{conf:.0%}</div>'
        f'  </div>'
        f'</div>'
    )


def render() -> None:
    st.markdown("## 📂 Project Knowledge Catalog")

    # ── Load data ─────────────────────────────────────────────────────────────
    catalog_data = _api_get("") or {}
    manifest     = catalog_data.get("manifest") or _load_json("manifest.json") or {}
    stats        = catalog_data.get("statistics") or _load_json("statistics.json") or {}

    catalog_exists = bool(manifest) or _CATALOG_DIR.exists()

    if not catalog_exists:
        st.warning(
            "**Catalog not built yet.**  "
            "Run `POST /api/v1/catalog/rebuild` or trigger a KB rebuild "
            "to generate the Project Knowledge Catalog."
        )
        if st.button("🔨 Build Catalog Now"):
            result = _api_get.__func__(path="")  # not ideal, show instructions
            st.info("Run `POST /api/v1/catalog/rebuild` from the API or trigger KB rebuild.")
        return

    # ── Manifest banner ───────────────────────────────────────────────────────
    proj_name   = manifest.get("project_name", "—")
    build_time  = manifest.get("build_time", "—")
    git_commit  = manifest.get("git_commit", "—")
    file_count  = manifest.get("source_files_scanned", 0)
    build_s     = manifest.get("build_duration_s", 0)

    st.markdown(
        f'<div style="background:#0f172a;border:1px solid #1e3a5f;border-left:4px solid #3b82f6;'
        f'border-radius:10px;padding:14px 20px;margin-bottom:16px">'
        f'  <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px">'
        f'    <div>'
        f'      <span style="color:#60a5fa;font-size:10px;font-family:monospace;'
        f'                   text-transform:uppercase;letter-spacing:.08em">PROJECT KNOWLEDGE CATALOG</span>'
        f'      <div style="color:#f1f5f9;font-size:20px;font-weight:700;margin-top:4px">{proj_name}</div>'
        f'      <div style="color:#64748b;font-size:12px;margin-top:4px">'
        f'        Built: <b style="color:#94a3b8">{build_time}</b>'
        f'        &nbsp;·&nbsp; Git: <code style="color:#818cf8">{git_commit}</code>'
        f'        &nbsp;·&nbsp; {file_count} files in {build_s:.1f}s'
        f'      </div>'
        f'    </div>'
        f'    <div style="text-align:right">'
        f'      <div style="color:#22d3ee;font-size:28px;font-weight:900;font-family:monospace">'
        f'        {stats.get("total_entities", 0)}</div>'
        f'      <div style="color:#475569;font-size:10px;font-family:monospace">TOTAL ENTITIES</div>'
        f'    </div>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Statistics grid ───────────────────────────────────────────────────────
    st.markdown("### 📊 Statistics")
    _STAT_ITEMS = [
        ("Systems",          "systems",          "#60a5fa"),
        ("Modules",          "modules",          "#a78bfa"),
        ("Services",         "services",         "#34d399"),
        ("Controllers",      "controllers",      "#4ade80"),
        ("Routes",           "routes",           "#f97316"),
        ("DB Tables",        "database_tables",  "#22d3ee"),
        ("Entity Models",    "entity_models",    "#818cf8"),
        ("Integrations",     "integrations",     "#e879f9"),
        ("Business Features","business_features","#fb923c"),
        ("Workflows",        "workflows",        "#f43f5e"),
        ("Env Vars",         "env_vars",         "#94a3b8"),
        ("Source Files",     "source_files",     "#475569"),
    ]
    cols = st.columns(4)
    for i, (label, key, color) in enumerate(_STAT_ITEMS):
        val = stats.get(key, 0)
        with cols[i % 4]:
            st.markdown(
                f'<div style="background:{color}10;border:1px solid {color}30;'
                f'border-radius:8px;padding:12px 14px;margin-bottom:8px;text-align:center">'
                f'  <div style="color:{color};font-size:24px;font-weight:800;font-family:monospace">{val}</div>'
                f'  <div style="color:#64748b;font-size:11px;margin-top:2px">{label}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Sub-tabs ──────────────────────────────────────────────────────────────
    tab_list = st.tabs([
        "🔍 Search",
        "⚙️ Services",
        "🔀 Routes",
        "🏗️ Modules",
        "🗄️ Database",
        "🔌 Integrations",
        "💼 Business",
        "🌐 Workflows",
        "🔗 Architecture",
        "📋 Manifest",
    ])

    # ── Search tab ────────────────────────────────────────────────────────────
    with tab_list[0]:
        st.markdown("**Search across all catalog entities**")
        query = st.text_input("Search query", placeholder="e.g. OrderService, payment, /api/v1/orders")
        etype_filter = st.selectbox(
            "Filter by type",
            ["all", "service", "controller", "route", "module", "database_table",
             "integration", "business_feature", "env_var", "entity_model"],
            index=0,
        )
        if query:
            params = {"q": query, "top_k": 50}
            if etype_filter != "all":
                params["type"] = etype_filter
            result = _api_get("/search", params=params)
            if result:
                items = result.get("results", [])
                st.markdown(f"**{result.get('count', 0)} results** for `{query}`")
                for e in items[:30]:
                    st.markdown(_entity_row(e), unsafe_allow_html=True)
            else:
                # Fallback: local file search
                st.info("API not reachable — searching local files…")
                _render_local_search(query, etype_filter)

    # ── Services ──────────────────────────────────────────────────────────────
    with tab_list[1]:
        _render_entity_list("/services", "services.json", "Services / Repositories / Workers")

    # ── Routes ────────────────────────────────────────────────────────────────
    with tab_list[2]:
        _render_entity_list("/routes", "routes.json", "API Routes")

    # ── Modules ───────────────────────────────────────────────────────────────
    with tab_list[3]:
        _render_entity_list("/modules", "modules.json", "Modules / Packages")

    # ── Database ──────────────────────────────────────────────────────────────
    with tab_list[4]:
        _render_entity_list("/database", "database.json", "Database Tables")

    # ── Integrations ──────────────────────────────────────────────────────────
    with tab_list[5]:
        _render_entity_list("/integrations", "integrations.json", "External Integrations")

    # ── Business Features ─────────────────────────────────────────────────────
    with tab_list[6]:
        _render_entity_list("/search?q=&type=business_feature", "business_features.json", "Business Features")

    # ── Workflow Graph ────────────────────────────────────────────────────────
    with tab_list[7]:
        _render_graph("/workflows", "workflow_graph.json", "Workflow Graph (Controller → Service → Repository → DB)")

    # ── Architecture Graph ────────────────────────────────────────────────────
    with tab_list[8]:
        _render_graph("/architecture", "architecture.json", "Architecture Graph (System → Module → Service)", is_arch=True)

    # ── Manifest ─────────────────────────────────────────────────────────────
    with tab_list[9]:
        st.markdown("**Build manifest**")
        if manifest:
            for k, v in manifest.items():
                st.markdown(f"- **{k}:** `{v}`")
        else:
            st.info("Manifest not available — build catalog first.")

        st.markdown("---")
        if st.button("🔨 Rebuild Catalog"):
            with st.spinner("Triggering rebuild…"):
                result = _api_get.__self__.post_rebuild()
            st.success("Rebuild triggered — refresh in a few seconds.")


# ── Shared render helpers ──────────────────────────────────────────────────────

def _render_entity_list(api_path: str, local_file: str, title: str) -> None:
    st.markdown(f"**{title}**")
    data = _api_get(api_path)
    if data is None:
        data = _load_json(local_file)
    if not data:
        st.info("No data available.")
        return
    items = data if isinstance(data, list) else data.get("results", [])
    st.caption(f"{len(items)} entities")
    for e in items[:100]:
        st.markdown(_entity_row(e), unsafe_allow_html=True)


def _render_graph(
    api_path: str,
    local_file: str,
    title: str,
    is_arch: bool = False,
) -> None:
    st.markdown(f"**{title}**")
    data = _api_get(api_path) if not is_arch else _api_get(api_path)
    if data is None:
        data = _load_json(local_file)

    if not data or not isinstance(data, dict):
        st.info("No graph data available.")
        return

    nodes = data.get("nodes", [])
    edges = data.get("edges", [])

    if not nodes:
        st.info("Graph has no nodes — build catalog first.")
        return

    st.caption(f"{len(nodes)} nodes · {len(edges)} edges")

    # Node table
    col_n, col_e = st.columns([3, 2])
    with col_n:
        st.markdown("**Nodes**")
        for n in nodes[:50]:
            etype = n.get("type", "")
            color = _TYPE_COLOR.get(etype, "#94a3b8")
            st.markdown(
                f'<div style="padding:4px 0;border-bottom:1px solid #1e293b">'
                f'{_badge(etype, color)} '
                f'<span style="color:#e2e8f0;font-size:12px">{n.get("name","")}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
    with col_e:
        st.markdown("**Edges**")
        for ed in edges[:50]:
            src = ed.get("source", "")[:8]
            tgt = ed.get("target", "")[:8]
            rel = ed.get("relationship", "→")
            st.markdown(
                f'<div style="padding:3px 0;border-bottom:1px solid #1e293b;'
                f'font-family:monospace;font-size:11px;color:#64748b">'
                f'<span style="color:#60a5fa">{src}</span> '
                f'<span style="color:#475569">─{rel}→</span> '
                f'<span style="color:#a78bfa">{tgt}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )


def _render_local_search(query: str, etype_filter: str) -> None:
    """Fallback: search by loading all entity JSON files directly."""
    q = query.lower()
    results: list[dict] = []
    for fname in _CATALOG_DIR.glob("*.json"):
        if fname.name in {"manifest.json", "statistics.json", "entity_index.json",
                          "dependency_graph.json", "workflow_graph.json", "architecture.json"}:
            continue
        try:
            data = json.loads(fname.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else []
            for e in items:
                if isinstance(e, dict):
                    match_name = q in e.get("name", "").lower()
                    match_desc = q in (e.get("description") or "").lower()
                    match_type = (etype_filter == "all" or e.get("type") == etype_filter)
                    if (match_name or match_desc) and match_type:
                        results.append(e)
        except Exception:
            pass
    results.sort(key=lambda e: e.get("confidence", 0), reverse=True)
    st.caption(f"{len(results)} local results")
    for e in results[:30]:
        st.markdown(_entity_row(e), unsafe_allow_html=True)
