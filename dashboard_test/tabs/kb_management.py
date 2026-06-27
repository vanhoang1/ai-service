"""
tabs/kb_management.py — Tab 6: Knowledge Base Management.

Sub-tabs:
  1. Overview     — stats + Rebuild KB button
  2. Documents    — list, delete / reindex per row + bulk delete
  3. Upload       — file upload with priority + progress
  4. Search       — semantic search with priority-weighted results
  5. KB Health    — storage paths, sizes, embedding model, build info
  6. Storage & Config — change path, migrate, delete all, .env config
  7. Audit Log    — history of all operations
"""
from __future__ import annotations

import time
from datetime import datetime

import streamlit as st

from dashboard_test.services.kb_client import (
    delete_document,
    delete_documents,
    get_audit_log,
    get_debug,
    get_document,
    get_health,
    get_kb_config,
    get_rebuild_status,
    get_status,
    get_upload_status,
    list_documents,
    migrate_storage,
    rebuild_kb,
    reindex_document,
    reset_kb,
    save_kb_config,
    search_kb,
    upload_document,
    validate_storage_path,
)

_PRIORITY_OPTS  = ["CRITICAL", "HIGH", "NORMAL", "LOW"]
_PRIORITY_COLOR = {
    "CRITICAL": "#ef4444",
    "HIGH":     "#f97316",
    "NORMAL":   "#60a5fa",
    "LOW":      "#94a3b8",
}
_STATUS_COLOR = {
    "READY":      "#22c55e",
    "PROCESSING": "#f59e0b",
    "QUEUED":     "#a855f7",
    "FAILED":     "#ef4444",
}
_SUPPORTED_EXT = ["md", "txt", "docx", "pdf", "xlsx", "csv", "json"]


def _badge(text: str, color: str) -> str:
    return (
        f'<span style="background:{color}22;color:{color};border:1px solid {color}44;'
        f'padding:2px 8px;border-radius:12px;font-size:0.75rem;font-weight:700;'
        f'font-family:monospace">{text}</span>'
    )


def _fmt_ts(ts) -> str:
    if not ts:
        return "—"
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts)


def _fmt_size(b) -> str:
    if b is None or b == 0:
        return "0 B"
    b = float(b)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if b < 1024:
            return f"{b:.1f} {unit}"
        b /= 1024
    return f"{b:.1f} PB"


# ── Overview tab ──────────────────────────────────────────────────────────────

def _render_overview() -> None:
    st.markdown("#### 📊 Knowledge Base Overview")
    col_refresh, col_rebuild, _ = st.columns([1, 2, 4])

    if col_refresh.button("🔄 Refresh", key="kb_overview_refresh"):
        st.session_state.pop("kb_status_cache", None)
        st.session_state.pop("kb_health_cache", None)
        st.session_state.pop("kb_rebuild_polling", None)

    status = st.session_state.get("kb_status_cache") or get_status()
    if not status.get("_error"):
        st.session_state["kb_status_cache"] = status

    if status.get("_error"):
        st.error(f"Cannot reach AI Service: {status['_error']}")
    else:
        indexing = status.get("indexing_active", False)
        s_color  = "#f59e0b" if indexing else "#22c55e"
        st.markdown(
            f'<div style="background:{s_color}14;border:1px solid {s_color}44;'
            f'border-left:4px solid {s_color};border-radius:8px;padding:8px 18px;margin-bottom:12px">'
            f'<span style="color:{s_color};font-size:11px;font-family:monospace;font-weight:700">'
            f'{"⏳ INDEXING IN PROGRESS" if indexing else "✅ READY"}</span></div>',
            unsafe_allow_html=True,
        )

        # ── Row 1: Logical Data ────────────────────────────────────────────────
        logical = status.get("logical") or {}
        st.markdown(
            '<div style="color:#64748b;font-size:10px;font-family:monospace;'
            'text-transform:uppercase;letter-spacing:.08em;margin-bottom:4px">'
            'Logical Data</div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📄 Documents",   logical.get("documents", status.get("documents", 0)))
        c2.metric("🧩 Chunks",      f'{logical.get("chunks", status.get("chunks", 0)):,}')
        c3.metric("🔢 Vectors",     f'{logical.get("vectors", status.get("vectors", 0)):,}')
        c4.metric("🗂 Collections", logical.get("collections", status.get("collections", 4)))

        # ── Row 2: Physical Storage ───────────────────────────────────────────
        physical = status.get("physical") or {}
        st.markdown(
            '<div style="color:#64748b;font-size:10px;font-family:monospace;'
            'text-transform:uppercase;letter-spacing:.08em;margin:10px 0 4px">'
            'Physical Storage</div>',
            unsafe_allow_html=True,
        )
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("🗄 SQLite",     f'{physical.get("sqlite_mb", 0):.2f} MB')
        p2.metric("📦 Index",      f'{physical.get("index_mb", 0):.2f} MB')
        p3.metric("📂 Documents",  f'{physical.get("documents_mb", 0):.2f} MB')
        p4.metric("💾 Total",      f'{physical.get("total_mb", 0):.2f} MB')

        # ── Mini-Consistency Status ────────────────────────────────────────────
        health = st.session_state.get("kb_health_cache") or get_health()
        if not health.get("_error"):
            st.session_state["kb_health_cache"] = health
        checks = (health.get("checks") or []) if not health.get("_error") else []
        if checks:
            st.markdown("---")
            consistency = health.get("consistency", "ok")
            con_color   = {"ok": "#22c55e", "warning": "#f59e0b", "error": "#ef4444"}.get(
                consistency, "#94a3b8"
            )
            con_icon    = {"ok": "✅", "warning": "⚠️", "error": "❌"}.get(consistency, "?")
            st.markdown(
                f'<div style="margin-bottom:8px">'
                f'<span style="color:{con_color};font-weight:700;font-size:13px">'
                f'{con_icon} Consistency: {consistency.upper()}</span></div>',
                unsafe_allow_html=True,
            )
            _s_icon = {"PASS": "✓", "WARNING": "⚠", "FAIL": "✗"}
            _s_col  = {"PASS": "#22c55e", "WARNING": "#f59e0b", "FAIL": "#ef4444"}
            cols = st.columns(5)
            for i, check in enumerate(checks):
                icon  = _s_icon.get(check["status"], "?")
                color = _s_col.get(check["status"], "#94a3b8")
                cols[i % 5].markdown(
                    f'<div style="background:#0f172a;border:1px solid {color}44;'
                    f'border-radius:6px;padding:5px 8px;margin-bottom:4px;'
                    f'border-left:3px solid {color}">'
                    f'<span style="color:{color};font-weight:700">{icon}</span> '
                    f'<span style="color:#e2e8f0;font-size:11px">{check["name"]}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("---")

        # ── Collection Cards (Phase 5) ─────────────────────────────────────────
        st.markdown(
            '<div style="color:#64748b;font-size:10px;font-family:monospace;'
            'text-transform:uppercase;letter-spacing:.08em;margin-bottom:8px">'
            'Collections</div>',
            unsafe_allow_html=True,
        )
        collections_detail = status.get("collections_detail") or []
        if collections_detail:
            cc = st.columns(len(collections_detail))
            for i, col_info in enumerate(collections_detail):
                color        = col_info.get("display_color", "#60a5fa")
                display_name = col_info.get("display_name", col_info.get("name", "?"))
                description  = col_info.get("description", "")
                vectors      = col_info.get("vectors", 0)
                is_inv       = col_info.get("is_investigation_target", False)
                inv_label    = "Investigation" if is_inv else "Isolated"
                inv_color    = "#22c55e" if is_inv else "#a855f7"
                cc[i].markdown(
                    f'<div style="background:{color}0d;border:1px solid {color}44;'
                    f'border-left:4px solid {color};border-radius:8px;padding:10px 14px;height:100%">'
                    f'<div style="color:{color};font-size:11px;font-family:monospace;'
                    f'font-weight:700;margin-bottom:4px">{display_name}</div>'
                    f'<div style="color:#94a3b8;font-size:10px;margin-bottom:6px">{description}</div>'
                    f'<div style="color:#e2e8f0;font-size:18px;font-weight:700">{vectors:,}</div>'
                    f'<div style="color:#64748b;font-size:9px;margin-bottom:6px">vectors</div>'
                    f'<div style="background:{inv_color}22;color:{inv_color};'
                    f'border:1px solid {inv_color}44;border-radius:10px;'
                    f'padding:1px 7px;font-size:9px;font-weight:700;display:inline-block">'
                    f'{inv_label}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            # Fallback: plain list when collections_detail not available
            by_col = (status.get("collections") or {})
            for col_name, count in by_col.items():
                if col_name not in ("total",):
                    st.markdown(f"- `{col_name}`: **{count:,}** vectors")

        st.markdown('<div style="margin-top:12px"></div>', unsafe_allow_html=True)

        col_l, col_r = st.columns(2)
        with col_r:
            ds = status.get("doc_status") or {}
            st.markdown("**Document status**")
            st.markdown(f"- 🟢 Ready: **{ds.get('ready', 0)}**")
            st.markdown(f"- ⏳ Processing: **{ds.get('processing', 0)}**")
            st.markdown(f"- 🔴 Failed: **{ds.get('failed', 0)}**")
            st.markdown(f"- 🕐 Updated: **{_fmt_ts(status.get('last_updated'))}**")

    st.markdown("---")
    st.markdown("#### 🔨 Rebuild Entire Knowledge Base")
    st.caption(
        "Wipes old index, scans source code, generates structured docs, "
        "re-embeds everything. This may take several minutes."
    )

    # Rebuild button
    if col_rebuild.button("🔨 Rebuild KB", key="kb_rebuild_btn", type="primary"):
        res = rebuild_kb()
        if res.get("_error"):
            st.error(f"Rebuild failed: {res['_error']}")
        elif res.get("started"):
            st.success("✅ Rebuild started — monitoring progress below.")
            st.session_state["kb_rebuild_polling"] = True
        else:
            st.warning(str(res))

    # Rebuild progress polling
    if st.session_state.get("kb_rebuild_polling"):
        rb_status = get_rebuild_status()
        if rb_status.get("_error"):
            st.warning(f"Cannot poll rebuild status: {rb_status['_error']}")
        else:
            phase    = rb_status.get("phase", "unknown")
            progress = rb_status.get("progress", 0)
            running  = rb_status.get("running", False)
            errors   = rb_status.get("errors") or []

            if running:
                st.progress(progress / 100, text=f"Phase: {phase} — {progress}%")
                if errors:
                    with st.expander(f"⚠️ {len(errors)} errors"):
                        for e in errors[-5:]:
                            st.code(e, language=None)
                if st.button("✖ Stop monitoring", key="kb_stop_rebuild_poll"):
                    st.session_state.pop("kb_rebuild_polling", None)
                    st.rerun()
                time.sleep(2)
                st.rerun()
            else:
                st.success(f"✅ Rebuild complete — phase: {phase}")
                st.session_state.pop("kb_rebuild_polling", None)


# ── Documents tab ─────────────────────────────────────────────────────────────

def _render_documents() -> None:
    st.markdown("#### 📂 Document List")

    top_cols = st.columns([2, 1, 1])
    if top_cols[0].button("🔄 Refresh list", key="kb_doc_refresh"):
        st.session_state.pop("kb_doc_cache", None)

    docs = st.session_state.get("kb_doc_cache") or list_documents()
    if not isinstance(docs, list) or (docs and isinstance(docs[0], dict) and docs[0].get("_error")):
        st.error("Could not load documents from AI Service.")
        return
    st.session_state["kb_doc_cache"] = docs

    if not docs:
        st.info("No documents in the Knowledge Base yet. Go to the **Upload** tab to add some.")
        return

    st.markdown(f"**{len(docs)} documents** tracked")

    for doc in docs:
        doc_id   = doc.get("document_id", "?")
        filename = doc.get("filename", "—")
        priority = doc.get("priority", "NORMAL")
        status   = doc.get("status",   "READY")
        chunks   = doc.get("chunk_count", 0)
        size     = doc.get("file_size_bytes", 0)
        updated  = doc.get("last_indexed_at") or doc.get("uploaded_at")

        p_color = _PRIORITY_COLOR.get(priority, "#94a3b8")
        s_color = _STATUS_COLOR.get(status, "#94a3b8")

        with st.expander(
            f"{filename}  [{priority}]  {status}  — {chunks} chunks  · {_fmt_ts(updated)}",
            expanded=False,
        ):
            row1, row2, row3, row4 = st.columns([3, 1, 1, 1])
            row1.markdown(
                f"**{filename}**  \n"
                f"{_badge(priority, p_color)} {_badge(status, s_color)}  \n"
                f"`{doc_id[:12]}…` · {_fmt_size(size)} · {chunks} chunks",
                unsafe_allow_html=True,
            )
            row2.markdown(f"**Uploaded**  \n{_fmt_ts(doc.get('uploaded_at'))}")
            row3.markdown(f"**Re-indexed**  \n{_fmt_ts(doc.get('last_indexed_at'))}")

            with row4:
                if st.button("🔄 Re-index", key=f"reindex_{doc_id}", use_container_width=True):
                    res = reindex_document(doc_id)
                    if res.get("_error"):
                        st.error(f"Re-index failed: {res['_error']}")
                    else:
                        st.success(f"Re-index queued — task `{res.get('task_id','?')[:8]}`")
                        st.session_state.pop("kb_doc_cache", None)

                if st.button("🗑️ Delete", key=f"del_{doc_id}", use_container_width=True):
                    st.session_state[f"confirm_del_{doc_id}"] = True

            if st.session_state.get(f"confirm_del_{doc_id}"):
                st.warning(f"Delete **{filename}**? This removes all {chunks} chunks.")
                yes, no = st.columns(2)
                if yes.button("✅ Confirm Delete", key=f"yes_del_{doc_id}"):
                    res = delete_document(doc_id)
                    if res.get("_error"):
                        st.error(f"Delete failed: {res['_error']}")
                    else:
                        st.success(f"Deleted {filename} ({res.get('chunks_deleted',0)} chunks removed)")
                        st.session_state.pop(f"confirm_del_{doc_id}", None)
                        st.session_state.pop("kb_doc_cache", None)
                        st.rerun()
                if no.button("❌ Cancel", key=f"no_del_{doc_id}"):
                    st.session_state.pop(f"confirm_del_{doc_id}", None)
                    st.rerun()

            if doc.get("error_msg"):
                st.error(f"Error: {doc['error_msg']}")

            if st.toggle("View chunks", key=f"chunks_{doc_id}"):
                detail = get_document(doc_id, max_chunks=30)
                if detail and not detail.get("_error"):
                    chunk_list = detail.get("chunks", [])
                    st.markdown(f"**{len(chunk_list)} chunks** (showing first 30)")
                    for ch in chunk_list:
                        idx  = ch.get("chunk_index", "?")
                        text = ch.get("text", "")
                        with st.expander(f"Chunk {idx} — {len(text)} chars"):
                            st.code(ch.get("text_full", text), language=None)
                            with st.expander("Metadata"):
                                st.json(ch.get("metadata", {}))
                else:
                    st.warning("Could not load chunks.")

    # ── Bulk delete ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 🗑️ Bulk Delete")
    bulk_filenames = [d.get("filename", d.get("document_id","?")) for d in docs]
    selected = st.multiselect("Select documents to delete:", options=bulk_filenames, key="kb_bulk_select")
    if selected and st.button("🗑️ Delete Selected", type="primary", key="kb_bulk_del"):
        ids_to_del = [
            d["document_id"] for d in docs
            if d.get("filename") in selected or d.get("document_id") in selected
        ]
        res    = delete_documents(ids_to_del)
        deleted = sum(1 for r in res.get("results", []) if r.get("deleted"))
        st.success(f"Deleted {deleted} document(s)")
        st.session_state.pop("kb_doc_cache", None)
        st.rerun()


# ── Upload tab ────────────────────────────────────────────────────────────────

def _render_upload() -> None:
    st.markdown("#### ⬆️ Upload New Document")

    with st.form("kb_upload_form"):
        uploaded_file = st.file_uploader(
            "Choose file",
            type=_SUPPORTED_EXT,
            help="Supported: " + ", ".join(f".{e}" for e in _SUPPORTED_EXT),
        )
        priority = st.selectbox(
            "Priority",
            _PRIORITY_OPTS,
            index=2,
            help=(
                "CRITICAL (2.0×) — appears first in RAG retrieval  \n"
                "HIGH (1.5×) — high priority  \n"
                "NORMAL (1.0×) — default  \n"
                "LOW (0.5×) — supplementary material"
            ),
        )
        submit = st.form_submit_button("🚀 Upload & Index", type="primary", use_container_width=True)

    if submit:
        if not uploaded_file:
            st.error("Please select a file first.")
        else:
            with st.spinner(f"Uploading {uploaded_file.name}…"):
                res = upload_document(
                    file_bytes=uploaded_file.getvalue(),
                    filename=uploaded_file.name,
                    priority=priority,
                )
            if res.get("_error"):
                st.error(f"Upload failed: {res['_error']}")
            else:
                st.success(
                    f"✅ **{uploaded_file.name}** uploaded  \n"
                    f"Document ID: `{res.get('document_id','?')}`  \n"
                    f"Task ID: `{res.get('task_id','?')}`  \n"
                    f"Priority: **{res.get('priority','?')}**"
                )
                st.session_state["kb_active_task"] = res.get("task_id")
                st.session_state.pop("kb_doc_cache", None)
                st.session_state.pop("kb_status_cache", None)

    task_id = st.session_state.get("kb_active_task")
    if task_id:
        st.markdown("---")
        st.markdown("#### ⏳ Upload Queue Progress")
        task = get_upload_status(task_id) or {}
        if task.get("_error"):
            st.warning(f"Cannot fetch task status: {task['_error']}")
        else:
            status   = task.get("status", "unknown")
            stage    = task.get("stage",  "Unknown")
            progress = task.get("progress", 0)
            message  = task.get("message", "")

            _steps = ["Queued", "Processing", "Chunking", "Embedding", "Indexing", "Completed"]
            _idx   = next((i for i, s in enumerate(_steps) if s.lower() in stage.lower()), 0)
            html   = ""
            for i, s in enumerate(_steps):
                if i < _idx:
                    c, bg = "#22c55e", "#052e16"
                elif i == _idx:
                    c, bg = "#f59e0b", "#1c1202"
                else:
                    c, bg = "#334155", "#0f172a"
                html += (
                    f'<span style="background:{bg};color:{c};border:1px solid {c}44;'
                    f'padding:4px 10px;border-radius:12px;font-size:0.75rem;'
                    f'font-family:monospace;margin-right:4px">{s}</span>'
                )
            st.markdown(f'<div style="margin-bottom:10px">{html}</div>', unsafe_allow_html=True)

            if status == "completed":
                st.success(f"✅ **Completed** — {message}")
                st.progress(1.0)
                if st.button("✖ Clear", key="kb_clear_task"):
                    st.session_state.pop("kb_active_task", None)
                    st.rerun()
            elif status == "failed":
                st.error(f"❌ **Failed** — {message}")
                if st.button("✖ Clear", key="kb_clear_task_fail"):
                    st.session_state.pop("kb_active_task", None)
                    st.rerun()
            else:
                st.progress(progress / 100, text=f"{stage} — {message}")
                st.caption(f"Task ID: `{task_id[:12]}…`")
                if st.button("🔄 Poll status", key="kb_poll"):
                    st.rerun()
                time.sleep(0.5)
                st.rerun()


# ── Search tab ────────────────────────────────────────────────────────────────

def _render_search() -> None:
    st.markdown("#### 🔍 Search Knowledge Base")
    st.caption(
        "Results are re-ranked by **priority weight** — "
        "CRITICAL (2×) and HIGH (1.5×) documents rank above lower-priority ones with similar relevance."
    )

    with st.form("kb_search_form"):
        query      = st.text_input("Query", placeholder="How does the POS order creation work?")
        col1, col2, col3 = st.columns(3)
        top_k      = col1.slider("Top K", 1, 20, 5)
        collection = col2.selectbox("Collection", ["business", "source_code", "technical", "prompt"])
        search_btn = col3.form_submit_button("🔍 Search", type="primary", use_container_width=True)

    if search_btn:
        if not query.strip():
            st.warning("Enter a query first.")
        else:
            with st.spinner("Searching…"):
                res = search_kb(query=query, top_k=top_k, collection=collection)

            if res.get("_error"):
                st.error(f"Search failed: {res['_error']}")
            else:
                results = res.get("results", [])
                fetched = res.get("total_fetched", 0)
                st.markdown(
                    f"**{len(results)} results** (re-ranked from {fetched} candidates) for: *{query}*"
                )
                st.markdown("---")
                for r in results:
                    priority = r.get("priority", "NORMAL")
                    weight   = r.get("priority_weight", 1.0)
                    score    = r.get("score", 0)
                    wscore   = r.get("weighted_score", score)
                    meta_d   = r.get("metadata", {})
                    filename = meta_d.get("file_name", "—")
                    p_color  = _PRIORITY_COLOR.get(priority, "#94a3b8")

                    st.markdown(
                        f'<div style="background:#1e293b;border:1px solid #334155;'
                        f'border-left:4px solid {p_color};border-radius:8px;'
                        f'padding:12px 16px;margin-bottom:8px">'
                        f'  <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px">'
                        f'    <div>'
                        f'      <span style="color:#f1f5f9;font-size:13px;font-weight:700">'
                        f'        #{r["rank"]} — {filename}</span>  '
                        f'      {_badge(priority, p_color)}'
                        f'    </div>'
                        f'    <div style="text-align:right;font-family:monospace;font-size:11px;color:#64748b">'
                        f'      score={score:.3f} × {weight}× = '
                        f'      <span style="color:{p_color}">{wscore:.3f}</span>'
                        f'    </div>'
                        f'  </div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    with st.expander(f"Chunk #{r['rank']} content"):
                        st.code(r.get("content", "")[:1500], language=None)
                        col_a, col_b = st.columns(2)
                        col_a.markdown(f"**Source:** `{meta_d.get('source','—')}`")
                        col_b.markdown(f"**Chunk index:** {meta_d.get('chunk_index','—')}")


# ── KB Health tab ─────────────────────────────────────────────────────────────

def _render_health() -> None:
    st.markdown("#### 🏥 KB Health")
    col_ref, _ = st.columns([1, 5])
    if col_ref.button("🔄 Refresh", key="kb_health_refresh"):
        st.session_state.pop("kb_health_cache", None)

    health = st.session_state.get("kb_health_cache") or get_health()
    if not health.get("_error"):
        st.session_state["kb_health_cache"] = health

    if health.get("_error"):
        st.error(f"Cannot reach AI Service: {health['_error']}")
        return

    storage = health.get("storage") or {}
    colls   = health.get("collections") or {}

    # ── Overall status banner ──────────────────────────────────────────────────
    overall     = health.get("status", "healthy")
    consistency = health.get("consistency", "ok")
    ov_color    = {"healthy": "#22c55e", "degraded": "#f59e0b", "critical": "#ef4444"}.get(overall, "#94a3b8")
    con_color   = {"ok": "#22c55e", "warning": "#f59e0b", "error": "#ef4444"}.get(consistency, "#94a3b8")
    ov_icon     = {"healthy": "✅", "degraded": "⚠️", "critical": "❌"}.get(overall, "?")
    st.markdown(
        f'<div style="background:{ov_color}14;border:1px solid {ov_color}44;'
        f'border-left:4px solid {ov_color};border-radius:8px;padding:8px 18px;margin-bottom:12px">'
        f'<span style="color:{ov_color};font-size:13px;font-weight:700">'
        f'{ov_icon} Status: {overall.upper()}</span>'
        f'&nbsp;&nbsp;'
        f'<span style="color:{con_color};font-size:11px;font-family:monospace">'
        f'consistency: {consistency.upper()}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Consistency Checks panel ───────────────────────────────────────────────
    checks = health.get("checks") or []
    if checks:
        st.markdown("**Consistency Checks**")
        _s_icon = {"PASS": "✓", "WARNING": "⚠", "FAIL": "✗"}
        _s_col  = {"PASS": "#22c55e", "WARNING": "#f59e0b", "FAIL": "#ef4444"}
        for check in checks:
            icon   = _s_icon.get(check["status"], "?")
            color  = _s_col.get(check["status"], "#94a3b8")
            detail = check.get("detail", "")
            st.markdown(
                f'<div style="background:#0f172a;border:1px solid #1e293b;'
                f'border-radius:6px;padding:8px 14px;margin-bottom:4px;'
                f'display:flex;align-items:flex-start;gap:10px">'
                f'<span style="color:{color};font-weight:700;font-size:16px;min-width:20px">{icon}</span>'
                f'<div>'
                f'<span style="color:#e2e8f0;font-weight:600;font-size:13px">{check["name"]}</span>'
                + (
                    f'<br><span style="color:#94a3b8;font-size:11px;font-family:monospace">'
                    f'{detail}</span>'
                    if detail else ""
                )
                + f'</div></div>',
                unsafe_allow_html=True,
            )
        if health.get("free_pages", 0) > 0:
            st.caption(f"SQLite free pages: {health['free_pages']} — run VACUUM to reclaim space")

    st.markdown("---")

    # ── Storage Breakdown table ────────────────────────────────────────────────
    st.markdown("**Storage Breakdown**")
    st.markdown(
        '<div style="display:grid;grid-template-columns:1fr 120px;'
        'border-bottom:1px solid #1e293b;padding:4px 14px;margin-bottom:4px">'
        '<span style="color:#64748b;font-size:11px;font-weight:700;'
        'text-transform:uppercase">Category</span>'
        '<span style="color:#64748b;font-size:11px;font-weight:700;'
        'text-transform:uppercase;text-align:right">Size (MB)</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    breakdown_rows = [
        ("SQLite (meta DB)",  storage.get("sqlite_mb",    0)),
        ("ChromaDB Index",    storage.get("index_mb",     0)),
        ("Uploaded Docs",     storage.get("documents_mb", 0)),
        ("Metadata / Cache",  storage.get("metadata_mb",  0)),
        ("Generated Docs",    storage.get("generated_mb", 0)),
    ]
    total_mb = storage.get("total_mb", 0)
    for label, mb in breakdown_rows:
        st.markdown(
            f'<div style="display:grid;grid-template-columns:1fr 120px;'
            f'background:#0f172a;border-radius:4px;padding:5px 14px;margin-bottom:2px">'
            f'<span style="color:#e2e8f0;font-size:12px">{label}</span>'
            f'<span style="color:#94a3b8;font-size:12px;font-family:monospace;'
            f'text-align:right">{mb:.2f}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div style="display:grid;grid-template-columns:1fr 120px;'
        f'background:#1e293b;border-radius:4px;padding:5px 14px;margin-bottom:2px">'
        f'<span style="color:#e2e8f0;font-size:12px;font-weight:700">Total</span>'
        f'<span style="color:#60a5fa;font-size:12px;font-family:monospace;'
        f'font-weight:700;text-align:right">{total_mb:.2f}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    free_sz = health.get("free_space_bytes", 0)
    if free_sz:
        delta_txt = " ⚠️ Low" if free_sz < 1024 ** 3 else ""
        st.caption(f"Free disk space: {_fmt_size(free_sz)}{delta_txt}")

    st.markdown("---")

    # ── Storage Paths ──────────────────────────────────────────────────────────
    st.markdown("**Storage Paths**")
    path_data = health.get("paths") or {}
    for label, key in [
        ("ChromaDB (vectors)",   "chroma_path"),
        ("Uploaded documents",   "uploads_path"),
        ("Generated markdown",   "document_root"),
        ("Meta DB (SQLite)",     "meta_db_path"),
    ]:
        path = path_data.get(key, "—")
        st.markdown(
            f'<div style="background:#0f172a;border-left:3px solid #334155;'
            f'border-radius:4px;padding:6px 12px;margin-bottom:4px;'
            f'display:flex;justify-content:space-between;align-items:center">'
            f'  <span style="color:#94a3b8;font-size:11px;min-width:160px">{label}</span>'
            f'  <span style="color:#60a5fa;font-family:monospace;font-size:12px;'
            f'word-break:break-all">{path}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Collections (Phase 5: individual cards) ───────────────────────────────
    st.markdown("**ChromaDB Collections**")
    status_for_health = st.session_state.get("kb_status_cache") or get_status()
    if not status_for_health.get("_error"):
        st.session_state["kb_status_cache"] = status_for_health
    col_detail = status_for_health.get("collections_detail") or []
    if col_detail:
        hcc = st.columns(len(col_detail))
        for i, col_info in enumerate(col_detail):
            color        = col_info.get("display_color", "#60a5fa")
            display_name = col_info.get("display_name", col_info.get("name", "?"))
            vectors      = col_info.get("vectors", 0)
            is_inv       = col_info.get("is_investigation_target", False)
            inv_label    = "Investigation" if is_inv else "Isolated"
            inv_color    = "#22c55e" if is_inv else "#a855f7"
            hcc[i].markdown(
                f'<div style="background:{color}0d;border:1px solid {color}44;'
                f'border-left:4px solid {color};border-radius:8px;padding:10px 14px">'
                f'<div style="color:{color};font-size:11px;font-family:monospace;'
                f'font-weight:700;margin-bottom:4px">{display_name}</div>'
                f'<div style="color:#e2e8f0;font-size:18px;font-weight:700">{vectors:,}</div>'
                f'<div style="color:#64748b;font-size:9px;margin-bottom:6px">vectors</div>'
                f'<div style="background:{inv_color}22;color:{inv_color};'
                f'border:1px solid {inv_color}44;border-radius:10px;'
                f'padding:1px 7px;font-size:9px;font-weight:700;display:inline-block">'
                f'{inv_label}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        for name, count in colls.items():
            if name != "total":
                st.markdown(f"- `{name}`: **{count:,}** vectors")

    st.markdown("---")
    st.markdown("**Embedding Model**")
    em1, em2, em3, em4 = st.columns(4)
    em1.markdown(f"Provider: **{health.get('embedding_provider','—')}**")
    em2.markdown(f"Model: **`{health.get('embedding_model','—')}`**")
    em3.markdown(f"Initialized: **{'✅ Yes' if health.get('is_initialized') else '❌ No'}**")
    em4.markdown(f"Last Build: **{_fmt_ts(health.get('last_build_time'))}**")

    # KB Generator status
    kb_gen = health.get("kb_generator") or {}
    if kb_gen:
        st.markdown("---")
        st.markdown("**KB Generator Status**")
        phase = kb_gen.get("phase", "—")
        prog  = kb_gen.get("progress", 0)
        ro    = kb_gen.get("read_only", True)
        st.markdown(
            f'<div style="background:#0c1a0c;border-left:3px solid #22c55e;'
            f'border-radius:6px;padding:8px 14px">'
            f'  <span style="color:#94a3b8">Phase: </span>'
            f'  <span style="color:#f1f5f9;font-weight:600">{phase}</span>'
            f'  &nbsp;·&nbsp;'
            f'  <span style="color:#94a3b8">Progress: </span>'
            f'  <span style="color:#22c55e">{prog}%</span>'
            f'  &nbsp;·&nbsp;'
            f'  <span style="color:{"#94a3b8" if ro else "#f97316"}">'
            f'    {"🔒 Read-Only" if ro else "✏️ Write mode"}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Debug / Diagnostic section ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("**🔍 Diagnostics — Active DB Paths**")
    st.caption(
        "Confirms dashboard and KB builder are reading/writing the same database. "
        "Use this to diagnose vector count mismatches after Rebuild."
    )
    dbg_col, _ = st.columns([1, 4])
    if dbg_col.button("🔍 Run Diagnostics", key="kb_debug_btn"):
        st.session_state.pop("kb_debug_cache", None)

    dbg = st.session_state.get("kb_debug_cache") or get_debug()
    if not dbg.get("_error"):
        st.session_state["kb_debug_cache"] = dbg

    if dbg.get("_error"):
        st.warning(f"Cannot reach AI Service: {dbg['_error']}")
    elif dbg:
        # Path alignment check
        active_path  = dbg.get("active_kb_path", "?")
        gen_phase    = dbg.get("kb_generator_phase", "?")
        gen_running  = dbg.get("kb_generator_running", False)
        lock_held    = dbg.get("indexing_lock_held", False)
        doc_count    = dbg.get("document_count", 0)
        chunk_count  = dbg.get("chunk_count", 0)
        read_only    = dbg.get("kb_read_only", False)

        st.markdown(
            f'<div style="background:#0f172a;border:1px solid #1e3a5f;border-radius:8px;'
            f'padding:12px 16px;font-family:monospace;font-size:12px">'
            f'<div style="color:#60a5fa;font-weight:700;margin-bottom:8px">🗄️ ACTIVE DATABASE PATHS</div>'
            f'<div style="color:#94a3b8">ChromaDB Path: '
            f'  <span style="color:#f1f5f9">{active_path}</span></div>'
            f'<div style="color:#94a3b8">Meta DB Path: '
            f'  <span style="color:#f1f5f9">{dbg.get("meta_db_path","?")}</span></div>'
            f'<div style="color:#94a3b8">Uploads Dir: '
            f'  <span style="color:#f1f5f9">{dbg.get("uploads_dir","?")}</span></div>'
            f'<div style="margin-top:8px;color:#60a5fa;font-weight:700">📊 VECTOR COUNTS</div>'
            f'<div style="color:#94a3b8">Total Vectors (ChromaDB): '
            f'  <span style="color:#22c55e;font-weight:700">{chunk_count:,}</span></div>'
            f'<div style="color:#94a3b8">User Documents (meta DB): '
            f'  <span style="color:#f1f5f9">{doc_count:,}</span></div>'
            f'<div style="margin-top:8px;color:#60a5fa;font-weight:700">⚙️ BUILDER STATUS</div>'
            f'<div style="color:#94a3b8">Phase: <span style="color:#f1f5f9">{gen_phase}</span>'
            f'  &nbsp;|&nbsp; Running: '
            f'  <span style="color:{"#f59e0b" if gen_running else "#22c55e"}">'
            f'  {"Yes" if gen_running else "No"}</span>'
            f'  &nbsp;|&nbsp; Read-Only: '
            f'  <span style="color:{"#94a3b8" if read_only else "#f97316"}">'
            f'  {"Yes" if read_only else "No"}</span>'
            f'  &nbsp;|&nbsp; Lock held: '
            f'  <span style="color:{"#f59e0b" if lock_held else "#22c55e"}">'
            f'  {"Yes" if lock_held else "No"}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Per-collection breakdown
        active_cols = dbg.get("active_collections") or {}
        if active_cols and not active_cols.get("error"):
            st.markdown("**Collection Breakdown:**")
            for col_name, info in active_cols.items():
                c = info.get("count", 0) if isinstance(info, dict) else 0
                n = info.get("name", col_name) if isinstance(info, dict) else col_name
                color = "#22c55e" if c > 0 else "#ef4444"
                st.markdown(
                    f'<span style="font-family:monospace;font-size:12px;color:#94a3b8">'
                    f'`{n}` → '
                    f'<span style="color:{color};font-weight:700">{c:,} vectors</span></span>',
                    unsafe_allow_html=True,
                )

        note = dbg.get("note", "")
        if note:
            st.caption(note)


# ── Storage & Config tab ──────────────────────────────────────────────────────

def _render_storage_config() -> None:
    st.markdown("#### ⚙️ Storage & Configuration")

    # ── 1. CHANGE STORAGE PATH ─────────────────────────────────────────────────
    st.markdown("##### 📁 Knowledge Base Storage Path")
    st.caption(
        "Change where ChromaDB vectors are stored. "
        "Supports local paths, different drives, and UNC paths like `\\\\NAS01\\AI-KB`."
    )

    health   = st.session_state.get("kb_health_cache") or get_health()
    cur_path = (health.get("paths") or {}).get("chroma_path", "—")
    st.markdown(
        f'<div style="background:#0f172a;border-left:4px solid #60a5fa;'
        f'border-radius:6px;padding:8px 16px;margin-bottom:10px">'
        f'  <div style="color:#94a3b8;font-size:10px;font-family:monospace;'
        f'              text-transform:uppercase;letter-spacing:.08em">Current Path</div>'
        f'  <div style="color:#60a5fa;font-family:monospace;font-size:13px;'
        f'              word-break:break-all;margin-top:2px">{cur_path}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    new_path = st.text_input(
        "New storage path",
        placeholder=r"D:\AI-KB  or  E:\KnowledgeBase  or  \\NAS01\AI-KB",
        key="kb_new_path_input",
    )

    val_col, _ = st.columns([2, 4])
    if val_col.button("🔍 Validate Path", key="kb_validate_path"):
        if not new_path.strip():
            st.warning("Enter a path first.")
        else:
            with st.spinner("Validating…"):
                vres = validate_storage_path(new_path.strip())
            if vres.get("valid"):
                free  = vres.get("free_bytes", 0)
                total = vres.get("total_bytes", 0)
                st.success(
                    f"✅ Path valid: `{vres['path']}`  \n"
                    f"Free: **{_fmt_size(free)}** / Total: **{_fmt_size(total)}**"
                )
                st.session_state["kb_validated_path"] = vres["path"]
            else:
                st.error(f"❌ {vres.get('error','Invalid path')}")
                st.session_state.pop("kb_validated_path", None)

    if st.session_state.get("kb_validated_path"):
        st.markdown("**Migration mode:**")
        mode = st.radio(
            "How to handle existing KB data?",
            options=["copy", "move", "path_only"],
            format_func=lambda m: {
                "copy":      "📋 Copy KB to new path (keep original)",
                "move":      "🚚 Move KB to new path (delete original after copy)",
                "path_only": "🔖 Only change path — next build will write to new location",
            }[m],
            key="kb_migrate_mode",
        )

        if mode in ("copy", "move"):
            st.info(
                f"{'Copying' if mode == 'copy' else 'Moving'} existing ChromaDB from "
                f"`{cur_path}` → `{st.session_state['kb_validated_path']}`. "
                "This may take a while for large databases."
            )

        if st.button("💾 Apply Storage Change", key="kb_apply_storage", type="primary"):
            with st.spinner(f"{mode.capitalize()} KB data…"):
                res = migrate_storage(
                    new_path=st.session_state["kb_validated_path"],
                    mode=mode,
                )
            if res.get("_error"):
                st.error(f"Migration failed: {res['_error']}")
            else:
                st.success(
                    f"✅ Storage {'copied' if mode == 'copy' else ('moved' if mode == 'move' else 'path updated')}  \n"
                    f"`{res.get('old_path','?')}` → `{res.get('new_path','?')}`  \n"
                    f"⚠️ {res.get('note','Restart AI Service to apply permanently')}"
                )
                st.session_state.pop("kb_validated_path", None)
                st.session_state.pop("kb_health_cache", None)

    st.markdown("---")

    # ── 2. ENVIRONMENT CONFIGURATION ──────────────────────────────────────────
    st.markdown("##### 🔧 Environment Configuration")
    st.caption(
        "These settings are written to `.env`. "
        "Restart the AI Service after saving to apply path changes."
    )

    cfg_res = get_kb_config()
    config  = cfg_res.get("config") or {}

    with st.form("kb_config_form"):
        st.markdown("**Storage Paths**")
        new_chroma  = st.text_input("KB_CHROMA_PATH",   value=config.get("KB_CHROMA_PATH", ""),
                                    placeholder="./chroma_db")
        new_uploads = st.text_input("KB_UPLOADS_DIR",   value=config.get("KB_UPLOADS_DIR", ""),
                                    placeholder="./knowledge/uploads")
        new_metadb  = st.text_input("KB_META_DB_PATH",  value=config.get("KB_META_DB_PATH", ""),
                                    placeholder="./kb_meta.db")
        new_docroot = st.text_input("DOCUMENT_ROOT",    value=config.get("DOCUMENT_ROOT", ""),
                                    placeholder="./knowledge")
        new_srcroot = st.text_input("SOURCE_CODE_ROOT", value=config.get("SOURCE_CODE_ROOT", ""),
                                    placeholder="D:/Source/gift-shop")

        st.markdown("**KB Generator Behaviour**")
        c1, c2, c3, c4 = st.columns(4)
        v_bootstrap  = c1.checkbox("KB_AUTO_BOOTSTRAP",   value=config.get("KB_AUTO_BOOTSTRAP",   "true")  == "true")
        v_rebuild    = c2.checkbox("KB_REBUILD_ON_START",  value=config.get("KB_REBUILD_ON_START", "false") == "true")
        v_watch      = c3.checkbox("KB_WATCH_MODE",        value=config.get("KB_WATCH_MODE",       "false") == "true")
        v_readonly   = c4.checkbox("KB_READ_ONLY",         value=config.get("KB_READ_ONLY",        "true")  == "true")

        st.markdown("**Embedding Model**")
        ec1, ec2 = st.columns(2)
        v_emb_prov  = ec1.text_input("LLM_EMBEDDING_PROVIDER",
                                     value=config.get("LLM_EMBEDDING_PROVIDER", "ollama"))
        v_emb_model = ec2.text_input("LLM_EMBEDDING_MODEL",
                                     value=config.get("LLM_EMBEDDING_MODEL", "bge-m3"))

        save_btn = st.form_submit_button("💾 Save Configuration", type="primary", use_container_width=True)

    if save_btn:
        new_config = {
            "KB_CHROMA_PATH":         new_chroma.strip(),
            "KB_UPLOADS_DIR":         new_uploads.strip(),
            "KB_META_DB_PATH":        new_metadb.strip(),
            "DOCUMENT_ROOT":          new_docroot.strip(),
            "SOURCE_CODE_ROOT":       new_srcroot.strip(),
            "KB_AUTO_BOOTSTRAP":      "true" if v_bootstrap else "false",
            "KB_REBUILD_ON_START":    "true" if v_rebuild   else "false",
            "KB_WATCH_MODE":          "true" if v_watch     else "false",
            "KB_READ_ONLY":           "true" if v_readonly  else "false",
            "LLM_EMBEDDING_PROVIDER": v_emb_prov.strip(),
            "LLM_EMBEDDING_MODEL":    v_emb_model.strip(),
        }
        # Skip empty strings — don't overwrite with blank
        new_config = {k: v for k, v in new_config.items() if v}
        res = save_kb_config(new_config)
        if res.get("_error"):
            st.error(f"Save failed: {res['_error']}")
        else:
            saved_keys = list(res.get("saved", {}).keys())
            st.success(
                f"✅ Saved {len(saved_keys)} keys to `.env`: `{'`, `'.join(saved_keys)}`  \n"
                f"⚠️ {res.get('note','Restart AI Service to apply')}"
            )

    st.markdown("---")

    # ── 3. DELETE ENTIRE KNOWLEDGE BASE ───────────────────────────────────────
    st.markdown("##### 🗑️ Delete Entire Knowledge Base")
    with st.expander("⚠️ DANGER ZONE — Delete All KB Data", expanded=False):
        st.error(
            "**This permanently deletes:**  \n"
            "- All ChromaDB vectors (embeddings)  \n"
            "- All uploaded documents  \n"
            "- All generated markdown documentation  \n"
            "- KB fingerprint cache + initialized flag  \n"
            "- Semantic cache (pipeline_cache.db)  \n\n"
            "**Source documents** (in SOURCE_CODE_ROOT) are **NOT** deleted.  \n"
            "The KB can be rebuilt after this operation."
        )
        confirm_del = st.text_input(
            "Type **DELETE KB** to confirm:",
            key="kb_full_delete_confirm",
            placeholder="DELETE KB",
        )
        del_col, _ = st.columns([2, 4])
        if del_col.button("🔴 Delete Entire Knowledge Base", key="kb_full_delete_btn", type="primary"):
            if confirm_del.strip() != "DELETE KB":
                st.error("You must type exactly: **DELETE KB**")
            else:
                with st.spinner("Deleting Knowledge Base…"):
                    res = reset_kb("DELETE KB")
                if res.get("_error"):
                    st.error(f"Delete failed: {res['_error']}")
                else:
                    details = res.get("details") or {}
                    st.success(
                        f"✅ Knowledge Base wiped  \n"
                        f"- Documents removed: **{details.get('documents_removed', 0)}**  \n"
                        f"- ChromaDB collections cleared: **{details.get('cleared_collections', 0)}**  \n"
                        f"- Generated MD removed: **{details.get('generated_md_removed', 0)}** files"
                    )
                    for key in ("kb_status_cache", "kb_doc_cache", "kb_health_cache"):
                        st.session_state.pop(key, None)
                    st.rerun()


# ── Audit log tab ─────────────────────────────────────────────────────────────

def _render_audit_log() -> None:
    st.markdown("#### 📋 Audit Log")
    col1, _ = st.columns([1, 5])
    limit = col1.number_input("Show last", min_value=10, max_value=500, value=100, step=10)

    logs = get_audit_log(limit=int(limit))
    if not logs:
        st.info("No audit log entries yet.")
        return

    _ACTION_COLOR = {
        "UPLOAD":          "#22c55e",
        "UPLOAD_FAILED":   "#ef4444",
        "DELETE":          "#f97316",
        "REINDEX":         "#a855f7",
        "REINDEX_FAILED":  "#ef4444",
        "RESET":           "#ef4444",
        "MIGRATE":         "#60a5fa",
        "CONFIG_SAVE":     "#34d399",
    }

    for entry in logs:
        action   = entry.get("action", "?")
        filename = entry.get("filename") or "—"
        ts       = entry.get("timestamp")
        details  = entry.get("details") or ""
        color    = _ACTION_COLOR.get(action, "#94a3b8")

        st.markdown(
            f'<div style="background:#0f172a;border-left:3px solid {color};'
            f'padding:6px 12px;margin-bottom:4px;border-radius:4px;'
            f'font-family:monospace;font-size:12px;display:flex;'
            f'justify-content:space-between;flex-wrap:wrap;gap:4px">'
            f'  <span style="color:#94a3b8">{_fmt_ts(ts)}</span>'
            f'  <span style="color:{color};font-weight:700">{action}</span>'
            f'  <span style="color:#cbd5e1">{filename}</span>'
            f'  <span style="color:#64748b;font-size:11px">{str(details)[:80]}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ── Main render ───────────────────────────────────────────────────────────────

def render() -> None:
    st.subheader("📚 Knowledge Base Management")

    sub1, sub2, sub3, sub4, sub5, sub6, sub7 = st.tabs([
        "📊 Overview",
        "📂 Documents",
        "⬆️ Upload",
        "🔍 Search",
        "🏥 KB Health",
        "⚙️ Storage & Config",
        "📋 Audit Log",
    ])

    with sub1:
        _render_overview()
    with sub2:
        _render_documents()
    with sub3:
        _render_upload()
    with sub4:
        _render_search()
    with sub5:
        _render_health()
    with sub6:
        _render_storage_config()
    with sub7:
        _render_audit_log()
