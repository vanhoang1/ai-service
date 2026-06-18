"""
pages/architecture.py — Tab 5: Architecture Analysis (Investigation Report viewer).

Loads the investigation report from GET /api/v1/investigation/report and renders
10 sub-tabs: Overview, Timeline, Hypotheses, Failure Chain, Root Cause Tree,
Suspicious Areas, Evidence Explorer, Impact Analysis, Similar Risks, Recommended Actions.
"""
from __future__ import annotations

import streamlit as st
import requests

from dashboard_test.config import AI_API_URL


def _chain_html(nodes: list) -> str:
    TYPE_COLORS = {
        "TRIGGER": ("rgba(74,222,128,0.08)",   "#4ade80"),
        "CAUSE":   ("rgba(249,115,22,0.08)",   "#f97316"),
        "EFFECT":  ("rgba(251,191,36,0.08)",   "#fbbf24"),
        "IMPACT":  ("rgba(248,113,113,0.08)",  "#f87171"),
    }
    SEV_LEFT = {"CRITICAL": "#ef4444", "HIGH": "#f97316", "MEDIUM": "#fbbf24", "LOW": "#60a5fa"}
    parts = ['<div style="display:flex;flex-direction:column;align-items:center;padding:8px 0">']
    for i, node in enumerate(nodes):
        bg, border = TYPE_COLORS.get(node.get("type", ""), ("rgba(148,163,184,0.08)", "#94a3b8"))
        sev_c      = SEV_LEFT.get(node.get("severity", "LOW"), "#94a3b8")
        detail_html = (
            f'<div style="color:#64748b;font-size:11px;margin-top:6px;font-style:italic">{node["detail"]}</div>'
            if node.get("detail") else ""
        )
        parts.append(f"""
        <div style="background:{bg};border:1px solid {border}44;border-left:4px solid {sev_c};
                    border-radius:8px;padding:14px 18px;width:560px;max-width:96%;box-sizing:border-box">
            <div style="color:{border};font-size:9px;font-family:monospace;text-transform:uppercase;margin-bottom:4px">
                {node.get("type","?")} &nbsp;·&nbsp; <span style="color:{sev_c}">{node.get("severity","?")}</span>
            </div>
            <div style="color:#e2e8f0;font-weight:600;font-size:14px">{node["label"]}</div>
            <div style="color:#94a3b8;font-size:12px;margin-top:4px">{node["description"]}</div>
            {detail_html}
        </div>""")
        if i < len(nodes) - 1:
            parts.append(
                '<div style="color:#475569;font-size:24px;line-height:1;margin:2px 0;'
                'width:560px;max-width:96%;text-align:center">↓</div>'
            )
    parts.append("</div>")
    return "".join(parts)


def _tree_html(node: dict, depth: int = 0) -> str:
    RISK_COLORS = {
        "CRITICAL": ("#ef4444", "rgba(239,68,68,0.07)"),
        "HIGH":     ("#f97316", "rgba(249,115,22,0.07)"),
        "MEDIUM":   ("#fbbf24", "rgba(251,191,36,0.07)"),
        "LOW":      ("#60a5fa", "rgba(96,165,250,0.07)"),
    }
    color, bg = RISK_COLORS.get(node.get("risk", "LOW"), ("#94a3b8", "rgba(148,163,184,0.07)"))
    conf = node.get("confidence", 0)

    file_html = ""
    if node.get("file"):
        loc = node["file"] + (f":{node['line']}" if node.get("line") else "")
        file_html = f'<span style="color:#64748b;font-size:9px;font-family:monospace">📁 {loc}</span>'

    fix_html = ""
    if node.get("fix"):
        fix_html = f'<div style="color:#34d399;font-size:11px;margin-top:6px">💡 {node["fix"]}</div>'

    conf_bar = (
        f'<div style="height:3px;background:#1e293b;border-radius:2px;margin-top:8px;overflow:hidden">'
        f'<div style="height:3px;background:{color};width:{conf}%;border-radius:2px"></div></div>'
        f'<div style="color:#64748b;font-size:9px;font-family:monospace;margin-top:2px">Confidence: {conf}%</div>'
    )

    children_html = "".join(_tree_html(c, depth + 1) for c in node.get("children", []))
    margin = depth * 22

    return (
        f'<div style="margin-left:{margin}px;margin-bottom:8px">'
        f'  <div style="background:{bg};border:1px solid {color}33;border-left:3px solid {color};'
        f'              border-radius:8px;padding:12px 16px">'
        f'    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:4px">'
        f'      <span style="color:{color};font-size:9px;font-family:monospace;text-transform:uppercase">'
        f'        {node.get("risk","?")}</span>{file_html}'
        f'    </div>'
        f'    <div style="color:#e2e8f0;font-weight:600;font-size:13px;margin-top:4px">{node["label"]}</div>'
        f'    <div style="color:#94a3b8;font-size:12px;margin-top:4px">{node.get("description","")}</div>'
        f'    {fix_html}{conf_bar}'
        f'  </div>'
        f'  {children_html}'
        f'</div>'
    )


def _load_report() -> dict | None:
    cache_key = "_investigation_report_cache"
    if st.session_state.get(cache_key):
        return st.session_state[cache_key]
    try:
        r = requests.get(f"{AI_API_URL}/api/v1/investigation/report", timeout=5)
        if r.ok:
            data = r.json()
            st.session_state[cache_key] = data
            return data
    except Exception:
        pass
    return None


def render() -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        go = None

    rpt = _load_report()
    if rpt is None:
        st.error(
            f"Không thể tải Investigation Report từ AI Service `{AI_API_URL}`. "
            "Kiểm tra AI Service đang chạy và endpoint `/api/v1/investigation/report` hoạt động."
        )
        if st.button("🔄 Thử lại"):
            st.session_state.pop("_investigation_report_cache", None)
            st.rerun()
        return

    inc = rpt["incident"]
    _SEV_HEX = {"CRITICAL": "#ef4444", "HIGH": "#f97316", "MEDIUM": "#fbbf24", "LOW": "#60a5fa"}
    sv_c = _SEV_HEX.get(inc["severity"], "#94a3b8")

    # Banner
    st.markdown(f"""
    <div style="background:rgba(239,68,68,0.05);border:1px solid #ef444430;border-left:4px solid {sv_c};
                border-radius:10px;padding:16px 22px;margin-bottom:8px">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:8px">
            <div>
                <span style="color:{sv_c};font-size:10px;font-family:monospace;text-transform:uppercase;letter-spacing:.08em">
                    [{inc['status']}] · {inc['id']}
                </span>
                <div style="color:#f1f5f9;font-size:18px;font-weight:700;margin-top:4px;line-height:1.3">
                    {inc['title']}
                </div>
                <div style="color:#94a3b8;font-size:12px;margin-top:8px;line-height:1.5">
                    {inc['root_cause_summary']}
                </div>
            </div>
            <div style="text-align:right;flex-shrink:0">
                <div style="color:{sv_c};font-size:32px;font-weight:900;font-family:monospace;line-height:1">
                    {inc['confidence_score']}%
                </div>
                <div style="color:#64748b;font-size:10px;font-family:monospace;margin-top:2px">CONFIDENCE</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    inv_t = st.tabs([
        "📊 Overview", "⏱ Timeline", "🧠 Hypotheses", "🔗 Failure Chain",
        "🌳 Root Cause", "⚠️ Suspicious", "🔍 Evidence", "📉 Impact",
        "🔎 Similar Risks", "✅ Actions",
    ])

    # ── S1: Overview ──────────────────────────────────────────────────────────
    with inv_t[0]:
        sm = rpt["summary"]
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Severity",         inc["severity"])
        c2.metric("Confidence",       f'{inc["confidence_score"]}%')
        c3.metric("Hypotheses",       sm["hypothesis_count"], delta=f'{sm["confirmed_count"]} confirmed')
        c4.metric("Evidence Items",   sm["evidence_count"])
        c5.metric("Suspicious Areas", sm["suspicious_area_count"])
        c6.metric("Fixes Applied",    inc.get("fixes_applied", sm.get("fixed_count", "—")))
        st.markdown("---")
        ol, or_ = st.columns(2)
        with ol:
            st.markdown("**🎯 Root Cause Summary**")
            st.info(inc["root_cause_summary"])
            st.markdown("**🖥️ System**")
            st.code(inc["system"], language=None)
            st.markdown("**🔧 Affected Services**")
            for svc in inc["affected_services"]:
                st.markdown(f"- `{svc}`")
        with or_:
            st.markdown("**📁 Affected Files**")
            for f in sm["affected_files"]:
                st.markdown(f"- `{f}`")
            st.markdown("**🕐 Incident Timeline**")
            st.markdown(f"- Created: `{inc['created_at']}`")
            st.markdown(f"- Updated: `{inc['updated_at']}`")
            st.markdown(f"- Analysis: `{sm['analysis_duration_min']} minutes`")
            st.markdown(f"- Investigator: `{inc['investigator']}`")
            for k in ("fix_session_1", "fix_session_2", "fix_session"):
                if inc.get(k):
                    st.markdown(f"- {k.replace('_',' ').title()}: `{inc[k]}`")

    # ── S2: Timeline ──────────────────────────────────────────────────────────
    with inv_t[1]:
        st.markdown(f"**{len(rpt['timeline'])} steps** · Total: `{rpt['summary']['analysis_duration_min']} minutes`")
        _STEP_ICON = {"SUCCESS": "✅", "WARNING": "⚠️", "ERROR": "🔴", "RUNNING": "🔄", "FIXED": "🟢"}
        for step in rpt["timeline"]:
            icon  = _STEP_ICON.get(step["status"], "⚪")
            label = (
                f"{icon} **Step {step['id'][1:]}** — {step['step']} "
                f"`[{step['timestamp']}]` · {step['duration']} · Confidence: {step['confidence']}%"
            )
            with st.expander(label):
                st.write(step["description"])
                if step.get("findings"):
                    st.markdown("**Findings:**")
                    for fi in step["findings"]:
                        em = "🔴" if "CRITICAL" in fi else "🟠" if "WARN" in fi else "🔵"
                        st.markdown(f"{em} {fi}")
                st.progress(step["confidence"] / 100)

    # ── S3: Hypotheses ────────────────────────────────────────────────────────
    with inv_t[2]:
        _STATUS_ORDER = {"FIXED": 0, "CONFIRMED": 1, "LIKELY": 2, "POSSIBLE": 3,
                         "NEEDS_VERIFICATION": 4, "REJECTED": 5}
        confirmed_ct = sum(1 for h in rpt["hypotheses"] if h["status"] == "CONFIRMED")
        likely_ct    = sum(1 for h in rpt["hypotheses"] if h["status"] == "LIKELY")
        hc1, hc2, hc3, hc4 = st.columns(4)
        hc1.metric("Total",        len(rpt["hypotheses"]))
        hc2.metric("Confirmed",    confirmed_ct)
        hc3.metric("Likely",       likely_ct)
        hc4.metric("Needs Review", len(rpt["hypotheses"]) - confirmed_ct - likely_ct)
        st.markdown("---")
        h_sorted = sorted(rpt["hypotheses"], key=lambda h: _STATUS_ORDER.get(h["status"], 99))
        for h in h_sorted:
            cat_badge = f"[{h['category']}]" if h.get("category") else ""
            with st.expander(f"**[{h['probability']}%] {h['title']}** — `{h['status']}` {cat_badge}"):
                col_a, col_b = st.columns([2, 1])
                with col_a:
                    st.write(h["description"])
                    st.progress(h["probability"] / 100, text=f"Probability: {h['probability']}%")
                    if h.get("why_chain"):
                        st.markdown("**🔍 5-Why Chain:**")
                        for why in h["why_chain"]:
                            st.markdown(f"→ {why}")
                    if h.get("evidence"):
                        st.markdown("**✅ Supporting Evidence:**")
                        for ev in h["evidence"]:
                            st.markdown(f"- {ev}")
                with col_b:
                    if h.get("counter_evidence"):
                        st.warning("**Counter Evidence:**\n" + "\n".join(f"- {e}" for e in h["counter_evidence"]))
                    if h.get("affected"):
                        st.markdown("**📁 Affected:**")
                        for af in h["affected"]:
                            st.markdown(f"- `{af}`")

    # ── S4: Failure Chain ─────────────────────────────────────────────────────
    with inv_t[3]:
        chains    = rpt["failure_chains"]
        chain_sel = st.radio("Select chain:", [c["title"] for c in chains], horizontal=True, key="fc_sel")
        chain     = next(c for c in chains if c["title"] == chain_sel)
        st.caption(chain["description"])
        st.markdown("---")
        st.markdown(_chain_html(chain["nodes"]), unsafe_allow_html=True)

    # ── S5: Root Cause Tree ───────────────────────────────────────────────────
    with inv_t[4]:
        st.caption("Mỗi node: risk level · confidence % · file location · proposed fix. Indent = causal depth.")
        st.markdown("---")
        st.markdown(_tree_html(rpt["root_cause_tree"]), unsafe_allow_html=True)

    # ── S6: Suspicious Areas ──────────────────────────────────────────────────
    with inv_t[5]:
        areas    = rpt["suspicious_areas"]
        risk_opts = ["ALL"] + list(dict.fromkeys(a["risk"] for a in areas))
        type_opts = ["ALL"] + list(dict.fromkeys(a["type"] for a in areas))
        saf1, saf2 = st.columns(2)
        filt_risk = saf1.selectbox("Risk filter:", risk_opts, key="sa_risk")
        filt_type = saf2.selectbox("Type filter:", type_opts, key="sa_type")
        filtered_areas = [
            a for a in areas
            if (filt_risk == "ALL" or a["risk"] == filt_risk)
            and (filt_type == "ALL" or a["type"] == filt_type)
        ]
        st.markdown(f"**{len(filtered_areas)}** areas shown of {len(areas)} total")
        _RISK_EM = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🔵"}
        for area in filtered_areas:
            em    = _RISK_EM.get(area["risk"], "⚪")
            fixed = area.get("fixed", False)
            chk   = "🟢 FIXED" if fixed else ("✅ Verified" if area["verified"] else "⏳ Pending")
            loc   = f":{area['line']}" if area.get("line") else ""
            with st.expander(
                f"{em} **{area['file']}**{loc} — {area['title']} "
                f"[{area['risk']} · {area['confidence']}%] `{chk}`"
            ):
                ac1, ac2 = st.columns([2, 1])
                with ac1:
                    st.markdown(f"**Type:** `{area['type']}`")
                    if fixed:
                        st.success("**Status:** FIXED")
                    st.warning(f"**Impact:** {area['impact']}")
                    if area.get("snippet"):
                        st.code(area["snippet"], language="python")
                with ac2:
                    st.metric("Risk",       area["risk"])
                    st.metric("Confidence", f"{area['confidence']}%")
                    st.progress(area["confidence"] / 100)

    # ── S7: Evidence Explorer ─────────────────────────────────────────────────
    with inv_t[6]:
        evidence  = rpt["evidence"]
        _EV_ICONS = {
            "SOURCE_FILE": "📄", "DATABASE": "🗄️", "LLM_RESPONSE": "🤖",
            "STACK_TRACE": "💥", "QUERY_RESULT": "🔍", "PROMPT": "💬", "DOCUMENT": "📋",
        }
        ev_left, ev_right = st.columns([1, 2])
        with ev_left:
            st.markdown("**Evidence list** — click to view:")
            for ev in evidence:
                icon = _EV_ICONS.get(ev["type"], "📄")
                if st.button(f"{icon} {ev['title'][:45]}", key=f"ev_{ev['id']}", use_container_width=True):
                    st.session_state["_ev_sel"] = ev["id"]
        with ev_right:
            sel_id = st.session_state.get("_ev_sel", evidence[0]["id"] if evidence else None)
            active = next((e for e in evidence if e["id"] == sel_id), evidence[0] if evidence else None)
            if active:
                icon = _EV_ICONS.get(active["type"], "📄")
                st.markdown(f"**{icon} {active['title']}**")
                if active.get("source"):
                    st.caption(f"Source: `{active['source']}`")
                lang = "python" if active["type"] == "SOURCE_FILE" else None
                st.code(active["content"], language=lang)

    # ── S8: Impact Analysis ───────────────────────────────────────────────────
    with inv_t[7]:
        items      = rpt["impact_analysis"]
        categories = [item["category"] for item in items]
        scores     = [item["score"]    for item in items]
        _LEVEL_HEX = {"CRITICAL": "#ef4444", "HIGH": "#f97316", "MEDIUM": "#fbbf24", "LOW": "#60a5fa"}

        imp_l, imp_r = st.columns([1, 1])
        with imp_l:
            if go:
                radar_fig = go.Figure()
                radar_fig.add_trace(go.Scatterpolar(
                    r=scores + [scores[0]], theta=categories + [categories[0]],
                    fill="toself", fillcolor="rgba(99,102,241,0.12)",
                    line=dict(color="#6366f1", width=2),
                    marker=dict(
                        color=[_LEVEL_HEX.get(item["level"], "#94a3b8") for item in items] * 2, size=8,
                    ),
                ))
                radar_fig.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 100], gridcolor="#1e2a3a",
                                        tickfont=dict(size=9, color="#64748b"), color="#64748b"),
                        angularaxis=dict(gridcolor="#1e2a3a", tickfont=dict(size=10, color="#94a3b8")),
                        bgcolor="rgba(14,20,32,0.8)",
                    ),
                    paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                    margin=dict(t=20, b=20, l=20, r=20), font=dict(color="#94a3b8"), height=360,
                )
                st.plotly_chart(radar_fig, use_container_width=True)
            else:
                for item in items:
                    st.progress(item["score"] / 100, text=f"{item['category']}: {item['score']}/100")
        with imp_r:
            for item in items:
                c = _LEVEL_HEX.get(item["level"], "#94a3b8")
                st.markdown(
                    f'<div style="background:{c}10;border:1px solid {c}30;border-left:3px solid {c};'
                    f'border-radius:6px;padding:10px 14px;margin-bottom:8px">'
                    f'<div style="color:{c};font-size:10px;font-family:monospace">'
                    f'{item["category"]} · {item["level"]} · {item["score"]}/100</div>'
                    f'<div style="color:#94a3b8;font-size:12px;margin-top:4px">{item["description"]}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # ── S9: Similar Risks ─────────────────────────────────────────────────────
    with inv_t[8]:
        risks   = rpt["similar_risks"]
        avg_risk = round(sum(r["risk"] for r in risks) / len(risks)) if risks else 0
        avg_sim  = round(sum(r["sim"]  for r in risks) / len(risks)) if risks else 0
        sr1, sr2, sr3 = st.columns(3)
        sr1.metric("Total Similar Risks", len(risks))
        sr2.metric("Avg Risk Score",  avg_risk)
        sr3.metric("Avg Similarity",  f"{avg_sim}%")
        sf1, sf2 = st.columns(2)
        sort_by  = sf1.selectbox("Sort by:", ["risk", "sim", "file"], key="sr_sort")
        filt_t   = sf2.selectbox("Type filter:", ["ALL"] + list(dict.fromkeys(r["type"] for r in risks)), key="sr_type")
        filtered = [r for r in risks if filt_t == "ALL" or r["type"] == filt_t]
        sorted_r = sorted(filtered, key=lambda r: (-r[sort_by] if sort_by in ("risk", "sim") else r[sort_by]))
        table_data = [
            {
                "File":        f"{r['file']}:{r.get('line','?')}",
                "Function":    r.get("func", "—"),
                "Description": r["description"],
                "Pattern":     r.get("pattern", "—"),
                "Type":        r["type"],
                "Risk":        r["risk"],
                "Similarity":  f"{r['sim']}%",
            }
            for r in sorted_r
        ]
        if table_data:
            st.dataframe(table_data, use_container_width=True, height=440)

    # ── S10: Recommended Actions ──────────────────────────────────────────────
    with inv_t[9]:
        actions    = rpt["recommendations"]
        total_crit = sum(1 for a in actions if a["priority"] == "CRITICAL")
        total_high = sum(1 for a in actions if a["priority"] == "HIGH")
        ac1, ac2, ac3, ac4 = st.columns(4)
        ac1.metric("Total Actions",   len(actions))
        ac2.metric("Critical",        total_crit)
        ac3.metric("High Priority",   total_high)
        ac4.metric("Est. Resolution", "2-4 days")

        _TL_GROUPS  = ["IMMEDIATE", "SHORT_TERM", "LONG_TERM", "MONITORING"]
        _TL_LABELS  = {
            "IMMEDIATE":  ("🚨 IMMEDIATE",  "Thực hiện ngay — trước lần deploy tiếp theo"),
            "SHORT_TERM": ("⏰ SHORT-TERM", "Trong vòng 1-2 tuần"),
            "LONG_TERM":  ("📅 LONG-TERM",  "Trong vòng 1-3 tháng"),
            "MONITORING": ("📡 MONITORING", "Thiết lập observability liên tục"),
        }
        _PRIO_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
        _EFFORT_LBL = {"SMALL": "S < 2h", "MEDIUM": "M < 1d", "LARGE": "L > 1d"}

        for tl in _TL_GROUPS:
            group = [a for a in actions if a["timeline"] == tl]
            if not group:
                continue
            tl_label, tl_desc = _TL_LABELS[tl]
            st.markdown(f"### {tl_label}")
            st.caption(tl_desc)
            for action in sorted(group, key=lambda a: _PRIO_ORDER.index(a["priority"])):
                effort   = _EFFORT_LBL.get(action["effort"], action["effort"])
                done_tag = " ✅ DONE" if action.get("status") == "DONE" else (
                           " 🔄 PARTIAL" if action.get("status") == "PARTIAL" else "")
                with st.expander(f"**[{action['priority']}]** [{effort}] {action['title']}{done_tag}"):
                    if action.get("status") == "DONE":
                        st.success(f"✅ Đã triển khai lúc `{action.get('implemented_at','—')}`")
                    elif action.get("status") == "PARTIAL":
                        st.warning(f"🔄 Triển khai một phần lúc `{action.get('implemented_at','—')}`")
                    st.write(action["description"])
                    if action.get("impact"):
                        st.success(f"**Expected impact:** {action['impact']}")
                    if action.get("code"):
                        st.code(action["code"], language="python")
                    if action.get("files"):
                        st.markdown("**Files:** " + " · ".join(f"`{f}`" for f in action["files"]))
