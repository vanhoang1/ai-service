"""
pages/email_investigation.py — Tab 2: Email Investigation viewer.

Loads finished investigation reports from mail_out/ and renders them.
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from dashboard_test.config import MAIL_IN, MAIL_OUT
from dashboard_test.services.investigation_client import list_mail_out_files


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return {"_error": str(exc)}


def _fmt_dt(iso: str) -> str:
    try:
        from datetime import datetime
        return datetime.fromisoformat(iso).strftime("%d/%m %H:%M:%S")
    except Exception:
        return iso or "—"


def _render_email_investigation(mail_out_path: Path) -> None:
    out = _read_json(mail_out_path)
    if out.get("_error"):
        st.error(f"Lỗi đọc file: {out['_error']}")
        return

    orig: dict = {}
    src_file = out.get("source_file", "")
    if src_file:
        src_path = MAIL_IN / src_file
        if src_path.exists():
            orig = _read_json(src_path)

    def _strip(v: str) -> str:
        return v.strip('"').replace("\\n", "\n") if isinstance(v, str) else (v or "")

    subject  = _strip(orig.get("subject", mail_out_path.name))
    sender   = _strip(orig.get("from",    "—"))
    priority = _strip(orig.get("priority", "—"))
    body_raw = _strip(orig.get("body",    ""))
    meta     = out.get("metadata", {})
    category = meta.get("email_category", out.get("request_type", "—"))
    score    = meta.get("global_review_score", "—")
    approved = meta.get("global_review_approved", None)

    _C_SCORE = "#4ade80" if (isinstance(score, int) and score >= 70) else "#f97316"

    # ── Banner ────────────────────────────────────────────────────────────────
    st.markdown(
        f'<div style="background:rgba(59,130,246,0.06);border:1px solid #3b82f630;'
        f'border-left:4px solid #3b82f6;border-radius:10px;padding:16px 22px;margin-bottom:10px">'
        f'  <div style="display:flex;justify-content:space-between;align-items:flex-start;'
        f'              flex-wrap:wrap;gap:10px">'
        f'    <div>'
        f'      <span style="color:#60a5fa;font-size:10px;font-family:monospace;'
        f'                   text-transform:uppercase;letter-spacing:.08em">'
        f'        EMAIL INVESTIGATION · {category.upper()}</span>'
        f'      <div style="color:#f1f5f9;font-size:18px;font-weight:700;margin-top:4px">{subject}</div>'
        f'      <div style="color:#94a3b8;font-size:12px;margin-top:4px">'
        f'        From: <b style="color:#cbd5e1">{sender}</b>'
        f'        &nbsp;·&nbsp; Priority: <b style="color:#fbbf24">{priority}</b></div>'
        f'    </div>'
        f'    <div style="text-align:right">'
        f'      <div style="color:{_C_SCORE};font-size:32px;font-weight:900;font-family:monospace;line-height:1">{score}</div>'
        f'      <div style="color:#64748b;font-size:10px;font-family:monospace">REVIEW SCORE</div>'
        f'    </div>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    et = st.tabs(["📊 Overview", "🛡️ Knowledge Boundary", "⏱ Investigation Log", "📋 Technical Report", "📧 Email Draft"])

    # ── Overview ──────────────────────────────────────────────────────────────
    with et[0]:
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Review Status",  out.get("review_status", "—") or "PROCESSED")
        mc2.metric("Revisions",      out.get("review_iterations", 0))
        mc3.metric("Review Score",   score)
        mc4.metric("Approved",       "✅ Yes" if approved else ("❌ No" if approved is False else "—"))

        st.markdown("---")
        cl, cr = st.columns(2)
        with cl:
            st.markdown("**📧 Email gốc**")
            st.markdown(f"- **Subject:** {subject}")
            st.markdown(f"- **From:** `{sender}`")
            st.markdown(f"- **Priority:** `{priority}`")
            if body_raw:
                with st.expander("Nội dung email gốc"):
                    st.text(body_raw)
        with cr:
            st.markdown("**⏱️ Timing**")
            st.markdown(f"- Nhận lúc: `{_fmt_dt(out.get('received_at',''))}`")
            st.markdown(f"- Xử lý xong: `{_fmt_dt(out.get('processed_at',''))}`")
            st.markdown(f"- Category: `{category}`")
            if meta:
                st.markdown("**📈 Agent Metrics**")
                for k, v in meta.items():
                    if k.endswith("_elapsed_s") or k.endswith("_score"):
                        st.markdown(f"- `{k}`: **{v}**")

    # ── Knowledge Boundary ────────────────────────────────────────────────────
    with et[1]:
        scope_status     = out.get("scope_status")
        entity_coverage  = out.get("entity_coverage")
        known_ents       = out.get("known_entities",   []) or []
        unknown_ents     = out.get("unknown_entities", []) or []
        boundary_report  = out.get("boundary_report")  or {}

        if scope_status is None:
            st.info("Knowledge Boundary data not available — requires app version with boundary validator.")
        else:
            # ── Status badge ──────────────────────────────────────────────────
            _SCOPE_CFG = {
                "IN_SCOPE":     ("#22c55e", "✅", "IN SCOPE",      "Tất cả entities nằm trong project."),
                "PARTIAL":      ("#f97316", "⚠️", "PARTIAL SCOPE", "Một số entities ngoài phạm vi project."),
                "OUT_OF_SCOPE": ("#ef4444", "🚫", "OUT OF SCOPE",  "Hầu hết entities không có trong project KB."),
            }
            s_col, s_icon, s_label, s_desc = _SCOPE_CFG.get(
                scope_status, ("#94a3b8", "ℹ️", scope_status, "")
            )
            cov_display = f"{entity_coverage:.0f}%" if entity_coverage is not None else "—"

            st.markdown(
                f'<div style="background:{s_col}14;border:1px solid {s_col}50;'
                f'border-left:4px solid {s_col};border-radius:8px;'
                f'padding:12px 20px;margin-bottom:16px;'
                f'display:flex;justify-content:space-between;align-items:center">'
                f'  <div>'
                f'    <span style="color:{s_col};font-size:11px;font-family:monospace;'
                f'                 text-transform:uppercase;letter-spacing:.08em;font-weight:700">'
                f'      {s_icon} {s_label}</span>'
                f'    <div style="color:#94a3b8;font-size:12px;margin-top:4px">{s_desc}</div>'
                f'  </div>'
                f'  <div style="text-align:right">'
                f'    <div style="color:{s_col};font-size:28px;font-weight:900;'
                f'                font-family:monospace;line-height:1">{cov_display}</div>'
                f'    <div style="color:#64748b;font-size:10px;font-family:monospace">'
                f'      ENTITY COVERAGE</div>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # ── Entity table ──────────────────────────────────────────────────
            col_known, col_unknown = st.columns(2)
            with col_known:
                st.markdown(
                    f'<div style="background:#22c55e10;border:1px solid #22c55e30;'
                    f'border-radius:8px;padding:12px 16px">'
                    f'<div style="color:#22c55e;font-size:11px;font-weight:700;'
                    f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px">'
                    f'Known Entities ({len(known_ents)})</div>',
                    unsafe_allow_html=True,
                )
                if known_ents:
                    for e in known_ents:
                        st.markdown(
                            f'<div style="color:#86efac;font-size:12px;'
                            f'font-family:monospace;padding:2px 0">✓ {e}</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.markdown(
                        '<div style="color:#64748b;font-size:12px">—</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown('</div>', unsafe_allow_html=True)

            with col_unknown:
                st.markdown(
                    f'<div style="background:#ef444410;border:1px solid #ef444430;'
                    f'border-radius:8px;padding:12px 16px">'
                    f'<div style="color:#ef4444;font-size:11px;font-weight:700;'
                    f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px">'
                    f'Unknown Entities ({len(unknown_ents)})</div>',
                    unsafe_allow_html=True,
                )
                if unknown_ents:
                    for e in unknown_ents:
                        st.markdown(
                            f'<div style="color:#fca5a5;font-size:12px;'
                            f'font-family:monospace;padding:2px 0">✗ {e}</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.markdown(
                        '<div style="color:#64748b;font-size:12px">—</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown('</div>', unsafe_allow_html=True)

            # ── Breakdown by entity group ──────────────────────────────────────
            breakdown = boundary_report.get("entity_breakdown", {})
            if breakdown:
                st.markdown("---")
                st.markdown("**Entity Breakdown by Group**")
                for group, data in breakdown.items():
                    found   = data.get("found",   [])
                    missing = data.get("missing", [])
                    if found or missing:
                        with st.expander(f"{group.title()} — {len(found)} found / {len(missing)} missing"):
                            if found:
                                st.markdown(
                                    "**Found:** " + " · ".join(
                                        f'`{e}`' for e in found
                                    )
                                )
                            if missing:
                                st.markdown(
                                    "**Missing:** " + " · ".join(
                                        f'`{e}`' for e in missing
                                    )
                                )

            # ── Note ──────────────────────────────────────────────────────────
            note = boundary_report.get("note")
            if note:
                st.info(note)

            # ── Confidence cap info ────────────────────────────────────────────
            cap = boundary_report.get("confidence_cap")
            if cap is not None and scope_status == "PARTIAL":
                st.warning(
                    f"**Confidence Cap:** {cap:.0f}% — downstream analysis "
                    f"confidence is capped due to partial entity coverage."
                )
            elif scope_status == "OUT_OF_SCOPE":
                st.error(
                    "**Workflow Terminated** — investigation halted to prevent "
                    "hallucinated analysis. Upload relevant documentation and re-submit."
                )

    # ── Investigation Log ─────────────────────────────────────────────────────
    with et[2]:
        logs = out.get("investigation_logs", [])
        if logs:
            st.markdown(f"**{len(logs)} log entries** từ pipeline xử lý email:")
            st.markdown("---")
            _AGENT_C = {
                "[Classifier]":       "#60a5fa",
                "[Feature_Analyst]":  "#a78bfa",
                "[Bug_Expert]":       "#f97316",
                "[Error_Expert]":     "#f87171",
                "[Global_Reviewer]":  "#34d399",
                "[Reporter]":         "#fbbf24",
                "[Human_Review]":     "#ef4444",
                "[Revision_Analyst]": "#fb923c",
                "[Root_Cause]":       "#e879f9",
                "[Evidence]":         "#22d3ee",
                "[Technical]":        "#4ade80",
                "[Boundary]":         "#f59e0b",
            }
            for i, log in enumerate(logs, 1):
                agent = next((k for k in _AGENT_C if log.startswith(k)), None)
                col   = _AGENT_C.get(agent, "#94a3b8")
                st.markdown(
                    f'<div style="background:{col}0d;border-left:3px solid {col};'
                    f'border-radius:4px;padding:8px 12px;margin-bottom:4px;'
                    f'font-family:monospace;font-size:12px;color:#e2e8f0">'
                    f'<span style="color:{col};font-size:10px">[{i:02d}]</span> {log}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("Không có investigation logs trong file này.")

    # ── Technical Report ──────────────────────────────────────────────────────
    with et[3]:
        hrp        = out.get("human_review_package")
        report_txt = out.get("technical_report") or ""

        inv_status = out.get("investigation_status") or (
            "NEED_MORE_INFORMATION" if hrp else
            ("COMPLETED" if (out.get("review") or {}).get("approved") else "PROCESSED")
        )
        _STATUS_CFG = {
            "COMPLETED":             ("#22c55e", "✅", "Điều tra hoàn thành"),
            "NEED_MORE_INFORMATION": ("#f97316", "⚠️", "Cần thêm thông tin để tiếp tục"),
            "ESCALATED":             ("#ef4444", "🚨", "Đã leo thang — cần can thiệp thủ công"),
            "PROCESSED":             ("#60a5fa", "ℹ️", "Đã xử lý"),
        }
        s_color, s_icon, s_desc = _STATUS_CFG.get(inv_status, ("#94a3b8", "ℹ️", inv_status))
        st.markdown(
            f'<div style="background:{s_color}14;border:1px solid {s_color}50;border-left:4px solid {s_color};'
            f'border-radius:8px;padding:10px 18px;margin-bottom:12px;'
            f'display:flex;justify-content:space-between;align-items:center">'
            f'  <div>'
            f'    <span style="color:{s_color};font-size:10px;font-family:monospace;'
            f'                 text-transform:uppercase;letter-spacing:.08em;font-weight:700">'
            f'      INVESTIGATION STATUS</span>'
            f'    <div style="color:#f1f5f9;font-size:14px;font-weight:700;margin-top:2px">'
            f'      {s_icon} {inv_status.replace("_"," ")}</div>'
            f'    <div style="color:#94a3b8;font-size:11px;margin-top:2px">{s_desc}</div>'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if hrp:
            conf_a  = hrp.get("confidence_analysis") or {}
            vf_list = hrp.get("verified_facts") or []
            ua_list = hrp.get("unverified_assumptions") or []
            mc_list = hrp.get("missing_context") or []
            me_list = hrp.get("missing_evidence") or []
            q_list  = hrp.get("questions_to_human") or []
            hallus  = hrp.get("hallucination_warnings") or []
            pot_rcs = hrp.get("potential_root_causes") or []
            gap_c   = hrp.get("gap_counts") or {}

            st.markdown(
                f'<div style="background:rgba(249,115,22,0.07);border:1px solid #f9731640;'
                f'border-left:4px solid #f97316;border-radius:10px;padding:12px 18px;margin-bottom:10px">'
                f'  <div style="color:#f97316;font-size:10px;font-family:monospace;'
                f'              text-transform:uppercase;letter-spacing:.08em">⚠️ INVESTIGATION REQUEST — '
                f'  KHÔNG có kết luận cuối cùng</div>'
                f'  <div style="color:#94a3b8;font-size:12px;margin-top:4px">'
                f'    {hrp.get("escalation_reason","")}'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
            mc1.metric("Score",          hrp.get("last_review_score", "—"))
            mc2.metric("Retries",        hrp.get("retry_attempts", 0))
            mc3.metric("Verified Facts", gap_c.get("verified_facts", len(vf_list)))
            mc4.metric("Missing Ctx",    gap_c.get("missing_context", len(mc_list)))
            mc5.metric("Missing Ev",     gap_c.get("missing_evidence", len(me_list)))
            mc6.metric("Questions",      gap_c.get("questions", len(q_list)))

            # ── Failure category badges ────────────────────────────────────────
            fc_labels = hrp.get("failure_category_labels") or []
            fc_keys   = hrp.get("failure_categories") or []
            if fc_labels:
                _FC_COLOR = {
                    "missing_module_info":       "#60a5fa",
                    "missing_evidence":          "#a78bfa",
                    "missing_context":           "#34d399",
                    "low_confidence_root_cause": "#f97316",
                    "architecture_unknown":      "#fbbf24",
                    "insufficient_logs":         "#e879f9",
                    "conflicting_evidence":      "#ef4444",
                    "reviewer_quality_issue":    "#94a3b8",
                }
                badges = "".join(
                    f'<span style="background:{_FC_COLOR.get(k,"#64748b")}20;'
                    f'border:1px solid {_FC_COLOR.get(k,"#64748b")}60;'
                    f'color:{_FC_COLOR.get(k,"#94a3b8")};'
                    f'border-radius:12px;padding:2px 10px;font-size:10px;'
                    f'font-family:monospace;margin-right:6px;white-space:nowrap">'
                    f'{lbl}</span>'
                    for k, lbl in zip(fc_keys, fc_labels)
                )
                st.markdown(
                    f'<div style="margin-bottom:10px">'
                    f'  <div style="color:#64748b;font-size:10px;font-family:monospace;'
                    f'              text-transform:uppercase;letter-spacing:.08em;margin-bottom:4px">'
                    f'    ISSUE CATEGORY</div>'
                    f'  <div style="display:flex;flex-wrap:wrap;gap:4px">{badges}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # ── Confidence gap + blocking factors + next action ────────────────
            conf_gap = hrp.get("confidence_gap") or {}
            blocking = hrp.get("blocking_factors") or []
            next_act = hrp.get("next_required_action") or ""
            if conf_gap or blocking or next_act:
                gap_val = conf_gap.get("gap", 0)
                bottnck = conf_gap.get("bottleneck", "")
                bf_html = "".join(
                    f'<span style="background:#ef444414;border:1px solid #ef444430;'
                    f'color:#ef4444;border-radius:10px;padding:1px 8px;font-size:10px;'
                    f'margin-right:4px">{b}</span>'
                    for b in blocking[:5]
                )
                st.markdown(
                    f'<div style="background:rgba(239,68,68,0.06);border:1px solid #ef444430;'
                    f'border-left:4px solid #ef4444;border-radius:8px;padding:10px 16px;'
                    f'margin-bottom:8px">'
                    f'  <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px">'
                    f'  <div>'
                    f'    <div style="color:#ef4444;font-size:10px;font-family:monospace;'
                    f'                text-transform:uppercase;letter-spacing:.08em">CONFIDENCE GAP</div>'
                    f'    <div style="color:#f1f5f9;font-size:14px;font-weight:700">'
                    f'      {gap_val:.0f}% to reach 80 · bottleneck: {bottnck}</div>'
                    f'  </div>'
                    f'  <div>'
                    f'    <div style="color:#f97316;font-size:10px;font-family:monospace;'
                    f'                text-transform:uppercase;letter-spacing:.08em">BLOCKING FACTORS</div>'
                    f'    <div style="margin-top:3px">{bf_html or "(none)"}</div>'
                    f'  </div>'
                    f'  </div>'
                    + (
                        f'  <div style="margin-top:8px;padding-top:8px;border-top:1px solid #ef444420">'
                        f'    <div style="color:#fbbf24;font-size:10px;font-family:monospace;'
                        f'                text-transform:uppercase;letter-spacing:.08em">NEXT REQUIRED ACTION</div>'
                        f'    <div style="color:#fef3c7;font-size:12px;margin-top:2px">{next_act}</div>'
                        f'  </div>'
                        if next_act else ""
                    )
                    + f'</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("---")

            # Confidence Analysis
            st.markdown("#### 📊 Phân Tích Độ Tin Cậy")
            if conf_a:
                can_conclude   = conf_a.get("can_conclude", False)
                conclude_color = "#22c55e" if can_conclude else "#ef4444"
                conclude_label = "✅ Có thể kết luận" if can_conclude else "❌ Chưa đủ điều kiện kết luận"
                ca1, ca2, ca3, ca4 = st.columns(4)
                ca1.metric("Business",  f'{conf_a.get("business_understanding",0):.0f}%')
                ca2.metric("Technical", f'{conf_a.get("technical_understanding",0):.0f}%')
                ca3.metric("Evidence",  f'{conf_a.get("evidence_coverage",0):.0f}%')
                ca4.metric("Overall",   f'{conf_a.get("overall_confidence",0):.0f}%')
                st.markdown(
                    f'<div style="background:{conclude_color}14;border:1px solid {conclude_color}40;'
                    f'border-radius:6px;padding:6px 14px;margin-top:4px;margin-bottom:8px">'
                    f'  <span style="color:{conclude_color};font-size:11px;font-weight:700">'
                    f'    {conclude_label}</span>'
                    f'  <span style="color:#64748b;font-size:11px;margin-left:8px">'
                    f'    — {conf_a.get("reasoning","")}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("---")

            # Section 1: Verified Facts
            st.markdown(f"#### ✅ Đã Xác Nhận — Verified Facts ({len(vf_list)})")
            if vf_list:
                for vf in vf_list:
                    conf_pct = int(vf.get("confidence", 0) * 100)
                    st.markdown(
                        f'<div style="background:#052e16;border-left:3px solid #22c55e;'
                        f'border-radius:6px;padding:8px 14px;margin-bottom:4px">'
                        f'  <div style="display:flex;justify-content:space-between;align-items:flex-start">'
                        f'    <span style="color:#bbf7d0;font-size:12px">[{vf["id"]}] {vf["fact"]}</span>'
                        f'    <span style="color:#22c55e;font-size:9px;font-family:monospace;'
                        f'                margin-left:8px;flex-shrink:0">{conf_pct}%</span>'
                        f'  </div>'
                        f'  <div style="color:#4ade8060;font-size:10px;margin-top:2px">'
                        f'    Nguồn: {vf.get("source","?")} · Loại: {vf.get("type","?")}'
                        f'  </div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("Chưa xác nhận được fact nào — tất cả đang ở dạng giả định.")

            # Section 2: Unverified Assumptions
            with st.expander(f"⚠️ Giả Định Chưa Xác Minh — Unverified Assumptions ({len(ua_list)})"):
                st.caption("Các điểm sau là SUY ĐOÁN của AI — KHÔNG phải kết luận cuối cùng.")
                for ua in ua_list:
                    conf_pct  = int(ua.get("confidence", 0) * 100)
                    bar_color = "#ef4444" if conf_pct < 50 else "#f97316" if conf_pct < 70 else "#fbbf24"
                    st.markdown(
                        f'<div style="background:#1c1202;border-left:3px solid {bar_color};'
                        f'border-radius:6px;padding:8px 14px;margin-bottom:4px">'
                        f'  <div style="display:flex;justify-content:space-between;align-items:flex-start">'
                        f'    <span style="color:#fef3c7;font-size:12px">[{ua["id"]}] {ua["assumption"]}</span>'
                        f'    <span style="color:{bar_color};font-size:9px;font-family:monospace;'
                        f'                margin-left:8px;flex-shrink:0">{conf_pct}% UNVERIFIED</span>'
                        f'  </div>'
                        f'  <div style="color:#78716c;font-size:10px;margin-top:3px">'
                        f'    Cơ sở: {ua.get("basis","")} · Cần: {ua.get("requires","?")}'
                        f'  </div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            # Section 3: Missing Context
            if mc_list:
                st.markdown(f"#### 🔍 Thiếu Ngữ Cảnh — Missing Context ({len(mc_list)})")
                for mc in mc_list:
                    imp_color = "#ef4444" if mc["importance"] == "HIGH" else (
                        "#f97316" if mc["importance"] == "MEDIUM" else "#60a5fa"
                    )
                    st.markdown(
                        f'<div style="background:#0c1220;border-left:3px solid {imp_color};'
                        f'border-radius:6px;padding:8px 14px;margin-bottom:4px">'
                        f'  <div style="display:flex;justify-content:space-between;align-items:center">'
                        f'    <span style="color:#bfdbfe;font-size:12px">[{mc["id"]}] {mc["description"]}</span>'
                        f'    <span style="color:{imp_color};font-size:9px;font-family:monospace;'
                        f'                margin-left:8px;flex-shrink:0">{mc["importance"]}</span>'
                        f'  </div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            # Section 4: Missing Evidence
            if me_list:
                st.markdown(f"#### 📋 Thiếu Bằng Chứng — Missing Evidence ({len(me_list)})")
                _EV_TYPE_COLOR = {
                    "LOG": "#60a5fa", "DB": "#a78bfa", "CODE": "#34d399",
                    "API": "#f97316", "TEST": "#fbbf24", "VISUAL": "#e879f9",
                    "OTHER": "#94a3b8",
                }
                for me in me_list:
                    imp_color  = "#ef4444" if me["importance"] == "HIGH" else (
                        "#f97316" if me["importance"] == "MEDIUM" else "#60a5fa"
                    )
                    type_color = _EV_TYPE_COLOR.get(me.get("type", "OTHER"), "#94a3b8")
                    st.markdown(
                        f'<div style="background:#0f0c1f;border-left:3px solid {imp_color};'
                        f'border-radius:6px;padding:8px 14px;margin-bottom:4px">'
                        f'  <div style="display:flex;justify-content:space-between;align-items:flex-start">'
                        f'    <span style="color:#e9d5ff;font-size:12px">[{me["id"]}] {me["description"]}</span>'
                        f'    <div style="flex-shrink:0;margin-left:8px;text-align:right">'
                        f'      <span style="color:{type_color};font-size:9px;font-family:monospace;display:block">'
                        f'        {me.get("type","OTHER")}</span>'
                        f'      <span style="color:{imp_color};font-size:9px;font-family:monospace">'
                        f'        {me["importance"]}</span>'
                        f'    </div>'
                        f'  </div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            # Section D: Required User Actions
            rua_list = hrp.get("required_user_actions") or []
            if rua_list:
                st.markdown(f"#### 🎯 Yêu Cầu Hành Động — Required User Actions ({len(rua_list)})")
                for a in rua_list:
                    is_blocking = a.get("blocking", False)
                    b_color     = "#ef4444" if is_blocking else "#f97316"
                    b_label     = "🔴 BLOCKING" if is_blocking else "🟡 NEEDED"
                    st.markdown(
                        f'<div style="background:#0f172a;border:1px solid {b_color}40;'
                        f'border-left:4px solid {b_color};border-radius:8px;'
                        f'padding:12px 16px;margin-bottom:6px">'
                        f'  <div style="display:flex;justify-content:space-between;align-items:flex-start">'
                        f'    <span style="color:#f1f5f9;font-size:13px;font-weight:600">'
                        f'      [{a["id"]}] {a["action"]}</span>'
                        f'    <span style="color:{b_color};font-size:9px;font-family:monospace;'
                        f'                flex-shrink:0;margin-left:8px">{b_label}</span>'
                        f'  </div>'
                        f'  <div style="color:#64748b;font-size:11px;margin-top:6px">'
                        f'    <span style="color:#94a3b8">Định dạng:</span> {a.get("format","")}</div>'
                        f'  <div style="color:#22c55e;font-size:11px;margin-top:3px">'
                        f'    → Sau khi cung cấp: {a.get("unlocks","")}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            # Section 5: Questions to Human
            if q_list:
                st.markdown(f"#### ❓ Câu Hỏi Cần Xác Minh — Questions to Human ({len(q_list)})")
                _CAT_COLOR = {"CONTEXT": "#60a5fa", "EVIDENCE": "#a78bfa", "VERIFICATION": "#f97316"}
                for q in q_list:
                    cat_color = _CAT_COLOR.get(q.get("category", "VERIFICATION"), "#94a3b8")
                    pri_color = "#ef4444" if q["priority"] == "HIGH" else (
                        "#f97316" if q["priority"] == "MEDIUM" else "#64748b"
                    )
                    reason   = q.get("reason") or q.get("why_needed") or ""
                    expected = q.get("expected_answer") or ""
                    impact   = q.get("impact_if_answered") or ""
                    st.markdown(
                        f'<div style="background:#111827;border:1px solid {cat_color}30;'
                        f'border-left:4px solid {cat_color};border-radius:8px;'
                        f'padding:10px 16px;margin-bottom:6px">'
                        f'  <div style="display:flex;justify-content:space-between;align-items:flex-start;'
                        f'              flex-wrap:wrap;gap:4px">'
                        f'    <span style="color:{cat_color};font-size:9px;font-family:monospace;font-weight:700">'
                        f'      [{q["id"]}] [{q.get("category","")}]</span>'
                        f'    <span style="color:{pri_color};font-size:9px;font-family:monospace">'
                        f'      {q["priority"]}</span>'
                        f'  </div>'
                        f'  <div style="color:#f1f5f9;font-size:13px;font-weight:600;margin-top:4px">'
                        f'    {q["question"]}</div>'
                        + (f'  <div style="color:#64748b;font-size:11px;margin-top:5px">'
                           f'    <span style="color:#94a3b8">Lý do cần:</span> {reason}</div>'
                           if reason else "")
                        + (f'  <div style="color:#60a5fa;font-size:11px;margin-top:3px">'
                           f'    <span style="color:#94a3b8">Trả lời theo dạng:</span> {expected}</div>'
                           if expected else "")
                        + (f'  <div style="color:#22c55e;font-size:11px;margin-top:3px">'
                           f'    <span style="color:#94a3b8">Sau khi trả lời:</span> {impact}</div>'
                           if impact else "")
                        + f'</div>',
                        unsafe_allow_html=True,
                    )

            # Section E: AI Next Steps
            ns_list = hrp.get("ai_next_steps") or []
            if ns_list:
                with st.expander(f"🤖 AI Sẽ Làm Gì Tiếp Theo — Next Steps ({len(ns_list)})"):
                    for ns in ns_list:
                        st.markdown(
                            f'<div style="background:#0c1a0c;border-left:3px solid #22c55e;'
                            f'border-radius:6px;padding:8px 14px;margin-bottom:4px">'
                            f'  <div style="color:#bbf7d0;font-size:12px;font-weight:600">'
                            f'    Bước {ns["step"]}. {ns["action"]}</div>'
                            f'  <div style="color:#64748b;font-size:11px;margin-top:3px">'
                            f'    Điều kiện: {ns.get("condition","")}</div>'
                            f'  <div style="color:#4ade80;font-size:11px;margin-top:2px">'
                            f'    → {ns.get("expected_outcome","")}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

            # Section 6: Potential Root Causes
            if pot_rcs:
                with st.expander(f"🔬 Potential Root Causes — CHƯA XÁC NHẬN ({len(pot_rcs)})"):
                    st.error(
                        "⚠️ Các root causes dưới đây là GIẢ ĐỊNH — KHÔNG được dùng làm kết luận cuối cùng. "
                        "Cần bổ sung bằng chứng và trả lời các câu hỏi ở trên trước khi xác nhận."
                    )
                    for rc in pot_rcs:
                        _rc_raw  = rc.get("confidence", 0)
                        _rc_f    = (float(str(_rc_raw).rstrip("%")) / 100
                                    if isinstance(_rc_raw, str) and "%" in str(_rc_raw)
                                    else float(_rc_raw or 0))
                        conf_pct = int(min(1.0, _rc_f) * 100)
                        bar_c    = "#ef4444" if conf_pct < 50 else "#f97316"
                        st.markdown(
                            f'<div style="background:#1a0a0a;border-left:3px solid {bar_c};'
                            f'border-radius:6px;padding:10px 14px;margin-bottom:6px">'
                            f'  <div style="display:flex;justify-content:space-between">'
                            f'    <span style="color:#fecaca;font-size:12px;font-weight:600">'
                            f'      [{rc.get("id","?")}] {rc.get("cause","")}</span>'
                            f'    <span style="color:{bar_c};font-size:9px;font-family:monospace;'
                            f'                margin-left:8px;flex-shrink:0">'
                            f'      UNVERIFIED · {conf_pct}%</span>'
                            f'  </div>'
                            f'  <div style="color:#64748b;font-size:11px;margin-top:4px">'
                            f'    Fix: {rc.get("fix_suggestion","?")} · Priority: {rc.get("priority","?")}'
                            f'  </div>'
                            f'  <div style="height:2px;background:#300;border-radius:2px;margin-top:6px">'
                            f'    <div style="height:2px;background:{bar_c};width:{conf_pct}%;'
                            f'               border-radius:2px"></div></div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

            if hallus:
                with st.expander(f"⚠️ Cảnh Báo Hallucination ({len(hallus)})"):
                    for h in hallus:
                        st.warning(f"Cần xác minh lại: {h}")

            st.markdown("---")

        if report_txt:
            if hrp:
                st.markdown("#### 📄 Investigation Request Document")
            st.caption(f"Độ dài: {len(report_txt)} ký tự")
            st.markdown("---")
            st.markdown(report_txt)
        elif not hrp:
            st.warning("Technical report trống.")

    # ── Email Draft ───────────────────────────────────────────────────────────
    with et[4]:
        draft_txt = out.get("email_draft") or ""
        if draft_txt:
            st.markdown(
                f'<div style="background:#111827;border-left:4px solid #3b82f6;'
                f'padding:18px;border-radius:8px;white-space:pre-wrap;'
                f'font-family:sans-serif;line-height:1.7;color:#e2e8f0">{draft_txt}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.warning("Email draft trống.")


def render() -> None:
    st.subheader("🔍 Email Investigation")

    inv_files = list_mail_out_files(limit=50)

    if not inv_files:
        st.info(
            "💡 Chưa có email nào được xử lý.  \n"
            "Gửi email qua tab **📨 Mail Workspace** để tạo investigation."
        )
        return

    inv_names    = [f.name for f in inv_files]
    tab1_sel     = st.session_state.get("mailout_select")
    inv_default  = inv_names.index(tab1_sel) if tab1_sel and tab1_sel in inv_names else 0

    inv_sel = st.selectbox(
        "Chọn email để xem investigation:",
        options=inv_names,
        index=inv_default,
        key="inv_email_select",
        help="Lựa chọn tự động đồng bộ với Mail Workspace nếu bạn đã chọn email ở tab đó.",
    )

    inv_path = MAIL_OUT / inv_sel
    if inv_path.exists():
        _render_email_investigation(inv_path)
    else:
        st.warning(f"Không tìm thấy file: {inv_path}")
