"""
pages/mail_workspace.py — Tab 1: Mail Workspace.

Left: compose form (write to mail_in/ or direct API call).
Right: AI Workflow runtime viewer (iframe + run selector).
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

from dashboard_test.config import AI_API_URL, MAIL_IN
from dashboard_test.services.ai_client import submit_email
from dashboard_test.services.workflow_client import list_runs, get_latest_run


_TEMPLATES = {
    "POS TypeError createOrder": {
        "subject":  "Lỗi POS khẩn cấp — TypeError createOrder",
        "from":     "manager@gift-shop.vn",
        "priority": "HIGH",
        "body": (
            "Kính gửi đội kỹ thuật,\n\n"
            "Từ sáng nay hệ thống POS tại cửa hàng liên tục báo lỗi khi nhân viên cố tạo đơn hàng mới.\n\n"
            "Thông báo lỗi:\n"
            "  TypeError: Cannot read properties of undefined (reading 'productId')\n"
            "  at createPOSOrder (src/routes/pos/orders.ts:67:24)\n\n"
            "Bước tái hiện:\n"
            "  1. Đăng nhập POS bằng tài khoản nhân viên (staff PIN)\n"
            "  2. Chọn sản phẩm và thêm vào giỏ hàng\n"
            "  3. Nhấn nút Thanh toán — Lỗi xuất hiện ngay\n\n"
            "Lỗi bắt đầu sau khi deploy v2.3.1 lúc 08:30 sáng nay.\n"
            "Trân trọng, Nguyễn Văn A — Quản lý cửa hàng"
        ),
    },
    "Yêu cầu thay đổi schema Delivery": {
        "subject":  "Yêu cầu thay đổi schema bảng Delivery",
        "from":     "product@gift-shop.vn",
        "priority": "NORMAL",
        "body": (
            "Chào team,\n\n"
            "Chúng tôi cần thêm tính năng tracking trạng thái giao hàng chi tiết hơn.\n"
            "Hiện tại bảng Delivery chỉ có status PENDING/PROCESSING/DELIVERED.\n\n"
            "Yêu cầu:\n"
            "- Thêm trường estimated_delivery_time (DateTime)\n"
            "- Thêm carrier_tracking_code (String, max 100)\n"
            "- Migration script không mất dữ liệu cũ\n\n"
            "Cảm ơn, Team Product"
        ),
    },
    "Tính năng Voucher VIP": {
        "subject":  "Yêu cầu tính năng: Voucher theo nhóm khách hàng VIP",
        "from":     "ceo@gift-shop.vn",
        "priority": "NORMAL",
        "body": (
            "Kính gửi đội kỹ thuật,\n\n"
            "Chúng tôi muốn thêm tính năng voucher dành riêng cho nhóm khách hàng VIP.\n"
            "Voucher chỉ áp dụng khi khách hàng có tổng chi tiêu >= 5,000,000 VND trong 3 tháng.\n\n"
            "Yêu cầu kỹ thuật:\n"
            "- Thêm customer_tier vào bảng Customer\n"
            "- API kiểm tra điều kiện áp dụng voucher\n"
            "- Tự động tính toán tier khi tạo đơn hàng\n\n"
            "Vui lòng tư vấn phương án thiết kế.\n"
            "Trân trọng, CEO Gift-Shop"
        ),
    },
}


def render() -> None:
    st.subheader("📨 Giả lập & Theo dõi Email Admin")
    left, right = st.columns([1, 1], gap="large")

    # ── LEFT: Compose form ────────────────────────────────────────────────────
    with left:
        st.markdown("#### ✉️ Gửi Email Giả lập → `mail_in/`")

        with st.form("email_form", clear_on_submit=False):
            subject  = st.text_input("Tiêu đề Email",
                placeholder="Lỗi POS khẩn cấp — TypeError createOrder")
            sender   = st.text_input("Người gửi (Admin Email)",
                placeholder="manager@gift-shop.vn")
            priority = st.selectbox("Mức độ ưu tiên", ["HIGH", "NORMAL", "LOW"])
            body     = st.text_area("Nội dung Email", height=220,
                placeholder=(
                    "Kính gửi đội kỹ thuật,\n\nTừ sáng nay hệ thống POS báo lỗi khi tạo đơn hàng mới.\n\n"
                    "Thông báo lỗi:\n  TypeError: Cannot read properties of undefined\n\n"
                    "Vui lòng hỗ trợ khẩn cấp.\nTrân trọng, Quản lý cửa hàng"
                ))

            c1, c2   = st.columns(2)
            send_btn   = c1.form_submit_button("🚀 Gửi vào mail_in/", type="primary", use_container_width=True)
            direct_btn = c2.form_submit_button("⚡ Gửi trực tiếp (API)", use_container_width=True)

        if send_btn or direct_btn:
            if not body.strip():
                st.error("Nội dung email không được để trống.")
            elif send_btn:
                ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{ts}_dashboard_email.json"
                payload  = {"subject": subject, "from": sender, "priority": priority, "body": body}
                MAIL_IN.mkdir(parents=True, exist_ok=True)
                (MAIL_IN / filename).write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                st.success(
                    f"✅ Đã ghi `{filename}` vào `mail_in/`  \n"
                    "File watcher sẽ tự động xử lý — theo dõi workflow bên phải."
                )
                st.session_state.pop("workflow_run_id", None)
                st.session_state["wf_submit_ts"] = time.time()
                st.rerun()
            else:
                result = submit_email(body, subject, sender, priority)
                if result.get("_error") == "connection_refused":
                    st.error(f"Không kết nối được `{AI_API_URL}` — hãy khởi động AI service trước.")
                elif result.get("_error") == "timeout":
                    st.error("Timeout kết nối server — kiểm tra AI service đang chạy.")
                elif result.get("_error"):
                    st.error(f"API lỗi: {result['_error']}")
                else:
                    run_id = result.get("run_id")
                    if run_id:
                        st.session_state["workflow_run_id"] = run_id
                        st.session_state.pop("wf_submit_ts", None)
                    st.success(f"✅ Email đã gửi — Workflow đang xử lý · Run: `{run_id or '?'}`")
                    st.rerun()

        with st.expander("📋 Template email mẫu"):
            for name, tpl in _TEMPLATES.items():
                if st.button(f"📄 {name}", key=f"tpl_{name}", use_container_width=True):
                    st.session_state["_tpl_loaded"] = tpl
                    st.info(f"Template **{name}** đã load:")
                    st.json(tpl)

    # ── RIGHT: Workflow Graph Viewer ──────────────────────────────────────────
    with right:
        st.markdown("#### 🔬 AI Workflow — Runtime View")

        current_run_id = st.session_state.get("workflow_run_id")
        submit_ts      = st.session_state.get("wf_submit_ts", 0.0)

        # Poll /workflow/latest until run appears after send_btn
        if submit_ts and not current_run_id:
            elapsed = time.time() - submit_ts
            if elapsed < 120:
                latest = get_latest_run()
                if latest and latest.get("started_at", 0) >= submit_ts - 2:
                    st.session_state["workflow_run_id"] = latest["run_id"]
                    st.session_state.pop("wf_submit_ts", None)
                    current_run_id = latest["run_id"]
                    submit_ts = 0.0
            else:
                st.session_state.pop("wf_submit_ts", None)
                submit_ts = 0.0

        ctrl1, ctrl2 = st.columns([3, 1])
        with ctrl1:
            recent_runs = list_runs(limit=10)
            server_ok   = bool(recent_runs) or (recent_runs is not None)

            if not server_ok:
                st.error(
                    f"⚠️ Không kết nối được `{AI_API_URL}/workflow/runs`  \n"
                    "Kiểm tra AI service đang chạy."
                )
                display_run_id = current_run_id
            elif recent_runs:
                run_options = {
                    f"{run['run_id']}  [{run['status']}]  {run.get('source_file','')[:28]}": run["run_id"]
                    for run in recent_runs
                }
                default_idx = 0
                if current_run_id:
                    for i, rid in enumerate(run_options.values()):
                        if rid == current_run_id:
                            default_idx = i
                            break
                selected_label = st.selectbox(
                    "Chọn workflow run:",
                    options=list(run_options.keys()),
                    index=default_idx,
                    key="workflow_run_select",
                    label_visibility="collapsed",
                )
                display_run_id = run_options[selected_label]
            else:
                display_run_id = current_run_id
                if submit_ts and (time.time() - submit_ts) < 120:
                    st.caption("⏳ Đang chờ workflow bắt đầu…")
                elif not current_run_id:
                    st.caption("Chưa có workflow run nào. Gửi email để bắt đầu.")

        with ctrl2:
            if st.button("🔄", key="wf_refresh", help="Làm mới"):
                st.rerun()

        graph_run_id = display_run_id if display_run_id else "none"
        graph_url    = f"{AI_API_URL}/workflow/graph/{graph_run_id}"
        st.components.v1.iframe(graph_url, height=400, scrolling=False)

        waiting_for_run = bool(submit_ts) and not current_run_id and (time.time() - submit_ts) < 120
        if waiting_for_run:
            secs = int(time.time() - submit_ts) if submit_ts else 0
            st.caption(f"⏳ Đang chờ workflow bắt đầu ({secs}s)…")
            time.sleep(1)
            st.rerun()
        elif display_run_id:
            st.caption("⚡ Graph tự cập nhật realtime · Nhấn 🔄 để làm mới danh sách run")
