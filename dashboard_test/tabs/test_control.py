"""
pages/test_control.py — Tab 3: Test Control (pytest runner).
"""
from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import streamlit as st

from dashboard_test.config import TEST_DIR, TEST_REPORTS, TEST_LOGS


def _parse_junit_file(xml_path: Path) -> dict:
    empty = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "time": 0.0}
    if not xml_path.exists():
        return empty
    try:
        root = ET.parse(xml_path).getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")
        if suite is None:
            return empty
        total   = int(suite.attrib.get("tests",    0))
        failed  = int(suite.attrib.get("failures", 0))
        errors  = int(suite.attrib.get("errors",   0))
        skipped = int(suite.attrib.get("skipped",  0))
        elapsed = float(suite.attrib.get("time",   0.0))
        return {
            "total": total,
            "passed": max(0, total - failed - errors - skipped),
            "failed": failed, "errors": errors, "skipped": skipped,
            "time": round(elapsed, 2),
        }
    except Exception:
        return empty


def render() -> None:
    st.subheader("🧪 Kiểm thử Tự động — D:\\Test")

    col_run, col_status = st.columns([1, 2], gap="large")

    with col_run:
        st.markdown("#### ▶️ Chạy Pytest")

        pytest_marks = st.multiselect(
            "Lọc theo marker:",
            options=["unit", "integration", "slow", "kb", "flows"],
            default=["unit"],
            help="Bỏ trống = chạy tất cả (bao gồm slow/integration — cần Ollama)"
        )
        pytest_file = st.selectbox(
            "Chọn file test:",
            options=["(Tất cả)", "tests/test_flows.py", "tests/test_knowledge_base.py"],
            index=0,
        )
        verbose = st.checkbox("Verbose output (-v)", value=True)

        run_btn   = st.button("🚀 Chạy Toàn bộ Kịch bản Test",
                              type="primary", use_container_width=True)
        clear_btn = st.button("🗑️ Xóa output cũ", use_container_width=True)

        if clear_btn:
            st.session_state.pop("pytest_output", None)
            st.session_state.pop("pytest_returncode", None)
            st.rerun()

        junit_xml = TEST_REPORTS / "junit.xml"
        junit     = _parse_junit_file(junit_xml)
        if junit["total"] > 0:
            st.markdown("---")
            st.markdown("**Kết quả gần nhất:**")
            a, b, c = st.columns(3)
            a.metric("✅ Passed",  junit["passed"])
            b.metric("❌ Failed",  junit["failed"])
            c.metric("⚠️ Errors",  junit["errors"])
            st.metric("Tổng cộng", f"{junit['total']} tests  •  {junit['time']}s")

    with col_status:
        st.markdown("#### 📋 Output & Báo cáo")

        output_placeholder = st.empty()

        if run_btn:
            cmd = [sys.executable, "-m", "pytest"]
            if verbose:
                cmd.append("-v")
            TEST_REPORTS.mkdir(parents=True, exist_ok=True)
            TEST_LOGS.mkdir(parents=True, exist_ok=True)
            cmd.extend([
                "--tb=short",
                f"--html={TEST_REPORTS / 'report.html'}",
                "--self-contained-html",
                f"--junitxml={TEST_REPORTS / 'junit.xml'}",
            ])
            if pytest_marks:
                cmd.extend(["-m", " and ".join(pytest_marks)])
            if pytest_file != "(Tất cả)":
                cmd.append(str(TEST_DIR / pytest_file))
            else:
                cmd.append(str(TEST_DIR / "tests"))

            with output_placeholder.container():
                log_box = st.empty()
                log_box.markdown(
                    '<div class="log-box">▶ Đang chạy pytest…</div>',
                    unsafe_allow_html=True,
                )

            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(TEST_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace",
                )
                output_lines: list[str] = []
                for line in proc.stdout:
                    output_lines.append(line.rstrip())
                    visible = "\n".join(output_lines[-80:])
                    log_box.markdown(
                        f'<div class="log-box">{visible}</div>',
                        unsafe_allow_html=True,
                    )
                proc.wait()
                rc     = proc.returncode
                output = "\n".join(output_lines)
                st.session_state["pytest_output"]     = output
                st.session_state["pytest_returncode"] = rc

                if rc == 0:
                    st.success("✅ Tất cả test đã PASS!")
                elif rc == 1:
                    st.error("❌ Có test FAIL — xem chi tiết bên dưới.")
                elif rc == 2:
                    st.warning("⚠️ pytest bị gián đoạn hoặc lỗi cấu hình.")
                elif rc == 5:
                    st.info("ℹ️ Không tìm thấy test nào khớp với filter đã chọn.")
                else:
                    st.warning(f"pytest thoát với code {rc}")

            except FileNotFoundError:
                st.error("Không tìm thấy `pytest`. Cài đặt: `pip install pytest pytest-html`")
            except Exception as exc:
                st.error(f"Lỗi chạy pytest: {exc}")

        elif "pytest_output" in st.session_state and st.session_state["pytest_output"]:
            rc     = st.session_state.get("pytest_returncode")
            output = st.session_state["pytest_output"]
            if rc == 0:
                st.success("✅ Kết quả gần nhất: TẤT CẢ PASS")
            elif rc is not None:
                st.error(f"❌ Kết quả gần nhất: có lỗi (exit code {rc})")
            with output_placeholder.container():
                st.markdown(
                    f'<div class="log-box">{output[-4000:]}</div>',
                    unsafe_allow_html=True,
                )

        if junit["total"] > 0:
            st.markdown("---")
            st.markdown("#### 📊 Biểu đồ Kết quả Test")
            try:
                import plotly.graph_objects as go
                labels = ["Passed", "Failed", "Errors", "Skipped"]
                values = [junit["passed"], junit["failed"], junit["errors"], junit["skipped"]]
                colors = ["#3fb950", "#f85149", "#d29922", "#8b949e"]
                filtered = [(l, v, c) for l, v, c in zip(labels, values, colors) if v > 0]
                if filtered:
                    fl, fv, fc = zip(*filtered)
                    fig = go.Figure(go.Pie(
                        labels=fl, values=fv, marker_colors=fc, hole=0.45,
                        textinfo="label+value+percent", textfont_size=13,
                    ))
                    fig.update_layout(
                        margin=dict(t=20, b=20, l=20, r=20), height=280,
                        paper_bgcolor="rgba(0,0,0,0)", font_color="#cdd9e5", showlegend=False,
                    )
                    st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                p = junit["passed"]
                f = junit["failed"] + junit["errors"]
                t = junit["total"]
                st.progress(p / t if t else 0, text=f"Pass {p}/{t}")
                if f:
                    st.progress(f / t, text=f"Fail/Error {f}/{t}")

        html_report = TEST_REPORTS / "report.html"
        if html_report.exists():
            st.markdown("---")
            st.info(
                f"📄 Báo cáo HTML đầy đủ: `{html_report}`  \n"
                f"Mở bằng trình duyệt: `file:///{str(html_report).replace(chr(92), '/')}`"
            )

        log_file = TEST_LOGS / "pytest.log"
        if log_file.exists():
            with st.expander("📜 Xem pytest.log (100 dòng cuối)"):
                lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
                tail  = "\n".join(lines[-100:])
                st.markdown(f'<div class="log-box">{tail}</div>', unsafe_allow_html=True)
