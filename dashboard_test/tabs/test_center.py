"""
dashboard_test/tabs/test_center.py — AI Testing Center.

A comprehensive test management UI. Sub-tabs:
  Overview | Run Tests | Results & AI | KB & Retrieval | Performance | Workflow | History
"""
from __future__ import annotations

import html
import json
import queue
import time
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from dashboard_test.config import AI_API_URL, TEST_REPORTS, TEST_LOGS
from dashboard_test.components.styles import COLORS

# ── Constants ─────────────────────────────────────────────────────────────────
_C_PASS = "#22c55e"
_C_FAIL = "#ef4444"
_C_SKIP = "#f59e0b"
_C_RUN  = "#60a5fa"
_C_WARN = "#f97316"
_C_MUT  = "#64748b"
_C_PRP  = "#a855f7"

_ROOT       = Path(__file__).parent.parent.parent   # D:\Source\ai-service
_TESTS_DIR  = _ROOT / "tests"

_CATEGORY_MAP = {
    "Unit Tests":         "unit",
    "Integration Tests":  "integration",
    "Workflow Tests":     "workflow",
    "KB Tests":           "kb",
    "Retrieval Tests":    "retrieval",
    "Performance":        "performance",
    "Regression":         "regression",
}

_WORKFLOW_TEMPLATES = {
    "Feature Request": (
        "Subject: Add dark mode to POS\n\n"
        "We need a dark mode option in the POS system. "
        "Cashiers work in low-light environments and find the bright screen tiring."
    ),
    "Bug Report": (
        "Subject: Order total calculation wrong\n\n"
        "When applying a 10% discount to a cart with mixed tax items, "
        "the final total is $2.50 more than expected."
    ),
    "Support Request": (
        "Subject: Cannot process refunds\n\n"
        "Since yesterday's update, the Refund button is greyed out "
        "for orders older than 7 days. This is blocking our return desk."
    ),
}

_PERF_ENDPOINTS = [
    "/api/v1/health",
    "/api/v1/catalog",
    "/api/v1/catalog/statistics",
    "/kb-generator/status",
]


# =============================================================================
# STATE HELPERS
# =============================================================================

def _s(key: str, default=None) -> Any:
    return st.session_state.get(key, default)


def _ss(key: str, val: Any) -> None:
    st.session_state[key] = val


# =============================================================================
# PYTEST SERVICE IMPORT (graceful fallback)
# =============================================================================

try:
    import sys as _sys
    _sys.path.insert(0, str(_ROOT))
    from services.pytest_service import (
        discover_test_files, build_pytest_cmd, get_history_db,
        TestConfig, TestRun, parse_junit, JUNIT_XML,
        start_pytest_async, finalise_run, KNOWN_MARKERS,
    )
    _HAS_SERVICE = True
except Exception as _e:
    _HAS_SERVICE = False
    KNOWN_MARKERS = ["unit", "integration", "workflow", "kb",
                     "retrieval", "performance", "regression", "slow"]


# =============================================================================
# HTML COMPONENTS
# =============================================================================

def _stat_card(label: str, value: str, color: str = _C_RUN,
               sub: str = "", pct: Optional[float] = None) -> str:
    bar = ""
    if pct is not None:
        bar = (
            f'<div style="background:rgba(148,163,184,.15);border-radius:4px;'
            f'height:4px;margin-top:6px;overflow:hidden">'
            f'<div style="height:100%;width:{min(pct,100):.0f}%;'
            f'background:{color};border-radius:4px"></div></div>'
        )
    return (
        f'<div style="background:{color}12;border:1px solid {color}40;'
        f'border-radius:10px;padding:14px 16px;text-align:center;'
        f'border-top:3px solid {color}">'
        f'  <div style="color:{color};font-size:28px;font-weight:900;'
        f'              font-family:monospace;letter-spacing:-1px">{value}</div>'
        f'  <div style="color:#94a3b8;font-size:10px;text-transform:uppercase;'
        f'              letter-spacing:.08em;margin-top:4px">{label}</div>'
        f'  {f"<div style=color:#64748b;font-size:10px>{sub}</div>" if sub else ""}'
        f'  {bar}'
        f'</div>'
    )


def _badge(text: str, color: str) -> str:
    return (
        f'<span style="background:{color}20;border:1px solid {color}50;'
        f'color:{color};padding:2px 10px;border-radius:12px;'
        f'font-size:11px;font-weight:600;font-family:monospace">{text}</span>'
    )


def _status_badge(status: str) -> str:
    cfg = {
        "passed":  (_C_PASS, "PASSED"),
        "failed":  (_C_FAIL, "FAILED"),
        "error":   (_C_WARN, "ERROR"),
        "running": (_C_RUN,  "RUNNING"),
        "stopped": (_C_MUT,  "STOPPED"),
    }
    color, label = cfg.get(status, (_C_MUT, status.upper()))
    return _badge(label, color)


def _colorize_line(line: str) -> str:
    ln = html.escape(line)
    if " PASSED" in ln:
        return f'<span style="color:{_C_PASS}">{ln}</span>'
    if " FAILED" in ln or ln.startswith("FAILED "):
        return f'<span style="color:{_C_FAIL};font-weight:bold">{ln}</span>'
    if " ERROR" in ln or ln.startswith("ERROR "):
        return f'<span style="color:{_C_WARN}">{ln}</span>'
    if " SKIPPED" in ln or " XFAIL" in ln or " XPASS" in ln:
        return f'<span style="color:{_C_SKIP}">{ln}</span>'
    if "=====" in ln or "-----" in ln:
        return f'<span style="color:{_C_RUN};font-weight:600">{ln}</span>'
    if ln.startswith(("E   ", ">   ")):
        return f'<span style="color:{_C_FAIL}">{ln}</span>'
    if "passed" in ln.lower() and ("failed" not in ln.lower() or "0 failed" in ln.lower()):
        return f'<span style="color:{_C_PASS}">{ln}</span>'
    return ln


def _console_html(lines: list[str], max_lines: int = 200) -> str:
    visible = lines[-max_lines:] if len(lines) > max_lines else lines
    colored = "\n".join(_colorize_line(l) for l in visible)
    return (
        f'<div style="background:rgba(0,0,0,.45);border:1px solid rgba(148,163,184,.18);'
        f'border-radius:8px;padding:12px;font-family:monospace;font-size:12px;'
        f'max-height:420px;overflow-y:auto;white-space:pre-wrap;'
        f'color:#e2e8f0;line-height:1.5">{colored}</div>'
    )


def _duration_fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# =============================================================================
# SUMMARY HEADER  (reads from last run in history + JUnit XML)
# =============================================================================

def _render_summary_header() -> None:
    last: dict = {}
    if _HAS_SERVICE:
        db = get_history_db()
        last = db.last_run() or {}

    stats, _ = parse_junit() if _HAS_SERVICE else ({}, [])
    if not last and stats:
        last = {"total": stats.get("total", 0), "passed": stats.get("passed", 0),
                "failed": stats.get("failed", 0), "skipped": stats.get("skipped", 0),
                "duration": stats.get("time", 0), "status": "unknown", "coverage": None}

    total   = last.get("total",   _s("_tc_total", 0))
    passed  = last.get("passed",  _s("_tc_passed", 0))
    failed  = last.get("failed",  _s("_tc_failed", 0))
    skipped = last.get("skipped", _s("_tc_skipped", 0))
    dur     = last.get("duration", 0.0)
    cov     = last.get("coverage")
    status  = last.get("status", "—")

    health_pct = round(passed / total * 100, 0) if total > 0 else 100.0
    cov_str    = f"{cov:.0f}%" if cov is not None else "—"

    running = bool(_s("_tc_running"))
    if running:
        status_html = _badge("⚙ RUNNING", _C_RUN)
    else:
        color = _C_PASS if status == "passed" else (_C_FAIL if status == "failed" else _C_MUT)
        status_html = _badge(status.upper(), color) if status != "—" else ""

    st.markdown(
        f'<div style="background:#0f172a;border:1px solid #1e3a5f;border-left:4px solid {_C_RUN};'
        f'border-radius:10px;padding:14px 20px;margin-bottom:16px">'
        f'  <div style="display:flex;justify-content:space-between;align-items:center">'
        f'    <div>'
        f'      <span style="color:{_C_RUN};font-size:10px;font-family:monospace;'
        f'                   text-transform:uppercase;letter-spacing:.08em">AI TESTING CENTER</span>'
        f'      <div style="color:#f1f5f9;font-size:18px;font-weight:700;margin-top:2px">'
        f'        Test Suite — {_ROOT.name}</div>'
        f'    </div>'
        f'    <div style="text-align:right">'
        f'      {status_html}'
        f'      <div style="color:#475569;font-size:10px;margin-top:4px">'
        f'        tests: <code style="color:#94a3b8">{_TESTS_DIR}</code></div>'
        f'    </div>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(6)
    cards = [
        ("Total",    str(total),                _C_RUN,  ""),
        ("Passed",   str(passed),               _C_PASS, ""),
        ("Failed",   str(failed),               _C_FAIL  if failed else _C_PASS, ""),
        ("Skipped",  str(skipped),              _C_SKIP  if skipped else _C_MUT, ""),
        ("Duration", _duration_fmt(dur),        _C_PRP,  ""),
        ("Health",   f"{health_pct:.0f}%",      _C_PASS  if health_pct >= 80 else _C_FAIL,
         "", health_pct),
    ]
    for col, (lbl, val, clr, sub, *extra) in zip(cols, cards):
        pct = extra[0] if extra else None
        with col:
            st.markdown(_stat_card(lbl, val, clr, sub, pct), unsafe_allow_html=True)

    if total > 0:
        bar_pct = (passed / total) if total else 0
        st.progress(bar_pct, text=f"{passed}/{total} tests passing ({health_pct:.0f}%)")


# =============================================================================
# TAB 1 — OVERVIEW
# =============================================================================

def _tab_overview() -> None:
    st.markdown("### 📊 Last Run Summary")

    if not _HAS_SERVICE:
        st.error("pytest service unavailable — check that `services/pytest_service.py` is on path.")
        return

    db = get_history_db()
    runs = db.list_runs(limit=8)

    if not runs:
        st.info("No test runs yet. Go to **Run Tests** to run your first suite.")
        return

    # Mini table
    header = "| Run | Time | Duration | Total | Passed | Failed | Status |"
    sep    = "|-----|------|----------|-------|--------|--------|--------|"
    rows   = [header, sep]
    for r in runs:
        ts  = time.strftime("%m-%d %H:%M", time.localtime(r["started"]))
        dur = _duration_fmt(r["duration"])
        st._col_st = r["status"]
        rows.append(
            f"| `{r['run_id'][:8]}` | {ts} | {dur} | "
            f"{r['total']} | ✅ {r['passed']} | ❌ {r['failed']} | {r['status'].upper()} |"
        )
    st.markdown("\n".join(rows))

    # Trend chart
    if len(runs) > 1:
        try:
            import plotly.graph_objects as go
            _runs = list(reversed(runs[:10]))
            fig = go.Figure()
            xs  = [time.strftime("%H:%M", time.localtime(r["started"])) for r in _runs]
            fig.add_trace(go.Bar(
                x=xs, y=[r["passed"]  for r in _runs],
                name="Passed", marker_color=_C_PASS, opacity=0.8))
            fig.add_trace(go.Bar(
                x=xs, y=[r["failed"]  for r in _runs],
                name="Failed", marker_color=_C_FAIL, opacity=0.8))
            fig.add_trace(go.Bar(
                x=xs, y=[r["skipped"] for r in _runs],
                name="Skipped", marker_color=_C_SKIP, opacity=0.8))
            fig.update_layout(
                barmode="stack", height=200, margin=dict(t=10, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#cdd9e5", legend=dict(orientation="h", y=-0.2),
                xaxis=dict(showgrid=False), yaxis=dict(showgrid=False),
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            pass


# =============================================================================
# TAB 2 — RUN TESTS
# =============================================================================

def _run_tests_with_config(config: TestConfig) -> None:
    if not _HAS_SERVICE:
        st.error("pytest service not available")
        return

    run_id, proc, out_q = start_pytest_async(config)
    _ss("_tc_run_id",    run_id)
    _ss("_tc_proc",      proc)
    _ss("_tc_queue",     out_q)
    _ss("_tc_output",    [])
    _ss("_tc_running",   True)
    _ss("_tc_started",   time.time())
    _ss("_tc_config",    config)
    st.rerun()


def _poll_running() -> None:
    """Called every rerun while a test is running — drains queue, updates output."""
    if not _s("_tc_running"):
        return
    q: queue.Queue    = _s("_tc_queue")
    lines: list[str]  = _s("_tc_output", [])
    done = False

    if q:
        try:
            for _ in range(300):    # drain up to 300 lines per cycle
                item = q.get_nowait()
                if item is None:
                    done = True
                    break
                lines.append(item)
        except Exception:
            pass

    _ss("_tc_output", lines)

    if done:
        proc    = _s("_tc_proc")
        config  = _s("_tc_config")
        started = _s("_tc_started", time.time())
        if proc and config:
            run = finalise_run(
                run_id       = _s("_tc_run_id", ""),
                started      = started,
                config       = config,
                output_lines = lines,
                proc         = proc,
            )
            _ss("_tc_last_run",  run)
            _ss("_tc_total",     run.total)
            _ss("_tc_passed",    run.passed)
            _ss("_tc_failed",    run.failed)
            _ss("_tc_skipped",   run.skipped)
        _ss("_tc_running", False)
        _ss("_tc_proc",    None)
    else:
        time.sleep(0.4)
        st.rerun()


def _tab_run_tests() -> None:
    running = bool(_s("_tc_running"))

    col_cfg, col_console = st.columns([1, 2], gap="large")

    with col_cfg:
        st.markdown("#### 🗂️ Test Categories")
        selected_cats = st.multiselect(
            "Select categories:",
            options=list(_CATEGORY_MAP.keys()),
            default=[],
            disabled=running,
            label_visibility="collapsed",
        )

        st.markdown("#### 🏷️ Markers")
        markers = st.multiselect(
            "Markers:",
            options=KNOWN_MARKERS,
            default=[m for c in selected_cats for m in [_CATEGORY_MAP[c]]],
            disabled=running,
            label_visibility="collapsed",
        )

        st.markdown("#### 📁 Test Explorer")

        if not _TESTS_DIR.exists():
            st.warning(f"No tests dir found at `{_TESTS_DIR}`")
            selected_files: list[str] = []
        else:
            if not _HAS_SERVICE:
                selected_files = []
            else:
                tree = discover_test_files(_TESTS_DIR)
                selected_files = []
                if tree:
                    for folder, paths in tree.items():
                        folder_label = f"📁 {folder}" if folder != "(root)" else "📁 tests/"
                        with st.expander(folder_label, expanded=True):
                            for p in paths:
                                rel = str(p.relative_to(_TESTS_DIR))
                                if st.checkbox(p.name, key=f"_file_{rel}", disabled=running):
                                    selected_files.append(str(p))
                else:
                    st.info(f"No test files found in `{_TESTS_DIR}`")

        st.markdown("---")
        st.markdown("#### ⚙️ Options")
        verbose  = st.checkbox("Verbose (-v)", value=True,  disabled=running)
        failfast = st.checkbox("Stop on first failure (-x)", value=False, disabled=running)
        coverage = st.checkbox("Coverage (--cov)", value=False, disabled=running)

        st.markdown("---")
        run_col1, run_col2 = st.columns(2)
        with run_col1:
            run_all = st.button(
                "🚀 Run All", type="primary",
                use_container_width=True, disabled=running,
            )
            run_sel = st.button(
                "✅ Run Selected", use_container_width=True,
                disabled=running or not selected_files,
            )
        with run_col2:
            run_fail = st.button(
                "🔁 Run Failed", use_container_width=True,
                disabled=running or not (_HAS_SERVICE and get_history_db().last_failed_nodeids()),
            )
            stop_btn = st.button(
                "🛑 Stop", type="secondary",
                use_container_width=True, disabled=not running,
            )

        if stop_btn and _s("_tc_proc"):
            proc = _s("_tc_proc")
            try:
                proc.kill()
            except Exception:
                pass
            _ss("_tc_running", False)
            _ss("_tc_proc",    None)
            st.warning("Test run stopped.")
            st.rerun()

        cfg_base = TestConfig(
            markers   = markers,
            verbose   = verbose,
            fail_fast = failfast,
            coverage  = coverage,
        ) if _HAS_SERVICE else None

        if run_all and cfg_base is not None:
            _run_tests_with_config(cfg_base)

        if run_sel and cfg_base is not None:
            cfg_sel = TestConfig(
                markers   = markers, files=selected_files,
                verbose   = verbose, fail_fast=failfast, coverage=coverage,
            )
            _run_tests_with_config(cfg_sel)

        if run_fail and _HAS_SERVICE:
            failed_ids = get_history_db().last_failed_nodeids()
            if failed_ids:
                cfg_fail = TestConfig(
                    extra_args = failed_ids,
                    verbose    = verbose,
                )
                _run_tests_with_config(cfg_fail)

    with col_console:
        st.markdown("#### 💻 Live Console")

        if running:
            _poll_running()    # drain queue + potentially rerun

        output_lines = _s("_tc_output", [])
        last_run: Optional[TestRun] = _s("_tc_last_run")

        if running:
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:8px">'
                f'{_badge("⚙ RUNNING", _C_RUN)}'
                f'<span style="color:#64748b;font-size:12px">'
                f'{len(output_lines)} lines captured…</span></div>',
                unsafe_allow_html=True,
            )
        elif last_run:
            badge   = _status_badge(last_run.status)
            summary = (f"  {last_run.total} tests  "
                       f"✅ {last_run.passed}  ❌ {last_run.failed}  "
                       f"⏭ {last_run.skipped}  ⏱ {last_run.duration_fmt()}")
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:8px">'
                f'{badge}<span style="color:#94a3b8;font-size:12px">{summary}</span></div>',
                unsafe_allow_html=True,
            )

        if output_lines:
            st.markdown(_console_html(output_lines), unsafe_allow_html=True)
        else:
            st.markdown(
                '<div style="color:#475569;font-family:monospace;font-size:12px;'
                'background:rgba(0,0,0,.3);border:1px dashed rgba(148,163,184,.2);'
                'border-radius:8px;padding:24px;text-align:center">'
                '▶ Output will appear here when tests run</div>',
                unsafe_allow_html=True,
            )

        # Quick result metrics if last run exists
        if last_run and not running:
            st.markdown("---")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total",   last_run.total)
            m2.metric("Passed",  last_run.passed,  delta=None)
            m3.metric("Failed",  last_run.failed,  delta=None)
            m4.metric("Skipped", last_run.skipped)

            html_report = TEST_REPORTS / "report.html"
            if html_report.exists():
                report_url = f"file:///{str(html_report).replace(chr(92), '/')}"
                st.markdown(
                    f'<a href="{report_url}" target="_blank" '
                    f'style="color:{_C_RUN};font-size:12px">📄 Open HTML report</a>',
                    unsafe_allow_html=True,
                )


# =============================================================================
# TAB 3 — RESULTS & AI ANALYSIS
# =============================================================================

def _tab_results_ai() -> None:
    last_run: Optional[TestRun] = _s("_tc_last_run")

    if last_run is None and _HAS_SERVICE:
        # Try loading from history
        db   = get_history_db()
        data = db.last_run()
        if data:
            failures_raw = json.loads(data.get("failures") or "[]")
            from services.pytest_service import FailureInfo as _FI
            failures = [_FI(**f) for f in failures_raw]
            last_run = TestRun(
                run_id   = data["run_id"],
                started  = data["started"],
                total    = data["total"], passed  = data["passed"],
                failed   = data["failed"], skipped = data["skipped"],
                duration = data["duration"], status = data["status"],
                output   = data.get("output", ""),
                failures = failures,
            )

    if last_run is None:
        st.info("No test results yet. Run tests first.")
        return

    # Status banner
    badge  = _status_badge(last_run.status)
    passes = f"✅ {last_run.passed} passed  ❌ {last_run.failed} failed  ⏭ {last_run.skipped} skipped"
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:12px;margin-bottom:16px">'
        f'{badge}<span style="color:#94a3b8;font-size:13px">{passes}</span></div>',
        unsafe_allow_html=True,
    )

    if not last_run.failures:
        st.success("All tests passed! No failures to display.")
        return

    st.markdown(f"### ❌ Failed Tests ({len(last_run.failures)})")

    for i, fail in enumerate(last_run.failures):
        with st.expander(f"❌ {fail.name}", expanded=(i == 0)):
            c1, c2 = st.columns([3, 1])
            with c1:
                if fail.message:
                    st.markdown(
                        f'<div style="background:#ef444415;border:1px solid #ef444440;'
                        f'border-radius:6px;padding:8px 12px;font-family:monospace;'
                        f'font-size:12px;color:#fca5a5;margin-bottom:8px">'
                        f'{html.escape(fail.message[:300])}</div>',
                        unsafe_allow_html=True,
                    )
            with c2:
                st.markdown(
                    f'<div style="text-align:right">'
                    f'{_badge(f"{fail.duration:.2f}s", _C_MUT)}</div>',
                    unsafe_allow_html=True,
                )

            if fail.traceback:
                with st.expander("📋 Traceback"):
                    st.code(fail.traceback, language="python")

            if fail.stdout:
                with st.expander("📤 Captured Output"):
                    st.code(fail.stdout)

            # ── Ask AI ────────────────────────────────────────────────────────
            ai_key  = f"_tc_ai_{fail.name}"
            ai_data = _s(ai_key)

            col_ai, col_copy = st.columns([3, 1])
            with col_ai:
                if st.button(f"🤖 Ask AI — Analyze Failure", key=f"_ask_{i}",
                             use_container_width=True):
                    with st.spinner("Calling AI…"):
                        from dashboard_test.services.test_client import analyze_failure
                        result = analyze_failure(
                            test_name       = fail.name,
                            failure_message = fail.message,
                            traceback       = fail.traceback,
                            stdout          = fail.stdout,
                        )
                    _ss(ai_key, result)
                    st.rerun()

            with col_copy:
                if st.button("📋 Copy", key=f"_copy_{i}"):
                    st.write(f"`{fail.name}` — {fail.message}")

            if ai_data:
                _render_ai_analysis_card(ai_data)


def _render_ai_analysis_card(data: dict) -> None:
    if data.get("_error") or not data.get("ok", True):
        err = data.get("_error") or data.get("error", "unknown")
        if "connection_refused" in str(err):
            st.warning("AI service not running. Start it with `uvicorn app:app --port 8000`")
        else:
            st.error(f"Analysis failed: {err}")
        return

    root_cause   = data.get("root_cause",   "—")
    possible_fix = data.get("possible_fix", "—")
    rel_files    = data.get("related_files", [])
    confidence   = data.get("confidence",   0)
    category     = data.get("category",     "other")
    conf_color   = _C_PASS if confidence >= 70 else (_C_WARN if confidence >= 40 else _C_FAIL)

    st.markdown(
        f'<div style="background:#0f172a;border:1px solid #1e3a5f;'
        f'border-left:3px solid {_C_PRP};border-radius:8px;'
        f'padding:14px 16px;margin-top:8px">'
        f'  <div style="display:flex;justify-content:space-between;'
        f'              align-items:center;margin-bottom:10px">'
        f'    <span style="color:{_C_PRP};font-size:12px;font-weight:700">🤖 AI Analysis</span>'
        f'    <div style="display:flex;gap:6px">'
        f'      {_badge(category, _C_PRP)}'
        f'      {_badge(f"confidence {confidence}%", conf_color)}'
        f'    </div>'
        f'  </div>'
        f'  <div style="color:#94a3b8;font-size:11px;margin-bottom:4px">Root Cause</div>'
        f'  <div style="color:#e2e8f0;font-size:13px;margin-bottom:10px">{html.escape(root_cause)}</div>'
        f'  <div style="color:#94a3b8;font-size:11px;margin-bottom:4px">Possible Fix</div>'
        f'  <div style="color:#22c55e;font-size:13px;margin-bottom:10px">{html.escape(possible_fix)}</div>'
        + (
            f'  <div style="color:#94a3b8;font-size:11px;margin-bottom:4px">Related Files</div>'
            f'  <div style="font-family:monospace;font-size:11px;color:#60a5fa">'
            + "  ".join(f'<code>{html.escape(f)}</code>' for f in rel_files)
            + '</div>'
            if rel_files else ""
        ) +
        f'</div>',
        unsafe_allow_html=True,
    )


# =============================================================================
# TAB 4 — KB & RETRIEVAL
# =============================================================================

def _tab_kb_retrieval() -> None:
    kb_tab, ret_tab = st.tabs(["📚 KB Health", "🔍 Retrieval Test"])

    with kb_tab:
        st.markdown("#### Knowledge Base Health")
        col_check, col_rebuild = st.columns([2, 1])
        with col_check:
            if st.button("🔎 Check KB Health", use_container_width=True):
                with st.spinner("Checking collections…"):
                    from dashboard_test.services.test_client import kb_health
                    result = kb_health()
                _ss("_tc_kb_health", result)

        with col_rebuild:
            st.link_button("📚 Go to KB Tab →", "/", use_container_width=True)

        kb_data = _s("_tc_kb_health")
        if kb_data:
            if kb_data.get("_error"):
                st.error(f"Cannot reach AI service: {kb_data['_error']}")
            else:
                ok    = kb_data.get("ok", False)
                total = kb_data.get("total_vectors", 0)
                cols  = kb_data.get("collections", {})

                st.markdown(
                    f'{_badge("HEALTHY", _C_PASS) if ok else _badge("DEGRADED", _C_FAIL)}'
                    f'  <span style="color:#94a3b8;font-size:12px">'
                    f'  Total vectors: <b style="color:#f1f5f9">{total:,}</b></span>',
                    unsafe_allow_html=True,
                )
                st.markdown("")

                for col_name, info in cols.items():
                    cnt   = info.get("count", 0)
                    c_ok  = info.get("ok", False)
                    color = _C_PASS if c_ok else _C_FAIL
                    st.markdown(
                        f'<div style="display:flex;align-items:center;gap:10px;'
                        f'padding:8px 12px;background:{color}10;border:1px solid {color}30;'
                        f'border-radius:6px;margin-bottom:6px">'
                        f'  {_badge("OK" if c_ok else "FAIL", color)}'
                        f'  <span style="color:#e2e8f0;font-size:13px;flex:1">'
                        f'  <b>{col_name}</b></span>'
                        f'  <span style="color:#64748b;font-family:monospace;font-size:12px">'
                        f'  {cnt:,} vectors</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                # KB Generator status
                try:
                    import requests as _req
                    r = _req.get(f"{AI_API_URL}/kb-generator/status", timeout=5)
                    if r.ok:
                        s = r.json()
                        st.markdown("---")
                        st.markdown(
                            f'**KB Generator:** `{s.get("phase","—")}` — '
                            f'`{s.get("fingerprints",0)}` fingerprints — '
                            f'initialized: `{s.get("initialized","—")}`'
                        )
                except Exception:
                    pass

    with ret_tab:
        st.markdown("#### Retrieval Quality Test")
        query      = st.text_input("Query", placeholder="How does OrderService handle payments?")
        col_q, col_c, col_k = st.columns([3, 1, 1])
        with col_c:
            collection = st.selectbox("Collection", ["technical", "business", "source_code"])
        with col_k:
            top_k = st.number_input("Top K", min_value=1, max_value=20, value=5)

        if st.button("🔍 Run Retrieval Test", disabled=not query):
            with st.spinner("Searching…"):
                from dashboard_test.services.test_client import test_retrieval
                result = test_retrieval(query, collection, top_k)
            _ss("_tc_retrieval", result)

        ret = _s("_tc_retrieval")
        if ret:
            if ret.get("_error"):
                st.error(f"Error: {ret['_error']}")
            else:
                lat = ret.get("latency_ms", 0)
                cnt = ret.get("count", 0)
                st.markdown(
                    f'{_badge(f"{cnt} results", _C_RUN)}  '
                    f'{_badge(f"{lat:.0f}ms", _C_PRP)}',
                    unsafe_allow_html=True,
                )
                st.markdown("")
                for j, chunk in enumerate(ret.get("results", [])[:10]):
                    score  = chunk.get("score", chunk.get("distance", 0))
                    meta   = chunk.get("metadata", {})
                    source = meta.get("source_file", meta.get("module", "—"))
                    text   = (chunk.get("document", chunk.get("content", ""))[:300])
                    with st.expander(f"#{j+1}  score={score:.4f}  |  {Path(str(source)).name}"):
                        st.markdown(f'`source:` {source}')
                        st.markdown(f'`collection:` {meta.get("collection","—")}')
                        st.text(text)


# =============================================================================
# TAB 5 — PERFORMANCE
# =============================================================================

def _tab_performance() -> None:
    st.markdown("#### ⚡ HTTP Latency Benchmark")
    st.caption("Measures sequential request latency against the AI Service endpoints.")

    col_e, col_n = st.columns([3, 1])
    with col_e:
        endpoint = st.selectbox("Endpoint", options=_PERF_ENDPOINTS,
                                index=0, key="_perf_ep")
    with col_n:
        n_req = st.select_slider("Requests", options=[5, 10, 20, 50, 100], value=20)

    run_perf = st.button("▶ Run Benchmark", type="primary", use_container_width=True)
    if run_perf:
        with st.spinner(f"Running {n_req} requests to {endpoint}…"):
            from dashboard_test.services.test_client import run_benchmark
            result = run_benchmark(endpoint=endpoint, requests_count=n_req)
        _ss("_tc_perf", result)

    perf = _s("_tc_perf")
    if perf:
        if perf.get("_error") or not perf.get("ok"):
            st.error(f"Benchmark failed: {perf.get('_error') or perf.get('error')}")
            return

        avg = perf.get("avg_ms", 0)
        p95 = perf.get("p95_ms", 0)
        p99 = perf.get("p99_ms", 0)
        thr = perf.get("throughput_rps", 0)
        err = perf.get("errors", 0)
        ok  = perf.get("completed", 0)

        color = _C_PASS if avg < 200 else (_C_WARN if avg < 1000 else _C_FAIL)

        st.markdown("---")
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("Avg",    f"{avg:.0f} ms")
        mc2.metric("P50",    f"{perf.get('p50_ms',0):.0f} ms")
        mc3.metric("P95",    f"{p95:.0f} ms")
        mc4.metric("P99",    f"{p99:.0f} ms")
        mc5.metric("RPS",    f"{thr:.1f}")

        st.markdown(
            f'{_badge(f"{ok}/{n_req} OK", _C_PASS)}'
            f'{("  " + _badge(f"{err} errors", _C_FAIL)) if err else ""}'
            f'  <span style="color:#64748b;font-size:12px">  →  {endpoint}</span>',
            unsafe_allow_html=True,
        )

        # Bar chart of latency distribution (try plotly)
        try:
            import plotly.graph_objects as go
            metrics = ["Min", "Avg", "P50", "P95", "P99", "Max"]
            values  = [perf.get("min_ms",0), avg, perf.get("p50_ms",0), p95, p99, perf.get("max_ms",0)]
            colors  = [_C_PASS if v < 200 else (_C_WARN if v < 1000 else _C_FAIL) for v in values]
            fig = go.Figure(go.Bar(x=metrics, y=values, marker_color=colors, opacity=0.85))
            fig.update_layout(
                height=200, margin=dict(t=10, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,.2)",
                font_color="#cdd9e5", yaxis_title="ms",
                xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#1e293b"),
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            pass


# =============================================================================
# TAB 6 — WORKFLOW TEST
# =============================================================================

def _tab_workflow() -> None:
    st.markdown("#### 🔄 AI Pipeline Test")
    st.caption(
        "Send a test email through the full ADMIN_EMAIL pipeline "
        "(Classifier → Analyst → Reviewer)."
    )

    template = st.selectbox("Load template:", ["(custom)"] + list(_WORKFLOW_TEMPLATES.keys()))
    default_body = ""
    if template != "(custom)":
        default_body = _WORKFLOW_TEMPLATES[template]

    body     = st.text_area("Email body", value=default_body, height=120)
    subject  = st.text_input("Subject", value=template if template != "(custom)" else "")
    col_cat, col_run = st.columns([2, 1])
    with col_cat:
        email_cat = st.selectbox(
            "Force category (optional)",
            ["(auto)", "feature_request", "bug_report",
             "support_request", "business_request"],
        )
    with col_run:
        run_wf = st.button("🚀 Run Workflow", type="primary",
                           use_container_width=True, disabled=not body.strip())

    if run_wf and body.strip():
        with st.spinner("Running AI pipeline… (may take 20–60s)"):
            from dashboard_test.services.test_client import run_workflow_test
            result = run_workflow_test(
                email_body     = body,
                subject        = subject or "Test",
                email_category = None if email_cat == "(auto)" else email_cat,
            )
        _ss("_tc_workflow", result)

    wf = _s("_tc_workflow")
    if wf:
        if wf.get("_error") or not wf.get("ok"):
            err = wf.get("_error") or wf.get("error", "unknown")
            if "connection_refused" in str(err):
                st.error("AI service not running — start with `uvicorn app:app --port 8000`")
            else:
                st.error(f"Pipeline failed: {err}")
            return

        cat     = wf.get("email_category", "—")
        scope   = wf.get("scope_status",   "—")
        score   = wf.get("global_score")
        elapsed = wf.get("elapsed_s", 0)
        report  = wf.get("final_report", "")

        scope_color = _C_PASS if scope == "IN_SCOPE" else (_C_WARN if scope == "PARTIAL" else _C_FAIL)
        score_color = _C_PASS if (score or 0) >= 80 else (_C_WARN if (score or 0) >= 60 else _C_FAIL)

        st.markdown(
            f'<div style="display:flex;gap:8px;margin-bottom:12px">'
            f'  {_badge(cat.upper().replace("_", " "), _C_RUN)}'
            f'  {_badge(scope, scope_color)}'
            f'  {_badge(f"score {score}/100", score_color) if score else ""}'
            f'  {_badge(f"{elapsed:.1f}s", _C_MUT)}'
            f'</div>',
            unsafe_allow_html=True,
        )
        if report:
            with st.expander("📄 Final Report", expanded=True):
                st.markdown(report)


# =============================================================================
# TAB 7 — HISTORY
# =============================================================================

def _tab_history() -> None:
    if not _HAS_SERVICE:
        st.info("Service unavailable.")
        return

    db   = get_history_db()
    runs = db.list_runs(limit=30)

    if not runs:
        st.info("No test history yet.")
        return

    col_h, col_cmp = st.columns([3, 2], gap="large")

    with col_h:
        st.markdown("#### 🕐 Run History")
        for r in runs:
            ts      = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["started"]))
            dur     = _duration_fmt(r["duration"])
            status  = r["status"]
            scolor  = _C_PASS if status == "passed" else (_C_FAIL if status == "failed" else _C_WARN)
            markers = ", ".join(json.loads(r.get("markers") or "[]")) or "all"
            total   = r["total"]
            passed  = r["passed"]
            failed  = r["failed"]

            with st.expander(
                f"{_badge(status.upper(), scolor)} {ts}  —  "
                f"{total} tests  ✅{passed} ❌{failed}  ⏱{dur}",
                expanded=False,
            ):
                st.markdown(
                    f'- **Run ID:** `{r["run_id"]}`\n'
                    f'- **Markers:** `{markers}`\n'
                    f'- **Skipped:** {r["skipped"]}\n'
                    f'- **Exit code:** {r["exit_code"]}\n'
                    f'- **Coverage:** {r.get("coverage") or "—"}'
                )
                col_exp, col_del = st.columns([3, 1])
                with col_exp:
                    if st.button("📋 View Output", key=f"_view_{r['run_id']}"):
                        _ss("_tc_view_run", r["run_id"])
                with col_del:
                    if st.button("🗑️ Delete", key=f"_del_{r['run_id']}"):
                        db.delete_run(r["run_id"])
                        st.rerun()

        view_id = _s("_tc_view_run")
        if view_id:
            run_data = db.get_run(view_id)
            if run_data:
                st.markdown("---")
                st.markdown(f"**Output for run `{view_id[:8]}`:**")
                out_lines = (run_data.get("output") or "").split("\n")
                st.markdown(_console_html(out_lines), unsafe_allow_html=True)

    with col_cmp:
        st.markdown("#### 🔀 Compare Runs")
        if len(runs) < 2:
            st.info("Need at least 2 runs to compare.")
        else:
            run_ids  = [r["run_id"][:8] for r in runs]
            id_a     = st.selectbox("Run A (newer)", run_ids, index=0, key="_cmp_a")
            id_b     = st.selectbox("Run B (older)", run_ids, index=1, key="_cmp_b")

            if st.button("🔀 Compare", use_container_width=True):
                ra = next((r for r in runs if r["run_id"].startswith(id_a)), None)
                rb = next((r for r in runs if r["run_id"].startswith(id_b)), None)
                if ra and rb:
                    _ss("_tc_cmp", (ra, rb))

            cmp = _s("_tc_cmp")
            if cmp:
                ra, rb = cmp
                for field_name, label, clr_up, clr_dn in [
                    ("passed",   "Passed",   _C_PASS, _C_FAIL),
                    ("failed",   "Failed",   _C_FAIL, _C_PASS),
                    ("skipped",  "Skipped",  _C_MUT,  _C_MUT),
                    ("total",    "Total",    _C_RUN,  _C_RUN),
                    ("duration", "Duration", _C_PRP,  _C_PRP),
                ]:
                    va = ra.get(field_name, 0)
                    vb = rb.get(field_name, 0)
                    diff = va - vb
                    if diff > 0:
                        delta_html = f'<span style="color:{clr_up}">+{diff:.1f}</span>'
                    elif diff < 0:
                        delta_html = f'<span style="color:{clr_dn}">{diff:.1f}</span>'
                    else:
                        delta_html = '<span style="color:#64748b">no change</span>'
                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;'
                        f'padding:4px 0;border-bottom:1px solid #1e293b">'
                        f'  <span style="color:#94a3b8;font-size:12px">{label}</span>'
                        f'  <span style="font-family:monospace;font-size:12px">'
                        f'  {va:.1f} {delta_html}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                # Coverage delta
                cov_a = ra.get("coverage")
                cov_b = rb.get("coverage")
                if cov_a is not None and cov_b is not None:
                    delta = cov_a - cov_b
                    dcol  = _C_PASS if delta >= 0 else _C_FAIL
                    st.markdown(
                        f'<div style="padding:4px 0">'
                        f'  <span style="color:#94a3b8;font-size:12px">Coverage</span>'
                        f'  <span style="float:right;font-family:monospace;font-size:12px">'
                        f'  {cov_a}% <span style="color:{dcol}">'
                        f'  {"+" if delta>=0 else ""}{delta:.1f}%</span></span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                # Export
                st.markdown("---")
                export_data = {
                    "run_a": {k: ra.get(k) for k in
                              ["run_id","started","total","passed","failed","status"]},
                    "run_b": {k: rb.get(k) for k in
                              ["run_id","started","total","passed","failed","status"]},
                }
                st.download_button(
                    "📥 Export Comparison (JSON)",
                    data=json.dumps(export_data, indent=2),
                    file_name="test_comparison.json",
                    mime="application/json",
                    use_container_width=True,
                )


# =============================================================================
# MAIN RENDER
# =============================================================================

def render() -> None:
    st.markdown("## 🧪 AI Testing Center")

    # Poll if a run is in progress (also updates summary header)
    if _s("_tc_running"):
        _poll_running()

    _render_summary_header()

    tabs = st.tabs([
        "📊 Overview",
        "🚀 Run Tests",
        "🔍 Results & AI",
        "📚 KB & Retrieval",
        "⚡ Performance",
        "🔄 Workflow",
        "🕐 History",
    ])

    with tabs[0]:
        _tab_overview()

    with tabs[1]:
        _tab_run_tests()

    with tabs[2]:
        _tab_results_ai()

    with tabs[3]:
        _tab_kb_retrieval()

    with tabs[4]:
        _tab_performance()

    with tabs[5]:
        _tab_workflow()

    with tabs[6]:
        _tab_history()
