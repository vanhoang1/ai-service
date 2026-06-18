"""
dashboard_test/main.py — AI Service Dashboard entry point.

Run:
    streamlit run dashboard_test/main.py --server.port 8501
    # or from ai-service root:
    streamlit run dashboard_test/main.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# ── Windows UTF-8 ─────────────────────────────────────────────────────────────
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import streamlit as st

from dashboard_test.config import AI_API_URL, WORK_DIR, TEST_DIR, MAIL_IN, MAIL_OUT
from dashboard_test.services.health_client import check_startup_health
from dashboard_test.components.styles import BASE_CSS
import dashboard_test.tabs.mail_workspace     as _p_mail
import dashboard_test.tabs.email_investigation as _p_inv
import dashboard_test.tabs.test_center         as _p_test
import dashboard_test.tabs.system_health       as _p_health
import dashboard_test.tabs.architecture        as _p_arch
import dashboard_test.tabs.kb_management       as _p_kb
import dashboard_test.tabs.project_catalog     as _p_catalog


# ── Ensure work directories exist ─────────────────────────────────────────────
for _d in (MAIL_IN, MAIL_OUT, TEST_DIR / "reports", TEST_DIR / "logs"):
    _d.mkdir(parents=True, exist_ok=True)


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Service — Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(BASE_CSS, unsafe_allow_html=True)


# ── Startup health check (once per session) ────────────────────────────────────
if "startup_health" not in st.session_state:
    st.session_state["startup_health"] = check_startup_health()

health = st.session_state["startup_health"]
ai_ok  = health["ai_server"]["ok"]

if not ai_ok:
    st.warning(
        f"⚠️ **AI Service không phản hồi** tại `{AI_API_URL}`  \n"
        "Các tính năng gửi email, workflow viewer và chat sẽ không hoạt động.  \n"
        "Khởi động AI Service: `uvicorn app:app --port 8000 --reload`"
    )


# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🤖 AI Service — Multi-Agent Dashboard")
st.caption(f"AI Service: `{AI_API_URL}` · Work: `{WORK_DIR}` · Test: `{TEST_DIR}`")


# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📨  Mail Workspace",
    "🔍  Email Investigation",
    "🧪  AI Testing Center",
    "🔌  System Health  &  Provider",
    "🏛️  Architecture Analysis",
    "📚  Knowledge Base",
    "📂  Project Catalog",
])

with tab1:
    _p_mail.render()

with tab2:
    _p_inv.render()

with tab3:
    _p_test.render()

with tab4:
    _p_health.render()

with tab5:
    _p_arch.render()

with tab6:
    _p_kb.render()

with tab7:
    _p_catalog.render()


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
fcol1, fcol2, fcol3 = st.columns(3)
fcol1.caption(f"📁 `mail_in/` : `{MAIL_IN}`")
fcol2.caption(f"📁 `mail_out/`: `{MAIL_OUT}`")
fcol3.caption(f"📁 `D:\\Test`  : `{TEST_DIR}`")
