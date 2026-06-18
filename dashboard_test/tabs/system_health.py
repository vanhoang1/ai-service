"""
pages/system_health.py — Tab 4: System Health & LLM Provider configuration.
"""
from __future__ import annotations

import streamlit as st

from dashboard_test.config import AI_API_URL, OLLAMA_URL, LANGSMITH_ENDPOINT
from dashboard_test.services.health_client import check_all_services, get_detailed_health, ping
from dashboard_test.services.ai_client import get_llm_config, reload_model_config, stream_chat


_PROVIDER_MODELS = {
    "ollama":    ["hermes3:8b", "qwen2.5:7b", "llama3.2:3b", "mistral:7b", "phi3:mini"],
    "openai":    ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
    "anthropic": ["claude-haiku-4-5-20251001", "claude-sonnet-4-6", "claude-opus-4-8"],
}


def render() -> None:
    st.subheader("🔌 Trạng thái Kết nối & Cấu hình Provider")

    top_left, top_right = st.columns([1, 1], gap="large")

    # ── Health Checks ────────────────────────────────────────────────────────
    with top_left:
        st.markdown("#### 🩺 Ping Dịch vụ")

        if st.button("🔄 Kiểm tra ngay", type="primary", use_container_width=True):
            st.session_state["health_checked"] = True

        if st.session_state.get("health_checked"):
            services_status = check_all_services()

            _name_map = {
                "ai_server":  "FastAPI AI Service",
                "ollama":     "Ollama API",
                "langsmith":  "LangSmith Endpoint",
                "chromadb":   "ChromaDB Vector DB",
            }

            for key, info in services_status.items():
                ok  = info["ok"]
                msg = info["msg"]
                url = info.get("url", "")
                badge = "🟢 Online" if ok else "🔴 Offline"
                name  = _name_map.get(key, key)
                col_a, col_b, col_c = st.columns([2, 1, 2])
                col_a.markdown(f"**{name}**")
                col_b.markdown(badge)
                col_c.markdown(f"`{msg}`" if not ok else f"`{url}` — {msg}")

        with st.expander("📊 Chi tiết /health endpoint"):
            health_data = get_detailed_health()
            if health_data:
                st.json(health_data)
            else:
                st.warning(f"Không lấy được /health từ `{AI_API_URL}`")

    # ── Provider Switcher ────────────────────────────────────────────────────
    with top_right:
        st.markdown("#### ⚙️ Cấu hình LLM Provider")

        llm_cfg = get_llm_config()
        intake_cfg = llm_cfg.get("intake", {})
        expert_cfg = llm_cfg.get("expert", {})

        import os
        current_intake_prov  = intake_cfg.get("provider") or os.getenv("LLM_INTAKE_PROVIDER",  "ollama")
        current_intake_model = intake_cfg.get("model")    or os.getenv("LLM_INTAKE_MODEL",  "hermes3:8b")
        current_expert_prov  = expert_cfg.get("provider") or os.getenv("LLM_EXPERT_PROVIDER",  "ollama")
        current_expert_model = expert_cfg.get("model")    or os.getenv("LLM_EXPERT_MODEL",  "qwen2.5:7b")

        st.markdown(
            f"**Cấu hình đang hoạt động:**  \n"
            f"Intake → `{current_intake_prov}/{current_intake_model}`  \n"
            f"Expert → `{current_expert_prov}/{current_expert_model}`"
        )

        st.markdown("---")
        st.markdown("**Thử nghiệm nhanh với provider khác:**")
        st.caption("Cấu hình bên dưới chỉ dùng cho nút Test bên dưới — không ảnh hưởng server đang chạy.")

        sel_provider  = st.selectbox("Provider:", list(_PROVIDER_MODELS.keys()), index=0, key="test_provider")
        sel_model     = st.selectbox("Model:", _PROVIDER_MODELS[sel_provider], key="test_model")
        test_question = st.text_input(
            "Câu hỏi test:",
            value="Làm thế nào để mở ca làm việc trên POS?",
            key="test_question",
        )

        test_btn = st.button("🧪 Gửi test chat tới server", use_container_width=True)

        if test_btn:
            if not test_question.strip():
                st.warning("Nhập câu hỏi test trước.")
            else:
                with st.spinner(f"Đang gọi /chat với {sel_provider}/{sel_model} …"):
                    collected = ""
                    for chunk in stream_chat(test_question):
                        if chunk.startswith("__error__:"):
                            err = chunk[10:]
                            if "connection_refused" in err:
                                st.error(f"Không kết nối được tới `{AI_API_URL}`.")
                            else:
                                st.error(f"Lỗi: {err}")
                            collected = ""
                            break
                        collected = chunk  # type: "response" returns full text
                    if collected:
                        st.markdown("**Phản hồi từ server:**")
                        st.markdown(
                            f'<div style="background:#1a2636;border-left:4px solid #3b82f6;'
                            f'padding:14px;border-radius:6px;line-height:1.7">{collected}</div>',
                            unsafe_allow_html=True,
                        )
                    elif not collected:
                        st.warning("Server không trả về response text.")

    # ── .env editor ──────────────────────────────────────────────────────────
    st.markdown("---")
    from dashboard_test.config import ENV_PATH
    with st.expander("📝 Cập nhật .env để đổi provider vĩnh viễn"):
        env_content = ""
        if ENV_PATH.exists():
            env_content = ENV_PATH.read_text(encoding="utf-8", errors="replace")
        new_env = st.text_area(
            f"Nội dung file `.env` ({ENV_PATH}):",
            value=env_content,
            height=300,
            key="env_editor",
        )
        save_col, info_col = st.columns([1, 3])
        if save_col.button("💾 Lưu .env", type="secondary"):
            ENV_PATH.write_text(new_env, encoding="utf-8")
            st.success(
                "✅ Đã lưu `.env`  \n"
                "Reload model config ngay: `POST /model-router/reload` hoặc restart server."
            )
        info_col.info(
            "Thay đổi `.env` có thể áp dụng ngay qua nút Reload bên dưới (không cần restart).  \n"
            "Hoặc restart server để chắc chắn."
        )
        if st.button("🔄 Reload model config (không restart)", key="reload_cfg"):
            result = reload_model_config()
            if result.get("_error"):
                st.error(f"Lỗi reload: {result['_error']}")
            else:
                st.success(f"✅ Đã reload: {result}")
