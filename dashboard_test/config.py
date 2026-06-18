"""
dashboard_test/config.py — All configuration for the Dashboard Test module.

Reads ONLY from D:\\Source\\ai-service\\.env (the AI Service env file).
Never reads from gift-shop or any other project.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ai-service root (one level up from this file's parent)
_AI_SERVICE_DIR = Path(__file__).parent.parent

ENV_PATH = _AI_SERVICE_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH, override=False)

# ── Work directories ──────────────────────────────────────────────────────────
WORK_DIR     = Path(os.getenv("WORK_DIR",  r"D:\Work"))
MAIL_IN      = WORK_DIR / "mail_in"
MAIL_OUT     = WORK_DIR / "mail_out"
TEST_DIR     = Path(os.getenv("TEST_DIR",  r"D:\Test"))
TEST_REPORTS = TEST_DIR / "reports"
TEST_LOGS    = TEST_DIR / "logs"

# ── Service URLs ──────────────────────────────────────────────────────────────
AI_API_URL         = os.getenv("AI_API_URL") or os.getenv("AI_SERVER_URL", "http://localhost:8000")
OLLAMA_URL         = (
    os.getenv("OLLAMA_API_BASE") or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"
)
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

# Keep CHAT_SERVER as alias for compatibility within this module
CHAT_SERVER = AI_API_URL

# ── Dashboard server (Streamlit) ──────────────────────────────────────────────
DASHBOARD_HOST = os.getenv("DASHBOARD_HOST", "0.0.0.0")
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8501"))

# ── LLM defaults (read from env, not hardcoded) ───────────────────────────────
LLM_INTAKE_PROVIDER  = os.getenv("LLM_INTAKE_PROVIDER",  "ollama")
LLM_INTAKE_MODEL     = os.getenv("LLM_INTAKE_MODEL",     "hermes3:8b")
LLM_EXPERT_PROVIDER  = os.getenv("LLM_EXPERT_PROVIDER",  "ollama")
LLM_EXPERT_MODEL     = os.getenv("LLM_EXPERT_MODEL",     "qwen2.5:7b")

# ── Provider → model list ─────────────────────────────────────────────────────
PROVIDER_MODELS: dict[str, list[str]] = {
    "ollama":    ["hermes3:8b", "qwen2.5:7b", "llama3.2:3b", "mistral:7b", "phi3:mini"],
    "openai":    ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
    "anthropic": ["claude-haiku-4-5-20251001", "claude-sonnet-4-6", "claude-opus-4-8"],
}

# ── Ensure directories exist ──────────────────────────────────────────────────
def ensure_dirs() -> None:
    for _d in (MAIL_IN, MAIL_OUT, TEST_REPORTS, TEST_LOGS):
        _d.mkdir(parents=True, exist_ok=True)
