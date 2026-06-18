"""
llm_router.py — Dynamic Model Provider Router (Factory Pattern).

Toàn bộ AI Agents trong hệ thống gọi LLM qua LLMRouter, KHÔNG gọi trực tiếp
thư viện của provider nào. Chỉ cần sửa config.yaml (hoặc .env) là đổi model ngay.

Providers hỗ trợ:
  ollama   → ChatOllama  (local, không cần API key)
  openai   → ChatOpenAI  (cần OPENAI_API_KEY)
  anthropic→ ChatAnthropic (cần ANTHROPIC_API_KEY)
  gemini   → ChatGoogleGenerativeAI (cần GOOGLE_API_KEY)

Thứ tự ưu tiên đọc config:
  1. config.yaml  (nếu tồn tại)
  2. .env biến    (fallback)
  3. Giá trị mặc định (Ollama local)

Sử dụng:
    from llm_router import LLMRouter

    # Trong intake agent:
    llm = LLMRouter.get("intake")

    # Trong expert agents:
    llm = LLMRouter.get("expert")

    # Embedding model:
    embeddings = LLMRouter.get_embedding_model()

    # Xem cấu hình đang dùng:
    config = LLMRouter.get_active_config()
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import APIRouter

load_dotenv(Path(__file__).parent / ".env")

logger = logging.getLogger("llm_router")

_CONFIG_YAML = Path(__file__).parent / "config.yaml"

# Giá trị mặc định — dùng khi không có config.yaml và không có .env
_DEFAULTS: dict[str, dict] = {
    "intake": {
        "provider":    "ollama",
        "model":       "hermes3:8b",
        "temperature": 0.0,
        "format":      "json",
    },
    "expert": {
        "provider":    "ollama",
        "model":       "qwen2.5:7b",
        "temperature": 0.2,
    },
    "embedding": {
        "provider": "ollama",
        "model":    "bge-m3",
    },
}


# =============================================================================
# LLM ROUTER
# =============================================================================

class LLMRouter:
    """
    Factory Pattern cho LLM clients.

    Đọc config từ config.yaml hoặc .env, trả về đúng LangChain chat model.
    Cache config trong bộ nhớ; gọi LLMRouter.reload() để đọc lại từ file.
    """

    _config_cache: Optional[dict] = None
    _lock = threading.Lock()

    # ── Config loading ────────────────────────────────────────────────────────

    @classmethod
    def _load_config(cls) -> dict:
        with cls._lock:
            if cls._config_cache is not None:
                return cls._config_cache
            cls._config_cache = cls._read_config()
            return cls._config_cache

    @classmethod
    def _read_config(cls) -> dict:
        # Ưu tiên 1: config.yaml
        if _CONFIG_YAML.exists():
            try:
                import yaml  # type: ignore
                with open(_CONFIG_YAML, encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                cfg = data.get("llm", {})
                if cfg:
                    logger.info("LLMRouter: cấu hình từ config.yaml")
                    return cls._merge_defaults(cfg)
            except ImportError:
                logger.warning(
                    "LLMRouter: pyyaml chưa cài (pip install pyyaml). "
                    "Dùng .env fallback."
                )
            except Exception as exc:
                logger.warning("LLMRouter: lỗi đọc config.yaml: %s", exc)

        # Ưu tiên 2: .env
        cfg = cls._read_from_env()
        if cfg:
            logger.info("LLMRouter: cấu hình từ .env")
            return cls._merge_defaults(cfg)

        # Fallback: defaults
        logger.info("LLMRouter: dùng cấu hình mặc định (Ollama local)")
        return dict(_DEFAULTS)

    @classmethod
    def _merge_defaults(cls, cfg: dict) -> dict:
        """Merge user config với defaults để đảm bảo mọi field đều có giá trị."""
        result = {}
        for role, default_vals in _DEFAULTS.items():
            user_vals = cfg.get(role, {}) or {}
            result[role] = {**default_vals, **user_vals}
        return result

    @classmethod
    def _read_from_env(cls) -> dict:
        """Đọc LLM config từ .env variables."""
        intake_provider  = os.getenv("LLM_INTAKE_PROVIDER", "")
        expert_provider  = os.getenv("LLM_EXPERT_PROVIDER", "")
        emb_provider     = os.getenv("LLM_EMBEDDING_PROVIDER", "")

        if not any([intake_provider, expert_provider, emb_provider]):
            return {}

        return {
            "intake": {
                "provider":    intake_provider  or "ollama",
                "model":       os.getenv("LLM_INTAKE_MODEL", "hermes3:8b"),
                "temperature": float(os.getenv("LLM_INTAKE_TEMPERATURE", "0")),
                "format":      os.getenv("LLM_INTAKE_FORMAT", "json"),
            },
            "expert": {
                "provider":    expert_provider  or "ollama",
                "model":       os.getenv("LLM_EXPERT_MODEL", "qwen2.5:7b"),
                "temperature": float(os.getenv("LLM_EXPERT_TEMPERATURE", "0.2")),
            },
            "embedding": {
                "provider": emb_provider or "ollama",
                "model":    os.getenv("LLM_EMBEDDING_MODEL", "bge-m3"),
            },
        }

    # ── Public API ────────────────────────────────────────────────────────────

    @classmethod
    def get(cls, role: str = "expert"):
        """
        Trả về LangChain Chat model cho role đã cho.

        Args:
            role: "intake" | "expert" (hoặc custom role trong config.yaml)

        Returns:
            BaseChatModel instance được cấu hình theo provider/model.

        Raises:
            ValueError: provider không hợp lệ hoặc thiếu API key.
            ImportError: thư viện provider chưa được cài.
        """
        config    = cls._load_config()
        role_cfg  = config.get(role, config.get("expert", _DEFAULTS["expert"]))
        provider  = str(role_cfg.get("provider", "ollama")).lower().strip()
        model     = str(role_cfg.get("model", "qwen2.5:7b"))
        temp      = float(role_cfg.get("temperature", 0.2))

        logger.debug("LLMRouter.get(role=%s) → provider=%s model=%s", role, provider, model)
        return cls._build_client(provider, model, temp, role_cfg)

    @classmethod
    def get_embedding_model(cls):
        """
        Trả về LangChain Embeddings model theo config.

        Returns:
            Embeddings instance (OllamaEmbeddings, OpenAIEmbeddings, v.v.)
        """
        config   = cls._load_config()
        emb_cfg  = config.get("embedding", _DEFAULTS["embedding"])
        provider = str(emb_cfg.get("provider", "ollama")).lower()
        model    = str(emb_cfg.get("model", "bge-m3"))

        if provider == "ollama":
            from langchain_ollama import OllamaEmbeddings
            base_url = (
                os.getenv("OLLAMA_API_BASE")
                or os.getenv("OLLAMA_BASE_URL")
                or "http://localhost:11434"
            )
            return OllamaEmbeddings(base_url=base_url, model=model)

        if provider == "openai":
            cls._require_key("OPENAI_API_KEY", "openai")
            try:
                from langchain_openai import OpenAIEmbeddings
            except ImportError:
                raise ImportError("pip install langchain-openai")
            return OpenAIEmbeddings(model=model)

        if provider in ("google", "gemini"):
            cls._require_key("GOOGLE_API_KEY", "gemini")
            try:
                from langchain_google_genai import GoogleGenerativeAIEmbeddings
            except ImportError:
                raise ImportError("pip install langchain-google-genai")
            return GoogleGenerativeAIEmbeddings(model=model)

        raise ValueError(f"Embedding provider không hỗ trợ: '{provider}'")

    @classmethod
    def reload(cls) -> dict:
        """
        Đọc lại cấu hình từ config.yaml / .env (áp dụng ngay, không cần restart).
        Returns config mới.
        """
        with cls._lock:
            cls._config_cache = None
        new_cfg = cls._load_config()
        logger.info("LLMRouter: cấu hình đã reload")
        return new_cfg

    @classmethod
    def get_active_config(cls) -> dict:
        """
        Trả về cấu hình đang dùng kèm base URL thực tế (ẩn API keys).
        Dùng cho /model-router/config endpoint và LangGraph Studio.
        """
        cfg          = cls._load_config()
        config_src   = "config.yaml" if _CONFIG_YAML.exists() else ".env"
        ollama_base  = (
            os.getenv("OLLAMA_API_BASE")
            or os.getenv("OLLAMA_BASE_URL")
            or "http://localhost:11434"
        )
        openai_base  = os.getenv("OPENAI_API_BASE", "").strip() or "https://api.openai.com/v1"

        result = {}
        for role, vals in cfg.items():
            provider = vals.get("provider", "ollama")
            base_url = ollama_base if provider == "ollama" else (
                openai_base if provider == "openai" else None
            )
            entry = {
                "provider":     provider,
                "model":        vals.get("model"),
                "temperature":  vals.get("temperature"),
                "config_source": config_src,
            }
            if base_url:
                entry["base_url"] = base_url
            result[role] = entry
        return result

    # ── Internal factory ──────────────────────────────────────────────────────

    @classmethod
    def _build_client(cls, provider: str, model: str, temperature: float, role_cfg: dict):
        """Khởi tạo đúng LangChain client theo provider."""

        if provider == "ollama":
            from langchain_ollama import ChatOllama
            # OLLAMA_API_BASE ưu tiên cao hơn OLLAMA_BASE_URL (backward compat)
            base_url = (
                os.getenv("OLLAMA_API_BASE")
                or os.getenv("OLLAMA_BASE_URL")
                or "http://localhost:11434"
            )
            kwargs: dict[str, Any] = {
                "model":       model,
                "temperature": temperature,
                "base_url":    base_url,
            }
            if role_cfg.get("format") == "json":
                kwargs["format"] = "json"
            return ChatOllama(**kwargs)

        if provider == "openai":
            cls._require_key("OPENAI_API_KEY", "openai")
            try:
                from langchain_openai import ChatOpenAI
            except ImportError:
                raise ImportError(
                    "Provider 'openai' chưa cài thư viện. Chạy: pip install langchain-openai"
                )
            kwargs_oai: dict[str, Any] = {
                "model":       model,
                "temperature": temperature,
                "api_key":     os.getenv("OPENAI_API_KEY"),
            }
            # OPENAI_API_BASE cho phép dùng Azure OpenAI / proxy OpenAI-compatible
            openai_base = os.getenv("OPENAI_API_BASE", "").strip()
            if openai_base:
                kwargs_oai["base_url"] = openai_base
            return ChatOpenAI(**kwargs_oai)

        if provider == "anthropic":
            cls._require_key("ANTHROPIC_API_KEY", "anthropic")
            try:
                from langchain_anthropic import ChatAnthropic
            except ImportError:
                raise ImportError(
                    "Provider 'anthropic' chưa cài thư viện. Chạy: pip install langchain-anthropic"
                )
            return ChatAnthropic(
                model=model,
                temperature=temperature,
                api_key=os.getenv("ANTHROPIC_API_KEY"),
            )

        if provider in ("gemini", "google"):
            cls._require_key("GOOGLE_API_KEY", "gemini")
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
            except ImportError:
                raise ImportError(
                    "Provider 'gemini' chưa cài thư viện. Chạy: pip install langchain-google-genai"
                )
            return ChatGoogleGenerativeAI(
                model=model,
                temperature=temperature,
                google_api_key=os.getenv("GOOGLE_API_KEY"),
            )

        raise ValueError(
            f"Provider '{provider}' không hỗ trợ. "
            f"Chọn một trong: ollama | openai | anthropic | gemini"
        )

    @staticmethod
    def _require_key(env_var: str, provider: str) -> None:
        if not os.getenv(env_var):
            raise ValueError(
                f"Thiếu API key cho provider '{provider}'. "
                f"Thêm vào .env: {env_var}=<your-key>"
            )


# =============================================================================
# FASTAPI ROUTER — /model-router/*
# =============================================================================

model_router = APIRouter(prefix="/model-router", tags=["llm-router"])


@model_router.get("/config")
def router_get_config():
    """Xem cấu hình LLM đang dùng cho từng role."""
    return {
        "active_config": LLMRouter.get_active_config(),
        "config_file":   str(_CONFIG_YAML),
        "config_exists": _CONFIG_YAML.exists(),
    }


@model_router.post("/reload")
def router_reload():
    """Reload cấu hình từ config.yaml / .env — áp dụng ngay không cần restart."""
    new_cfg = LLMRouter.reload()
    return {
        "ok": True,
        "message": "Cấu hình đã được reload",
        "new_config": LLMRouter.get_active_config(),
    }
