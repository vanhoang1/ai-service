"""
api/v1/health.py — Health check & version endpoints.

GET  /api/v1/health   → kiểm tra trạng thái LLM, ChromaDB, LangSmith, workspace
GET  /api/v1/version  → thông tin phiên bản service
"""

import os
import logging

from fastapi import APIRouter

logger = logging.getLogger("api.v1.health")

router = APIRouter(prefix="/api/v1", tags=["health"])

_SERVICE_VERSION = "1.0.0"


@router.get("/health", summary="Kiểm tra trạng thái AI Service")
async def health():
    """
    Trả về trạng thái kết nối của các thành phần AI Service:
    - LLM backend (Ollama / OpenAI / Anthropic)
    - Vector DB (ChromaDB)
    - LangSmith tracing
    - Workspace manager (file watcher)
    """
    from llm_router import LLMRouter

    # ── LLM check ──────────────────────────────────────────────────────────────
    llm_status  = "unknown"
    llm_config  = {}
    try:
        llm_config  = LLMRouter.get_active_config()
        # Thử tạo LLM object (không invoke)
        LLMRouter.get("intake")
        llm_status = "connected"
    except Exception as exc:
        llm_status = f"error: {str(exc)[:80]}"

    # ── ChromaDB check ─────────────────────────────────────────────────────────
    chroma_status = "unknown"
    chroma_info   = {}
    try:
        from vector_store import LocalKnowledgeBase
        base_url = (
            os.getenv("OLLAMA_API_BASE")
            or os.getenv("OLLAMA_BASE_URL")
            or "http://localhost:11434"
        )
        kb = LocalKnowledgeBase(embedding_model="bge-m3", ollama_base_url=base_url)
        collections = kb.list_collections() if hasattr(kb, "list_collections") else []
        chroma_status = "connected"
        chroma_info   = {"collections": collections}
    except Exception as exc:
        chroma_status = f"error: {str(exc)[:80]}"

    # ── LangSmith check ────────────────────────────────────────────────────────
    langsmith_status = "disabled"
    if os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true":
        api_key = os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY")
        langsmith_status = "configured" if api_key else "missing_api_key"

    # ── Pipeline check ─────────────────────────────────────────────────────────
    pipeline_status = {}
    try:
        from data_pipeline import get_pipeline
        pipeline_status = get_pipeline().get_status()
    except Exception as exc:
        pipeline_status = {"running": False, "error": str(exc)[:60]}

    # ── Workspace check ────────────────────────────────────────────────────────
    workspace_status = {}
    try:
        from workspace_manager import get_workspace_manager
        workspace_status = get_workspace_manager().get_status()
    except Exception as exc:
        workspace_status = {"running": False, "error": str(exc)[:60]}

    # ── Observability ──────────────────────────────────────────────────────────
    obs_stats = {}
    try:
        from observability import get_tracer
        obs_stats = get_tracer().get_stats()
    except Exception as exc:
        obs_stats = {"error": str(exc)[:60]}

    overall = "healthy" if llm_status == "connected" else "degraded"

    return {
        "status":       overall,
        "version":      _SERVICE_VERSION,
        "llm":          llm_status,
        "llm_config":   llm_config,
        "vector_db":    chroma_status,
        "vector_db_info": chroma_info,
        "langsmith":    langsmith_status,
        "pipeline":     pipeline_status,
        "workspace":    workspace_status,
        "observability": obs_stats,
    }


@router.get("/version", summary="Thông tin phiên bản AI Service")
async def version():
    """Trả về thông tin phiên bản và cấu hình cơ bản của AI Service."""
    return {
        "service":     "gift-shop-ai-service",
        "version":     _SERVICE_VERSION,
        "description": "Gift-Shop POS Multi-Agent AI Service",
        "api_prefix":  "/api/v1",
        "endpoints": [
            "POST /api/v1/chat",
            "POST /api/v1/analyze-email",
            "POST /api/v1/rag/search",
            "GET  /api/v1/health",
            "GET  /api/v1/version",
        ],
        "llm_project":    os.getenv("LANGCHAIN_PROJECT", "gift-shop-ai"),
        "ollama_base":    os.getenv("OLLAMA_API_BASE", "http://localhost:11434"),
        "intake_model":   os.getenv("LLM_INTAKE_MODEL", "hermes3:8b"),
        "expert_model":   os.getenv("LLM_EXPERT_MODEL", "qwen2.5:7b"),
        "embedding_model": os.getenv("LLM_EMBEDDING_MODEL", "bge-m3"),
    }
