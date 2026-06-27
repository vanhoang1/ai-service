"""
app.py — AI Service main FastAPI entry point.

Chạy:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload

Endpoints (versioned /api/v1/*):
    GET  /api/v1/health          → kiểm tra trạng thái LLM, ChromaDB, pipeline
    GET  /api/v1/version         → thông tin phiên bản
    POST /api/v1/chat            → SSE chat stream (USER_CHAT pipeline)
    POST /api/v1/analyze-email   → phân tích email đồng bộ (ADMIN_EMAIL pipeline)
    POST /api/v1/rag/search      → semantic search trong ChromaDB

Legacy backward-compat routes (chuyển tiếp từ chat_server.py cũ):
    GET  /health                 → alias /api/v1/health
    POST /chat                   → alias /api/v1/chat

Management routers (từ chat_server.py):
    GET/POST /pipeline/*         → ingestion pipeline control
    GET      /cache/*            → semantic cache stats
    GET      /observability/*    → trace stats
    GET/POST /model-router/*     → LLM provider switching
    GET      /workspace/*        → workspace / mail watcher
"""

import sys
# Windows UTF-8 fix — phải trước mọi import có thể log text tiếng Việt
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from data_pipeline      import get_pipeline,          pipeline_router
from semantic_cache     import get_semantic_cache,     cache_router
from observability      import get_tracer,             observability_router
from llm_router         import LLMRouter,              model_router
from workspace_manager  import get_workspace_manager,  workspace_router
from workflow_tracker   import workflow_router
from kb_generator       import get_kb_generator,       kb_generator_router

from api.v1.router import v1_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Metadata DB (must be first — all KB endpoints depend on it) ──────────
    from kb_meta_db import init_db as _init_meta_db
    _init_meta_db()   # raises immediately on invalid path or SQLite failure

    # ── Gateway init (must follow DB — agents depend on it) ──────────────────
    from core.ai_gateway.factory import create_gateway
    from core.ai_gateway import set_ai_gateway
    _gw = create_gateway()
    set_ai_gateway(_gw)

    # ── Startup ──────────────────────────────────────────────────────────────
    logger.info("Starting data ingestion pipeline...")
    try:
        get_pipeline().start()
        logger.info("Pipeline started — background ingestion active")
    except Exception as exc:
        logger.error("Pipeline startup failed: %s", exc, exc_info=True)

    logger.info("Starting workspace manager...")
    try:
        get_workspace_manager().start()
        logger.info("Workspace manager started")
    except Exception as exc:
        logger.error("Workspace manager startup failed: %s", exc, exc_info=True)

    # KB building is now handled by the standalone kb_builder.py.
    # The /kb-generator/* endpoints (status, reload, update-file) still work.
    # Run: python kb_builder.py   to build/rebuild the knowledge base.
    logger.info("KB builder is standalone — run 'python kb_builder.py' to build KB")

    # KB startup self-check via KBRegistry.validate_startup() + kb_consistency
    try:
        from kb_registry import get_registry
        from kb_consistency import log_startup_check
        import threading as _threading

        def _startup_check() -> None:
            for w in get_registry().validate_startup():
                logger.warning("KB Startup: %s", w)
            log_startup_check()

        _threading.Thread(
            target=_startup_check, daemon=True, name="KBStartupCheck"
        ).start()
        logger.info("KB startup self-check launched (results in logs within ~5s)")
    except Exception as _exc:
        logger.warning("Could not launch KB startup check: %s", _exc)

    yield  # server is running

    # ── Shutdown ─────────────────────────────────────────────────────────────
    logger.info("Closing AI gateway...")
    try:
        _gw.close()
    except Exception as exc:
        logger.error("Gateway close error: %s", exc)

    logger.info("Stopping workspace manager...")
    try:
        get_workspace_manager().stop()
    except Exception as exc:
        logger.error("Workspace manager shutdown error: %s", exc)

    logger.info("Stopping data ingestion pipeline...")
    try:
        get_pipeline().stop()
    except Exception as exc:
        logger.error("Pipeline shutdown error: %s", exc)


app = FastAPI(
    title="Gift-Shop AI Service",
    description="Multi-Agent AI Service for Gift-Shop POS System",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
_ALLOWED_ORIGINS = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://localhost:3001,http://localhost:8501",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _ALLOWED_ORIGINS],
    allow_methods=["POST", "GET", "OPTIONS", "DELETE"],
    allow_headers=["*"],
)

# ── Versioned API ─────────────────────────────────────────────────────────────
app.include_router(v1_router)

# ── Management routers ────────────────────────────────────────────────────────
app.include_router(pipeline_router)       # /pipeline/*
app.include_router(cache_router)          # /cache/*
app.include_router(observability_router)  # /observability/*
app.include_router(model_router)          # /model-router/*
app.include_router(workspace_router)      # /workspace/*
app.include_router(workflow_router)       # /workflow/*
app.include_router(kb_generator_router)   # /kb-generator/*


# ── Legacy backward-compat routes ─────────────────────────────────────────────
@app.get("/health", include_in_schema=False)
async def legacy_health():
    """Backward compat: redirect to /api/v1/health."""
    return RedirectResponse(url="/api/v1/health", status_code=307)


# Legacy /chat is mounted via the chat router (prefix=/api/v1/chat),
# so we need a direct alias here to avoid breaking existing POS clients.
from api.v1.chat import ChatRequest, chat as _v1_chat


@app.post("/chat", include_in_schema=False)
async def legacy_chat(req: ChatRequest):
    """Backward compat: same as POST /api/v1/chat."""
    return await _v1_chat(req)


# ── Entrypoint ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    HOST   = os.getenv("AI_HOST",   "0.0.0.0")
    PORT   = int(os.getenv("AI_PORT", "8000"))
    RELOAD = os.getenv("AI_RELOAD", "false").lower() == "true"

    llm_cfg = LLMRouter.get_active_config()
    sep = "=" * 60
    print(f"\n{sep}")
    print("  Gift-Shop AI Service  v1.0.0")
    print(sep)
    print(f"  URL         : http://localhost:{PORT}")
    print(f"  Health      : http://localhost:{PORT}/api/v1/health")
    print(f"  API Docs    : http://localhost:{PORT}/docs")
    print(f"  Reload      : {RELOAD}  (AI_RELOAD=true to enable)")
    print(sep)
    print("  LLM Providers:")
    for role, cfg in llm_cfg.items():
        print(f"    {role:12}: {cfg['provider']:10} {cfg['model']}")
    print(sep)
    print("  LangSmith Project :", os.getenv("LANGCHAIN_PROJECT", "(not set)"))
    print("  Tracing enabled   :", os.getenv("LANGCHAIN_TRACING_V2", "false"))
    print(f"{sep}\n")

    uvicorn.run(
        "app:app",
        host=HOST,
        port=PORT,
        reload=RELOAD,
        log_level="info",
        access_log=True,
    )
