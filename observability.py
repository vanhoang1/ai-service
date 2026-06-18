"""
observability.py — Tầng Giám sát (Observability) cho LLM Pipeline.

Captures toàn bộ chuỗi xử lý mỗi request:
  Câu hỏi → Cache status → RAG chunks + scores → Prompt → LLM response + tokens

Storage: Local SQLite (traces.db) — luôn hoạt động, không cần config ngoài.
Tracing LLM:  LangSmith (via @traceable đã có trong agents/experts.py và intake.py).
Tracing data: LangSmith (via @traceable trong data_pipeline.py).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import os

from dotenv import load_dotenv
from fastapi import APIRouter

load_dotenv(Path(__file__).parent / ".env")

logger = logging.getLogger("observability")

TRACE_DB_PATH        = Path(__file__).parent / "traces.db"
MAX_TRACES           = 2000
PROMPT_PREVIEW_LEN   = 600
RESPONSE_PREVIEW_LEN = 800
CHUNK_CONTENT_LEN    = 200

# Context var để truyền trace context qua async + thread boundaries
_current_trace_ctx: ContextVar[Optional["TraceContext"]] = ContextVar(
    "current_trace_ctx", default=None
)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class TraceRecord:
    """Toàn bộ dữ liệu trace cho một request."""
    trace_id:          str
    question:          str
    category:          str   = ""
    keywords:          list  = field(default_factory=list)
    cache_hit:         bool  = False
    cache_similarity:  float = 0.0
    cache_elapsed_ms:  float = 0.0
    rag_chunks:        list  = field(default_factory=list)
    prompt_preview:    str   = ""
    response_preview:  str   = ""
    expert_agent:      str   = ""
    model:             str   = ""
    token_estimate:    int   = 0
    elapsed_ms:        float = 0.0
    success:           bool  = True
    error:             str   = ""
    created_at:        float = field(default_factory=time.time)


# =============================================================================
# TRACE CONTEXT — đi cùng một request từ đầu đến cuối
# =============================================================================

class TraceContext:
    """
    Context object tồn tại trong suốt vòng đời một request.
    Agents gọi các method để log dữ liệu vào local SQLite.
    LangSmith tracing được xử lý riêng qua @traceable decorator.
    """

    def __init__(self, question: str, tracer: "ObservabilityTracer") -> None:
        self._tracer  = tracer
        self._started = time.perf_counter()
        self._record  = TraceRecord(
            trace_id=str(uuid.uuid4()),
            question=question[:500],
        )
        self._lock = threading.Lock()

    @property
    def trace_id(self) -> str:
        return self._record.trace_id

    def mark_cache(self, hit: bool, similarity: float = 0.0, elapsed_ms: float = 0.0) -> None:
        with self._lock:
            self._record.cache_hit        = hit
            self._record.cache_similarity = round(similarity, 4)
            self._record.cache_elapsed_ms = round(elapsed_ms, 1)

    def mark_classified(self, category: str, keywords: list[str]) -> None:
        with self._lock:
            self._record.category = category
            self._record.keywords = keywords

    def mark_rag(self, collection: str, query: str, chunks: list[dict]) -> None:
        """Log retrieved chunks kèm score từ Vector DB."""
        chunk_logs = [
            {
                "collection": collection,
                "rank":    c.get("rank", 0),
                "score":   c.get("score", 0.0),
                "source":  c.get("metadata", {}).get("file_name", "?"),
                "preview": c.get("content", "")[:CHUNK_CONTENT_LEN],
            }
            for c in chunks
        ]
        with self._lock:
            self._record.rag_chunks.extend(chunk_logs)

    def mark_prompt(self, prompt_preview: str) -> None:
        with self._lock:
            self._record.prompt_preview = prompt_preview[:PROMPT_PREVIEW_LEN]

    def mark_llm_response(
        self,
        prompt:     str,
        response:   str,
        model:      str,
        elapsed_s:  float,
        agent_name: str = "",
    ) -> None:
        """Log LLM generation: prompt, response, model, tokens, elapsed."""
        token_estimate = len(prompt) // 3 + len(response) // 3
        with self._lock:
            self._record.prompt_preview   = prompt[:PROMPT_PREVIEW_LEN]
            self._record.response_preview = response[:RESPONSE_PREVIEW_LEN]
            self._record.model            = model
            self._record.expert_agent     = agent_name
            self._record.token_estimate   = token_estimate

    def finish(self, success: bool = True, error: str = "") -> None:
        """Kết thúc trace — lưu vào local SQLite."""
        elapsed_ms = round((time.perf_counter() - self._started) * 1000, 1)
        with self._lock:
            self._record.success    = success
            self._record.error      = error[:500] if error else ""
            self._record.elapsed_ms = elapsed_ms

        self._tracer._persist_trace(self._record)

        if not success and error:
            logger.error(
                "[TRACE %s] FAILED: %s | elapsed=%.0fms",
                self._record.trace_id[:8], error[:100], elapsed_ms,
            )
        else:
            logger.info(
                "[TRACE %s] OK category=%s cache=%s chunks=%d tokens=%d elapsed=%.0fms",
                self._record.trace_id[:8],
                self._record.category,
                "HIT" if self._record.cache_hit else "MISS",
                len(self._record.rag_chunks),
                self._record.token_estimate,
                elapsed_ms,
            )


# =============================================================================
# OBSERVABILITY TRACER
# =============================================================================

class ObservabilityTracer:
    """
    Orchestrator giám sát — ghi traces vào local SQLite.

    Sử dụng:
        tracer    = get_tracer()
        trace_ctx = tracer.start_trace("câu hỏi của user")
        set_current_trace(trace_ctx)
        # ... pipeline chạy, agents tự log vào trace_ctx ...
        trace_ctx.finish()
    """

    def __init__(self, db_path: Path = TRACE_DB_PATH) -> None:
        self._db   = str(db_path)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id          TEXT PRIMARY KEY,
                    question          TEXT NOT NULL,
                    category          TEXT NOT NULL DEFAULT '',
                    keywords          TEXT NOT NULL DEFAULT '[]',
                    cache_hit         INTEGER NOT NULL DEFAULT 0,
                    cache_similarity  REAL NOT NULL DEFAULT 0.0,
                    cache_elapsed_ms  REAL NOT NULL DEFAULT 0.0,
                    rag_chunks        TEXT NOT NULL DEFAULT '[]',
                    prompt_preview    TEXT NOT NULL DEFAULT '',
                    response_preview  TEXT NOT NULL DEFAULT '',
                    expert_agent      TEXT NOT NULL DEFAULT '',
                    model             TEXT NOT NULL DEFAULT '',
                    token_estimate    INTEGER NOT NULL DEFAULT 0,
                    elapsed_ms        REAL NOT NULL DEFAULT 0.0,
                    success           INTEGER NOT NULL DEFAULT 1,
                    error             TEXT NOT NULL DEFAULT '',
                    created_at        REAL NOT NULL
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_traces_created_at ON traces (created_at)"
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def start_trace(self, question: str) -> TraceContext:
        return TraceContext(question=question, tracer=self)

    def _persist_trace(self, record: TraceRecord) -> None:
        try:
            with self._lock, self._connect() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO traces VALUES (
                        :trace_id, :question, :category, :keywords,
                        :cache_hit, :cache_similarity, :cache_elapsed_ms,
                        :rag_chunks, :prompt_preview, :response_preview,
                        :expert_agent, :model, :token_estimate,
                        :elapsed_ms, :success, :error, :created_at
                    )
                """, {
                    "trace_id":         record.trace_id,
                    "question":         record.question,
                    "category":         record.category,
                    "keywords":         json.dumps(record.keywords, ensure_ascii=False),
                    "cache_hit":        int(record.cache_hit),
                    "cache_similarity": record.cache_similarity,
                    "cache_elapsed_ms": record.cache_elapsed_ms,
                    "rag_chunks":       json.dumps(record.rag_chunks, ensure_ascii=False),
                    "prompt_preview":   record.prompt_preview,
                    "response_preview": record.response_preview,
                    "expert_agent":     record.expert_agent,
                    "model":            record.model,
                    "token_estimate":   record.token_estimate,
                    "elapsed_ms":       record.elapsed_ms,
                    "success":          int(record.success),
                    "error":            record.error,
                    "created_at":       record.created_at,
                })
            self._evict_if_needed()
        except Exception as exc:
            logger.error("Lỗi lưu trace: %s", exc)

    def _evict_if_needed(self) -> None:
        with self._lock, self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]
            if count > MAX_TRACES:
                to_delete = count - int(MAX_TRACES * 0.9)
                conn.execute("""
                    DELETE FROM traces WHERE trace_id IN (
                        SELECT trace_id FROM traces ORDER BY created_at ASC LIMIT ?
                    )
                """, (to_delete,))

    def get_traces(
        self,
        limit:       int  = 20,
        category:    str  = "",
        only_errors: bool = False,
    ) -> list[dict]:
        with self._lock, self._connect() as conn:
            query   = "SELECT * FROM traces"
            filters: list[str] = []
            params:  list[Any] = []
            if category:
                filters.append("category = ?")
                params.append(category)
            if only_errors:
                filters.append("success = 0")
            if filters:
                query += " WHERE " + " AND ".join(filters)
            query += " ORDER BY created_at DESC LIMIT ?"
            params.append(limit)
            rows = conn.execute(query, params).fetchall()

        result = []
        for row in rows:
            d = dict(row)
            d["keywords"]   = json.loads(d.get("keywords", "[]"))
            d["rag_chunks"] = json.loads(d.get("rag_chunks", "[]"))
            result.append(d)
        return result

    def get_stats(self) -> dict:
        with self._lock, self._connect() as conn:
            total       = conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]
            cache_hits  = conn.execute("SELECT COUNT(*) FROM traces WHERE cache_hit=1").fetchone()[0]
            errors      = conn.execute("SELECT COUNT(*) FROM traces WHERE success=0").fetchone()[0]
            avg_elapsed = conn.execute("SELECT AVG(elapsed_ms) FROM traces").fetchone()[0] or 0
            avg_tokens  = conn.execute("SELECT AVG(token_estimate) FROM traces").fetchone()[0] or 0
            by_cat      = conn.execute(
                "SELECT category, COUNT(*) as cnt FROM traces GROUP BY category"
            ).fetchall()
        return {
            "total_traces":       total,
            "cache_hits":         cache_hits,
            "cache_hit_rate_pct": round(cache_hits / total * 100, 1) if total else 0,
            "error_count":        errors,
            "avg_elapsed_ms":     round(avg_elapsed, 1),
            "avg_token_estimate": round(avg_tokens, 1),
            "by_category":        {r["category"]: r["cnt"] for r in by_cat},
        }


# =============================================================================
# CONTEXT VAR HELPERS
# =============================================================================

def set_current_trace(ctx: TraceContext) -> None:
    _current_trace_ctx.set(ctx)


def get_current_trace() -> Optional[TraceContext]:
    return _current_trace_ctx.get()


# =============================================================================
# SINGLETON
# =============================================================================

_tracer_instance: ObservabilityTracer | None = None
_tracer_lock = threading.Lock()


def get_tracer() -> ObservabilityTracer:
    global _tracer_instance
    with _tracer_lock:
        if _tracer_instance is None:
            _tracer_instance = ObservabilityTracer()
    return _tracer_instance


# =============================================================================
# FASTAPI ROUTER — /observability/*
# =============================================================================

observability_router = APIRouter(prefix="/observability", tags=["observability"])


@observability_router.get("/stats")
def obs_stats():
    """Thống kê tổng hợp: tổng traces, cache hit rate, error rate, avg latency."""
    return get_tracer().get_stats()


@observability_router.get("/traces")
def obs_traces(
    limit:    int  = 20,
    category: str  = "",
    errors:   bool = False,
):
    """
    Xem traces gần đây (từ local SQLite).
    - limit: số traces (tối đa 100)
    - category: lọc theo error/database/new_feature/general
    - errors: chỉ hiện traces thất bại
    LangSmith traces: xem tại https://smith.langchain.com
    """
    return {
        "traces":           get_tracer().get_traces(
            limit=min(limit, 100), category=category, only_errors=errors
        ),
        "langsmith_project": os.getenv("LANGCHAIN_PROJECT", "gift-shop-pos-agent"),
    }


@observability_router.get("/traces/{trace_id}")
def obs_trace_detail(trace_id: str):
    """Chi tiết một trace theo trace_id (local SQLite)."""
    traces = get_tracer().get_traces(limit=1000)
    found  = next((t for t in traces if t["trace_id"] == trace_id), None)
    return found or {"error": "Trace không tìm thấy"}
