"""
semantic_cache.py — Tầng Semantic Cache nằm trước LLM API call.

Cơ chế hoạt động:
  1. User hỏi → embed câu hỏi bằng bge-m3 → so sánh cosine với cache entries
  2. Similarity >= threshold (mặc định 0.95) → Cache HIT → trả về ngay (0 LLM call)
  3. Similarity < threshold → Cache MISS → chạy pipeline đầy đủ → lưu kết quả
  4. Khi pipeline cập nhật KB → xóa cache liên quan (tránh phục vụ thông tin cũ)

Storage: SQLite (pipeline_cache.db) — zero-dependency, tồn tại qua restart
Embeddings: OllamaEmbeddings bge-m3 (cùng model với KB, tránh lệch ngữ nghĩa)
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from fastapi import APIRouter

load_dotenv(Path(__file__).parent / ".env")

logger = logging.getLogger("semantic_cache")

CACHE_DB_PATH            = Path(__file__).parent / "pipeline_cache.db"
DEFAULT_THRESHOLD        = 0.95    # Ngưỡng cosine similarity để coi là "cùng ý"
DEFAULT_TTL_SECONDS      = 3600    # Cache entry hết hạn sau 1 giờ
MAX_CACHE_SIZE           = 500     # Giữ tối đa 500 entries (LRU evict khi vượt)
_EMBED_MODEL             = "bge-m3"
_OLLAMA_URL              = "http://localhost:11434"


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class CacheEntry:
    """Kết quả trả về khi cache HIT."""
    original_query:  str
    response:        str
    category:        str
    similarity:      float
    metadata:        dict = field(default_factory=dict)
    cached_at:       float = 0.0


@dataclass
class CacheLookupResult:
    """Kết quả đầy đủ từ lookup, bao gồm cả metadata tracing."""
    hit:       bool
    entry:     Optional[CacheEntry] = None
    similarity: float               = 0.0
    elapsed_ms: float               = 0.0


# =============================================================================
# SEMANTIC CACHE
# =============================================================================

class SemanticCache:
    """
    Vector similarity cache cho LLM responses.

    Workflow:
        result = cache.lookup("cách mở ca làm việc?")
        if result.hit:
            return result.entry.response   # < 200ms, 0 LLM call

        response = llm_pipeline(question)
        cache.store(question, response, category="general")
    """

    def __init__(
        self,
        db_path: Path               = CACHE_DB_PATH,
        similarity_threshold: float = DEFAULT_THRESHOLD,
        ttl_seconds: int            = DEFAULT_TTL_SECONDS,
        embedding_model: str        = _EMBED_MODEL,
        ollama_base_url: str        = _OLLAMA_URL,
    ) -> None:
        self._db          = str(db_path)
        self._threshold   = similarity_threshold
        self._ttl         = ttl_seconds
        self._emb_model   = embedding_model
        self._emb_url     = ollama_base_url
        self._embeddings  = None
        self._emb_lock    = threading.Lock()
        self._db_lock     = threading.Lock()
        self._hits        = 0
        self._misses      = 0
        self._stores      = 0
        self._init_db()

    # ── DB init ───────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache_entries (
                    id          TEXT PRIMARY KEY,
                    query       TEXT NOT NULL,
                    embedding   TEXT NOT NULL,
                    response    TEXT NOT NULL,
                    category    TEXT NOT NULL DEFAULT '',
                    metadata    TEXT NOT NULL DEFAULT '{}',
                    created_at  REAL NOT NULL,
                    ttl_s       INTEGER NOT NULL
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_created_at ON cache_entries (created_at)"
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    # ── Embedding (lazy init) ─────────────────────────────────────────────────

    def _get_embeddings(self):
        with self._emb_lock:
            if self._embeddings is None:
                from langchain_ollama import OllamaEmbeddings
                logger.info(
                    "SemanticCache: khởi tạo OllamaEmbeddings model='%s'",
                    self._emb_model,
                )
                self._embeddings = OllamaEmbeddings(
                    base_url=self._emb_url,
                    model=self._emb_model,
                )
        return self._embeddings

    def _embed(self, text: str) -> np.ndarray:
        raw = self._get_embeddings().embed_query(text)
        return np.array(raw, dtype=np.float32)

    # ── Cosine similarity ─────────────────────────────────────────────────────

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    # ── Public API ────────────────────────────────────────────────────────────

    def lookup(self, query: str) -> CacheLookupResult:
        """
        Tìm câu trả lời tương đồng trong cache.

        Returns CacheLookupResult với hit=True nếu tìm được,
        hit=False nếu cần gọi LLM.
        """
        if not query.strip():
            return CacheLookupResult(hit=False)

        t0 = time.perf_counter()
        try:
            query_emb = self._embed(query)
            now = time.time()

            with self._db_lock, self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM cache_entries WHERE created_at + ttl_s > ? ORDER BY created_at DESC",
                    (now,),
                ).fetchall()

            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

            if not rows:
                self._misses += 1
                return CacheLookupResult(hit=False, elapsed_ms=elapsed_ms)

            best_sim  = 0.0
            best_row  = None

            for row in rows:
                try:
                    cached_emb = np.array(json.loads(row["embedding"]), dtype=np.float32)
                    sim = self._cosine(query_emb, cached_emb)
                    if sim > best_sim:
                        best_sim = sim
                        best_row = row
                except Exception:
                    continue

            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

            if best_sim >= self._threshold and best_row:
                self._hits += 1
                logger.info(
                    "[CACHE HIT] sim=%.4f >= %.2f | %.1fms | '%s...'",
                    best_sim, self._threshold, elapsed_ms, query[:60],
                )
                entry = CacheEntry(
                    original_query=best_row["query"],
                    response=best_row["response"],
                    category=best_row["category"],
                    similarity=best_sim,
                    metadata=json.loads(best_row["metadata"] or "{}"),
                    cached_at=best_row["created_at"],
                )
                return CacheLookupResult(
                    hit=True, entry=entry,
                    similarity=best_sim, elapsed_ms=elapsed_ms,
                )

            self._misses += 1
            logger.debug(
                "[CACHE MISS] best_sim=%.4f < %.2f | %.1fms | '%s...'",
                best_sim, self._threshold, elapsed_ms, query[:60],
            )
            return CacheLookupResult(hit=False, similarity=best_sim, elapsed_ms=elapsed_ms)

        except Exception as exc:
            logger.error("SemanticCache.lookup error: %s", exc, exc_info=True)
            self._misses += 1
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            return CacheLookupResult(hit=False, elapsed_ms=elapsed_ms)

    def store(
        self,
        query: str,
        response: str,
        category: str        = "",
        metadata: dict       = None,
        ttl_seconds: int     = None,
    ) -> bool:
        """
        Lưu cặp [query, response] vào cache.

        Returns True nếu thành công.
        """
        if not query.strip() or not response.strip():
            return False

        try:
            emb   = self._embed(query)
            entry = str(uuid.uuid4())
            now   = time.time()
            ttl   = ttl_seconds if ttl_seconds is not None else self._ttl

            with self._db_lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO cache_entries
                    (id, query, embedding, response, category, metadata, created_at, ttl_s)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry,
                        query,
                        json.dumps(emb.tolist()),
                        response,
                        category,
                        json.dumps(metadata or {}),
                        now,
                        ttl,
                    ),
                )

            self._stores += 1
            self._evict_if_needed()
            logger.debug("[CACHE STORE] category=%s | '%s...'", category, query[:60])
            return True

        except Exception as exc:
            logger.error("SemanticCache.store error: %s", exc)
            return False

    def clear_expired(self) -> int:
        now = time.time()
        with self._db_lock, self._connect() as conn:
            r = conn.execute(
                "DELETE FROM cache_entries WHERE created_at + ttl_s < ?", (now,)
            )
            deleted = r.rowcount
        if deleted:
            logger.info("Cache: xóa %d entries hết hạn", deleted)
        return deleted

    def clear_all(self) -> int:
        with self._db_lock, self._connect() as conn:
            r = conn.execute("DELETE FROM cache_entries")
            count = r.rowcount
        logger.info("Cache: đã xóa toàn bộ %d entries", count)
        self._hits = self._misses = self._stores = 0
        return count

    def clear_by_category(self, category: str) -> int:
        """Xóa cache entries theo category — gọi khi KB collection được cập nhật."""
        with self._db_lock, self._connect() as conn:
            r = conn.execute(
                "DELETE FROM cache_entries WHERE category = ?", (category,)
            )
            count = r.rowcount
        if count:
            logger.info("Cache: xóa %d entries [category=%s]", count, category)
        return count

    def _evict_if_needed(self) -> None:
        with self._db_lock, self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0]
            if count > MAX_CACHE_SIZE:
                to_delete = count - int(MAX_CACHE_SIZE * 0.85)
                conn.execute("""
                    DELETE FROM cache_entries WHERE id IN (
                        SELECT id FROM cache_entries ORDER BY created_at ASC LIMIT ?
                    )
                """, (to_delete,))
                logger.info("Cache evicted %d oldest entries (LRU)", to_delete)

    def get_recent_entries(self, limit: int = 20) -> list[dict]:
        with self._db_lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, query, category, created_at, ttl_s,
                       LENGTH(response) as response_len
                FROM cache_entries
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    @property
    def stats(self) -> dict:
        total = self._hits + self._misses
        with self._db_lock, self._connect() as conn:
            size = conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0]
            expired = conn.execute(
                "SELECT COUNT(*) FROM cache_entries WHERE created_at + ttl_s < ?",
                (time.time(),),
            ).fetchone()[0]
        return {
            "cache_size":          size,
            "expired_entries":     expired,
            "total_lookups":       total,
            "hits":                self._hits,
            "misses":              self._misses,
            "stores":              self._stores,
            "hit_rate_pct":        round(self._hits / total * 100, 1) if total else 0.0,
            "similarity_threshold": self._threshold,
            "ttl_seconds":         self._ttl,
        }


# =============================================================================
# SINGLETON
# =============================================================================

_instance: SemanticCache | None = None
_lock = threading.Lock()


def get_semantic_cache() -> SemanticCache:
    global _instance
    with _lock:
        if _instance is None:
            _instance = SemanticCache()
    return _instance


# =============================================================================
# FASTAPI ROUTER — /cache/*
# =============================================================================

cache_router = APIRouter(prefix="/cache", tags=["semantic-cache"])


@cache_router.get("/stats")
def cache_stats():
    """Thống kê semantic cache: hit rate, kích thước, threshold."""
    return get_semantic_cache().stats


@cache_router.get("/entries")
def cache_entries(limit: int = 20):
    """Xem các cache entries gần đây (không trả về embedding/response)."""
    return {"entries": get_semantic_cache().get_recent_entries(limit)}


@cache_router.delete("/expired")
def cache_clear_expired():
    """Xóa các cache entries đã hết TTL."""
    deleted = get_semantic_cache().clear_expired()
    return {"deleted": deleted}


@cache_router.delete("/all")
def cache_clear_all():
    """Xóa toàn bộ cache — dùng khi muốn force re-compute."""
    deleted = get_semantic_cache().clear_all()
    return {"deleted": deleted}


@cache_router.delete("/category/{category}")
def cache_clear_category(category: str):
    """Xóa cache cho một category cụ thể (gọi sau khi update KB)."""
    deleted = get_semantic_cache().clear_by_category(category)
    return {"deleted": deleted, "category": category}
