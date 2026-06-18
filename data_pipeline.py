"""
data_pipeline.py — Automated Knowledge Ingestion Pipeline

Kiến trúc:
  FileTracker (SQLite)   — hash-based change detection, dedup
  IngestionWorker        — incremental upsert vào ChromaDB
  FileChangeHandler      — Watchdog FS-event → queue tức thì
  PipelineManager        — APScheduler + Watchdog + Worker thread
  pipeline_router        — FastAPI /pipeline/* endpoints

Luồng xử lý khi có file thay đổi:
  FS event → queue.put(task)
       └─► Worker thread: delete old chunks → re-embed → upsert
                └─► ChromaDB ghi ngay, KB singleton thấy ngay (zero-downtime)

Luồng định kỳ (5 phút):
  APScheduler → scan toàn bộ thư mục → chỉ ingest file có hash thay đổi
"""

from __future__ import annotations

import hashlib
import html
import logging
import os
import queue
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from apscheduler.executors.pool import ThreadPoolExecutor as APThreadPool
from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv
from fastapi import APIRouter
from watchdog.events import (
    DirModifiedEvent, FileCreatedEvent, FileDeletedEvent,
    FileModifiedEvent, FileMovedEvent, FileSystemEventHandler,
)
from watchdog.observers import Observer

from langsmith import traceable

load_dotenv(Path(__file__).parent / ".env")

logger = logging.getLogger("data_pipeline")


# =============================================================================
# TEXT CLEANING — Bộ lọc "chống rác" nâng cao
# =============================================================================

# Các pattern văn bản rác thường gặp (cookie notice, quảng cáo, navigation)
_BOILERPLATE_PATTERNS = [
    r'(?i)(cookie|cookies)\s*(policy|notice|consent|settings?)',
    r'(?i)accept\s+all\s+cookies',
    r'(?i)chính\s+sách\s+(cookie|bảo\s+mật|quyền\s+riêng\s+tư)',
    r'(?i)chấp\s+nhận\s+tất\s+cả',
    r'(?i)privacy\s+policy',
    r'(?i)(subscribe|sign\s+up)\s+(to|for)\s+(our\s+)?(newsletter|updates?)',
    r'(?i)đăng\s+ký\s+nhận\s+tin',
    r'(?i)(advertisement|sponsored\s+(by|content|post))',
    r'(?i)quảng\s+cáo',
    r'(?i)skip\s+to\s+(main\s+)?content',
    r'(?i)(terms?\s+of\s+service|điều\s+khoản\s+(dịch\s+vụ|sử\s+dụng))',
    r'(?i)all\s+rights?\s+reserved',
    r'(?i)©\s*\d{4}',
    r'(?i)powered\s+by\s+\S+',
]

_COMPILED_BOILERPLATE = [re.compile(p) for p in _BOILERPLATE_PATTERNS]

# Ký tự lỗi mã font phổ biến (Latin-1 decode sai → UTF-8 artifact)
_ENCODING_ARTIFACTS = re.compile(
    r'[\xc2\xc3][\x80-\xbf]|'   # common UTF-8 multi-byte read as Latin-1
    r'â€[™œ]|â€\x9d|â€\x9c|'   # curly quotes mangled
    r'Ã[^\s]|Â©|Â®|Â°|'         # latin extended artifacts
    r'[\x80-\x9f]|'              # C1 control characters
    r'\xad'                      # soft hyphen
)


def clean_and_validate_text(raw_text: str) -> str:
    """
    Làm sạch văn bản thô trước khi đưa vào vector store.

    Các bước xử lý:
      1. Decode HTML entities  (&amp; → &, &nbsp; → space)
      2. Xóa HTML/XML tags
      3. Xóa URLs
      4. Sửa ký tự lỗi mã font (encoding artifacts)
      5. Xóa văn bản boilerplate (cookie notice, quảng cáo, ...)
         - Dòng ngắn (< 120 chars) khớp pattern → xóa cả dòng
         - Dòng dài → chỉ xóa phrase rác, giữ phần còn lại
      6. Chuẩn hóa khoảng trắng và dòng trống
      7. Validate độ dài tối thiểu

    Returns:
        Văn bản đã làm sạch, hoặc "" nếu nội dung quá ngắn sau khi lọc.
    """
    if not raw_text or not raw_text.strip():
        return ""

    text = raw_text

    # 1. Decode HTML entities
    text = html.unescape(text)

    # 2. Xóa HTML/XML tags (giữ nội dung text bên trong)
    text = re.sub(r'<[^>]{1,300}>', ' ', text)

    # 3. Xóa URLs (http/https/ftp)
    text = re.sub(r'https?://\S+|ftp://\S+', '', text)

    # 4. Sửa encoding artifacts
    text = _ENCODING_ARTIFACTS.sub('', text)

    # 5. Xóa boilerplate: chiến lược theo độ dài dòng
    lines = text.splitlines()
    clean_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            clean_lines.append(line)
            continue

        if len(stripped) < 120:
            # Dòng ngắn: nếu khớp bất kỳ pattern nào → xóa cả dòng
            if any(p.search(stripped) for p in _COMPILED_BOILERPLATE):
                continue
            clean_lines.append(line)
        else:
            # Dòng dài: chỉ xóa phrase rác, giữ phần text còn lại
            for p in _COMPILED_BOILERPLATE:
                line = p.sub(' ', line)
            clean_lines.append(line)

    text = '\n'.join(clean_lines)

    # 6. Chuẩn hóa khoảng trắng
    text = re.sub(r'[ \t]+', ' ', text)           # nhiều spaces → một space
    text = re.sub(r' +\n|\n +', '\n', text)        # trailing/leading spaces on lines
    text = re.sub(r'\n{3,}', '\n\n', text)         # tối đa 2 dòng trống liên tiếp
    text = text.strip()

    # 7. Validate: nếu quá ngắn sau khi lọc → trả về "" để bỏ qua file
    if len(text) < 50:
        logger.debug("clean_and_validate_text: nội dung quá ngắn sau khi lọc (%d chars)", len(text))
        return ""

    return text

# =============================================================================
# CẤU HÌNH NGUỒN DỮ LIỆU
# =============================================================================

BUSINESS_DIR  = Path(os.getenv("BUSINESS_DIR", r"D:\Document\gift-shop"))
CODE_DIR      = Path(os.getenv("CODE_DIR",     r"D:\Source\gift-shop\backend\src"))

BUSINESS_EXTS = {".txt", ".md", ".pdf", ".xlsx", ".xls"}
CODE_EXTS     = {".py", ".js", ".ts", ".sql"}
_BINARY_EXTS  = {".pdf", ".xlsx", ".xls"}   # files không đọc được bằng read_text
CODE_SKIP     = {"node_modules", "__pycache__", ".git", "dist", "build"}

SCAN_INTERVAL_SECONDS = 300   # Quét toàn bộ mỗi 5 phút
WATCHER_DEBOUNCE_MS   = 800   # Đợi 0.8s sau FS event trước khi xử lý
STATE_DB_PATH = Path(__file__).parent / "pipeline_state.db"

CollectionType = Literal["business", "source_code"]


# =============================================================================
# FILE TRACKER — SQLite hash-based change detection
# =============================================================================

class FileTracker:
    """
    Theo dõi trạng thái ingest của từng file bằng SQLite + SHA-256.
    Đảm bảo mỗi file chỉ được re-ingest khi nội dung thực sự thay đổi.
    """

    def __init__(self, db_path: Path = STATE_DB_PATH) -> None:
        self._db = str(db_path)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS file_state (
                    path        TEXT PRIMARY KEY,
                    collection  TEXT NOT NULL,
                    sha256      TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    ingested_at REAL NOT NULL
                )
            """)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def hash_file(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(65_536), b""):
                h.update(block)
        return h.hexdigest()

    def has_changed(self, path: Path, collection: CollectionType) -> bool:
        """True nếu file chưa được ingest hoặc nội dung đã thay đổi."""
        if not path.is_file():
            return False
        current_hash = self.hash_file(path)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT sha256 FROM file_state WHERE path = ?", (str(path),)
            ).fetchone()
        return row is None or row["sha256"] != current_hash

    def mark_ingested(self, path: Path, collection: CollectionType, chunk_count: int) -> None:
        current_hash = self.hash_file(path)
        with self._lock, self._connect() as conn:
            conn.execute("""
                INSERT INTO file_state (path, collection, sha256, chunk_count, ingested_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    sha256 = excluded.sha256,
                    chunk_count = excluded.chunk_count,
                    ingested_at = excluded.ingested_at
            """, (str(path), collection, current_hash, chunk_count, time.time()))

    def mark_deleted(self, path: Path) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM file_state WHERE path = ?", (str(path),))

    def get_all_stats(self) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT path, collection, chunk_count, ingested_at FROM file_state ORDER BY ingested_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def is_tracked(self, path: Path) -> bool:
        """True nếu file đã từng được ingest (bất kể hash có thay đổi hay không)."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM file_state WHERE path = ?", (str(path),)
            ).fetchone()
        return row is not None

    def count(self) -> int:
        with self._lock, self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM file_state").fetchone()[0]


def _clear_cache_for_collection(collection: str) -> None:
    """
    Xóa semantic cache cho category liên quan đến collection vừa được cập nhật.
    Đảm bảo user không nhận câu trả lời cũ sau khi KB được reload.
    """
    try:
        from semantic_cache import get_semantic_cache
        cache = get_semantic_cache()
        # business collection → xóa cache category general + database
        # source_code collection → xóa cache category error + new_feature
        cats = {
            "business":    ["general", "database"],
            "source_code": ["error", "new_feature"],
        }
        for cat in cats.get(collection, []):
            deleted = cache.clear_by_category(cat)
            if deleted:
                logger.info("[CACHE EVICT] KB updated [%s] → cleared %d '%s' cache entries",
                            collection, deleted, cat)
    except Exception as exc:
        logger.debug("_clear_cache_for_collection: %s", exc)


# =============================================================================
# MODULE-LEVEL KB ACCESS — dùng kb_registry để tránh race condition với experts.py
# và admin_subgraph.py (tất cả đều ghi vào cùng parent_docs.db)
# =============================================================================

def _get_pipeline_kb():
    """Trả về LocalKnowledgeBase singleton từ kb_registry (thread-safe)."""
    from kb_registry import get_kb_instance
    return get_kb_instance()


# =============================================================================
# HELPER: source_type + execution_mode labels cho LangSmith tags
# =============================================================================

def _infer_source_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return "PDF_File"
    if ext in (".xlsx", ".xls"):
        return "Excel_File"
    if ext == ".md":
        return "Markdown_File"
    if ext in CODE_EXTS:
        return "Source_Code"
    return "Text_File"


def _infer_execution_mode(triggered_by: str) -> str:
    return {
        "scheduler": "Scheduled_Cron",
        "watcher":   "Watcher_Event",
        "manual":    "Manual_Trigger",
    }.get(triggered_by.lower(), "Manual_Trigger")


# =============================================================================
# TRACEABLE PIPELINE FUNCTIONS — logged to LangSmith
# =============================================================================

@traceable(run_type="tool", name="pipeline/delete_vectors", tags=["data_pipeline"])
def _trace_delete_vectors(
    file_path:      str,
    collection:     str,
    action:         str,
    execution_mode: str,
) -> dict:
    """Xóa chunks cũ — log vectors_deleted và deletion_latency_ms vào LangSmith."""
    kb = _get_pipeline_kb()
    t0 = time.perf_counter()
    vectors_deleted     = kb.delete_file_chunks(file_path, collection)
    deletion_latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    logger.info(
        "[DELETE] %s → %d vectors removed (%.0fms)",
        Path(file_path).name, vectors_deleted, deletion_latency_ms,
    )
    return {
        "file_path":           file_path,
        "collection":          collection,
        "action":              action,
        "execution_mode":      execution_mode,
        "vectors_deleted":     vectors_deleted,
        "deletion_latency_ms": deletion_latency_ms,
        "confirmation":        (
            f"Deleted {vectors_deleted} vectors from '{collection}' "
            f"for {Path(file_path).name}"
        ),
    }


@traceable(run_type="tool", name="pipeline/embed_and_store", tags=["data_pipeline"])
def _trace_embed_and_store(
    file_path:      str,
    collection:     str,
    action:         str,
    source_type:    str,
    execution_mode: str,
    cleaned_text:   Optional[str],
    extra_metadata: dict,
) -> dict:
    """Embed + upsert vào ChromaDB — log chunks_created và embed_duration_seconds."""
    kb = _get_pipeline_kb()
    t0 = time.perf_counter()
    chunks_created = kb.ingest_single_file(
        file_path,
        collection,
        pre_cleaned_content=cleaned_text,
        extra_metadata=extra_metadata,
        use_parent_child=True,
    )
    embed_duration = round(time.perf_counter() - t0, 3)
    logger.info(
        "[EMBED] %s → %d chunks created (%.2fs)",
        Path(file_path).name, chunks_created, embed_duration,
    )
    return {
        "file_path":              file_path,
        "collection":             collection,
        "action":                 action,
        "source_type":            source_type,
        "execution_mode":         execution_mode,
        "chunks_created":         chunks_created,
        "embed_duration_seconds": embed_duration,
    }


@traceable(
    run_type="chain",
    name="pipeline/process_file",
    tags=["data_pipeline"],
)
def _trace_process_file(
    file_path:             str,
    collection:            str,
    action:                str,
    source_type:           str,
    execution_mode:        str,
    raw_chars:             int            = 0,
    garbage_chars_removed: int            = 0,
    cleaned_text:          Optional[str]  = None,
    extra_metadata:        Optional[dict] = None,
) -> dict:
    """
    Parent traceable run — bao gồm delete vectors + embed + store.
    Returns Pipeline Execution Summary JSON được log trực tiếp lên LangSmith.
    """
    t_start = time.time()

    delete_result = _trace_delete_vectors(
        file_path=file_path,
        collection=collection,
        action=action,
        execution_mode=execution_mode,
    )
    embed_result = _trace_embed_and_store(
        file_path=file_path,
        collection=collection,
        action=action,
        source_type=source_type,
        execution_mode=execution_mode,
        cleaned_text=cleaned_text,
        extra_metadata=extra_metadata or {},
    )

    chunks_created      = embed_result["chunks_created"]
    old_vectors_deleted = delete_result["vectors_deleted"]
    duration            = round(time.time() - t_start, 2)

    summary = {
        "status":                "success" if chunks_created > 0 else "failed",
        "processed_url":         file_path,
        "source_type":           source_type,
        "action":                action,
        "execution_mode":        execution_mode,
        "collection":            collection,
        "raw_chars":             raw_chars,
        "garbage_chars_removed": garbage_chars_removed,
        "chunks_created":        chunks_created,
        "old_vectors_deleted":   old_vectors_deleted,
        "duration_seconds":      duration,
    }
    logger.info(
        "[PIPELINE] %s | %s/%s | +%d/-%d chunks | %.2fs",
        Path(file_path).name, source_type, execution_mode,
        chunks_created, old_vectors_deleted, duration,
    )
    return summary


# =============================================================================
# INGESTION TASK
# =============================================================================

@dataclass
class IngestionTask:
    path: Path
    collection: CollectionType
    action: Literal["upsert", "delete"]  # upsert = thêm/cập nhật; delete = xóa khỏi KB
    triggered_by: str = "scheduler"      # "watcher" hoặc "scheduler" hoặc "manual"


# =============================================================================
# INGESTION WORKER — chạy trong thread riêng, không block chat API
# =============================================================================

class IngestionWorker:
    """
    Worker thread xử lý hàng đợi IngestionTask.
    Mỗi task: xóa chunk cũ → embed lại → upsert vào ChromaDB.
    ChromaDB persistent → KB singleton trong agents/experts.py thấy ngay.
    """

    def __init__(self, tracker: FileTracker) -> None:
        self._tracker   = tracker
        self._queue: queue.Queue[IngestionTask | None] = queue.Queue()
        self._thread    = threading.Thread(target=self._run, daemon=True, name="IngestionWorker")
        self._kb        = None          # Lazy init (tránh import vòng)
        self._kb_lock   = threading.Lock()
        self._processed = 0
        self._errors    = 0

    def _get_kb(self):
        return _get_pipeline_kb()

    def start(self) -> None:
        self._thread.start()
        logger.info("IngestionWorker started (daemon thread)")

    def stop(self) -> None:
        self._queue.put(None)   # Sentinel để dừng loop
        self._thread.join(timeout=10)
        logger.info("IngestionWorker stopped")

    def submit(self, task: IngestionTask) -> None:
        self._queue.put(task)
        logger.debug("Task queued: %s %s [%s]", task.action, task.path.name, task.triggered_by)

    def _run(self) -> None:
        logger.info("IngestionWorker loop bắt đầu")
        while True:
            task = self._queue.get()
            if task is None:
                break
            try:
                self._process(task)
            except Exception as exc:
                self._errors += 1
                logger.error("Task thất bại [%s]: %s", task.path.name, exc, exc_info=True)
            finally:
                self._queue.task_done()

    def _process(self, task: IngestionTask) -> None:
        path        = task.path
        source_type = _infer_source_type(path)
        exec_mode   = _infer_execution_mode(task.triggered_by)

        # === DELETE: file đã bị xóa khỏi disk ===
        if task.action == "delete":
            _trace_delete_vectors(
                file_path=str(path),
                collection=task.collection,
                action="DELETE_OLD",
                execution_mode=exec_mode,
            )
            self._tracker.mark_deleted(path)
            return

        # === UPSERT: file mới hoặc đã thay đổi ===
        if not path.is_file():
            logger.warning("[SKIP] File không còn tồn tại: %s", path)
            return

        if not self._tracker.has_changed(path, task.collection):
            logger.debug("[SKIP] Không thay đổi: %s", path.name)
            return

        action_tag = "UPDATE_VERSION" if self._tracker.is_tracked(path) else "INSERT_NEW"

        # Đọc + làm sạch text (PDF/Excel → None, vector_store tự xử lý)
        cleaned_content: Optional[str] = None
        raw_chars        = 0
        garbage_removed  = 0

        if path.suffix.lower() not in _BINARY_EXTS:
            raw_text: Optional[str] = None
            for enc in ("utf-8", "utf-8-sig", "latin-1"):
                try:
                    raw_text = path.read_text(encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue

            if raw_text is None:
                logger.warning("[CLEAN] Không decode được: %s", path.name)
                self._errors += 1
                return

            raw_chars       = len(raw_text)
            cleaned_content = clean_and_validate_text(raw_text)

            if not cleaned_content:
                logger.warning("[SKIP] File rỗng sau khi làm sạch: %s", path.name)
                self._errors += 1
                return

            garbage_removed = max(0, raw_chars - len(cleaned_content))

        # Chạy pipeline đầy đủ (delete + embed) với LangSmith tracing
        try:
            summary = _trace_process_file(
                file_path=str(path),
                collection=task.collection,
                action=action_tag,
                source_type=source_type,
                execution_mode=exec_mode,
                raw_chars=raw_chars,
                garbage_chars_removed=garbage_removed,
                cleaned_text=cleaned_content,
                extra_metadata={
                    "source_url":   str(path),
                    "ingested_by":  "data_pipeline",
                    "triggered_by": task.triggered_by,
                },
            )
        except Exception as exc:
            logger.error("[PIPELINE] Traceable pipeline thất bại [%s]: %s",
                         path.name, exc, exc_info=True)
            self._errors += 1
            return

        chunk_count = summary.get("chunks_created", 0)
        if chunk_count > 0:
            self._tracker.mark_ingested(path, task.collection, chunk_count)
            self._processed += 1
            KBUpdateSignal.signal(path.name, task.collection, chunk_count)
            _clear_cache_for_collection(task.collection)
        else:
            logger.warning("[FAIL] Pipeline returned 0 chunks: %s | summary=%s",
                           path.name, summary)
            self._errors += 1

    @property
    def stats(self) -> dict:
        return {
            "queue_size": self._queue.qsize(),
            "processed":  self._processed,
            "errors":     self._errors,
        }


# =============================================================================
# KB UPDATE SIGNAL — thread-safe notification khi ChromaDB được cập nhật
# =============================================================================

class KBUpdateSignal:
    """
    Tín hiệu bất đồng bộ: KB đã được cập nhật, lần sau query sẽ thấy dữ liệu mới.
    Không cần restart — ChromaDB persistent, KB singleton tự động thấy ngay.
    """
    _lock         = threading.Lock()
    _update_count = 0
    _last_update  = 0.0
    _last_file    = ""

    @classmethod
    def signal(cls, filename: str, collection: str, chunks: int) -> None:
        with cls._lock:
            cls._update_count += 1
            cls._last_update  = time.time()
            cls._last_file    = filename
        logger.info(
            "🔄 KB hot-reload: [%s] %s +%d chunks (update #%d)",
            collection, filename, chunks, cls._update_count,
        )

    @classmethod
    def status(cls) -> dict:
        with cls._lock:
            return {
                "update_count": cls._update_count,
                "last_update_ts": cls._last_update,
                "last_update_ago_s": round(time.time() - cls._last_update, 1) if cls._last_update else None,
                "last_file": cls._last_file,
            }


# =============================================================================
# WATCHDOG FILE CHANGE HANDLER
# =============================================================================

class FileChangeHandler(FileSystemEventHandler):
    """
    Lắng nghe sự kiện file system (tức thì) và đẩy task vào hàng đợi Worker.
    Debounce 0.8s để tránh fire nhiều event khi editor lưu file.
    """

    def __init__(self, worker: IngestionWorker, collection: CollectionType, valid_exts: set[str]) -> None:
        super().__init__()
        self._worker      = worker
        self._collection  = collection
        self._valid_exts  = valid_exts
        self._pending: dict[str, threading.Timer] = {}
        self._lock        = threading.Lock()

    def _schedule(self, path_str: str, action: Literal["upsert", "delete"]) -> None:
        """Debounce: hủy timer cũ, tạo timer mới — chỉ xử lý sau 0.8s yên tĩnh."""
        with self._lock:
            timer = self._pending.pop(path_str, None)
            if timer:
                timer.cancel()
            if action == "upsert":
                timer = threading.Timer(
                    WATCHER_DEBOUNCE_MS / 1000,
                    self._fire,
                    args=(path_str, action),
                )
                timer.daemon = True
                timer.start()
                self._pending[path_str] = timer
            else:
                # Delete không cần debounce
                self._fire(path_str, action)

    def _fire(self, path_str: str, action: Literal["upsert", "delete"]) -> None:
        with self._lock:
            self._pending.pop(path_str, None)
        path = Path(path_str)
        if path.suffix.lower() not in self._valid_exts:
            return
        self._worker.submit(IngestionTask(
            path=path,
            collection=self._collection,
            action=action,
            triggered_by="watcher",
        ))

    def on_created(self, event):
        if not event.is_directory and not isinstance(event, DirModifiedEvent):
            self._schedule(event.src_path, "upsert")

    def on_modified(self, event):
        if not event.is_directory and not isinstance(event, DirModifiedEvent):
            self._schedule(event.src_path, "upsert")

    def on_deleted(self, event):
        if not event.is_directory:
            self._schedule(event.src_path, "delete")

    def on_moved(self, event: FileMovedEvent):
        if not event.is_directory:
            self._schedule(event.src_path,  "delete")
            self._schedule(event.dest_path, "upsert")


# =============================================================================
# PIPELINE MANAGER — Orchestrator chính
# =============================================================================

@dataclass
class PipelineStatus:
    running:       bool      = False
    started_at:    float     = 0.0
    last_scan_at:  float     = 0.0
    total_scanned: int       = 0
    kb_signal:     dict      = field(default_factory=dict)
    worker_stats:  dict      = field(default_factory=dict)
    tracked_files: int       = 0


class PipelineManager:
    """
    Orchestrator: kết hợp FileTracker + IngestionWorker + Watchdog + APScheduler.

    Sử dụng:
        manager = PipelineManager()
        manager.start()           # Bắt đầu background worker + watcher + scheduler
        manager.trigger_now()     # Chạy scan ngay lập tức (manual trigger)
        manager.get_status()      # Lấy trạng thái pipeline
        manager.stop()            # Dừng gracefully
    """

    def __init__(self) -> None:
        self._tracker  = FileTracker()
        self._worker   = IngestionWorker(self._tracker)
        self._observer = Observer()
        self._scheduler = BackgroundScheduler(
            executors={"default": APThreadPool(max_workers=2)},
            job_defaults={"coalesce": True, "max_instances": 1},
        )
        self._running = False
        self._status  = PipelineStatus()
        self._scan_lock = threading.Lock()

    def start(self) -> None:
        if self._running:
            return

        _read_only  = os.getenv("KB_READ_ONLY",   "true").lower()  == "true"
        _watch_mode = os.getenv("KB_WATCH_MODE",   "false").lower() == "true"

        logger.info(
            "=== PipelineManager STARTING (read_only=%s watch_mode=%s) ===",
            _read_only, _watch_mode,
        )

        # READ ONLY: KB is sealed by kb_initialized.flag — no background work
        if _read_only and not _watch_mode:
            self._running = True
            self._status.running    = True
            self._status.started_at = time.time()
            logger.info("[KB] READ ONLY mode — file watcher and scheduler disabled")
            logger.info("=== PipelineManager STARTED (READ ONLY) ===")
            return

        # Active mode: verify source dirs before starting workers
        _missing = [(n, d) for n, d in [
            ("BUSINESS_DIR", BUSINESS_DIR),
            ("CODE_DIR",     CODE_DIR),
        ] if not d.is_dir()]
        if _missing:
            msg = (
                "PipelineManager khởi động thất bại — "
                "các thư mục dữ liệu không tồn tại: "
                + ", ".join(f"{n}={d}" for n, d in _missing)
                + ". Đặt biến môi trường BUSINESS_DIR và CODE_DIR đúng với hệ thống."
            )
            logger.critical(msg)
            raise RuntimeError(msg)

        # 1. Worker thread (needed for manual trigger_now())
        self._worker.start()

        if _watch_mode:
            # 2. Watchdog observers — only when KB_WATCH_MODE=true
            handler = FileChangeHandler(self._worker, "business", BUSINESS_EXTS)
            self._observer.schedule(handler, str(BUSINESS_DIR), recursive=True)
            logger.info("Watching business dir: %s", BUSINESS_DIR)

            handler = FileChangeHandler(self._worker, "source_code", CODE_EXTS)
            self._observer.schedule(handler, str(CODE_DIR), recursive=True)
            logger.info("Watching code dir: %s", CODE_DIR)

            self._observer.start()

            # 3. APScheduler — periodic scan, only when KB_WATCH_MODE=true
            self._scheduler.add_job(
                func=self._scan_all,
                trigger="interval",
                seconds=SCAN_INTERVAL_SECONDS,
                id="full_scan",
                name="Full KB scan",
                next_run_time=datetime.now(),
            )
            self._scheduler.start()
            logger.info("Scheduler started: scan every %ds", SCAN_INTERVAL_SECONDS)
        else:
            logger.info("[KB] KB_WATCH_MODE=false — file watcher and scheduler not started")

        self._running = True
        self._status.running    = True
        self._status.started_at = time.time()
        logger.info("=== PipelineManager STARTED ===")

    def stop(self) -> None:
        if not self._running:
            return
        logger.info("PipelineManager stopping...")
        _read_only  = os.getenv("KB_READ_ONLY",  "true").lower()  == "true"
        _watch_mode = os.getenv("KB_WATCH_MODE", "false").lower() == "true"
        if not (_read_only and not _watch_mode):
            # Only shut down components that were actually started
            if _watch_mode:
                try:
                    self._scheduler.shutdown(wait=False)
                except Exception:
                    pass
                try:
                    self._observer.stop()
                    self._observer.join(timeout=5)
                except Exception:
                    pass
            self._worker.stop()
        self._running = False
        self._status.running = False
        logger.info("PipelineManager stopped")

    def trigger_now(self, collection: str = "all") -> dict:
        """Manual trigger: chạy full scan ngay lập tức trong thread riêng."""
        if not self._running:
            return {"ok": False, "error": "Pipeline chưa được khởi động"}
        _read_only  = os.getenv("KB_READ_ONLY",  "true").lower()  == "true"
        _watch_mode = os.getenv("KB_WATCH_MODE", "false").lower() == "true"
        if _read_only and not _watch_mode:
            return {"ok": False, "error": "KB đang ở chế độ READ ONLY — dùng POST /kb-generator/admin/rebuild để rebuild"}

        def _run():
            self._scan_all(collection_filter=collection)

        t = threading.Thread(target=_run, daemon=True, name="ManualTrigger")
        t.start()
        return {"ok": True, "message": f"Scan '{collection}' đã được trigger, chạy nền"}

    def get_status(self) -> dict:
        self._status.kb_signal    = KBUpdateSignal.status()
        self._status.worker_stats = self._worker.stats
        self._status.tracked_files = self._tracker.count()
        return {
            "running":        self._status.running,
            "started_at":     datetime.fromtimestamp(self._status.started_at).isoformat() if self._status.started_at else None,
            "last_scan_at":   datetime.fromtimestamp(self._status.last_scan_at).isoformat() if self._status.last_scan_at else None,
            "total_scanned":  self._status.total_scanned,
            "tracked_files":  self._status.tracked_files,
            "worker":         self._status.worker_stats,
            "kb_last_update": self._status.kb_signal,
            "watch_dirs": {
                "business": str(BUSINESS_DIR),
                "code":     str(CODE_DIR),
            },
        }

    def get_tracked_files(self) -> list[dict]:
        return self._tracker.get_all_stats()

    # ── Internal: scan toàn bộ thư mục ───────────────────────────────────────

    def _scan_all(self, collection_filter: str = "all") -> None:
        if not self._scan_lock.acquire(blocking=False):
            logger.info("Scan đang chạy, bỏ qua lần này")
            return

        try:
            logger.info("=== Full scan bắt đầu (filter=%s) ===", collection_filter)
            count = 0

            if collection_filter in ("all", "business") and BUSINESS_DIR.is_dir():
                count += self._scan_directory(BUSINESS_DIR, "business", BUSINESS_EXTS)

            if collection_filter in ("all", "source_code") and CODE_DIR.is_dir():
                count += self._scan_directory(CODE_DIR, "source_code", CODE_EXTS)

            self._status.last_scan_at   = time.time()
            self._status.total_scanned += count
            logger.info("=== Full scan xong: %d tasks queued ===", count)
        finally:
            self._scan_lock.release()

    def _scan_directory(self, base_dir: Path, collection: CollectionType, exts: set[str]) -> int:
        submitted = 0
        for path in base_dir.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in exts:
                continue
            if collection == "source_code" and any(p in CODE_SKIP for p in path.parts):
                continue
            if self._tracker.has_changed(path, collection):
                self._worker.submit(IngestionTask(
                    path=path,
                    collection=collection,
                    action="upsert",
                    triggered_by="scheduler",
                ))
                submitted += 1
        return submitted


# =============================================================================
# SINGLETON
# =============================================================================

_pipeline_instance: PipelineManager | None = None
_pipeline_lock = threading.Lock()


def get_pipeline() -> PipelineManager:
    global _pipeline_instance
    with _pipeline_lock:
        if _pipeline_instance is None:
            _pipeline_instance = PipelineManager()
    return _pipeline_instance


# =============================================================================
# FASTAPI ROUTER — /pipeline/* endpoints
# =============================================================================

pipeline_router = APIRouter(prefix="/pipeline", tags=["pipeline"])


@pipeline_router.get("/status")
def pipeline_status():
    """Trạng thái pipeline: running, last scan, worker queue, KB updates."""
    return get_pipeline().get_status()


@pipeline_router.post("/trigger")
def pipeline_trigger(collection: str = "all"):
    """
    Kích hoạt scan ngay lập tức.
    collection: 'all' | 'business' | 'source_code'
    """
    valid = {"all", "business", "source_code"}
    if collection not in valid:
        return {"ok": False, "error": f"collection phải là một trong: {valid}"}
    return get_pipeline().trigger_now(collection)


@pipeline_router.get("/files")
def pipeline_files():
    """Danh sách tất cả files đã được track & ingest."""
    return {"files": get_pipeline().get_tracked_files()}


@pipeline_router.delete("/files/{collection}")
def pipeline_clear_tracker(collection: str):
    """
    Xóa tracker state của một collection (force re-ingest toàn bộ lần tiếp theo).
    KHÔNG xóa dữ liệu trong ChromaDB.
    """
    valid = {"business", "source_code"}
    if collection not in valid:
        return {"ok": False, "error": f"collection phải là: {valid}"}

    db_path = STATE_DB_PATH
    if db_path.exists():
        import sqlite3 as _sql
        with _sql.connect(str(db_path)) as conn:
            conn.execute("DELETE FROM file_state WHERE collection = ?", (collection,))
        return {"ok": True, "message": f"Đã xóa tracker state cho '{collection}'"}
    return {"ok": False, "error": "pipeline_state.db chưa tồn tại"}

