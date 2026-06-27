"""
kb_meta_db.py — Document-level metadata registry for the Knowledge Base dashboard.

Tracks every document uploaded via the /kb API:
  - document_id, filename, priority, chunk_count, status, etc.
  - audit_log: every upload / delete / reindex / reset operation

SQLite WAL mode ensures concurrent reads during indexing writes.

Lifecycle contract
------------------
Importing this module has ZERO side effects.  No database connection is made,
no directory is created, and no environment variable is read at import time.

init_db() must be called ONCE during application startup (inside app.py
lifespan), before any endpoint handler accesses the metadata DB.  The function
validates the configured path, creates the parent directory if needed, and
creates the schema.  Any failure raises immediately so the process does not
start in a broken state.

Path resolution
---------------
ALL path lookups are delegated to kb_config (the single source of truth).
This module never calls os.getenv() directly.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

# ── Single source of truth for paths — never call os.getenv() here ───────────
from kb_config import get_meta_db_path, get_uploads_dir as _cfg_get_uploads_dir

logger = logging.getLogger("kb_meta_db")

# ── Runtime path accessors (resolved fresh on every call) ─────────────────────

def get_db_path() -> Path:
    """Return the resolved metadata database path — evaluated fresh on every call."""
    return get_meta_db_path()


def get_uploads_dir() -> Path:
    """Return the resolved uploads directory path — evaluated fresh on every call."""
    return _cfg_get_uploads_dir()


# ── Priority weight table ─────────────────────────────────────────────────────

PRIORITY_WEIGHTS: dict[str, float] = {
    "CRITICAL": 2.0,
    "HIGH":     1.5,
    "NORMAL":   1.0,
    "LOW":      0.5,
}

# ── Single indexing lock — only one job allowed at a time ─────────────────────

_index_lock = threading.Lock()


def try_acquire_index_lock() -> bool:
    """Non-blocking acquire. Returns True if lock obtained, False if busy."""
    return _index_lock.acquire(blocking=False)


def release_index_lock() -> None:
    try:
        _index_lock.release()
    except RuntimeError:
        pass  # already released


def is_indexing() -> bool:
    """Check without acquiring."""
    got = _index_lock.acquire(blocking=False)
    if got:
        _index_lock.release()
        return False
    return True


# ── DB helpers ────────────────────────────────────────────────────────────────

_db_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(get_db_path()), check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _validate_db_path(path: Path) -> None:
    """
    Raise ValueError with a descriptive message if *path* cannot be used as a
    SQLite database file.

    Catches the most common misconfiguration:
      - KB_META_DB_PATH="" or "." or "/" (resolves to a directory)
      - KB_META_DB_PATH points to an existing directory
      - path has no filename component
    """
    raw = str(path)

    # Empty string or bare separator resolves to CWD / root — both are directories
    if not raw or raw in (".", "/", "\\"):
        raise ValueError(
            f"KB_META_DB_PATH resolved to an invalid value: {raw!r}. "
            "Set KB_META_DB_PATH to a file path (e.g. ./kb_meta.db) or leave it "
            "unset to use the default location."
        )

    # Path has no filename part (e.g. "d:\\some\\dir\\")
    if not path.name:
        raise ValueError(
            f"KB_META_DB_PATH has no filename component: {path}. "
            "Specify a full file path including the filename (e.g. d:\\data\\kb_meta.db)."
        )

    # Path already exists as a directory — SQLite cannot open a directory
    if path.is_dir():
        raise ValueError(
            f"KB_META_DB_PATH resolves to a directory: {path}. "
            "It must point to a .db file, not a directory. "
            "Check that KB_META_DB_PATH is not empty in your .env file."
        )


def init_db() -> None:
    """
    Initialize the metadata database.

    Must be called ONCE during application startup (app.py lifespan),
    before any endpoint handler accesses the metadata DB.

    Sequence:
      1. Resolve path from kb_config (never frozen at import time).
      2. Validate the resolved path — reject empty, dot, root, or directory values.
      3. Create the parent directory if it does not exist.
      4. Open SQLite connection and create tables/indexes (idempotent).
      5. Create the uploads directory.

    Raises:
        ValueError       — configured path is invalid (directory, empty, etc.)
        OSError          — parent directory cannot be created
        sqlite3.Error    — SQLite cannot open or initialize the database
    """
    db_path     = get_db_path()
    uploads_dir = get_uploads_dir()

    logger.info("KB metadata DB — configured path : %s", db_path)
    logger.info("KB metadata DB — parent directory: %s", db_path.parent)
    logger.info("KB uploads dir — path            : %s", uploads_dir)

    # Phase 7: reject invalid path values before touching the filesystem
    _validate_db_path(db_path)

    # Phase 5: create parent directory if missing
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(
            f"Cannot create metadata DB directory {db_path.parent}: {exc}"
        ) from exc

    # Phase 6: fail fast — any SQLite failure propagates immediately
    with _db_lock, _connect() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id      TEXT PRIMARY KEY,
                filename         TEXT NOT NULL,
                saved_path       TEXT,
                source_type      TEXT DEFAULT 'upload',
                priority         TEXT DEFAULT 'NORMAL',
                priority_weight  REAL DEFAULT 1.0,
                chunk_count      INTEGER DEFAULT 0,
                vector_count     INTEGER DEFAULT 0,
                file_size_bytes  INTEGER DEFAULT 0,
                uploaded_by      TEXT DEFAULT 'dashboard',
                uploaded_at      REAL NOT NULL,
                last_indexed_at  REAL,
                status           TEXT DEFAULT 'QUEUED',
                collection       TEXT DEFAULT 'business_collection',
                error_msg        TEXT
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   REAL NOT NULL,
                action      TEXT NOT NULL,
                document_id TEXT,
                filename    TEXT,
                details     TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_doc_status    ON documents  (status);
            CREATE INDEX IF NOT EXISTS idx_doc_uploaded  ON documents  (uploaded_at DESC);
            CREATE INDEX IF NOT EXISTS idx_audit_ts      ON audit_log  (timestamp DESC);
        """)

    # Create uploads directory after DB is confirmed healthy
    try:
        uploads_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning("Could not create uploads directory %s: %s", uploads_dir, exc)

    logger.info("KB metadata DB initialized at %s", db_path)


# ── Document CRUD ─────────────────────────────────────────────────────────────

def insert_document(
    filename:    str,
    priority:    str = "NORMAL",
    saved_path:  str = "",
    file_size:   int = 0,
    uploaded_by: str = "dashboard",
    collection:  str = "business_collection",
) -> str:
    """Insert a new document record and return its document_id."""
    doc_id = str(uuid.uuid4())
    weight = PRIORITY_WEIGHTS.get(priority.upper(), 1.0)
    now    = time.time()
    with _db_lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO documents
              (document_id, filename, saved_path, priority, priority_weight,
               file_size_bytes, uploaded_by, uploaded_at, status, collection)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?)
            """,
            (doc_id, filename, saved_path, priority.upper(), weight,
             file_size, uploaded_by, now, collection),
        )
    return doc_id


def update_document_status(
    doc_id:    str,
    status:    str,
    chunk_count: int = 0,
    error_msg:  str = "",
) -> None:
    now = time.time()
    with _db_lock, _connect() as conn:
        conn.execute(
            """
            UPDATE documents
               SET status = ?, chunk_count = ?, vector_count = ?,
                   last_indexed_at = ?, error_msg = ?
             WHERE document_id = ?
            """,
            (status, chunk_count, chunk_count, now, error_msg or None, doc_id),
        )


def delete_document(doc_id: str) -> Optional[dict]:
    """Delete metadata record. Returns the row dict or None if not found."""
    with _db_lock, _connect() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE document_id = ?", (doc_id,)
        ).fetchone()
        if row:
            conn.execute("DELETE FROM documents WHERE document_id = ?", (doc_id,))
    return dict(row) if row else None


def delete_all_documents() -> int:
    """Delete ALL document records. Returns count."""
    with _db_lock, _connect() as conn:
        n = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        conn.execute("DELETE FROM documents")
    return n


def get_document(doc_id: str) -> Optional[dict]:
    with _db_lock, _connect() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE document_id = ?", (doc_id,)
        ).fetchone()
    return dict(row) if row else None


def list_documents(limit: int = 200) -> list[dict]:
    with _db_lock, _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM documents ORDER BY uploaded_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_stats() -> dict:
    """Aggregate stats for the KB Overview widget."""
    with _db_lock, _connect() as conn:
        row = conn.execute("""
            SELECT
                COUNT(*)                                AS total_documents,
                SUM(chunk_count)                        AS total_chunks,
                SUM(vector_count)                       AS total_vectors,
                SUM(file_size_bytes)                    AS total_size_bytes,
                MAX(last_indexed_at)                    AS last_updated,
                SUM(CASE WHEN status='READY'      THEN 1 ELSE 0 END) AS ready_count,
                SUM(CASE WHEN status='PROCESSING' THEN 1 ELSE 0 END) AS processing_count,
                SUM(CASE WHEN status='FAILED'     THEN 1 ELSE 0 END) AS failed_count
            FROM documents
        """).fetchone()
    return dict(row) if row else {}


# ── Audit log ─────────────────────────────────────────────────────────────────

def log_action(
    action:      str,
    doc_id:      str = "",
    filename:    str = "",
    details:     str = "",
) -> None:
    with _db_lock, _connect() as conn:
        conn.execute(
            "INSERT INTO audit_log (timestamp, action, document_id, filename, details) VALUES (?,?,?,?,?)",
            (time.time(), action, doc_id or None, filename or None, details or None),
        )


def list_audit_log(limit: int = 100) -> list[dict]:
    with _db_lock, _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
