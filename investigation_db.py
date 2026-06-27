"""
investigation_db.py — SQLite persistence layer cho email investigations.

Lưu trữ metadata investigation indexed by email_id / investigation_id / incident_id.
DB path: D:\\Work\\investigation.db (hoặc WORK_DIR env override).

Sử dụng:
    from investigation_db import init_db, upsert, get_all, get_stats
    init_db()   # idempotent — safe to call multiple times
    upsert(result_data)   # result_data là enriched mail_out JSON dict
"""

import logging
import os
import sqlite3
from pathlib import Path
from typing import Optional

logger = logging.getLogger("investigation_db")


# Runtime path resolvers — never frozen at import time.
# WORK_DIR and DB_PATH were previously module-level constants built from
# os.getenv at import time; that pattern fails if .env is loaded after this
# module is imported in a test or standalone context.
def _work_dir() -> Path:
    """Return the configured work directory — resolved fresh on every call."""
    return Path(os.getenv("WORK_DIR", r"D:\Work"))


def _db_path() -> Path:
    """Return the investigation DB path — resolved fresh on every call."""
    return _work_dir() / "investigation.db"

_DDL = """
CREATE TABLE IF NOT EXISTS investigations (
    id                INTEGER  PRIMARY KEY AUTOINCREMENT,

    -- Unique IDs
    email_id          TEXT     UNIQUE NOT NULL,
    investigation_id  TEXT     UNIQUE NOT NULL,
    incident_id       TEXT     UNIQUE NOT NULL,

    -- File pointers
    source_file       TEXT,
    mail_out_file     TEXT,

    -- Email content (denormalized for fast search/filter)
    subject           TEXT,
    sender            TEXT,
    priority          TEXT,

    -- Classification
    email_category    TEXT,
    request_type      TEXT,
    category_confidence TEXT,

    -- QA results
    review_status     TEXT,
    review_score      INTEGER,
    review_approved   INTEGER   DEFAULT 0,   -- 0 / 1 (SQLite BOOLEAN)
    review_iterations INTEGER   DEFAULT 0,

    -- Timestamps (ISO-8601 strings)
    received_at       TEXT,
    processed_at      TEXT,
    created_at        TEXT      DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_inv_email_id         ON investigations(email_id);
CREATE INDEX IF NOT EXISTS idx_inv_incident_id      ON investigations(incident_id);
CREATE INDEX IF NOT EXISTS idx_inv_investigation_id ON investigations(investigation_id);
CREATE INDEX IF NOT EXISTS idx_inv_sender           ON investigations(sender);
CREATE INDEX IF NOT EXISTS idx_inv_email_category   ON investigations(email_category);
CREATE INDEX IF NOT EXISTS idx_inv_received_at      ON investigations(received_at);
"""


# ── Internal ──────────────────────────────────────────────────────────────────

def _connect() -> sqlite3.Connection:
    _work_dir().mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_db_path()), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


# ── Public API ────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create tables and indexes (idempotent — safe to call on every startup)."""
    try:
        with _connect() as conn:
            conn.executescript(_DDL)
        logger.debug("InvestigationDB ready: %s", _db_path())
    except Exception as exc:
        logger.error("InvestigationDB init failed: %s", exc)


def upsert(result_data: dict) -> None:
    """
    Insert or replace one investigation record from enriched mail_out JSON dict.
    Fields missing in older JSON files are gracefully set to None.
    """
    email_id         = result_data.get("email_id", "")
    investigation_id = result_data.get("investigation_id", "")
    incident_id      = result_data.get("incident_id", "")

    if not (email_id and investigation_id and incident_id):
        logger.warning("DB upsert skipped — missing IDs in result data")
        return

    email  = result_data.get("email") or {}
    classif= result_data.get("classification") or {}
    review = result_data.get("review") or {}

    # Fallback to legacy flat fields for old JSON files without new schema
    review_score    = review.get("score") or (result_data.get("metadata") or {}).get("global_review_score")
    review_approved = review.get("approved") or (result_data.get("metadata") or {}).get("global_review_approved")
    review_status   = review.get("status") or result_data.get("review_status", "")
    review_iters    = review.get("iterations") or result_data.get("review_iterations", 0)

    row = {
        "email_id":            email_id,
        "investigation_id":    investigation_id,
        "incident_id":         incident_id,
        "source_file":         result_data.get("source_file", ""),
        "mail_out_file":       result_data.get("mail_out_file", ""),
        "subject":             email.get("subject", ""),
        "sender":              email.get("sender", ""),
        "priority":            email.get("priority", ""),
        "email_category":      classif.get("email_category", "") or result_data.get("request_type", ""),
        "request_type":        classif.get("request_type", "") or result_data.get("request_type", ""),
        "category_confidence": classif.get("category_confidence", ""),
        "review_status":       review_status,
        "review_score":        review_score,
        "review_approved":     1 if review_approved else 0,
        "review_iterations":   review_iters,
        "received_at":         result_data.get("received_at", ""),
        "processed_at":        result_data.get("processed_at", ""),
    }

    sql = """
    INSERT OR REPLACE INTO investigations (
        email_id, investigation_id, incident_id,
        source_file, mail_out_file,
        subject, sender, priority,
        email_category, request_type, category_confidence,
        review_status, review_score, review_approved, review_iterations,
        received_at, processed_at
    ) VALUES (
        :email_id, :investigation_id, :incident_id,
        :source_file, :mail_out_file,
        :subject, :sender, :priority,
        :email_category, :request_type, :category_confidence,
        :review_status, :review_score, :review_approved, :review_iterations,
        :received_at, :processed_at
    )
    """
    try:
        with _connect() as conn:
            conn.execute(sql, row)
        logger.debug("DB upserted: %s", email_id)
    except Exception as exc:
        logger.error("DB upsert failed (%s): %s", email_id, exc)


def get_all(limit: int = 100, offset: int = 0) -> list[dict]:
    """Return all investigations ordered by received_at DESC."""
    try:
        with _connect() as conn:
            rows = conn.execute(
                "SELECT * FROM investigations ORDER BY received_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            return [dict(r) for r in rows]
    except Exception as exc:
        logger.error("DB get_all failed: %s", exc)
        return []


def get_by_email_id(email_id: str) -> Optional[dict]:
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT * FROM investigations WHERE email_id = ?", (email_id,)
            ).fetchone()
            return dict(row) if row else None
    except Exception as exc:
        logger.error("DB get_by_email_id failed: %s", exc)
        return None


def get_by_incident_id(incident_id: str) -> Optional[dict]:
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT * FROM investigations WHERE incident_id = ?", (incident_id,)
            ).fetchone()
            return dict(row) if row else None
    except Exception as exc:
        logger.error("DB get_by_incident_id failed: %s", exc)
        return None


def get_by_investigation_id(investigation_id: str) -> Optional[dict]:
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT * FROM investigations WHERE investigation_id = ?", (investigation_id,)
            ).fetchone()
            return dict(row) if row else None
    except Exception as exc:
        logger.error("DB get_by_investigation_id failed: %s", exc)
        return None


def get_stats() -> dict:
    """Aggregate statistics."""
    try:
        with _connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM investigations").fetchone()[0]
            by_cat = conn.execute(
                "SELECT email_category, COUNT(*) AS cnt "
                "FROM investigations GROUP BY email_category ORDER BY cnt DESC"
            ).fetchall()
            avg_score = conn.execute(
                "SELECT AVG(review_score) FROM investigations WHERE review_score IS NOT NULL"
            ).fetchone()[0]
            approved = conn.execute(
                "SELECT COUNT(*) FROM investigations WHERE review_approved = 1"
            ).fetchone()[0]
        return {
            "total":            total,
            "by_category":      {r["email_category"]: r["cnt"] for r in by_cat},
            "avg_review_score": round(float(avg_score or 0), 1),
            "approved_count":   approved,
        }
    except Exception as exc:
        logger.error("DB get_stats failed: %s", exc)
        return {"total": 0, "by_category": {}, "avg_review_score": 0, "approved_count": 0}


def backfill_from_mail_out(mail_out_dir: Path) -> int:
    """
    Backfill DB từ tất cả file JSON trong mail_out/ — chạy một lần sau khi upgrade.
    Returns: số file được import.
    """
    import json
    init_db()
    count = 0
    for f in sorted(mail_out_dir.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if data.get("email_id"):
                upsert(data)
                count += 1
        except Exception as exc:
            logger.warning("Backfill skip %s: %s", f.name, exc)
    logger.info("Backfill complete: %d records imported from %s", count, mail_out_dir)
    return count
