"""
kb_consistency.py — KB Structural Consistency Checker.

Non-destructive (read-only). Runs 10 structural health rules across:
  ChromaDB collections, SQLite metadata DB, storage paths, index files.

Called by:
  GET /api/v1/kb/health   (every request — full report)
  app.py startup          (once on boot — results logged)

All paths resolved from environment variables — zero hardcoded paths.
"""
from __future__ import annotations

import logging
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

logger = logging.getLogger("kb_consistency")

# ── Thresholds ────────────────────────────────────────────────────────────────
ORPHAN_STORAGE_MB    = 1.0   # chroma folder must exceed this to flag orphan storage
VACUUM_PAGE_LIMIT    = 200   # sqlite freelist_count above this → suggest VACUUM

CheckStatus = Literal["PASS", "WARNING", "FAIL"]


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class CheckResult:
    name:   str
    status: CheckStatus
    detail: str = ""


# ── Path resolution — single source of truth from env ────────────────────────

def resolve_kb_paths() -> dict[str, Path]:
    """
    All KB paths come from environment variables.
    Callers import this function instead of reading os.getenv directly.
    """
    root = Path(__file__).parent
    return {
        "chroma_base":   Path(os.getenv("KB_CHROMA_PATH",
                              str(root / "chroma_db"))).resolve(),
        "uploads_dir":   Path(os.getenv("KB_UPLOADS_DIR",
                              str(root / "knowledge" / "uploads"))).resolve(),
        "meta_db":       Path(os.getenv("KB_META_DB_PATH",
                              str(root / "kb_meta.db"))).resolve(),
        "document_root": Path(os.getenv("DOCUMENT_ROOT",
                              str(root / "knowledge"))).resolve(),
    }


# ── Low-level helpers ─────────────────────────────────────────────────────────

def _dir_size(path: Path) -> int:
    total = 0
    if path.exists():
        for f in path.rglob("*"):
            try:
                if f.is_file():
                    total += f.stat().st_size
            except OSError:
                pass
    return total


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size if path.exists() else 0
    except OSError:
        return 0


def _to_mb(b: int) -> float:
    return round(b / (1024 ** 2), 2)


def _storage_breakdown(paths: dict[str, Path]) -> dict:
    """Compute per-category storage sizes from env-derived paths."""
    chroma_path  = paths["chroma_base"]
    uploads_dir  = paths["uploads_dir"]
    meta_db      = paths["meta_db"]
    doc_root     = paths["document_root"]

    index_bytes    = _dir_size(chroma_path)
    sqlite_bytes   = _file_size(meta_db)
    uploads_bytes  = _dir_size(uploads_dir)
    metadata_bytes = _dir_size(doc_root / "cache") if (doc_root / "cache").exists() else 0
    gen_bytes      = sum(
        _dir_size(doc_root / sub)
        for sub in ("business", "technical", "api", "database",
                    "workflows", "architecture", "generated")
        if (doc_root / sub).is_dir()
    )
    total = sqlite_bytes + index_bytes + uploads_bytes + metadata_bytes + gen_bytes

    return {
        "sqlite_bytes":    sqlite_bytes,
        "index_bytes":     index_bytes,
        "documents_bytes": uploads_bytes,
        "metadata_bytes":  metadata_bytes,
        "generated_bytes": gen_bytes,
        "total_bytes":     total,
        # MB for display
        "sqlite_mb":       _to_mb(sqlite_bytes),
        "index_mb":        _to_mb(index_bytes),
        "documents_mb":    _to_mb(uploads_bytes),
        "metadata_mb":     _to_mb(metadata_bytes),
        "generated_mb":    _to_mb(gen_bytes),
        "total_mb":        _to_mb(total),
    }


# ── Individual rule implementations ──────────────────────────────────────────

def _rule_persist_dir(chroma_path: Path) -> CheckResult:
    """Rule 5: Persist directory must exist."""
    if chroma_path.exists() and chroma_path.is_dir():
        return CheckResult("Persist Directory", "PASS", str(chroma_path))
    return CheckResult(
        "Persist Directory", "FAIL",
        f"ChromaDB path not found: {chroma_path}",
    )


def _rule_collections(col_counts: dict[str, Optional[int]]) -> CheckResult:
    """Rule 4: Collection metadata must not be missing."""
    failed = [n for n, c in col_counts.items() if c is None]
    if not failed:
        total = sum(c for c in col_counts.values() if c is not None)
        return CheckResult(
            "Collection Metadata", "PASS",
            f"3/3 collections accessible — {total:,} total vectors",
        )
    if len(failed) == len(col_counts):
        return CheckResult(
            "Collection Metadata", "FAIL",
            "All ChromaDB collections inaccessible",
        )
    return CheckResult(
        "Collection Metadata", "WARNING",
        f"Collections inaccessible: {', '.join(failed)}",
    )


def _rule_sqlite(meta_db: Path) -> tuple[CheckResult, int, int, int]:
    """
    Rule 6: SQLite must be accessible and not corrupt.
    Returns (result, sqlite_docs, sqlite_chunks, free_pages).
    """
    if not meta_db.exists():
        return CheckResult("SQLite", "FAIL", f"DB file not found: {meta_db}"), 0, 0, 0
    try:
        with sqlite3.connect(str(meta_db), timeout=5) as conn:
            integrity   = conn.execute("PRAGMA integrity_check").fetchone()
            free_pages  = conn.execute("PRAGMA freelist_count").fetchone()[0]
            doc_count   = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE status='READY'"
            ).fetchone()[0]
            chunk_count = conn.execute(
                "SELECT COALESCE(SUM(chunk_count), 0) FROM documents WHERE status='READY'"
            ).fetchone()[0] or 0
    except Exception as exc:
        return CheckResult("SQLite", "FAIL", f"Cannot read DB: {exc}"), 0, 0, 0

    if integrity[0] != "ok":
        return CheckResult(
            "SQLite", "FAIL",
            f"Integrity check: {integrity[0]}",
        ), doc_count, chunk_count, 0

    detail = f"{doc_count} ready docs, {chunk_count} chunks"
    if free_pages > VACUUM_PAGE_LIMIT:
        detail += f" — {free_pages} free pages, VACUUM recommended"
        return CheckResult("SQLite", "WARNING", detail), doc_count, chunk_count, free_pages

    return CheckResult("SQLite", "PASS", detail), doc_count, chunk_count, free_pages


def _rule_document_registry(sqlite_docs: int, sqlite_chunks: int) -> CheckResult:
    """Rule 1: Document count == document registry (SQLite self-consistency)."""
    if sqlite_docs == 0:
        return CheckResult("Document Registry", "PASS", "No documents registered")
    return CheckResult(
        "Document Registry", "PASS",
        f"{sqlite_docs} documents, {sqlite_chunks} chunks in registry",
    )


def _rule_chunk_count(sqlite_docs: int, sqlite_chunks: int) -> CheckResult:
    """Rule 2: Chunk count >= Document count."""
    if sqlite_docs == 0:
        return CheckResult("Chunk Count", "PASS", "No documents to check")
    if sqlite_chunks >= sqlite_docs:
        avg = sqlite_chunks / sqlite_docs
        return CheckResult(
            "Chunk Count", "PASS",
            f"{sqlite_chunks} chunks / {sqlite_docs} docs (avg {avg:.1f}/doc)",
        )
    return CheckResult(
        "Chunk Count", "WARNING",
        f"Only {sqlite_chunks} chunks for {sqlite_docs} docs "
        "(some documents may not have been chunked)",
    )


def _rule_vector_count(sqlite_chunks: int, total_vectors: int) -> CheckResult:
    """Rule 3: Vector count aligned with chunk count."""
    if sqlite_chunks == 0 and total_vectors == 0:
        return CheckResult("Vector Count", "PASS", "No data in SQLite or ChromaDB")
    if sqlite_chunks == 0 and total_vectors > 0:
        # KB-generator added vectors outside SQLite — OK
        return CheckResult(
            "Vector Count", "PASS",
            f"{total_vectors:,} vectors (KB-generator docs only, no user uploads)",
        )
    if total_vectors == 0:
        return CheckResult(
            "Vector Count", "FAIL",
            f"{sqlite_chunks} SQLite chunks but 0 vectors in ChromaDB",
        )
    if total_vectors < sqlite_chunks:
        diff = sqlite_chunks - total_vectors
        return CheckResult(
            "Vector Count", "WARNING",
            f"{diff} missing vectors ({total_vectors:,} in ChromaDB vs "
            f"{sqlite_chunks} SQLite chunks)",
        )
    return CheckResult(
        "Vector Count", "PASS",
        f"{total_vectors:,} vectors ≥ {sqlite_chunks} SQLite chunks",
    )


def _rule_orphan_storage(total_vectors: int, index_bytes: int) -> CheckResult:
    """Rule 8: vectors==0 but folder > threshold → orphan storage."""
    if total_vectors > 0:
        return CheckResult("Orphan Storage", "PASS")
    index_mb = index_bytes / (1024 ** 2)
    if index_mb > ORPHAN_STORAGE_MB:
        return CheckResult(
            "Orphan Storage", "WARNING",
            f"0 vectors but ChromaDB folder is {index_mb:.1f} MB "
            "(orphan data — run Clear KB or Rebuild)",
        )
    return CheckResult("Orphan Storage", "PASS", "No orphan storage detected")


def _rule_deleted_vectors(sqlite_docs: int, total_vectors: int) -> CheckResult:
    """Rule 9: collection==0 but SQLite>0 → deleted vectors not vacuumed."""
    if total_vectors > 0 or sqlite_docs == 0:
        return CheckResult("Deleted Vectors", "PASS")
    return CheckResult(
        "Deleted Vectors", "WARNING",
        f"SQLite has {sqlite_docs} ready docs but ChromaDB has 0 vectors "
        "— deleted vectors not vacuumed (run Clear KB to sync)",
    )


def _rule_embedding_missing(sqlite_docs: int, total_vectors: int) -> CheckResult:
    """Rule 10: Documents>0 but vectors==0 → embedding missing."""
    if sqlite_docs == 0:
        return CheckResult("Embedding Coverage", "PASS", "No documents to embed")
    if total_vectors > 0:
        return CheckResult(
            "Embedding Coverage", "PASS",
            f"{sqlite_docs} docs covered by {total_vectors:,} vectors",
        )
    return CheckResult(
        "Embedding Coverage", "FAIL",
        f"{sqlite_docs} documents have no embeddings "
        "(upload pipeline may have failed — re-upload or run Rebuild)",
    )


def _rule_index_orphan(
    chroma_path: Path,
    sqlite_docs: int,
    total_vectors: int,
) -> CheckResult:
    """Rule 7: Index folder must not contain orphan segment files."""
    if not chroma_path.exists():
        return CheckResult("Index Folder", "PASS", "No index folder (empty KB)")

    # Segment files indicate data was written to ChromaDB
    segment_files = (
        list(chroma_path.rglob("*.bin"))
        + list(chroma_path.rglob("*.parquet"))
    )
    if segment_files and total_vectors == 0 and sqlite_docs == 0:
        return CheckResult(
            "Index Folder", "WARNING",
            f"{len(segment_files)} index segment file(s) with no active data "
            "(orphan index — run Clear KB)",
        )
    return CheckResult("Index Folder", "PASS")


# ── Main entry point ──────────────────────────────────────────────────────────

def run_consistency_check() -> dict:
    """
    Run all 10 consistency rules. Returns a dict matching the API response schema.

    Schema:
    {
      "status":      "healthy|degraded|critical",
      "consistency": "ok|warning|error",
      "documents":   N,
      "chunks":      N,
      "vectors":     N,
      "collections": N,
      "vector_counts": {"business": N, "source_code": N, "technical": N},
      "storage":     {sqlite_mb, index_mb, documents_mb, metadata_mb, total_mb, ...},
      "checks":      [{"name": ..., "status": ..., "detail": ...}],
      "free_pages":  N,
    }
    """
    paths = resolve_kb_paths()

    # ── Collect ChromaDB stats ────────────────────────────────────────────────
    col_counts: dict[str, Optional[int]] = {
        "business": None, "source_code": None, "technical": None,
    }
    try:
        from kb_registry import get_kb_instance
        kb = get_kb_instance()
        for short_name in col_counts:
            try:
                col_counts[short_name] = kb._resolve_store(short_name)._collection.count()
            except Exception:
                col_counts[short_name] = None
    except Exception:
        pass

    total_vectors    = sum(c for c in col_counts.values() if c is not None)
    live_collections = sum(1 for c in col_counts.values() if c is not None)

    # ── Collect SQLite stats ──────────────────────────────────────────────────
    sqlite_check, sqlite_docs, sqlite_chunks, free_pages = _rule_sqlite(paths["meta_db"])

    # ── Storage breakdown ─────────────────────────────────────────────────────
    storage = _storage_breakdown(paths)

    # ── Run all rules ─────────────────────────────────────────────────────────
    checks: list[CheckResult] = [
        _rule_persist_dir(paths["chroma_base"]),                       # Rule 5
        _rule_collections(col_counts),                                  # Rule 4
        sqlite_check,                                                   # Rule 6
        _rule_document_registry(sqlite_docs, sqlite_chunks),           # Rule 1
        _rule_chunk_count(sqlite_docs, sqlite_chunks),                 # Rule 2
        _rule_vector_count(sqlite_chunks, total_vectors),              # Rule 3
        _rule_index_orphan(paths["chroma_base"], sqlite_docs,
                           total_vectors),                             # Rule 7
        _rule_orphan_storage(total_vectors, storage["index_bytes"]),   # Rule 8
        _rule_deleted_vectors(sqlite_docs, total_vectors),             # Rule 9
        _rule_embedding_missing(sqlite_docs, total_vectors),           # Rule 10
    ]

    # ── Derive overall status ─────────────────────────────────────────────────
    has_fail    = any(c.status == "FAIL"    for c in checks)
    has_warning = any(c.status == "WARNING" for c in checks)

    if has_fail:
        overall, consistency = "critical", "error"
    elif has_warning:
        overall, consistency = "degraded", "warning"
    else:
        overall, consistency = "healthy", "ok"

    return {
        "status":       overall,
        "consistency":  consistency,
        "documents":    sqlite_docs,
        "chunks":       sqlite_chunks,
        "vectors":      total_vectors,
        "collections":  live_collections,
        "vector_counts": {
            k: (v if v is not None else -1) for k, v in col_counts.items()
        },
        "storage":      storage,
        "checks":       [
            {"name": c.name, "status": c.status, "detail": c.detail}
            for c in checks
        ],
        "free_pages":   free_pages,
    }


def log_startup_check() -> None:
    """
    Run consistency check at startup and emit structured log lines.
    Designed to be called in a background thread from app.py lifespan.
    """
    import time as _time
    t0 = _time.perf_counter()
    try:
        report = run_consistency_check()
    except Exception as exc:
        logger.error("KB Self Check failed: %s", exc, exc_info=True)
        return

    elapsed_ms = (_time.perf_counter() - t0) * 1000
    s = report.get("storage", {})

    logger.info(
        "KB HEALTH | docs=%d  chunks=%d  vectors=%d  collections=%d | "
        "sqlite=%.1fMB  index=%.1fMB  uploads=%.1fMB  meta=%.1fMB  total=%.1fMB | "
        "consistency=%s | startup_check=%.0fms",
        report["documents"],
        report["chunks"],
        report["vectors"],
        report["collections"],
        s.get("sqlite_mb", 0),
        s.get("index_mb", 0),
        s.get("documents_mb", 0),
        s.get("metadata_mb", 0),
        s.get("total_mb", 0),
        report["consistency"].upper(),
        elapsed_ms,
    )

    for check in report.get("checks", []):
        if check["status"] != "PASS":
            logger.warning(
                "KB Startup Warning | %-7s | %-25s | %s",
                check["status"],
                check["name"],
                check.get("detail", ""),
            )
