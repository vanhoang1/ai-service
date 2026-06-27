"""
api/v1/kb.py — Knowledge Base Management API.

Endpoints:
    GET    /kb/status              → overview stats
    GET    /kb/health              → detailed health: paths, sizes, embedding model
    GET    /kb/statistics          → extended stats: docs + ChromaDB counts + pipeline state
    GET    /kb/collections         → list all ChromaDB collections with vector counts
    GET    /kb/documents           → list all managed documents
    GET    /kb/document/{id}       → single doc + chunk list
    GET    /kb/search              → semantic search with priority weighting
    GET    /kb/upload-status/{id}  → poll upload progress
    GET    /kb/rebuild-status      → poll kb-generator rebuild progress
    GET    /kb/debug               → confirm dashboard + builder use same DB path/collection
    GET    /kb/config              → read KB config from .env

    POST   /kb/upload              → upload new document
    POST   /kb/reindex/{id}        → re-index a single document
    POST   /kb/rebuild             → trigger full KB rebuild via kb-generator
    POST   /kb/scan                → trigger incremental document scan
    POST   /kb/cancel              → release the indexing lock
    POST   /kb/config              → save KB config keys to .env
    POST   /kb/storage/validate    → validate a storage path (write permission, space)
    POST   /kb/storage/migrate     → migrate ChromaDB to new path (copy/move/path-only)

    PATCH  /kb/config              → partial config update (individual keys only)

    DELETE /kb/document/{id}       → delete single document
    DELETE /kb/documents           → delete selected documents (body: list of IDs)
    DELETE /kb/collection/{name}   → clear a single ChromaDB collection
    DELETE /kb/all                 → clear all vectors + metadata (token: DELETE ALL)
    DELETE /kb/reset               → wipe entire KB including generated docs (token: DELETE KB)
"""
from __future__ import annotations

import os
import re as _re
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import kb_meta_db as meta
from kb_meta_db import PRIORITY_WEIGHTS, try_acquire_index_lock, release_index_lock

router = APIRouter(prefix="/api/v1/kb", tags=["knowledge-base"])

# ── In-memory task progress (upload queue) ────────────────────────────────────

_tasks: dict[str, dict] = {}  # task_id → {status, stage, progress, message, document_id}
_tasks_lock = threading.Lock()


def _update_task(task_id: str, **kwargs) -> None:
    with _tasks_lock:
        if task_id in _tasks:
            _tasks[task_id].update(kwargs)


def _new_task(doc_id: str) -> str:
    import uuid
    task_id = str(uuid.uuid4())
    with _tasks_lock:
        _tasks[task_id] = {
            "task_id":    task_id,
            "document_id": doc_id,
            "status":     "queued",
            "stage":      "Queued",
            "progress":   0,
            "message":    "Waiting for indexing slot",
        }
    # Clean old tasks (keep last 50)
    with _tasks_lock:
        if len(_tasks) > 60:
            oldest = sorted(_tasks.keys())[:-50]
            for k in oldest:
                del _tasks[k]
    return task_id


# ── Supported extensions ──────────────────────────────────────────────────────

_SUPPORTED_EXT = {".md", ".txt", ".pdf", ".docx", ".xlsx", ".xls", ".csv", ".json"}


def _infer_collection(filename: str) -> str:
    return "business_collection"  # all user uploads go to business


# ── Background indexing task ──────────────────────────────────────────────────

def _run_indexing(
    task_id:    str,
    doc_id:     str,
    saved_path: Path,
    priority:   str,
) -> None:
    """Worker thread: chunk → embed → index. Updates task progress + DB status."""
    acquired = try_acquire_index_lock()
    if not acquired:
        _update_task(task_id, status="failed", stage="Blocked",
                     message="Another indexing job is already running. Try again later.")
        meta.update_document_status(doc_id, "FAILED",
                                    error_msg="Concurrent indexing not allowed")
        meta.log_action("UPLOAD_FAILED", doc_id, saved_path.name,
                        "Blocked by concurrent indexing lock")
        return

    try:
        weight = PRIORITY_WEIGHTS.get(priority.upper(), 1.0)

        _update_task(task_id, status="running", stage="Processing", progress=5,
                     message="Reading file...")
        meta.update_document_status(doc_id, "PROCESSING")

        ext = saved_path.suffix.lower()

        # ── Chunking ──────────────────────────────────────────────────────────
        _update_task(task_id, stage="Chunking", progress=20, message="Splitting into chunks...")

        raw_text: Optional[str] = None

        if ext == ".docx":
            try:
                from docx import Document as DocxDocument
                doc = DocxDocument(str(saved_path))
                raw_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            except ImportError:
                raw_text = saved_path.read_text(encoding="utf-8", errors="replace")

        elif ext in (".csv",):
            raw_text = saved_path.read_text(encoding="utf-8", errors="replace")

        elif ext == ".json":
            import json as _json
            try:
                data = _json.loads(saved_path.read_text(encoding="utf-8", errors="replace"))
                raw_text = _json.dumps(data, ensure_ascii=False, indent=2)
            except Exception:
                raw_text = saved_path.read_text(encoding="utf-8", errors="replace")

        # For .md, .txt, .pdf, .xlsx — ingest_single_file handles them natively.
        # For docx/csv/json we pass pre_cleaned_content.

        # ── Embedding ─────────────────────────────────────────────────────────
        _update_task(task_id, stage="Embedding", progress=50, message="Creating embeddings...")

        from kb_registry import get_kb_instance
        kb = get_kb_instance()

        extra = {
            "document_id":    doc_id,
            "priority":       priority.upper(),
            "priority_weight": weight,
            "source_type":    "upload",
        }

        if raw_text is not None:
            # For docx/csv/json: use business splitter manually
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            from langchain_core.documents import Document
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            chunks   = splitter.split_text(raw_text)
            docs = [
                Document(
                    page_content=c,
                    metadata={
                        "source":       str(saved_path),
                        "file_name":    saved_path.name,
                        "file_type":    ext,
                        "chunk_index":  i,
                        "total_chunks": len(chunks),
                        "collection":   "business_collection",
                        **extra,
                    },
                )
                for i, c in enumerate(chunks)
            ]
            _update_task(task_id, stage="Indexing", progress=70, message="Writing to vector store...")
            kb._get_business_store.add_documents(docs)
            chunk_count = len(docs)
        else:
            # .md, .txt, .pdf, .xlsx — delegate to ingest_single_file
            _update_task(task_id, stage="Indexing", progress=70, message="Writing to vector store...")
            chunk_count = kb.ingest_single_file(
                file_path=str(saved_path),
                collection_type="business",
                extra_metadata=extra,
            )

        if chunk_count == 0:
            raise ValueError("No chunks were generated — file may be empty or unsupported")

        _update_task(task_id, stage="Completed", progress=100, status="completed",
                     message=f"Done — {chunk_count} chunks indexed")
        meta.update_document_status(doc_id, "READY", chunk_count=chunk_count)
        meta.log_action("UPLOAD", doc_id, saved_path.name,
                        f"priority={priority}, chunks={chunk_count}")

    except Exception as exc:
        err = str(exc)[:300]
        _update_task(task_id, status="failed", stage="Failed", progress=0, message=err)
        meta.update_document_status(doc_id, "FAILED", error_msg=err)
        meta.log_action("UPLOAD_FAILED", doc_id, saved_path.name, err)
    finally:
        release_index_lock()


def _run_reindex(task_id: str, doc_id: str, saved_path: Path, priority: str) -> None:
    """Re-index: delete old chunks → re-ingest."""
    acquired = try_acquire_index_lock()
    if not acquired:
        _update_task(task_id, status="failed", stage="Blocked",
                     message="Another indexing job is already running.")
        meta.update_document_status(doc_id, "FAILED", error_msg="Concurrent lock")
        return
    try:
        _update_task(task_id, status="running", stage="Deleting old chunks", progress=10,
                     message="Removing stale vectors...")
        meta.update_document_status(doc_id, "PROCESSING")

        from kb_registry import get_kb_instance
        kb = get_kb_instance()

        # Delete chunks by document_id
        _delete_chroma_by_doc_id(kb, doc_id)

        # Re-ingest
        _update_task(task_id, stage="Re-embedding", progress=40, message="Re-embedding...")
        extra = {
            "document_id":    doc_id,
            "priority":       priority.upper(),
            "priority_weight": PRIORITY_WEIGHTS.get(priority.upper(), 1.0),
            "source_type":    "upload",
        }
        chunk_count = kb.ingest_single_file(
            file_path=str(saved_path),
            collection_type="business",
            extra_metadata=extra,
        )
        _update_task(task_id, stage="Completed", progress=100, status="completed",
                     message=f"Re-indexed — {chunk_count} chunks")
        meta.update_document_status(doc_id, "READY", chunk_count=chunk_count)
        meta.log_action("REINDEX", doc_id, saved_path.name,
                        f"chunks={chunk_count}")
    except Exception as exc:
        err = str(exc)[:300]
        _update_task(task_id, status="failed", stage="Failed", progress=0, message=err)
        meta.update_document_status(doc_id, "FAILED", error_msg=err)
        meta.log_action("REINDEX_FAILED", doc_id, saved_path.name, err)
    finally:
        release_index_lock()


# ── Helper: delete ChromaDB chunks by document_id ────────────────────────────

def _delete_chroma_by_doc_id(kb, doc_id: str) -> int:
    """Delete all ChromaDB chunks whose metadata.document_id == doc_id (all collections)."""
    from kb_collection_registry import all_collection_names
    deleted = 0
    for col_name in all_collection_names():
        try:
            store = kb._resolve_store(col_name)
            col   = store._collection
            results = col.get(where={"document_id": doc_id}, include=[])
            ids = results.get("ids", [])
            if ids:
                col.delete(ids=ids)
                deleted += len(ids)
        except Exception:
            pass
    return deleted


# ── ChromaDB stats (Phase 5/10 — registry-driven, 4 collections) ─────────────

def _chroma_stats() -> dict:
    """
    Vector counts from ChromaDB — one entry per registered collection.
    Returns:
      {
        "business": int, "technical": int, "source_code": int, "prompt": int,
        "by_collection": {"business_collection": int, ...},
        "total": int
      }
    """
    from kb_collection_registry import REGISTRY
    try:
        from kb_registry import get_kb_instance
        kb = get_kb_instance()
        by_col: dict[str, int] = {}
        for col_name in REGISTRY:
            try:
                by_col[col_name] = kb._resolve_store(col_name)._collection.count()
            except Exception:
                by_col[col_name] = 0
        total = sum(by_col.values())
        # Short-name aliases for backward compat
        return {
            "business":     by_col.get("business_collection",    0),
            "technical":    by_col.get("technical_collection",   0),
            "source_code":  by_col.get("source_code_collection", 0),
            "prompt":       by_col.get("prompt_collection",      0),
            "by_collection": by_col,
            "total":        total,
        }
    except Exception:
        from kb_collection_registry import all_collection_names
        return {
            "business": 0, "technical": 0, "source_code": 0, "prompt": 0,
            "by_collection": {c: 0 for c in all_collection_names()},
            "total": 0,
        }


def _chroma_size_bytes() -> int:
    """Estimate ChromaDB disk size."""
    from kb_config import get_kb_path
    total = 0
    chroma_base = get_kb_path()
    if chroma_base.exists():
        for f in chroma_base.rglob("*"):
            try:
                if f.is_file():
                    total += f.stat().st_size
            except Exception:
                pass
    return total


def _collections_detail(chroma_stats: dict) -> list[dict]:
    """
    Phase 5: return per-collection detail list for dashboard cards.
    Each entry: {name, display_name, display_color, description, vectors, is_investigation_target}
    """
    from kb_collection_registry import REGISTRY
    by_col = chroma_stats.get("by_collection", {})
    detail = []
    for col_name, spec in REGISTRY.items():
        detail.append({
            "name":                    col_name,
            "display_name":            spec.display_name,
            "display_color":           spec.display_color,
            "description":             spec.description,
            "vectors":                 by_col.get(col_name, 0),
            "is_investigation_target": spec.is_investigation_target,
        })
    return detail


# =============================================================================
# ENDPOINTS
# =============================================================================

# ── GET /kb/status ────────────────────────────────────────────────────────────
@router.get("/status")
async def kb_status():
    """
    Lightweight KB status. Separates logical data from physical storage.
    No consistency checks — use GET /health for full consistency report.
    """
    from kb_consistency import resolve_kb_paths, _dir_size, _file_size

    db_stats     = meta.get_stats()
    chroma_stats = _chroma_stats()
    indexing     = meta.is_indexing()
    paths        = resolve_kb_paths()

    doc_count   = db_stats.get("total_documents", 0) or 0
    chunk_count = db_stats.get("total_chunks", 0) or 0
    vec_count   = chroma_stats["total"]

    sqlite_bytes  = _file_size(paths["meta_db"])
    index_bytes   = _dir_size(paths["chroma_base"])
    uploads_bytes = _dir_size(paths["uploads_dir"])
    meta_bytes    = _dir_size(paths["document_root"] / "cache")
    total_bytes   = sqlite_bytes + index_bytes + uploads_bytes + meta_bytes

    return {
        "status":          "INDEXING" if indexing else "READY",
        "indexing_active": indexing,
        # Logical data (what KB contains)
        "documents":       doc_count,
        "chunks":          chunk_count,
        "vectors":         vec_count,
        "logical": {
            "documents":       doc_count,
            "chunks":          chunk_count,
            "vectors":         vec_count,
            "collections":     len(chroma_stats),
            "embedding_model": os.getenv("LLM_EMBEDDING_MODEL", "bge-m3"),
        },
        # Physical storage (what disk holds)
        "physical": {
            "sqlite_bytes":    sqlite_bytes,
            "index_bytes":     index_bytes,
            "documents_bytes": uploads_bytes,
            "metadata_bytes":  meta_bytes,
            "total_bytes":     total_bytes,
            "sqlite_mb":       round(sqlite_bytes  / (1024**2), 2),
            "index_mb":        round(index_bytes   / (1024**2), 2),
            "documents_mb":    round(uploads_bytes / (1024**2), 2),
            "metadata_mb":     round(meta_bytes    / (1024**2), 2),
            "total_mb":        round(total_bytes   / (1024**2), 2),
        },
        # Legacy fields (backward compat)
        "size_bytes":      total_bytes,
        "size_gb":         round(total_bytes / (1024**3), 3),
        "last_updated":    db_stats.get("last_updated"),
        # Phase 5: per-collection breakdown with display metadata
        "collections":     chroma_stats,
        "collections_detail": _collections_detail(chroma_stats),
        "doc_status": {
            "ready":      db_stats.get("ready_count", 0) or 0,
            "processing": db_stats.get("processing_count", 0) or 0,
            "failed":     db_stats.get("failed_count", 0) or 0,
        },
    }


# ── GET /kb/documents ─────────────────────────────────────────────────────────
@router.get("/documents")
async def kb_list_documents(limit: int = 200):
    return {"documents": meta.list_documents(limit=limit)}


# ── GET /kb/document/{id} — single doc + chunks ───────────────────────────────
@router.get("/document/{doc_id}")
async def kb_get_document(doc_id: str, max_chunks: int = 50):
    doc = meta.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # Fetch chunks from ChromaDB
    chunks = []
    try:
        from kb_registry import get_kb_instance
        kb = get_kb_instance()
        col = kb._get_business_store._collection
        results = col.get(
            where={"document_id": doc_id},
            include=["documents", "metadatas"],
            limit=max_chunks,
        )
        for i, (text, meta_d) in enumerate(
            zip(results.get("documents", []), results.get("metadatas", []))
        ):
            chunks.append({
                "chunk_index": meta_d.get("chunk_index", i),
                "text":        text[:500],
                "text_full":   text,
                "metadata":    meta_d,
            })
        chunks.sort(key=lambda c: c["chunk_index"])
    except Exception as exc:
        chunks = [{"error": str(exc)}]

    return {**doc, "chunks": chunks}


# ── GET /kb/upload-status/{task_id} ──────────────────────────────────────────
@router.get("/upload-status/{task_id}")
async def kb_upload_status(task_id: str):
    with _tasks_lock:
        task = _tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return task


# ── GET /kb/search ────────────────────────────────────────────────────────────
@router.get("/search")
async def kb_search(
    query:      str,
    top_k:      int    = 5,
    collection: str    = "business",
):
    """Semantic search with priority re-ranking."""
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty")

    try:
        from kb_registry import get_kb_instance
        kb = get_kb_instance()

        # Fetch more candidates then re-rank by priority
        fetch_k = min(top_k * 4, 40)
        raw     = kb.query_knowledge(collection, query, top_k=fetch_k)

        # Apply priority weighting
        for item in raw:
            weight = float(item["metadata"].get("priority_weight", 1.0))
            item["weighted_score"] = round(item["score"] * weight, 4)
            item["priority"]       = item["metadata"].get("priority", "NORMAL")
            item["priority_weight"] = weight

        raw.sort(key=lambda r: r["weighted_score"], reverse=True)
        top = raw[:top_k]
        for i, r in enumerate(top, 1):
            r["rank"] = i

        return {"query": query, "results": top, "total_fetched": len(raw)}

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── POST /kb/upload ───────────────────────────────────────────────────────────
@router.post("/upload")
async def kb_upload(
    background_tasks: BackgroundTasks,
    file:       UploadFile = File(...),
    priority:   str        = Form("NORMAL"),
    uploaded_by: str       = Form("dashboard"),
):
    ext = Path(file.filename or "unknown.bin").suffix.lower()
    if ext not in _SUPPORTED_EXT:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {sorted(_SUPPORTED_EXT)}",
        )

    if priority.upper() not in PRIORITY_WEIGHTS:
        raise HTTPException(status_code=400, detail=f"Invalid priority: {priority}")

    # Save file
    _uploads = meta.get_uploads_dir()
    _uploads.mkdir(parents=True, exist_ok=True)
    content = await file.read()
    file_size = len(content)

    import uuid as _uuid
    doc_id    = str(_uuid.uuid4())
    safe_name = f"{doc_id}_{Path(file.filename or 'upload').name}"
    save_path = _uploads / safe_name
    save_path.write_bytes(content)

    # Insert metadata record directly with our doc_id
    import time as _time
    weight = PRIORITY_WEIGHTS.get(priority.upper(), 1.0)
    with meta._db_lock, meta._connect() as conn:
        conn.execute(
            """
            INSERT INTO documents
              (document_id, filename, saved_path, priority, priority_weight,
               file_size_bytes, uploaded_by, uploaded_at, status, collection)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', 'business_collection')
            """,
            (doc_id, file.filename or safe_name, str(save_path),
             priority.upper(), weight, file_size, uploaded_by, _time.time()),
        )

    task_id = _new_task(doc_id)
    background_tasks.add_task(_run_indexing, task_id, doc_id, save_path, priority)

    return {
        "document_id": doc_id,
        "task_id":     task_id,
        "filename":    file.filename,
        "priority":    priority.upper(),
        "file_size":   file_size,
        "status":      "queued",
        "message":     "Upload received — indexing started in background",
    }


# ── POST /kb/reindex/{doc_id} ─────────────────────────────────────────────────
@router.post("/reindex/{doc_id}")
async def kb_reindex(doc_id: str, background_tasks: BackgroundTasks):
    doc = meta.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    saved_path = Path(doc.get("saved_path") or "")
    if not saved_path.exists():
        raise HTTPException(
            status_code=409,
            detail="Original file not found on disk — cannot re-index",
        )

    if meta.is_indexing():
        raise HTTPException(status_code=409, detail="KB indexing already running")

    task_id = _new_task(doc_id)
    background_tasks.add_task(
        _run_reindex, task_id, doc_id, saved_path, doc.get("priority", "NORMAL")
    )
    return {"task_id": task_id, "document_id": doc_id, "status": "queued"}


# ── DELETE /kb/document/{doc_id} ─────────────────────────────────────────────
@router.delete("/document/{doc_id}")
async def kb_delete_document(doc_id: str):
    doc = meta.delete_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # Delete ChromaDB chunks
    try:
        from kb_registry import get_kb_instance
        deleted = _delete_chroma_by_doc_id(get_kb_instance(), doc_id)
    except Exception:
        deleted = 0

    # Delete file from disk
    saved_path = Path(doc.get("saved_path") or "")
    if saved_path.exists():
        saved_path.unlink(missing_ok=True)

    meta.log_action("DELETE", doc_id, doc.get("filename", ""), f"chunks_deleted={deleted}")
    return {"deleted": True, "document_id": doc_id, "chunks_deleted": deleted}


# ── DELETE /kb/documents — multi-select ──────────────────────────────────────
class BulkDeleteRequest(BaseModel):
    document_ids: list[str]


@router.delete("/documents")
async def kb_delete_documents(req: BulkDeleteRequest):
    results = []
    for doc_id in req.document_ids:
        doc = meta.delete_document(doc_id)
        if not doc:
            results.append({"document_id": doc_id, "deleted": False, "error": "not found"})
            continue
        try:
            from kb_registry import get_kb_instance
            deleted = _delete_chroma_by_doc_id(get_kb_instance(), doc_id)
        except Exception:
            deleted = 0
        saved_path = Path(doc.get("saved_path") or "")
        if saved_path.exists():
            saved_path.unlink(missing_ok=True)
        meta.log_action("DELETE", doc_id, doc.get("filename", ""), f"bulk,chunks={deleted}")
        results.append({"document_id": doc_id, "deleted": True, "chunks_deleted": deleted})
    return {"results": results}


# ── DELETE /kb/reset ─────────────────────────────────────────────────────────
class ResetRequest(BaseModel):
    confirm_token: str  # must equal "DELETE KB"
    include_generated: bool = True  # also wipe generated markdown docs + cache


@router.delete("/reset")
async def kb_reset(req: ResetRequest):
    if req.confirm_token != "DELETE KB":
        raise HTTPException(
            status_code=400,
            detail="Confirmation token must be exactly: DELETE KB",
        )
    if meta.is_indexing():
        raise HTTPException(status_code=409, detail="KB indexing is currently running — stop it first")

    details: dict = {}

    # ── 1. Clear ChromaDB collections ─────────────────────────────────────────
    cleared_collections = 0
    try:
        from kb_registry import get_kb_instance
        kb = get_kb_instance()
        for col_name in ("business", "source_code", "technical"):
            try:
                kb.clear_collection(col_name)
                cleared_collections += 1
            except Exception:
                pass
    except Exception:
        pass
    details["cleared_collections"] = cleared_collections

    # ── 2. Delete uploaded files ───────────────────────────────────────────────
    _uploads = meta.get_uploads_dir()
    if _uploads.exists():
        shutil.rmtree(_uploads, ignore_errors=True)
        _uploads.mkdir(parents=True, exist_ok=True)

    # ── 3. Wipe metadata DB ───────────────────────────────────────────────────
    n_docs = meta.delete_all_documents()
    details["documents_removed"] = n_docs

    # ── 4. Clear generated markdown docs + knowledge cache ────────────────────
    if req.include_generated:
        doc_root = Path(os.getenv("DOCUMENT_ROOT",
                        str(Path(__file__).parent.parent.parent / "knowledge"))).resolve()
        removed_md = 0
        for subdir in ("business", "technical", "api", "database", "workflows",
                       "architecture", "generated"):
            d = doc_root / subdir
            if d.is_dir():
                for f in d.rglob("*"):
                    try:
                        if f.is_file():
                            f.unlink()
                            removed_md += 1
                    except Exception:
                        pass
        # Remove kb_initialized.flag so next startup rebuilds
        flag = doc_root / "cache" / "kb_initialized.flag"
        if flag.exists():
            flag.unlink(missing_ok=True)
        # Remove fingerprints DB
        fp_db = doc_root / "cache" / "fingerprints.db"
        if fp_db.exists():
            fp_db.unlink(missing_ok=True)
        details["generated_md_removed"] = removed_md

    # ── 5. Clear semantic / pipeline cache ────────────────────────────────────
    root = Path(__file__).parent.parent.parent
    for cache_file in ("semantic_cache.db", "pipeline_cache.db"):
        p = root / cache_file
        if p.exists():
            p.unlink(missing_ok=True)
            details[f"cleared_{cache_file}"] = True

    meta.log_action("RESET", details=str(details))

    # ── 6. Post-reset verification ────────────────────────────────────────────
    from kb_consistency import run_consistency_check
    verify  = run_consistency_check()
    warnings = [
        f"{c['name']}: {c['detail']}"
        for c in verify["checks"]
        if c["status"] in ("WARNING", "FAIL") and c["detail"]
    ]
    if verify["storage"].get("index_bytes", 0) > 0:
        warnings.append(
            f"Old index storage still exists "
            f"({verify['storage'].get('index_mb', 0):.1f} MB) — run Rebuild to reclaim"
        )

    return {
        "reset":    True,
        "message":  "Knowledge Base completely wiped",
        "details":  details,
        "verified": {
            "documents":  verify["documents"],
            "chunks":     verify["chunks"],
            "vectors":    verify["vectors"],
            "consistency": verify["consistency"],
        },
        "warnings": warnings,
    }


# =============================================================================
# ADMIN ENDPOINTS: HEALTH / REBUILD / CONFIG / STORAGE
# =============================================================================

# ── Helpers ───────────────────────────────────────────────────────────────────

def _env_file() -> Path:
    return Path(__file__).parent.parent.parent / ".env"


def _read_env_file() -> dict:
    env: dict = {}
    p = _env_file()
    if not p.exists():
        return env
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            env[k.strip()] = v.strip()
    return env


def _write_env_var(key: str, value: str) -> None:
    """Upsert a key=value line in .env."""
    p = _env_file()
    content = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
    pattern = rf"^{_re.escape(key)}\s*=.*$"
    new_line = f"{key}={value}"
    if _re.search(pattern, content, _re.MULTILINE):
        content = _re.sub(pattern, new_line, content, flags=_re.MULTILINE)
    else:
        content = content.rstrip("\n") + f"\n{new_line}\n"
    p.write_text(content, encoding="utf-8")


def _dir_size(path: Path) -> int:
    total = 0
    if path.exists():
        for f in path.rglob("*"):
            try:
                if f.is_file():
                    total += f.stat().st_size
            except Exception:
                pass
    return total


def _free_space(path: Path) -> int:
    try:
        p = path if path.exists() else path.parent
        p.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(p).free
    except Exception:
        return 0


_KB_CONFIG_KEYS = [
    "KB_CHROMA_PATH", "KB_UPLOADS_DIR", "KB_META_DB_PATH",
    "DOCUMENT_ROOT", "SOURCE_CODE_ROOT",
    "KB_AUTO_BOOTSTRAP", "KB_REBUILD_ON_START", "KB_WATCH_MODE", "KB_READ_ONLY",
    "LLM_EMBEDDING_MODEL", "LLM_EMBEDDING_PROVIDER",
]


# ── GET /kb/health ────────────────────────────────────────────────────────────
@router.get("/health")
async def kb_health():
    """
    Full KB health report: consistency checks, storage breakdown, build info.

    Response schema:
      status       — "healthy" | "degraded" | "critical"
      consistency  — "ok" | "warning" | "error"
      documents    — SQLite ready-doc count
      chunks       — SQLite chunk count (user uploads only)
      vectors      — ChromaDB total vector count (all sources)
      collections  — number of accessible ChromaDB collections
      vector_counts — per-collection vector counts
      storage       — logical storage breakdown in MB
      checks        — list of {name, status, detail} per rule
      paths         — resolved KB paths (from env, not hardcoded)
      embedding_*   — active embedding model/provider
      is_initialized, last_build_time, kb_generator
    """
    from kb_consistency import run_consistency_check, resolve_kb_paths

    report    = run_consistency_check()
    kb_paths  = resolve_kb_paths()

    # Build info from kb_initialized.flag
    doc_root   = kb_paths["document_root"]
    flag       = doc_root / "cache" / "kb_initialized.flag"
    last_build = None
    is_init    = flag.exists()
    if is_init:
        try:
            import json as _json
            data = _json.loads(flag.read_text(encoding="utf-8", errors="replace"))
            last_build = data.get("built_at") or flag.stat().st_mtime
        except Exception:
            last_build = flag.stat().st_mtime

    # KB generator live status
    kb_gen: dict = {}
    try:
        from kb_generator import get_kb_generator
        kb_gen = get_kb_generator().get_status()
    except Exception:
        pass

    # Generated markdown file count
    generated_md = sum(
        1 for sub in ("business", "technical", "api", "database",
                      "workflows", "architecture", "generated")
        for _ in (doc_root / sub).rglob("*.md")
        if (doc_root / sub).is_dir()
    )

    return {
        **report,
        # Augmented fields not included in consistency report
        "paths": {
            "chroma_path":   str(kb_paths["chroma_base"]),
            "uploads_path":  str(kb_paths["uploads_dir"]),
            "document_root": str(doc_root),
            "meta_db_path":  str(kb_paths["meta_db"]),
        },
        "embedding_model":    os.getenv("LLM_EMBEDDING_MODEL",    "bge-m3"),
        "embedding_provider": os.getenv("LLM_EMBEDDING_PROVIDER", "ollama"),
        "is_initialized":     is_init,
        "last_build_time":    last_build,
        "kb_generator":       kb_gen,
        "generated_md_count": generated_md,
        "free_space_bytes":   _free_space(kb_paths["chroma_base"]),
        # Legacy compat: old Dashboard reads health.counts and health.collections
        "counts": {
            "documents":    report["documents"],
            "chunks":       report["chunks"],
            "vectors":      report["vectors"],
            "generated_md": generated_md,
        },
        "collections": {
            **report["vector_counts"],
            "total": report["vectors"],
        },
    }


# ── POST /kb/rebuild ──────────────────────────────────────────────────────────
@router.post("/rebuild")
async def kb_rebuild():
    """
    Full KB rebuild:
      1. Stop guard — refuse if upload/indexing job is running.
      2. Clear ALL ChromaDB collections + verify count == 0.
      3. Wipe fingerprints.db so every source file is re-processed.
      4. Delete kb_initialized.flag.
      5. Start background rebuild in kb_generator.
      If step 2 fails, returns 500 and does NOT proceed to step 5.
    """
    if meta.is_indexing():
        raise HTTPException(
            status_code=409,
            detail="KB upload/indexing is running — finish it first",
        )
    try:
        from kb_generator import get_kb_generator
        # rebuild_knowledge_base() raises RuntimeError if collections can't be cleared
        started = get_kb_generator().rebuild_knowledge_base()
        if not started:
            raise HTTPException(status_code=409, detail="KB rebuild already in progress")
        return {
            "started": True,
            "message": (
                "KB rebuild started — all collections cleared, all files will be re-indexed. "
                "Poll GET /kb/rebuild-status for progress."
            ),
        }
    except HTTPException:
        raise
    except RuntimeError as exc:
        # Collection clear failed — safe to return 500 (running flag already reset)
        raise HTTPException(status_code=500, detail=f"Collection clear failed: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── POST /kb/commit-build ─────────────────────────────────────────────────────

class CommitBuildRequest(BaseModel):
    build_path: str


@router.post("/commit-build")
async def kb_commit_build(req: CommitBuildRequest):
    """
    Atomically publish a completed KB build into the live path.

    Called by kb_builder.py after Stage 4 (embedding) finishes.
    Running the publish from inside the server process is the only safe way
    on Windows: the server first closes its own Chroma clients (releasing
    SQLite WAL file handles), renames the build directory to live, then
    re-opens clients.  All pipeline doc merging, post-validation, and
    rollback-on-failure are handled by KBRegistry.publish().

    Body:
        build_path — absolute path to the completed kb_builder build directory
                     (typically <KB_CHROMA_PATH>_build)
    """
    from pathlib import Path as _Path
    build_path = _Path(req.build_path.strip()).resolve()

    if not build_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Build path not found: {build_path}",
        )

    from kb_registry import get_registry
    result = get_registry().publish(build_path)

    if not result.get("success"):
        raise HTTPException(
            status_code=500,
            detail=result.get("error", "publish failed"),
        )

    return result


# ── GET /kb/rebuild-status ────────────────────────────────────────────────────
@router.get("/rebuild-status")
async def kb_rebuild_status():
    """Poll kb-generator rebuild progress."""
    try:
        from kb_generator import get_kb_generator
        return get_kb_generator().get_status()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── POST /kb/smoke-test ───────────────────────────────────────────────────────
@router.post("/smoke-test")
async def kb_smoke_test():
    """Run post-rebuild smoke tests against the live KB."""
    try:
        from kb_smoke_tests import run_smoke_tests
        return run_smoke_tests(caller="api_smoke_test")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── GET /kb/debug ─────────────────────────────────────────────────────────────
@router.get("/debug")
async def kb_debug():
    """
    Diagnostic endpoint — confirms dashboard and KB builder are using the same database.

    Returns:
      active_kb_path      — ChromaDB directory currently in use
      active_collections  — per-collection names and vector counts
      meta_db_path        — SQLite path for document metadata (kb_meta_db)
      uploads_dir         — directory where uploaded files are stored
      document_count      — number of user-uploaded documents (from meta DB)
      chunk_count         — total vectors across ALL ChromaDB collections
      vector_count        — same as chunk_count (alias)
      last_rebuild_time   — timestamp of last kb_initialized.flag write
      kb_generator_phase  — current phase reported by kb_generator
      kb_generator_running — whether a rebuild is in progress
      indexing_lock_held  — whether upload indexing lock is currently held
    """
    from kb_config import get_kb_path

    # — ChromaDB paths and counts ──────────────────────────────────────────────
    chroma_path = get_kb_path()
    collections: dict = {}
    total_vectors = 0
    try:
        from kb_registry import get_kb_instance
        kb = get_kb_instance()

        # Phase 10: derive from registry — adding a collection auto-appears here
        from kb_collection_registry import all_collection_names
        for col_name in all_collection_names():
            try:
                store = kb._resolve_store(col_name)
                count = store._collection.count()
                name  = store._collection.name
                collections[col_name] = {"name": name, "count": count}
                total_vectors += count
            except Exception as exc:
                collections[col_name] = {"name": "?", "count": 0, "error": str(exc)}

    except Exception as exc:
        collections = {"error": str(exc)}

    # — Metadata DB ────────────────────────────────────────────────────────────
    db_stats = meta.get_stats()

    # — KB Generator status ────────────────────────────────────────────────────
    gen_status: dict = {}
    try:
        from kb_generator import get_kb_generator
        gen_status = get_kb_generator().get_status()
    except Exception as exc:
        gen_status = {"error": str(exc)}

    # — Last rebuild time from flag ────────────────────────────────────────────
    last_rebuild = None
    try:
        from kb_generator import KB_INITIALIZED_FLAG
        if KB_INITIALIZED_FLAG.exists():
            import json as _json
            data = _json.loads(KB_INITIALIZED_FLAG.read_text(encoding="utf-8", errors="replace"))
            last_rebuild = data.get("built_at") or KB_INITIALIZED_FLAG.stat().st_mtime
    except Exception:
        pass

    return {
        "active_kb_path":        str(chroma_path),
        "active_collections":    collections,
        "meta_db_path":          str(meta.get_db_path()),
        "uploads_dir":           str(meta.get_uploads_dir()),
        "document_count":        db_stats.get("total_documents", 0) or 0,
        "chunk_count":           total_vectors,
        "vector_count":          total_vectors,
        "last_rebuild_time":     last_rebuild,
        "kb_generator_phase":    gen_status.get("phase"),
        "kb_generator_running":  gen_status.get("running", False),
        "kb_read_only":          gen_status.get("read_only", False),
        "indexing_lock_held":    meta.is_indexing(),
        "note": (
            "document_count = user-uploaded documents only (kb_meta_db). "
            "chunk_count / vector_count = all ChromaDB vectors including KB-generator docs."
        ),
    }


# ── GET /kb/config ────────────────────────────────────────────────────────────
@router.get("/config")
async def kb_get_config():
    """Read KB configuration from running env + .env file."""
    file_env = _read_env_file()
    config   = {}
    for key in _KB_CONFIG_KEYS:
        config[key] = os.getenv(key) or file_env.get(key) or ""
    return {"config": config}


# ── POST /kb/config ───────────────────────────────────────────────────────────
class KBConfigRequest(BaseModel):
    config: dict


@router.post("/config")
async def kb_save_config(req: KBConfigRequest):
    """Write allowed KB config keys to .env file."""
    allowed = set(_KB_CONFIG_KEYS)
    saved: dict = {}
    for key, value in req.config.items():
        if key in allowed:
            _write_env_var(key, str(value))
            saved[key] = value
    return {
        "saved": saved,
        "note":  "Config written to .env — restart AI Service to apply storage path changes",
    }


# ── POST /kb/storage/validate ─────────────────────────────────────────────────
class StorageValidateRequest(BaseModel):
    path: str


@router.post("/storage/validate")
async def kb_validate_storage(req: StorageValidateRequest):
    """Validate a new storage path: create dirs, check write permission, report space."""
    p = Path(req.path.strip()).resolve()
    try:
        p.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        return {"valid": False, "path": str(p), "error": f"Cannot create directory: {exc}"}

    test = p / ".kb_write_test"
    try:
        test.write_text("ok", encoding="utf-8")
        test.unlink(missing_ok=True)
    except Exception as exc:
        return {"valid": False, "path": str(p), "error": f"No write permission: {exc}"}

    try:
        usage = shutil.disk_usage(p)
    except Exception:
        usage = None  # type: ignore[assignment]

    return {
        "valid":        True,
        "path":         str(p),
        "free_bytes":   usage.free  if usage else 0,
        "total_bytes":  usage.total if usage else 0,
        "used_bytes":   usage.used  if usage else 0,
    }


# ── POST /kb/storage/migrate ─────────────────────────────────────────────────
class StorageMigrateRequest(BaseModel):
    new_chroma_path: str
    mode:            str = "copy"   # "path_only" | "copy" | "move"
    confirm_token:   str


@router.post("/storage/migrate")
async def kb_migrate_storage(req: StorageMigrateRequest):
    """
    Migrate ChromaDB to a new path.
    mode=path_only — only update .env, do not touch files
    mode=copy      — copy data to new path, keep original
    mode=move      — copy then delete original
    """
    if req.confirm_token != "MIGRATE KB":
        raise HTTPException(status_code=400, detail="Token must be exactly: MIGRATE KB")
    if req.mode not in ("path_only", "copy", "move"):
        raise HTTPException(status_code=400, detail="mode must be: path_only | copy | move")
    if meta.is_indexing():
        raise HTTPException(status_code=409, detail="KB indexing is running — finish it first")

    from kb_config import get_kb_path
    old_path = get_kb_path()
    new_path = Path(req.new_chroma_path.strip()).resolve()

    if old_path == new_path:
        raise HTTPException(status_code=400, detail="New path is the same as current path")

    try:
        new_path.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot create directory: {exc}")

    result: dict = {
        "old_path": str(old_path),
        "new_path": str(new_path),
        "mode":     req.mode,
    }

    if req.mode in ("copy", "move") and old_path.exists():
        try:
            shutil.copytree(str(old_path), str(new_path), dirs_exist_ok=True)
            result["copied_bytes"] = _dir_size(new_path)
            if req.mode == "move":
                shutil.rmtree(str(old_path), ignore_errors=True)
                result["original_deleted"] = True
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Migration failed: {exc}")

    _write_env_var("KB_CHROMA_PATH", str(new_path))

    # Reload the registry with the new path so the running process uses it
    # immediately — no restart required (KB_CHROMA_PATH now in os.environ too).
    try:
        from kb_registry import get_registry
        get_registry().reload(new_path=str(new_path))
        result["registry_reloaded"] = True
    except Exception as exc:
        result["registry_reloaded"] = False
        result["reload_error"] = str(exc)

    result["note"] = "KB_CHROMA_PATH updated in .env and registry reloaded — no restart needed"
    return result


# ── GET /kb/statistics ────────────────────────────────────────────────────────

@router.get("/statistics")
async def kb_statistics():
    """Aggregate statistics: meta DB counts + ChromaDB vector counts + pipeline state."""
    db_stats = meta.get_stats()

    collection_counts: dict = {}
    try:
        from kb_registry import get_kb_instance
        kb = get_kb_instance()
        for short_name in ("business", "source_code", "technical"):
            try:
                collection_counts[short_name] = kb._resolve_store(short_name)._collection.count()
            except Exception:
                collection_counts[short_name] = -1
    except Exception:
        collection_counts = {}

    pipeline_info: dict = {}
    try:
        from data_pipeline import get_pipeline
        ps = get_pipeline().get_status()
        pipeline_info = {
            "running":       ps.get("running", False),
            "last_scan_at":  ps.get("last_scan_at"),
            "tracked_files": ps.get("tracked_files", 0),
        }
    except Exception:
        pass

    return {
        "documents":     db_stats,
        "vector_counts": collection_counts,
        "total_vectors": sum(v for v in collection_counts.values() if v >= 0),
        "is_indexing":   meta.is_indexing(),
        "pipeline":      pipeline_info,
    }


# ── GET /kb/collections ───────────────────────────────────────────────────────

_COLLECTION_FULL_NAMES = {
    "business":    "business_collection",
    "source_code": "source_code_collection",
    "technical":   "technical_collection",
}


@router.get("/collections")
async def kb_list_collections():
    """List all ChromaDB collections with vector counts."""
    result = []
    try:
        from kb_registry import get_kb_instance
        kb = get_kb_instance()
        for short_name, full_name in _COLLECTION_FULL_NAMES.items():
            try:
                count  = kb._resolve_store(short_name)._collection.count()
                status = "ok"
            except Exception as exc:
                count  = -1
                status = str(exc)[:60]
            result.append({
                "name":         short_name,
                "full_name":    full_name,
                "vector_count": count,
                "status":       status,
            })
    except Exception as exc:
        return {"collections": [], "error": str(exc)}
    return {"collections": result, "total": len(result)}


# ── POST /kb/scan ─────────────────────────────────────────────────────────────

class ScanRequest(BaseModel):
    collection: str = "all"   # "all" | "business" | "source_code" | "technical"


@router.post("/scan")
async def kb_scan(req: ScanRequest):
    """Trigger incremental document scan via data_pipeline (non-blocking, runs in background thread)."""
    from data_pipeline import get_pipeline
    result = get_pipeline().trigger_now(req.collection)
    if not result.get("ok"):
        raise HTTPException(status_code=409, detail=result.get("error", "Scan could not start"))
    return result


# ── POST /kb/cancel ───────────────────────────────────────────────────────────

@router.post("/cancel")
async def kb_cancel():
    """Release the indexing lock so stalled workers can be interrupted."""
    if not meta.is_indexing():
        return {"cancelled": False, "message": "No indexing in progress"}
    release_index_lock()
    meta.log_action("CANCEL_INDEXING", details="lock released via API")
    return {"cancelled": True, "message": "Indexing lock released — current batch will finish then stop"}


# ── DELETE /kb/collection/{name} ──────────────────────────────────────────────

_ALLOWED_COLLECTIONS = {"business", "source_code", "technical"}


@router.delete("/collection/{name}")
async def kb_delete_collection(name: str):
    """Clear all vectors from a single ChromaDB collection."""
    if name not in _ALLOWED_COLLECTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown collection '{name}'. Allowed: {', '.join(sorted(_ALLOWED_COLLECTIONS))}",
        )
    if meta.is_indexing():
        raise HTTPException(status_code=409, detail="KB indexing is running — stop it first")

    from kb_registry import get_kb_instance
    kb = get_kb_instance()
    try:
        kb.clear_collection(name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to clear collection: {exc}")

    meta.log_action("CLEAR_COLLECTION", details=f"collection={name}")
    return {"cleared": True, "collection": name}


# ── DELETE /kb/all ────────────────────────────────────────────────────────────

class DeleteAllRequest(BaseModel):
    confirm_token: str   # must equal "DELETE ALL"


@router.delete("/all")
async def kb_delete_all(req: DeleteAllRequest):
    """
    Clear all ChromaDB vectors + SQLite metadata.
    Does NOT touch generated markdown docs or kb_initialized.flag.
    Use DELETE /reset to wipe everything including generated docs.
    """
    if req.confirm_token != "DELETE ALL":
        raise HTTPException(status_code=400, detail="Confirmation token must be exactly: DELETE ALL")
    if meta.is_indexing():
        raise HTTPException(status_code=409, detail="KB indexing is running — stop it first")

    cleared_collections = 0
    try:
        from kb_registry import get_kb_instance
        kb = get_kb_instance()
        for col_name in ("business", "source_code", "technical"):
            try:
                kb.clear_collection(col_name)
                cleared_collections += 1
            except Exception:
                pass
    except Exception:
        pass

    n_docs = meta.delete_all_documents()
    meta.log_action("DELETE_ALL", details=f"collections={cleared_collections},documents={n_docs}")

    # ── Verify ────────────────────────────────────────────────────────────────
    from kb_consistency import run_consistency_check
    verify   = run_consistency_check()
    warnings = [
        f"{c['name']}: {c['detail']}"
        for c in verify["checks"]
        if c["status"] in ("WARNING", "FAIL") and c["detail"]
    ]

    return {
        "deleted":             True,
        "collections_cleared": cleared_collections,
        "documents_removed":   n_docs,
        "verified": {
            "documents":   verify["documents"],
            "vectors":     verify["vectors"],
            "consistency": verify["consistency"],
        },
        "warnings": warnings,
        "note": "Generated KB docs and cache were NOT removed. Use DELETE /reset to wipe everything.",
    }


# ── PATCH /kb/config ──────────────────────────────────────────────────────────

class ConfigPatchRequest(BaseModel):
    updates: dict   # {key: value} — only provided keys are written; other keys untouched


@router.patch("/config")
async def kb_patch_config(req: ConfigPatchRequest):
    """Partial config update — writes only the keys provided (POST /config replaces all)."""
    if not req.updates:
        raise HTTPException(status_code=400, detail="No updates provided")

    allowed  = set(_KB_CONFIG_KEYS)
    saved:   dict = {}
    skipped: dict = {}
    for key, value in req.updates.items():
        if key in allowed:
            _write_env_var(key, str(value))
            saved[key] = value
        else:
            skipped[key] = "not in allowed config keys"

    return {
        "saved":   saved,
        "skipped": skipped,
        "note":    "Restart AI Service to apply storage path changes",
    }
