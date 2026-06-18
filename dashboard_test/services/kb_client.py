"""
dashboard_test/services/kb_client.py — All /api/v1/kb/* API calls.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from dashboard_test.services.api_client import get_client, R


def get_status() -> dict:
    return get_client().get(R.KB_STATUS) or {}


def list_documents(limit: int = 200) -> list[dict]:
    result = get_client().get(R.KB_DOCUMENTS, params={"limit": limit}) or {}
    return result.get("documents", [])


def get_document(doc_id: str, max_chunks: int = 50) -> Optional[dict]:
    data = get_client().get(f"{R.KB}/document/{doc_id}", params={"max_chunks": max_chunks})
    return None if "_error" in data else data


def get_upload_status(task_id: str) -> Optional[dict]:
    data = get_client().get(f"{R.KB}/upload-status/{task_id}")
    return None if "_error" in data else data


def search_kb(query: str, top_k: int = 5, collection: str = "business") -> dict:
    return get_client().get(R.KB_SEARCH, params={"query": query, "top_k": top_k, "collection": collection}) or {}


def upload_document(
    file_bytes: bytes,
    filename:   str,
    priority:   str = "NORMAL",
    uploaded_by: str = "dashboard",
) -> dict:
    return get_client().post(
        R.KB_UPLOAD,
        files={"file": (filename, file_bytes, "application/octet-stream")},
        data={"priority": priority, "uploaded_by": uploaded_by},
        timeout=60,
    )


def reindex_document(doc_id: str) -> dict:
    return get_client().post(f"{R.KB}/reindex/{doc_id}") or {}


def delete_document(doc_id: str) -> dict:
    return get_client().delete(f"{R.KB}/document/{doc_id}") or {}


def delete_documents(doc_ids: list[str]) -> dict:
    return get_client().delete(R.KB_DOCUMENTS, body={"document_ids": doc_ids}) or {}


def reset_kb(confirm_token: str) -> dict:
    return get_client().delete(f"{R.KB}/reset", body={"confirm_token": confirm_token}) or {}


def get_audit_log(limit: int = 100) -> list[dict]:
    """Direct import fallback if AI server is unavailable."""
    try:
        import sys, importlib
        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        kb_meta = importlib.import_module("kb_meta_db")
        return kb_meta.list_audit_log(limit=limit)
    except Exception:
        return []


def get_debug() -> dict:
    return get_client().get(R.KB_DEBUG) or {}


def get_health() -> dict:
    return get_client().get(R.KB_HEALTH) or {}


def rebuild_kb() -> dict:
    return get_client().post(R.KB_REBUILD) or {}


def get_rebuild_status() -> dict:
    return get_client().get(R.KB_REBUILD_STATUS) or {}


def get_kb_config() -> dict:
    return get_client().get(R.KB_CONFIG) or {}


def save_kb_config(config: dict) -> dict:
    return get_client().post(R.KB_CONFIG, body={"config": config}) or {}


def validate_storage_path(path: str) -> dict:
    return get_client().post(R.KB_STORAGE_VALIDATE, body={"path": path}) or {}


def migrate_storage(new_path: str, mode: str = "copy") -> dict:
    return get_client().post(R.KB_STORAGE_MIGRATE, body={
        "new_chroma_path": new_path,
        "mode":            mode,
        "confirm_token":   "MIGRATE KB",
    }) or {}


def get_statistics() -> dict:
    """GET /api/v1/kb/statistics — aggregate stats: docs + ChromaDB counts + pipeline state."""
    return get_client().get(R.KB_STATISTICS) or {}


def list_collections() -> list[dict]:
    """GET /api/v1/kb/collections — list all ChromaDB collections with vector counts."""
    result = get_client().get(R.KB_COLLECTIONS) or {}
    return result.get("collections", [])


def scan_kb(collection: str = "all") -> dict:
    """POST /api/v1/kb/scan — trigger incremental document scan."""
    return get_client().post(R.KB_SCAN, body={"collection": collection}) or {}


def cancel_indexing() -> dict:
    """POST /api/v1/kb/cancel — release the indexing lock."""
    return get_client().post(R.KB_CANCEL) or {}


def delete_collection(name: str) -> dict:
    """DELETE /api/v1/kb/collection/{name} — clear all vectors in one collection."""
    return get_client().delete(f"{R.KB}/collection/{name}") or {}


def delete_all_kb(confirm_token: str = "DELETE ALL") -> dict:
    """DELETE /api/v1/kb/all — clear all vectors + metadata (NOT generated docs)."""
    return get_client().delete(R.KB_DELETE_ALL, body={"confirm_token": confirm_token}) or {}


def patch_kb_config(updates: dict) -> dict:
    """PATCH /api/v1/kb/config — partial config update (only specified keys written)."""
    return get_client().patch(R.KB_CONFIG, body={"updates": updates}) or {}
