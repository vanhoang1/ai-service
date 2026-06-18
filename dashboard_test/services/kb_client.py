"""
services/kb_client.py — All /kb/* API calls for the Knowledge Base dashboard tab.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import requests

from dashboard_test.config import AI_API_URL

_BASE = f"{AI_API_URL}/kb"


def _get(path: str, params: dict | None = None, timeout: float = 10.0) -> Optional[dict]:
    try:
        r = requests.get(f"{_BASE}{path}", params=params, timeout=timeout)
        return r.json() if r.ok else {"_error": f"HTTP {r.status_code}: {r.text[:200]}"}
    except requests.exceptions.ConnectionError:
        return {"_error": "connection_refused"}
    except Exception as exc:
        return {"_error": str(exc)}


def _post(path: str, json: dict | None = None, timeout: float = 10.0) -> Optional[dict]:
    try:
        r = requests.post(f"{_BASE}{path}", json=json, timeout=timeout)
        return r.json() if r.ok else {"_error": f"HTTP {r.status_code}: {r.text[:200]}"}
    except Exception as exc:
        return {"_error": str(exc)}


def _delete(path: str, json: dict | None = None, timeout: float = 10.0) -> Optional[dict]:
    try:
        r = requests.delete(f"{_BASE}{path}", json=json, timeout=timeout)
        return r.json() if r.ok else {"_error": f"HTTP {r.status_code}: {r.text[:200]}"}
    except Exception as exc:
        return {"_error": str(exc)}


def get_status() -> dict:
    return _get("/status") or {}


def list_documents(limit: int = 200) -> list[dict]:
    result = _get("/documents", params={"limit": limit}) or {}
    return result.get("documents", [])


def get_document(doc_id: str, max_chunks: int = 50) -> Optional[dict]:
    return _get(f"/document/{doc_id}", params={"max_chunks": max_chunks})


def get_upload_status(task_id: str) -> Optional[dict]:
    return _get(f"/upload-status/{task_id}")


def search_kb(query: str, top_k: int = 5, collection: str = "business") -> dict:
    return _get("/search", params={"query": query, "top_k": top_k, "collection": collection}) or {}


def upload_document(
    file_bytes: bytes,
    filename:   str,
    priority:   str = "NORMAL",
    uploaded_by: str = "dashboard",
) -> dict:
    try:
        r = requests.post(
            f"{_BASE}/upload",
            files={"file": (filename, file_bytes, "application/octet-stream")},
            data={"priority": priority, "uploaded_by": uploaded_by},
            timeout=60,
        )
        return r.json() if r.ok else {"_error": f"HTTP {r.status_code}: {r.text[:300]}"}
    except requests.exceptions.ConnectionError:
        return {"_error": "connection_refused"}
    except Exception as exc:
        return {"_error": str(exc)}


def reindex_document(doc_id: str) -> dict:
    return _post(f"/reindex/{doc_id}") or {}


def delete_document(doc_id: str) -> dict:
    return _delete(f"/document/{doc_id}") or {}


def delete_documents(doc_ids: list[str]) -> dict:
    return _delete("/documents", json={"document_ids": doc_ids}) or {}


def reset_kb(confirm_token: str) -> dict:
    return _delete("/reset", json={"confirm_token": confirm_token}) or {}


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
    return _get("/debug") or {}


def get_health() -> dict:
    return _get("/health") or {}


def rebuild_kb() -> dict:
    return _post("/rebuild") or {}


def get_rebuild_status() -> dict:
    return _get("/rebuild-status") or {}


def get_kb_config() -> dict:
    return _get("/config") or {}


def save_kb_config(config: dict) -> dict:
    return _post("/config", json={"config": config}) or {}


def validate_storage_path(path: str) -> dict:
    return _post("/storage/validate", json={"path": path}) or {}


def migrate_storage(new_path: str, mode: str = "copy") -> dict:
    return _post("/storage/migrate", json={
        "new_chroma_path": new_path,
        "mode":            mode,
        "confirm_token":   "MIGRATE KB",
    }) or {}
