"""
api/v1/catalog.py — Project Knowledge Catalog REST endpoints.

GET  /api/v1/catalog                    → manifest + top-level summary
GET  /api/v1/catalog/statistics         → CatalogStatistics
GET  /api/v1/catalog/entity/{name}      → lookup entities by name
GET  /api/v1/catalog/modules            → all module entities
GET  /api/v1/catalog/services           → all service entities
GET  /api/v1/catalog/controllers        → all controller entities
GET  /api/v1/catalog/routes             → all route / API endpoint entities
GET  /api/v1/catalog/database           → all database table entities
GET  /api/v1/catalog/integrations       → all integration entities
GET  /api/v1/catalog/workflows          → workflow graph
GET  /api/v1/catalog/dependencies       → dependency graph
GET  /api/v1/catalog/architecture       → architecture graph
GET  /api/v1/catalog/search?q=...       → substring search across all entities
POST /api/v1/catalog/rebuild            → trigger a catalog rebuild
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

from catalog.store import get_catalog_store, reload_catalog_store

logger = logging.getLogger("catalog.api")
router = APIRouter(prefix="/api/v1/catalog", tags=["catalog"])


# ── Helpers ───────────────────────────────────────────────────────────────────

def _store():
    s = get_catalog_store()
    s.ensure_loaded()
    return s


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("")
async def get_catalog() -> dict[str, Any]:
    """Top-level catalog summary: manifest + entity counts by type."""
    s = _store()
    return {
        "manifest":   s.manifest(),
        "statistics": s.statistics(),
        "loaded":     s.is_loaded(),
        "empty":      s.is_empty(),
    }


@router.get("/statistics")
async def get_statistics() -> dict[str, Any]:
    return _store().statistics()


@router.get("/entity/{name}")
async def get_entity(name: str) -> dict[str, Any]:
    """Lookup all entity records matching this name."""
    records = _store().lookup(name)
    return {
        "name":   name,
        "count":  len(records),
        "files":  _store().entity_index().get(name, []),
        "entities": records,
    }


@router.get("/modules")
async def get_modules() -> list[dict]:
    s = _store()
    modules = s.lookup_by_type("module") + s.lookup_by_type("package")
    return modules


@router.get("/services")
async def get_services() -> list[dict]:
    s = _store()
    return (
        s.lookup_by_type("service")
        + s.lookup_by_type("repository")
        + s.lookup_by_type("worker")
        + s.lookup_by_type("job")
    )


@router.get("/controllers")
async def get_controllers() -> list[dict]:
    return _store().lookup_by_type("controller")


@router.get("/routes")
async def get_routes() -> list[dict]:
    s = _store()
    return s.lookup_by_type("route") + s.lookup_by_type("api_endpoint")


@router.get("/database")
async def get_database() -> list[dict]:
    return _store().lookup_by_type("database_table")


@router.get("/integrations")
async def get_integrations() -> list[dict]:
    s = _store()
    return s.lookup_by_type("integration") + s.lookup_by_type("dependency")


@router.get("/workflows")
async def get_workflows() -> dict[str, Any]:
    return _store().graph("workflow")


@router.get("/dependencies")
async def get_dependencies() -> dict[str, Any]:
    return _store().graph("dependency")


@router.get("/architecture")
async def get_architecture() -> dict[str, Any]:
    return _store().graph("architecture")


@router.get("/search")
async def search_catalog(
    q:     str  = Query(..., min_length=1, description="Search query"),
    top_k: int  = Query(20,  ge=1, le=200),
    type:  Optional[str] = Query(None, description="Filter by entity type"),
) -> dict[str, Any]:
    """Substring search across entity names and descriptions."""
    s       = _store()
    results = s.search(q, top_k=top_k)
    if type:
        results = [r for r in results if r.get("type") == type]
    return {
        "query":   q,
        "count":   len(results),
        "results": results,
    }


@router.post("/rebuild")
async def rebuild_catalog(background_tasks: BackgroundTasks) -> dict[str, Any]:
    """
    Trigger a full catalog rebuild in the background.
    Returns immediately; poll GET /api/v1/catalog to see updated manifest.
    """
    def _do_rebuild() -> None:
        try:
            from catalog.builder import build_catalog
            build_catalog()
            reload_catalog_store()
            logger.info("[Catalog] Rebuild via API completed")
        except Exception as exc:
            logger.error("[Catalog] Rebuild via API failed: %s", exc, exc_info=True)

    background_tasks.add_task(_do_rebuild)
    return {"started": True, "message": "Catalog rebuild triggered in background"}
