"""
catalog — Project Knowledge Catalog (PKC).

Public API:
    build_catalog()         — build/rebuild the full catalog
    get_catalog_store()     — get the in-memory store singleton
    reload_catalog_store()  — hot-reload after a rebuild
"""
from catalog.builder import build_catalog, CatalogBuilder
from catalog.store   import get_catalog_store, reload_catalog_store, CatalogStore
from catalog.models  import Entity, EntityType, Graph, CatalogManifest, CatalogStatistics

__all__ = [
    "build_catalog",
    "CatalogBuilder",
    "get_catalog_store",
    "reload_catalog_store",
    "CatalogStore",
    "Entity",
    "EntityType",
    "Graph",
    "CatalogManifest",
    "CatalogStatistics",
]
