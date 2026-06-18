"""
catalog/store.py — CatalogStore: in-memory singleton for fast entity lookup.

Loads all knowledge_catalog/*.json files once at startup.
Subsequent lookups are pure in-memory dict operations (< 1ms typical).

Usage:
    from catalog.store import get_catalog_store

    store = get_catalog_store()
    store.ensure_loaded()

    if store.is_known("OrderService"):
        ...
    entity = store.lookup("OrderService")
    stats  = store.statistics()
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("catalog")

_ROOT        = Path(__file__).parent.parent
_CATALOG_DIR = _ROOT / "knowledge_catalog"


class CatalogStore:
    """
    In-memory catalog store loaded from knowledge_catalog/.

    Thread-safe singleton (double-checked locking via module-level lock).
    Designed for < 10ms lookup via pre-built flat index.
    """

    def __init__(self, catalog_dir: Path = _CATALOG_DIR) -> None:
        self._dir:         Path              = catalog_dir
        self._lock:        threading.Lock    = threading.Lock()
        self._loaded:      bool              = False
        self._load_time:   float             = 0.0

        # Main data stores
        self._entities:     list[dict]        = []
        self._index:        dict[str, list[str]] = {}  # name → [file, ...]
        self._flat_names:   set[str]           = set()  # lowercase normalised names
        self._by_type:      dict[str, list[dict]] = {}
        self._statistics:   dict[str, Any]    = {}
        self._manifest:     dict[str, Any]    = {}
        self._graphs:       dict[str, Any]    = {}

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def ensure_loaded(self) -> None:
        """Load catalog if not already loaded. Thread-safe."""
        if self._loaded:
            return
        with self._lock:
            if not self._loaded:
                self._load()

    def reload(self) -> None:
        """Force reload from disk (call after KB rebuild)."""
        with self._lock:
            self._loaded = False
            self._load()

    def is_loaded(self) -> bool:
        return self._loaded

    def is_empty(self) -> bool:
        return not self._flat_names

    # ── Lookup ────────────────────────────────────────────────────────────────

    def is_known(self, entity: str) -> bool:
        """O(1) lookup — returns True if entity name is in the project catalog."""
        n = _norm(entity)
        if not n:
            return False
        if n in self._flat_names:
            return True
        # Substring match for multi-word names
        for known in self._flat_names:
            if len(known) >= 3 and known in n:
                return True
            if len(n) >= 3 and n in known:
                return True
        return False

    def lookup(self, name: str) -> list[dict]:
        """Return all entity records matching this name (any type)."""
        n_lower = name.lower()
        return [e for e in self._entities if e.get("name", "").lower() == n_lower]

    def lookup_by_type(self, entity_type: str) -> list[dict]:
        """Return all entities of a given type (e.g. 'service', 'route')."""
        return self._by_type.get(entity_type, [])

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        """
        Simple substring search over entity names and descriptions.
        Returns up to top_k results sorted by confidence descending.
        """
        q = query.lower()
        results = [
            e for e in self._entities
            if q in e.get("name", "").lower()
            or q in (e.get("description") or "").lower()
        ]
        results.sort(key=lambda e: e.get("confidence", 0), reverse=True)
        return results[:top_k]

    # ── Data accessors ────────────────────────────────────────────────────────

    def statistics(self) -> dict[str, Any]:
        return self._statistics

    def manifest(self) -> dict[str, Any]:
        return self._manifest

    def all_entities(self) -> list[dict]:
        return self._entities

    def entity_index(self) -> dict[str, list[str]]:
        return self._index

    def graph(self, name: str) -> dict[str, Any]:
        """Return a graph dict by key: 'dependency', 'workflow', 'architecture'."""
        return self._graphs.get(name, {"nodes": [], "edges": []})

    def known_names(self) -> set[str]:
        return set(self._flat_names)

    # ── Internal ─────────────────────────────────────────────────────────────

    def _load(self) -> None:
        if not self._dir.exists():
            logger.debug("[Catalog] Store dir not found: %s — empty store", self._dir)
            self._loaded = True
            return

        t0 = time.perf_counter()

        # Load entity files
        entity_files = [
            "systems.json", "modules.json", "services.json",
            "controllers.json", "routes.json", "database.json",
            "entities.json", "business_features.json", "integrations.json",
            "architecture.json",
        ]
        self._entities = []
        self._by_type  = {}
        for fname in entity_files:
            path = self._dir / fname
            if not path.exists():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    for rec in data:
                        if isinstance(rec, dict):
                            self._entities.append(rec)
                            etype = rec.get("type", "")
                            self._by_type.setdefault(etype, []).append(rec)
            except Exception as exc:
                logger.warning("[Catalog] Failed to load %s: %s", fname, exc)

        # Build flat lookup index (normalised names)
        self._flat_names = {_norm(e["name"]) for e in self._entities if "name" in e}

        # Load entity index
        idx_path = self._dir / "entity_index.json"
        if idx_path.exists():
            try:
                self._index = json.loads(idx_path.read_text(encoding="utf-8"))
            except Exception:
                self._index = {}

        # Load statistics
        stats_path = self._dir / "statistics.json"
        if stats_path.exists():
            try:
                self._statistics = json.loads(stats_path.read_text(encoding="utf-8"))
            except Exception:
                self._statistics = {}

        # Load manifest
        man_path = self._dir / "manifest.json"
        if man_path.exists():
            try:
                self._manifest = json.loads(man_path.read_text(encoding="utf-8"))
            except Exception:
                self._manifest = {}

        # Load graphs
        for gname, gfile in (
            ("dependency",   "dependency_graph.json"),
            ("workflow",     "workflow_graph.json"),
            ("architecture", "architecture.json"),
        ):
            gpath = self._dir / gfile
            if gpath.exists():
                try:
                    raw = json.loads(gpath.read_text(encoding="utf-8"))
                    # architecture.json may be a list (entity records) — skip if so
                    if isinstance(raw, dict):
                        self._graphs[gname] = raw
                except Exception:
                    pass

        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        self._loaded    = True
        self._load_time = time.time()
        logger.info(
            "[Catalog] Store loaded: %d entities from %s in %.1fms",
            len(self._entities), self._dir, elapsed,
        )


def _norm(text: str) -> str:
    import re
    return re.sub(r"\s+", " ", text.lower().strip())


# =============================================================================
# SINGLETON
# =============================================================================

_store: Optional[CatalogStore] = None
_store_lock = threading.Lock()


def get_catalog_store() -> CatalogStore:
    """Return the module-level CatalogStore singleton."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = CatalogStore()
                _store.ensure_loaded()
    return _store


def reload_catalog_store() -> None:
    """Force reload after a KB/catalog rebuild."""
    global _store
    with _store_lock:
        if _store is None:
            _store = CatalogStore()
        _store.reload()
