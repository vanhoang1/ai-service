"""
catalog/builder.py — Project Knowledge Catalog builder.

Orchestrates all extractors and graph builders to produce the full PKC
output in knowledge_catalog/.

Only run during:
  - KB build / rebuild  (triggered from kb_generator.py)
  - POST /catalog/rebuild  (manual trigger via API)

Never called at AI inference time.
"""
from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from catalog.extractors import MarkdownExtractor, PythonExtractor, TypeScriptExtractor
from catalog.graph_builder import (
    build_architecture_graph,
    build_dependency_graph,
    build_workflow_graph,
)
from catalog.models import (
    ENTITY_FILE_MAP,
    CatalogManifest,
    CatalogStatistics,
    Entity,
    EntityType,
    Graph,
)

logger = logging.getLogger("catalog")

# ── Output directory ───────────────────────────────────────────────────────────
_ROOT         = Path(__file__).parent.parent
_CATALOG_DIR  = _ROOT / "knowledge_catalog"

# Directories to skip during scanning
_SKIP_DIRS: frozenset[str] = frozenset({
    "__pycache__", ".venv", "venv", "env", ".git",
    "build", "dist", "node_modules", ".mypy_cache",
    ".pytest_cache", "dashboard_test", "tests",
    "knowledge_catalog",  # don't scan own output
})


class CatalogBuilder:
    """
    Builds the Project Knowledge Catalog from source code and documentation.

    Usage:
        builder = CatalogBuilder(source_root=Path("..."), knowledge_root=Path("..."))
        manifest = builder.build(project_name="Gift Shop")
    """

    def __init__(
        self,
        source_root:    Path,
        knowledge_root: Optional[Path] = None,
        output_dir:     Optional[Path] = None,
    ) -> None:
        self.source_root    = source_root
        self.knowledge_root = knowledge_root or (_ROOT / "knowledge")
        self.output_dir     = output_dir or _CATALOG_DIR
        self._extractors    = [
            PythonExtractor(),
            TypeScriptExtractor(),
            MarkdownExtractor(),
        ]

    # ── Public API ────────────────────────────────────────────────────────────

    def build(
        self,
        project_name:    str  = "unknown",
        kb_version:      Optional[str] = None,
        embedding_model: Optional[str] = None,
        chunk_count:     int  = 0,
        vector_count:    int  = 0,
    ) -> CatalogManifest:
        """
        Run the full catalog build pipeline and write all JSON files.
        Returns the manifest describing the completed build.
        """
        t0 = time.perf_counter()
        logger.info("[Catalog] Building...")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Collect all source files
        source_files = self._collect_files()
        logger.info("[Catalog] Source files: %d", len(source_files))

        # 2. Extract entities from all files
        entities = self._extract_all(source_files)

        # 3. Deduplicate
        entities = _dedup(entities)

        # 4. Build graphs
        dep_graph   = build_dependency_graph(entities, self.source_root)
        wf_graph    = build_workflow_graph(entities)
        arch_graph  = build_architecture_graph(entities)

        # 5. Build statistics
        stats = CatalogStatistics.from_entities(
            entities, project_name=project_name, source_files=len(source_files)
        )
        logger.info("[Catalog] Systems: %d",           stats.systems)
        logger.info("[Catalog] Modules: %d",           stats.modules)
        logger.info("[Catalog] Services: %d",          stats.services)
        logger.info("[Catalog] Controllers: %d",       stats.controllers)
        logger.info("[Catalog] Routes: %d",            stats.routes)
        logger.info("[Catalog] Database Tables: %d",   stats.database_tables)
        logger.info("[Catalog] Business Features: %d", stats.business_features)
        logger.info("[Catalog] Integrations: %d",      stats.integrations)
        logger.info("[Catalog] Dependencies: %d",      stats.total_entities - stats.services)
        logger.info("[Catalog] Flow Graph: %d nodes",  len(wf_graph.nodes))

        # 6. Build entity index (for fast lookup)
        entity_index = _build_index(entities)

        # 7. Write all JSON files
        self._write_entities(entities)
        self._write_json("architecture.json",    arch_graph.model_dump())
        self._write_json("workflow_graph.json",  wf_graph.model_dump())
        self._write_json("dependency_graph.json",dep_graph.model_dump())
        self._write_json("entity_index.json",    entity_index)
        self._write_json("statistics.json",      stats.model_dump())

        # 8. Build and write manifest
        manifest = CatalogManifest(
            build_time=time.strftime("%Y-%m-%dT%H:%M:%S"),
            git_commit=_git_commit(self.source_root),
            kb_version=kb_version,
            embedding_model=embedding_model,
            chunk_count=chunk_count,
            vector_count=vector_count,
            project_name=project_name,
            source_files_scanned=len(source_files),
            build_duration_s=round(time.perf_counter() - t0, 2),
            catalog_path=str(self.output_dir),
        )
        self._write_json("manifest.json", manifest.model_dump())

        # 9. Also write backward-compat known_entities.json
        self._write_known_entities_compat(entities)

        elapsed = round(time.perf_counter() - t0, 2)
        logger.info("[Catalog] Completed. %d entities in %.2fs", stats.total_entities, elapsed)
        return manifest

    # ── Internal ──────────────────────────────────────────────────────────────

    def _collect_files(self) -> list[Path]:
        """Collect all scannable source + documentation files."""
        files: list[Path] = []
        for root in (self.source_root, self.knowledge_root):
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if path.is_dir():
                    continue
                if any(d in path.parts for d in _SKIP_DIRS):
                    continue
                if any(ext.can_extract(path) for ext in self._extractors):
                    files.append(path)
        return files

    def _extract_all(self, files: list[Path]) -> list[Entity]:
        all_entities: list[Entity] = []
        for file_path in files:
            for ext in self._extractors:
                if ext.can_extract(file_path):
                    extracted = ext.extract_safe(file_path)
                    all_entities.extend(extracted)
                    break  # one extractor per file
        return all_entities

    def _write_entities(self, entities: list[Entity]) -> None:
        """Group entities by their canonical JSON file and write each file."""
        groups: dict[str, list[dict]] = {}
        for e in entities:
            fname = ENTITY_FILE_MAP.get(e.type, "entities.json")
            groups.setdefault(fname, []).append(e.model_dump())

        for fname, records in groups.items():
            self._write_json(fname, records)

    def _write_json(self, filename: str, data: Any) -> None:
        path = self.output_dir / filename
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _write_known_entities_compat(self, entities: list[Entity]) -> None:
        """
        Write knowledge/cache/known_entities.json for backward compatibility
        with agents/knowledge_boundary.py's EntityCatalog fallback.
        """
        compat_path = _ROOT / "knowledge" / "cache" / "known_entities.json"
        compat_path.parent.mkdir(parents=True, exist_ok=True)

        catalog: dict[str, set[str]] = {
            "systems":   set(),
            "modules":   set(),
            "services":  set(),
            "databases": set(),
            "apis":      set(),
        }
        for e in entities:
            if e.type in (EntityType.SYSTEM, EntityType.APPLICATION):
                catalog["systems"].add(e.name)
            elif e.type in (EntityType.MODULE, EntityType.PACKAGE):
                catalog["modules"].add(e.name)
            elif e.type in (EntityType.SERVICE, EntityType.CONTROLLER,
                             EntityType.REPOSITORY, EntityType.WORKER):
                catalog["services"].add(e.name)
            elif e.type == EntityType.DATABASE_TABLE:
                catalog["databases"].add(e.name)
            elif e.type in (EntityType.ROUTE, EntityType.API_ENDPOINT):
                catalog["apis"].add(e.name)

        out = {k: sorted(v) for k, v in catalog.items()}
        out["built_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        compat_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _dedup(entities: list[Entity]) -> list[Entity]:
    """Remove duplicate entities by ID, keeping the first occurrence."""
    seen: set[str] = set()
    out: list[Entity] = []
    for e in entities:
        if e.id not in seen:
            seen.add(e.id)
            out.append(e)
    return out


def _build_index(entities: list[Entity]) -> dict[str, list[str]]:
    """
    Build a name → list[file] index for fast entity lookup.

    {
        "OrderService": ["services.json", "workflow_graph.json"],
        ...
    }
    """
    index: dict[str, list[str]] = {}
    for e in entities:
        canonical_file = ENTITY_FILE_MAP.get(e.type, "entities.json")
        if e.name not in index:
            index[e.name] = []
        if canonical_file not in index[e.name]:
            index[e.name].append(canonical_file)
    return index


def _git_commit(root: Path) -> Optional[str]:
    """Get the current HEAD commit hash (returns None if not in a git repo)."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


# ── Module-level convenience function ─────────────────────────────────────────

def build_catalog(
    project_name: str  = "unknown",
    source_root:  Optional[Path] = None,
    **kwargs: Any,
) -> CatalogManifest:
    """
    Module-level entry point called from kb_generator and API endpoints.
    """
    root = source_root or _ROOT
    builder = CatalogBuilder(source_root=root)
    return builder.build(project_name=project_name, **kwargs)
