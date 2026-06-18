"""
catalog/graph_builder.py — Build dependency, flow, and architecture graphs
from the extracted entity list.

Three graph types:
  dependency_graph   — module-to-module import/usage relationships
  workflow_graph     — Controller → Service → Repository → Database flow
  architecture_graph — high-level System → Module → Service topology
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from catalog.models import Entity, EntityType, Graph, GraphEdge, GraphNode, make_entity_id

# ── Internal helpers ──────────────────────────────────────────────────────────

def _node(eid: str, name: str, etype: str) -> GraphNode:
    return GraphNode(id=eid, name=name, type=etype)


def _gid(etype: str, name: str) -> str:
    return make_entity_id(etype, name, "")


# ── Public graph builders ──────────────────────────────────────────────────────

def build_dependency_graph(
    entities: list[Entity],
    source_root: Path,
) -> Graph:
    """
    Build a dependency graph from Python import statements.

    Nodes  : every module-level Python file
    Edges  : A → B means file A imports from file B
    """
    g = Graph(name="dependency_graph")

    # Build file→entities index
    file_index: dict[str, list[Entity]] = {}
    for e in entities:
        if e.source_file:
            file_index.setdefault(e.source_file, []).append(e)

    py_files = [p for p in source_root.rglob("*.py")
                if not any(d in p.parts for d in {"__pycache__", ".venv", "venv", ".git"})]

    file_to_module: dict[str, str] = {}
    for py in py_files:
        try:
            rel = py.relative_to(source_root)
        except ValueError:
            rel = py
        # Convert path to dotted module name
        mod = str(rel).replace("\\", ".").replace("/", ".").removesuffix(".py")
        file_to_module[str(py)] = mod
        nid = _gid("module", mod)
        g.add_node(GraphNode(id=nid, name=mod, type="module",
                             metadata={"path": str(rel)}))

    for py in py_files:
        src_mod = file_to_module.get(str(py), "")
        if not src_mod:
            continue
        src_id = _gid("module", src_mod)
        try:
            source = py.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for m in re.finditer(r'^(?:from|import)\s+([\w.]+)', source, re.MULTILINE):
            imported = m.group(1)
            # Try to find a matching module in our file list
            for tgt_path, tgt_mod in file_to_module.items():
                if tgt_mod == imported or tgt_mod.endswith("." + imported.rsplit(".", 1)[-1]):
                    if tgt_mod != src_mod:
                        tgt_id = _gid("module", tgt_mod)
                        g.add_edge(src_id, tgt_id, "imports")
                        break

    return g


def build_workflow_graph(entities: list[Entity]) -> Graph:
    """
    Build a Controller→Service→Repository→DB workflow graph from entity names.

    Uses naming conventions:
      *Controller / *Router  →  calls  →  *Service / *Handler / *Manager
      *Service / *Handler    →  calls  →  *Repository / *Repo / *Store
      *Repository            →  writes →  database tables
    """
    g = Graph(name="workflow_graph")

    by_type: dict[EntityType, list[Entity]] = {}
    for e in entities:
        by_type.setdefault(e.type, []).append(e)

    controllers  = by_type.get(EntityType.CONTROLLER,     [])
    services     = by_type.get(EntityType.SERVICE,        [])
    repositories = by_type.get(EntityType.REPOSITORY,     [])
    db_tables    = by_type.get(EntityType.DATABASE_TABLE, [])

    # Add nodes
    for elist in (controllers, services, repositories, db_tables):
        for e in elist:
            g.add_node(GraphNode(id=e.id, name=e.name, type=e.type.value,
                                 metadata={"source_file": e.source_file or ""}))

    # Heuristic edges: Controller → same-prefix Service
    for ctrl in controllers:
        prefix = _strip_suffix(ctrl.name, ("Controller", "Router", "View", "Resolver"))
        for svc in services:
            svc_prefix = _strip_suffix(svc.name, ("Service", "Handler", "Manager", "Processor"))
            if prefix and svc_prefix and (
                prefix.lower() == svc_prefix.lower()
                or prefix.lower().startswith(svc_prefix.lower())
                or svc_prefix.lower().startswith(prefix.lower())
            ):
                g.add_edge(ctrl.id, svc.id, "calls")

    # Service → same-prefix Repository
    for svc in services:
        prefix = _strip_suffix(svc.name, ("Service", "Handler", "Manager", "Processor"))
        for repo in repositories:
            repo_prefix = _strip_suffix(repo.name, ("Repository", "Repo", "Store", "DAO"))
            if prefix and repo_prefix and (
                prefix.lower() == repo_prefix.lower()
                or prefix.lower().startswith(repo_prefix.lower())
            ):
                g.add_edge(svc.id, repo.id, "calls")

    # Repository → DB table (name matching)
    for repo in repositories:
        prefix = _strip_suffix(repo.name, ("Repository", "Repo", "Store", "DAO")).lower()
        for tbl in db_tables:
            tbl_clean = tbl.name.lower().replace("_", "")
            if prefix and (prefix == tbl_clean or prefix + "s" == tbl_clean
                           or tbl_clean.startswith(prefix)):
                g.add_edge(repo.id, tbl.id, "writes")

    return g


def build_architecture_graph(entities: list[Entity]) -> Graph:
    """
    High-level architecture graph: System → Module → Service layers.
    """
    g = Graph(name="architecture_graph")

    systems  = [e for e in entities if e.type in (EntityType.SYSTEM, EntityType.APPLICATION)]
    modules  = [e for e in entities if e.type in (EntityType.MODULE, EntityType.PACKAGE)]
    services = [e for e in entities if e.type == EntityType.SERVICE]

    for e in systems + modules + services:
        g.add_node(GraphNode(id=e.id, name=e.name, type=e.type.value,
                             metadata={"source_file": e.source_file or ""}))

    # System → Module (heuristic: same path prefix or name containment)
    for sys in systems:
        for mod in modules:
            if _names_related(sys.name, mod.name):
                g.add_edge(sys.id, mod.id, "contains", weight=0.8)

    # Module → Service
    for mod in modules:
        for svc in services:
            if _names_related(mod.name, svc.name):
                g.add_edge(mod.id, svc.id, "contains", weight=0.7)

    return g


# ── Utility ───────────────────────────────────────────────────────────────────

def _strip_suffix(name: str, suffixes: tuple[str, ...]) -> str:
    for suf in suffixes:
        if name.endswith(suf) and name != suf:
            return name[: -len(suf)]
    return name


def _names_related(parent: str, child: str) -> bool:
    """True if child name plausibly belongs under parent."""
    p = parent.lower().replace(" ", "").replace("-", "").replace("_", "")
    c = child.lower().replace(" ", "").replace("-", "").replace("_", "")
    return c.startswith(p) or p in c
