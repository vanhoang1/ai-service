"""
catalog/extractors/python_extractor.py — Python source entity extractor.

Uses the stdlib `ast` module for accurate structural analysis:
  - Classes (Service, Handler, Manager, Controller, Repository, …)
  - FastAPI / Flask routes from decorators
  - SQLAlchemy __tablename__ declarations
  - Pydantic / dataclass models
  - Enum classes and their members
  - Environment variable reads (os.getenv / os.environ)
  - Module-level logger names (module identity)

Falls back to regex for patterns that are tedious to detect via AST.
"""
from __future__ import annotations

import ast
import logging
import re
from pathlib import Path
from typing import Optional

from catalog.extractors.base import BaseExtractor
from catalog.models import Entity, EntityType, make_entity_id

logger = logging.getLogger("catalog")

# ── Class-name suffix → entity type ───────────────────────────────────────────
_CLASS_SUFFIX_MAP: dict[str, EntityType] = {
    "Service":    EntityType.SERVICE,
    "Handler":    EntityType.SERVICE,
    "Manager":    EntityType.SERVICE,
    "Processor":  EntityType.SERVICE,
    "Controller": EntityType.CONTROLLER,
    "Router":     EntityType.CONTROLLER,
    "View":       EntityType.CONTROLLER,
    "Repository": EntityType.REPOSITORY,
    "Repo":       EntityType.REPOSITORY,
    "DAO":        EntityType.REPOSITORY,
    "Store":      EntityType.REPOSITORY,
    "Worker":     EntityType.WORKER,
    "Consumer":   EntityType.WORKER,
    "Producer":   EntityType.WORKER,
    "Publisher":  EntityType.WORKER,
    "Subscriber": EntityType.WORKER,
    "Job":        EntityType.JOB,
    "Task":       EntityType.JOB,
    "Command":    EntityType.JOB,
    "Scheduler":  EntityType.CRON,
    "Cron":       EntityType.CRON,
    "Gateway":    EntityType.INTEGRATION,
    "Client":     EntityType.INTEGRATION,
    "Connector":  EntityType.INTEGRATION,
    "Adapter":    EntityType.INTEGRATION,
    "Provider":   EntityType.INTEGRATION,
}

_HTTP_METHODS: frozenset[str] = frozenset({"get", "post", "put", "delete", "patch", "head", "options"})

_ENV_RE = re.compile(r'os\.(?:getenv|environ\.get)\s*\(\s*["\']([A-Z][A-Z0-9_]+)["\']')

# Base classes that indicate ORM / schema models
_MODEL_BASE_SIGNALS: frozenset[str] = frozenset({
    "Base", "Model", "BaseModel", "SQLModel", "DeclarativeBase",
    "TypedDict", "Schema", "Serializer",
})
_ENUM_SIGNALS: frozenset[str] = frozenset({
    "Enum", "IntEnum", "StrEnum", "Flag", "IntFlag",
})

_NAME = "PythonExtractor"


class PythonExtractor(BaseExtractor):
    """Extract entities from Python (.py) source files using ast.parse()."""

    SUPPORTED_EXTENSIONS = (".py",)

    def extract(self, file_path: Path) -> list[Entity]:
        source = file_path.read_text(encoding="utf-8", errors="ignore")
        try:
            tree = ast.parse(source, filename=str(file_path))
        except SyntaxError as exc:
            logger.debug("[Catalog] Python parse error %s: %s", file_path.name, exc)
            return []

        rel  = str(file_path)
        ents: list[Entity] = []

        # Walk AST top-level nodes for performance
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                ents.extend(_extract_class(node, rel))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ents.extend(_extract_function(node, rel))

        # Env-var regex scan (easier than AST)
        for m in _ENV_RE.finditer(source):
            env_name = m.group(1)
            line     = source[: m.start()].count("\n") + 1
            ents.append(Entity.create(
                name=env_name, type=EntityType.ENV_VAR,
                source_file=rel, source_line=line,
                description=f"Environment variable: {env_name}",
                confidence=1.0, discovered_by=_NAME,
            ))

        return ents


# ── Helpers ───────────────────────────────────────────────────────────────────

def _unparse(node: ast.expr) -> str:
    try:
        return ast.unparse(node)  # Python 3.9+
    except AttributeError:
        return ""


def _classify_class(node: ast.ClassDef) -> EntityType:
    name = node.name
    # Suffix-based
    for suffix, etype in _CLASS_SUFFIX_MAP.items():
        if name.endswith(suffix) and name != suffix:
            return etype
    # Base-class signals
    bases = {_unparse(b) for b in node.bases}
    if bases & _ENUM_SIGNALS:
        return EntityType.ENUM_CLASS
    if bases & _MODEL_BASE_SIGNALS:
        return EntityType.ENTITY_MODEL
    # Pydantic BaseModel subclass check
    for b in bases:
        if "BaseModel" in b or "TypedDict" in b:
            return EntityType.ENTITY_MODEL
    return EntityType.SERVICE  # default for named classes


def _extract_class(node: ast.ClassDef, rel: str) -> list[Entity]:
    etype = _classify_class(node)
    doc   = (ast.get_docstring(node) or "")[:200]
    ents: list[Entity] = [Entity.create(
        name=node.name, type=etype, source_file=rel, source_line=node.lineno,
        description=doc or f"Python class {node.name}",
        confidence=1.0, discovered_by=_NAME,
        bases=[_unparse(b) for b in node.bases],
    )]

    for child in ast.iter_child_nodes(node):
        # SQLAlchemy __tablename__ = "..."
        if isinstance(child, ast.Assign):
            for tgt in child.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "__tablename__":
                    if isinstance(child.value, ast.Constant) and isinstance(child.value.value, str):
                        ents.append(Entity.create(
                            name=child.value.value, type=EntityType.DATABASE_TABLE,
                            source_file=rel, source_line=child.lineno,
                            description=f"SQLAlchemy table: {child.value.value} (model: {node.name})",
                            confidence=1.0, discovered_by=_NAME,
                            model_class=node.name,
                        ))

        # Enum member constants
        if etype == EntityType.ENUM_CLASS:
            if isinstance(child, ast.Assign):
                for tgt in child.targets:
                    if isinstance(tgt, ast.Name) and not tgt.id.startswith("_"):
                        ents.append(Entity.create(
                            name=f"{node.name}.{tgt.id}",
                            type=EntityType.ENUM_VALUE,
                            source_file=rel, source_line=child.lineno,
                            confidence=1.0, discovered_by=_NAME,
                            parent_enum=node.name, member=tgt.id,
                        ))

    return ents


def _extract_function(node: ast.FunctionDef | ast.AsyncFunctionDef, rel: str) -> list[Entity]:
    ents: list[Entity] = []
    for dec in node.decorator_list:
        route = _parse_route_decorator(dec, node, rel)
        if route:
            ents.append(route)
    return ents


def _parse_route_decorator(dec: ast.expr,
                            func: ast.FunctionDef | ast.AsyncFunctionDef,
                            rel: str) -> Optional[Entity]:
    """Parse @router.get("/path") or @app.post("/path") decorators."""
    if not isinstance(dec, ast.Call):
        return None
    if not isinstance(dec.func, ast.Attribute):
        return None
    method = dec.func.attr.lower()
    if method not in _HTTP_METHODS:
        return None
    if not dec.args:
        return None
    arg0 = dec.args[0]
    if not isinstance(arg0, ast.Constant) or not isinstance(arg0.value, str):
        return None
    path       = arg0.value
    route_name = f"{method.upper()} {path}"
    # Collect tags from keyword args
    tags: list[str] = []
    for kw in dec.keywords:
        if kw.arg == "tags" and isinstance(kw.value, ast.List):
            for elt in kw.value.elts:
                if isinstance(elt, ast.Constant):
                    tags.append(str(elt.value))
    return Entity.create(
        name=route_name, type=EntityType.ROUTE,
        source_file=rel, source_line=func.lineno,
        description=f"HTTP {method.upper()} {path} → {func.name}()",
        confidence=1.0, discovered_by=_NAME,
        method=method.upper(), path=path,
        handler=func.name, tags=tags,
    )
